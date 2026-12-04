"""重排策略版本核验、多阶段折损漏斗构建与配额守恒审计引擎。"""

from __future__ import annotations

import hashlib
import time

from podcast_feed_rank.creator_floor.contracts import CreatorFloorOutcome
from podcast_feed_rank.feed_telemetry.contracts import (
    FeedAuditReceipt,
    StageAttritionRecord,
)
from podcast_feed_rank.freshness_decay.contracts import FreshnessBatchOutcome
from podcast_feed_rank.ips_ctr_model.contracts import IpsRankingResult
from podcast_feed_rank.listener_context.contracts import ListenerProfile
from podcast_feed_rank.prob_calibrator.contracts import CalibrationOutcome
from podcast_feed_rank.topic_scatter.contracts import (
    ScatterOutcome,
    TopicScatterPolicy,
)
from podcast_feed_rank.topic_scatter.mmr_rrf_reranker import evaluate_sequence_windows


def _make_stage_record(
    stage_name: str,
    input_count: int,
    output_count: int,
    notes: str = "",
) -> StageAttritionRecord:
    dropped = max(0, input_count - output_count)
    rate = (dropped / float(input_count)) if input_count > 0 else 0.0
    return StageAttritionRecord(
        stage_name=stage_name,
        input_count=input_count,
        output_count=output_count,
        dropped_count=dropped,
        attrition_rate=rate,
        notes=notes,
    )


def verify_version_lineage(
    expected_version: str,
    freshness: FreshnessBatchOutcome,
    ips_ranking: IpsRankingResult,
    calibration: CalibrationOutcome,
    scatter: ScatterOutcome,
    floor: CreatorFloorOutcome,
) -> bool:
    """校验全链路各阶段所使用的策略版本号是否完全一致。"""
    observed = {
        freshness.policy_version,
        ips_ranking.policy_version,
        calibration.policy_version,
        scatter.policy_version,
        floor.policy_version,
    }
    return observed == {expected_version}


def verify_quota_conservation(floor: CreatorFloorOutcome) -> bool:
    """核验新锐主播配额总和守恒与账本实际扣减量一致。"""
    plan = floor.allocation_plan
    allocated_total = sum(plan.allocations.values())
    decrement_total = sum(floor.ledger_decrements.values())
    served_actual = sum(1 for slot in floor.final_slots if slot.is_floor_slot)
    if allocated_total != plan.effective_total_slots:
        return False
    if served_actual != decrement_total:
        return False
    if served_actual != floor.floor_slots_served:
        return False
    if served_actual != plan.effective_total_slots:
        return False
    return floor.quota_conserved and plan.conserved


def verify_final_sequence_windows(
    floor: CreatorFloorOutcome,
    scatter_policy: TopicScatterPolicy,
) -> tuple[bool, int, int]:
    """对保量插入后的最终序列独立重放滑窗，核验回执放宽计数与实际序列一致。

    返回 (计数是否一致, 最终放宽步数, 最终窗口违规插槽总数)。
    旧实现只沿用 M5 的 relaxed 计数，无法反映注入新增的同类相邻；此处以实际序列为准。
    """
    sequence = [slot.fused for slot in floor.final_slots]
    relaxed_steps, violation_slots = evaluate_sequence_windows(sequence, scatter_policy)
    consistent = (
        relaxed_steps == floor.final_relaxed_steps
        and violation_slots == floor.final_window_violations
    )
    return consistent, relaxed_steps, violation_slots


def build_audit_receipt(
    policy_id: str,
    policy_version: str,
    policy_lock_version: int,
    input_candidate_count: int,
    profile: ListenerProfile,
    freshness: FreshnessBatchOutcome,
    ips_ranking: IpsRankingResult,
    calibration: CalibrationOutcome,
    scatter: ScatterOutcome,
    floor: CreatorFloorOutcome,
    scatter_policy: TopicScatterPolicy,
    created_ts: int | None = None,
) -> FeedAuditReceipt:
    """汇总 M1..M6 阶段指标、折损原因与配额守恒校验，生成不可变审计单。"""
    ts = int(time.time()) if created_ts is None else int(created_ts)
    digest_seed = f"{profile.request_id}|{profile.listener_id}|{policy_version}|{policy_lock_version}|{ts}"
    receipt_id = "rcpt_" + hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()[:16]

    # 回执放宽计数以保量插入后的实际序列重放为准，而非沿用 M5 阶段的旧计数
    windows_consistent, final_relaxed, final_violations = verify_final_sequence_windows(
        floor, scatter_policy
    )

    stage_attritions = (
        _make_stage_record(
            stage_name="freshness_decay",
            input_count=input_candidate_count,
            output_count=len(freshness.kept),
            notes=f"expired_news={len(freshness.dropped)},clock_skew={freshness.clock_skew_count}",
        ),
        _make_stage_record(
            stage_name="ips_ctr_model",
            input_count=len(freshness.kept),
            output_count=len(ips_ranking.candidates),
            notes=f"lse={ips_ranking.logsumexp_value:.4f}",
        ),
        _make_stage_record(
            stage_name="prob_calibrator",
            input_count=len(ips_ranking.candidates),
            output_count=len(calibration.kept),
            notes=f"ood_rejected={len(calibration.rejected)},ece={calibration.ece_before:.4f}->{calibration.ece_after:.4f}",
        ),
        _make_stage_record(
            stage_name="topic_scatter",
            input_count=len(calibration.kept),
            output_count=len(scatter.selected),
            notes=(
                f"topics={scatter.unique_topics},creators={scatter.unique_creators},"
                f"native_relaxed={scatter.relaxed_steps},final_relaxed={final_relaxed}"
            ),
        ),
        _make_stage_record(
            stage_name="creator_floor",
            input_count=len(scatter.selected),
            output_count=len(floor.final_slots),
            notes=(
                f"floor_served={floor.floor_slots_served}/{floor.allocation_plan.effective_total_slots},"
                f"injected={floor.floor_injected_count},injection_relaxed={floor.floor_injection_relaxed},"
                f"unmet={floor.unmet_floor_slots}"
            ),
        ),
    )

    dropped_reasons: dict[str, str] = {}
    for item in freshness.dropped:
        dropped_reasons[item.episode.episode_id] = item.drop_reason or "expired_news"
    for item in calibration.rejected:
        dropped_reasons[item.episode_id] = item.rejection_reason or "ood_rejected"

    final_topics = len({slot.topic for slot in floor.final_slots})
    final_creators = len({slot.creator_id for slot in floor.final_slots})
    lineage_ok = verify_version_lineage(
        expected_version=policy_version,
        freshness=freshness,
        ips_ranking=ips_ranking,
        calibration=calibration,
        scatter=scatter,
        floor=floor,
    )
    conserved = verify_quota_conservation(floor) and windows_consistent

    return FeedAuditReceipt(
        receipt_id=receipt_id,
        request_id=profile.request_id,
        listener_id=profile.listener_id,
        request_ts=profile.request_ts,
        policy_id=policy_id,
        policy_version=policy_version,
        policy_lock_version=policy_lock_version,
        created_ts=ts,
        pit_event_count=profile.pit_event_count,
        future_events_ignored=profile.future_events_ignored,
        clock_skew_episodes=freshness.clock_skew_count,
        expired_news_dropped=len(freshness.dropped),
        ood_rejected_dropped=len(calibration.rejected),
        ece_before=calibration.ece_before,
        ece_after=calibration.ece_after,
        fitted_temperature=calibration.fitted_temperature,
        # 与插入后的实际序列一致的放宽计数（旧 M5 计数已失效，仅保留在 stage notes 中对照）
        scatter_relaxed_steps=final_relaxed,
        unique_topics=final_topics,
        unique_creators=final_creators,
        floor_requested_slots=floor.allocation_plan.requested_total_slots,
        floor_effective_slots=floor.allocation_plan.effective_total_slots,
        floor_served_slots=floor.floor_slots_served,
        quota_conserved=conserved,
        version_lineage_consistent=lineage_ok,
        final_relaxed_steps=final_relaxed,
        final_window_violation_slots=final_violations,
        floor_injected_count=floor.floor_injected_count,
        floor_injection_relaxed=floor.floor_injection_relaxed,
        unmet_floor_slots=floor.unmet_floor_slots,
        stage_attritions=stage_attritions,
        dropped_episode_reasons=dropped_reasons,
        quota_allocations=dict(floor.allocation_plan.allocations),
        ledger_decrements=dict(floor.ledger_decrements),
    )
