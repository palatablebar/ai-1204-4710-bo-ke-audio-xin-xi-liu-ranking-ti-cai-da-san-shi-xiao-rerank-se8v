"""RRF 异构分数秩融合与滑窗 MMR 播客题材/主播多样性打散引擎。"""

from __future__ import annotations

from podcast_feed_rank.prob_calibrator.contracts import CalibratedCandidate
from podcast_feed_rank.topic_scatter.contracts import (
    FusedCandidate,
    ScatterOutcome,
    ScatteredFeedItem,
    TopicScatterPolicy,
)


def fuse_scores_rrf(
    candidates: tuple[CalibratedCandidate, ...],
    policy: TopicScatterPolicy,
    relevance_scale: float = 1.0,
    freshness_scale: float = 1.0,
) -> list[FusedCandidate]:
    """采用 Reciprocal Rank Fusion 融合校准相关性与时效分。

    因为仅依赖各路有序排名而非原始数值尺度，任意正系数缩放一路分数均不改变秩与融合排序。
    """
    if not candidates:
        return []
    if relevance_scale <= 0.0 or freshness_scale <= 0.0:
        raise ValueError("Channel scale factors must be strictly positive")

    rel_ordered = sorted(
        candidates,
        key=lambda item: (
            -(item.calibrated_prob * relevance_scale),
            -item.scored_candidate.raw_logit,
            item.episode_id,
        ),
    )
    fresh_ordered = sorted(
        candidates,
        key=lambda item: (
            -(item.scored_candidate.freshness_item.freshness_score * freshness_scale),
            item.episode_id,
        ),
    )

    rel_rank_map = {item.episode_id: idx for idx, item in enumerate(rel_ordered, 1)}
    fresh_rank_map = {item.episode_id: idx for idx, item in enumerate(fresh_ordered, 1)}

    raw_fused: list[tuple[CalibratedCandidate, int, int, float]] = []
    for item in candidates:
        r_rel = rel_rank_map[item.episode_id]
        r_fresh = fresh_rank_map[item.episode_id]
        score = (
            policy.rrf_weight_relevance / (policy.rrf_k + r_rel)
            + policy.rrf_weight_freshness / (policy.rrf_k + r_fresh)
        )
        raw_fused.append((item, r_rel, r_fresh, score))

    scores = [entry[3] for entry in raw_fused]
    max_s = max(scores)
    min_s = min(scores)
    span = max_s - min_s

    fused_list: list[FusedCandidate] = []
    for item, r_rel, r_fresh, score in raw_fused:
        norm = 1.0 if span <= 1e-12 else (score - min_s) / span
        fused_list.append(
            FusedCandidate(
                calibrated=item,
                relevance_rank=r_rel,
                freshness_rank=r_fresh,
                rrf_score=score,
                rrf_normalized=norm,
            )
        )

    fused_list.sort(key=lambda entry: (-entry.rrf_score, entry.relevance_rank, entry.episode_id))
    return fused_list


def fuse_scores_naive_linear(
    candidates: tuple[CalibratedCandidate, ...],
    policy: TopicScatterPolicy,
    relevance_scale: float = 1.0,
    freshness_scale: float = 1.0,
) -> list[tuple[str, float]]:
    """朴素加权求和反例函数：暴露尺度失衡时高量纲通道直接碾压排序的脆弱性。"""
    scored = []
    for item in candidates:
        rel_val = item.calibrated_prob * relevance_scale
        fresh_val = item.scored_candidate.freshness_item.freshness_score * freshness_scale
        linear = policy.rrf_weight_relevance * rel_val + policy.rrf_weight_freshness * fresh_val
        scored.append((item.episode_id, linear))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored


def compute_episode_similarity(
    left: FusedCandidate,
    right: FusedCandidate,
    policy: TopicScatterPolicy,
) -> float:
    """计算两期播客单集在主播、主题与子标签维度的综合相似度，取值 [0, 1]。"""
    sim = 0.0
    if left.creator_id == right.creator_id:
        sim = max(sim, policy.same_creator_similarity)
    if left.topic == right.topic:
        sim = max(sim, policy.same_topic_similarity)

    sub_a = set(left.subtopics)
    sub_b = set(right.subtopics)
    if sub_a and sub_b:
        jaccard = len(sub_a & sub_b) / float(len(sub_a | sub_b))
        sim = min(1.0, sim + 0.30 * jaccard)
    return max(0.0, min(1.0, sim))


def _window_violation_count(
    candidate: FusedCandidate,
    window_items: list[ScatteredFeedItem],
    policy: TopicScatterPolicy,
) -> int:
    topic_hits = sum(1 for item in window_items if item.fused.topic == candidate.topic)
    creator_hits = sum(1 for item in window_items if item.fused.creator_id == candidate.creator_id)
    violations = 0
    if topic_hits >= policy.max_same_topic_in_window:
        violations += topic_hits - policy.max_same_topic_in_window + 1
    if creator_hits >= policy.max_same_creator_in_window:
        violations += creator_hits - policy.max_same_creator_in_window + 1
    return violations


def window_violation_count_at(
    candidate: FusedCandidate,
    preceding: list[FusedCandidate],
    policy: TopicScatterPolicy,
) -> int:
    """候选若放在 preceding 之后，对滑窗（window_size-1 个前驱）造成的题材/作者违规数。

    与 run_sliding_window_mmr 的硬约束口径一致：窗口内同题材/同作者命中数达到上限即计违规，
    超出上限的每个额外命中累加，供保量注入阶段复用同一套窗口语义。
    """
    lookback = max(1, policy.window_size - 1)
    window_slice = preceding[-lookback:] if preceding else []
    topic_hits = sum(1 for item in window_slice if item.topic == candidate.topic)
    creator_hits = sum(1 for item in window_slice if item.creator_id == candidate.creator_id)
    violations = 0
    if topic_hits >= policy.max_same_topic_in_window:
        violations += topic_hits - policy.max_same_topic_in_window + 1
    if creator_hits >= policy.max_same_creator_in_window:
        violations += creator_hits - policy.max_same_creator_in_window + 1
    return violations


def evaluate_sequence_windows(
    sequence: list[FusedCandidate],
    policy: TopicScatterPolicy,
) -> tuple[int, int]:
    """对插入后的最终序列重放滑窗约束，返回 (放宽步数, 违规插槽总数)。

    放宽步数：存在任意题材/作者窗口违规的位置数（含 M5 原生放宽与 M6 保量注入新增违规）。
    违规插槽总数：所有位置上题材违规数与作者违规数之和，用于审计单量化打散破坏程度。
    """
    lookback = max(1, policy.window_size - 1)
    relaxed_steps = 0
    violation_slots = 0
    for idx, candidate in enumerate(sequence):
        window_slice = sequence[max(0, idx - lookback):idx]
        topic_hits = sum(1 for item in window_slice if item.topic == candidate.topic)
        creator_hits = sum(1 for item in window_slice if item.creator_id == candidate.creator_id)
        count = 0
        if topic_hits >= policy.max_same_topic_in_window:
            count += topic_hits - policy.max_same_topic_in_window + 1
        if creator_hits >= policy.max_same_creator_in_window:
            count += creator_hits - policy.max_same_creator_in_window + 1
        if count > 0:
            relaxed_steps += 1
            violation_slots += count
    return relaxed_steps, violation_slots


def run_sliding_window_mmr(
    fused_candidates: list[FusedCandidate],
    feed_size: int,
    policy: TopicScatterPolicy,
) -> ScatterOutcome:
    """执行滑窗题材/主播硬约束 + MMR 多样性贪心重排，并保留未入选候选池供保量模块调用。"""
    if not fused_candidates or feed_size <= 0:
        return ScatterOutcome(
            policy_version=policy.policy_version,
            selected=(),
            reserve_pool=tuple(fused_candidates),
            relaxed_steps=0,
            unique_topics=0,
            unique_creators=0,
        )

    target_count = min(feed_size, len(fused_candidates))
    remaining = list(fused_candidates)
    selected: list[ScatteredFeedItem] = []
    relaxed_steps = 0
    lookback = max(1, policy.window_size - 1)

    for rank_pos in range(1, target_count + 1):
        window_slice = selected[-lookback:] if selected else []
        strict_pool: list[FusedCandidate] = []
        for cand in remaining:
            if _window_violation_count(cand, window_slice, policy) == 0:
                strict_pool.append(cand)

        relaxed = False
        if strict_pool:
            eval_pool = strict_pool
        else:
            relaxed = True
            relaxed_steps += 1
            min_viol = min(_window_violation_count(c, window_slice, policy) for c in remaining)
            eval_pool = [
                c for c in remaining if _window_violation_count(c, window_slice, policy) == min_viol
            ]

        best_cand: FusedCandidate | None = None
        best_mmr = -1e9
        best_sim = 0.0

        for cand in eval_pool:
            if not window_slice:
                max_sim = 0.0
            else:
                max_sim = max(
                    compute_episode_similarity(cand, prev.fused, policy) for prev in window_slice
                )
            mmr = policy.mmr_lambda * cand.rrf_normalized - (1.0 - policy.mmr_lambda) * max_sim
            if (
                best_cand is None
                or mmr > best_mmr + 1e-12
                or (abs(mmr - best_mmr) <= 1e-12 and cand.episode_id < best_cand.episode_id)
            ):
                best_cand = cand
                best_mmr = mmr
                best_sim = max_sim

        assert best_cand is not None
        selected.append(
            ScatteredFeedItem(
                fused=best_cand,
                rank_position=rank_pos,
                mmr_score=best_mmr,
                max_window_similarity=best_sim,
                constraint_relaxed=relaxed,
            )
        )
        remaining.remove(best_cand)

    unique_topics = len({item.fused.topic for item in selected})
    unique_creators = len({item.fused.creator_id for item in selected})
    return ScatterOutcome(
        policy_version=policy.policy_version,
        selected=tuple(selected),
        reserve_pool=tuple(remaining),
        relaxed_steps=relaxed_steps,
        unique_topics=unique_topics,
        unique_creators=unique_creators,
    )
