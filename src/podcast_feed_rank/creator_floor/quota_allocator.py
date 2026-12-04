"""新锐主播曝光保量最大余额法（Hamilton）精确配额分配与窗口感知坑位注入引擎。"""

from __future__ import annotations

import math
from dataclasses import replace

from podcast_feed_rank.core.feed_store import CreatorLedgerRow
from podcast_feed_rank.creator_floor.contracts import (
    CreatorFloorPolicy,
    FloorFeedSlot,
    QuotaAllocationPlan,
)
from podcast_feed_rank.topic_scatter.contracts import (
    FusedCandidate,
    ScatterOutcome,
    TopicScatterPolicy,
)
from podcast_feed_rank.topic_scatter.mmr_rrf_reranker import (
    evaluate_sequence_windows,
    window_violation_count_at,
)


def allocate_largest_remainder(
    total_slots: int,
    weights: dict[str, float],
    capacities: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """最大余额法（Hamilton 法）按权重将总坑位切分为整数配额，严格保证舍入后总坑位守恒。

    当某主播可用容量（剩余账本配额或候选单集数）不足时，自动封顶并将多余坑位按最大余额再分配。
    """
    if total_slots <= 0 or not weights:
        return {cid: 0 for cid in weights}, {cid: 0.0 for cid in weights}

    positive = {cid: float(w) for cid, w in weights.items() if float(w) > 0.0}
    if not positive:
        return {cid: 0 for cid in weights}, {cid: 0.0 for cid in weights}

    cap_map: dict[str, int] = {}
    for cid in positive:
        if capacities is None:
            cap_map[cid] = total_slots
        else:
            cap_map[cid] = max(0, int(capacities.get(cid, 0)))

    total_capacity = sum(cap_map.values())
    effective_target = min(total_slots, total_capacity)
    allocations = {cid: 0 for cid in weights}
    last_remainders = {cid: 0.0 for cid in weights}

    if effective_target == 0:
        return allocations, last_remainders

    remaining_to_assign = effective_target
    active_ids = [cid for cid in sorted(positive) if cap_map[cid] > 0]

    while remaining_to_assign > 0 and active_ids:
        weight_sum = sum(positive[cid] for cid in active_ids)
        if weight_sum <= 0.0:
            break

        quotas = {
            cid: remaining_to_assign * (positive[cid] / weight_sum)
            for cid in active_ids
        }
        floors = {cid: int(math.floor(quotas[cid])) for cid in active_ids}
        rems = {cid: quotas[cid] - floors[cid] for cid in active_ids}
        for cid in active_ids:
            last_remainders[cid] = rems[cid]

        # 检查是否有人触碰容量上限
        capped_any = False
        for cid in list(active_ids):
            headroom = cap_map[cid] - allocations[cid]
            if floors[cid] >= headroom:
                allocations[cid] += headroom
                remaining_to_assign -= headroom
                active_ids.remove(cid)
                capped_any = True

        if capped_any:
            continue

        # 先分整数下界
        for cid in active_ids:
            allocations[cid] += floors[cid]
            remaining_to_assign -= floors[cid]

        # 再按余数降序（同余按 creator_id 字典序）分配剩余坑位
        order = sorted(active_ids, key=lambda cid: (-rems[cid], cid))
        for cid in order:
            if remaining_to_assign <= 0:
                break
            if allocations[cid] < cap_map[cid]:
                allocations[cid] += 1
                remaining_to_assign -= 1
        active_ids = [cid for cid in active_ids if allocations[cid] < cap_map[cid]]

    return allocations, last_remainders


def build_allocation_plan(
    target_slots: int,
    ledgers: list[CreatorLedgerRow],
    available_episode_counts: dict[str, int],
) -> QuotaAllocationPlan:
    """结合 SQLite 账本余量与当前候选池可推单集数，生成守恒的新锐主播坑位配额计划。"""
    exhausted = tuple(
        row.creator_id for row in ledgers if row.remaining_impressions <= 0
    )
    weights: dict[str, float] = {}
    capacities: dict[str, int] = {}
    for row in ledgers:
        avail_eps = available_episode_counts.get(row.creator_id, 0)
        cap = min(max(0, row.remaining_impressions), max(0, avail_eps))
        weights[row.creator_id] = row.weight
        capacities[row.creator_id] = cap

    effective_total = min(max(0, target_slots), sum(capacities.values()))
    allocations, remainders = allocate_largest_remainder(
        total_slots=effective_total,
        weights=weights,
        capacities=capacities,
    )
    conserved = sum(allocations.values()) == effective_total
    return QuotaAllocationPlan(
        requested_total_slots=target_slots,
        effective_total_slots=effective_total,
        allocations=allocations,
        remainders=remainders,
        exhausted_creators=exhausted,
        conserved=conserved,
    )


# 工作序列条目：(候选, 是否保量槽, 保量来源, mmr 分, 该次注入是否放宽了窗口)
_WorkEntry = tuple[FusedCandidate, bool, str, float, bool]


def _choose_safest_replace_index(
    working: list[_WorkEntry],
    candidate: FusedCandidate,
    scatter_policy: TopicScatterPolicy,
    min_insert_idx: int,
) -> tuple[int | None, int]:
    """在可替换（非保量）槽位中挑选对题材/作者滑窗最友好的位置。

    选择口径（确定性，避免同分时结果漂移）：
      1) 仅考虑索引 >= min_insert_idx 的非保量槽位，守住首坑自然精排；
      2) 优先零违规槽位；若无零违规槽位，退而选择违规数最小的槽位（保配额但显式记账放宽）；
      3) 同违规数时取最靠前位置，尽量把保量单集留在信息流前部而非强插尾部。
    返回 (槽位索引, 该位置违规数)；没有任何可替换槽位时返回 (None, 0)。
    """
    eligible = [
        idx
        for idx in range(min_insert_idx, len(working))
        if not working[idx][1]
    ]
    if not eligible:
        return None, 0

    scored: list[tuple[int, int]] = []
    for idx in eligible:
        preceding = [entry[0] for entry in working[:idx]]
        violations = window_violation_count_at(candidate, preceding, scatter_policy)
        scored.append((idx, violations))

    min_violations = min(v for _, v in scored)
    safest_idx = next(idx for idx, v in scored if v == min_violations)
    return safest_idx, min_violations


def apply_creator_floor_injection(
    scatter_outcome: ScatterOutcome,
    plan: QuotaAllocationPlan,
    floor_policy: CreatorFloorPolicy,
    scatter_policy: TopicScatterPolicy,
) -> tuple[
    tuple[FloorFeedSlot, ...],
    dict[str, int],
    QuotaAllocationPlan,
    dict[str, int],
]:
    """按配额计划将新锐主播单集保量注入信息流。

    与 M5 滑窗打散联动：每个保量候选优先放入零题材/作者窗口违规的可替换槽位；
    仅当不存在零违规槽位时才放宽到最小违规槽位，并对该次放宽逐槽记账。
    无法落位的名额不强制占用槽位、不扣减账本，保证配额守恒（实际服务量 == 账本扣减量）。
    纯函数：同一 scatter_outcome + plan 重跑产生完全一致的结果，不重复扣减。

    返回 (最终槽位, 实际扣减量, 按实际落位对账后的配额计划, 注入统计)。
    """
    stats = {
        "floor_injected_count": 0,
        "floor_injection_relaxed": 0,
        "unmet_floor_slots": 0,
    }
    base_items = list(scatter_outcome.selected)
    if not base_items:
        reconciled = replace(
            plan,
            allocations={cid: 0 for cid in plan.allocations},
            effective_total_slots=0,
            conserved=True,
        )
        return (), {}, reconciled, stats

    feed_size = len(base_items)
    reserve_by_creator: dict[str, list[FusedCandidate]] = {}
    for cand in scatter_outcome.reserve_pool:
        reserve_by_creator.setdefault(cand.creator_id, []).append(cand)
    for cands in reserve_by_creator.values():
        cands.sort(key=lambda item: (-item.rrf_score, item.episode_id))

    # 统计自然打散结果中已包含的新锐主播单集，计入其保量坑位
    working: list[_WorkEntry] = []
    consumed_per_creator: dict[str, int] = {cid: 0 for cid in plan.allocations}
    used_episode_ids = {item.episode_id for item in base_items}

    for item in base_items:
        cid = item.fused.creator_id
        quota = plan.allocations.get(cid, 0)
        if quota > 0 and consumed_per_creator.get(cid, 0) < quota:
            consumed_per_creator[cid] = consumed_per_creator.get(cid, 0) + 1
            working.append((item.fused, True, "organic_floor_credited", item.mmr_score, False))
        else:
            working.append((item.fused, False, "organic", item.mmr_score, False))

    # 对尚有未满足保量配额的新锐主播，从候选余池抽取最高分单集，
    # 联动题材/作者滑窗选择最安全的非保量槽位替换（而非无视窗口强插尾部）。
    min_insert_idx = max(0, min(feed_size - 1, floor_policy.min_slot_position - 1))
    for cid in sorted(plan.allocations):
        needed = plan.allocations[cid] - consumed_per_creator.get(cid, 0)
        if needed <= 0:
            continue
        pool = [
            cand
            for cand in reserve_by_creator.get(cid, [])
            if cand.episode_id not in used_episode_ids
        ]
        placed = 0
        for cand in pool[:needed]:
            replace_idx, violations = _choose_safest_replace_index(
                working=working,
                candidate=cand,
                scatter_policy=scatter_policy,
                min_insert_idx=min_insert_idx,
            )
            if replace_idx is None:
                # 没有任何可替换槽位：放弃剩余名额，不扣减、不强占，避免破坏连播打散
                break

            used_episode_ids.add(cand.episode_id)
            # 记录注入当下的放宽决策；最终 floor_relaxed_window 以全部插入完成后的序列重放为准
            injection_time_relaxed = violations > 0
            working[replace_idx] = (
                cand,
                True,
                "floor_injected",
                cand.rrf_normalized,
                injection_time_relaxed,
            )
            consumed_per_creator[cid] = consumed_per_creator.get(cid, 0) + 1
            placed += 1
            stats["floor_injected_count"] += 1
        # 候选不足或无安全槽位导致的缺口：不扣减、不计入服务量，保证配额守恒
        stats["unmet_floor_slots"] += needed - placed

    # 基于插入后的实际序列重放滑窗，回执放宽计数与实际序列严格一致
    final_candidates = [entry[0] for entry in working]
    final_relaxed_steps, final_window_violations = evaluate_sequence_windows(
        final_candidates, scatter_policy
    )

    final_slots_list: list[FloorFeedSlot] = []
    post_injection_relaxed = 0
    for pos, entry in enumerate(working, 1):
        candidate, is_floor, source, mmr_score, injection_time_relaxed = entry
        preceding = final_candidates[: pos - 1]
        slot_violations = window_violation_count_at(candidate, preceding, scatter_policy)
        # floor_relaxed_window 以最终序列重放为准：后续注入可能改变前驱窗口，
        # 注入时刻零违规不代表最终仍零违规
        final_floor_relaxed = is_floor and slot_violations > 0
        if source == "floor_injected" and final_floor_relaxed:
            post_injection_relaxed += 1
        final_slots_list.append(
            FloorFeedSlot(
                rank_position=pos,
                fused=candidate,
                is_floor_slot=is_floor,
                floor_source=source,
                mmr_score=mmr_score,
                window_violation_count=slot_violations,
                floor_relaxed_window=final_floor_relaxed,
            )
        )
    final_slots = tuple(final_slots_list)
    # 注入放宽数同样以最终序列为准（旧值只反映注入当下，可能被后续插入联动放大）
    stats["floor_injection_relaxed"] = post_injection_relaxed

    actual_decrements = {
        cid: count for cid, count in consumed_per_creator.items() if count > 0
    }

    # 按实际落位对账配额计划：effective_total 与 allocations 收敛到真实服务量，守住守恒
    reconciled_allocations = {
        cid: actual_decrements.get(cid, 0) for cid in plan.allocations
    }
    reconciled_effective = sum(reconciled_allocations.values())
    reconciled_plan = replace(
        plan,
        allocations=reconciled_allocations,
        effective_total_slots=reconciled_effective,
        conserved=reconciled_effective == sum(actual_decrements.values()),
    )
    stats["final_relaxed_steps"] = final_relaxed_steps
    stats["final_window_violations"] = final_window_violations
    return final_slots, actual_decrements, reconciled_plan, stats
