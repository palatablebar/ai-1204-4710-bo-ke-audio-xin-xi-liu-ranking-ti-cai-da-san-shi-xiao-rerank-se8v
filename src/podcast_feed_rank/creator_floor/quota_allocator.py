"""新锐主播曝光保量最大余额法（Hamilton）精确配额分配与坑位注入引擎。"""

from __future__ import annotations

import math

from podcast_feed_rank.core.feed_store import CreatorLedgerRow
from podcast_feed_rank.creator_floor.contracts import (
    CreatorFloorPolicy,
    FloorFeedSlot,
    QuotaAllocationPlan,
)
from podcast_feed_rank.topic_scatter.contracts import FusedCandidate, ScatterOutcome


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


def apply_creator_floor_injection(
    scatter_outcome: ScatterOutcome,
    plan: QuotaAllocationPlan,
    policy: CreatorFloorPolicy,
) -> tuple[tuple[FloorFeedSlot, ...], dict[str, int]]:
    """按配额计划将新锐主播单集保量注入信息流，不破坏总长度且尽量保持首坑自然精排。"""
    base_items = list(scatter_outcome.selected)
    if not base_items:
        return (), {}

    feed_size = len(base_items)
    reserve_by_creator: dict[str, list[FusedCandidate]] = {}
    for cand in scatter_outcome.reserve_pool:
        reserve_by_creator.setdefault(cand.creator_id, []).append(cand)
    for cands in reserve_by_creator.values():
        cands.sort(key=lambda item: (-item.rrf_score, item.episode_id))

    # 统计自然打散结果中已包含的新锐主播单集，计入其保量坑位
    working: list[tuple[FusedCandidate, bool, str, float]] = []
    consumed_per_creator: dict[str, int] = {cid: 0 for cid in plan.allocations}
    used_episode_ids = {item.episode_id for item in base_items}

    for item in base_items:
        cid = item.fused.creator_id
        quota = plan.allocations.get(cid, 0)
        if quota > 0 and consumed_per_creator.get(cid, 0) < quota:
            consumed_per_creator[cid] = consumed_per_creator.get(cid, 0) + 1
            working.append((item.fused, True, "organic_floor_credited", item.mmr_score))
        else:
            working.append((item.fused, False, "organic", item.mmr_score))

    # 对尚有未满足保量配额的新锐主播，从候选余池抽取最高分单集替换尾部非保量槽位
    min_insert_idx = max(0, min(feed_size - 1, policy.min_slot_position - 1))
    for cid in sorted(plan.allocations):
        needed = plan.allocations[cid] - consumed_per_creator.get(cid, 0)
        if needed <= 0:
            continue
        pool = [
            cand for cand in reserve_by_creator.get(cid, [])
            if cand.episode_id not in used_episode_ids
        ]
        for cand in pool[:needed]:
            # 从尾部向前找一个非保量、且索引 >= min_insert_idx 的槽位替换
            replace_idx = None
            for idx in range(len(working) - 1, min_insert_idx - 1, -1):
                if not working[idx][1]:
                    replace_idx = idx
                    break
            if replace_idx is None:
                for idx in range(len(working) - 1, -1, -1):
                    if not working[idx][1]:
                        replace_idx = idx
                        break
            if replace_idx is None:
                break
            used_episode_ids.add(cand.episode_id)
            working[replace_idx] = (cand, True, "floor_injected", cand.rrf_normalized)
            consumed_per_creator[cid] = consumed_per_creator.get(cid, 0) + 1

    final_slots = tuple(
        FloorFeedSlot(
            rank_position=pos,
            fused=entry[0],
            is_floor_slot=entry[1],
            floor_source=entry[2],
            mmr_score=entry[3],
        )
        for pos, entry in enumerate(working, 1)
    )
    actual_decrements = {
        cid: count for cid, count in consumed_per_creator.items() if count > 0
    }
    return final_slots, actual_decrements
