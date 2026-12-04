"""M6 新锐主播冷启动保量配额与乐观锁账本扣减服务门面。"""

from __future__ import annotations

from podcast_feed_rank.core.feed_store import CreatorLedgerRow, FeedStore
from podcast_feed_rank.creator_floor.contracts import (
    CreatorFloorOutcome,
    CreatorFloorPolicy,
    QuotaAllocationPlan,
)
from podcast_feed_rank.creator_floor.quota_allocator import (
    allocate_largest_remainder,
    apply_creator_floor_injection,
    build_allocation_plan,
)
from podcast_feed_rank.topic_scatter.contracts import (
    ScatterOutcome,
    TopicScatterPolicy,
)


class CreatorFloorService:
    """管理新锐主播冷启动配额最大余额切分、信息流保量注入与 SQLite 乐观锁扣减。"""

    def __init__(self, store: FeedStore, policy_id: str = "podcast_feed_default") -> None:
        self._store = store
        self._policy_id = policy_id

    def load_policy(self) -> CreatorFloorPolicy:
        record = self._store.get_active_policy(self._policy_id)
        return CreatorFloorPolicy.from_config(record.config, record.policy_version)

    def get_quota_snapshot(self) -> list[CreatorLedgerRow]:
        return self._store.list_creator_ledgers()

    def refill_quota(
        self,
        creator_id: str,
        delta_impressions: int,
        expected_version: int,
    ) -> CreatorLedgerRow:
        return self._store.refill_creator_quota(
            creator_id=creator_id,
            delta_impressions=delta_impressions,
            expected_version=expected_version,
        )

    def apply_floor_and_commit(
        self,
        scatter_outcome: ScatterOutcome,
        policy: CreatorFloorPolicy | None = None,
        commit_ledger: bool = True,
        scatter_policy: TopicScatterPolicy | None = None,
    ) -> CreatorFloorOutcome:
        active_policy = policy or self.load_policy()
        active_scatter_policy = scatter_policy or self._load_scatter_policy()
        ledgers = self._store.list_creator_ledgers()
        ledger_by_id = {row.creator_id: row for row in ledgers}

        # 统计经过 M1-M5 后（已剔除过期快讯与 OOD 低质单集）各新锐主播在可用候选池里的单集数
        available_counts: dict[str, int] = {}
        for item in scatter_outcome.selected:
            cid = item.fused.creator_id
            available_counts[cid] = available_counts.get(cid, 0) + 1
        for cand in scatter_outcome.reserve_pool:
            cid = cand.creator_id
            available_counts[cid] = available_counts.get(cid, 0) + 1

        feed_size = len(scatter_outcome.selected)
        target_slots = active_policy.compute_target_slots(feed_size)
        plan = build_allocation_plan(
            target_slots=target_slots,
            ledgers=ledgers,
            available_episode_counts=available_counts,
        )
        (
            final_slots,
            decrements,
            reconciled_plan,
            injection_stats,
        ) = apply_creator_floor_injection(
            scatter_outcome=scatter_outcome,
            plan=plan,
            floor_policy=active_policy,
            scatter_policy=active_scatter_policy,
        )

        updated_versions: dict[str, int] = {}
        if commit_ledger and decrements:
            ops = [
                (cid, amount, ledger_by_id[cid].version)
                for cid, amount in sorted(decrements.items())
                if cid in ledger_by_id and amount > 0
            ]
            updated_rows = self._store.consume_creator_quotas_atomic(ops)
            updated_versions = {row.creator_id: row.version for row in updated_rows}
        else:
            updated_versions = {
                cid: ledger_by_id[cid].version
                for cid in decrements
                if cid in ledger_by_id
            }

        served_count = sum(1 for slot in final_slots if slot.is_floor_slot)
        # 守恒：实际服务量 == 账本扣减量 == 对账后计划生效量；重跑同一输入结果幂等不重复扣减
        conserved = (
            reconciled_plan.conserved
            and served_count == sum(decrements.values())
            and served_count == reconciled_plan.effective_total_slots
        )
        return CreatorFloorOutcome(
            policy_version=active_policy.policy_version,
            allocation_plan=reconciled_plan,
            final_slots=final_slots,
            ledger_decrements=decrements,
            updated_ledger_versions=updated_versions,
            floor_slots_served=served_count,
            quota_conserved=conserved,
            floor_injected_count=injection_stats["floor_injected_count"],
            floor_injection_relaxed=injection_stats["floor_injection_relaxed"],
            final_relaxed_steps=injection_stats["final_relaxed_steps"],
            final_window_violations=injection_stats["final_window_violations"],
            unmet_floor_slots=injection_stats["unmet_floor_slots"],
        )

    def _load_scatter_policy(self) -> TopicScatterPolicy:
        record = self._store.get_active_policy(self._policy_id)
        return TopicScatterPolicy.from_config(record.config, record.policy_version)

    @staticmethod
    def compute_hamilton_allocation(
        total_slots: int,
        weights: dict[str, float],
        capacities: dict[str, int] | None = None,
    ) -> QuotaAllocationPlan:
        effective = (
            min(total_slots, sum(max(0, c) for c in capacities.values()))
            if capacities is not None
            else total_slots
        )
        alloc, rems = allocate_largest_remainder(
            total_slots=effective,
            weights=weights,
            capacities=capacities,
        )
        return QuotaAllocationPlan(
            requested_total_slots=total_slots,
            effective_total_slots=effective,
            allocations=alloc,
            remainders=rems,
            exhausted_creators=tuple(
                cid for cid, cap in (capacities or {}).items() if cap <= 0
            ),
            conserved=(sum(alloc.values()) == effective),
        )
