"""M6 creator_floor 单元测试（验证 TRAP-24 最大余额法配额守恒与 TRAP-26 乐观锁防陈旧覆盖）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from podcast_feed_rank.core.feed_store import FeedStore, OptimisticLockError
from podcast_feed_rank.creator_floor.contracts import (
    CreatorFloorPolicy,
    QuotaAllocationPlan,
)
from podcast_feed_rank.creator_floor.quota_allocator import apply_creator_floor_injection
from podcast_feed_rank.creator_floor.service import CreatorFloorService
from podcast_feed_rank.freshness_decay.contracts import PodcastEpisode
from podcast_feed_rank.freshness_decay.service import FreshnessDecayService
from podcast_feed_rank.ips_ctr_model.service import IpsCtrModelService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest
from podcast_feed_rank.listener_context.service import ListenerContextService
from podcast_feed_rank.prob_calibrator.service import ProbCalibratorService
from podcast_feed_rank.topic_scatter.contracts import (
    FusedCandidate,
    ScatterOutcome,
    ScatteredFeedItem,
)
from podcast_feed_rank.topic_scatter.service import TopicScatterService

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
CATALOG_PATH = ROOT / "sample_data" / "podcast_catalog.json"


class TestCreatorFloor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeedStore(Path(self._tmp.name) / "floor.sqlite3")
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)
        self.listener_svc = ListenerContextService(self.store)
        self.fresh_svc = FreshnessDecayService(self.store)
        self.ips_svc = IpsCtrModelService(self.store)
        self.calib_svc = ProbCalibratorService(self.store)
        self.scatter_svc = TopicScatterService(self.store)
        self.floor_svc = CreatorFloorService(self.store)
        self.scatter_policy = self.scatter_svc.load_policy()
        self.floor_policy = self.floor_svc.load_policy()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_scatter(self, feed_size: int = 8):
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_fl", "u_commute_01", req_ts, "commute", feed_size=feed_size)
        )
        eps = [PodcastEpisode.from_dict(d) for d in self.store.list_all_episodes()]
        fresh = self.fresh_svc.evaluate_candidates(eps, req_ts)
        ranked = self.ips_svc.score_single(profile, fresh.kept)
        calib = self.calib_svc.calibrate_ranking(ranked)
        return self.scatter_svc.rerank_candidates(calib.kept, feed_size=feed_size)

    def _fused_pool(self) -> dict[str, FusedCandidate]:
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_fl_pool", "u_commute_01", req_ts, "commute")
        )
        eps = [PodcastEpisode.from_dict(d) for d in self.store.list_all_episodes()]
        fresh = self.fresh_svc.evaluate_candidates(eps, req_ts)
        ranked = self.ips_svc.score_single(profile, fresh.kept)
        calib = self.calib_svc.calibrate_ranking(ranked)
        return {item.episode_id: item for item in self.scatter_svc.fuse_only(calib.kept)}

    def _manual_outcome(
        self,
        pool: dict[str, FusedCandidate],
        selected_ids: list[str],
    ) -> ScatterOutcome:
        selected = tuple(
            ScatteredFeedItem(
                fused=pool[eid],
                rank_position=idx + 1,
                mmr_score=pool[eid].rrf_normalized,
                max_window_similarity=0.0,
            )
            for idx, eid in enumerate(selected_ids)
        )
        reserve = tuple(cand for eid, cand in pool.items() if eid not in set(selected_ids))
        return ScatterOutcome(
            policy_version=self.scatter_policy.policy_version,
            selected=selected,
            reserve_pool=reserve,
            relaxed_steps=0,
            unique_topics=len({item.fused.topic for item in selected}),
            unique_creators=len({item.fused.creator_id for item in selected}),
        )

    @staticmethod
    def _plan(allocations: dict[str, int]) -> QuotaAllocationPlan:
        total = sum(allocations.values())
        return QuotaAllocationPlan(
            requested_total_slots=total,
            effective_total_slots=total,
            allocations=dict(allocations),
            remainders={cid: 0.0 for cid in allocations},
            exhausted_creators=tuple(cid for cid, q in allocations.items() if q <= 0),
            conserved=True,
        )

    def _window_violations(self, slots) -> int:
        win = self.scatter_policy.window_size
        violations = 0
        for start in range(0, len(slots) - win + 1):
            chunk = slots[start:start + win]
            topics = [slot.topic for slot in chunk]
            creators = [slot.creator_id for slot in chunk]
            if len(topics) != len(set(topics)):
                violations += 1
            if len(creators) != len(set(creators)):
                violations += 1
        return violations

    def test_largest_remainder_exact_slot_conservation_trap24(self) -> None:
        """TRAP-24: 最大余额法按权重切分总坑位，任意非整除权重组合舍入后总和精确守恒。"""
        weights = {"cr_a": 1.0, "cr_b": 1.0, "cr_c": 1.0}
        for total in (1, 2, 4, 5, 7, 10, 11):
            plan = self.floor_svc.compute_hamilton_allocation(total_slots=total, weights=weights)
            self.assertTrue(plan.conserved)
            self.assertEqual(sum(plan.allocations.values()), total)
            self.assertLessEqual(max(plan.allocations.values()) - min(plan.allocations.values()), 1)

        skewed = {"cr_nova": 0.45, "cr_mid": 0.35, "cr_city": 0.20}
        plan_3 = self.floor_svc.compute_hamilton_allocation(total_slots=3, weights=skewed)
        # 3 * 0.45 = 1.35, 3 * 0.35 = 1.05, 3 * 0.20 = 0.60 -> floor (1,1,0) + remainder 0.60 -> (1,1,1)
        self.assertEqual(plan_3.allocations, {"cr_nova": 1, "cr_mid": 1, "cr_city": 1})
        self.assertEqual(sum(plan_3.allocations.values()), 3)

    def test_largest_remainder_redistributes_when_capacity_capped_trap24(self) -> None:
        """TRAP-24: 当某主播可用单集或余量受限时，封顶后余数坑位自动守恒再分配给其他主播。"""
        weights = {"cr_a": 0.5, "cr_b": 0.3, "cr_c": 0.2}
        caps = {"cr_a": 1, "cr_b": 5, "cr_c": 5}
        plan = self.floor_svc.compute_hamilton_allocation(total_slots=5, weights=weights, capacities=caps)
        self.assertTrue(plan.conserved)
        self.assertEqual(plan.allocations["cr_a"], 1)
        self.assertEqual(sum(plan.allocations.values()), 5)

    def test_optimistic_lock_rejects_stale_ledger_consume_and_refill_trap26(self) -> None:
        """TRAP-26: 并发修改配额账本后，携带陈旧版本号的扣减或充值提交必须被乐观锁拒绝。"""
        before = self.store.get_creator_ledger("cr_nova_fm")
        self.assertEqual(before.version, 1)

        updated = self.store.consume_creator_quota("cr_nova_fm", amount=5, expected_version=1)
        self.assertEqual(updated.version, 2)
        self.assertEqual(updated.remaining_impressions, before.remaining_impressions - 5)

        with self.assertRaises(OptimisticLockError):
            self.store.consume_creator_quota("cr_nova_fm", amount=3, expected_version=1)

        with self.assertRaises(OptimisticLockError):
            self.floor_svc.refill_quota("cr_nova_fm", delta_impressions=10, expected_version=1)

        latest = self.store.get_creator_ledger("cr_nova_fm")
        self.assertEqual(latest.remaining_impressions, before.remaining_impressions - 5)
        self.assertEqual(latest.version, 2)

    def test_exhausted_creator_excluded_from_subsequent_floor_allocation(self) -> None:
        """配额耗尽的主播通过 SQLite 账本传播，在后续请求中不再获得保量坑位。"""
        row = self.store.get_creator_ledger("cr_nova_fm")
        self.store.consume_creator_quota("cr_nova_fm", row.remaining_impressions, row.version)
        self.assertEqual(self.store.get_creator_ledger("cr_nova_fm").remaining_impressions, 0)

        scatter = self._run_scatter(feed_size=8)
        outcome = self.floor_svc.apply_floor_and_commit(scatter, commit_ledger=True)
        self.assertIn("cr_nova_fm", outcome.allocation_plan.exhausted_creators)
        self.assertEqual(outcome.allocation_plan.allocations["cr_nova_fm"], 0)
        self.assertNotIn("cr_nova_fm", outcome.ledger_decrements)
        self.assertTrue(outcome.quota_conserved)

    def test_floor_injection_commits_ledger_and_increments_version(self) -> None:
        before_map = {r.creator_id: r for r in self.floor_svc.get_quota_snapshot()}
        scatter = self._run_scatter(feed_size=8)
        outcome = self.floor_svc.apply_floor_and_commit(scatter, commit_ledger=True)
        self.assertTrue(outcome.quota_conserved)
        self.assertGreaterEqual(outcome.floor_slots_served, 2)

        after_map = {r.creator_id: r for r in self.floor_svc.get_quota_snapshot()}
        for cid, dec in outcome.ledger_decrements.items():
            self.assertEqual(after_map[cid].remaining_impressions, before_map[cid].remaining_impressions - dec)
            self.assertEqual(after_map[cid].version, before_map[cid].version + 1)

    def test_dry_run_does_not_mutate_sqlite_ledger(self) -> None:
        before = [(r.creator_id, r.remaining_impressions, r.version) for r in self.floor_svc.get_quota_snapshot()]
        scatter = self._run_scatter(feed_size=8)
        outcome = self.floor_svc.apply_floor_and_commit(scatter, commit_ledger=False)
        after = [(r.creator_id, r.remaining_impressions, r.version) for r in self.floor_svc.get_quota_snapshot()]
        self.assertEqual(before, after)
        self.assertTrue(outcome.quota_conserved)

    def test_floor_injection_respects_topic_and_creator_windows(self) -> None:
        """保量注入必须联动题材/作者滑窗：把同类新星放到零违规槽位，而不是无视窗口强插尾部。"""
        pool = self._fused_pool()
        # selected 中不含任何保量主播；尾部连续两个 tech_ai，旧尾插会把 nova(tech_ai) 挤到同类旁边
        selected_ids = [
            "ep_1001", "ep_1002", "ep_1003", "ep_1014",
            "ep_1012", "ep_1005", "ep_1009", "ep_1015",
        ]
        outcome = self._manual_outcome(pool, selected_ids)
        plan = self._plan({"cr_nova_fm": 1, "cr_midnight_lab": 1, "cr_city_walk": 0})

        slots, decrements, reconciled, stats = apply_creator_floor_injection(
            outcome, plan, self.floor_policy, self.scatter_policy
        )

        injected = [s for s in slots if s.floor_source == "floor_injected"]
        self.assertEqual(len(injected), 2)
        # 每次注入都必须落在零违规槽位
        self.assertEqual(stats["floor_injection_relaxed"], 0)
        for slot in injected:
            self.assertEqual(slot.window_violation_count, 0)
            self.assertFalse(slot.floor_relaxed_window)
        # 注入后保量单集不得与窗口内同类题材/同作者相邻
        self.assertEqual(self._window_violations([s for s in slots if s.is_floor_slot]), 0)
        # 注入新增的违规数必须为 0（最终序列仅保留基础序列自身既有的违规）
        floor_violations = sum(
            s.window_violation_count for s in slots if s.floor_source == "floor_injected"
        )
        self.assertEqual(floor_violations, 0)
        self.assertEqual(decrements, {"cr_nova_fm": 1, "cr_midnight_lab": 1})
        self.assertTrue(reconciled.conserved)
        # 首坑自然精排不被保量替换
        self.assertEqual(slots[0].episode_id, "ep_1001")
        self.assertFalse(slots[0].is_floor_slot)

    def test_floor_injection_relaxes_only_when_no_zero_violation_slot(self) -> None:
        """所有可替换槽位都违规时才放宽：选违规最小槽位保配额，并逐槽记录放宽，不假装零违规。"""
        pool = self._fused_pool()
        # 构造 5 槽序列，可替换位置的窗口均被 tech_ai 占据，nova 的 tech_ai 单集无处零违规
        selected_ids = ["ep_1001", "ep_1002", "ep_1003", "ep_1014", "ep_1012"]
        outcome = self._manual_outcome(pool, selected_ids)
        # reserve 中 nova 的候选都是 tech_ai；窗口=4，序列前 4 槽含两个 tech_ai，零违规位置不存在
        plan = self._plan({"cr_nova_fm": 1, "cr_midnight_lab": 0, "cr_city_walk": 0})

        slots, decrements, reconciled, stats = apply_creator_floor_injection(
            outcome, plan, self.floor_policy, self.scatter_policy
        )

        nova_slots = [s for s in slots if s.creator_id == "cr_nova_fm"]
        self.assertEqual(len(nova_slots), 1)
        injected = next(s for s in slots if s.floor_source == "floor_injected")
        # 无零违规槽位时允许放宽，但必须显式记账，且选的是违规数最小的槽位
        self.assertGreaterEqual(injected.window_violation_count, 1)
        self.assertTrue(injected.floor_relaxed_window)
        self.assertEqual(stats["floor_injection_relaxed"], 1)
        self.assertGreaterEqual(stats["final_window_violations"], injected.window_violation_count)
        self.assertEqual(decrements, {"cr_nova_fm": 1})
        self.assertEqual(reconciled.effective_total_slots, 1)
        self.assertTrue(reconciled.conserved)

    def test_unmet_quota_is_not_forced_and_not_deducted(self) -> None:
        """无可用余池单集时名额落空：不强占槽位、不扣减账本，对账计划收敛到真实服务量。"""
        pool = self._fused_pool()
        selected_ids = [
            "ep_1001", "ep_1002", "ep_1003", "ep_1014",
            "ep_1012", "ep_1005", "ep_1009", "ep_1015",
        ]
        outcome = self._manual_outcome(pool, selected_ids)
        # cr_city_walk 的 ep_1008 在 reserve 中可注入；再虚构一个无候选的主播配额
        plan = self._plan({
            "cr_nova_fm": 1,
            "cr_midnight_lab": 1,
            "cr_city_walk": 1,
            "cr_ghost_studio": 1,
        })

        slots, decrements, reconciled, stats = apply_creator_floor_injection(
            outcome, plan, self.floor_policy, self.scatter_policy
        )

        # 幽灵主播无候选 -> 名额落空，绝不出现在最终序列与扣减账目中
        self.assertNotIn("cr_ghost_studio", {s.creator_id for s in slots})
        self.assertNotIn("cr_ghost_studio", decrements)
        self.assertEqual(stats["unmet_floor_slots"], 1)
        # 守恒：对账计划只保留真实落位的 3 个名额
        self.assertEqual(reconciled.allocations["cr_ghost_studio"], 0)
        self.assertEqual(reconciled.effective_total_slots, 3)
        self.assertEqual(sum(decrements.values()), 3)
        self.assertEqual(sum(1 for s in slots if s.is_floor_slot), 3)
        self.assertTrue(reconciled.conserved)

    def test_injection_is_idempotent_on_same_scatter_input(self) -> None:
        """同一 scatter 结果重跑注入：序列、来源、扣减完全一致，不产生重复扣减。"""
        scatter = self._run_scatter(feed_size=8)
        first = self.floor_svc.apply_floor_and_commit(scatter, commit_ledger=False)
        second = self.floor_svc.apply_floor_and_commit(scatter, commit_ledger=False)

        first_ids = [(s.episode_id, s.floor_source, s.is_floor_slot) for s in first.final_slots]
        second_ids = [(s.episode_id, s.floor_source, s.is_floor_slot) for s in second.final_slots]
        self.assertEqual(first_ids, second_ids)
        self.assertEqual(first.ledger_decrements, second.ledger_decrements)
        self.assertEqual(first.allocation_plan.allocations, second.allocation_plan.allocations)
        self.assertEqual(first.floor_slots_served, second.floor_slots_served)

    def test_service_outcome_carries_final_window_metrics(self) -> None:
        """排序入口返回的最终窗口指标必须与逐槽 window_violation_count 汇总一致。"""
        scatter = self._run_scatter(feed_size=8)
        outcome = self.floor_svc.apply_floor_and_commit(scatter, commit_ledger=False)

        slot_total = sum(s.window_violation_count for s in outcome.final_slots)
        relaxed_positions = sum(1 for s in outcome.final_slots if s.window_violation_count > 0)
        self.assertEqual(outcome.final_window_violations, slot_total)
        self.assertEqual(outcome.final_relaxed_steps, relaxed_positions)
        self.assertTrue(outcome.quota_conserved)
        # 守恒三角：服务量 == 扣减量 == 对账计划生效量
        self.assertEqual(
            outcome.floor_slots_served,
            sum(outcome.ledger_decrements.values()),
        )
        self.assertEqual(
            outcome.floor_slots_served,
            outcome.allocation_plan.effective_total_slots,
        )

    def test_floor_relaxed_flag_reflects_final_sequence_not_insertion_moment(self) -> None:
        """后续注入可能改变更前槽位的前驱窗口：放宽标记必须以全部插入完成后的最终序列重放为准。"""
        pool = self._fused_pool()
        # 让多个同题材（tech_ai）新星依次注入，后一次插入会联动改变前一次插入位置的窗口
        selected_ids = ["ep_1001", "ep_1003", "ep_1014", "ep_1012", "ep_1005", "ep_1009"]
        outcome = self._manual_outcome(pool, selected_ids)
        plan = self._plan({"cr_nova_fm": 2, "cr_midnight_lab": 1, "cr_city_walk": 1})

        slots, _decrements, _plan, stats = apply_creator_floor_injection(
            outcome, plan, self.floor_policy, self.scatter_policy
        )

        # 核心回归：每个注入槽的放宽标记与其最终违规计数严格一致
        for slot in slots:
            if slot.floor_source == "floor_injected":
                self.assertEqual(
                    slot.floor_relaxed_window,
                    slot.window_violation_count > 0,
                )
        # 统计口径同样以最终序列为准
        flagged = sum(1 for s in slots if s.floor_source == "floor_injected" and s.floor_relaxed_window)
        self.assertEqual(stats["floor_injection_relaxed"], flagged)
        slot_total = sum(s.window_violation_count for s in slots)
        self.assertEqual(stats["final_window_violations"], slot_total)


if __name__ == "__main__":
    unittest.main()
