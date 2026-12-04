"""M6 creator_floor 单元测试（验证 TRAP-24 最大余额法配额守恒与 TRAP-26 乐观锁防陈旧覆盖）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from podcast_feed_rank.core.feed_store import FeedStore, OptimisticLockError
from podcast_feed_rank.creator_floor.service import CreatorFloorService
from podcast_feed_rank.freshness_decay.contracts import PodcastEpisode
from podcast_feed_rank.freshness_decay.service import FreshnessDecayService
from podcast_feed_rank.ips_ctr_model.service import IpsCtrModelService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest
from podcast_feed_rank.listener_context.service import ListenerContextService
from podcast_feed_rank.prob_calibrator.service import ProbCalibratorService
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


if __name__ == "__main__":
    unittest.main()
