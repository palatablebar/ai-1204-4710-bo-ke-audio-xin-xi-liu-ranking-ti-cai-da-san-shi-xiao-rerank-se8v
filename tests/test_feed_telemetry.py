"""M7 feed_telemetry 单元测试（策略版本追踪、乐观锁冲突、多阶段折损审计单与配额守恒核验）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from podcast_feed_rank.core.feed_store import FeedStore, OptimisticLockError
from podcast_feed_rank.feed_telemetry.service import FeedTelemetryService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
CATALOG_PATH = ROOT / "sample_data" / "podcast_catalog.json"


class TestFeedTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeedStore(Path(self._tmp.name) / "telemetry.sqlite3")
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)
        self.svc = FeedTelemetryService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pipeline_persists_audit_receipt_and_exposures(self) -> None:
        req = ListenerContextRequest("req_tel_01", "u_commute_01", 1763452800, "commute", feed_size=8)
        resp = self.svc.execute_feed_request(req, commit_state=True)
        self.assertEqual(len(resp.feed_items), 8)
        self.assertTrue(resp.audit_receipt.quota_conserved)
        self.assertTrue(resp.audit_receipt.version_lineage_consistent)

        receipts = self.svc.list_recent_receipts(limit=5)
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["receipt_id"], resp.audit_receipt.receipt_id)

        exposures = self.store.list_recent_exposures(listener_id="u_commute_01", limit=20)
        self.assertEqual(len(exposures), 8)

    def test_stage_attrition_funnel_records_expired_news_drop(self) -> None:
        req = ListenerContextRequest("req_tel_02", "u_commute_01", 1763452800, "commute", feed_size=8)
        resp = self.svc.execute_feed_request(req, commit_state=True)
        receipt = resp.audit_receipt
        self.assertEqual(receipt.expired_news_dropped, 1)
        self.assertIn("ep_1004", receipt.dropped_episode_reasons)
        stages = {st.stage_name: st for st in receipt.stage_attritions}
        self.assertEqual(stages["freshness_decay"].dropped_count, 1)
        self.assertEqual(stages["creator_floor"].output_count, 8)

    def test_policy_update_optimistic_lock_rejects_stale_version_trap26(self) -> None:
        """TRAP-26: 重排策略更新校验乐观锁版本号，拒绝陈旧提交覆盖新策略。"""
        v2 = self.svc.update_rerank_policy(
            new_policy_version="v2.1.0",
            overrides={"creator_floor": {"min_floor_slots": 3}},
            expected_lock_version=1,
        )
        self.assertEqual(v2.lock_version, 2)
        self.assertEqual(v2.policy_version, "v2.1.0")

        with self.assertRaises(OptimisticLockError):
            self.svc.update_rerank_policy(
                new_policy_version="v2.stale",
                overrides={"creator_floor": {"min_floor_slots": 1}},
                expected_lock_version=1,
            )

        active = self.svc.get_active_policy()
        self.assertEqual(active.policy_version, "v2.1.0")
        self.assertEqual(active.lock_version, 2)

    def test_policy_version_propagates_across_all_downstream_stages(self) -> None:
        self.svc.update_rerank_policy(
            new_policy_version="v3.0.0-propagated",
            overrides={
                "freshness": {"surge_boost": 0.4},
                "topic_scatter": {"rrf_weight_freshness": 0.45, "rrf_weight_relevance": 0.55},
                "creator_floor": {"floor_slot_ratio": 0.375, "min_floor_slots": 3},
            },
            expected_lock_version=1,
        )
        req = ListenerContextRequest("req_tel_03", "u_commute_01", 1763452800, "commute", feed_size=8)
        resp = self.svc.execute_feed_request(req, commit_state=True)
        self.assertEqual(resp.policy_version, "v3.0.0-propagated")
        self.assertEqual(resp.policy_lock_version, 2)
        self.assertTrue(resp.audit_receipt.version_lineage_consistent)
        self.assertEqual(resp.audit_receipt.floor_requested_slots, 3)

    def test_batch_execution_matches_single_execution_on_dry_run_trap53(self) -> None:
        """TRAP-53: 端到端管线单条与批量执行在 dry-run 模式下输出完全一致。"""
        reqs = [
            ListenerContextRequest("req_b1", "u_commute_01", 1763452800, "commute", feed_size=6),
            ListenerContextRequest("req_b2", "u_night_02", 1763453100, "sleep", feed_size=6),
        ]
        singles = [self.svc.execute_feed_request(r, commit_state=False) for r in reqs]
        batch = self.svc.execute_batch_requests(reqs, commit_state=False)

        for s_resp, b_resp in zip(singles, batch):
            self.assertEqual(
                [item["episode_id"] for item in s_resp.feed_items],
                [item["episode_id"] for item in b_resp.feed_items],
            )
            self.assertEqual(s_resp.audit_receipt.quota_allocations, b_resp.audit_receipt.quota_allocations)

    def test_summarize_receipt_reports_metrics(self) -> None:
        req = ListenerContextRequest("req_tel_04", "u_runner_03", 1763453400, "workout", feed_size=6)
        resp = self.svc.execute_feed_request(req, commit_state=False)
        summary = self.svc.summarize_receipt(resp.audit_receipt)
        self.assertEqual(summary["policy_version"], "v1.0.0")
        self.assertTrue(summary["quota_conserved"])
        self.assertTrue(summary["version_lineage_consistent"])


if __name__ == "__main__":
    unittest.main()
