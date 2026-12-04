"""M7 feed_telemetry 单元测试（策略版本追踪、乐观锁冲突、多阶段折损审计单与配额守恒核验）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from podcast_feed_rank.core.feed_store import FeedStore, OptimisticLockError
from podcast_feed_rank.feed_telemetry.service import FeedTelemetryService
from podcast_feed_rank.freshness_decay.contracts import PodcastEpisode
from podcast_feed_rank.freshness_decay.service import FreshnessDecayService
from podcast_feed_rank.ips_ctr_model.service import IpsCtrModelService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest
from podcast_feed_rank.listener_context.service import ListenerContextService
from podcast_feed_rank.prob_calibrator.service import ProbCalibratorService
from podcast_feed_rank.topic_scatter.mmr_rrf_reranker import evaluate_sequence_windows
from podcast_feed_rank.topic_scatter.service import TopicScatterService

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
CATALOG_PATH = ROOT / "sample_data" / "podcast_catalog.json"


class TestFeedTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeedStore(Path(self._tmp.name) / "telemetry.sqlite3")
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)
        self.svc = FeedTelemetryService(self.store)
        self.scatter_svc = TopicScatterService(self.store)
        self.listener_svc = ListenerContextService(self.store)
        self.fresh_svc = FreshnessDecayService(self.store)
        self.ips_svc = IpsCtrModelService(self.store)
        self.calib_svc = ProbCalibratorService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _fused_by_episode(self):
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_tel_pool", "u_commute_01", req_ts, "commute")
        )
        eps = [PodcastEpisode.from_dict(d) for d in self.store.list_all_episodes()]
        fresh = self.fresh_svc.evaluate_candidates(eps, req_ts)
        ranked = self.ips_svc.score_single(profile, fresh.kept)
        calib = self.calib_svc.calibrate_ranking(ranked)
        return {item.episode_id: item for item in self.scatter_svc.fuse_only(calib.kept)}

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

    def test_receipt_relaxed_count_matches_actual_final_sequence(self) -> None:
        """回执放宽计数必须由保量插入后的实际序列重放得到，而非沿用 M5 旧放宽计数。"""
        req = ListenerContextRequest("req_tel_win", "u_commute_01", 1763452800, "commute", feed_size=8)
        resp = self.svc.execute_feed_request(req, commit_state=False)
        receipt = resp.audit_receipt
        scatter_policy = self.scatter_svc.load_policy()

        slot_violation_sum = sum(item["window_violation_count"] for item in resp.feed_items)
        relaxed_positions = sum(
            1 for item in resp.feed_items if item["window_violation_count"] > 0
        )

        # 独立重建最终 FusedCandidate 序列，用 M5 窗口工具重放交叉验证口径一致
        fused_by_id = self._fused_by_episode()
        final_sequence = [fused_by_id[item["episode_id"]] for item in resp.feed_items]
        replayed_relaxed, replayed_violations = evaluate_sequence_windows(
            final_sequence, scatter_policy
        )

        self.assertEqual(replayed_relaxed, relaxed_positions)
        self.assertEqual(replayed_violations, slot_violation_sum)
        self.assertEqual(receipt.final_relaxed_steps, replayed_relaxed)
        self.assertEqual(receipt.final_window_violation_slots, replayed_violations)
        # 旧放宽计数入口（scatter_relaxed_steps）已与插入后的实际序列对齐
        self.assertEqual(receipt.scatter_relaxed_steps, receipt.final_relaxed_steps)

    def test_receipt_quota_conservation_holds_through_rank_entrypoint(self) -> None:
        """经排序入口验收：服务量、账本扣减、对账计划三方守恒，乐观锁版本递增且不重复扣减。"""
        before = {
            r.creator_id: (r.remaining_impressions, r.version)
            for r in self.svc._floor_svc.get_quota_snapshot()
        }
        req = ListenerContextRequest("req_tel_consv", "u_commute_01", 1763452800, "commute", feed_size=8)
        resp = self.svc.execute_feed_request(req, commit_state=True)
        receipt = resp.audit_receipt

        # 守恒三角
        served = receipt.floor_served_slots
        self.assertEqual(served, sum(receipt.ledger_decrements.values()))
        self.assertEqual(served, sum(receipt.quota_allocations.values()))
        self.assertEqual(served, receipt.floor_effective_slots)
        self.assertTrue(receipt.quota_conserved)

        # 账本实际扣减与乐观锁版本
        after = {
            r.creator_id: (r.remaining_impressions, r.version)
            for r in self.svc._floor_svc.get_quota_snapshot()
        }
        for cid, dec in receipt.ledger_decrements.items():
            self.assertEqual(after[cid][0], before[cid][0] - dec)
            self.assertEqual(after[cid][1], before[cid][1] + 1)

        # 曝光落库条数与最终序列长度一致，且 floor 标记与回执服务量一致
        exposures = self.store.list_recent_exposures(listener_id="u_commute_01", limit=20)
        self.assertEqual(len(exposures), 8)
        self.assertEqual(sum(1 for e in exposures if e["is_floor_slot"]), served)

        # 同请求 dry-run 再跑一次：不产生额外扣减，序列与首次一致
        rerun = self.svc.execute_feed_request(req, commit_state=False)
        self.assertEqual(
            [item["episode_id"] for item in rerun.feed_items],
            [item["episode_id"] for item in resp.feed_items],
        )
        after_rerun = {
            r.creator_id: (r.remaining_impressions, r.version)
            for r in self.svc._floor_svc.get_quota_snapshot()
        }
        self.assertEqual(after, after_rerun)

    def test_floor_injected_slots_carry_window_metrics_in_feed_items(self) -> None:
        """排序入口返回的每个 feed item 都带窗口违规计数与注入放宽标记，审计可直接核验。"""
        req = ListenerContextRequest("req_tel_marks", "u_night_02", 1763453100, "sleep", feed_size=6)
        resp = self.svc.execute_feed_request(req, commit_state=False)
        for item in resp.feed_items:
            self.assertGreaterEqual(item["window_violation_count"], 0)
            self.assertIn("floor_relaxed_window", item)
            if item["floor_source"] == "floor_injected":
                # 放宽标记必须与违规计数一致：零违规不得标记放宽
                self.assertEqual(
                    item["floor_relaxed_window"],
                    item["window_violation_count"] > 0,
                )
        # 回执注入放宽数不超过注入总数
        receipt = resp.audit_receipt
        self.assertLessEqual(
            receipt.floor_injection_relaxed,
            receipt.floor_injected_count,
        )


if __name__ == "__main__":
    unittest.main()
