"""端到端集成测试：CLI、HTTP dispatch_request、脏数据降级、跨模块版本传播与全 TRAP 反例验证。"""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from podcast_feed_rank.cli import main as cli_main
from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.feed_telemetry.service import FeedTelemetryService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest
from podcast_feed_rank.server import dispatch_request

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
SAMPLE_DIR = ROOT / "sample_data"
CATALOG_PATH = SAMPLE_DIR / "podcast_catalog.json"


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "e2e_podcast.sqlite3"
        self.store = FeedStore(self.db_path)
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sqlite_wal_mode_enabled(self) -> None:
        self.assertEqual(self.store.get_journal_mode(), "wal")

    def test_cli_demo_and_quota_status_subcommands(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--db", str(self.db_path),
                    "--policy", str(POLICY_PATH),
                    "--sample-dir", str(SAMPLE_DIR),
                    "demo",
                ]
            )
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertEqual(demo_out["mode"], "demo")
        self.assertEqual(demo_out["initial_policy_version"], "v1.0.0")
        self.assertEqual(demo_out["updated_policy_version"], "v2.0.0-fresh-boost")
        self.assertTrue(demo_out["after_policy_audit"]["quota_conserved"])
        self.assertTrue(demo_out["after_policy_audit"]["version_lineage_consistent"])

        buf_quota = io.StringIO()
        with redirect_stdout(buf_quota):
            rc_q = cli_main(
                [
                    "--db", str(self.db_path),
                    "--policy", str(POLICY_PATH),
                    "--sample-dir", str(SAMPLE_DIR),
                    "quota-status",
                    "--limit", "3",
                ]
            )
        self.assertEqual(rc_q, 0)
        quota_out = json.loads(buf_quota.getvalue())
        self.assertEqual(quota_out["active_policy_version"], "v2.0.0-fresh-boost")
        self.assertGreaterEqual(len(quota_out["recent_receipts"]), 1)

    def test_cli_degraded_handles_dirty_data_safely(self) -> None:
        """端到端覆盖 TRAP-23/24/26/31/42/44/50 脏数据降级演练。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--db", str(self.db_path),
                    "--policy", str(POLICY_PATH),
                    "--sample-dir", str(SAMPLE_DIR),
                    "degraded",
                ]
            )
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        receipt = out["audit_receipt"]
        self.assertTrue(out["stale_lock_rejected"])
        self.assertGreaterEqual(receipt["future_events_ignored"], 2)
        self.assertGreaterEqual(receipt["expired_news_dropped"], 1)
        self.assertGreaterEqual(receipt["ood_rejected_dropped"], 2)
        self.assertGreaterEqual(receipt["clock_skew_episodes"], 1)
        self.assertTrue(receipt["quota_conserved"])
        for item in out["feed_items"]:
            self.assertTrue(math.isfinite(item["rrf_score"]))
            self.assertTrue(math.isfinite(item["calibrated_prob"]))
            self.assertNotIn(item["episode_id"], {"ep_1004", "ep_dirty_ood_noise", "ep_dirty_extreme_neg"})

    def test_http_dispatch_routes_and_optimistic_lock_conflict(self) -> None:
        code_h, health = dispatch_request("GET", "/healthz", None, self.store)
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"], "wal")

        code_r, routes = dispatch_request("GET", "/routes", None, self.store)
        self.assertEqual(code_r, 200)
        self.assertGreaterEqual(len(routes["routes"]), 8)

        code_rank, ranked = dispatch_request(
            "POST",
            "/api/feed/rank",
            {
                "request_id": "req_http_01",
                "listener_id": "u_commute_01",
                "request_ts": 1763452800,
                "scene": "commute",
                "feed_size": 8,
            },
            self.store,
        )
        self.assertEqual(code_rank, 200)
        self.assertEqual(ranked["feed_count"], 8)
        self.assertTrue(ranked["audit_receipt"]["quota_conserved"])

        code_upd, upd_res = dispatch_request(
            "POST",
            "/api/policy/update",
            {
                "new_policy_version": "v2.http.1",
                "expected_lock_version": 1,
                "overrides": {"creator_floor": {"min_floor_slots": 3}},
            },
            self.store,
        )
        self.assertEqual(code_upd, 200)
        self.assertEqual(upd_res["lock_version"], 2)

        # 陈旧版本号触发 HTTP 409 Conflict
        code_conflict, err = dispatch_request(
            "POST",
            "/api/policy/update",
            {
                "new_policy_version": "v2.http.stale",
                "expected_lock_version": 1,
                "overrides": {},
            },
            self.store,
        )
        self.assertEqual(code_conflict, 409)
        self.assertEqual(err["code"], "optimistic_lock_conflict")

    def test_http_dispatch_batch_and_quota_refill(self) -> None:
        code_q, quotas = dispatch_request("GET", "/api/quotas", None, self.store)
        self.assertEqual(code_q, 200)
        nova = next(q for q in quotas["quotas"] if q["creator_id"] == "cr_nova_fm")

        code_ref, ref_res = dispatch_request(
            "POST",
            "/api/quotas/refill",
            {
                "creator_id": "cr_nova_fm",
                "delta_impressions": 12,
                "expected_version": nova["version"],
            },
            self.store,
        )
        self.assertEqual(code_ref, 200)
        self.assertEqual(ref_res["remaining_impressions"], nova["remaining_impressions"] + 12)
        self.assertEqual(ref_res["version"], nova["version"] + 1)

        code_batch, batch_res = dispatch_request(
            "POST",
            "/api/feed/rank-batch",
            {
                "commit_state": True,
                "requests": [
                    {"request_id": "hb1", "listener_id": "u_commute_01", "request_ts": 1763452800, "feed_size": 6},
                    {"request_id": "hb2", "listener_id": "u_night_02", "request_ts": 1763453100, "feed_size": 6},
                ],
            },
            self.store,
        )
        self.assertEqual(code_batch, 200)
        self.assertEqual(batch_res["count"], 2)

        code_rec, receipts = dispatch_request("GET", "/api/telemetry/receipts?limit=5", None, self.store)
        self.assertEqual(code_rec, 200)
        self.assertGreaterEqual(receipts["count"], 2)

    def test_cross_module_scale_invariance_end_to_end(self) -> None:
        telemetry = FeedTelemetryService(self.store)
        req = ListenerContextRequest("req_scale", "u_commute_01", 1763452800, "commute", feed_size=8)
        base = telemetry.execute_feed_request(req, commit_state=False, relevance_scale=1.0, freshness_scale=1.0)
        rescaled = telemetry.execute_feed_request(req, commit_state=False, relevance_scale=1.0, freshness_scale=500.0)
        self.assertEqual(
            [item["episode_id"] for item in base.feed_items],
            [item["episode_id"] for item in rescaled.feed_items],
        )

    def test_cli_update_policy_and_rank_subcommands(self) -> None:
        buf_u = io.StringIO()
        with redirect_stdout(buf_u):
            rc_u = cli_main(
                [
                    "--db", str(self.db_path),
                    "--policy", str(POLICY_PATH),
                    "--sample-dir", str(SAMPLE_DIR),
                    "update-policy",
                    "--new-version", "v1.5.cli",
                    "--expected-version", "1",
                    "--overrides-json", '{"freshness": {"surge_boost": 0.35}}',
                ]
            )
        self.assertEqual(rc_u, 0)
        self.assertEqual(json.loads(buf_u.getvalue())["policy_version"], "v1.5.cli")

        buf_r = io.StringIO()
        with redirect_stdout(buf_r):
            rc_r = cli_main(
                [
                    "--db", str(self.db_path),
                    "--policy", str(POLICY_PATH),
                    "--sample-dir", str(SAMPLE_DIR),
                    "rank",
                    "--listener-id", "u_commute_01",
                    "--feed-size", "6",
                ]
            )
        self.assertEqual(rc_r, 0)
        rank_out = json.loads(buf_r.getvalue())
        self.assertEqual(rank_out["policy_version"], "v1.5.cli")
        self.assertEqual(rank_out["feed_count"], 6)


if __name__ == "__main__":
    unittest.main()
