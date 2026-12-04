"""M1 listener_context 单元测试（重点验证 TRAP-42 严格 Point-in-Time 防未来穿越）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest
from podcast_feed_rank.listener_context.service import ListenerContextService

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
CATALOG_PATH = ROOT / "sample_data" / "podcast_catalog.json"


class TestListenerContext(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "pit_test.sqlite3"
        self.store = FeedStore(self.db_path)
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)
        self.svc = ListenerContextService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pit_ignores_future_completion_logs_trap42(self) -> None:
        """TRAP-42: 插入或篡改请求时刻之后的未来收听记录，当前 PIT 特征必须完全不变。"""
        req = ListenerContextRequest(
            request_id="req_pit_01",
            listener_id="u_commute_01",
            request_ts=1763452800,
            scene="commute",
        )
        baseline = self.svc.build_profile(req)

        self.svc.append_completion_events(
            [
                {
                    "listener_id": "u_commute_01",
                    "episode_id": "ep_future_a",
                    "topic": "comedy_chat",
                    "creator_id": "cr_laugh_lane",
                    "event_ts": 1763452801,
                    "listened_sec": 1800,
                    "duration_sec": 1800,
                    "completed": True,
                    "scene": "commute",
                },
                {
                    "listener_id": "u_commute_01",
                    "episode_id": "ep_future_b",
                    "topic": "sports_talk",
                    "creator_id": "cr_run_club",
                    "event_ts": 1763900000,
                    "listened_sec": 2400,
                    "duration_sec": 2400,
                    "completed": True,
                    "scene": "commute",
                },
            ]
        )

        after_future_insert = self.svc.build_profile(req)
        self.assertEqual(baseline.historical_completion_rate, after_future_insert.historical_completion_rate)
        self.assertEqual(baseline.recency_weighted_completion, after_future_insert.recency_weighted_completion)
        self.assertEqual(baseline.topic_affinity, after_future_insert.topic_affinity)
        self.assertEqual(baseline.creator_affinity, after_future_insert.creator_affinity)
        self.assertEqual(baseline.pit_event_count, after_future_insert.pit_event_count)
        self.assertEqual(after_future_insert.future_events_ignored, 2)

    def test_pit_vs_naive_leaky_counterexample_trap42(self) -> None:
        """TRAP-42 反例对照：不做时间点截断的朴素聚合会受到未来记录污染。"""
        req = ListenerContextRequest(
            request_id="req_pit_02",
            listener_id="u_commute_01",
            request_ts=1763452800,
            scene="commute",
        )
        self.svc.append_completion_events(
            [
                {
                    "listener_id": "u_commute_01",
                    "episode_id": "ep_future_leak",
                    "topic": "comedy_chat",
                    "creator_id": "cr_laugh_lane",
                    "event_ts": 1763500000,
                    "listened_sec": 1800,
                    "duration_sec": 1800,
                    "completed": True,
                    "scene": "commute",
                }
            ]
        )
        pit_profile = self.svc.build_profile(req)
        naive_profile = self.svc.build_naive_leaky_profile_for_audit(req)
        self.assertGreater(naive_profile.pit_event_count, pit_profile.pit_event_count)
        self.assertGreater(
            naive_profile.topic_affinity["comedy_chat"],
            pit_profile.topic_affinity["comedy_chat"],
        )

    def test_exact_boundary_timestamp_is_included(self) -> None:
        """event_ts == request_ts 恰好等于请求时刻的历史记录应纳入当前特征。"""
        req_ts = 1763452800
        self.svc.append_completion_events(
            [
                {
                    "listener_id": "u_boundary",
                    "episode_id": "ep_exact_ts",
                    "topic": "science_lab",
                    "creator_id": "cr_midnight_lab",
                    "event_ts": req_ts,
                    "listened_sec": 2000,
                    "duration_sec": 2000,
                    "completed": True,
                    "scene": "focus",
                }
            ]
        )
        req = ListenerContextRequest(
            request_id="req_b_01",
            listener_id="u_boundary",
            request_ts=req_ts,
            scene="focus",
        )
        profile = self.svc.build_profile(req)
        self.assertFalse(profile.is_cold_start)
        self.assertEqual(profile.pit_event_count, 1)
        self.assertEqual(profile.latest_valid_event_ts, req_ts)

    def test_cold_start_listener_uses_scene_prior(self) -> None:
        req = ListenerContextRequest(
            request_id="req_cold_01",
            listener_id="u_brand_new_listener",
            request_ts=1763452800,
            scene="sleep",
            preferred_duration_sec=2800,
        )
        profile = self.svc.build_profile(req)
        self.assertTrue(profile.is_cold_start)
        self.assertEqual(profile.pit_event_count, 0)
        self.assertGreater(profile.topic_affinity["history_culture"], 0.15)
        self.assertEqual(profile.scene, "sleep")

    def test_recency_weighting_favors_recent_completion(self) -> None:
        base_ts = 1763452800
        self.svc.append_completion_events(
            [
                {
                    "listener_id": "u_recency",
                    "episode_id": "ep_old_fail",
                    "topic": "tech_ai",
                    "creator_id": "cr_silicon_pulse",
                    "event_ts": base_ts - 20 * 86400,
                    "listened_sec": 100,
                    "duration_sec": 2000,
                    "completed": False,
                    "scene": "commute",
                },
                {
                    "listener_id": "u_recency",
                    "episode_id": "ep_new_done",
                    "topic": "tech_ai",
                    "creator_id": "cr_silicon_pulse",
                    "event_ts": base_ts - 3600,
                    "listened_sec": 1980,
                    "duration_sec": 2000,
                    "completed": True,
                    "scene": "commute",
                },
            ]
        )
        req = ListenerContextRequest(
            request_id="req_rec_01",
            listener_id="u_recency",
            request_ts=base_ts,
            scene="commute",
        )
        profile = self.svc.build_profile(req)
        self.assertGreater(profile.recency_weighted_completion, 0.72)

    def test_batch_profile_building_matches_single(self) -> None:
        reqs = [
            ListenerContextRequest("r1", "u_commute_01", 1763452800, "commute"),
            ListenerContextRequest("r2", "u_night_02", 1763452800, "sleep"),
        ]
        batch = self.svc.build_batch_profiles(reqs)
        singles = [self.svc.build_profile(r) for r in reqs]
        self.assertEqual([p.to_dict() for p in batch], [p.to_dict() for p in singles])


if __name__ == "__main__":
    unittest.main()
