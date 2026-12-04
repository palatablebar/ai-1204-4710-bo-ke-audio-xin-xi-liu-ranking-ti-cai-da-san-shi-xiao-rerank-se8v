"""M2 freshness_decay 单元测试（重点验证 TRAP-23 半开时间窗 [start, end) 精确划分）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.freshness_decay.contracts import DecayWindow, PodcastEpisode
from podcast_feed_rank.freshness_decay.decay_window import (
    match_half_open_window,
    validate_half_open_windows,
)
from podcast_feed_rank.freshness_decay.service import FreshnessDecayService

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
CATALOG_PATH = ROOT / "sample_data" / "podcast_catalog.json"


def _make_episode(
    episode_id: str,
    publish_ts: int,
    topic: str = "tech_ai",
    is_news: bool = False,
) -> PodcastEpisode:
    return PodcastEpisode(
        episode_id=episode_id,
        title=f"Episode {episode_id}",
        creator_id="cr_test",
        creator_tier="established",
        topic=topic,
        subtopics=("audio",),
        publish_ts=publish_ts,
        duration_sec=1800,
        is_news=is_news,
        audio_snr_db=33.0,
        logged_position=3,
        logged_ctr=0.12,
        logged_completion=0.70,
    )


class TestFreshnessDecay(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeedStore(Path(self._tmp.name) / "freshness.sqlite3")
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)
        self.svc = FreshnessDecayService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_half_open_window_exact_boundaries_trap23(self) -> None:
        """TRAP-23: 相邻半开时间窗 [start, end) 在 0/2/12/48/168/720 小时精确边界不重复不遗漏。"""
        policy = self.svc.load_policy()
        expected_pairs = [
            (0.0, "breaking_hot"),
            (1.9999, "breaking_hot"),
            (2.0, "same_day"),
            (12.0, "two_day"),
            (48.0, "weekly"),
            (168.0, "monthly"),
            (720.0, "evergreen_archive"),
            (1500.0, "evergreen_archive"),
        ]
        for age_h, expected_label in expected_pairs:
            win = match_half_open_window(age_h, policy.windows)
            self.assertEqual(win.label, expected_label)
            matches = [w for w in policy.windows if w.contains(age_h)]
            self.assertEqual(len(matches), 1)

    def test_rejects_overlapping_or_gapped_windows_trap23(self) -> None:
        """TRAP-23: 若窗口配置存在重叠或缝隙，校验器必须立即拒绝。"""
        gapped = (
            DecayWindow("w1", 0.0, 2.0, 1.0),
            DecayWindow("w2", 2.5, None, 0.5),
        )
        with self.assertRaises(ValueError):
            validate_half_open_windows(gapped)

        overlapped = (
            DecayWindow("w1", 0.0, 4.0, 1.0),
            DecayWindow("w2", 3.0, None, 0.5),
        )
        with self.assertRaises(ValueError):
            validate_half_open_windows(overlapped)

    def test_expired_news_filtered_while_evergreen_kept(self) -> None:
        req_ts = 1763452800
        old_news = _make_episode("ep_old_news", req_ts - 40 * 3600, topic="news_brief", is_news=True)
        fresh_news = _make_episode("ep_fresh_news", req_ts - 5 * 3600, topic="news_brief", is_news=True)
        old_history = _make_episode("ep_old_hist", req_ts - 200 * 3600, topic="history_culture", is_news=False)

        outcome = self.svc.evaluate_candidates([old_news, fresh_news, old_history], req_ts)
        kept_ids = {item.episode.episode_id for item in outcome.kept}
        dropped_ids = {item.episode.episode_id for item in outcome.dropped}
        self.assertEqual(kept_ids, {"ep_fresh_news", "ep_old_hist"})
        self.assertEqual(dropped_ids, {"ep_old_news"})

    def test_breaking_topic_surge_boost_applies_in_window(self) -> None:
        req_ts = 1763452800
        surge_ep = _make_episode("ep_surge", req_ts - 1800, topic="tech_ai")
        non_surge_ep = _make_episode("ep_plain", req_ts - 1800, topic="comedy_chat")
        outcome = self.svc.evaluate_candidates([surge_ep, non_surge_ep], req_ts)
        by_id = {item.episode.episode_id: item for item in outcome.kept}
        self.assertGreater(by_id["ep_surge"].surge_multiplier, 1.0)
        self.assertEqual(by_id["ep_plain"].surge_multiplier, 1.0)
        self.assertGreater(by_id["ep_surge"].freshness_score, by_id["ep_plain"].freshness_score)

    def test_clock_skew_future_publish_ts_clamped_safely(self) -> None:
        req_ts = 1763452800
        skew_ep = _make_episode("ep_skew", req_ts + 7200, topic="urban_life")
        outcome = self.svc.evaluate_candidates([skew_ep], req_ts)
        self.assertEqual(outcome.clock_skew_count, 1)
        self.assertEqual(outcome.kept[0].age_hours, 0.0)
        self.assertTrue(outcome.kept[0].clock_skew_clamped)
        self.assertEqual(outcome.kept[0].window_label, "breaking_hot")

    def test_policy_update_propagates_news_expiry_threshold(self) -> None:
        req_ts = 1763452800
        mid_news = _make_episode("ep_mid_news", req_ts - 24 * 3600, topic="news_brief", is_news=True)
        before = self.svc.evaluate_candidates([mid_news], req_ts)
        self.assertEqual(len(before.kept), 1)

        self.store.update_policy(
            policy_id="podcast_feed_default",
            new_policy_version="v2.tight-news",
            overrides={"freshness": {"news_expiry_hours": 18.0}},
            expected_lock_version=1,
        )
        after = self.svc.evaluate_candidates([mid_news], req_ts)
        self.assertEqual(after.policy_version, "v2.tight-news")
        self.assertEqual(len(after.dropped), 1)


if __name__ == "__main__":
    unittest.main()
