"""M5 topic_scatter 单元测试（验证 TRAP-50 RRF 缩放不变融合与滑窗 MMR 题材/主播打散）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.freshness_decay.contracts import PodcastEpisode
from podcast_feed_rank.freshness_decay.service import FreshnessDecayService
from podcast_feed_rank.ips_ctr_model.service import IpsCtrModelService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest
from podcast_feed_rank.listener_context.service import ListenerContextService
from podcast_feed_rank.prob_calibrator.service import ProbCalibratorService
from podcast_feed_rank.topic_scatter.mmr_rrf_reranker import (
    evaluate_sequence_windows,
    window_violation_count_at,
)
from podcast_feed_rank.topic_scatter.service import TopicScatterService

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
CATALOG_PATH = ROOT / "sample_data" / "podcast_catalog.json"


class TestTopicScatter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeedStore(Path(self._tmp.name) / "scatter.sqlite3")
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)
        self.listener_svc = ListenerContextService(self.store)
        self.fresh_svc = FreshnessDecayService(self.store)
        self.ips_svc = IpsCtrModelService(self.store)
        self.calib_svc = ProbCalibratorService(self.store)
        self.scatter_svc = TopicScatterService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_calibrated_pool(self, episodes: list[PodcastEpisode] | None = None):
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_sc", "u_commute_01", req_ts, "commute")
        )
        eps = episodes or [PodcastEpisode.from_dict(d) for d in self.store.list_all_episodes()]
        fresh = self.fresh_svc.evaluate_candidates(eps, req_ts)
        ranked = self.ips_svc.score_single(profile, fresh.kept)
        return self.calib_svc.calibrate_ranking(ranked).kept

    def test_rrf_fusion_scale_invariance_trap50(self) -> None:
        """TRAP-50: 对相关性或时效一路分数乘以任意正缩放系数（如 ×1000 或 ×0.001），RRF 融合排序完全不变。"""
        calibrated = self._build_calibrated_pool()
        base = self.scatter_svc.fuse_only(calibrated, relevance_scale=1.0, freshness_scale=1.0)
        scaled_fresh = self.scatter_svc.fuse_only(calibrated, relevance_scale=1.0, freshness_scale=1000.0)
        scaled_rel = self.scatter_svc.fuse_only(calibrated, relevance_scale=0.001, freshness_scale=1.0)

        base_order = [item.episode_id for item in base]
        self.assertEqual(base_order, [item.episode_id for item in scaled_fresh])
        self.assertEqual(base_order, [item.episode_id for item in scaled_rel])
        for a, b in zip(base, scaled_fresh):
            self.assertAlmostEqual(a.rrf_score, b.rrf_score, places=12)

    def test_naive_linear_fusion_breaks_under_rescaling_trap50(self) -> None:
        """TRAP-50 反例对照：朴素线性加权在一路通道放大 1000 倍时排序发生翻转，而 RRF 保持稳定。"""
        calibrated = self._build_calibrated_pool()
        linear_base = [eid for eid, _ in self.scatter_svc.naive_linear_counterexample(calibrated, 1.0, 1.0)]
        linear_scaled = [eid for eid, _ in self.scatter_svc.naive_linear_counterexample(calibrated, 1.0, 1000.0)]
        self.assertNotEqual(linear_base, linear_scaled)

        rrf_base = [c.episode_id for c in self.scatter_svc.fuse_only(calibrated, relevance_scale=1.0, freshness_scale=1.0)]
        rrf_scaled = [c.episode_id for c in self.scatter_svc.fuse_only(calibrated, relevance_scale=1.0, freshness_scale=1000.0)]
        self.assertEqual(rrf_base, rrf_scaled)

    def test_sliding_window_enforces_topic_and_creator_scatter(self) -> None:
        calibrated = self._build_calibrated_pool()
        policy = self.scatter_svc.load_policy()
        outcome = self.scatter_svc.rerank_candidates(calibrated, feed_size=6, policy=policy)
        self.assertEqual(len(outcome.selected), 6)
        self.assertEqual(outcome.relaxed_steps, 0)

        win = policy.window_size
        for start in range(0, len(outcome.selected) - win + 1):
            chunk = outcome.selected[start : start + win]
            topics = [item.fused.topic for item in chunk]
            creators = [item.fused.creator_id for item in chunk]
            self.assertEqual(len(topics), len(set(topics)))
            self.assertEqual(len(creators), len(set(creators)))

    def test_homogeneous_pool_relaxes_gracefully_without_crashing(self) -> None:
        req_ts = 1763452800
        same_topic_eps = [
            PodcastEpisode(
                f"ep_same_{i}", f"Same {i}", "cr_same", "established", "tech_ai",
                ("ai", "ml"), req_ts - i * 1200, 2000, False, 33.0, i + 1, 0.14, 0.74,
            )
            for i in range(4)
        ]
        calibrated = self._build_calibrated_pool(same_topic_eps)
        outcome = self.scatter_svc.rerank_candidates(calibrated, feed_size=4)
        self.assertEqual(len(outcome.selected), 4)
        self.assertGreater(outcome.relaxed_steps, 0)
        self.assertTrue(any(item.constraint_relaxed for item in outcome.selected[1:]))

    def test_reserve_pool_is_disjoint_from_selected(self) -> None:
        calibrated = self._build_calibrated_pool()
        outcome = self.scatter_svc.rerank_candidates(calibrated, feed_size=6)
        selected_ids = {item.episode_id for item in outcome.selected}
        reserve_ids = {item.episode_id for item in outcome.reserve_pool}
        self.assertFalse(selected_ids & reserve_ids)
        self.assertEqual(len(selected_ids) + len(reserve_ids), len(calibrated))

    def test_rerank_invalid_negative_scale_raises(self) -> None:
        calibrated = self._build_calibrated_pool()
        with self.assertRaises(ValueError):
            self.scatter_svc.rerank_candidates(calibrated, feed_size=5, freshness_scale=0.0)

    def test_window_violation_count_at_detects_topic_and_creator_clash(self) -> None:
        """窗口核验工具对题材/作者撞窗给出与 M5 硬约束同口径的违规计数。"""
        policy = self.scatter_svc.load_policy()
        fused = {item.episode_id: item for item in self.scatter_svc.fuse_only(self._build_calibrated_pool())}
        # ep_1001 与 ep_1002 同为 cr_silicon_pulse/tech_ai
        preceding = [fused["ep_1001"]]
        clash = window_violation_count_at(fused["ep_1002"], preceding, policy)
        # 同题材 + 同作者各计一次违规
        self.assertGreaterEqual(clash, 2)
        # 异题材异作者零违规
        safe = window_violation_count_at(fused["ep_1007"], preceding, policy)
        self.assertEqual(safe, 0)
        # 空前驱不违规
        self.assertEqual(window_violation_count_at(fused["ep_1001"], [], policy), 0)

    def test_evaluate_sequence_windows_replays_full_sequence(self) -> None:
        """全序列重放返回的放宽步数与违规插槽数可量化同质序列的打散破坏程度。"""
        policy = self.scatter_svc.load_policy()
        fused = {item.episode_id: item for item in self.scatter_svc.fuse_only(self._build_calibrated_pool())}
        # 干净序列：题材/作者在窗口内互不重复
        clean = [fused[eid] for eid in ["ep_1001", "ep_1007", "ep_1014", "ep_1012", "ep_1005"]]
        relaxed, violations = evaluate_sequence_windows(clean, policy)
        self.assertEqual(relaxed, 0)
        self.assertEqual(violations, 0)

        # 污染序列：连续同作者同题材单集必然触发违规
        polluted = [fused[eid] for eid in ["ep_1001", "ep_1002", "ep_1007", "ep_1013", "ep_1012"]]
        relaxed_p, violations_p = evaluate_sequence_windows(polluted, policy)
        self.assertGreater(relaxed_p, 0)
        self.assertGreater(violations_p, 0)
        self.assertLessEqual(relaxed_p, violations_p)


if __name__ == "__main__":
    unittest.main()
