"""M3 ips_ctr_model 单元测试（验证 TRAP-31 极端 Logits 数值稳定、TRAP-50 IPS 去偏与 TRAP-53 批不变性）。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.freshness_decay.contracts import PodcastEpisode
from podcast_feed_rank.freshness_decay.service import FreshnessDecayService
from podcast_feed_rank.ips_ctr_model.contracts import IpsRankBatchItem
from podcast_feed_rank.ips_ctr_model.service import IpsCtrModelService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest
from podcast_feed_rank.listener_context.service import ListenerContextService

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
CATALOG_PATH = ROOT / "sample_data" / "podcast_catalog.json"


class TestIpsCtrModel(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeedStore(Path(self._tmp.name) / "ips.sqlite3")
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)
        self.listener_svc = ListenerContextService(self.store)
        self.fresh_svc = FreshnessDecayService(self.store)
        self.ips_svc = IpsCtrModelService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extreme_logits_softmax_logsumexp_stability_trap31(self) -> None:
        """TRAP-31: 极端 Logits ±300 / ±500 经 Softmax 与 LogSumExp 输出全部有限无 NaN/Inf。"""
        extreme_sets = [
            [300.0, 299.0, -300.0],
            [-300.0, -301.0, -305.0],
            [500.0, 0.0, -500.0],
            [-300.0, -300.0],
        ]
        for logits in extreme_sets:
            weights, lse = self.ips_svc.compute_stable_softmax(logits)
            self.assertTrue(math.isfinite(lse))
            self.assertTrue(all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in weights))
            self.assertAlmostEqual(sum(weights), 1.0, places=9)
        self.assertEqual(self.ips_svc.compute_stable_sigmoid(300.0), 1.0)
        self.assertTrue(math.isfinite(self.ips_svc.compute_stable_sigmoid(-300.0)))

    def test_extreme_logit_episodes_end_to_end_scoring_trap31(self) -> None:
        """TRAP-31: 候选单集携带 ±300 极端 Logit 偏置时精排不崩且概率与权重全有限。"""
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_ext", "u_commute_01", req_ts, "commute")
        )
        ep_pos = PodcastEpisode(
            "ep_pos", "Pos", "c1", "established", "tech_ai", ("a",), req_ts - 600,
            2000, False, 33.0, 2, 0.14, 0.75, base_logit_offset=300.0,
        )
        ep_neg = PodcastEpisode(
            "ep_neg", "Neg", "c2", "established", "tech_ai", ("a",), req_ts - 600,
            2000, False, 33.0, 2, 0.14, 0.75, base_logit_offset=-300.0,
        )
        fresh_out = self.fresh_svc.evaluate_candidates([ep_pos, ep_neg], req_ts)
        result = self.ips_svc.score_single(profile, fresh_out.kept)
        self.assertTrue(math.isfinite(result.logsumexp_value))
        for cand in result.candidates:
            self.assertTrue(math.isfinite(cand.raw_logit))
            self.assertTrue(math.isfinite(cand.raw_completion_prob))
            self.assertTrue(math.isfinite(cand.softmax_weight))
        self.assertEqual(result.candidates[0].episode_id, "ep_pos")

    def test_ips_debiasing_lifts_low_position_organic_hit_trap50(self) -> None:
        """TRAP-50: 相同低位点击下，IPS 逆概率去偏相比未去偏模型显著提升低曝光坑位单集得分。"""
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_ips", "u_commute_01", req_ts, "commute")
        )
        top_slot_ep = PodcastEpisode(
            "ep_pos1", "TopSlot", "c1", "established", "tech_ai", ("a",), req_ts - 3600,
            2100, False, 34.0, logged_position=1, logged_ctr=0.14, logged_completion=0.68,
        )
        deep_slot_ep = PodcastEpisode(
            "ep_pos9", "DeepSlot", "c2", "established", "tech_ai", ("a",), req_ts - 3600,
            2100, False, 34.0, logged_position=9, logged_ctr=0.12, logged_completion=0.68,
        )
        fresh = self.fresh_svc.evaluate_candidates([top_slot_ep, deep_slot_ep], req_ts)

        debiased = self.ips_svc.score_single(profile, fresh.kept, use_ips_debiasing=True)
        biased = self.ips_svc.score_single(profile, fresh.kept, use_ips_debiasing=False)

        self.assertEqual(biased.candidates[0].episode_id, "ep_pos1")
        self.assertEqual(debiased.candidates[0].episode_id, "ep_pos9")
        deep_cand = next(c for c in debiased.candidates if c.episode_id == "ep_pos9")
        self.assertGreater(deep_cand.ips_weight, 4.0)

    def test_batch_invariance_matches_single_request_exact_trap53(self) -> None:
        """TRAP-53: 单条听众请求与批量拼批推理输出的评分、Softmax权重与排序逐项一致。"""
        req_ts = 1763452800
        reqs = [
            ListenerContextRequest("req_a", "u_commute_01", req_ts, "commute"),
            ListenerContextRequest("req_b", "u_night_02", req_ts, "sleep"),
            ListenerContextRequest("req_c", "u_runner_03", req_ts, "workout"),
        ]
        all_eps = [PodcastEpisode.from_dict(d) for d in self.store.list_all_episodes()]
        fresh_a = self.fresh_svc.evaluate_candidates(all_eps, req_ts)
        fresh_b = self.fresh_svc.evaluate_candidates(all_eps[:10], req_ts)
        fresh_c = self.fresh_svc.evaluate_candidates(all_eps[3:], req_ts)
        fresh_list = [fresh_a, fresh_b, fresh_c]
        profiles = [self.listener_svc.build_profile(r) for r in reqs]

        singles = [
            self.ips_svc.score_single(prof, fr.kept)
            for prof, fr in zip(profiles, fresh_list)
        ]
        batch = self.ips_svc.score_batch(
            [IpsRankBatchItem(prof, fr.kept) for prof, fr in zip(profiles, fresh_list)]
        )

        self.assertEqual(len(batch), len(singles))
        for single_res, batch_res in zip(singles, batch):
            self.assertEqual(single_res.ordered_episode_ids(), batch_res.ordered_episode_ids())
            self.assertEqual(single_res.logsumexp_value, batch_res.logsumexp_value)
            for s_cand, b_cand in zip(single_res.candidates, batch_res.candidates):
                self.assertEqual(s_cand.raw_logit, b_cand.raw_logit)
                self.assertEqual(s_cand.raw_completion_prob, b_cand.raw_completion_prob)
                self.assertEqual(s_cand.softmax_weight, b_cand.softmax_weight)

    def test_candidate_input_permutation_invariance_trap53(self) -> None:
        """TRAP-53: 打乱同一请求候选列表的输入顺序，输出评分与排序仍严格逐项一致。"""
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_perm", "u_commute_01", req_ts, "commute")
        )
        all_eps = [PodcastEpisode.from_dict(d) for d in self.store.list_all_episodes()]
        fresh_fwd = self.fresh_svc.evaluate_candidates(all_eps, req_ts)
        fresh_rev = self.fresh_svc.evaluate_candidates(list(reversed(all_eps)), req_ts)

        res_fwd = self.ips_svc.score_single(profile, fresh_fwd.kept)
        res_rev = self.ips_svc.score_single(profile, fresh_rev.kept)
        self.assertEqual(res_fwd.ordered_episode_ids(), res_rev.ordered_episode_ids())
        self.assertEqual(res_fwd.logsumexp_value, res_rev.logsumexp_value)

    def test_propensity_floor_clips_very_deep_positions(self) -> None:
        policy = self.ips_svc.load_policy()
        prop_deep = policy.propensity_for_position(100)
        self.assertGreaterEqual(prop_deep, policy.propensity_floor)
        self.assertAlmostEqual(prop_deep, policy.propensity_floor, places=6)


if __name__ == "__main__":
    unittest.main()
