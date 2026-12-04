"""M4 prob_calibrator 单元测试（验证 TRAP-44 温度缩放/保序校准降低 ECE 及 OOD 异常拒推标记）。"""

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
from podcast_feed_rank.prob_calibrator.contracts import CalibrationSample
from podcast_feed_rank.prob_calibrator.service import ProbCalibratorService
from podcast_feed_rank.prob_calibrator.temp_isotonic import (
    apply_temperature_scaling,
    compute_ece,
    fit_isotonic_pava,
    predict_isotonic_prob,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "feed_policy.json"
CATALOG_PATH = ROOT / "sample_data" / "podcast_catalog.json"


class TestProbCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeedStore(Path(self._tmp.name) / "calib.sqlite3")
        self.store.bootstrap_from_files(POLICY_PATH, CATALOG_PATH, force_reset=True)
        self.listener_svc = ListenerContextService(self.store)
        self.fresh_svc = FreshnessDecayService(self.store)
        self.ips_svc = IpsCtrModelService(self.store)
        self.calib_svc = ProbCalibratorService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_temperature_scaling_reduces_ece_on_overconfident_predictions_trap44(self) -> None:
        """TRAP-44: 对过度自信的未校准完播概率执行温度缩放拟合后，ECE 必须显著下降。"""
        overconfident_samples = [
            CalibrationSample(0.02, 0),
            CalibrationSample(0.05, 0),
            CalibrationSample(0.08, 1),
            CalibrationSample(0.12, 0),
            CalibrationSample(0.88, 0),
            CalibrationSample(0.91, 1),
            CalibrationSample(0.93, 0),
            CalibrationSample(0.95, 1),
            CalibrationSample(0.97, 0),
            CalibrationSample(0.98, 1),
            CalibrationSample(0.99, 1),
            CalibrationSample(0.995, 1),
        ]
        metrics = self.calib_svc.evaluate_temperature_fit(overconfident_samples, num_bins=5)
        self.assertGreater(metrics["fitted_temperature"], 1.1)
        self.assertLess(metrics["ece_after"], metrics["ece_before"])

    def test_ood_corrupted_audio_episode_triggers_rejection_flag_trap44(self) -> None:
        """TRAP-44: 分布外低信噪比+异常超长单集必须触发 ood_rejected=True 拒推标记。"""
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_ood", "u_commute_01", req_ts, "commute")
        )
        normal_ep = PodcastEpisode(
            "ep_clean", "Clean", "cr_1", "established", "tech_ai", ("ai",), req_ts - 1800,
            2200, False, 34.5, 2, 0.15, 0.76,
        )
        ood_ep = PodcastEpisode(
            "ep_ood_bad", "Corrupted", "cr_spam", "emerging", "urban_life", ("noise",), req_ts - 1800,
            19000, False, 3.8, 10, 0.004, 0.03, base_logit_offset=-2.5,
        )
        fresh = self.fresh_svc.evaluate_candidates([normal_ep, ood_ep], req_ts)
        ranked = self.ips_svc.score_single(profile, fresh.kept)
        calib = self.calib_svc.calibrate_ranking(ranked)

        kept_ids = {c.episode_id for c in calib.kept}
        rejected_ids = {c.episode_id for c in calib.rejected}
        self.assertIn("ep_clean", kept_ids)
        self.assertIn("ep_ood_bad", rejected_ids)
        bad_item = next(c for c in calib.rejected if c.episode_id == "ep_ood_bad")
        self.assertTrue(bad_item.ood_rejected)
        self.assertIsNotNone(bad_item.rejection_reason)
        self.assertIn("audio_snr_ood", bad_item.rejection_reason or "")

    def test_isotonic_pava_produces_monotone_non_decreasing_curve(self) -> None:
        samples = (
            CalibrationSample(0.10, 0),
            CalibrationSample(0.20, 1),
            CalibrationSample(0.30, 0),
            CalibrationSample(0.60, 1),
            CalibrationSample(0.75, 0),
            CalibrationSample(0.90, 1),
        )
        blocks = fit_isotonic_pava(samples)
        for i in range(len(blocks) - 1):
            self.assertLessEqual(blocks[i].calibrated_value, blocks[i + 1].calibrated_value)

        grid = [i / 20.0 for i in range(1, 20)]
        preds = [predict_isotonic_prob(x, blocks) for x in grid]
        for i in range(len(preds) - 1):
            self.assertLessEqual(preds[i], preds[i + 1] + 1e-12)

    def test_extreme_negative_logit_rejected_as_low_confidence(self) -> None:
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_low", "u_commute_01", req_ts, "commute")
        )
        low_ep = PodcastEpisode(
            "ep_neg300", "Neg300", "cr_1", "established", "comedy_chat", ("c",), req_ts - 1800,
            2100, False, 32.0, 5, 0.05, 0.30, base_logit_offset=-300.0,
        )
        fresh = self.fresh_svc.evaluate_candidates([low_ep], req_ts)
        ranked = self.ips_svc.score_single(profile, fresh.kept)
        calib = self.calib_svc.calibrate_ranking(ranked)
        self.assertEqual(len(calib.kept), 0)
        self.assertEqual(len(calib.rejected), 1)
        self.assertIn("low_calibrated_prob", calib.rejected[0].rejection_reason or "")

    def test_calibration_on_policy_samples_improves_or_preserves_ece(self) -> None:
        req_ts = 1763452800
        profile = self.listener_svc.build_profile(
            ListenerContextRequest("r_pol", "u_commute_01", req_ts, "commute")
        )
        eps = [PodcastEpisode.from_dict(d) for d in self.store.list_all_episodes()]
        fresh = self.fresh_svc.evaluate_candidates(eps, req_ts)
        ranked = self.ips_svc.score_single(profile, fresh.kept)
        calib = self.calib_svc.calibrate_ranking(ranked)
        self.assertLessEqual(calib.ece_after, calib.ece_before)
        self.assertGreater(calib.fitted_temperature, 0.25)

    def test_compute_ece_and_temperature_boundary_properties(self) -> None:
        perfect_ece = compute_ece([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1], num_bins=5)
        self.assertAlmostEqual(perfect_ece, 0.0, places=9)
        self.assertAlmostEqual(apply_temperature_scaling(0.5, 2.5), 0.5, places=6)
        self.assertLess(apply_temperature_scaling(0.95, 2.0), 0.95)


if __name__ == "__main__":
    unittest.main()
