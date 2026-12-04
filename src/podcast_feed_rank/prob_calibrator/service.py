"""M4 完播率概率校准与 OOD 拒推服务门面。"""

from __future__ import annotations

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.ips_ctr_model.contracts import IpsRankingResult
from podcast_feed_rank.prob_calibrator.contracts import (
    CalibrationOutcome,
    CalibrationPolicy,
    CalibrationSample,
)
from podcast_feed_rank.prob_calibrator.temp_isotonic import (
    apply_temperature_scaling,
    calibrate_candidates,
    compute_ece,
    fit_isotonic_pava,
    fit_temperature_scaling,
)


class ProbCalibratorService:
    """对精排输出的完播概率进行温度缩放 + 保序校准，并拦截异常低质 OOD 单集。"""

    def __init__(self, store: FeedStore, policy_id: str = "podcast_feed_default") -> None:
        self._store = store
        self._policy_id = policy_id

    def load_policy(self) -> CalibrationPolicy:
        record = self._store.get_active_policy(self._policy_id)
        return CalibrationPolicy.from_config(record.config, record.policy_version)

    def calibrate_ranking(
        self,
        ranking: IpsRankingResult,
        policy: CalibrationPolicy | None = None,
        auto_fit_temperature: bool = True,
    ) -> CalibrationOutcome:
        active_policy = policy or self.load_policy()
        return calibrate_candidates(
            candidates=ranking.candidates,
            policy=active_policy,
            auto_fit_temperature=auto_fit_temperature,
        )

    @staticmethod
    def evaluate_temperature_fit(
        samples: list[CalibrationSample],
        num_bins: int = 10,
    ) -> dict[str, float]:
        sample_tuple = tuple(samples)
        raw_probs = [s.raw_prob for s in sample_tuple]
        labels = [s.label for s in sample_tuple]
        ece_before = compute_ece(raw_probs, labels, num_bins=num_bins)
        best_temp = fit_temperature_scaling(sample_tuple)
        scaled_probs = [apply_temperature_scaling(p, best_temp) for p in raw_probs]
        ece_after = compute_ece(scaled_probs, labels, num_bins=num_bins)
        iso_blocks = fit_isotonic_pava(sample_tuple)
        return {
            "fitted_temperature": best_temp,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "isotonic_block_count": float(len(iso_blocks)),
        }
