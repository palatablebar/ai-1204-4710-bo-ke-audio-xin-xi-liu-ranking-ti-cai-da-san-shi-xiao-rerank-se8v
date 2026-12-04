"""M4 概率校准与 OOD 拒推标记契约定义。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from podcast_feed_rank.ips_ctr_model.contracts import IpsScoredCandidate


@dataclass(frozen=True)
class FeatureBaseline:
    mean: float
    std: float

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureBaseline:
        return cls(
            mean=float(payload["mean"]),
            std=max(1e-6, float(payload["std"])),
        )


@dataclass(frozen=True)
class CalibrationSample:
    raw_prob: float
    label: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CalibrationSample:
        return cls(
            raw_prob=float(payload["raw_prob"]),
            label=1 if int(payload["label"]) > 0 else 0,
        )


@dataclass(frozen=True)
class IsotonicBlock:
    lower_bound: float
    upper_bound: float
    calibrated_value: float
    weight: int


@dataclass(frozen=True)
class CalibrationPolicy:
    policy_version: str
    temperature: float
    isotonic_weight: float
    ece_bins: int
    min_confidence_prob: float
    ood_zscore_threshold: float
    feature_baselines: dict[str, FeatureBaseline]
    calibration_samples: tuple[CalibrationSample, ...]

    @classmethod
    def from_config(cls, config: dict[str, Any], policy_version: str) -> CalibrationPolicy:
        section = config.get("calibration", {})
        baselines = {
            str(k): FeatureBaseline.from_dict(v)
            for k, v in section.get("feature_baselines", {}).items()
        }
        samples = tuple(
            CalibrationSample.from_dict(item)
            for item in section.get("calibration_samples", [])
        )
        return cls(
            policy_version=policy_version,
            temperature=max(0.05, float(section.get("temperature", 1.65))),
            isotonic_weight=max(0.0, min(1.0, float(section.get("isotonic_weight", 0.35)))),
            ece_bins=max(2, int(section.get("ece_bins", 10))),
            min_confidence_prob=max(0.0, min(0.95, float(section.get("min_confidence_prob", 0.12)))),
            ood_zscore_threshold=max(1.0, float(section.get("ood_zscore_threshold", 3.5))),
            feature_baselines=baselines,
            calibration_samples=samples,
        )


@dataclass(frozen=True)
class CalibratedCandidate:
    scored_candidate: IpsScoredCandidate
    temperature_prob: float
    isotonic_prob: float
    calibrated_prob: float
    ood_score: float
    ood_rejected: bool
    rejection_reason: str | None = None

    @property
    def episode_id(self) -> str:
        return self.scored_candidate.episode_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "topic": self.scored_candidate.freshness_item.episode.topic,
            "raw_prob": round(self.scored_candidate.raw_completion_prob, 6),
            "temperature_prob": round(self.temperature_prob, 6),
            "isotonic_prob": round(self.isotonic_prob, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "ood_score": round(self.ood_score, 4),
            "ood_rejected": self.ood_rejected,
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True)
class CalibrationOutcome:
    policy_version: str
    fitted_temperature: float
    ece_before: float
    ece_after: float
    kept: tuple[CalibratedCandidate, ...]
    rejected: tuple[CalibratedCandidate, ...]
    isotonic_blocks: tuple[IsotonicBlock, ...]
