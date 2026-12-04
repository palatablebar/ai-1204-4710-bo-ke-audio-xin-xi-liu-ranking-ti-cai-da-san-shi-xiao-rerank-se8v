"""M3 IPS 逆概率去偏精排契约定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from podcast_feed_rank.freshness_decay.contracts import EpisodeFreshnessResult
from podcast_feed_rank.listener_context.contracts import ListenerProfile


@dataclass(frozen=True)
class IpsModelPolicy:
    policy_version: str
    propensity_floor: float
    position_propensities: dict[int, float]
    weights: dict[str, float]
    logit_scale: float = 1.0
    bias: float = -1.10

    def propensity_for_position(self, position: int) -> float:
        pos = max(1, int(position))
        if pos in self.position_propensities:
            raw = self.position_propensities[pos]
        else:
            raw = 1.0 / (1.0 + 0.35 * (pos - 1))
        return max(self.propensity_floor, min(1.0, float(raw)))

    @classmethod
    def from_config(cls, config: dict[str, Any], policy_version: str) -> IpsModelPolicy:
        section = config.get("ips_model", {})
        raw_props = section.get("position_propensities", {})
        parsed_props = {int(k): float(v) for k, v in raw_props.items()}
        raw_weights = section.get("weights", {})
        parsed_weights = {str(k): float(v) for k, v in raw_weights.items()}
        return cls(
            policy_version=policy_version,
            propensity_floor=max(1e-4, float(section.get("propensity_floor", 0.08))),
            position_propensities=parsed_props,
            weights=parsed_weights,
            logit_scale=float(section.get("logit_scale", 1.0)),
            bias=float(section.get("bias", -1.10)),
        )


@dataclass(frozen=True)
class IpsScoredCandidate:
    freshness_item: EpisodeFreshnessResult
    propensity: float
    ips_weight: float
    debiased_ctr: float
    debiased_completion: float
    raw_logit: float
    raw_completion_prob: float
    softmax_weight: float
    feature_breakdown: dict[str, float] = field(default_factory=dict)

    @property
    def episode_id(self) -> str:
        return self.freshness_item.episode.episode_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "topic": self.freshness_item.episode.topic,
            "creator_id": self.freshness_item.episode.creator_id,
            "logged_position": self.freshness_item.episode.logged_position,
            "propensity": round(self.propensity, 6),
            "ips_weight": round(self.ips_weight, 6),
            "debiased_ctr": round(self.debiased_ctr, 6),
            "debiased_completion": round(self.debiased_completion, 6),
            "raw_logit": round(self.raw_logit, 6),
            "raw_completion_prob": round(self.raw_completion_prob, 6),
            "softmax_weight": round(self.softmax_weight, 8),
        }


@dataclass(frozen=True)
class IpsRankingResult:
    request_id: str
    listener_id: str
    policy_version: str
    logsumexp_value: float
    candidates: tuple[IpsScoredCandidate, ...]

    def ordered_episode_ids(self) -> list[str]:
        return [item.episode_id for item in self.candidates]


@dataclass(frozen=True)
class IpsRankBatchItem:
    profile: ListenerProfile
    freshness_items: tuple[EpisodeFreshnessResult, ...]
