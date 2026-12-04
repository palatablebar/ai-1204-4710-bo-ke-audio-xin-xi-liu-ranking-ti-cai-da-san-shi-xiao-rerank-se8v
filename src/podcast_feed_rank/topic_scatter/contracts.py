"""M5 题材打散与 RRF 校准融合契约定义。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from podcast_feed_rank.prob_calibrator.contracts import CalibratedCandidate


@dataclass(frozen=True)
class TopicScatterPolicy:
    policy_version: str
    rrf_k: int
    rrf_weight_relevance: float
    rrf_weight_freshness: float
    mmr_lambda: float
    window_size: int
    max_same_topic_in_window: int
    max_same_creator_in_window: int
    same_creator_similarity: float
    same_topic_similarity: float

    @classmethod
    def from_config(cls, config: dict[str, Any], policy_version: str) -> TopicScatterPolicy:
        section = config.get("topic_scatter", {})
        return cls(
            policy_version=policy_version,
            rrf_k=max(1, int(section.get("rrf_k", 40))),
            rrf_weight_relevance=max(0.0, float(section.get("rrf_weight_relevance", 0.68))),
            rrf_weight_freshness=max(0.0, float(section.get("rrf_weight_freshness", 0.32))),
            mmr_lambda=max(0.0, min(1.0, float(section.get("mmr_lambda", 0.65)))),
            window_size=max(2, int(section.get("window_size", 4))),
            max_same_topic_in_window=max(1, int(section.get("max_same_topic_in_window", 1))),
            max_same_creator_in_window=max(1, int(section.get("max_same_creator_in_window", 1))),
            same_creator_similarity=max(0.0, min(1.0, float(section.get("same_creator_similarity", 0.85)))),
            same_topic_similarity=max(0.0, min(1.0, float(section.get("same_topic_similarity", 0.60)))),
        )


@dataclass(frozen=True)
class FusedCandidate:
    calibrated: CalibratedCandidate
    relevance_rank: int
    freshness_rank: int
    rrf_score: float
    rrf_normalized: float

    @property
    def episode_id(self) -> str:
        return self.calibrated.episode_id

    @property
    def topic(self) -> str:
        return self.calibrated.scored_candidate.freshness_item.episode.topic

    @property
    def creator_id(self) -> str:
        return self.calibrated.scored_candidate.freshness_item.episode.creator_id

    @property
    def creator_tier(self) -> str:
        return self.calibrated.scored_candidate.freshness_item.episode.creator_tier

    @property
    def subtopics(self) -> tuple[str, ...]:
        return self.calibrated.scored_candidate.freshness_item.episode.subtopics


@dataclass(frozen=True)
class ScatteredFeedItem:
    fused: FusedCandidate
    rank_position: int
    mmr_score: float
    max_window_similarity: float
    constraint_relaxed: bool = False

    @property
    def episode_id(self) -> str:
        return self.fused.episode_id

    def to_dict(self) -> dict[str, Any]:
        ep = self.fused.calibrated.scored_candidate.freshness_item.episode
        return {
            "rank_position": self.rank_position,
            "episode_id": ep.episode_id,
            "title": ep.title,
            "creator_id": ep.creator_id,
            "creator_tier": ep.creator_tier,
            "topic": ep.topic,
            "relevance_rank": self.fused.relevance_rank,
            "freshness_rank": self.fused.freshness_rank,
            "rrf_score": round(self.fused.rrf_score, 6),
            "mmr_score": round(self.mmr_score, 6),
            "max_window_similarity": round(self.max_window_similarity, 4),
            "calibrated_prob": round(self.fused.calibrated.calibrated_prob, 6),
            "freshness_score": round(
                self.fused.calibrated.scored_candidate.freshness_item.freshness_score, 6
            ),
            "constraint_relaxed": self.constraint_relaxed,
        }


@dataclass(frozen=True)
class ScatterOutcome:
    policy_version: str
    selected: tuple[ScatteredFeedItem, ...]
    reserve_pool: tuple[FusedCandidate, ...]
    relaxed_steps: int
    unique_topics: int
    unique_creators: int
