"""M2 单集时效衰减与过期新闻过滤契约定义。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DecayWindow:
    """半开时间窗 [start_hour, end_hour)，end_hour=None 表示正无穷。"""

    label: str
    start_hour: float
    end_hour: float | None
    decay_factor: float

    def contains(self, age_hours: float) -> bool:
        if age_hours < self.start_hour:
            return False
        if self.end_hour is None:
            return True
        return age_hours < self.end_hour

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DecayWindow:
        end_raw = payload.get("end_hour")
        end_val = None if end_raw is None else float(end_raw)
        return cls(
            label=str(payload["label"]),
            start_hour=float(payload["start_hour"]),
            end_hour=end_val,
            decay_factor=float(payload["decay_factor"]),
        )


@dataclass(frozen=True)
class FreshnessPolicy:
    policy_version: str
    windows: tuple[DecayWindow, ...]
    news_expiry_hours: float
    surge_window_hours: float
    surge_boost: float
    active_surge_topics: tuple[str, ...]

    @classmethod
    def from_config(cls, config: dict[str, Any], policy_version: str) -> FreshnessPolicy:
        section = config.get("freshness", {})
        windows = tuple(DecayWindow.from_dict(w) for w in section.get("windows", []))
        return cls(
            policy_version=policy_version,
            windows=windows,
            news_expiry_hours=float(section.get("news_expiry_hours", 36.0)),
            surge_window_hours=float(section.get("surge_window_hours", 6.0)),
            surge_boost=float(section.get("surge_boost", 0.25)),
            active_surge_topics=tuple(str(t) for t in section.get("active_surge_topics", [])),
        )


@dataclass(frozen=True)
class PodcastEpisode:
    episode_id: str
    title: str
    creator_id: str
    creator_tier: str
    topic: str
    subtopics: tuple[str, ...]
    publish_ts: int
    duration_sec: int
    is_news: bool
    audio_snr_db: float
    logged_position: int
    logged_ctr: float
    logged_completion: float
    base_logit_offset: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PodcastEpisode:
        return cls(
            episode_id=str(payload["episode_id"]),
            title=str(payload["title"]),
            creator_id=str(payload["creator_id"]),
            creator_tier=str(payload.get("creator_tier", "established")),
            topic=str(payload["topic"]),
            subtopics=tuple(str(s) for s in payload.get("subtopics", [])),
            publish_ts=int(payload["publish_ts"]),
            duration_sec=max(1, int(payload.get("duration_sec", 1800))),
            is_news=bool(payload.get("is_news", False)),
            audio_snr_db=float(payload.get("audio_snr_db", 32.0)),
            logged_position=max(1, int(payload.get("logged_position", 1))),
            logged_ctr=float(payload.get("logged_ctr", 0.10)),
            logged_completion=float(payload.get("logged_completion", 0.60)),
            base_logit_offset=float(payload.get("base_logit_offset", 0.0)),
        )


@dataclass(frozen=True)
class EpisodeFreshnessResult:
    episode: PodcastEpisode
    age_hours: float
    window_label: str
    base_decay: float
    surge_multiplier: float
    freshness_score: float
    is_expired_news: bool
    clock_skew_clamped: bool
    drop_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode.episode_id,
            "topic": self.episode.topic,
            "age_hours": round(self.age_hours, 4),
            "window_label": self.window_label,
            "base_decay": round(self.base_decay, 4),
            "surge_multiplier": round(self.surge_multiplier, 4),
            "freshness_score": round(self.freshness_score, 6) if math.isfinite(self.freshness_score) else 0.0,
            "is_expired_news": self.is_expired_news,
            "clock_skew_clamped": self.clock_skew_clamped,
            "drop_reason": self.drop_reason,
        }


@dataclass(frozen=True)
class FreshnessBatchOutcome:
    policy_version: str
    kept: tuple[EpisodeFreshnessResult, ...]
    dropped: tuple[EpisodeFreshnessResult, ...]
    clock_skew_count: int = 0
    window_histogram: dict[str, int] = field(default_factory=dict)
