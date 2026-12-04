"""M1 听众上下文与时间点特征契约定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SceneProfile:
    scene: str
    target_duration_sec: int
    duration_tolerance_sec: int
    completion_weight: float
    topic_priors: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene": self.scene,
            "target_duration_sec": self.target_duration_sec,
            "duration_tolerance_sec": self.duration_tolerance_sec,
            "completion_weight": round(self.completion_weight, 4),
            "topic_priors": dict(self.topic_priors),
        }


@dataclass(frozen=True)
class CompletionLogEvent:
    listener_id: str
    episode_id: str
    topic: str
    creator_id: str
    event_ts: int
    listened_sec: int
    duration_sec: int
    completed: bool
    scene: str

    @property
    def completion_ratio(self) -> float:
        if self.duration_sec <= 0:
            return 0.0
        ratio = self.listened_sec / float(self.duration_sec)
        return max(0.0, min(1.0, ratio))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CompletionLogEvent:
        return cls(
            listener_id=str(payload["listener_id"]),
            episode_id=str(payload["episode_id"]),
            topic=str(payload["topic"]),
            creator_id=str(payload["creator_id"]),
            event_ts=int(payload["event_ts"]),
            listened_sec=max(0, int(payload["listened_sec"])),
            duration_sec=max(1, int(payload["duration_sec"])),
            completed=bool(payload.get("completed", False)),
            scene=str(payload.get("scene", "commute")),
        )


@dataclass(frozen=True)
class ListenerContextRequest:
    request_id: str
    listener_id: str
    request_ts: int
    scene: str = "commute"
    preferred_duration_sec: int = 2100
    feed_size: int = 8
    candidate_episode_ids: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ListenerContextRequest:
        return cls(
            request_id=str(payload.get("request_id", "req_anonymous")),
            listener_id=str(payload["listener_id"]),
            request_ts=int(payload["request_ts"]),
            scene=str(payload.get("scene", "commute")).strip().lower() or "commute",
            preferred_duration_sec=max(180, int(payload.get("preferred_duration_sec", 2100))),
            feed_size=max(1, int(payload.get("feed_size", 8))),
            candidate_episode_ids=tuple(str(eid) for eid in payload.get("candidate_episode_ids", [])),
        )


@dataclass(frozen=True)
class ListenerProfile:
    request_id: str
    listener_id: str
    request_ts: int
    scene: str
    preferred_duration_sec: int
    scene_profile: SceneProfile
    historical_completion_rate: float
    recency_weighted_completion: float
    median_listen_sec: float
    topic_affinity: dict[str, float]
    creator_affinity: dict[str, float]
    pit_event_count: int
    future_events_ignored: int
    latest_valid_event_ts: int | None
    is_cold_start: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "listener_id": self.listener_id,
            "request_ts": self.request_ts,
            "scene": self.scene,
            "preferred_duration_sec": self.preferred_duration_sec,
            "historical_completion_rate": round(self.historical_completion_rate, 6),
            "recency_weighted_completion": round(self.recency_weighted_completion, 6),
            "median_listen_sec": round(self.median_listen_sec, 2),
            "topic_affinity": {k: round(v, 6) for k, v in sorted(self.topic_affinity.items())},
            "creator_affinity": {k: round(v, 6) for k, v in sorted(self.creator_affinity.items())},
            "pit_event_count": self.pit_event_count,
            "future_events_ignored": self.future_events_ignored,
            "latest_valid_event_ts": self.latest_valid_event_ts,
            "is_cold_start": self.is_cold_start,
        }
