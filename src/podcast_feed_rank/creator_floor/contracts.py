"""M6 新锐主播冷启动保量配额与乐观锁账本契约定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from podcast_feed_rank.topic_scatter.contracts import FusedCandidate


@dataclass(frozen=True)
class CreatorFloorPolicy:
    policy_version: str
    floor_slot_ratio: float
    min_floor_slots: int
    max_floor_slots: int
    min_slot_position: int
    default_creator_weights: dict[str, float] = field(default_factory=dict)

    def compute_target_slots(self, feed_size: int) -> int:
        if feed_size <= 0:
            return 0
        raw_target = int(round(feed_size * self.floor_slot_ratio))
        clamped = max(self.min_floor_slots, min(self.max_floor_slots, raw_target))
        return min(clamped, feed_size)

    @classmethod
    def from_config(cls, config: dict[str, Any], policy_version: str) -> CreatorFloorPolicy:
        section = config.get("creator_floor", {})
        weights = {
            str(k): float(v)
            for k, v in section.get("default_creator_weights", {}).items()
        }
        return cls(
            policy_version=policy_version,
            floor_slot_ratio=max(0.0, min(1.0, float(section.get("floor_slot_ratio", 0.25)))),
            min_floor_slots=max(0, int(section.get("min_floor_slots", 2))),
            max_floor_slots=max(0, int(section.get("max_floor_slots", 4))),
            min_slot_position=max(1, int(section.get("min_slot_position", 2))),
            default_creator_weights=weights,
        )


@dataclass(frozen=True)
class QuotaAllocationPlan:
    requested_total_slots: int
    effective_total_slots: int
    allocations: dict[str, int]
    remainders: dict[str, float]
    exhausted_creators: tuple[str, ...]
    conserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_total_slots": self.requested_total_slots,
            "effective_total_slots": self.effective_total_slots,
            "allocations": dict(sorted(self.allocations.items())),
            "remainders": {k: round(v, 6) for k, v in sorted(self.remainders.items())},
            "exhausted_creators": list(self.exhausted_creators),
            "conserved": self.conserved,
        }


@dataclass(frozen=True)
class FloorFeedSlot:
    rank_position: int
    fused: FusedCandidate
    is_floor_slot: bool
    floor_source: str
    mmr_score: float
    window_violation_count: int = 0
    floor_relaxed_window: bool = False

    @property
    def episode_id(self) -> str:
        return self.fused.episode_id

    @property
    def creator_id(self) -> str:
        return self.fused.creator_id

    @property
    def topic(self) -> str:
        return self.fused.topic

    def to_dict(self) -> dict[str, Any]:
        ep = self.fused.calibrated.scored_candidate.freshness_item.episode
        return {
            "rank_position": self.rank_position,
            "episode_id": ep.episode_id,
            "title": ep.title,
            "creator_id": ep.creator_id,
            "creator_tier": ep.creator_tier,
            "topic": ep.topic,
            "is_floor_slot": self.is_floor_slot,
            "floor_source": self.floor_source,
            "rrf_score": round(self.fused.rrf_score, 6),
            "mmr_score": round(self.mmr_score, 6),
            "calibrated_prob": round(self.fused.calibrated.calibrated_prob, 6),
            "freshness_score": round(
                self.fused.calibrated.scored_candidate.freshness_item.freshness_score, 6
            ),
            "window_violation_count": self.window_violation_count,
            "floor_relaxed_window": self.floor_relaxed_window,
        }


@dataclass(frozen=True)
class CreatorFloorOutcome:
    policy_version: str
    allocation_plan: QuotaAllocationPlan
    final_slots: tuple[FloorFeedSlot, ...]
    ledger_decrements: dict[str, int]
    updated_ledger_versions: dict[str, int]
    floor_slots_served: int
    quota_conserved: bool
    floor_injected_count: int = 0
    floor_injection_relaxed: int = 0
    final_relaxed_steps: int = 0
    final_window_violations: int = 0
    unmet_floor_slots: int = 0
