"""M7 信息流重排审计单与多阶段折损契约定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class StageAttritionRecord:
    stage_name: str
    input_count: int
    output_count: int
    dropped_count: int
    attrition_rate: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "input_count": self.input_count,
            "output_count": self.output_count,
            "dropped_count": self.dropped_count,
            "attrition_rate": round(self.attrition_rate, 6),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class FeedAuditReceipt:
    receipt_id: str
    request_id: str
    listener_id: str
    request_ts: int
    policy_id: str
    policy_version: str
    policy_lock_version: int
    created_ts: int
    pit_event_count: int
    future_events_ignored: int
    clock_skew_episodes: int
    expired_news_dropped: int
    ood_rejected_dropped: int
    ece_before: float
    ece_after: float
    fitted_temperature: float
    scatter_relaxed_steps: int
    unique_topics: int
    unique_creators: int
    floor_requested_slots: int
    floor_effective_slots: int
    floor_served_slots: int
    quota_conserved: bool
    version_lineage_consistent: bool
    final_relaxed_steps: int = 0
    final_window_violation_slots: int = 0
    floor_injected_count: int = 0
    floor_injection_relaxed: int = 0
    unmet_floor_slots: int = 0
    stage_attritions: tuple[StageAttritionRecord, ...] = ()
    dropped_episode_reasons: dict[str, str] = field(default_factory=dict)
    quota_allocations: dict[str, int] = field(default_factory=dict)
    ledger_decrements: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "request_id": self.request_id,
            "listener_id": self.listener_id,
            "request_ts": self.request_ts,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "policy_lock_version": self.policy_lock_version,
            "created_ts": self.created_ts,
            "pit_event_count": self.pit_event_count,
            "future_events_ignored": self.future_events_ignored,
            "clock_skew_episodes": self.clock_skew_episodes,
            "expired_news_dropped": self.expired_news_dropped,
            "ood_rejected_dropped": self.ood_rejected_dropped,
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "fitted_temperature": round(self.fitted_temperature, 4),
            "scatter_relaxed_steps": self.scatter_relaxed_steps,
            "unique_topics": self.unique_topics,
            "unique_creators": self.unique_creators,
            "floor_requested_slots": self.floor_requested_slots,
            "floor_effective_slots": self.floor_effective_slots,
            "floor_served_slots": self.floor_served_slots,
            "quota_conserved": self.quota_conserved,
            "version_lineage_consistent": self.version_lineage_consistent,
            "final_relaxed_steps": self.final_relaxed_steps,
            "final_window_violation_slots": self.final_window_violation_slots,
            "floor_injected_count": self.floor_injected_count,
            "floor_injection_relaxed": self.floor_injection_relaxed,
            "unmet_floor_slots": self.unmet_floor_slots,
            "stage_attritions": [item.to_dict() for item in self.stage_attritions],
            "dropped_episode_reasons": dict(sorted(self.dropped_episode_reasons.items())),
            "quota_allocations": dict(sorted(self.quota_allocations.items())),
            "ledger_decrements": dict(sorted(self.ledger_decrements.items())),
        }


@dataclass(frozen=True)
class FeedPipelineResponse:
    request_id: str
    listener_id: str
    policy_version: str
    policy_lock_version: int
    feed_items: tuple[dict[str, Any], ...]
    listener_profile: dict[str, Any]
    audit_receipt: FeedAuditReceipt

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "listener_id": self.listener_id,
            "policy_version": self.policy_version,
            "policy_lock_version": self.policy_lock_version,
            "feed_count": len(self.feed_items),
            "feed_items": list(self.feed_items),
            "listener_profile": self.listener_profile,
            "audit_receipt": self.audit_receipt.to_dict(),
        }
