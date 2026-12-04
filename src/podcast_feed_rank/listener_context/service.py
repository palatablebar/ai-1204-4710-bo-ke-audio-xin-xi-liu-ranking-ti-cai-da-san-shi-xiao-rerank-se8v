"""M1 听众上下文与 PIT 特征服务门面。"""

from __future__ import annotations

from typing import Any

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.listener_context.contracts import (
    CompletionLogEvent,
    ListenerContextRequest,
    ListenerProfile,
)
from podcast_feed_rank.listener_context.pit_assembler import (
    assemble_profile_from_events,
)


class ListenerContextService:
    """面向下游精排模块的听众特征服务，从 SQLite 读取严格时间点收听记录。"""

    def __init__(self, store: FeedStore) -> None:
        self._store = store

    def build_profile(self, request: ListenerContextRequest) -> ListenerProfile:
        raw_rows, future_ignored = self._store.query_completion_logs_pit(
            listener_id=request.listener_id,
            request_ts=request.request_ts,
        )
        events = [CompletionLogEvent.from_dict(row) for row in raw_rows]
        return assemble_profile_from_events(
            request=request,
            events=events,
            enforce_pit=True,
            precounted_future_ignored=future_ignored,
        )

    def build_profile_from_dict(self, payload: dict[str, Any]) -> ListenerProfile:
        request = ListenerContextRequest.from_dict(payload)
        return self.build_profile(request)

    def build_batch_profiles(
        self,
        requests: list[ListenerContextRequest],
    ) -> list[ListenerProfile]:
        return [self.build_profile(req) for req in requests]

    def build_naive_leaky_profile_for_audit(
        self,
        request: ListenerContextRequest,
    ) -> ListenerProfile:
        """反例对照方法：不做时间点截断而使用全量收听日志，用于检测未来数据泄漏差异。"""
        all_rows = self._store.query_completion_logs_all(request.listener_id)
        events = [CompletionLogEvent.from_dict(row) for row in all_rows]
        return assemble_profile_from_events(
            request=request,
            events=events,
            enforce_pit=False,
            precounted_future_ignored=0,
        )

    def append_completion_events(self, raw_events: list[dict[str, Any]]) -> int:
        validated = [CompletionLogEvent.from_dict(item) for item in raw_events]
        serialized = [
            {
                "listener_id": ev.listener_id,
                "episode_id": ev.episode_id,
                "topic": ev.topic,
                "creator_id": ev.creator_id,
                "event_ts": ev.event_ts,
                "listened_sec": ev.listened_sec,
                "duration_sec": ev.duration_sec,
                "completed": ev.completed,
                "scene": ev.scene,
            }
            for ev in validated
        ]
        return self._store.insert_completion_logs(serialized)
