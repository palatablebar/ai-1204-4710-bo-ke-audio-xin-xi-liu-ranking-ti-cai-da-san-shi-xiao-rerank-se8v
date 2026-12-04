"""严格 Point-in-Time 听众完播特征拼装引擎（防未来数据穿越）。"""

from __future__ import annotations

import math
from statistics import median

from podcast_feed_rank.listener_context.contracts import (
    CompletionLogEvent,
    ListenerContextRequest,
    ListenerProfile,
    SceneProfile,
)

SCENE_PROFILES: dict[str, SceneProfile] = {
    "commute": SceneProfile(
        scene="commute",
        target_duration_sec=2100,
        duration_tolerance_sec=900,
        completion_weight=1.05,
        topic_priors={"tech_ai": 0.18, "finance_macro": 0.16, "news_brief": 0.14},
    ),
    "sleep": SceneProfile(
        scene="sleep",
        target_duration_sec=2700,
        duration_tolerance_sec=1200,
        completion_weight=0.92,
        topic_priors={"history_culture": 0.22, "urban_life": 0.18, "science_lab": 0.14},
    ),
    "focus": SceneProfile(
        scene="focus",
        target_duration_sec=2400,
        duration_tolerance_sec=1000,
        completion_weight=1.10,
        topic_priors={"science_lab": 0.20, "tech_ai": 0.18, "history_culture": 0.15},
    ),
    "workout": SceneProfile(
        scene="workout",
        target_duration_sec=2200,
        duration_tolerance_sec=800,
        completion_weight=1.08,
        topic_priors={"sports_talk": 0.24, "comedy_chat": 0.16, "tech_ai": 0.12},
    ),
    "weekend": SceneProfile(
        scene="weekend",
        target_duration_sec=3000,
        duration_tolerance_sec=1500,
        completion_weight=1.00,
        topic_priors={"urban_life": 0.20, "history_culture": 0.20, "comedy_chat": 0.16},
    ),
}

PRIOR_COMPLETION_ALPHA = 1.4
PRIOR_COMPLETION_BETA = 0.9
RECENCY_HALF_LIFE_DAYS = 5.0


def resolve_scene_profile(scene: str) -> SceneProfile:
    normalized = scene.strip().lower()
    return SCENE_PROFILES.get(normalized, SCENE_PROFILES["commute"])


def filter_point_in_time_events(
    events: list[CompletionLogEvent],
    request_ts: int,
) -> tuple[list[CompletionLogEvent], int]:
    """严格截断至 event_ts <= request_ts，确保未来收听记录不泄漏进当前特征。"""
    valid: list[CompletionLogEvent] = []
    future_ignored = 0
    for ev in events:
        if ev.event_ts <= request_ts:
            valid.append(ev)
        else:
            future_ignored += 1
    valid.sort(key=lambda item: (item.event_ts, item.episode_id))
    return valid, future_ignored


def _compute_recency_weight(age_seconds: int) -> float:
    age_days = max(0.0, age_seconds / 86400.0)
    decay_rate = math.log(2.0) / RECENCY_HALF_LIFE_DAYS
    return math.exp(-decay_rate * age_days)


def assemble_profile_from_events(
    request: ListenerContextRequest,
    events: list[CompletionLogEvent],
    enforce_pit: bool = True,
    precounted_future_ignored: int = 0,
) -> ListenerProfile:
    """将收听事件聚合成 ListenerProfile；默认强制启用 Point-in-Time 截断。"""
    scene_profile = resolve_scene_profile(request.scene)
    if enforce_pit:
        usable_events, dropped_future = filter_point_in_time_events(events, request.request_ts)
        future_ignored = precounted_future_ignored + dropped_future
    else:
        usable_events = sorted(events, key=lambda item: (item.event_ts, item.episode_id))
        future_ignored = 0

    if not usable_events:
        prior_rate = PRIOR_COMPLETION_ALPHA / (PRIOR_COMPLETION_ALPHA + PRIOR_COMPLETION_BETA)
        return ListenerProfile(
            request_id=request.request_id,
            listener_id=request.listener_id,
            request_ts=request.request_ts,
            scene=scene_profile.scene,
            preferred_duration_sec=request.preferred_duration_sec or scene_profile.target_duration_sec,
            scene_profile=scene_profile,
            historical_completion_rate=prior_rate,
            recency_weighted_completion=prior_rate,
            median_listen_sec=float(request.preferred_duration_sec or scene_profile.target_duration_sec),
            topic_affinity=dict(scene_profile.topic_priors),
            creator_affinity={},
            pit_event_count=0,
            future_events_ignored=future_ignored,
            latest_valid_event_ts=None,
            is_cold_start=True,
        )

    total_completed = sum(1.0 if ev.completed else ev.completion_ratio * 0.5 for ev in usable_events)
    hist_rate = (total_completed + PRIOR_COMPLETION_ALPHA) / (
        len(usable_events) + PRIOR_COMPLETION_ALPHA + PRIOR_COMPLETION_BETA
    )

    weighted_sum = 0.0
    weight_total = 0.0
    topic_num: dict[str, float] = {}
    topic_den: dict[str, float] = {}
    creator_num: dict[str, float] = {}
    creator_den: dict[str, float] = {}
    listen_durations: list[int] = []

    for ev in usable_events:
        w = _compute_recency_weight(request.request_ts - ev.event_ts)
        if ev.scene == scene_profile.scene:
            w *= 1.15
        signal = 0.65 * ev.completion_ratio + 0.35 * (1.0 if ev.completed else 0.0)
        weighted_sum += w * signal
        weight_total += w
        topic_num[ev.topic] = topic_num.get(ev.topic, 0.0) + w * signal
        topic_den[ev.topic] = topic_den.get(ev.topic, 0.0) + w
        creator_num[ev.creator_id] = creator_num.get(ev.creator_id, 0.0) + w * signal
        creator_den[ev.creator_id] = creator_den.get(ev.creator_id, 0.0) + w
        listen_durations.append(ev.listened_sec)

    recency_rate = (weighted_sum + PRIOR_COMPLETION_ALPHA * 0.5) / (
        weight_total + (PRIOR_COMPLETION_ALPHA + PRIOR_COMPLETION_BETA) * 0.5
    )

    topic_affinity: dict[str, float] = {}
    all_topics = set(scene_profile.topic_priors) | set(topic_num)
    for topic in sorted(all_topics):
        prior = scene_profile.topic_priors.get(topic, 0.10)
        if topic in topic_num:
            empirical = topic_num[topic] / max(topic_den[topic], 1e-9)
            blend_weight = min(0.85, topic_den[topic] / (topic_den[topic] + 1.0))
            score = blend_weight * empirical + (1.0 - blend_weight) * prior
        else:
            score = prior
        topic_affinity[topic] = max(0.0, min(1.0, score))

    creator_affinity: dict[str, float] = {}
    for cid in sorted(creator_num):
        empirical = creator_num[cid] / max(creator_den[cid], 1e-9)
        creator_affinity[cid] = max(0.0, min(1.0, empirical))

    return ListenerProfile(
        request_id=request.request_id,
        listener_id=request.listener_id,
        request_ts=request.request_ts,
        scene=scene_profile.scene,
        preferred_duration_sec=request.preferred_duration_sec,
        scene_profile=scene_profile,
        historical_completion_rate=max(0.0, min(1.0, hist_rate)),
        recency_weighted_completion=max(0.0, min(1.0, recency_rate)),
        median_listen_sec=float(median(listen_durations)),
        topic_affinity=topic_affinity,
        creator_affinity=creator_affinity,
        pit_event_count=len(usable_events),
        future_events_ignored=future_ignored,
        latest_valid_event_ts=usable_events[-1].event_ts,
        is_cold_start=False,
    )
