"""播客单集半开时间窗 [start, end) 衰减、热点突发加权与过期新闻过滤引擎。"""

from __future__ import annotations

import math

from podcast_feed_rank.freshness_decay.contracts import (
    DecayWindow,
    EpisodeFreshnessResult,
    FreshnessBatchOutcome,
    FreshnessPolicy,
    PodcastEpisode,
)


def validate_half_open_windows(windows: tuple[DecayWindow, ...]) -> None:
    """校验半开分段区间 [start_hour, end_hour) 连续覆盖 [0, +inf)，相邻边界严禁重叠或留缝。"""
    if not windows:
        raise ValueError("Decay windows cannot be empty")
    if not math.isclose(windows[0].start_hour, 0.0, abs_tol=1e-9):
        raise ValueError(f"First decay window must start at 0.0, got {windows[0].start_hour}")

    for idx, win in enumerate(windows):
        if win.decay_factor <= 0.0:
            raise ValueError(f"Window '{win.label}' must have positive decay_factor, got {win.decay_factor}")
        if win.end_hour is not None and win.end_hour <= win.start_hour:
            raise ValueError(
                f"Window '{win.label}' has invalid bounds [{win.start_hour}, {win.end_hour})"
            )
        if idx < len(windows) - 1:
            if win.end_hour is None:
                raise ValueError(f"Unbounded window '{win.label}' must be the final segment")
            next_win = windows[idx + 1]
            if not math.isclose(win.end_hour, next_win.start_hour, abs_tol=1e-9):
                raise ValueError(
                    f"Non-contiguous decay windows between '{win.label}' end={win.end_hour} "
                    f"and '{next_win.label}' start={next_win.start_hour}"
                )
        else:
            if win.end_hour is not None:
                raise ValueError(f"Final window '{win.label}' must have end_hour=None to cover [start, +inf)")


def match_half_open_window(
    age_hours: float,
    windows: tuple[DecayWindow, ...],
) -> DecayWindow:
    """对任意 age_hours >= 0，精确命中唯一一个半开区间 [start_hour, end_hour)。"""
    matched = [win for win in windows if win.contains(age_hours)]
    if len(matched) != 1:
        raise RuntimeError(
            f"Half-open window partition invariant violated at age_hours={age_hours}: matched {len(matched)}"
        )
    return matched[0]


def evaluate_episode_freshness(
    episode: PodcastEpisode,
    request_ts: int,
    policy: FreshnessPolicy,
) -> EpisodeFreshnessResult:
    """计算单集时效衰减分，处理时钟超前、半开区间定位、热点突发加权与过期快讯淘汰。"""
    raw_delta_sec = request_ts - episode.publish_ts
    clock_skew_clamped = raw_delta_sec < 0
    age_hours = 0.0 if clock_skew_clamped else raw_delta_sec / 3600.0

    window = match_half_open_window(age_hours, policy.windows)
    base_decay = window.decay_factor

    # 段内平滑衰减：避免同窗内完全平坦，同时严格受限于当前半开分段主系数
    if window.end_hour is not None:
        span = max(window.end_hour - window.start_hour, 1e-6)
        local_pos = max(0.0, min(1.0, (age_hours - window.start_hour) / span))
        within_window_factor = 1.0 - 0.06 * local_pos
    else:
        excess_days = max(0.0, (age_hours - window.start_hour) / 24.0)
        within_window_factor = 1.0 / (1.0 + 0.02 * excess_days)

    surge_active = (
        episode.topic in policy.active_surge_topics
        and age_hours < policy.surge_window_hours
    )
    if surge_active:
        surge_progress = 1.0 - (age_hours / max(policy.surge_window_hours, 1e-6))
        surge_multiplier = 1.0 + policy.surge_boost * max(0.0, surge_progress)
    else:
        surge_multiplier = 1.0

    is_expired_news = episode.is_news and age_hours >= policy.news_expiry_hours
    drop_reason = (
        f"expired_news(age={age_hours:.2f}h>={policy.news_expiry_hours:.1f}h)"
        if is_expired_news
        else None
    )

    freshness_score = 0.0 if is_expired_news else base_decay * within_window_factor * surge_multiplier

    return EpisodeFreshnessResult(
        episode=episode,
        age_hours=age_hours,
        window_label=window.label,
        base_decay=base_decay,
        surge_multiplier=surge_multiplier,
        freshness_score=freshness_score,
        is_expired_news=is_expired_news,
        clock_skew_clamped=clock_skew_clamped,
        drop_reason=drop_reason,
    )


def evaluate_freshness_batch(
    episodes: list[PodcastEpisode],
    request_ts: int,
    policy: FreshnessPolicy,
) -> FreshnessBatchOutcome:
    validate_half_open_windows(policy.windows)
    kept: list[EpisodeFreshnessResult] = []
    dropped: list[EpisodeFreshnessResult] = []
    histogram: dict[str, int] = {}
    skew_count = 0

    for ep in episodes:
        result = evaluate_episode_freshness(ep, request_ts, policy)
        histogram[result.window_label] = histogram.get(result.window_label, 0) + 1
        if result.clock_skew_clamped:
            skew_count += 1
        if result.is_expired_news:
            dropped.append(result)
        else:
            kept.append(result)

    return FreshnessBatchOutcome(
        policy_version=policy.policy_version,
        kept=tuple(kept),
        dropped=tuple(dropped),
        clock_skew_count=skew_count,
        window_histogram=histogram,
    )
