"""M2 单集时效衰减服务门面（动态读取 SQLite 活跃策略版本）。"""

from __future__ import annotations

from typing import Any

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.freshness_decay.contracts import (
    EpisodeFreshnessResult,
    FreshnessBatchOutcome,
    FreshnessPolicy,
    PodcastEpisode,
)
from podcast_feed_rank.freshness_decay.decay_window import (
    evaluate_episode_freshness,
    evaluate_freshness_batch,
    validate_half_open_windows,
)


class FreshnessDecayService:
    """管理播客候选池的时效衰减评分、窗口校验与过期快讯剔除。"""

    def __init__(self, store: FeedStore, policy_id: str = "podcast_feed_default") -> None:
        self._store = store
        self._policy_id = policy_id

    def load_policy(self) -> FreshnessPolicy:
        record = self._store.get_active_policy(self._policy_id)
        policy = FreshnessPolicy.from_config(record.config, record.policy_version)
        validate_half_open_windows(policy.windows)
        return policy

    def evaluate_candidates(
        self,
        episodes: list[PodcastEpisode],
        request_ts: int,
        policy: FreshnessPolicy | None = None,
    ) -> FreshnessBatchOutcome:
        active_policy = policy or self.load_policy()
        return evaluate_freshness_batch(episodes, request_ts, active_policy)

    def evaluate_by_ids(
        self,
        episode_ids: list[str],
        request_ts: int,
    ) -> FreshnessBatchOutcome:
        raw_episodes = self._store.get_episodes_by_ids(episode_ids)
        episodes = [PodcastEpisode.from_dict(item) for item in raw_episodes]
        return self.evaluate_candidates(episodes, request_ts)

    def score_single_episode(
        self,
        episode_dict: dict[str, Any],
        request_ts: int,
    ) -> EpisodeFreshnessResult:
        active_policy = self.load_policy()
        episode = PodcastEpisode.from_dict(episode_dict)
        return evaluate_episode_freshness(episode, request_ts, active_policy)
