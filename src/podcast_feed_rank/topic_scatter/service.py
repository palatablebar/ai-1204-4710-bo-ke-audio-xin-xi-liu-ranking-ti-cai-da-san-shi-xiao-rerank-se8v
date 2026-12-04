"""M5 题材打散与 RRF 校准融合服务门面。"""

from __future__ import annotations

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.prob_calibrator.contracts import CalibratedCandidate
from podcast_feed_rank.topic_scatter.contracts import (
    FusedCandidate,
    ScatterOutcome,
    TopicScatterPolicy,
)
from podcast_feed_rank.topic_scatter.mmr_rrf_reranker import (
    fuse_scores_naive_linear,
    fuse_scores_rrf,
    run_sliding_window_mmr,
)


class TopicScatterService:
    """负责 RRF 异构分数融合与题材/主播滑窗 MMR 打散重排。"""

    def __init__(self, store: FeedStore, policy_id: str = "podcast_feed_default") -> None:
        self._store = store
        self._policy_id = policy_id

    def load_policy(self) -> TopicScatterPolicy:
        record = self._store.get_active_policy(self._policy_id)
        return TopicScatterPolicy.from_config(record.config, record.policy_version)

    def rerank_candidates(
        self,
        candidates: tuple[CalibratedCandidate, ...],
        feed_size: int,
        policy: TopicScatterPolicy | None = None,
        relevance_scale: float = 1.0,
        freshness_scale: float = 1.0,
    ) -> ScatterOutcome:
        active_policy = policy or self.load_policy()
        fused = fuse_scores_rrf(
            candidates=candidates,
            policy=active_policy,
            relevance_scale=relevance_scale,
            freshness_scale=freshness_scale,
        )
        return run_sliding_window_mmr(
            fused_candidates=fused,
            feed_size=feed_size,
            policy=active_policy,
        )

    def fuse_only(
        self,
        candidates: tuple[CalibratedCandidate, ...],
        policy: TopicScatterPolicy | None = None,
        relevance_scale: float = 1.0,
        freshness_scale: float = 1.0,
    ) -> list[FusedCandidate]:
        active_policy = policy or self.load_policy()
        return fuse_scores_rrf(
            candidates=candidates,
            policy=active_policy,
            relevance_scale=relevance_scale,
            freshness_scale=freshness_scale,
        )

    def naive_linear_counterexample(
        self,
        candidates: tuple[CalibratedCandidate, ...],
        relevance_scale: float = 1.0,
        freshness_scale: float = 1.0,
    ) -> list[tuple[str, float]]:
        active_policy = self.load_policy()
        return fuse_scores_naive_linear(
            candidates=candidates,
            policy=active_policy,
            relevance_scale=relevance_scale,
            freshness_scale=freshness_scale,
        )
