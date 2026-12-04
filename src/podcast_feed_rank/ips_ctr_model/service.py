"""M3 IPS 去偏精排服务门面。"""

from __future__ import annotations

from podcast_feed_rank.core.feed_store import FeedStore
from podcast_feed_rank.freshness_decay.contracts import EpisodeFreshnessResult
from podcast_feed_rank.ips_ctr_model.contracts import (
    IpsModelPolicy,
    IpsRankBatchItem,
    IpsRankingResult,
)
from podcast_feed_rank.ips_ctr_model.propensity_ranker import (
    rank_batch_requests,
    rank_single_request,
    stable_logsumexp,
    stable_sigmoid,
    stable_softmax,
)
from podcast_feed_rank.listener_context.contracts import ListenerProfile


class IpsCtrModelService:
    """从 SQLite 读取当前生效策略并执行位置去偏精排与批量不变推理。"""

    def __init__(self, store: FeedStore, policy_id: str = "podcast_feed_default") -> None:
        self._store = store
        self._policy_id = policy_id

    def load_policy(self) -> IpsModelPolicy:
        record = self._store.get_active_policy(self._policy_id)
        return IpsModelPolicy.from_config(record.config, record.policy_version)

    def score_single(
        self,
        profile: ListenerProfile,
        freshness_items: tuple[EpisodeFreshnessResult, ...],
        policy: IpsModelPolicy | None = None,
        use_ips_debiasing: bool = True,
    ) -> IpsRankingResult:
        active_policy = policy or self.load_policy()
        return rank_single_request(
            profile=profile,
            freshness_items=freshness_items,
            policy=active_policy,
            use_ips_debiasing=use_ips_debiasing,
        )

    def score_batch(
        self,
        batch_items: list[IpsRankBatchItem],
        policy: IpsModelPolicy | None = None,
        use_ips_debiasing: bool = True,
    ) -> list[IpsRankingResult]:
        active_policy = policy or self.load_policy()
        return rank_batch_requests(
            batch_items=batch_items,
            policy=active_policy,
            use_ips_debiasing=use_ips_debiasing,
        )

    @staticmethod
    def compute_stable_softmax(logits: list[float]) -> tuple[list[float], float]:
        return stable_softmax(logits)

    @staticmethod
    def compute_stable_logsumexp(logits: list[float]) -> float:
        return stable_logsumexp(logits)

    @staticmethod
    def compute_stable_sigmoid(logit: float) -> float:
        return stable_sigmoid(logit)
