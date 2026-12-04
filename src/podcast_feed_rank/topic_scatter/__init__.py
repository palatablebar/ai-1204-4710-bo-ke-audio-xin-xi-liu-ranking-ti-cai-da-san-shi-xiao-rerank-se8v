"""播客题材与主播滑窗 MMR 多样性打散、异构相关性与时效分 RRF 校准融合模块。"""

from podcast_feed_rank.topic_scatter.contracts import (
    FusedCandidate,
    ScatterOutcome,
    ScatteredFeedItem,
    TopicScatterPolicy,
)
from podcast_feed_rank.topic_scatter.service import TopicScatterService

__all__ = [
    "FusedCandidate",
    "ScatterOutcome",
    "ScatteredFeedItem",
    "TopicScatterPolicy",
    "TopicScatterService",
]
