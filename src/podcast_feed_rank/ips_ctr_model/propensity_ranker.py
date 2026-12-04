"""IPS 位置倾向去偏精排、数值稳定 Softmax/LogSumExp 与严格批不变推理引擎。"""

from __future__ import annotations

import math

from podcast_feed_rank.freshness_decay.contracts import EpisodeFreshnessResult
from podcast_feed_rank.ips_ctr_model.contracts import (
    IpsModelPolicy,
    IpsRankBatchItem,
    IpsRankingResult,
    IpsScoredCandidate,
)
from podcast_feed_rank.listener_context.contracts import ListenerProfile


def stable_sigmoid(logit: float) -> float:
    """数值稳定 Sigmoid，对极端正负 Logits（如 ±300、±500）无溢出且有限。"""
    if not math.isfinite(logit):
        raise ValueError(f"Non-finite logit received: {logit}")
    if logit >= 0.0:
        if logit > 700.0:
            return 1.0
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    if logit < -700.0:
        return 0.0
    z = math.exp(logit)
    return z / (1.0 + z)


def stable_logsumexp(logits: list[float]) -> float:
    """基于最大值平移的数值稳定 LogSumExp，避免 exp(±300) 上溢或下溢归零导致 -inf。"""
    if not logits:
        return 0.0
    for val in logits:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit in stable_logsumexp: {val}")
    max_val = max(logits)
    acc = 0.0
    for val in logits:
        diff = val - max_val
        if diff > -745.0:
            acc += math.exp(diff)
    return max_val + math.log(acc)


def stable_softmax(logits: list[float]) -> tuple[list[float], float]:
    """数值稳定 Softmax，返回 (归一化权重列表, logsumexp)，满足所有权重有限且和为 1。"""
    if not logits:
        return [], 0.0
    lse = stable_logsumexp(logits)
    weights: list[float] = []
    for val in logits:
        diff = val - lse
        if diff < -745.0:
            weights.append(0.0)
        else:
            weights.append(math.exp(diff))
    total = sum(weights)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits], lse
    return [w / total for w in weights], lse


def compute_ips_debiased_signals(
    logged_ctr: float,
    logged_completion: float,
    logged_position: int,
    policy: IpsModelPolicy,
) -> tuple[float, float, float, float]:
    """计算曝光位置倾向 propensity、IPS 逆概率权重与去偏后的点击/完播压缩信号。"""
    propensity = policy.propensity_for_position(logged_position)
    ips_weight = 1.0 / propensity
    max_ips = 1.0 / policy.propensity_floor

    raw_debiased_ctr = max(0.0, logged_ctr) * ips_weight
    raw_debiased_comp = max(0.0, logged_completion) * (0.5 + 0.5 * ips_weight)

    # 采用对数有界压缩将 IPS 放大的低位有机命中映射至 [0, 1] 稳定区间
    debiased_ctr = math.log1p(raw_debiased_ctr) / math.log1p(0.35 * max_ips)
    debiased_comp = math.log1p(raw_debiased_comp) / math.log1p(0.5 + 0.5 * max_ips)
    return (
        propensity,
        ips_weight,
        min(1.5, max(0.0, debiased_ctr)),
        min(1.5, max(0.0, debiased_comp)),
    )


def _compute_duration_fit(episode_duration_sec: int, preferred_duration_sec: int, tolerance_sec: int) -> float:
    gap = abs(episode_duration_sec - preferred_duration_sec)
    scale = max(float(tolerance_sec), 300.0)
    return math.exp(-((gap / scale) ** 2) * 0.5)


def _compute_audio_quality_norm(audio_snr_db: float) -> float:
    return max(0.0, min(1.0, (audio_snr_db - 15.0) / 25.0))


def score_candidate_logit(
    profile: ListenerProfile,
    freshness_item: EpisodeFreshnessResult,
    policy: IpsModelPolicy,
    use_ips_debiasing: bool = True,
) -> tuple[float, float, float, float, float, dict[str, float]]:
    """计算单条候选单集的精排 logit，不依赖同批其他请求或其他候选统计量。"""
    ep = freshness_item.episode
    if use_ips_debiasing:
        propensity, ips_weight, debiased_ctr, debiased_comp = compute_ips_debiased_signals(
            logged_ctr=ep.logged_ctr,
            logged_completion=ep.logged_completion,
            logged_position=ep.logged_position,
            policy=policy,
        )
    else:
        propensity = 1.0
        ips_weight = 1.0
        debiased_ctr = max(0.0, ep.logged_ctr)
        debiased_comp = max(0.0, ep.logged_completion)

    topic_aff = profile.topic_affinity.get(ep.topic, 0.12)
    creator_aff = profile.creator_affinity.get(ep.creator_id, 0.0)
    duration_fit = _compute_duration_fit(
        ep.duration_sec,
        profile.preferred_duration_sec,
        profile.scene_profile.duration_tolerance_sec,
    )
    audio_norm = _compute_audio_quality_norm(ep.audio_snr_db)
    scene_bonus = profile.scene_profile.topic_priors.get(ep.topic, 0.05) + 0.15 * creator_aff
    freshness_prior = min(1.5, max(0.0, freshness_item.freshness_score))

    w = policy.weights
    breakdown = {
        "topic_affinity": w.get("topic_affinity", 1.45) * topic_aff,
        "listener_completion": w.get("listener_completion", 1.15) * profile.recency_weighted_completion,
        "ips_ctr_signal": w.get("ips_ctr_signal", 1.60) * debiased_ctr,
        "ips_completion_signal": w.get("ips_completion_signal", 1.35) * debiased_comp,
        "duration_fit": w.get("duration_fit", 0.75) * duration_fit,
        "audio_quality": w.get("audio_quality", 0.85) * audio_norm,
        "scene_bonus": w.get("scene_bonus", 0.60) * scene_bonus,
        "freshness_prior": w.get("freshness_prior", 0.50) * freshness_prior,
    }
    raw_logit = (policy.bias + sum(breakdown.values())) * policy.logit_scale + ep.base_logit_offset
    return raw_logit, propensity, ips_weight, debiased_ctr, debiased_comp, breakdown


def rank_single_request(
    profile: ListenerProfile,
    freshness_items: tuple[EpisodeFreshnessResult, ...],
    policy: IpsModelPolicy,
    use_ips_debiasing: bool = True,
) -> IpsRankingResult:
    """单条听众请求精排推理：保证严格确定性排序与有限数值输出。"""
    if not freshness_items:
        return IpsRankingResult(
            request_id=profile.request_id,
            listener_id=profile.listener_id,
            policy_version=policy.policy_version,
            logsumexp_value=0.0,
            candidates=(),
        )

    # 先按 episode_id 规范化顺序，彻底消除候选输入排列顺序对浮点累加的影响
    ordered_items = sorted(freshness_items, key=lambda item: item.episode.episode_id)
    raw_records = []
    logits: list[float] = []

    for item in ordered_items:
        logit, prop, ips_w, d_ctr, d_comp, breakdown = score_candidate_logit(
            profile=profile,
            freshness_item=item,
            policy=policy,
            use_ips_debiasing=use_ips_debiasing,
        )
        logits.append(logit)
        raw_records.append((item, logit, prop, ips_w, d_ctr, d_comp, breakdown))

    softmax_weights, lse = stable_softmax(logits)
    scored: list[IpsScoredCandidate] = []
    for (item, logit, prop, ips_w, d_ctr, d_comp, breakdown), sm_w in zip(raw_records, softmax_weights):
        prob = stable_sigmoid(logit)
        scored.append(
            IpsScoredCandidate(
                freshness_item=item,
                propensity=prop,
                ips_weight=ips_w,
                debiased_ctr=d_ctr,
                debiased_completion=d_comp,
                raw_logit=logit,
                raw_completion_prob=prob,
                softmax_weight=sm_w,
                feature_breakdown=breakdown,
            )
        )

    scored.sort(key=lambda cand: (-cand.raw_logit, cand.episode_id))
    return IpsRankingResult(
        request_id=profile.request_id,
        listener_id=profile.listener_id,
        policy_version=policy.policy_version,
        logsumexp_value=lse,
        candidates=tuple(scored),
    )


def rank_batch_requests(
    batch_items: list[IpsRankBatchItem],
    policy: IpsModelPolicy,
    use_ips_debiasing: bool = True,
) -> list[IpsRankingResult]:
    """批量拼批推理：每条请求严格独立计算，与单条请求推理结果逐项比特级一致。"""
    return [
        rank_single_request(
            profile=item.profile,
            freshness_items=item.freshness_items,
            policy=policy,
            use_ips_debiasing=use_ips_debiasing,
        )
        for item in batch_items
    ]
