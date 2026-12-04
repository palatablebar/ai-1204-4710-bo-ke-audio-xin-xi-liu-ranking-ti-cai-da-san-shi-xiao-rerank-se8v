"""温度缩放与保序回归（PAVA）概率校准、ECE 度量及 OOD 低质异常拒推引擎。"""

from __future__ import annotations

import math

from podcast_feed_rank.ips_ctr_model.contracts import IpsScoredCandidate
from podcast_feed_rank.prob_calibrator.contracts import (
    CalibratedCandidate,
    CalibrationOutcome,
    CalibrationPolicy,
    CalibrationSample,
    FeatureBaseline,
    IsotonicBlock,
)

PROB_EPS = 1e-6


def _safe_logit(prob: float) -> float:
    clamped = max(PROB_EPS, min(1.0 - PROB_EPS, prob))
    return math.log(clamped / (1.0 - clamped))


def _safe_sigmoid(logit: float) -> float:
    if logit >= 0.0:
        if logit > 700.0:
            return 1.0
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    if logit < -700.0:
        return 0.0
    z = math.exp(logit)
    return z / (1.0 + z)


def apply_temperature_scaling(raw_prob: float, temperature: float) -> float:
    """对未校准概率执行温度缩放：sigmoid(logit(p) / T)。"""
    temp = max(0.05, float(temperature))
    return _safe_sigmoid(_safe_logit(raw_prob) / temp)


def compute_ece(
    probs: list[float],
    labels: list[int],
    num_bins: int = 10,
) -> float:
    """计算等宽分桶 Expected Calibration Error (ECE)。"""
    if not probs or len(probs) != len(labels):
        return 0.0
    bins = max(2, int(num_bins))
    bucket_probs: list[list[float]] = [[] for _ in range(bins)]
    bucket_labels: list[list[int]] = [[] for _ in range(bins)]

    for p, y in zip(probs, labels):
        clamped = max(0.0, min(1.0, float(p)))
        idx = min(bins - 1, int(clamped * bins))
        bucket_probs[idx].append(clamped)
        bucket_labels[idx].append(1 if y > 0 else 0)

    total = float(len(probs))
    ece = 0.0
    for b_p, b_y in zip(bucket_probs, bucket_labels):
        if not b_p:
            continue
        avg_conf = sum(b_p) / len(b_p)
        avg_acc = sum(b_y) / len(b_y)
        ece += (len(b_p) / total) * abs(avg_conf - avg_acc)
    return ece


def _binary_nll(probs: list[float], labels: list[int]) -> float:
    if not probs:
        return 0.0
    loss = 0.0
    for p, y in zip(probs, labels):
        q = max(PROB_EPS, min(1.0 - PROB_EPS, p))
        loss -= math.log(q) if y > 0 else math.log(1.0 - q)
    return loss / len(probs)


def fit_temperature_scaling(
    samples: tuple[CalibrationSample, ...],
    min_temp: float = 0.25,
    max_temp: float = 6.0,
) -> float:
    """使用黄金分割搜索最小化二元负对数似然（NLL），求解最优温度系数 T。"""
    if len(samples) < 4:
        return 1.0
    raw_probs = [s.raw_prob for s in samples]
    labels = [s.label for s in samples]

    def objective(temp: float) -> float:
        scaled = [apply_temperature_scaling(p, temp) for p in raw_probs]
        return _binary_nll(scaled, labels)

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    lo, hi = min_temp, max_temp
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = objective(c), objective(d)

    for _ in range(42):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - phi * (hi - lo)
            fc = objective(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + phi * (hi - lo)
            fd = objective(d)
    return (lo + hi) * 0.5


def fit_isotonic_pava(samples: tuple[CalibrationSample, ...]) -> tuple[IsotonicBlock, ...]:
    """采用 Pool Adjacent Violators Algorithm (PAVA) 拟合单调非降保序校准分块。"""
    if not samples:
        return ()
    ordered = sorted(samples, key=lambda item: item.raw_prob)
    blocks: list[list[float]] = []
    # 每块格式: [lower, upper, sum_y, weight]
    for s in ordered:
        blocks.append([s.raw_prob, s.raw_prob, float(s.label), 1.0])
        while len(blocks) >= 2:
            prev = blocks[-2]
            curr = blocks[-1]
            if (prev[2] / prev[3]) > (curr[2] / curr[3]):
                prev[1] = curr[1]
                prev[2] += curr[2]
                prev[3] += curr[3]
                blocks.pop()
            else:
                break
    return tuple(
        IsotonicBlock(
            lower_bound=b[0],
            upper_bound=b[1],
            calibrated_value=max(0.0, min(1.0, b[2] / b[3])),
            weight=int(b[3]),
        )
        for b in blocks
    )


def predict_isotonic_prob(raw_prob: float, blocks: tuple[IsotonicBlock, ...]) -> float:
    """在单调保序分块上执行分段线性插值预测。"""
    if not blocks:
        return max(0.0, min(1.0, raw_prob))
    if raw_prob <= blocks[0].upper_bound:
        return blocks[0].calibrated_value
    if raw_prob >= blocks[-1].lower_bound:
        return blocks[-1].calibrated_value
    for idx in range(len(blocks) - 1):
        left = blocks[idx]
        right = blocks[idx + 1]
        if left.lower_bound <= raw_prob <= left.upper_bound:
            return left.calibrated_value
        if left.upper_bound < raw_prob < right.lower_bound:
            span = max(right.lower_bound - left.upper_bound, 1e-9)
            ratio = (raw_prob - left.upper_bound) / span
            return left.calibrated_value + ratio * (right.calibrated_value - left.calibrated_value)
    return blocks[-1].calibrated_value


def compute_ood_anomaly_score(
    candidate: IpsScoredCandidate,
    baselines: dict[str, FeatureBaseline],
) -> tuple[float, list[str]]:
    """计算单集音频质量、时长与历史完播表现的分布外偏离度（OOD Score）。"""
    ep = candidate.freshness_item.episode
    reasons: list[str] = []
    z_components: list[float] = []

    dur_base = baselines.get("duration_sec", FeatureBaseline(mean=2400.0, std=950.0))
    dur_z = abs(ep.duration_sec - dur_base.mean) / dur_base.std
    z_components.append(dur_z)
    if dur_z >= 3.5:
        reasons.append(f"duration_ood(z={dur_z:.2f})")

    snr_base = baselines.get("audio_snr_db", FeatureBaseline(mean=32.0, std=5.5))
    # 仅对底噪严重恶化（显著低于基线均值）施加 OOD 惩罚，高信噪比录棚音质不惩罚
    snr_deficit_z = max(0.0, (snr_base.mean - ep.audio_snr_db) / snr_base.std)
    z_components.append(snr_deficit_z)
    if snr_deficit_z >= 3.0:
        reasons.append(f"audio_snr_ood(snr={ep.audio_snr_db:.1f}dB,z={snr_deficit_z:.2f})")

    if ep.logged_completion < 0.10 and ep.logged_ctr < 0.02:
        z_components.append(3.8)
        reasons.append("extreme_low_quality_history")

    ood_score = math.sqrt(sum(z * z for z in z_components)) if z_components else 0.0
    return ood_score, reasons


def calibrate_candidates(
    candidates: tuple[IpsScoredCandidate, ...],
    policy: CalibrationPolicy,
    auto_fit_temperature: bool = True,
) -> CalibrationOutcome:
    """执行温度缩放 + 保序校准，计算校准前后 ECE，并标记异常低置信 OOD 单集。"""
    samples = policy.calibration_samples
    fitted_temp = (
        fit_temperature_scaling(samples)
        if auto_fit_temperature and len(samples) >= 4
        else policy.temperature
    )
    iso_blocks = fit_isotonic_pava(samples)

    if samples:
        raw_s = [s.raw_prob for s in samples]
        labels_s = [s.label for s in samples]
        ece_before = compute_ece(raw_s, labels_s, num_bins=policy.ece_bins)
        cal_s = [
            (1.0 - policy.isotonic_weight) * apply_temperature_scaling(p, fitted_temp)
            + policy.isotonic_weight * predict_isotonic_prob(p, iso_blocks)
            for p in raw_s
        ]
        ece_after = compute_ece(cal_s, labels_s, num_bins=policy.ece_bins)
    else:
        ece_before = 0.0
        ece_after = 0.0

    kept: list[CalibratedCandidate] = []
    rejected: list[CalibratedCandidate] = []

    for cand in candidates:
        raw_p = cand.raw_completion_prob
        temp_p = apply_temperature_scaling(raw_p, fitted_temp)
        iso_p = predict_isotonic_prob(raw_p, iso_blocks) if iso_blocks else temp_p
        # 若极端负 logit 导致 raw_p 接近 0，温度缩放已逼近 0，不应被保序桶下限抬高
        if raw_p < 1e-4:
            cal_p = temp_p
        else:
            cal_p = (1.0 - policy.isotonic_weight) * temp_p + policy.isotonic_weight * iso_p
        cal_p = max(0.0, min(1.0, cal_p))

        ood_score, ood_reasons = compute_ood_anomaly_score(cand, policy.feature_baselines)
        if cal_p < policy.min_confidence_prob:
            ood_reasons.append(f"low_calibrated_prob({cal_p:.4f}<{policy.min_confidence_prob:.2f})")

        is_rejected = (ood_score >= policy.ood_zscore_threshold) or (cal_p < policy.min_confidence_prob)
        reason_str = ";".join(ood_reasons) if is_rejected else None

        item = CalibratedCandidate(
            scored_candidate=cand,
            temperature_prob=temp_p,
            isotonic_prob=iso_p,
            calibrated_prob=cal_p,
            ood_score=ood_score,
            ood_rejected=is_rejected,
            rejection_reason=reason_str,
        )
        if is_rejected:
            rejected.append(item)
        else:
            kept.append(item)

    kept.sort(key=lambda item: (-item.calibrated_prob, item.episode_id))
    return CalibrationOutcome(
        policy_version=policy.policy_version,
        fitted_temperature=fitted_temp,
        ece_before=ece_before,
        ece_after=ece_after,
        kept=tuple(kept),
        rejected=tuple(rejected),
        isotonic_blocks=iso_blocks,
    )
