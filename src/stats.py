"""Statistical rigor: Wilson CIs, McNemar's test, paired bootstrap, Holm-Bonferroni, kappa CI, and power analysis."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True)
class AccuracyEstimate:
    """Point estimate and Wilson score confidence interval."""

    accuracy: float
    ci_lower: float
    ci_upper: float
    n: int
    successes: int
    confidence: float = 0.95

    def __str__(self) -> str:
        pct = int(round(self.confidence * 100))
        return (
            f"Accuracy: {self.accuracy:.4f} "
            f"({pct}% CI: {self.ci_lower:.4f}-{self.ci_upper:.4f}, n={self.n})"
        )


@dataclass(frozen=True)
class McNemarResult:
    """Result of McNemar's paired significance test."""

    b_baseline_only: int  # Baseline passed, candidate failed
    c_candidate_only: int  # Baseline failed, candidate passed
    p_value: float
    significant: bool
    alpha: float = 0.05


@dataclass(frozen=True)
class BootstrapDeltaResult:
    """Paired bootstrap estimate and confidence interval for accuracy delta (candidate - baseline)."""

    delta: float
    ci_lower: float
    ci_upper: float
    n: int
    n_resamples: int
    confidence: float = 0.95
    statistically_nonzero: bool = False


@dataclass(frozen=True)
class PowerReport:
    """Statistical power analysis for sample size adequacy (both unpaired and paired)."""

    n: int
    estimated_power: float
    recommended_n_80pct: int
    min_detectable_effect: float
    is_underpowered: bool
    paired_estimated_power: float | None = None
    paired_recommended_n_80pct: int | None = None


@dataclass(frozen=True)
class KappaEstimate:
    """Cohen's kappa agreement with asymptotic standard error and confidence interval."""

    kappa: float
    std_error: float
    ci_lower: float
    ci_upper: float
    observed_agreement: float
    expected_agreement: float
    n: int
    confidence: float = 0.95


@dataclass(frozen=True)
class LatencySummary:
    """Summary percentiles for end-to-end latency in milliseconds."""

    n: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


def _z_score(confidence: float) -> float:
    alpha = 1.0 - confidence
    return NormalDist().inv_cdf(1.0 - alpha / 2.0)


def wilson_ci(
    scores: list[bool],
    confidence: float = 0.95,
) -> AccuracyEstimate:
    """Compute accuracy and Wilson score confidence interval.

    Wilson score intervals are robust for binary pass/fail outcomes, especially
    at small sample sizes (n < 100) or proportions near 0 or 1.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot compute confidence interval on an empty score list.")
    successes = sum(1 for s in scores if s)
    p = successes / n
    z = _z_score(confidence)
    z2 = z * z

    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom

    return AccuracyEstimate(
        accuracy=round(p, 4),
        ci_lower=round(max(0.0, center - margin), 4),
        ci_upper=round(min(1.0, center + margin), 4),
        n=n,
        successes=successes,
        confidence=confidence,
    )


def wilson_proportion_ci(
    successes: int,
    n: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute Wilson CI bounds (lower, upper) directly from counts."""
    if n <= 0:
        return (0.0, 1.0)
    est = wilson_ci([True] * successes + [False] * max(0, n - successes), confidence=confidence)
    return (est.ci_lower, est.ci_upper)


def mcnemar_test(
    baseline_scores: list[bool],
    candidate_scores: list[bool],
    alpha: float = 0.05,
) -> McNemarResult:
    """Run McNemar's paired test comparing two variants on the same golden set."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must have equal length.")

    b = sum(1 for base, cand in zip(baseline_scores, candidate_scores) if base and not cand)
    c = sum(1 for base, cand in zip(baseline_scores, candidate_scores) if not base and cand)
    discordant = b + c

    if discordant == 0:
        return McNemarResult(
            b_baseline_only=0,
            c_candidate_only=0,
            p_value=1.0,
            significant=False,
            alpha=alpha,
        )

    if discordant <= 25:
        # Exact two-sided binomial test under H0: p = 0.5
        k = min(b, c)
        tail = sum(math.comb(discordant, i) * (0.5**discordant) for i in range(0, k + 1))
        p_value = min(1.0, 2.0 * tail)
    else:
        # Continuity-corrected chi-square approximation
        chi2 = ((abs(b - c) - 1.0) ** 2) / discordant
        z = math.sqrt(chi2)
        p_value = 2.0 * (1.0 - NormalDist().cdf(z))

    return McNemarResult(
        b_baseline_only=b,
        c_candidate_only=c,
        p_value=round(p_value, 6),
        significant=p_value < alpha,
        alpha=alpha,
    )


def paired_bootstrap_delta(
    baseline_scores: list[bool],
    candidate_scores: list[bool],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapDeltaResult:
    """Compute a deterministic paired bootstrap CI for delta = acc(candidate) - acc(baseline)."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must have equal length.")
    n = len(baseline_scores)
    if n == 0:
        raise ValueError("Cannot run paired bootstrap on empty score lists.")

    diffs = [int(c) - int(b) for b, c in zip(baseline_scores, candidate_scores)]
    point_delta = sum(diffs) / n

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_deltas.append(sample_sum / n)

    boot_deltas.sort()
    alpha = 1.0 - confidence
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)
    ci_lo = boot_deltas[lo_idx]
    ci_hi = boot_deltas[hi_idx]

    return BootstrapDeltaResult(
        delta=round(point_delta, 4),
        ci_lower=round(ci_lo, 4),
        ci_upper=round(ci_hi, 4),
        n=n,
        n_resamples=n_resamples,
        confidence=confidence,
        statistically_nonzero=(ci_lo > 0.0) or (ci_hi < 0.0),
    )


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust p-values using Holm-Bonferroni step-down family-wise error rate control.

    Essential for ablation studies where multiple candidate configurations are
    tested against the same baseline simultaneously.
    """
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def power_analysis(
    n: int,
    baseline_acc: float = 0.85,
    min_detectable_effect: float = 0.05,
    alpha: float = 0.05,
    target_power: float = 0.80,
    discordance_rate: float | None = None,
) -> PowerReport:
    """Calculate both unpaired two-proportion power and paired McNemar power.

    When evaluating two variants on the exact same golden set, paired McNemar
    power is substantially higher than unpaired power because item-level
    difficulty variance cancels out.
    """
    if n <= 0:
        raise ValueError("Sample size n must be positive.")

    p1 = baseline_acc
    p2 = max(0.01, min(0.99, baseline_acc - min_detectable_effect))
    p_bar = (p1 + p2) / 2.0
    se_null = math.sqrt(2.0 * p_bar * (1.0 - p_bar) / n)
    se_alt = math.sqrt((p1 * (1.0 - p1) + p2 * (1.0 - p2)) / n)

    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_beta = (abs(p1 - p2) - z_alpha * se_null) / max(se_alt, 1e-9)
    est_power = NormalDist().cdf(z_beta)

    z_target = NormalDist().inv_cdf(target_power)
    num = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_target * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    rec_n = math.ceil(num / max((p1 - p2) ** 2, 1e-9))

    # Paired McNemar power (Connor 1987 normal approximation)
    delta = abs(p1 - p2)
    # Default discordant proportion assumes modest off-diagonal flips beyond net delta
    p_disc = (
        discordance_rate
        if discordance_rate is not None
        else min(0.95, max(delta + 0.04, 1.5 * delta))
    )
    se_disc_null = math.sqrt(p_disc / n)
    se_disc_alt = math.sqrt(max(p_disc - delta * delta, 1e-9) / n)
    z_beta_paired = (delta - z_alpha * se_disc_null) / max(se_disc_alt, 1e-9)
    paired_power = NormalDist().cdf(z_beta_paired)

    paired_num = (
        z_alpha * math.sqrt(p_disc)
        + z_target * math.sqrt(max(p_disc - delta * delta, 1e-9))
    ) ** 2
    paired_rec_n = math.ceil(paired_num / max(delta * delta, 1e-9))

    return PowerReport(
        n=n,
        estimated_power=round(est_power, 4),
        recommended_n_80pct=rec_n,
        min_detectable_effect=min_detectable_effect,
        is_underpowered=paired_power < target_power,
        paired_estimated_power=round(paired_power, 4),
        paired_recommended_n_80pct=paired_rec_n,
    )


def cohens_kappa_ci(
    judge_verdicts: list[bool],
    human_labels: list[bool],
    confidence: float = 0.95,
) -> KappaEstimate:
    """Compute Cohen's kappa along with its asymptotic standard error and CI."""
    if len(judge_verdicts) != len(human_labels):
        raise ValueError("judge_verdicts and human_labels must have equal length.")
    n = len(judge_verdicts)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty inputs.")

    tp = sum(1 for j, h in zip(judge_verdicts, human_labels) if j and h)
    tn = sum(1 for j, h in zip(judge_verdicts, human_labels) if not j and not h)
    fp = sum(1 for j, h in zip(judge_verdicts, human_labels) if j and not h)
    fn = sum(1 for j, h in zip(judge_verdicts, human_labels) if not j and h)

    po = (tp + tn) / n
    p_judge_pos = (tp + fp) / n
    p_human_pos = (tp + fn) / n
    p_judge_neg = (tn + fn) / n
    p_human_neg = (tn + fp) / n
    pe = (p_judge_pos * p_human_pos) + (p_judge_neg * p_human_neg)

    if pe >= 1.0:
        kappa = 1.0 if po == 1.0 else 0.0
        se = 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
        # Asymptotic standard error (Fleiss, Cohen & Everitt 1969 approximation)
        se = math.sqrt(max(po * (1.0 - po), 1e-12) / (n * ((1.0 - pe) ** 2)))

    z = _z_score(confidence)
    ci_lo = max(-1.0, kappa - z * se)
    ci_hi = min(1.0, kappa + z * se)

    return KappaEstimate(
        kappa=round(kappa, 4),
        std_error=round(se, 4),
        ci_lower=round(ci_lo, 4),
        ci_upper=round(ci_hi, 4),
        observed_agreement=round(po, 4),
        expected_agreement=round(pe, 4),
        n=n,
        confidence=confidence,
    )


def latency_percentiles(latencies_ms: list[float]) -> LatencySummary:
    """Compute latency mean, p50, p95, p99, and max in milliseconds."""
    if not latencies_ms:
        return LatencySummary(n=0, mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, p99_ms=0.0, max_ms=0.0)
    ordered = sorted(float(x) for x in latencies_ms)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil((p / 100.0) * n) - 1))
        return round(ordered[idx], 2)

    return LatencySummary(
        n=n,
        mean_ms=round(sum(ordered) / n, 2),
        p50_ms=_pct(50.0),
        p95_ms=_pct(95.0),
        p99_ms=_pct(99.0),
        max_ms=round(ordered[-1], 2),
    )
