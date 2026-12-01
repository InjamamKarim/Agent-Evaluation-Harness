"""Statistical rigor: Wilson score CIs, McNemar's paired test, and power analysis."""

from __future__ import annotations

import math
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
class PowerReport:
    """Statistical power analysis for sample size adequacy."""

    n: int
    estimated_power: float
    recommended_n_80pct: int
    min_detectable_effect: float
    is_underpowered: bool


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


def power_analysis(
    n: int,
    baseline_acc: float = 0.85,
    min_detectable_effect: float = 0.05,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> PowerReport:
    """Calculate statistical power for a two-proportion / shift test before running evals."""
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

    return PowerReport(
        n=n,
        estimated_power=round(est_power, 4),
        recommended_n_80pct=rec_n,
        min_detectable_effect=min_detectable_effect,
        is_underpowered=est_power < target_power,
    )
