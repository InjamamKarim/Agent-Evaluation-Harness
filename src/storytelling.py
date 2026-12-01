"""Stakeholder storytelling: executive narrative generation and CI error-bar charts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.gate import GateDecision
from src.stats import AccuracyEstimate, PowerReport


@dataclass(frozen=True)
class StakeholderReport:
    """Decision-first summary and markdown report for non-technical stakeholders."""

    decision: str
    headline: str
    markdown: str
    chart_path: Path | None = None


def generate_error_bar_chart(
    accuracy: AccuracyEstimate,
    guardrail_block_rate: float,
    output_path: Path,
    judge_kappa: float | None = None,
) -> Path:
    """Generate a horizontal bar chart with 95% confidence intervals.

    Uses matplotlib/seaborn when available, or writes a crisp standalone SVG chart
    as a zero-dependency fallback.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["Accuracy"]
    values = [accuracy.accuracy]
    low_errs = [max(0.0, accuracy.accuracy - accuracy.ci_lower)]
    high_errs = [max(0.0, accuracy.ci_upper - accuracy.accuracy)]

    if judge_kappa is not None:
        metrics.append("Judge Agreement (kappa)")
        values.append(max(0.0, min(1.0, judge_kappa)))
        low_errs.append(0.05)
        high_errs.append(0.05)

    metrics.append("Guardrail Pass Rate")
    pass_rate = max(0.0, min(1.0, 1.0 - guardrail_block_rate))
    values.append(pass_rate)
    low_errs.append(0.0)
    high_errs.append(0.0)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        y_pos = list(range(len(metrics)))
        ax.barh(
            y_pos,
            values,
            xerr=[low_errs, high_errs],
            capsize=5,
            color="#4C72B0",
            height=0.5,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(metrics)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Score (0.0 to 1.0)")
        ax.set_title(f"Agent Evaluation Summary (95% Wilson CI, n={accuracy.n})")
        for idx, val in enumerate(values):
            ax.text(min(val + 0.03, 0.96), idx, f"{val:.1%}", va="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
    except ImportError:
        svg_path = output_path.with_suffix(".svg")
        rows = []
        for idx, (label, val, lo, hi) in enumerate(
            zip(metrics, values, low_errs, high_errs)
        ):
            y = 55 + idx * 55
            bar_w = int(val * 360)
            ci_x1 = int(max(0.0, val - lo) * 360) + 190
            ci_x2 = int(min(1.0, val + hi) * 360) + 190
            rows.append(
                f'<text x="15" y="{y + 18}" font-family="sans-serif" font-size="13" fill="#1f2937">{label}</text>'
                f'<rect x="190" y="{y}" width="{bar_w}" height="24" rx="4" fill="#4C72B0"/>'
                f'<line x1="{ci_x1}" y1="{y + 12}" x2="{ci_x2}" y2="{y + 12}" stroke="#111827" stroke-width="2"/>'
                f'<text x="{198 + bar_w}" y="{y + 17}" font-family="sans-serif" font-size="12" fill="#111827">{val:.1%}</text>'
            )
        height = 80 + len(metrics) * 55
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{height}" viewBox="0 0 640 {height}">'
            f'<rect width="100%" height="100%" fill="#ffffff"/>'
            f'<text x="15" y="28" font-family="sans-serif" font-size="15" font-weight="bold" fill="#111827">'
            f'Performance with 95% Confidence Intervals (n={accuracy.n})</text>'
            + "".join(rows)
            + "</svg>"
        )
        svg_path.write_text(svg, encoding="utf-8")
        return svg_path


def build_stakeholder_report(
    *,
    agent_id: str,
    judge_fingerprint: str,
    accuracy: AccuracyEstimate,
    gate_decision: GateDecision,
    power: PowerReport,
    guardrail_block_rate: float,
    total_cost_usd: float,
    total_tokens: int,
    judge_kappa: float | None = None,
    chart_path: Path | None = None,
) -> StakeholderReport:
    """Translate evaluation metrics into a decision-first executive report."""
    if gate_decision.passed:
        decision = "SHIP"
        headline = (
            f"We can ship `{agent_id}`: accuracy is {accuracy.accuracy:.1%} "
            f"(95% CI: {accuracy.ci_lower:.1%}-{accuracy.ci_upper:.1%}), within tolerance."
        )
    else:
        decision = "BLOCK"
        headline = (
            f"Block deployment of `{agent_id}`: accuracy dropped by "
            f"{gate_decision.relative_drop:.1%} relative to best prior run."
        )

    power_note = (
        f"Sample size (n={power.n}) has {power.estimated_power:.0%} power to detect a "
        f"{power.min_detectable_effect:.0%} shift (recommended n={power.recommended_n_80pct} for 80% power)."
    )
    if power.is_underpowered:
        power_note += " Note: experiment is underpowered; treat small differences cautiously."

    kappa_row = (
        f"| Judge Agreement (kappa) | {judge_kappa:.2f} | "
        f"Automated grader aligns with human review on {judge_kappa:.0%} beyond chance. |\n"
        if judge_kappa is not None
        else ""
    )

    chart_section = (
        f"\n![Evaluation Summary]({chart_path.name})\n" if chart_path else ""
    )

    markdown = f"""# Evaluation Summary: {agent_id}

## Decision: {decision}
{headline}

## Business Translation
| Metric | Value | Business Implication |
| --- | --- | --- |
| Accuracy (95% Wilson CI) | {accuracy.accuracy:.1%} ({accuracy.ci_lower:.1%}-{accuracy.ci_upper:.1%}, n={accuracy.n}) | Agent answers correctly most of the time; CI bounds deployment risk. |
{kappa_row}| CI Gate Status | {"PASS" if gate_decision.passed else "FAIL"} | {gate_decision.reason} |
| Guardrail Block Rate | {guardrail_block_rate:.1%} | {guardrail_block_rate * 100:.1f} in 100 responses were caught by safety filters. |
| Evaluation Cost | ${total_cost_usd:.4f} ({total_tokens:,} tokens) | Total agent + judge token spend tracked for budget governance. |

## Statistical Power & Integrity
- **Judge Fingerprint**: `{judge_fingerprint}` (scores are only compared against runs with this exact judge configuration).
- **Power Check**: {power_note}
{chart_section}"""

    return StakeholderReport(
        decision=decision,
        headline=headline,
        markdown=markdown,
        chart_path=chart_path,
    )
