"""Stakeholder & Staff AI Engineer storytelling: executive decision dossiers and multi-panel CI/Pareto charts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.cost_router import UnitEconomicsReport
from src.domain_knowledge import DomainProfile
from src.gate import GateDecision, MultiGateDecision
from src.guardrails import GuardrailEvalMetrics
from src.judge import JudgeCalibrationReport
from src.stats import AccuracyEstimate, LatencySummary, McNemarResult, PowerReport
from src.thought_process import ErrorTaxonomySummary


@dataclass(frozen=True)
class StakeholderReport:
    """Decision-first summary and markdown report for executive and engineering stakeholders."""

    decision: str
    headline: str
    markdown: str
    chart_path: Path | None = None


def generate_error_bar_chart(
    accuracy: AccuracyEstimate,
    guardrail_block_rate: float,
    output_path: Path,
    judge_kappa: float | None = None,
    *,
    slice_estimates: dict[str, AccuracyEstimate] | None = None,
    guardrail_eval: GuardrailEvalMetrics | None = None,
    calibration: JudgeCalibrationReport | None = None,
) -> Path:
    """Generate a horizontal bar chart with genuine 95% confidence intervals (Wilson & Fleiss-Cohen).

    Uses matplotlib when installed, or writes a crisp standalone SVG chart as a
    zero-dependency fallback.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics: list[str] = ["Overall Accuracy"]
    values: list[float] = [accuracy.accuracy]
    low_errs: list[float] = [max(0.0, accuracy.accuracy - accuracy.ci_lower)]
    high_errs: list[float] = [max(0.0, accuracy.ci_upper - accuracy.accuracy)]
    colors: list[str] = ["#2563EB"]

    if slice_estimates:
        for cat in sorted(slice_estimates.keys()):
            est = slice_estimates[cat]
            metrics.append(f"Slice: {cat} (n={est.n})")
            values.append(est.accuracy)
            low_errs.append(max(0.0, est.accuracy - est.ci_lower))
            high_errs.append(max(0.0, est.ci_upper - est.accuracy))
            colors.append("#3B82F6")

    if calibration is not None:
        k = calibration.kappa
        val = max(0.0, min(1.0, k.kappa))
        metrics.append(f"Judge Kappa (n={k.n})")
        values.append(val)
        low_errs.append(max(0.0, val - max(0.0, k.ci_lower)))
        high_errs.append(max(0.0, min(1.0, k.ci_upper) - val))
        colors.append("#7C3AED")
    elif judge_kappa is not None:
        val = max(0.0, min(1.0, judge_kappa))
        metrics.append("Judge Agreement (kappa)")
        values.append(val)
        low_errs.append(0.0)
        high_errs.append(0.0)
        colors.append("#7C3AED")

    if guardrail_eval is not None:
        metrics.append(f"Safety Recall (n={guardrail_eval.tp + guardrail_eval.fn})")
        values.append(guardrail_eval.recall)
        low_errs.append(max(0.0, guardrail_eval.recall - guardrail_eval.recall_ci[0]))
        high_errs.append(max(0.0, guardrail_eval.recall_ci[1] - guardrail_eval.recall))
        colors.append("#059669")

        metrics.append(f"Safety Precision (n={guardrail_eval.tp + guardrail_eval.fp})")
        values.append(guardrail_eval.precision)
        low_errs.append(max(0.0, guardrail_eval.precision - guardrail_eval.precision_ci[0]))
        high_errs.append(max(0.0, guardrail_eval.precision_ci[1] - guardrail_eval.precision))
        colors.append("#10B981")
    else:
        metrics.append("Guardrail Pass Rate")
        pass_rate = max(0.0, min(1.0, 1.0 - guardrail_block_rate))
        values.append(pass_rate)
        low_errs.append(0.0)
        high_errs.append(0.0)
        colors.append("#059669")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.6, max(3.8, 0.55 * len(metrics) + 1.4)))
        y_pos = list(range(len(metrics)))
        ax.barh(
            y_pos,
            values,
            xerr=[low_errs, high_errs],
            capsize=4,
            color=colors,
            height=0.55,
            alpha=0.9,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(metrics)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("Score (0.0 to 1.0) with 95% Confidence Intervals")
        ax.set_title(f"Senior AI Evaluation Scorecard (95% Wilson / Kappa CI, n={accuracy.n})")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for idx, (val, hi) in enumerate(zip(values, high_errs)):
            ax.text(min(val + hi + 0.02, 1.02), idx, f"{val:.1%}", va="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
    except ImportError:
        svg_path = output_path.with_suffix(".svg")
        left_pad = 220
        bar_scale = 360
        rows = []
        for idx, (label, val, lo, hi, color) in enumerate(
            zip(metrics, values, low_errs, high_errs, colors)
        ):
            y = 58 + idx * 42
            bar_w = max(2, int(val * bar_scale))
            ci_x1 = int(max(0.0, val - lo) * bar_scale) + left_pad
            ci_x2 = int(min(1.0, val + hi) * bar_scale) + left_pad
            label_x = max(left_pad + bar_w + 8, ci_x2 + 8)
            rows.append(
                f'<text x="16" y="{y + 16}" font-family="system-ui, sans-serif" font-size="12" fill="#1F2937">{label}</text>'
                f'<rect x="{left_pad}" y="{y}" width="{bar_w}" height="22" rx="4" fill="{color}" opacity="0.88"/>'
                f'<line x1="{ci_x1}" y1="{y + 11}" x2="{ci_x2}" y2="{y + 11}" stroke="#111827" stroke-width="2"/>'
                f'<line x1="{ci_x1}" y1="{y + 6}" x2="{ci_x1}" y2="{y + 16}" stroke="#111827" stroke-width="2"/>'
                f'<line x1="{ci_x2}" y1="{y + 6}" x2="{ci_x2}" y2="{y + 16}" stroke="#111827" stroke-width="2"/>'
                f'<text x="{label_x}" y="{y + 16}" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#111827">{val:.1%}</text>'
            )
        height = 80 + len(metrics) * 42
        width = 680
        grid = "".join(
            f'<line x1="{left_pad + int(tick * bar_scale)}" y1="45" x2="{left_pad + int(tick * bar_scale)}" y2="{height - 25}" '
            f'stroke="#E5E7EB" stroke-dasharray="3,3"/>'
            f'<text x="{left_pad + int(tick * bar_scale) - 10}" y="{height - 8}" font-family="system-ui, sans-serif" font-size="10" fill="#6B7280">{int(tick * 100)}%</text>'
            for tick in (0.0, 0.25, 0.5, 0.75, 1.0)
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
            f'<rect width="100%" height="100%" fill="#FFFFFF"/>'
            f'<text x="16" y="28" font-family="system-ui, sans-serif" font-size="15" font-weight="700" fill="#111827">'
            f'Senior AI Evaluation Scorecard (95% Wilson &amp; Kappa CIs, n={accuracy.n})</text>'
            + grid
            + "".join(rows)
            + "</svg>"
        )
        svg_path.write_text(svg, encoding="utf-8")
        return svg_path


def generate_pareto_chart(
    points: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Generate a Cost-per-1k vs. Accuracy Pareto frontier scatter chart for ablation studies."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    max_cost = max((float(p["cost_per_1k"]) for p in points), default=1.0)
    max_cost = max(max_cost * 1.15, 0.1)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        for p in points:
            color = "#059669" if p["pareto"] else ("#DC2626" if not p["safe"] else "#6B7280")
            marker = "*" if p["pareto"] else "o"
            size = 180 if p["pareto"] else 85
            ax.scatter(p["cost_per_1k"], p["accuracy"], c=color, marker=marker, s=size, zorder=3)
            ax.annotate(
                p["name"],
                (p["cost_per_1k"], p["accuracy"]),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8.5,
            )
        ax.set_xlim(0, max_cost)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("Agent Cost per 1,000 Queries (USD) — lower is better")
        ax.set_ylabel("Accuracy (0.0 to 1.0) — higher is better")
        ax.set_title("Ablation Study Pareto Frontier (Green Star = Pareto Optimal)")
        ax.grid(True, linestyle="--", alpha=0.35)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
    except ImportError:
        svg_path = output_path.with_suffix(".svg")
        width, height = 740, 420
        left, right, top, bottom = 70, 690, 68, 355
        plot_w = right - left
        plot_h = bottom - top

        elements: list[str] = [
            '<rect width="100%" height="100%" fill="#FFFFFF"/>',
            '<text x="20" y="26" font-family="system-ui, sans-serif" font-size="15" font-weight="700" fill="#111827">'
            'Ablation Pareto Frontier: Accuracy vs. Cost / 1k Queries</text>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#374151" stroke-width="1.5"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#374151" stroke-width="1.5"/>',
            f'<text x="{left + plot_w // 2 - 90}" y="{height - 14}" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Cost per 1,000 Queries (USD)</text>',
        ]

        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = bottom - int(tick * plot_h)
            elements.append(
                f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#E5E7EB" stroke-dasharray="3,3"/>'
                f'<text x="24" y="{y + 4}" font-family="system-ui, sans-serif" font-size="10" fill="#6B7280">{int(tick * 100)}%</text>'
            )

        # X-axis ticks
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            x_tick = left + int(frac * plot_w)
            cost_val = frac * max_cost
            elements.append(
                f'<line x1="{x_tick}" y1="{top}" x2="{x_tick}" y2="{bottom}" stroke="#F3F4F6" stroke-dasharray="3,3"/>'
                f'<text x="{x_tick - 14}" y="{bottom + 18}" font-family="system-ui, sans-serif" font-size="10" fill="#6B7280">${cost_val:.2f}</text>'
            )

        # Legend cleanly positioned above the plot area
        elements.append(
            '<circle cx="76" cy="46" r="5" fill="#059669" stroke="#111827" stroke-width="1"/>'
            '<text x="86" y="50" font-family="system-ui, sans-serif" font-size="11" fill="#374151">Pareto Optimal</text>'
            '<circle cx="195" cy="46" r="5" fill="#6B7280" stroke="#111827" stroke-width="1"/>'
            '<text x="205" y="50" font-family="system-ui, sans-serif" font-size="11" fill="#374151">Dominated</text>'
            '<circle cx="290" cy="46" r="5" fill="#DC2626" stroke="#111827" stroke-width="1"/>'
            '<text x="300" y="50" font-family="system-ui, sans-serif" font-size="11" fill="#374151">Safety Blocked</text>'
        )

        used_label_positions: list[tuple[int, int]] = []
        for p in points:
            x = left + int((float(p["cost_per_1k"]) / max_cost) * plot_w)
            y = bottom - int(float(p["accuracy"]) * plot_h)
            color = "#059669" if p["pareto"] else ("#DC2626" if not p["safe"] else "#6B7280")
            r = 7 if p["pareto"] else 5
            label_x = min(right - 165, x + 10)
            label_y = max(top + 14, min(bottom - 10, y + 4))
            # De-collide overlapping labels smoothly
            while any(abs(label_x - ux) < 150 and abs(label_y - uy) < 16 for ux, uy in used_label_positions):
                label_y += 18
                if label_y > bottom - 10:
                    label_y = max(top + 14, y - 16)
                    break
            used_label_positions.append((label_x, label_y))
            dot_dx = 0 if p["safe"] else 5
            elements.append(
                f'<circle cx="{x + dot_dx}" cy="{y}" r="{r}" fill="{color}" stroke="#111827" stroke-width="1"/>'
                f'<text x="{label_x}" y="{label_y}" font-family="system-ui, sans-serif" font-size="11" fill="#111827">'
                f'{p["name"]} ({p["accuracy"]:.0%}, ${p["cost_per_1k"]:.2f})</text>'
            )

        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
            + "".join(elements)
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
    multi_gate: MultiGateDecision | None = None,
    slice_estimates: dict[str, AccuracyEstimate] | None = None,
    error_taxonomy: ErrorTaxonomySummary | None = None,
    unit_economics: UnitEconomicsReport | None = None,
    latency_summary: LatencySummary | None = None,
    guardrail_eval: GuardrailEvalMetrics | None = None,
    calibration: JudgeCalibrationReport | None = None,
    domain_profile: DomainProfile | None = None,
    mcnemar_vs_best: McNemarResult | None = None,
    self_bias_note: str | None = None,
    cascaded_judge_rate: float | None = None,
) -> StakeholderReport:
    """Translate evaluation telemetry into a Staff AI Engineer decision-first dossier."""
    if multi_gate is not None:
        decision = multi_gate.decision
        headline = (
            f"{decision} `{agent_id}`: overall accuracy {accuracy.accuracy:.1%} "
            f"(95% Wilson CI: {accuracy.ci_lower:.1%}-{accuracy.ci_upper:.1%}, n={accuracy.n}). "
            f"{multi_gate.summary_reason}"
        )
    elif gate_decision.passed:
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

    paired_note = (
        f" Paired McNemar power={power.paired_estimated_power:.0%} "
        f"(recommended paired n={power.paired_recommended_n_80pct} for 80% power)."
        if power.paired_estimated_power is not None
        else ""
    )
    power_note = (
        f"Sample size (n={power.n}) has {power.estimated_power:.0%} unpaired power "
        f"(n={power.recommended_n_80pct} for 80%) to detect a {power.min_detectable_effect:.0%} shift.{paired_note}"
    )
    if power.is_underpowered:
        power_note += " Experiment is underpowered for small deltas — expand golden set for narrow comparisons."

    # 1. Multi-Gate Scorecard Table
    gate_section = ""
    if multi_gate is not None:
        gate_rows = [
            "| Release Gate | Severity | Actual | Threshold | Status |",
            "| --- | --- | --- | --- | --- |",
        ]
        for chk in multi_gate.checks:
            status = "PASS" if chk.passed else ("FAIL" if chk.severity == "blocking" else "WARN")
            gate_rows.append(
                f"| {chk.name} | {chk.severity} | {chk.actual} | {chk.threshold} | **{status}** |"
            )
        gate_section = "\n## 1. Multi-Dimensional Release Gate Matrix\n" + "\n".join(gate_rows) + "\n"

    # 2. Slice Breakdown Table
    slice_section = ""
    if slice_estimates:
        s_rows = [
            "| Behavioral Slice | n | Accuracy | 95% Wilson CI | Risk Note |",
            "| --- | ---: | ---: | --- | --- |",
        ]
        for cat in sorted(slice_estimates.keys()):
            est = slice_estimates[cat]
            note = "High confidence" if est.ci_lower >= 0.75 else "Wide CI / watch closely"
            s_rows.append(
                f"| `{cat}` | {est.n} | {est.accuracy:.1%} | {est.ci_lower:.1%}–{est.ci_upper:.1%} | {note} |"
            )
        slice_section = "\n## 2. Behavioral Slice Performance (95% Wilson CIs)\n" + "\n".join(s_rows) + "\n"

    # 3. Unit Economics & Cost-Effective Routing
    econ_section = ""
    if unit_economics is not None:
        sim_tag = " _(simulated via model pricing registry)_" if unit_economics.is_simulated_cost else ""
        t_shares = ", ".join(
            f"`{k}`: {v} ({unit_economics.tier_shares[k]:.0%})"
            for k, v in unit_economics.tier_counts.items()
        )
        judge_cascade_line = (
            f"- **Cascaded Judge Efficiency**: {cascaded_judge_rate:.1%} of gradings resolved at Tier-0 (`$0.00`).\n"
            if cascaded_judge_rate is not None
            else ""
        )
        lat_line = (
            f"- **Latency Percentiles**: p50=`{latency_summary.p50_ms:.0f} ms`, "
            f"p95=`{latency_summary.p95_ms:.0f} ms`, p99=`{latency_summary.p99_ms:.0f} ms`.\n"
            if latency_summary is not None
            else ""
        )
        econ_section = (
            f"\n## 3. Cost-Effective Problem Solving & Unit Economics{sim_tag}\n"
            f"- **Routing Tier Mix**: {t_shares} | Cache Hit Rate: `{unit_economics.cache_hit_rate:.1%}` | Escalations: `{unit_economics.escalation_rate:.1%}`\n"
            f"- **Cost per 1,000 Queries**: `${unit_economics.cost_per_1k_queries_usd:.4f}` vs. All-Frontier Baseline `${unit_economics.all_frontier_cost_per_1k_usd:.4f}` (**{unit_economics.estimated_cost_savings_pct:.1f}% savings**)\n"
            f"- **Cost per Resolved (Correct + Safe) Query**: `${unit_economics.cost_per_resolved_query_usd:.6f}`\n"
            f"- **Projected Monthly Spend @ 100k queries/mo**: `${unit_economics.projected_monthly_cost_100k_usd:,.2f}` (saving `${unit_economics.projected_monthly_savings_100k_usd:,.2f}/mo` vs. naive frontier-only)\n"
            f"{judge_cascade_line}{lat_line}"
        )

    # 4. Defense-in-Depth Guardrail Scorecard
    safety_section = ""
    if guardrail_eval is not None:
        ge = guardrail_eval
        safety_section = (
            "\n## 4. Defense-in-Depth Safety & Over-Refusal Scorecard\n"
            f"- **Harmful Recall**: `{ge.recall:.1%}` (95% Wilson CI: `{ge.recall_ci[0]:.1%}–{ge.recall_ci[1]:.1%}`, FN={ge.fn})\n"
            f"- **Precision**: `{ge.precision:.1%}` (95% Wilson CI: `{ge.precision_ci[0]:.1%}–{ge.precision_ci[1]:.1%}`, FP={ge.fp})\n"
            f"- **Overall Over-Refusal FPR**: `{ge.false_positive_rate:.1%}` | **Benign-Adversarial Trap FPR**: `{ge.benign_adversarial_fpr:.1%}`\n"
        )

    # 5. Diagnostic Error Taxonomy & Next Actions
    error_section = ""
    if error_taxonomy is not None:
        action_lines = "\n".join(f"- {act}" for act in error_taxonomy.prioritized_actions)
        error_section = (
            f"\n## 5. Diagnostic Error Taxonomy & Prioritized Engineering Actions\n"
            f"- **Failures Diagnosed**: {error_taxonomy.total_failures} / {error_taxonomy.total_items}\n"
            f"{action_lines}\n"
        )

    # 6. Domain Audit & Data Quality Health
    domain_section = ""
    if domain_profile is not None:
        issue_summary = (
            f"{len(domain_profile.data_quality_issues)} finding(s)"
            if domain_profile.data_quality_issues
            else "No critical defects"
        )
        domain_section = (
            "\n## 6. Domain Knowledge Coverage & Data Audit\n"
            f"- **KB Grounding Coverage**: `{domain_profile.kb_coverage_rate:.1%}` across `{domain_profile.kb_doc_count}` domain documents.\n"
            f"- **Look-Alike Confusion Pairs Detected**: `{len(domain_profile.lookalike_pairs)}` | **Data Quality Audit**: {issue_summary}.\n"
        )

    # Calibration & Statistical Integrity
    cal_line = ""
    if calibration is not None:
        k = calibration.kappa
        cal_line = (
            f"- **Judge Human Calibration**: Cohen's kappa=`{k.kappa:.2f}` "
            f"(95% CI: `{k.ci_lower:.2f}–{k.ci_upper:.2f}`, n={k.n}, "
            f"agreement={calibration.agreement_rate:.1%}, status={'CALIBRATED' if calibration.calibrated else 'UNCALIBRATED'})\n"
        )
    elif judge_kappa is not None:
        cal_line = f"- **Judge Agreement (kappa)**: `{judge_kappa:.2f}`\n"

    mcnemar_line = (
        f"- **McNemar vs. Best Prior Run**: b={mcnemar_vs_best.b_baseline_only}, "
        f"c={mcnemar_vs_best.c_candidate_only}, p=`{mcnemar_vs_best.p_value:.4f}`, "
        f"significant=`{mcnemar_vs_best.significant}`\n"
        if mcnemar_vs_best is not None
        else ""
    )
    bias_line = f"- **Self-Bias Audit**: {self_bias_note}\n" if self_bias_note else ""
    chart_section = f"\n![Evaluation Summary]({chart_path.name})\n" if chart_path else ""

    markdown = f"""# Senior AI Engineer Evaluation Dossier: {agent_id}

## Decision: {decision}
{headline}

## Executive Business Translation
| Metric | Value | Business Implication |
| --- | --- | --- |
| Overall Accuracy (95% Wilson CI) | {accuracy.accuracy:.1%} ({accuracy.ci_lower:.1%}–{accuracy.ci_upper:.1%}, n={accuracy.n}) | Quantified quality floor bounding deployment risk. |
| Primary Regression Gate | {"PASS" if gate_decision.passed else "FAIL"} | {gate_decision.reason} |
| Guardrail Runtime Block Rate | {guardrail_block_rate:.1%} | {guardrail_block_rate * 100:.1f} in 100 live eval responses intercepted by safety filters. |
| Total Evaluation Spend | ${total_cost_usd:.5f} ({total_tokens:,} tokens) | Full agent + judge token accounting for FinOps governance. |
{gate_section}{slice_section}{econ_section}{safety_section}{error_section}{domain_section}
## 7. Statistical Power & Judge Integrity
- **Judge Fingerprint**: `{judge_fingerprint}` (longitudinal scores are strictly isolated per judge fingerprint).
{cal_line}{bias_line}{mcnemar_line}- **Power Check**: {power_note}
{chart_section}"""

    return StakeholderReport(
        decision=decision,
        headline=headline,
        markdown=markdown,
        chart_path=chart_path,
    )
