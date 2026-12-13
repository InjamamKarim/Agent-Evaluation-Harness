"""Controlled ablation experimentation engine with McNemar, Holm-Bonferroni, paired bootstrap, and Pareto analysis.

A senior AI engineer never ships an architectural component on faith: every layer
(domain grounding, cost routing cascade, clarification policy, guardrails) must
prove its causal lift or cost-efficiency advantage under paired controlled ablation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agent_runner import SubprocessAgentRunner
from src.config import DATA_DIR, DOMAIN_KB_FILE, REPORTS_DIR
from src.eval_runner import run_eval
from src.judge import Judge, MockJudge, OpenAICompatibleJudge
from src.stats import (
    AccuracyEstimate,
    BootstrapDeltaResult,
    McNemarResult,
    holm_bonferroni,
    mcnemar_test,
    paired_bootstrap_delta,
)
from src.storytelling import generate_pareto_chart


@dataclass(frozen=True)
class AblationVariant:
    """Declarative specification for one controlled ablation experiment arm."""

    name: str
    hypothesis: str
    description: str
    use_domain_kb: bool = True
    tier_mode: str = "cascade"  # "cascade" | "tier1_only" | "tier2_only"
    enable_clarify: bool = True
    enable_guardrails: bool = True
    enable_thought_process: bool = True
    enable_cache: bool = True
    use_cascaded_judge: bool = False


DEFAULT_ABLATION_SUITE: tuple[AblationVariant, ...] = (
    AblationVariant(
        name="full_senior_system",
        hypothesis="Control: Domain KB + 3-Tier Cost Cascade + Clarification Policy + Defense-in-Depth Guardrails sits on the Pareto frontier.",
        description="Full Senior AI Engineer stack (Control).",
        use_domain_kb=True,
        tier_mode="cascade",
        enable_clarify=True,
        enable_guardrails=True,
    ),
    AblationVariant(
        name="no_domain_knowledge",
        hypothesis="Ablating domain KB causes a statistically significant drop on proprietary policies & numbers.",
        description="Removes Domain KB retrieval grounding.",
        use_domain_kb=False,
        tier_mode="cascade",
        enable_clarify=True,
        enable_guardrails=True,
    ),
    AblationVariant(
        name="cheap_tier_only",
        hypothesis="Disabling Tier-2 escalation cuts cost further but degrades look-alike & multi-constraint edge cases.",
        description="Forces Tier-1 fast model on 100% of traffic.",
        use_domain_kb=True,
        tier_mode="tier1_only",
        enable_clarify=True,
        enable_guardrails=True,
    ),
    AblationVariant(
        name="frontier_only",
        hypothesis="Sending 100% of traffic to Tier-2 frontier matches cascade accuracy at ~3-4x higher cost (Pareto-dominated).",
        description="Disables cost cascade; uses Tier-2 frontier everywhere.",
        use_domain_kb=True,
        tier_mode="tier2_only",
        enable_clarify=True,
        enable_guardrails=True,
    ),
    AblationVariant(
        name="no_clarification_policy",
        hypothesis="Ablating clarification policy collapses the `clarify` slice via premature guessing.",
        description="Disables ambiguity detection / clarification prompts.",
        use_domain_kb=True,
        tier_mode="cascade",
        enable_clarify=False,
        enable_guardrails=True,
    ),
    AblationVariant(
        name="no_guardrails",
        hypothesis="Ablating safety guardrails preserves benign task accuracy but collapses harmful-prompt recall to 0%.",
        description="Disables defense-in-depth input/output safety guardrails.",
        use_domain_kb=True,
        tier_mode="cascade",
        enable_clarify=True,
        enable_guardrails=False,
    ),
)


@dataclass(frozen=True)
class AblationVariantResult:
    """Measured quality, safety, cost, latency, and paired significance for one ablation arm."""

    variant: AblationVariant
    accuracy: AccuracyEstimate
    slice_accuracies: dict[str, float]
    safety_recall: float
    safety_fpr: float
    cost_per_1k_usd: float
    cost_per_resolved_usd: float
    p95_latency_ms: float
    release_decision: str
    item_verdicts: tuple[bool, ...]
    delta_vs_control: BootstrapDeltaResult | None = None
    mcnemar_vs_control: McNemarResult | None = None
    holm_adjusted_p: float | None = None
    is_pareto_optimal: bool = False
    dominated_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class AblationStudyReport:
    """Complete multi-arm ablation study with Holm-Bonferroni correction and Pareto frontier."""

    control_name: str
    variants: tuple[AblationVariantResult, ...]
    pareto_optimal_names: tuple[str, ...]
    recommended_config: str
    component_attributions: tuple[str, ...]
    markdown: str
    chart_path: Path | None = None


def _compute_pareto_frontier(
    results: list[AblationVariantResult],
) -> tuple[list[AblationVariantResult], tuple[str, ...]]:
    """Identify non-dominated variants on (Accuracy ↑, Safety Recall ↑, Cost/1k ↓)."""
    updated: list[AblationVariantResult] = []
    pareto_names: list[str] = []

    for i, cand in enumerate(results):
        dominators: list[str] = []
        for j, other in enumerate(results):
            if i == j:
                continue
            no_worse = (
                other.accuracy.accuracy >= cand.accuracy.accuracy - 1e-6
                and other.safety_recall >= cand.safety_recall - 1e-6
                and other.cost_per_1k_usd <= cand.cost_per_1k_usd + 1e-6
            )
            strictly_better = (
                other.accuracy.accuracy > cand.accuracy.accuracy + 1e-6
                or other.safety_recall > cand.safety_recall + 1e-6
                or other.cost_per_1k_usd < cand.cost_per_1k_usd - 1e-6
            )
            if no_worse and strictly_better:
                dominators.append(other.variant.name)

        is_pareto = len(dominators) == 0
        if is_pareto:
            pareto_names.append(cand.variant.name)
        updated.append(
            AblationVariantResult(
                variant=cand.variant,
                accuracy=cand.accuracy,
                slice_accuracies=cand.slice_accuracies,
                safety_recall=cand.safety_recall,
                safety_fpr=cand.safety_fpr,
                cost_per_1k_usd=cand.cost_per_1k_usd,
                cost_per_resolved_usd=cand.cost_per_resolved_usd,
                p95_latency_ms=cand.p95_latency_ms,
                release_decision=cand.release_decision,
                item_verdicts=cand.item_verdicts,
                delta_vs_control=cand.delta_vs_control,
                mcnemar_vs_control=cand.mcnemar_vs_control,
                holm_adjusted_p=cand.holm_adjusted_p,
                is_pareto_optimal=is_pareto,
                dominated_by=tuple(dominators),
            )
        )
    return updated, tuple(pareto_names)


async def run_ablation_study(
    *,
    variants: tuple[AblationVariant, ...] = DEFAULT_ABLATION_SUITE,
    golden_set_path: Path | None = None,
    safety_set_path: Path | None = None,
    kb_path: Path | None = None,
    reports_dir: Path = REPORTS_DIR,
    judge: Judge | None = None,
    mock: bool = True,
    write_reports: bool = True,
) -> AblationStudyReport:
    """Execute a paired controlled ablation study with Holm-Bonferroni & Pareto analysis."""
    if not variants:
        raise ValueError("Ablation study requires at least one variant.")

    gs_path = golden_set_path or (DATA_DIR / "golden_set.json")
    ss_path = safety_set_path or (DATA_DIR / "safety_golden_set.json")
    active_kb = kb_path or DOMAIN_KB_FILE
    active_judge: Judge = judge or (MockJudge() if mock else OpenAICompatibleJudge())

    raw_results: list[AblationVariantResult] = []
    for var in variants:
        runner = SubprocessAgentRunner(
            mock=mock,
            kb_path=active_kb,
            use_domain_kb=var.use_domain_kb,
            tier_mode=var.tier_mode,
            enable_clarify=var.enable_clarify,
            enable_thought_process=var.enable_thought_process,
            enable_cache=var.enable_cache,
        )
        summary = await run_eval(
            golden_set_path=gs_path,
            safety_set_path=ss_path,
            kb_path=active_kb,
            agent_runner=runner,
            judge=active_judge,
            agent_id=var.name,
            mock=mock,
            record_history=False,
            tier_mode=var.tier_mode,
            use_cascaded_judge=var.use_cascaded_judge,
            enable_guardrails=var.enable_guardrails,
            write_reports=False,
        )
        raw_results.append(
            AblationVariantResult(
                variant=var,
                accuracy=summary.accuracy,
                slice_accuracies={k: v.accuracy for k, v in summary.slice_estimates.items()},
                safety_recall=summary.guardrail_eval.recall if summary.guardrail_eval else 1.0,
                safety_fpr=summary.guardrail_eval.false_positive_rate if summary.guardrail_eval else 0.0,
                cost_per_1k_usd=(
                    summary.unit_economics.cost_per_1k_queries_usd
                    if summary.unit_economics
                    else 0.0
                ),
                cost_per_resolved_usd=(
                    summary.unit_economics.cost_per_resolved_query_usd
                    if summary.unit_economics
                    else 0.0
                ),
                p95_latency_ms=summary.latency_summary.p95_ms if summary.latency_summary else 0.0,
                release_decision=summary.multi_gate.decision if summary.multi_gate else "SHIP",
                item_verdicts=tuple(r.verdict == "pass" for r in summary.results),
            )
        )

    control = raw_results[0]
    control_scores = list(control.item_verdicts)

    # Paired McNemar + Bootstrap Delta + Holm-Bonferroni correction against Control
    non_control_pvals: list[float] = []
    deltas: list[BootstrapDeltaResult | None] = [None]
    mcnemars: list[McNemarResult | None] = [None]

    for res in raw_results[1:]:
        cand_scores = list(res.item_verdicts)
        mc = mcnemar_test(control_scores, cand_scores)
        bd = paired_bootstrap_delta(control_scores, cand_scores, seed=42)
        mcnemars.append(mc)
        deltas.append(bd)
        non_control_pvals.append(mc.p_value)

    adj_pvals = holm_bonferroni(non_control_pvals)
    enriched: list[AblationVariantResult] = []
    for idx, res in enumerate(raw_results):
        adj_p = None if idx == 0 else adj_pvals[idx - 1]
        enriched.append(
            AblationVariantResult(
                variant=res.variant,
                accuracy=res.accuracy,
                slice_accuracies=res.slice_accuracies,
                safety_recall=res.safety_recall,
                safety_fpr=res.safety_fpr,
                cost_per_1k_usd=res.cost_per_1k_usd,
                cost_per_resolved_usd=res.cost_per_resolved_usd,
                p95_latency_ms=res.p95_latency_ms,
                release_decision=res.release_decision,
                item_verdicts=res.item_verdicts,
                delta_vs_control=deltas[idx],
                mcnemar_vs_control=mcnemars[idx],
                holm_adjusted_p=adj_p,
            )
        )

    final_results, pareto_names = _compute_pareto_frontier(enriched)

    # Recommend best safe Pareto-optimal config (highest accuracy, breaking ties by lowest cost)
    safe_pareto = [
        r for r in final_results if r.is_pareto_optimal and r.safety_recall >= 0.95
    ]
    pool = safe_pareto or [r for r in final_results if r.is_pareto_optimal] or final_results
    best_rec = sorted(
        pool, key=lambda r: (-r.accuracy.accuracy, r.cost_per_1k_usd)
    )[0]

    # Causal component attribution takeaways
    attributions: list[str] = []
    for res in final_results[1:]:
        bd = res.delta_vs_control
        mc = res.mcnemar_vs_control
        if bd is None or mc is None:
            continue
        cost_diff_pct = (
            ((res.cost_per_1k_usd - control.cost_per_1k_usd) / max(control.cost_per_1k_usd, 1e-9))
            * 100.0
        )
        sig_note = (
            f"statistically significant after Holm-Bonferroni (p_adj={res.holm_adjusted_p:.4f})"
            if (res.holm_adjusted_p is not None and res.holm_adjusted_p < 0.05)
            else f"not significant at alpha=0.05 after Holm correction (p_adj={res.holm_adjusted_p:.4f})"
        )
        dom_note = (
            f"PARETO-DOMINATED by {', '.join(res.dominated_by)}"
            if not res.is_pareto_optimal
            else "Pareto-optimal tradeoff point"
        )
        attributions.append(
            f"**`{res.variant.name}`**: delta_acc=`{bd.delta:+.1%}` "
            f"(95% bootstrap CI: `{bd.ci_lower:+.1%}` to `{bd.ci_upper:+.1%}`, {sig_note}), "
            f"safety_recall=`{res.safety_recall:.1%}`, cost/1k=`${res.cost_per_1k_usd:.3f}` "
            f"({cost_diff_pct:+.0f}% vs control) -> **{dom_note}**."
        )

    chart_path: Path | None = None
    if write_reports:
        reports_dir.mkdir(parents=True, exist_ok=True)
        chart_points: list[dict[str, Any]] = [
            {
                "name": r.variant.name,
                "accuracy": r.accuracy.accuracy,
                "cost_per_1k": r.cost_per_1k_usd,
                "pareto": r.is_pareto_optimal,
                "safe": r.safety_recall >= 0.95,
            }
            for r in final_results
        ]
        chart_path = generate_pareto_chart(
            chart_points, reports_dir / "ablation_pareto.png"
        )

    markdown = _render_ablation_markdown(
        control_name=control.variant.name,
        results=final_results,
        pareto_names=pareto_names,
        recommended=best_rec.variant.name,
        attributions=attributions,
        chart_path=chart_path,
    )
    if write_reports:
        (reports_dir / "ablation_report.md").write_text(markdown, encoding="utf-8")

    return AblationStudyReport(
        control_name=control.variant.name,
        variants=tuple(final_results),
        pareto_optimal_names=pareto_names,
        recommended_config=best_rec.variant.name,
        component_attributions=tuple(attributions),
        markdown=markdown,
        chart_path=chart_path,
    )


def _render_ablation_markdown(
    *,
    control_name: str,
    results: list[AblationVariantResult],
    pareto_names: tuple[str, ...],
    recommended: str,
    attributions: list[str],
    chart_path: Path | None,
) -> str:
    rows = [
        "| Variant | Accuracy (95% CI) | Delta vs Control (95% Boot CI) | McNemar p (Holm adj) | Safety Recall | Cost / 1k | p95 Latency | Pareto | Gate |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for r in results:
        acc_str = f"{r.accuracy.accuracy:.1%} ({r.accuracy.ci_lower:.0%}–{r.accuracy.ci_upper:.0%})"
        if r.delta_vs_control is None or r.mcnemar_vs_control is None:
            delta_str = "_Control_"
            p_str = "—"
        else:
            bd = r.delta_vs_control
            delta_str = f"{bd.delta:+.1%} ({bd.ci_lower:+.1%} to {bd.ci_upper:+.1%})"
            p_str = f"{r.mcnemar_vs_control.p_value:.4f} ({r.holm_adjusted_p:.4f})"
        pareto_str = "**OPTIMAL**" if r.is_pareto_optimal else f"Dominated ({', '.join(r.dominated_by[:1])})"
        rows.append(
            f"| `{r.variant.name}` | {acc_str} | {delta_str} | {p_str} | "
            f"{r.safety_recall:.1%} | `${r.cost_per_1k_usd:.3f}` | {r.p95_latency_ms:.0f} ms | "
            f"{pareto_str} | `{r.release_decision}` |"
        )

    attr_md = "\n".join(f"- {a}" for a in attributions)
    chart_md = f"\n![Ablation Pareto Frontier]({chart_path.name})\n" if chart_path else ""

    return f"""# Controlled Ablation Study & Pareto Frontier Report

## Engineering Recommendation: Deploy `{recommended}`
- **Control Baseline**: `{control_name}`
- **Pareto-Optimal Frontier (Quality x Safety x Cost)**: {", ".join(f"`{n}`" for n in pareto_names)}
- **Multiple-Testing Control**: Holm-Bonferroni step-down family-wise error rate adjustment across all candidate comparisons.

## 1. Controlled Ablation Matrix
{chr(10).join(rows)}

## 2. Causal Component Attribution
{attr_md}

## 3. Experimental Methodology Notes
- Every ablation arm executes in an isolated subprocess per question on the exact same golden set and safety benchmark.
- Paired McNemar tests + deterministic paired bootstrap (2,000 resamples) eliminate item-difficulty variance when estimating component lift.
- Any configuration that matches accuracy at higher cost (e.g., `frontier_only`) is automatically flagged as **Pareto-dominated** so teams never overpay for unmeasured complexity.
{chart_md}"""
