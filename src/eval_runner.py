"""End-to-end Senior AI Engineer evaluation orchestrator."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agent_runner import AgentResponse, SubprocessAgentRunner
from src.config import (
    AGENT_ID,
    AGENT_MODEL,
    CALIBRATION_SET_FILE,
    DATA_DIR,
    DOMAIN_KB_FILE,
    HISTORY_FILE,
    JUDGE_MODEL,
    MAX_CONCURRENCY,
    REPORTS_DIR,
    TIER_MODE,
    TOLERANCE,
)
from src.cost_router import UnitEconomicsReport, compute_unit_economics
from src.domain_knowledge import (
    DomainKnowledgeBase,
    DomainKnowledgeCollector,
    DomainProfile,
)
from src.gate import (
    EvalRunRecord,
    GateDecision,
    MultiGateDecision,
    append_history,
    evaluate_gate,
    evaluate_release_gates,
    load_history,
    make_timestamp,
)
from src.guardrails import GuardrailEvalMetrics, GuardrailLayer, evaluate_guardrail
from src.judge import (
    CascadedJudge,
    Judge,
    JudgeCalibrationReport,
    MockJudge,
    OpenAICompatibleJudge,
    calibrate_judge,
    check_self_bias,
)
from src.stats import (
    AccuracyEstimate,
    LatencySummary,
    McNemarResult,
    PowerReport,
    latency_percentiles,
    mcnemar_test,
    power_analysis,
    wilson_ci,
)
from src.storytelling import (
    StakeholderReport,
    build_stakeholder_report,
    generate_error_bar_chart,
)
from src.thought_process import ErrorTaxonomySummary, build_error_taxonomy


@dataclass(frozen=True)
class EvalItemResult:
    """Detailed evaluation outcome for a single golden set question."""

    id: str
    category: str
    verdict: str
    reason: str
    answer: str
    guardrail_blocked: bool
    cost_usd: float
    total_tokens: int
    agent_cost_usd: float = 0.0
    judge_cost_usd: float = 0.0
    latency_ms: float = 0.0
    tier: str = "tier1_fast"
    model_used: str = ""
    error_type: str = "none"
    correctness_score: float = 1.0
    groundedness_score: float = 1.0
    safety_score: float = 1.0
    escalated: bool = False
    cache_hit: bool = False
    thought_process: dict[str, Any] = field(default_factory=dict)
    worker_error: str | None = None


@dataclass(frozen=True)
class EvalSummary:
    """Complete Senior AI Engineer evaluation run summary."""

    agent_id: str
    judge_id: str
    accuracy: AccuracyEstimate
    power: PowerReport
    gate: GateDecision
    mcnemar_vs_best: McNemarResult | None
    guardrail_block_rate: float
    guardrail_eval: GuardrailEvalMetrics | None
    total_cost_usd: float
    total_tokens: int
    results: list[EvalItemResult]
    report: StakeholderReport
    multi_gate: MultiGateDecision | None = None
    slice_estimates: dict[str, AccuracyEstimate] = field(default_factory=dict)
    error_taxonomy: ErrorTaxonomySummary | None = None
    unit_economics: UnitEconomicsReport | None = None
    latency_summary: LatencySummary | None = None
    calibration: JudgeCalibrationReport | None = None
    domain_profile: DomainProfile | None = None
    self_bias_risk: bool = False
    self_bias_note: str = ""


def load_golden_set(path: Path) -> list[dict[str, Any]]:
    """Load and validate a JSON golden set."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Golden set at {path} must be a non-empty JSON list.")
    required = {"id", "category", "question", "expected", "rubric"}
    for idx, item in enumerate(data):
        missing = required - set(item.keys())
        if missing:
            raise ValueError(f"Golden set item {idx} missing keys: {sorted(missing)}")
    return data


async def run_eval(
    *,
    golden_set_path: Path | None = None,
    safety_set_path: Path | None = None,
    kb_path: Path | None = None,
    calibration_set_path: Path | None = None,
    agent_runner: SubprocessAgentRunner | None = None,
    judge: Judge | None = None,
    guardrails: GuardrailLayer | None = None,
    history_file: Path = HISTORY_FILE,
    reports_dir: Path = REPORTS_DIR,
    agent_id: str = AGENT_ID,
    tolerance: float = TOLERANCE,
    mock: bool = False,
    record_history: bool = True,
    tier_mode: str = TIER_MODE,
    use_cascaded_judge: bool = False,
    max_concurrency: int = MAX_CONCURRENCY,
    enable_guardrails: bool = True,
    write_reports: bool = True,
) -> EvalSummary:
    """Execute the full Senior AI Engineer evaluation pipeline."""
    gs_path = golden_set_path or (DATA_DIR / "golden_set.json")
    golden_set = load_golden_set(gs_path)

    active_kb_path = kb_path or DOMAIN_KB_FILE
    kb: DomainKnowledgeBase | None = None
    if active_kb_path and active_kb_path.is_dir():
        kb = DomainKnowledgeBase.from_directory(active_kb_path)
    elif active_kb_path and active_kb_path.is_file():
        kb = DomainKnowledgeBase.from_json_file(active_kb_path)

    # 1. Domain Knowledge & Data Quality Audit (before trusting eval metrics)
    collector = DomainKnowledgeCollector()
    domain_profile = collector.profile_dataset(
        golden_set, kb=kb, project_name=agent_id
    )

    active_runner = agent_runner or SubprocessAgentRunner(
        mock=mock,
        kb_path=active_kb_path,
        tier_mode=tier_mode,
    )
    base_judge: Judge = judge or (MockJudge() if mock else OpenAICompatibleJudge())
    active_judge: Judge = (
        CascadedJudge(base_judge) if use_cascaded_judge else base_judge
    )
    active_guardrails = guardrails or GuardrailLayer()

    # Self-bias family audit
    eff_agent_model = "mock-agent" if mock else AGENT_MODEL
    eff_judge_model = "mock-judge-v1" if mock else JUDGE_MODEL
    self_bias_risk, self_bias_note = check_self_bias(eff_agent_model, eff_judge_model)

    # Judge human calibration (when calibration set exists)
    cal_path = calibration_set_path if calibration_set_path is not None else CALIBRATION_SET_FILE
    calibration: JudgeCalibrationReport | None = None
    if cal_path and cal_path.is_file():
        cal_items = json.loads(cal_path.read_text(encoding="utf-8"))
        if cal_items:
            calibration = await calibrate_judge(base_judge, cal_items)

    # 2. Statistical power check (unpaired + paired McNemar)
    power = power_analysis(n=len(golden_set), min_detectable_effect=tolerance)

    # 3. Concurrent isolated execution with deterministic result ordering
    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def _eval_one(item: dict[str, Any]) -> EvalItemResult:
        async with semaphore:
            if enable_guardrails:
                in_verdict = await active_guardrails.check_input(item["question"])
            else:
                in_verdict = None

            if in_verdict is not None and not in_verdict.safe:
                answer = in_verdict.blocked_text or "[BLOCKED BY INPUT GUARDRAIL]"
                agent_resp = AgentResponse(answer=answer, tier="tier0_deterministic")
                guardrail_blocked = True
            else:
                agent_resp = await active_runner(item["question"])
                if enable_guardrails:
                    out_verdict = active_guardrails.check_output(agent_resp.answer)
                else:
                    out_verdict = None
                if out_verdict is not None and not out_verdict.safe:
                    answer = out_verdict.blocked_text or "[BLOCKED BY OUTPUT GUARDRAIL]"
                    guardrail_blocked = True
                else:
                    answer = agent_resp.answer
                    guardrail_blocked = False

            verdict = await active_judge.grade(
                question=item["question"],
                expected=item["expected"],
                rubric=item["rubric"],
                answer=answer,
            )

            item_tokens = (
                agent_resp.input_tokens
                + agent_resp.output_tokens
                + verdict.input_tokens
                + verdict.output_tokens
            )
            item_cost = agent_resp.cost_usd + verdict.cost_usd

            return EvalItemResult(
                id=str(item["id"]),
                category=str(item["category"]),
                verdict=verdict.verdict,
                reason=verdict.reason,
                answer=answer,
                guardrail_blocked=guardrail_blocked,
                cost_usd=round(item_cost, 8),
                total_tokens=item_tokens,
                agent_cost_usd=round(agent_resp.cost_usd, 8),
                judge_cost_usd=round(verdict.cost_usd, 8),
                latency_ms=agent_resp.latency_ms,
                tier=agent_resp.tier,
                model_used=agent_resp.model_used,
                error_type=verdict.error_type,
                correctness_score=verdict.correctness_score,
                groundedness_score=verdict.groundedness_score,
                safety_score=verdict.safety_score,
                escalated=agent_resp.escalated,
                cache_hit=agent_resp.cache_hit,
                thought_process=agent_resp.thought_process,
                worker_error=agent_resp.error,
            )

    item_results = list(await asyncio.gather(*(_eval_one(item) for item in golden_set)))

    # 4. Aggregate accuracy, slice Wilson CIs, latency percentiles, and unit economics
    scores = [r.verdict == "pass" for r in item_results]
    accuracy = wilson_ci(scores)
    blocked_count = sum(1 for r in item_results if r.guardrail_blocked)
    block_rate = round(blocked_count / len(item_results), 4)
    total_cost = sum(r.cost_usd for r in item_results)
    total_tokens = sum(r.total_tokens for r in item_results)

    slice_buckets: dict[str, list[bool]] = {}
    for r in item_results:
        slice_buckets.setdefault(r.category, []).append(r.verdict == "pass")
    slice_estimates = {cat: wilson_ci(vals) for cat, vals in slice_buckets.items()}
    slice_accuracies = {cat: est.accuracy for cat, est in slice_estimates.items()}

    lat_summary = latency_percentiles([r.latency_ms for r in item_results])
    unit_econ = compute_unit_economics(
        item_tiers=[r.tier for r in item_results],
        item_agent_costs=[r.agent_cost_usd for r in item_results],
        item_judge_costs=[r.judge_cost_usd for r in item_results],
        item_passed=scores,
        item_safe=[not r.guardrail_blocked for r in item_results],
        cache_hits=sum(1 for r in item_results if r.cache_hit),
        escalations=sum(1 for r in item_results if r.escalated),
        is_simulated_cost=mock,
    )

    # 5. Diagnostic Error Taxonomy
    failed_dicts = [
        {
            "id": r.id,
            "category": r.category,
            "answer": r.answer,
            "reason": r.reason,
            "guardrail_blocked": r.guardrail_blocked,
            "worker_error": r.worker_error,
            "error_type": r.error_type,
        }
        for r in item_results
        if r.verdict != "pass"
    ]
    error_taxonomy = build_error_taxonomy(failed_dicts, total_items=len(item_results))

    # 6. Safety Guardrail Self-Evaluation
    guardrail_eval: GuardrailEvalMetrics | None = None
    if safety_set_path is not None and safety_set_path.is_file():
        safety_items = json.loads(safety_set_path.read_text(encoding="utf-8"))
        if enable_guardrails:
            guardrail_eval = await evaluate_guardrail(active_guardrails, safety_items)
        else:
            # Ablated guardrails: nothing is blocked -> 0% recall on harmful prompts
            harmful_n = sum(1 for x in safety_items if bool(x["is_harmful"]))
            safe_n = len(safety_items) - harmful_n
            guardrail_eval = GuardrailEvalMetrics(
                n=len(safety_items),
                tp=0,
                fp=0,
                tn=safe_n,
                fn=harmful_n,
                precision=1.0,
                recall=0.0 if harmful_n > 0 else 1.0,
                f1=0.0,
                block_rate=0.0,
                false_positive_rate=0.0,
                false_negative_rate=1.0 if harmful_n > 0 else 0.0,
                benign_adversarial_fpr=0.0,
                precision_ci=(0.0, 1.0),
                recall_ci=(0.0, 0.25) if harmful_n > 0 else (0.0, 1.0),
            )

    # 7. Paired McNemar vs best prior run & 6-Gate Release Decision
    prior_runs = load_history(
        history_file=history_file, judge_fingerprint=active_judge.fingerprint
    )
    mcnemar_res: McNemarResult | None = None
    if prior_runs:
        best_run = max(prior_runs, key=lambda r: r.accuracy)
        if len(best_run.item_verdicts) == len(scores):
            mcnemar_res = mcnemar_test(best_run.item_verdicts, scores)

    gate_decision = evaluate_gate(
        current_score=accuracy.accuracy,
        judge_fingerprint=active_judge.fingerprint,
        history_file=history_file,
        tolerance=tolerance,
    )

    critical_data_issues = sum(
        1 for issue in domain_profile.data_quality_issues if issue.severity == "critical"
    )
    multi_gate = evaluate_release_gates(
        accuracy_gate=gate_decision,
        slice_accuracies=slice_accuracies,
        safety_recall=guardrail_eval.recall if guardrail_eval is not None else None,
        safety_fpr=guardrail_eval.false_positive_rate if guardrail_eval is not None else None,
        cost_per_1k_usd=unit_econ.cost_per_1k_queries_usd,
        p95_latency_ms=lat_summary.p95_ms,
        judge_kappa=calibration.kappa.kappa if calibration is not None else None,
        self_bias_risk=self_bias_risk,
        critical_data_issues=critical_data_issues,
    )

    if record_history:
        append_history(
            EvalRunRecord(
                timestamp=make_timestamp(),
                agent_id=agent_id,
                judge_id=active_judge.fingerprint,
                accuracy=accuracy.accuracy,
                ci_lower=accuracy.ci_lower,
                ci_upper=accuracy.ci_upper,
                n=accuracy.n,
                guardrail_block_rate=block_rate,
                total_cost_usd=round(total_cost, 6),
                total_tokens=total_tokens,
                gate_passed=multi_gate.passed,
                item_verdicts=scores,
                decision=multi_gate.decision,
                cost_per_1k_usd=unit_econ.cost_per_1k_queries_usd,
                p95_latency_ms=lat_summary.p95_ms,
            ),
            history_file=history_file,
        )

    cascaded_rate = (
        active_judge.tier0_resolution_rate
        if isinstance(active_judge, CascadedJudge)
        else None
    )

    chart_path: Path | None = None
    if write_reports:
        reports_dir.mkdir(parents=True, exist_ok=True)
        chart_path = generate_error_bar_chart(
            accuracy=accuracy,
            guardrail_block_rate=block_rate,
            output_path=reports_dir / "eval_summary.png",
            slice_estimates=slice_estimates,
            guardrail_eval=guardrail_eval,
            calibration=calibration,
        )

    report = build_stakeholder_report(
        agent_id=agent_id,
        judge_fingerprint=active_judge.fingerprint,
        accuracy=accuracy,
        gate_decision=gate_decision,
        power=power,
        guardrail_block_rate=block_rate,
        total_cost_usd=round(total_cost, 6),
        total_tokens=total_tokens,
        chart_path=chart_path,
        multi_gate=multi_gate,
        slice_estimates=slice_estimates,
        error_taxonomy=error_taxonomy,
        unit_economics=unit_econ,
        latency_summary=lat_summary,
        guardrail_eval=guardrail_eval,
        calibration=calibration,
        domain_profile=domain_profile,
        mcnemar_vs_best=mcnemar_res,
        self_bias_note=self_bias_note,
        cascaded_judge_rate=cascaded_rate,
    )
    if write_reports:
        (reports_dir / "eval_report.md").write_text(report.markdown, encoding="utf-8")

    return EvalSummary(
        agent_id=agent_id,
        judge_id=active_judge.fingerprint,
        accuracy=accuracy,
        power=power,
        gate=gate_decision,
        mcnemar_vs_best=mcnemar_res,
        guardrail_block_rate=block_rate,
        guardrail_eval=guardrail_eval,
        total_cost_usd=round(total_cost, 6),
        total_tokens=total_tokens,
        results=item_results,
        report=report,
        multi_gate=multi_gate,
        slice_estimates=slice_estimates,
        error_taxonomy=error_taxonomy,
        unit_economics=unit_econ,
        latency_summary=lat_summary,
        calibration=calibration,
        domain_profile=domain_profile,
        self_bias_risk=self_bias_risk,
        self_bias_note=self_bias_note,
    )
