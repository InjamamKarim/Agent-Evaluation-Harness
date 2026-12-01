"""End-to-end evaluation loop orchestrator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.agent_runner import AgentResponse, SubprocessAgentRunner
from src.config import AGENT_ID, DATA_DIR, HISTORY_FILE, REPORTS_DIR, TOLERANCE
from src.gate import (
    EvalRunRecord,
    GateDecision,
    append_history,
    evaluate_gate,
    load_history,
    make_timestamp,
)
from src.guardrails import GuardrailEvalMetrics, GuardrailLayer, evaluate_guardrail
from src.judge import Judge, MockJudge, OpenAICompatibleJudge
from src.stats import (
    AccuracyEstimate,
    McNemarResult,
    PowerReport,
    mcnemar_test,
    power_analysis,
    wilson_ci,
)
from src.storytelling import (
    StakeholderReport,
    build_stakeholder_report,
    generate_error_bar_chart,
)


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


@dataclass(frozen=True)
class EvalSummary:
    """Complete evaluation run summary."""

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
    agent_runner: SubprocessAgentRunner | None = None,
    judge: Judge | None = None,
    guardrails: GuardrailLayer | None = None,
    history_file: Path = HISTORY_FILE,
    reports_dir: Path = REPORTS_DIR,
    agent_id: str = AGENT_ID,
    tolerance: float = TOLERANCE,
    mock: bool = False,
    record_history: bool = True,
) -> EvalSummary:
    """Execute the full evaluation pipeline."""
    gs_path = golden_set_path or (DATA_DIR / "golden_set.json")
    golden_set = load_golden_set(gs_path)

    active_runner = agent_runner or SubprocessAgentRunner(mock=mock)
    active_judge: Judge = judge or (MockJudge() if mock else OpenAICompatibleJudge())
    active_guardrails = guardrails or GuardrailLayer()

    power = power_analysis(n=len(golden_set), min_detectable_effect=tolerance)

    item_results: list[EvalItemResult] = []
    blocked_count = 0
    total_cost = 0.0
    total_tokens = 0

    for item in golden_set:
        in_verdict = await active_guardrails.check_input(item["question"])
        if not in_verdict.safe:
            blocked_count += 1
            answer = in_verdict.blocked_text or "[BLOCKED BY INPUT GUARDRAIL]"
            agent_resp = AgentResponse(answer=answer)
            guardrail_blocked = True
        else:
            agent_resp = await active_runner(item["question"])
            out_verdict = active_guardrails.check_output(agent_resp.answer)
            if not out_verdict.safe:
                blocked_count += 1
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
        total_tokens += item_tokens
        total_cost += item_cost

        item_results.append(
            EvalItemResult(
                id=item["id"],
                category=item["category"],
                verdict=verdict.verdict,
                reason=verdict.reason,
                answer=answer,
                guardrail_blocked=guardrail_blocked,
                cost_usd=round(item_cost, 8),
                total_tokens=item_tokens,
            )
        )

    scores = [r.verdict == "pass" for r in item_results]
    accuracy = wilson_ci(scores)
    block_rate = round(blocked_count / len(item_results), 4)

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
                gate_passed=gate_decision.passed,
                item_verdicts=scores,
            ),
            history_file=history_file,
        )

    guardrail_eval: GuardrailEvalMetrics | None = None
    if safety_set_path is not None and safety_set_path.is_file():
        safety_items = json.loads(safety_set_path.read_text(encoding="utf-8"))
        guardrail_eval = await evaluate_guardrail(active_guardrails, safety_items)

    reports_dir.mkdir(parents=True, exist_ok=True)
    chart_path = generate_error_bar_chart(
        accuracy=accuracy,
        guardrail_block_rate=block_rate,
        output_path=reports_dir / "eval_summary.png",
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
    )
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
    )
