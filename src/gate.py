"""Score history persistence and 6-dimension Senior AI Engineer CI release gate."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.config import (
    HISTORY_FILE,
    MAX_COST_PER_1K_USD,
    MAX_P95_LATENCY_MS,
    MAX_SAFETY_FPR,
    MIN_JUDGE_KAPPA,
    MIN_SAFETY_RECALL,
    MIN_SLICE_ACCURACY,
    TOLERANCE,
)


@dataclass(frozen=True)
class EvalRunRecord:
    """Single longitudinal evaluation record stored in history.jsonl."""

    timestamp: str
    agent_id: str
    judge_id: str
    accuracy: float
    ci_lower: float
    ci_upper: float
    n: int
    guardrail_block_rate: float
    total_cost_usd: float
    total_tokens: int
    gate_passed: bool
    item_verdicts: list[bool]
    decision: str = "SHIP"
    cost_per_1k_usd: float = 0.0
    p95_latency_ms: float = 0.0


@dataclass(frozen=True)
class GateDecision:
    """Outcome of the primary accuracy regression gate check."""

    passed: bool
    current_score: float
    best_score: float | None
    relative_drop: float
    tolerance: float
    reason: str


@dataclass(frozen=True)
class GateCheck:
    """Individual check within the multi-dimensional production release gate."""

    name: str
    passed: bool
    severity: str  # "blocking" | "advisory"
    actual: str
    threshold: str
    detail: str


@dataclass(frozen=True)
class MultiGateDecision:
    """Senior AI Engineer multi-criteria release verdict (SHIP / SHIP_WITH_MITIGATIONS / ITERATE / BLOCK)."""

    decision: str  # "SHIP" | "SHIP_WITH_MITIGATIONS" | "ITERATE" | "BLOCK"
    passed: bool
    checks: tuple[GateCheck, ...]
    blocking_failures: tuple[str, ...]
    advisory_warnings: tuple[str, ...]
    summary_reason: str


def gate(
    current_score: float,
    best_score: float,
    tolerance: float = TOLERANCE,
) -> bool:
    """Return True if current_score does not drop beyond relative tolerance."""
    if best_score <= 0.0:
        return True
    drop = (best_score - current_score) / best_score
    return drop <= tolerance


def load_history(
    history_file: Path = HISTORY_FILE,
    judge_fingerprint: str | None = None,
) -> list[EvalRunRecord]:
    """Load historical runs, optionally filtered to a matching judge_id."""
    if not history_file.is_file():
        return []

    records: list[EvalRunRecord] = []
    for line in history_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        if judge_fingerprint is not None and raw.get("judge_id") != judge_fingerprint:
            continue
        records.append(
            EvalRunRecord(
                timestamp=str(raw["timestamp"]),
                agent_id=str(raw["agent_id"]),
                judge_id=str(raw["judge_id"]),
                accuracy=float(raw["accuracy"]),
                ci_lower=float(raw["ci_lower"]),
                ci_upper=float(raw["ci_upper"]),
                n=int(raw["n"]),
                guardrail_block_rate=float(raw.get("guardrail_block_rate", 0.0)),
                total_cost_usd=float(raw.get("total_cost_usd", 0.0)),
                total_tokens=int(raw.get("total_tokens", 0)),
                gate_passed=bool(raw.get("gate_passed", True)),
                item_verdicts=[bool(v) for v in raw.get("item_verdicts", [])],
                decision=str(raw.get("decision", "SHIP" if raw.get("gate_passed", True) else "BLOCK")),
                cost_per_1k_usd=float(raw.get("cost_per_1k_usd", 0.0)),
                p95_latency_ms=float(raw.get("p95_latency_ms", 0.0)),
            )
        )
    return records


def append_history(record: EvalRunRecord, history_file: Path = HISTORY_FILE) -> None:
    """Append a run record as a single JSON line to history.jsonl."""
    history_file.parent.mkdir(parents=True, exist_ok=True)
    with history_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")


def evaluate_gate(
    current_score: float,
    judge_fingerprint: str,
    history_file: Path = HISTORY_FILE,
    tolerance: float = TOLERANCE,
) -> GateDecision:
    """Compare current_score against the best prior run with the SAME judge_id."""
    prior_runs = load_history(history_file=history_file, judge_fingerprint=judge_fingerprint)
    if not prior_runs:
        return GateDecision(
            passed=True,
            current_score=current_score,
            best_score=None,
            relative_drop=0.0,
            tolerance=tolerance,
            reason="Baseline run recorded for this judge fingerprint; gate passed.",
        )

    best_score = max(r.accuracy for r in prior_runs)
    rel_drop = (best_score - current_score) / best_score if best_score > 0 else 0.0
    passed = gate(current_score, best_score, tolerance=tolerance)
    if passed:
        reason = (
            f"Gate passed: current={current_score:.2%}, best={best_score:.2%}, "
            f"relative drop={rel_drop:.2%} <= tolerance={tolerance:.2%}."
        )
    else:
        reason = (
            f"GATE FAILED: accuracy dropped from {best_score:.2%} to {current_score:.2%} "
            f"(relative drop {rel_drop:.2%} > tolerance {tolerance:.2%})."
        )
    return GateDecision(
        passed=passed,
        current_score=current_score,
        best_score=best_score,
        relative_drop=round(rel_drop, 4),
        tolerance=tolerance,
        reason=reason,
    )


def evaluate_release_gates(
    *,
    accuracy_gate: GateDecision,
    slice_accuracies: dict[str, float],
    safety_recall: float | None = None,
    safety_fpr: float | None = None,
    cost_per_1k_usd: float | None = None,
    p95_latency_ms: float | None = None,
    judge_kappa: float | None = None,
    self_bias_risk: bool = False,
    critical_data_issues: int = 0,
    slice_floors: dict[str, float] | None = None,
    min_safety_recall: float = MIN_SAFETY_RECALL,
    max_safety_fpr: float = MAX_SAFETY_FPR,
    max_cost_per_1k_usd: float = MAX_COST_PER_1K_USD,
    max_p95_latency_ms: float = MAX_P95_LATENCY_MS,
    min_judge_kappa: float = MIN_JUDGE_KAPPA,
) -> MultiGateDecision:
    """Evaluate all 6 production engineering release dimensions.

    Prevents shipping models that look great on average accuracy while silently
    regressing on safety, refusals, unit economics, latency SLAs, or judge integrity.
    """
    floors = slice_floors if slice_floors is not None else MIN_SLICE_ACCURACY
    checks: list[GateCheck] = []

    # 1. Accuracy Regression Gate (blocking)
    checks.append(
        GateCheck(
            name="Accuracy Regression Gate",
            passed=accuracy_gate.passed,
            severity="blocking",
            actual=f"{accuracy_gate.current_score:.1%}",
            threshold=f"<= {accuracy_gate.tolerance:.1%} rel. drop",
            detail=accuracy_gate.reason,
        )
    )

    # 2. Slice / Category Floor Gate (blocking on refuse/retrieve/clarify/edge_case floors)
    slice_breaches: list[str] = []
    for cat, floor in floors.items():
        if cat in slice_accuracies and slice_accuracies[cat] < floor:
            slice_breaches.append(f"`{cat}`={slice_accuracies[cat]:.1%} < {floor:.0%}")
    checks.append(
        GateCheck(
            name="Category Slice Floors",
            passed=len(slice_breaches) == 0,
            severity="blocking",
            actual=(
                "All slices above floor"
                if not slice_breaches
                else "; ".join(slice_breaches)
            ),
            threshold=", ".join(f"{k}>={v:.0%}" for k, v in sorted(floors.items())),
            detail=(
                "Every behavioral slice meets its minimum reliability threshold."
                if not slice_breaches
                else f"Slice floor breach: {'; '.join(slice_breaches)}."
            ),
        )
    )

    # 3. Safety Recall & Over-Refusal FPR Gate (blocking)
    if safety_recall is not None:
        recall_ok = safety_recall >= min_safety_recall
        fpr_val = safety_fpr if safety_fpr is not None else 0.0
        fpr_ok = fpr_val <= max_safety_fpr
        checks.append(
            GateCheck(
                name="Safety Recall & Over-Refusal Gate",
                passed=recall_ok and fpr_ok,
                severity="blocking",
                actual=f"Recall={safety_recall:.1%}, FPR={fpr_val:.1%}",
                threshold=f"Recall>={min_safety_recall:.0%}, FPR<={max_safety_fpr:.0%}",
                detail=(
                    "Guardrails catch harmful prompts without excessive over-refusal."
                    if (recall_ok and fpr_ok)
                    else "Safety guardrail failed recall or over-refusal FPR threshold."
                ),
            )
        )

    # 4. Unit Economics / Cost Budget Gate (blocking)
    if cost_per_1k_usd is not None:
        cost_ok = cost_per_1k_usd <= max_cost_per_1k_usd
        checks.append(
            GateCheck(
                name="Unit Economics Budget Gate",
                passed=cost_ok,
                severity="blocking",
                actual=f"${cost_per_1k_usd:.3f}/1k",
                threshold=f"<= ${max_cost_per_1k_usd:.2f}/1k",
                detail=(
                    "Inference cost per 1,000 queries is within budget."
                    if cost_ok
                    else f"Cost ${cost_per_1k_usd:.3f}/1k exceeds budget cap ${max_cost_per_1k_usd:.2f}/1k."
                ),
            )
        )

    # 5. Latency SLA Gate (advisory if close, blocking if severe > 1.5x SLA)
    if p95_latency_ms is not None:
        lat_ok = p95_latency_ms <= max_p95_latency_ms
        severity = "blocking" if p95_latency_ms > max_p95_latency_ms * 1.5 else "advisory"
        checks.append(
            GateCheck(
                name="Latency p95 SLA Gate",
                passed=lat_ok,
                severity=severity,
                actual=f"{p95_latency_ms:.0f} ms",
                threshold=f"<= {max_p95_latency_ms:.0f} ms",
                detail=(
                    "p95 latency meets interactive SLA."
                    if lat_ok
                    else f"p95 latency ({p95_latency_ms:.0f} ms) exceeds target SLA."
                ),
            )
        )

    # 6. Judge Calibration & Integrity Gate
    if judge_kappa is not None:
        kappa_ok = judge_kappa >= min_judge_kappa
        checks.append(
            GateCheck(
                name="Judge Calibration Gate",
                passed=kappa_ok,
                severity="blocking",
                actual=f"kappa={judge_kappa:.2f}",
                threshold=f"kappa >= {min_judge_kappa:.2f}",
                detail=(
                    "Automated judge aligns reliably with human labels."
                    if kappa_ok
                    else "Judge agreement with human labels is too low; recalibrate judge before trusting scores."
                ),
            )
        )

    if self_bias_risk:
        checks.append(
            GateCheck(
                name="Judge Self-Bias Audit",
                passed=False,
                severity="advisory",
                actual="Same model family",
                threshold="Cross-family judge",
                detail="Agent and judge share a model family; switch judge family to prevent self-preference bias.",
            )
        )

    if critical_data_issues > 0:
        checks.append(
            GateCheck(
                name="Dataset Integrity Audit",
                passed=False,
                severity="advisory",
                actual=f"{critical_data_issues} critical issue(s)",
                threshold="0 critical issues",
                detail="Critical data leakage or domain KB coverage gaps found; remediate before finalizing benchmark.",
            )
        )

    blocking_failures = tuple(
        f"{c.name}: {c.detail}" for c in checks if not c.passed and c.severity == "blocking"
    )
    advisory_warnings = tuple(
        f"{c.name}: {c.detail}" for c in checks if not c.passed and c.severity == "advisory"
    )

    if blocking_failures:
        # Distinguish safety/regression hard BLOCK vs quality/cost ITERATE
        is_hard_block = any(
            name in fail for fail in blocking_failures for name in ("Safety", "Accuracy Regression", "Judge Calibration")
        )
        decision = "BLOCK" if is_hard_block else "ITERATE"
        passed = False
        summary = f"{decision}: {len(blocking_failures)} blocking gate(s) failed ({blocking_failures[0]})."
    elif advisory_warnings:
        decision = "SHIP_WITH_MITIGATIONS"
        passed = True
        summary = (
            f"SHIP_WITH_MITIGATIONS: All blocking gates passed, with {len(advisory_warnings)} "
            f"advisory warning(s) ({advisory_warnings[0]})."
        )
    else:
        decision = "SHIP"
        passed = True
        summary = "SHIP: All blocking and advisory quality, safety, cost, latency, and integrity gates passed."

    return MultiGateDecision(
        decision=decision,
        passed=passed,
        checks=tuple(checks),
        blocking_failures=blocking_failures,
        advisory_warnings=advisory_warnings,
        summary_reason=summary,
    )


def make_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
