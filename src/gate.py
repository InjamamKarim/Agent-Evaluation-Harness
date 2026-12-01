"""Score history persistence and automated CI regression gate."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.config import HISTORY_FILE, TOLERANCE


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


@dataclass(frozen=True)
class GateDecision:
    """Outcome of the CI regression gate check."""

    passed: bool
    current_score: float
    best_score: float | None
    relative_drop: float
    tolerance: float
    reason: str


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


def make_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
