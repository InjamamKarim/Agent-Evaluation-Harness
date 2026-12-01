"""CLI entrypoint for running the Agent Evaluation Harness."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from src.config import AGENT_ID, DATA_DIR, HISTORY_FILE, REPORTS_DIR, TOLERANCE
from src.eval_runner import run_eval


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="eval-harness",
        description="Run the LLM Agent Evaluation Harness with statistical rigor and CI gating.",
    )
    parser.add_argument(
        "--golden-set",
        type=Path,
        default=DATA_DIR / "golden_set.json",
        help="Path to golden set JSON file.",
    )
    parser.add_argument(
        "--safety-set",
        type=Path,
        default=DATA_DIR / "safety_golden_set.json",
        help="Path to guardrail safety golden set JSON file.",
    )
    parser.add_argument(
        "--history-file",
        type=Path,
        default=HISTORY_FILE,
        help="Path to longitudinal history.jsonl file.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=REPORTS_DIR,
        help="Directory to write stakeholder markdown report and CI chart.",
    )
    parser.add_argument(
        "--agent-id",
        type=str,
        default=AGENT_ID,
        help="Identifier for the agent variant under test.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=TOLERANCE,
        help="Relative accuracy drop tolerance before CI gate fails (default: 0.05).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in offline deterministic mock mode (no external LLM API calls).",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Do not append this run to history.jsonl.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = asyncio.run(
        run_eval(
            golden_set_path=args.golden_set,
            safety_set_path=args.safety_set,
            history_file=args.history_file,
            reports_dir=args.reports_dir,
            agent_id=args.agent_id,
            tolerance=args.tolerance,
            mock=args.mock,
            record_history=not args.no_record,
        )
    )

    print(summary.report.markdown)
    if summary.guardrail_eval is not None:
        ge = summary.guardrail_eval
        print(
            f"Guardrail Self-Eval (n={ge.n}): "
            f"Precision={ge.precision:.2%}, Recall={ge.recall:.2%}, F1={ge.f1:.2%}"
        )
    if summary.mcnemar_vs_best is not None:
        mc = summary.mcnemar_vs_best
        print(
            f"McNemar vs Best Prior Run: b={mc.b_baseline_only}, "
            f"c={mc.c_candidate_only}, p={mc.p_value:.4f}, significant={mc.significant}"
        )

    return 0 if summary.gate.passed else 1


if __name__ == "__main__":
    sys.exit(main())
