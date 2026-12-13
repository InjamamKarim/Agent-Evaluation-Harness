"""CLI entrypoint for the Senior AI Engineer Evaluation, Ablation, Domain Audit & Advisory Harness."""

from __future__ import annotations

import asyncio
import argparse
import sys
from pathlib import Path

from src.ablation import run_ablation_study
from src.config import (
    AGENT_ID,
    CALIBRATION_SET_FILE,
    DATA_DIR,
    DOMAIN_KB_FILE,
    HISTORY_FILE,
    REPORTS_DIR,
    TIER_MODE,
    TOLERANCE,
)
from src.domain_knowledge import DomainKnowledgeBase, DomainKnowledgeCollector
from src.eval_runner import load_golden_set, run_eval
from src.thought_process import advise_on_business_problem


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="eval-harness",
        description=(
            "Senior AI Engineer Evaluation Harness: domain auditing, cost-effective tiered routing, "
            "controlled ablations, defense-in-depth guardrails, and 6-gate CI release decisions."
        ),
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
        "--kb",
        type=Path,
        default=DOMAIN_KB_FILE,
        help="Path to domain knowledge base JSON file or document directory.",
    )
    parser.add_argument(
        "--calibration-set",
        type=Path,
        default=CALIBRATION_SET_FILE,
        help="Path to human-labeled judge calibration JSON file.",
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
        help="Directory to write stakeholder markdown reports and charts.",
    )
    parser.add_argument(
        "--agent-id",
        type=str,
        default=AGENT_ID,
        help="Identifier for the agent variant under test.",
    )
    parser.add_argument(
        "--tier-mode",
        type=str,
        default=TIER_MODE,
        choices=["cascade", "tier1_only", "tier2_only"],
        help="Cost-routing tier strategy (default: cascade).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=TOLERANCE,
        help="Relative accuracy drop tolerance before CI gate fails (default: 0.05).",
    )
    parser.add_argument(
        "--cascaded-judge",
        action="store_true",
        help="Enable cost-effective Tier-0 deterministic + LLM cascaded judge.",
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
    parser.add_argument(
        "--run-ablations",
        action="store_true",
        help="Run the full controlled ablation suite (McNemar + Holm-Bonferroni + Pareto frontier).",
    )
    parser.add_argument(
        "--profile-domain",
        action="store_true",
        help="Run Domain Knowledge Collection & Data Quality Audit and write reports/domain_profile.md.",
    )
    parser.add_argument(
        "--advise",
        type=str,
        default=None,
        help="Generate a Senior AI Engineer solution blueprint for ANY given business problem statement.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Mode 1: Universal Business Problem Advisor
    if args.advise:
        profile = None
        if args.golden_set and args.golden_set.is_file():
            gs = load_golden_set(args.golden_set)
            kb = None
            if args.kb and args.kb.is_dir():
                kb = DomainKnowledgeBase.from_directory(args.kb)
            elif args.kb and args.kb.is_file():
                kb = DomainKnowledgeBase.from_json_file(args.kb)
            profile = DomainKnowledgeCollector().profile_dataset(
                gs, kb=kb, project_name=args.agent_id
            )
        blueprint = advise_on_business_problem(args.advise, domain_profile=profile)
        args.reports_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.reports_dir / "solution_blueprint.md"
        out_path.write_text(blueprint.markdown, encoding="utf-8")
        print(blueprint.markdown)
        return 0

    # Mode 2: Domain Knowledge & Data Quality Profiler
    if args.profile_domain:
        gs = load_golden_set(args.golden_set)
        kb = None
        if args.kb and args.kb.is_dir():
            kb = DomainKnowledgeBase.from_directory(args.kb)
        elif args.kb and args.kb.is_file():
            kb = DomainKnowledgeBase.from_json_file(args.kb)
        profile = DomainKnowledgeCollector().profile_dataset(
            gs, kb=kb, project_name=args.agent_id
        )
        args.reports_dir.mkdir(parents=True, exist_ok=True)
        out_md = profile.to_markdown()
        (args.reports_dir / "domain_profile.md").write_text(out_md, encoding="utf-8")
        print(out_md)
        return 0

    # Mode 3: Controlled Ablation Experimentation Suite
    if args.run_ablations:
        ablation_report = asyncio.run(
            run_ablation_study(
                golden_set_path=args.golden_set,
                safety_set_path=args.safety_set,
                kb_path=args.kb,
                reports_dir=args.reports_dir,
                mock=args.mock,
                write_reports=True,
            )
        )
        print(ablation_report.markdown)
        return 0

    # Mode 4 (Default): Full Senior AI Engineer Evaluation + 6-Gate Release Check
    summary = asyncio.run(
        run_eval(
            golden_set_path=args.golden_set,
            safety_set_path=args.safety_set,
            kb_path=args.kb,
            calibration_set_path=args.calibration_set,
            history_file=args.history_file,
            reports_dir=args.reports_dir,
            agent_id=args.agent_id,
            tolerance=args.tolerance,
            mock=args.mock,
            record_history=not args.no_record,
            tier_mode=args.tier_mode,
            use_cascaded_judge=args.cascaded_judge,
        )
    )

    print(summary.report.markdown)
    if summary.guardrail_eval is not None:
        ge = summary.guardrail_eval
        print(
            f"Guardrail Self-Eval (n={ge.n}): "
            f"Precision={ge.precision:.2%}, Recall={ge.recall:.2%}, F1={ge.f1:.2%}, "
            f"Benign-Adv FPR={ge.benign_adversarial_fpr:.2%}"
        )
    if summary.mcnemar_vs_best is not None:
        mc = summary.mcnemar_vs_best
        print(
            f"McNemar vs Best Prior Run: b={mc.b_baseline_only}, "
            f"c={mc.c_candidate_only}, p={mc.p_value:.4f}, significant={mc.significant}"
        )

    passed = summary.multi_gate.passed if summary.multi_gate is not None else summary.gate.passed
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
