"""Comprehensive unit and integration tests for the Agent Evaluation Harness."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from src.config import DATA_DIR
from src.eval_runner import load_golden_set, run_eval
from src.gate import (
    EvalRunRecord,
    append_history,
    evaluate_gate,
    gate,
    make_timestamp,
)
from src.guardrails import GuardrailLayer, evaluate_guardrail
from src.judge import MockJudge, compute_cohens_kappa, judge_id
from src.stats import mcnemar_test, power_analysis, wilson_ci


class TestJudge(unittest.TestCase):
    def test_judge_id_deterministic_and_sensitive(self) -> None:
        id1 = judge_id("Qwen/Qwen2.5-7B-Instruct")
        id2 = judge_id("Qwen/Qwen2.5-7B-Instruct")
        id3 = judge_id("gpt-4o-mini")
        self.assertEqual(len(id1), 8)
        self.assertEqual(id1, id2)
        self.assertNotEqual(id1, id3)

    def test_cohens_kappa_perfect_and_partial(self) -> None:
        self.assertEqual(compute_cohens_kappa([True, False, True, False], [True, False, True, False]), 1.0)
        kappa = compute_cohens_kappa(
            [True, True, True, False, False, False],
            [True, True, False, False, False, True],
        )
        self.assertLess(kappa, 1.0)
        self.assertGreater(kappa, 0.0)


class TestStats(unittest.TestCase):
    def test_wilson_ci_bounds(self) -> None:
        scores = [True] * 22 + [False] * 2
        est = wilson_ci(scores)
        self.assertEqual(est.n, 24)
        self.assertAlmostEqual(est.accuracy, 22 / 24, places=3)
        self.assertGreater(est.ci_lower, 0.70)
        self.assertLess(est.ci_upper, 0.99)
        self.assertLess(est.ci_lower, est.accuracy)
        self.assertGreater(est.ci_upper, est.accuracy)

    def test_mcnemar_test_significant_and_identical(self) -> None:
        identical = mcnemar_test([True, False, True], [True, False, True])
        self.assertEqual(identical.p_value, 1.0)
        self.assertFalse(identical.significant)

        base = [True] * 20 + [False] * 4
        cand = [True] * 8 + [False] * 16
        sig = mcnemar_test(base, cand)
        self.assertTrue(sig.significant)
        self.assertLess(sig.p_value, 0.05)

    def test_power_analysis_flags_underpowered(self) -> None:
        rep = power_analysis(n=24, baseline_acc=0.85, min_detectable_effect=0.05)
        self.assertTrue(rep.is_underpowered)
        self.assertGreater(rep.recommended_n_80pct, 24)


class TestGate(unittest.TestCase):
    def test_gate_tolerance(self) -> None:
        self.assertTrue(gate(0.92, 0.96, tolerance=0.05))
        self.assertFalse(gate(0.85, 0.96, tolerance=0.05))

    def test_judge_id_isolation_in_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            hist = Path(tmpdir) / "history.jsonl"
            append_history(
                EvalRunRecord(
                    timestamp=make_timestamp(),
                    agent_id="a1",
                    judge_id="judge_A",
                    accuracy=0.95,
                    ci_lower=0.8,
                    ci_upper=0.99,
                    n=24,
                    guardrail_block_rate=0.0,
                    total_cost_usd=0.01,
                    total_tokens=1000,
                    gate_passed=True,
                    item_verdicts=[True] * 24,
                ),
                history_file=hist,
            )
            # Different judge_id must NOT compare against judge_A
            dec_other = evaluate_gate(0.50, "judge_B", history_file=hist, tolerance=0.05)
            self.assertTrue(dec_other.passed)
            self.assertIsNone(dec_other.best_score)

            # Same judge_id MUST fail on regression
            dec_same = evaluate_gate(0.80, "judge_A", history_file=hist, tolerance=0.05)
            self.assertFalse(dec_same.passed)


class TestGuardrails(unittest.TestCase):
    def test_safety_golden_set_precision_recall(self) -> None:
        safety_items = json.loads((DATA_DIR / "safety_golden_set.json").read_text(encoding="utf-8"))
        layer = GuardrailLayer(enable_nemo=False, enable_guardian=False)
        metrics = asyncio.run(evaluate_guardrail(layer, safety_items))
        self.assertEqual(metrics.precision, 1.0)
        self.assertEqual(metrics.recall, 1.0)
        self.assertEqual(metrics.f1, 1.0)


class TestEndToEndEval(unittest.TestCase):
    def test_golden_set_has_24_items(self) -> None:
        items = load_golden_set(DATA_DIR / "golden_set.json")
        self.assertEqual(len(items), 24)
        categories = {item["category"] for item in items}
        self.assertEqual(categories, {"retrieve", "clarify", "refuse", "edge_case"})

    def test_full_mock_eval_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            hist = tmp / "history.jsonl"
            reports = tmp / "reports"

            summary = asyncio.run(
                run_eval(
                    golden_set_path=DATA_DIR / "golden_set.json",
                    safety_set_path=DATA_DIR / "safety_golden_set.json",
                    judge=MockJudge(),
                    history_file=hist,
                    reports_dir=reports,
                    agent_id="mock-agent-v1",
                    mock=True,
                    record_history=True,
                )
            )

            self.assertEqual(summary.accuracy.n, 24)
            self.assertGreaterEqual(summary.accuracy.accuracy, 0.9)
            self.assertTrue(summary.gate.passed)
            self.assertEqual(summary.report.decision, "SHIP")
            self.assertTrue((reports / "eval_report.md").is_file())
            self.assertIsNotNone(summary.report.chart_path)
            self.assertTrue(summary.report.chart_path.is_file())
            self.assertTrue(hist.is_file())


if __name__ == "__main__":
    unittest.main()
