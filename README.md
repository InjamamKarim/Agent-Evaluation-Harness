# Agent Evaluation Harness

Production-ready evaluation harness for LLM agents built around reproducibility, statistical rigor, safety guardrails, CI regression gating, and executive stakeholder reporting.

## Architecture
- **Golden Sets (`data/golden_set.json`, `data/safety_golden_set.json`)**: Version-controlled datasets of 24 domain questions (`retrieve`, `clarify`, `refuse`, `edge_case` including look-alike pairs) and safety test cases.
- **Isolated Agent Runner (`src/agent_runner.py`, `workers/sample_agent.py`)**: Executes the agent under test in an isolated subprocess per question with timeout enforcement.
- **Adapter-Based Structured Judge (`src/judge.py`)**: Uses OpenAI-compatible structured JSON output (`VERDICT_SCHEMA`) and tracks a SHA-256 `judge_id` fingerprint so scores from different judges are never compared. Includes Cohen's $\kappa$ calibration.
- **Statistical Rigor (`src/stats.py`)**: Computes Wilson score 95% confidence intervals, McNemar's paired significance test, and statistical power analysis.
- **Score History & CI Gate (`src/gate.py`)**: Logs longitudinal runs to `history.jsonl` and fails CI if accuracy drops beyond `TOLERANCE` relative to the best prior run sharing the same `judge_id`.
- **Safety Guardrails (`src/guardrails.py`, `guardrails_config/`)**: Programmable input/output rails, optional NeMo Guardrails and Granite Guardian integration, plus precision/recall self-evaluation on `data/safety_golden_set.json`.
- **Stakeholder Storytelling (`src/storytelling.py`)**: Generates decision-first markdown reports (`reports/eval_report.md`) and 95% CI error-bar charts.

## Quickstart

```bash
# Offline deterministic dry-run (no API keys required)
.venv/bin/python -m src.cli --mock

# Live run (configure .env from .env.example first)
.venv/bin/python -m src.cli
```

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
