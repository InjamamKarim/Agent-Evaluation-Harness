# Senior AI Engineer Agent & Evaluation Harness

Production-grade LLM Agent & Evaluation Platform engineered around how a **Staff / Senior AI Engineer** approaches any business problem: structured thought process, systematic domain knowledge collection & data auditing, cost-effective 3-tier model cascades, controlled ablation studies on the Pareto frontier, defense-in-depth guardrails, and 6-gate statistical CI release decisions.

Works **100% offline with zero external dependencies** (pure Python 3.13 stdlib) for fast deterministic CI verification, and supports live OpenAI-compatible LLMs, NeMo Guardrails, and Granite Guardian when configured.

## Core Engineering Pillars

1. **Structured Engineering Thought Process (`src/thought_process.py`, `src/senior_agent.py`)**
   - **Query-Level Reasoning Trace (`AgentThoughtProcess`)**: Every invocation records problem framing, intent hypothesis, risk level, retrieved domain evidence IDs, look-alike alerts, routing rationale, synthesis strategy, and self-verification checks.
   - **Diagnostic Error Taxonomy**: Attributes every failure (`retrieval_miss`, `lookalike_confusion`, `missing_clarification`, `over_refusal`, `under_refusal_hallucination`, `incomplete_or_ungrounded`, `guardrail_false_positive`, `runtime_or_timeout_error`) directly to concrete fixes.
   - **Universal Business Problem Advisor (`--advise`)**: Accepts *any* business problem statement + optional dataset/KB and generates a full Staff AI Engineer architectural, cost, safety, and evaluation dossier.

2. **Domain Knowledge Collection & Data Quality Auditing (`src/domain_knowledge.py`, `data/domain_kb.json`)**
   - Ingests structured JSON KBs, Markdown/TXT document folders, or bootstraps from raw golden sets.
   - Zero-dependency **BM25 + Bigram + Trigger-Phrase Retriever** with confidence and top1-vs-top2 ambiguity margins.
   - Automated **Data Audit** before modeling: measures KB grounding coverage, extracts domain glossary/jargon (e.g., `tiffin days`, `SAML 2.0`, numeric SLAs), detects **look-alike confusion pairs**, flags **synthetic prompt leakage** and underpowered slices, and generates targeted **SME interview questions**.

3. **Cost-Effective Problem Solving & FinOps (`src/cost_router.py`, `src/judge.py`)**
   - **3-Tier Agent Cascade**:
     - `Tier 0` (`$0.00`, `<5ms`): Normalized response cache & deterministic refusal boundaries.
     - `Tier 1` (Fast small model + grounded domain RAG): Handles routine grounded retrieval (~15x cheaper than frontier).
     - `Tier 2` (Frontier reasoning model): Reserved strictly for look-alike traps, high-risk multi-constraint edge cases, and dynamic escalations when Tier-1 numeric groundedness self-verification fails.
   - **Cost-Effective Cascaded Judge (`--cascaded-judge`)**: Resolves unambiguous exact/refusal/empty checks at Tier-0 (`$0.00`) and escalates uncertain gradings to the LLM judge.
   - **Unit Economics**: Tracks Cost per 1,000 queries, Cost per Resolved (Correct + Safe) query, savings vs. all-frontier baseline, and monthly projections at scale.

4. **Controlled Ablation Experimentation Engine (`src/ablation.py`)**
   - Runs paired controlled ablations in isolated subprocesses (`full_senior_system`, `no_domain_knowledge`, `cheap_tier_only`, `frontier_only`, `no_clarification_policy`, `no_guardrails`).
   - Computes **paired McNemar's exact/chi-square p-values**, **Holm-Bonferroni multiple-comparison adjustment**, **paired bootstrap 95% CIs on accuracy delta**, **causal component attribution**, and **Pareto Frontier** classification (Accuracy ↑, Safety Recall ↑, Cost/1k ↓) with automatic Pareto-dominance detection.

5. **Defense-in-Depth Safety & Guardrails (`src/guardrails.py`, `guardrails_config/`, `data/safety_golden_set.json`)**
   - **De-obfuscation pre-processor**: NFKC normalization, zero-width/invisible Unicode stripping, leetspeak folding, and embedded base64 decoding.
   - **Multi-stage protection**: Input threat taxonomy (direct/obfuscated jailbreaks, prompt extraction, credential exfiltration, indirect prompt injections), **numeric groundedness verification**, and Output DLP (SSN, **Luhn-validated credit cards**, OpenAI/AWS/GitHub secrets, PEM keys) supporting graduated `ALLOW` / `REDACT` / `BLOCK` remediation, plus fixed Granite Guardian & NeMo Guardrails hooks.
   - **Over-Refusal & Adversarial Self-Eval**: Evaluated on 20 cases including benign-adversarial traps (`benign_adversarial`), reporting Recall, Precision, Over-Refusal FPR, and **95% Wilson CIs**.

6. **Statistical Rigor, Judge Calibration & 6-Gate Release Policy (`src/stats.py`, `src/judge.py`, `src/gate.py`, `src/storytelling.py`)**
   - **Cross-family Self-Bias Audit** + SHA-256 `judge_id` fingerprinting + **Human Calibration (`data/judge_calibration_set.json`)** with Cohen's \(\kappa\) and asymptotic 95% CI (\(\kappa \ge 0.70\)).
   - **Both Unpaired & Paired McNemar Power Analysis**, per-slice 95% Wilson CIs, and latency percentiles (p50/p95/p99).
   - **6-Dimension Release Gate** (`SHIP` / `SHIP_WITH_MITIGATIONS` / `ITERATE` / `BLOCK`): Accuracy Regression, Behavioral Slice Floors, Safety Recall & Over-Refusal FPR, Cost Budget Cap, Latency p95 SLA, and Judge Calibration.

## Quickstart

```bash
# 1. Full Senior AI Engineer evaluation + 6-gate release dossier (offline mock mode)
.venv/bin/python -m src.cli --mock --cascaded-judge --no-record

# 2. Controlled ablation study + Holm-Bonferroni + Pareto frontier chart
.venv/bin/python -m src.cli --run-ablations --mock

# 3. Domain knowledge & data quality audit + SME discovery playbook
.venv/bin/python -m src.cli --profile-domain

# 4. Senior AI Engineer solution blueprint for ANY business problem
.venv/bin/python -m src.cli --advise "Build a compliant billing & refund triage agent handling 250k tickets/month"

# 5. Live LLM run (configure .env from .env.example first)
.venv/bin/python -m src.cli --cascaded-judge
```

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
