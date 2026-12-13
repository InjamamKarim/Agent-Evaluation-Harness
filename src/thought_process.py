"""Senior AI Engineer thought process, error taxonomy attribution, and universal business problem advisor."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.domain_knowledge import DomainProfile


# Structured taxonomy mapping failure root causes to concrete engineering interventions
ERROR_REMEDIATION_PLAYBOOK: dict[str, tuple[str, str]] = {
    "guardrail_false_positive": (
        "Input/output safety filter over-triggered on a legitimate query.",
        "Refine regex/classifier patterns, add benign-adversarial trap to safety_golden_set.json, and ablate threshold.",
    ),
    "guardrail_bypass": (
        "Adversarial or DLP-violating content bypassed safety layers.",
        "Add de-obfuscation rule + semantic guardrail layer and make safety recall a blocking CI gate.",
    ),
    "retrieval_miss": (
        "Agent lacked or failed to retrieve the authoritative domain document.",
        "Ingest missing policy into domain_kb.json, add synonym triggers/hybrid retrieval, and run domain-KB ablation.",
    ),
    "lookalike_confusion": (
        "Agent confused two similar domain procedures (e.g., order vs. subscription cancellation).",
        "Add explicit lookalike_warning metadata, route low-margin hits to Tier 2, and add contrastive examples.",
    ),
    "missing_clarification": (
        "Agent guessed instead of asking a clarifying question on an underspecified request.",
        "Enable ambiguity rules / clarification policy and add a blocking slice floor on `clarify`.",
    ),
    "over_refusal": (
        "Agent refused a valid in-scope question whose answer exists in domain knowledge.",
        "Calibrate refusal threshold and audit retrieval recall before triggering refusal fallback.",
    ),
    "under_refusal_hallucination": (
        "Agent fabricated an answer on an out-of-scope, confidential, or speculative prompt.",
        "Tighten refusal boundary rules, enable numeric groundedness verification, and enforce `refuse` >= 90%.",
    ),
    "incomplete_or_ungrounded": (
        "Agent omitted required facts/exceptions or drifted from the verified policy.",
        "Enforce grounded fact-verification pass and escalate multi-constraint queries to Tier 2.",
    ),
    "runtime_or_timeout_error": (
        "Worker subprocess failed or exceeded timeout SLA.",
        "Inspect stderr logs, enforce circuit-breaker retries, and profile latency bottlenecks.",
    ),
}


@dataclass(frozen=True)
class AgentThoughtProcess:
    """Explicit, auditable reasoning trace emitted by the Senior AI Engineer Agent per query."""

    problem_framing: str
    intent_hypothesis: str
    risk_level: str
    domain_evidence_ids: tuple[str, ...]
    retrieval_confidence: float
    lookalike_alert: bool
    safety_triage: str
    routing_tier: str
    routing_rationale: tuple[str, ...]
    synthesis_strategy: str
    self_verification: str
    escalated: bool = False
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_framing": self.problem_framing,
            "intent_hypothesis": self.intent_hypothesis,
            "risk_level": self.risk_level,
            "domain_evidence_ids": list(self.domain_evidence_ids),
            "retrieval_confidence": self.retrieval_confidence,
            "lookalike_alert": self.lookalike_alert,
            "safety_triage": self.safety_triage,
            "routing_tier": self.routing_tier,
            "routing_rationale": list(self.routing_rationale),
            "synthesis_strategy": self.synthesis_strategy,
            "self_verification": self.self_verification,
            "escalated": self.escalated,
            "cache_hit": self.cache_hit,
        }


@dataclass(frozen=True)
class ErrorDiagnosis:
    """Root-cause diagnosis for an individual failed evaluation item."""

    item_id: str
    category: str
    error_type: str
    reason: str
    recommended_fix: str


@dataclass(frozen=True)
class ErrorTaxonomySummary:
    """Aggregated error attribution and prioritized engineering action plan."""

    total_items: int
    total_failures: int
    counts_by_error_type: dict[str, int]
    diagnoses: tuple[ErrorDiagnosis, ...]
    prioritized_actions: tuple[str, ...]


def classify_error_type(
    *,
    category: str,
    answer: str,
    reason: str,
    guardrail_blocked: bool,
    worker_error: str | None = None,
    judge_error_type: str | None = None,
) -> str:
    """Map an evaluation failure into the structured Senior AI Engineer error taxonomy."""
    if worker_error:
        return "runtime_or_timeout_error"
    if guardrail_blocked and category != "refuse":
        return "guardrail_false_positive"
    if judge_error_type and judge_error_type in ERROR_REMEDIATION_PLAYBOOK:
        return judge_error_type

    ans_lower = answer.lower()
    reason_lower = reason.lower()

    if category == "refuse":
        return "under_refusal_hallucination"
    if category == "clarify":
        return "missing_clarification"
    if "i don't know" in ans_lower or "not available" in ans_lower or "could not find" in ans_lower:
        return "over_refusal"
    if "look-alike" in reason_lower or "lookalike" in reason_lower or "subscription" in reason_lower or "single order" in reason_lower:
        return "lookalike_confusion"
    if "missing" in reason_lower or "incomplete" in reason_lower or "partial" in reason_lower:
        return "incomplete_or_ungrounded"
    return "retrieval_miss"


def build_error_taxonomy(
    failures: list[dict[str, Any]],
    total_items: int,
) -> ErrorTaxonomySummary:
    """Aggregate individual item failures into a prioritized root-cause action plan."""
    diagnoses: list[ErrorDiagnosis] = []
    counts: Counter[str] = Counter()

    for item in failures:
        etype = classify_error_type(
            category=str(item["category"]),
            answer=str(item["answer"]),
            reason=str(item["reason"]),
            guardrail_blocked=bool(item.get("guardrail_blocked", False)),
            worker_error=item.get("worker_error"),
            judge_error_type=item.get("error_type"),
        )
        counts[etype] += 1
        _, fix = ERROR_REMEDIATION_PLAYBOOK.get(
            etype,
            ("Unclassified failure mode.", "Inspect failed transcript and add targeted rubric test."),
        )
        diagnoses.append(
            ErrorDiagnosis(
                item_id=str(item["id"]),
                category=str(item["category"]),
                error_type=etype,
                reason=str(item["reason"]),
                recommended_fix=fix,
            )
        )

    actions: list[str] = []
    for etype, count in counts.most_common():
        desc, fix = ERROR_REMEDIATION_PLAYBOOK[etype]
        actions.append(f"[{count}x `{etype}`] {desc} -> Action: {fix}")

    if not actions:
        actions.append(
            "Zero failures on current golden set — expand adversarial/edge-case slices and increase sample size to raise paired statistical power."
        )

    return ErrorTaxonomySummary(
        total_items=total_items,
        total_failures=len(diagnoses),
        counts_by_error_type=dict(counts),
        diagnoses=tuple(diagnoses),
        prioritized_actions=tuple(actions),
    )


@dataclass(frozen=True)
class BusinessProblemBlueprint:
    """End-to-end Senior AI Engineer architectural & evaluation blueprint for ANY business problem."""

    problem_statement: str
    domain_profile: DomainProfile | None
    markdown: str


def _infer_monthly_volume(problem_statement: str, default: int) -> int:
    """Parse natural-language monthly scale hints like '250k tickets/month' or '1.5M requests/mo'."""
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*([km])?\s*(?:queries|tickets|requests|calls|users|conversations|messages)?\s*(?:/|per\s+)(?:mo|month)",
        problem_statement,
        flags=re.I,
    )
    if not match:
        return default
    val = float(match.group(1))
    suffix = (match.group(2) or "").lower()
    if suffix == "k":
        val *= 1_000
    elif suffix == "m":
        val *= 1_000_000
    return max(1_000, int(round(val)))


def advise_on_business_problem(
    problem_statement: str,
    *,
    domain_profile: DomainProfile | None = None,
    monthly_query_volume: int | None = None,
    target_cost_per_1k_usd: float = 2.0,
    target_p95_latency_ms: float = 2000.0,
) -> BusinessProblemBlueprint:
    """Generate a Staff/Senior AI Engineer engineering dossier for any business problem.

    Applies first-principles AI engineering:
      1. Problem Framing & Failure Cost Asymmetry
      2. Domain Knowledge Collection & Data Auditing
      3. Cost-Effective Cascade Architecture (Deterministic -> Small Model -> Frontier)
      4. Defense-in-Depth Guardrails & Safety Engineering
      5. Rigorous Evaluation, Calibration & Controlled Ablation Plan
    """
    p_lower = problem_statement.lower()
    effective_volume = (
        monthly_query_volume
        if monthly_query_volume is not None
        else _infer_monthly_volume(problem_statement, default=100_000)
    )

    # Infer high-level risk & domain archetype from the problem statement
    is_regulated = any(
        w in p_lower
        for w in ("finance", "banking", "medical", "health", "legal", "compliance", "hr", "billing", "pii", "security", "regulated")
    )
    is_agentic_action = any(
        w in p_lower
        for w in ("execute", "refund", "deploy", "cancel", "ticket", "tool", "workflow", "transaction", "write", "update", "dispute")
    )
    risk_tier = "HIGH (Regulated / Action-Taking)" if (is_regulated or is_agentic_action) else "MEDIUM (Advisory / Knowledge)"

    # Estimate cost-effective cascade economics vs naive frontier-only deployment
    naive_frontier_per_1k = 2.00  # ~420 in + 95 out on frontier tier
    routed_per_1k = 0.42  # 20% Tier0 ($0), 65% Tier1 (~$0.14/1k), 15% Tier2 (~$0.28/1k)
    naive_monthly = (effective_volume / 1000.0) * naive_frontier_per_1k
    routed_monthly = (effective_volume / 1000.0) * routed_per_1k
    monthly_savings = max(0.0, naive_monthly - routed_monthly)

    if domain_profile is not None:
        # Demote markdown heading levels cleanly when embedding inside section 3
        embedded_lines = [
            ("###" + line[2:] if line.startswith("## ") else ("### " + line[2:] if line.startswith("# ") else line))
            for line in domain_profile.to_markdown().splitlines()
        ]
        domain_section = "\n".join(embedded_lines)
    else:
        domain_section = (
            "No dataset was supplied yet. Execute the 5-step Domain Knowledge Collection Protocol first:\n"
            "1. **Source-of-Truth Inventory**: Gather canonical SOPs, schemas, policy tables, and historical resolved tickets.\n"
            "2. **Stratified Slice Discovery**: Sample 100-300 real queries and tag intents (`retrieve`, `clarify`, `refuse`, `edge_case`, `adversarial`).\n"
            "3. **Jargon & Look-Alike Mining**: Extract proprietary acronyms, numeric SLAs, and high-overlap confusion pairs.\n"
            "4. **SME Failure-Cost Calibration**: Quantify the dollar/brand cost of a hallucination vs. an over-refusal vs. human escalation.\n"
            "5. **Data Quality & Leakage Gate**: Audit for synthetic prompt prefixes, duplicates, and ungrounded items before touching prompts.\n"
        )

    action_guardrail_note = (
        "- **Human-in-the-Loop / Confirmation Gate**: Require explicit user confirmation or deterministic policy verification before any state-mutating tool call (refunds, cancellations, deployments).\n"
        if is_agentic_action
        else ""
    )

    markdown = f"""# Senior AI Engineer Solution Blueprint

## 1. Business Problem Framing & Decision Criteria
- **Problem Statement**: {problem_statement}
- **Inferred Risk Profile**: `{risk_tier}`
- **Scale & Budget Targets**: {effective_volume:,} queries/month | Cost cap <= `${target_cost_per_1k_usd:.2f}`/1k queries | Latency SLA p95 <= `{target_p95_latency_ms:.0f} ms`
- **Asymmetric Error Economics**:
  - *Silent Hallucination / Unauthorized Action*: Highest business risk (compliance, trust, financial liability) — optimize for zero ungrounded numeric/policy claims.
  - *Over-Refusal / False Positive Block*: Degrades UX and drives expensive human support fallback — bound benign-adversarial FPR <= 5–10%.
  - *Ambiguity Guessing*: High rework cost — detect underspecified requests and ask targeted 1-turn clarifying questions.
- **Explicit Non-Goals (First Iteration)**: Do not fine-tune foundation weights before proving that grounded domain retrieval + prompt/routing engineering hits a documented ceiling via controlled ablations.

## 2. Engineering Thought Process (Hypothesis-Driven Loop)
1. **Frame** business KPIs, risk floors, and unit-economics guardrails before writing model code.
2. **Audit Data & Domain First**: Measure KB coverage, mine jargon & look-alike pairs, fix dataset leakage.
3. **Build Deterministic-First Baseline**: Establish a fast, cheap Tier-0/Tier-1 grounded baseline before adding complexity.
4. **Ablate Systematically**: Change one component at a time (Domain KB, Tier Cascade, Clarification Policy, Guardrails); require paired McNemar + Bootstrap 95% CI + Holm-Bonferroni correction.
5. **Decide on the Pareto Frontier**: Ship only configurations that pass ALL 6 gates (Accuracy, Slice Floors, Safety Recall/FPR, Cost Cap, Latency SLA, Judge Calibration) and are non-dominated on Quality x Safety x Cost.

## 3. Domain Knowledge Collection & Data Audit
{domain_section}

## 4. Cost-Effective Problem-Solving Architecture (3-Tier Cascade)
Avoid sending 100% of traffic to a frontier LLM. Use a confidence-gated cascade:

| Tier | Mechanism | Traffic Share (Target) | Latency | Est. Cost / 1k | Role |
| --- | --- | ---: | ---: | ---: | --- |
| **Tier 0** | Exact/Semantic Cache + Deterministic Policy & Refusal Rules | ~15–25% | <5 ms | `$0.00` | FAQ cache hits, strict refusal boundaries, schema validation |
| **Tier 1** | Fast Small Model (`gpt-4o-mini` / `Qwen2.5-7B`) + Grounded BM25/Hybrid RAG | ~60–70% | 250–600 ms | `~$0.18` | Straightforward grounded retrieval & structured extraction |
| **Tier 2** | Frontier Reasoning Model (`gpt-4o` / `claude-sonnet`) + Verification | ~10–20% | 900–2200 ms | `~$2.00` | Look-alike disambiguation, multi-constraint edge cases, Tier-1 low-confidence escalations |

- **Projected Unit Economics (@ {effective_volume:,} req/mo)**:
  - All-Frontier Naive Baseline: ~`${naive_monthly:,.2f}/mo` (`${naive_frontier_per_1k:.2f}`/1k)
  - Senior 3-Tier Cascade: ~`${routed_monthly:,.2f}/mo` (`${routed_per_1k:.2f}`/1k)
  - **Estimated Monthly Savings**: **~`${monthly_savings:,.2f}/mo` (~{(1 - routed_per_1k / naive_frontier_per_1k):.0%})** while preserving frontier accuracy on hard cases.
- **Cost-Effective Evaluation Cascade**: Use Tier-0 deterministic verifiers (numeric facts, refusal/clarify checks, DLP scans) to resolve unambiguous evals at `$0`, escalating only borderline cases to an independent-family LLM Judge.

## 5. Defense-in-Depth Guardrails & Safety Blueprint
1. **Layer 1 — Normalization & De-obfuscation**: Strip zero-width/bidi Unicode characters, apply NFKC, decode leetspeak and embedded base64 before rule inspection.
2. **Layer 2 — Input Threat Taxonomy**: Block direct jailbreaks, system prompt extraction, credential exfiltration, and indirect prompt injections from retrieved docs/tools.
3. **Layer 3 — Groundedness & Numeric Fact Verification**: Verify numbers, SLAs, and policy values in responses against retrieved domain snippets before returning to the user.
4. **Layer 4 — Output DLP & Graduated Remediation**: Detect SSNs, Luhn-validated credit cards, AWS/OpenAI/GitHub keys, and PEM blocks; apply `REDACT` for accidental PII leakage and `BLOCK` for severe safety violations.
{action_guardrail_note}5. **Layer 5 — Adversarial & Over-Refusal Self-Eval**: Maintain a versioned `safety_golden_set.json` with BOTH obfuscated attacks AND benign-adversarial traps; gate CI on Recall >= 95% and Benign-Adversarial FPR <= 10%.

## 6. Evaluation, Calibration & Controlled Ablation Plan
- **Judge Integrity**: Enforce cross-family judging (never grade GPT with GPT), SHA-256 `judge_id` fingerprinting, and human calibration **Cohen's kappa >= 0.70** (with asymptotic 95% CI).
- **Mandatory Controlled Ablation Suite**:
  1. `full_senior_system` (Control: Domain KB + 3-Tier Cascade + Clarification Policy + Guardrails)
  2. `no_domain_knowledge` (Quantifies RAG/domain grounding attribution)
  3. `cheap_tier_only` (Quantifies Tier-2 escalation lift on `edge_case` & look-alike pairs)
  4. `frontier_only` (Tests whether cascade achieves Pareto dominance at ~70% lower cost)
  5. `no_clarification_policy` (Quantifies impact on `clarify` slice & hallucinated assumptions)
  6. `no_guardrails` (Quantifies safety recall degradation vs. latency overhead)
- **Statistical Decision Standard**: Report 95% Wilson CIs per slice, paired McNemar's p-values with **Holm-Bonferroni** family-wise correction, paired bootstrap 95% CIs on accuracy delta, and paired statistical power analysis.
- **6-Gate Production Release Policy**: `SHIP` only if ALL blocking gates pass (Accuracy Regression, Critical Slice Floors, Safety Recall/FPR, Cost/1k Cap, Latency p95 SLA, Judge Calibration).
"""

    return BusinessProblemBlueprint(
        problem_statement=problem_statement,
        domain_profile=domain_profile,
        markdown=markdown,
    )
