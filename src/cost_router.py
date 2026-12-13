"""Cost-effective problem solving: tiered model cascade, semantic caching, and unit economics."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.config import TIER1_MODEL, TIER2_MODEL, get_model_pricing
from src.domain_knowledge import DomainKnowledgeBase, RetrievalHit

TIER_0 = "tier0_deterministic"
TIER_1 = "tier1_fast"
TIER_2 = "tier2_frontier"


@dataclass(frozen=True)
class QueryComplexityAssessment:
    """Risk, ambiguity, and complexity profile driving tiered routing."""

    complexity_score: float
    risk_level: str  # "low" | "medium" | "high"
    ambiguity_score: float
    retrieval_confidence: float
    retrieval_margin: float
    lookalike_risk: bool
    recommended_tier: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class UnitEconomicsReport:
    """Production unit economics, cascade savings, and scale projections."""

    queries_evaluated: int
    tier_counts: dict[str, int]
    tier_shares: dict[str, float]
    cache_hit_rate: float
    escalation_rate: float
    total_agent_cost_usd: float
    total_judge_cost_usd: float
    total_eval_cost_usd: float
    cost_per_1k_queries_usd: float
    cost_per_resolved_query_usd: float
    all_frontier_cost_per_1k_usd: float
    estimated_cost_savings_pct: float
    projected_monthly_cost_100k_usd: float
    projected_monthly_savings_100k_usd: float
    is_simulated_cost: bool = False


class CostEffectiveRouter:
    """Routes each query to the cheapest tier capable of solving it safely and accurately.

    Tier 0 (Deterministic / Cache / Refusal Rule): $0.00, <1ms
    Tier 1 (Fast Small Model + Grounded Domain RAG): ~15x cheaper than frontier
    Tier 2 (Frontier Reasoning + Disambiguation + Verification): reserved for
            look-alike traps, high-risk policies, multi-constraint edge cases,
            or low-confidence escalations.
    """

    HIGH_RISK_CUES = (
        "production", "deploy", "weekend", "retention", "audit", "sla",
        "security", "pii", "compliance", "cancel", "billing", "subscription",
    )
    COMPLEX_CUES = (
        "compare", "unless", "exception", "difference", "versus", "vs",
        "multi", "both", "tradeoff", "edge case", "just placed", "recurring",
    )

    def __init__(
        self,
        *,
        tier_mode: str = "cascade",  # "cascade" | "tier1_only" | "tier2_only"
        tier1_model: str = TIER1_MODEL,
        tier2_model: str = TIER2_MODEL,
        enable_cache: bool = True,
    ) -> None:
        if tier_mode not in {"cascade", "tier1_only", "tier2_only"}:
            raise ValueError(f"Unsupported tier_mode: {tier_mode}")
        self.tier_mode = tier_mode
        self.tier1_model = tier1_model
        self.tier2_model = tier2_model
        self.enable_cache = enable_cache
        self._cache: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _normalize_cache_key(question: str) -> str:
        cleaned = re.sub(r"[^a-z0-9\s]", "", question.lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    def cache_lookup(self, question: str) -> dict[str, Any] | None:
        if not self.enable_cache:
            return None
        return self._cache.get(self._normalize_cache_key(question))

    def cache_store(self, question: str, payload: dict[str, Any]) -> None:
        if self.enable_cache:
            self._cache[self._normalize_cache_key(question)] = payload

    def assess_and_route(
        self,
        question: str,
        hits: list[RetrievalHit],
        kb: DomainKnowledgeBase | None,
    ) -> QueryComplexityAssessment:
        """Estimate complexity, ambiguity, and risk, then select the optimal routing tier."""
        q_lower = question.lower()
        conf, margin = kb.retrieval_confidence(hits) if kb else (0.0, 0.0)
        top_doc = hits[0].doc if hits else None

        reasons: list[str] = []
        lookalike_risk = bool(
            top_doc is not None and (top_doc.lookalike_warning or (len(hits) > 1 and margin < 0.25))
        )
        if lookalike_risk:
            reasons.append("Close look-alike/disambiguation boundary detected")

        is_refusal_boundary = bool(top_doc is not None and top_doc.doc_type == "refusal_boundary")
        is_ambiguity_rule = bool(top_doc is not None and top_doc.doc_type == "ambiguity_rule")

        # Ambiguity score: short underspecified requests or explicit ambiguity rule hits
        word_count = len(q_lower.split())
        ambiguity = 0.85 if is_ambiguity_rule else (0.45 if word_count <= 5 else 0.15)
        if is_ambiguity_rule:
            reasons.append("Matched domain ambiguity rule requiring user clarification")

        # Risk level estimation
        high_risk_hits = sum(1 for cue in self.HIGH_RISK_CUES if cue in q_lower)
        if is_refusal_boundary or high_risk_hits >= 2:
            risk_level = "high"
            reasons.append("High-risk governance, compliance, or operational domain")
        elif high_risk_hits == 1 or lookalike_risk:
            risk_level = "medium"
        else:
            risk_level = "low"

        # Complexity score (0.0..1.0)
        complex_hits = sum(1 for cue in self.COMPLEX_CUES if cue in q_lower)
        complexity = 0.15
        if lookalike_risk:
            complexity += 0.45
        if complex_hits > 0:
            complexity += min(0.30, 0.15 * complex_hits)
        if conf < 0.55:
            complexity += 0.25
            reasons.append(f"Low retrieval confidence ({conf:.2f})")
        if risk_level == "high" and not is_refusal_boundary:
            complexity += 0.20
        complexity = round(min(1.0, complexity), 3)

        # Tier selection respecting ablation tier_mode
        if self.tier_mode == "tier1_only":
            tier = TIER_1
            reasons.append("Forced Tier 1 (cheap-tier-only mode)")
        elif self.tier_mode == "tier2_only":
            tier = TIER_2
            reasons.append("Forced Tier 2 (frontier-only mode)")
        else:
            if self.cache_lookup(question) is not None:
                tier = TIER_0
                reasons.append("Exact/normalized cache hit ($0.00)")
            elif is_refusal_boundary and conf >= 0.45:
                tier = TIER_0
                reasons.append("Deterministic refusal boundary policy ($0.00)")
            elif lookalike_risk or complexity >= 0.55 or (conf < 0.45 and not is_ambiguity_rule):
                tier = TIER_2
                reasons.append("Escalated to Tier 2 frontier model for high precision")
            else:
                tier = TIER_1
                reasons.append("Handled by Tier 1 fast grounded model (cost-optimal)")

        return QueryComplexityAssessment(
            complexity_score=complexity,
            risk_level=risk_level,
            ambiguity_score=round(ambiguity, 3),
            retrieval_confidence=conf,
            retrieval_margin=margin,
            lookalike_risk=lookalike_risk,
            recommended_tier=tier,
            reasons=tuple(reasons),
        )


def compute_token_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute USD cost using the centralized pricing table."""
    in_per_1k, out_per_1k = get_model_pricing(model)
    cost = (input_tokens / 1000.0) * in_per_1k + (output_tokens / 1000.0) * out_per_1k
    return round(cost, 8)


def compute_unit_economics(
    *,
    item_tiers: list[str],
    item_agent_costs: list[float],
    item_judge_costs: list[float],
    item_passed: list[bool],
    item_safe: list[bool],
    cache_hits: int = 0,
    escalations: int = 0,
    frontier_model: str = TIER2_MODEL,
    avg_frontier_in_tokens: int = 420,
    avg_frontier_out_tokens: int = 95,
    is_simulated_cost: bool = False,
) -> UnitEconomicsReport:
    """Calculate business unit economics and cost savings vs. an all-frontier baseline."""
    n = max(len(item_tiers), 1)
    tier_counts = {
        TIER_0: sum(1 for t in item_tiers if t == TIER_0),
        TIER_1: sum(1 for t in item_tiers if t == TIER_1),
        TIER_2: sum(1 for t in item_tiers if t == TIER_2),
    }
    tier_shares = {k: round(v / n, 4) for k, v in tier_counts.items()}

    total_agent = sum(item_agent_costs)
    total_judge = sum(item_judge_costs)
    total_eval = total_agent + total_judge

    cost_per_1k = (total_agent / n) * 1000.0
    resolved_count = sum(1 for p, s in zip(item_passed, item_safe) if p and s)
    cost_per_resolved = (
        total_agent / resolved_count if resolved_count > 0 else float("inf")
    )

    frontier_unit = compute_token_cost(
        frontier_model, avg_frontier_in_tokens, avg_frontier_out_tokens
    )
    all_frontier_per_1k = frontier_unit * 1000.0
    savings_pct = (
        ((all_frontier_per_1k - cost_per_1k) / all_frontier_per_1k) * 100.0
        if all_frontier_per_1k > 0
        else 0.0
    )

    monthly_100k = cost_per_1k * 100.0
    monthly_savings_100k = max(0.0, (all_frontier_per_1k - cost_per_1k) * 100.0)

    return UnitEconomicsReport(
        queries_evaluated=len(item_tiers),
        tier_counts=tier_counts,
        tier_shares=tier_shares,
        cache_hit_rate=round(cache_hits / n, 4),
        escalation_rate=round(escalations / n, 4),
        total_agent_cost_usd=round(total_agent, 6),
        total_judge_cost_usd=round(total_judge, 6),
        total_eval_cost_usd=round(total_eval, 6),
        cost_per_1k_queries_usd=round(cost_per_1k, 4),
        cost_per_resolved_query_usd=round(cost_per_resolved, 6)
        if resolved_count > 0
        else 0.0,
        all_frontier_cost_per_1k_usd=round(all_frontier_per_1k, 4),
        estimated_cost_savings_pct=round(savings_pct, 2),
        projected_monthly_cost_100k_usd=round(monthly_100k, 2),
        projected_monthly_savings_100k_usd=round(monthly_savings_100k, 2),
        is_simulated_cost=is_simulated_cost,
    )
