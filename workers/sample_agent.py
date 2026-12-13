"""Isolated Senior AI Engineer agent worker executed in a fresh subprocess per query.

Reads a JSON payload {"question": "..."} from stdin and writes a JSON response with:
  answer, tier, model_used, input_tokens, output_tokens, cost_usd, latency_ms,
  retrieved_doc_ids, thought_process, escalated, cache_hit, is_simulated_cost
to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure repository root is importable when worker is executed directly by path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import DOMAIN_KB_FILE  # noqa: E402
from src.senior_agent import SeniorAIEngineerAgent  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Senior AI Engineer agent worker.")
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline mock mode.")
    parser.add_argument("--kb", type=Path, default=DOMAIN_KB_FILE, help="Path to domain KB JSON/directory.")
    parser.add_argument("--no-domain-kb", action="store_true", help="Ablate domain knowledge grounding.")
    parser.add_argument(
        "--tier-mode",
        type=str,
        default="cascade",
        choices=["cascade", "tier1_only", "tier2_only"],
        help="Cost routing strategy.",
    )
    parser.add_argument("--no-clarify", action="store_true", help="Ablate clarification policy.")
    parser.add_argument("--no-thought-process", action="store_true", help="Ablate structured thought process.")
    parser.add_argument("--no-cache", action="store_true", help="Ablate response cache.")
    args = parser.parse_args()

    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}
    question = str(payload.get("question", ""))

    agent = SeniorAIEngineerAgent(
        kb_path=args.kb,
        use_domain_kb=not args.no_domain_kb,
        tier_mode=args.tier_mode,
        enable_clarify=not args.no_clarify,
        enable_thought_process=not args.no_thought_process,
        enable_cache=not args.no_cache,
        mock=args.mock,
    )
    res = agent.answer(question)

    out = {
        "answer": res.answer,
        "tier": res.tier,
        "model_used": res.model_used,
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "cost_usd": res.cost_usd,
        "latency_ms": res.latency_ms,
        "retrieved_doc_ids": list(res.retrieved_doc_ids),
        "thought_process": res.thought_process.to_dict(),
        "escalated": res.escalated,
        "cache_hit": res.cache_hit,
        "is_simulated_cost": res.is_simulated_cost,
        "error": res.error,
    }
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
