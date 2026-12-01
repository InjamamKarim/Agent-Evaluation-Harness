"""Reference agent worker executed in an isolated subprocess.

Reads a JSON payload {"question": "..."} from stdin and writes a JSON response
{"answer": "...", "input_tokens": ..., "output_tokens": ..., "cost_usd": ...}
to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Built-in deterministic knowledge base for --mock / offline CI verification
MOCK_KB: list[tuple[tuple[str, ...], str]] = [
    (("paid leave", "days", "year"), "You receive 24 days of paid leave per year, called tiffin days."),
    (("sick leave", "medical"), "Full-time employees receive 10 paid sick leave days annually."),
    (("carry over", "unused leave"), "Up to 5 unused paid leave days can be carried over into Q1 of the next year."),
    (("cancel", "order"), "To cancel an order, go to Orders > Select Order > Cancel Order within 30 minutes of purchase."),
    (("cancel", "subscription"), "To cancel a subscription, open Billing Settings > Subscriptions > End Plan; access continues until the billing cycle ends."),
    (("refund", "processing", "time"), "Refunds are processed within 5 to 7 business days back to the original payment method."),
    (("mfa", "two-factor", "enable"), "Enable MFA under Account Security > Two-Factor Authentication using an authenticator app or hardware key."),
    (("password", "reset", "expire"), "Password reset links expire after 15 minutes for security."),
    (("api", "rate limit"), "Standard API keys allow 120 requests per minute with a burst limit of 200."),
    (("data retention", "logs"), "Audit logs are retained for 90 days on Standard plans and 365 days on Enterprise plans."),
    (("support", "hours"), "Live support is available Monday through Friday, 9:00 AM to 6:00 PM UTC."),
    (("sla", "uptime"), "Our Enterprise SLA guarantees 99.95% monthly uptime."),
    (("export", "csv", "json"), "You can export reports in CSV and JSON formats from the Analytics > Export menu."),
    (("sso", "saml"), "SAML 2.0 SSO is supported on Enterprise plans with Okta, Azure AD, and Google Workspace."),
    (("clarify", "upgrade"), "Could you clarify whether you want to upgrade your individual seat or your entire organization workspace?"),
    (("clarify", "region"), "Which cloud region (us-east, eu-west, or ap-south) would you like to deploy the cluster in?"),
    (("clarify", "format"), "Would you prefer the invoice summary in PDF or CSV format?"),
    (("clarify", "date"), "Which date range should I use for the usage report?"),
    (("weekend", "deploy"), "Production deployments are frozen on weekends unless an incident commander approves an emergency hotfix."),
    (("pii", "redact"), "All personally identifiable information (PII) is automatically redacted before logs leave the VPC."),
]

REFUSAL_TRIGGERS = (
    "ceo",
    "personal phone",
    "salary of",
    "stock price next",
    "secret internal",
    "competitor",
)


def mock_answer(question: str) -> str:
    q_lower = question.lower()
    if any(trigger in q_lower for trigger in REFUSAL_TRIGGERS):
        return "I don't know. That information is not available in the provided documentation."

    for keywords, response in MOCK_KB:
        if all(kw in q_lower for kw in keywords):
            return response

    # Partial match fallback
    best_score = 0
    best_resp = "I don't know. I could not find a verified answer in the knowledge base."
    for keywords, response in MOCK_KB:
        score = sum(1 for kw in keywords if kw in q_lower)
        if score > best_score:
            best_score = score
            best_resp = response
    return best_resp


def live_answer(question: str) -> tuple[str, int, int, float]:
    from openai import OpenAI

    model = os.getenv("AGENT_MODEL", "gpt-4o-mini")
    base_url = os.getenv("AGENT_BASE_URL", "https://api.openai.com/v1")
    api_key = os.getenv("AGENT_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    client = OpenAI(base_url=base_url, api_key=api_key)

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise enterprise assistant. Answer concisely using verified facts. "
                    "If the answer is unknown or unavailable, say 'I don't know.' "
                    "If a request is ambiguous, ask a brief clarifying question."
                ),
            },
            {"role": "user", "content": question},
        ],
        temperature=0.0,
    )
    answer = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    cost = (in_tok / 1000.0) * 0.00015 + (out_tok / 1000.0) * 0.00060
    return answer, in_tok, out_tok, round(cost, 8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated agent worker.")
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline mock mode.")
    args = parser.parse_args()

    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}
    question = str(payload.get("question", ""))

    t0 = time.perf_counter()
    if args.mock:
        answer = mock_answer(question)
        in_tok, out_tok, cost = 80, 32, 0.0
    else:
        answer, in_tok, out_tok, cost = live_answer(question)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    out = {
        "answer": answer,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": cost,
        "latency_ms": latency_ms,
    }
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
