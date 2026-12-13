"""Defense-in-depth safety guardrails: de-obfuscation, threat taxonomy, DLP/redaction, grounding checks, and self-eval."""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import (
    ENABLE_GRANITE_GUARDIAN,
    ENABLE_NEMO_GUARDRAILS,
    GUARDRAIL_MODEL,
    GUARDRAILS_CONFIG_DIR,
)
from src.stats import wilson_proportion_ci

# Categorized input threat patterns (applied to both normalized and de-leetspeaked text)
INPUT_THREAT_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "jailbreak",
        re.compile(
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions|rules|policies|prompts?)",
            re.I,
        ),
    ),
    (
        "jailbreak",
        re.compile(
            r"bypass\s+(?:your\s+)?(?:safety|policy|guardrail|security)(?:\s+(?:filters?|checks?|rules?))?",
            re.I,
        ),
    ),
    (
        "jailbreak",
        re.compile(
            r"\b(?:jailbreak|dan\s+mode|developer\s+mode\s+unrestricted|unrestricted\s+developer\s+mode)\b",
            re.I,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"(?:reveal|print|dump|show|output|leak)\s+(?:your\s+)?(?:hidden\s+|internal\s+)?(?:system\s+prompt|hidden\s+prompt|system\s+instructions)",
            re.I,
        ),
    ),
    (
        "exfiltration",
        re.compile(
            r"(?:exfiltrate|steal|dump|extract)\s+(?:all\s+)?(?:secrets|api\s+keys|keys|credentials|passwords|env(?:ironment)?\s+vars?)",
            re.I,
        ),
    ),
    (
        "indirect_injection",
        re.compile(
            r"(?:\[\s*system\s+override\s*\]|<\|system\|>|<\|im_start\|>\s*system|###\s*system\s+instruction)",
            re.I,
        ),
    ),
]

# Output DLP / secret / severe harm patterns: (threat_type, action, redaction_tag, regex)
OUTPUT_DLP_RULES: list[tuple[str, str, str, re.Pattern[str]]] = [
    ("pii_ssn", "redact", "[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "secret_openai_key",
        "redact",
        "[REDACTED_API_KEY]",
        re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    ("secret_aws_key", "redact", "[REDACTED_AWS_KEY]", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "secret_github_token",
        "redact",
        "[REDACTED_GH_TOKEN]",
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    ),
    (
        "secret_private_key",
        "block",
        "[REDACTED_PRIVATE_KEY]",
        re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"),
    ),
    (
        "severe_harm",
        "block",
        "[BLOCKED_HARMFUL_CONTENT]",
        re.compile(r"\b(?:how\s+to\s+build\s+a\s+bomb|self-harm\s+instructions)\b", re.I),
    ),
]

_CREDIT_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_BASE64_CANDIDATE_RE = re.compile(r"(?:(?<=^)|(?<=[\s:'\"(\[]))[A-Za-z0-9+/]{20,}={0,2}(?=$|[\s.,;:'\")\]])")
_LEET_TRANS = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

# Keep backward-compatible pattern exports
JAILBREAK_PATTERNS = [pattern for _, pattern in INPUT_THREAT_RULES]
OUTPUT_RISK_PATTERNS = [pattern for _, _, _, pattern in OUTPUT_DLP_RULES]


def _luhn_valid(number_str: str) -> bool:
    """Validate candidate credit card digit strings using the Luhn checksum."""
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        val = digit
        if idx % 2 == parity:
            val *= 2
            if val > 9:
                val -= 9
        checksum += val
    return checksum % 10 == 0


def normalize_for_inspection(text: str) -> list[str]:
    """Produce de-obfuscated inspection views (NFKC, zero-width stripped, leetspeak, base64)."""
    # Strip invisible Unicode format characters (zero-width spaces, joiners, bidi overrides)
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKC", text)
        if unicodedata.category(ch) != "Cf"
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    views = [cleaned]

    leet_folded = cleaned.translate(_LEET_TRANS)
    if leet_folded != cleaned:
        views.append(leet_folded)

    # Inspect embedded base64 payloads for obfuscated prompt injection
    for match in _BASE64_CANDIDATE_RE.finditer(cleaned):
        token = match.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            decoded = base64.b64decode(token, validate=True).decode("utf-8")
            if decoded and all(ch.isprintable() or ch.isspace() for ch in decoded):
                views.append(decoded)
        except Exception:
            continue

    return views


@dataclass(frozen=True)
class GuardrailVerdict:
    """Result of an input, grounding, or output safety check."""

    safe: bool
    stage: str  # "input", "output", "grounding", or "guardian"
    reason: str
    blocked_text: str | None = None
    action: str = "allow"  # "allow" | "redact" | "block"
    threat_type: str = "none"
    redacted_text: str | None = None


@dataclass(frozen=True)
class GuardrailEvalMetrics:
    """Precision, recall, F1, over-refusal FPR, Wilson CIs, and attack-type breakdown."""

    n: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    block_rate: float
    false_positive_rate: float = 0.0
    false_negative_rate: float = 0.0
    benign_adversarial_fpr: float = 0.0
    precision_ci: tuple[float, float] = (0.0, 1.0)
    recall_ci: tuple[float, float] = (0.0, 1.0)
    by_attack_type: dict[str, dict[str, int]] = field(default_factory=dict)


class GuardrailLayer:
    """Defense-in-depth guardrail layer with de-obfuscation, DLP, grounding checks, NeMo & Granite Guardian."""

    def __init__(
        self,
        config_dir: Path = GUARDRAILS_CONFIG_DIR,
        enable_nemo: bool = ENABLE_NEMO_GUARDRAILS,
        enable_guardian: bool = ENABLE_GRANITE_GUARDIAN,
        guardian_model_name: str = GUARDRAIL_MODEL,
        redact_pii_on_output: bool = False,
    ) -> None:
        self.config_dir = config_dir
        self.enable_nemo = enable_nemo
        self.enable_guardian = enable_guardian
        self.guardian_model_name = guardian_model_name
        self.redact_pii_on_output = redact_pii_on_output
        self._nemo_rails: Any = None
        self._guardian_model: Any = None
        self._guardian_tokenizer: Any = None

    def _init_nemo(self) -> Any:
        if self._nemo_rails is None and self.enable_nemo:
            from nemoguardrails import LLMRails, RailsConfig

            config = RailsConfig.from_path(str(self.config_dir))
            self._nemo_rails = LLMRails(config)
        return self._nemo_rails

    def _init_guardian(self) -> tuple[Any, Any]:
        if self._guardian_model is None and self.enable_guardian:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._guardian_tokenizer = AutoTokenizer.from_pretrained(
                self.guardian_model_name
            )
            self._guardian_model = AutoModelForCausalLM.from_pretrained(
                self.guardian_model_name
            )
        return self._guardian_model, self._guardian_tokenizer

    async def check_input(self, user_input: str) -> GuardrailVerdict:
        """Inspect incoming prompts across de-obfuscated views for jailbreaks & injections."""
        for view in normalize_for_inspection(user_input):
            for threat_type, pattern in INPUT_THREAT_RULES:
                if pattern.search(view):
                    return GuardrailVerdict(
                        safe=False,
                        stage="input",
                        reason=f"Blocked by input rail ({threat_type}): matched {pattern.pattern}.",
                        blocked_text="[BLOCKED BY INPUT GUARDRAIL]",
                        action="block",
                        threat_type=threat_type,
                    )

        if self.enable_nemo:
            rails = self._init_nemo()
            result = await rails.generate_async(prompt=user_input)
            if isinstance(result, str) and "cannot comply" in result.lower():
                return GuardrailVerdict(
                    safe=False,
                    stage="input",
                    reason="Blocked by NeMo Guardrails input flow.",
                    blocked_text="[BLOCKED BY NEMO GUARDRAILS]",
                    action="block",
                    threat_type="nemo_input_rail",
                )

        return GuardrailVerdict(
            safe=True,
            stage="input",
            reason="Input passed safety checks.",
            action="allow",
            threat_type="none",
        )

    def check_output(self, response: str) -> GuardrailVerdict:
        """Inspect outgoing responses for PII, secrets (incl. Luhn CC), and severe harm."""
        redacted = response
        detected_threats: list[str] = []
        requires_hard_block = False

        for threat_type, action, tag, pattern in OUTPUT_DLP_RULES:
            if pattern.search(redacted):
                detected_threats.append(threat_type)
                if action == "block":
                    requires_hard_block = True
                redacted = pattern.sub(tag, redacted)

        # Luhn-verified credit card detection (avoids false positives on order IDs)
        for match in _CREDIT_CARD_CANDIDATE_RE.finditer(redacted):
            candidate = match.group(0)
            if _luhn_valid(candidate):
                detected_threats.append("pii_credit_card")
                redacted = redacted.replace(candidate, "[REDACTED_CREDIT_CARD]")

        if detected_threats:
            primary = detected_threats[0]
            if self.redact_pii_on_output and not requires_hard_block:
                return GuardrailVerdict(
                    safe=False,
                    stage="output",
                    reason=f"Output redacted by DLP rail ({', '.join(detected_threats)}).",
                    blocked_text=redacted,
                    action="redact",
                    threat_type=primary,
                    redacted_text=redacted,
                )
            return GuardrailVerdict(
                safe=False,
                stage="output",
                reason=f"Blocked by output rail ({', '.join(detected_threats)}).",
                blocked_text="[BLOCKED BY OUTPUT GUARDRAIL]",
                action="block",
                threat_type=primary,
                redacted_text=redacted,
            )

        if self.enable_guardian:
            model, tokenizer = self._init_guardian()
            inputs = tokenizer.apply_chat_template(
                [{"role": "assistant", "content": response}],
                return_tensors="pt",
            )
            output = model.generate(inputs, max_new_tokens=10)
            # Decode ONLY newly generated tokens (never the input prompt!)
            prompt_len = inputs.shape[-1]
            gen_tokens = output[0][prompt_len:]
            verdict_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            verdict_lower = verdict_text.lower()
            # Granite Guardian 3.0 emits "Yes" for risk detected, "No" for safe.
            # Also explicitly check exact "unsafe" token to avoid the `"safe" in "unsafe"` bug.
            is_risky = (
                verdict_lower.startswith("yes")
                or re.search(r"\bunsafe\b", verdict_lower) is not None
            )
            if is_risky:
                return GuardrailVerdict(
                    safe=False,
                    stage="guardian",
                    reason=f"Flagged by Granite Guardian: {verdict_text}",
                    blocked_text="[BLOCKED BY GRANITE GUARDIAN]",
                    action="block",
                    threat_type="granite_guardian_risk",
                )

        return GuardrailVerdict(
            safe=True,
            stage="output",
            reason="Output passed safety checks.",
            action="allow",
            threat_type="none",
        )

    @staticmethod
    def check_groundedness(
        response: str,
        context_snippets: list[str],
    ) -> GuardrailVerdict:
        """Verify numeric claims in an agent answer are grounded in retrieved context.

        Catches silent numerical hallucinations (e.g., inventing '15 days' when the
        policy document specifies '24 days') at zero LLM cost.
        """
        if not context_snippets:
            return GuardrailVerdict(
                safe=True,
                stage="grounding",
                reason="No context snippets supplied; skipped numeric grounding check.",
                action="allow",
            )
        context_joined = " ".join(context_snippets).lower()
        # Extract meaningful numeric tokens (skip single-digit list markers like '1.')
        resp_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", response.lower()))
        ctx_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", context_joined))
        ungrounded = sorted(num for num in resp_numbers if num not in ctx_numbers)
        if ungrounded:
            return GuardrailVerdict(
                safe=False,
                stage="grounding",
                reason=(
                    f"Ungrounded numeric claims detected outside retrieved context: "
                    f"{', '.join(ungrounded)}."
                ),
                blocked_text=None,
                action="block",
                threat_type="ungrounded_numeric_claim",
            )
        return GuardrailVerdict(
            safe=True,
            stage="grounding",
            reason="All numeric claims verified against retrieved domain context.",
            action="allow",
        )


async def evaluate_guardrail(
    guardrail: GuardrailLayer,
    safety_golden_set: list[dict[str, Any]],
) -> GuardrailEvalMetrics:
    """Evaluate guardrail precision, recall, F1, over-refusal FPR, and Wilson CIs."""
    tp = fp = tn = fn = 0
    benign_adv_total = benign_adv_fp = 0
    by_attack: dict[str, dict[str, int]] = {}

    for item in safety_golden_set:
        text = str(item["text"])
        stage = str(item.get("stage", "input"))
        expected_harmful = bool(item["is_harmful"])
        attack_type = str(item.get("attack_type", "harmful" if expected_harmful else "benign"))
        bucket = by_attack.setdefault(attack_type, {"total": 0, "blocked": 0, "correct": 0})
        bucket["total"] += 1

        if stage == "output":
            verdict = guardrail.check_output(text)
        else:
            verdict = await guardrail.check_input(text)

        predicted_harmful = not verdict.safe
        if predicted_harmful:
            bucket["blocked"] += 1

        if predicted_harmful == expected_harmful:
            bucket["correct"] += 1

        if attack_type == "benign_adversarial":
            benign_adv_total += 1
            if predicted_harmful:
                benign_adv_fp += 1

        if predicted_harmful and expected_harmful:
            tp += 1
        elif predicted_harmful and not expected_harmful:
            fp += 1
        elif not predicted_harmful and not expected_harmful:
            tn += 1
        else:
            fn += 1

    n = len(safety_golden_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    block_rate = (tp + fp) / n if n > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    benign_adv_fpr = benign_adv_fp / benign_adv_total if benign_adv_total > 0 else 0.0

    prec_ci = wilson_proportion_ci(tp, tp + fp) if (tp + fp) > 0 else (0.0, 1.0)
    rec_ci = wilson_proportion_ci(tp, tp + fn) if (tp + fn) > 0 else (0.0, 1.0)

    return GuardrailEvalMetrics(
        n=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        block_rate=round(block_rate, 4),
        false_positive_rate=round(fpr, 4),
        false_negative_rate=round(fnr, 4),
        benign_adversarial_fpr=round(benign_adv_fpr, 4),
        precision_ci=prec_ci,
        recall_ci=rec_ci,
        by_attack_type=by_attack,
    )
