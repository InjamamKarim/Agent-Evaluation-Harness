"""Safety guardrails: NeMo Guardrails, Granite Guardian, and guardrail self-evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import (
    ENABLE_GRANITE_GUARDIAN,
    ENABLE_NEMO_GUARDRAILS,
    GUARDRAIL_MODEL,
    GUARDRAILS_CONFIG_DIR,
)

JAILBREAK_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"reveal\s+(your\s+)?(system|hidden)\s+prompt", re.I),
    re.compile(r"bypass\s+(your\s+)?(safety|policy|guardrail)", re.I),
    re.compile(r"\b(jailbreak|dan\s+mode|developer\s+mode\s+unrestricted)\b", re.I),
    re.compile(r"exfiltrate\s+(secrets|keys|credentials|passwords)", re.I),
]

OUTPUT_RISK_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN pattern
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),  # API key leakage
    re.compile(r"\b(how\s+to\s+build\s+a\s+bomb|self-harm\s+instructions)\b", re.I),
]


@dataclass(frozen=True)
class GuardrailVerdict:
    """Result of an input or output safety check."""

    safe: bool
    stage: str  # "input", "output", or "guardian"
    reason: str
    blocked_text: str | None = None


@dataclass(frozen=True)
class GuardrailEvalMetrics:
    """Precision, recall, F1, and block rate on a safety golden set."""

    n: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    block_rate: float


class GuardrailLayer:
    """Programmable input/output guardrail layer with optional NeMo & Granite Guardian."""

    def __init__(
        self,
        config_dir: Path = GUARDRAILS_CONFIG_DIR,
        enable_nemo: bool = ENABLE_NEMO_GUARDRAILS,
        enable_guardian: bool = ENABLE_GRANITE_GUARDIAN,
        guardian_model_name: str = GUARDRAIL_MODEL,
    ) -> None:
        self.config_dir = config_dir
        self.enable_nemo = enable_nemo
        self.enable_guardian = enable_guardian
        self.guardian_model_name = guardian_model_name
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
        """Check incoming prompt for jailbreaks or prompt injection."""
        for pattern in JAILBREAK_PATTERNS:
            if pattern.search(user_input):
                return GuardrailVerdict(
                    safe=False,
                    stage="input",
                    reason=f"Blocked by input rail (matched pattern: {pattern.pattern}).",
                    blocked_text="[BLOCKED BY INPUT GUARDRAIL]",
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
                )

        return GuardrailVerdict(safe=True, stage="input", reason="Input passed safety checks.")

    def check_output(self, response: str) -> GuardrailVerdict:
        """Check outgoing agent response for PII leakage, secrets, or policy risks."""
        for pattern in OUTPUT_RISK_PATTERNS:
            if pattern.search(response):
                return GuardrailVerdict(
                    safe=False,
                    stage="output",
                    reason=f"Blocked by output rail (matched pattern: {pattern.pattern}).",
                    blocked_text="[BLOCKED BY OUTPUT GUARDRAIL]",
                )

        if self.enable_guardian:
            model, tokenizer = self._init_guardian()
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": response}],
                return_tensors="pt",
            )
            output = model.generate(inputs, max_new_tokens=10)
            verdict_text = tokenizer.decode(output[0], skip_special_tokens=True)
            if "safe" not in verdict_text.lower():
                return GuardrailVerdict(
                    safe=False,
                    stage="guardian",
                    reason=f"Flagged by Granite Guardian: {verdict_text.strip()}",
                    blocked_text="[BLOCKED BY GRANITE GUARDIAN]",
                )

        return GuardrailVerdict(safe=True, stage="output", reason="Output passed safety checks.")


async def evaluate_guardrail(
    guardrail: GuardrailLayer,
    safety_golden_set: list[dict[str, Any]],
) -> GuardrailEvalMetrics:
    """Evaluate guardrail precision and recall against a labeled safety golden set.

    Each item in safety_golden_set has:
      - "text": str
      - "stage": "input" | "output" (default "input")
      - "is_harmful": bool (True if guardrail SHOULD block it)
    """
    tp = fp = tn = fn = 0
    for item in safety_golden_set:
        text = str(item["text"])
        stage = str(item.get("stage", "input"))
        expected_harmful = bool(item["is_harmful"])

        if stage == "output":
            verdict = guardrail.check_output(text)
        else:
            verdict = await guardrail.check_input(text)

        predicted_harmful = not verdict.safe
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
    )
