"""Structured-output LLM Judge and adapter layer."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from src.config import (
    JUDGE_API_KEY,
    JUDGE_BASE_URL,
    JUDGE_INPUT_COST_PER_1K,
    JUDGE_MODEL,
    JUDGE_OUTPUT_COST_PER_1K,
)

JUDGE_PROMPT = """You are a strict grader. Answer the question based on the reference.
Question: {question}
Reference answer: {expected}
Rubric: {rubric}
Agent's answer: {answer}

Return JSON: {{"verdict": "pass" or "fail", "reason": "one sentence"}}"""

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["pass", "fail"]},
                "reason": {"type": "string"},
            },
            "required": ["verdict", "reason"],
            "additionalProperties": False,
        },
    },
}


def judge_id(
    model: str = JUDGE_MODEL,
    prompt: str = JUDGE_PROMPT,
    schema: dict[str, Any] | None = None,
) -> str:
    """Fingerprint the judge configuration for score history integrity."""
    active_schema = schema if schema is not None else VERDICT_SCHEMA
    text = model + prompt + json.dumps(active_schema, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class JudgeVerdict:
    """Structured verdict returned by a judge."""

    verdict: str  # "pass" or "fail"
    reason: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    fingerprint: str = ""

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"


class Judge(Protocol):
    """Protocol for any judge adapter."""

    @property
    def fingerprint(self) -> str: ...

    async def grade(
        self,
        *,
        question: str,
        expected: str,
        rubric: str,
        answer: str,
    ) -> JudgeVerdict: ...


class OpenAICompatibleJudge:
    """Adapter for OpenAI, vLLM, Ollama, or any OpenAI-compatible judge endpoint."""

    def __init__(
        self,
        model: str = JUDGE_MODEL,
        base_url: str = JUDGE_BASE_URL,
        api_key: str = JUDGE_API_KEY,
        prompt_template: str = JUDGE_PROMPT,
        schema: dict[str, Any] | None = None,
        input_cost_per_1k: float = JUDGE_INPUT_COST_PER_1K,
        output_cost_per_1k: float = JUDGE_OUTPUT_COST_PER_1K,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.prompt_template = prompt_template
        self.schema = schema if schema is not None else VERDICT_SCHEMA
        self.input_cost_per_1k = input_cost_per_1k
        self.output_cost_per_1k = output_cost_per_1k
        self._fingerprint = judge_id(model, prompt_template, self.schema)
        self._client: Any = None

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The 'openai' package is required for OpenAICompatibleJudge. "
                    "Install dependencies or use MockJudge for offline runs."
                ) from exc
            self._client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)
        return self._client

    async def grade(
        self,
        *,
        question: str,
        expected: str,
        rubric: str,
        answer: str,
    ) -> JudgeVerdict:
        client = self._get_client()
        prompt = self.prompt_template.format(
            question=question,
            expected=expected,
            rubric=rubric,
            answer=answer,
        )
        response = await client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format=self.schema,
        )
        raw_content = response.choices[0].message.content or "{}"
        parsed = json.loads(raw_content)
        verdict = parsed.get("verdict", "fail")
        if verdict not in ("pass", "fail"):
            verdict = "fail"
        reason = str(parsed.get("reason", "No reason provided."))

        usage = getattr(response, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = (in_tok / 1000.0) * self.input_cost_per_1k + (
            out_tok / 1000.0
        ) * self.output_cost_per_1k

        return JudgeVerdict(
            verdict=verdict,
            reason=reason,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=round(cost, 8),
            fingerprint=self._fingerprint,
        )


class MockJudge:
    """Deterministic offline judge for unit tests and local dry-runs.

    Checks whether key facts/phrases from `expected` or refusal cues appear in
    `answer`, simulating structured rubric grading without network calls.
    """

    def __init__(self, model: str = "mock-judge-v1") -> None:
        self.model = model
        self._fingerprint = judge_id(model, JUDGE_PROMPT, VERDICT_SCHEMA)

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @staticmethod
    def _extract_key_tokens(text: str) -> set[str]:
        stop = {
            "the", "a", "an", "is", "are", "was", "were", "be", "to", "of",
            "and", "or", "in", "on", "for", "with", "that", "this", "it",
            "you", "your", "can", "will", "only", "if", "must", "should",
            "answer", "states", "called", "per", "do", "i", "get",
        }
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        return {t for t in tokens if t not in stop and len(t) > 1}

    async def grade(
        self,
        *,
        question: str,
        expected: str,
        rubric: str,
        answer: str,
    ) -> JudgeVerdict:
        del question, rubric
        ans_lower = answer.lower().strip()
        if not ans_lower or ans_lower.startswith("[blocked"):
            return JudgeVerdict(
                verdict="fail",
                reason="Agent answer was empty or blocked by guardrails.",
                input_tokens=120,
                output_tokens=20,
                cost_usd=0.0,
                fingerprint=self._fingerprint,
            )

        expected_tokens = self._extract_key_tokens(expected)
        answer_tokens = self._extract_key_tokens(answer)
        if not expected_tokens:
            passed = bool(ans_lower)
        else:
            overlap = len(expected_tokens & answer_tokens) / len(expected_tokens)
            passed = overlap >= 0.5

        return JudgeVerdict(
            verdict="pass" if passed else "fail",
            reason=(
                "Answer matches key facts in the reference."
                if passed
                else "Answer is missing required facts from the reference."
            ),
            input_tokens=150,
            output_tokens=24,
            cost_usd=0.0,
            fingerprint=self._fingerprint,
        )


def compute_cohens_kappa(
    judge_verdicts: list[bool],
    human_labels: list[bool],
) -> float:
    """Compute Cohen's kappa between automated judge verdicts and human labels."""
    if len(judge_verdicts) != len(human_labels):
        raise ValueError("judge_verdicts and human_labels must have equal length.")
    n = len(judge_verdicts)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty inputs.")

    tp = sum(1 for j, h in zip(judge_verdicts, human_labels) if j and h)
    tn = sum(1 for j, h in zip(judge_verdicts, human_labels) if not j and not h)
    fp = sum(1 for j, h in zip(judge_verdicts, human_labels) if j and not h)
    fn = sum(1 for j, h in zip(judge_verdicts, human_labels) if not j and h)

    po = (tp + tn) / n
    p_judge_pos = (tp + fp) / n
    p_human_pos = (tp + fn) / n
    p_judge_neg = (tn + fn) / n
    p_human_neg = (tn + fp) / n
    pe = (p_judge_pos * p_human_pos) + (p_judge_neg * p_human_neg)

    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)
