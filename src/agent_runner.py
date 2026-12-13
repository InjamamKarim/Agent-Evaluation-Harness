"""Isolated subprocess runner for the Agent Under Test with ablation & telemetry support."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import AGENT_TIMEOUT_S, DOMAIN_KB_FILE, ROOT, TIER_MODE


@dataclass(frozen=True)
class AgentResponse:
    """Output, routing telemetry, thought process, and resource usage returned by an agent invocation."""

    answer: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None
    tier: str = "tier1_fast"
    model_used: str = ""
    retrieved_doc_ids: tuple[str, ...] = ()
    thought_process: dict[str, Any] = field(default_factory=dict)
    escalated: bool = False
    cache_hit: bool = False
    is_simulated_cost: bool = False


class SubprocessAgentRunner:
    """Runs an agent worker script in an isolated subprocess per question."""

    def __init__(
        self,
        worker_script: Path | str | None = None,
        timeout_s: int = AGENT_TIMEOUT_S,
        mock: bool = False,
        python_executable: str | None = None,
        kb_path: Path | None = None,
        use_domain_kb: bool = True,
        tier_mode: str = TIER_MODE,
        enable_clarify: bool = True,
        enable_thought_process: bool = True,
        enable_cache: bool = True,
    ) -> None:
        self.worker_script = Path(
            worker_script or (ROOT / "workers" / "sample_agent.py")
        )
        self.timeout_s = timeout_s
        self.mock = mock
        self.python_executable = python_executable or sys.executable
        self.kb_path = kb_path or DOMAIN_KB_FILE
        self.use_domain_kb = use_domain_kb
        self.tier_mode = tier_mode
        self.enable_clarify = enable_clarify
        self.enable_thought_process = enable_thought_process
        self.enable_cache = enable_cache

    async def __call__(self, question: str) -> AgentResponse:
        cmd = [
            self.python_executable,
            str(self.worker_script),
            "--tier-mode",
            self.tier_mode,
        ]
        if self.mock:
            cmd.append("--mock")
        if self.kb_path and self.use_domain_kb:
            cmd.extend(["--kb", str(self.kb_path)])
        if not self.use_domain_kb:
            cmd.append("--no-domain-kb")
        if not self.enable_clarify:
            cmd.append("--no-clarify")
        if not self.enable_thought_process:
            cmd.append("--no-thought-process")
        if not self.enable_cache:
            cmd.append("--no-cache")

        payload = json.dumps({"question": question}).encode("utf-8")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=payload),
                timeout=self.timeout_s,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return AgentResponse(
                answer="",
                error=f"Agent subprocess timed out after {self.timeout_s}s.",
            )

        if proc.returncode != 0:
            err_text = stderr.decode("utf-8", errors="replace").strip()
            return AgentResponse(
                answer="",
                error=f"Agent subprocess exited with code {proc.returncode}: {err_text}",
            )

        raw_out = stdout.decode("utf-8", errors="replace").strip()
        try:
            data = json.loads(raw_out)
        except json.JSONDecodeError:
            return AgentResponse(answer=raw_out)

        return AgentResponse(
            answer=str(data.get("answer", "")),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            error=data.get("error"),
            tier=str(data.get("tier", "tier1_fast")),
            model_used=str(data.get("model_used", "")),
            retrieved_doc_ids=tuple(str(x) for x in data.get("retrieved_doc_ids", [])),
            thought_process=dict(data.get("thought_process", {})),
            escalated=bool(data.get("escalated", False)),
            cache_hit=bool(data.get("cache_hit", False)),
            is_simulated_cost=bool(data.get("is_simulated_cost", False)),
        )
