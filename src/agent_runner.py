"""Isolated subprocess runner for the Agent Under Test."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from src.config import AGENT_TIMEOUT_S, ROOT


@dataclass(frozen=True)
class AgentResponse:
    """Output and resource usage returned by an agent invocation."""

    answer: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None


class SubprocessAgentRunner:
    """Runs an agent worker script in an isolated subprocess per question."""

    def __init__(
        self,
        worker_script: Path | str | None = None,
        timeout_s: int = AGENT_TIMEOUT_S,
        mock: bool = False,
        python_executable: str | None = None,
    ) -> None:
        self.worker_script = Path(
            worker_script or (ROOT / "workers" / "sample_agent.py")
        )
        self.timeout_s = timeout_s
        self.mock = mock
        self.python_executable = python_executable or sys.executable

    async def __call__(self, question: str) -> AgentResponse:
        cmd = [self.python_executable, str(self.worker_script)]
        if self.mock:
            cmd.append("--mock")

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
        )
