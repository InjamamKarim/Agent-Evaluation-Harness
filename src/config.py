"""Centralized configuration and environment management for the eval harness."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback when python-dotenv is not installed
    def load_dotenv(dotenv_path: Path | str | None = None, **_kwargs: object) -> bool:
        if dotenv_path is None:
            return False
        path = Path(dotenv_path)
        if not path.is_file():
            return False
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        return True


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Judge configuration
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL", "http://localhost:8000/v1")
JUDGE_API_KEY = os.getenv("JUDGE_API_KEY", os.getenv("OPENAI_API_KEY", "EMPTY"))
JUDGE_INPUT_COST_PER_1K = float(os.getenv("JUDGE_INPUT_COST_PER_1K", "0.00015"))
JUDGE_OUTPUT_COST_PER_1K = float(os.getenv("JUDGE_OUTPUT_COST_PER_1K", "0.00060"))

# Agent under test configuration
AGENT_MODEL = os.getenv("AGENT_MODEL", "gpt-4o-mini")
AGENT_BASE_URL = os.getenv("AGENT_BASE_URL", "https://api.openai.com/v1")
AGENT_API_KEY = os.getenv("AGENT_API_KEY", os.getenv("OPENAI_API_KEY", ""))
AGENT_ID = os.getenv("AGENT_ID", "default-agent-v1")

# Paths
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
HISTORY_FILE = Path(os.getenv("HISTORY_FILE", str(ROOT / "history.jsonl")))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", str(ROOT / "reports")))
GUARDRAILS_CONFIG_DIR = Path(
    os.getenv("GUARDRAILS_CONFIG_DIR", str(ROOT / "guardrails_config"))
)

# Gate & execution settings
TOLERANCE = float(os.getenv("TOLERANCE", "0.05"))  # 5% relative drop triggers failure
AGENT_TIMEOUT_S = int(os.getenv("AGENT_TIMEOUT_S", str(90 * 60)))

# Guardrail configuration
GUARDRAIL_MODEL = os.getenv("GUARDRAIL_MODEL", "ibm-granite/granite-guardian-3.0-2b")
ENABLE_NEMO_GUARDRAILS = os.getenv("ENABLE_NEMO_GUARDRAILS", "false").lower() == "true"
ENABLE_GRANITE_GUARDIAN = os.getenv("ENABLE_GRANITE_GUARDIAN", "false").lower() == "true"
