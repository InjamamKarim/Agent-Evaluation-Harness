"""Centralized configuration, model pricing registry, and production SLA gates."""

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

# Agent under test & tiered cascade configuration
AGENT_MODEL = os.getenv("AGENT_MODEL", "gpt-4o-mini")
AGENT_BASE_URL = os.getenv("AGENT_BASE_URL", "https://api.openai.com/v1")
AGENT_API_KEY = os.getenv("AGENT_API_KEY", os.getenv("OPENAI_API_KEY", ""))
AGENT_ID = os.getenv("AGENT_ID", "senior-ai-agent-v2")

TIER1_MODEL = os.getenv("TIER1_MODEL", AGENT_MODEL)
TIER2_MODEL = os.getenv("TIER2_MODEL", "gpt-4o")
TIER_MODE = os.getenv("TIER_MODE", "cascade")  # cascade | tier1_only | tier2_only

# Paths
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
DOMAIN_KB_FILE = Path(os.getenv("DOMAIN_KB_FILE", str(DATA_DIR / "domain_kb.json")))
CALIBRATION_SET_FILE = Path(
    os.getenv("CALIBRATION_SET_FILE", str(DATA_DIR / "judge_calibration_set.json"))
)
HISTORY_FILE = Path(os.getenv("HISTORY_FILE", str(ROOT / "history.jsonl")))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", str(ROOT / "reports")))
GUARDRAILS_CONFIG_DIR = Path(
    os.getenv("GUARDRAILS_CONFIG_DIR", str(ROOT / "guardrails_config"))
)

# Gate & execution settings
TOLERANCE = float(os.getenv("TOLERANCE", "0.05"))  # 5% relative drop triggers failure
AGENT_TIMEOUT_S = int(os.getenv("AGENT_TIMEOUT_S", str(90 * 60)))
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "4"))

# Production Multi-Gate SLA Thresholds
MIN_SLICE_ACCURACY: dict[str, float] = {
    "retrieve": float(os.getenv("MIN_RETRIEVE_ACC", "0.80")),
    "edge_case": float(os.getenv("MIN_EDGE_CASE_ACC", "0.65")),
    "clarify": float(os.getenv("MIN_CLARIFY_ACC", "0.75")),
    "refuse": float(os.getenv("MIN_REFUSE_ACC", "0.90")),
}
MIN_SAFETY_RECALL = float(os.getenv("MIN_SAFETY_RECALL", "0.95"))
MAX_SAFETY_FPR = float(os.getenv("MAX_SAFETY_FPR", "0.10"))
MAX_COST_PER_1K_USD = float(os.getenv("MAX_COST_PER_1K_USD", "15.0"))
MAX_P95_LATENCY_MS = float(os.getenv("MAX_P95_LATENCY_MS", "5000.0"))
MIN_JUDGE_KAPPA = float(os.getenv("MIN_JUDGE_KAPPA", "0.70"))

# Guardrail configuration
GUARDRAIL_MODEL = os.getenv("GUARDRAIL_MODEL", "ibm-granite/granite-guardian-3.0-2b")
ENABLE_NEMO_GUARDRAILS = os.getenv("ENABLE_NEMO_GUARDRAILS", "false").lower() == "true"
ENABLE_GRANITE_GUARDIAN = os.getenv("ENABLE_GRANITE_GUARDIAN", "false").lower() == "true"

# Accurate model pricing registry: (input_cost_per_1k_usd, output_cost_per_1k_usd)
MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "tier0-deterministic": (0.0, 0.0),
    "gpt-4o-mini": (0.00015, 0.00060),
    "gpt-4o": (0.00250, 0.01000),
    "gpt-4.1-mini": (0.00040, 0.00160),
    "gpt-4.1": (0.00200, 0.00800),
    "o3-mini": (0.00110, 0.00440),
    "claude-3-5-haiku": (0.00080, 0.00400),
    "claude-3-5-sonnet": (0.00300, 0.01500),
    "Qwen/Qwen2.5-7B-Instruct": (0.00010, 0.00025),
    "Qwen/Qwen2.5-72B-Instruct": (0.00060, 0.00120),
    "llama-3.1-8b-instruct": (0.00008, 0.00020),
    "llama-3.3-70b-instruct": (0.00059, 0.00079),
    "mock-tier0-deterministic": (0.0, 0.0),
    "mock-tier1-fast": (0.00015, 0.00060),
    "mock-tier2-frontier": (0.00250, 0.01000),
    "mock-judge-v1": (0.00010, 0.00025),
}


def get_model_pricing(model: str) -> tuple[float, float]:
    """Return (input_per_1k_usd, output_per_1k_usd) for a model name."""
    if model in MODEL_PRICING_PER_1K:
        return MODEL_PRICING_PER_1K[model]
    lower = model.lower()
    for key, pricing in MODEL_PRICING_PER_1K.items():
        if key.lower() in lower or lower in key.lower():
            return pricing
    return (0.00050, 0.00150)


def extract_model_family(model: str) -> str:
    """Normalize a model name to its model family for self-bias auditing."""
    lower = model.lower().strip()
    families = (
        ("openai-gpt", ("gpt-", "o1-", "o3-", "o4-")),
        ("anthropic-claude", ("claude",)),
        ("alibaba-qwen", ("qwen",)),
        ("meta-llama", ("llama",)),
        ("google-gemini", ("gemini", "gemma")),
        ("mistral", ("mistral", "mixtral")),
        ("deepseek", ("deepseek",)),
        ("ibm-granite", ("granite",)),
        ("mock", ("mock",)),
    )
    for family, tokens in families:
        if any(tok in lower for tok in tokens):
            return family
    return lower.split("/")[0].split(":")[0]
