import os
import time
import re
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

try:
    import anthropic
except Exception:
    anthropic = None

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

from utils import CostTracker

load_dotenv()

DEFAULT_ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")
DEFAULT_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
OPENAI_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "medium").strip().lower()

SAFE_SLEEP_SECONDS = float(os.getenv("LLM_REQUEST_DELAY_SECONDS", "1.5"))
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))


def get_default_provider() -> str:
    provider = DEFAULT_PROVIDER
    return provider if provider in {"anthropic", "openai"} else "anthropic"


def get_benchmark_providers() -> List[str]:
    raw = os.getenv("BENCHMARK_PROVIDERS", get_default_provider())
    providers = [p.strip().lower() for p in raw.split(",") if p.strip()]
    valid = [p for p in providers if p in {"anthropic", "openai"}]
    return valid or [get_default_provider()]


def get_provider_model(provider: str, agent_mode: str) -> str:
    provider = provider.lower()
    agent_mode = agent_mode.lower()
    if provider == "anthropic":
        specific = os.getenv(f"ANTHROPIC_MODEL_{agent_mode.upper()}")
        return specific or DEFAULT_ANTHROPIC_MODEL
    specific = os.getenv(f"OPENAI_MODEL_{agent_mode.upper()}")
    return specific or DEFAULT_OPENAI_MODEL


def get_benchmark_models(provider: str) -> List[str]:
    provider = provider.lower()
    if provider == "anthropic":
        raw = os.getenv("ANTHROPIC_BENCHMARK_MODELS", DEFAULT_ANTHROPIC_MODEL)
    else:
        raw = os.getenv("OPENAI_BENCHMARK_MODELS", DEFAULT_OPENAI_MODEL)
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or [get_provider_model(provider, "react")]


def get_anthropic_client():
    if anthropic is None:
        raise RuntimeError("Le package anthropic n'est pas installé.")
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY est manquante dans .env")
    return anthropic.Anthropic(api_key=api_key)


def get_openai_client():
    if OpenAI is None:
        raise RuntimeError("Le package openai n'est pas installé.")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY est manquante dans .env")
    return OpenAI(api_key=api_key)


def parse_retry_wait_seconds(error: Exception, default_wait: float = 12.0) -> float:
    text = str(error)
    patterns = [
        r"try again in\s+([0-9]+(?:\.[0-9]+)?)s",
        r"Please try again in\s+([0-9]+(?:\.[0-9]+)?)s",
        r"after\s+([0-9]+(?:\.[0-9]+)?)s",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1)) + 1.0
    return default_wait


def is_retryable_error(error: Exception) -> bool:
    text = str(error).lower()
    retry_terms = [
        "rate limit",
        "rate_limit",
        "429",
        "overloaded",
        "temporarily unavailable",
        "timeout",
        "timed out",
        "connection reset",
        "api_connection",
        "internal server error",
        "503",
        "529",
    ]
    return any(term in text for term in retry_terms)


def tracked_sleep(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def update_tracker_from_anthropic(response: Any, tracker: Optional[CostTracker], model: str) -> None:
    if tracker is not None:
        tracker.add_usage(response, provider="anthropic", model=model)


def update_tracker_from_openai(response: Any, tracker: Optional[CostTracker], model: str) -> None:
    if tracker is None:
        return
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    tracker.add_usage_dict(input_tokens, output_tokens, provider="openai", model=model)


def openai_supports_reasoning(model: str) -> bool:
    return model.startswith("gpt-5") or model.startswith("o")


def openai_extra_kwargs(model: str) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    if openai_supports_reasoning(model):
        kwargs["reasoning_effort"] = OPENAI_REASONING_EFFORT
    return kwargs
