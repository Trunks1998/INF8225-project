import os
from typing import Dict


def load_env_manually() -> None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(current_dir, ".env")

    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip()


load_env_manually()


# ---------------------------------------------------------
# OFFICIAL TOKEN PRICING (USD / 1M TOKENS)
# ---------------------------------------------------------
PRICING = {
    "anthropic": {
        "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
        "claude-opus-4-7": {"input": 15.00, "output": 75.00},
    },
    "openai": {
        "gpt-4.1": {"input": 2.00, "output": 8.00},
        "gpt-5.4": {"input": 2.50, "output": 15.00},
    },
}


def _normalize_provider(provider: str, model: str) -> str:
    if provider:
        return provider.lower()

    model = model.lower()

    if model.startswith("gpt"):
        return "openai"

    if model.startswith("claude"):
        return "anthropic"

    return "unknown"


def _get_price(provider: str, model: str) -> Dict[str, float]:
    provider = provider.lower()

    prices = PRICING.get(provider, {})

    for key in prices:
        if model.lower().startswith(key.lower()):
            return prices[key]

    # fallback
    if provider == "anthropic":
        return {"input": 3.00, "output": 15.00}

    return {"input": 2.00, "output": 8.00}


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    provider: str,
    model: str
) -> float:

    price = _get_price(provider, model)

    return (
        (input_tokens / 1_000_000) * price["input"]
        + (output_tokens / 1_000_000) * price["output"]
    )


# ---------------------------------------------------------
# COST TRACKER PRO
# ---------------------------------------------------------
class CostTracker:
    def __init__(self) -> None:
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.by_provider = {}

    def _record(self, input_tokens, output_tokens, provider, model):
        input_tokens = int(input_tokens)
        output_tokens = int(output_tokens)

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        cost = estimate_cost(
            input_tokens,
            output_tokens,
            provider,
            model
        )

        self.total_cost += cost

        bucket = self.by_provider.setdefault(provider, {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_cost": 0.0,
            "models": {}
        })

        bucket["input_tokens"] += input_tokens
        bucket["output_tokens"] += output_tokens
        bucket["total_cost"] += cost
        bucket["models"][model] = bucket["models"].get(model, 0) + 1

        return cost

    def add_usage(self, response, provider="anthropic", model="claude-sonnet-4-6"):

        provider = _normalize_provider(provider, model)

        usage = getattr(response, "usage", None)

        if usage is None:
            return 0.0

        # Anthropic
        input_tokens = (
            getattr(usage, "input_tokens", None)
            or 0
        )

        output_tokens = (
            getattr(usage, "output_tokens", None)
            or 0
        )

        # OpenAI Chat Completions fallback
        if input_tokens == 0:
            input_tokens = getattr(usage, "prompt_tokens", 0)

        if output_tokens == 0:
            output_tokens = getattr(usage, "completion_tokens", 0)

        # dict fallback
        if isinstance(usage, dict):
            input_tokens = (
                usage.get("input_tokens")
                or usage.get("prompt_tokens")
                or input_tokens
            )

            output_tokens = (
                usage.get("output_tokens")
                or usage.get("completion_tokens")
                or output_tokens
            )

        return self._record(
            input_tokens,
            output_tokens,
            provider,
            model
        )

    def add_openai_usage(self, model, usage):
        class Dummy:
            pass

        dummy = Dummy()
        dummy.usage = usage
        return self.add_usage(dummy, provider="openai", model=model)

    def add_usage_dict(self, input_tokens, output_tokens, provider, model):
        return self._record(
            input_tokens,
            output_tokens,
            provider,
            model
        )

    def get_summary(self):
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost": round(self.total_cost, 6),
            "by_provider": self.by_provider,
        }