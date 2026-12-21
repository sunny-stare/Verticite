"""Centralized LLM pricing table with conservative fallback for unknown hosted models."""

from __future__ import annotations

import json
from urllib.parse import urlparse

from groundrag.errors import ConfigError
from groundrag.logging import get_logger

_log = get_logger(__name__)
_TOKENS_PER_MILLION = 1_000_000.0
_PRICE_PAIR_LEN = 2

# Prices in USD per 1M tokens: (input_usd, output_usd).
MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-haiku-4-5": (1.00, 5.00),
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    # Groq (OpenAI-compat, free tier available)
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    # Google Gemini (OpenAI-compat, free tier available)
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
}

# Conservative fallback rate for unknown non-local models so budget caps never silently fail.
DEFAULT_UNKNOWN_MODEL_COST_USD_PER_M: tuple[float, float] = (5.00, 20.00)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "ollama", "host.docker.internal"})


def is_local_free_endpoint(base_url: str) -> bool:
    """Return True when `base_url` clearly points to a local self-hosted model server."""
    if not base_url.strip():
        return False
    host = (urlparse(base_url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def parse_pricing_overrides(raw_json: str) -> dict[str, tuple[float, float]]:
    """Parse `MODEL_PRICING_JSON` mapping model -> [input_per_m, output_per_m]."""
    text = raw_json.strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"MODEL_PRICING_JSON is invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("MODEL_PRICING_JSON must be a JSON object.")
    parsed: dict[str, tuple[float, float]] = {}
    for model, rates in data.items():
        if (
            not isinstance(model, str)
            or not isinstance(rates, list)
            or len(rates) != _PRICE_PAIR_LEN
            or not all(isinstance(v, int | float) and v >= 0 for v in rates)
        ):
            raise ConfigError(
                f"Invalid MODEL_PRICING_JSON entry for '{model}': expected [input_usd, output_usd]."
            )
        parsed[model] = (float(rates[0]), float(rates[1]))
    return parsed


def has_known_pricing(
    model: str,
    *,
    base_url: str = "",
    extra_pricing: dict[str, tuple[float, float]] | None = None,
) -> bool:
    """Return True if `model` has explicit pricing or targets a local free endpoint."""
    if extra_pricing and model in extra_pricing:
        return True
    if model in MODEL_PRICING_USD_PER_M:
        return True
    return is_local_free_endpoint(base_url)


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    base_url: str = "",
    extra_pricing: dict[str, tuple[float, float]] | None = None,
    unknown_fallback: tuple[float, float] | None = DEFAULT_UNKNOWN_MODEL_COST_USD_PER_M,
) -> float:
    """Compute USD cost; use conservative fallback for unknown non-local models."""
    prices: tuple[float, float] | None = None
    if extra_pricing and model in extra_pricing:
        prices = extra_pricing[model]
    elif model in MODEL_PRICING_USD_PER_M:
        prices = MODEL_PRICING_USD_PER_M[model]
    elif is_local_free_endpoint(base_url):
        return 0.0
    elif unknown_fallback is not None:
        _log.warning(
            "unknown_model_pricing_fallback",
            model=model,
            fallback_input_per_m=unknown_fallback[0],
            fallback_output_per_m=unknown_fallback[1],
        )
        prices = unknown_fallback
    else:
        return 0.0
    in_price, out_price = prices
    return (input_tokens * in_price + output_tokens * out_price) / _TOKENS_PER_MILLION
