"""Unit tests for LLM clients, prompt loader, and structured output helpers."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from groundrag.config import LLMProvider
from groundrag.errors import ConfigError, ExternalServiceError
from groundrag.llm.anthropic import AnthropicLLMClient
from groundrag.llm.base import LLMParams
from groundrag.llm.factory import build_llm_client
from groundrag.llm.fake import FakeLLM
from groundrag.llm.openai_compat import OpenAICompatLLMClient
from groundrag.llm.pricing import (
    DEFAULT_UNKNOWN_MODEL_COST_USD_PER_M,
    estimate_cost_usd,
    has_known_pricing,
    parse_pricing_overrides,
)
from groundrag.llm.structured import (
    extract_json_payload,
    generate_structured_with_retry,
    load_prompt,
    validate_json_schema,
)


class _SampleOut(BaseModel):
    label: str
    score: int


def test_load_all_m6_prompts() -> None:
    for name in ("classify", "grade_evidence", "rewrite_query", "generate"):
        tmpl = load_prompt(name)
        assert tmpl.name == name
        assert tmpl.version.startswith(name)
        assert tmpl.system
        assert tmpl.user


def test_load_missing_prompt_raises() -> None:
    with pytest.raises(ConfigError):
        load_prompt("nonexistent_prompt_xyz")


def test_extract_and_validate_json_payload() -> None:
    fenced = '```json\n{"label": "ok", "score": 5}\n```'
    assert extract_json_payload(fenced) == '{"label": "ok", "score": 5}'
    parsed = validate_json_schema(fenced, _SampleOut)
    assert parsed == _SampleOut(label="ok", score=5)

    with pytest.raises(ExternalServiceError):
        validate_json_schema("not json", _SampleOut)
    with pytest.raises(ExternalServiceError):
        validate_json_schema('{"label": "ok"}', _SampleOut)


async def test_generate_structured_with_retry_recovers_once() -> None:
    calls = 0

    def _responder(_sys: str, _usr: str, _schema: type[BaseModel]) -> BaseModel:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ExternalServiceError("transient")
        return _SampleOut(label="recovered", score=1)

    llm = FakeLLM(responder=_responder)
    result = await generate_structured_with_retry(
        llm,
        system="s",
        user="u",
        schema=_SampleOut,
        params=LLMParams(),
        max_retries=1,
    )
    assert result.parsed == _SampleOut(label="recovered", score=1)
    assert calls == 2


async def test_anthropic_client_happy_path_and_retry() -> None:
    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers["x-api-key"] == "sk-ant-test"
        if attempts == 1:
            return httpx.Response(503, json={"error": "overloaded"})
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "tool_use",
                        "name": "structured_output",
                        "input": {"label": "factual", "score": 10},
                    }
                ],
                "usage": {"input_tokens": 1000, "output_tokens": 500},
            },
        )

    client = httpx.AsyncClient(
        base_url="https://api.anthropic.com",
        transport=httpx.MockTransport(_handler),
    )
    llm = AnthropicLLMClient(
        api_key=SecretStr("sk-ant-test"),
        model="claude-sonnet-4-20250514",
        http_client=client,
    )
    res = await llm.generate_structured(
        system="sys",
        user="usr",
        schema=_SampleOut,
        params=LLMParams(),
    )
    await client.aclose()
    assert res.parsed == _SampleOut(label="factual", score=10)
    assert res.input_tokens == 1000
    assert res.output_tokens == 500
    assert res.cost_usd > 0.0
    assert attempts == 2


async def test_anthropic_client_errors() -> None:
    with pytest.raises(ConfigError):
        AnthropicLLMClient(api_key=SecretStr(""), model="claude-sonnet-4-20250514")
    with pytest.raises(ConfigError):
        AnthropicLLMClient(api_key=SecretStr("sk-ant"), model="")

    bad_client = httpx.AsyncClient(
        base_url="https://api.anthropic.com",
        transport=httpx.MockTransport(lambda _req: httpx.Response(400, json={"error": "bad"})),
    )
    llm = AnthropicLLMClient(
        api_key=SecretStr("sk-ant"),
        model="claude-sonnet-4-20250514",
        http_client=bad_client,
    )
    with pytest.raises(ExternalServiceError):
        await llm.generate_structured(system="s", user="u", schema=_SampleOut, params=LLMParams())
    await bad_client.aclose()


async def test_openai_compat_client_happy_path_and_errors() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer ollama"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"label": "ollama-ok", "score": 7})}}
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 50},
            },
        )

    http = httpx.AsyncClient(
        base_url="http://localhost:11434/v1",
        transport=httpx.MockTransport(_handler),
    )
    llm = OpenAICompatLLMClient(
        base_url="http://localhost:11434/v1",
        api_key=SecretStr("ollama"),
        model="llama3:latest",
        http_client=http,
    )
    res = await llm.generate_structured(
        system="sys",
        user="usr",
        schema=_SampleOut,
        params=LLMParams(),
    )
    await http.aclose()
    assert res.parsed == _SampleOut(label="ollama-ok", score=7)
    assert res.cost_usd == 0.0

    with pytest.raises(ConfigError):
        OpenAICompatLLMClient(base_url="", api_key=SecretStr("x"), model="m")
    with pytest.raises(ConfigError):
        OpenAICompatLLMClient(
            base_url="http://localhost:11434/v1", api_key=SecretStr("x"), model=""
        )


async def test_openai_compat_retries_429_with_retry_after() -> None:
    attempts = 0

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429, headers={"retry-after": "0.01"}, json={"error": "rate_limit"}
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"label": "ok", "score": 1})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    http = httpx.AsyncClient(
        base_url="https://api.example.com/v1",
        transport=httpx.MockTransport(_handler),
    )
    llm = OpenAICompatLLMClient(
        base_url="https://api.example.com/v1",
        api_key=SecretStr("test-key"),
        model="gpt-oss-120b",
        http_client=http,
    )
    res = await llm.generate_structured(
        system="sys",
        user="usr",
        schema=_SampleOut,
        params=LLMParams(),
    )
    await http.aclose()
    assert res.parsed == _SampleOut(label="ok", score=1)
    assert attempts == 2


def test_build_llm_client_factory() -> None:
    fake = build_llm_client(
        LLMProvider.FAKE,
        base_url="",
        api_key=SecretStr(""),
        model="fake-1",
    )
    assert isinstance(fake, FakeLLM)

    ant = build_llm_client(
        LLMProvider.ANTHROPIC,
        base_url="",
        api_key=SecretStr("sk-ant"),
        model="claude-3-5-haiku-latest",
    )
    assert isinstance(ant, AnthropicLLMClient)

    oai = build_llm_client(
        LLMProvider.OPENAI_COMPAT,
        base_url="http://localhost:11434/v1",
        api_key=SecretStr("ollama"),
        model="llama3:latest",
    )
    assert isinstance(oai, OpenAICompatLLMClient)


def test_pricing_fallback_never_returns_zero_for_unknown_hosted_model() -> None:
    # Unknown hosted model uses conservative fallback (not 0.0).
    cost = estimate_cost_usd(
        "unlisted-future-model",
        1_000_000,
        1_000_000,
        base_url="https://api.example.com/v1",
    )
    assert cost == sum(DEFAULT_UNKNOWN_MODEL_COST_USD_PER_M)
    assert not has_known_pricing("unlisted-future-model", base_url="https://api.example.com/v1")

    # Explicit local endpoint is free.
    local_cost = estimate_cost_usd(
        "llama3:latest", 10_000, 5_000, base_url="http://localhost:11434/v1"
    )
    assert local_cost == 0.0
    assert has_known_pricing("llama3:latest", base_url="http://localhost:11434/v1")

    # Env override takes precedence.
    overrides = parse_pricing_overrides('{"custom-model": [1.0, 2.0]}')
    assert estimate_cost_usd("custom-model", 1_000_000, 1_000_000, extra_pricing=overrides) == 3.0
    assert has_known_pricing("custom-model", extra_pricing=overrides)
