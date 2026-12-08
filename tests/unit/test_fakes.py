"""Unit tests for FakeEmbedder and FakeLLM contracts."""

from __future__ import annotations

import math

import pytest
from pydantic import BaseModel, ValidationError

from groundrag.embeddings.base import FakeEmbedder
from groundrag.errors import ExternalServiceError
from groundrag.llm.base import LLMParams
from groundrag.llm.fake import FakeLLM


class _SampleOut(BaseModel):
    answer: str
    score: int


class _OtherOut(BaseModel):
    unrelated: float


def test_fake_embedder_deterministic_and_normalized() -> None:
    embedder = FakeEmbedder(dim=16)
    v1 = embedder.embed_query("bitmap index scan")
    v2 = embedder.embed_query("bitmap index scan")
    v3 = embedder.embed_documents(["vacuum freeze"])[0]

    assert len(v1) == 16
    assert v1 == v2
    assert v1 != v3
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)


def test_fake_embedder_rejects_non_positive_dim() -> None:
    with pytest.raises(ValueError, match="dim must be positive"):
        FakeEmbedder(dim=0)


async def test_fake_llm_returns_validated_structured_result() -> None:
    llm = FakeLLM([_SampleOut(answer="ok", score=5)])
    res = await llm.generate_structured(
        system="sys",
        user="usr",
        schema=_SampleOut,
        params=LLMParams(),
    )
    assert res.parsed == _SampleOut(answer="ok", score=5)
    assert res.cost_usd == 0.0
    assert len(llm.calls) == 1


async def test_fake_llm_raises_when_exhausted_or_schema_mismatched() -> None:
    empty_llm = FakeLLM()
    with pytest.raises(ExternalServiceError, match="exhausted"):
        await empty_llm.generate_structured(
            system="sys",
            user="usr",
            schema=_SampleOut,
            params=LLMParams(),
        )

    mismatch_llm = FakeLLM([_OtherOut(unrelated=1.0)])
    with pytest.raises(ValidationError):
        await mismatch_llm.generate_structured(
            system="sys",
            user="usr",
            schema=_SampleOut,
            params=LLMParams(),
        )
