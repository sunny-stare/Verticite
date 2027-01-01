"""Unit and Hypothesis property tests for citation validator and AnswerPayload invariants."""

from __future__ import annotations

from uuid import uuid4

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError

from groundrag.agent.citation_validator import (
    ClaimEntailmentItem,
    ClaimEntailmentOutput,
    validate_citations,
    verify_citation_entailment,
)
from groundrag.errors import ExternalServiceError
from groundrag.llm.fake import FakeLLM
from groundrag.schemas.agent import (
    AbstainReason,
    AgentRunStatus,
    AnswerPayload,
    Citation,
    DraftCitation,
)
from groundrag.schemas.retrieval import RetrievalStage, RetrievedChunk


def _chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        score=0.9,
        rank=1,
        stage=RetrievalStage.FUSED,
        text=text,
        document_title="11.2 Index Types",
        section_path=("Chapter 11", "11.2 Index Types"),
        source_uri="https://www.postgresql.org/docs/16/indexes-types.html",
        page_start=1,
        page_end=1,
    )


def test_validate_citations_happy_path_with_whitespace_normalization() -> None:
    c1 = _chunk("PostgreSQL provides\nseveral   index types: B-tree, Hash, GiST, SP-GiST, GIN.")
    res = validate_citations(
        answer_text="PostgreSQL offers B-tree and GIN indexes [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote="PostgreSQL provides several index types: B-tree, Hash",
                claim_text="PostgreSQL offers B-tree and GIN indexes",
            )
        ],
        retrieved_chunks=[c1],
    )
    assert res.valid is True
    assert len(res.validated_citations) == 1
    assert res.validated_citations[0].chunk_id == c1.chunk_id


def test_validate_citations_normalizes_smart_quotes_and_trailing_ellipsis() -> None:
    c1 = _chunk("A 'B-tree' index handles equality and range queries on sortable data types.")
    res = validate_citations(
        answer_text="B-tree indexes handle equality and range queries [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote=(
                    "\u201cA \u2018B-tree\u2019 index handles equality and range queries...\u201d"
                ),
                claim_text="B-tree indexes handle equality and range queries.",
            )
        ],
        retrieved_chunks=[c1],
    )
    assert res.valid is True


def test_validate_citations_handles_html_punct_spaces_and_drops_unused_citations() -> None:
    c1 = _chunk(
        "If we declare this index UNIQUE , it prevents rows whose values differ only in case ."
    )
    res = validate_citations(
        answer_text="Declaring the index UNIQUE prevents case-only duplicates [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote="If we declare this index UNIQUE, it prevents rows whose values differ",
                claim_text="UNIQUE prevents case-only duplicates.",
            ),
            DraftCitation(
                marker=2,
                chunk_id=c1.chunk_id,
                quote="unused extra quote",
                claim_text="unused",
            ),
        ],
        retrieved_chunks=[c1],
    )
    assert res.valid is True
    assert [c.marker for c in res.validated_citations] == [1]


def test_validate_citations_rejects_mismatched_markers_and_bad_quotes() -> None:
    c1 = _chunk("B-tree indexes handle equality and range queries.")

    bad_quote = validate_citations(
        answer_text="B-tree indexes handle full-text search [1].",
        draft_citations=[DraftCitation(marker=1, chunk_id=c1.chunk_id, quote="full-text search")],
        retrieved_chunks=[c1],
    )
    assert bad_quote.valid is False
    assert "not a substring" in (bad_quote.reason or "")

    bad_marker = validate_citations(
        answer_text="B-tree indexes handle equality [2].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote="B-tree indexes handle equality",
            )
        ],
        retrieved_chunks=[c1],
    )
    assert bad_marker.valid is False
    assert "do not match" in (bad_marker.reason or "")

    unknown_chunk = validate_citations(
        answer_text="Answer [1].",
        draft_citations=[DraftCitation(marker=1, chunk_id=uuid4(), quote="Answer")],
        retrieved_chunks=[c1],
    )
    assert unknown_chunk.valid is False
    assert "unknown chunk_id" in (unknown_chunk.reason or "")

    empty_cits = validate_citations(
        answer_text="Uncited answer.",
        draft_citations=[],
        retrieved_chunks=[c1],
    )
    assert empty_cits.valid is False


@given(
    answer_text=st.text(min_size=1, max_size=200).filter(lambda s: "[" not in s and "]" not in s),
    marker=st.integers(min_value=1, max_value=9),
)
def test_property_answered_requires_matching_citations(answer_text: str, marker: int) -> None:
    # Cannot construct status=answered without citations
    with pytest.raises(ValidationError):
        AnswerPayload(
            run_id=uuid4(),
            status=AgentRunStatus.ANSWERED,
            answer=answer_text,
            citations=(),
        )

    cit = Citation(
        marker=marker,
        chunk_id=uuid4(),
        document_title="Doc",
        source_uri="https://example.com",
        quote="exact quote",
    )

    # Cannot construct status=answered when marker [n] is missing from answer text
    with pytest.raises(ValidationError):
        AnswerPayload(
            run_id=uuid4(),
            status=AgentRunStatus.ANSWERED,
            answer=answer_text,
            citations=(cit,),
        )

    # Valid when marker [n] is present and matches citation
    valid = AnswerPayload(
        run_id=uuid4(),
        status=AgentRunStatus.ANSWERED,
        answer=f"{answer_text} [{marker}]",
        citations=(cit,),
    )
    assert valid.status == AgentRunStatus.ANSWERED
    assert len(valid.citations) == 1


@given(reason=st.sampled_from(list(AbstainReason)))
def test_property_abstained_forbids_citations(reason: AbstainReason) -> None:
    cit = Citation(
        marker=1,
        chunk_id=uuid4(),
        document_title="Doc",
        source_uri="https://example.com",
        quote="exact quote",
    )
    with pytest.raises(ValidationError):
        AnswerPayload(
            run_id=uuid4(),
            status=AgentRunStatus.ABSTAINED,
            answer="Cannot answer.",
            citations=(cit,),
            abstain_reason=reason,
        )

    ok = AnswerPayload(
        run_id=uuid4(),
        status=AgentRunStatus.ABSTAINED,
        answer="Cannot answer.",
        citations=(),
        abstain_reason=reason,
    )
    assert ok.citations == ()


async def test_verify_citation_entailment_rejects_unsupported_claim() -> None:
    c1 = _chunk("B-tree indexes handle equality and range queries on sortable data types.")
    tier1 = validate_citations(
        answer_text="B-tree indexes are required for JSONB containment [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote="B-tree indexes handle equality and range queries",
                claim_text="B-tree indexes are required for JSONB containment",
            )
        ],
        retrieved_chunks=[c1],
    )
    assert tier1.valid is True  # Tier 1 only checks verbatim quote existence

    reject_llm = FakeLLM(
        responses=[
            ClaimEntailmentOutput(
                verdicts=(
                    ClaimEntailmentItem(
                        ordinal=1,
                        supported=False,
                        rationale="Quote does not mention JSONB containment.",
                    ),
                )
            )
        ]
    )
    tier2, _, _, _ = await verify_citation_entailment(tier1, reject_llm)
    assert tier2.valid is False
    assert "failed entailment" in (tier2.reason or "")
    assert tier2.records[0].validated is False
    assert tier2.records[0].validation_method == "substring_marker_and_entailment"


async def test_verify_citation_entailment_retries_transient_error() -> None:
    c1 = _chunk("B-tree indexes handle equality and range queries.")
    tier1 = validate_citations(
        answer_text="B-tree indexes handle equality [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote="B-tree indexes handle equality",
                claim_text="B-tree indexes handle equality",
            )
        ],
        retrieved_chunks=[c1],
    )
    calls = 0

    def _responder(_sys: str, _usr: str, _schema: type[BaseModel]) -> BaseModel:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ExternalServiceError("transient 429")
        return ClaimEntailmentOutput(verdicts=(ClaimEntailmentItem(ordinal=1, supported=True),))

    tier2, _, _, _ = await verify_citation_entailment(tier1, FakeLLM(responder=_responder))
    assert tier2.valid is True
    assert calls == 2


def test_validate_citations_normalizes_case_and_quote_style() -> None:
    c1 = _chunk(
        "Even if the name contains the word \u201crow\u201d; "
        "This monitoring does not introduce any blocking."
    )
    res = validate_citations(
        answer_text="Row locks are still table locks without extra blocking [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote=(
                    "even if the name contains the word 'row'; this monitoring does not introduce"
                ),
                claim_text="Row locks do not introduce extra blocking.",
            )
        ],
        retrieved_chunks=[c1],
    )
    assert res.valid is True


def test_validate_citations_rebinds_verbatim_quote_to_true_retrieved_chunk() -> None:
    c1 = _chunk("Unrelated passage about autovacuum freeze age.")
    c2 = _chunk("To combine multiple indexes, PostgreSQL scans each index and prepares a bitmap.")
    res = validate_citations(
        answer_text="PostgreSQL combines multiple indexes using a bitmap scan [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote=(
                    "To combine multiple indexes, PostgreSQL scans each index and prepares a bitmap"
                ),
                claim_text="PostgreSQL combines multiple indexes using a bitmap scan.",
            )
        ],
        retrieved_chunks=[c1, c2],
    )
    assert res.valid is True
    assert res.validated_citations[0].chunk_id == c2.chunk_id
    assert res.records[0].chunk_id_str == str(c2.chunk_id)


def test_validate_citations_rejects_mid_quote_ellipsis_or_unknown_quote() -> None:
    c1 = _chunk("Alpha beta gamma delta epsilon zeta eta theta.")
    res = validate_citations(
        answer_text="Claim [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote="Alpha beta ... eta theta",
            )
        ],
        retrieved_chunks=[c1],
    )
    assert res.valid is False

    both_ellipsis = validate_citations(
        answer_text="Claim [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote="...beta ... theta...",
            )
        ],
        retrieved_chunks=[c1],
    )
    assert both_ellipsis.valid is False


def test_validate_citations_strips_backticks_and_leading_ellipsis() -> None:
    c1 = _chunk("A plain SELECT command acquires ACCESS SHARE lock on the referenced table.")
    res = validate_citations(
        answer_text="A plain SELECT acquires ACCESS SHARE [1].",
        draft_citations=[
            DraftCitation(
                marker=1,
                chunk_id=c1.chunk_id,
                quote="...`SELECT` command acquires `ACCESS SHARE` lock on the referenced table",
                claim_text="SELECT acquires ACCESS SHARE.",
            )
        ],
        retrieved_chunks=[c1],
    )
    assert res.valid is True
