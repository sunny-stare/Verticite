"""Deterministic citation validator enforcing `ARCHITECTURE.md` §6.1 invariants."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from groundrag.llm.base import LLMClient, LLMParams
from groundrag.llm.structured import generate_structured_with_retry
from groundrag.schemas.agent import Citation, DraftCitation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundrag.agent.state import ToolCallRecord
    from groundrag.schemas.retrieval import RetrievedChunk

_MARKER_RE = re.compile(r"\[(\d+)\]")


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespace to single spaces and strip ends."""
    return " ".join(text.split())


_QUOTE_TRANSLATE = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": '"',
        "\u2019": '"',
        "'": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
    }
)


_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?)\]])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[])\s+")


def _normalize_for_quote_match(text: str) -> str:
    """Normalize whitespace, quote chars, backticks, dashes, HTML punctuation spaces, and casing."""
    cleaned = normalize_whitespace(text.translate(_QUOTE_TRANSLATE).replace("`", ""))
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _SPACE_AFTER_OPEN_RE.sub(r"\1", cleaned)
    return cleaned.strip(" \"'").rstrip(".").casefold()


_MIN_ELLIPSIS_PREFIX_LEN = 12


def _quote_matches_text(quote: str, source_text: str) -> bool:
    """Check whether `quote` appears verbatim in `source_text` after safe normalization."""
    norm_quote = _normalize_for_quote_match(quote)
    if not norm_quote:
        return False
    norm_source = _normalize_for_quote_match(source_text)
    if norm_quote in norm_source:
        return True
    # Allow quotes truncated with leading/trailing ellipsis if remaining span matches verbatim.
    if norm_quote.startswith("...") or norm_quote.endswith("..."):
        trimmed = norm_quote.removeprefix("...").removesuffix("...").strip(" \"'").rstrip(".")
        return (
            bool(trimmed)
            and "..." not in trimmed
            and len(trimmed) >= _MIN_ELLIPSIS_PREFIX_LEN
            and trimmed in norm_source
        )
    return False


class CitationCheckRecord(BaseModel):
    """Per-citation validation record persisted to the `citations` table."""

    model_config = ConfigDict(frozen=True)

    chunk_id_str: str | None = None
    tool_call_id_str: str | None = None
    ordinal: int
    quote: str
    claim_text: str
    validated: bool
    validation_method: str = "whitespace_substring_and_marker"


class CitationValidationResult(BaseModel):
    """Outcome of deterministic citation validation."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    reason: str | None = None
    validated_citations: tuple[Citation, ...] = ()
    records: tuple[CitationCheckRecord, ...] = ()


def _resolve_matching_chunk(
    chunk: RetrievedChunk,
    quote: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> tuple[RetrievedChunk, bool]:
    """Return `(matching_chunk, True)` if `quote` is verbatim in `chunk` or a peer chunk."""
    if _quote_matches_text(quote, chunk.text):
        return chunk, True
    for candidate in retrieved_chunks:
        if candidate.chunk_id != chunk.chunk_id and _quote_matches_text(quote, candidate.text):
            return candidate, True
    return chunk, False


def validate_citations(
    *,
    answer_text: str,
    draft_citations: Sequence[DraftCitation],
    retrieved_chunks: Sequence[RetrievedChunk],
    tool_calls: Sequence[ToolCallRecord] = (),
) -> CitationValidationResult:
    """Validate that every `[n]` marker maps to a chunk or tool-call quote."""
    if not answer_text.strip():
        return CitationValidationResult(valid=False, reason="Answer text is empty.")
    if not draft_citations:
        return CitationValidationResult(valid=False, reason="No citations provided.")

    chunk_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    tool_by_id = {tc.id: tc for tc in tool_calls}
    markers = [c.marker for c in draft_citations]
    if len(markers) != len(set(markers)):
        return CitationValidationResult(valid=False, reason="Duplicate citation markers.")

    referenced = {int(m) for m in _MARKER_RE.findall(answer_text)}
    marker_set = set(markers)
    if not referenced or not referenced.issubset(marker_set):
        return CitationValidationResult(
            valid=False,
            reason=(
                f"Answer markers {sorted(referenced)} do not match "
                f"citation markers {sorted(marker_set)}."
            ),
        )
    # Drop unused extra citations so AnswerPayload's exact marker-set invariant holds.
    active_citations = [c for c in draft_citations if c.marker in referenced]

    validated: list[Citation] = []
    records: list[CitationCheckRecord] = []
    failure_reasons: list[str] = []

    for ordinal, draft in enumerate(active_citations, start=1):
        if draft.tool_call_id is not None:
            tc = tool_by_id.get(draft.tool_call_id)
            if tc is None:
                records.append(
                    CitationCheckRecord(
                        tool_call_id_str=str(draft.tool_call_id),
                        ordinal=ordinal,
                        quote=draft.quote,
                        claim_text=draft.claim_text,
                        validated=False,
                        validation_method="tool_result_substring_and_marker",
                    )
                )
                failure_reasons.append(f"Marker [{draft.marker}] references unknown tool_call_id.")
                continue
            is_valid = _quote_matches_text(draft.quote, tc.summary)
            records.append(
                CitationCheckRecord(
                    tool_call_id_str=str(draft.tool_call_id),
                    ordinal=ordinal,
                    quote=draft.quote,
                    claim_text=draft.claim_text,
                    validated=is_valid,
                    validation_method="tool_result_substring_and_marker",
                )
            )
            if not is_valid:
                failure_reasons.append(
                    f"Marker [{draft.marker}] quote is not a substring of tool {tc.id} summary."
                )
                continue
            validated.append(
                Citation(
                    marker=draft.marker,
                    tool_call_id=tc.id,
                    document_title=f"Tool: {tc.tool_name}",
                    source_uri=f"tool://{tc.tool_name}/{tc.id}",
                    quote=draft.quote,
                    claim_text=draft.claim_text,
                )
            )
            continue

        if draft.chunk_id is None:
            continue
        chunk = chunk_by_id.get(draft.chunk_id)
        if chunk is None:
            records.append(
                CitationCheckRecord(
                    chunk_id_str=str(draft.chunk_id),
                    ordinal=ordinal,
                    quote=draft.quote,
                    claim_text=draft.claim_text,
                    validated=False,
                )
            )
            failure_reasons.append(f"Marker [{draft.marker}] references unknown chunk_id.")
            continue

        chunk, is_valid = _resolve_matching_chunk(chunk, draft.quote, retrieved_chunks)
        records.append(
            CitationCheckRecord(
                chunk_id_str=str(chunk.chunk_id),
                ordinal=ordinal,
                quote=draft.quote,
                claim_text=draft.claim_text,
                validated=is_valid,
            )
        )
        if not is_valid:
            failure_reasons.append(
                f"Marker [{draft.marker}] quote is not a substring of chunk {chunk.chunk_id}."
            )
            continue

        validated.append(
            Citation(
                marker=draft.marker,
                chunk_id=chunk.chunk_id,
                document_title=chunk.document_title,
                source_uri=chunk.source_uri,
                section_path=chunk.section_path,
                page=chunk.page_start,
                quote=draft.quote,
                claim_text=draft.claim_text,
            )
        )

    if failure_reasons:
        return CitationValidationResult(
            valid=False,
            reason="; ".join(failure_reasons),
            validated_citations=(),
            records=tuple(records),
        )

    return CitationValidationResult(
        valid=True,
        validated_citations=tuple(validated),
        records=tuple(records),
    )


class ClaimEntailmentItem(BaseModel):
    """Per-citation entailment verdict returned by the batched verifier LLM."""

    model_config = ConfigDict(frozen=True)

    ordinal: int
    supported: bool
    rationale: str = ""


class ClaimEntailmentOutput(BaseModel):
    """Structured response for Tier 2 claim-quote entailment verification."""

    model_config = ConfigDict(frozen=True)

    verdicts: tuple[ClaimEntailmentItem, ...]


_ENTAILMENT_SYSTEM_PROMPT = (
    "You are a strict citation entailment verifier. "
    "For each numbered item, determine whether the verbatim quote actually supports "
    "and entails the stated claim without exaggeration, contradiction, or missing qualifiers. "
    "Return one verdict per ordinal with supported=true only when the quote entails the claim."
)


async def verify_citation_entailment(
    outcome: CitationValidationResult,
    verifier_llm: LLMClient,
    *,
    params: LLMParams | None = None,
) -> tuple[CitationValidationResult, int, int, float]:
    """Run Tier 2 batched LLM entailment check over Tier 1 validated citations."""
    if not outcome.valid or not outcome.records:
        return outcome, 0, 0, 0.0

    to_check = [r for r in outcome.records if r.validated and r.claim_text.strip()]
    if not to_check:
        return outcome, 0, 0, 0.0

    items_text = "\n\n".join(
        f"Ordinal {r.ordinal}:\nClaim: {r.claim_text}\nQuote: {r.quote}" for r in to_check
    )
    res = await generate_structured_with_retry(
        verifier_llm,
        system=_ENTAILMENT_SYSTEM_PROMPT,
        user=items_text,
        schema=ClaimEntailmentOutput,
        params=params or LLMParams(temperature=0.0, max_tokens=1024),
        max_retries=1,
    )
    verdict_by_ord = {v.ordinal: v for v in res.parsed.verdicts}

    updated_records: list[CitationCheckRecord] = []
    failure_reasons: list[str] = []
    for rec in outcome.records:
        if not rec.validated or not rec.claim_text.strip():
            updated_records.append(rec)
            continue
        verdict = verdict_by_ord.get(rec.ordinal)
        supported = verdict.supported if verdict is not None else False
        updated_records.append(
            rec.model_copy(
                update={
                    "validated": supported,
                    "validation_method": "substring_marker_and_entailment",
                }
            )
        )
        if not supported:
            detail = (
                verdict.rationale
                if verdict and verdict.rationale
                else "quote does not entail claim"
            )
            failure_reasons.append(f"Citation #{rec.ordinal} failed entailment: {detail}")

    if failure_reasons:
        return (
            CitationValidationResult(
                valid=False,
                reason="; ".join(failure_reasons),
                validated_citations=(),
                records=tuple(updated_records),
            ),
            res.input_tokens,
            res.output_tokens,
            res.cost_usd,
        )

    return (
        CitationValidationResult(
            valid=True,
            validated_citations=outcome.validated_citations,
            records=tuple(updated_records),
        ),
        res.input_tokens,
        res.output_tokens,
        res.cost_usd,
    )
