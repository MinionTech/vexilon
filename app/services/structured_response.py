"""Structured response schema, validation, retry-once generation, and report rendering (#933)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

VALID_SCOPES = ("answered", "partial", "out", "refer")
VALID_CONFIDENCE_LEVELS = ("high", "medium", "low")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
STRUCTURED_ERROR_PREFIX = "⚠️ Structured response validation failed:"

STRUCTURED_RESPONSE_FORMAT_INSTRUCTIONS = (
    "Respond ONLY with a single valid JSON object matching this exact schema (no markdown fences, no extra prose):\n"
    "{\n"
    '  "scope": "answered" | "partial" | "out" | "refer",\n'
    '  "answer": "<concise, report-style prose without conversational filler>",\n'
    '  "citations": [{"source": "<Document Name>", "section": "<Article/Section/Page>"}],\n'
    '  "gaps": ["<what the provided sources do not cover>"],\n'
    '  "confidence": "high" | "medium" | "low",\n'
    '  "refer_path": "<specific referral path when scope is refer, otherwise null>"\n'
    "}"
)


class StructuredResponseError(ValueError):
    """Raised when an LLM response fails structured JSON parsing or schema validation."""


class CitationItem(BaseModel):
    """A single structured citation pointing to a source document and locator."""

    source: str
    section: str

    @field_validator("source", "section", mode="before")
    @classmethod
    def _strip_non_empty(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()


class StructuredResponse(BaseModel):
    """Validated structured response returned by the LLM and rendered as a report."""

    scope: Literal["answered", "partial", "out", "refer"]
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    refer_path: str | None = None

    @field_validator("scope", "confidence", mode="before")
    @classmethod
    def _normalize_enum(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("answer", mode="before")
    @classmethod
    def _validate_answer(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("answer must be a non-empty string")
        return value.strip()

    @field_validator("gaps", mode="before")
    @classmethod
    def _validate_gaps(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("gaps must be a list of strings")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("each gap must be a string")
            text = item.strip()
            if text:
                cleaned.append(text)
        return cleaned

    @field_validator("refer_path", mode="before")
    @classmethod
    def _normalize_refer_path(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("refer_path must be a string or null")
        text = value.strip()
        return text or None

    @model_validator(mode="after")
    def _validate_scope_invariants(self) -> "StructuredResponse":
        if self.scope == "refer" and not self.refer_path:
            raise ValueError("refer_path is required when scope is 'refer'")
        if self.scope == "answered" and not self.citations:
            raise ValueError("citations must be non-empty when scope is 'answered'")
        return self


def _strip_wrappers(raw_text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "")
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def parse_and_validate_structured_response(raw_text: str) -> StructuredResponse:
    """Parse raw model output as JSON and validate against StructuredResponse."""
    cleaned = _strip_wrappers(raw_text)
    if not cleaned:
        raise StructuredResponseError("Empty response; expected JSON object.")

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise StructuredResponseError(f"Invalid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise StructuredResponseError(f"Expected JSON object, got {type(parsed).__name__}.")

    try:
        return StructuredResponse.model_validate(parsed)
    except ValidationError as exc:
        raise StructuredResponseError(f"Schema validation failed: {exc}") from exc


def validate_citations_against_retrieved(
    citations: list[CitationItem],
    retrieved_sources: set[str],
) -> list[CitationItem]:
    """Verify every cited source was actually present in retrieved_sources (case-insensitive)."""
    if not citations:
        return []
    normalized_retrieved = {s.strip().lower() for s in retrieved_sources if s and s.strip()}
    unretrieved = [
        f"[{c.source}, {c.section}]"
        for c in citations
        if c.source.strip().lower() not in normalized_retrieved
    ]
    if unretrieved:
        raise StructuredResponseError(
            f"Citations reference unretrieved sources: {', '.join(unretrieved)}"
        )
    return citations


def render_structured_response(
    resp: StructuredResponse,
    *,
    retrieved_sources: set[str] | None = None,
) -> str:
    """Render a validated StructuredResponse into a copy-safe report body.

    Section order is fixed:
      1. Field-keyed banner (only when confidence == 'low' or scope == 'refer')
      2. Answer prose
      3. Gaps (when partial, low confidence, or gaps non-empty)
      4. Citations (rendered from structured citation items)
      5. Copy-safe provenance footer (Scope | Confidence)
    """
    if retrieved_sources is not None:
        validate_citations_against_retrieved(resp.citations, retrieved_sources)

    sections: list[str] = []

    if resp.confidence == "low":
        cited_refs = ", ".join(f"[{c.source}, {c.section}]" for c in resp.citations)
        suffix = f" Cited sections: {cited_refs}." if cited_refs else ""
        sections.append(
            f"> **VERIFY:** Low confidence — verify the cited sections below before relying on this answer.{suffix}"
        )

    if resp.scope == "refer" and resp.refer_path:
        sections.append(f"> **REFERRAL:** {resp.refer_path}")

    sections.append(resp.answer)

    if resp.scope == "partial" or resp.confidence == "low" or resp.gaps:
        gap_lines = [f"- {g}" for g in resp.gaps] if resp.gaps else [
            "- Coverage is incomplete; verify against the source excerpts."
        ]
        sections.append("### Gaps\n" + "\n".join(gap_lines))

    if resp.citations:
        cite_lines = [f"- [{c.source}, {c.section}]" for c in resp.citations]
        sections.append("### Citations\n" + "\n".join(cite_lines))

    sections.append(f"---\nScope: `{resp.scope}` | Confidence: `{resp.confidence}`")
    return "\n\n".join(sections)


def format_structured_response_error(exc: Exception) -> str:
    """Return a loud, user-safe error banner when structured validation fails."""
    logger.debug(f"[structured-response] User-facing error detail: {exc}")
    return (
        f"{STRUCTURED_ERROR_PREFIX} the model returned an invalid response format "
        "after retry. Please re-run your question."
    )


async def generate_structured_response(
    create_fn: Callable[..., Awaitable[str]],
    *,
    model: str,
    system: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    retrieved_sources: set[str] | None = None,
) -> StructuredResponse:
    """Call the LLM in JSON mode with locked temperature, retrying once on invalid output."""
    attempt_messages = list(messages)
    last_error: StructuredResponseError | None = None

    for attempt in range(2):
        raw = await create_fn(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=attempt_messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        try:
            validated = parse_and_validate_structured_response(raw)
            if retrieved_sources is not None:
                validate_citations_against_retrieved(validated.citations, retrieved_sources)
            return validated
        except StructuredResponseError as exc:
            last_error = exc
            logger.warning(
                f"[structured-response] Validation failed on attempt {attempt + 1}/2: {exc}"
            )
            if attempt == 0:
                attempt_messages = list(messages) + [
                    {"role": "assistant", "content": raw or ""},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response was invalid ({exc}). "
                            f"{STRUCTURED_RESPONSE_FORMAT_INSTRUCTIONS}"
                        ),
                    },
                ]

    assert last_error is not None
    raise last_error
