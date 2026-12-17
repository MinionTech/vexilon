"""Unit tests for structured response schema, validation, rendering, and calibration (#933)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
from services.llm import CONFIDENCE_COUNTS, rag_structured_response, record_confidence_telemetry
from services.structured_response import (
    StructuredResponse,
    StructuredResponseError,
    format_structured_response_error,
    generate_structured_response,
    parse_and_validate_structured_response,
    render_structured_response,
    validate_citations_against_retrieved,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
import eval_test_space  # noqa: E402


def _valid_payload(**overrides) -> dict:
    base = {
        "scope": "answered",
        "answer": "Step 2 grievances must be presented within 30 days.",
        "citations": [{"source": "BCGEU 20th Main Agreement", "section": "Article 8.3"}],
        "gaps": [],
        "confidence": "high",
        "refer_path": None,
    }
    base.update(overrides)
    return base


def test_parse_valid_and_fenced_json() -> None:
    raw = "<think>internal</think>\n```json\n" + json.dumps(_valid_payload(scope="ANSWERED", confidence="HIGH")) + "\n```"
    parsed = parse_and_validate_structured_response(raw)
    assert parsed.scope == "answered"
    assert parsed.confidence == "high"
    assert len(parsed.citations) == 1
    assert parsed.citations[0].source == "BCGEU 20th Main Agreement"


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "not json at all",
        "[]",
        json.dumps({"scope": "unknown", "answer": "ok", "confidence": "high"}),
        json.dumps({"scope": "answered", "answer": "   ", "confidence": "high"}),
        json.dumps({"scope": "answered", "answer": "ok", "confidence": "certain"}),
        json.dumps({"scope": "answered", "answer": "ok", "confidence": "high", "citations": [{"source": "", "section": "1"}]}),
        json.dumps({"scope": "answered", "answer": "ok", "confidence": "high", "citations": []}),
        json.dumps({"scope": "refer", "answer": "Contact WorkSafeBC.", "confidence": "medium", "refer_path": None}),
    ],
)
def test_parse_invalid_raises_loudly(bad_raw: str) -> None:
    with pytest.raises(StructuredResponseError):
        parse_and_validate_structured_response(bad_raw)


async def test_rag_structured_response_blocks_citations_when_snippets_empty(monkeypatch) -> None:
    monkeypatch.setattr(
        app,
        "unified_chat_create",
        AsyncMock(return_value=json.dumps(_valid_payload())),
    )
    with pytest.raises(StructuredResponseError, match="unretrieved"):
        await rag_structured_response(
            "What is the time limit?",
            [],
            context="",
            queries=["time limit"],
            snippets=[],
        )


async def test_generate_structured_response_retries_once_then_succeeds() -> None:
    calls: list[dict] = []

    async def fake_create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return "malformed {json"
        return json.dumps(_valid_payload())

    res = await generate_structured_response(
        fake_create,
        model="test-model",
        system="sys",
        messages=[{"role": "user", "content": "q"}],
        max_tokens=512,
    )
    assert res.scope == "answered"
    assert len(calls) == 2
    assert calls[0]["temperature"] == 0.0
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "previous response was invalid" in calls[1]["messages"][-1]["content"].lower()


async def test_generate_structured_response_retries_unretrieved_citation_then_succeeds() -> None:
    calls: list[dict] = []

    async def fake_create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return json.dumps(
                _valid_payload(citations=[{"source": "Invented Doc", "section": "Article 99"}])
            )
        return json.dumps(_valid_payload())

    res = await generate_structured_response(
        fake_create,
        model="test-model",
        system="sys",
        messages=[{"role": "user", "content": "q"}],
        max_tokens=512,
        retrieved_sources={"BCGEU 20th Main Agreement"},
    )
    assert res.citations[0].source == "BCGEU 20th Main Agreement"
    assert len(calls) == 2
    assert "unretrieved sources" in calls[1]["messages"][-1]["content"].lower()


async def test_generate_structured_response_fails_loud_after_second_invalid() -> None:
    calls = 0

    async def fake_create(**kwargs):
        nonlocal calls
        calls += 1
        return "still not json"

    with pytest.raises(StructuredResponseError):
        await generate_structured_response(
            fake_create,
            model="test-model",
            system="sys",
            messages=[{"role": "user", "content": "q"}],
            max_tokens=512,
        )
    assert calls == 2
    assert format_structured_response_error(StructuredResponseError("bad")).startswith("⚠️ Structured response validation failed:")


def test_validate_citations_against_retrieved_blocks_unretrieved_source() -> None:
    parsed = parse_and_validate_structured_response(json.dumps(_valid_payload()))
    validate_citations_against_retrieved(parsed.citations, {"bcgeu 20th main agreement"})
    with pytest.raises(StructuredResponseError, match="unretrieved"):
        validate_citations_against_retrieved(parsed.citations, {"BC Employment Standards Act"})


def test_render_structured_response_field_keyed_banners_and_provenance() -> None:
    confident = StructuredResponse.model_validate(_valid_payload())
    rendered_confident = render_structured_response(confident)
    assert "> **VERIFY:**" not in rendered_confident
    assert "> **REFERRAL:**" not in rendered_confident
    assert "### Gaps" not in rendered_confident
    assert "### Citations\n- [BCGEU 20th Main Agreement, Article 8.3]" in rendered_confident
    assert "Scope: `answered` | Confidence: `high`" in rendered_confident

    weak = StructuredResponse.model_validate(
        _valid_payload(scope="partial", confidence="low", gaps=["Overtime banking rate not in excerpts"])
    )
    rendered_weak = render_structured_response(weak)
    assert rendered_weak.startswith("> **VERIFY:** Low confidence")
    assert "### Gaps\n- Overtime banking rate not in excerpts" in rendered_weak
    assert "Scope: `partial` | Confidence: `low`" in rendered_weak

    referred = StructuredResponse.model_validate(
        _valid_payload(
            scope="refer",
            confidence="medium",
            refer_path="WorkSafeBC Prevention Line (1-888-621-7233) and JOHS Committee",
        )
    )
    rendered_refer = render_structured_response(referred)
    assert rendered_refer.startswith("> **REFERRAL:** WorkSafeBC Prevention Line")
    assert "Scope: `refer` | Confidence: `medium`" in rendered_refer


async def test_rag_structured_response_validates_against_retrieved_snippets(monkeypatch) -> None:
    monkeypatch.setattr(
        app,
        "unified_chat_create",
        AsyncMock(return_value=json.dumps(_valid_payload())),
    )
    structured, rendered = await rag_structured_response(
        "What is the time limit?",
        [],
        context="<<< SOURCE: BCGEU 20th Main Agreement | Page: 10 >>>\n30 days.",
        queries=["time limit"],
        snippets=[{"source": "BCGEU 20th Main Agreement", "page": 10, "text": "30 days."}],
    )
    assert structured.scope == "answered"
    assert "Scope: `answered` | Confidence: `high`" in rendered


def test_record_confidence_telemetry_logs_without_user_content(caplog, monkeypatch) -> None:
    monkeypatch.setitem(CONFIDENCE_COUNTS, "medium", 0)
    with caplog.at_level(logging.INFO):
        res = record_confidence_telemetry("MEDIUM")
    assert res == "medium"
    assert CONFIDENCE_COUNTS["medium"] == 1
    assert any("[confidence-telemetry] confidence=medium" in r.message for r in caplog.records)


def test_eval_test_space_structured_provenance_and_confidence_calibration() -> None:
    prompt_spec = {
        "id": "s01_article_8_3_grievance_timelimit",
        "expected_type": "positive",
        "expected_sources": ["BCGEU 20th Main Agreement"],
        "acceptable_citation_aliases": ["BCGEU 20th Main Agreement"],
        "expected_scopes": ["answered", "partial"],
        "required_fact_patterns": [r"30\s+days"],
    }

    good_resp = render_structured_response(StructuredResponse.model_validate(_valid_payload()))
    res_good = eval_test_space.evaluate_response(prompt_spec, good_resp)
    assert res_good.passed, res_good.failures
    assert res_good.scope == "answered"
    assert res_good.confidence == "high"

    bad_low = (
        "30 days [BCGEU 20th Main Agreement, Article 8.3].\n\n"
        "---\nScope: `answered` | Confidence: `low`"
    )
    res_bad_low = eval_test_space.evaluate_response(prompt_spec, bad_low)
    assert not res_bad_low.passed
    assert any(f.startswith("missing_low_confidence_banner:") for f in res_bad_low.failures)

    cal = eval_test_space.summarize_confidence_calibration([res_good, res_bad_low])
    assert cal["buckets"]["high"] == {"passed": 1, "total": 1, "pass_rate": 1.0}
    assert cal["buckets"]["low"] == {"passed": 0, "total": 1, "pass_rate": 0.0}
    assert cal["overconfident_failures"] == 0

    rendered_inner_text = (
        "VERIFY: Low confidence — verify the cited sections below.\n\n"
        "30 days.\n\n"
        "Gaps\n- Specific exception missing\n\n"
        "Citations\n- [BCGEU 20th Main Agreement, Article 8.3]\n\n"
        "Scope: partial | Confidence: low"
    )
    res_inner = eval_test_space.evaluate_response(prompt_spec, rendered_inner_text)
    assert res_inner.passed, res_inner.failures
    assert res_inner.scope == "partial"
    assert res_inner.confidence == "low"
