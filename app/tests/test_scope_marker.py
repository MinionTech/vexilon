"""Unit tests for structured scope marker extraction, stripping, and telemetry (#932)."""

from __future__ import annotations

import logging

from services.llm import (
    SCOPE_COUNTS,
    ScopeMarkerStreamFilter,
    extract_and_strip_scope_markers,
    get_system_prompt,
    record_scope_telemetry,
)


def test_system_prompt_instructs_all_scope_markers() -> None:
    prompt = get_system_prompt()
    for marker in ("[[scope:answered]]", "[[scope:partial]]", "[[scope:out]]", "[[scope:refer]]"):
        assert marker in prompt
    assert "not found in the provided sources" in prompt


def test_extract_and_strip_scope_markers_removes_mid_and_end_occurrences() -> None:
    raw = "Here is the answer [[scope:partial]] with details.\n[[scope:answered]]\n"
    scope, cleaned = extract_and_strip_scope_markers(raw)
    assert scope == "answered"
    assert "[[scope:" not in cleaned
    assert cleaned == "Here is the answer  with details."


def test_stream_filter_strips_split_token_marker() -> None:
    flt = ScopeMarkerStreamFilter()
    chunks = ["Answer text.", "\n[[sco", "pe:ou", "t]]\n"]
    visible = "".join(flt.process(c) for c in chunks) + flt.flush()
    assert flt.scope == "out"
    assert visible.strip() == "Answer text."
    assert "[[scope:" not in visible


def test_stream_filter_handles_earlier_double_brackets_before_split_marker() -> None:
    for chunks in (
        ["See [[note]]\n[[sco", "pe:out]]"],
        ["See [[note]] [", "[scope:out]]"],
    ):
        flt = ScopeMarkerStreamFilter()
        visible = "".join(flt.process(c) for c in chunks) + flt.flush()
        assert flt.scope == "out"
        assert "[[scope:" not in visible
        assert "[[note]]" in visible


def test_stream_filter_flush_discards_truncated_marker_prefix() -> None:
    flt = ScopeMarkerStreamFilter()
    visible = flt.process("Answer text.\n[[scope:ans") + flt.flush()
    assert flt.scope is None
    assert visible.strip() == "Answer text."
    assert "[[scope:" not in visible


def test_stream_filter_preserves_normal_brackets() -> None:
    flt = ScopeMarkerStreamFilter()
    chunks = ["See [BCGEU 20th Main Agreement, 17.1].\n[[scope:answered]]"]
    visible = "".join(flt.process(c) for c in chunks) + flt.flush()
    assert flt.scope == "answered"
    assert visible == "See [BCGEU 20th Main Agreement, 17.1].\n"


def test_record_scope_telemetry_logs_without_user_content(caplog) -> None:
    before = SCOPE_COUNTS["out"]
    with caplog.at_level(logging.INFO):
        res = record_scope_telemetry("OUT")
    assert res == "out"
    assert SCOPE_COUNTS["out"] == before + 1
    assert any("[scope-telemetry] scope=out" in r.message for r in caplog.records)


def test_abstention_chunk_inventory_and_verifier_meta_rules() -> None:
    from services.llm import VERIFY_SYSTEM_PROMPT

    prompt = get_system_prompt()
    assert 'do NOT claim or list "the provided text only covers ..."' in prompt
    assert "abstention meta-statements" in VERIFY_SYSTEM_PROMPT
    assert "DISPUTED" in VERIFY_SYSTEM_PROMPT
