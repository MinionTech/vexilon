"""Unit tests for structured scope marker extraction, stripping, and telemetry (#932)."""

from __future__ import annotations

import logging

import pytest

from services.llm import (
    SCOPE_COUNTS,
    VERIFY_SYSTEM_PROMPT,
    ScopeMarkerStreamFilter,
    extract_and_strip_scope_markers,
    get_system_prompt,
    record_scope_telemetry,
)


def test_system_prompt_instructs_all_scope_markers() -> None:
    prompt = get_system_prompt()
    for marker in ("[[scope:answered]]", "[[scope:partial]]", "[[scope:not_found]]", "[[scope:out]]", "[[scope:refer]]"):
        assert marker in prompt
    assert "not found in the provided sources" in prompt


@pytest.mark.parametrize("include_scope_marker", [True, False])
def test_citations_name_the_document_and_the_clause(include_scope_marker):
    """#951: a header that names only the article must not become the whole citation."""
    prompt = get_system_prompt(include_scope_marker=include_scope_marker)
    assert "Every citation starts with the document name" in prompt
    assert "taken from the clause heading above the text or from the number that opens the section" in prompt
    assert "do not cite the header alone when the excerpt shows the clause number" in prompt
    assert "appendix or memorandum of understanding, keep its name with the number" in prompt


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


@pytest.mark.parametrize("scope", ["answered", "not_found"])
@pytest.mark.parametrize("close", ["", "]", "]\n", " ]", "]\n\n"])
def test_stream_filter_reads_a_marker_that_lost_its_closing_brackets(scope, close) -> None:
    flt = ScopeMarkerStreamFilter()
    visible = flt.process(f"Answer text.\n[[scope:{scope}{close}") + flt.flush()
    assert flt.scope == scope
    assert visible.strip() == "Answer text."


@pytest.mark.parametrize("mode", [{}, {"whole_documents": True}, {"whole_documents": True, "selected_articles": True}])
def test_a_narrower_rule_is_an_answer(mode) -> None:
    """#951: "no mention of a rule", marked not_found, then the clause that sets a two-year limit."""
    prompt = get_system_prompt(**mode)
    assert "do not open by saying that the sources do not show it" in prompt
    assert "This does not apply to an article, benefit, payment, or provision asked for by name." in prompt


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


def test_abstention_avoids_chunk_inventory_enumeration() -> None:
    prompt = get_system_prompt()
    assert 'without claiming or enumerating "the provided text only covers ..."' in prompt
    assert "on partial answers, still answer the supported parts normally" in prompt


def test_refusal_of_a_named_item_keeps_related_provisions_apart() -> None:
    """#1016, #1018: say only that the named item is not shown, point to related provisions, and stay out of scope."""
    for include_scope_marker in (True, False):
        prompt = get_system_prompt(include_scope_marker=include_scope_marker).format(manifest="", verify_message="")
        assert "say only that the excerpts do not show that item, as the question names it" in prompt
        assert "Do not say that the excerpts hold no information on a subject they do cover" in prompt
        assert "say that it is not the item asked about" in prompt
        assert 'if nothing the question asks for is shown, the scope is never "answered" or "partial"' in prompt
        assert "Check every excerpt before saying an article is not shown" in prompt


def test_verifier_accepts_denial_of_a_named_item_only():
    """#1016: a real provision under another name does not contradict 'the excerpts do not show <item>'."""
    assert "is VERIFIED when that item itself is absent" in VERIFY_SYSTEM_PROMPT
    assert "DISPUTED a statement that the excerpts hold no information on a wider subject" in VERIFY_SYSTEM_PROMPT
