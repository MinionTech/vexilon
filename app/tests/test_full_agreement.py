"""Whole Main Agreement in the context (#994 trial)."""

from pathlib import Path

import pytest

import main as app
from services import llm as llm_service

MAIN = llm_service.FULL_AGREEMENT_SOURCE
AGREEMENT = Path(__file__).resolve().parents[1] / "data" / "01_primary" / "BCGEU_20th_Main_Agreement.md"
SNIPPETS = [{"text": "main excerpt", "source": MAIN}, {"text": "statute excerpt", "source": "Employment Standards Act"}]


def test_source_name_is_the_one_the_index_uses():
    import indexing

    assert indexing._get_source_name(AGREEMENT.stem) == MAIN


def test_off_by_default_sends_only_excerpts():
    assert llm_service.FULL_AGREEMENT_ENABLED is False
    assert llm_service.build_answer_context(SNIPPETS) == llm_service.format_rag_context(SNIPPETS)


@pytest.mark.parametrize("snippets, tail", [(SNIPPETS, "statute excerpt"), ([], None)])
def test_sends_the_whole_agreement_first_then_other_documents(monkeypatch, snippets, tail):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    context = llm_service.build_answer_context(snippets)
    assert context.startswith(f"<<< SOURCE: {MAIN} | COMPLETE DOCUMENT")
    assert AGREEMENT.read_text(encoding="utf-8").strip() in context
    assert "ineligible for transfer or demotion from one geographic" in context
    assert "main excerpt" not in context
    assert context.endswith(tail or AGREEMENT.read_text(encoding="utf-8").strip())


def test_missing_agreement_fails_loudly(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {}, raising=False)
    with pytest.raises(RuntimeError, match="AGNAV_FULL_AGREEMENT is on"):
        llm_service.build_answer_context(SNIPPETS)
