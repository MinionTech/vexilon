"""Whole Main Agreement in the context (#994 trial)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
    assert context.rstrip().endswith(tail or AGREEMENT.read_text(encoding="utf-8").strip())


def test_missing_agreement_fails_loudly(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {}, raising=False)
    with pytest.raises(RuntimeError, match="AGNAV_FULL_AGREEMENT is on"):
        llm_service.build_answer_context(SNIPPETS)


@pytest.mark.asyncio
async def test_only_fixed_text_comes_before_the_agreement(monkeypatch):
    """Providers cache by opening text, so nothing that varies may come before the agreement."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    create = AsyncMock(return_value="ALL_CLAIMS_VERIFIED")
    monkeypatch.setattr(llm_service, "unified_chat_create", create)
    context = llm_service.build_answer_context(SNIPPETS)
    block = llm_service._full_agreement_block()

    answers = [
        llm_service._build_rag_prompt_and_messages(q, [], persona_mode=mode, context=context, queries=[q])[0]
        for q, mode in (("Is off-duty conduct grounds for discipline?", "Lookup"), ("Dental?", "Grieve"))
    ]
    openings = {system[: system.index(block) + len(block)] for system in answers}
    assert len(openings) == 1
    assert "[[scope:" in openings.pop().split(block)[0]  # the rules come first
    assert answers[0] != answers[1]
    for system in answers:
        assert system.count("ineligible for transfer or demotion from one geographic") == 1
        assert "statute excerpt" in system.split(block)[1]
        # Its title page calls it the "Twentieth Main Public Service Agreement"; the app links it by this name.
        assert f"Always cite it as [{MAIN}, clause number]" in system

    await llm_service.verify_response("An answer.", context)
    check = create.await_args.kwargs
    assert check["system"] == f"{llm_service.VERIFY_SYSTEM_PROMPT}\n\n{block}"
    assert "statute excerpt" in check["messages"][0]["content"]
    assert "ineligible for transfer or demotion" not in check["messages"][0]["content"]


def test_split_leaves_ordinary_context_alone(monkeypatch):
    assert llm_service.split_full_agreement("excerpts") == ("", "excerpts")
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    assert llm_service.split_full_agreement("excerpts") == ("", "excerpts")


def test_usage_log_shows_cached_tokens(caplog):
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=5, prompt_tokens_details=SimpleNamespace(cached_tokens=100))
    with caplog.at_level("INFO"):
        llm_service._log_usage("m:p", usage)
        llm_service._log_usage("m:p", None)
    assert caplog.text.count("[llm-usage]") == 1
    assert "model=m:p prompt=120 cached=100 completion=5" in caplog.text
