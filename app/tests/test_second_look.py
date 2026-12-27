"""Second look (#972 trial): search again after reading the first results."""

from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
from services import llm as llm_service

QUESTION = "Can my manager keep me at the location I was hired into for two years before I move cities?"
RULE = "An employee is ineligible for transfer to another geographic location within two years."


def _chunk(text):
    return {"text": text, "source": "Doc", "header": f"X > {text}"}


@pytest.fixture
def pipeline(monkeypatch):
    """Real get_rag_context with a stubbed index and model; returns the searches made."""
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    monkeypatch.setattr(llm_service, "SECOND_LOOK_ENABLED", True)
    calls = []

    def search(index, chunks, queries, top_ks):
        calls.append(list(queries))
        if queries == [QUESTION]:
            return [[_chunk("12.8 Relocations")]]
        return [[_chunk("12.8 Relocations"), *(_chunk(f"extra {i}") for i in range(5))] for _ in queries]

    monkeypatch.setattr(app, "search_index_batch", search)
    return calls


def _model(monkeypatch, **kwargs):
    create = AsyncMock(**kwargs)
    monkeypatch.setattr(llm_service, "unified_chat_create", create)
    return create


@pytest.mark.asyncio
async def test_adds_at_most_three_new_excerpts_after_the_first_results(monkeypatch, pipeline, caplog):
    create = _model(monkeypatch, return_value=RULE)
    with caplog.at_level("INFO"):
        _q, context, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert pipeline == [[QUESTION], [RULE]]
    assert [s["text"] for s in snippets] == ["12.8 Relocations", "extra 0", "extra 1", "extra 2"]
    assert "extra 0" in context
    prompt = create.await_args.kwargs["messages"][0]["content"]
    assert QUESTION in prompt and "12.8 Relocations" in prompt
    assert '"via": "second-look"' in caplog.text
    # PRIVACY.md section 5: neither the question nor anything written from it reaches the logs.
    assert QUESTION not in caplog.text and RULE not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["NONE", "None.", "", QUESTION])
async def test_no_new_search_changes_nothing(monkeypatch, pipeline, reply):
    _model(monkeypatch, return_value=reply)
    _q, _c, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert pipeline == [[QUESTION]]
    assert [s["text"] for s in snippets] == ["12.8 Relocations"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError(f"echo: {QUESTION}"), TimeoutError()])
async def test_model_failure_keeps_first_results_and_logs_no_question(monkeypatch, pipeline, caplog, error):
    _model(monkeypatch, side_effect=error)
    with caplog.at_level("INFO"):
        _q, _c, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert [s["text"] for s in snippets] == ["12.8 Relocations"]
    assert f"[second-look] failed ({type(error).__name__})" in caplog.text
    assert QUESTION not in caplog.text


@pytest.mark.asyncio
async def test_search_failure_keeps_first_results(monkeypatch, pipeline, caplog):
    _model(monkeypatch, return_value=RULE)
    first = app.search_index_batch

    def search(index, chunks, queries, top_ks):
        if queries == [RULE]:
            raise RuntimeError("index gone")
        return first(index, chunks, queries, top_ks)

    monkeypatch.setattr(app, "search_index_batch", search)
    _q, _c, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert [s["text"] for s in snippets] == ["12.8 Relocations"]
    assert "[second-look] search failed (RuntimeError)" in caplog.text


@pytest.mark.asyncio
async def test_off_by_default_makes_no_model_call(monkeypatch, pipeline):
    monkeypatch.setattr(llm_service, "SECOND_LOOK_ENABLED", False)
    create = _model(monkeypatch, return_value=RULE)
    await llm_service.get_rag_context(QUESTION, [])
    create.assert_not_awaited()
    assert pipeline == [[QUESTION]]
