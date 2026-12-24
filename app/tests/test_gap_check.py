"""Unit tests for the coverage gap check before answering (#972)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
from services import llm as llm_service

QUESTION = "Can my manager keep me at the location I was hired into for two years before I move cities?"


def test_gap_check_prompt_formats_with_literal_json_examples():
    prompt = llm_service._GAP_CHECK_PROMPT.format(question="q?", excerpts="e")
    assert "QUESTION: q?" in prompt and "EXCERPTS:\ne" in prompt
    assert prompt.count('"covered"') == 2


def test_parse_gap_check_reply():
    assert llm_service.parse_gap_check_reply('{"covered": true}') is None
    assert llm_service.parse_gap_check_reply(
        '```json\n{"covered": false, "search_query": "ineligible for  transfer within two years"}\n```'
    ) == "ineligible for transfer within two years"
    assert llm_service.parse_gap_check_reply('<think>hmm</think>{"covered": false, "search_query": "q"}') == "q"
    # Anything unclear counts as covered, so the check can only ever add a search.
    for reply in ("", "not json", '{"covered": "no"}', '{"covered": false}', '{"covered": false, "search_query": ""}',
                  '{"covered": false, "search_query": "   "}', '{"covered": false, "search_query": 7}', "[1, 2]"):
        assert llm_service.parse_gap_check_reply(reply) is None
    assert (
        llm_service.parse_gap_check_reply('Note {see below}: {"covered": false, "search_query": "clause 12.1"} {end}')
        == "clause 12.1"
    )
    assert len(llm_service.parse_gap_check_reply('{"covered": false, "search_query": "' + "x" * 500 + '"}')) == 300


@pytest.mark.real_gap_check
@pytest.mark.asyncio
async def test_check_context_gap_sends_question_and_excerpts(monkeypatch, caplog):
    create = AsyncMock(return_value='{"covered": false, "search_query": "transfer eligibility within two years"}')
    monkeypatch.setattr(llm_service, "unified_chat_create", create)
    with caplog.at_level("INFO"):
        out = await llm_service.check_context_gap(QUESTION, "<<< SOURCE: Doc >>>\n12.8 text")
    assert out == "transfer eligibility within two years"
    kwargs = create.await_args.kwargs
    assert kwargs["model"] == llm_service.CONDENSE_MODEL and kwargs["temperature"] == 0
    content = kwargs["messages"][0]["content"]
    assert QUESTION in content and "12.8 text" in content
    assert "[gap-check] covered=False" in caplog.text
    # PRIVACY.md section 5: neither the question nor the derived query is logged.
    assert QUESTION not in caplog.text and "transfer eligibility within two years" not in caplog.text


@pytest.mark.real_gap_check
@pytest.mark.asyncio
async def test_check_context_gap_failures_fall_back_to_covered(monkeypatch, caplog):
    import asyncio

    monkeypatch.setattr(llm_service, "unified_chat_create", AsyncMock(side_effect=RuntimeError(f"echo {QUESTION}")))
    with caplog.at_level("WARNING"):
        assert await llm_service.check_context_gap(QUESTION, "ctx") is None
    assert "[gap-check] failed (RuntimeError)" in caplog.text
    assert QUESTION not in caplog.text

    async def slow(**_kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(llm_service, "unified_chat_create", slow)
    monkeypatch.setattr(llm_service, "_GAP_CHECK_TIMEOUT_SECONDS", 0.05)
    with caplog.at_level("WARNING"):
        assert await llm_service.check_context_gap(QUESTION, "ctx") is None
    assert "[gap-check] timed out" in caplog.text

    # Blank inputs never reach the model.
    create = AsyncMock(return_value='{"covered": false, "search_query": "q"}')
    monkeypatch.setattr(llm_service, "unified_chat_create", create)
    assert await llm_service.check_context_gap("  ", "ctx") is None
    assert await llm_service.check_context_gap(QUESTION, "") is None
    create.assert_not_awaited()

    # Unparseable reply logs privacy-safe status without leaking reply text.
    monkeypatch.setattr(llm_service, "unified_chat_create", AsyncMock(return_value=f"truncated <think>{QUESTION}"))
    caplog.clear()
    with caplog.at_level("INFO"):
        assert await llm_service.check_context_gap(QUESTION, "ctx") is None
    assert "[gap-check] unparseable reply" in caplog.text
    assert QUESTION not in caplog.text


def test_select_gap_snippets_skips_known_and_caps():
    seen = {"known"}
    res = [{"text": "known"}, {"text": "a"}, {"text": "a"}, {"text": "b"}, {"text": "c"}, {"text": "d"}]
    assert [c["text"] for c in llm_service.select_gap_snippets(res, seen, limit=3)] == ["a", "b", "c"]
    assert llm_service.select_gap_snippets([{"text": "z"}], set(), limit=0) == []


def _wire(monkeypatch, search):
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    monkeypatch.setattr(app, "search_index_batch", search)


@pytest.mark.asyncio
async def test_get_rag_context_adds_gap_excerpts_after_retrieved_ones(monkeypatch):
    calls: list[list[str]] = []

    def search(index, chunks, queries, top_ks):
        calls.append(list(queries))
        if queries == [QUESTION]:
            return [[{"text": "12.8 Relocations", "source": "BCGEU 20th Main Agreement"}]]
        return [[
            {"text": "12.8 Relocations", "source": "BCGEU 20th Main Agreement"},
            {"text": "12.1(e) ineligible for transfer within two years", "source": "BCGEU 20th Main Agreement"},
        ]]

    _wire(monkeypatch, search)
    check = AsyncMock(return_value="ineligible for transfer within two years at the previous location")
    monkeypatch.setattr(llm_service, "check_context_gap", check)

    queries, context, snippets = await llm_service.get_rag_context(QUESTION, [])

    assert queries == [QUESTION]
    assert calls == [[QUESTION], ["ineligible for transfer within two years at the previous location"]]
    assert [s["text"] for s in snippets] == ["12.8 Relocations", "12.1(e) ineligible for transfer within two years"]
    assert "12.1(e) ineligible" in context
    assert check.await_args.args[0] == QUESTION
    assert "12.8 Relocations" in check.await_args.args[1]


@pytest.mark.asyncio
async def test_get_rag_context_covered_runs_no_extra_search(monkeypatch):
    calls: list[list[str]] = []

    def search(index, chunks, queries, top_ks):
        calls.append(list(queries))
        return [[{"text": "x", "source": "Doc"}]]

    _wire(monkeypatch, search)
    check = AsyncMock(return_value=None)
    monkeypatch.setattr(llm_service, "check_context_gap", check)
    await llm_service.get_rag_context(QUESTION, [])
    check.assert_awaited_once()
    assert calls == [[QUESTION]]


@pytest.mark.asyncio
async def test_get_rag_context_gap_search_failure_keeps_retrieved_excerpts(monkeypatch, caplog):
    def search(index, chunks, queries, top_ks):
        if queries == [QUESTION]:
            return [[{"text": "x", "source": "Doc"}]]
        raise RuntimeError("index gone")

    _wire(monkeypatch, search)
    monkeypatch.setattr(llm_service, "check_context_gap", AsyncMock(return_value="q"))
    with caplog.at_level("INFO"):
        _q, _c, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert [s["text"] for s in snippets] == ["x"]
    assert "[gap-check] gap search failed (RuntimeError)" in caplog.text
    assert "added_excerpts" not in caplog.text
    assert "index gone" not in caplog.text


@pytest.mark.asyncio
async def test_get_rag_context_skips_gap_check_in_dev_unless_forced(monkeypatch):
    _wire(monkeypatch, lambda i, c, q, k: [[{"text": "x", "source": "Doc"}] for _ in q])
    monkeypatch.setattr(llm_service, "IS_DEV", True)
    check = AsyncMock(return_value=None)
    monkeypatch.setattr(llm_service, "check_context_gap", check)
    monkeypatch.delenv("AGNAV_FORCE_GAP_CHECK", raising=False)
    await llm_service.get_rag_context(QUESTION, [])
    check.assert_not_awaited()
    monkeypatch.setenv("AGNAV_FORCE_GAP_CHECK", "true")
    await llm_service.get_rag_context(QUESTION, [])
    check.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_rag_context_orders_original_then_restated_then_gap_excerpts(monkeypatch):
    by_query = {
        QUESTION: [{"text": "orig", "source": "Doc"}],
        "restated query": [{"text": "orig", "source": "Doc"}, {"text": "restated", "source": "Doc"}],
        "gap query": [{"text": "restated", "source": "Doc"}, {"text": "orig", "source": "Doc"}, {"text": "gap", "source": "Doc"}],
    }
    _wire(monkeypatch, lambda i, c, queries, k: [by_query[q] for q in queries])
    monkeypatch.setattr(llm_service, "restate_query", AsyncMock(return_value=["restated query"]))
    check = AsyncMock(return_value="gap query")
    monkeypatch.setattr(llm_service, "check_context_gap", check)

    _q, context, snippets = await llm_service.get_rag_context(QUESTION, [])

    assert [s["text"] for s in snippets] == ["orig", "restated", "gap"]
    # The check sees the restated excerpts too.
    assert "restated" in check.await_args.args[1]
    assert context.index("orig") < context.index("restated") < context.index("gap")


@pytest.mark.asyncio
async def test_get_rag_context_skips_gap_check_when_nothing_retrieved(monkeypatch):
    _wire(monkeypatch, lambda i, c, q, k: [[] for _ in q])
    check = AsyncMock(return_value="q")
    monkeypatch.setattr(llm_service, "check_context_gap", check)
    _q, _c, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert snippets == []
    check.assert_not_awaited()


def _capture_steps(monkeypatch):
    from contextlib import asynccontextmanager

    steps = []

    @asynccontextmanager
    async def fake_step(_name):
        step = MagicMock(output="")
        steps.append(step)
        yield step

    monkeypatch.setattr(llm_service, "status_step", fake_step)
    return steps


@pytest.mark.asyncio
async def test_get_rag_context_skips_duplicate_gap_query(monkeypatch):
    calls: list[list[str]] = []

    def search(index, chunks, queries, top_ks):
        calls.append(list(queries))
        return [[{"text": "x", "source": "Doc"}]]

    _wire(monkeypatch, search)
    steps = _capture_steps(monkeypatch)
    monkeypatch.setattr(llm_service, "check_context_gap", AsyncMock(return_value=f"  {QUESTION.upper()}  "))
    _q, _c, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert calls == [[QUESTION]]
    assert [s["text"] for s in snippets] == ["x"]
    assert "Searched again" not in steps[-1].output


@pytest.mark.real_gap_check
@pytest.mark.asyncio
async def test_get_rag_context_runs_real_gap_check_end_to_end(monkeypatch):
    calls: list[list[str]] = []

    def search(index, chunks, queries, top_ks):
        calls.append(list(queries))
        if queries == [QUESTION]:
            return [[{"text": "12.8 Relocations", "source": "Doc"}]]
        return [[{"text": "12.1(e) two years", "source": "Doc"}]]

    _wire(monkeypatch, search)
    steps = _capture_steps(monkeypatch)
    monkeypatch.setattr(
        llm_service,
        "unified_chat_create",
        AsyncMock(return_value='{"covered": false, "search_query": "ineligible for transfer within two years"}'),
    )
    _q, _c, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert calls == [[QUESTION], ["ineligible for transfer within two years"]]
    assert [s["text"] for s in snippets] == ["12.8 Relocations", "12.1(e) two years"]
    assert "Searched again for a missing provision and added 1." in steps[-1].output


@pytest.mark.asyncio
async def test_get_rag_context_gap_search_failure_sets_failure_note(monkeypatch):
    def search(index, chunks, queries, top_ks):
        if queries == [QUESTION]:
            return [[{"text": "x", "source": "Doc"}]]
        raise RuntimeError("index gone")

    _wire(monkeypatch, search)
    steps = _capture_steps(monkeypatch)
    monkeypatch.setattr(llm_service, "check_context_gap", AsyncMock(return_value="q"))
    _q, _c, snippets = await llm_service.get_rag_context(QUESTION, [])
    assert [s["text"] for s in snippets] == ["x"]
    assert "A search for a missing provision failed." in steps[-1].output
