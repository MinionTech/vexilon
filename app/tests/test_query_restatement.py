"""Unit tests for agreement-language query restatement in retrieval (#972)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
from services import llm as llm_service, prompts

pytestmark = pytest.mark.real_restatement

# One sentence, so split_retrieval_queries keeps it as a single query.
STUCK_QUERY = "Can my manager keep me at the location I was hired into for two years before I move cities?"


def test_parse_restated_queries_cleans_dedupes_and_caps():
    reply = (
        "1. Employee transfer and relocation restrictions.\n"
        "- Minimum tenure requirements for geographic transfer.\n"
        "\n"
        "* employee transfer and relocation restrictions.\n"
        f"{'x' * 301}\n"
        '"Employee mobility and posting restrictions."\n'
        "Fourth query beyond the cap.\n"
    )
    assert llm_service.parse_restated_queries(reply, [STUCK_QUERY]) == [
        "Employee transfer and relocation restrictions.",
        "Minimum tenure requirements for geographic transfer.",
        "Employee mobility and posting restrictions.",
    ]


def test_parse_restated_queries_keeps_leading_clause_numbers():
    reply = "12.1(e) eligibility for transfer between geographic locations.\n27.16 relocation expenses.\n2) Article 29 joint committee.\n"
    assert llm_service.parse_restated_queries(reply, []) == [
        "12.1(e) eligibility for transfer between geographic locations.",
        "27.16 relocation expenses.",
        "Article 29 joint committee.",
    ]


def test_parse_restated_queries_ignores_reasoning_and_preambles():
    reply = (
        "<think>The member asks about a steward.\nI should mention discipline.</think>\n"
        "Here are the queries:\n"
        "Union representation during disciplinary meetings.\n"
    )
    assert llm_service.parse_restated_queries(reply, []) == ["Union representation during disciplinary meetings."]
    # An unterminated reasoning block (token budget ran out) yields nothing rather than reasoning text.
    assert llm_service.parse_restated_queries("<think>still thinking about clauses", []) == []


def test_parse_restated_queries_drops_repeats_of_existing_queries():
    assert llm_service.parse_restated_queries("What are my dental benefits?\n", ["What are my dental benefits?"]) == []
    assert llm_service.parse_restated_queries("", ["q"]) == []


@pytest.mark.asyncio
async def test_restate_query_uses_condense_model_deterministically(monkeypatch):
    create = AsyncMock(return_value="Burden of proof in disciplinary proceedings.\n")
    monkeypatch.setattr(llm_service, "unified_chat_create", create)

    out = await llm_service.restate_query("Who has to prove what happened in my discipline case?", [])

    assert out == ["Burden of proof in disciplinary proceedings."]
    kwargs = create.await_args.kwargs
    assert kwargs["model"] == llm_service.CONDENSE_MODEL
    assert kwargs["temperature"] == 0
    assert "Who has to prove what happened" in kwargs["messages"][0]["content"]
    assert "Do not answer the question" in kwargs["messages"][0]["content"]


@pytest.mark.asyncio
async def test_restate_query_failure_falls_back_to_original_wording_and_logs(monkeypatch, caplog):
    monkeypatch.setattr(llm_service, "unified_chat_create", AsyncMock(side_effect=RuntimeError("provider down")))
    with caplog.at_level("WARNING"):
        assert await llm_service.restate_query("Can I bring a union rep?", []) == []
    assert "[query-restatement] failed" in caplog.text
    assert "provider down" in caplog.text


@pytest.mark.asyncio
async def test_restate_query_times_out_to_original_wording(monkeypatch, caplog):
    import asyncio

    async def slow(**_kwargs):
        await asyncio.sleep(5)
        return "too late"

    monkeypatch.setattr(llm_service, "unified_chat_create", slow)
    monkeypatch.setattr(llm_service, "_RESTATE_TIMEOUT_SECONDS", 0.05)
    with caplog.at_level("WARNING"):
        assert await llm_service.restate_query("Can I bring a union rep?", []) == []
    assert "[query-restatement] timed out" in caplog.text


@pytest.mark.asyncio
async def test_restate_query_skips_blank_input(monkeypatch):
    create = AsyncMock()
    monkeypatch.setattr(llm_service, "unified_chat_create", create)
    assert await llm_service.restate_query("   ", []) == []
    create.assert_not_awaited()


def test_select_restated_snippets_round_robins_skips_seen_and_caps():
    seen = {"already in context"}
    results = [
        [{"text": "already in context"}, {"text": "a2"}, {"text": "a3"}],
        [{"text": "b1"}, {"text": "b2"}],
    ]
    picked = llm_service.select_restated_snippets(results, seen, limit=3)
    assert [c["text"] for c in picked] == ["b1", "a2", "b2"]
    assert {"b1", "a2", "b2"} <= seen


@pytest.mark.asyncio
async def test_get_rag_context_appends_restated_excerpts_after_original_ones(monkeypatch):
    """The member's own retrieval is kept intact and first; restatements only add excerpts."""
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    restated = [
        "Employee transfer and relocation restrictions.",
        "Minimum tenure requirements for geographic transfer.",
    ]
    monkeypatch.setattr(llm_service, "restate_query", AsyncMock(return_value=restated))

    calls: list[list[str]] = []
    original = [{"text": f"original {i}", "source": "BCGEU 20th Main Agreement"} for i in range(5)]
    by_query = {
        restated[0]: [
            {"text": "original 0", "source": "BCGEU 20th Main Agreement"},
            {"text": "12.8 Relocations", "source": "BCGEU 20th Main Agreement"},
        ],
        restated[1]: [
            {"text": "12.1(e) ineligible for transfer within two years", "source": "BCGEU 20th Main Agreement", "page": 40},
            {"text": "27.16 relocation expenses", "source": "BCGEU 20th Main Agreement"},
        ],
    }

    def mock_search(index, chunks, queries, top_ks):
        calls.append(list(queries))
        if queries == [STUCK_QUERY]:
            return [original]
        return [by_query[q] for q in queries]

    monkeypatch.setattr(app, "search_index_batch", mock_search)

    queries, context, snippets = await llm_service.get_rag_context(STUCK_QUERY, [])

    assert queries == [STUCK_QUERY]
    assert calls == [[STUCK_QUERY], restated]
    texts = [s["text"] for s in snippets]
    assert texts[:5] == [c["text"] for c in original]
    assert texts[5:] == [
        "12.1(e) ineligible for transfer within two years",
        "12.8 Relocations",
        "27.16 relocation expenses",
    ]
    assert "<<< SOURCE: BCGEU 20th Main Agreement | Page: 40 >>>\n12.1(e) ineligible" in context


@pytest.mark.asyncio
async def test_get_rag_context_runs_real_restatement_path_end_to_end(monkeypatch):
    """Only the model call is stubbed: restate_query, parsing and appending run for real."""
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    monkeypatch.setattr(
        llm_service,
        "unified_chat_create",
        AsyncMock(return_value="Here are the queries:\n1. Minimum tenure requirements for geographic transfer.\n"),
    )
    calls: list[list[str]] = []

    def mock_search(index, chunks, queries, top_ks):
        calls.append(list(queries))
        if queries == [STUCK_QUERY]:
            return [[{"text": "original", "source": "Doc"}]]
        return [[{"text": "12.1(e) two-year rule", "source": "BCGEU 20th Main Agreement"}]]

    monkeypatch.setattr(app, "search_index_batch", mock_search)

    queries, _context, snippets = await llm_service.get_rag_context(STUCK_QUERY, [])
    assert queries == [STUCK_QUERY]
    assert calls == [[STUCK_QUERY], ["Minimum tenure requirements for geographic transfer."]]
    assert [s["text"] for s in snippets] == ["original", "12.1(e) two-year rule"]


@pytest.mark.asyncio
async def test_get_rag_context_keeps_original_excerpts_when_restated_search_fails(monkeypatch, caplog):
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    monkeypatch.setattr(llm_service, "restate_query", AsyncMock(return_value=["Transfer eligibility."]))

    def mock_search(index, chunks, queries, top_ks):
        if queries == [STUCK_QUERY]:
            return [[{"text": "original", "source": "Doc"}]]
        raise RuntimeError("encoder exploded")

    monkeypatch.setattr(app, "search_index_batch", mock_search)

    with caplog.at_level("WARNING"):
        queries, context, snippets = await llm_service.get_rag_context(STUCK_QUERY, [])
    assert queries == [STUCK_QUERY]
    assert [s["text"] for s in snippets] == ["original"]
    assert "original" in context
    assert "restated retrieval failed" in caplog.text


@pytest.mark.asyncio
async def test_get_rag_context_skips_restatement_in_dev_unless_forced(monkeypatch):
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", True)
    restate = AsyncMock(return_value=[])
    monkeypatch.setattr(llm_service, "restate_query", restate)
    monkeypatch.setattr(app, "search_index_batch", lambda i, c, q, k: [[{"text": "x", "source": "Doc"}] for _ in q])

    monkeypatch.delenv("AGNAV_FORCE_RESTATE", raising=False)
    await llm_service.get_rag_context("What are my dental benefits?", [])
    restate.assert_not_awaited()

    monkeypatch.setenv("AGNAV_FORCE_RESTATE", "true")
    await llm_service.get_rag_context("What are my dental benefits?", [])
    restate.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_rag_context_without_restatement_matches_original_retrieval(monkeypatch):
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    monkeypatch.setattr(llm_service, "restate_query", AsyncMock(return_value=[]))
    calls: list[list[str]] = []

    def mock_search(index, chunks, queries, top_ks):
        calls.append(list(queries))
        return [[{"text": f"chunk {i}", "source": "Doc"} for i in range(top_ks[0])]]

    monkeypatch.setattr(app, "search_index_batch", mock_search)

    queries, _context, snippets = await llm_service.get_rag_context("What are my dental benefits?", [])
    assert queries == ["What are my dental benefits?"]
    assert calls == [["What are my dental benefits?"]]
    assert len(snippets) == 5


def test_describe_retrieved_snippets_reports_sections_and_chunks_not_text():
    snippets = [
        {"source": "BCGEU 20th Main Agreement", "header": "ARTICLE 8 - GRIEVANCES > 8.4 STEP 2", "text": "[Doc - ARTICLE 8 - GRIEVANCES > 8.4 STEP 2] ## 8.4 Step 2\n\nsecret body\n\n## 8.5 Time Limit to Reply at Step 2\n\nsecret body", "chunk_index": 7},
        {"source": "BCGEU 20th Main Agreement", "header": "ARTICLE 12 - SERVICE CAREER POLICY > 12.1 POSTINGS", "text": "other body", "chunk_index": 3},
        {"source": "Doc", "text": "no header"},
    ]
    assert llm_service.describe_retrieved_snippets(snippets, restated_start=1) == [
        {"source": "BCGEU 20th Main Agreement", "sections": ["8.4 Step 2", "8.5 Time Limit to Reply at Step 2"], "via": "original", "chunk": 7},
        {"source": "BCGEU 20th Main Agreement", "sections": ["12.1 POSTINGS (continued)"], "via": "restated", "chunk": 3},
        {"source": "Doc", "sections": [], "via": "restated", "chunk": None},
    ]


@pytest.mark.asyncio
async def test_get_rag_context_logs_restatement_count_and_retrieval_trace_without_content(monkeypatch, caplog):
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    monkeypatch.setattr(llm_service, "unified_chat_create", AsyncMock(return_value="Transfer eligibility within two years.\n"))

    def mock_search(index, chunks, queries, top_ks):
        if queries == [STUCK_QUERY]:
            return [[{"text": "SECRET-EXCERPT-ORIGINAL", "source": "Doc", "header": "X > 12.8 Relocations"}]]
        return [[{"text": "SECRET-EXCERPT-RESTATED", "source": "Doc", "header": "X > 12.1 Postings"}]]

    monkeypatch.setattr(app, "search_index_batch", mock_search)
    with caplog.at_level("INFO"):
        await llm_service.get_rag_context(STUCK_QUERY, [])
    assert "[query-restatement] 1 restated query" in caplog.text
    # PRIVACY.md section 5: neither the question nor its restatement reaches the logs.
    assert "Transfer eligibility within two years" not in caplog.text
    assert STUCK_QUERY not in caplog.text
    assert '"sections": ["12.8 Relocations (continued)"], "via": "original"' in caplog.text
    assert '"sections": ["12.1 Postings (continued)"], "via": "restated"' in caplog.text
    assert "SECRET-EXCERPT" not in caplog.text


def test_restate_prompt_keeps_details_and_covers_each_possible_clause_type():
    prompt = llm_service._RESTATE_PROMPT
    assert "Keep the concrete details from the question" in prompt
    assert "write one query for each possibility" in prompt
    assert prompt.count("{question}") == 1


def test_system_prompt_treats_silent_excerpts_as_a_gap_not_an_absence():
    """#972: silence in the retrieved sample must not be reported as 'no such rule exists'."""
    for include_scope_marker in (True, False):
        # Formatted exactly as _build_rag_prompt_and_messages and rag_stream do.
        prompt = llm_service.get_system_prompt(include_scope_marker=include_scope_marker).format(
            manifest="", verify_message=""
        )
        assert prompts._SILENCE_IS_NOT_ABSENCE_RULE in prompt
    rule = prompts._SILENCE_IS_NOT_ABSENCE_RULE
    assert "Never conclude that a document has no such rule because the excerpts are silent" in rule
    assert "Say this first, before any related provisions." in rule
    assert "staff representative" in rule
    # The rule must survive the .format() call that fills the manifest placeholders.
    assert "{" not in rule and "}" not in rule
