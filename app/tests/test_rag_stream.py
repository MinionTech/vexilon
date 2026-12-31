"""
tests/test_rag_stream.py — Unit tests for rag_stream()

All external API calls (LLM, OpenAI/FAISS search) are mocked.
Tests verify guard-clause behaviour and correct prompt construction.
"""

import re
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock

import openai
import pytest

import main as app

def test_compose_yml_does_not_hardcode_model_name():
    """compose.yml must not hardcode a model name default."""
    compose_path = Path(__file__).parent.parent.parent / "app" / "compose.yml"
    if not compose_path.exists():
        pytest.skip("compose.yml not found (skipping meta-test in containerized environment)")
    compose_text = compose_path.read_text()
    match = re.search(r"DEFAULT_MODEL_LLM", compose_text)
    assert not match

# ── Helpers ───────────────────────────────────────────────────────────────────

def _fake_chunks() -> list[dict]:
    return [
        {"text": "Article 1 says something important.", "page": 5, "chunk_index": 0},
        {"text": "Article 2 says something else.", "page": 6, "chunk_index": 0},
    ]

# ── Guard clauses ─────────────────────────────────────────────────────────────

async def test_rag_stream_no_index_yields_not_ready(monkeypatch):
    """When _index is None, yield the 'not ready' message."""
    monkeypatch.setattr(app, "_index", None)

    output = []
    async for chunk, ctx in app.rag_stream("What are my rights?", []):
        output.append(chunk)
    assert len(output) == 1
    assert "knowledge base not loaded" in output[0].lower()

# ── Happy path ────────────────────────────────────────────────────────────────

async def test_rag_stream_yields_tokens_from_llm(monkeypatch):
    """Happy path: tokens yielded by the LLM stream reach the caller."""
    fake_index = MagicMock()
    monkeypatch.setattr(app, "_index", fake_index)
    monkeypatch.setattr(app, "_chunks", _fake_chunks())

    def mock_search_batch(index, chunks, queries, top_ks):
        return [_fake_chunks() for _ in queries]

    monkeypatch.setattr(app, "search_index_batch", mock_search_batch)

    async def _mock_openai_stream(*args, **kwargs):
        if kwargs.get("stream"):
            async def _gen():
                for t in ["Hello", " there", "!"]:
                    chunk = MagicMock()
                    chunk.choices = [MagicMock(delta=MagicMock(content=t))]
                    yield chunk
            return _gen()
        return MagicMock()

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=_mock_openai_stream)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    output = []
    async for chunk, ctx in app.rag_stream("Any question", []):
        if chunk:  # Skip context-only yields
            output.append(chunk)
    assert output == ["Hello", " there", "!"]

async def test_rag_stream_includes_page_context_in_system_prompt(monkeypatch):
    """The system prompt sent to LLM must include agreement excerpts."""
    fake_index = MagicMock()
    monkeypatch.setattr(app, "_index", fake_index)
    monkeypatch.setattr(app, "_chunks", _fake_chunks())

    def mock_search_batch(index, chunks, queries, top_ks):
        return [_fake_chunks() for _ in queries]

    monkeypatch.setattr(app, "search_index_batch", mock_search_batch)

    captured = {}

    async def _capture_stream(**kwargs):
        captured.update(kwargs)
        if kwargs.get("stream"):
            async def _gen():
                chunk = MagicMock()
                chunk.choices = [MagicMock(delta=MagicMock(content="ok"))]
                yield chunk
            return _gen()
        return MagicMock()

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=_capture_stream)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    async for chunk, ctx in app.rag_stream("What about overtime?", []):
        pass

    messages = captured.get("messages", [])
    system_prompt = next((m["content"] for m in messages if m["role"] == "system"), "")
    
    assert "<<< SOURCE: Unknown | Page: 5 >>>" in system_prompt
    assert "<<< SOURCE: Unknown | Page: 6 >>>" in system_prompt
    assert "Article 1 says something important." in system_prompt

async def test_rag_stream_api_error_yields_error_message(monkeypatch):
    """An API error during streaming should yield an error string, not raise."""
    fake_index = MagicMock()
    monkeypatch.setattr(app, "_index", fake_index)
    monkeypatch.setattr(app, "_chunks", _fake_chunks())

    def mock_search_batch(index, chunks, queries, top_ks):
        return [_fake_chunks() for _ in queries]

    monkeypatch.setattr(app, "search_index_batch", mock_search_batch)

    async def _raising_stream(**kwargs):
        raise openai.APIStatusError(
            message="model: bad-model-name",
            response=MagicMock(status_code=404),
            body={"type": "error"},
        )

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=_raising_stream)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    output = []
    async for chunk, ctx in app.rag_stream("Any question", []):
        output.append(chunk)
    assert len(output) == 1
    assert "⚠️" in output[0]

async def test_rag_review_stream_rate_limit_error(monkeypatch):
    """When an upstream RateLimitError occurs, yield user-friendly 429 message."""
    async def _mock_context(*args, **kwargs):
        return ["query"], "context", []

    monkeypatch.setattr(app, "get_rag_context", _mock_context)

    async def _raising_stream(**kwargs):
        raise openai.RateLimitError(
            message="queue_exceeded",
            response=MagicMock(status_code=429),
            body={"type": "too_many_requests_error"},
        )
        yield  # Make it an async generator

    monkeypatch.setattr(app, "unified_chat_stream", _raising_stream)

    output = []
    async for chunk in app.rag_review_stream("Any question", []):
        output.append(chunk)
    assert len(output) == 1
    assert "⏳" in output[0]
    assert "experiencing high traffic" in output[0]

async def test_rag_review_stream_generic_error_sanitized(monkeypatch):
    """Generic errors in rag_review_stream must yield sanitized error messages."""
    async def _mock_context(*args, **kwargs):
        return ["query"], "context", []

    monkeypatch.setattr(app, "get_rag_context", _mock_context)

    async def _raising_stream(**kwargs):
        raise RuntimeError("Internal secret details")
        yield  # Make it an async generator

    monkeypatch.setattr(app, "unified_chat_stream", _raising_stream)

    output = []
    async for chunk in app.rag_review_stream("Any question", []):
        output.append(chunk)
    assert len(output) == 1
    assert "⚠️" in output[0]
    assert "Internal secret details" not in output[0]

async def test_rag_review_stream_queue_exceeded_fallback(monkeypatch):
    """RuntimeErrors containing 'queue_exceeded' must yield high-traffic message, distinct from generic error sanitization."""
    async def _mock_context(*args, **kwargs):
        return ["query"], "context", []

    monkeypatch.setattr(app, "get_rag_context", _mock_context)

    async def _raising_stream(**kwargs):
        raise RuntimeError("queue_exceeded")
        yield  # Make it an async generator

    monkeypatch.setattr(app, "unified_chat_stream", _raising_stream)

    output = []
    async for chunk in app.rag_review_stream("Any question", []):
        output.append(chunk)
    assert len(output) == 1
    assert "⏳" in output[0]
    assert "experiencing high traffic" in output[0]

async def test_rag_review_stream_get_rag_context_failure(monkeypatch):
    """Pre-stream failures in get_rag_context should be caught and formatted cleanly."""
    async def _failing_context(*args, **kwargs):
        raise RuntimeError("rate_limit exceeded during retrieval")

    monkeypatch.setattr(app, "get_rag_context", _failing_context)

    output = []
    async for chunk in app.rag_review_stream("Any question", []):
        output.append(chunk)
    assert len(output) == 1
    assert "⏳" in output[0]
    assert "experiencing high traffic" in output[0]

async def test_unified_chat_stream_retries_transient_429(monkeypatch):
    """unified_chat_stream should retry stream connection on transient 429 and stream successfully."""
    monkeypatch.setattr(app, "LLM_RETRY_BASE_DELAY", 0.0001)

    mock_client = MagicMock()
    calls = 0

    async def _mock_stream():
        chunk = MagicMock()
        chunk.choices = [MagicMock(delta=MagicMock(content="Chunk after retry"))]
        yield chunk

    async def _flakey_create(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise openai.RateLimitError(
                message="queue_exceeded",
                response=MagicMock(status_code=429),
                body={"code": "queue_exceeded"},
            )
        return _mock_stream()

    mock_client.chat.completions.create = AsyncMock(side_effect=_flakey_create)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    chunks = []
    async for chunk in app.unified_chat_stream("test-model", [{"role": "user", "content": "hi"}]):
        chunks.append(chunk)

    assert chunks == ["Chunk after retry"]
    assert calls == 2

def test_compute_retry_delay(monkeypatch):
    """Verify compute_retry_delay honors Retry-After header and bounds."""
    monkeypatch.setattr(app, "LLM_RETRY_MAX_DELAY", 10.0)

    # Test Retry-After header with seconds
    mock_resp = MagicMock()
    mock_resp.headers = {"retry-after": "3.5"}
    mock_exc = MagicMock(response=mock_resp)

    delay = app.compute_retry_delay(attempt=0, exc=mock_exc)
    assert delay == 3.5

    # Test Retry-After header with HTTP-date in the near future
    import datetime
    future_date = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=5)
    http_date_str = future_date.strftime("%a, %d %b %Y %H:%M:%S GMT")
    mock_resp_date = MagicMock()
    mock_resp_date.headers = {"retry-after": http_date_str}
    mock_exc_date = MagicMock(response=mock_resp_date)

    delay_date = app.compute_retry_delay(attempt=0, exc=mock_exc_date)
    assert delay_date == pytest.approx(5.0, abs=1.5)

    # Test Retry-After header with obsolete asctime-date (naive timezone)
    future_date_naive = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=6)
    asctime_str = future_date_naive.strftime("%a %b %d %H:%M:%S %Y")
    mock_resp_asctime = MagicMock()
    mock_resp_asctime.headers = {"retry-after": asctime_str}
    mock_exc_asctime = MagicMock(response=mock_resp_asctime)

    delay_asctime = app.compute_retry_delay(attempt=0, exc=mock_exc_asctime)
    assert delay_asctime == pytest.approx(6.0, abs=1.5)

    # Test default exponential delay without Retry-After
    d0 = app.compute_retry_delay(attempt=0, exc=None)
    assert 0.0 < d0 <= app.LLM_RETRY_MAX_DELAY


def test_lookup_persona_suppresses_unsolicited_grievance_forms():
    """Lookup and Grieve prompts must align request categories without conflicting with Grieve mode."""
    from services.llm import get_persona_prompt

    expected_clause = (
        "ONLY when the user explicitly asks about filing a grievance, grievance forms, "
        "or challenging an employer denial or contract violation"
    )
    lookup_prompt = get_persona_prompt("Lookup")
    assert "Facilitate the filing process" not in lookup_prompt
    assert "grievance documentation" not in lookup_prompt
    assert "In Lookup mode, do NOT suggest filing a grievance" in lookup_prompt
    assert lookup_prompt.count(expected_clause) == 3
    for form_name in (
        "/public/docs/forms/Grievance_-_0_-_Instructions.pdf",
        "/public/docs/forms/Grievance_-_A_-_Grievor_Case.pdf",
        "/public/docs/forms/Grievance_-_B_-_Notify_Designates.pdf",
        "/public/docs/forms/Grievance_-_C_-_Steward_Case.pdf",
    ):
        assert form_name in lookup_prompt

    grieve_prompt = get_persona_prompt("Grieve")
    assert "suggest a strategic grievance path" in grieve_prompt
    assert "In Lookup mode, do NOT suggest filing a grievance" in grieve_prompt


def test_query_requests_grievance_forms_and_reference_link_filtering(monkeypatch, tmp_path):
    """Lookup queries omit forms/ reference links unless the user explicitly asks about grievance forms or filing."""
    import services.llm as llm_service

    assert llm_service.query_requests_grievance_forms("What are my dental benefits?") is False
    assert llm_service.query_requests_grievance_forms("What is the unsafe work refusal procedure?") is False
    assert llm_service.query_requests_grievance_forms("How do I submit an unsafe work refusal report?") is False
    assert llm_service.query_requests_grievance_forms("What does contract violation mean?") is False
    assert llm_service.query_requests_grievance_forms("How do I file a grievance?") is True
    assert llm_service.query_requests_grievance_forms("Where are the grievance forms?") is True
    assert llm_service.query_requests_grievance_forms("How can I challenge an employer denial?") is True
    assert llm_service.query_requests_grievance_forms("How can I challenge my employer's denial of dental coverage?") is True
    assert llm_service.query_requests_grievance_forms("How can I challenge my employer’s denial of dental coverage?") is True
    assert llm_service.query_requests_grievance_forms("How can I challenge my employer's refusal to cover dental treatment?") is True
    assert llm_service.query_requests_grievance_forms("How do I contest a contract violation?") is True

    benefits_md = tmp_path / "data" / "03_resources" / "BC_Bargaining_Unit_Health_and_Dental_Benefits.md"
    forms_md = tmp_path / "data" / "forms" / "BCGEU_Grievance_Form_Guide.md"
    benefits_md.parent.mkdir(parents=True)
    forms_md.parent.mkdir(parents=True)
    benefits_md.write_text("# Benefits", encoding="utf-8")
    forms_md.write_text("# Forms", encoding="utf-8")

    public_docs = tmp_path / "public" / "docs"
    (public_docs / "forms").mkdir(parents=True)
    (public_docs / "BC_Bargaining_Unit_Health_and_Dental_Benefits.md").write_text("# Benefits", encoding="utf-8")
    forms_public = public_docs / "forms" / "BCGEU_Grievance_Form_Guide.md"
    forms_public.write_text("# Forms", encoding="utf-8")

    monkeypatch.setattr(llm_service, "PUBLIC_DOCS_DIR", public_docs)
    active_main = llm_service._get_active_main()
    if active_main:
        monkeypatch.setattr(active_main, "PUBLIC_DOCS_DIR", public_docs, raising=False)

    path_map = {
        "BC Bargaining Unit Health and Dental Benefits": benefits_md,
        "BCGEU Grievance Form Guide": forms_public,
    }
    snippets = [
        {"source": "BC Bargaining Unit Health and Dental Benefits", "text": "Dental"},
        {"source": "BCGEU Grievance Form Guide", "text": "Form guide"},
    ]

    filtered = llm_service.build_reference_links(snippets, source_path_map=path_map, include_grievance_forms=False)
    assert filtered == [
        "- [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md)"
    ]

    unfiltered = llm_service.build_reference_links(snippets, source_path_map=path_map)
    assert unfiltered == [
        "- [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md)",
        "- [BCGEU Grievance Form Guide](/public/docs/forms/BCGEU_Grievance_Form_Guide.md)",
    ]


_KNOWN_SOURCES = {
    "BC Human Rights Code",
    "BCGEU 20th Main Agreement",
    "BCGEU 20th Main Agreement Wage Scales",
    "BC Labour Relations Code",
    "BC Short Term Illness and Injury Plan",
    "Gov BC Standards of Conduct",
}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # The Standards of Conduct goes to the model with every question, but is not cited here.
        (
            "STIIP pays 75% [BC Short Term Illness and Injury Plan, Top-up pay; BCGEU 20th Main Agreement, 25.3(b)].",
            {"BC Short Term Illness and Injury Plan", "BCGEU 20th Main Agreement"},
        ),
        ("Under the BCGEU 20th Main Agreement, Article 14 applies.", {"BCGEU 20th Main Agreement"}),
        ("Grid 9 [BCGEU 20th Main Agreement Wage Scales, Grid 9]", {"BCGEU 20th Main Agreement Wage Scales"}),
        ("Gifts are limited [Standards of Conduct, Gifts].", {"Gov BC Standards of Conduct"}),
        (
            '> "as provided in the Labour Relations Code" [BCGEU 20th Main Agreement, 8.2]',
            {"BCGEU 20th Main Agreement"},
        ),
        # Clause 1.7 of the agreement names the Human Rights Code in full.
        (
            '"any of the prohibited grounds contained in the BC Human Rights Code" [BCGEU 20th Main Agreement, 1.7]',
            {"BCGEU 20th Main Agreement"},
        ),
        (
            "> prohibited grounds contained in the BC Human Rights Code [BCGEU 20th Main Agreement, 1.7]",
            {"BCGEU 20th Main Agreement"},
        ),
        (
            '"undue hardship" [BC Human Rights Code, 13; BCGEU 20th Main Agreement, 1.7]',
            {"BC Human Rights Code", "BCGEU 20th Main Agreement"},
        ),
        # Statutes link to each other, and a quote can carry the link.
        (
            '> "under the [Labour Relations Code](/civix/document/id/96244_01)" [BC Human Rights Code, 25]',
            {"BC Human Rights Code"},
        ),
        ("See [BC Human Rights Code](/public/docs/BC_Human_Rights_Code.md).", {"BC Human Rights Code"}),
        ("Step 1 is due in 30 days [bcgeu 20th main agreement, 8.3].", {"BCGEU 20th Main Agreement"}),
        ("I can only help with workplace questions.", set()),
    ],
)
def test_find_cited_sources(answer, expected):
    import services.llm as llm_service

    assert llm_service._find_cited_sources(answer, _KNOWN_SOURCES) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("persona", "query", "expect_form_ref"),
    [
        ("Lookup", "What are my dental benefits?", False),
        ("Lookup", "How do I file a grievance?", True),
        ("Grieve", "What are my dental benefits?", True),
    ],
)
async def test_on_message_filters_form_reference_links_by_mode_and_intent(
    monkeypatch, tmp_path, persona, query, expect_form_ref
):
    """on_message omits forms/ Reference Documents for general Lookup queries while keeping them for grievance/Grieve mode."""
    import services.llm as llm_service

    benefits_md = tmp_path / "data" / "03_resources" / "BC_Bargaining_Unit_Health_and_Dental_Benefits.md"
    forms_md = tmp_path / "data" / "forms" / "BCGEU_Grievance_Form_Guide.md"
    benefits_md.parent.mkdir(parents=True)
    forms_md.parent.mkdir(parents=True)
    benefits_md.write_text("# Benefits", encoding="utf-8")
    forms_md.write_text("# Forms", encoding="utf-8")

    public_docs = tmp_path / "public" / "docs"
    (public_docs / "forms").mkdir(parents=True)
    (public_docs / "BC_Bargaining_Unit_Health_and_Dental_Benefits.md").write_text("# Benefits", encoding="utf-8")
    (public_docs / "forms" / "BCGEU_Grievance_Form_Guide.md").write_text("# Forms", encoding="utf-8")

    conduct_md = tmp_path / "data" / "01_primary" / "Gov_BC_Standards_of_Conduct.md"
    conduct_md.parent.mkdir(parents=True)
    conduct_md.write_text("# Conduct", encoding="utf-8")
    (public_docs / "Gov_BC_Standards_of_Conduct.md").write_text("# Conduct", encoding="utf-8")

    path_map = {
        "BC Bargaining Unit Health and Dental Benefits": benefits_md,
        "BCGEU Grievance Form Guide": forms_md,
        "Gov BC Standards of Conduct": conduct_md,
    }
    monkeypatch.setattr(app, "PUBLIC_DOCS_DIR", public_docs, raising=False)
    monkeypatch.setattr(llm_service, "PUBLIC_DOCS_DIR", public_docs)
    monkeypatch.setattr(app, "_source_path_map", path_map, raising=False)
    monkeypatch.setattr(llm_service, "_source_path_map", path_map)
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(
        app,
        "get_rag_context",
        AsyncMock(
            return_value=(
                [query],
                "ctx",
                [
                    {"source": "BC Bargaining Unit Health and Dental Benefits", "text": "Dental"},
                    {"source": "BCGEU Grievance Form Guide", "text": "Form guide"},
                    {"source": "Gov BC Standards of Conduct", "text": ""},  # sent with every question
                ],
            )
        ),
    )

    async def mock_stream(*args, **kwargs):
        yield "Dental coverage summary [BC Bargaining Unit Health and Dental Benefits, Dental]."

    monkeypatch.setattr(app, "rag_review_stream", mock_stream)
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    session_store = {"persona": persona, "history": []}
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))

    streamed = []
    mock_msg = MagicMock()
    mock_msg.send = AsyncMock()
    mock_msg.stream_token = AsyncMock(side_effect=lambda tok: streamed.append(tok))
    mock_msg.update = AsyncMock()
    mock_msg.actions = []
    mock_msg.content = ""
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=mock_msg))

    await app.on_message(MagicMock(content=query))

    rendered = "".join(streamed).split("Reference Documents", 1)[1]
    assert "Gov BC Standards of Conduct" not in rendered
    assert "BC Bargaining Unit Health and Dental Benefits" in rendered
    assert ("BCGEU Grievance Form Guide" in rendered) is expect_form_ref


