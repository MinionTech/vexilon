"""
tests/test_verify_response.py — Unit tests for verification bot

Tests verify the verify_response() function behavior.
"""

import asyncio
from unittest.mock import MagicMock, patch, AsyncMock
import openai
import pytest

import main as app

@pytest.fixture(autouse=True)
def enable_verify(monkeypatch):
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)

@pytest.fixture
def mock_llm_client():
    """Create a mock OpenAI-compatible client."""
    mock_client = MagicMock()
    
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="ALL_CLAIMS_VERIFIED"))]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)
    
    return mock_client

async def test_verify_response_disabled_when_flag_off(monkeypatch):
    """When VERIFY_ENABLED is False, verify_response returns empty string."""
    monkeypatch.setattr(app, "VERIFY_ENABLED", False)

    result = await app.verify_response("Some response", "Some context")
    assert result == ""

async def test_verify_response_calls_llm_client(monkeypatch):
    """verify_response should call LLM client API with the response and context."""
    mock_client = MagicMock()

    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="ALL_CLAIMS_VERIFIED"))]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)

    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    result = await app.verify_response("The response", "The context")

    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert "The response" in call_kwargs["messages"][1]["content"]
    assert "The context" in call_kwargs["messages"][1]["content"]

async def test_verify_response_returns_verification_text(
    monkeypatch, mock_llm_client
):
    """verify_response returns the text from the verification model response."""
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_llm_client)

    result = await app.verify_response("Response", "Context")

    assert result == "ALL_CLAIMS_VERIFIED"

async def test_verify_response_handles_api_error(monkeypatch):
    """verify_response should handle API errors gracefully."""
    mock_client = MagicMock()

    async def _raising_create(*args, **kwargs):
        raise openai.APIStatusError(
            message="API error",
            response=MagicMock(status_code=500),
            body={"type": "error"},
        )

    mock_client.chat.completions.create = _raising_create
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    result = await app.verify_response("Response", "Context")

    assert "Verification unavailable" in result

async def test_verify_response_filters_static_form_disputed_lines(monkeypatch):
    """verify_response should filter out false-alarm DISPUTED lines for explicit static form URLs."""
    mock_client = MagicMock()

    disputed_text = (
        "- DISPUTED: To file a grievance, official forms are available at /public/docs/forms/Grievance_-_0_-_Instructions.pdf — "
        "the provided source text makes no mention of official forms or download links."
    )
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content=disputed_text))]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)

    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    result = await app.verify_response("Response with form links", "Context without form text")

    assert result == "ALL_CLAIMS_VERIFIED"

async def test_verify_response_preserves_mixed_disputed_contract_claims(monkeypatch):
    """verify_response must preserve genuine contract dispute lines even if form URL disputes are present."""
    mock_client = MagicMock()

    mixed_text = (
        "- DISPUTED: Form download link /public/docs/forms/Grievance_-_A_-_Grievor_Case.pdf is not in contract text\n"
        "- DISPUTED: Employee is entitled to 60 days of bereavement leave — Article 20.1 specifies 3 days."
    )
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content=mixed_text))]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)

    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    result = await app.verify_response("Mixed response", "Mixed context")

    assert "60 days of bereavement leave" in result
    assert "/public/docs/forms/" not in result

async def test_rag_stream_yields_context(monkeypatch):
    """rag_stream should yield context alongside text chunks."""
    fake_chunks = [
        {"text": "Article 1 content.", "page": 5, "chunk_index": 0},
    ]

    fake_index = MagicMock()
    monkeypatch.setattr(app, "_index", fake_index)
    monkeypatch.setattr(app, "_chunks", fake_chunks)

    def mock_search_batch(*a, **kw):
        return [fake_chunks]

    monkeypatch.setattr(app, "search_index_batch", mock_search_batch)

    async def _mock_openai_stream(*args, **kwargs):
        if kwargs.get("stream"):
            async def _gen():
                chunk = MagicMock()
                chunk.choices = [MagicMock(delta=MagicMock(content="Hello"))]
                yield chunk
            return _gen()
        return MagicMock()

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=_mock_openai_stream)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    yielded_contexts = []
    async for chunk, ctx in app.rag_stream("Question", []):
        if ctx:
            yielded_contexts.append(ctx)

    assert len(yielded_contexts) == 1
    assert "Article 1 content" in yielded_contexts[0]
    assert "Page: 5" in yielded_contexts[0]

async def test_unified_chat_create_retries_transient_429(monkeypatch):
    """unified_chat_create should retry on transient 429 errors and succeed on subsequent attempt."""
    monkeypatch.setattr(app, "LLM_RETRY_BASE_DELAY", 0.0001)

    mock_client = MagicMock()
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="Retried success"))]

    calls = 0

    async def _flakey_create(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise openai.RateLimitError(
                message="queue_exceeded",
                response=MagicMock(status_code=429),
                body={"type": "too_many_requests_error", "code": "queue_exceeded"},
            )
        return mock_completion

    mock_client.chat.completions.create = AsyncMock(side_effect=_flakey_create)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    result = await app.unified_chat_create("test-model", [{"role": "user", "content": "hi"}])
    assert result == "Retried success"
    assert calls == 2

async def test_unified_chat_create_exhausts_retries_on_persistent_429(monkeypatch):
    """unified_chat_create should raise RateLimitError after exhausting all retries."""
    monkeypatch.setattr(app, "LLM_RETRY_BASE_DELAY", 0.0001)

    mock_client = MagicMock()

    async def _failing_create(*args, **kwargs):
        raise openai.RateLimitError(
            message="queue_exceeded",
            response=MagicMock(status_code=429),
            body={"type": "too_many_requests_error", "code": "queue_exceeded"},
        )

    mock_client.chat.completions.create = AsyncMock(side_effect=_failing_create)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    with pytest.raises(openai.RateLimitError):
        await app.unified_chat_create("test-model", [{"role": "user", "content": "hi"}])

    # Initial try + 3 retries = 4 attempts total
    assert mock_client.chat.completions.create.call_count == app.LLM_MAX_RETRIES + 1

async def test_verify_response_transient_429_sanitized_message(monkeypatch):
    """verify_response returns a clean high-traffic notice instead of raw dict on 429."""
    monkeypatch.setattr(app, "LLM_RETRY_BASE_DELAY", 0.0001)

    mock_client = MagicMock()

    async def _failing_create(*args, **kwargs):
        raise openai.RateLimitError(
            message="Error code: 429 - {'message': 'We are experiencing high traffic', 'code': 'queue_exceeded'}",
            response=MagicMock(status_code=429),
            body={"code": "queue_exceeded"},
        )

    mock_client.chat.completions.create = AsyncMock(side_effect=_failing_create)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    result = await app.verify_response("Response", "Context")
    assert result == "⚠️ Verification unavailable due to high traffic."
    assert "queue_exceeded" not in result
    assert "Error code: 429" not in result

def test_is_transient_llm_error():
    """Verify various 429 and queue_exceeded representations are recognized as transient."""
    rate_limit_err = openai.RateLimitError(
        message="rate limit",
        response=MagicMock(status_code=429),
        body=None,
    )
    assert app.is_transient_llm_error(rate_limit_err) is True

    status_err_429 = openai.APIStatusError(
        message="Too many requests",
        response=MagicMock(status_code=429),
        body={"type": "too_many_requests_error", "code": "queue_exceeded"},
    )
    assert app.is_transient_llm_error(status_err_429) is True

    runtime_queue_err = RuntimeError("Upstream returned 429 queue_exceeded")
    assert app.is_transient_llm_error(runtime_queue_err) is True

    word_boundary_429 = RuntimeError("HTTP 429 Too Many Requests")
    assert app.is_transient_llm_error(word_boundary_429) is True

    context_len_err = RuntimeError("maximum context length is 1429999 tokens")
    assert app.is_transient_llm_error(context_len_err) is False

    unrelated_err = ValueError("Invalid argument")
    assert app.is_transient_llm_error(unrelated_err) is False

@pytest.mark.asyncio
async def test_on_message_skips_verification_on_error_message(monkeypatch):
    """on_message must not schedule verification when the assistant response is a high-traffic or error message."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))

    async def mock_error_stream(*args, **kwargs):
        yield app.HIGH_TRAFFIC_MESSAGE

    monkeypatch.setattr(app, "rag_review_stream", mock_error_stream)
    session_store = {}
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    mock_msg_instance = MagicMock()
    mock_msg_instance.send = AsyncMock()
    mock_msg_instance.stream_token = AsyncMock()
    mock_msg_instance.update = AsyncMock()
    mock_msg_instance.actions = []
    mock_msg_instance.content = ""
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=mock_msg_instance))

    mock_verify = AsyncMock(return_value="ALL_CLAIMS_VERIFIED")
    monkeypatch.setattr(app, "verify_response", mock_verify)

    msg = MagicMock()
    msg.content = "What is the policy?"
    msg.elements = []
    await app.on_message(msg)

    # Allow any background tasks to run if they were scheduled
    await asyncio.sleep(0.01)

    mock_verify.assert_not_called()

@pytest.mark.asyncio
async def test_on_message_runs_verification_on_normal_response(monkeypatch):
    """on_message should schedule verification when assistant response is valid substantive text."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))

    async def mock_valid_stream(*args, **kwargs):
        yield "According to Article 1.2, stewards have rights."

    monkeypatch.setattr(app, "rag_review_stream", mock_valid_stream)
    session_store = {}
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    mock_msg_instance = MagicMock()
    mock_msg_instance.send = AsyncMock()
    mock_msg_instance.stream_token = AsyncMock()
    mock_msg_instance.update = AsyncMock()
    mock_msg_instance.actions = []
    mock_msg_instance.content = ""
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=mock_msg_instance))

    mock_verify = AsyncMock(return_value="ALL_CLAIMS_VERIFIED")
    monkeypatch.setattr(app, "verify_response", mock_verify)

    msg = MagicMock()
    msg.content = "What is the policy?"
    msg.elements = []
    await app.on_message(msg)

    # Allow scheduled verification background task to run
    await asyncio.sleep(0.01)

    mock_verify.assert_called_once()

@pytest.mark.asyncio
async def test_on_message_skips_verification_on_midstream_error(monkeypatch):
    """on_message must not schedule verification when an error occurs mid-stream after partial output."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))

    async def mock_midstream_error(*args, **kwargs):
        yield "Article 1.2 provides "
        yield app.HIGH_TRAFFIC_MESSAGE

    monkeypatch.setattr(app, "rag_review_stream", mock_midstream_error)
    session_store = {}
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    mock_msg_instance = MagicMock()
    mock_msg_instance.send = AsyncMock()
    mock_msg_instance.stream_token = AsyncMock()
    mock_msg_instance.update = AsyncMock()
    mock_msg_instance.actions = []
    mock_msg_instance.content = ""
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=mock_msg_instance))

    mock_verify = AsyncMock(return_value="ALL_CLAIMS_VERIFIED")
    monkeypatch.setattr(app, "verify_response", mock_verify)

    msg = MagicMock()
    msg.content = "What is the policy?"
    msg.elements = []
    await app.on_message(msg)

    await asyncio.sleep(0.01)
    mock_verify.assert_not_called()


def _detailed_facts() -> dict[str, str]:
    return {
        "issue_summary": (
            "Supervisor issued a 3-day disciplinary suspension on March 1 without investigating "
            "or allowing a shop steward to attend the meeting."
        ),
        "incident_date": "2026-03-01",
        "articles": "Article 10.1, Article 10.8",
        "management_response": "Manager claimed insubordination at Step 1.",
        "witnesses_evidence": "Shop steward notes and suspension notice letter.",
        "remedy": "Rescind the 3-day suspension, clear personnel file, and make member whole.",
    }


def test_audit_grieve_draft_accepts_grounded_claims_and_flags_ungrounded():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause.\n\n"
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 30 >>>\n"
        "10.8 Right to Have Steward Present\n"
        "An employee shall have the right to have their steward present at any discussion with supervisory personnel."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'The Union grieves that management violated Article 10.1, which provides: "No employee shall be disciplined or discharged except for just cause."\n'
        "Management also violated Article 10.9 by failing to give 14 days advance written notice.\n\n"
        "### 🛡️ Rebuttal of Management Claims\n"
        "Management alleges insubordination, however Article 10.8 protects representation.\n"
        '> "An employee shall have the right to have their steward present at any discussion with supervisory personnel."\n'
        "— BCGEU 20th Main Agreement, Article 10.8, p. 30\n"
        'Management also claims policy allows unilateral suspension because "management has unlimited power to suspend without pay."\n\n'
        "### 🛠️ Redress Sought\n- Make whole."
    )

    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())

    assert app.DRAFT_REVIEW_LABEL in audited
    assert "thin-facts" not in audited.lower()
    # Grounded claims must not be tagged ungrounded.
    assert 'Article 10.1, which provides: "No employee shall be disciplined or discharged except for just cause." [UNGROUNDED' not in audited
    assert "protects representation. [UNGROUNDED" not in audited
    # Ungrounded and misquoted claims must be flagged with UNGROUNDED_CLAIM_FLAG verbatim.
    assert f"14 days advance written notice. {app.UNGROUNDED_CLAIM_FLAG}" in audited
    assert "unlimited power to suspend without pay." in audited
    assert f"{app.UNGROUNDED_CLAIM_FLAG} (quoted text not found verbatim in retrieved context)" in audited


def test_audit_grieve_draft_flags_quote_without_article_citation():
    context = "10.1 Burden of Proof\nNo employee shall be disciplined or discharged except for just cause."
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'The employer acted improperly because "No employee shall be disciplined or discharged except for just cause."\n\n'
        "### 🛠️ Redress Sought\n- Make whole."
    )

    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert f"{app.UNGROUNDED_CLAIM_FLAG} (missing article/section citation alongside quote)" in audited


def test_audit_grieve_draft_skips_double_flagging_and_clean_meta_notes():
    facts = _detailed_facts()
    facts["management_response"] = "skip"
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "Management breached Article 10 without just cause. [UNGROUNDED — needs steward input]\n\n"
        "### 🛡️ Rebuttal of Management Claims\n"
        "No management response was provided at intake; no management claims to rebut yet.\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )

    audited = app.audit_and_annotate_grieve_draft(draft, "unrelated context", facts)
    # 1 pre-marked claim + 1 mention in the Grounding Audit banner line (no duplicate flag on the claim).
    assert audited.count("[UNGROUNDED") == 2
    assert "Grounding Audit:** 1 material claim(s)" in audited
    assert "no management claims to rebut yet. [UNGROUNDED" not in audited


def test_audit_grieve_draft_skipped_articles_rationale():
    facts = _detailed_facts()
    facts["articles"] = "skip"
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves the 3-day suspension imposed without representation.\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )

    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", facts)
    assert "Articles Considered" in audited
    assert "Article 10" in audited
    assert "unconfirmed" in audited.lower()


def test_audit_grieve_draft_populates_empty_articles_considered_heading():
    facts = _detailed_facts()
    facts["articles"] = "skip"
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves the 3-day suspension imposed without representation.\n\n"
        "**Articles Considered:**\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )

    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", facts)
    assert audited.lower().count("articles considered") == 1
    assert "Article 10" in audited
    assert "unconfirmed" in audited.lower()


def test_audit_grieve_draft_doctrinal_logic_audit_elements_and_missing():
    facts = _detailed_facts()
    draft_missing_elements = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves that management disciplined the member.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "The William Scott Test applies here.\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )

    audited = app.audit_and_annotate_grieve_draft(draft_missing_elements, "ctx", facts)
    assert "William Scott Test" in audited
    assert "Fact-to-Element Mapping" in audited
    assert "Missing or Uncertain Elements" in audited

    # Straightforward non-doctrinal issue explicitly gets "None applies" when no test applies.
    entitlement_facts = {
        "issue_summary": "Payroll miscalculated regular biweekly paycheque and omitted approved meal allowance.",
        "incident_date": "2026-03-01",
        "articles": "Article 27",
        "management_response": "Payroll said error would wait until next month.",
        "witnesses_evidence": "Pay stub from March 1 and travel expense form.",
        "remedy": "Pay owed wages and meal allowance immediately.",
    }
    entitlement_draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves unpaid wages and meal allowance.\n\n"
        "### 🛠️ Redress Sought\n- Pay owed amounts."
    )
    audited_none = app.audit_and_annotate_grieve_draft(entitlement_draft, "ctx", entitlement_facts)
    assert "Doctrinal Logic Audit" in audited_none
    assert "None applies" in audited_none
    assert "Missing or Uncertain Elements" in audited_none


def test_audit_grieve_draft_preserves_complete_doctrinal_audit_without_duplication():
    facts = _detailed_facts()
    complete_draft = (
        "### 📝 Draft Statement of Grievance\n"
        'The Union grieves under Article 10.1: "No employee shall be disciplined or discharged except for just cause."\n\n'
        "### ⚖️ Doctrinal Logic Audit\n"
        "- **Applicable Test:** William Scott Test\n"
        "- **Fact-to-Element Mapping:**\n"
        "  - Question 1 (Just cause): Disputed based on intake summary.\n"
        "  - Question 2 (Excessive penalty): Uncertain pending service record.\n"
        "  - Question 3 (Alternative measure): What alternative measure is just and equitable (rescind or substitute written warning)?\n"
        "- **Missing or Uncertain Elements:** Length of service and prior disciplinary record.\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    context = "10.1 Burden of Proof\nNo employee shall be disciplined or discharged except for just cause."
    audited = app.audit_and_annotate_grieve_draft(complete_draft, context, facts)
    assert audited.count("**Applicable Test:**") == 1
    assert audited.count("**Fact-to-Element Mapping:**") == 1
    assert audited.count("**Missing or Uncertain Elements:**") == 1
    assert "Question 1 (Just cause)" in audited
    assert "Question 2 (Excessive penalty)" in audited
    assert "Question 3 (Alternative measure)" in audited


def test_assess_grieve_facts_completeness_thin_vs_detailed():
    thin = app.assess_grieve_facts_completeness(
        {
            "issue_summary": "Denied vacation",
            "incident_date": "recently",
            "articles": "skip",
            "management_response": "skip",
            "witnesses_evidence": "skip",
            "remedy": "Make whole",
        }
    )
    assert thin["is_thin"] is True
    assert thin["articles_skipped"] is True
    assert any("brief" in item.lower() for item in thin["missing_facts"])
    assert any("calendar date" in item.lower() for item in thin["missing_facts"])
    assert any("management" in item.lower() for item in thin["missing_facts"])

    detailed = app.assess_grieve_facts_completeness(_detailed_facts())
    assert detailed["is_thin"] is False
    assert detailed["missing_facts"] == []
    assert detailed["articles_skipped"] is False


def test_assess_and_audit_articles_skip_only_with_detailed_facts_is_thin():
    facts = _detailed_facts()
    facts["articles"] = "skip"
    assessment = app.assess_grieve_facts_completeness(facts)
    assert assessment["is_thin"] is True
    assert assessment["articles_skipped"] is True

    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves the 3-day disciplinary suspension.\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", facts)
    assert app.THIN_FACTS_DRAFT_LABEL in audited
    assert "Thin-Facts Checkpoint — Missing or Incomplete Facts:" in audited
    assert "Confirmed collective agreement article(s)" in audited


def test_audit_grieve_draft_thin_facts_label_and_missing_list():
    thin_facts = {
        "issue_summary": "Denied vacation",
        "incident_date": "2026-03-01",
        "articles": "skip",
        "management_response": "skip",
        "witnesses_evidence": "skip",
        "remedy": "Make whole",
    }
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves that management denied vacation leave.\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", thin_facts)
    assert app.THIN_FACTS_DRAFT_LABEL in audited
    assert app.DRAFT_REVIEW_LABEL in audited
    assert "Thin-Facts Checkpoint — Missing or Incomplete Facts:" in audited
    assert "Management's Step 1" in audited
    assert "Witness names, documents" in audited


def test_audit_grieve_draft_splits_ungrounded_sentence_after_quoted_sentence():
    context = "10.1 Burden of Proof\nNo employee shall be disciplined or discharged except for just cause."
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Article 10.1 states: "No employee shall be disciplined or discharged except for just cause." '
        "Management also violated Article 12.3 by failing to post the schedule.\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert 'except for just cause." [UNGROUNDED' not in audited
    assert f"failing to post the schedule. {app.UNGROUNDED_CLAIM_FLAG}" in audited


def test_audit_grieve_draft_keeps_trailing_bracket_citation_with_quoted_sentence():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        '"No employee shall be disciplined or discharged except for just cause." [Main Agreement, Article 10.1] '
        "Management also failed to issue progressive discipline.\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert '[Main Agreement, Article 10.1] [UNGROUNDED' not in audited
    assert f"failed to issue progressive discipline. {app.UNGROUNDED_CLAIM_FLAG}" in audited


def test_audit_grieve_draft_ellipsis_short_and_reordered_fragments_flagged():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 12 >>>\n"
        "Article 14.2\n"
        "The employer must provide written notice before changing shift schedules."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Article 14.2 says "The employer must provide written notice ... never" when changing schedules.\n'
        'Article 14.2 also says "changing shift schedules ... The employer must provide".\n'
        'Article 14.2 properly says "The employer must provide ... changing shift schedules."\n\n'
        "### 🛠️ Redress Sought\n- Restore schedule."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    lines = audited.splitlines()
    assert any("... never" in ln and app.UNGROUNDED_CLAIM_FLAG in ln for ln in lines)
    assert any("changing shift schedules ... The employer must provide" in ln and app.UNGROUNDED_CLAIM_FLAG in ln for ln in lines)
    assert any("The employer must provide ... changing shift schedules." in ln and app.UNGROUNDED_CLAIM_FLAG not in ln for ln in lines)


def test_audit_grieve_draft_mixed_real_and_fabricated_quote_flagged():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Article 10.1 states "No employee shall be disciplined or discharged except for just cause." '
        'and also requires "fourteen days advance written approval from the union."\n\n'
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert f'"fourteen days advance written approval from the union." {app.UNGROUNDED_CLAIM_FLAG}' in audited
    assert 'just cause." [UNGROUNDED' not in audited


def test_audit_grieve_draft_mismatched_article_citation_flagged():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause.\n\n"
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 30 >>>\n"
        "10.8 Right to Have Steward Present\n"
        "An employee shall have the right to have their steward present."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Under Article 10.8, "No employee shall be disciplined or discharged except for just cause."\n'
        'Under Article 99.9, "No employee shall be disciplined or discharged except for just cause."\n\n'
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    # 2 flagged claims + 1 mention in the Grounding Audit banner line.
    assert audited.count(app.UNGROUNDED_CLAIM_FLAG) == 3
    assert audited.count("does not match the cited article/section in retrieved context") == 2


def test_audit_grieve_draft_audits_short_and_bold_claims_and_multisegment_ungrounded_lines():
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "Discipline was unjustified.\n"
        "**Management violated Article 10.1 by suspending the member without cause.**\n"
        "Claim one failed [UNGROUNDED — needs steward input]. Overtime was also denied without pay.\n\n"
        "### 🛡️ Rebuttal of Management Claims\n"
        "Discipline was discriminatory.\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", _detailed_facts())
    assert f"Discipline was unjustified. {app.UNGROUNDED_CLAIM_FLAG}" in audited
    assert f"**Management violated Article 10.1 by suspending the member without cause.** {app.UNGROUNDED_CLAIM_FLAG}" in audited
    assert f"Overtime was also denied without pay. {app.UNGROUNDED_CLAIM_FLAG}" in audited
    assert f"Discipline was discriminatory. {app.UNGROUNDED_CLAIM_FLAG}" in audited
    # 5 claim flags (1 pre-existing + 4 added) + 1 mention in the Grounding Audit banner line.
    assert audited.count(app.UNGROUNDED_CLAIM_FLAG) == 6


def test_audit_grieve_draft_preserves_explicit_millhaven_and_kvp_and_none_applies_and_uses_intake_facts():
    # 1. Explicit Millhaven preserved even when "just cause" appears in audit/facts.
    millhaven_draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves off-duty social media discipline.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "Millhaven Nexus Audit applies; employer failed to prove just cause.\n\n"
        "### 🛠️ Redress Sought\n- Rescind discipline."
    )
    audited_millhaven = app.audit_and_annotate_grieve_draft(millhaven_draft, "ctx", _detailed_facts())
    assert "Actual or potential harm to employer's reputation" in audited_millhaven
    assert "Question 1" not in audited_millhaven

    # 2. Explicit "None applies" mentioning test names is preserved without triggering William Scott.
    none_draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves miscalculated vacation pay.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "- **Applicable Test:** None applies (William Scott and KVP do not apply).\n"
        "- **Fact-to-Element Mapping:** Pure Article 18 pay calculation dispute.\n"
        "- **Missing or Uncertain Elements:** Payroll worksheet missing.\n\n"
        "### 🛠️ Redress Sought\n- Pay owed amount."
    )
    audited_none = app.audit_and_annotate_grieve_draft(none_draft, "ctx", _detailed_facts())
    assert "None applies" in audited_none
    assert "William Scott Test" not in audited_none

    # 3. KVP fallback maps prior-notice facts from issue_summary and marks corroboration missing separately.
    kvp_facts = {
        "issue_summary": "Employer enforced a new attendance policy without first communicating it to staff.",
        "incident_date": "2026-03-01",
        "articles": "Article 6",
        "management_response": "Manager cited the new policy.",
        "witnesses_evidence": "skip",
        "remedy": "Rescind warning.",
    }
    kvp_incomplete_audit = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union challenges the new attendance policy.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "- **Applicable Test:** KVP Test\n"
        "- **Missing or Uncertain Elements:** Prior posting records unknown.\n\n"
        "### 🛠️ Redress Sought\n- Rescind warning."
    )
    audited_kvp = app.audit_and_annotate_grieve_draft(kvp_incomplete_audit, "ctx", kvp_facts)
    assert "prior-notice concern" in audited_kvp
    assert "corroborating communication/posting records missing" in audited_kvp

    # 4. Label-only bullets in audit do not bypass mapping completion and do not duplicate headings.
    label_only_audit = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves suspension.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "- **Applicable Test:** William Scott Test\n"
        "- **Fact-to-Element Mapping:**\n"
        "- **Missing or Uncertain Elements:** unknown\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited_labels = app.audit_and_annotate_grieve_draft(label_only_audit, "ctx", _detailed_facts())
    assert audited_labels.count("**Fact-to-Element Mapping:**") == 1
    assert audited_labels.count("**Missing or Uncertain Elements:**") == 1
    assert "1. Has the employee given just cause" in audited_labels


def test_audit_grieve_draft_binds_quote_to_local_citation_not_unrelated_article():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause.\n\n"
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 30 >>>\n"
        "10.8 Right to Have Steward Present\n"
        "An employee shall have the right to have their steward present."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'While Article 10.1 covers discipline, Article 10.8 states: "No employee shall be disciplined or discharged except for just cause."\n'
        'Under Article 10.8, "No employee shall be disciplined or discharged except for just cause." (see also Article 10.1).\n'
        '"No employee shall be disciplined or discharged except for just cause." and Article 10.1 also applies.\n\n'
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    lines = [
        ln
        for ln in audited.splitlines()
        if "No employee shall be disciplined or discharged except for just cause." in ln
    ]
    assert len(lines) == 3
    assert all(app.UNGROUNDED_CLAIM_FLAG in ln for ln in lines)


def test_audit_grieve_draft_prose_ungrounded_word_audited_and_banner_counts_pre_marked():
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "Management called the complaint ungrounded.\n"
        "Claim two lacked evidence [UNGROUNDED — needs steward input] (missing quote).\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", _detailed_facts())
    assert f"Management called the complaint ungrounded. {app.UNGROUNDED_CLAIM_FLAG}" in audited
    # Pre-marked claim must not get a duplicate marker, and banner must count both claims (2).
    assert audited.count(app.UNGROUNDED_CLAIM_FLAG) == 3  # 2 claims + 1 in Grounding Audit banner
    assert "Grounding Audit:** 2 material claim(s)" in audited


def test_audit_grieve_draft_ignores_citations_inside_quotes_and_parses_blockquote_trailing_citation():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 12 >>>\n"
        "Article 14.2\n"
        "The duties described in Article 14.2 are mandatory.\n"
        "The employer must provide written notice before changing shift schedules."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        '"The duties described in Article 14.2 are mandatory."\n'
        "Management violated shift notice rules.\n"
        '> "The employer must provide written notice before changing shift schedules." [Main Agreement, Article 14.2]\n\n'
        "### 🛠️ Redress Sought\n- Restore schedule."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert f'"The duties described in Article 14.2 are mandatory." {app.UNGROUNDED_CLAIM_FLAG}' in audited
    assert "Management violated shift notice rules. [UNGROUNDED" not in audited
    assert '> "The employer must provide written notice before changing shift schedules." [Main Agreement, Article 14.2]' in audited


def test_audit_grieve_draft_splits_skipped_intake_note_from_material_claim():
    facts = _detailed_facts()
    facts["management_response"] = "skip"
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Article 10.1 states: "No employee shall be disciplined or discharged except for just cause."\n\n'
        "### 🛡️ Rebuttal of Management Claims\n"
        "No management response was provided. The employer withheld overtime.\n\n"
        "### 🛠️ Redress Sought\n- Pay overtime."
    )
    context = "10.1 Burden of Proof\nNo employee shall be disciplined or discharged except for just cause."
    audited = app.audit_and_annotate_grieve_draft(draft, context, facts)
    assert f"No management response was provided. {app.UNGROUNDED_CLAIM_FLAG}" not in audited
    assert f"The employer withheld overtime. {app.UNGROUNDED_CLAIM_FLAG}" in audited


def test_audit_grieve_draft_resets_preceding_citation_at_sentence_boundary():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause.\n\n"
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 50 >>>\n"
        "Section 32.14\n"
        "Sample text for section thirty-two point fourteen."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Article 10.1 applies. The employer says "No employee shall be disciplined or discharged except for just cause."\n'
        'Section 32.14. The employer also says "Sample text for section thirty-two point fourteen."\n'
        'Art. 10.1 provides: "No employee shall be disciplined or discharged except for just cause."\n\n'
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert f'The employer says "No employee shall be disciplined or discharged except for just cause." {app.UNGROUNDED_CLAIM_FLAG}' in audited
    assert f'The employer also says "Sample text for section thirty-two point fourteen." {app.UNGROUNDED_CLAIM_FLAG}' in audited
    assert f'Art. 10.1 provides: "No employee shall be disciplined or discharged except for just cause." {app.UNGROUNDED_CLAIM_FLAG}' not in audited
    # Direct check on _extract_quotes_with_local_citations: sentence boundary resets local citation search.
    from services.llm import _extract_quotes_with_local_citations

    assert _extract_quotes_with_local_citations(
        'Article 10.1 applies. The employer says "No employee shall be disciplined or discharged except for just cause."',
        "",
    ) == [("No employee shall be disciplined or discharged except for just cause.", [], False)]
    assert _extract_quotes_with_local_citations(
        'Section 32.14. The employer says "Sample text for section thirty-two point fourteen."',
        "",
    ) == [("Sample text for section thirty-two point fourteen.", [], False)]
    assert _extract_quotes_with_local_citations(
        'Under s. 10, "No employee shall be disciplined or discharged except for just cause."',
        "",
    ) == [("No employee shall be disciplined or discharged except for just cause.", ["10"], False)]
    assert _extract_quotes_with_local_citations(
        'Article 9.1 applies.   Article 10.1 states: "No employee shall be disciplined or discharged except for just cause."',
        "",
    ) == [("No employee shall be disciplined or discharged except for just cause.", ["10.1"], False)]
    assert _extract_quotes_with_local_citations(
        '  Article 9.1 applies.   Article 10.1 states: "No employee shall be disciplined or discharged except for just cause."',
        "",
    ) == [("No employee shall be disciplined or discharged except for just cause.", ["10.1"], False)]


def test_audit_grieve_draft_doctrinal_declaration_only_none_applies_partial_elements_and_empty_missing():
    # 1. KVP Test preserved even when a mapping/note line says "not applicable to this employee".
    kvp_facts = {
        "issue_summary": "Employer enforced a new dress code policy inconsistently across staff.",
        "incident_date": "2026-03-01",
        "articles": "Article 6",
        "management_response": "Manager cited the policy.",
        "witnesses_evidence": "Emails and shift photos.",
        "remedy": "Rescind warning.",
    }
    kvp_note_draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union challenges the rule.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "- **Applicable Test:** KVP Test\n"
        "- **Fact-to-Element Mapping:**\n"
        "  - Criterion 5: Management claimed warning rules are not applicable to this employee.\n"
        "- **Missing or Uncertain Elements:**\n\n"
        "### 🛠️ Redress Sought\n- Rescind warning."
    )
    audited_kvp = app.audit_and_annotate_grieve_draft(kvp_note_draft, "ctx", kvp_facts)
    assert "**Applicable Test:** KVP Test" in audited_kvp
    assert "None applies" not in audited_kvp
    assert "1. Consistency with the collective agreement" in audited_kvp
    assert audited_kvp.count("**Missing or Uncertain Elements:**") == 1
    assert "Consistency with the collective agreement" in audited_kvp.split("**Missing or Uncertain Elements:**", 1)[1]

    # 2. William Scott Test with Q1 & Q2 mapped and Q3 omitted preserves Q1/Q2 and adds Q3.
    ws_partial_draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves suspension.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "- **Applicable Test:** William Scott Test\n"
        "- **Fact-to-Element Mapping:**\n"
        "  - Question 1 (Just cause): Disputed.\n"
        "  - Question 2 (Excessive penalty): Disproportionate for first offense.\n"
        "- **Missing or Uncertain Elements:** Prior service record.\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited_ws = app.audit_and_annotate_grieve_draft(ws_partial_draft, "ctx", _detailed_facts())
    assert "Question 1 (Just cause): Disputed." in audited_ws
    assert "Question 2 (Excessive penalty): Disproportionate" in audited_ws
    assert "3. If excessive, what alternative measure is just and equitable?" in audited_ws
    assert audited_ws.count("**Fact-to-Element Mapping:**") == 1
    assert audited_ws.count("**Missing or Uncertain Elements:**") == 1
    missing_part = audited_ws.split("**Missing or Uncertain Elements:**", 1)[1].split("### 🛠️ Redress Sought", 1)[0]
    assert "Prior service record" in missing_part
    assert "3. If excessive, what alternative measure is just and equitable?" in missing_part
    assert missing_part.count("Prior service record") == 1


def test_audit_grieve_draft_trailing_citation_after_period_multi_quotes_and_consecutive_blockquotes():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause.\n\n"
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 30 >>>\n"
        "10.8 Right to Have Steward Present\n"
        "An employee shall have the right to have their steward present."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'The agreement provides "No employee shall be disciplined or discharged except for just cause". [Article 10.1]\n'
        '"No employee shall be disciplined or discharged except for just cause." [Article 10.1] and "An employee shall have the right to have their steward present." [Article 10.8]\n'
        "Management violated both just cause and representation rights.\n"
        '> "No employee shall be disciplined or discharged except for just cause."\n'
        "— BCGEU 20th Main Agreement, Article 10.1, p. 28\n"
        '> "An employee shall have the right to have their steward present."\n'
        "— BCGEU 20th Main Agreement, Article 10.8, p. 30\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert app.UNGROUNDED_CLAIM_FLAG not in audited


@pytest.mark.asyncio
async def test_trigger_verification_task_notifies_window_on_completion(monkeypatch):
    """trigger_verification_task emits vexilon_verification_done in Chainlit sessions."""
    import services.llm as llm_mod

    sent_messages = []
    monkeypatch.setattr(llm_mod, "has_chainlit_context", lambda: True)
    monkeypatch.setattr(
        "chainlit.send_window_message",
        AsyncMock(side_effect=lambda payload: sent_messages.append(payload)),
    )
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    monkeypatch.setattr(app, "verify_response", AsyncMock(return_value="ALL_CLAIMS_VERIFIED"))

    msg_obj = MagicMock()
    msg_obj.content = "Valid answer."
    msg_obj.update = AsyncMock()
    tasks = set()

    await llm_mod.trigger_verification_task("Valid answer.", "Context", msg_obj, tasks)
    await asyncio.gather(*tasks)

    assert sent_messages == [{"type": "vexilon_verification_done", "status": "verified"}]


@pytest.mark.asyncio
async def test_trigger_verification_task_skips_off_topic_refusals(monkeypatch):
    """Off-topic refusals (scope='out') skip fact-checking so they are not disputed (#1125)."""
    import services.llm as llm_mod

    sent_messages = []
    verify_mock = AsyncMock(return_value='- DISPUTED: I cannot verify "not related to workplace agreements".')
    monkeypatch.setattr(llm_mod, "has_chainlit_context", lambda: True)
    monkeypatch.setattr(
        "chainlit.send_window_message",
        AsyncMock(side_effect=lambda payload: sent_messages.append(payload)),
    )
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    monkeypatch.setattr(app, "verify_response", verify_mock)

    msg_obj = MagicMock()
    msg_obj.content = (
        "This is not related to workplace agreements, labour law or benefits, "
        "so I cannot answer."
    )
    msg_obj.update = AsyncMock()
    tasks = set()

    await llm_mod.trigger_verification_task(msg_obj.content, "Context", msg_obj, tasks, scope="out")
    await asyncio.gather(*tasks)

    verify_mock.assert_not_awaited()
    msg_obj.update.assert_not_awaited()
    assert sent_messages == [{"type": "vexilon_verification_done", "status": "skipped"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["answered", "partial", "not_found", "missing", None])
async def test_trigger_verification_task_runs_for_non_out_scopes(monkeypatch, scope):
    """Only scope='out' skips fact-checking; other scopes still verify."""
    import services.llm as llm_mod

    verify_mock = AsyncMock(return_value="ALL_CLAIMS_VERIFIED")
    monkeypatch.setattr(llm_mod, "has_chainlit_context", lambda: False)
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    monkeypatch.setattr(app, "verify_response", verify_mock)

    msg_obj = MagicMock()
    msg_obj.content = "Answer text."
    msg_obj.update = AsyncMock()
    tasks = set()

    await llm_mod.trigger_verification_task(msg_obj.content, "Context", msg_obj, tasks, scope=scope)
    await asyncio.gather(*tasks)

    verify_mock.assert_awaited_once_with("Answer text.", "Context")


def test_audit_grieve_draft_checks_every_quote_on_single_blockquote_line():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 12 >>>\n"
        "Article 14.2\n"
        "The employer must provide written notice before changing shift schedules."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "Management violated shift notice and consent rules.\n"
        '> "The employer must provide written notice before changing shift schedules." [Article 14.2] '
        'and "the union must sign written consent in advance." [Article 14.2]\n\n'
        "### 🛠️ Redress Sought\n- Restore schedule."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert f"Management violated shift notice and consent rules. {app.UNGROUNDED_CLAIM_FLAG}" in audited
    assert "quoted text not found verbatim in retrieved context" in audited


def test_audit_grieve_draft_splits_underscore_emphasized_sentence_after_quote():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Article 10.1 states: "No employee shall be disciplined or discharged except for just cause." '
        "_Management also withheld overtime._\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert 'just cause." [UNGROUNDED' not in audited
    assert f"_Management also withheld overtime._ {app.UNGROUNDED_CLAIM_FLAG}" in audited


def test_audit_grieve_draft_flags_unsupported_extrapolation_citing_unrelated_quote():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Management owed fourteen days\' notice before suspending the member: "No employee shall be disciplined or discharged except for just cause." [Article 10.1]\n'
        'Supervisor imposed a 3-day suspension without just cause, violating Article 10.1: "No employee shall be disciplined or discharged except for just cause."\n\n'
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    lines = audited.splitlines()
    assert any("fourteen days' notice" in ln and app.UNGROUNDED_CLAIM_FLAG in ln for ln in lines)
    assert any("3-day suspension without just cause" in ln and app.UNGROUNDED_CLAIM_FLAG not in ln for ln in lines)


def test_audit_grieve_draft_collects_blockquote_separated_by_blank_line():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "Management disciplined the member without just cause.\n\n"
        '> "No employee shall be disciplined or discharged except for just cause."\n'
        "— BCGEU 20th Main Agreement, Article 10.1, p. 28\n\n"
        "Management also denied overtime.\n\n"
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert "Management disciplined the member without just cause. [UNGROUNDED" not in audited
    assert f"Management also denied overtime. {app.UNGROUNDED_CLAIM_FLAG}" in audited


def test_audit_grieve_draft_keeps_william_scott_just_cause_incomplete_for_non_conduct_evidence():
    facts = _detailed_facts()
    facts["witnesses_evidence"] = "Payroll stub confirming suspension date."
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves the suspension.\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", facts)
    assert "Payroll stub confirming suspension date." in audited
    missing_section = audited.split("**Missing or Uncertain Elements:**", 1)[1].split("### 🛠️ Redress Sought", 1)[0]
    assert "Has the employee given just cause for some form of discipline?" in missing_section


def test_audit_grieve_draft_recognizes_inline_articles_considered_rationale():
    facts = _detailed_facts()
    facts["articles"] = "skip"
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves the 3-day suspension.\n\n"
        "**Articles Considered:** Article 10 — considered because the member was suspended.\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", facts)
    assert audited.lower().count("articles considered") == 1
    assert "*(unconfirmed; needs steward/Staff Rep review)*" not in audited


def test_audit_grieve_draft_preserves_model_identified_missing_facts_when_not_thin():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    draft = (
        f"> **DRAFT STATUS:** This is a **{app.THIN_FACTS_DRAFT_LABEL}**.\n"
        "> Key intake facts are missing or brief. Supply the missing facts below rather than relying on generic assumptions.\n\n"
        "**Thin-Facts Checkpoint — Missing or Incomplete Facts:**\n"
        "- Specific alleged misconduct cited by management in imposing the suspension.\n\n"
        "### 📝 Draft Statement of Grievance\n"
        'Article 10.1 states: "No employee shall be disciplined or discharged except for just cause."\n\n'
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert app.DRAFT_REVIEW_LABEL in audited
    assert app.THIN_FACTS_DRAFT_LABEL not in audited
    assert "Specific alleged misconduct cited by management in imposing the suspension." in audited
    # Re-running the audit must preserve the item without duplication.
    audited_twice = app.audit_and_annotate_grieve_draft(audited, context, _detailed_facts())
    assert audited_twice.count("Specific alleged misconduct cited by management in imposing the suspension.") == 1


def test_strip_grieve_review_markers_handles_nested_parentheses_and_bare_markers():
    from services.llm import strip_grieve_review_markers

    raw = (
        "Management violated seniority. [UNGROUNDED — needs steward input] (not in context (Article 10.1))\n"
        "Overtime was also denied. [UNGROUNDED — needs steward input]\n"
        "Member note (shop steward present) remains intact."
    )
    cleaned = strip_grieve_review_markers(raw)
    assert cleaned == (
        "Management violated seniority.\n"
        "Overtime was also denied.\n"
        "Member note (shop steward present) remains intact."
    )


def test_audit_grieve_draft_multi_quote_blockquote_detects_claim_citation_conflict():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause.\n\n"
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 30 >>>\n"
        "10.8 Right to Have Steward Present\n"
        "An employee shall have the right to have their steward present."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "Article 11 sets out these rules.\n"
        '> "No employee shall be disciplined or discharged except for just cause." [Article 10.1] '
        'and "An employee shall have the right to have their steward present." [Article 10.8]\n\n'
        "### 🛠️ Redress Sought\n- Make whole."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    assert f"Article 11 sets out these rules. {app.UNGROUNDED_CLAIM_FLAG}" in audited
    assert "conflicting article/section citations bound to quote" in audited


def test_audit_grieve_draft_normalizes_compound_hyphenated_number_words():
    context = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 12 >>>\n"
        "Article 14.2\n"
        "The employer must provide twenty-five days' written notice before changing shift schedules."
    )
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        'Management owed 25 days\' written notice under Article 14.2: "The employer must provide twenty-five days\' written notice before changing shift schedules."\n'
        'Management owed 5 days\' written notice under Article 14.2: "The employer must provide twenty-five days\' written notice before changing shift schedules."\n\n'
        "### 🛠️ Redress Sought\n- Restore schedule."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, context, _detailed_facts())
    lines = audited.splitlines()
    assert any("25 days' written notice" in ln and app.UNGROUNDED_CLAIM_FLAG not in ln for ln in lines)
    assert any("5 days' written notice" in ln and app.UNGROUNDED_CLAIM_FLAG in ln for ln in lines)


def test_audit_grieve_draft_maps_every_expressly_declared_applicable_test():
    facts = {
        "issue_summary": "Employer enforced a new attendance policy without communicating it and suspended the member for 3 days.",
        "incident_date": "2026-03-01",
        "articles": "Article 10",
        "management_response": "Manager cited policy breach.",
        "witnesses_evidence": "Payroll stub confirming suspension date.",
        "remedy": "Rescind suspension and policy.",
    }
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union challenges the suspension and the policy.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "- **Applicable Test:** William Scott Test and KVP Test\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", facts)
    assert "1. Has the employee given just cause for some form of discipline?" in audited
    assert "1. Consistency with the collective agreement" in audited
    assert "6. Consistent enforcement since introduction" in audited
    missing_section = audited.split("**Missing or Uncertain Elements:**", 1)[1].split("### 🛠️ Redress Sought", 1)[0]
    assert "Consistency with the collective agreement" in missing_section
    assert "Has the employee given just cause" in missing_section


def test_audit_grieve_draft_adds_uncertain_mapped_row_to_missing_elements_without_duplication():
    draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves suspension.\n\n"
        "### ⚖️ Doctrinal Logic Audit\n"
        "- **Applicable Test:** William Scott Test\n"
        "- **Fact-to-Element Mapping:**\n"
        "  - Question 1 (Just cause): Disputed; employer burden not met.\n"
        "  - Question 2 (Excessive penalty): Disproportionate for first offense.\n"
        "  - Question 3 (Alternative measure): uncertain; no alternative identified.\n"
        "- **Missing or Uncertain Elements:** Prior service record.\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited = app.audit_and_annotate_grieve_draft(draft, "ctx", _detailed_facts())
    assert audited.count("Question 3 (Alternative measure)") == 1
    assert audited.count("**Missing or Uncertain Elements:**") == 1
    missing_section = audited.split("**Missing or Uncertain Elements:**", 1)[1].split("### 🛠️ Redress Sought", 1)[0]
    assert "Prior service record" in missing_section
    assert "3. If excessive, what alternative measure is just and equitable?" in missing_section


def test_audit_grieve_draft_requires_explanation_on_inline_articles_considered_heading():
    facts = _detailed_facts()
    facts["articles"] = "skip"
    bare_draft = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves the 3-day suspension.\n\n"
        "**Articles Considered:** Article 10\n\n"
        "### 🛠️ Redress Sought\n- Rescind suspension."
    )
    audited = app.audit_and_annotate_grieve_draft(bare_draft, "ctx", facts)
    assert "*(unconfirmed; needs steward/Staff Rep review)*" in audited
    assert audited.lower().count("articles considered") == 1


def test_build_verification_context_includes_ohs_referral_for_ohs_query():
    """OHS queries include matched ohs_safety_referral guidance in verification context."""
    app._test_registry.load(app.TESTS_DIR)
    rag_ctx = "<<< SOURCE: BC OHS Regulation - Part 03 >>>\nSection 3.12 procedure."

    ctx = app.build_verification_context(
        rag_ctx,
        "What is the procedure to refuse unsafe work under section 3.12?",
        ["refuse unsafe work section 3.12"],
    )

    assert "Section 3.12 procedure." in ctx
    assert "<<< SOURCE: Platform Mandatory Guidance — Ohs Safety Referral >>>" in ctx
    assert "1-888-621-7233" in ctx
    assert "Platform Mandatory Guidance" in app.VERIFY_SYSTEM_PROMPT


def test_build_verification_context_includes_wca_referral_for_wca_query():
    """WCA queries include matched wca_claims_referral guidance in verification context."""
    app._test_registry.load(app.TESTS_DIR)
    rag_ctx = "<<< SOURCE: BC Workers Compensation Act >>>\nWCA adjudication excerpt."

    ctx = app.build_verification_context(
        rag_ctx,
        "I had a back injury at work and need to file a WCB claim.",
        ["back injury WCB claim"],
    )

    assert "WCA adjudication excerpt." in ctx
    assert "<<< SOURCE: Platform Mandatory Guidance — Wca Claims Referral >>>" in ctx
    assert "Form 6" in ctx
    assert "90 days" in ctx
    assert "Review Division" in ctx


@pytest.mark.asyncio
async def test_unrelated_query_excludes_referral_guidance_and_preserves_phone_disputes(monkeypatch):
    """Unrelated queries omit OHS/WCA referral guidance so hallucinated phone claims are still disputed."""
    app._test_registry.load(app.TESTS_DIR)
    rag_ctx = "<<< SOURCE: BCGEU 20th Main Agreement >>>\nOvertime and vacation rules."

    ctx = app.build_verification_context(
        rag_ctx,
        "What are my overtime and vacation entitlements?",
        ["overtime vacation entitlements"],
    )

    assert ctx == rag_ctx
    assert "Platform Mandatory Guidance" not in ctx
    assert "1-888-621-7233" not in ctx
    assert "Form 6" not in ctx

    mock_client = MagicMock()
    disputed_report = "- DISPUTED: Claimed Prevention Line 1-888-621-7233 is unsupported by the provided overtime/vacation context."
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content=disputed_report))]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)
    monkeypatch.setattr(app, "get_llm_client", lambda: mock_client)

    result = await app.verify_response(
        "Call WorkSafeBC Prevention Line 1-888-621-7233 for vacation pay.",
        ctx,
    )

    assert "DISPUTED:" in result
    assert "1-888-621-7233" in result
    verifier_user_prompt = mock_client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "Platform Mandatory Guidance" not in verifier_user_prompt


@pytest.mark.asyncio
async def test_on_message_keeps_grieve_audit_context_rag_only_while_augmenting_verifier(monkeypatch):
    """Grievance Builder audit gets RAG-only context while verifier gets matched platform guidance."""
    app._test_registry.load(app.TESTS_DIR)
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(
        app,
        "get_rag_context",
        AsyncMock(return_value=(["unsafe work refusal"], "RAG_ONLY_CTX", [])),
    )
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    monkeypatch.setattr(
        app,
        "build_filled_grievance_downloads_with_notice",
        lambda facts, rag_analysis="": ([], "Forms notice"),
    )

    async def mock_draft_stream(*args, **kwargs):
        yield (
            "### 📝 Draft Statement of Grievance\n"
            "Member exercised right to refuse unsafe work.\n\n"
            "### 🛡️ Rebuttal of Management Claims\n"
            "No management claims provided.\n\n"
            "### 🛠️ Redress Sought\n- Rescind discipline."
        )

    monkeypatch.setattr(app, "rag_review_stream", mock_draft_stream)

    audit_contexts: list[str] = []
    real_audit = app.audit_and_annotate_grieve_draft

    def spy_audit(draft, ctx, facts):
        audit_contexts.append(ctx)
        return real_audit(draft, ctx, facts)

    monkeypatch.setattr(app, "audit_and_annotate_grieve_draft", spy_audit)

    verify_contexts: list[str] = []

    async def spy_verify(response_text, ctx):
        verify_contexts.append(ctx)
        return "ALL_CLAIMS_VERIFIED"

    monkeypatch.setattr(app, "verify_response", spy_verify)

    from services.grievance_builder import WIZARD_SESSION_KEY, WIZARD_STEPS

    session_store = {
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": {
                "issue_summary": "Supervisor disciplined member for unsafe work refusal under OHS.",
                "incident_date": "2026-03-01",
                "articles": "Article 22.4",
                "management_response": "skip",
                "witnesses_evidence": "skip",
                "remedy": "Rescind discipline.",
            },
            "pending_draft": True,
        },
    }
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))

    mock_msg_instance = MagicMock()
    mock_msg_instance.send = AsyncMock()
    mock_msg_instance.stream_token = AsyncMock()
    mock_msg_instance.update = AsyncMock()
    mock_msg_instance.actions = []
    mock_msg_instance.content = ""
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=mock_msg_instance))

    msg = MagicMock()
    msg.content = "retry draft"
    msg.elements = []
    await app.on_message(msg)
    await asyncio.sleep(0.01)

    assert audit_contexts == ["RAG_ONLY_CTX"]
    assert len(verify_contexts) == 1
    assert verify_contexts[0].startswith("RAG_ONLY_CTX")
    assert "<<< SOURCE: Platform Mandatory Guidance — Ohs Safety Referral >>>" in verify_contexts[0]
    assert "1-888-621-7233" in verify_contexts[0]


@pytest.mark.asyncio
async def test_doctrine_matching_checks_message_and_all_queries_when_first_query_is_condensed(monkeypatch):
    """Triggers in message or secondary queries still match when queries[0] is condensed without them."""
    app._test_registry.load(app.TESTS_DIR)
    rag_ctx = "<<< SOURCE: BCGEU 20th Main Agreement >>>\nArticle 22 excerpt."

    # Trigger in user message only (condensed queries[0] drops it).
    ctx_from_msg = app.build_verification_context(
        rag_ctx,
        "Can my supervisor discipline me for refusing unsafe work?",
        ["Article 22 discipline rules"],
    )
    assert "<<< SOURCE: Platform Mandatory Guidance — Ohs Safety Referral >>>" in ctx_from_msg
    assert "1-888-621-7233" in ctx_from_msg

    # Trigger in queries[1] only (message and queries[0] lack it).
    ctx_from_secondary_query = app.build_verification_context(
        rag_ctx,
        "What timelines apply to my appeal?",
        ["appeal filing deadlines", "back injury WCB claim review"],
    )
    assert "<<< SOURCE: Platform Mandatory Guidance — Wca Claims Referral >>>" in ctx_from_secondary_query
    assert "Review Division" in ctx_from_secondary_query

    # rag_review_stream uses the same matching logic across message + all queries.
    captured_systems: list[str] = []

    async def fake_stream(model, messages, system=None, max_tokens=2048):
        captured_systems.append(system or "")
        yield "Ok"

    monkeypatch.setattr(app, "unified_chat_stream", fake_stream)
    chunks = [
        chunk
        async for chunk in app.rag_review_stream(
            "What timelines apply to my appeal?",
            [],
            context=rag_ctx,
            queries=["appeal filing deadlines", "back injury WCB claim review"],
        )
    ]
    assert chunks == ["Ok"]
    assert "WCA CLAIMS REFERRAL" in captured_systems[0]


@pytest.mark.asyncio
async def test_on_message_grieve_confirm_uses_draft_query_for_verification_context(monkeypatch):
    """When wizard review receives 'confirm', verification context matches against draft_query."""
    app._test_registry.load(app.TESTS_DIR)
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(
        app,
        "get_rag_context",
        AsyncMock(return_value=(["Article 22 discipline timeline"], "RAG_ONLY_CTX", [])),
    )
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    monkeypatch.setattr(
        app,
        "build_filled_grievance_downloads_with_notice",
        lambda facts, rag_analysis="": ([], "Forms notice"),
    )

    async def mock_draft_stream(*args, **kwargs):
        yield (
            "### 📝 Draft Statement of Grievance\n"
            "Member exercised right to refuse unsafe work.\n\n"
            "### 🛡️ Rebuttal of Management Claims\n"
            "No management claims provided.\n\n"
            "### 🛠️ Redress Sought\n- Rescind discipline."
        )

    monkeypatch.setattr(app, "rag_review_stream", mock_draft_stream)

    verify_contexts: list[str] = []

    async def spy_verify(response_text, ctx):
        verify_contexts.append(ctx)
        return "ALL_CLAIMS_VERIFIED"

    monkeypatch.setattr(app, "verify_response", spy_verify)

    from services.grievance_builder import WIZARD_SESSION_KEY, WIZARD_STEPS

    session_store = {
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "reviewing": True,
            "facts": {
                "issue_summary": "Supervisor disciplined member for unsafe work refusal.",
                "incident_date": "2026-03-01",
                "articles": "Article 22.4",
                "management_response": "skip",
                "witnesses_evidence": "skip",
                "remedy": "Rescind discipline.",
            },
        },
    }
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))

    mock_msg_instance = MagicMock()
    mock_msg_instance.send = AsyncMock()
    mock_msg_instance.stream_token = AsyncMock()
    mock_msg_instance.update = AsyncMock()
    mock_msg_instance.actions = []
    mock_msg_instance.content = ""
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=mock_msg_instance))

    msg = MagicMock()
    msg.content = "confirm"
    msg.elements = []
    await app.on_message(msg)
    await asyncio.sleep(0.01)

    assert len(verify_contexts) == 1
    assert verify_contexts[0].startswith("RAG_ONLY_CTX")
    assert "<<< SOURCE: Platform Mandatory Guidance — Ohs Safety Referral >>>" in verify_contexts[0]
    assert "1-888-621-7233" in verify_contexts[0]
