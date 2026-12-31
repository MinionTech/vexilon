"""Tests for Grievance Builder draft failure handling in on_message."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
from services.grievance_builder import (
    WIZARD_SESSION_KEY,
    WIZARD_STEPS,
    process_wizard_message,
    wizard_state_after_failed_draft,
)


def _sample_facts() -> dict[str, str]:
    return {
        "issue_summary": "Denied vacation",
        "incident_date": "2026-03-01",
        "articles": "Article 27",
        "management_response": "skip",
        "witnesses_evidence": "skip",
        "remedy": "Make whole",
    }


@pytest.mark.asyncio
async def test_on_message_preserves_wizard_facts_when_draft_stream_fails(monkeypatch):
    """Failed draft generation must not clear collected wizard facts."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    facts = _sample_facts()

    async def mock_error_stream(*args, **kwargs):
        yield app.HIGH_TRAFFIC_MESSAGE

    monkeypatch.setattr(app, "rag_review_stream", mock_error_stream)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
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

    saved = session_store[WIZARD_SESSION_KEY]
    assert saved["facts"] == facts
    assert saved.get("pending_draft") is True
    assert saved.get("active") is True


@pytest.mark.asyncio
async def test_on_message_clears_wizard_facts_after_successful_draft(monkeypatch):
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    monkeypatch.setattr(
        "chainlit.File",
        lambda name, content, mime, display: MagicMock(name=name, content=content, mime=mime),
    )

    facts = _sample_facts()

    async def mock_ok_stream(*args, **kwargs):
        yield (
            "### 📝 Draft Statement of Grievance\n"
            "The Union grieves that management violated Article 27 without just cause.\n\n"
            "### 🛡️ Rebuttal of Management Claims\n"
            "Management lacks progressive discipline.\n\n"
            "### 🛠️ Redress Sought\nMake whole.\n"
        )

    monkeypatch.setattr(app, "rag_review_stream", mock_ok_stream)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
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

    saved = session_store[WIZARD_SESSION_KEY]
    assert saved.get("facts") == {}
    assert saved.get("pending_draft") is False


@pytest.mark.asyncio
async def test_on_message_preserves_wizard_when_draft_is_only_reference_links(monkeypatch):
    """Reference links alone must not count as a successful draft."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [{"source": "Doc"}])))
    monkeypatch.setattr(app, "build_reference_links", lambda snippets, **kwargs: ["- [Doc](/doc)"])
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    facts = _sample_facts()

    async def mock_empty_stream(*args, **kwargs):
        if False:
            yield ""

    monkeypatch.setattr(app, "rag_review_stream", mock_empty_stream)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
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

    saved = session_store[WIZARD_SESSION_KEY]
    assert saved["facts"] == facts
    assert saved.get("pending_draft") is True


@pytest.mark.asyncio
async def test_pending_draft_does_not_hijack_freeform_question(monkeypatch):
    """While pending draft, normal questions use freeform Grieve, not auto-retry."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    facts = _sample_facts()
    seen_messages: list[str] = []

    async def mock_stream(message, history, persona, **kwargs):
        seen_messages.append(message)
        assert kwargs.get("grieve_draft") is False
        yield "Article 8 governs the grievance procedure."

    monkeypatch.setattr(app, "rag_review_stream", mock_stream)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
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
    msg.content = "What is Article 8?"
    msg.elements = []
    await app.on_message(msg)
    await asyncio.sleep(0.01)

    assert seen_messages == ["What is Article 8?"]
    assert session_store[WIZARD_SESSION_KEY]["facts"] == facts


@pytest.mark.asyncio
async def test_draft_analysis_variant_counts_as_successful(monkeypatch):
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    monkeypatch.setattr(
        "chainlit.File",
        lambda name, content, mime, display: MagicMock(name=name, content=content, mime=mime),
    )

    facts = _sample_facts()

    async def mock_stream(*args, **kwargs):
        yield (
            "### 📝 Draft Statement of Grievance\n"
            "The Union grieves that management violated Article 8 without just cause.\n\n"
            "### ⚖️ Doctrinal Logic Audit\nApplied Millhaven factors.\n"
        )

    monkeypatch.setattr(app, "rag_review_stream", mock_stream)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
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

    assert session_store[WIZARD_SESSION_KEY].get("facts") == {}


def test_wizard_state_after_failed_draft():
    facts = _sample_facts()
    state = wizard_state_after_failed_draft(facts)
    assert state["facts"] == facts
    assert state["pending_draft"] is True
    assert state["active"] is True


def test_exit_wizard_clears_pending_draft():
    state = wizard_state_after_failed_draft(_sample_facts())
    state, turn = process_wizard_message("exit wizard", state)
    assert turn.handled
    assert state.get("pending_draft") is False
    assert state.get("active") is False


@pytest.mark.asyncio
async def test_review_confirm_triggers_draft_and_preserves_facts_on_failure(monkeypatch):
    """Confirming on review screen triggers draft generation and preserves facts on failure."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    async def mock_error_stream(*args, **kwargs):
        yield app.HIGH_TRAFFIC_MESSAGE

    monkeypatch.setattr(app, "rag_review_stream", mock_error_stream)

    facts = _sample_facts()
    session_store = {
        "persona": "Lookup",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
            "pending_draft": False,
            "reviewing": True,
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

    saved = session_store[WIZARD_SESSION_KEY]
    assert saved["facts"] == facts
    assert saved["pending_draft"] is True
    assert saved["active"] is True


def test_case_builder_prompt_contains_draft_quality_and_grounding_rules(monkeypatch):
    monkeypatch.setattr("services.prompts._case_builder_instructions_cache", None)
    prompt = app.get_case_builder_instructions()
    lower = prompt.lower()
    assert "partial draft for steward and staff representative review, not ready to file" in lower
    assert "[ungrounded — needs steward input]" in lower
    assert "articles considered" in lower
    assert "none applies" in lower
    assert "missing or uncertain elements" in lower
    assert "thin-facts partial draft" in lower


@pytest.mark.asyncio
async def test_rag_review_stream_grieve_draft_injects_skipped_article_and_thin_fact_guidance(monkeypatch):
    captured_systems: list[str] = []

    async def mock_chat_stream(model, messages, system=None, max_tokens=2048):
        captured_systems.append(system or "")
        yield "### 📝 Draft Statement of Grievance\nDraft body."

    monkeypatch.setattr(app, "unified_chat_stream", mock_chat_stream)
    monkeypatch.setattr("services.llm.unified_chat_stream", mock_chat_stream)

    thin_facts = {
        "issue_summary": "Suspended 3 days",
        "incident_date": "2026-03-01",
        "articles": "skip",
        "management_response": "skip",
        "witnesses_evidence": "skip",
        "remedy": "Rescind suspension",
    }

    chunks = []
    async for chunk in app.rag_review_stream(
        "Grievance Builder",
        [],
        persona_mode="Grieve",
        context="<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n10.1 Just cause required.",
        queries=["suspension just cause"],
        grieve_draft=True,
        wizard_facts=thin_facts,
    ):
        chunks.append(chunk)

    assert len(captured_systems) == 1
    sys_prompt = captured_systems[0]
    assert "Contract Articles Skipped at Intake" in sys_prompt
    assert "Article 10" in sys_prompt
    assert "Thin-Facts Checkpoint Triggered" in sys_prompt
    assert app.THIN_FACTS_DRAFT_LABEL in sys_prompt


@pytest.mark.asyncio
async def test_on_message_annotates_thin_facts_skipped_articles_and_ungrounded_claims(monkeypatch):
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    context_text = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["just cause"], context_text, [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    captured_files: list[tuple[str, bytes]] = []

    def _capture_file(name, content, mime, display):
        captured_files.append((name, content))
        return MagicMock(name=name, content=content, mime=mime)

    monkeypatch.setattr("chainlit.File", _capture_file)

    facts = {
        "issue_summary": "Disciplined unfairly",
        "incident_date": "2026-03-01",
        "articles": "skip",
        "management_response": "skip",
        "witnesses_evidence": "skip",
        "remedy": "Remove discipline",
    }

    async def mock_draft_stream(*args, **kwargs):
        assert kwargs.get("wizard_facts") == facts
        yield (
            "### 📝 Draft Statement of Grievance\n"
            'Under Article 10.1, "No employee shall be disciplined or discharged except for just cause."\n'
            "Management also violated unnamed local practice by giving no written notice.\n\n"
            "### 🛡️ Rebuttal of Management Claims\n"
            "No management response was provided at intake; no management claims to rebut yet.\n\n"
            "### 🛠️ Redress Sought\nRemove discipline.\n"
        )

    monkeypatch.setattr(app, "rag_review_stream", mock_draft_stream)

    session_store = {
        "persona": "Lookup",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
            "pending_draft": False,
            "reviewing": True,
        },
    }
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))

    mock_msg_instance = MagicMock()
    mock_msg_instance.send = AsyncMock()
    streamed_tokens: list[str] = []

    async def _append_token(token: str) -> None:
        streamed_tokens.append(token)
        mock_msg_instance.content += token

    mock_msg_instance.stream_token = AsyncMock(side_effect=_append_token)
    mock_msg_instance.update = AsyncMock()
    mock_msg_instance.actions = []
    mock_msg_instance.content = ""
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=mock_msg_instance))

    msg = MagicMock()
    msg.content = "confirm"
    msg.elements = []
    await app.on_message(msg)
    await asyncio.sleep(0.01)

    # Provisional review banner must be streamed before the first draft token.
    assert streamed_tokens[0].startswith("> **DRAFT STATUS:**")
    assert app.THIN_FACTS_DRAFT_LABEL in streamed_tokens[0]
    assert "### 📝 Draft Statement of Grievance" in streamed_tokens[1]

    rendered = mock_msg_instance.content
    assert app.THIN_FACTS_DRAFT_LABEL in rendered
    assert app.DRAFT_REVIEW_LABEL in rendered
    assert "Thin-Facts Checkpoint — Missing or Incomplete Facts:" in rendered
    assert "Articles Considered" in rendered
    assert 'Under Article 10.1, "No employee shall be disciplined or discharged except for just cause." [UNGROUNDED' not in rendered
    assert f"no written notice. {app.UNGROUNDED_CLAIM_FLAG}" in rendered
    assert "Doctrinal Logic Audit" in rendered
    assert "William Scott Test" in rendered
    assert "Missing or Uncertain Elements" in rendered
    assert "not ready to file" in rendered.lower()
    # PDF notice must appear exactly once (not duplicated by stream_token after out.content = accumulated).
    assert rendered.count("Draft grievance forms (editable PDFs") == 1
    # Form A Details of Grievance must NOT contain grounding review flags or status banners.
    import pymupdf
    from services.grievance_forms import FILENAME_FORM_A

    form_a_bytes = next(content for name, content in captured_files if name == FILENAME_FORM_A)
    doc = pymupdf.open(stream=form_a_bytes, filetype="pdf")
    form_a_values = {
        w.field_name: w.field_value
        for page in doc
        for w in (page.widgets() or [])
        if w.field_name
    }
    doc.close()
    assert app.UNGROUNDED_CLAIM_FLAG not in form_a_values["Details of Grievance"]
    assert "DRAFT STATUS" not in form_a_values["Details of Grievance"]
    assert "No employee shall be disciplined" in form_a_values["Details of Grievance"]
    assert session_store[WIZARD_SESSION_KEY]["facts"] == {}


@pytest.mark.asyncio
async def test_on_message_whitespace_leading_chunk_still_emits_provisional_banner(monkeypatch):
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["q"], "10.1\nNo employee shall be disciplined except for just cause.", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    monkeypatch.setattr(
        "chainlit.File",
        lambda name, content, mime, display: MagicMock(name=name, content=content, mime=mime),
    )

    facts = _sample_facts()

    async def mock_whitespace_then_draft(*args, **kwargs):
        yield "\n  \n"
        yield (
            "### 📝 Draft Statement of Grievance\n"
            'Under Article 10.1, "No employee shall be disciplined except for just cause."\n\n'
            "### 🛠️ Redress Sought\nMake whole.\n"
        )

    monkeypatch.setattr(app, "rag_review_stream", mock_whitespace_then_draft)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
            "pending_draft": True,
        },
    }
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))

    mock_msg_instance = MagicMock()
    mock_msg_instance.send = AsyncMock()
    streamed_tokens: list[str] = []

    async def _append_token(token: str) -> None:
        streamed_tokens.append(token)
        mock_msg_instance.content += token

    mock_msg_instance.stream_token = AsyncMock(side_effect=_append_token)
    mock_msg_instance.update = AsyncMock()
    mock_msg_instance.actions = []
    mock_msg_instance.content = ""
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=mock_msg_instance))

    msg = MagicMock()
    msg.content = "retry draft"
    msg.elements = []
    await app.on_message(msg)
    await asyncio.sleep(0.01)

    assert streamed_tokens[0] == "\n  \n"
    assert streamed_tokens[1].startswith("> **DRAFT STATUS:**")
    assert "### 📝 Draft Statement of Grievance" in streamed_tokens[2]


@pytest.mark.asyncio
async def test_on_message_midstream_failure_after_partial_prose_keeps_incomplete_warning(monkeypatch):
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["q"], "ctx", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    facts = _sample_facts()
    expected_facts = dict(facts)

    async def mock_partial_then_error(*args, **kwargs):
        yield "### 📝 Draft Statement of Grievance\nManagement violated Article 27 during scheduling. "
        yield app.HIGH_TRAFFIC_MESSAGE

    monkeypatch.setattr(app, "rag_review_stream", mock_partial_then_error)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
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

    assert "Incomplete draft" in mock_msg_instance.content
    assert app.DRAFT_REVIEW_LABEL in mock_msg_instance.content
    assert session_store[WIZARD_SESSION_KEY]["facts"] == expected_facts
    assert session_store[WIZARD_SESSION_KEY]["pending_draft"] is True


@pytest.mark.asyncio
async def test_rag_review_stream_preserves_empty_context_without_requerying(monkeypatch):
    get_ctx_mock = AsyncMock(return_value=(["condensed"], "DIFFERENT SECOND CONTEXT", []))
    monkeypatch.setattr(app, "get_rag_context", get_ctx_mock)
    monkeypatch.setattr("services.llm.get_rag_context", get_ctx_mock)

    captured_systems: list[str] = []

    async def mock_chat_stream(model, messages, system=None, max_tokens=2048):
        captured_systems.append(system or "")
        yield "Draft text"

    monkeypatch.setattr(app, "unified_chat_stream", mock_chat_stream)
    monkeypatch.setattr("services.llm.unified_chat_stream", mock_chat_stream)

    chunks = []
    async for chunk in app.rag_review_stream(
        "Draft grievance",
        [{"role": "user", "content": "prior turn"}],
        persona_mode="Grieve",
        context="",
        queries=[],
        grieve_draft=True,
    ):
        chunks.append(chunk)

    get_ctx_mock.assert_not_called()
    assert "DIFFERENT SECOND CONTEXT" not in captured_systems[0]


@pytest.mark.asyncio
async def test_on_message_heading_only_draft_skips_audit_and_preserves_facts(monkeypatch):
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["query"], "ctx", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    facts = _sample_facts()
    expected_facts = dict(facts)
    audit_spy = MagicMock(wraps=app.audit_and_annotate_grieve_draft)
    monkeypatch.setattr(app, "audit_and_annotate_grieve_draft", audit_spy)

    async def mock_heading_only(*args, **kwargs):
        yield "### 📝 Draft Statement of Grievance\n\n### 🛠️ Redress Sought\n"

    monkeypatch.setattr(app, "rag_review_stream", mock_heading_only)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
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

    saved = session_store[WIZARD_SESSION_KEY]
    audit_spy.assert_not_called()
    assert saved["facts"] == expected_facts
    assert saved["pending_draft"] is True
    assert saved["active"] is True


@pytest.mark.asyncio
async def test_on_message_midstream_wizard_change_uses_snapshot_and_preserves_new_state(monkeypatch):
    """Concurrent restart/exit during streaming must not mix PDF facts or clobber new wizard state."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    context_text = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["just cause"], context_text, [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    monkeypatch.setattr(
        "chainlit.File",
        lambda name, content, mime, display: MagicMock(name=name, content=content, mime=mime),
    )

    facts = {
        "issue_summary": "Original intake summary about 3-day suspension without just cause",
        "incident_date": "2026-03-01",
        "articles": "Article 10.1",
        "management_response": "Claimed insubordination",
        "witnesses_evidence": "Steward notes",
        "remedy": "Rescind original suspension",
    }
    expected_original_facts = dict(facts)
    restarted_state = {
        "active": True,
        "step": 1,
        "facts": {"issue_summary": "New restarted grievance intake"},
        "pending_draft": False,
    }

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
            "pending_draft": True,
        },
    }
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))

    captured_pdf_facts: list[dict[str, str]] = []
    orig_builder = app.build_filled_grievance_downloads_with_notice

    def _spy_builder(passed_facts, rag_analysis=""):
        captured_pdf_facts.append(dict(passed_facts))
        return orig_builder(passed_facts, rag_analysis=rag_analysis)

    monkeypatch.setattr(app, "build_filled_grievance_downloads_with_notice", _spy_builder)

    async def mock_stream_with_concurrent_restart(*args, **kwargs):
        yield (
            "### 📝 Draft Statement of Grievance\n"
            'Article 10.1 states: "No employee shall be disciplined or discharged except for just cause."\n\n'
            "### 🛠️ Redress Sought\nRescind original suspension.\n"
        )
        # Simulate user typing 'restart' and entering Step 1 in another turn while stream runs.
        session_store[WIZARD_SESSION_KEY] = restarted_state

    monkeypatch.setattr(app, "rag_review_stream", mock_stream_with_concurrent_restart)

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

    assert captured_pdf_facts == [expected_original_facts]
    assert session_store[WIZARD_SESSION_KEY] == restarted_state


@pytest.mark.asyncio
async def test_on_message_strips_model_emitted_ungrounded_markers_from_pdf_input(monkeypatch):
    """Model-emitted [UNGROUNDED — needs steward input] markers must be stripped from Form A PDF input."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    context_text = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["just cause"], context_text, [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    captured_files: list[tuple[str, bytes]] = []

    def _capture_file(name, content, mime, display):
        captured_files.append((name, content))
        return MagicMock(name=name, content=content, mime=mime)

    monkeypatch.setattr("chainlit.File", _capture_file)

    facts = _sample_facts()

    async def mock_stream_with_model_marker(*args, **kwargs):
        yield (
            "### 📝 Draft Statement of Grievance\n"
            'Article 10.1 states: "No employee shall be disciplined or discharged except for just cause."\n'
            "Management also violated unwritten shift guidelines. [UNGROUNDED — needs steward input] (not in context)\n\n"
            "### 🛠️ Redress Sought\nMake whole.\n"
        )

    monkeypatch.setattr(app, "rag_review_stream", mock_stream_with_model_marker)

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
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

    assert app.UNGROUNDED_CLAIM_FLAG in mock_msg_instance.content

    import pymupdf
    from services.grievance_forms import FILENAME_FORM_A

    form_a_bytes = next(content for name, content in captured_files if name == FILENAME_FORM_A)
    doc = pymupdf.open(stream=form_a_bytes, filetype="pdf")
    form_a_values = {
        w.field_name: w.field_value
        for page in doc
        for w in (page.widgets() or [])
        if w.field_name
    }
    doc.close()
    details = form_a_values["Details of Grievance"]
    assert "unwritten shift guidelines." in details
    assert "[UNGROUNDED" not in details
    assert "(not in context)" not in details


@pytest.mark.asyncio
async def test_on_message_retry_snapshot_taken_before_first_await(monkeypatch):
    """Snapshot taken before await out.send() prevents mid-await restart from mixing facts or clearing new wizard."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    context_text = (
        "<<< SOURCE: BCGEU_20th_Main_Agreement | Page: 28 >>>\n"
        "10.1 Burden of Proof\n"
        "No employee shall be disciplined or discharged except for just cause."
    )
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["just cause"], context_text, [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    monkeypatch.setattr(
        "chainlit.File",
        lambda name, content, mime, display: MagicMock(name=name, content=content, mime=mime),
    )

    facts = {
        "issue_summary": "Original 3-day suspension grievance without just cause",
        "incident_date": "2026-03-01",
        "articles": "Article 10.1",
        "management_response": "Claimed insubordination",
        "witnesses_evidence": "Steward notes",
        "remedy": "Rescind original suspension",
    }
    expected_original_facts = dict(facts)
    restarted_state = {"active": True, "step": 0, "facts": {}, "pending_draft": False}

    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
            "pending_draft": True,
        },
    }
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))

    captured_pdf_facts: list[dict[str, str]] = []
    orig_builder = app.build_filled_grievance_downloads_with_notice

    def _spy_builder(passed_facts, rag_analysis=""):
        captured_pdf_facts.append(dict(passed_facts))
        return orig_builder(passed_facts, rag_analysis=rag_analysis)

    monkeypatch.setattr(app, "build_filled_grievance_downloads_with_notice", _spy_builder)

    async def mock_stream(*args, **kwargs):
        assert kwargs.get("wizard_facts") == expected_original_facts
        yield (
            "### 📝 Draft Statement of Grievance\n"
            'Article 10.1 states: "No employee shall be disciplined or discharged except for just cause."\n\n'
            "### 🛠️ Redress Sought\nRescind original suspension.\n"
        )

    monkeypatch.setattr(app, "rag_review_stream", mock_stream)

    mock_msg_instance = MagicMock()

    async def _send_with_concurrent_restart():
        session_store[WIZARD_SESSION_KEY] = restarted_state

    mock_msg_instance.send = AsyncMock(side_effect=_send_with_concurrent_restart)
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

    assert captured_pdf_facts == [expected_original_facts]
    assert session_store[WIZARD_SESSION_KEY] == restarted_state


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["stream_error", "pdf_error"])
async def test_on_message_failure_paths_with_newer_wizard_omit_retry_help(monkeypatch, failure_mode):
    """When a newer wizard overwrote the session, failed stream or PDF build must not offer stale retry help."""
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda s: (s, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["q"], "10.1\nJust cause required.", [])))
    monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    facts = _sample_facts()
    newer_wizard = {"active": True, "step": 1, "facts": {"issue_summary": "Brand new issue"}, "pending_draft": False}
    session_store = {
        "persona": "Grieve",
        "history": [],
        WIZARD_SESSION_KEY: {
            "active": True,
            "step": len(WIZARD_STEPS),
            "facts": facts,
            "pending_draft": True,
        },
    }
    monkeypatch.setattr("chainlit.user_session.set", lambda k, v: session_store.__setitem__(k, v))
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session_store.get(k, default))

    async def mock_stream(*args, **kwargs):
        if failure_mode == "stream_error":
            session_store[WIZARD_SESSION_KEY] = newer_wizard
            yield app.HIGH_TRAFFIC_MESSAGE
        else:
            yield (
                "### 📝 Draft Statement of Grievance\n"
                "The Union grieves that management violated Article 27 without just cause.\n\n"
                "### 🛠️ Redress Sought\nMake whole.\n"
            )
            session_store[WIZARD_SESSION_KEY] = newer_wizard

    monkeypatch.setattr(app, "rag_review_stream", mock_stream)

    if failure_mode == "pdf_error":
        monkeypatch.setattr(
            app,
            "build_filled_grievance_downloads_with_notice",
            MagicMock(side_effect=RuntimeError("PDF broken")),
        )

    sent_system_messages: list[str] = []
    mock_out_instance = MagicMock()
    mock_out_instance.send = AsyncMock()
    mock_out_instance.stream_token = AsyncMock()
    mock_out_instance.update = AsyncMock()
    mock_out_instance.actions = []
    mock_out_instance.content = ""

    def _message_factory(content="", author=None, **kwargs):
        if author == "System":
            sys_msg = MagicMock()

            async def _record_send():
                sent_system_messages.append(content)

            sys_msg.send = AsyncMock(side_effect=_record_send)
            return sys_msg
        return mock_out_instance

    monkeypatch.setattr("chainlit.Message", _message_factory)

    msg = MagicMock()
    msg.content = "retry draft"
    msg.elements = []
    await app.on_message(msg)
    await asyncio.sleep(0.01)

    assert session_store[WIZARD_SESSION_KEY] == newer_wizard
    assert all("retry draft" not in m.lower() and "facts are saved" not in m.lower() for m in sent_system_messages)
    assert "retry draft" not in mock_out_instance.content.lower()
    assert "facts are saved" not in mock_out_instance.content.lower()
