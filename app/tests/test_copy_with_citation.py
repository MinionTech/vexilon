"""Tests for Lookup copy-with-citation and absence of per-answer footers."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
import services.llm as llm_service


@pytest.mark.asyncio
async def test_on_message_lookup_has_no_freshness_or_disclaimer_footer(
    monkeypatch, tmp_path
):
    """Lookup answers must not append Source Freshness, verify, or privacy footers."""
    data_dir = tmp_path / "data"
    primary_dir = data_dir / "01_primary"
    primary_dir.mkdir(parents=True)
    agreement_md = primary_dir / "BCGEU_20th_Main_Agreement.md"
    agreement_md.write_text("# Agreement", encoding="utf-8")

    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    (public_docs / "BCGEU_20th_Main_Agreement.md").write_text("# Agreement", encoding="utf-8")

    path_map = {"BCGEU 20th Main Agreement": agreement_md}
    monkeypatch.setattr(app, "DATA_DIR", data_dir, raising=False)
    monkeypatch.setattr(llm_service, "DATA_DIR", data_dir)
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
                ["overtime"],
                "ctx",
                [{"source": "BCGEU 20th Main Agreement", "text": "Overtime quote"}],
            )
        ),
    )

    async def mock_stream(*args, **kwargs):
        yield 'Summary.\n\n> "Overtime quote" [BCGEU 20th Main Agreement, Article 16]'

    verify_mock = AsyncMock()
    monkeypatch.setattr(app, "rag_review_stream", mock_stream)
    monkeypatch.setattr(app, "trigger_verification_task", verify_mock)
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)

    session_store = {"persona": "Lookup", "history": []}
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

    await app.on_message(MagicMock(content="How does overtime work?"))

    rendered = "".join(streamed)
    assert "Summary." in rendered
    assert '[BCGEU 20th Main Agreement, Article 16]' in rendered
    assert "Source Freshness" not in rendered
    assert "Ingested:" not in rendered
    assert "Upstream last-modified:" not in rendered
    assert "informational only" not in rendered.lower()
    assert "ai makes mistakes" not in rendered.lower()
    assert "do not paste" not in rendered.lower()
    assert not hasattr(llm_service, "build_source_freshness_footer")


def test_copy_with_citation_ui_script_present():
    """public/index.js defines the Copy with citation button and extraction logic."""
    js_path = Path(__file__).resolve().parent.parent / "public" / "index.js"
    js_text = js_path.read_text(encoding="utf-8")
    assert "setupCopyCitationButtons" in js_text
    assert "extractAnswerWithCitation" in js_text
    assert "Copy with citation" in js_text
    assert "source freshness" not in js_text.lower()
