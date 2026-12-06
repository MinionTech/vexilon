"""Unit tests for Lookup source freshness footer and query condensation."""

from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
import services.llm as llm_service


def test_build_source_freshness_footer_reads_sources_yaml(monkeypatch, tmp_path):
    """Ingested date and upstream last-modified come from sources.yaml; missing dates render as Unknown."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sources.yaml").write_text(
        """
sources:
  - path: app/data/01_primary/BCGEU_20th_Main_Agreement.md
    type: manual
    category: agreement
    last_synced: '2026-11-20'
  - path: app/data/02_statutory/BC_OHS_Regulation_-_Part_01.md
    type: bclaws
    category: statutory
    last_synced: '2026-11-30'
    upstream_last_modified: 'Mon, 30 Nov 2026 00:00:01 GMT'
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(app, "DATA_DIR", data_dir, raising=False)
    monkeypatch.setattr(llm_service, "DATA_DIR", data_dir)
    monkeypatch.setattr(llm_service, "_SOURCE_FRESHNESS_CACHE", None)

    footer = llm_service.build_source_freshness_footer(
        [
            {"source": "BCGEU 20th Main Agreement", "text": "a"},
            {"source": "BC OHS Regulation - Part 01", "text": "b"},
            {"source": "Untracked Guide", "text": "c"},
        ]
    )

    assert "### 🕒 Source Freshness" in footer
    assert (
        "- BCGEU 20th Main Agreement — Ingested: 2026-11-20 | Upstream last-modified: Unknown"
        in footer
    )
    assert (
        "- BC OHS Regulation - Part 01 — Ingested: 2026-11-30 | Upstream last-modified: Mon, 30 Nov 2026 00:00:01 GMT"
        in footer
    )
    assert "- Untracked Guide — Ingested: Unknown | Upstream last-modified: Unknown" in footer


def test_build_source_freshness_footer_empty_snippets():
    """Empty snippets still render explicit Unknown dates rather than inventing dates."""
    footer = llm_service.build_source_freshness_footer([], source_freshness_map={})
    assert footer == "\n\n### 🕒 Source Freshness\n- Ingested: Unknown | Upstream last-modified: Unknown"


def test_format_history_for_condense_strips_source_freshness():
    """Query condensation strips Source Freshness footers alongside Reference Documents."""
    history = [
        {"role": "user", "content": "What are my dental benefits?"},
        {
            "role": "assistant",
            "content": (
                "Dental coverage applies [BC Bargaining Unit Health and Dental Benefits, Coverage].\n\n"
                "### 🕒 Source Freshness\n"
                "- BC Bargaining Unit Health and Dental Benefits — Ingested: 2026-11-20 | Upstream last-modified: Unknown"
            ),
        },
    ]
    condensed = llm_service._format_history_for_condense(history)
    assert "Source Freshness" not in condensed
    assert "2026-11-20" not in condensed
    assert "Dental coverage applies." in condensed


@pytest.mark.asyncio
async def test_on_message_lookup_appends_freshness_footer_and_excludes_from_verification(
    monkeypatch, tmp_path
):
    """Lookup answers append Source Freshness without disclaimers, and verification receives pre-footer text."""
    data_dir = tmp_path / "data"
    primary_dir = data_dir / "01_primary"
    primary_dir.mkdir(parents=True)
    agreement_md = primary_dir / "BCGEU_20th_Main_Agreement.md"
    agreement_md.write_text("# Agreement", encoding="utf-8")
    (data_dir / "sources.yaml").write_text(
        """
sources:
  - path: app/data/01_primary/BCGEU_20th_Main_Agreement.md
    type: manual
    category: agreement
    last_synced: '2026-11-20'
""",
        encoding="utf-8",
    )

    public_docs = tmp_path / "public" / "docs"
    public_docs.mkdir(parents=True)
    (public_docs / "BCGEU_20th_Main_Agreement.md").write_text("# Agreement", encoding="utf-8")

    path_map = {"BCGEU 20th Main Agreement": agreement_md}
    monkeypatch.setattr(app, "DATA_DIR", data_dir, raising=False)
    monkeypatch.setattr(llm_service, "DATA_DIR", data_dir)
    monkeypatch.setattr(llm_service, "_SOURCE_FRESHNESS_CACHE", None)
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
    assert "### 🕒 Source Freshness" in rendered
    assert "Ingested: 2026-11-20 | Upstream last-modified: Unknown" in rendered
    # No per-answer disclaimers
    assert "informational only" not in rendered.lower()
    assert "ai makes mistakes" not in rendered.lower()
    assert "do not paste" not in rendered.lower()

    verified_arg = verify_mock.call_args[0][0]
    assert "Source Freshness" not in verified_arg
