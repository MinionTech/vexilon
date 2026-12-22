"""Behavior tests for trigger_session_save() in services.persistence."""

from __future__ import annotations

import datetime
import logging
import re
from unittest.mock import AsyncMock

import pytest

from services import persistence


class _FakeMessage:
    def __init__(self, content: str = "", author: str = "", elements: list | None = None):
        self.content = content
        self.author = author
        self.elements = elements or []
        self.send = AsyncMock()


class _FakeFile:
    def __init__(self, name: str, content: str, display: str, mime: str):
        self.name = name
        self.content = content
        self.display = display
        self.mime = mime


def _wire_chainlit(monkeypatch, session_store: dict, *, allowed: tuple[bool, str] = (True, "")):
    sent: list[_FakeMessage] = []

    def make_msg(**kwargs):
        msg = _FakeMessage(**kwargs)
        sent.append(msg)
        return msg

    monkeypatch.setattr(persistence.cl.user_session, "get", lambda k, default=None: session_store.get(k, default))
    monkeypatch.setattr(persistence.cl, "Message", make_msg)
    monkeypatch.setattr(persistence.cl, "File", _FakeFile)
    monkeypatch.setattr(persistence._rate_limiter, "is_allowed", lambda _cid: allowed)
    return sent


@pytest.mark.asyncio
async def test_trigger_session_save_empty_history_attaches_no_file(monkeypatch):
    sent = _wire_chainlit(monkeypatch, {"history": [], "persona": "Lookup"})

    await persistence.trigger_session_save("client-1")

    assert len(sent) == 1
    assert sent[0].elements == []
    assert sent[0].send.await_count == 1
    assert "download" in sent[0].content.lower()


@pytest.mark.asyncio
async def test_trigger_session_save_rate_limited_short_circuits(monkeypatch):
    history = [{"role": "user", "content": "Hello"}]
    sent = _wire_chainlit(
        monkeypatch,
        {"history": history, "persona": "Lookup"},
        allowed=(False, "Slow down."),
    )
    monkeypatch.setattr(
        persistence,
        "serialize_conversation",
        lambda *_a, **_kw: pytest.fail("serialize_conversation should not run when rate limited"),
    )

    await persistence.trigger_session_save("client-1")

    assert len(sent) == 1
    assert sent[0].content == "Slow down."
    assert sent[0].elements == []
    assert sent[0].send.await_count == 1


@pytest.mark.asyncio
async def test_trigger_session_save_attaches_round_trippable_markdown_file(monkeypatch):
    history = [
        {"role": "user", "content": "What is my overtime rate?"},
        {"role": "assistant", "content": "Double time after two hours."},
    ]
    sent = _wire_chainlit(monkeypatch, {"history": history, "persona": "Grieve"})

    await persistence.trigger_session_save("client-1")

    assert len(sent) == 1
    assert sent[0].send.await_count == 1
    assert len(sent[0].elements) == 1
    export_file = sent[0].elements[0]
    assert re.fullmatch(r"conversation_\d{8}_\d{6}\.md", export_file.name)
    assert export_file.display == "inline"
    assert export_file.mime == "text/markdown"

    parsed_history, persona, saved_at, warnings = persistence.deserialize_conversation(export_file.content)
    assert parsed_history == history
    assert persona == "Grieve"
    assert datetime.datetime.fromisoformat(saved_at).tzinfo is not None
    assert warnings == []


@pytest.mark.asyncio
async def test_trigger_session_save_handles_serialization_error(monkeypatch, caplog):
    history = [{"role": "user", "content": "Hello"}]
    sent = _wire_chainlit(monkeypatch, {"history": history, "persona": "Lookup"})

    def boom(_history, _persona):
        raise RuntimeError("disk full")

    monkeypatch.setattr(persistence, "serialize_conversation", boom)

    with caplog.at_level(logging.ERROR):
        await persistence.trigger_session_save("client-1")

    assert len(sent) == 1
    assert sent[0].elements == []
    assert sent[0].send.await_count == 1
    assert "download" in sent[0].content.lower()
    assert "disk full" not in sent[0].content
    assert "disk full" in caplog.text
