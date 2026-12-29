"""A notice explains a slow start, and never outlives the wait (#1070)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
from services import llm as llm_service


shown: list[str] = []


@pytest.fixture
def events(monkeypatch):
    """What the member sees, in order. The notice is due after 0.05 s."""
    seen: list[str] = []
    shown.clear()

    def message(content="", **_):
        notice = content in (llm_service.SLOW_ANSWER_MESSAGE, llm_service.SLOW_ANSWER_MESSAGE_ARTICLES)
        if notice:
            shown.append(content)
        return MagicMock(
            content=content,
            actions=[],
            send=AsyncMock(side_effect=lambda: seen.append("notice") if notice else None),
            remove=AsyncMock(side_effect=lambda: seen.append("removed")),
            stream_token=AsyncMock(side_effect=seen.append),
            update=AsyncMock(),
        )

    monkeypatch.setattr("chainlit.Message", message)
    monkeypatch.setattr(llm_service, "SLOW_ANSWER_SECONDS", 0.05)
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(llm_service, "has_chainlit_context", lambda: True)
    return seen


@pytest.fixture
def ask(monkeypatch, events):
    """Send a question through the real chat handler, with a stand-in for the model."""

    async def run(stream):
        store = {"persona": "Lookup", "history": []}
        monkeypatch.setattr("chainlit.user_session.set", store.__setitem__)
        monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: store.get(k, default))
        monkeypatch.setattr("chainlit.send_window_message", AsyncMock())
        monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
        monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
        monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["q"], "ctx", [])))
        monkeypatch.setattr(app, "trigger_verification_task", AsyncMock())
        monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
        monkeypatch.setattr(app, "rag_review_stream", stream)
        await app.on_message(MagicMock(content="When must a grievance be filed?"))

    return run


def answer_after(seconds):
    async def stream(*_, **__):
        await asyncio.sleep(seconds)
        yield "Within "
        yield "30 days."

    return stream


@pytest.mark.asyncio
async def test_slow_answer_shows_the_notice_and_removes_it_before_the_first_word(ask, events):
    await ask(answer_after(0.3))
    assert events[:4] == ["notice", "removed", "Within ", "30 days."]
    assert events.count("notice") == events.count("removed") == 1


@pytest.mark.asyncio
async def test_quick_answer_shows_no_notice_even_if_it_takes_long_to_finish(ask, events):
    async def stream(*_, **__):
        yield "Within "
        await asyncio.sleep(0.2)
        yield "30 days."

    await ask(stream)
    assert events[:2] == ["Within ", "30 days."]
    assert "notice" not in events


@pytest.mark.asyncio
async def test_excerpt_mode_shows_no_notice(ask, events, monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", False)
    await ask(answer_after(0.2))
    assert "notice" not in events


@pytest.mark.asyncio
async def test_a_failed_answer_removes_the_notice(ask, events):
    async def stream(*_, **__):
        await asyncio.sleep(0.2)
        raise RuntimeError("provider down")
        yield

    await ask(stream)
    assert events[:2] == ["notice", "removed"]


@pytest.mark.asyncio
async def test_the_stop_button_removes_the_notice(ask, events):
    task = asyncio.create_task(ask(answer_after(5)))
    await asyncio.sleep(0.2)
    assert events == ["notice"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert events == ["notice", "removed"]


@pytest.mark.asyncio
async def test_a_notice_that_cannot_be_shown_or_removed_is_logged_and_does_not_break_the_answer(
    ask, events, monkeypatch, caplog
):
    make = llm_service.cl.Message

    def broken(content="", **kwargs):
        message = make(content=content, **kwargs)
        if content == llm_service.SLOW_ANSWER_MESSAGE:
            message.send.side_effect = message.remove.side_effect = RuntimeError("socket closed")
        return message

    monkeypatch.setattr("chainlit.Message", broken)
    await ask(answer_after(0.2))
    assert events[:2] == ["Within ", "30 days."]
    assert "Failed to show the slow-answer notice" in caplog.text
    assert "Failed to remove the slow-answer notice" in caplog.text


@pytest.mark.asyncio
async def test_stop_during_the_removal_still_removes_the_notice(ask, events, monkeypatch):
    make = llm_service.cl.Message
    removing = asyncio.Event()

    async def remove():
        if not removing.is_set():
            removing.set()
            await asyncio.sleep(5)
        events.append("removed")

    def slow_to_remove(content="", **kwargs):
        message = make(content=content, **kwargs)
        if content == llm_service.SLOW_ANSWER_MESSAGE:
            message.remove.side_effect = remove
        return message

    monkeypatch.setattr("chainlit.Message", slow_to_remove)
    task = asyncio.create_task(ask(answer_after(0.2)))
    await asyncio.wait_for(removing.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert events == ["notice", "removed"]


@pytest.mark.asyncio
async def test_structured_mode_shows_the_notice_and_removes_it_before_the_report(ask, events, monkeypatch):
    async def structured(*_, **__):
        await asyncio.sleep(0.2)
        return MagicMock(scope=None, confidence=None), "Report"

    monkeypatch.setattr(app, "STRUCTURED_RESPONSE_ENABLED", True)
    monkeypatch.setattr(app, "rag_structured_response", structured)
    await ask(answer_after(0))
    assert events[:3] == ["notice", "removed", "Report"]


@pytest.mark.asyncio
@pytest.mark.parametrize("selected, text", [(False, "full agreement"), (True, "relevant articles")])
async def test_the_notice_says_what_is_being_read(ask, monkeypatch, selected, text):
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", selected)
    await ask(answer_after(0.2))
    assert len(shown) == 1 and text in shown[0]
