"""The chat says so when the model provider is down.

These run the real OpenAI client against a local server, so the errors are the ones a real outage raises.
"""

import asyncio
import contextlib
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest

import main as app
import services.llm as llm

Handler = Callable[[asyncio.StreamWriter], Awaitable[None]]


def _status(code: int, body: dict | None = None) -> Handler:
    async def handle(writer: asyncio.StreamWriter) -> None:
        payload = json.dumps(body or {"error": {"message": "secret upstream detail"}}).encode()
        writer.write(
            f"HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
            "Connection: close\r\n\r\n".encode()
            + payload
        )
        await writer.drain()

    return handle


def _stream(*events: str) -> Handler:
    """Send these events, then drop the connection without ending the response properly."""

    async def handle(writer: asyncio.StreamWriter) -> None:
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        for event in events:
            data = f"data: {event}\n\n".encode()
            writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        await writer.drain()

    return handle


async def _keep_alives_only(writer: asyncio.StreamWriter) -> None:
    await _stream()(writer)
    for _ in range(50):
        writer.write(b"e\r\n: keep-alive\n\n\r\n")
        await writer.drain()
        await asyncio.sleep(0.1)


def _chunk(choices: list) -> str:
    return json.dumps({"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": choices})


def _repeat(event: str, times: int = 50) -> Handler:
    """Send the same event every 0.1 seconds, then end the response properly."""

    async def handle(writer: asyncio.StreamWriter) -> None:
        await _stream()(writer)
        for data in [f"data: {event}\n\n".encode()] * times + [b"data: [DONE]\n\n"]:
            writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            await writer.drain()
            await asyncio.sleep(0.1)
        writer.write(b"0\r\n\r\n")

    return handle


async def _hang(writer: asyncio.StreamWriter) -> None:
    await asyncio.sleep(5)


def _delta(**delta: str) -> str:
    return _chunk([{"index": 0, "delta": delta, "finish_reason": None}])


_WORDS = _delta(content="Article 8.3 says")


@contextlib.asynccontextmanager
async def _provider(handler: Handler) -> AsyncIterator[openai.AsyncOpenAI]:
    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(ConnectionError, asyncio.IncompleteReadError):
            await reader.readuntil(b"\r\n\r\n")
            await handler(writer)
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    http_client = openai.DefaultAsyncHttpxClient(trust_env=False)
    client = openai.AsyncOpenAI(
        base_url=f"http://127.0.0.1:{port}/v1", api_key="x", max_retries=0, http_client=http_client
    )
    try:
        yield client
    finally:
        await client.close()
        server.close()


async def _answer(monkeypatch, client: openai.AsyncOpenAI) -> str:
    monkeypatch.setattr(app, "get_llm_client", lambda *args: client)
    return "".join([c async for c in app.rag_review_stream("Any question", [], context="ctx", queries=["q"])])


@pytest.mark.parametrize("code", [500, 502, 503, 504])
async def test_server_error_says_the_provider_is_down(monkeypatch, code):
    async with _provider(_status(code)) as client:
        assert await _answer(monkeypatch, client) == app.PROVIDER_DOWN_MESSAGE


async def test_refused_connection_says_the_provider_is_down(monkeypatch):
    async with _provider(_hang) as client:
        pass
    client = openai.AsyncOpenAI(
        base_url=client.base_url, api_key="x", max_retries=0, http_client=openai.DefaultAsyncHttpxClient(trust_env=False)
    )
    assert await _answer(monkeypatch, client) == app.PROVIDER_DOWN_MESSAGE


@pytest.mark.parametrize(
    "handler",
    [_hang, _keep_alives_only, _repeat(_delta(content="")), _repeat(_chunk([]))],
    ids=["silent", "keep-alives", "empty text", "no choices"],
)
async def test_silent_provider_says_the_provider_is_down(monkeypatch, handler):
    monkeypatch.setenv("AGNAV_LLM_PROVIDER", "huggingface")
    monkeypatch.setattr(llm, "LLM_STREAM_TIMEOUT_SECONDS", 0.5)
    async with _provider(handler) as client:
        started = time.monotonic()
        assert await _answer(monkeypatch, client) == app.PROVIDER_DOWN_MESSAGE
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("name", ["content", "reasoning"])
async def test_a_long_answer_or_long_reasoning_is_not_cut_off(monkeypatch, name):
    monkeypatch.setenv("AGNAV_LLM_PROVIDER", "huggingface")
    monkeypatch.setattr(llm, "LLM_STREAM_TIMEOUT_SECONDS", 0.5)
    async with _provider(_repeat(_delta(**{name: "word "}), times=10)) as client:
        monkeypatch.setattr(app, "get_llm_client", lambda *args: client)
        answer = "".join([c async for c in llm.unified_chat_stream("m", [])])
    assert answer == ("word " * 10 if name == "content" else "")


@pytest.mark.parametrize(("provider", "seconds"), [("huggingface", 60.0), ("ollama", 300.0)])
async def test_local_ollama_gets_longer_than_the_hosted_provider(monkeypatch, provider, seconds):
    monkeypatch.setenv("AGNAV_LLM_PROVIDER", provider)
    limits = []

    async def chunks(stream, limit):
        limits.append(limit)
        return
        yield

    create = AsyncMock()
    monkeypatch.setattr(llm, "_chunks_within", chunks)
    monkeypatch.setattr(app, "get_llm_client", lambda *args: MagicMock(chat=MagicMock(completions=MagicMock(create=create))))
    assert [c async for c in llm.unified_chat_stream("m", [])] == []
    assert limits == [seconds] and create.await_args.kwargs["timeout"] == seconds


def test_hosted_client_retries_once_and_ignores_space_around_the_token(monkeypatch):
    monkeypatch.setattr(llm, "_huggingface_client", None)
    monkeypatch.setenv("HF_TOKEN", "token\n")
    client = llm.get_llm_client("huggingface")
    assert client.max_retries == 1
    assert client.api_key == "token"


@pytest.mark.parametrize(
    "events",
    [(_WORDS,), (_WORDS, json.dumps({"error": {"message": "secret upstream detail", "code": 500}}))],
    ids=["connection dropped", "error event"],
)
async def test_failure_partway_keeps_the_words_and_adds_the_message(monkeypatch, events):
    async with _provider(_stream(*events)) as client:
        answer = await _answer(monkeypatch, client)
    assert answer == f"Article 8.3 says\n\n{app.PROVIDER_DOWN_MESSAGE}"
    assert app.is_error_assistant_response(answer)


@pytest.mark.parametrize("code", [400, 401, 404])
async def test_our_own_mistake_is_not_called_an_outage(monkeypatch, code):
    async with _provider(_status(code)) as client:
        assert await _answer(monkeypatch, client) == app.GENERIC_ERROR_MESSAGE


async def test_rate_limit_is_still_high_traffic(monkeypatch):
    monkeypatch.setattr(app, "LLM_MAX_RETRIES", 0)
    async with _provider(_status(429)) as client:
        assert await _answer(monkeypatch, client) == app.HIGH_TRAFFIC_MESSAGE


@pytest.mark.parametrize(
    ("code", "expected"),
    [(400, "GENERIC_ERROR_MESSAGE"), (429, "HIGH_TRAFFIC_MESSAGE"), ("503", "PROVIDER_DOWN_MESSAGE")],
)
async def test_error_event_with_a_status_code_is_read_like_a_status(monkeypatch, code, expected):
    event = json.dumps({"error": {"message": "secret upstream detail", "code": code}})
    async with _provider(_stream(event)) as client:
        assert await _answer(monkeypatch, client) == getattr(app, expected)


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ({"error": {"message": "x", "type": "invalid_request_error", "code": "context_length_exceeded"}}, "GENERIC_ERROR_MESSAGE"),
        ({"error": {"message": "x", "type": "authentication_error", "code": "invalid_api_key"}}, "GENERIC_ERROR_MESSAGE"),
        ({"error": {"message": "x", "http_status_code": 422}}, "GENERIC_ERROR_MESSAGE"),
        ({"error": "Input validation error", "error_type": "validation"}, "GENERIC_ERROR_MESSAGE"),
        ({"error": "429 rate_limit exceeded"}, "HIGH_TRAFFIC_MESSAGE"),
        ({"error": {"message": "x", "type": "server_error"}}, "PROVIDER_DOWN_MESSAGE"),
        ({"error": {"message": "x", "type": "overloaded_error"}}, "PROVIDER_DOWN_MESSAGE"),
    ],
)
async def test_error_event_without_a_numeric_code_is_read_by_its_type(monkeypatch, event, expected):
    async with _provider(_stream(json.dumps(event))) as client:
        assert await _answer(monkeypatch, client) == getattr(app, expected)


async def test_fact_check_hides_other_error_details(monkeypatch):
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    async with _provider(_status(401)) as client:
        monkeypatch.setattr(app, "get_llm_client", lambda *args: client)
        report = await app.verify_response("Article 8.3 gives 30 days.", "ctx")
    assert report == "⚠️ Verification unavailable because of an unexpected error."


async def test_fact_check_says_the_provider_is_down_without_details(monkeypatch):
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    async with _provider(_status(503)) as client:
        monkeypatch.setattr(app, "get_llm_client", lambda *args: client)
        report = await app.verify_response("Article 8.3 gives 30 days.", "ctx")
    assert report == "⚠️ Verification unavailable because of an AI provider outage."


async def test_follow_up_question_reports_the_outage_at_the_first_failed_call(monkeypatch):
    """A follow-up is reworded by the same provider first, so the chat stops there and shows the message."""
    history = [{"role": "user", "content": "Overtime?"}, {"role": "assistant", "content": "Article 16."}]
    session = {"history": history}
    monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: session.get(k, default))
    monkeypatch.setattr("chainlit.user_session.set", session.__setitem__)
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(llm, "IS_DEV", False)
    verify = AsyncMock()
    monkeypatch.setattr(app, "verify_response", verify)
    out = MagicMock(send=AsyncMock(), stream_token=AsyncMock(), update=AsyncMock(), content="")
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=out))
    search = MagicMock()
    monkeypatch.setattr(app, "search_index_batch", search)

    async with _provider(_status(503)) as client:
        monkeypatch.setattr(app, "get_llm_client", lambda *args: client)
        await app.on_message(MagicMock(content="And on Sundays?", elements=[]))

    assert out.content == app.PROVIDER_DOWN_MESSAGE
    search.assert_not_called()
    verify.assert_not_called()


def test_message_links_to_hosted_documents():
    """The message sends members to these files, so they have to exist."""
    links = re.findall(r"\((/public/[^)]+)\)", app.PROVIDER_DOWN_MESSAGE)
    assert len(links) == 2
    for link in links:
        assert (Path(app.__file__).parent / link.lstrip("/")).is_file()
