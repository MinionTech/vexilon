import functools
import json
import os
import re
import textwrap
import time
import random
import email.utils
import asyncio
import datetime
import logging
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from pathlib import Path
from threading import Lock
from typing import Any

import openai
from openai import AsyncOpenAI
import faiss
import chainlit as cl

from brand import AGNAV_APP_NAME, AGNAV_APP_DESCRIPTION
from core.config import (
    AGNAV_VERSION,
    IS_DEV,
    HF_PROVIDER,
    DEFAULT_HF_MODEL_ID,
    CURRENT_MODEL_ID,
    DEFAULT_MODEL_LLM,
    CLAUDE_MODEL,
    REVIEWER_MODEL,
    CONDENSE_MODEL,
    VERIFY_MODEL,
    RAG_MAX_TOKENS,
    REVIEWER_MAX_TOKENS,
    VERIFY_ENABLED,
    STRUCTURED_RESPONSE_ENABLED,
    LLM_MAX_RETRIES,
    LLM_RETRY_BASE_DELAY,
    LLM_RETRY_MAX_DELAY,
    HIGH_TRAFFIC_MESSAGE,
    PROVIDER_DOWN_MESSAGE,
    GENERIC_ERROR_MESSAGE,
    TESTS_DIR,
    PUBLIC_DOCS_DIR,
    get_llm_provider,
    _get_active_main,
)
from indexing import (
    DATA_DIR,
    CACHE_DIR,
    _get_source_name,
    _get_rag_source_files,
    build_index_from_sources,
    get_integrity_report,
    load_precomputed_index,
    positive_int_env,
    MAX_SIDE_AGREEMENT_RESULTS,
    is_side_agreement,
    search_index_batch,
    _fetch_pdf_cache_if_missing,
)

from services.prompts import (
    CLASSIFY_SCOPE_PROMPT,
    SCOPE_MARKER_REMINDER,
    VERIFY_SYSTEM_PROMPT,
    VERIFY_WHOLE_DOCUMENTS_REMINDER,
    VERIFY_WHOLE_DOCUMENTS_RULE,
    WHOLE_DOCUMENTS_REMINDER,
    _RESTATE_PROMPT,
    excerpt_headings,
    format_full_document,
    format_selected_articles,
    ARTICLE_TITLES_END,
    ARTICLE_TITLES_START,
    format_rag_context,
    get_role_prompt,
    get_system_prompt,
)
from services.structured_response import (
    STRUCTURED_ERROR_PREFIX,
    STRUCTURED_RESPONSE_FORMAT_INSTRUCTIONS,
    VALID_CONFIDENCE_LEVELS,
    StructuredResponse,
    StructuredResponseError,
    format_structured_response_error,
    generate_structured_response,
    parse_and_validate_structured_response,
    render_structured_response,
    validate_citations_against_retrieved,
)

logger = logging.getLogger(__name__)

# ─── Global State ───────────────────────────────────────────────────────────
_chunks: list[dict] = []
_index: "faiss.IndexFlatIP | None" = None
INTEGRITY_WARNING: str | None = None
_source_path_map: dict[str, Path] = {}
_startup_done = False
_startup_lock = asyncio.Lock()

def has_chainlit_context() -> bool:
    try:
        from chainlit.context import get_context
        return get_context() is not None
    except Exception:
        return False

# "not_found" is a workplace question the sources do not answer; "out" is off topic or refused (#1088).
VALID_SCOPE_MARKERS = ("answered", "partial", "not_found", "out", "refer")
SCOPE_MARKER_RE = re.compile(rf"\[\[scope:({'|'.join(VALID_SCOPE_MARKERS)})\]\]", re.IGNORECASE)
# The same marker at the end of a text, short of one or both closing brackets.
_UNCLOSED_SCOPE_MARKER_RE = re.compile(rf"\[\[scope:\s*({'|'.join(VALID_SCOPE_MARKERS)})\s*\]?\s*$", re.IGNORECASE)
_SCOPE_PREFIX = "[[scope:"
_MAX_SCOPE_MARKER_LEN = max(len(f"[[scope:{marker}]]") for marker in VALID_SCOPE_MARKERS)
SCOPE_COUNTS: dict[str, int] = {k: 0 for k in (*VALID_SCOPE_MARKERS, "missing")}
CLASSIFY_SCOPE_SECONDS = 15.0  # the answer is already on screen; do not hold up what follows it
CONFIDENCE_COUNTS: dict[str, int] = {k: 0 for k in (*VALID_CONFIDENCE_LEVELS, "missing")}


def extract_and_strip_scope_markers(text: str) -> tuple[str | None, str]:
    """Extract the last valid [[scope:...]] marker and strip all occurrences from text."""
    matches = SCOPE_MARKER_RE.findall(text or "")
    scope = matches[-1].lower() if matches else None
    cleaned = SCOPE_MARKER_RE.sub("", text or "")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned).rstrip()
    return scope, cleaned


def record_scope_telemetry(scope: str | None) -> str:
    """Record scope marker telemetry without storing any user content."""
    normalized = scope.lower() if scope and scope.lower() in VALID_SCOPE_MARKERS else "missing"
    SCOPE_COUNTS[normalized] = SCOPE_COUNTS.get(normalized, 0) + 1
    logger.info(f"[scope-telemetry] scope={normalized}")
    return normalized


def record_confidence_telemetry(confidence: str | None) -> str:
    """Record confidence telemetry without storing any user content."""
    normalized = (
        confidence.lower()
        if confidence and confidence.lower() in VALID_CONFIDENCE_LEVELS
        else "missing"
    )
    CONFIDENCE_COUNTS[normalized] = CONFIDENCE_COUNTS.get(normalized, 0) + 1
    logger.info(f"[confidence-telemetry] confidence={normalized}")
    return normalized


class ScopeMarkerStreamFilter:
    """Stateful stream filter that strips [[scope:...]] markers across chunk boundaries."""

    def __init__(self) -> None:
        self._buffer = ""
        self.scope: str | None = None

    def process(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        out_parts: list[str] = []

        while self._buffer:
            match = SCOPE_MARKER_RE.search(self._buffer)
            if match:
                if match.start() > 0:
                    out_parts.append(self._buffer[: match.start()])
                self.scope = match.group(1).lower()
                self._buffer = self._buffer[match.end() :]
                continue

            # Hold back any trailing partial '[[scope:...' prefix at chunk boundary
            dbl_idx = self._buffer.rfind("[[")
            if dbl_idx != -1:
                tail = self._buffer[dbl_idx:]
                if len(tail.rstrip()) <= _MAX_SCOPE_MARKER_LEN and (
                    _SCOPE_PREFIX.startswith(tail.lower())
                    or tail.lower().startswith(_SCOPE_PREFIX)
                ):
                    if dbl_idx > 0:
                        out_parts.append(self._buffer[:dbl_idx])
                    self._buffer = tail
                    break
            if self._buffer.endswith("["):
                if len(self._buffer) > 1:
                    out_parts.append(self._buffer[:-1])
                self._buffer = "["
                break

            out_parts.append(self._buffer)
            self._buffer = ""

        return "".join(out_parts)

    def flush(self) -> str:
        if not self._buffer:
            return ""
        scope, cleaned = extract_and_strip_scope_markers(self._buffer)
        if scope is not None:
            self.scope = scope
        # Discard trailing truncated '[[scope:...' fragment if stream ended mid-marker
        dbl_idx = cleaned.rfind("[[")
        if dbl_idx != -1:
            tail = cleaned[dbl_idx:]
            if len(tail.rstrip()) <= _MAX_SCOPE_MARKER_LEN and (
                _SCOPE_PREFIX.startswith(tail.lower())
                or tail.lower().startswith(_SCOPE_PREFIX)
            ):
                unclosed = _UNCLOSED_SCOPE_MARKER_RE.match(tail)
                if self.scope is None and unclosed:
                    self.scope = unclosed.group(1).lower()
                cleaned = cleaned[:dbl_idx].rstrip()
        self._buffer = ""
        return cleaned


# ─── Client Resolution & Routing ─────────────────────────────────────────────
_huggingface_client = None
_ollama_client = None

def get_llm_client(provider: str = None) -> AsyncOpenAI:
    global _huggingface_client, _ollama_client

    if provider is None:
        session_model = None
        if has_chainlit_context():
            session_model = cl.user_session.get("selected_model")

        if session_model and ":" in session_model:
            provider = session_model.split(":", 1)[0]
        else:
            provider = get_llm_provider()

    if provider == "huggingface":
        if _huggingface_client is None:
            token = os.environ.get("HF_TOKEN", "").strip()
            if not token:
                raise ValueError("Missing HF_TOKEN environment variable for Hugging Face provider.")
            _huggingface_client = AsyncOpenAI(
                base_url="https://router.huggingface.co/v1",
                api_key=token,
                timeout=60.0,
                max_retries=1,  # the default, 2, makes a hung provider take a minute longer to report
            )
        return _huggingface_client
    elif provider == "ollama":
        if _ollama_client is None:
            ollama_host = os.getenv("OLLAMA_HOST", "ollama:11434")
            if "://" not in ollama_host:
                ollama_host = f"http://{ollama_host}"
            _ollama_client = AsyncOpenAI(
                base_url=f"{ollama_host.rstrip('/')}/v1",
                api_key="ollama",
            )
        return _ollama_client
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

def _resolve_llm_client(provider: str = None) -> AsyncOpenAI:
    main_mod = _get_active_main()
    getter = getattr(main_mod, "get_llm_client", get_llm_client)
    return getter(provider) if provider is not None else getter()

def resolve_model_and_provider(fallback_model: str) -> tuple[str, str]:
    session_model = None
    if has_chainlit_context():
        session_model = cl.user_session.get("selected_model")

    if fallback_model and fallback_model != DEFAULT_MODEL_LLM:
        model_str = fallback_model
    else:
        model_str = session_model or fallback_model

    if ":" in model_str:
        provider, model_id = model_str.split(":", 1)
    else:
        provider = get_llm_provider()
        model_id = model_str

    if provider == "huggingface" and HF_PROVIDER and ":" not in model_id:
        model_id = f"{model_id}:{HF_PROVIDER}"

    return provider, model_id

def _build_messages(messages: list, system: str | list = None) -> list:
    full_messages = []
    if system:
        if isinstance(system, list):
            system_text = "\n\n".join([b["text"] if isinstance(b, dict) else str(b) for b in system])
        else:
            system_text = system
        full_messages.append({"role": "system", "content": system_text})
    full_messages.extend(messages)
    return full_messages

# ─── Retry & Backoff Policy ──────────────────────────────────────────────────
_PROVIDER_FAULT_RE = re.compile(r"server|internal|overload|unavailable|bad_gateway|timeout", re.IGNORECASE)


def _error_body_code(exc: Exception) -> int | None:
    """The numeric status a provider puts in an error it sends inside an open stream, if any."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        for key in ("code", "http_status_code", "status_code", "status"):
            if re.fullmatch(r"[1-5]\d\d", str(body.get(key))):
                return int(body[key])
    return None

def is_transient_llm_error(exc: Exception) -> bool:
    """Determine whether an exception from an LLM call is a transient rate-limit or queue issue."""
    if isinstance(exc, openai.RateLimitError):
        return True

    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True

    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True

    if _error_body_code(exc) == 429:
        return True

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        if body.get("code") == "queue_exceeded" or body.get("type") == "too_many_requests_error":
            return True

    # The client leaves an error sent as bare text out of its own message.
    err_str = f"{exc} {body if isinstance(body, str) else ''}".lower()
    if re.search(r"\b429\b", err_str):
        return True

    transient_indicators = (
        "rate_limit",
        "rate-limit",
        "too_many_requests",
        "queue_exceeded",
        "queue-exceeded",
        "over capacity",
        "over_capacity",
    )
    return any(k in err_str for k in transient_indicators)

def is_provider_down_error(exc: Exception) -> bool:
    """True when the model provider cannot be reached, times out, or fails on its side.

    Other 4xx errors, such as a bad token or an unknown model, are ours and are not an outage.
    """
    if is_transient_llm_error(exc):
        return False
    # The first includes the client's own timeouts and dropped streams; the second is from _chunks_within.
    if isinstance(exc, (openai.APIConnectionError, TimeoutError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500
    # A plain APIError is one the provider sent inside an open stream. Without a status code it counts
    # as an outage only if its type says the fault is the provider's.
    if type(exc) is not openai.APIError:
        return False
    code = _error_body_code(exc)
    if code is not None:
        return code >= 500
    return bool(_PROVIDER_FAULT_RE.search(f"{exc.type} {exc.code}"))


def compute_retry_delay(attempt: int, exc: Exception | None = None) -> float:
    """Calculate exponential backoff with jitter, respecting Retry-After header if present."""
    main_mod = _get_active_main()
    effective_base_delay = getattr(main_mod, "LLM_RETRY_BASE_DELAY", LLM_RETRY_BASE_DELAY)
    effective_max_delay = getattr(main_mod, "LLM_RETRY_MAX_DELAY", LLM_RETRY_MAX_DELAY)

    if exc is not None:
        response = getattr(exc, "response", None)
        if response is not None:
            headers = getattr(response, "headers", None)
            if headers:
                retry_after_str = headers.get("retry-after") or headers.get("Retry-After")
                if retry_after_str:
                    try:
                        retry_after = float(retry_after_str)
                    except (ValueError, TypeError):
                        try:
                            date_val = email.utils.parsedate_to_datetime(retry_after_str)
                            if date_val.tzinfo is None:
                                date_val = date_val.replace(tzinfo=datetime.timezone.utc)
                            now = datetime.datetime.now(datetime.timezone.utc)
                            retry_after = (date_val - now).total_seconds()
                        except Exception:
                            retry_after = None

                    if retry_after is not None and 0 < retry_after <= effective_max_delay:
                        return retry_after

    raw_delay = min(effective_base_delay * (2 ** attempt), effective_max_delay)
    jitter = random.uniform(0.75, 1.25)
    return min(raw_delay * jitter, effective_max_delay)

def _log_usage(actual_model: str, usage: Any) -> None:
    """Log token counts, including how much of the prompt the provider served from its cache."""
    if usage is None:
        return
    details = getattr(usage, "prompt_tokens_details", None)
    logger.info(
        f"[llm-usage] model={actual_model} prompt={getattr(usage, 'prompt_tokens', None)} "
        f"cached={getattr(details, 'cached_tokens', None)} completion={getattr(usage, 'completion_tokens', None)}"
    )


async def unified_chat_create(
    model: str,
    messages: list,
    system: str | list = None,
    max_tokens: int = 1024,
    *,
    temperature: float | None = None,
    response_format: dict[str, Any] | None = None,
) -> str:
    provider, actual_model = resolve_model_and_provider(model)
    client = _resolve_llm_client()
    full_messages = _build_messages(messages, system)

    kwargs: dict[str, Any] = {
        "model": actual_model,
        "max_tokens": max_tokens,
        "messages": full_messages,
        "timeout": 60.0,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if response_format is not None:
        kwargs["response_format"] = response_format

    main_mod = _get_active_main()
    effective_max_retries = getattr(main_mod, "LLM_MAX_RETRIES", LLM_MAX_RETRIES)

    for attempt in range(effective_max_retries + 1):
        t0 = time.perf_counter()
        logger.info(f"[llm-call] Creating completion for actual_model='{actual_model}' on provider='{provider}' (attempt {attempt + 1}/{effective_max_retries + 1})...")
        try:
            resp = await client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] Completion creation attempt {attempt + 1} elapsed: {elapsed:.2f} seconds")
            _log_usage(actual_model, getattr(resp, "usage", None))
            content = resp.choices[0].message.content
            return content or ""
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] Completion creation attempt {attempt + 1} call duration: {elapsed:.2f} seconds")
            if attempt < effective_max_retries and is_transient_llm_error(exc):
                delay = compute_retry_delay(attempt, exc)
                logger.warning(
                    f"[llm-retry] Transient error in unified_chat_create ({exc}). "
                    f"Retrying in {delay:.2f}s (attempt {attempt + 1}/{effective_max_retries})..."
                )
                await asyncio.sleep(delay)
            else:
                raise

# The longest silence allowed, before the first words or between them. Whole-document answers have
# taken up to 43 seconds to start (#1070). The client retries once, so a hung provider takes twice this
# to report. Local Ollama gets longer: on a CPU it can be this slow without being down.
LLM_STREAM_TIMEOUT_SECONDS = 60.0


def _has_text(chunk: Any) -> bool:
    """True when the model wrote something, whether answer or reasoning. Both are limited by max_tokens."""
    delta = chunk.choices[0].delta if chunk.choices else None
    texts = (getattr(delta, name, None) for name in ("content", "reasoning", "reasoning_content"))
    return any(isinstance(text, str) and text for text in texts)


async def _chunks_within(stream: AsyncIterator[Any], seconds: float) -> AsyncIterator[Any]:
    """Raise TimeoutError when the model writes nothing for this long.

    The client's own timeout restarts on any bytes, so a stuck provider that sends keep-alives or
    empty chunks would never reach it.
    """
    chunks = aiter(stream)
    deadline = time.monotonic() + seconds
    while True:
        try:
            chunk = await asyncio.wait_for(anext(chunks), deadline - time.monotonic())
        except StopAsyncIteration:
            return
        yield chunk
        if _has_text(chunk):
            deadline = time.monotonic() + seconds


async def unified_chat_stream(model: str, messages: list, system: str | list = None, max_tokens: int = 2048) -> AsyncIterator[str]:
    provider, actual_model = resolve_model_and_provider(model)
    client = _resolve_llm_client()
    full_messages = _build_messages(messages, system)

    timeout = LLM_STREAM_TIMEOUT_SECONDS if provider == "huggingface" else 300.0
    kwargs = {"model": actual_model, "max_tokens": max_tokens, "messages": full_messages, "stream": True, "timeout": timeout}
    if FULL_AGREEMENT_ENABLED:
        kwargs["stream_options"] = {"include_usage": True}

    main_mod = _get_active_main()
    effective_max_retries = getattr(main_mod, "LLM_MAX_RETRIES", LLM_MAX_RETRIES)

    stream = None
    for attempt in range(effective_max_retries + 1):
        t0 = time.perf_counter()
        logger.info(f"[llm-call] Opening stream for actual_model='{actual_model}' on provider='{provider}' (attempt {attempt + 1}/{effective_max_retries + 1})...")
        try:
            stream = await client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] Stream connection attempt {attempt + 1} elapsed: {elapsed:.2f} seconds")
            break
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] Stream connection attempt {attempt + 1} call duration: {elapsed:.2f} seconds")
            if attempt < effective_max_retries and is_transient_llm_error(exc):
                delay = compute_retry_delay(attempt, exc)
                logger.warning(
                    f"[llm-retry] Transient error in unified_chat_stream ({exc}). "
                    f"Retrying in {delay:.2f}s (attempt {attempt + 1}/{effective_max_retries})..."
                )
                await asyncio.sleep(delay)
            else:
                raise

    # Stateful buffer for filtering <think> blocks (handles split-token tags)
    in_think_block = False
    buffer = ""
    start_tag = "<think>"
    end_tag = "</think>"

    first_chunk = True
    async for chunk in _chunks_within(stream, timeout):
        if first_chunk:
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] First stream chunk received in {elapsed:.2f} seconds")
            first_chunk = False

        if FULL_AGREEMENT_ENABLED:
            _log_usage(actual_model, getattr(chunk, "usage", None))

        if chunk.choices:
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None) or ""
            if content:
                buffer += content

            while buffer:
                if not in_think_block:
                    start_idx = buffer.find(start_tag)
                    if start_idx != -1:
                        if start_idx > 0:
                            yield buffer[:start_idx]
                        in_think_block = True
                        buffer = buffer[start_idx + len(start_tag):]
                    else:
                        partial_idx = buffer.find("<")
                        if partial_idx != -1 and len(buffer[partial_idx:]) < len(start_tag):
                            if partial_idx > 0:
                                yield buffer[:partial_idx]
                            buffer = buffer[partial_idx:]
                            break
                        else:
                            yield buffer
                            buffer = ""
                else:
                    end_idx = buffer.find(end_tag)
                    if end_idx != -1:
                        in_think_block = False
                        buffer = buffer[end_idx + len(end_tag):]
                    else:
                        partial_end_idx = buffer.find("<")
                        if partial_end_idx != -1 and len(buffer[partial_end_idx:]) < len(end_tag):
                            buffer = buffer[partial_end_idx:]
                            break
                        else:
                            buffer = ""
                            break

    if buffer and not in_think_block:
        yield buffer

async def verify_response(assistant_response: str, context: str) -> str:
    main_mod = _get_active_main()
    effective_verify_enabled = getattr(main_mod, "VERIFY_ENABLED", VERIFY_ENABLED)
    effective_verify_model = getattr(main_mod, "VERIFY_MODEL", VERIFY_MODEL)

    if not effective_verify_enabled:
        return ""
    try:
        documents, context = split_full_documents(context)
        reminder = f"\n\n{VERIFY_WHOLE_DOCUMENTS_REMINDER}" if documents else ""
        raw_verification = await unified_chat_create(
            model=effective_verify_model,
            max_tokens=512,
            system=(
                f"{VERIFY_SYSTEM_PROMPT}\n\n{VERIFY_WHOLE_DOCUMENTS_RULE}\n\n{documents}"
                if documents
                else VERIFY_SYSTEM_PROMPT
            ),
            messages=[{"role": "user", "content": f"RESPONSE:\n{assistant_response}\n\nCONTEXT:\n{context}{reminder}"}],
        )
        if not raw_verification:
            return "ALL_CLAIMS_VERIFIED"

        # Filter out false-alarm DISPUTED lines regarding explicit static form URLs or downloads
        lines = [line.strip() for line in raw_verification.split("\n") if line.strip()]
        filtered_lines = []
        for line in lines:
            line_lower = line.lower()
            if "disputed:" in line_lower and any(kw in line_lower for kw in ("/public/docs/forms/", "form download link")):
                continue
            filtered_lines.append(line)

        def _normalize_line(line: str) -> str:
            cleaned = line.strip()
            if cleaned.startswith(("- ", "* ")):
                cleaned = cleaned[2:].strip()
            return cleaned

        normalized_lines = [_normalize_line(line) for line in filtered_lines]
        if not normalized_lines or all(
            verification_line.startswith("VERIFIED:") or verification_line == "ALL_CLAIMS_VERIFIED"
            for verification_line in normalized_lines
        ):
            return "ALL_CLAIMS_VERIFIED"
        return "\n".join(filtered_lines)
    except Exception as exc:
        if is_transient_llm_error(exc):
            return "⚠️ Verification unavailable due to high traffic."
        if is_provider_down_error(exc):
            return "⚠️ Verification unavailable because of an AI provider outage."
        logger.error(f"[verify] Unexpected error: {exc}", exc_info=True)
        return "⚠️ Verification unavailable because of an unexpected error."

async def classify_missing_scope(question: str, answer: str) -> str | None:
    """Ask for the scope of an answer that came without its marker, or None if that fails too.

    Without a scope, a "not found" answer reaches the member with no check of the whole agreement.
    """
    try:
        reply = await asyncio.wait_for(
            unified_chat_create(
                model=REVIEWER_MODEL,
                max_tokens=100,
                system=CLASSIFY_SCOPE_PROMPT,
                messages=[{"role": "user", "content": f"QUESTION:\n{question}\n\nANSWER:\n{answer}"}],
            ),
            timeout=CLASSIFY_SCOPE_SECONDS,
        )
    except Exception as exc:
        logger.warning(f"[scope-telemetry] marker missing; classifying it failed: {type(exc).__name__}")
        return None
    scope, _ = extract_and_strip_scope_markers(reply)
    if scope is None and (unclosed := _UNCLOSED_SCOPE_MARKER_RE.search(reply or "")):
        scope = unclosed.group(1).lower()
    logger.info(f"[scope-telemetry] marker missing; classified as {scope}")
    return scope


def is_error_assistant_response(accumulated: str) -> bool:
    """True when the assistant output is a user-facing error instead of a substantive answer."""
    if not (accumulated or "").strip():
        return True
    return any(
        err in accumulated
        for err in (
            HIGH_TRAFFIC_MESSAGE,
            PROVIDER_DOWN_MESSAGE,
            GENERIC_ERROR_MESSAGE,
            "⚠️ API error:",
            STRUCTURED_ERROR_PREFIX,
        )
    )


def is_successful_grieve_draft_response(accumulated: str) -> bool:
    """True when RAG produced substantive grievance analysis (not only reference links)."""
    if is_error_assistant_response(accumulated):
        return False
    main_part = accumulated.split("### 📄 Reference Documents", 1)[0].strip()
    from services.grievance_forms import extract_draft_statement

    statement = extract_draft_statement(main_part)
    if len(statement) < 25:
        return False
    lower = main_part.lower()
    return any(
        token in lower
        for token in (
            "rebuttal",
            "redress sought",
            "doctrinal logic audit",
            "contract & statutory",
        )
    )


DRAFT_REVIEW_LABEL = "partial draft for steward and Staff Representative review, not ready to file"
THIN_FACTS_DRAFT_LABEL = "thin-facts partial draft for steward and Staff Representative review, not ready to file"
UNGROUNDED_CLAIM_FLAG = "[UNGROUNDED — needs steward input]"

_UNGROUNDED_TAG_RE = re.compile(
    r"[ \t]*\[UNGROUNDED\s*[—–-]\s*needs steward input\]",
    re.IGNORECASE,
)


def strip_grieve_review_markers(text: str) -> str:
    """Strip model- or audit-emitted [UNGROUNDED — needs steward input] markers and balanced reason parens."""
    if not text:
        return ""
    parts: list[str] = []
    pos = 0
    for match in _UNGROUNDED_TAG_RE.finditer(text):
        parts.append(text[pos : match.start()])
        cursor = match.end()
        ws_cursor = cursor
        while ws_cursor < len(text) and text[ws_cursor] in " \t":
            ws_cursor += 1
        if ws_cursor < len(text) and text[ws_cursor] == "(":
            depth = 0
            scan = ws_cursor
            while scan < len(text) and text[scan] != "\n":
                if text[scan] == "(":
                    depth += 1
                elif text[scan] == ")":
                    depth -= 1
                    if depth == 0:
                        cursor = scan + 1
                        break
                scan += 1
        pos = cursor
    parts.append(text[pos:])
    cleaned = "".join(parts)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]+(\r?\n|$)", r"\1", cleaned)
    return cleaned.strip()


_EMPTY_WIZARD_VALUES = frozenset({"", "skip", "none", "n/a", "na", "not sure", "unknown"})
_OPTIONAL_WIZARD_STEPS = frozenset({"articles", "management_response", "witnesses_evidence"})
# Not a letter of another component, which memorandum 36 mentions, and not "a letter of intent 2 weeks before".
_ARTICLE_OR_SECTION_RE = re.compile(
    r"\bletter\s+of\s+(?:understanding|intent)\s+\d+\b(?!\s+(?:day|week|month|year)s?\b)"
    r"|\b(?:memorandum\s+of\s+understanding|memorandum|mou)\s+(?:\d+(?:\.\d+)*|[a-z](?![a-z]))\b"
    r"|\b(?:information\s+appendix|appendix)\s+(?:[ivx]+\b|\d+[a-z]?|[a-z](?![a-z]))"
    r"|\b(?:article|art\.?|clause|clauses|section|sections|sec\.?|part)\s+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*"
    r"|\bss?\.\s*\d+(?:\.\d+)*\b",
    re.IGNORECASE,
)
_MOU_CITATION_RE = re.compile(
    r"\b(?:memorandum\s+of\s+understanding|memorandum|mou)\s+(\d+(?:\.\d+)*|[a-z](?![a-z]))\b",
    re.IGNORECASE,
)
_INFO_APPENDIX_CITATION_RE = re.compile(
    r"\binformation\s+appendix\s+([ivx]+|\d+[a-z]?)\b",
    re.IGNORECASE,
)
_APPENDIX_CITATION_RE = re.compile(
    r"\bappendix\s+(\d+[a-z]?|[a-z](?![a-z]))\b",
    re.IGNORECASE,
)
# Case-sensitive to match _AGREEMENT_SECTION_RE and ignore mid-sentence prose headings
# like "## Appendix 4, Section 1.4." or "## Memorandum of Understanding 6 and Privatization".
_CONTAINER_HEADING_RE = re.compile(
    r"^#{1,6}[ \t]+(?:(MEMORANDUM\s+OF\s+UNDERSTANDING|MEMORANDUM|MOU)|(INFORMATION\s+APPENDIX)|(APPENDIX))[ \t]+([A-Z0-9]+(?:\.[A-Z0-9]+)*)\b"
)
_LETTER_RE = re.compile(r"\bletter\s+of\s+(understanding|intent)\s+(\d+)\b", re.IGNORECASE)
_LETTER_HEADING_RE = re.compile(rf"^#{{1,6}}[ \t]+{_LETTER_RE.pattern}", re.IGNORECASE)
_ARTICLE_HEADING_RE = re.compile(r"^#{1,6}[ \t]+ARTICLE\b")
_SUBCLAUSE_KEYWORD_RE = re.compile(r"^\s*(?:(?:clause|clauses|section|sections|sec\.?|part)\b|ss?\.)", re.IGNORECASE)
# The Standards of Conduct has no clause numbers, so a quote from it is cited by the document's name.
_CONDUCT_TARGET = "standards of conduct"
# Memorandums (MOA) and letters (LOA) of agreement published apart from the Main Agreement (#955).
_SIDE_AGREEMENT_RE = re.compile(r"BCGEU 20th (?:MOA|LOA) ", re.IGNORECASE)
_CONDUCT_NAME_RE = re.compile(rf"\b{_CONDUCT_TARGET}\b(?! for political staff)", re.IGNORECASE)
_CITATION_RE = re.compile(rf"{_CONDUCT_NAME_RE.pattern}|{_ARTICLE_OR_SECTION_RE.pattern}", re.IGNORECASE)
# "[BCGEU 20th Main Agreement, 10.8(a)]", the form the answer prompt asks for. A number counts only beside a
# document's name, so "(0.5 FTE)" or "[Email, 2026.03.14]" is not a clause, and not before a unit ("7.5 hours").
_CITED_DOCUMENT_RE = re.compile(r"\b(?:agreement|component|regulation|act|code)\b", re.IGNORECASE)
_BARE_CLAUSE_RE = re.compile(
    r"(?<![\w.$])(?=\d{1,3}(?:\.\d{1,3})+(?!\d)(?:\([A-Za-z0-9]+\))*(?!\s*(?:%|(?:FTEs?|AM|PM)\b))"
    r"\s*(?:$|[^\sa-z]|(?:and|or|to)\b))"
)
_SQUARE_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_SOURCE_HEADER_RE = re.compile(r"<<<\s*SOURCE:[^>]*>>>", re.IGNORECASE)
_INLINE_QUOTE_RE = re.compile(r'"([^"\n]{8,})"')
_ABBREV_END_RE = re.compile(r"\b(?:art|sec|no|p|pp|s|ss|v|e\.g|i\.e|etc|mr|ms|dr|wm|co|ltd)\.$", re.IGNORECASE)

_DOCTRINAL_TEST_DEFINITIONS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "William Scott Test",
        ("just cause", "discipline", "dismiss", "discharge", "suspend", "suspension", "terminat", "warning", "reprimand", "william scott", "wm. scott"),
        (
            "1. Has the employee given just cause for some form of discipline? (employer burden of proof)",
            "2. Was the employer's penalty excessive in all the circumstances? (proportionality & mitigating factors)",
            "3. If excessive, what alternative measure is just and equitable?",
        ),
    ),
    (
        "KVP Test",
        ("kvp", "unilateral rule", "policy", "management directive", "rule breach", "dress code", "attendance policy"),
        (
            "1. Consistency with the collective agreement",
            "2. Reasonableness of the rule",
            "3. Clear and unequivocal wording",
            "4. Brought to the employee's attention before enforcement",
            "5. Notification that breach could result in discipline or discharge",
            "6. Consistent enforcement since introduction",
        ),
    ),
    (
        "Millhaven Nexus Audit",
        ("off-duty", "millhaven", "nexus", "social media", "facebook", "arrest", "outside of work", "off-site"),
        (
            "1. Actual or potential harm to employer's reputation or product",
            "2. Inability to perform assigned duties satisfactorily",
            "3. Refusal, reluctance, or inability of co-workers to work with the member",
            "4. Serious Criminal Code breach injurious to employer/employee reputation",
            "5. Operational interference / difficulty managing business and workforce",
        ),
    ),
    (
        "Meiorin Duty to Accommodate",
        ("meiorin", "accommodat", "duty to accommodate", "human rights", "disability", "medical restriction", "bfor", "bona fide occupational"),
        (
            "1. Prima facie discrimination (protected characteristic, adverse impact, nexus)",
            "2. Rational connection of standard or rule to job performance",
            "3. Good-faith adoption in belief standard is necessary",
            "4. Reasonably necessary to point of undue hardship (individualized accommodation explored)",
        ),
    ),
    (
        "Constructive Dismissal",
        ("constructive dismissal", "demotion", "pay cut", "relocation", "hours reduced", "fundamental change"),
        (
            "1. Unilateral employer action without consent or contractual right",
            "2. Substantial or fundamental change to employment",
            "3. Affects an essential term (pay, duties, seniority, or location)",
            "4. Reasonable person would treat essential terms as substantially changed",
        ),
    ),
    (
        "Harassment Threshold",
        ("harass", "bully", "toxic", "intimidation", "verbal abuse"),
        (
            "1. Improper unwelcome conduct",
            "2. Course of conduct or single severe incident",
            "3. Objective reasonable-person standard",
            "4. Work interference or hostile/intimidating environment",
            "5. Distinction from legitimate management action",
        ),
    ),
)

_THIN_FACT_DESCRIPTIONS: dict[str, str] = {
    "issue_summary": "Detailed summary of what happened (who, what, and why it may violate the collective agreement).",
    "incident_date": "Incident or member-awareness date (needed for Article 8 Step 1/Step 2 timelines).",
    "articles": "Confirmed collective agreement article(s) allegedly violated.",
    "management_response": "Management's Step 1 / informal response or stated justification.",
    "witnesses_evidence": "Witness names, documents, or supporting evidence (Form C fact sheet).",
    "remedy": "Specific remedy/redress sought.",
}


def _clean_wizard_fact(facts: dict[str, str] | None, key: str) -> str:
    """Return trimmed wizard fact value, or '' when empty/skipped/unknown."""
    if not facts:
        return ""
    value = (facts.get(key) or "").strip()
    if value.lower() in _EMPTY_WIZARD_VALUES:
        return ""
    return value


def assess_grieve_facts_completeness(facts: dict[str, str] | None) -> dict[str, Any]:
    """Evaluate wizard facts for thinness, missing items, and skipped articles."""
    from services.grievance_builder import WIZARD_STEPS, parse_incident_date, suggest_candidate_articles

    safe_facts = dict(facts or {})
    skipped_steps: list[str] = []
    missing_facts: list[str] = []
    required_missing = False

    for step in WIZARD_STEPS:
        step_id = step["id"]
        cleaned = _clean_wizard_fact(safe_facts, step_id)
        if not cleaned:
            skipped_steps.append(step_id)
            missing_facts.append(_THIN_FACT_DESCRIPTIONS.get(step_id, step["title"]))
            if step_id not in _OPTIONAL_WIZARD_STEPS:
                required_missing = True

    issue_summary = _clean_wizard_fact(safe_facts, "issue_summary")
    brief_summary = bool(issue_summary) and (len(issue_summary.split()) < 8 or len(issue_summary) < 40)
    if brief_summary:
        missing_facts.append(
            "More specific incident details (current summary is very brief: add who, what happened, and context)."
        )

    incident_date = _clean_wizard_fact(safe_facts, "incident_date")
    unparseable_date = bool(incident_date) and parse_incident_date(incident_date) is None
    if unparseable_date:
        missing_facts.append(
            "Clear calendar date (YYYY-MM-DD) of the incident or member awareness for Article 8 timeline verification."
        )

    articles_skipped = "articles" in skipped_steps
    management_skipped = "management_response" in skipped_steps
    optional_skipped_count = sum(1 for sid in _OPTIONAL_WIZARD_STEPS if sid in skipped_steps)

    is_thin = bool(
        required_missing
        or brief_summary
        or unparseable_date
        or articles_skipped
        or optional_skipped_count >= 2
    )
    considered_articles = suggest_candidate_articles(safe_facts) if articles_skipped else []

    return {
        "is_thin": is_thin,
        "missing_facts": missing_facts,
        "skipped_steps": skipped_steps,
        "articles_skipped": articles_skipped,
        "management_skipped": management_skipped,
        "considered_articles": considered_articles,
    }


def build_provisional_grieve_banner(facts: dict[str, str] | None = None) -> str:
    """Build an application-controlled provisional review banner before draft tokens stream."""
    assessment = assess_grieve_facts_completeness(facts)
    if assessment["is_thin"]:
        return (
            f"> **DRAFT STATUS:** This is a **{THIN_FACTS_DRAFT_LABEL}** "
            "(provisional status — full grounding audit runs when generation finishes)."
        )
    return (
        f"> **DRAFT STATUS:** This is a **{DRAFT_REVIEW_LABEL}** "
        "(provisional status — full grounding audit runs when generation finishes)."
    )


def _infer_facts_from_draft_query(message: str) -> dict[str, str]:
    """Best-effort extraction of wizard facts from a formatted draft query string."""
    from services.grievance_builder import WIZARD_STEPS

    title_to_id = {step["title"].lower(): step["id"] for step in WIZARD_STEPS}
    extracted: dict[str, str] = {}
    for line in (message or "").splitlines():
        match = re.match(r"^\s*-\s*\*\*([^*:]+):\*\*\s*(.+?)\s*$", line)
        if not match:
            continue
        label = match.group(1).strip().lower()
        val = match.group(2).strip()
        step_id = title_to_id.get(label)
        if step_id:
            extracted[step_id] = val
    return extracted


def build_grieve_draft_prompt_guidance(
    message: str,
    wizard_facts: dict[str, str] | None = None,
) -> str:
    """Build dynamic Grieve draft prompt instructions for thin facts, skipped articles, and audits."""
    facts = dict(wizard_facts) if wizard_facts is not None else _infer_facts_from_draft_query(message)
    if not facts:
        return ""

    assessment = assess_grieve_facts_completeness(facts)
    parts: list[str] = [
        "--- GRIEVANCE BUILDER QUALITY CHECKS ---",
        f"- Visible Draft Label: Start with `{DRAFT_REVIEW_LABEL}` and keep human-review caveats visible.",
        "- Verbatim Grounding: Every material claim in Draft Statement and Rebuttal MUST cite a verbatim quote with Article/Section from retrieved context, or end with `[UNGROUNDED — needs steward input]`.",
        "- Doctrinal Logic Audit: Name the applicable test (or explicitly state `None applies`), map collected facts to each element, and list missing or uncertain elements.",
    ]

    if assessment["articles_skipped"]:
        considered_lines = [
            f"  - {label}: {reason}" for label, reason in assessment["considered_articles"]
        ]
        parts.append(
            "- Contract Articles Skipped at Intake: Do NOT assert an unverified violation. Explicitly explain which candidate articles were considered and why (subject to steward/Staff Representative confirmation):\n"
            + "\n".join(considered_lines)
        )

    if assessment["is_thin"]:
        missing_lines = [f"  - {item}" for item in assessment["missing_facts"]]
        parts.append(
            f"- Thin-Facts Checkpoint Triggered: Label the output as a `{THIN_FACTS_DRAFT_LABEL}` and list these missing facts explicitly rather than padding gaps with generic language:\n"
            + "\n".join(missing_lines)
        )

    return "\n".join(parts)


def _normalize_for_quote_match(text: str) -> str:
    """Normalize quotes, markdown emphasis, and whitespace for verbatim context matching."""
    cleaned = (
        (text or "")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    cleaned = _SOURCE_HEADER_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[*_`]+", "", cleaned)
    return " ".join(cleaned.lower().split())


_PROVISION_NUMBER_RE = re.compile(r"(?:^|\n)\s*(?:#+\s*)?(\d+(?:\.\d+)+)\b")
_TRAILING_ANNOTATION_RE = re.compile(
    r"^\s*(?:\[[^\]]+\](?:\s*\([^)]+\))?|\([^)]+\))(?:\s*[.;,])?"
)
_DOCTRINAL_EXPLICIT_NAME_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("William Scott Test", ("william scott", "wm. scott")),
    ("KVP Test", ("kvp",)),
    ("Millhaven Nexus Audit", ("millhaven",)),
    ("Meiorin Duty to Accommodate", ("meiorin",)),
    ("Constructive Dismissal", ("constructive dismissal",)),
    ("Harassment Threshold", ("harassment threshold",)),
)


def _extract_container_id(text: str) -> str | None:
    """Return canonical MOU/Appendix/Information Appendix/Letter ID if text opens with one."""
    letter = _LETTER_HEADING_RE.match(text or "")
    if letter:
        return f"letter of {letter.group(1).lower()} {letter.group(2)}"
    match = _CONTAINER_HEADING_RE.match(text or "")
    if not match:
        return None
    if match.group(1):
        return f"mou {match.group(4).lower()}"
    if match.group(2):
        return f"information appendix {match.group(4).lower()}"
    return f"appendix {match.group(4).lower()}"


def _is_same_or_child_target(target: str, other: str) -> bool:
    return (
        target == other
        or target.startswith(f"{other}.")
        or other.startswith(f"{target}.")
        or target.startswith(f"{other} ")
        or other.startswith(f"{target} ")
    )


def _name_bare_clauses(citation: str) -> str:
    """Write "Clause" before the clause numbers of a citation that names a document but no article or other part.

    "BC OHS Regulation - Part 03, 3.12" names a part, so it is left as it is.
    """
    if _ARTICLE_OR_SECTION_RE.search(citation) or not _CITED_DOCUMENT_RE.search(citation):
        return citation
    return _BARE_CLAUSE_RE.sub("Clause ", citation)


_SIDE_ITEM_LIST_RE = re.compile(r"\b(?:item|paragraph|clause)\s+(?=\d)", re.IGNORECASE)
_SIDE_BARE_NUMBER_RE = re.compile(
    r"(,\s*|;\s*)(\d{1,3}(?:\.\d+)*)"
    r"(?!\d|\.\d|,\d{3}\b|\s*%|(?:st|nd|rd|th)\b|:\d{2}\b|"
    r"[\s-]*(?:FTEs?|AM|PM|a\.m\.|p\.m\.|days?|weeks?|months?|years?|hours?|hrs?|minutes?|mins?|"
    r"employees?|staff|members?|workers?|positions?|people|offices?|locations?|shifts?|awards?|attempts?)\b)",
    re.IGNORECASE,
)


def _expand_side_item_numbers(span: str) -> str:
    """Expand comma-separated item/clause lists and bare trailing numbers inside a side-agreement citation span."""
    expanded = _SIDE_ITEM_LIST_RE.sub("clause ", span)

    def _replace_bare(m: re.Match[str]) -> str:
        before = expanded[: m.start()]
        if m.group(1) == ",":
            if (
                re.search(r"(?:^|[^\w.])\d{1,3}$", before)
                and not re.search(r"\bclause\s+\d{1,3}$", before, re.IGNORECASE)
                and len(m.group(2).split(".")[0]) == 3
            ):
                return m.group(0)
        if m.group(1).startswith(",") and re.search(r"\bband\s+\d+(?:\s*,\s*\d+)*$", before, re.IGNORECASE):
            return m.group(0)
        if m.group(1).startswith(",") and len(m.group(2)) == 4 and m.group(2).isdigit():
            return m.group(0)
        return f"{m.group(1)}clause {m.group(2)}"

    return _SIDE_BARE_NUMBER_RE.sub(_replace_bare, expanded)


def _extract_citation_targets(
    text: str,
    *,
    include_conduct: bool = True,
    dedupe: bool = True,
    is_citation: bool = False,
) -> list[str]:
    """Extract ordered normalized citation targets, scoping MOU/Appendix + sub-clause references.

    A bare clause number counts only in a citation: in square brackets, or anywhere if is_citation is set.
    """
    if is_citation:
        if _SIDE_AGREEMENT_RE.search(text or ""):  # their parts are numbered items, not clauses
            text = _expand_side_item_numbers(text)
        text = _name_bare_clauses(text or "")
    else:
        text = _SQUARE_BRACKET_RE.sub(
            lambda m: "[" + _name_bare_clauses(
                _expand_side_item_numbers(m.group(1))
                if _SIDE_AGREEMENT_RE.search(m.group(1))
                else m.group(1)
            ) + "]",
            text or "",
        )
        if _SIDE_AGREEMENT_RE.search(text):
            text = re.sub(
                r"((?i:bcgeu 20th (?:moa|loa) )(?:(?!\b(?:was|were|is|are|has|have|had|been|being|will|would|could|should|may|might|shall|does|do|did|discussed|raised|applies|states|says|provides|requires)\b)[A-Za-z0-9&-]+)(?:\s+(?:(?!\b(?:was|were|is|are|has|have|had|been|being|will|would|could|should|may|might|shall|does|do|did|discussed|raised|applies|states|says|provides|requires)\b)[A-Za-z0-9&-]+))*,\s*)(?i:item|paragraph)\s+(\d+(?:\s*,\s*\d+)*)\b(?!\s+of\s+the\b)",
                lambda m: m.group(1) + ", ".join(f"clause {n.strip()}" for n in m.group(2).split(",")),
                text,
            )
    pattern = _CITATION_RE if include_conduct else _ARTICLE_OR_SECTION_RE
    matches = list(pattern.finditer(text or ""))
    targets: list[str] = []
    idx = 0
    while idx < len(matches):
        m = matches[idx]
        cur = _extract_single_citation_target(m.group(0))
        if not cur:
            idx += 1
            continue
        if cur.startswith("letter of "):
            comp_m = re.match(
                r"(?:\s*,?\s+(?:of|from|in)\s+(?:the\s+)?|\s*[,(\-\u2013\u2014]\s*(?:the\s+)?)"
                r"((?:(?!\b(?:agreement|letter|memorandum|mou)\b)[^.;:\n\]])*?\bcomponents?(?:\s+\d+)?\b"
                r"(?:\s*(?:and|&|,)\s*(?:the\s+)?(?:(?!\b(?:agreement|letter|memorandum|mou)\b)[^.;:\n\]])*?\bcomponents?(?:\s+\d+)?\b)*)",
                (text or "")[m.end() :],
                re.IGNORECASE,
            )
            if comp_m and "other" in _components_named(
                re.sub(r"\bcomponents\b", "component", comp_m.group(1).lower())
            ):
                skip_until = m.end() + comp_m.end()
                idx += 1
                while idx < len(matches) and matches[idx].end() <= skip_until:
                    idx += 1
                continue
        if cur.startswith(("mou ", "appendix ", "information appendix ", "letter of ")) and idx + 1 < len(matches):
            nxt_m = matches[idx + 1]
            between = (text or "")[m.end() : nxt_m.start()]
            nxt = _extract_single_citation_target(nxt_m.group(0))
            if (
                nxt
                and re.fullmatch(r"\d+(?:\.\d+)*", nxt)
                and _SUBCLAUSE_KEYWORD_RE.match(nxt_m.group(0))
                and ";" not in between
                and "\n" not in between
                and len(between) <= 6
            ):
                # A letter is checked as one excerpt, so its section number adds nothing.
                scoped = cur if cur.startswith("letter of ") else f"{cur} {nxt}"
                if not dedupe or scoped not in targets:
                    targets.append(scoped)
                idx += 2
                continue
        if not dedupe or cur not in targets:
            targets.append(cur)
        idx += 1
    return targets


def _extract_provision_identifiers(text: str) -> set[str]:
    """Extract normalized article/section/clause/MOU/appendix identifiers from an excerpt or claim."""
    identifiers: set[str] = set()
    for match in _ARTICLE_OR_SECTION_RE.finditer(text or ""):
        target = _extract_single_citation_target(match.group(0))
        if target:
            identifiers.add(target)
    for match in _PROVISION_NUMBER_RE.finditer(text or ""):
        identifiers.add(match.group(1).lower())
    return identifiers


_LEADING_LABELS_RE = re.compile(r"^(?:<<<[^>]*>>>\s*)*(?:\[[^\]]*\]\s*)+")
# Only at the start of a breadcrumb part: "ARTICLE 28 > PURSUANT TO MEMORANDUM OF UNDERSTANDING 43"
# is in Article 28.
_BREADCRUMB_CONTAINER_RE = re.compile(
    r"(?: - | > )(?:(MEMORANDUM\s+OF\s+UNDERSTANDING|MOU)|(INFORMATION\s+APPENDIX)|(APPENDIX))\s+([A-Z0-9]+(?:\.[A-Z0-9]+)*)\b"
)


_BREADCRUMB_CLAUSE_RE = re.compile(r" > (\d+(?:\.\d+)+)\b[^>\]]*\]")
_MOU_SUB_APPENDIX_HEADING_RE = re.compile(r"^#{1,6}[ \t]+APPENDIX[ \t]+[A-Z]\b.*\b(?:TO[ \t]+MOU|SEASONAL)\b")


def _leading_scope(chunk: str) -> tuple[list[str], str | None]:
    """Read the enclosing MOU/Appendix IDs, outermost first, and clause number from the chunk prefix labels."""
    prefix_m = _LEADING_LABELS_RE.match(chunk or "")
    if not prefix_m:
        return [], None
    prefix = prefix_m.group(0)
    containers: list[str] = []
    for match in _BREADCRUMB_CONTAINER_RE.finditer(prefix):
        kind = "mou" if match.group(1) else "information appendix" if match.group(2) else "appendix"
        containers.append(f"{kind} {match.group(4).lower()}")
    clause = _BREADCRUMB_CLAUSE_RE.search(prefix)
    return containers, clause.group(1) if clause else None


def _enter_container(containers: list[str], heading: str, container_id: str) -> list[str]:
    """Return the enclosing IDs after a container heading; an appendix to a memorandum stays inside it."""
    if _MOU_SUB_APPENDIX_HEADING_RE.match(heading):
        return [c for c in containers if c.startswith("mou ")] + [container_id]
    return [container_id]


def _scoped_clause_ids(containers: list[str], num: str) -> set[str]:
    """Scope a clause number to its innermost container, and keep the outer ones."""
    return {*containers[:-1], f"{containers[-1]} {num}"} if containers else {num}


def _extract_raw_excerpt_identifiers(chunk: str) -> set[str]:
    """Extract identifiers for a chunked search excerpt, tracking container headings line by line."""
    containers, label_clause = _leading_scope(chunk)
    ids: set[str] = set(containers)
    saw_container = bool(containers)
    saw_clause = False
    if containers and label_clause:
        # A later window of a long clause has the clause number only in its label.
        ids |= _scoped_clause_ids(containers, label_clause)
    for line in chunk.splitlines():
        stripped = re.sub(r"^(?:\[[^\]]*\]\s*)+", "", line.strip())
        cid = _extract_container_id(stripped)
        if cid:
            containers = _enter_container(containers, stripped, cid)
            saw_container = True
            ids.update(containers)
            continue
        if _ARTICLE_HEADING_RE.match(stripped):
            containers = []
            ids.update(_extract_provision_identifiers(stripped))
            continue
        clause_m = _CLAUSE_HEADING_RE.match(stripped)
        if clause_m:
            saw_clause = True
            num = clause_m.group(1).lower()
            ids |= _scoped_clause_ids(containers, num)
    if saw_container or saw_clause:
        return ids
    return _extract_provision_identifiers(chunk)


# Where a whole document starts, or a clause, article, appendix, memorandum or letter of an agreement.
_AGREEMENT_SECTION_RE = re.compile(
    r"(?m)^(?=<<< SOURCE:|#{1,6}[ \t]+(?:\d+\.\d|ARTICLE\b|APPENDIX\b|MEMORANDUM\b|INFORMATION\b|LETTER\b))"
)
_CLAUSE_HEADING_RE = re.compile(r"#{1,6}[ \t]+(\d+(?:\.\d+)+)")


class _ExcerptIds(set[str]):
    """The provision identifiers of an excerpt, and the name of the document it is from."""

    document = ""


# Any mention can name an agreement except the ordinary uses: "health components", "a technical component of".
_COMPONENT_RE = re.compile(
    r"\bcomponent(?:\s+agreements?)?\s+(\d+)\b(?!\.\d)|\bcomponents?\b(?:(\s+agreements?\b)|(?<=component)(?!\s+of\b))"
)
_OUR_COMPONENT_RE = re.compile(
    r"\bsih\b|\bsocial\b[\s,&/-]+(?:and\s+)?info(?:rmation)?\b(?:[\s,&/-]+(?:and\s+)?health\b(?:\s+services\b)?)?"
)
_NEGATED_AGREEMENT_RE = re.compile(
    r"\b(?:not|unlike|rather\s+than|instead\s+of|except|without|contrary\s+to)\s+(?:in\s+)?(?:the\s+)?"
    r"(?:(?:bcgeu\s+)?(?:20th\s+)?(?:main\s+(?:public\s+service\s+)?agreement|sih\s+component(?:\s+agreement)?|"
    r"social[\s,&/-]+(?:and\s+)?info(?:rmation)?[\s,&/-]+(?:and\s+)?health(?:\s+services)?\s+component(?:\s+agreement)?|"
    r"component\s+agreement))\b",
    re.IGNORECASE,
)
# A word from the name of each other component in BCGEU_Steward_Resources.md, or its short form.
_OTHER_COMPONENT_RE = re.compile(
    r"\b(?:other|another|different|all|every|each|non|css\b|correction|sheriff|hospital|allied|health|indigenous|retail|warehouse|rs\s?&?\s?w\b|community|admin|ap\b|education|scientific|"
    r"technical|environment|eto\b|operation|general\s+service)"
)
# One of its general words alone, as in "the health component is". A longer name is always an agreement's.
_ORDINARY_COMPONENT_NAME_RE = re.compile(
    r"\s*(?:(?:an?|its|this|that|one|our|your)\s+)?(?:health|community|education(?:al)?|scientific|technical|environmental|operational)\s*"
)
_ORDINARY_COMPONENT_AFTER_RE = re.compile(
    r"\s+(?:of|in|under|is|was|are|were|that|which|for|to|at|from|with|has|have)\b"
)


_REF_OTHER_LETTER_RE = re.compile(
    r"\bletter\s+of\s+(?:understanding|intent)\s+\d+"
    r"(?:\s*,?\s+(?:of|from|in)\s+(?:the\s+)?|\s*[,(\-\u2013\u2014]\s*(?:the\s+)?)"
    r"(?:(?!\b(?:agreement|letter|memorandum|mou)\b)[^.;:\n\]])*?\bcomponents?(?:\s+\d+)?\b",
    re.IGNORECASE,
)


def _components_named(text: str) -> set[str]:
    """Whether lowercase text names "ours" (Social, Information & Health, or just "the component agreement") or an "other"."""
    text = re.sub(r"[*_`]+", "", _NEGATED_AGREEMENT_RE.sub(" ", text))
    found = set()
    start = 0
    for match in _COMPONENT_RE.finditer(text):
        if match.group(1):
            found.add("ours" if int(match.group(1)) == 6 else "other")
            start = match.end()
            continue
        # Only the name right before "component": "technical staff in the component agreement" names none.
        name = re.split(r"[^\w\s&,'()/-]|\b(?:of|in|under|by|to|from|with|says|the)\b", text[start:match.start()])[-1]
        start = match.end()
        if not match.group(2):
            ordinary = _ORDINARY_COMPONENT_NAME_RE.fullmatch(name) and _ORDINARY_COMPONENT_AFTER_RE.match(text, match.end())
            if ordinary or "health and safety" in name:
                continue
        ours_m = _OUR_COMPONENT_RE.search(name)
        negated_ours = bool(ours_m and re.search(r"\bnon[\s-]+$", name[: ours_m.start()]))
        ours = bool(ours_m) and not negated_ours
        other = bool(_OTHER_COMPONENT_RE.search(_OUR_COMPONENT_RE.sub("", name)))
        if other:
            found.add("other")
        if ours or (match.group(2) and not other):
            found.add("ours")
    return found


def _agreement_is_named(text: str, document: str) -> bool:
    """Whether lowercase text names this agreement, in full or as the Main or component agreement."""
    name = document.lower()
    if name in text:
        return True
    if "main agreement" in name:
        # The wage scales are part of the Main Agreement. It prints its own name the second way.
        return "main agreement" in text or "main public service agreement" in text
    return document == FULL_COMPONENT_SOURCE and "ours" in _components_named(text)


def _citation_of_quote(quote: str, claim_text: str, support_text: str) -> str:
    """Lowercase text that says where this quote is from: what follows it, its attribution, or the words before it."""
    found: list[tuple[str, bool]] = []
    for text, text_is_support in ((claim_text, False), (support_text, True)):
        text = re.sub("[\u201c\u201d]", '"', text or "").replace("\u2018", "'").replace("\u2019", "'")
        # The claim can also use the same words without quoting them. A block quote needs no quotation marks.
        match = re.search(("" if text_is_support else r'"\s*') + f"({re.escape(quote)})", text)
        if not match:
            continue
        start = match.start(1)
        after = text[start + len(quote):].lstrip('*" \t')
        cited = ""
        cursor = after
        while trailing := re.match(r"[\s*]*[.,;:!?]?[\s*]*(?:\[([^\]]+)\]|\(((?:[^()]|\([^()]*\))+)\))", cursor):
            is_paren = trailing.group(1) is None
            cand = (trailing.group(1) or trailing.group(2)).lower()
            negated_paren = is_paren and bool(
                re.match(r"\s*(?:not|unlike|rather\s+than|instead\s+of|except|without|contrary\s+to)\b", cand)
            )
            if not negated_paren and (
                "agreement" in cand or bool(_components_named(cand)) or _extract_citation_targets(cand, is_citation=True)
            ):
                cited = cand
                break
            if not negated_paren:
                break
            cursor = cursor[trailing.end() :]
        attribution = re.match(r"[^\n]*\n(?:\s*(?:>[^\n]*)?\n)*\s*—([^\n]*)", after)
        if cited:
            found.append((cited, True))
        elif attribution:
            found.append((attribution.group(1).lower(), True))
        elif text[:start].rsplit("\n", 1)[-1].strip(' >"*'):
            prose = _mask_quoted_spans(text[:start].rsplit("\n", 1)[-1].rstrip('"')).lower()
            found.append((_REF_OTHER_LETTER_RE.sub(" ", prose), False))
    # Prefer an explicit citation/attribution that names an agreement or component (claim first if both do).
    explicit_named = next(
        (f for f, is_exp in found if is_exp and ("agreement" in f or bool(_components_named(f)))),
        None,
    )
    if explicit_named is not None:
        return explicit_named
    any_named = next((f for f, _ in found if "agreement" in f or bool(_components_named(f))), None)
    if any_named is not None:
        return any_named
    return found[0][0] if found else _mask_quoted_spans(claim_text or "").lower()


def _without_other_agreements(
    cited: str, candidates: list[tuple[str, set[str]]]
) -> list[tuple[str, set[str]]]:
    """Drop candidates from a BCGEU agreement other than the cited one, if one is cited: they reuse clause numbers."""
    agreements = {d for _, ids in candidates if (d := getattr(ids, "document", "")).startswith("BCGEU ")}
    unnegated = _NEGATED_AGREEMENT_RE.sub(" ", cited)
    named = {d for d in agreements | {FULL_AGREEMENT_SOURCE, FULL_COMPONENT_SOURCE} if _agreement_is_named(unnegated, d)}
    if not named and "other" not in _components_named(unnegated):
        return candidates
    return [(t, ids) for t, ids in candidates if getattr(ids, "document", "") not in agreements - named]


def _parse_context_excerpts(context: str) -> list[tuple[str, set[str]]]:
    """Split retrieved context into (normalized_text, provision_identifiers) excerpts."""
    # One entry per clause: as a single excerpt the whole agreement holds every clause number,
    # so a quote would pass with any citation.
    documents, raw = split_full_documents(context or "")
    if SELECTED_ARTICLES_ENABLED:
        # The list of titles names every article, so a quote found there would pass with any citation.
        before, _, rest = documents.partition(ARTICLE_TITLES_START)
        documents = before + rest.partition(ARTICLE_TITLES_END)[2]
    parts = _AGREEMENT_SECTION_RE.split(documents)
    found = re.split(r"(?=<<<\s*SOURCE:[^>]*>>>)", raw.strip(), flags=re.IGNORECASE)
    if documents:
        # Already covered above, clause by clause for the agreement; an excerpt can span several clauses.
        found = [part for part in found if not _FULL_DOCUMENT_EXCERPT_RE.match(part)]
    clause_count = len(parts)
    parts += found
    excerpts: list[tuple[str, set[str]]] = []
    containers: list[str] = []
    document = ""
    for position, part in enumerate(parts):
        chunk = part.strip()
        if not chunk:
            continue
        source = re.match(r"<<<\s*SOURCE:\s*([^|>]+)", chunk, re.IGNORECASE)
        if source:
            document = source.group(1).strip()
        norm_text = _normalize_for_quote_match(chunk)
        if not norm_text:
            continue
        if position < clause_count:
            container_id = _extract_container_id(chunk)
            heading = _CLAUSE_HEADING_RE.match(chunk)
            if source:
                # A new document is not part of the memorandum before it.
                containers = []
            if container_id:
                containers = _enter_container(containers, chunk, container_id)
                identifiers = set(containers)
            elif _ARTICLE_HEADING_RE.match(chunk):
                containers = []
                identifiers = _extract_provision_identifiers(chunk.splitlines()[0])
            elif heading:
                num = heading.group(1).lower()
                identifiers = _scoped_clause_ids(containers, num)
            elif _CONDUCT_SOURCE_RE.match(chunk):
                # It has no numbered clauses; the numbers in its text are the agreement's.
                identifiers = {_CONDUCT_TARGET}
            elif containers:
                identifiers = set(containers)
            else:
                identifiers = _extract_provision_identifiers(chunk)
        elif _CONDUCT_SOURCE_RE.match(chunk):
            # It has no numbered clauses; the numbers in its text are the agreement's.
            identifiers = {_CONDUCT_TARGET}
        elif side := re.match(rf"<<<\s*SOURCE:\s*({_SIDE_AGREEMENT_RE.pattern}[^|>]*)", chunk, re.IGNORECASE):
            # Cited by name: the clause numbers in its text are mostly the Main Agreement's.
            identifiers = {side.group(1).strip().lower()}
        else:
            identifiers = _extract_raw_excerpt_identifiers(chunk)
        identifiers = _ExcerptIds(identifiers)
        identifiers.document = document
        excerpts.append((norm_text, identifiers))
    return excerpts


def _quote_matches_excerpt_ordered(quote: str, norm_excerpt: str) -> bool:
    """Return True when every ellipsis fragment (including short ones) matches in order in one excerpt."""
    if not norm_excerpt:
        return False
    segments = [
        _normalize_for_quote_match(seg).strip(" \"'.,;:()[]")
        for seg in re.split(r"\.\.\.|…", quote)
    ]
    non_empty = [seg for seg in segments if seg]
    if not non_empty or sum(len(seg) for seg in non_empty) < 8:
        return False
    pos = 0
    for seg in non_empty:
        found = norm_excerpt.find(seg, pos)
        if found == -1:
            return False
        pos = found + len(seg)
    return True


def _citation_matches_excerpt(targets: list[str], excerpt_ids: set[str]) -> bool:
    """Return True when a claim's cited provision identifier matches the excerpt's identifiers."""
    if not targets or not excerpt_ids:
        return False
    for target in targets:
        if target in excerpt_ids:
            return True
        if target.startswith(("mou ", "appendix ", "information appendix ")):
            # Container citation (e.g. "mou 3") matches any scoped clause inside it (e.g. "mou 3 1.1").
            if any(eid.startswith(f"{target} ") for eid in excerpt_ids):
                return True
        elif "." not in target:
            if any(eid.startswith(f"{target}.") for eid in excerpt_ids):
                return True
        else:
            parent = target.split(".", 1)[0]
            if parent in excerpt_ids and not any(
                eid.startswith(f"{parent}.") and eid != target for eid in excerpt_ids
            ):
                return True
    return False


def _mask_quoted_spans(text: str) -> str:
    """Replace double-quoted spans with spaces of equal length so citations inside quotes are ignored."""
    return re.sub(r'"[^"\n]*"', lambda m: " " * len(m.group(0)), text or "")


def _extract_single_citation_target(citation_text: str) -> str | None:
    """Extract the primary normalized provision identifier from one citation match."""
    raw = (citation_text or "").strip().lower()
    if raw == _CONDUCT_TARGET:
        return _CONDUCT_TARGET
    letter = _LETTER_RE.search(raw)
    if letter:
        return f"letter of {letter.group(1)} {letter.group(2)}"
    mou_m = _MOU_CITATION_RE.search(raw)
    if mou_m:
        return f"mou {mou_m.group(1)}"
    info_m = _INFO_APPENDIX_CITATION_RE.search(raw)
    if info_m:
        return f"information appendix {info_m.group(1)}"
    app_m = _APPENDIX_CITATION_RE.search(raw)
    if app_m:
        return f"appendix {app_m.group(1)}"
    num_match = re.search(r"([a-z]?\d+(?:\.\d+)*)", raw)
    return num_match.group(1) if num_match else None


# A number in a list, not a quantity such as "14 days".
_LISTED_NUMBER = (
    r"\d++(?!\.\d)(?!\s+(?:(?:calendar|working|business)\s+)?(?:minutes?|hours?|days?|weeks?|months?|years?)\b)"
)
_SIDE_ITEMS_RE = re.compile(
    rf"\b(?:items?|paragraphs?|clauses?)\s+({_LISTED_NUMBER}"
    rf"(?:\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+|&\s*){_LISTED_NUMBER})++)"  # "++": the whole list or none of it
    # Not "items 2 and 3 of the meeting": what follows "of" must be a document.
    r"(?!\s+of\s+(?!bcgeu 20th |(?:(?!(?:and|or|but|that|which)\b)[\w&'-]+\s+){0,5}?"
    r"(?:bcgeu 20th|agreement|act|regulation|code|component|mo[au]|lo[au]|memorandum|letter)\b))",
    re.IGNORECASE,
)


def _has_container(span: str) -> bool:
    """Whether the numbers belong to an appendix or memorandum, which the citation must keep."""
    return bool(_APPENDIX_CITATION_RE.search(span) or _MOU_CITATION_RE.search(span))


def _expand_item_list(span: str) -> str:
    """Write "Items 2 and 3" in the citation after a quote as "Clause 2, Clause 3", so that each is checked."""
    if _has_container(span):
        return span
    if _SIDE_AGREEMENT_RE.search(span):  # _expand_side_item_numbers splits at commas: "Item 3, 14 days" is one item
        return _SIDE_ITEMS_RE.sub(
            lambda m: "Clause " + re.sub(r"\s*,?\s*(?:and\b|or\b|&)\s*", ", ", m.group(1), flags=re.IGNORECASE), span
        )
    return _SIDE_ITEMS_RE.sub(lambda m: ", ".join(f"Clause {n}" for n in re.findall(r"\d+", m.group(1))), span)


def _extract_citations_before(
    raw_text: str,
    masked_text: str,
    pos: int,
    min_start: int,
) -> list[str]:
    """Return the closest numbered citation before pos in the current sentence/clause, and the Standards of Conduct if named.

    "Items 2 and 3" of a side agreement is one citation, and the quote must be in every item of it.
    """
    masked_clause = _clause_slice_before(raw_text, masked_text, pos, min_start)
    numbered = _extract_citation_targets(masked_clause, include_conduct=False, dedupe=False)
    targets = [numbered[-1]] if numbered else []
    in_side = _SIDE_AGREEMENT_RE.search(masked_clause) and not _has_container(masked_clause)
    if in_side and (lists := list(_SIDE_ITEMS_RE.finditer(masked_clause))):
        after = _MENTIONED_CLAUSE_RE.sub(" ", masked_clause[lists[-1].end():])
        if not _extract_citation_targets(after, include_conduct=False):  # the list is the closest citation
            targets = list(dict.fromkeys(re.findall(r"\d+", lists[-1].group(1))))
    if _CONDUCT_NAME_RE.search(masked_clause):
        targets.append(_CONDUCT_TARGET)
    return targets


_TRAILING_CITATION_SPAN_RE = re.compile(r"^\s*[.,;:!?]?\s*(?:\[([^\]]+)\]|\(((?:[^()]|\([^()]*\))+)\))")
_PAREN_SIDE_CITATION_PREFIX_RE = re.compile(
    r"^\s*(?:(?:see|see also|as per|per|from|under|cf\.)\s+)?(?:the\s+)?bcgeu 20th (?:moa|loa) ",
    re.IGNORECASE,
)
_PAREN_MAIN_CITATION_RE = re.compile(
    r"^\s*(?:(?:see|see also|as per|per|from|under|cf\.)\s+)?(?:the\s+)?(?:bcgeu 20th )?main agreement\b",
    re.IGNORECASE,
)
# "Unlike the Main Agreement, ..." names a document without citing it.
_CONTRAST_BEFORE_NAME = (
    r"\b(?:unlike|contrary to|in contrast to|compared (?:to|with)|rather than|instead of|consistent with|in addition to)"
    r"\s+(?:the\s+)?"
)
_CONTRASTED_MAIN_RE = re.compile(_CONTRAST_BEFORE_NAME + r"(?:bcgeu 20th )?main agreement\b", re.IGNORECASE)


# "The MOA came later, and Article 8.5 says ...": a side agreement has no such number, so the quote is not from it.
_MAIN_CLAUSE_SAYS_RE = re.compile(
    r"\b(?:article|clause|section)\s+\d+\.\d+(?:\(\w+\))*\s+(?:says|states|provides|reads|requires)\W*$", re.IGNORECASE
)


def _names_main_agreement(text: str, *, parenthetical: bool = False) -> bool:
    """Whether a citation, or the words leading to a quote, cite the Main Agreement and do not just mention it."""
    if parenthetical:
        return any(_PAREN_MAIN_CITATION_RE.match(seg) for seg in re.split(r"[;,]", text))
    return "main agreement" in _CONTRASTED_MAIN_RE.sub(" ", text).lower()


def _extract_side_agreement_targets(
    text: str,
    side_names: set[str],
    *,
    citation_span: bool = False,
    parenthetical: bool = False,
) -> list[str]:
    """Extract side-agreement names mentioned in text, longest match first."""
    low = (text or "").lower()
    if not low:
        return []
    if parenthetical and not any(_PAREN_SIDE_CITATION_PREFIX_RE.match(seg) for seg in re.split(r"[;,]", low)):
        return []
    matched: list[str] = []
    masked = low
    if side_names:
        for name in sorted(side_names, key=len, reverse=True):
            pat = re.compile(rf"{re.escape(name)}(?![a-z0-9])")
            source = re.sub(_CONTRAST_BEFORE_NAME + re.escape(name), " ", masked, flags=re.IGNORECASE) if citation_span else masked
            if pat.search(source):
                matched.append(name)
                masked = pat.sub(lambda m: " " * len(m.group(0)), masked)
    if citation_span:
        for m in re.finditer(rf"({_SIDE_AGREEMENT_RE.pattern}[^,;\]\)\n]+)", masked, re.IGNORECASE):
            if re.search(_CONTRAST_BEFORE_NAME + r"$", masked[: m.start()], re.IGNORECASE):
                continue
            unknown = m.group(1).strip()
            if unknown and unknown not in matched:
                matched.append(unknown)
    return matched


def _clause_slice_before(raw_text: str, masked_text: str, pos: int, min_start: int) -> str:
    """Return the masked slice of the current sentence/clause immediately preceding pos."""
    raw_window = raw_text[min_start:pos]
    masked_window = masked_text[min_start:pos]
    clause_offset = 0
    for sep in (";", "\n"):
        sep_idx = raw_window.rfind(sep)
        if sep_idx != -1 and sep_idx + 1 > clause_offset:
            clause_offset = sep_idx + 1
    raw_clause = raw_window[clause_offset:]
    masked_clause = masked_window[clause_offset:]
    spans = _split_prose_sentence_spans(raw_clause + "X")
    if len(spans) > 1:
        last_start, _ = spans[-1]
        if last_start > 0:
            masked_clause = masked_clause[last_start:]
    return masked_clause


def _extract_side_names_before(
    raw_text: str,
    masked_text: str,
    pos: int,
    min_start: int,
    side_names: set[str],
) -> list[str]:
    """Return side-agreement names cited before pos in the current sentence/clause.

    A name given before an earlier quote still covers this one, unless something else is cited in between.
    """
    if not side_names:
        return []
    clause = _clause_slice_before(raw_text, masked_text, pos, min_start)
    if _MAIN_CLAUSE_SAYS_RE.search(clause):
        return []
    names = [
        name for name in _extract_side_agreement_targets(clause, side_names)
        if re.search(
            rf"{re.escape(name)}(?![a-z0-9])",
            re.sub(_CONTRAST_BEFORE_NAME + re.escape(name), " ", clause, flags=re.IGNORECASE),
            re.IGNORECASE,
        )
    ]
    if names:
        last_end = max(
            (m.end() for n in names for m in re.finditer(re.escape(n), clause, re.IGNORECASE)),
            default=0,
        )
        tail = clause[last_end:]
        if _names_main_agreement(tail) or _extract_citation_targets(_MENTIONED_CLAUSE_RE.sub(" ", tail)):
            return []
        return names
    if not min_start or _names_main_agreement(clause) or _extract_citation_targets(clause):
        return names
    # Stop inheritance if an earlier quote in the same sentence/clause cites the Main Agreement,
    # a numbered target without a side-agreement name, or a different side agreement.
    raw_masked = _mask_quoted_spans(raw_text)
    sent_slice = _clause_slice_before(raw_masked, raw_masked, pos, 0)
    sent_start = pos - len(sent_slice)
    prev_end = sent_start
    recurse_from = 0
    active_prose_side: set[str] = set()
    for qm in re.finditer(r'"[^"\n]*"', raw_text[sent_start:pos]):
        q_start = sent_start + qm.start()
        q_end = sent_start + qm.end()
        trail = _TRAILING_CITATION_SPAN_RE.match(raw_text[q_end:pos])
        pre_start = prev_end
        pre_q = _clause_slice_before(raw_masked, raw_masked, q_start, pre_start)
        prev_end = q_end + (trail.end() if trail else 0)
        prose_side = {
            n for n in _extract_side_agreement_targets(pre_q, side_names)
            if re.search(
                rf"{re.escape(n)}(?![a-z0-9])",
                re.sub(_CONTRAST_BEFORE_NAME + re.escape(n), " ", pre_q, flags=re.IGNORECASE),
                re.IGNORECASE,
            )
        }
        if prose_side:
            active_prose_side = prose_side
        if not trail:
            continue
        is_paren = trail.group(1) is None
        inner = trail.group(2) if is_paren else trail.group(1)
        if _names_main_agreement(inner, parenthetical=is_paren):
            return []
        trail_side = _extract_side_agreement_targets(inner, side_names, citation_span=True, parenthetical=is_paren)
        if not trail_side:
            if _extract_citation_targets(inner, is_citation=True):
                return []
            continue
        if active_prose_side and not set(trail_side).issubset(active_prose_side):
            return []
        if prose_side:
            recurse_from = pre_start
    trail_no_nl = _TRAILING_CITATION_SPAN_RE.pattern[1:].replace(r"\s*", r"[ \t]*")
    without_quotes = re.sub(  # nor the citations that follow them
        rf'"[^"\n]*"(?:{trail_no_nl})?', lambda m: " " * len(m.group(0)), raw_text
    )
    if without_quotes == raw_text:
        return []
    return _extract_side_names_before(without_quotes, without_quotes, pos, recurse_from, side_names)


_NEGATED_NOTE_RE = re.compile(
    r"\s*(?:not|unlike|rather\s+than|instead\s+of|except|without|contrary\s+to)\b", re.IGNORECASE
)


def _extract_trailing_citation_targets(text: str, pos: int) -> tuple[list[str], int]:
    """Extract citation identifiers and consumed offset from an immediate post-quote [...] or (...) annotation."""
    cursor = pos
    consumed = 0
    while match := re.match(r"^[\s*]*[.,;:!?]?[\s*]*(?:\[([^\]]+)\]|\(((?:[^()]|\([^()]*\))+)\))", text[cursor:]):
        is_paren = match.group(1) is None
        inner = match.group(2) if is_paren else match.group(1)
        consumed += match.end()
        cursor += match.end()
        targets = _extract_citation_targets(_expand_item_list(inner), is_citation=True)
        if is_paren and _NEGATED_NOTE_RE.match(inner):
            continue
        if targets:
            return targets, consumed
        return [], consumed
    return [], consumed


def _extract_trailing_citation_side_names(text: str, pos: int, side_names: set[str]) -> list[str]:
    """Extract side-agreement names from an immediate post-quote [...] or (...) annotation."""
    match = _TRAILING_CITATION_SPAN_RE.match(text[pos:])
    if not match:
        return []
    is_paren = match.group(1) is None
    inner = match.group(1) if not is_paren else match.group(2)
    return _extract_side_agreement_targets(
        inner, side_names, citation_span=True, parenthetical=is_paren
    )


# "[Item 3]", "(see Clauses 2 and 3)", "[Appendix A]": a part of a document named elsewhere. Anything else beside the
# number may name another document, so it does not count. Articles are left out: side agreements have none.
_BARE_PART_RE = re.compile(
    r"\s*(?:(?:see|see also|under|per|as per)\s+)?(?:the\s+)?"
    r"(?:(?:items?|paragraphs?|paras?|clauses?|sections?|ss?|pages?|pp?)\b\.?|appendix\s+[a-z0-9]+\b|and\b|or\b"
    r"|\d+(?:\.\d+)*|\([a-z0-9]+\)|[,;&.\s])++",  # "++": a long list that fails must not be tried every other way
    re.IGNORECASE,
)
# "(the Employment Standards Act)" cites it. "(signed beside the Main Agreement)" only mentions it.
_PAREN_DOCUMENT_RE = re.compile(
    r"\s*(?:(?:[Ss]ee|also|[Uu]nder|[Pp]er|[Aa]s per|[Ff]rom|[Ii]n|[Bb]y|[Pp]ursuant to|[Aa]ccording to|and|or|&)\s+)*"
    r"(?:(?:(?:[Ii]tems?|[Pp]aragraphs?|[Cc]lauses?|[Ss]ections?|[Ss]\.)\s*)?\d[\d.()a-z]*"
    r"(?:\s+(?:and|or|&)\s+\d[\d.()a-z]*)*\s+(?:of|and|or|&)\s+)?(?:[Tt]he\s+)?"
    r"(?:(?:[A-Z][\w&'.-]*\s+(?:(?:of|and|for|the)\s+)*)*?(?:Agreement|Act|Regulation|Code|Component)\b"
    r"|(?<=the )(?:(?!of\b)[a-z'-]+\s+){1,3}?(?:agreement|act|regulation|code|component)\b)"  # "the collective agreement"
)
# "[Item 3 of the Wildfire MOA]": a short name, checked against the side agreement the sentence names.
_SHORT_SIDE_NAME_RE = re.compile(
    r"\bof\s+(?:the|this|that)\s+((?:[\w&'-]+\s+){0,6}?)(mo[au]|memorandum|lo[au]|letter|agreement)\b"
    r"(?:\s+of\s+(?:agreement|understanding)\b)?",
    re.IGNORECASE,
)
_PART_NUMBER_RE = re.compile(
    r"\b(?:items?|paragraphs?|paras?|clauses?|articles?|sections?|ss?\.)\s*\d", re.IGNORECASE
)


def _strip_short_side_names(span: str, named: Iterable[str]) -> str:
    """Remove "of the Wildfire MOA" when a named side agreement is of that kind and its name has those words."""
    words = [set(re.findall(r"[\w&'-]+", name.lower())) for name in named]

    def _strip(match: re.Match[str]) -> str:
        noun = match.group(2).lower()
        kind = {"m": "moa", "l": "loa"}.get(noun[0])
        needed = {*match.group(1).lower().split(), *([kind] if kind else [])}
        return " " if any(needed <= name for name in words) else match.group()

    return _SHORT_SIDE_NAME_RE.sub(_strip, span)


def _cites_another_document(
    span: str, side_names: set[str], *, parenthetical: bool, named: Iterable[str] = ()
) -> bool:
    """Whether the annotation after a quote cites a document other than the side agreement quoted, such as an Act.

    `named` holds the side agreements that the citation, sentence or attribution of the quote names.
    """
    if _names_main_agreement(span, parenthetical=parenthetical):
        return True
    for name in sorted(side_names, key=len, reverse=True):
        span = re.sub(r"(?:\bof\s+(?:the\s+)?)?" + re.escape(name), " ", span, flags=re.IGNORECASE)
    # "[BCGEU 20th MOA Unknown Agreement, Clause 3]": one not in context is caught when the quote is not found in it.
    span = re.sub(r"^\s*" + _SIDE_AGREEMENT_RE.pattern + r"[^,;\n]+", " ", span, flags=re.IGNORECASE)
    span = _strip_short_side_names(span, named or (side_names if len(side_names) == 1 else ()))
    if not parenthetical and _CITED_DOCUMENT_RE.search(span):
        return True
    return any(  # segment by segment: "Item 3, 14 days" is a part and a remark
        not _BARE_PART_RE.fullmatch(segment)
        if _PART_NUMBER_RE.search(segment) or _extract_citation_targets(segment, is_citation=True)
        else parenthetical and _PAREN_DOCUMENT_RE.match(segment)
        for segment in re.split(r"[;,]", span)
    )


def _trailing_span_cites_another_document(text: str, pos: int, side_names: set[str], named: Iterable[str]) -> bool:
    """Whether the trailing [...] or (...) annotation cites a document that is not a side agreement. Skips "(not Clause 2)"."""
    while match := _TRAILING_CITATION_SPAN_RE.match(text[pos:]):
        is_paren = match.group(1) is None
        inner = match.group(2) if is_paren else match.group(1)
        if not (is_paren and _NEGATED_NOTE_RE.match(inner)):
            return _cites_another_document(inner, side_names, parenthetical=is_paren, named=named)
        pos += match.end()
    return False


def _merge_bound_targets(
    primary_targets: list[str],
    secondary_targets: list[str],
) -> tuple[list[str], bool]:
    """Check agreement between primary and secondary citation targets, keeping the most specific compatible one."""
    if not primary_targets:
        return secondary_targets, False
    numbered = [t for t in secondary_targets if t != _CONDUCT_TARGET]
    if primary_targets == [_CONDUCT_TARGET]:
        return primary_targets + numbered, False  # the quote may come from either
    conflict = any(
        not any(_is_same_or_child_target(t, pt) for pt in primary_targets)
        for t in numbered
    )
    if conflict or not numbered:
        return primary_targets, conflict
    # If secondary is strictly more specific than a compatible primary (e.g. "mou 3 1.2" vs "mou 3"), keep it.
    merged: list[str] = []
    for pt in primary_targets:
        more_specific = [
            st for st in numbered if st.startswith(f"{pt}.") or st.startswith(f"{pt} ")
        ]
        if more_specific:
            for st in more_specific:
                if st not in merged:
                    merged.append(st)
        elif pt not in merged:
            merged.append(pt)
    return merged, False


def _merge_bound_side_names(
    post_side: list[str],
    pre_side: list[str],
    post_targets: list[str],
    *,
    post_main: bool = False,
) -> list[str]:
    """Prefer a quote's own trailing side-agreement name; keep prose side name for bare item/appendix refs."""
    if post_side:
        return post_side
    if post_main:
        return []
    if post_targets:
        if pre_side and all(t.isdigit() or t.startswith("appendix ") for t in post_targets):
            return pre_side
        return []
    return pre_side


_MENTIONED_CLAUSE_RE = re.compile(
    r"\b(?:(?:made|signed|agreed|negotiated|reached|established)\s+(?:under|pursuant\s+to)|beside|besides|unlike|despite|"
    r"notwithstanding|outside|in\s+addition\s+to|instead\s+of)\s+((?:clause|article|section)\s+\d+\.\d+(?:\(\w+\))*)"
    r"(?!\.?\d|\()(?!\s+of\b)",
    re.IGNORECASE,
)


def _without_mentioned_clauses(targets: list[str], prose: str, side_names: list[str]) -> list[str]:
    """Drop a Main Agreement clause the words before a quote only mention: "The <side agreement>, made under Clause 31.4, says".

    Side agreements have no such numbers, so any other use of one is a wrong citation and must stay to be rejected.
    """
    if not side_names:
        return targets
    mentioned = {t for clause in _MENTIONED_CLAUSE_RE.findall(prose) for t in _extract_citation_targets(clause, is_citation=True)}
    cited = _extract_citation_targets(_MENTIONED_CLAUSE_RE.sub(" ", prose), is_citation=True)
    return [t for t in targets if t not in mentioned or t in cited]


def _extract_blockquote_quote_and_targets(
    body: str,
    side_names: set[str] | None = None,
    named: Iterable[str] = (),
) -> list[tuple[str, list[str], bool, list[str], bool]]:
    """Extract every quote (or full unquoted body), its citation targets, side names, and if it cites the Main Agreement."""
    known_side = side_names or set()
    inline_matches = list(_INLINE_QUOTE_RE.finditer(body))
    if inline_matches:
        masked_body = _mask_quoted_spans(body)
        prev_quote_end = 0
        extracted: list[tuple[str, list[str], bool, list[str], bool]] = []
        for match in inline_matches:
            quote_text = match.group(1).strip()
            pre_targets = _extract_citations_before(body, masked_body, match.start(), prev_quote_end)
            pre_side = _extract_side_names_before(body, masked_body, match.start(), prev_quote_end, known_side)
            pre_targets = _without_mentioned_clauses(pre_targets, masked_body[prev_quote_end:match.start()], pre_side)
            post_targets, post_consumed = _extract_trailing_citation_targets(body, match.end())
            post_side = _extract_trailing_citation_side_names(body, match.end(), known_side)
            post_main = _trailing_span_cites_another_document(body, match.end(), known_side, post_side or pre_side or named)
            main_conflict = bool(post_side) and post_main
            # A side agreement named in the quote's own sentence outweighs a sentence before it about the Main Agreement.
            lead = (
                _clause_slice_before(body, masked_body, match.start(), prev_quote_end)
                if pre_side
                else masked_body[prev_quote_end:match.start()]
            )
            cites_main = post_main or _names_main_agreement(lead)
            prev_quote_end = match.end() + post_consumed
            line_targets, line_conflict = _merge_bound_targets(post_targets, pre_targets)
            line_side = _merge_bound_side_names(post_side, pre_side, post_targets, post_main=post_main)
            extracted.append((quote_text, line_targets, line_conflict or main_conflict, line_side, cites_main))
        return extracted

    line_targets: list[str] = []
    line_side: list[str] = []
    cites_main = False
    trail_m = re.search(r"\s*[.,;:!?]?\s*(?:\[([^\]]+)\]|\(((?:[^()]|\([^()]*\))+)\))\s*$", body)
    if trail_m:
        is_paren = trail_m.group(1) is None
        inner_trail = trail_m.group(1) if not is_paren else trail_m.group(2)
        if is_paren and _NEGATED_NOTE_RE.match(inner_trail):
            return _extract_blockquote_quote_and_targets(body[: trail_m.start()], side_names, named)
        line_targets = _extract_citation_targets(_expand_item_list(inner_trail), is_citation=True)
        line_side = _extract_side_agreement_targets(
            inner_trail, known_side, citation_span=True, parenthetical=is_paren
        )
        cites_main = _cites_another_document(
            inner_trail, known_side, parenthetical=is_paren, named=line_side or named
        )
        if line_targets or line_side or cites_main:
            body = body[: trail_m.start()]
    return [(body.strip().strip('"').strip(), line_targets, cites_main and bool(line_side), line_side, cites_main)]


def _group_support_blockquotes(
    support_lines: list[str],
    side_names: set[str] | None = None,
) -> list[tuple[list[str], list[str], list[str], bool]]:
    """Group contiguous '>' blockquote lines with their immediately following '—' attribution targets and side names."""
    known_side = side_names or set()
    groups: list[tuple[list[str], list[str], list[str], bool]] = []
    idx = 0
    while idx < len(support_lines):
        stripped = support_lines[idx].strip()
        if not stripped.startswith(">"):
            idx += 1
            continue
        bq_lines: list[str] = []
        while idx < len(support_lines) and support_lines[idx].strip().startswith(">"):
            bq_lines.append(support_lines[idx].strip().lstrip(">").strip())
            idx += 1
        attr_targets: list[str] = []
        attr_side: list[str] = []
        attr_saw_main = False
        while idx < len(support_lines):
            cur = support_lines[idx].strip()
            if cur.startswith("—"):
                line_side = [
                    s for s in _extract_side_agreement_targets(support_lines[idx], known_side, citation_span=True)
                    if re.search(
                        rf"{re.escape(s)}(?![a-z0-9])",
                        re.sub(_CONTRAST_BEFORE_NAME + re.escape(s), " ", support_lines[idx], flags=re.IGNORECASE),
                        re.IGNORECASE,
                    )
                ]
                line_targets = _extract_citation_targets(support_lines[idx], is_citation=True)
                for t in _without_mentioned_clauses(line_targets, support_lines[idx], line_side):
                    if t not in attr_targets:
                        attr_targets.append(t)
                for s in line_side:
                    if s not in attr_side:
                        attr_side.append(s)
                if _names_main_agreement(support_lines[idx]):
                    attr_saw_main = True
                idx += 1
            elif not cur:
                lookahead = idx + 1
                while lookahead < len(support_lines) and not support_lines[lookahead].strip():
                    lookahead += 1
                if lookahead < len(support_lines) and support_lines[lookahead].strip().startswith("—"):
                    idx = lookahead
                else:
                    break
            else:
                break
        groups.append((bq_lines, attr_targets, attr_side, attr_saw_main))
    return groups


def _extract_quote_bindings(
    claim_text: str,
    support_text: str,
    side_names: set[str] | None = None,
) -> list[tuple[str, list[str], bool, list[str]]]:
    """Return (quote_text, bound_targets, has_conflict, bound_side_names) for every quote in claim + support."""
    def _norm_quotes(raw: str) -> str:
        return (
            (raw or "")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2018", "'")
            .replace("\u2019", "'")
        )

    known_side = side_names or set()
    norm_claim = _norm_quotes(claim_text)
    masked_claim = _mask_quoted_spans(norm_claim)
    norm_support = _norm_quotes(support_text)
    results: list[tuple[str, list[str], bool, list[str]]] = []
    prev_quote_end = 0

    for match in _INLINE_QUOTE_RE.finditer(norm_claim):
        quote = match.group(1).strip()
        pre_targets = _extract_citations_before(norm_claim, masked_claim, match.start(), prev_quote_end)
        pre_side = _extract_side_names_before(norm_claim, masked_claim, match.start(), prev_quote_end, known_side)
        pre_targets = _without_mentioned_clauses(pre_targets, masked_claim[prev_quote_end:match.start()], pre_side)
        post_targets, post_consumed = _extract_trailing_citation_targets(norm_claim, match.end())
        post_side = _extract_trailing_citation_side_names(norm_claim, match.end(), known_side)
        post_main = _trailing_span_cites_another_document(norm_claim, match.end(), known_side, post_side or pre_side)
        main_conflict = bool(post_side) and post_main
        prev_quote_end = match.end() + post_consumed
        bound, has_conflict = _merge_bound_targets(post_targets, pre_targets)
        bound_side = _merge_bound_side_names(post_side, pre_side, post_targets, post_main=post_main)
        results.append((quote, bound, has_conflict or main_conflict, bound_side))

    bq_groups = _group_support_blockquotes(norm_support.splitlines(), known_side)
    claim_targets = _extract_citations_before(norm_claim, masked_claim, len(norm_claim), 0)
    claim_side = _extract_side_names_before(norm_claim, masked_claim, len(norm_claim), prev_quote_end, known_side)
    claim_targets = _without_mentioned_clauses(claim_targets, masked_claim, claim_side)
    single_group = len(bq_groups) == 1
    for bq_lines, group_attr_targets, group_attr_side, group_cites_main in bq_groups:
        for body in bq_lines:
            bq_items = _extract_blockquote_quote_and_targets(body, known_side, group_attr_side or claim_side)
            multi_on_line = len(bq_items) > 1
            for quote_text, line_targets, line_conflict, line_side, cites_main in bq_items:
                if len(quote_text) < 8:
                    continue
                if multi_on_line and any(t != _CONDUCT_TARGET for t in line_targets):
                    secondary = claim_targets if single_group else []
                    numbered_attr = [gt for gt in group_attr_targets if gt != _CONDUCT_TARGET]
                    compatible_attr = [
                        gt for gt in numbered_attr if any(_is_same_or_child_target(lt, gt) for lt in line_targets)
                    ]
                    attr_conflict = bool(numbered_attr) and not compatible_attr
                    combined_attr, _ = _merge_bound_targets(line_targets, compatible_attr)
                else:
                    combined_attr = list(dict.fromkeys([*line_targets, *group_attr_targets]))
                    secondary = claim_targets if (single_group or not combined_attr) else []
                    attr_conflict = False
                if line_side:
                    bound_side = line_side
                elif (
                    group_attr_side and not cites_main and _CONDUCT_TARGET not in line_targets
                    and (not multi_on_line or all(t.isdigit() or t.startswith("appendix ") for t in line_targets))
                ):
                    bound_side = group_attr_side  # "[Clause 3]" beside the quote, the agreement's name below it
                elif line_targets:
                    bound_side = []
                elif group_attr_side:
                    bound_side = group_attr_side
                elif group_attr_targets or cites_main or group_cites_main:
                    # Cited to the Main Agreement, so not to a side agreement the claim names.
                    bound_side = []
                elif single_group or not combined_attr:
                    bound_side = claim_side
                else:
                    bound_side = []
                bound, has_conflict = _merge_bound_targets(combined_attr, secondary)
                side_attr_conflict = bool(
                    line_side and group_attr_side and set(line_side) != set(group_attr_side)
                )
                side_conduct_conflict = bool(group_attr_side) and _CONDUCT_TARGET in line_targets
                side_main_conflict = (
                    (bool(group_attr_side) and (group_cites_main or cites_main))
                    or (bool(line_side) and group_cites_main)
                )
                if (side_main_conflict or side_conduct_conflict) and not bound_side:
                    bound_side = group_attr_side
                results.append((
                    quote_text,
                    bound,
                    has_conflict or line_conflict or attr_conflict or side_attr_conflict or side_conduct_conflict or side_main_conflict,
                    bound_side,
                ))

    return results


def _extract_quotes_with_local_citations(
    claim_text: str,
    support_text: str,
) -> list[tuple[str, list[str], bool]]:
    """Return (quote_text, bound_targets, has_conflict) for every quote in claim + support."""
    return [(q, t, c) for q, t, c, _ in _extract_quote_bindings(claim_text, support_text)]


def _consume_trailing_annotations(text: str, pos: int) -> int:
    """Advance past trailing [citation] / [UNGROUNDED ...] / (reason) groups attached to a sentence."""
    cursor = pos
    while cursor < len(text):
        match = _TRAILING_ANNOTATION_RE.match(text[cursor:])
        if not match:
            break
        snippet = match.group(0).strip()
        if snippet.startswith("[") or snippet.startswith("("):
            cursor += match.end()
        else:
            break
    return cursor


def _split_prose_sentence_spans(line: str) -> list[tuple[int, int]]:
    """Return exact (start, end) character spans for sentences in line without stripping source offsets."""
    text = line or ""
    if not text.strip():
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    in_quotes = False
    skip_until = 0
    normalized = text.replace("\u201c", '"').replace("\u201d", '"')
    n = len(normalized)
    for idx, ch in enumerate(normalized):
        if idx < skip_until:
            continue
        if ch == '"':
            was_in_quotes = in_quotes
            in_quotes = not in_quotes
            if was_in_quotes and idx > 0 and normalized[idx - 1] in ".!?":
                end_pos = _consume_trailing_annotations(text, idx + 1)
                tail = text[end_pos:].lstrip()
                if end_pos > idx + 1 or (idx + 1 < n and normalized[idx + 1] in " \t"):
                    if tail and (tail[0].isupper() or tail[0] in "\"'([*_"):
                        spans.append((start, end_pos))
                        start = end_pos
                        skip_until = end_pos
            continue
        if in_quotes or ch not in ".!?":
            continue
        if idx + 1 < n and normalized[idx + 1] not in " \t":
            continue
        fragment = text[start : idx + 1]
        if ch == "." and _ABBREV_END_RE.search(fragment.strip()):
            continue
        end_pos = _consume_trailing_annotations(text, idx + 1)
        tail = text[end_pos:].lstrip()
        if tail and not tail[0].isupper() and tail[0] not in "\"'([*_":
            continue
        spans.append((start, end_pos))
        start = end_pos
        skip_until = end_pos
    if text[start:].strip():
        spans.append((start, n))
    return spans


def _split_prose_sentences(line: str) -> list[str]:
    """Split a markdown prose line into sentences while keeping quotes and trailing citations attached."""
    text = line or ""
    return [text[s:e].strip() for s, e in _split_prose_sentence_spans(text) if text[s:e].strip()]


def _is_structural_nonclaim_line(line: str) -> bool:
    """Return True only for structural markdown lines or recognized metadata headers."""
    stripped = line.strip()
    if not stripped or stripped.startswith((">", "#", "---", "—")):
        return True
    lower = stripped.lower()
    if any(
        lower.startswith(prefix)
        for prefix in (
            "**articles considered",
            "**draft status",
            "**thin-facts checkpoint",
            "**applicable test",
            "**fact-to-element mapping",
            "**missing or uncertain elements",
        )
    ):
        return True
    return False


def _is_skipped_intake_meta_note(unit: str, *, is_rebuttal: bool, management_skipped: bool) -> bool:
    """Return True for a sentence stating an optional intake step was skipped rather than asserting a claim."""
    lower = (unit or "").strip().lower()
    if "no contract violation is asserted" in lower:
        return True
    if is_rebuttal and management_skipped and any(
        phrase in lower
        for phrase in (
            "no management response",
            "management response was skipped",
            "no management claims",
            "management claims were not provided",
        )
    ):
        return True
    return False


def _has_existing_ungrounded_flag(unit: str) -> bool:
    """Return True only when a claim unit already carries the explicit UNGROUNDED_CLAIM_FLAG marker."""
    return UNGROUNDED_CLAIM_FLAG.lower() in (unit or "").lower()


_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_UNIT_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_COMPOUND_NUMBER_WORD_RE = re.compile(
    r"\b(" + "|".join(_TENS_WORDS) + r")(?:-|\s+)(" + "|".join(_UNIT_WORDS) + r")\b",
    re.IGNORECASE,
)
_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}
_NUMBER_WORD_RE = re.compile(
    r"\b(" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_NUMERIC_REQUIREMENT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:-|\s+)?(?:(?:calendar|working|business)\s+)?(day|week|month|year|hour|minute|percent|%)(?:s)?(?:(?:'s|’s|'|’)?\s+([a-z]+))?",
    re.IGNORECASE,
)
_INCIDENT_FACT_NOUNS = frozenset(
    {
        "suspension",
        "suspensions",
        "warning",
        "warnings",
        "discipline",
        "employee",
        "employees",
        "member",
        "members",
        "service",
        "tenure",
        "absence",
        "absences",
        "incident",
        "shift",
        "shifts",
    }
)
_REQUIREMENT_CONTEXT_CUES = (
    "owed",
    "owe",
    "owes",
    "require",
    "requires",
    "required",
    "must",
    "shall",
    "entitled",
    "entitlement",
    "within",
    "at least",
    "minimum",
    "maximum",
    "prior",
    "advance",
    "notice",
    "deadline",
    "limit",
    "waiting",
)
_OBLIGATION_SUPPORT_CONCEPTS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:written\s+|advance\s+|prior\s+)?notice\b|\bnotify\b|\bnotification\b"), ("notice", "notify", "notified", "notification", "advise", "inform")),
    (re.compile(r"\b(?:union\s+)?(?:consent|approval)\b"), ("consent", "approval", "approve", "agree", "agreement", "concur")),
    (re.compile(r"\bin writing\b|\bwritten\s+(?:notice|approval|consent|warning|reasons|response)\b"), ("written", "writing")),
    (re.compile(r"\bjust cause\b"), ("just cause", "cause")),
    (re.compile(r"\b(?:steward|representation)\b"), ("steward", "represent", "representation", "representative")),
    (re.compile(r"\b(?:overtime|callout|call-out)\b"), ("overtime", "callout", "call-out", "cto")),
    (re.compile(r"\bseniority\b"), ("seniority", "senior")),
    (re.compile(r"\bvacation\b"), ("vacation", "annual leave")),
    (re.compile(r"\bbereavement\b"), ("bereavement",)),
    (re.compile(r"\baccommodat(?:e|ion)\b"), ("accommodate", "accommodation", "disability", "bfor")),
    (re.compile(r"\bcontracting out\b"), ("contracting out", "contractor")),
    (re.compile(r"\bseverance\b"), ("severance",)),
    (re.compile(r"\bbump(?:ing)?\b"), ("bump", "bumping")),
    (re.compile(r"\bconsult(?:ation)?\b"), ("consult", "consultation")),
    (re.compile(r"\b(?:shift\s+schedule|schedule\s+change|shift\s+notice)\b"), ("schedule", "schedules", "shift", "shifts", "hours of work")),
)


def _normalize_numbers_for_support(text: str) -> str:
    norm = _normalize_for_quote_match(text)
    norm = _COMPOUND_NUMBER_WORD_RE.sub(
        lambda m: str(_TENS_WORDS[m.group(1).lower()] + _UNIT_WORDS[m.group(2).lower()]),
        norm,
    )
    return _NUMBER_WORD_RE.sub(lambda m: _NUMBER_WORDS[m.group(1).lower()], norm)


def _assertion_supported_by_excerpts(
    claim_text: str,
    matched_quotes_and_excerpts: list[tuple[str, list[tuple[str, set[str]]]]],
) -> bool:
    """Verify substantive assertions outside quotes (numeric/time limits and key obligations) align with matched quotes/excerpts."""
    norm_claim = (
        (claim_text or "")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    outside = _mask_quoted_spans(norm_claim)
    outside = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", outside)
    outside_norm = _normalize_numbers_for_support(outside)
    if not outside_norm:
        return True

    support_parts: list[str] = []
    for quote, excerpt_hits in matched_quotes_and_excerpts:
        support_parts.append(_normalize_numbers_for_support(quote))
        for excerpt_norm, _ in excerpt_hits:
            support_parts.append(_normalize_numbers_for_support(excerpt_norm))
    support_corpus = " ".join(support_parts)

    for match in _NUMERIC_REQUIREMENT_RE.finditer(outside_norm):
        num = match.group(1)
        unit = match.group(2).lower()
        followed_by = (match.group(3) or "").lower()
        pre_window = outside_norm[max(0, match.start() - 40) : match.start()]
        if followed_by in _INCIDENT_FACT_NOUNS and not any(cue in pre_window for cue in _REQUIREMENT_CONTEXT_CUES):
            continue
        if unit in ("%", "percent"):
            pattern = rf"(?:\b{re.escape(num)}\s*(?:%|percent)\b|{re.escape(num)}%)"
        else:
            pattern = rf"\b{re.escape(num)}\s*(?:-|\s+)?(?:(?:calendar|working|business)\s+)?{re.escape(unit)}s?\b"
        if not re.search(pattern, support_corpus):
            return False

    for concept_re, support_tokens in _OBLIGATION_SUPPORT_CONCEPTS:
        if concept_re.search(outside_norm):
            if not any(tok in support_corpus for tok in support_tokens):
                return False

    return True


_NON_LIST_ITEM_PREFIXES = frozenset({
    "appendix", "paragraph", "item", "clause", "section", "article", "mou", "group",
})


def _is_list_item_marker(text: str, pos: int) -> bool:
    prev = (text[:pos].rstrip().rsplit(None, 1)[-1:] or [""])[0]
    return prev not in _NON_LIST_ITEM_PREFIXES


def _quote_is_in_item(quote: str, target: str, norm_text: str) -> bool:
    """Whether all of a quote is in the cited item ("3.") or appendix of a side agreement. They have no "31.4" clauses."""
    fragments = [_normalize_for_quote_match(f).strip(" \"'.,;:()[]") for f in re.split(r"\.\.\.|…", quote)]
    start = next((f for f in fragments if f), "")
    if not start:
        return False
    prefix_b = r"(?<![a-z0-9])" if start[0].isalnum() else ""
    suffix_b = r"(?![a-z0-9])" if start[-1].isalnum() else ""
    next_pat = re.compile(
        r"#+ appendix \w+" + (rf"|(?:^|\s)(?:1|{int(target) + 1})\.(?=\s|$)" if target.isdigit() else "")
    )
    for found in re.finditer(f"{prefix_b}{re.escape(start)}{suffix_b}", norm_text):
        before = norm_text[: found.start() + len(target) + 2]  # the quote may begin with its item's number
        own_number = len(target) + 1 if norm_text.startswith(f"{target}.", found.start()) else 0
        after_pos = None
        for nm in next_pat.finditer(norm_text, found.start() + own_number):
            if nm.group(0).startswith("#") or _is_list_item_marker(norm_text, nm.start()):
                after_pos = nm.start()
                break
        if not _quote_matches_excerpt_ordered(quote, norm_text[found.start() : after_pos]):
            continue
        appendix = None
        for appendix in re.finditer(r"#+ (appendix \w+)", before):
            pass
        if not target.isdigit():
            if appendix and appendix.group(1) == target:
                return True
            continue
        numbered = before[appendix.end():] if appendix else before
        markers = [
            int(mm.group(1))
            for mm in re.finditer(r"(?:^|\s)(\d{1,2})\.(?=\s|$)", numbered)
            if _is_list_item_marker(numbered, mm.start())
        ]
        if int(target) in markers:
            since = markers[len(markers) - markers[::-1].index(int(target)):]
            if not {1, int(target) + 1} & set(since):  # 1 when the numbering starts again
                return True
    return False


# "[Item 2]" anywhere; "(Item 2)" only after a quote or at the end of a line, so that no quoted words change.
_BARE_ITEM_CITATION_RE = re.compile(
    r"(\[\s*|(?<=[\"\u201d] )\(\s*|\((?=[^()\n]*\)[.,;]?[ \t]*$))(?:item|paragraph)\s+(?=\d)", re.IGNORECASE | re.MULTILINE
)


def _name_bare_items(text: str, named: list[str]) -> str:
    """Put the side agreement's name into "[Item 2]" when it stands elsewhere.

    With several, it is the last one before it on its line, else the next one below it in the same
    block (before any blank line). Skips double-quoted spans and blocks attributed to Main Agreement
    or Standards of Conduct without a side agreement name.
    """
    names = re.compile("|".join(re.escape(n) for n in sorted(named, key=len, reverse=True)), re.IGNORECASE)
    quoted_spans = [(q.start(), q.end()) for q in re.finditer(r'["\u201c][^"\u201d\n]*["\u201d]', text)]

    def _group_bounds(pos: int) -> tuple[str, int]:
        """Return (group_attr_text, group_end_offset) for the quote/attribution group containing pos."""
        nl = text.find("\n", pos)
        if nl == -1:
            return "", len(text)
        cursor = nl + 1
        seen_attr = False
        attr_lines: list[str] = []
        while cursor < len(text):
            end = text.find("\n", cursor)
            if end == -1:
                end = len(text)
            stripped = text[cursor:end].strip()
            if not stripped:
                # Match _group_support_blockquotes: look past blank lines for following '—' lines.
                look = end + 1 if end < len(text) else len(text)
                while look < len(text):
                    lend = text.find("\n", look)
                    if lend == -1:
                        lend = len(text)
                    lstripped = text[look:lend].strip()
                    if lstripped:
                        break
                    look = lend + 1 if lend < len(text) else len(text)
                if look < len(text) and text[look : text.find("\n", look) if text.find("\n", look) != -1 else len(text)].strip().startswith("—"):
                    cursor = look
                    continue
                break
            if stripped.startswith(">"):
                if seen_attr:
                    break
            elif stripped.startswith("—"):
                seen_attr = True
                attr_lines.append(stripped[1:])
            else:
                break
            cursor = end + 1 if end < len(text) else len(text)
        return "\n".join(attr_lines), cursor

    def _uncontrasted_matches(segment: str) -> list[re.Match[str]]:
        return [
            sm for sm in names.finditer(segment)
            if not re.search(_CONTRAST_BEFORE_NAME + r"$", segment[: sm.start()], re.IGNORECASE)
        ]

    def _block_is_non_side(attr: str) -> bool:
        return bool(attr) and not _uncontrasted_matches(attr)

    def _prev_line_is_non_side(line_start: int) -> bool:
        prev_end = line_start - 1
        while prev_end >= 0:
            prev_start = text.rfind("\n", 0, prev_end) + 1
            prev = text[prev_start:prev_end].strip()
            if not prev:
                return False
            if prev.startswith(">"):
                prev_end = prev_start - 1
                continue
            last_sent = next((s for s in reversed(re.split(r"(?<!\d)\.(?!\d)", prev)) if s.strip()), "")
            return bool(_names_main_agreement(last_sent) or _CONDUCT_NAME_RE.search(last_sent)) and not _uncontrasted_matches(last_sent)
        return False

    def named_item(m: re.Match[str]) -> str:
        if any(s <= m.start() < e for s, e in quoted_spans):
            return m.group(0)
        line_start = text.rfind("\n", 0, m.start()) + 1
        same_line_text = re.sub(
            r'["\u201c][^"\u201d\n]*["\u201d]', lambda qm: " " * len(qm.group(0)), text[line_start : m.start()]
        )
        same_line_matches = _uncontrasted_matches(same_line_text)
        if same_line_matches:
            tail = same_line_text[same_line_matches[-1].end() :]
            if (
                _names_main_agreement(tail)
                or _CONDUCT_NAME_RE.search(tail)
                or _extract_citation_targets(_MENTIONED_CLAUSE_RE.sub(" ", tail))
            ):
                return f"{m.group(1)}Clause "
            return f"{m.group(1)}{same_line_matches[-1].group(0)}, Clause "
        if _names_main_agreement(same_line_text) or _CONDUCT_NAME_RE.search(same_line_text):
            return f"{m.group(1)}Clause "
        attr, group_end = _group_bounds(m.end())
        if _block_is_non_side(attr):
            return f"{m.group(1)}Clause "
        if not attr and _prev_line_is_non_side(line_start):
            return f"{m.group(1)}Clause "
        if len(named) == 1:
            return f"{m.group(1)}{named[0]}, Clause "
        below_matches = _uncontrasted_matches(text[m.end() : group_end])
        name = below_matches[0].group(0) if below_matches else ""
        return f"{m.group(1)}{name}, Clause " if name else f"{m.group(1)}Clause "

    text = _BARE_ITEM_CITATION_RE.sub(named_item, text)
    # Recompute quoted spans after Pass 1 shifts offsets.
    quoted_spans_after = [(q.start(), q.end()) for q in re.finditer(r'["\u201c][^"\u201d\n]*["\u201d]', text)]

    # Walk semicolon-separated segments left-to-right so "; Item N" binds to the nearest agreement.
    def _name_semicolon_items(bm: re.Match[str]) -> str:
        if any(s <= bm.start() < e for s, e in quoted_spans_after):
            return bm.group(0)
        parts = re.split(r"(;)", bm.group(1))
        current_side = ""
        rebuilt: list[str] = []
        for part in parts:
            if part == ";":
                rebuilt.append(part)
                continue
            seg_sides = _uncontrasted_matches(part)
            if seg_sides:
                current_side = seg_sides[-1].group(0)
                rebuilt.append(part)
            elif _names_main_agreement(part) or _CONDUCT_NAME_RE.search(part):
                current_side = ""
                rebuilt.append(part)
            elif current_side:
                rebuilt.append(
                    re.sub(
                        r"^(\s*)(?:item|paragraph)\s+(?=\d)",
                        lambda sm: f"{sm.group(1)}{current_side}, Clause ",
                        part,
                        flags=re.IGNORECASE,
                    )
                )
            else:
                rebuilt.append(part)
        return "[" + "".join(rebuilt) + "]"

    return _SQUARE_BRACKET_RE.sub(_name_semicolon_items, text)


def _evaluate_claim_grounding(
    claim_text: str,
    support_text: str,
    excerpts: list[tuple[str, set[str]]],
) -> str | None:
    """Return None when every quote matches in order within an excerpt matching its locally bound citation."""
    side_names = {
        name for _, ids in excerpts for name in ids if _SIDE_AGREEMENT_RE.match(name)
    }
    full_text = f"{claim_text}\n{support_text}"
    named = [
        n for n in _extract_side_agreement_targets(full_text, side_names)
        if re.search(
            rf"{re.escape(n)}(?![a-z0-9])",
            re.sub(_CONTRAST_BEFORE_NAME + re.escape(n), " ", full_text, flags=re.IGNORECASE),
            re.IGNORECASE,
        )
    ]
    if named:
        claim_text = _name_bare_items(claim_text or "", named)
        support_text = _name_bare_items(support_text or "", named)
    bound_quotes = _extract_quote_bindings(claim_text, support_text, side_names)
    if not excerpts:
        return "no retrieved context available to verify quote"
    if not bound_quotes:
        return "missing verbatim quote with article/section from retrieved context"
    matched_quotes_and_excerpts: list[tuple[str, list[tuple[str, set[str]]]]] = []
    for quote, local_targets, has_conflict, local_side in bound_quotes:
        matching_excerpts = [
            (norm_text, ids)
            for norm_text, ids in excerpts
            if _quote_matches_excerpt_ordered(quote, norm_text)
        ]
        if not matching_excerpts:
            return "quoted text not found verbatim in retrieved context"
        if local_side:
            if has_conflict or _CONDUCT_TARGET in local_targets or (
                len(local_side) > 1
                and not all(any(name in ids for _, ids in matching_excerpts) for name in local_side)
            ):
                return "conflicting article/section citations bound to quote"
            side = [
                (text, ids)
                for text, ids in matching_excerpts
                if any(name in ids for name in local_side)
                and all(_quote_is_in_item(quote, target, text) for target in local_targets)
            ]
            if not side:
                return "quoted text does not match the cited article/section in retrieved context"
            matched_quotes_and_excerpts.append((quote, side))
            continue
        if not local_targets:
            return "missing article/section citation alongside quote"
        matching_excerpts = _without_other_agreements(
            _citation_of_quote(quote, claim_text, support_text), matching_excerpts
        )
        if _CONDUCT_TARGET in local_targets:
            if any(_CONDUCT_TARGET in ids for _, ids in matching_excerpts):
                cited = [(text, ids) for text, ids in matching_excerpts if _citation_matches_excerpt(local_targets, ids)]
                matched_quotes_and_excerpts.append((quote, cited))
                continue
            # Not from there, so any numbered citation beside the name must hold on its own.
            local_targets = [t for t in local_targets if t != _CONDUCT_TARGET]
        if has_conflict or len(local_targets) > 1 and not all(
            any(_citation_matches_excerpt([t], ids) for _, ids in matching_excerpts)
            for t in local_targets
        ):
            return "conflicting article/section citations bound to quote"
        citation_matching_excerpts = [
            (norm_text, ids)
            for norm_text, ids in matching_excerpts
            if _citation_matches_excerpt(local_targets, ids)
        ]
        if not citation_matching_excerpts:
            return "quoted text does not match the cited article/section in retrieved context"
        matched_quotes_and_excerpts.append((quote, citation_matching_excerpts))
    if not _assertion_supported_by_excerpts(claim_text, matched_quotes_and_excerpts):
        return "quoted text does not support the claim's stated requirement or obligation"
    return None


def _collect_adjacent_quote_block(lines: list[str], idx: int) -> tuple[str, int]:
    """Collect any immediately following blockquote (> ...) and attribution (— ...) lines, looking past blank lines."""
    support: list[str] = []
    cursor = idx + 1
    while cursor < len(lines):
        nxt = lines[cursor].strip()
        if nxt.startswith((">", "—")):
            support.append(lines[cursor])
            cursor += 1
        elif not nxt:
            lookahead = cursor + 1
            while lookahead < len(lines) and not lines[lookahead].strip():
                lookahead += 1
            if lookahead < len(lines) and lines[lookahead].strip().startswith((">", "—")):
                while cursor < lookahead:
                    support.append(lines[cursor])
                    cursor += 1
            else:
                break
        else:
            break
    return "\n".join(support), cursor


def _annotate_claim_units(
    content: str,
    support_block: str,
    excerpts: list[tuple[str, set[str]]],
    *,
    is_rebuttal: bool,
    management_skipped: bool,
) -> tuple[str, list[str]]:
    """Evaluate each sentence in a claim line and flag ungrounded material claims."""
    units = _split_prose_sentences(content) or [content]
    annotated_units: list[str] = []
    flagged: list[str] = []
    for unit_idx, unit in enumerate(units):
        if _has_existing_ungrounded_flag(unit):
            annotated_units.append(unit)
            flagged.append(unit)
            continue
        if (
            not any(ch.isalnum() for ch in unit)
            or _is_structural_nonclaim_line(unit)
            or _is_skipped_intake_meta_note(unit, is_rebuttal=is_rebuttal, management_skipped=management_skipped)
        ):
            annotated_units.append(unit)
            continue
        unit_support = support_block if unit_idx == len(units) - 1 else ""
        reason = _evaluate_claim_grounding(unit, unit_support, excerpts)
        if reason:
            annotated_units.append(f"{unit} {UNGROUNDED_CLAIM_FLAG} ({reason})")
            flagged.append(unit)
        else:
            annotated_units.append(unit)
    return " ".join(annotated_units), flagged


def _annotate_claims_section(
    body: str,
    excerpts: list[tuple[str, set[str]]],
    *,
    is_rebuttal: bool = False,
    management_skipped: bool = False,
) -> tuple[str, list[str]]:
    """Flag material claims in Draft Statement or Rebuttal that lack verbatim context quotes + citation."""
    lines = body.splitlines()
    out_lines: list[str] = []
    flagged: list[str] = []
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        if _is_structural_nonclaim_line(line):
            out_lines.append(line)
            idx += 1
            continue

        support_block, next_idx = _collect_adjacent_quote_block(lines, idx)
        bullet_match = re.match(r"^(\s*(?:[-*]|\d+\.)\s+)(.+)$", line)
        if bullet_match:
            prefix, content = bullet_match.group(1), bullet_match.group(2)
        else:
            leading_len = len(line) - len(line.lstrip())
            prefix, content = line[:leading_len], line.strip()

        annotated, line_flagged = _annotate_claim_units(
            content,
            support_block,
            excerpts,
            is_rebuttal=is_rebuttal,
            management_skipped=management_skipped,
        )
        flagged.extend(line_flagged)
        out_lines.append(prefix + annotated)

        if support_block:
            out_lines.extend(lines[idx + 1 : next_idx])
        idx = next_idx

    return "\n".join(out_lines).strip(), flagged


def _split_grieve_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split markdown into preamble before first ### heading and ordered (heading, body) sections."""
    preamble_lines: list[str] = []
    sections: list[tuple[str, str]] = []
    current_heading: str | None = None
    current_body: list[str] = []

    for line in (text or "").splitlines():
        if line.strip().startswith("### "):
            if current_heading is not None:
                sections.append((current_heading, "\n".join(current_body).strip()))
            current_heading = line.strip()
            current_body = []
        elif current_heading is None:
            preamble_lines.append(line)
        else:
            current_body.append(line)

    if current_heading is not None:
        sections.append((current_heading, "\n".join(current_body).strip()))

    return "\n".join(preamble_lines).strip(), sections


def _reassemble_grieve_sections(preamble: str, sections: list[tuple[str, str]]) -> str:
    """Reassemble preamble and ### sections cleanly."""
    blocks: list[str] = []
    if preamble.strip():
        blocks.append(preamble.strip())
    for heading, body in sections:
        blocks.append(f"{heading}\n{body}".strip() if body.strip() else heading)
    return "\n\n".join(blocks).strip()


def _find_section_index(sections: list[tuple[str, str]], *keywords: str) -> int | None:
    for idx, (heading, _) in enumerate(sections):
        lower = heading.lower()
        if any(kw in lower for kw in keywords):
            return idx
    return None


_DOCTRINAL_BY_NAME: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    name: (name, kws, els) for name, kws, els in _DOCTRINAL_TEST_DEFINITIONS
}

_ELEMENT_COVERAGE_CUES: dict[str, tuple[tuple[str, ...], ...]] = {
    "William Scott Test": (
        ("just cause", "question 1", "burden of proof", "some discipline", "some form of discipline"),
        ("excessive", "question 2", "proportionality", "mitigating"),
        ("alternative", "question 3", "just and equitable", "substitut"),
    ),
    "KVP Test": (
        ("collective agreement", "ca consistency", "1."),
        ("reasonab", "2."),
        ("clear", "unequivocal", "3."),
        ("attention", "communicat", "prior notice", "4."),
        ("notified", "notification", "consequence", "5."),
        ("consistent enforcement", "consistently enforced", "enforcement", "6."),
    ),
    "Millhaven Nexus Audit": (
        ("reputat", "harm", "1."),
        ("inability to perform", "duties", "2."),
        ("co-worker", "coworker", "reluctance", "3."),
        ("criminal", "4."),
        ("operational", "interference", "managing business", "5."),
    ),
    "Meiorin Duty to Accommodate": (
        ("prima facie", "discriminat", "1."),
        ("rational", "2."),
        ("good-faith", "good faith", "3."),
        ("undue hardship", "accommodat", "4."),
    ),
    "Constructive Dismissal": (
        ("unilateral", "1."),
        ("substantial", "fundamental", "2."),
        ("essential term", "3."),
        ("reasonable person", "4."),
    ),
    "Harassment Threshold": (
        ("improper", "unwelcome", "conduct type", "1."),
        ("course of conduct", "frequency", "severe", "2."),
        ("objective", "reasonable", "3."),
        ("hostile", "intimidat", "work interference", "impact", "4."),
        ("legitimate management", "performance", "5."),
    ),
}


def _extract_test_declaration_text(existing_body: str) -> str:
    """Return the Applicable Test declaration line (or first non-empty line if unlabeled)."""
    lines = [ln.strip() for ln in (existing_body or "").splitlines() if ln.strip()]
    for ln in lines:
        if re.match(r"^(?:[-*]\s*)?\*\*applicable test:\*\*", ln, re.IGNORECASE):
            return ln
    return lines[0] if lines else ""


def _resolve_named_tests_from_audit(existing_body: str) -> tuple[str, list[tuple[str, tuple[str, ...]]]]:
    """Resolve doctrinal test(s) explicitly named in an existing Doctrinal Logic Audit section."""
    declaration = _extract_test_declaration_text(existing_body).lower()
    if any(
        phrase in declaration
        for phrase in ("none applies", "no specialized", "no doctrinal test", "not applicable")
    ):
        return "NONE_APPLIES", []

    explicit_from_decl: list[tuple[str, tuple[str, ...]]] = []
    for name, aliases in _DOCTRINAL_EXPLICIT_NAME_PATTERNS:
        if any(alias in declaration for alias in aliases):
            explicit_from_decl.append((name, _DOCTRINAL_BY_NAME[name][2]))
    if explicit_from_decl:
        return "EXPLICIT", explicit_from_decl

    lower = (existing_body or "").lower()
    explicit: list[tuple[str, tuple[str, ...]]] = []
    for name, aliases in _DOCTRINAL_EXPLICIT_NAME_PATTERNS:
        if any(alias in lower for alias in aliases):
            explicit.append((name, _DOCTRINAL_BY_NAME[name][2]))
    if explicit:
        return "EXPLICIT", explicit
    return "UNSPECIFIED", []


def _infer_doctrinal_tests_from_facts(facts: dict[str, str]) -> list[tuple[str, tuple[str, ...]]]:
    """Infer applicable doctrinal tests strictly from structured wizard intake facts."""
    haystack = " ".join(
        [
            _clean_wizard_fact(facts, "issue_summary"),
            _clean_wizard_fact(facts, "articles"),
            _clean_wizard_fact(facts, "management_response"),
            _clean_wizard_fact(facts, "remedy"),
        ]
    ).lower()
    if not haystack.strip():
        return []

    matched: list[tuple[str, tuple[str, ...]]] = []
    for name, keywords, elements in _DOCTRINAL_TEST_DEFINITIONS:
        if any(kw in haystack for kw in keywords):
            matched.append((name, elements))
    return matched


def _map_element_to_facts(element: str, issue: str, mgmt: str, evidence: str) -> tuple[str, bool]:
    """Map an individual doctrinal element to collected intake facts, returning (status, is_incomplete)."""
    el_lower = element.lower()
    issue_lower = issue.lower()
    evidence_note = evidence or "none provided at intake"

    if any(tok in el_lower for tok in ("attention", "notified")):
        notice_cues = ("uncommunicated", "without notice", "not communicated", "never told", "without first communicating", "new rule", "new policy", "posted", "informed", "notice")
        if issue and any(cue in issue_lower for cue in notice_cues):
            return (
                f"Intake account raises a prior-notice concern ({issue}); corroborating communication/posting records missing ({evidence_note})",
                True,
            )
    if "consistent" in el_lower:
        consistency_cues = ("inconsistent", "selective", "other staff", "other employees", "everyone else", "past practice", "waived")
        if issue and any(cue in issue_lower for cue in consistency_cues):
            return (
                f"Intake account alleges inconsistent enforcement ({issue}); comparator/enforcement records missing ({evidence_note})",
                True,
            )
    if any(tok in el_lower for tok in ("burden", "unilateral", "conduct", "just cause", "discrimination")):
        if issue or mgmt:
            ev_lower = evidence.lower()
            is_addressed = False
            if evidence:
                if "just cause" in el_lower or "burden" in el_lower or "conduct" in el_lower:
                    conduct_cues = (
                        "incident report",
                        "investigation",
                        "witness statement",
                        "admission",
                        "email",
                        "video",
                        "log",
                        "misconduct",
                        "insubordination",
                        "performance",
                        "written warning",
                        "disciplinary",
                    )
                    is_addressed = any(cue in ev_lower for cue in conduct_cues)
                elif "unilateral" in el_lower:
                    is_addressed = any(
                        cue in ev_lower
                        for cue in ("memo", "directive", "announcement", "email", "letter", "notice", "policy", "schedule")
                    )
                elif "discrimination" in el_lower:
                    is_addressed = any(
                        cue in ev_lower
                        for cue in ("medical", "doctor", "accommodation", "witness", "email", "comparator", "complaint")
                    )
            status_prefix = "" if is_addressed else "Incomplete — "
            return (
                f"{status_prefix}Raised by intake summary ({issue or 'missing'}); management rationale: {mgmt or 'skipped/missing — uncertain'}; corroborating evidence: {evidence_note}",
                not is_addressed,
            )
    if any(tok in el_lower for tok in ("proportionality", "mitigating", "alternative", "excessive")):
        if issue or mgmt:
            return (
                f"Incomplete — penalty/action described in summary ({issue or 'missing'}), but service record and mitigating factors need steward verification ({evidence_note})",
                True,
            )
    if issue:
        return (
            f"Incomplete — no specific intake fact addresses this element directly (summary: {issue}; evidence: {evidence_note})",
            True,
        )
    return "Incomplete / Uncertain — no intake facts supplied; steward verification required", True


def _inspect_doctrinal_audit_body(existing_body: str) -> tuple[str, int, bool, bool, bool, str]:
    """Inspect Doctrinal Logic Audit body for mapping text, row count, headings, and missing-element entries."""
    has_mapping_heading = False
    has_missing_heading = False
    has_missing_entries = False
    substantive_rows = 0
    mapping_parts: list[str] = []
    missing_parts: list[str] = []
    in_missing_section = False
    placeholder_tokens = {"unknown", "none", "n/a", "na", "tbd"}

    for raw_line in (existing_body or "").splitlines():
        stripped = raw_line.strip()
        lower = stripped.lower()
        if not stripped:
            continue
        if re.match(r"^(?:[-*]\s*)?\*\*(?:applicable test|additional candidate test)", lower):
            in_missing_section = False
            continue
        if re.match(r"^(?:[-*]\s*)?\*\*missing or uncertain elements:\*\*", lower):
            has_missing_heading = True
            in_missing_section = True
            after_missing = re.sub(
                r"^(?:[-*]\s*)?\*\*missing or uncertain elements:\*\*\s*",
                "",
                stripped,
                flags=re.IGNORECASE,
            ).strip()
            if any(ch.isalnum() for ch in after_missing) and after_missing.lower().strip(".") not in placeholder_tokens:
                has_missing_entries = True
                missing_parts.append(after_missing)
            continue
        if re.match(r"^(?:[-*]\s*)?\*\*fact-to-element mapping:\*\*", lower):
            has_mapping_heading = True
            in_missing_section = False
            after_label = re.sub(
                r"^(?:[-*]\s*)?\*\*fact-to-element mapping:\*\*\s*",
                "",
                stripped,
                flags=re.IGNORECASE,
            ).strip()
            if after_label and "incomplete" not in after_label.lower():
                substantive_rows += 1
                mapping_parts.append(after_label)
            continue
        if in_missing_section:
            if any(ch.isalnum() for ch in stripped) and stripped.lstrip("-* ").lower().strip(".") not in placeholder_tokens:
                has_missing_entries = True
                missing_parts.append(stripped)
            continue
        if stripped.startswith(("-", "*")) or re.match(r"^\d+\.", stripped):
            substantive_rows += 1
            mapping_parts.append(stripped)

    return (
        "\n".join(mapping_parts),
        substantive_rows,
        has_mapping_heading,
        has_missing_heading,
        has_missing_entries,
        "\n".join(missing_parts),
    )


_ROW_UNCERTAIN_CUES = (
    "uncertain",
    "missing",
    "incomplete",
    "not yet established",
    "needs verification",
    "insufficient",
    "no alternative",
    "unknown",
    "unverified",
    "not provided",
    "not established",
    "pending",
)


def _inspect_test_element_gaps(
    test_name: str,
    mapping_text: str,
    element_count: int,
    *,
    strict_numbered: bool = False,
) -> tuple[list[int], list[int]]:
    """Return (uncovered_indices, uncertain_covered_indices) for one doctrinal test against existing mapping rows."""
    cues = _ELEMENT_COVERAGE_CUES.get(test_name)
    mapping_lines = [ln.strip() for ln in (mapping_text or "").splitlines() if ln.strip()]
    if not cues:
        if not mapping_lines:
            return list(range(element_count)), []
        return [], []

    uncovered: list[int] = []
    uncertain_covered: list[int] = []
    for idx, keyword_tuple in enumerate(cues):
        effective_cues = (
            tuple(kw for kw in keyword_tuple if not re.fullmatch(r"\d+\.", kw))
            if strict_numbered
            else keyword_tuple
        ) or keyword_tuple
        matching_lines = [
            ln for ln in mapping_lines if any(kw in ln.lower() for kw in effective_cues)
        ]
        if not matching_lines:
            uncovered.append(idx)
        elif any(cue in ln.lower() for ln in matching_lines for cue in _ROW_UNCERTAIN_CUES):
            uncertain_covered.append(idx)
    return uncovered, uncertain_covered


def _insert_rows_under_existing_heading(body: str, heading_pattern: str, rows: list[str]) -> str:
    """Insert lines right after a matching markdown label line without duplicating the heading."""
    lines = body.splitlines()
    out: list[str] = []
    inserted = False
    for line in lines:
        out.append(line)
        if not inserted and re.match(heading_pattern, line.strip(), re.IGNORECASE):
            out.extend(rows)
            inserted = True
    if not inserted:
        out.extend(rows)
    return "\n".join(out).strip()


def _replace_empty_heading_line(body: str, heading_pattern: str, replacement_line: str) -> str:
    """Replace an empty markdown label line with a populated line, preserving surrounding lines."""
    lines = body.splitlines()
    out: list[str] = []
    replaced = False
    for line in lines:
        if not replaced and re.match(heading_pattern, line.strip(), re.IGNORECASE):
            out.append(replacement_line)
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(replacement_line)
    return "\n".join(out).strip()


def _merge_missing_elements_into_body(body: str, items_to_add: list[str]) -> str:
    """Merge newly identified missing elements into an existing Missing or Uncertain Elements block."""
    if not items_to_add:
        return body
    heading_re = re.compile(r"^((?:[-*]\s*)?\*\*missing or uncertain elements:\*\*)(.*)$", re.IGNORECASE)
    lines = body.splitlines()
    out: list[str] = []
    idx = 0
    merged = False
    while idx < len(lines):
        line = lines[idx]
        m = heading_re.match(line.strip())
        if not merged and m:
            merged = True
            prefix = line[: len(line) - len(line.lstrip())] + m.group(1)
            inline_rest = m.group(2).strip()
            if inline_rest:
                joined_new = "; ".join(items_to_add)
                out.append(f"{prefix} {inline_rest.rstrip('. ')}; {joined_new}")
                idx += 1
                continue
            out.append(line)
            idx += 1
            while idx < len(lines) and (lines[idx].strip().startswith(("-", "*")) or re.match(r"^\d+\.", lines[idx].strip())):
                if re.match(r"^(?:[-*]\s*)?\*\*", lines[idx].strip()):
                    break
                out.append(lines[idx])
                idx += 1
            for item in items_to_add:
                out.append(f"  - {item}")
            continue
        out.append(line)
        idx += 1
    return "\n".join(out).strip()


def _build_doctrinal_audit_parts(
    facts: dict[str, str],
    existing_body: str,
) -> tuple[list[tuple[str, tuple[str, ...], list[str], list[str | None]]], str | None, list[str], str | None, str | None]:
    """Build (test_plans, applicable_test_line, all_mapping_rows, missing_line, extra_note)."""
    status, explicit_tests = _resolve_named_tests_from_audit(existing_body)
    inferred_from_facts = _infer_doctrinal_tests_from_facts(facts)

    if status == "NONE_APPLIES":
        selected_tests: list[tuple[str, tuple[str, ...]]] = []
        ambiguous = False
    elif status == "EXPLICIT":
        selected_tests = explicit_tests
        ambiguous = False
    elif len(inferred_from_facts) == 1:
        selected_tests = inferred_from_facts
        ambiguous = False
    elif len(inferred_from_facts) > 1:
        selected_tests = inferred_from_facts
        ambiguous = True
    else:
        selected_tests = []
        ambiguous = False

    issue = _clean_wizard_fact(facts, "issue_summary")
    mgmt = _clean_wizard_fact(facts, "management_response")
    evidence = _clean_wizard_fact(facts, "witnesses_evidence")

    if not selected_tests:
        test_line = (
            "- **Applicable Test:** None applies — no specialized arbitral doctrine "
            "(e.g., KVP, Millhaven, William Scott, or Meiorin) is established from the current intake facts; "
            "treat as a contract/statutory interpretation grievance unless a Staff Representative identifies a doctrinal test."
        )
        mapping_rows = [
            f"  - Intake fact coverage (incomplete — steward verification required): summary ({'present' if issue else 'missing'}), "
            f"management rationale ({'present' if mgmt else 'skipped/missing'}), "
            f"supporting evidence ({'present' if evidence else 'skipped/missing'})."
        ]
        missing_items = assess_grieve_facts_completeness(facts)["missing_facts"]
        detail = "; ".join(missing_items) if missing_items else "Confirm contractual breach elements and management rationale with steward."
        return [], test_line, mapping_rows, f"- **Missing or Uncertain Elements:** {detail}", None

    if ambiguous:
        names = ", ".join(name for name, _ in selected_tests)
        test_line = (
            f"- **Applicable Test:** Uncertain — multiple candidate tests match intake facts ({names}); "
            "steward/Staff Representative confirmation required before locking legal framing."
        )
        applicable_tests = [selected_tests[0]]
    else:
        applicable_tests = selected_tests
        test_line = "- **Applicable Test:** " + " + ".join(name for name, _ in applicable_tests)

    multi_test = len(applicable_tests) > 1
    test_plans: list[tuple[str, tuple[str, ...], list[str], list[str | None]]] = []
    all_mapping_rows: list[str] = []
    all_incomplete_elements: list[str] = []
    for test_name, test_elements in applicable_tests:
        t_rows: list[str] = []
        t_incomplete: list[str | None] = []
        for element in test_elements:
            mapped_status, is_incomplete = _map_element_to_facts(element, issue, mgmt, evidence)
            row = (
                f"  - **{test_name}** — {element}: {mapped_status}"
                if multi_test
                else f"  - {element}: {mapped_status}"
            )
            t_rows.append(row)
            all_mapping_rows.append(row)
            if is_incomplete:
                t_incomplete.append(element)
                if element not in all_incomplete_elements:
                    all_incomplete_elements.append(element)
            else:
                t_incomplete.append(None)
        test_plans.append((test_name, test_elements, t_rows, t_incomplete))

    if all_incomplete_elements:
        missing_line = (
            "- **Missing or Uncertain Elements:** "
            + "; ".join(all_incomplete_elements)
            + " (steward must verify supporting facts and records before filing)."
        )
    else:
        missing_line = "- **Missing or Uncertain Elements:** Confirm corroborating workplace records with steward."

    extra_note = None
    if status == "EXPLICIT":
        explicit_names = {name for name, _ in selected_tests}
        additional = [name for name, _ in inferred_from_facts if name not in explicit_names]
        if additional:
            extra_note = (
                "- **Additional Candidate Test(s) to Confirm:** "
                + ", ".join(additional)
                + " (confirm with Staff Representative if also engaged by intake facts)."
            )

    return test_plans, test_line, all_mapping_rows, missing_line, extra_note


def _ensure_doctrinal_logic_audit(
    sections: list[tuple[str, str]],
    facts: dict[str, str],
) -> list[tuple[str, str]]:
    """Ensure Doctrinal Logic Audit names a test (or none applies), maps every element, and lists missing/uncertain elements."""
    idx = _find_section_index(sections, "doctrinal logic audit", "logic audit")
    existing_body = sections[idx][1] if idx is not None else ""

    status, _ = _resolve_named_tests_from_audit(existing_body)
    has_test_named = status in ("NONE_APPLIES", "EXPLICIT")
    (
        mapping_text,
        substantive_rows,
        has_mapping_heading,
        has_missing_heading,
        has_missing_entries,
        missing_section_text,
    ) = _inspect_doctrinal_audit_body(existing_body)

    (
        test_plans,
        test_line,
        all_mapping_rows,
        missing_line,
        extra_note,
    ) = _build_doctrinal_audit_parts(facts, existing_body)

    rows_to_add: list[str] = []
    candidate_new_missing: list[str] = []
    if test_plans:
        strict_numbered = len(test_plans) > 1
        all_covered = True
        for test_name, test_elements, t_rows, t_incomplete in test_plans:
            uncovered_indices, uncertain_covered_indices = _inspect_test_element_gaps(
                test_name,
                mapping_text,
                len(t_rows),
                strict_numbered=strict_numbered,
            )
            if uncovered_indices:
                all_covered = False
            for i in uncovered_indices:
                rows_to_add.append(t_rows[i])
                if t_incomplete[i]:
                    candidate_new_missing.append(t_incomplete[i])
            for i in uncertain_covered_indices:
                candidate_new_missing.append(test_elements[i])
        has_mapping = all_covered and substantive_rows >= 1
    else:
        rows_to_add = [] if substantive_rows >= 1 else all_mapping_rows
        has_mapping = substantive_rows >= 1

    if has_missing_heading:
        has_missing = has_missing_entries
    else:
        has_missing = any(
            token in mapping_text.lower()
            for token in ("missing", "uncertain", "not yet established", "needs verification", "insufficient facts")
        )

    existing_missing_lower = missing_section_text.lower()
    to_merge_missing: list[str] = []
    if has_missing and candidate_new_missing:
        for item in candidate_new_missing:
            item_norm = item.lower().strip()
            if item_norm not in existing_missing_lower and item_norm not in (m.lower() for m in to_merge_missing):
                to_merge_missing.append(item)

    if idx is not None and has_test_named and has_mapping and has_missing and not to_merge_missing:
        return sections

    updated_sections = list(sections)
    if idx is None:
        lines = [test_line, "- **Fact-to-Element Mapping:**", *all_mapping_rows, missing_line]
        if extra_note:
            lines.append(extra_note)
        new_section = ("### ⚖️ Doctrinal Logic Audit", "\n".join(lines))
        insert_at = _find_section_index(updated_sections, "redress sought", "contract & statutory", "reference documents")
        if insert_at is None:
            updated_sections.append(new_section)
        else:
            updated_sections.insert(insert_at, new_section)
        return updated_sections

    heading, body = updated_sections[idx]
    new_body = body.strip()
    if not has_test_named and test_line:
        new_body = f"{test_line}\n{new_body}".strip() if new_body else test_line
    if not has_mapping and rows_to_add:
        if has_mapping_heading:
            new_body = _insert_rows_under_existing_heading(
                new_body,
                r"^(?:[-*]\s*)?\*\*fact-to-element mapping:\*\*",
                rows_to_add,
            )
        else:
            mapping_block = "\n".join(["- **Fact-to-Element Mapping:**", *rows_to_add])
            new_body = f"{new_body}\n{mapping_block}".strip() if new_body else mapping_block
    if not has_missing and missing_line:
        if has_missing_heading:
            new_body = _replace_empty_heading_line(
                new_body,
                r"^(?:[-*]\s*)?\*\*missing or uncertain elements:\*\*",
                missing_line,
            )
        else:
            new_body = f"{new_body}\n{missing_line}".strip() if new_body else missing_line
    elif to_merge_missing:
        if has_missing_heading:
            new_body = _merge_missing_elements_into_body(new_body, to_merge_missing)
        else:
            merged_line = "- **Missing or Uncertain Elements:** " + "; ".join(to_merge_missing)
            new_body = f"{new_body}\n{merged_line}".strip() if new_body else merged_line
    if extra_note and extra_note.lower() not in new_body.lower():
        new_body = f"{new_body}\n{extra_note}".strip()

    updated_sections[idx] = (heading, new_body)
    return updated_sections


def _has_populated_articles_considered(body: str) -> bool:
    """Return True when body has an Articles Considered heading with at least one non-empty rationale entry."""
    lines = body.splitlines()
    for idx, line in enumerate(lines):
        lower = line.lower()
        if "articles considered" in lower:
            after_heading = re.sub(
                r"^.*?articles considered(?:\s*\([^)]*\))?\s*\*{0,2}\s*:?\s*\*{0,2}\s*",
                "",
                line.strip(),
                flags=re.IGNORECASE,
            ).strip(" *:-—")
            if after_heading and any(ch.isalnum() for ch in after_heading):
                without_refs = _ARTICLE_OR_SECTION_RE.sub("", after_heading)
                without_refs = re.sub(r"\([^)]*\)", "", without_refs)
                explanation_words = [
                    tok
                    for tok in re.findall(r"[A-Za-z0-9']+", without_refs)
                    if tok.lower() not in {"and", "or", "the", "a", "an", "for", "of", "to"}
                ]
                has_ref = bool(_ARTICLE_OR_SECTION_RE.search(after_heading))
                if (has_ref and len(explanation_words) >= 2) or len(explanation_words) >= 4:
                    return True
            for nxt in lines[idx + 1 :]:
                stripped = nxt.strip()
                if not stripped:
                    continue
                if stripped.startswith(("**", "###")):
                    break
                if any(ch.isalnum() for ch in stripped):
                    return True
            return False
        if "considered" in lower and ("skipped" in lower or "candidate" in lower) and any(
            ch.isalnum() for ch in line
        ):
            # Inline prose rationale naming specific article(s) rather than just a heading.
            if re.search(r"\barticle\s+\d+", lower):
                return True
    return False


def _ensure_skipped_articles_rationale(
    sections: list[tuple[str, str]],
    assessment: dict[str, Any],
) -> list[tuple[str, str]]:
    """When wizard articles were skipped, ensure considered candidate articles and reasons are documented."""
    if not assessment.get("articles_skipped"):
        return sections

    idx = _find_section_index(sections, "draft statement")
    if idx is None:
        return sections

    heading, body = sections[idx]
    if _has_populated_articles_considered(body):
        return sections

    considered = assessment.get("considered_articles") or []
    rationale_rows = [
        f"- **{label}** — considered because: {reason} *(unconfirmed; needs steward/Staff Rep review)*"
        for label, reason in considered
    ]
    updated = list(sections)
    if "articles considered" in body.lower():
        updated[idx] = (
            heading,
            _insert_rows_under_existing_heading(body, r"^\*\*articles considered", rationale_rows),
        )
        return updated

    header_line = "**Articles Considered (Contract articles step skipped — no violation assumed without steward confirmation):**"
    block = "\n".join([header_line, *rationale_rows])
    updated[idx] = (heading, f"{body}\n\n{block}" if body.strip() else block)
    return updated


def _strip_existing_status_preamble(existing_preamble: str) -> tuple[str, list[str]]:
    """Strip draft-status labels from preamble and return (remaining_preamble, extracted_missing_facts)."""
    kept: list[str] = []
    extracted_missing: list[str] = []
    in_checkpoint_list = False
    for line in (existing_preamble or "").splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if (
            DRAFT_REVIEW_LABEL in lower
            or "draft status:" in lower
            or "grounding audit:" in lower
            or "key intake facts are missing or brief" in lower
        ):
            continue
        if lower.startswith("**thin-facts checkpoint"):
            in_checkpoint_list = True
            after_cp = re.sub(
                r"^\*\*thin-facts checkpoint[^*]*\*\*\s*:?\s*",
                "",
                stripped,
                flags=re.IGNORECASE,
            ).strip(" -*:")
            if after_cp and any(ch.isalnum() for ch in after_cp):
                extracted_missing.append(after_cp)
            continue
        if in_checkpoint_list:
            bullet_m = re.match(r"^(?:[-*]|\d+\.)\s+(.+)$", stripped)
            if bullet_m:
                item = bullet_m.group(1).strip()
                if item and item.lower() not in {"none", "n/a", "na"}:
                    extracted_missing.append(item)
                continue
            if not lower:
                continue
            in_checkpoint_list = False
        kept.append(line)
    return "\n".join(kept).strip(), extracted_missing


def _build_draft_status_banner(
    assessment: dict[str, Any],
    ungrounded_count: int,
    existing_preamble: str,
) -> str:
    """Build visible draft status and thin-facts checkpoint banner."""
    remaining_pre, model_missing_facts = _strip_existing_status_preamble(existing_preamble)
    merged_missing: list[str] = []
    seen_missing: set[str] = set()
    for item in [*(assessment.get("missing_facts") or []), *model_missing_facts]:
        norm_item = " ".join(item.lower().split())
        if norm_item and norm_item not in seen_missing:
            seen_missing.add(norm_item)
            merged_missing.append(item)

    if assessment["is_thin"]:
        lines = [
            f"> **DRAFT STATUS:** This is a **{THIN_FACTS_DRAFT_LABEL}**.",
            "> Key intake facts are missing or brief. Supply the missing facts below rather than relying on generic assumptions.",
        ]
    else:
        lines = [
            f"> **DRAFT STATUS:** This is a **{DRAFT_REVIEW_LABEL}**."
        ]

    if merged_missing:
        lines.append("")
        lines.append("**Thin-Facts Checkpoint — Missing or Incomplete Facts:**")
        for item in merged_missing:
            lines.append(f"- {item}")

    if ungrounded_count > 0:
        lines.append(
            f"> **Grounding Audit:** {ungrounded_count} material claim(s) in Draft Statement / Rebuttal "
            "lack a verified verbatim quote with article/section from retrieved context and are flagged "
            "`[UNGROUNDED — needs steward input]`."
        )

    banner = "\n".join(lines)
    return f"{banner}\n\n{remaining_pre}".strip() if remaining_pre else banner


def audit_and_annotate_grieve_draft(
    draft_text: str,
    context: str,
    facts: dict[str, str] | None = None,
) -> str:
    """Run post-generation grounding, skipped-article, doctrinal-audit, and thin-facts checks on a Grieve draft."""
    if not (draft_text or "").strip() or is_error_assistant_response(draft_text):
        return draft_text

    assessment = assess_grieve_facts_completeness(facts)
    excerpts = _parse_context_excerpts(context)
    preamble, sections = _split_grieve_sections(draft_text)

    ungrounded_claims: list[str] = []
    updated_sections: list[tuple[str, str]] = []
    for heading, body in sections:
        h_lower = heading.lower()
        if "draft statement" in h_lower:
            annotated_body, flagged = _annotate_claims_section(
                body,
                excerpts,
                is_rebuttal=False,
                management_skipped=assessment["management_skipped"],
            )
            ungrounded_claims.extend(flagged)
            updated_sections.append((heading, annotated_body))
        elif "rebuttal" in h_lower:
            annotated_body, flagged = _annotate_claims_section(
                body,
                excerpts,
                is_rebuttal=True,
                management_skipped=assessment["management_skipped"],
            )
            ungrounded_claims.extend(flagged)
            updated_sections.append((heading, annotated_body))
        else:
            updated_sections.append((heading, body))

    updated_sections = _ensure_skipped_articles_rationale(updated_sections, assessment)
    updated_sections = _ensure_doctrinal_logic_audit(updated_sections, dict(facts or {}))
    banner = _build_draft_status_banner(assessment, len(ungrounded_claims), preamble)
    return _reassemble_grieve_sections(banner, updated_sections)


async def _notify_verification_done(status: str) -> None:
    """Emit a window message signaling verification completion when in a Chainlit session."""
    if not has_chainlit_context():
        return
    try:
        await cl.send_window_message({"type": "vexilon_verification_done", "status": status})
    except Exception:
        pass


async def trigger_verification_task(
    accumulated: str,
    context: str,
    message_obj: cl.Message,
    background_tasks: set[asyncio.Task],
) -> None:
    """Launch async background verification task if verification is enabled."""
    is_error_response = is_error_assistant_response(accumulated)
    main_mod = _get_active_main()
    effective_verify_enabled = getattr(main_mod, "VERIFY_ENABLED", VERIFY_ENABLED)
    if effective_verify_enabled and accumulated and not is_error_response:
        verify_fn = getattr(main_mod, "verify_response", verify_response)

        async def verify_and_update():
            status = "error"
            try:
                report = await verify_fn(accumulated, context)
                if report and "ALL_CLAIMS_VERIFIED" not in report:
                    message_obj.content += f"\n\n---\n**Verification Note:**\n{report}"
                    await message_obj.update()
                    status = "noted"
                else:
                    status = "verified"
            except Exception as e:
                logger.error(f"[chat] Background verification task failed: {e}", exc_info=True)
            finally:
                await _notify_verification_done(status)

        task = asyncio.create_task(verify_and_update())
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
    else:
        await _notify_verification_done("skipped")

# ─── Test Doctrine & Registry ───────────────────────────────────────────────
class TestDoctrine:
    def __init__(self, name: str, keywords: set[str], content: str, file_path: Path):
        self.name = name
        self.keywords = keywords
        self.content = content
        self.file_path = file_path

@functools.lru_cache(maxsize=256)
def _compile_doctrine_keyword(keyword: str) -> re.Pattern[str]:
    """Match a doctrine keyword on whole-word boundaries, allowing -s/-es plurals."""
    kw = keyword.strip().lower()
    if not kw or not kw[-1].isalpha():
        suffix = ""
    elif kw.endswith(("s", "x", "z", "ch", "sh")):
        suffix = r"(?:es)?"
    else:
        suffix = r"s?"
    return re.compile(rf"(?<!\w){re.escape(kw)}{suffix}(?!\w)")


class TestRegistry:
    def __init__(self):
        self.tests: list[TestDoctrine] = []
        self._lock = Lock()

    def load(self, directory: Path) -> None:
        if not directory.exists():
            return
        with self._lock:
            self.tests = []
            for f in directory.glob("*.md"):
                if f.name == "index.md":
                    continue
                try:
                    text = f.read_text(encoding="utf-8")
                    lines = text.split("\n")
                    keywords = set()
                    content_start = 0
                    for i, line in enumerate(lines):
                        if line.startswith("**Keywords:**"):
                            kw_line = line.replace("**Keywords:**", "").strip()
                            keywords = {k.strip().lower() for k in kw_line.split(",") if k.strip()}
                            content_start = i + 1
                            break
                    self.tests.append(TestDoctrine(
                        name=f.stem.replace("_", " ").title(),
                        keywords=keywords,
                        content="\n".join(lines[content_start:]).strip(),
                        file_path=f
                    ))
                except Exception as e:
                    logger.error(f"[registry] Failed to load {f.name}: {e}")

    def find_matches(self, query: str) -> list[TestDoctrine]:
        q_lower = query.lower()
        with self._lock:
            return [
                test
                for test in self.tests
                if any(
                    (kw := k.strip().lower()) and _compile_doctrine_keyword(kw).search(q_lower)
                    for k in test.keywords
                )
            ]

_test_registry = TestRegistry()

# ─── RAG Context & Helpers ──────────────────────────────────────────────────
@contextlib.asynccontextmanager
async def status_step(name: str, remove_on_exit: bool = False):
    """Safe context manager to show Chainlit steps only when a UI context exists."""
    if has_chainlit_context():
        async with cl.Step(name=name) as step:
            steps_list = cl.user_session.get("steps_to_remove")
            if isinstance(steps_list, list):
                steps_list.append(step)
            try:
                yield step
            finally:
                if remove_on_exit:
                    await step.remove()
    else:
        class DummyStep:
            def __init__(self):
                self.output = ""
            async def update(self):
                pass
            async def remove(self):
                pass
        yield DummyStep()

async def clear_active_status_steps() -> None:
    """Wipe any registered intermediate UI steps to keep chat history clean."""
    if not has_chainlit_context():
        return
    steps_to_remove = cl.user_session.get("steps_to_remove") or []
    for s in steps_to_remove:
        try:
            await s.remove()
        except Exception as e:
            logger.error(f"[chat] Failed to remove step: {e}")
    cl.user_session.set("steps_to_remove", [])


# Answers that reuse the provider's copy of the documents start within about 2.5 seconds; the rest
# take 11 to 43 (#1070). Nothing tells us in advance which it will be, so wait and see.
SLOW_ANSWER_SECONDS = 3.0
SLOW_ANSWER_MESSAGE = "⏳ Reading the full agreement before answering. This can take up to 45 seconds."
# With selected articles, 173 of 177 test answers started within 8 seconds and the slowest took 14.
SLOW_ANSWER_MESSAGE_ARTICLES = "⏳ Reading the relevant articles before answering. This can take up to 20 seconds."
# When the selected articles do not hold the answer, the whole agreement is read before saying so (#1088).
FULL_CHECK_MESSAGE = (
    "⏳ I didn't find this in the most relevant articles, so I'm checking the full agreement. "
    "This can take up to 45 seconds."
)
FULL_CHECK_FAILED_NOTE = (
    "\n\n⚠️ The check of the full agreement did not finish, so this answer covers only the most relevant articles."
)
FULL_CHECK_PROVIDER_DOWN_NOTE = " The AI provider went down partway through. Please ask again later."


@contextlib.asynccontextmanager
async def slow_answer_notice(context: str = "") -> AsyncIterator[Callable[[], Awaitable[None]]]:
    """Tell the member why nothing is happening when an answer is slow to start.

    context is what the answer model reads, so that the notice can name it.

    Yields a function that takes the notice down; call it when the answer starts. Leaving the
    block does the same, so an error or the Stop button never strands the notice.
    """
    notice: cl.Message | None = None

    async def show() -> None:
        nonlocal notice
        await asyncio.sleep(SLOW_ANSWER_SECONDS)
        content = SLOW_ANSWER_MESSAGE_ARTICLES if holds_selected_articles(context) else SLOW_ANSWER_MESSAGE
        notice = cl.Message(content=content, author="System")
        try:
            await notice.send()
        except Exception as exc:
            # Keep the reference: a send can fail after the notice is on screen, so clear() still removes it.
            logger.warning(f"[chat] Failed to show the slow-answer notice: {exc}")

    task = asyncio.create_task(show()) if FULL_AGREEMENT_ENABLED and has_chainlit_context() else None

    async def clear() -> None:
        nonlocal notice, task
        pending, task = task, None
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        if notice is not None:
            try:
                await notice.remove()
            except Exception as exc:
                logger.warning(f"[chat] Failed to remove the slow-answer notice: {exc}")
            # Only now: if Stop interrupts the removal, leaving the block tries again.
            notice = None

    try:
        yield clear
    finally:
        await clear()


_CONDENSE_REFERENCE_SECTION_RE = re.compile(
    r"\n*###\s*(?:📄\s*)?Reference Documents[\s\S]*$",
    re.IGNORECASE,
)
_CONDENSE_BRACKET_SPAN_RE = re.compile(r"\s*\[([^\]\n]{4,160})\](?!\()")
_CONDENSE_DOC_LINK_RE = re.compile(r"(\s*)\[([^\]]+)\]\(/public/docs/[^)]+\)")
_CONDENSE_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CONDENSE_CITATION_PREFIXES = ("BC ", "BCGEU ", "Gov BC ", "Nexus Test")
_CONDENSE_ASSISTANT_MAX_CHARS = 1200


def _is_condense_citation_label(label: str) -> bool:
    inner = label.strip()
    if "," in inner or " - " in inner or inner.startswith(_CONDENSE_CITATION_PREFIXES):
        return True
    return any(chunk.get("source") == inner for chunk in (_get_active_chunks() or ()))


def _strip_condense_citation_match(match: re.Match[str]) -> str:
    if _is_condense_citation_label(match.group(1)):
        return ""
    return match.group(0)


def _strip_condense_doc_link_match(match: re.Match[str]) -> str:
    if _is_condense_citation_label(match.group(2)):
        return ""
    return f"{match.group(1)}{match.group(2)}"


def _format_history_for_condense(history: list[dict]) -> str:
    """Format recent turns for query condensation, stripping citations and Reference Documents."""
    lines: list[str] = []
    for turn in history[-5:]:
        raw_role = (turn["role"] if isinstance(turn, dict) else turn.role).strip()
        role = raw_role.capitalize()
        content = turn["content"] if isinstance(turn, dict) else turn.content
        if isinstance(content, list):
            content = "".join([p.get("text", "") if isinstance(p, dict) else str(p) for p in content])
        content_str = str(content or "")
        if raw_role.lower() == "assistant":
            cleaned = _CONDENSE_REFERENCE_SECTION_RE.sub("", content_str).replace(BENEFITS_PAGE_NOTE, "").replace(COMPONENT_NOTE, "")
            cleaned = _CONDENSE_BRACKET_SPAN_RE.sub(_strip_condense_citation_match, cleaned)
            cleaned = _CONDENSE_DOC_LINK_RE.sub(_strip_condense_doc_link_match, cleaned)
            cleaned = _CONDENSE_MARKDOWN_LINK_RE.sub(r"\1", cleaned)
            cleaned = " ".join(cleaned.split())
            if len(cleaned) > _CONDENSE_ASSISTANT_MAX_CHARS:
                head_len = _CONDENSE_ASSISTANT_MAX_CHARS // 2
                tail_len = _CONDENSE_ASSISTANT_MAX_CHARS - head_len - 5
                cleaned = f"{cleaned[:head_len]} ... {cleaned[-tail_len:]}"
            content_str = cleaned
        lines.append(f"{role}: {content_str}")
    return "\n".join(lines) + ("\n" if lines else "")


async def condense_query(message: str, history: list[dict]) -> str:
    """Turn the conversation history and new message into a standalone search query."""
    if not history:
        return message

    history_text = _format_history_for_condense(history)
    prompt = (
        f"CONVERSATION HISTORY:\n{history_text}\n"
        f"USER MESSAGE: {message}\n\n"
        "Task: Rewrite the USER MESSAGE as a concise standalone search query. "
        "Keep only the user's current topic and necessary context from prior turns. "
        "Do not copy document titles, reference document lists, or unrelated details from prior answers. "
        "Return only the search query."
    )
    try:
        resp_text = await unified_chat_create(
            model=CONDENSE_MODEL,
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp_text.strip().strip('"')
    except Exception as exc:
        if is_provider_down_error(exc):
            raise  # the answer needs the same provider, so say so now instead of after another wait
        return message

def _get_active_index():
    main_mod = _get_active_main()
    if main_mod and hasattr(main_mod, "_index"):
        return main_mod._index
    return _index

def _get_active_chunks():
    main_mod = _get_active_main()
    if main_mod and hasattr(main_mod, "_chunks"):
        return main_mod._chunks
    return _chunks

def _get_active_search_batch():
    main_mod = _get_active_main()
    if main_mod and hasattr(main_mod, "search_index_batch"):
        return main_mod.search_index_batch
    return search_index_batch

def _get_active_test_registry():
    main_mod = _get_active_main()
    if main_mod and hasattr(main_mod, "_test_registry"):
        return main_mod._test_registry
    return _test_registry

def _find_matched_doctrine_tests(
    message: str,
    queries: list[str] | None = None,
) -> list[TestDoctrine]:
    """Return TestDoctrine fixtures matching the user message and all retrieval queries."""
    registry = _get_active_test_registry()
    search_text = " ".join(part for part in (message, *(queries or [])) if part)
    return registry.find_matches(search_text)

def build_verification_context(
    rag_context: str,
    message: str,
    queries: list[str] | None = None,
) -> str:
    """Append matched platform guidance blocks to RAG context for claim verification only."""
    base = rag_context or ""
    matched_tests = _find_matched_doctrine_tests(message, queries)
    guidance_blocks = [
        f"<<< SOURCE: Platform Mandatory Guidance — {test.name} >>>\n{test.content}"
        for test in matched_tests
    ]
    if not guidance_blocks:
        return base
    parts = [base, *guidance_blocks] if base else guidance_blocks
    return "\n\n".join(parts)

_MAX_SPLIT_QUERIES = 4
_MAX_EXTRA_COMPOUND_SNIPPETS = 3
_SPLIT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
    "did", "do", "does", "for", "from", "has", "have", "how", "i", "if", "in",
    "is", "it", "its", "me", "my", "no", "not", "of", "on", "or", "our", "so",
    "that", "the", "their", "them", "they", "this", "those", "to", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your",
})
_GENERIC_FILLER_TOKENS = frozenset({
    "actually", "applies", "apply", "article", "clause", "cover", "covers",
    "govern", "governs", "here", "mean", "means", "provision", "provisions",
    "rule", "rules", "section", "there", "thing", "things", "work", "works",
})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+")
_CONJUNCTION_QUESTION_SPLIT_RE = re.compile(
    r",\s+(?:and|or)\s+(?=(?:what|which|how|does|do|is|are|can|could|should|would|when|where|who|why)\b)",
    re.IGNORECASE,
)
_EXPLICIT_REF_EXTRACT_RE = re.compile(
    r"\b(?:article|art\.?|clause|section|sec\.?|ss?\.|mou|memorandum\s+of\s+understanding)\s+\d+(?:\.\d+)?(?![\d%]|\.\d)",
    re.IGNORECASE,
)


def _is_meaningful_subquery(fragment: str) -> bool:
    if _EXPLICIT_REF_EXTRACT_RE.search(fragment):
        return True
    tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", fragment.lower())
        if len(tok) >= 3 and tok not in _SPLIT_STOPWORDS
    ]
    return sum(1 for tok in tokens if tok not in _GENERIC_FILLER_TOKENS) >= 2


def _split_sentences_preserving_abbrevs(text: str) -> list[str]:
    pieces = _SENTENCE_SPLIT_RE.split(text)
    merged: list[str] = []
    for piece in pieces:
        part = piece.strip()
        if not part:
            continue
        if merged and _ABBREV_END_RE.search(merged[-1].rsplit(None, 1)[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def split_retrieval_queries(query: str, max_queries: int = _MAX_SPLIT_QUERIES) -> list[str]:
    """Deterministically split compound queries into bounded sub-queries without LLM calls.

    Always preserves the full original query at index 0. Single-topic queries
    return ``[query]`` unchanged.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return []
    if max_queries <= 1:
        return [cleaned]

    raw_parts: list[str] = []
    for sentence in _split_sentences_preserving_abbrevs(cleaned):
        for clause in _CONJUNCTION_QUESTION_SPLIT_RE.split(sentence):
            part = clause.strip()
            if part:
                raw_parts.append(part)

    candidates = [part for part in raw_parts if _is_meaningful_subquery(part)]

    queries = [cleaned]
    seen = {cleaned.lower()}

    if len(candidates) >= 2:
        for part in candidates:
            key = part.lower()
            if key not in seen:
                seen.add(key)
                queries.append(part)
                if len(queries) >= max_queries:
                    return queries

    # Handle single-sentence queries that explicitly compare multiple references
    # (e.g. "Compare Article 12.1(e) and Article 29").
    if len(queries) == 1:
        refs: list[str] = []
        ref_seen: set[str] = set()
        for match in _EXPLICIT_REF_EXTRACT_RE.finditer(cleaned):
            ref = " ".join(match.group(0).split())
            ref_key = ref.lower()
            if ref_key not in ref_seen:
                ref_seen.add(ref_key)
                refs.append(ref)
        if len(refs) >= 2:
            for ref in refs:
                if ref.lower() not in seen:
                    seen.add(ref.lower())
                    queries.append(ref)
                    if len(queries) >= max_queries:
                        break

    return queries


_MAX_RESTATED_QUERIES = 3
_MAX_RESTATED_SNIPPETS = 3
_RESTATED_QUERY_MAX_CHARS = 300
# Restatement is an enhancement on top of normal retrieval; a slow provider must not
# stall every answer behind the shared helper's 60 s timeout and retries.
_RESTATE_TIMEOUT_SECONDS = 10.0
# A numbered-list marker needs trailing whitespace so "12.1(e) ..." keeps its clause number.
_RESTATED_LINE_PREFIX_RE = re.compile(r"^(?:[-*\u2022]+\s*|\d+[.)]\s+)")
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)


def parse_restated_queries(text: str, existing: list[str]) -> list[str]:
    """Turn the model's line-per-query reply into clean, bounded, de-duplicated search queries."""
    seen = {q.strip().lower() for q in existing}
    out: list[str] = []
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    for raw in cleaned.splitlines():
        line = _RESTATED_LINE_PREFIX_RE.sub("", raw.strip()).strip(" \t\"'")
        # Skip preambles such as "Here are the queries:" and stray reasoning tags.
        if not line or len(line) > _RESTATED_QUERY_MAX_CHARS or line.endswith(":") or line.startswith("<"):
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
        if len(out) >= _MAX_RESTATED_QUERIES:
            break
    return out


async def restate_query(query: str, existing: list[str]) -> list[str]:
    """Ask the model to restate a question in agreement language for retrieval (#972).

    Wording sensitivity is the failure this targets: members ask in their own words
    and the governing clause uses different ones. The restatements are used only to
    retrieve extra excerpts; they never replace the member's own query. If the call
    fails or exceeds _RESTATE_TIMEOUT_SECONDS, retrieval continues with the member's
    wording and the failure is logged.
    """
    if not (query or "").strip():
        return []
    try:
        text = await asyncio.wait_for(
            unified_chat_create(
                model=CONDENSE_MODEL,
                max_tokens=220,
                temperature=0,
                messages=[{"role": "user", "content": _RESTATE_PROMPT.format(question=query)}],
            ),
            timeout=_RESTATE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning(
            f"[query-restatement] timed out after {_RESTATE_TIMEOUT_SECONDS:.0f}s; "
            "retrieving with the original wording only"
        )
        return []
    except Exception as exc:
        logger.warning(f"[query-restatement] failed; retrieving with the original wording only: {exc}")
        return []
    restated = parse_restated_queries(text, existing)
    # Count only: restatements rewrite the member's question, and PRIVACY.md section 5
    # promises logs never carry the content of user queries.
    logger.info(f"[query-restatement] {len(restated)} restated quer{'y' if len(restated) == 1 else 'ies'}")
    return restated


def add_restated_snippets(snippets: list[dict], restated_results: list[list[dict]]) -> list[dict]:
    """Add the restated queries' excerpts after the original ones, which stay as they are.

    Side agreements do not use up the places for other excerpts, and both searches together bring
    at most MAX_SIDE_AGREEMENT_RESULTS of them.
    """
    seen = {c["text"] for c in snippets}
    side_left = MAX_SIDE_AGREEMENT_RESULTS - sum(is_side_agreement(c.get("source", "")) for c in snippets)
    other_res = [[c for c in res if not is_side_agreement(c.get("source", ""))] for res in restated_results]
    side_res = [[c for c in res if is_side_agreement(c.get("source", ""))] for res in restated_results]
    return [
        *snippets,
        *select_restated_snippets(other_res, seen),
        *select_restated_snippets(side_res, seen, limit=side_left),
    ]


def select_restated_snippets(
    restated_results: list[list[dict]],
    seen_texts: set[str],
    limit: int = _MAX_RESTATED_SNIPPETS,
) -> list[dict]:
    """Round-robin the restated queries' results, skipping excerpts already in context."""
    picked: list[dict] = []
    max_len = max((len(res) for res in restated_results), default=0)
    for rank in range(max_len):
        for res in restated_results:
            if len(picked) >= limit:
                return picked
            if rank >= len(res):
                continue
            chunk = res[rank]
            if chunk["text"] in seen_texts:
                continue
            seen_texts.add(chunk["text"])
            picked.append(chunk)
    return picked


def describe_retrieved_snippets(snippets: list[dict], restated_start: int) -> list[dict]:
    """Source, headings and chunk number of each excerpt sent to the model, for retrieval logs.

    No clause text. ``sections`` lists every heading in the excerpt, as a chunk can hold
    several clauses, and ``chunk`` identifies the exact chunk within its source. ``via`` says whether the excerpt came
    from the member's own wording or from a restated query.
    """
    return [
        {
            "source": c.get("source", "Unknown"),
            "sections": excerpt_headings(c),
            "via": "original" if i < restated_start else "restated",
            "chunk": c.get("chunk_index"),
        }
        for i, c in enumerate(snippets)
    ]


# Excerpts per sub-query sent to the answer model. AGNAV_TOP_K overrides both the
# deployed and the local-dev value, so a single image can be A/B tested (#991).
PROD_TOP_K = positive_int_env("AGNAV_TOP_K", 5, maximum=50)
DEV_TOP_K = positive_int_env("AGNAV_TOP_K", 3, maximum=50)


def assemble_rag_snippets(
    queries: list[str],
    index: Any,
    chunks: list[dict],
    search_fn: Any,
    top_k_count: int = PROD_TOP_K,
) -> list[dict]:
    """Retrieve each sub-query and round-robin merge unique chunks into the answer context.

    Shared by the live RAG path and offline retrieval evaluation so both measure
    the exact excerpts the model receives. Side agreements come last, in addition to the limit,
    so that they never take the place of another document.
    """
    if not queries:
        return []
    max_snippets = (
        top_k_count
        if len(queries) == 1
        else top_k_count + min(len(queries) - 1, _MAX_EXTRA_COMPOUND_SNIPPETS)
    )
    all_res = search_fn(index, chunks, queries, [top_k_count] * len(queries))
    side_res = [[c for c in res if is_side_agreement(c.get("source", ""))] for res in all_res]
    other_res = [[c for c in res if not is_side_agreement(c.get("source", ""))] for res in all_res]
    return _round_robin(other_res, max_snippets) + _round_robin(side_res, MAX_SIDE_AGREEMENT_RESULTS)


def _round_robin(all_res: list[list[dict]], max_snippets: int) -> list[dict]:
    """Merge the results of each query by rank, without repeats."""
    seen: set[str] = set()
    unique_snippets: list[dict] = []
    max_len = max((len(res_list) for res_list in all_res), default=0)
    for rank in range(max_len):
        for res_list in all_res:
            if rank >= len(res_list):
                continue
            c = res_list[rank]
            if c["text"] in seen:
                continue
            seen.add(c["text"])
            unique_snippets.append(c)
            if len(unique_snippets) >= max_snippets:
                return unique_snippets
    return unique_snippets


# On for TEST and PROD in .github/space.toml, off by default: send these documents whole as well as search excerpts.
FULL_AGREEMENT_ENABLED = os.getenv("AGNAV_FULL_AGREEMENT", "false").strip().lower() == "true"
# Narrows the setting above: of the Main Agreement, send only the articles search points to, each whole (#1070).
SELECTED_ARTICLES_ENABLED = os.getenv("AGNAV_SELECTED_ARTICLES", "false").strip().lower() == "true"
if SELECTED_ARTICLES_ENABLED and not FULL_AGREEMENT_ENABLED:
    raise ValueError("AGNAV_SELECTED_ARTICLES needs AGNAV_FULL_AGREEMENT to be true as well")
# How many search results choose the articles (a few more for a question with several parts).
SELECTED_ARTICLES_TOP_K = 40
_DOCUMENTS_END = "<<< END OF ARTICLES AND DOCUMENTS >>>\n\n"
# Only these start a part. The file also has headings like "## Appendix 4, Section 1.4." in the middle
# of a sentence.
_AGREEMENT_PART_RE = re.compile(r"(?m)^(?=# DEFINITIONS\b|# ARTICLE \d|## (?:INFORMATION )?APPENDIX\b|## MEMORANDUM\b)")
FULL_AGREEMENT_SOURCE = "BCGEU 20th Main Agreement"
# Nearly all of the stewards who use the app are in this component (#955).
FULL_COMPONENT_SOURCE = "BCGEU 20th Social Information Health Component Agreement"
FULL_CONDUCT_SOURCE = "Gov BC Standards of Conduct"
FULL_DOCUMENT_SOURCES = (FULL_AGREEMENT_SOURCE, FULL_COMPONENT_SOURCE, FULL_CONDUCT_SOURCE)
_CONDUCT_SOURCE_RE = re.compile(rf"<<<\s*SOURCE:\s*{re.escape(FULL_CONDUCT_SOURCE)}\s*(?:\||>>>)")
_FULL_DOCUMENT_EXCERPT_RE = re.compile(
    rf"<<<\s*SOURCE:\s*(?:{'|'.join(map(re.escape, FULL_DOCUMENT_SOURCES))})\s*(?:\||>>>)"
)


@functools.lru_cache
def _read_full_document(source: str, path: Path) -> str:
    """Read once: the file ships in the image, and each question needs it several times."""
    text = path.read_text(encoding="utf-8")
    if source == FULL_AGREEMENT_SOURCE:
        text = _with_memorandum_citation(text)
    return format_full_document(source, text) + "\n\n"


def _full_documents_block(sources: tuple[str, ...] = FULL_DOCUMENT_SOURCES) -> str:
    paths = getattr(_get_active_main(), "_source_path_map", _source_path_map)
    missing = [source for source in sources if source not in paths]
    if missing:
        raise RuntimeError(f"AGNAV_FULL_AGREEMENT is on but {missing} not in the knowledge base")
    return "".join(_read_full_document(source, paths[source]) for source in sources)


@functools.lru_cache
def _agreement_parts(path: Path) -> tuple[tuple[str, str], ...]:
    """The definitions, then every article, appendix and memorandum, as (text, text for matching)."""
    cover, *pieces = _AGREEMENT_PART_RE.split(path.read_text(encoding="utf-8"))
    parts: list[str] = []
    in_memorandums = False
    for piece in pieces:
        in_memorandums = in_memorandums or piece.startswith("## MEMORANDUM")
        same_heading = bool(parts) and piece.splitlines()[0] == parts[-1].splitlines()[0]  # Appendix 3D, charts 1 and 2
        # A memorandum's own appendices and definitions belong to it.
        if same_heading or (in_memorandums and not piece.startswith("## MEMORANDUM")):
            parts[-1] += piece
        else:
            parts.append(piece)
    # The cover pages hold no rules: only names, dates and union office addresses.
    logger.info(f"[selected-articles] {len(parts)} parts; {len(cover)} characters of cover pages left out")
    return tuple((part.strip(), " ".join(part.split())) for part in parts)


_NUMBERED_MOA_RE = re.compile(
    r"\bBCGEU 20th (?:MOA|MOU)\s+(?:(?:Memorandum of Understanding|MOU)\s+)?#?(\d+)\b(?!\.\d)", re.IGNORECASE
)


def name_main_agreement_memorandums(answer: str) -> str:
    """Correct "BCGEU 20th MOA 35" to Memorandum of Understanding 35 of the Main Agreement.

    The model sometimes names those memorandums like the side agreements, even when told not to. No
    side agreement is known by a number. A number the Main Agreement does not have stays as it is.
    """
    if not _NUMBERED_MOA_RE.search(answer):
        return answer
    path = getattr(_get_active_main(), "_source_path_map", _source_path_map).get(FULL_AGREEMENT_SOURCE)
    if path is None:
        return answer
    headings = re.findall(r"(?m)^## MEMORANDUM OF UNDERSTANDING (\d+)\b", "\n".join(text for text, _ in _agreement_parts(path)))
    return _NUMBERED_MOA_RE.sub(
        lambda m: f"{FULL_AGREEMENT_SOURCE}, Memorandum of Understanding {m.group(1)}"
        if m.group(1) in headings
        else m.group(0),
        answer,
    )


def _part_title(text: str) -> str:
    """The heading; an appendix or memorandum is headed only by a number, so add the line below it."""
    lines = [line.strip("# ").strip() for line in text.splitlines() if line.strip()]
    if lines[0].startswith(("APPENDIX", "INFORMATION", "MEMORANDUM")) and len(lines) > 1:
        return f"{lines[0]}: {textwrap.shorten(lines[1], 80, placeholder='...')}"
    return lines[0]


# What indexing puts before an excerpt's own text: "[DRAFT ...] [document - heading] ".
_EXCERPT_LABEL_RE = re.compile(r"^(?:\[[^\]]*\]\s*){1,2}")
_SAMPLE_CHARS = 40


@functools.lru_cache(maxsize=2048)
def _parts_in_excerpt(excerpt: str, path: Path) -> frozenset[int]:
    """Every part an excerpt has text from: one excerpt can span several short memorandums."""
    text = " ".join(_EXCERPT_LABEL_RE.sub("", excerpt).split())
    if not text:
        return frozenset()
    starts = [*range(0, len(text) - _SAMPLE_CHARS, _SAMPLE_CHARS), max(0, len(text) - _SAMPLE_CHARS)]
    found = [
        [number for number, (_, flat) in enumerate(_agreement_parts(path)) if text[at:at + _SAMPLE_CHARS] in flat]
        for at in starts
    ]
    # Some wording repeats across parts, so it counts only when nothing in the excerpt is unique.
    unique = frozenset(numbers[0] for numbers in found if len(numbers) == 1)
    return unique or frozenset(numbers[0] for numbers in found if numbers)


def _with_memorandum_citation(text: str) -> str:
    """Say under a memorandum's heading how to cite it: nothing near it names the agreement.

    Without this the model cited some as separate side agreements, by number or by title.
    """
    return re.sub(
        r"(?m)^## MEMORANDUM OF UNDERSTANDING (\d+)\b.*",
        lambda m: f"{m.group(0)}\n\n(This memorandum is part of the {FULL_AGREEMENT_SOURCE}. Cite it, and any appendix in it, "
        f"as [{FULL_AGREEMENT_SOURCE}, Memorandum of Understanding {m.group(1)}].)",
        text,
    )


def _selected_articles_block(found: list[dict]) -> str:
    """The component agreement and Standards of Conduct, then the Main Agreement's parts that search results came from.

    The two whole documents go first because they are the same for every question, so the provider can cache them.
    """
    paths = getattr(_get_active_main(), "_source_path_map", _source_path_map)
    path = paths[FULL_AGREEMENT_SOURCE]
    parts = _agreement_parts(path)
    picked = {0}  # always the definitions: other articles rely on them without saying so
    for chunk in found:
        if chunk.get("source") != FULL_AGREEMENT_SOURCE:
            continue
        numbers = _parts_in_excerpt(chunk["text"], path)
        if not numbers:
            logger.warning("[selected-articles] an agreement excerpt matches no article; only the excerpt is sent")
        picked |= numbers
    logger.info(f"[selected-articles] sending {len(picked)} of {len(parts)} parts of the agreement")
    agreement = format_selected_articles(
        FULL_AGREEMENT_SOURCE,
        [_part_title(text) for text, _ in parts],
        [_with_memorandum_citation(parts[number][0]) for number in sorted(picked)],
    )
    return f"{_full_documents_block(FULL_DOCUMENT_SOURCES[1:])}{agreement}\n\n{_DOCUMENTS_END}"


# A question for a complete list. Selected articles can leave items out without the answer
# looking like "not found", so these read the whole agreement from the start (#1088).
_ASKS_FOR_EVERYTHING_RE = re.compile(
    r"\blist\s+(?:(?:me|us|out|of)\s+)*(?:all|every|each|them|these|those)\b"
    # As a request only: "my manager won't give me all my vacation" is not one.
    r"|(?:^|[.?!,;:]\s*|\b(?:can|could|would|will)\s+you\s+|\bplease\s+)(?:please\s+)?"
    r"(?:name|show|give|tell|find|identify|summari[sz]e|outline|provide)\s+(?:(?:me|us|out|about)\s+)*(?:all|every|each)\b"
    r"|\b(?:what|which)\s+(?:is|are|were)\s+(?:all|every|each)\b"
    r"|\b(?:complete|full|entire|exhaustive|comprehensive)\s+list\b"
    r"|\b(?:all|every|each|list)\s+(?:of\s+)?(?:the\s+)?(?:[\w-]+\s+){1,3}(?:in|throughout|across)\s+"
    r"(?:the|this|our|my)\s+(?:[\w-]+\s+){0,3}(?:agreement|contract)\b"
    r"|\beverything\b[^.?!]{0,60}\b(?:agreement|contract)\b",
    re.IGNORECASE,
)


def asks_for_everything(message: str, queries: list[str]) -> bool:
    """queries too: a follow-up such as "and for vacation?" is only a list question once it is condensed."""
    return any(_ASKS_FOR_EVERYTHING_RE.search(text) for text in (message, *queries))


def holds_selected_articles(context: str) -> bool:
    """False when the context starts with the whole agreement, or the setting is off."""
    return SELECTED_ARTICLES_ENABLED and not context.startswith(format_full_document(FULL_AGREEMENT_SOURCE, ""))


def with_whole_agreement(context: str) -> str:
    """The same excerpts, after the whole documents instead of the selected articles."""
    return _full_documents_block() + _DOCUMENTS_END + split_full_documents(context)[1]


def build_answer_context(snippets: list[dict], article_snippets: list[dict] | None = None) -> str:
    """The context block for the answer model: excerpts, after the whole documents when that is on.

    Excerpts of those documents stay in as pointers. Given only the whole text, the model
    sometimes missed a clause that search had found. With selected articles, article_snippets
    are further search results: they choose articles but are not sent themselves.
    """
    if not FULL_AGREEMENT_ENABLED:
        return format_rag_context(snippets)
    logger.info(f"[full-agreement] excerpts={len(snippets)}")
    if SELECTED_ARTICLES_ENABLED:
        return _selected_articles_block([*snippets, *(article_snippets or [])]) + format_rag_context(snippets)
    return _full_documents_block() + format_rag_context(snippets)


def split_full_documents(context: str) -> tuple[str, str]:
    """Split a context into the whole documents and the excerpts after them.

    Providers cache a prompt by its opening text. The fact-check uses this to put the
    documents ahead of the answer it checks, which is different every time.
    """
    if not FULL_AGREEMENT_ENABLED:
        return "", context
    if SELECTED_ARTICLES_ENABLED:
        documents, end, excerpts = context.partition(_DOCUMENTS_END)
        return (documents + end, excerpts) if end else ("", context)
    block = _full_documents_block()
    if not context.startswith(block):
        return "", context
    return block, context[len(block):]


def with_whole_side_agreements(snippets: list[dict]) -> list[dict]:
    """Replace the excerpts of each side agreement with its whole text, where its first excerpt was.

    The longest has about 1,000 words. Many cover only some offices or jobs, and an excerpt can leave out which.
    """
    paths = getattr(_get_active_main(), "_source_path_map", _source_path_map)
    whole: list[dict] = []
    sent: set[str] = set()
    for snippet in snippets:
        source = snippet.get("source", "")
        if not is_side_agreement(source):
            whole.append(snippet)
        elif source not in sent:
            path = paths.get(source)
            if path is None or path.suffix.lower() != ".md":
                logger.warning(f"[side-agreements] missing or non-markdown path for {source!r}; keeping excerpt")
                whole.append(snippet)
                continue
            try:
                text = path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError) as exc:
                logger.warning(f"[side-agreements] failed to read {source!r}; keeping excerpt: {exc}")
                whole.append(snippet)
                continue
            sent.add(source)
            whole.append({"source": source, "text": text, "complete": True})
    return whole


async def get_rag_context(message: str, history: list[dict]) -> tuple[list[str], str, list[dict]]:
    if history and (not IS_DEV or os.getenv("AGNAV_FORCE_CONDENSE") == "true"):
        async with status_step("context synthesis...") as step:
            condensed = await condense_query(message, history)
            step.output = f'Condensed query: "{condensed}"'
    else:
        condensed = message

    queries = split_retrieval_queries(condensed) or [condensed]

    restated: list[str] = []
    # Local dev runs a lightweight model; like condensing, restate only in deployed
    # environments unless explicitly forced.
    if not IS_DEV or os.getenv("AGNAV_FORCE_RESTATE") == "true":
        async with status_step("query restatement...") as step:
            restated = await restate_query(condensed, queries)
            step.output = "; ".join(restated) if restated else "No restatement; using the original wording."

    async with status_step("retrieval...") as step:
        top_k_count = DEV_TOP_K if IS_DEV else PROD_TOP_K
        curr_index = _get_active_index()
        curr_chunks = _get_active_chunks()
        search_fn = _get_active_search_batch()
        unique_snippets = await asyncio.to_thread(
            assemble_rag_snippets, queries, curr_index, curr_chunks, search_fn, top_k_count
        )
        restated_start = len(unique_snippets)

        # Restated queries only add excerpts after the member's own retrieval, so
        # nothing the original wording found is ever displaced.
        if restated:
            try:
                restated_res = await asyncio.to_thread(
                    search_fn, curr_index, curr_chunks, restated, [top_k_count] * len(restated)
                )
            except Exception as exc:
                logger.warning(f"[query-restatement] restated retrieval failed; keeping the original excerpts: {exc}")
            else:
                unique_snippets = add_restated_snippets(unique_snippets, restated_res)

        logger.info(f"[retrieval-trace] {json.dumps(describe_retrieved_snippets(unique_snippets, restated_start))}")
        if FULL_AGREEMENT_ENABLED:
            unique_snippets = await asyncio.to_thread(with_whole_side_agreements, unique_snippets)
            replaced = [c["source"] for c in unique_snippets if c.get("complete")]
            if replaced:
                logger.info(f"[side-agreements] whole_documents={json.dumps(replaced)}")
        sources_found = set(c.get("source", "Unknown") for c in unique_snippets)
        step.output = f"Retrieved {len(unique_snippets)} matching excerpts from {len(sources_found)} reference documents."

    article_snippets = None
    whole_agreement = SELECTED_ARTICLES_ENABLED and asks_for_everything(message, queries)
    if SELECTED_ARTICLES_ENABLED and not whole_agreement:
        article_snippets = await asyncio.to_thread(
            assemble_rag_snippets, queries, curr_index, curr_chunks, search_fn, SELECTED_ARTICLES_TOP_K
        )
    # In a thread: matching excerpts to articles takes a few tenths of a second the first time.
    if whole_agreement:
        logger.info("[full-agreement] the question asks for a complete list; reading the whole agreement")
        context = await asyncio.to_thread(with_whole_agreement, format_rag_context(unique_snippets))
    else:
        context = await asyncio.to_thread(build_answer_context, unique_snippets, article_snippets)
    if FULL_AGREEMENT_ENABLED:
        # Reference links and citation checks read the sources from here.
        found = {c.get("source") for c in unique_snippets}
        unique_snippets.extend({"source": s, "text": ""} for s in FULL_DOCUMENT_SOURCES if s not in found)
    return queries, context, unique_snippets

def format_rag_error_message(exc: Exception) -> str:
    """Map exceptions to user-facing error messages, hiding internal error details."""
    if is_transient_llm_error(exc):
        return HIGH_TRAFFIC_MESSAGE
    if is_provider_down_error(exc):
        return PROVIDER_DOWN_MESSAGE
    return GENERIC_ERROR_MESSAGE

async def rag_stream(message: str, history: list[dict]) -> AsyncIterator[tuple[str, str]]:
    """Yields (chunk, context) for tests and legacy callers."""
    curr_index = _get_active_index()
    if curr_index is None:
        yield "⚠️ Knowledge base not loaded.", ""
        return
    try:
        main_mod = _get_active_main()
        ctx_fn = getattr(main_mod, "get_rag_context", get_rag_context)
        queries, context, snippets = await ctx_fn(message, history)
        rules = get_system_prompt(
            whole_documents=FULL_AGREEMENT_ENABLED, selected_articles=holds_selected_articles(context)
        ).format(manifest="", verify_message="")
        system = f"{rules}\n\nContext:\n{context}"

        messages = [*_recent_turns(history), {"role": "user", "content": message}]

        has_yielded_context = False
        stream_fn = getattr(main_mod, "unified_chat_stream", unified_chat_stream)
        async for chunk in stream_fn(
            model=CLAUDE_MODEL,
            max_tokens=RAG_MAX_TOKENS,
            system=system,
            messages=messages
        ):
            if not has_yielded_context:
                yield "", context
                has_yielded_context = True
            yield chunk, ""
    except Exception as exc:
        logger.error(f"[rag] Stream error: {exc}", exc_info=True)
        yield f"⚠️ API error: {exc}", ""

def _recent_turns(history: list[dict]) -> list[dict]:
    """The last question and answer, shortened, without the benefits link or component note: the model could copy them."""
    turns = []
    for h in history[-2:]:
        c = h["content"] if isinstance(h["content"], str) else str(h["content"])
        c = c.replace(BENEFITS_PAGE_NOTE, "").replace(COMPONENT_NOTE, "")
        turns.append({"role": h["role"], "content": c[:300] + "..." if len(c) > 300 else c})
    return turns


def _build_rag_prompt_and_messages(
    message: str,
    history: list[dict],
    *,
    context: str,
    queries: list[str],
    grieve_draft: bool = False,
    wizard_facts: dict[str, str] | None = None,
    extra_rules: str = "",
    include_scope_marker: bool = True,
) -> tuple[str, list[dict]]:
    """Build system prompt and capped 2-turn message list for RAG responses."""
    role_prompt = get_role_prompt(grieve_draft=grieve_draft, whole_documents=FULL_AGREEMENT_ENABLED)
    audit_rules = ""
    if grieve_draft:
        draft_guidance = build_grieve_draft_prompt_guidance(message, wizard_facts=wizard_facts)
        if draft_guidance:
            audit_rules += f"\n\n{draft_guidance}\n"
    matched_tests = _find_matched_doctrine_tests(message, queries)
    for test in matched_tests:
        audit_rules += f"\n\n--- MANDATORY LOGIC CHECK: {test.name.upper()} ---\n"
        audit_rules += f"This case involves potential issues related to {test.name}. You MUST follow the EXPLAIN/QUESTION/APPLY/CITE pattern (Explain the principle, ask the relevant Question, Apply it to the facts, and Cite the source).\n"
        audit_rules += f"Criteria:\n{test.content}\n"

    master_rules = get_system_prompt(
        include_scope_marker=include_scope_marker,
        whole_documents=FULL_AGREEMENT_ENABLED,
        selected_articles=holds_selected_articles(context),
    ).format(manifest="", verify_message="")
    extra_block = f"\n\n{extra_rules}" if extra_rules else ""
    if FULL_AGREEMENT_ENABLED:
        # The rules added for some questions go last: ahead of the agreement they would stop
        # the provider reusing its cached copy.
        reminder = f"{WHOLE_DOCUMENTS_REMINDER} {SCOPE_MARKER_REMINDER if include_scope_marker else ''}".rstrip()
        context, audit_rules = f"{context}\n\n{audit_rules}".rstrip() + f"\n\n{reminder}", ""
    system = (
        f"{master_rules}\n\n{role_prompt}\n\n{audit_rules}{extra_block}\n\n"
        f"--- KNOWLEDGE BASE CONTEXT ---\n{context}"
    )

    messages = [*_recent_turns(history), {"role": "user", "content": message}]
    return system, messages


async def rag_review_stream(
    message: str,
    history: list[dict],
    *,
    context: str | None = None,
    queries: list[str] | None = None,
    grieve_draft: bool = False,
    wizard_facts: dict[str, str] | None = None,
) -> AsyncIterator[str]:
    started = False
    try:
        main_mod = _get_active_main()
        if context is None or queries is None:
            ctx_fn = getattr(main_mod, "get_rag_context", get_rag_context)
            q_new, c_new, s_new = await ctx_fn(message, history)
            if context is None:
                context = c_new
            if queries is None:
                queries = q_new

        system, messages = _build_rag_prompt_and_messages(
            message,
            history,
            context=context,
            queries=queries,
            grieve_draft=grieve_draft,
            wizard_facts=wizard_facts,
        )

        stream_fn = getattr(main_mod, "unified_chat_stream", unified_chat_stream)
        async for text in stream_fn(
            model=REVIEWER_MODEL,
            max_tokens=REVIEWER_MAX_TOKENS,
            system=system,
            messages=messages
        ):
            started = started or bool(text.strip())
            yield text
    except Exception as exc:
        logger.error(f"[rag] Pipeline error: {exc}", exc_info=True)
        # Set apart from an answer that was cut off partway.
        yield ("\n\n" if started else "") + format_rag_error_message(exc)


async def rag_structured_response(
    message: str,
    history: list[dict],
    *,
    context: str | None = None,
    queries: list[str] | None = None,
    snippets: list[dict] | None = None,
) -> tuple[StructuredResponse, str]:
    """Generate, validate, and render a structured report response (retry once, then fail loud)."""
    main_mod = _get_active_main()
    if context is None or queries is None or snippets is None:
        ctx_fn = getattr(main_mod, "get_rag_context", get_rag_context)
        q_new, c_new, s_new = await ctx_fn(message, history)
        if context is None:
            context = c_new
        if queries is None:
            queries = q_new
        if snippets is None:
            snippets = s_new

    report_standard = (
        "REPORT STANDARD: Output is a factual report, not a conversation. "
        "No conversational filler, no first-person warmth, no persona.\n"
        f"{STRUCTURED_RESPONSE_FORMAT_INSTRUCTIONS}"
    )
    system, messages = _build_rag_prompt_and_messages(
        message,
        history,
        context=context,
        queries=queries,
        extra_rules=report_standard,
        include_scope_marker=False,
    )

    retrieved_sources: set[str] | None = None
    if snippets is not None:
        retrieved_sources = {
            str(s.get("source", "")).strip()
            for s in snippets
            if s.get("source") and s.get("source") != "Unknown"
        }

    create_fn = getattr(main_mod, "unified_chat_create", unified_chat_create)
    structured = await generate_structured_response(
        create_fn,
        model=REVIEWER_MODEL,
        system=system,
        messages=messages,
        max_tokens=REVIEWER_MAX_TOKENS,
        temperature=0.0,
        retrieved_sources=retrieved_sources,
    )

    rendered = render_structured_response(structured, retrieved_sources=retrieved_sources)
    return structured, rendered

# ─── Documents & Index Lifecycle ─────────────────────────────────────────────
def _get_download_source_files() -> list[Path]:
    """Scan DATA_DIR for PDF and MD files. Excludes test_fixtures/."""
    if not DATA_DIR.exists():
        return []
    fixtures_dir = DATA_DIR / "test_fixtures"
    files = [
        p for p in DATA_DIR.rglob("*")
        if p.suffix.lower() in (".pdf", ".md")
        and not p.is_relative_to(fixtures_dir)
        and not p.name.endswith(".integrity.md")
    ]
    return sorted(list(set(files)), key=lambda p: str(p))

def resolve_pdf_path(md_path: Path) -> Path:
    """Resolve the matching PDF file path for a given Markdown source path."""
    if md_path.suffix.lower() == ".pdf":
        return md_path

    main_mod = _get_active_main()
    effective_docs_dir = getattr(main_mod, "PUBLIC_DOCS_DIR", PUBLIC_DOCS_DIR)

    pdf_same_dir = md_path.with_suffix(".pdf")
    if pdf_same_dir.exists():
        return pdf_same_dir

    exact_pdf = effective_docs_dir / f"{md_path.stem}.pdf"
    if exact_pdf.exists():
        return exact_pdf

    for found_pdf in effective_docs_dir.rglob(f"{md_path.stem}.pdf"):
        if found_pdf.is_file():
            return found_pdf

    if "_-_" in md_path.stem:
        base_stem = md_path.stem.split("_-_")[0]
        prefix_pdf = effective_docs_dir / f"{base_stem}.pdf"
        if prefix_pdf.exists():
            return prefix_pdf

        for found_pdf in effective_docs_dir.rglob(f"{base_stem}.pdf"):
            if found_pdf.is_file():
                return found_pdf

    return md_path

_GRIEVANCE_FORM_REQUEST_RE = re.compile(
    r"(?:"
    r"\bgrievance\s+(?:form|forms|guide|template|pdf|instructions)\b"
    r"|\b(?:form|forms)\s+(?:for|to\s+file)\s+(?:a\s+)?grievance\b"
    r"|\bgrievance\s*-\s*[0abc]\b"
    r"|\b(?:file|filing|submit|submitting|start|starting|initiate|initiating|lodge|lodging|present|presenting|draft|drafting)\s+(?:a\s+|an\s+|the\s+|my\s+)?grievance\b"
    r"|\bhow\s+(?:do\s+i|can\s+i|to)\s+grieve\b"
    r"|\b(?:challenge|challenging|contest|contesting|dispute|disputing|appeal|appealing|grieve|grieving)\s+"
    r"(?:(?:a|an|the|my|our)\s+)?(?:(?:employer|management|supervisor)(?:['’]s)?\s+|contract\s+)?"
    r"(?:denial|refusal|decision|violation|breach|discipline|suspension|dismissal)\b"
    r")",
    re.IGNORECASE,
)


def query_requests_grievance_forms(query: str) -> bool:
    """Return True when the user explicitly asks about filing a grievance, forms, or challenging an employer denial/violation."""
    if not query:
        return False
    return bool(_GRIEVANCE_FORM_REQUEST_RE.search(query))


# Each component has its own agreement, and only one is sent (#955). A steward helping a member of another
# component must be able to see that, and an answer about that member must not seem to be for this one. It names no document: the suitability gate would take that for a source
# and pass a made-up answer.
COMPONENT_NOTE = "\n\n*Component rules shown are for Social, Information & Health only. Other components have their own.*"


def component_note(scope: str | None) -> str:
    """Return the line that says which component an answer is for, or "" when that does not matter."""
    return COMPONENT_NOTE if FULL_AGREEMENT_ENABLED and scope not in ("out", "refer") else ""


# The benefits guides are not in the sources (#1106), so the app points to the page that has the amounts (#1120).
# It adds the link itself: a model can mistype an address.
BENEFITS_PAGE_NOTE = (
    "\n\n**Benefit plan details:** the agreement's extended health care plan is Clause 25.2 and its dental plan is "
    "Clause 25.3. For what the plans cover, their limits, enrolment and claims, see "
    "[Benefits for bargaining unit employees]"
    "(https://www2.gov.bc.ca/gov/content/careers-myhr/all-employees/pay-benefits/benefits/bargaining-benefits)."
)
# The extended health, dental and group life clauses, inside a citation to the Main Agreement...
_PLAN_CLAUSE_IN_CITATION_RE = re.compile(
    r"(?<![\d.])25\.[234](?![\d.]\d|\d)"
    r"|\barticle\s+25(?!\.?\d)(?!\s*[-\u2013\u2014:,(]\s*(?!extended\s+health|dental|(?:group|basic)\s+life|health\s+and\s+welfare)[a-z])",
    re.IGNORECASE,
)
_PLAN_TITLE_IN_CITATION_RE = re.compile(
    r"extended health|dental plan|(?:group|basic) life",
    re.IGNORECASE,
)
_OTHER_CONTAINER_IN_CITATION_RE = re.compile(
    r"\b(?:mou|moa|loa|memorandum|wage\s+scales?|(?<!information )appendix)\b", re.IGNORECASE
)
_OTHER_DOC_IN_SENTENCE_RE = re.compile(
    r"\b(?:regulation|(?:the|an)\s+act|(?-i:[A-Z][A-Za-z]+\s+Act)|code|component\s+agreement|wage\s+scales?|standards\s+of\s+conduct|mou|moa|loa|memorandum|(?<!information )appendix)\b",
    re.IGNORECASE,
)
_MAIN_AGREEMENT_WAGE_RE = re.compile(
    r"\b(?:main|collective)\s+agreement(?!\s*[-\u2013\u2014(:,]?\s*wage\b)\b", re.IGNORECASE
)
_BARE_CLAUSE_PART_RE = re.compile(
    r"^\s*(?:information\s+appendix\b|(?:(?:clauses?|cl\.?|articles?|art\.?|sections?|sec\.?|s\.|para(?:graphs?)?|pp?\.?|pages?|§)\s*)?\d)",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(r"[;!?\n]|(?<!\b[A-Za-z])\.(?=\s|$)")
# ...and in a sentence, unless it goes on to name another document.
_MAIN_AGREEMENT_REF = (
    r"(?:the\s+)?(?:BCGEU\s+)?(?:20th\s+)?(?:Main|collective)\s+Agreement"
    r"(?!\s*(?:['\u2019]s\s+|[-\u2013\u2014(:,]\s*)?(?:wage|mou|moa|loa|memorandum|(?<!information )appendix)\b)\b"
)
_MARKDOWN_EMPHASIS_RE = re.compile(r"\*+|(?<!\w)_+|_+(?!\w)")
_CLAUSE_LIST_TAIL = r"(?:\s*(?:,\s*(?:and|&|or)|,|and|&|or)\s*(?:(?:clause|article)s?\s+)?25\.[234](?:\([a-z\d]+\))*)*"
_PLAN_IN_PROSE_RE = re.compile(
    rf"\b(?:clause|article)s?\s+25\.[234](?![\d.]\d|\d)(?:\([a-z\d]+\))*(?>{_CLAUSE_LIST_TAIL})"
    rf"(?!\(|\s+\([^)]*(?:regulation|act|code|component|wage|standards|mou|moa|loa|memorandum|appendix)\b|\s+(?:of|in|under)\s+(?!{_MAIN_AGREEMENT_REF}))"
    rf"|(?<![\d.])25\.[234](?:\([a-z\d]+\))*\s+of\s+{_MAIN_AGREEMENT_REF}",
    re.IGNORECASE,
)


def _is_main_agreement_citation(part: str) -> bool:
    return bool(_MAIN_AGREEMENT_WAGE_RE.search(part))


def _cites_a_benefit_plan(answer: str) -> bool:
    answer = _MARKDOWN_EMPHASIS_RE.sub("", answer)
    cited = list(re.finditer(r"\[([^\]\n]+)\]", answer))
    for m in cited:
        group_parts = m.group(1).split(";")
        main_parts: list[str] = []
        in_main = False
        for part in group_parts:
            if _is_main_agreement_citation(part):
                in_main = not _OTHER_CONTAINER_IN_CITATION_RE.search(part)
                if in_main:
                    main_parts.append(part)
            elif (
                in_main
                and _BARE_CLAUSE_PART_RE.match(part)
                and not _OTHER_CONTAINER_IN_CITATION_RE.search(part)
                and not _OTHER_DOC_IN_SENTENCE_RE.search(part)
            ):
                main_parts.append(part)
            else:
                in_main = False
        has_other_25_clause = any(re.search(r"\b25\.(?![234]\b)\d+", p) for p in main_parts)
        for part in main_parts:
            if _PLAN_TITLE_IN_CITATION_RE.search(part):
                return True
            if _PLAN_CLAUSE_IN_CITATION_RE.search(part):
                if has_other_25_clause and not re.search(r"(?<![\d.])25\.[234](?![\d.]\d|\d)", part):
                    continue
                return True
    in_citation = [(m.start(), m.end()) for m in cited]
    boundaries = [b.start() for b in _SENTENCE_BOUNDARY_RE.finditer(answer)]
    for m in _PLAN_IN_PROSE_RE.finditer(answer):
        if any(s <= m.start() < e for s, e in in_citation):
            continue
        if _MAIN_AGREEMENT_WAGE_RE.search(m.group(0)) or re.match(
            rf"\s+(?:of|in|under)\s+{_MAIN_AGREEMENT_REF}", answer[m.end():], re.IGNORECASE
        ):
            return True
        sent_start = max((b + 1 for b in boundaries if b < m.start()), default=0)
        sent_end = min((b for b in boundaries if b >= m.end()), default=len(answer))
        sentence = answer[sent_start:sent_end]
        if _OTHER_DOC_IN_SENTENCE_RE.search(sentence):
            continue
        follow = re.match(
            r"(?:[^.!?\n;\[]|\.(?!\s|$)|(?<=\b[A-Za-z])\.|(?<=\bcf)\.|\[[^\]]+\]\([^)]*\))*\[([^\]\n]+)\](?!\()",
            answer[m.end():],
        )
        if follow:
            follow_parts = follow.group(1).split(";")
            other_doc_in_follow = any(
                _OTHER_CONTAINER_IN_CITATION_RE.search(p)
                or (not _is_main_agreement_citation(p) and _OTHER_DOC_IN_SENTENCE_RE.search(p))
                or (not _is_main_agreement_citation(p) and _PLAN_CLAUSE_IN_CITATION_RE.search(p))
                for p in follow_parts
            )
            other_clause_in_follow = bool(
                re.search(r"\b(?!25\.[234]\b)\d+\.\d+|\barticle\s+(?!25\b)\d+", follow.group(1), re.IGNORECASE)
            )
            later_other_doc_plan = any(
                not _is_main_agreement_citation(p) and _PLAN_CLAUSE_IN_CITATION_RE.search(p)
                for c in cited
                if sent_start <= c.start() < sent_end
                for p in c.group(1).split(";")
            )
            if (
                not other_doc_in_follow
                and not other_clause_in_follow
                and not later_other_doc_plan
                and any(
                    _is_main_agreement_citation(p)
                    and not _OTHER_CONTAINER_IN_CITATION_RE.search(p)
                    for p in follow_parts
                )
            ):
                return True
            continue
        return True
    return False


# Used only when the sources fall short: then the model often cites nothing (2 of 5 massage answers on #1124).
# On other answers these words also match time off for the dentist.
_BENEFIT_PLAN_QUESTION_RE = re.compile(
    r"\b(?:"
    r"dental|dentists?|orthodon\w+|braces|crowns?|root\s+canals?|massages?|rmt|physio\w*|physical\s+therapy|chiro\w*|acupunctur\w+|naturopath\w*"
    r"|podiatr\w+|orthotics?|counsell?ing|psycholog\w+|psychiatr\w+|ambulance|paramedical|hearing\s+aids?|eye\s+exams?"
    r"|vision\s+(?:care|plans?|coverage|benefits?|exams?|allowance|limits?|claims?)"
    r"|(?:cover\w*|reimburs\w*|plan|insurance|benefits?|claims?)\b[^.?!\n]{0,30}\bvision"
    r"|vision\b[^.?!\n]{0,40}\b(?:cover\w*|reimburs\w*|eligible|dependents?|family|spouse|limit|maximum|claim|glasses|contacts?|optomet\w*)"
    r"|(?<!safety\s)(?:eye)?glasses"
    r"|contact\s+lenses|prescriptions?|medications?|drug\s+(?:plan|coverage)|critical\s+illness|extended\s+health"
    r"|health\s+(?:plan|spending)|canada\s+life|(?:life|travel)\s+insurance|benefits?\s+(?:plan|package|coverage)"
    r"|(?:what|my|our|health|group|extended|medical|employee)\s+benefits"
    r")\b",
    re.IGNORECASE,
)

# Unwanted massages, and protective gear that the Employer supplies.
_NOT_A_PLAN_QUESTION_RE = re.compile(
    r"\b(?:harass\w*|unwanted|inappropriate\w*|(?<!in\s)touch(?:ing|ed|es)?(?!\s+base\b)|keeps?\s+(?:giving|offering)|safety\s+glasses)\b", re.IGNORECASE
)


def benefits_page_note(query: str, answer: str, scope: str | None) -> str:
    """Return the line that links to the benefits page, or "" when the answer is not about the benefit plans."""
    if scope not in ("answered", "partial", "not_found"):
        return ""
    # A grievance over a refused claim needs the grievance steps, not the plan's limits.
    if query_requests_grievance_forms(query) or re.search(
        r"\b(?:griev(?:e|ed|ances?|ors?)|aggrieved)\b"
        r"|\bgrieving\s+(?:a|an|my|the|this|that)\s+(?:\w+\s+){0,2}(?:claim|denial|rejection|refusal|decision|deduction|overpayment|coverage)\b",
        query,
        re.IGNORECASE,
    ):
        return ""
    sources_fall_short = (
        scope != "answered" and _BENEFIT_PLAN_QUESTION_RE.search(query) and not _NOT_A_PLAN_QUESTION_RE.search(query)
    )
    return BENEFITS_PAGE_NOTE if sources_fall_short or _cites_a_benefit_plan(answer) else ""


def _is_grievance_form_source(md_path: Path, download_path: Path, rel_url: str) -> bool:
    """Return True when a retrieved document belongs to the grievance forms directory."""
    return (
        "forms" in md_path.parts
        or "forms" in download_path.parts
        or rel_url.startswith("/public/docs/forms/")
    )


_PUBLISHER_PREFIX_RE = re.compile(r"^(?:BCGEU|Gov BC|BC) ")


# Blockquote lines and "quoted text": a clause quoted from one document can name another.
_QUOTED_TEXT_RE = re.compile(r'^[ \t]*>.*$|"[^"\n]*"|“[^”\n]*”', re.MULTILINE)

# Web links that quoted statutes carry, such as "[Labour Relations Code](/civix/...)". Ours go to /public/docs/.
_OUTSIDE_LINK_RE = re.compile(r"\[[^\]\n]*\]\((?!/public/docs/)(?:/|#|https?:)[^)\n]*\)")


def _find_cited_sources(answer: str, source_names: set[str]) -> set[str]:
    """Return the source names an answer cites, whatever their letter case.

    Where a citation opens, a name counts with or without its publisher ("Standards of Conduct").
    Elsewhere only the full name counts, and not inside quoted text.
    """
    full_names: dict[str, str] = {}
    short_names: dict[str, str] = {}
    for name in sorted(source_names):
        full = name.replace("_", " ")
        full_names[full.lower()] = name
        short_names.setdefault(_PUBLISHER_PREFIX_RE.sub("", full).lower(), name)

    def find(names: dict[str, str], opening: str, text: str) -> set[str]:
        # Longest first: "BCGEU 20th Main Agreement Wage Scales" does not cite the Main Agreement.
        options = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
        found = re.findall(rf"{opening}({options})(?!\w)", text, re.IGNORECASE)
        return {names[name.lower()] for name in found}

    if not full_names:
        return set()
    answer = _OUTSIDE_LINK_RE.sub(" ", answer)
    return find({**short_names, **full_names}, r"(?:(?<=[\[(])|(?<=; ))", answer) | find(
        full_names, r"(?<!\w)", _QUOTED_TEXT_RE.sub(" ", answer)
    )


def build_reference_links(
    snippets: list[dict],
    source_path_map: dict[str, Path] | None = None,
    *,
    answer: str | None = None,
    include_grievance_forms: bool = True,
) -> list[str]:
    """Build clean reference document links for retrieved sources.

    Given an answer, link only the sources it cites. Some documents go to the model with every
    question, so most answers do not use them all. Grievance forms are offered to fill in, not
    cited, so include_grievance_forms alone decides those.
    """
    main_mod = _get_active_main()
    active_path_map = source_path_map or getattr(main_mod, "_source_path_map", _source_path_map)
    effective_docs_dir = getattr(main_mod, "PUBLIC_DOCS_DIR", PUBLIC_DOCS_DIR)

    cited = None
    if answer is not None:
        cited = _find_cited_sources(answer, {*active_path_map, *(s.get("source") or "" for s in snippets)} - {""})

    ref_links = []
    seen_sources = set()
    for s in snippets:
        source_name = s.get("source", "")
        if source_name and source_name not in seen_sources and source_name != "Unknown":
            md_path = active_path_map.get(source_name)
            if md_path:
                download_path = resolve_pdf_path(md_path)
                if download_path.exists():
                    try:
                        rel_path = download_path.relative_to(effective_docs_dir)
                        rel_url = f"/public/docs/{rel_path}"
                    except ValueError:
                        rel_url = f"/public/docs/{download_path.name}"
                    if _is_grievance_form_source(md_path, download_path, rel_url):
                        wanted = include_grievance_forms
                    else:
                        wanted = cited is None or source_name in cited
                    if not wanted:
                        seen_sources.add(source_name)
                        continue
                    clean_title = source_name.replace("_", " ")
                    ref_links.append(f"- [{clean_title}]({rel_url})")
            seen_sources.add(source_name)
    return ref_links

def startup(force_rebuild: bool = False):
    global _index, _chunks, INTEGRITY_WARNING, _source_path_map

    provider = get_llm_provider()
    logger.info(f"[startup] AgNav {AGNAV_VERSION} starting...")
    logger.info(f"[startup] Provider: {provider}")
    logger.info(f"[startup] Default Model: {DEFAULT_MODEL_LLM}")
    logger.info(f"[startup] Build Integrity: {AGNAV_VERSION}")

    main_mod = _get_active_main()
    active_test_registry = getattr(main_mod, "_test_registry", _test_registry)
    active_test_registry.load(TESTS_DIR)

    import indexing
    indexing.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        test_file = indexing.CACHE_DIR / "permissions_test"
        test_file.touch()
        test_file.unlink()
    except Exception as e:
        logger.warning(f"[startup] {CACHE_DIR} is not writable: {e}. Indexing may fail.")

    fetch_cache_fn = getattr(main_mod, "_fetch_pdf_cache_if_missing", _fetch_pdf_cache_if_missing)
    load_index_fn = getattr(main_mod, "load_precomputed_index", load_precomputed_index)
    build_index_fn = getattr(main_mod, "build_index_from_sources", build_index_from_sources)

    fetch_cache_fn()
    _index, _chunks = load_index_fn()
    if _index is None or force_rebuild:
        _index, _chunks = build_index_fn(force=True)
    if _index is not None:
        get_files_fn = getattr(main_mod, "_get_rag_source_files", _get_rag_source_files)
        get_name_fn = getattr(main_mod, "_get_source_name", _get_source_name)
        all_files = get_files_fn()
        _source_path_map = {get_name_fn(p.stem): p for p in all_files}
        report_fn = getattr(main_mod, "get_integrity_report", get_integrity_report)
        report = report_fn()
        failed_files = report.get("failed_files", []) if isinstance(report, dict) else []
        INTEGRITY_WARNING = (
            f"Integrity check failed for: {', '.join(failed_files)}"
            if failed_files
            else None
        )

    # Sync state into main module if present
    if main_mod:
        main_mod._index = _index
        main_mod._chunks = _chunks
        main_mod._source_path_map = _source_path_map
        main_mod.INTEGRITY_WARNING = INTEGRITY_WARNING

    if FULL_AGREEMENT_ENABLED:
        _full_documents_block()  # if one is missing, fail when a chat opens

    get_download_files_fn = getattr(main_mod, "_get_download_source_files", _get_download_source_files)
    doc_list = get_download_files_fn()
    logger.info(f"[startup] {len(doc_list)} reference documents found.")

async def _ensure_startup() -> None:
    global _startup_done
    if _startup_done:
        return
    async with _startup_lock:
        if _startup_done:
            return
        await asyncio.to_thread(startup)
        _startup_done = True
