"""Standalone stripped-down AgNav demo (no RAG, no embeddings, no DB).

Run from repo root with:
    uv run --project app chainlit run demo/app.py --port 8001
"""

import os
import sys
import time
from pathlib import Path

import chainlit as cl
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from documents import DEFAULT_DOC, DOCUMENTS, build_system_prompt  # noqa: E402

MODEL_ID = os.environ.get("HF_MODEL_ID", "google/gemma-4-31B-it")
ROUTER_URL = "https://router.huggingface.co/v1"
REQUEST_TIMEOUT_S = 180.0
MAX_TOKENS = 2048
VALID_MODES = {"qa", "grievance"}

_CLIENT: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _CLIENT
    if _CLIENT is None:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("Missing HF_TOKEN environment variable.")
        _CLIENT = AsyncOpenAI(
            base_url=ROUTER_URL,
            api_key=token,
            timeout=REQUEST_TIMEOUT_S,
        )
    return _CLIENT


def _resolve_doc_name(raw_name: str | None) -> str:
    if raw_name and raw_name in DOCUMENTS:
        return raw_name
    return DEFAULT_DOC


@cl.set_chat_profiles
async def chat_profiles() -> list[cl.ChatProfile]:
    return [
        cl.ChatProfile(
            name=name,
            markdown_description=meta["description"],
            default=(name == DEFAULT_DOC),
        )
        for name, meta in DOCUMENTS.items()
    ]


@cl.on_chat_start
async def on_chat_start() -> None:
    doc_name = _resolve_doc_name(cl.user_session.get("chat_profile"))
    mode = "qa"
    cl.user_session.set("doc_name", doc_name)
    cl.user_session.set("mode", mode)
    cl.user_session.set("system_prompt", build_system_prompt(doc_name, mode))
    cl.user_session.set("history", [])

    await cl.Message(
        content=(
            f"Loaded **{doc_name}** directly into context (no RAG/search).\n"
            "Ask a question, or click **Draft a grievance** to switch modes."
        ),
        actions=[
            cl.Action(
                name="toggle_mode",
                payload={"mode": "grievance"},
                label="Draft a grievance",
            )
        ],
    ).send()


@cl.action_callback("toggle_mode")
async def on_toggle_mode(action: cl.Action) -> None:
    await action.remove()
    raw_mode = action.payload.get("mode", "qa")
    new_mode = raw_mode if raw_mode in VALID_MODES else "qa"
    current_mode = cl.user_session.get("mode") or "qa"
    doc_name = _resolve_doc_name(cl.user_session.get("doc_name"))

    if new_mode == current_mode:
        return

    cl.user_session.set("mode", new_mode)
    cl.user_session.set("system_prompt", build_system_prompt(doc_name, new_mode))
    cl.user_session.set("history", [])

    next_mode = "qa" if new_mode == "grievance" else "grievance"
    next_label = "Back to Q&A" if new_mode == "grievance" else "Draft a grievance"
    await cl.Message(
        content=f"Switched to **{new_mode}** mode for **{doc_name}**.",
        actions=[
            cl.Action(
                name="toggle_mode",
                payload={"mode": next_mode},
                label=next_label,
            )
        ],
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    query = (message.content or "").strip()
    if not query:
        await cl.Message(content="Please enter a question.").send()
        return

    doc_name = _resolve_doc_name(cl.user_session.get("doc_name"))
    mode = cl.user_session.get("mode")
    if mode not in VALID_MODES:
        mode = "qa"
    system_prompt = cl.user_session.get("system_prompt") or build_system_prompt(
        doc_name, mode
    )
    history: list[dict[str, str]] = cl.user_session.get("history") or []

    # Strictly static prefix first (system_prompt), dynamic history/query last.
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": query})

    try:
        client = _get_client()
        t0 = time.perf_counter()
        resp = await client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            temperature=0.0,
            max_tokens=MAX_TOKENS,
        )
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        await cl.Message(content=f"Request failed: {exc}").send()
        return

    if not resp.choices:
        await cl.Message(content="No response returned by the model.").send()
        return

    answer = resp.choices[0].message.content or ""
    usage = resp.usage
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", 0) or 0
    hit_pct = (cached_tokens / prompt_tokens * 100.0) if prompt_tokens else 0.0

    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": answer})
    cl.user_session.set("history", history)

    footer = (
        f"\n\n---\n"
        f"`{MODEL_ID}` · {elapsed:.1f}s · "
        f"in={prompt_tokens:,} (cached={cached_tokens:,}, {hit_pct:.0f}%) · "
        f"out={completion_tokens:,}"
    )
    await cl.Message(content=answer + footer).send()
