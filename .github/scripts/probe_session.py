"""TEMPORARY (#1070, never merged): does a session id keep the documents cached between questions?"""
import asyncio
import json
import os
import time
import uuid

import main as app  # noqa: F401
from services import llm

LIMIT_USD, READ_USD = 0.90, 0.0186
PRICE = {"in": 0.113, "hit": 0.056, "out": 0.189}
spent = reserved = 0.0
MODEL = f"{llm.DEFAULT_HF_MODEL_ID}:{os.environ['AGNAV_HF_PROVIDER']}"


async def call(client, messages, session, label, cap):
    global spent, reserved
    if spent + reserved + cap > LIMIT_USD:
        print(f"PROBE skipped {label}: budget", flush=True)
        return
    reserved += cap
    extra = {}
    if session:
        extra = {"extra_body": {"session_id": session, "prompt_cache_key": session}, "extra_headers": {"x-session-id": session}}
    t0, first, usage, error = time.perf_counter(), None, None, None
    try:
        stream = await client.chat.completions.create(model=MODEL, messages=messages, max_tokens=8, stream=True,
                                                      stream_options={"include_usage": True}, timeout=120, **extra)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content and first is None:
                first = round(time.perf_counter() - t0, 2)
            usage = chunk.usage or usage
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    hit = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
    reserved -= cap
    spent += ((usage.prompt_tokens - (hit or 0)) * PRICE["in"] + (hit or 0) * PRICE["hit"] + usage.completion_tokens * PRICE["out"]) / 1e6 if usage else cap
    print("PROBE " + json.dumps({**label, "first_s": first, "prompt": getattr(usage, "prompt_tokens", None), "cached": hit, "error": error}), flush=True)
    return error


def prompt(nonce, question):
    system, messages = llm._build_rag_prompt_and_messages(
        question, [], persona_mode="Lookup", queries=[question],
        context=llm.build_answer_context([{"source": "Employment Standards Act", "text": f"Excerpt for {question}"}]))
    return [{"role": "system", "content": f"{nonce}\n{system}"}, *messages]


async def pair(client, start, gap, session, rep):
    await asyncio.sleep(start)
    nonce = uuid.uuid4().hex
    key = f"agnav-{nonce}" if session else None
    label = {"session": session, "gap_s": gap, "rep": rep}
    await call(client, prompt(nonce, "How much notice is needed for a layoff?"), key, {**label, "step": "load 1"}, READ_USD)
    await call(client, prompt(nonce, "Who pays for my uniform?"), key, {**label, "step": "load 2"}, READ_USD)
    await asyncio.sleep(gap)
    await call(client, prompt(nonce, "Can my shift be changed without notice?"), key, {**label, "step": "question"}, READ_USD)


async def main():
    await llm._ensure_startup()
    client = llm.get_llm_client("huggingface").with_options(max_retries=0)
    if await call(client, [{"role": "user", "content": "Say hi."}], "agnav-check", {"step": "accepts session id"}, 0.0001):
        raise SystemExit("PROBE the router refused the session id")
    plan = [(gap, False, rep) for rep in range(2) for gap in (1500, 900, 300, 5)]
    plan += [(gap, True, rep) for rep in range(2) for gap in (900, 5)]
    await asyncio.gather(*(pair(client, i * 30, *p) for i, p in enumerate(plan)))
    print(f"PROBE done spent={spent:.3f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
