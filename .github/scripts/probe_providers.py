"""TEMPORARY (#1070, never merged): time an uncached read of the whole documents per provider."""
import asyncio
import json
import os
import time
import urllib.request
import uuid

import main as app  # noqa: F401  (llm looks the active app up)
from services import llm

PROVIDERS = ["primeintellect", "inworld", "modelrun", "crusoe", "inferact-vllm"]
QUESTION = "How much notice is needed for a layoff?"
LIMIT_USD = 0.25
MAX_TOKENS = 200
PROMPT_TOKENS = 161_000  # a little over the 159,190 measured in run 52359453403


def prices():
    with urllib.request.urlopen("https://router.huggingface.co/v1/models", timeout=30) as resp:
        models = json.load(resp)["data"]
    model = next(m for m in models if m["id"] == llm.DEFAULT_HF_MODEL_ID)
    return {p["provider"]: p["pricing"] for p in model["providers"]}


async def ask(client, provider, round_no, price):
    system, messages = llm._build_rag_prompt_and_messages(
        QUESTION, [], persona_mode="Lookup", queries=[QUESTION],
        context=llm.build_answer_context([{"source": "Employment Standards Act", "text": "Excerpt."}]))
    # A different opening line each time, so no provider can reuse a cached copy.
    system = f"{uuid.uuid4().hex}\n{system}"
    t0 = time.perf_counter()
    first = usage = error = None
    chars = 0
    try:
        stream = await client.chat.completions.create(
            model=f"{llm.DEFAULT_HF_MODEL_ID}:{provider}", max_tokens=MAX_TOKENS, stream=True,
            stream_options={"include_usage": True}, timeout=100,
            messages=[{"role": "system", "content": system}, *messages])
        async for chunk in stream:
            text = (chunk.choices[0].delta.content or "") if chunk.choices else ""
            if text and first is None:
                first = time.perf_counter() - t0
            chars += len(text)
            usage = chunk.usage or usage
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    total = time.perf_counter() - t0
    details = getattr(usage, "prompt_tokens_details", None)
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    # No usage (an error or a timeout) is counted as fully charged.
    cost = ((prompt or PROMPT_TOKENS) * price["input"] + (completion or MAX_TOKENS) * price["output"]) / 1e6
    print("PROBE " + json.dumps({
        "round": round_no, "provider": provider, "first_s": first and round(first, 2), "total_s": round(total, 2),
        "prompt": prompt, "cached": getattr(details, "cached_tokens", None), "completion": completion,
        "chars": chars, "cost_usd": round(cost, 5), "error": error}), flush=True)
    return cost


async def main():
    await llm._ensure_startup()
    price = prices()
    print("PROBE prices " + json.dumps({p: price.get(p) for p in PROVIDERS}), flush=True)
    # The client retries twice on its own by default, and each retry could be charged.
    client = llm.get_llm_client("huggingface").with_options(max_retries=0)
    spent = 0.0
    for round_no, order in enumerate((PROVIDERS, PROVIDERS[::-1]), start=1):
        for provider in order:
            worst = (PROMPT_TOKENS * price[provider]["input"] + MAX_TOKENS * price[provider]["output"]) / 1e6
            if spent + worst > LIMIT_USD:
                print(f"PROBE stopped before {provider} round {round_no}: spent {spent:.4f}", flush=True)
                return
            spent += await ask(client, provider, round_no, price[provider])
    print(f"PROBE done spent={spent:.4f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
