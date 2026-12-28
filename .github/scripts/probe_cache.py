"""TEMPORARY timing probe (removed before review ends): at most 16 model calls."""
import asyncio, os, time, uuid
import main as app
from services import llm

t00 = time.perf_counter()


async def ask(label, system, question, max_tokens):
    client = llm.get_llm_client()
    model = f"{llm.DEFAULT_HF_MODEL_ID}:{os.environ['AGNAV_HF_PROVIDER']}"
    t0 = time.perf_counter(); first = usage = None
    try:
        stream = await client.chat.completions.create(
            model=model, max_tokens=max_tokens, stream=True, stream_options={"include_usage": True}, timeout=120,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": question}])
        async for chunk in stream:
            if chunk.choices and first is None:
                first = time.perf_counter() - t0
            usage = chunk.usage or usage
    except Exception as exc:
        print(f"PROBE {label} ERROR {type(exc).__name__}: {str(exc)[:200]}", flush=True); return
    d = getattr(usage, "prompt_tokens_details", None)
    print(f"PROBE {label} at={t0 - t00:.0f}s first={first or -1:.2f}s prompt={getattr(usage, 'prompt_tokens', None)} "
          f"cached={getattr(d, 'cached_tokens', None)}", flush=True)


def system_for(question, nonce):
    snippets = [{"source": "Employment Standards Act", "text": f"Excerpt for: {question}"}] if question != "Hello" else []
    system, _ = llm._build_rag_prompt_and_messages(
        question, [], persona_mode="Lookup", context=llm.build_answer_context(snippets), queries=[question])
    return f"{nonce}\n{system}" if nonce else system


async def arm(idle, delay):
    await asyncio.sleep(delay)
    nonce, q = uuid.uuid4().hex, "How much notice is needed for a layoff?"
    if idle == "during":
        load = asyncio.create_task(ask("load/during", system_for("Hello", nonce), "Hello", 1))
        await asyncio.sleep(3)
        await ask("question 3s after load began", system_for(q, nonce), q, 8)
        await load
        return
    await ask(f"load(cold)/{idle}", system_for("Hello", nonce), "Hello", 1)
    await asyncio.sleep(idle)
    await ask(f"question after {idle}s", system_for(q, nonce), q, 8)


async def main():
    await llm._ensure_startup()
    # The real function, then a real question's prompt, one after the other.
    t = time.perf_counter(); await llm.load_document_cache(); print(f"PROBE load_document_cache took {time.perf_counter() - t:.2f}s", flush=True)
    q = "Can my shift be changed without notice?"
    await ask("question after load_document_cache", system_for(q, ""), q, 8)
    arms = [0, 0, "during", 120, 300, 600, 900]
    await asyncio.gather(*(arm(a, i * 15) for i, a in enumerate(arms)))

asyncio.run(main())
