"""TRIAL (#994), to be removed: time whole-agreement prompts on each provider.

Runs inside the app image and uses the app's own prompts and model calls.
Usage: python probe_full_agreement.py OUT.json PROVIDER...
"""

import asyncio
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.environ.get("APP_DIR", "/app"))

import main as app  # noqa: E402
from services import llm  # noqa: E402

QUESTIONS = [
    "My boss says I have to stay in the town where I was hired for two years and can't move to Victoria. Is that actually in the agreement?",
    "How long does the employer have to reply at Step 2 of a grievance?",
    "How much bereavement leave do I get?",
    "Does Article 55 give employees stock options?",
]
USAGE = defaultdict(list)


class Usage(logging.Handler):
    def emit(self, record):
        m = re.search(r"\[llm-usage\] model=\S+:(\S+) prompt=(\S+) cached=(\S+) completion=(\S+)", record.getMessage())
        if m:
            USAGE[m[1]].append(m.groups()[1:])


async def probe(provider, prepared):
    model = f"huggingface:google/gemma-4-31B-it:{provider}"
    rows = []
    for question, queries, context in prepared:
        row = {"provider": provider, "question": question}
        try:
            system, messages = llm._build_rag_prompt_and_messages(
                question, [], persona_mode="Lookup", context=context, queries=queries
            )
            start, first, text = time.perf_counter(), None, ""
            async with asyncio.timeout(90):
                async for part in llm.unified_chat_stream(model=model, messages=messages, system=system, max_tokens=1200):
                    first = first or time.perf_counter() - start
                    text += part
            row |= {"first": first, "total": time.perf_counter() - start, "answer": text, "usage": USAGE[provider][-1:]}
            agreement, rest = llm.split_full_agreement(context)
            start = time.perf_counter()
            async with asyncio.timeout(90):
                await llm.unified_chat_create(
                    model=model, max_tokens=512, system=f"{agreement}{llm.VERIFY_SYSTEM_PROMPT}",
                    messages=[{"role": "user", "content": f"RESPONSE:\n{text}\n\nCONTEXT:\n{rest}"}],
                )
            row |= {"check": time.perf_counter() - start, "check_usage": USAGE[provider][-1:]}
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        rows.append(row)
        if "error" in row and "first" not in row:
            break  # do not pay for more failures
    return rows


async def main():
    out, *providers = sys.argv[1:]
    assert llm.FULL_AGREEMENT_ENABLED, "set AGNAV_FULL_AGREEMENT=true"
    logging.getLogger().addHandler(Usage())
    llm.logger.addHandler(Usage()) if not llm.logger.propagate else None
    llm.startup()
    prepared = []
    for q in QUESTIONS:
        queries, context, _ = await app.get_rag_context(q, [])
        prepared.append((q, queries, context))
    rows = [r for rs in await asyncio.gather(*(probe(p, prepared) for p in providers)) for r in rs]
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print("| Provider | First words (s), each question | Fact-check (s) | Cached tokens, answers | Error |\n|---|---|---|---|---|")
    for p in providers:
        mine = [r for r in rows if r["provider"] == p]
        cell = lambda k: ", ".join(f"{r[k]:.1f}" for r in mine if r.get(k) is not None)  # noqa: E731
        cached = ", ".join(str(r["usage"][0][1]) for r in mine if r.get("usage"))
        print(f"| {p} | {cell('first')} | {cell('check')} | {cached} | {next((r['error'] for r in mine if 'error' in r), '')} |")
    if not any("first" in r for r in rows):
        sys.exit("no provider answered")


asyncio.run(main())
