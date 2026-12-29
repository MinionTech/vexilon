"""TEMPORARY (#1070, never merged): follow-up questions and grievance drafts, with selected articles."""
import asyncio
import json
import re
import time

import main as app  # noqa: F401
from services import llm

LIMIT_USD, READ_USD = 0.22, 0.0150
spent = 0.0
CHATS = [
    ["How long do I have to file a grievance after something happens?", "And how long does the employer have to reply at Step 2?"],
    ["My mom died. How much paid leave do I get?", "What if I need to travel for the funeral?"],
    ["What notice do I get before a layoff?", "Does that also apply to auxiliary employees?"],
    ["Can they make me move to another city for work?", "Who pays for the move?"],
]
DRAFTS = [
    {"issue_summary": "The member was suspended for three days without a steward present, after asking for one.",
     "incident_date": "2026-12-01", "articles": "Article 10.8"},
    {"issue_summary": "The supervisor refused to pay overtime for two hours worked past the end of a shift.",
     "incident_date": "2026-12-03", "articles": "Article 16"},
]


def log_usage(model, usage):
    global spent
    if usage is not None:
        hit = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None) or 0
        spent += ((usage.prompt_tokens - hit) * 0.113 + hit * 0.056 + usage.completion_tokens * 0.189) / 1e6


async def answer(question, history, facts=None):
    if spent + 2 * READ_USD > LIMIT_USD:
        print(f"CHAT skipped (budget): {question[:60]}", flush=True)
        return ""
    queries, context, _ = await llm.get_rag_context(question, history)
    t0, first, text = time.perf_counter(), None, ""
    async for part in llm.rag_review_stream(question, history, "Grieve" if facts else "Lookup", context=context,
                                            queries=queries, grieve_draft=bool(facts), wizard_facts=facts):
        first = first or round(time.perf_counter() - t0, 2)
        text += part
    articles = re.findall(r"(?m)^# (ARTICLE \d+)|^## ((?:APPENDIX|MEMORANDUM)[^\n]*)", llm.split_full_documents(context)[0])
    if facts:
        text = llm.audit_and_annotate_grieve_draft(text, context, facts)
        flags = text.count(llm.UNGROUNDED_CLAIM_FLAG)
    else:
        flags = await llm.verify_response(text, context)
    print("CHAT " + json.dumps({"q": question, "searched": queries, "first_s": first, "articles": [a or b for a, b in articles],
                                "check": flags, "spent": round(spent, 4), "answer": text}), flush=True)
    return text


async def main():
    llm._log_usage = log_usage
    await llm._ensure_startup()
    for chat in CHATS:
        history = []
        for question in chat:
            text = await answer(question, history)
            history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
    from services.grievance_builder import build_draft_query
    for facts in DRAFTS:
        await answer(build_draft_query(facts), [], facts)


if __name__ == "__main__":
    asyncio.run(main())
