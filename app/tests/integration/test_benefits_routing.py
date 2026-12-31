"""Integration: which questions count as benefits questions, over the real FAISS index.

A benefits question gets a lighter prompt, so a wrong "yes" can hide the clause that answers it.
A wrong "no" only costs time.
"""

import json
from pathlib import Path

import indexing
from services import llm

SUITE = json.loads((Path(__file__).parent / "suitability_prompts.json").read_text(encoding="utf-8"))["prompts"]
SUITE_BENEFITS = {
    "s06_neg_critical_illness_benefits",
    "s08_dental_benefits_coverage",
    "s09_chiropractic_benefits_limit",
    "s38_physiotherapy_benefits_limit",
    "s39_massage_benefits_limit",
    "s42_neg_tuition_mba_benefit",
}
BENEFITS = [
    "What extended health and dental benefits are covered under my plan?",
    "How much of a crown does my dental plan pay for?",
    "Are orthodontics covered for my kids?",
    "How much life insurance do I have?",
]
# Either prompt is fine: benefits questions with mixed search results, or that could go either way.
UNCLEAR = [
    "How often can I get new glasses?",
    "Is a hearing aid covered?",
    "Will I have dental coverage after I turn 65?",
    "Does my dental plan cover me while I work in another province?",
]
NOT_BENEFITS = [
    "Do I keep my dental coverage while I am on maternity leave?",
    "Do auxiliary employees get dental benefits?",
    "When does an auxiliary employee become eligible for health and dental benefits?",
    "What happens to my benefits if I am laid off?",
    "How do I grieve a denied dental claim?",
    "How can I challenge my employer's denial of dental coverage?",
    "Can I take time off work for a dentist appointment?",
    "How much sick pay do I get under STIIP?",
    "How does long term disability work?",
    "Someone stole my sandwich from the staff fridge and I was disciplined for complaining. Can I grieve it?",
    "What premiums does the employer pay for extended health under Article 25?",
    "Do I lose my dental plan if I quit?",
    "Do I still get dental benefits while we are on strike?",
    "Can my employer cut my dental benefits as discipline?",
    "Can my manager ask to see my dental records?",
    "Is my dental coverage affected if I move to a part-time position?",
    # Written after the rule, not to fit it.
    "I just started. When does my dental coverage begin?",
    "Who pays for my dental plan while I am on WorkSafeBC?",
    "Is dental coverage the same for people who work three days a week?",
]


def _best_results(corpus, question: str) -> tuple[list[str], list[dict]]:
    queries = llm.split_retrieval_queries(question) or [question]
    index, chunks = corpus
    found = llm.assemble_rag_snippets(
        queries, index, chunks, indexing.search_index_batch, llm.SELECTED_ARTICLES_TOP_K
    )
    return queries, found


def test_only_benefits_questions_get_the_lighter_prompt(loaded_corpus):
    expected = {q: True for q in BENEFITS} | {q: False for q in NOT_BENEFITS}
    for prompt in SUITE:
        expected[prompt["query"]] = prompt["id"] in SUITE_BENEFITS
    expected |= {q: None for q in UNCLEAR}
    wrong, table = [], []
    for question, want in expected.items():
        queries, found = _best_results(loaded_corpus, question)
        marks = "".join("B" if c.get("source") in llm.BENEFITS_SOURCES else "." for c in found[:20])
        table.append(f"{marks} want={want} {question[:90]}")
        if want is not None and llm.is_benefits_question(question, queries, found) != want:
            wrong.append(question)
    assert not wrong, "\n".join(["wrong:", *wrong, "", *table])
