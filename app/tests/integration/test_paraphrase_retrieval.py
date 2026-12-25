"""Integration: provision recall across paraphrased queries over the real FAISS index (#972).

Each suitability prompt with ``retrieval_oracles`` names the provisions its answer
needs. This test runs the original query and every ``paraphrase_variants`` query
through the same split + search + round-robin assembly the live app uses, and
checks whether each provision reaches the model's context. Recall is measured
separately for original and paraphrased wording so wording sensitivity is visible.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import indexing
from retrieval_eval import evaluate_variant_retrieval, expand_retrieval_cases, oracle_matches_chunk
from services import llm

INTEGRATION_DIR = Path(__file__).resolve().parent
SUITE_PATH = INTEGRATION_DIR / "suitability_prompts.json"
BASELINE_PATH = INTEGRATION_DIR / "paraphrase_retrieval_baseline.json"


def _prompts() -> list[dict]:
    return json.loads(SUITE_PATH.read_text(encoding="utf-8"))["prompts"]


def _retrieve(index, chunks):
    def retrieve(query: str) -> list[dict]:
        queries = llm.split_retrieval_queries(query) or [query]
        return llm.assemble_rag_snippets(
            queries, index, chunks, indexing.search_index_batch, llm.PROD_TOP_K
        )

    return retrieve


def test_every_retrieval_oracle_matches_a_corpus_chunk(loaded_corpus):
    """An oracle no chunk can satisfy would count as a permanent miss, so reject it up front."""
    _, chunks = loaded_corpus
    unmatched = sorted(
        {
            f"{case['prompt_id']}::{oracle['label']}"
            for case in expand_retrieval_cases(_prompts())
            for oracle in case["oracles"]
            if not any(oracle_matches_chunk(chunk, oracle) for chunk in chunks)
        }
    )
    assert not unmatched, f"Retrieval oracles with 0 matching chunks in corpus: {unmatched}"


def test_paraphrase_provision_recall_meets_committed_baseline(loaded_corpus, capsys):
    index, chunks = loaded_corpus
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert llm.PROD_TOP_K == baseline["top_k"], (
        f"PROD_TOP_K is {llm.PROD_TOP_K} but the baseline was measured at top_k={baseline['top_k']}: "
        "re-measure and update paraphrase_retrieval_baseline.json in the same PR"
    )
    report = evaluate_variant_retrieval(_prompts(), _retrieve(index, chunks))

    with capsys.disabled():
        print(
            f"\n[paraphrase-retrieval] cases={report['cases']} checks={report['checks']} "
            f"recall={report['hits']}/{report['checks']} ({report['recall']:.1%}) "
            f"[baseline={baseline['recall']:.1%}] | "
            f"original={report['original_recall']:.1%} [baseline={baseline['original_recall']:.1%}] | "
            f"paraphrase={report['variant_recall']:.1%} [baseline={baseline['variant_recall']:.1%}]"
        )
        for key, stats in sorted(report["by_provision"].items()):
            print(f"  - {key}: {stats['hits']}/{stats['total']}")
        for miss in report["misses"]:
            print(
                f"    * MISS {miss['prompt_id']} v{miss['variant']} {miss['missing']}: {miss['query']}"
            )

    assert report["checks"] == baseline["checks"], (
        f"Variant set changed ({report['checks']} checks vs baseline {baseline['checks']}): "
        "re-measure and update paraphrase_retrieval_baseline.json in the same PR"
    )
    # A floor, like the golden-question test: unrelated changes (knowledge-base
    # updates, embedding bumps from Renovate) may raise recall without editing
    # this file. A PR that improves retrieval should raise the baseline itself.
    for metric in ("recall", "original_recall", "variant_recall"):
        assert report[metric] >= baseline[metric] - 1e-9, (
            f"{metric} regressed: {report[metric]:.4f} < baseline {baseline[metric]:.4f}"
        )


def test_s52_original_wording_brings_the_named_article_29_into_context(loaded_corpus):
    """#986 regression: s52 names Article 29, whose defining chunk ranked 29th and never
    reached the context, while Clause 12.1(e), which answers it, must stay."""
    index, chunks = loaded_corpus
    case = next(
        c
        for c in expand_retrieval_cases(_prompts())
        if c["prompt_id"] == "s52_relocation_remote_location_article_29" and c["variant"] == 0
    )
    context = _retrieve(index, chunks)(case["query"])
    for label in ("Article 29", "Clause 12.1(e)"):
        oracle = next(o for o in case["oracles"] if o["label"] == label)
        assert any(oracle_matches_chunk(c, oracle) for c in context), f"{label} missing from the s52 context"


def _main_agreement_provision(chunk: dict, key: str) -> bool:
    """A Main Agreement chunk that defines the provision, by heading or heading line."""
    return indexing.chunk_defines_provision(chunk, key)


def test_a_bare_article_number_means_the_main_agreement_article(loaded_corpus):
    """#986 review: the component agreement's Article 9 (safety and health) took the named
    slot, and the Main Agreement's Article 9 (arbitration) never reached the context."""
    index, chunks = loaded_corpus
    context = _retrieve(index, chunks)("Under Article 9, what are my rights?")
    assert any(_main_agreement_provision(c, "article:9") for c in context)
    assert all(
        "BCGEU_20th_Main_Agreement.md" in (c.get("path") or "")
        for c in context
        if c.get(indexing.NAMED_PROVISION_KEY)
    )


def test_compound_question_keeps_every_named_provision(loaded_corpus):
    """#986 review: at PROD_TOP_K, Article 13 and MOU 43 ranked in their sub-queries but the
    compound cut dropped both, so the context lacked two provisions the member named."""
    index, chunks = loaded_corpus
    context = _retrieve(index, chunks)(
        "Does Article 12 or Article 13 apply when my position is relocated, and what does MOU 43 say?"
    )
    for key in ("article:13", "mou:43"):
        assert any(_main_agreement_provision(c, key) for c in context), f"{key} missing"


def test_a_provision_already_in_the_context_gets_no_second_named_chunk(loaded_corpus):
    """#986 review: Article 12 was already in the context through 12.7, and a second
    sub-query still added 12.1 as the named Article 12."""
    index, chunks = loaded_corpus
    context = _retrieve(index, chunks)("What does Article 12 say about relocation and what does Article 29 say?")
    for named in (c for c in context if c.get(indexing.NAMED_PROVISION_KEY)):
        key = named[indexing.NAMED_PROVISION_KEY]
        others = [c for c in context if c is not named and _main_agreement_provision(c, key)]
        assert not others, f"{key} named although already in context"


def test_a_question_naming_the_component_agreement_gets_no_main_agreement_article(loaded_corpus):
    """#986 review: the Main Agreement's Article 9 (arbitration) led the context of a
    question about the component agreement's Article 9 (safety and health)."""
    index, chunks = loaded_corpus
    for question in (
        "Under Article 9 of the component agreement, what safety and health rights do I have?",
        "Under Article 9 of the Component 12 agreement what are the safety rules?",
        "In my component's collective agreement, what does Article 9 say about safety?",
    ):
        context = _retrieve(index, chunks)(question)
        assert not any(c.get(indexing.NAMED_PROVISION_KEY) for c in context), question


def test_a_component_agreement_question_keeps_main_only_provisions(loaded_corpus):
    """#986 review: mentioning the component agreement dropped Article 29 from s52 again,
    though the component agreement has no Article 29."""
    index, chunks = loaded_corpus
    case = next(
        c
        for c in expand_retrieval_cases(_prompts())
        if c["prompt_id"] == "s52_relocation_remote_location_article_29" and c["variant"] == 0
    )
    context = _retrieve(index, chunks)(case["query"] + " Does the component agreement change that route?")
    oracle = next(o for o in case["oracles"] if o["label"] == "Article 29")
    assert any(oracle_matches_chunk(c, oracle) for c in context)


def test_a_named_clause_comes_from_its_own_article(loaded_corpus):
    """#986 review: "clause 1.4" added DEFINITIONS > 1.4 PERMANENT CAMP, a reused number.
    Article 1's own 1.4 (Notice of Legislative Change) has no chunk heading, only its
    heading line inside the chunk headed 1.3, and that is the one to name."""
    index, chunks = loaded_corpus
    for question in ("What does clause 1.4 say?", "What does Article 1.4 say?"):
        results = indexing.search_index_batch(index, chunks, [question], [llm.PROD_TOP_K])[0]
        named = _named(results)
        assert named, question
        assert "## 1.4 Notice of Legislative Change" in named[0]["text"], named[0]["header"]
        assert "Permanent Camp" not in named[0]["text"] and "Doctor's Certificate" not in named[0]["text"]
    # A clause that exists under its own Article is still picked by search.
    results = indexing.search_index_batch(index, chunks, ["What does clause 12.1 say?"], [llm.PROD_TOP_K])[0]
    assert results[0].get(indexing.NAMED_PROVISION_KEY) == "section:12.1"
    assert _main_agreement_provision(results[0], "section:12.1")


def _named(context: list[dict]) -> list[dict]:
    return [c for c in context if c.get(indexing.NAMED_PROVISION_KEY)]


def test_article_x_y_names_only_article_x_clauses(loaded_corpus):
    """#986 review: "Article 1.4" named ARTICLE 37 > 1.4 and "Article 9.9" DEFINITIONS > 9.9."""
    index, chunks = loaded_corpus
    for k in (llm.PROD_TOP_K, 3):
        results = indexing.search_index_batch(index, chunks, ["What does Article 9.9 say?"], [k])[0]
        assert results[0].get(indexing.NAMED_PROVISION_KEY) == "article:9.9"
        assert _main_agreement_provision(results[0], "article:9.9")
        assert not results[0]["header"].upper().startswith("DEFINITIONS")


def test_union_component_membership_keeps_the_s52_fix(loaded_corpus):
    """#986 review: "I am in Component 12." dropped Article 29 from the s52 context."""
    index, chunks = loaded_corpus
    case = next(
        c
        for c in expand_retrieval_cases(_prompts())
        if c["prompt_id"] == "s52_relocation_remote_location_article_29" and c["variant"] == 0
    )
    context = _retrieve(index, chunks)("I am in Component 12. " + case["query"])
    oracle = next(o for o in case["oracles"] if o["label"] == "Article 29")
    assert any(oracle_matches_chunk(c, oracle) for c in context)


def test_a_policy_section_does_not_name_an_agreement_clause(loaded_corpus):
    """#986 review: "section 2.3 of the Standards of Conduct" put the Main Agreement's 2.3 first."""
    index, chunks = loaded_corpus
    context = _retrieve(index, chunks)("Under section 2.3 of the Standards of Conduct, can I post on social media?")
    assert not _named(context)


def test_a_provision_already_present_by_heading_gets_no_named_chunk(loaded_corpus):
    """#986 review: a ranked DEFINITIONS > MOU 43 chunk sat beside a named MOU 43 chunk."""
    index, chunks = loaded_corpus
    context = _retrieve(index, chunks)("What are the money and dates for the retention allowance in MOU 43 and Article 27?")
    for named in _named(context):
        key = named[indexing.NAMED_PROVISION_KEY]
        others = [c for c in context if c is not named and indexing.chunk_defines_provision(c, key)]
        assert not others, f"{key} named although already in context"


def test_a_clause_with_no_chunk_heading_is_named_by_its_heading_line(loaded_corpus):
    """#986 review: 27.16, one of s52's oracles, sits in a chunk headed 27.10, so heading
    matching could never name it; its heading line is in that chunk's text."""
    index, chunks = loaded_corpus
    results = indexing.search_index_batch(index, chunks, ["What does clause 27.16 say about relocation expenses?"], [llm.PROD_TOP_K])[0]
    named = _named(results)
    assert named and named[0][indexing.NAMED_PROVISION_KEY] == "section:27.16"
    assert re.search(r"^#{1,6}\s*27\.16\b", named[0]["text"], re.M)


def test_a_component_clause_without_its_own_chunk_heading_is_still_the_components(loaded_corpus):
    """#986 review: the component agreement's 12.8 (oaths and medical examinations) has no
    chunk heading, so the component check missed it and the Main Agreement's 12.8
    (relocations) was put first."""
    index, chunks = loaded_corpus
    for question in (
        "Under the component agreement, what does clause 12.8 say about oaths and medical examinations?",
        "What does clause 12.1 of the component agreement say about supply and maintenance of equipment?",
    ):
        context = _retrieve(index, chunks)(question)
        assert not _named(context), question


def test_a_wrapped_body_line_does_not_name_mou_6(loaded_corpus):
    """#986 review: MOU 4's text wraps into "## Memorandum of Understanding 6 and
    Privatization ...", which put MOU 4's chunk first as MOU 6."""
    index, chunks = loaded_corpus
    for question in (
        "Does Article 36 apply to privatization and what does MOU 6 say?",
        "What does MOU 6 say, and what does Article 29 say?",
    ):
        for k in (llm.PROD_TOP_K, 3):
            results = indexing.search_index_batch(index, chunks, [question], [k])[0]
            for c in _named(results):
                if c[indexing.NAMED_PROVISION_KEY] == "mou:6":
                    assert re.search(r"^#{1,6}\s*MEMORANDUM OF UNDERSTANDING 6\s*$", c["text"], re.M | re.I) or any(
                        part.strip().upper() == "MEMORANDUM OF UNDERSTANDING 6" for part in c["header"].split(">")
                    ), (question, c["header"])


def test_a_plan_clause_names_no_agreement_clause(loaded_corpus):
    """#986 review: Appendix 4's plans reuse clause numbers; naming the plan must not put
    Article 1's or Article 2's clause first."""
    index, chunks = loaded_corpus
    for question in (
        "Under Appendix 4 clause 1.4, when do I need a doctor's certificate?",
        "What does clause 1.4 of the short-term illness plan say?",
        "What does clause 1.1 of the STIIP plan say about eligibility?",
        "What does clause 2.2 of the long-term disability plan say about the benefit amount?",
    ):
        assert not _named(_retrieve(index, chunks)(question)), question
