"""A named provision's defining chunk joins the results even when ranking misses it (#986)."""

from pathlib import Path

import numpy as np
import pytest

import indexing
from services import llm as llm_service

MAIN = "BCGEU 20th Main Agreement"
MAIN_PATH = "01_primary/BCGEU_20th_Main_Agreement.md"
KEY = indexing.NAMED_PROVISION_KEY


def _chunk(header: str, text: str, i: int, source: str = MAIN, path: str = MAIN_PATH) -> dict:
    return {"text": text, "source": source, "header": header, "path": path, "chunk_index": i}


def _distractors(n: int, start: int = 0) -> list[dict]:
    # Body text that names the articles outright, so BM25 and dense ranking both prefer
    # these over the chunks that define them.
    return [
        _chunk(
            f"ARTICLE 40 - MISCELLANEOUS > 40.{i}",
            f"Article 29 Article 1 Article 2 Article 3 route route relocation remote location {i}",
            start + i,
        )
        for i in range(n)
    ]


def _index(monkeypatch, chunks: list[dict], defining: set[int]):
    """Index chunks so every index in ``defining`` sits at the bottom of dense ranking."""
    vecs = np.zeros((len(chunks), indexing.EMBED_DIM), dtype=np.float32)
    for i in range(len(chunks)):
        sim = 0.10 if i in defining else 0.95 - 0.001 * i
        vecs[i, 0] = sim
        vecs[i, 1] = np.sqrt(1.0 - sim**2)
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: vecs[: len(texts)].copy())
    index = indexing.build_index(chunks)
    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: np.repeat(q, len(texts), axis=0))
    return index


def _search(monkeypatch, chunks: list[dict], query: str, k: int, defining: set[int]) -> list[dict]:
    return indexing.search_index_batch(_index(monkeypatch, chunks, defining), chunks, [query], [k])[0]


def _context(monkeypatch, chunks: list[dict], query: str, k: int, defining: set[int]) -> list[dict]:
    """The assembled context for one query, as the model receives it."""
    index = _index(monkeypatch, chunks, defining)
    return llm_service.assemble_rag_snippets([query], index, chunks, indexing.search_index_batch, top_k_count=k)


def _texts(results: list[dict]) -> list[str]:
    return [c["text"] for c in results]


def _plain(results: list[dict]) -> list[dict]:
    return [{key: v for key, v in c.items() if key != KEY} for c in results]


def test_named_article_outside_the_fused_pool_is_added_ahead_of_the_ranked_top_k(monkeypatch):
    chunks = _distractors(120)
    defining = _chunk(
        "ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment of Joint Committee",
        "Consultative body with no power to bind the parties.",
        120,
    )
    query = "Does Article 29 cover relocation to a remote location?"
    ranked_only = _search(monkeypatch, chunks, query, 5, set())
    chunks.append(defining)
    results = _search(monkeypatch, chunks, query, 5, {120})
    assert len(results) == 6
    assert results[0][KEY] == "article:29"
    assert _plain(results[:1]) == [defining]
    # The ranked top-k is kept whole: the named chunk is added, not swapped in.
    assert results[1:] == ranked_only
    assert all(KEY not in c for c in results[1:])
    assert KEY not in defining  # the shared chunk list is not modified


def test_provision_absent_from_corpus_adds_nothing(monkeypatch):
    chunks = _distractors(60)
    baseline = _search(monkeypatch, chunks, "What does the relocation route say?", 5, set())
    named = _search(monkeypatch, chunks, "What does Article 99 say about the relocation route?", 5, set())
    assert len(named) == 5
    assert all(KEY not in c for c in named)
    assert [c["header"] for c in named] == [c["header"] for c in baseline]


def test_defining_chunk_already_ranked_is_not_duplicated(monkeypatch):
    chunks = [
        _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1", "Article 29 route relocation", 0),
        *_distractors(10, start=1),
    ]
    # Search names the ranked chunk; assembly keeps the one ranked copy.
    results = _search(monkeypatch, chunks, "Article 29 route", 5, set())
    assert results[0][KEY] == "article:29" and results[0]["text"] == chunks[0]["text"]
    assert results[1] is chunks[0]
    context = _context(monkeypatch, chunks, "Article 29 route", 5, set())
    assert len(context) == 5
    assert _texts(context).count(chunks[0]["text"]) == 1
    assert all(KEY not in c for c in context)


def test_at_most_two_named_provisions_are_added(monkeypatch):
    chunks = _distractors(120)
    art1 = _chunk("ARTICLE 1 - PREAMBLE > 1.1", "Purpose of agreement.", 120)
    art2 = _chunk("ARTICLE 2 - UNION RECOGNITION > 2.1", "Bargaining agent.", 121)
    art3 = _chunk("ARTICLE 3 - UNION SECURITY > 3.1", "Union membership.", 122)
    chunks += [art1, art2, art3]
    results = _search(monkeypatch, chunks, "Compare Article 1, Article 2 and Article 3.", 5, {120, 121, 122})
    assert _plain(results[:2]) == [art1, art2]
    assert len(results) == 7
    assert art3["text"] not in {c["text"] for c in results}


def test_named_provision_outside_the_pool_comes_from_the_main_agreement(monkeypatch):
    chunks = _distractors(120)
    resource = _chunk(
        "ARTICLE 29 - STEWARD NOTES",
        "Notes.",
        120,
        source="Steward Handbook",
        path="03_resources/Steward_Handbook.md",
    )
    agreement = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1", "Consultative body.", 121)
    later = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.6", "Later clause.", 122)
    chunks += [resource, agreement, later]
    results = _search(monkeypatch, chunks, "What does Article 29 say?", 5, {120, 121, 122})
    # The earliest Main Agreement chunk, where the provision begins.
    assert _plain(results[:1]) == [agreement]
    assert resource["text"] not in _texts(results)
    assert later["text"] not in _texts(results)


def test_assembly_makes_room_for_named_chunks_without_dropping_ranked_ones():
    ranked = [{"text": f"r{i}"} for i in range(5)]
    named = [{"text": "art29", KEY: "article:29"}, {"text": "art12", KEY: "article:12"}]

    def search_fn(index, chunks, queries, top_ks):
        return [named + ranked]

    snippets = llm_service.assemble_rag_snippets(["q"], None, [], search_fn, top_k_count=5)
    assert [c["text"] for c in snippets] == ["art29", "art12", "r0", "r1", "r2", "r3", "r4"]


def test_assembly_room_for_named_chunks_is_capped_and_deduplicated():
    ranked = [{"text": f"r{i}"} for i in range(6)]
    named = [{"text": f"n{i}", KEY: f"article:{i}"} for i in range(3)]

    def search_fn(index, chunks, queries, top_ks):
        # The same named chunk from two sub-queries counts once.
        return [named[:1] + ranked, named + ranked]

    snippets = llm_service.assemble_rag_snippets(["q1", "q2"], None, [], search_fn, top_k_count=5)
    # The first two distinct named chunks, then 5 + 1 compound extra ranked ones.
    assert [c["text"] for c in snippets] == ["n0", "n1", "r0", "r1", "r2", "r3", "r4", "r5"]


def test_named_chunks_do_not_shift_which_ranked_chunks_make_the_context():
    # The s52 failure: a named chunk at the head of two sub-queries shifted the
    # round-robin, and a ranked chunk that answers the question fell out.
    sub1 = [{"text": f"x{i}"} for i in range(5)]
    sub2 = [{"text": f"y{i}"} for i in range(5)]
    sub3 = [{"text": f"z{i}"} for i in range(5)]
    art29 = {"text": "art29", KEY: "article:29"}

    def plain(index, chunks, queries, top_ks):
        return [sub1, sub2, sub3]

    def with_named(index, chunks, queries, top_ks):
        return [[art29, *sub1], sub2, [art29, *sub3]]

    queries = ["q1", "q2", "q3"]
    base = llm_service.assemble_rag_snippets(queries, None, [], plain, top_k_count=5)
    named = llm_service.assemble_rag_snippets(queries, None, [], with_named, top_k_count=5)
    assert [c["text"] for c in named] == ["art29", *[c["text"] for c in base]]


def test_assembly_without_named_chunks_is_unchanged():
    ranked = [{"text": f"r{i}"} for i in range(8)]

    def search_fn(index, chunks, queries, top_ks):
        return [ranked]

    snippets = llm_service.assemble_rag_snippets(["q"], None, [], search_fn, top_k_count=5)
    assert [c["text"] for c in snippets] == ["r0", "r1", "r2", "r3", "r4"]


def test_bare_decimals_are_not_named_provisions(monkeypatch):
    # "1.5 times" is a rate, not clause 1.5: it keeps the heading boost but adds no chunk.
    chunks = _distractors(120)
    clause = _chunk("ARTICLE 37 - TERM OF AGREEMENT > 1.5 INTEGRATION WITH OTHER DISABILITY INCOME", "Integration.", 120)
    chunks.append(clause)
    results = _search(monkeypatch, chunks, "Is overtime paid at 1.5 times my regular rate?", 5, {120})
    assert len(results) == 5
    assert all(KEY not in c for c in results)
    assert clause["text"] not in {c["text"] for c in results}


def test_a_provision_the_ranking_already_found_adds_nothing(monkeypatch):
    # 29.4 ranks; 29.1 opens the Article but sits outside the pool. The provision is
    # already in the context, so no second chunk of it is added.
    # The opening chunk comes first in the corpus, so only the score preference (not the
    # earliest-chunk tiebreak) keeps it from being added.
    opening = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment", "Consultative body.", 0)
    ranked_29 = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.4 Duties", "Article 29 route relocation duties", 1)
    chunks = [opening, ranked_29, *_distractors(120, start=2)]
    results = _search(monkeypatch, chunks, "What is the Article 29 route?", 5, {0})
    assert results[0][KEY] == "article:29" and results[0]["text"] == ranked_29["text"]
    context = _context(monkeypatch, chunks, "What is the Article 29 route?", 5, {0})
    assert len(context) == 5
    assert ranked_29 in context
    assert opening["text"] not in _texts(context)


def test_one_chunk_matching_two_named_references_is_added_once(monkeypatch):
    chunks = _distractors(120)
    defining = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment", "Consultative body.", 120)
    chunks.append(defining)
    results = _search(monkeypatch, chunks, "Does Article 29, clause 29.1, cover relocation?", 5, {120})
    assert [c["text"] for c in results].count(defining["text"]) == 1
    assert len(results) == 6


def test_search_index_returns_only_the_ranked_top_k(monkeypatch):
    chunks = _distractors(120)
    chunks.append(_chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1", "Consultative body.", 120))
    index = _index(monkeypatch, chunks, {120})
    results = indexing.search_index(index, chunks, "Does Article 29 cover relocation to a remote location?", top_k=5)
    assert len(results) == 5
    assert all(KEY not in c for c in results)


def test_assembly_gives_one_slot_per_provision_across_sub_queries():
    ranked = [{"text": f"r{i}"} for i in range(6)]
    first = {"text": "29.1 text", KEY: "article:29"}
    other = {"text": "29.3 text", KEY: "article:29"}
    art12 = {"text": "12.1 text", KEY: "article:12"}

    def search_fn(index, chunks, queries, top_ks):
        return [[first, *ranked], [other, art12, *ranked]]

    snippets = llm_service.assemble_rag_snippets(["q1", "q2"], None, [], search_fn, top_k_count=5)
    assert [c["text"] for c in snippets[:2]] == ["29.1 text", "12.1 text"]
    assert "29.3 text" not in {c["text"] for c in snippets}


def test_restated_results_never_spend_slots_on_named_chunks():
    restated = [
        [{"text": "n0", KEY: "article:1"}, {"text": "a0"}],
        [{"text": "n1", KEY: "article:2"}, {"text": "b0"}],
        [{"text": "n2", KEY: "article:3"}, {"text": "c0"}],
    ]
    picked = llm_service.select_restated_snippets(restated, set())
    assert [c["text"] for c in picked] == ["a0", "b0", "c0"]


def test_mention_order_does_not_matter(monkeypatch):
    # 29.4 ranks and covers both "clause 29.4" and "Article 29", in either order.
    opening = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment", "Consultative body.", 0)
    ranked_29 = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.4 Duties", "Article 29 route relocation duties", 1)
    chunks = [opening, ranked_29, *_distractors(120, start=2)]
    for query in ("What is the Article 29, clause 29.4 route?", "What is the clause 29.4 route of Article 29?"):
        # Search names 29.4 once, for whichever reference comes first.
        named = [c for c in _search(monkeypatch, chunks, query, 5, {0}) if KEY in c]
        assert _texts(named) == [ranked_29["text"]], query
        context = _context(monkeypatch, chunks, query, 5, {0})
        assert len(context) == 5, query
        assert opening["text"] not in _texts(context), query


def test_a_component_agreement_article_is_not_added_outside_the_pool(monkeypatch):
    # Component agreements reuse Article numbers for other subjects; only the Main
    # Agreement supplies a named provision.
    chunks = _distractors(120)
    component = _chunk(
        "ARTICLE 3 - HOURS OF WORK > 3.2 WORK SCHEDULES",
        "Work schedules.",
        120,
        source="BCGEU 20th Social Information Health Component Agreement",
        path="01_primary/BCGEU_20th_Social_Information_Health_Component_Agreement.md",
    )
    chunks.append(component)
    results = _search(monkeypatch, chunks, "What does Article 3 say about union security?", 5, {120})
    assert len(results) == 5
    assert component["text"] not in _texts(results)


def test_a_ranked_component_article_neither_takes_the_slot_nor_covers_the_main_one(monkeypatch):
    # The component agreement's Article 9 (safety and health) ranks; the Main Agreement's
    # Article 9 (arbitration) does not. The question means the Main Agreement's.
    component = _chunk(
        "ARTICLE 9 - SAFETY AND HEALTH > 9.4 HYGIENE FACILITIES",
        "Article 9 rights route relocation",
        0,
        source="BCGEU 20th Social Information Health Component Agreement",
        path="01_primary/BCGEU_20th_Social_Information_Health_Component_Agreement.md",
    )
    main9 = _chunk("ARTICLE 9 - ARBITRATION > 9.1 Notification", "Notice of arbitration.", 1)
    chunks = [component, main9, *_distractors(120, start=2)]
    results = _search(monkeypatch, chunks, "Under Article 9, what are my rights?", 5, {1})
    assert results[0][KEY] == "article:9" and results[0]["text"] == main9["text"]
    assert all(c.get(KEY) is None for c in results if c["text"] == component["text"])
    context = _context(monkeypatch, chunks, "Under Article 9, what are my rights?", 5, {1})
    assert _texts(context)[0] == main9["text"]
    assert len(context) == 6


def test_a_provision_only_component_agreements_have_adds_nothing(monkeypatch):
    component = _chunk(
        "ARTICLE 41 - COMPONENT ONLY > 41.1",
        "Component text.",
        120,
        source="BCGEU 20th Social Information Health Component Agreement",
        path="01_primary/BCGEU_20th_Social_Information_Health_Component_Agreement.md",
    )
    chunks = [*_distractors(120), component]
    results = _search(monkeypatch, chunks, "What does Article 41 say?", 5, set())
    assert all(KEY not in c for c in results)


def test_the_named_provision_document_is_in_the_corpus():
    data = Path(indexing.__file__).resolve().parent / "data"
    assert list(data.rglob(indexing._NAMED_PROVISION_FILE))


def test_a_bare_number_before_a_keyword_reference_keeps_its_slot(monkeypatch):
    chunks = _distractors(120)
    art27 = _chunk("ARTICLE 27 - PAYMENT OF WAGES AND ALLOWANCES > 27.1 Paydays", "Paydays.", 120)
    chunks.append(art27)
    results = _search(monkeypatch, chunks, "Is overtime 1.5 times under Article 27?", 5, {120})
    assert results[0][KEY] == "article:27"
    assert len(results) == 6


def test_one_chunk_named_under_two_keys_in_two_sub_queries_is_added_once():
    ranked = [{"text": f"r{i}"} for i in range(6)]
    as_article = {"text": "29.1 text", KEY: "article:29"}
    as_clause = {"text": "29.1 text", KEY: "section:29.1"}

    def search_fn(index, chunks, queries, top_ks):
        return [[as_article, *ranked], [as_clause, *ranked]]

    snippets = llm_service.assemble_rag_snippets(["q1", "q2"], None, [], search_fn, top_k_count=5)
    texts = [c["text"] for c in snippets]
    assert texts.count("29.1 text") == 1
    assert texts[0] == "29.1 text"


def test_a_named_chunk_ranked_by_another_sub_query_is_left_to_that_ranking():
    sub1 = [{"text": f"a{i}"} for i in range(5)]
    sub2 = [{"text": "b0"}, {"text": "12.8 text"}, *[{"text": f"b{i}"} for i in range(1, 4)]]
    named = {"text": "12.8 text", KEY: "article:12"}

    def plain(index, chunks, queries, top_ks):
        return [sub1, sub2]

    def with_named(index, chunks, queries, top_ks):
        return [[named, *sub1], sub2]

    base = llm_service.assemble_rag_snippets(["q1", "q2"], None, [], plain, top_k_count=5)
    out = llm_service.assemble_rag_snippets(["q1", "q2"], None, [], with_named, top_k_count=5)
    assert [c["text"] for c in out] == [c["text"] for c in base]


def test_the_best_scoring_chunk_in_the_pool_wins_over_an_earlier_one(monkeypatch):
    # Both chunks of Article 29 are in the fused pool. The earlier one (29.2) ranks low;
    # the later one (29.4) ranks in the top-k, so the provision is covered and nothing is
    # added. Picking the earliest pooled chunk instead would add 29.2.
    chunks = _distractors(120)
    low = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.2 Meetings", "Meetings are held quarterly.", 10)
    high = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.4 Duties", "Article 29 route route route article 29 route", 40)
    chunks[10] = low
    chunks[40] = high
    results = _search(monkeypatch, chunks, "What is the Article 29 route?", 5, set())
    assert results[0][KEY] == "article:29" and results[0]["text"] == high["text"]
    context = _context(monkeypatch, chunks, "What is the Article 29 route?", 5, set())
    assert high["text"] in _texts(context)
    assert low["text"] not in _texts(context)
    assert len(context) == 5


def test_a_named_chunk_the_compound_cut_drops_is_still_added():
    # Article 13 ranks fifth in one sub-query, but the round-robin over three sub-queries
    # stops at seven excerpts before reaching it. The member named it, so it is added.
    subs = [[{"text": f"{tag}{i}"} for i in range(5)] for tag in "abc"]
    art13 = {"text": "13.1 text"}
    subs[0][4] = art13
    named = {**art13, KEY: "article:13"}

    def plain(index, chunks, queries, top_ks):
        return subs

    def with_named(index, chunks, queries, top_ks):
        return [[named, *subs[0]], subs[1], subs[2]]

    base = llm_service.assemble_rag_snippets(["q1", "q2", "q3"], None, [], plain, top_k_count=5)
    assert art13["text"] not in _texts(base)
    out = llm_service.assemble_rag_snippets(["q1", "q2", "q3"], None, [], with_named, top_k_count=5)
    assert _texts(out) == [art13["text"], *_texts(base)]


def test_a_provision_already_in_the_context_gets_no_second_chunk_across_sub_queries():
    # Sub-query 1 names 12.7, which the round-robin already placed; sub-query 2 names a
    # different chunk of Article 12. The provision is covered, so neither is added.
    sub1 = [{"text": "12.7 text"}, *[{"text": f"a{i}"} for i in range(4)]]
    sub2 = [{"text": f"b{i}"} for i in range(5)]

    def search_fn(index, chunks, queries, top_ks):
        return [[{"text": "12.7 text", KEY: "article:12"}, *sub1], [{"text": "12.1 text", KEY: "article:12"}, *sub2]]

    out = llm_service.assemble_rag_snippets(["q1", "q2"], None, [], search_fn, top_k_count=5)
    assert "12.1 text" not in _texts(out)
    assert len(out) == 6


COMPONENT_PATH = "01_primary/BCGEU_20th_Social_Information_Health_Component_Agreement.md"
COMPONENT_ARTICLE_9 = {"text": "component 9.4", "path": COMPONENT_PATH, "header": "ARTICLE 9 - SAFETY AND HEALTH > 9.4"}


@pytest.mark.parametrize(
    "question",
    [
        "Under Article 9 of the component agreement, what are my rights?",
        "Under Article 9 of the Component 12 agreement what are the safety rules?",
        "In my component's collective agreement, what does Article 9 say about safety?",
        "What does Article 9 of the SIH agreement say?",
    ],
)
def test_a_component_agreement_question_names_no_provision_that_agreement_defines(question):
    ranked = [{"text": f"r{i}"} for i in range(5)]

    def search_fn(index, chunks, queries, top_ks):
        return [[{"text": "main 9.1", KEY: "article:9"}, *ranked]]

    out = llm_service.assemble_rag_snippets([question], None, [COMPONENT_ARTICLE_9], search_fn, top_k_count=5)
    assert _texts(out) == _texts(ranked)


def test_a_component_agreement_question_still_names_main_only_provisions():
    # The component agreement has no Article 29, so "Article 29" can only mean the Main Agreement's.
    ranked = [{"text": f"r{i}"} for i in range(5)]

    def search_fn(index, chunks, queries, top_ks):
        return [[{"text": "main 29.1", KEY: "article:29"}, *ranked]]

    out = llm_service.assemble_rag_snippets(
        ["Does the component agreement change the Article 29 route?"], None, [COMPONENT_ARTICLE_9], search_fn, top_k_count=5
    )
    assert _texts(out)[0] == "main 29.1"


def test_a_dotted_clause_prefers_its_own_article(monkeypatch):
    # The Main Agreement reuses clause 1.4 under DEFINITIONS; "clause 1.4" means Article 1's,
    # even when the DEFINITIONS chunk ranks and Article 1's sits outside the pool.
    definitions = _chunk("DEFINITIONS > 1.4 PERMANENT CAMP", "Clause 1.4 conflict with regulations route", 0)
    article1 = _chunk("ARTICLE 1 - PREAMBLE > 1.4 Conflict with Regulations", "Regulations yield.", 1)
    chunks = [definitions, article1, *_distractors(120, start=2)]
    results = _search(monkeypatch, chunks, "What does clause 1.4 say about the conflict with regulations?", 5, {1})
    assert results[0][KEY] == "section:1.4" and results[0]["text"] == article1["text"]


def test_a_clause_found_only_outside_its_article_adds_nothing(monkeypatch):
    # DEFINITIONS > 1.4 PERMANENT CAMP is a reused number, not Article 1's clause 1.4. (The
    # chunker's merged Articles, #1010, lose their clauses this way too.)
    reused = _chunk("DEFINITIONS > 1.4 PERMANENT CAMP", "Permanent camp.", 120)
    chunks = [*_distractors(120), reused]
    results = _search(monkeypatch, chunks, "What does clause 1.4 say?", 5, {120})
    assert all(KEY not in c for c in results)


def test_the_wage_scales_file_is_not_the_main_agreement(monkeypatch):
    scales = _chunk(
        "ARTICLE 29 - SCALES",
        "Scales.",
        120,
        source="BCGEU 20th Main Agreement Wage Scales",
        path="01_primary/BCGEU_20th_Main_Agreement_Wage_Scales.md",
    )
    chunks = [*_distractors(120), scales]
    results = _search(monkeypatch, chunks, "What does Article 29 say?", 5, {120})
    assert all(KEY not in c for c in results)


def test_a_bare_number_matching_a_real_clause_adds_nothing(monkeypatch):
    # "12.1" could be a clause, a rate or an amount; only a keyword names a provision.
    postings = _chunk("ARTICLE 12 - SERVICE, SENIORITY AND POSTINGS > 12.1 Postings", "Postings.", 120)
    chunks = [*_distractors(120), postings]
    results = _search(monkeypatch, chunks, "Is the remote allowance 12.1 dollars a day?", 5, {120})
    assert all(KEY not in c for c in results)


def test_a_clause_written_as_article_x_y_also_counts_only_under_article_x(monkeypatch):
    reused = _chunk("DEFINITIONS > 9.9 EXPEDITED ARBITRATION", "Article 9.9 expedited route", 0)
    own = _chunk("ARTICLE 9 - ARBITRATION > 9.9 Costs", "Costs.", 1)
    chunks = [reused, own, *_distractors(120, start=2)]
    results = _search(monkeypatch, chunks, "What does Article 9.9 say?", 5, {1})
    assert results[0][KEY] == "article:9.9" and results[0]["text"] == own["text"]
    only_reused = [reused, *_distractors(120, start=1)]
    results = _search(monkeypatch, only_reused, "What does Article 9.9 say?", 5, set())
    assert all(KEY not in c for c in results)


def test_section_is_a_weak_reference(monkeypatch):
    # Statutes and policies number sections; the agreements say Article and clause.
    clause = _chunk("ARTICLE 2 - UNION RECOGNITION AND RIGHTS > 2.3 Correspondence", "Correspondence.", 120)
    chunks = [*_distractors(120), clause]
    results = _search(monkeypatch, chunks, "Under section 2.3 of the Standards of Conduct, can I post?", 5, {120})
    assert all(KEY not in c for c in results)
    results = _search(monkeypatch, chunks, "What does clause 2.3 say?", 5, {120})
    assert results[0][KEY] == "section:2.3"


def test_union_component_membership_does_not_skip_named_provisions():
    ranked = [{"text": f"r{i}"} for i in range(5)]
    named = {"text": "29.1 text", KEY: "article:29"}

    def search_fn(index, chunks, queries, top_ks):
        return [[named, *ranked]]

    out = llm_service.assemble_rag_snippets(
        ["I am in Component 12. Does Article 29 apply?"], None, [], search_fn, top_k_count=5
    )
    assert _texts(out)[0] == "29.1 text"


def test_a_component_agreement_in_any_sub_query_skips_named_provisions():
    subs = [[{"text": f"{tag}{i}"} for i in range(5)] for tag in "ab"]
    named = {"text": "9.1 text", KEY: "article:9"}

    def search_fn(index, chunks, queries, top_ks):
        return [[named, *subs[0]], subs[1]]

    out = llm_service.assemble_rag_snippets(
        ["Under the component agreement, what is Article 9?", "Article 9"], None, [COMPONENT_ARTICLE_9], search_fn, top_k_count=5
    )
    assert "9.1 text" not in _texts(out)


def test_a_provision_another_chunk_of_which_is_in_the_context_is_covered():
    # A ranked Main Agreement chunk headed MOU 43 covers MOU 43; a different named chunk of
    # it is not added.
    ranked = [
        {"text": "mou43 ranked", "path": MAIN_PATH, "header": "DEFINITIONS > MEMORANDUM OF UNDERSTANDING 43 > Part 2"},
        *[{"text": f"r{i}", "path": MAIN_PATH, "header": "ARTICLE 40 - MISC > 40.1"} for i in range(4)],
    ]
    named = {"text": "mou43 named", "path": MAIN_PATH, "header": "MEMORANDUM OF UNDERSTANDING 43 > Part 1", KEY: "mou:43"}

    def search_fn(index, chunks, queries, top_ks):
        return [[named, *ranked]]

    out = llm_service.assemble_rag_snippets(["What does MOU 43 say?"], None, [], search_fn, top_k_count=5)
    assert _texts(out) == _texts(ranked)


def test_a_provision_a_named_chunk_already_brings_gets_no_second_named_chunk():
    # One sub-query names clause 12.8 and gets 12.8; another names Article 12 and gets 12.1.
    # 12.8 already brings Article 12, so 12.1 is not added.
    subs = [[{"text": f"{tag}{i}", "path": MAIN_PATH, "header": "ARTICLE 40 - MISC > 40.1"} for i in range(5)] for tag in "ab"]
    as_clause = {"text": "12.8 text", "path": MAIN_PATH, "header": "ARTICLE 12 - SERVICE > 12.8 Relocations", KEY: "section:12.8"}
    as_article = {"text": "12.1 text", "path": MAIN_PATH, "header": "ARTICLE 12 - SERVICE > 12.1 Postings", KEY: "article:12"}

    def search_fn(index, chunks, queries, top_ks):
        return [[as_clause, *subs[0]], [as_article, *subs[1]]]

    out = llm_service.assemble_rag_snippets(["q1", "q2"], None, [], search_fn, top_k_count=5)
    assert _texts(out)[0] == "12.8 text"
    assert "12.1 text" not in _texts(out)


def test_an_article_pattern_does_not_match_a_longer_article_number():
    # A reused 1.1 under Article 12 is not Article 1's clause 1.1.
    assert not indexing.chunk_defines_provision({"path": MAIN_PATH, "header": "ARTICLE 12 - SERVICE > 1.1 Reused"}, "section:1.1")
    assert indexing.chunk_defines_provision({"path": MAIN_PATH, "header": "ARTICLE 1 - PREAMBLE > 1.1 Purpose"}, "section:1.1")
    assert not indexing.chunk_defines_provision({"path": MAIN_PATH, "header": "ARTICLE 12 - SERVICE"}, "article:1")


def test_the_component_agreement_file_is_in_the_corpus():
    data = Path(indexing.__file__).resolve().parent / "data"
    assert list(data.rglob(indexing.COMPONENT_AGREEMENT_FILE))


def test_a_provision_is_named_by_its_heading_line_where_it_begins(monkeypatch):
    # Chunks take the heading in force where they start, so Article 29 begins at the end
    # of a chunk headed 27.27; the chunk headed 29.1 starts mid-sentence.
    opening = _chunk(
        "ARTICLE 27 - PAYMENT OF WAGES > 27.27 Travel Expense",
        "Reimbursement.\n\n# ARTICLE 29 - MINISTRY JOINT COMMITTEE\n\n## 29.1 Establishment\n\nA joint",
        120,
    )
    headed = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment", "committee shall be from the Ministry.", 121)
    chunks = [*_distractors(120), opening, headed]
    results = _search(monkeypatch, chunks, "What does Article 29 say?", 5, {120, 121})
    assert results[0][KEY] == "article:29" and results[0]["text"] == opening["text"]
    results = _search(monkeypatch, chunks, "What does clause 29.1 say?", 5, {120, 121})
    assert results[0][KEY] == "section:29.1" and results[0]["text"] == opening["text"]


def test_a_clause_heading_line_counts_only_under_its_own_article():
    reused = {"path": MAIN_PATH, "header": "DEFINITIONS > 1.3 Camp", "text": "x\n\n## 1.4 Permanent Camp\n\ny"}
    assert not indexing.chunk_defines_provision(reused, "section:1.4")
    after_article = {"path": MAIN_PATH, "header": "ARTICLE 37 - TERM > 37.1", "text": "x\n\n# ARTICLE 1 - PREAMBLE\n\n## 1.4 Notice\n"}
    assert indexing.chunk_defines_provision(after_article, "section:1.4")
    later_article = {"path": MAIN_PATH, "header": "ARTICLE 1 - PREAMBLE > 1.3", "text": "x\n\n# ARTICLE 2 - RIGHTS\n\n## 1.4 Stray\n"}
    assert not indexing.chunk_defines_provision(later_article, "section:1.4")
    under_header = {"path": MAIN_PATH, "header": "ARTICLE 1 - PREAMBLE > 1.3", "text": "x\n\n## 1.4 Notice\n"}
    assert indexing.chunk_defines_provision(under_header, "section:1.4")


def test_a_component_clause_heading_line_skips_the_main_agreement_clause():
    ranked = [{"text": f"r{i}"} for i in range(5)]
    component = {"text": "x\n\n## 12.8 Oaths and Medical Examinations\n", "path": COMPONENT_PATH, "header": "ARTICLE 12 - GENERAL > 12.7 Copyrights"}

    def search_fn(index, chunks, queries, top_ks):
        return [[{"text": "main 12.8", KEY: "section:12.8"}, *ranked]]

    out = llm_service.assemble_rag_snippets(
        ["Under the component agreement, what does clause 12.8 say?"], None, [component], search_fn, top_k_count=5
    )
    assert _texts(out) == _texts(ranked)


def test_a_bare_number_then_a_keyword_for_the_same_number_is_strong():
    refs = indexing._explicit_header_refs("Does 12.8 apply? What does clause 12.8 say?")
    assert [(key, strong) for key, _, strong in refs] == [("section:12.8", True)]
    refs = indexing._explicit_header_refs("Under section 12.1, and clause 12.1, what applies?")
    assert [(key, strong) for key, _, strong in refs] == [("section:12.1", True)]
    refs = indexing._explicit_header_refs("Does 12.8 apply?")
    assert [(key, strong) for key, _, strong in refs] == [("section:12.8", False)]


def test_a_heading_line_wins_over_an_earlier_breadcrumb_only_chunk(monkeypatch):
    stray = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.6", "tail of 29.6 and 29.7.", 119)
    opening = _chunk("ARTICLE 28 - CLASSIFICATION > 28.3", "x\n\n# ARTICLE 29 - MINISTRY JOINT COMMITTEE\n\n## 29.1 Establishment\n", 120)
    chunks = [*_distractors(119), stray, opening]
    results = _search(monkeypatch, chunks, "What does Article 29 say?", 5, {119, 120})
    assert results[0][KEY] == "article:29" and results[0]["text"] == opening["text"]


def test_a_clause_in_a_question_naming_another_document_is_weak():
    for q in (
        "Under Appendix 4 clause 1.4, when do I need a doctor's certificate?",
        "What does clause 1.4 of the short-term illness plan say?",
        "What does clause 2.2 of the LTD plan say?",
        "What does clause 28.3 of MOU 43 say?",
        "Under clause 3.1 of the Public Service Act, what applies?",
    ):
        refs = indexing._explicit_header_refs(q)
        assert not [k for k, _, s in refs if s and "." in k], (q, refs)
    refs = indexing._explicit_header_refs("What does MOU 43 say, and Article 13?")
    assert [(k, s) for k, _, s in refs] == [("mou:43", True), ("article:13", True)]
    for q in ("What does clause 12.1 say about postings?", "Does clause 1.3 cover a conflict with regulations or policy?"):
        refs = indexing._explicit_header_refs(q)
        assert all(s for _, _, s in refs), (q, refs)


def test_a_wrapped_body_line_is_not_an_mou_heading():
    wrapped = {"path": MAIN_PATH, "header": "MEMORANDUM OF UNDERSTANDING 3", "text": "x\n\n## Memorandum of Understanding 6 and Privatization initiatives\n"}
    assert not indexing.chunk_defines_provision(wrapped, "mou:6")
    real = {"path": MAIN_PATH, "header": "MEMORANDUM OF UNDERSTANDING 5", "text": "x\n\n## MEMORANDUM OF UNDERSTANDING 6\n\nRe: y"}
    assert indexing.chunk_defines_provision(real, "mou:6")
    titled = {"path": MAIN_PATH, "header": "MEMORANDUM OF UNDERSTANDING 5", "text": "x\n\n## MOU 6 - Privatization\n"}
    assert indexing.chunk_defines_provision(titled, "mou:6")
