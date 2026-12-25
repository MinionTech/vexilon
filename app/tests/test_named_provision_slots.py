"""A named provision's defining chunk joins the results even when ranking misses it (#986)."""

import numpy as np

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
    assert results[0][KEY] is True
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
    results = _search(monkeypatch, chunks, "Article 29 route", 5, set())
    assert len(results) == 5
    assert results[0] is chunks[0]
    assert all(KEY not in c for c in results)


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


def test_named_provision_prefers_the_higher_tier_source(monkeypatch):
    chunks = _distractors(120)
    resource = _chunk(
        "ARTICLE 29 - STEWARD NOTES",
        "Notes.",
        120,
        source="Steward Handbook",
        path="03_resources/Steward_Handbook.md",
    )
    agreement = _chunk("ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1", "Consultative body.", 121)
    chunks += [resource, agreement]
    results = _search(monkeypatch, chunks, "What does Article 29 say?", 5, {120, 121})
    assert _plain(results[:1]) == [agreement]
    assert resource["text"] not in {c["text"] for c in results}


def test_assembly_makes_room_for_named_chunks_without_dropping_ranked_ones():
    ranked = [{"text": f"r{i}"} for i in range(5)]
    named = [{"text": "art29", KEY: True}, {"text": "art12", KEY: True}]

    def search_fn(index, chunks, queries, top_ks):
        return [named + ranked]

    snippets = llm_service.assemble_rag_snippets(["q"], None, [], search_fn, top_k_count=5)
    assert [c["text"] for c in snippets] == ["art29", "art12", "r0", "r1", "r2", "r3", "r4"]


def test_assembly_room_for_named_chunks_is_capped_and_deduplicated():
    ranked = [{"text": f"r{i}"} for i in range(6)]
    named = [{"text": f"n{i}", KEY: True} for i in range(3)]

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
    art29 = {"text": "art29", KEY: True}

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
