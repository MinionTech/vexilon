"""Unit tests for deterministic compound-query splitting, heading anchoring, and round-robin merge (#965)."""

from unittest.mock import MagicMock

import numpy as np
import pytest

import indexing
import main as app
from services import llm as llm_service


S52_QUERY = (
    "An employer representative says a member cannot work from Victoria because the "
    "collective agreement requires members to remain at the location where they were "
    "hired for two years. Which provisions actually govern this? Does the relocation "
    "language apply only to extremely remote or isolated locations, and what is the "
    "correct Article 29 route?"
)


def test_split_retrieval_queries_preserves_single_topic_queries():
    """Single-topic queries and abstention probes stay as a single unsplit query."""
    for single in (
        "What are my dental benefits?",
        "Under Article 8.3, what is the Step 2 grievance time limit?",
        "What does Article 99 say about a cryptocurrency stipend?",
        "Does the plan cover lump-sum critical illness insurance?",
    ):
        assert llm_service.split_retrieval_queries(single) == [single]


def test_split_retrieval_queries_empty_and_abbreviations():
    """Empty inputs return []; legal abbreviations like Art. 29 and s. 21 do not split mid-citation."""
    assert llm_service.split_retrieval_queries("") == []
    assert llm_service.split_retrieval_queries("   ") == []
    assert llm_service.split_retrieval_queries("What does Art. 29 require?") == [
        "What does Art. 29 require?"
    ]
    assert llm_service.split_retrieval_queries("What does Art. 29 require under s. 21?") == [
        "What does Art. 29 require under s. 21?",
        "Art. 29",
        "s. 21",
    ]
    assert llm_service.split_retrieval_queries("See s. 1 and s. 2 of Schedule A. Does Article 29 apply?") == [
        "See s. 1 and s. 2 of Schedule A. Does Article 29 apply?",
        "See s. 1 and s. 2 of Schedule A.",
        "Does Article 29 apply?",
    ]


def test_split_retrieval_queries_terminal_periods_and_short_topics():
    """Terminal periods after refs still split; short topical questions split while generic filler is skipped."""
    q_term = "Compare Article 12.1 and Article 29."
    assert llm_service.split_retrieval_queries(q_term) == [q_term, "Article 12.1", "Article 29"]

    q_term_int = "Compare Article 12 and Article 29."
    assert llm_service.split_retrieval_queries(q_term_int) == [q_term_int, "Article 12", "Article 29"]

    short_topics = "What are my dental benefits? What are my vacation entitlements?"
    assert llm_service.split_retrieval_queries(short_topics) == [
        short_topics,
        "What are my dental benefits?",
        "What are my vacation entitlements?",
    ]

    non_ref_decimals = "What is the rate for 3.5 hours at 12.25%?"
    assert llm_service.split_retrieval_queries(non_ref_decimals) == [non_ref_decimals]


def test_split_retrieval_queries_splits_s52_and_caps_count():
    """Compound s52 query keeps full query first and isolates relocation + Article 29 clauses within cap."""
    parts = llm_service.split_retrieval_queries(S52_QUERY)
    assert parts[0] == S52_QUERY
    assert 2 <= len(parts) <= llm_service._MAX_SPLIT_QUERIES
    assert any("relocation" in p.lower() and "isolated" in p.lower() for p in parts[1:])
    assert any("article 29" in p.lower() for p in parts[1:])
    # Generic filler question ("Which provisions actually govern this?") is skipped.
    assert not any(p.strip().lower() == "which provisions actually govern this?" for p in parts)


def test_split_retrieval_queries_single_sentence_multiple_explicit_refs():
    """A single sentence comparing two explicit references emits bare ref sub-queries."""
    q = "How do Clause 12.1(e) and Article 29 interact?"
    parts = llm_service.split_retrieval_queries(q)
    assert parts == [q, "Clause 12.1", "Article 29"]


def test_split_retrieval_queries_respects_max_queries_cap():
    """Sub-query list is strictly bounded by max_queries."""
    q = "First topic clause alpha beta gamma. Second topic delta epsilon zeta. Third topic eta theta iota. Fourth topic kappa lambda mu."
    parts = llm_service.split_retrieval_queries(q, max_queries=3)
    assert len(parts) == 3
    assert parts[0] == q


def test_split_retrieval_queries_ignores_currency_and_percent_and_supports_statutory_s():
    """Currency/percent decimals and 3-level numbers do not trigger bogus splits; s./ss. refs do."""
    money_q = "Should I claim $3,500.00 or $19.50 at 1.5% interest?"
    assert llm_service.split_retrieval_queries(money_q) == [money_q]

    stat_q = "Compare s. 12 and s. 21"
    assert llm_service.split_retrieval_queries(stat_q) == [stat_q, "s. 12", "s. 21"]

    short_multi = "What does s. 21 require? Does Article 22 also apply?"
    assert llm_service.split_retrieval_queries(short_multi) == [
        short_multi,
        "What does s. 21 require?",
        "Does Article 22 also apply?",
    ]


def test_extract_explicit_header_ref_patterns_ignores_nested_and_currency_numbers():
    """Three-level section numbers and currency/percent decimals must not emit wrong slice refs."""
    assert indexing._extract_explicit_header_ref_patterns("Pay $3,500.00 or $19.50 with 1.5% rate") == []
    nested = indexing._extract_explicit_header_ref_patterns("Under 3.12.1 and Article 29.1.2")
    assert nested == []
    assert not any(
        p.search("ARTICLE 12 - SERVICE CAREER POLICY > 12.1 Postings") for p in nested
    )


def test_extract_explicit_header_ref_patterns_matches_expected_headings():
    """Explicit Article, Clause, MOU, and dotted refs match defining breadcrumb segment starts only."""
    patterns = indexing._extract_explicit_header_ref_patterns(
        "Compare Article 29, Clause 12.1(e), MOU 47, and 27.16."
    )
    assert len(patterns) == 4
    assert indexing._header_matches_ref_patterns(
        "ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment", patterns
    )
    assert not indexing._header_matches_ref_patterns("APPENDIX 10 - Mental Health Supports", patterns)
    assert indexing._header_matches_ref_patterns(
        "ARTICLE 12 - SERVICE CAREER POLICY > 12.1 Postings", patterns
    )
    assert indexing._header_matches_ref_patterns(
        "DEFINITIONS > MEMORANDUM OF UNDERSTANDING 47", patterns
    )
    assert indexing._header_matches_ref_patterns(
        "ARTICLE 27 - PAYMENT OF WAGES > 27.16 Relocation Expenses", patterns
    )
    # Passing mid-title references must NOT match segment-start anchor
    app7_pats = indexing._extract_explicit_header_ref_patterns("What does Clause 3.17 say?")
    assert not indexing._header_matches_ref_patterns(
        "APPENDIX 7 - Work Locations pursuant to Clause 3.17 - Change of Work Location", app7_pats
    )
    assert indexing._header_matches_ref_patterns(
        "ARTICLE 3 > 3.17 Change of Work Location", app7_pats
    )
    app6_pats = indexing._extract_explicit_header_ref_patterns("What does Clause 8.5 say?")
    assert not indexing._header_matches_ref_patterns(
        "APPENDIX 6 - Vacation Units pursuant to Clause 8.5 - Preference in Vacation", app6_pats
    )
    assert indexing._header_matches_ref_patterns(
        "ARTICLE 8 > 8.5 Preference in Vacation", app6_pats
    )
    # Terminal period after Article 29 must still match; Article 290 must not
    art29_only = indexing._extract_explicit_header_ref_patterns("Compare Article 12 and Article 29.")
    assert len(art29_only) == 2
    assert indexing._header_matches_ref_patterns("ARTICLE 12 - SERVICE CAREER POLICY", art29_only)
    assert indexing._header_matches_ref_patterns("ARTICLE 29 - MINISTRY JOINT COMMITTEE", art29_only)
    assert not indexing._header_matches_ref_patterns("ARTICLE 290 - SOMETHING ELSE", art29_only)


def test_search_index_batch_prefers_defining_article_29_heading(monkeypatch):
    """On an 'Article 29' query, the defining Main Agreement heading outranks passing body mentions."""
    chunks = [
        {
            "text": "Grievance Form Guide notes Article 29 route Article 29 route Article 29.",
            "source": "BCGEU Grievance Form Guide",
            "header": "BCGEU Grievance Form Process Guide > 1. Instructions to Stewards (Part 0)",
            "path": "forms/BCGEU_Grievance_Form_Guide.md",
            "chunk_index": 0,
        },
        {
            "text": "Component Appendix 10 Article 29 Committee will conduct a workload analysis Article 29.",
            "source": "BCGEU 20th Social Information Health Component Agreement",
            "header": "APPENDIX 10 - Mental Health Supports",
            "path": "01_primary/BCGEU_20th_Social_Information_Health_Component_Agreement.md",
            "chunk_index": 1,
        },
        {
            "text": "Article 29 Ministry Joint Committee consultative body with no power to bind.",
            "source": "BCGEU 20th Main Agreement",
            "header": "ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment of Joint Committee",
            "path": "01_primary/BCGEU_20th_Main_Agreement.md",
            "chunk_index": 2,
        },
    ]

    vecs = np.zeros((3, indexing.EMBED_DIM), dtype=np.float32)
    vecs[0, 0] = 0.90
    vecs[0, 1] = np.sqrt(1.0 - 0.90**2)
    vecs[1, 0] = 0.85
    vecs[1, 1] = np.sqrt(1.0 - 0.85**2)
    vecs[2, 0] = 0.70
    vecs[2, 1] = np.sqrt(1.0 - 0.70**2)

    monkeypatch.setattr(indexing, "embed_texts", lambda texts: vecs[: len(texts)].copy())
    index = indexing.build_index(chunks)

    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: np.repeat(q, len(texts), axis=0))

    results = indexing.search_index_batch(
        index, chunks, ["what is the correct Article 29 route?"], [3]
    )
    assert results[0][0]["header"].startswith("ARTICLE 29 - MINISTRY JOINT COMMITTEE")


def test_search_index_batch_no_heading_boost_for_nonexistent_article(monkeypatch):
    """When an explicit Article (e.g., Article 99) has no matching heading, ranking is unchanged."""
    chunks = [
        {
            "text": "General severance clause",
            "source": "BCGEU 20th Main Agreement",
            "header": "ARTICLE 13 - LAYOFF AND RECALL > 13.4",
            "path": "01_primary/BCGEU_20th_Main_Agreement.md",
            "chunk_index": 0,
        },
        {
            "text": "Privatization severance clause",
            "source": "BCGEU 20th Main Agreement",
            "header": "ARTICLE 36 - LIMITED EMPLOYMENT AND PRIVATIZATION > 36.2",
            "path": "01_primary/BCGEU_20th_Main_Agreement.md",
            "chunk_index": 1,
        },
    ]
    vecs = np.zeros((2, indexing.EMBED_DIM), dtype=np.float32)
    vecs[0, 0] = 0.95
    vecs[0, 1] = np.sqrt(1.0 - 0.95**2)
    vecs[1, 0] = 0.70
    vecs[1, 1] = np.sqrt(1.0 - 0.70**2)

    monkeypatch.setattr(indexing, "embed_texts", lambda texts: vecs.copy())
    index = indexing.build_index(chunks)
    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: np.repeat(q, len(texts), axis=0))

    results = indexing.search_index_batch(index, chunks, ["What does Article 99 say?"], [2])
    assert [c["header"] for c in results[0]] == [chunks[0]["header"], chunks[1]["header"]]


def test_real_corpus_s52_surfaces_article_29_main_agreement(monkeypatch):
    """Real app/data/ markdown sections retrieve Main Agreement ARTICLE 29 on the s52 query."""
    import pathlib
    import re

    data_dir = pathlib.Path(__file__).resolve().parent.parent / "data"
    chunks: list[dict] = []
    for path in sorted(data_dir.rglob("*.md")):
        if path.name.endswith(".integrity.md"):
            continue
        rel = str(path.relative_to(data_dir))
        src = indexing._get_source_name(path.stem)
        h1 = h2 = cur = ""
        buf: list[str] = []

        def _flush() -> None:
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    text = f"[{src} - {cur}] {body}" if cur else body
                    chunks.append({"text": text, "source": src, "header": cur, "path": rel})
                buf.clear()

        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"^(#{1,3})\s+(.*)$", line)
            if m:
                _flush()
                lvl, title = len(m.group(1)), m.group(2).strip()
                if lvl == 1:
                    h1, h2, cur = title, "", title
                elif lvl == 2:
                    h2, cur = title, (f"{h1} > {title}" if h1 else title)
                else:
                    cur = " > ".join(x for x in (h1, h2, title) if x)
            else:
                buf.append(line)
        _flush()

    vecs = np.zeros((len(chunks), indexing.EMBED_DIM), dtype=np.float32)
    vecs[:, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: np.repeat(vecs[:1], len(texts), axis=0))
    index = indexing.build_index_from_vectors(vecs)

    subqueries = llm_service.split_retrieval_queries(S52_QUERY)
    res = indexing.search_index_batch(index, chunks, subqueries, [5] * len(subqueries))
    art29_hits = [
        c for sq, hits in zip(subqueries, res) if "article 29" in sq.lower() and sq != S52_QUERY for c in hits
    ]
    assert any(
        c["source"] == "BCGEU 20th Main Agreement"
        and c["header"].startswith("ARTICLE 29 - MINISTRY JOINT COMMITTEE")
        for c in art29_hits
    )


@pytest.mark.asyncio
async def test_get_rag_context_round_robin_prevents_crowding_and_caps_snippets(monkeypatch):
    """Compound query retrieval interleaves sub-query hits, deduplicates, and caps snippet count."""
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)

    seen_queries: list[str] = []

    def mock_search(index, chunks, queries, top_ks):
        seen_queries.extend(queries)
        assert len(queries) == len(top_ks)
        assert all(k == 5 for k in top_ks)
        per_query = [
            [
                {"text": "MOU 47 remote posting", "source": "BCGEU 20th Main Agreement"},
                {"text": "27.16 relocation expenses", "source": "BCGEU 20th Main Agreement"},
                {"text": "27.17 isolated retirement", "source": "BCGEU 20th Main Agreement"},
                {"text": "12.8 employer relocation", "source": "BCGEU 20th Main Agreement"},
                {"text": "MOU 11 unrelated filler", "source": "BCGEU 20th Main Agreement"},
            ],
            [
                {"text": "12.1(e) two-year posted competition", "source": "BCGEU 20th Main Agreement"},
                {"text": "MOU 47 remote posting", "source": "BCGEU 20th Main Agreement"},
                {"text": "34.6 extra filler A", "source": "BCGEU 20th Main Agreement"},
                {"text": "34.3 extra filler B", "source": "BCGEU 20th Main Agreement"},
                {"text": "12.3 extra filler C", "source": "BCGEU 20th Main Agreement"},
            ],
            [
                {"text": "27.17 isolated retirement", "source": "BCGEU 20th Main Agreement"},
                {"text": "27.23 severely isolated subsidy", "source": "BCGEU 20th Main Agreement"},
                {"text": "MOU 17 extra filler D", "source": "BCGEU 20th Main Agreement"},
                {"text": "2.5 mobile homes filler E", "source": "BCGEU 20th Main Agreement"},
                {"text": "MOU 18 extra filler F", "source": "BCGEU 20th Main Agreement"},
            ],
            [
                {"text": "Article 29 Ministry Joint Committee", "source": "BCGEU 20th Main Agreement"},
                {"text": "Article 29.5 dispute resolution", "source": "BCGEU 20th Main Agreement"},
                {"text": "Article 29.2 meetings filler G", "source": "BCGEU 20th Main Agreement"},
                {"text": "Article 29.3 chair filler H", "source": "BCGEU 20th Main Agreement"},
                {"text": "Component appendix 10 filler I", "source": "Component Agreement"},
            ],
        ]
        return per_query[: len(queries)]

    monkeypatch.setattr(app, "search_index_batch", mock_search)

    queries, context, snippets = await llm_service.get_rag_context(S52_QUERY, [])

    assert len(seen_queries) == 4
    assert queries == seen_queries
    # Bounded cap: top_k (5) + min(4 - 1, 3) = 8 snippets max
    assert len(snippets) == 8
    texts = [s["text"] for s in snippets]
    # Rank-0 hit from every sub-query survives crowding, including Article 29 and 12.1(e)
    assert "MOU 47 remote posting" in texts[:4]
    assert "12.1(e) two-year posted competition" in texts[:4]
    assert "27.17 isolated retirement" in texts[:4]
    assert "Article 29 Ministry Joint Committee" in texts[:4]
    assert "Article 29 Ministry Joint Committee" in context
    # No duplicates
    assert len(texts) == len(set(texts))


@pytest.mark.asyncio
async def test_get_rag_context_single_query_keeps_single_batch_and_top_k(monkeypatch):
    """Single-topic query sends one query and keeps the exact top_k limit."""
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(llm_service, "IS_DEV", False)

    captured: dict = {}

    def mock_search(index, chunks, queries, top_ks):
        captured["queries"] = queries
        captured["top_ks"] = top_ks
        return [[{"text": f"chunk {i}", "source": "Doc"} for i in range(top_ks[0])]]

    monkeypatch.setattr(app, "search_index_batch", mock_search)

    queries, _context, snippets = await llm_service.get_rag_context("What are my dental benefits?", [])
    assert queries == ["What are my dental benefits?"]
    assert captured == {"queries": ["What are my dental benefits?"], "top_ks": [5]}
    assert len(snippets) == 5


def _make_filler_chunks(count: int) -> list[dict]:
    return [
        {
            "text": f"relocation remote posting filler term {i}",
            "source": "BCGEU 20th Main Agreement",
            "header": f"APPENDIX {i + 1} > Note {i}",
            "path": "01_primary/BCGEU_20th_Main_Agreement.md",
            "chunk_index": i,
        }
        for i in range(count)
    ]


def test_search_index_batch_reserves_named_provision_outside_candidate_pool(monkeypatch):
    """A named provision missed by both dense top-50 and BM25 still gets a reserved slot (#986)."""
    chunks = _make_filler_chunks(55)
    target = {
        "text": "Joint consultative committee with no power to bind.",
        "source": "BCGEU 20th Main Agreement",
        "header": "ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment",
        "path": "01_primary/BCGEU_20th_Main_Agreement.md",
        "chunk_index": 55,
    }
    chunks.append(target)

    vecs = np.zeros((len(chunks), indexing.EMBED_DIM), dtype=np.float32)
    vecs[:55, 0] = 1.0  # all 55 filler chunks match query vector perfectly
    vecs[55, 1] = 1.0   # target chunk is orthogonal (never enters dense top-50)

    monkeypatch.setattr(indexing, "embed_texts", lambda texts: vecs[: len(texts)].copy())
    index = indexing.build_index(chunks)

    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: np.repeat(q, len(texts), axis=0))

    # Query shares zero BM25 terms with target text other than header-absent "Article 29"
    results = indexing.search_index_batch(
        index, chunks, ["relocation remote posting Article 29"], [5]
    )
    assert len(results[0]) == 5
    assert results[0][0] is target
    assert sum(1 for c in results[0] if c is target) == 1


def test_search_index_batch_absent_provision_adds_no_slot_or_crash(monkeypatch):
    """Naming a provision absent from the corpus does not crash or invent a slot (#986)."""
    chunks = _make_filler_chunks(5)
    vecs = np.zeros((len(chunks), indexing.EMBED_DIM), dtype=np.float32)
    vecs[:, 0] = 1.0

    monkeypatch.setattr(indexing, "embed_texts", lambda texts: vecs[: len(texts)].copy())
    index = indexing.build_index(chunks)

    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: np.repeat(q, len(texts), axis=0))

    results = indexing.search_index_batch(index, chunks, ["What does Article 99 say?"], [5])
    assert len(results[0]) == 5
    assert all("ARTICLE 99" not in c["header"] for c in results[0])


def test_search_index_batch_caps_reserved_provisions_and_respects_k(monkeypatch):
    """At most _MAX_RESERVED_PROVISIONS slots are reserved, never exceeding k (#986)."""
    chunks = _make_filler_chunks(55)
    for num in (10, 12, 29):
        chunks.append(
            {
                "text": "unrelated body alpha",
                "source": "BCGEU 20th Main Agreement",
                "header": f"ARTICLE {num} - TITLE {num} > {num}.1 First",
                "path": "01_primary/BCGEU_20th_Main_Agreement.md",
                "chunk_index": len(chunks),
            }
        )
        chunks.append(
            {
                "text": "unrelated body beta",
                "source": "BCGEU 20th Main Agreement",
                "header": f"ARTICLE {num} - TITLE {num} > {num}.2 Second",
                "path": "01_primary/BCGEU_20th_Main_Agreement.md",
                "chunk_index": len(chunks),
            }
        )

    vecs = np.zeros((len(chunks), indexing.EMBED_DIM), dtype=np.float32)
    vecs[:55, 0] = 1.0
    vecs[55:, 1] = 1.0

    monkeypatch.setattr(indexing, "embed_texts", lambda texts: vecs[: len(texts)].copy())
    index = indexing.build_index(chunks)

    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: np.repeat(q, len(texts), axis=0))

    results = indexing.search_index_batch(
        index, chunks, ["relocation remote posting Article 10, Article 12, and Article 29"], [5]
    )
    headers = [c["header"] for c in results[0]]
    assert len(results[0]) == 5
    # First two named provisions reserve one slot each; Article 29 does not evict fused results.
    assert headers[0].startswith("ARTICLE 10 - TITLE 10 > 10.1")
    assert headers[1].startswith("ARTICLE 12 - TITLE 12 > 12.1")
    assert not any(h.startswith("ARTICLE 29") for h in headers)
    assert all(h.startswith("APPENDIX") for h in headers[2:])

    # k smaller than reserved cap still returns at most k chunks.
    assert len(indexing.search_index_batch(index, chunks, ["Article 10 and Article 12"], [1])[0]) == 1
    assert indexing.search_index_batch(index, chunks, ["Article 10 and Article 12"], [0])[0] == []
