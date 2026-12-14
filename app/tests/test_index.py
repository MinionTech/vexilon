"""
tests/test_index.py — Unit tests for build_index() and search_index()

Uses synthetic vectors and a mocked OpenAI client — zero API calls.
"""

import faiss
import numpy as np
import pytest

import indexing


def _make_chunks(n: int) -> list[dict]:
    """Create n fake chunks with distinct text."""
    return [{"text": f"chunk number {i}", "page": i + 1, "chunk_index": 0} for i in range(n)]


def _make_embed_fn(vectors: np.ndarray):
    """Return a replacement for embed_texts() that yields rows from *vectors*."""
    call_count = {"n": 0}

    def _embed(texts: list[str]) -> np.ndarray:
        start = call_count["n"]
        call_count["n"] += len(texts)
        return vectors[start : start + len(texts)].astype(np.float32)

    return _embed


# ── build_index ───────────────────────────────────────────────────────────────

def test_build_index_returns_faiss_index(monkeypatch):
    """build_index should return a FAISS IndexFlatIP with ntotal == len(chunks)."""
    n = 5
    chunks = _make_chunks(n)
    # Use random unit vectors (shape matches EMBED_DIM)
    vecs = np.random.randn(n, indexing.EMBED_DIM).astype(np.float32)
    faiss.normalize_L2(vecs)

    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)

    assert isinstance(index, faiss.IndexFlatIP)
    assert index.ntotal == n


def test_build_index_normalises_vectors(monkeypatch):
    """After build_index, searching with an identical vector should produce score ≈ 1.0."""
    n = 3
    chunks = _make_chunks(n)
    vecs = np.random.randn(n, indexing.EMBED_DIM).astype(np.float32)
    faiss.normalize_L2(vecs)

    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)

    query = vecs[0:1].copy()
    scores, _ = index.search(query, 1)
    assert scores[0][0] == pytest.approx(1.0, abs=1e-5)


# ── search_index ──────────────────────────────────────────────────────────────

def test_search_index_returns_top_k(monkeypatch):
    """search_index should return exactly top_k results (when index has >= top_k vectors)."""
    n = 10
    top_k = 3
    chunks = _make_chunks(n)
    vecs = np.random.randn(n, indexing.EMBED_DIM).astype(np.float32)
    faiss.normalize_L2(vecs)

    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)

    # For search, embed_texts is called with the single query string
    query_vec = vecs[0:1].copy()

    def _embed_search(texts):
        return query_vec.copy()

    monkeypatch.setattr(indexing, "embed_texts", _embed_search)
    results = indexing.search_index(index, chunks, "any query", top_k=top_k)

    assert len(results) == top_k


def test_search_index_finds_most_similar(monkeypatch):
    """The top result should be the chunk whose vector is closest to the query."""
    n = 4
    chunks = _make_chunks(n)
    vecs = np.random.randn(n, indexing.EMBED_DIM).astype(np.float32)
    faiss.normalize_L2(vecs)

    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)

    # Query is identical to chunk 2 — it must be the top hit
    target_vec = vecs[2:3].copy()
    monkeypatch.setattr(indexing, "embed_texts", lambda _texts: target_vec.copy())

    results = indexing.search_index(index, chunks, "irrelevant", top_k=1)
    assert results[0] == chunks[2]


def test_get_document_tier_weight():
    """Verify that get_document_tier_weight returns correct weights for all tiers."""
    # Tier 1 documents
    assert indexing.get_document_tier_weight("BCGEU 20th Main Agreement", "01_primary/BCGEU_20th_Main_Agreement.md") == 1.2
    assert indexing.get_document_tier_weight("Gov BC Standards of Conduct", "01_primary/Gov_BC_Standards_of_Conduct.md") == 1.2
    assert indexing.get_document_tier_weight("BC Criminal Notification Procedures", "03_resources/BC_Criminal_Notification_Procedures.md") == 1.2
    assert indexing.get_document_tier_weight("Gov BC Social Media Guidelines for Personal Use", "01_primary/Gov_BC_Social_Media_Guidelines_for_Personal_Use.md") == 1.2
    
    # Matching by source name only or path only (robustness checks)
    assert indexing.get_document_tier_weight("Gov BC Standards of Conduct", "") == 1.2
    assert indexing.get_document_tier_weight("", "01_primary/Gov_BC_Standards_of_Conduct.md") == 1.2
    assert indexing.get_document_tier_weight("BCGEU 20th Main Agreement", "") == 1.2
    assert indexing.get_document_tier_weight("", "01_primary/BCGEU_20th_Main_Agreement.md") == 1.2
    assert indexing.get_document_tier_weight("BC Criminal Notification Procedures", "") == 1.2
    assert indexing.get_document_tier_weight("", "03_resources/BC_Criminal_Notification_Procedures.md") == 1.2
    assert indexing.get_document_tier_weight("Gov BC Social Media Guidelines for Personal Use", "") == 1.2
    assert indexing.get_document_tier_weight("", "01_primary/Gov_BC_Social_Media_Guidelines_for_Personal_Use.md") == 1.2
    
    # Tier 2 documents (unmodified)
    assert indexing.get_document_tier_weight("Nexus Test and Off-Duty Conduct", "04_jurisprudence/Nexus_Test_and_Off-Duty_Conduct.md") == 1.0
    assert indexing.get_document_tier_weight("BCGEU Grievance Form Guide", "forms/BCGEU_Grievance_Form_Guide.md") == 1.0
    
    # Tier 3 documents (de-boosted)
    assert indexing.get_document_tier_weight("BC Labour Relations Code", "02_statutory/BC_Labour_Relations_Code.md") == 0.8
    assert indexing.get_document_tier_weight("BC Employment Standards Act", "02_statutory/BC_Employment_Standards_Act.md") == 0.8
    assert indexing.get_document_tier_weight("BC OHS Regulation - Part 07", "02_statutory/BC_OHS_Regulation_-_Part_07.md") == 0.8
    assert indexing.get_document_tier_weight("BCGEU Steward Resources", "03_resources/BCGEU_Steward_Resources.md") == 0.8


def test_get_document_tier_weight_driven_by_registry(monkeypatch):
    """Ensure category from registry dynamically drives tier weight without loose substring matching."""
    indexing.get_document_tier_weight.cache_clear()
    monkeypatch.setattr(
        indexing,
        "_get_registry_category_map",
        lambda: {"custom_ethics_policy.md": "conduct", "custom_ethics_policy": "conduct"},
    )
    # Exact stem / path match
    assert indexing.get_document_tier_weight("Custom Policy", "03_resources/custom_ethics_policy.md") == 1.2
    # Normalized source name match
    assert indexing.get_document_tier_weight("Custom Ethics Policy", "") == 1.2
    # Distinct document with prefix should NOT match via substring or inherit Tier 1 boost
    assert indexing.get_document_tier_weight("Custom Ethics Policy Review", "04_jurisprudence/custom_ethics_policy_review.md") == 1.0
    assert indexing.get_document_tier_weight("Custom Ethics Policy Review", "03_resources/custom_ethics_policy_review.md") != 1.2
    indexing.get_document_tier_weight.cache_clear()


def test_search_index_boosts_tier_1_documents(monkeypatch):
    """search_index should boost a Tier 1 document (BCGEU 20th Main Agreement) to rank above a slightly closer Tier 3 document."""
    # 2 chunks: 
    # chunk 0: Tier 3 document (OHS Regulation)
    # chunk 1: Tier 1 document (20th Agreement)
    chunks = [
        {
            "text": "OHS regulation chunk",
            "page": 1,
            "source": "BC OHS Regulation - Part 07",
            "path": "02_statutory/BC_OHS_Regulation_-_Part_07.md",
            "chunk_index": 0
        },
        {
            "text": "20th main agreement chunk",
            "page": 5,
            "source": "BCGEU 20th Main Agreement",
            "path": "01_primary/BCGEU_20th_Main_Agreement.md",
            "chunk_index": 1
        }
    ]
    
    # We will construct a query vec q, and database vecs v0, v1 such that:
    # q . v0 = 0.9 (chunk 0, Tier 3)
    # q . v1 = 0.8 (chunk 1, Tier 1)
    
    EMBED_DIM = indexing.EMBED_DIM
    q = np.zeros((1, EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0 # query is along axis 0
    
    v0 = np.zeros((1, EMBED_DIM), dtype=np.float32)
    v0[0, 0] = 0.9
    v0[0, 1] = np.sqrt(1 - 0.9**2) # norm is 1.0, dot product with q is 0.9
    
    v1 = np.zeros((1, EMBED_DIM), dtype=np.float32)
    v1[0, 0] = 0.8
    v1[0, 1] = np.sqrt(1 - 0.8**2) # norm is 1.0, dot product with q is 0.8
    
    vecs = np.vstack([v0, v1])
    
    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)
    
    # For query search, mock embed_texts to return q
    monkeypatch.setattr(indexing, "embed_texts", lambda _texts: q.copy())
    
    # Unweighted search would find chunk 0 first since dot product 0.9 > 0.8.
    # But with tier boosting:
    # chunk 0 (Tier 3): 0.9 * 0.8 (Tier 3 weight) = 0.72
    # chunk 1 (Tier 1): 0.8 * 1.2 (Tier 1 weight) = 0.96
    # So chunk 1 should be boosted to the top!
    results = indexing.search_index(index, chunks, "query text", top_k=1)
    
    assert results[0] == chunks[1]


def test_tokenize_bm25_preserves_dotted_section_numbers():
    """Tokenization should preserve dotted section/article numbers and split s.10 like s. 10."""
    tokens = indexing._tokenize_bm25("Under Article 32.14(a), s. 21 and 8.3(a) or 32.04.")
    assert tokens == ["under", "article", "32.14", "a", "s", "21", "and", "8.3", "a", "or", "32.04"]
    assert indexing._tokenize_bm25("s.10") == indexing._tokenize_bm25("s. 10") == ["s", "10"]


def test_search_index_hybrid_rrf_boosts_lexical_match(monkeypatch):
    """BM25 + RRF should promote an exact section-number match over a slightly higher-vector chunk."""
    chunks = [
        {"text": "general policy overview clause", "source": "Doc", "path": "doc.md", "chunk_index": 0},
        {"text": "Article 32.14 disclosure procedures", "source": "Doc", "path": "doc.md", "chunk_index": 1},
    ]
    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0

    v0 = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    v0[0, 0] = 0.95
    v0[0, 1] = np.sqrt(1 - 0.95**2)

    v1 = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    v1[0, 0] = 0.85
    v1[0, 1] = np.sqrt(1 - 0.85**2)

    vecs = np.vstack([v0, v1])
    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)

    monkeypatch.setattr(indexing, "embed_texts", lambda _texts: q.copy())
    results = indexing.search_index(index, chunks, "What does Article 32.14 cover?", top_k=2)
    assert results[0] == chunks[1]


def test_search_index_bm25_surfaces_chunk_outside_faiss_candidates(monkeypatch):
    """BM25 should surface an exact lexical match even when FAISS ranks it outside candidate_k."""
    n = 60
    chunks = [
        {"text": f"unrelated boilerplate clause {i}", "source": "Doc", "path": "doc.md", "chunk_index": i}
        for i in range(n - 1)
    ]
    target = {"text": "Article 32.14 special disclosure", "source": "Doc", "path": "doc.md", "chunk_index": n - 1}
    chunks.append(target)

    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0

    vecs = np.zeros((n, indexing.EMBED_DIM), dtype=np.float32)
    vecs[: n - 1, 0] = 0.9
    vecs[: n - 1, 1] = np.sqrt(1 - 0.9**2)
    vecs[n - 1, 1] = 1.0  # Orthogonal to query: last in FAISS (outside top-50 candidate_k)

    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)

    monkeypatch.setattr(indexing, "embed_texts", lambda _texts: q.copy())
    results = indexing.search_index(index, chunks, "Article 32.14", top_k=5)
    assert target in results


def test_search_index_bm25_cache_rebuilds_when_chunks_mutated(monkeypatch):
    """Mutating chunk text in-place must invalidate the in-memory BM25 cache."""
    chunks = [
        {"text": "alpha clause", "source": "Doc", "path": "doc.md", "chunk_index": 0},
        {"text": "beta clause", "source": "Doc", "path": "doc.md", "chunk_index": 1},
    ]
    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0

    vecs = np.zeros((2, indexing.EMBED_DIM), dtype=np.float32)
    vecs[0, 0] = 0.95
    vecs[0, 1] = np.sqrt(1 - 0.95**2)
    vecs[1, 0] = 0.85
    vecs[1, 1] = np.sqrt(1 - 0.85**2)

    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)
    monkeypatch.setattr(indexing, "embed_texts", lambda _texts: q.copy())

    res1 = indexing.search_index(index, chunks, "unique_keyword", top_k=1)
    assert res1 == [chunks[0]]

    chunks[1]["text"] = "beta clause unique_keyword"
    res2 = indexing.search_index(index, chunks, "unique_keyword", top_k=1)
    assert res2 == [chunks[1]]


def test_search_index_batch_per_query_top_ks_and_empty_inputs(monkeypatch):
    """search_index_batch honors per-query top_k and handles empty queries/chunks."""
    chunks = _make_chunks(4)
    vecs = np.eye(4, indexing.EMBED_DIM, dtype=np.float32)

    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)
    monkeypatch.setattr(indexing, "embed_texts", lambda texts: np.vstack([vecs[1], vecs[3]])[: len(texts)])

    assert indexing.search_index_batch(index, chunks, [], []) == []
    assert indexing.search_index_batch(index, [], ["q1", "q2"], [2, 1]) == [[], []]

    batch_res = indexing.search_index_batch(index, chunks, ["chunk number 1", "chunk number 3"], [2, 1])
    assert [len(r) for r in batch_res] == [2, 1]
    assert batch_res[0][0] == chunks[1]
    assert batch_res[1][0] == chunks[3]


def test_bm25_search_filters_conversational_stopwords():
    """Conversational stopwords must not outrank domain terms in BM25 search."""
    texts = [
        "what are my social media guidelines when i post online",
        "what are my work hours",
        "dental benefits coverage table",
        "general collective agreement provisions",
        "unrelated policy document",
    ]
    bm25 = indexing._BM25Index(texts)
    # Without stopword filtering, high-IDF 'social'/'media' filler shares 'what'/'are'/'my'
    # and can compete; with stopword filtering, only 'dental' and 'benefits' match doc 2.
    hits = bm25.search("What are my dental benefits?", top_k=5)
    assert hits == [2]


def test_bm25_search_preserves_section_marker_and_stopword_fallback():
    """Stopword filtering must preserve 's' in 's. 21' and fall back when all tokens are stopwords."""
    texts = [
        "employer general duties under s. 21 of the Act",
        "section 210 unrelated reference",
        "what is it about",
    ]
    bm25 = indexing._BM25Index(texts)
    # 's' is preserved so 's. 21' matches doc 0 specifically
    assert bm25.search("What does s. 21 require?", top_k=2)[0] == 0
    # Query consisting solely of stopwords falls back to unfiltered tokens instead of returning []
    assert bm25.search("what is it", top_k=2) == [2]


def test_search_index_distant_tier1_does_not_beat_rank1_tier3(monkeypatch):
    """A Tier 1 chunk ranked #4-#31 in FAISS must not beat a #1 Tier 3 benefits/statutory chunk."""
    chunks = [
        {
            "text": "dental coverage summary",
            "source": "BC Bargaining Unit Health and Dental Benefits",
            "path": "03_resources/BC_Bargaining_Unit_Health_and_Dental_Benefits.md",
            "chunk_index": 0,
        }
    ]
    for i in range(1, 31):
        is_tier2 = i in (1, 2)
        chunks.append(
            {
                "text": f"unrelated clause {i}",
                "source": "Nexus Test and Off-Duty Conduct" if is_tier2 else "BCGEU 20th Main Agreement",
                "path": (
                    "04_jurisprudence/Nexus_Test_and_Off-Duty_Conduct.md"
                    if is_tier2
                    else "01_primary/BCGEU_20th_Main_Agreement.md"
                ),
                "chunk_index": i,
            }
        )

    q = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q[0, 0] = 1.0

    vecs = np.zeros((len(chunks), indexing.EMBED_DIM), dtype=np.float32)
    # Chunk 0 (Tier 3) is closest to query; chunks 1..30 descend in cosine similarity.
    for idx in range(len(chunks)):
        sim = 0.98 - idx * 0.01
        vecs[idx, 0] = sim
        vecs[idx, 1] = np.sqrt(1.0 - sim**2)

    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)
    monkeypatch.setattr(indexing, "embed_texts", lambda _texts: q.copy())

    results = indexing.search_index(index, chunks, "xyzzy", top_k=5)
    assert results[0] == chunks[0]


def test_normalize_bm25_token_folds_derivational_suffixes_safely():
    """Derivational suffix normalization matches practitioner/discipline variants without breaking plurals."""
    assert (
        indexing._normalize_bm25_token("chiropractic")
        == indexing._normalize_bm25_token("chiropractor")
        == indexing._normalize_bm25_token("chiropractors")
    )
    assert (
        indexing._normalize_bm25_token("naturopath")
        == indexing._normalize_bm25_token("naturopathic")
        == indexing._normalize_bm25_token("naturopathy")
    )
    assert (
        indexing._normalize_bm25_token("physiotherapy")
        == indexing._normalize_bm25_token("physiotherapist")
        == indexing._normalize_bm25_token("physiotherapists")
    )
    assert (
        indexing._normalize_bm25_token("podiatry")
        == indexing._normalize_bm25_token("podiatrist")
        == indexing._normalize_bm25_token("podiatrists")
    )
    assert (
        indexing._normalize_bm25_token("acupuncture")
        == indexing._normalize_bm25_token("acupuncturist")
    )
    # Plurals, labour nouns, and short legal tokens remain distinct
    assert indexing._normalize_bm25_token("contractor") == "contractor"
    assert indexing._normalize_bm25_token("contract") == "contract"
    assert indexing._normalize_bm25_token("employer") == "employer"
    assert indexing._normalize_bm25_token("employ") == "employ"
    assert indexing._normalize_bm25_token("labor") == "labor"
    assert indexing._normalize_bm25_token("laboratory") == "laboratory"
    assert indexing._normalize_bm25_token("motor") == "motor"
    assert indexing._normalize_bm25_token("motorist") == "motorist"
    assert indexing._normalize_bm25_token("disabilities") == "disabilities"
    assert indexing._normalize_bm25_token("benefits") == "benefits"
    assert indexing._normalize_bm25_token("s") == "s"
    assert indexing._normalize_bm25_token("21") == "21"
    assert indexing._normalize_bm25_token("10.8") == "10.8"


def test_bm25_search_matches_chiropractic_to_chiropractor_row():
    """Searching 'chiropractic' must surface the 'Chiropractor: $500/year/person' chunk in BM25."""
    texts = [
        "extended health plan reimbursed at 80% for the first $2,000 paid in a calendar year",
        "paramedical services chiropractor coverage is $500/year/person",
        "dental plan basic services 100% and major services 65%",
    ]
    bm25 = indexing._BM25Index(texts)
    hits = bm25.search("What are the BC Bargaining Unit Benefits for chiropractic?", top_k=3)
    assert hits[0] == 1


def test_stipp_alias_normalizes_for_bm25_and_dense_search(monkeypatch):
    """Queries spelled 'STIPP' must normalize to 'STIIP' for both BM25 and dense embedding search."""
    assert indexing._normalize_bm25_token("stipp") == indexing._normalize_bm25_token("stiip") == "stiip"
    assert indexing._normalize_query_aliases("How does STIPP top-up work?") == "How does STIIP top-up work?"
    assert indexing._normalize_query_aliases("stipp eligibility") == "STIIP eligibility"

    texts = [
        "Annual vacation leave entitlement increases by years of service.",
        "Short Term Illness and Injury Plan (STIIP) provides 75% pay up to six months.",
        "Dental plan covers 100% of basic services.",
    ]
    bm25 = indexing._BM25Index(texts)
    assert bm25.search("How does STIPP work?", top_k=3)[0] == 1

    import numpy as np

    vecs = np.zeros((3, indexing.EMBED_DIM), dtype=np.float32)
    vecs[0, 0] = 1.0
    vecs[1, 1] = 1.0
    vecs[2, 2] = 1.0
    chunks = [
        {"text": texts[0], "source": "Agreement", "path": "app/data/01_primary/BCGEU_20th_Main_Agreement.md"},
        {"text": texts[1], "source": "STIIP", "path": "app/data/03_resources/BC_Short_Term_Illness_and_Injury_Plan.md"},
        {"text": texts[2], "source": "Dental", "path": "app/data/03_resources/BC_Bargaining_Unit_Health_and_Dental_Benefits.md"},
    ]
    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)

    seen_queries: list[str] = []

    def _embed_capture(queries: list[str]) -> np.ndarray:
        seen_queries.extend(queries)
        q = np.zeros((len(queries), indexing.EMBED_DIM), dtype=np.float32)
        q[:, 1] = 1.0
        return q

    monkeypatch.setattr(indexing, "embed_texts", _embed_capture)
    results = indexing.search_index(index, chunks, "What is STIPP?", top_k=3)
    assert seen_queries == ["What is STIIP?"]
    assert results[0]["source"] == "STIIP"


def test_wfh_accommodation_sources_ingested_and_retrievable(monkeypatch):
    """Ingested WFH and accommodation docs must chunk, rank against competing docs, and resolve citations."""
    from pathlib import Path
    import numpy as np
    from services.llm import build_reference_links

    data_dir = Path(__file__).resolve().parent.parent / "data"
    resources_dir = data_dir / "03_resources"
    expected_files = [
        "BC_Flexible_Workplaces.md",
        "BC_Flexible_Work_Get_Started.md",
        "BC_Telework_Agreement_Submission_Guide.md",
        "BC_Flexible_Workplaces_Managers_Resources.md",
        "BC_Workplace_Accommodation_Information.md",
        "BC_Managers_Guide_Reasonable_Accommodation.md",
    ]
    chunks = []
    # Include competing Tier 1 Main Agreement chunks (which include Article 5.2 Telework)
    agreement_path = data_dir / "01_primary" / "BCGEU_20th_Main_Agreement.md"
    for idx, para in enumerate(p.strip() for p in agreement_path.read_text(encoding="utf-8").split("\n\n") if p.strip()):
        chunks.append({
            "text": para,
            "source": "BCGEU 20th Main Agreement",
            "path": "app/data/01_primary/BCGEU_20th_Main_Agreement.md",
            "chunk_index": idx,
        })

    for fname in expected_files:
        fpath = resources_dir / fname
        assert fpath.exists(), f"Missing ingested resource: {fpath}"
        text = fpath.read_text(encoding="utf-8")
        assert len(text.strip()) > 200, f"Ingested resource looks empty: {fname}"
        source_name = fname.removesuffix(".md").replace("_", " ")
        for idx, para in enumerate(p.strip() for p in text.split("\n\n") if p.strip()):
            chunks.append({
                "text": para,
                "source": source_name,
                "path": f"app/data/03_resources/{fname}",
                "chunk_index": idx,
            })

    assert "telework work from home" in indexing._normalize_query_aliases("What is the WFH accommodation process?").lower()

    # Deterministic embeddings so search_index exercises full RRF + tier weighting without network
    vecs = np.zeros((len(chunks), indexing.EMBED_DIM), dtype=np.float32)
    vecs[:, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", _make_embed_fn(vecs))
    index = indexing.build_index(chunks)
    q_vec = np.zeros((1, indexing.EMBED_DIM), dtype=np.float32)
    q_vec[:, 0] = 1.0
    monkeypatch.setattr(indexing, "embed_texts", lambda queries: np.repeat(q_vec, len(queries), axis=0))

    accom_results = indexing.search_index(index, chunks, "What is the WFH workplace accommodation process and medical documentation?", top_k=5)
    accom_paths = {r["path"] for r in accom_results}
    assert accom_paths & {
        "app/data/03_resources/BC_Workplace_Accommodation_Information.md",
        "app/data/03_resources/BC_Managers_Guide_Reasonable_Accommodation.md",
    }

    telework_results = indexing.search_index(index, chunks, "How do I submit a digital WFH telework agreement?", top_k=5)
    telework_paths = {r["path"] for r in telework_results}
    assert telework_paths & {
        "app/data/03_resources/BC_Flexible_Work_Get_Started.md",
        "app/data/03_resources/BC_Telework_Agreement_Submission_Guide.md",
    }

    import services.llm as llm_service

    public_docs_dir = Path(__file__).resolve().parent.parent / "public" / "docs"
    accom_doc = public_docs_dir / "BC_Workplace_Accommodation_Information.md"
    telework_doc = public_docs_dir / "BC_Telework_Agreement_Submission_Guide.md"
    assert accom_doc.exists() and telework_doc.exists()
    monkeypatch.setattr(llm_service, "PUBLIC_DOCS_DIR", public_docs_dir)
    monkeypatch.setattr(
        llm_service,
        "_source_path_map",
        {
            "BC Workplace Accommodation Information": accom_doc,
            "BC Telework Agreement Submission Guide": telework_doc,
        },
    )
    links = build_reference_links([
        {"source": "BC Workplace Accommodation Information", "text": "accommodation"},
        {"source": "BC Telework Agreement Submission Guide", "text": "telework"},
    ])
    joined_links = "\n".join(links)
    assert "/public/docs/BC_Workplace_Accommodation_Information.md" in joined_links
    assert "/public/docs/BC_Telework_Agreement_Submission_Guide.md" in joined_links



