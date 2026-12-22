"""Unit tests for the golden-question retrieval evaluation harness (#801)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieval_eval import (
    VALID_CATEGORIES,
    chunk_matches,
    evaluate_retrieval,
    load_golden_questions,
)

GOLDEN_PATH = Path(__file__).resolve().parent / "integration" / "golden_questions.json"


def test_golden_questions_schema_and_minimum_count():
    payload = load_golden_questions(GOLDEN_PATH)
    baseline = payload["baseline"]
    questions = payload["questions"]

    assert len(questions) >= 30
    assert 0.0 <= baseline["top5_hit_rate"] <= baseline["top10_hit_rate"] <= 1.0
    assert baseline["total"] == len(questions)

    seen_ids: set[str] = set()
    for q in questions:
        assert q["id"] not in seen_ids
        seen_ids.add(q["id"])
        assert q["category"] in VALID_CATEGORIES
        assert isinstance(q["query"], str) and q["query"].strip()
        assert isinstance(q["expected_source"], str) and q["expected_source"].strip()
        assert isinstance(q["expected_terms"], list) and q["expected_terms"]
        assert all(isinstance(t, str) and t.strip() for t in q["expected_terms"])


def test_chunk_matches_requires_exact_source_and_all_terms():
    chunk = {
        "source": "BCGEU 20th Main Agreement",
        "header": "10.8 RIGHT TO HAVE STEWARD PRESENT",
        "text": "An employee shall have the right to have their steward present.",
    }
    assert chunk_matches(chunk, "BCGEU 20th Main Agreement", ["10.8", "steward"])
    assert not chunk_matches(chunk, "BC Labour Relations Code", ["10.8", "steward"])
    assert not chunk_matches(chunk, "BCGEU 20th Main Agreement", ["10.8", "missing"])


def test_evaluate_retrieval_computes_top5_top10_and_categories():
    questions = [
        {
            "id": "q1",
            "category": "section_ref",
            "query": "Article 10.8",
            "expected_source": "Doc A",
            "expected_terms": ["10.8"],
        },
        {
            "id": "q2",
            "category": "section_ref",
            "query": "s. 21",
            "expected_source": "Doc B",
            "expected_terms": ["21"],
        },
        {
            "id": "q3",
            "category": "defined_term",
            "query": "Nexus test",
            "expected_source": "Doc C",
            "expected_terms": ["Millhaven"],
        },
    ]

    def fake_search(query: str, _top_k: int) -> list[dict]:
        filler = [{"source": "Other", "header": "", "text": "filler"} for _ in range(6)]
        if "10.8" in query:
            # Hit in top 5
            return [{"source": "Doc A", "header": "10.8", "text": "steward"}] + filler
        if "21" in query:
            # Hit only at rank 7 (top 10, not top 5)
            return filler + [{"source": "Doc B", "header": "21", "text": "duties"}]
        # Complete miss
        return filler

    report = evaluate_retrieval(questions, fake_search)
    assert report["total"] == 3
    assert report["top5_hits"] == 1
    assert report["top10_hits"] == 2
    assert report["top5_hit_rate"] == 1 / 3
    assert report["top10_hit_rate"] == 2 / 3
    assert report["by_category"]["section_ref"]["top5_hits"] == 1
    assert report["by_category"]["section_ref"]["top10_hits"] == 2
    assert report["by_category"]["defined_term"]["top10_hits"] == 0
    assert len(report["misses"]) == 1
    assert report["misses"][0]["id"] == "q3"


# ─── Paraphrase-variant provision recall (#972) ─────────────────────────────

from retrieval_eval import (  # noqa: E402
    evaluate_variant_retrieval,
    expand_retrieval_cases,
    oracle_matches_chunk,
)

_ORACLE_E = {
    "label": "Clause 12.1(e)",
    "source": "BCGEU 20th Main Agreement",
    "match_any": [["ineligible for transfer or demotion from one geographic location"]],
}
_ORACLE_29 = {
    "label": "Article 29",
    "source": "BCGEU 20th Main Agreement",
    "match_any": [["ARTICLE 29 - MINISTRY JOINT COMMITTEE"], ["29.4", "substantial re-organization"]],
}
_CHUNK_E = {
    "source": "BCGEU 20th Main Agreement",
    "header": "ARTICLE 12 - SERVICE CAREER POLICY > 12.1 Postings",
    "text": "(e) On posted competitions, an employee is ineligible for transfer or demotion from one geographic\nlocation to another within two years at the previous location.",
}
_CHUNK_29 = {
    "source": "BCGEU 20th Main Agreement",
    "header": "ARTICLE 29 - MINISTRY JOINT COMMITTEE > 29.1 Establishment of Joint Committee",
    "text": "There shall be established for each ministry, at least one joint committee.",
}


def test_oracle_matches_chunk_ignores_line_wraps_and_checks_source():
    assert oracle_matches_chunk(_CHUNK_E, _ORACLE_E)
    assert oracle_matches_chunk(_CHUNK_29, _ORACLE_29)
    assert not oracle_matches_chunk({**_CHUNK_E, "source": "BCGEU Steward Resources"}, _ORACLE_E)
    assert not oracle_matches_chunk(_CHUNK_29, _ORACLE_E)
    # Second term group matches only when all of its terms are present.
    partial = {"source": "BCGEU 20th Main Agreement", "header": "", "text": "29.4 Responsibilities"}
    assert not oracle_matches_chunk(partial, _ORACLE_29)
    assert oracle_matches_chunk({**partial, "text": "29.4 ... any substantial re-organization"}, _ORACLE_29)


def test_expand_retrieval_cases_scopes_variant_oracles():
    prompts = [
        {"id": "no_oracles", "query": "q0"},
        {
            "id": "p",
            "query": "original",
            "retrieval_oracles": [_ORACLE_E, _ORACLE_29],
            "paraphrase_variants": [
                {"query": "v1", "retrieval_oracles": ["Article 29"]},
                {"query": "v2"},
            ],
        },
    ]
    cases = expand_retrieval_cases(prompts)
    assert [(c["variant"], c["query"]) for c in cases] == [(0, "original"), (1, "v1"), (2, "v2")]
    assert [o["label"] for o in cases[0]["oracles"]] == ["Clause 12.1(e)", "Article 29"]
    assert [o["label"] for o in cases[1]["oracles"]] == ["Article 29"]
    assert [o["label"] for o in cases[2]["oracles"]] == ["Clause 12.1(e)", "Article 29"]


def test_evaluate_variant_retrieval_separates_original_and_paraphrase_recall():
    prompts = [
        {
            "id": "p",
            "query": "exact wording",
            "retrieval_oracles": [_ORACLE_E, _ORACLE_29],
            "paraphrase_variants": [{"query": "natural wording"}],
        }
    ]
    contexts = {"exact wording": [_CHUNK_E, _CHUNK_29], "natural wording": [_CHUNK_29]}
    report = evaluate_variant_retrieval(prompts, lambda q: contexts[q])

    assert report["cases"] == 2
    assert (report["hits"], report["checks"]) == (3, 4)
    assert report["original_recall"] == 1.0
    assert report["variant_recall"] == 0.5
    assert report["by_provision"]["p::Clause 12.1(e)"] == {"hits": 1, "total": 2}
    assert report["misses"] == [
        {"prompt_id": "p", "variant": 1, "query": "natural wording", "missing": ["Clause 12.1(e)"]}
    ]


def test_suite_variant_cases_are_wired_into_retrieval_eval():
    """The live suite's paraphrase variants are the same set the offline recall check runs."""
    import json

    suite = json.loads((Path(__file__).resolve().parent / "integration" / "suitability_prompts.json").read_text())
    cases = expand_retrieval_cases(suite["prompts"])
    s52 = [c for c in cases if c["prompt_id"] == "s52_relocation_remote_location_article_29"]
    assert len(s52) >= 6
    assert len({c["prompt_id"] for c in cases}) >= 5
    assert sum(1 for c in cases if c["variant"] > 0) >= 15
