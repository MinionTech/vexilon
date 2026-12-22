"""Evaluation harness for golden-question retrieval hit-rate benchmarks (#801)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

VALID_CATEGORIES = (
    "agreement",
    "section_ref",
    "defined_term",
    "statutory",
    "policy",
)


def load_golden_questions(path: Path) -> dict[str, Any]:
    """Load golden questions JSON payload from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def chunk_matches(
    chunk: dict[str, Any],
    expected_source: str,
    expected_terms: list[str],
) -> bool:
    """Return True when a retrieved chunk belongs to expected_source and contains all expected_terms."""
    if chunk.get("source") != expected_source:
        return False
    haystack = f"{chunk.get('header', '')}\n{chunk.get('text', '')}".lower()
    return all(term.lower() in haystack for term in expected_terms)


def find_oracle_matches(
    chunks: list[dict[str, Any]],
    expected_source: str,
    expected_terms: list[str],
) -> list[dict[str, Any]]:
    """Return all corpus chunks that satisfy expected_source and expected_terms."""
    return [
        chunk
        for chunk in chunks
        if chunk_matches(chunk, expected_source, expected_terms)
    ]


def evaluate_retrieval(
    questions: list[dict[str, Any]],
    search_fn: Callable[[str, int], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Run search_fn(query, 10) for each golden question and compute top-5 / top-10 hit rates."""
    total = len(questions)
    top5_hits = 0
    top10_hits = 0
    by_category: dict[str, dict[str, Any]] = {}
    misses: list[dict[str, Any]] = []

    for question in questions:
        cat = question["category"]
        cat_stats = by_category.setdefault(
            cat,
            {"total": 0, "top5_hits": 0, "top10_hits": 0},
        )
        cat_stats["total"] += 1

        results = search_fn(question["query"], 10)
        expected_source = question["expected_source"]
        expected_terms = question["expected_terms"]

        hit_top5 = any(
            chunk_matches(chunk, expected_source, expected_terms)
            for chunk in results[:5]
        )
        hit_top10 = hit_top5 or any(
            chunk_matches(chunk, expected_source, expected_terms)
            for chunk in results[5:10]
        )

        if hit_top5:
            top5_hits += 1
            cat_stats["top5_hits"] += 1
        if hit_top10:
            top10_hits += 1
            cat_stats["top10_hits"] += 1
        if not hit_top10:
            misses.append(
                {
                    "id": question["id"],
                    "category": cat,
                    "query": question["query"],
                    "expected_source": expected_source,
                    "top_sources": [c.get("source", "") for c in results[:5]],
                }
            )

    for cat_stats in by_category.values():
        cat_total = cat_stats["total"]
        cat_stats["top5_hit_rate"] = cat_stats["top5_hits"] / cat_total if cat_total else 0.0
        cat_stats["top10_hit_rate"] = cat_stats["top10_hits"] / cat_total if cat_total else 0.0

    return {
        "total": total,
        "top5_hits": top5_hits,
        "top10_hits": top10_hits,
        "top5_hit_rate": top5_hits / total if total else 0.0,
        "top10_hit_rate": top10_hits / total if total else 0.0,
        "by_category": by_category,
        "misses": misses,
    }


# ─── Paraphrase-variant provision recall (#972) ─────────────────────────────


def _collapse_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def oracle_matches_chunk(chunk: dict[str, Any], oracle: dict[str, Any]) -> bool:
    """True when chunk comes from the oracle's source and satisfies any of its term groups.

    Matching ignores case and whitespace so line-wrapped agreement text still matches.
    """
    if chunk.get("source") != oracle["source"]:
        return False
    haystack = _collapse_ws(f"{chunk.get('header') or ''}\n{chunk.get('text', '')}")
    return any(
        all(_collapse_ws(term) in haystack for term in group)
        for group in oracle["match_any"]
    )


def expand_retrieval_cases(prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One retrieval case per original query and per paraphrase variant of prompts with oracles.

    The original query expects every oracle; a variant expects the labels it names
    (all oracles when it names none).
    """
    cases: list[dict[str, Any]] = []
    for prompt in prompts:
        oracles = prompt.get("retrieval_oracles") or []
        if not oracles:
            continue
        by_label = {o["label"]: o for o in oracles}
        cases.append(
            {
                "prompt_id": prompt["id"],
                "variant": 0,
                "query": prompt["query"],
                "oracles": oracles,
            }
        )
        for v_idx, variant in enumerate(prompt.get("paraphrase_variants") or [], start=1):
            labels = variant.get("retrieval_oracles") or list(by_label)
            cases.append(
                {
                    "prompt_id": prompt["id"],
                    "variant": v_idx,
                    "query": variant["query"],
                    "oracles": [by_label[label] for label in labels],
                }
            )
    return cases


def evaluate_variant_retrieval(
    prompts: list[dict[str, Any]],
    retrieve_fn: Callable[[str], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Measure provision recall in the assembled answer context across original and paraphrased queries.

    retrieve_fn(query) must return the chunks the model would actually receive.
    Recall counts (case, oracle) pairs: a provision found in one phrasing and
    missed in another counts once each, so wording sensitivity shows up directly.
    """
    cases = expand_retrieval_cases(prompts)
    totals = {"original": [0, 0], "variant": [0, 0]}
    by_provision: dict[str, dict[str, int]] = {}
    misses: list[dict[str, Any]] = []

    for case in cases:
        context = retrieve_fn(case["query"])
        kind = "original" if case["variant"] == 0 else "variant"
        missed_labels: list[str] = []
        for oracle in case["oracles"]:
            hit = any(oracle_matches_chunk(chunk, oracle) for chunk in context)
            key = f"{case['prompt_id']}::{oracle['label']}"
            stats = by_provision.setdefault(key, {"hits": 0, "total": 0})
            stats["total"] += 1
            totals[kind][1] += 1
            if hit:
                stats["hits"] += 1
                totals[kind][0] += 1
            else:
                missed_labels.append(oracle["label"])
        if missed_labels:
            misses.append(
                {
                    "prompt_id": case["prompt_id"],
                    "variant": case["variant"],
                    "query": case["query"],
                    "missing": missed_labels,
                }
            )

    def _rate(hits: int, total: int) -> float:
        return hits / total if total else 0.0

    all_hits = totals["original"][0] + totals["variant"][0]
    all_total = totals["original"][1] + totals["variant"][1]
    return {
        "cases": len(cases),
        "checks": all_total,
        "hits": all_hits,
        "recall": _rate(all_hits, all_total),
        "original_recall": _rate(*totals["original"]),
        "variant_recall": _rate(*totals["variant"]),
        "original_checks": totals["original"][1],
        "variant_checks": totals["variant"][1],
        "by_provision": by_provision,
        "misses": misses,
    }
