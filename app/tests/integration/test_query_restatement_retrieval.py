"""Integration regression: restated queries only add to the retrieved context (#972).

Since heading-aligned chunks (#1010), no recorded case has a provision that the natural
wording misses and a restatement finds; #1014 tracks recording one.

The restatements below are the production model's recorded replies (google/gemma-4-31B-it
via the HF router, temperature 0) to the restatement prompt in services.llm. Recording
them keeps this test deterministic and offline while exercising the real index.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import indexing
import main as app
from services import llm as llm_service

MAIN_AGREEMENT = "BCGEU 20th Main Agreement"
CLAUSE_12_1_E = "ineligible for transfer or demotion from one geographic location"

CASES = [
    pytest.param(
        "Can the employer block me from transferring to a job in a different city because "
        "I haven't been at my current location for two years?",
        [
            "Employee transfer eligibility and minimum tenure requirements.",
            "Employer discretion regarding geographic transfers.",
            "Minimum service requirements for internal job postings.",
        ],
        CLAUSE_12_1_E,
        id="s52-v3-two-year-transfer-rule",
    ),
    pytest.param(
        "My manager told me I'm stuck at the location I was hired into for two years before "
        "I can move to another city. Where does the agreement say that, if anywhere?",
        [
            "Employee transfer and relocation restrictions.",
            "Minimum tenure requirements for geographic transfer.",
            "Employee mobility and posting restrictions.",
        ],
        CLAUSE_12_1_E,
        id="s52-v2-stuck-at-hire-location",
    ),
    # s04-v1 (clause 10.8, "right to have steward present") was a case here until
    # heading-aligned chunks (#1010): its natural wording now reaches 10.8 unrestated, so
    # the case no longer shows restatement recovering it. s04 v2 and v3 still miss (#1011).
]


def _has(snippets: list[dict], phrase: str) -> bool:
    needle = " ".join(phrase.split()).lower()
    return any(
        c.get("source") == MAIN_AGREEMENT and needle in " ".join(c.get("text", "").split()).lower()
        for c in snippets
    )


async def _context(monkeypatch, loaded_corpus, query: str, restated: list[str], restater=None) -> list[dict]:
    index, chunks = loaded_corpus
    monkeypatch.setattr(app, "_index", index)
    monkeypatch.setattr(app, "_chunks", chunks)
    searched = []

    def recording_search(index, chunks, queries, *args, **kwargs):
        searched.extend(queries)
        return indexing.search_index_batch(index, chunks, queries, *args, **kwargs)

    monkeypatch.setattr(app, "search_index_batch", recording_search)
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    monkeypatch.setattr(llm_service, "restate_query", restater or AsyncMock(return_value=restated))
    _queries, _ctx, snippets = await llm_service.get_rag_context(query, [])
    _context.searched = searched
    return snippets


@pytest.mark.asyncio
@pytest.mark.parametrize(("query", "restated", "phrase"), CASES)
async def test_restated_context_only_appends(monkeypatch, loaded_corpus, query, restated, phrase):
    """Restatement keeps the original context first, in order, and adds at most its cap.

    These s52 wordings missed Clause 12.1(e) until heading-aligned chunks (#1010); the
    natural wording now finds it, so no case here shows restatement recovering a
    provision. #1014 tracks recording one.
    """
    without = await _context(monkeypatch, loaded_corpus, query, [])
    restater = AsyncMock(return_value=restated)
    with_restatement = await _context(monkeypatch, loaded_corpus, query, restated, restater)

    # The restatement path ran and its queries reached retrieval.
    restater.assert_awaited()
    assert set(restated) <= set(_context.searched), _context.searched

    assert _has(with_restatement, phrase)
    # Restatement only appends: the original context is preserved in order.
    assert [c["text"] for c in with_restatement[: len(without)]] == [c["text"] for c in without]
    side = [c for c in with_restatement if indexing.is_side_agreement(c["source"])]
    others = [c for c in without if not indexing.is_side_agreement(c["source"])]
    assert len(side) <= indexing.MAX_SIDE_AGREEMENT_RESULTS
    assert len(with_restatement) - len(side) <= len(others) + llm_service._MAX_RESTATED_SNIPPETS


@pytest.mark.asyncio
@pytest.mark.parametrize(("query", "restated", "phrase"), CASES)
async def test_natural_wording_finds_clause_12_1_e(monkeypatch, loaded_corpus, query, restated, phrase):
    """#1010: with chunks that start at headings, these wordings reach 12.1(e) unrestated."""
    assert _has(await _context(monkeypatch, loaded_corpus, query, []), phrase)
