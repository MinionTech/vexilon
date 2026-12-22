"""Integration regression: restated queries surface provisions natural wording missed (#972).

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
CLAUSE_10_8 = "right to have steward present"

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
    pytest.param(
        "My supervisor called me into a meeting that might lead to discipline. "
        "Am I allowed to bring a union rep?",
        [
            "Right to union representation during investigatory interviews.",
            "Union representation during disciplinary meetings.",
        ],
        CLAUSE_10_8,
        id="s04-v1-union-rep-at-discipline-meeting",
    ),
]


@pytest.fixture(scope="module")
def real_corpus():
    index, chunks = indexing.load_precomputed_index()
    if index is None or not chunks:
        pytest.fail("Precomputed FAISS index and chunks must be available")
    return index, chunks


def _has(snippets: list[dict], phrase: str) -> bool:
    needle = " ".join(phrase.split()).lower()
    return any(
        c.get("source") == MAIN_AGREEMENT and needle in " ".join(c.get("text", "").split()).lower()
        for c in snippets
    )


async def _context(monkeypatch, real_corpus, query: str, restated: list[str]) -> list[dict]:
    index, chunks = real_corpus
    monkeypatch.setattr(app, "_index", index)
    monkeypatch.setattr(app, "_chunks", chunks)
    monkeypatch.setattr(app, "search_index_batch", indexing.search_index_batch)
    monkeypatch.setattr(llm_service, "IS_DEV", False)
    monkeypatch.setattr(llm_service, "restate_query", AsyncMock(return_value=restated))
    _queries, _ctx, snippets = await llm_service.get_rag_context(query, [])
    return snippets


@pytest.mark.asyncio
@pytest.mark.parametrize(("query", "restated", "phrase"), CASES)
async def test_restatement_surfaces_provision_natural_wording_missed(monkeypatch, real_corpus, query, restated, phrase):
    without = await _context(monkeypatch, real_corpus, query, [])
    with_restatement = await _context(monkeypatch, real_corpus, query, restated)

    assert not _has(without, phrase), "fixture no longer reproduces the original miss; pick a harder case"
    assert _has(with_restatement, phrase)
    # Restatement only appends: the original context is preserved in order.
    assert [c["text"] for c in with_restatement[: len(without)]] == [c["text"] for c in without]
    assert len(with_restatement) <= len(without) + llm_service._MAX_RESTATED_SNIPPETS
