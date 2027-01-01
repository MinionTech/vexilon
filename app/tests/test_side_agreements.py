"""Memorandums and letters of agreement published apart from the Main Agreement (#955)."""

import re
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest

import indexing
import main as app
from services import llm as llm_service

APP = Path(__file__).resolve().parents[1]
FILES = sorted(p for p in (APP / "data" / "01_primary").glob("BCGEU_20th_[ML]OA_*.md") if ".integrity" not in p.name)
PATHS = {indexing._get_source_name(p.stem): p for p in FILES}
ALL_PATHS = {indexing._get_source_name(p.stem): p for p in (APP / "data").rglob("*.md") if ".integrity" not in p.name}
BREAKS = "BCGEU 20th MOA Screen Breaks Kamloops MSDPR Offices"
STATUTE = {"text": "statute excerpt", "source": "Employment Standards Act"}


@pytest.fixture(autouse=True)
def paths(monkeypatch):
    monkeypatch.setattr(app, "_source_path_map", ALL_PATHS, raising=False)


def test_all_fifteen_are_recognised_by_name():
    assert len(FILES) == 15
    assert all(llm_service._SIDE_AGREEMENT_RE.match(source) for source in PATHS)
    assert not llm_service._SIDE_AGREEMENT_RE.match("BCGEU 20th Main Agreement")


def test_a_found_one_is_sent_whole_once_in_its_place():
    excerpts = [{"text": "two additional 10-minute rest breaks", "source": BREAKS}, STATUTE, {"text": "other part", "source": BREAKS}]
    sent = llm_service.with_whole_side_agreements(excerpts)
    assert [s["source"] for s in sent] == [BREAKS, "Employment Standards Act"]
    assert sent[0]["text"] == PATHS[BREAKS].read_text(encoding="utf-8").strip()
    # Who it covers is in another paragraph than the breaks.
    assert "478 St. Paul Street, Kamloops" in sent[0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("enabled", "selected"), [(True, True), (True, False), (False, False)])
async def test_it_reaches_the_answer(monkeypatch, enabled, selected):
    found = [{"text": "two additional 10-minute rest breaks", "source": BREAKS}, STATUTE]
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", selected)
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(app, "search_index_batch", lambda i, c, queries, k: [[dict(f) for f in found] for _ in queries])
    _, context, _ = await llm_service.get_rag_context("Do I get screen breaks?", [])
    assert ("No other employees, positions or locations" in context) == enabled
    assert context.endswith("statute excerpt")


WILDFIRE = "BCGEU 20th MOA Wildfire Fire Crew Leader Appointments"
ONE_WEEK = "Offers will be accepted or declined in writing within one week of the offer being made"
MISMATCH = "quoted text does not match the cited article/section in retrieved context"


@pytest.mark.parametrize(("citation", "reason"), [
    (f"[{WILDFIRE}]", None),
    (f"[{WILDFIRE}, Item 3]", None),
    ("[BCGEU 20th Main Agreement, 31.4]", MISMATCH),  # its text mentions Clause 31.4
    (f"[{BREAKS}, Clause 31.4]", MISMATCH),
    ("", "missing article/section citation alongside quote"),
])
def test_a_draft_quote_must_name_the_side_agreement(citation, reason):
    found = [{"text": "one week", "source": WILDFIRE}, {"text": "breaks", "source": BREAKS}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    excerpts = llm_service._parse_context_excerpts(context)
    assert llm_service._evaluate_claim_grounding(f'It says "{ONE_WEEK}" {citation}.', "", excerpts) == reason


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_word_is_in_the_signed_pdf(path):
    def words(text):
        return Counter(re.findall(r"[a-z0-9]+", re.sub(r"(?<=\w)-\s*(?=\w)", "", text.lower())))

    with pymupdf.open(APP / "public" / "docs" / f"{path.stem}.pdf") as pdf:
        signed = words("\n".join(page.get_text() for page in pdf))
    text = path.read_text(encoding="utf-8")
    body = text.split("\n", 3)[3].replace("Classification Referee: Formal: Vicki", "Vicki")
    assert not words(body) - signed


def test_the_model_is_told_to_say_who_one_covers():
    assert "Before using one, say who it covers" in llm_service.get_system_prompt()


def test_arbitrator_groups_are_not_mixed_up():
    """The PDF prints them in two columns, and a Group 1 arbitrator has different rules."""
    text = PATHS["BCGEU 20th MOA Agreed List of Arbitrators"].read_text(encoding="utf-8")
    rows = re.findall(r"^\| (.*?) \| (.+?) \|$", text, re.MULTILINE)[1:]
    assert [one for one, _ in rows if one] == [
        "Vince Ready", "Chris Sullivan", "Jim Dorsey", "Corinn Bell", "Judi Korbin", "Ken Saunders", "Michael Fleming",
        "Marli Rusen",
    ]
    assert len(rows) == 13 and rows[-1] == ("", "Jessica Gregory")
