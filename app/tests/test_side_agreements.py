"""Memorandums and letters of agreement published apart from the Main Agreement (#955)."""

import json
import re
import zlib
from collections import Counter
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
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
    assert "two additional 10-minute rest breaks" in context
    assert ("No other employees, positions or locations" in context) == enabled
    header = next(line for line in context.splitlines() if f"SOURCE: {BREAKS}" in line)
    assert ("COMPLETE DOCUMENT, not a search excerpt" in header) == enabled
    # After what the search found elsewhere, so that it never takes the place of another result.
    assert context.index("statute excerpt") < context.index("two additional 10-minute rest breaks")


def test_missing_or_non_markdown_path_keeps_excerpt(monkeypatch, tmp_path):
    excerpt = {"text": "two additional 10-minute rest breaks", "source": BREAKS}
    monkeypatch.setattr(app, "_source_path_map", {}, raising=False)
    assert llm_service.with_whole_side_agreements([excerpt]) == [excerpt]

    pdf_path = tmp_path / "breaks.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(app, "_source_path_map", {BREAKS: pdf_path}, raising=False)
    assert llm_service.with_whole_side_agreements([excerpt]) == [excerpt]

    bad_utf8 = tmp_path / "breaks.md"
    bad_utf8.write_bytes(b"\xff\xfe")
    monkeypatch.setattr(app, "_source_path_map", {BREAKS: bad_utf8}, raising=False)
    assert llm_service.with_whole_side_agreements([excerpt]) == [excerpt]


def test_whole_side_agreement_uses_complete_document_header():
    found = [{"text": "## Who is covered\nbreaks", "source": BREAKS, "header": "SCREEN BREAKS", "page": 1}]
    assert "Headings in this excerpt:" in llm_service.format_rag_context(found)
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    header = context.split("\n", 1)[0]
    assert "COMPLETE DOCUMENT, not a search excerpt" in header
    assert "Headings in this excerpt:" not in header


WILDFIRE = "BCGEU 20th MOA Wildfire Fire Crew Leader Appointments"
ONE_WEEK = "Offers will be accepted or declined in writing within one week of the offer being made"
ITEM_4 = "offers will be made in the subsequent two years"
MISMATCH = "quoted text does not match the cited article/section in retrieved context"
CONFLICT = "conflicting article/section citations bound to quote"
MISSING = "missing article/section citation alongside quote"


@pytest.mark.parametrize(("citation", "reason"), [
    (f"[{WILDFIRE}]", None),
    (f"[{WILDFIRE}, Item 3]", None),
    ("[BCGEU 20th Main Agreement, 31.4]", MISMATCH),  # its text mentions Clause 31.4
    (f"[{BREAKS}, Clause 31.4]", MISMATCH),
    ("", MISSING),
])
def test_a_draft_quote_must_name_the_side_agreement(citation, reason):
    found = [{"text": "one week", "source": WILDFIRE}, {"text": "breaks", "source": BREAKS}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    excerpts = llm_service._parse_context_excerpts(context)
    assert llm_service._evaluate_claim_grounding(f'It says "{ONE_WEEK}" {citation}.', "", excerpts) == reason


def test_main_agreement_quote_cannot_cite_a_side_agreement():
    main_text = "The employer shall reply at Step 2 within 21 days of receiving the grievance."
    excerpts = [
        (llm_service._normalize_for_quote_match(main_text), {"8.5"}),
        (llm_service._normalize_for_quote_match("two additional 10-minute rest breaks"), {BREAKS.lower()}),
    ]
    assert llm_service._evaluate_claim_grounding(
        f'It says "{main_text}" [{BREAKS}, Clause 8.5].', "", excerpts
    ) == MISMATCH
    assert llm_service._evaluate_claim_grounding(
        f'It says "{main_text}" [BCGEU 20th MOA Unknown Agreement, Clause 8.5].', "", excerpts
    ) == MISMATCH


def test_prose_side_agreement_name_survives_ordinary_parenthetical_and_blockquote_label():
    exclusion = "BCGEU 20th MOA Exclusion Review Committee"
    found = [{"text": "one week", "source": WILDFIRE}, {"text": "joint committee", "source": exclusion}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    excerpts = llm_service._parse_context_excerpts(context)
    assert llm_service._evaluate_claim_grounding(
        f'{WILDFIRE} states "{ONE_WEEK}" (for eligible employees).', "", excerpts
    ) is None
    assert llm_service._evaluate_claim_grounding(
        f"{exclusion} explains this rule:",
        "> (a) The Parties agree to establish a joint committee to review all positions",
        excerpts,
    ) is None


def test_a_main_agreement_citation_applies_only_to_its_own_quote():
    def sides(support):
        bindings = llm_service._extract_quote_bindings(f"{WILDFIRE} states:", support, {WILDFIRE.lower()})
        return [side for _, _, _, side in bindings]

    main = "[BCGEU 20th Main Agreement]"
    assert sides(f'> "{ONE_WEEK}" and "another quoted passage" {main}') == [[WILDFIRE.lower()], []]
    assert sides(f'> "another quoted passage" {main} and "{ONE_WEEK}"') == [[], [WILDFIRE.lower()]]
    assert sides(f'> The Main Agreement says "{ONE_WEEK}"') == [[]]
    assert sides("> Employees keep their rights under the Main Agreement while appointed") == [[WILDFIRE.lower()]]


@pytest.mark.parametrize(("claim", "support", "reason"), [
    # A clause number the side agreement does not contain.
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Clause 99.9].', "", MISMATCH),
    # Attributed to the Main Agreement under the block quote.
    (f"{WILDFIRE} states:", f"> {ONE_WEEK}\n— BCGEU 20th Main Agreement", MISSING),
    (f"{WILDFIRE} states:", f"> {ONE_WEEK} [BCGEU 20th Main Agreement]", MISSING),
    (f"{WILDFIRE} states:", f"> {ONE_WEEK} (BCGEU 20th Main Agreement)", MISSING),
    # The Main Agreement is mentioned, not cited.
    (f'{WILDFIRE} states "{ONE_WEEK}" (consistent with the Main Agreement).', "", None),
    (f"{WILDFIRE} states:", f'> Unlike the Main Agreement, "{ONE_WEEK}"', None),
    (f'It says "{ONE_WEEK}" (see also {WILDFIRE}).', "", None),
    (f'It says "{ONE_WEEK}" (as per the {WILDFIRE}).', "", None),
    (f'It says "{ONE_WEEK}" (unlike {WILDFIRE}).', "", MISSING),
    # The item number beside the quote, the agreement's name below it.
    ("It states:", f'> "{ONE_WEEK}" [Clause 3]\n— {WILDFIRE}', None),
    ("It states:", f'> "{ONE_WEEK}" [Clause 99.9]\n— {WILDFIRE}', MISMATCH),
    # In item 3, not item 2. Item 5 only mentions the Main Agreement's Clause 31.4.
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Clause 3].', "", None),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Clause 2].', "", MISMATCH),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Clause 4].', "", MISMATCH),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Clause 31.4].', "", MISMATCH),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Appendix Z].', "", MISMATCH),
    (f'It says "... {ONE_WEEK}" [{WILDFIRE}, Clause 3].', "", None),
    (f'It says "... {ONE_WEEK}" [{WILDFIRE}, Clause 2].', "", MISMATCH),
    (f"{WILDFIRE} states:", f'> "{ONE_WEEK}" [Clause 99.9]\n— {WILDFIRE}', MISMATCH),
    (f'The {WILDFIRE}, made under Clause 31.4, states "{ONE_WEEK}".', "", None),
    (f"The {WILDFIRE}, made under Clause 31.4, states:", f'> "{ONE_WEEK}"\n— {WILDFIRE}', None),
    (f"The {WILDFIRE}, made under Clause 31.4, states:", f"> {ONE_WEEK}\n— {WILDFIRE}", None),
    (f"The {WILDFIRE}, made under Clause 31.4, states:", f'> "{ONE_WEEK}" [{WILDFIRE}, Clause 3]', None),
    (f"The {WILDFIRE}, made under Clause 31.4, states:", f'> "{ONE_WEEK}" [{WILDFIRE}, Clause 2]', MISMATCH),
    (f"They have one week [{WILDFIRE}, Clause 99.9].", f'> "{ONE_WEEK}"\n— {WILDFIRE}', MISMATCH),
    (f"Clause 99.9 of the {WILDFIRE} states:", f'> "{ONE_WEEK}"\n— {WILDFIRE}', MISMATCH),
    (f'Clause 99.9 of the {WILDFIRE} states "{ONE_WEEK}".', "", MISMATCH),
    ("They have one week [BCGEU 20th Main Agreement, 31.4].", f'> "{ONE_WEEK}"\n— {WILDFIRE}', MISMATCH),
    (f"The {WILDFIRE} states [Clause 99.9]:", f'> "{ONE_WEEK}"\n— {WILDFIRE}', MISMATCH),
    (f"The {WILDFIRE}, Clause 99.9, states:", f'> "{ONE_WEEK}"\n— {WILDFIRE}', MISMATCH),
    (f'The {WILDFIRE}, Clause 99.9, states "{ONE_WEEK}".', "", MISMATCH),
    (f'The {WILDFIRE}, made under Clause 31.4, states "{ONE_WEEK}" [Clause 31.4].', "", MISMATCH),
    (f'Made under Clause 99.9 of the {WILDFIRE}, it states "{ONE_WEEK}".', "", MISMATCH),
    ("It states:", f'> The {WILDFIRE}, made under Clause 31.4, states "{ONE_WEEK}".', None),
    (f"The {WILDFIRE} was made under Clause 31.4.", f'> "{ONE_WEEK}"\n— {WILDFIRE}', None),
    (f"The {WILDFIRE} was made under Clause 31.4.", f'> "{ONE_WEEK}"\n— {WILDFIRE}, Clause 99.9', MISMATCH),
    ("It states:", f'> "{ONE_WEEK}"\n— {WILDFIRE}, made under Clause 31.4', None),
    ("It states:", f'> "{ONE_WEEK}"\n— {WILDFIRE}, Clause 31.4', MISMATCH),
    ("It states:", f'> The {WILDFIRE}, Clause 99.9, states "{ONE_WEEK}".', MISMATCH),
    (f'The {WILDFIRE}, made under Clause 31.4 of the Main Agreement, states "{ONE_WEEK}".', "", MISMATCH),
    (f'Beside Clause 31.4, the {WILDFIRE} states "{ONE_WEEK}".', "", None),
    # It starts in item 3 and goes on in item 4.
    (f'It says "{ONE_WEEK} ... {ITEM_4}" [{WILDFIRE}, Clause 3].', "", MISMATCH),
    (f'It says "{ONE_WEEK} ... {ITEM_4}" [{WILDFIRE}].', "", None),
    (f'It says "s ... {ITEM_4}" [{WILDFIRE}, Clause 3].', "", MISMATCH),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Item 2].', "", MISMATCH),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, paragraph 3].', "", None),
    (f'The {WILDFIRE}, Item 2, states "{ONE_WEEK}".', "", MISMATCH),
    # The name is apart from the item number.
    *[case for number, reason in ((2, MISMATCH), (99, MISMATCH), (3, None)) for case in (
        ("It states:", f'> "{ONE_WEEK}" [Item {number}]\n— {WILDFIRE}', reason),
        ("It states:", f"> {ONE_WEEK} (Item {number})\n— {WILDFIRE}", reason),
        (f'The {WILDFIRE} states "{ONE_WEEK}" [Item {number}].', "", reason),
        (f'The {WILDFIRE} states "{ONE_WEEK}" (paragraph {number}) for everyone.', "", reason),
    )],
    (f'It says "Offers will be accepted ... within one week of the offer" [{WILDFIRE}, Clause 3].', "", None),
    # The sentence before the quote's own is about the Main Agreement.
    ("It states:", f'> The Main Agreement is a separate document. The {WILDFIRE} states "{ONE_WEEK}"\n— {WILDFIRE}', None),
    (f"{WILDFIRE} states:", f'> The Main Agreement covers this. It says "{ONE_WEEK}"', MISSING),
    # Both agreements are cited for one quote.
    ("It states:", f"> {ONE_WEEK} [BCGEU 20th Main Agreement]\n— {WILDFIRE}", CONFLICT),
    ("It states:", f'> "{ONE_WEEK}" [Clause 3] and "within one week of the offer" [Clause 3]\n— {WILDFIRE}', None),
    (f"{WILDFIRE} states:", f"> {ONE_WEEK}\n— consistent with the Main Agreement", None),
    ("It states:", f"> {ONE_WEEK}\n— {WILDFIRE} (consistent with the Main Agreement)", None),
    # One name covers every quote in its sentence, until something else is cited.
    (f'{WILDFIRE} states "{ONE_WEEK}" and "within one week of the offer".', "", None),
    (f'{WILDFIRE} states "{ONE_WEEK}" and the Main Agreement states "within one week of the offer".', "", MISSING),
    (f'It states "{ONE_WEEK}" [{WILDFIRE}] and "within one week of the offer".', "", MISSING),
])
def test_citing_a_document_is_not_the_same_as_mentioning_it(claim, support, reason):
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements([{"text": "one week", "source": WILDFIRE}]))
    assert llm_service._evaluate_claim_grounding(claim, support, llm_service._parse_context_excerpts(context)) == reason


@pytest.mark.parametrize(("wildfire", "breaks", "reason"), [(3, 2, None), (2, 2, MISMATCH), (3, 99, MISMATCH)])
def test_an_item_number_goes_with_the_nearest_of_two_agreements(wildfire, breaks, reason):
    breaks_quote = "631 Seymour Street, Kamloops"
    found = [{"text": "one week", "source": WILDFIRE}, {"text": "breaks", "source": BREAKS}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    excerpts = llm_service._parse_context_excerpts(context)
    for claim, support in (
        (f'The {WILDFIRE} states "{ONE_WEEK}" [Item {wildfire}] and the {BREAKS} states "{breaks_quote}" [Item {breaks}].', ""),
        ("They state:", f'> "{ONE_WEEK}" [Item {wildfire}]\n— {WILDFIRE}\n\n> "{breaks_quote}" [Item {breaks}]\n— {BREAKS}'),
    ):
        assert llm_service._evaluate_claim_grounding(claim, support, excerpts) == reason


def test_a_semicolon_in_a_quote_does_not_end_the_sentence():
    bindings = llm_service._extract_quote_bindings(
        f'{WILDFIRE} states "first passage; with a semicolon" and "second passage".', "", {WILDFIRE.lower()})
    assert [side for _, _, _, side in bindings] == [[WILDFIRE.lower()]] * 2


def test_a_side_agreement_named_for_contrast_does_not_claim_the_quote():
    reply = "The employer shall reply at Step 2 within 21 days"
    excerpts = [(reply.lower(), {"8.5"}), ("screen breaks", {BREAKS.lower()})]
    for lead in (f"Unlike the {BREAKS}", f"The {BREAKS} came later, and"):
        claim = f'{lead} Article 8.5 says "{reply}".'
        assert llm_service._evaluate_claim_grounding(claim, "", excerpts) is None


@pytest.mark.parametrize("source", [s for s, p in PATHS.items() if "\n## APPENDIX A" in p.read_text(encoding="utf-8")])
def test_a_quote_from_an_appendix_can_be_cited_to_it(source):
    body, appendix = PATHS[source].read_text(encoding="utf-8").split("\n## APPENDIX A", 1)
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements([{"text": "x", "source": source}]))
    excerpts = llm_service._parse_context_excerpts(context)

    def check(quote, cited):
        return llm_service._evaluate_claim_grounding(f'It says "{quote}" [{source}, {cited}].', "", excerpts)

    def longest(text):
        return max(re.findall(r"[A-Za-z ,]{20,}", text), key=len).strip(" ,")

    assert check(longest(appendix), "Appendix A") is None
    assert check(longest(appendix), "Appendix Z") == MISMATCH
    assert check(longest(body), "Appendix A") == MISMATCH


def test_prose_side_agreement_name_overridden_by_main_agreement_bracket():
    found = [{"text": "one week", "source": WILDFIRE}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    excerpts = llm_service._parse_context_excerpts(context)
    assert llm_service._evaluate_claim_grounding(
        f'{WILDFIRE} states "{ONE_WEEK}" [BCGEU 20th Main Agreement, 31.4].', "", excerpts
    ) == MISMATCH
    assert llm_service._evaluate_claim_grounding(
        f'{WILDFIRE} states "{ONE_WEEK}" [BCGEU 20th Main Agreement].', "", excerpts
    ) == MISSING
    assert llm_service._evaluate_claim_grounding(
        f"{WILDFIRE} states:", f'> "{ONE_WEEK}" [BCGEU 20th Main Agreement]', excerpts
    ) == MISSING
    assert llm_service._evaluate_claim_grounding(f"{WILDFIRE} states:", f'> "{ONE_WEEK}"', excerpts) is None
    assert llm_service._evaluate_claim_grounding(
        "It states:",
        f"> {ONE_WEEK}.\n— BCGEU 20th Main Agreement, 31.4\n— {WILDFIRE}",
        excerpts,
    ) == "conflicting article/section citations bound to quote"


def test_second_uncited_side_agreement_quote_is_rejected():
    found = [{"text": "one week", "source": WILDFIRE}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    excerpts = llm_service._parse_context_excerpts(context)
    second = "Offers will be made as per the process described in this MOA over no longer than three years"
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" [{WILDFIRE}] and also "{second}".', "", excerpts
    ) == MISSING
    assert llm_service._evaluate_claim_grounding(
        "It states:",
        f"> {ONE_WEEK}.\n> {second}.\n— {WILDFIRE}",
        excerpts,
    ) is None
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" [{WILDFIRE}] and also:',
        f"> {second}.",
        excerpts,
    ) == MISSING


def test_conflicting_and_non_citation_side_agreement_spans():
    found = [{"text": "one week", "source": WILDFIRE}, {"text": "breaks", "source": BREAKS}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    excerpts = llm_service._parse_context_excerpts(context)
    conflict = "conflicting article/section citations bound to quote"
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" [{WILDFIRE}; {BREAKS}].', "", excerpts
    ) == conflict
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" [{WILDFIRE}, BCGEU 20th Main Agreement, 31.4].', "", excerpts
    ) == conflict
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" [{WILDFIRE}; BCGEU 20th MOA Unknown Agreement].', "", excerpts
    ) == conflict
    assert llm_service._evaluate_claim_grounding(
        f'{WILDFIRE} states "{ONE_WEEK}" (unlike {BREAKS}).', "", excerpts
    ) is None
    assert llm_service._evaluate_claim_grounding(
        f"{WILDFIRE} states:",
        f"> {ONE_WEEK}.\n— Gov BC Standards of Conduct",
        excerpts,
    ) == MISMATCH


def test_side_agreements_never_take_the_place_of_another_result(monkeypatch):
    """A telework letter once pushed Article 29 out of the five results for a two-year posting question."""
    def vectors(texts):
        rows = [np.random.default_rng(zlib.crc32(t.encode())).standard_normal(indexing.EMBED_DIM) for t in texts]
        return np.array(rows, dtype=np.float32)

    monkeypatch.setattr(indexing, "embed_texts", vectors)
    chunks = [
        {"text": part, "source": source, "path": f"{path.parent.name}/{path.name}", "header": part.split("\n", 1)[0]}
        for source, path in ALL_PATHS.items()
        for part in re.split(r"(?m)^(?=## )", path.read_text(encoding="utf-8"))
        if part.strip()
    ]
    others = [c for c in chunks if c["source"] not in PATHS]
    assert len(others) < len(chunks)
    suite = json.loads((APP / "tests/integration/suitability_prompts.json").read_text(encoding="utf-8"))["prompts"]
    questions = [q for p in suite for q in (p["query"], *(v["query"] for v in p.get("paraphrase_variants") or []))]
    questions += ["How many screen breaks do Kamloops MSDPR offices get?", "Does the telework letter of agreement apply?"]

    indexes = {id(found_in): indexing.build_index(found_in) for found_in in (chunks, others)}

    def context(question, found_in):
        queries = llm_service.split_retrieval_queries(question) or [question]
        search = indexing.search_index_batch
        return llm_service.assemble_rag_snippets(queries, indexes[id(found_in)], found_in, search, 5)

    # One set at a time: the word index is kept only for the last set searched.
    before = [context(question, others) for question in questions]
    after = [context(question, chunks) for question in questions]
    extras = 0
    for question, without, found in zip(questions, before, after):
        assert [c["text"] for c in found[: len(without)]] == [c["text"] for c in without], question
        extra = found[len(without):]
        assert len(extra) <= indexing.MAX_SIDE_AGREEMENT_RESULTS
        assert all(indexing.is_side_agreement(c["source"]) for c in extra)
        extras += len(extra)
    assert extras and BREAKS in {c["source"] for c in after[-2]}


@pytest.mark.asyncio
async def test_a_restated_question_shares_the_side_agreement_limit(monkeypatch):
    names = list(PATHS)
    other = lambda n: {"text": f"statute {n}", "source": "Employment Standards Act"}  # noqa: E731
    side = lambda n: {"text": f"side {n}", "source": names[n]}  # noqa: E731

    def search(index, chunks, queries, top_ks):
        if queries == ["restated"]:
            return [[side(2), side(3), side(4), other(1), other(2), other(3)]]
        return [[other(0), side(0), side(1)] for _ in queries]

    async def restate(query, existing):
        return ["restated"]

    monkeypatch.setenv("AGNAV_FORCE_RESTATE", "true")
    monkeypatch.setattr(llm_service, "restate_query", restate)
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", False)
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", False)
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(app, "search_index_batch", search)
    _, _, snippets = await llm_service.get_rag_context("Who is covered?", [])
    assert [s["text"] for s in snippets] == [
        "statute 0", "side 0", "side 1", "statute 1", "statute 2", "statute 3", "side 2",
    ]


@pytest.mark.parametrize(("cited", "shown"), [
    ("[BCGEU 20th MOA 35, Appendix A]", "[BCGEU 20th Main Agreement, Memorandum of Understanding 35, Appendix A]"),
    ("[BCGEU 20th MOA Memorandum of Understanding 35, 3]", "[BCGEU 20th Main Agreement, Memorandum of Understanding 35, 3]"),
    ("[BCGEU 20th MOA 36, 4; BCGEU 20th MOU 35]",
     "[BCGEU 20th Main Agreement, Memorandum of Understanding 36, 4; BCGEU 20th Main Agreement, Memorandum of Understanding 35]"),
    # The Main Agreement has no Memorandum of Understanding 34 or 99.
    ("[BCGEU 20th MOA 34, 1]", "[BCGEU 20th MOA 34, 1]"),
    ("[BCGEU 20th MOA 99, 1]", "[BCGEU 20th MOA 99, 1]"),
    (f"[{WILDFIRE}, Item 3]", f"[{WILDFIRE}, Item 3]"),
    ("[BCGEU 20th Main Agreement, 35.1]", "[BCGEU 20th Main Agreement, 35.1]"),
])
def test_a_numbered_memorandum_is_named_as_part_of_the_main_agreement(cited, shown):
    assert llm_service.name_main_agreement_memorandums(f"Not prorated {cited}.") == f"Not prorated {shown}."


@pytest.mark.asyncio
async def test_the_shown_and_checked_answer_has_the_corrected_name(monkeypatch):
    """Two of five real dental answers cited a "BCGEU 20th MOA 35", with and without an instruction not to."""
    async def stream(*args, **kwargs):
        for part in ("Dental is not prorated [BCGEU 20th M", "OA 35, Appendix A].", " [[scope:answered]]"):
            yield part

    async def add(token, is_sequence=False):
        out.content = token if is_sequence else out.content + token

    session = {"history": []}
    out = MagicMock(content="", actions=[], send=AsyncMock(), update=AsyncMock(), stream_token=add)
    verify = AsyncMock()
    monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
    monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
    monkeypatch.setattr(app, "sanitize_input", lambda text: (text, False))
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=(["dental"], "context", [STATUTE])))
    monkeypatch.setattr(app, "rag_review_stream", stream)
    monkeypatch.setattr(app, "trigger_verification_task", verify)
    monkeypatch.setattr(app, "clear_active_status_steps", AsyncMock())
    monkeypatch.setattr(app, "has_chainlit_context", lambda: False)
    monkeypatch.setattr("chainlit.user_session.set", session.__setitem__)
    monkeypatch.setattr("chainlit.user_session.get", lambda key, default=None: session.get(key, default))
    monkeypatch.setattr("chainlit.Message", MagicMock(return_value=out))

    await app.on_message(MagicMock(content="What are my dental benefits?"))

    right = "Dental is not prorated [BCGEU 20th Main Agreement, Memorandum of Understanding 35, Appendix A]."
    for text in (out.content, verify.await_args.args[0], session["history"][-1]["content"]):
        assert right in text and "MOA 35" not in text


def test_side_agreements_use_tier_2_weight():
    indexing.get_document_tier_weight.cache_clear()
    assert indexing.get_document_tier_weight(BREAKS, f"01_primary/{BREAKS.replace(' ', '_')}.md") == 1.0
    assert indexing.get_document_tier_weight(BREAKS) == 1.0
    assert indexing.get_document_tier_weight(BREAKS.replace(" ", "_")) == 1.0
    assert indexing.get_document_tier_weight("", f"01_primary/{BREAKS.replace(' ', '_')}.md") == 1.0
    assert indexing.get_document_tier_weight(
        "Summary of BCGEU 20th MOA Telework", "03_resources/summary_of_bcgeu_20th_moa_telework.md"
    ) == indexing.TIER3_BOOST
    assert indexing.get_document_tier_weight(
        "BCGEU 20th Main Agreement", "01_primary/BCGEU_20th_Main_Agreement.md"
    ) == indexing.TIER1_BOOST


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_word_is_in_the_signed_pdf(path):
    def words(text):
        return Counter(re.findall(r"[a-z0-9]+", re.sub(r"(?<=\w)-\s*(?=\w)", "", text.lower())))

    with pymupdf.open(APP / "public" / "docs" / f"{path.stem}.pdf") as pdf:
        signed = words("\n".join(page.get_text() for page in pdf))
    text = path.read_text(encoding="utf-8")
    raw_body = text.split("\n", 3)[3]
    audit = path.with_name(f"{path.stem}.integrity.md").read_text(encoding="utf-8")
    assert "Result: PASS" in audit
    assert re.search(r"\|\s*Words in PDF absent from Markdown and removed text\s*\|\s*0\s*\|", audit)
    audited_count = int(re.search(r"\|\s*Words in Markdown body\s*\|\s*(\d+)\s*\|", audit).group(1))
    assert sum(words(raw_body).values()) == audited_count
    extra = words(raw_body) - signed
    if path.stem == "BCGEU_20th_MOA_Agreed_List_of_Arbitrators":
        assert extra == Counter({"classification": 1, "referee": 1, "formal": 1})
    else:
        assert not extra


def test_the_model_is_told_to_say_who_one_covers():
    prompt = llm_service.get_system_prompt()
    assert "BCGEU 20th MOA or BCGEU 20th LOA" in prompt
    assert "Before using one, say who or what it applies to as the source states" in prompt


def test_arbitrator_groups_are_not_mixed_up():
    """The PDF prints them in two columns, and a Group 1 arbitrator has different rules."""
    text = PATHS["BCGEU 20th MOA Agreed List of Arbitrators"].read_text(encoding="utf-8")
    rows = re.findall(r"^\| (.*?) \| (.+?) \|$", text, re.MULTILINE)[1:]
    assert [one for one, _ in rows if one] == [
        "Vince Ready", "Chris Sullivan", "Jim Dorsey", "Corinn Bell", "Judi Korbin", "Ken Saunders", "Michael Fleming",
        "Marli Rusen",
    ]
    assert len(rows) == 13 and rows[-1] == ("", "Jessica Gregory")


def test_review_regression_edge_cases():
    """Guards for mixed parentheticals, attribution conflicts, bare items, quote inheritance, tier weight, and BM25."""
    found = [{"text": "one week", "source": WILDFIRE}, {"text": "breaks", "source": BREAKS}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    excerpts = llm_service._parse_context_excerpts(context)
    conflict = "conflicting article/section citations bound to quote"

    # Mixed parenthetical citations must flag conflicts regardless of order.
    for paren in (
        f"(see {WILDFIRE}; BCGEU 20th Main Agreement)",
        f"(see BCGEU 20th Main Agreement; {WILDFIRE})",
    ):
        assert llm_service._evaluate_claim_grounding(f'It says "{ONE_WEEK}" {paren}.', "", excerpts) == conflict

    # Inline side-agreement citation conflicting with Main or another side attribution below.
    assert llm_service._evaluate_claim_grounding(
        "It states:", f'> "{ONE_WEEK}" [{WILDFIRE}]\n— BCGEU 20th Main Agreement', excerpts
    ) == conflict
    assert llm_service._evaluate_claim_grounding(
        "It states:", f'> "{ONE_WEEK}" [{WILDFIRE}]\n— {BREAKS}', excerpts
    ) == conflict

    # _name_bare_items must skip double-quoted spans and not bleed across blank lines or Main Agreement blocks.
    assert llm_service._name_bare_items(f'The {WILDFIRE} says "see [Item 2] above".', [WILDFIRE]) == (
        f'The {WILDFIRE} says "see [Item 2] above".'
    )
    multi = (
        f'> "first" (Item 2)\n— {WILDFIRE}\n\n'
        '> "second" (Item 2)\n— BCGEU 20th Main Agreement\n\n'
        f'> "third" (Item 2)\n— {BREAKS}'
    )
    rewritten = llm_service._name_bare_items(multi, [WILDFIRE, BREAKS])
    assert f"({WILDFIRE}, Clause 2)" in rewritten
    assert "(Clause 2)\n— BCGEU 20th Main Agreement" in rewritten
    assert f"({BREAKS}, Clause 2)" in rewritten

    single = f'Unlike {WILDFIRE}, see:\n\n> "second" (Item 2)\n— BCGEU 20th Main Agreement'
    assert "(Clause 2)\n— BCGEU 20th Main Agreement" in llm_service._name_bare_items(single, [WILDFIRE])

    # Earlier quote's trailing Main Agreement or clause citation stops side-agreement inheritance.
    second = "Offers will be made as per the process described in this MOA over no longer than three years"
    assert llm_service._evaluate_claim_grounding(
        f'{WILDFIRE} states "{ONE_WEEK}" (see BCGEU 20th Main Agreement) and "{second}".', "", excerpts
    ) == MISSING
    clause_claim = f'{WILDFIRE} states "{ONE_WEEK}" [Clause 99.9] and "{second}".'
    assert llm_service._evaluate_claim_grounding(clause_claim, "", excerpts) == MISMATCH
    second_pos = clause_claim.index(f'"{second}"')
    prev_end = clause_claim.index("] ") + 1
    assert llm_service._extract_side_names_before(
        clause_claim, llm_service._mask_quoted_spans(clause_claim), second_pos, prev_end, {WILDFIRE.lower()}
    ) == []

    # Aliased source_name with side-agreement path still gets Tier 2 weight (1.0).
    indexing.get_document_tier_weight.cache_clear()
    assert indexing.get_document_tier_weight("Screen Breaks", f"01_primary/{BREAKS.replace(' ', '_')}.md") == 1.0

    # Out-of-range indices in BM25 uncounted must not corrupt IDF.
    idx = indexing._BM25Index(["alpha beta", "alpha gamma", "delta", "epsilon", "zeta"], uncounted={0, 1, 2, 99})
    assert all(score >= 0.0 for score in idx.idf.values())

    # Blockquote with Main Agreement prose + [Clause 3] must conflict with — WILDFIRE attribution.
    main_excerpts = excerpts + [
        (llm_service._normalize_for_quote_match("The employer shall reply at Step 2 within 21 days"), {"3"})
    ]
    assert llm_service._evaluate_claim_grounding(
        "It states:",
        f'> The Main Agreement says "The employer shall reply at Step 2 within 21 days" [Clause 3]\n— {WILDFIRE}',
        main_excerpts,
    ) == conflict

    # Switching to another side agreement (without item number) stops inheritance for the next quote.
    assert llm_service._evaluate_claim_grounding(
        f'{WILDFIRE} states "631 Seymour Street, Kamloops" [{BREAKS}] and "{second}".', "", excerpts
    ) == MISSING
    assert llm_service._evaluate_claim_grounding(
        f'{WILDFIRE} states "631 Seymour Street, Kamloops" (see {BREAKS}) and "{second}".', "", excerpts
    ) == MISSING

    # A prior sentence's Main Agreement citation must not block inheritance in the next sentence.
    assert llm_service._evaluate_claim_grounding(
        f'{WILDFIRE} states "{ONE_WEEK}" [BCGEU 20th Main Agreement, 31.4]. '
        f'{WILDFIRE} states "within one week of the offer" and "{second}".',
        "",
        excerpts,
    ) == MISMATCH  # fails on sentence 1's wrong citation, not sentence 3 inheritance
    multi_sent = (
        f'{WILDFIRE} states "{ONE_WEEK}" [BCGEU 20th Main Agreement, 31.4]. '
        f'{WILDFIRE} states "within one week of the offer" and "{second}".'
    )
    q3_pos = multi_sent.index(f'"{second}"')
    q2_end = multi_sent.index("of the offer\"") + len("of the offer\"")
    assert llm_service._extract_side_names_before(
        multi_sent, llm_service._mask_quoted_spans(multi_sent), q3_pos, q2_end, {WILDFIRE.lower()}
    ) == [WILDFIRE.lower()]

    # Intervening Article citation blocks inheriting earlier side agreement.
    intervening = f'{WILDFIRE} states "{ONE_WEEK}" and Article 12.1 states "within one week of the offer" and "{second}".'
    iq3 = intervening.index(f'"{second}"')
    iq2_end = intervening.index("of the offer\"") + len("of the offer\"")
    assert llm_service._extract_side_names_before(
        intervening, llm_service._mask_quoted_spans(intervening), iq3, iq2_end, {WILDFIRE.lower()}
    ) == []

    # _name_bare_items skips curly quotes, contrasted same-line mentions, and non-side attributions.
    curly = f'The {WILDFIRE} says \u201csee [Item 2] above\u201d.'
    assert llm_service._name_bare_items(curly, [WILDFIRE]) == curly
    assert "[Clause 2]" in llm_service._name_bare_items(
        f'Unlike the {WILDFIRE}, the Main Agreement says "foo" [Item 2].', [WILDFIRE]
    )
    assert "[Clause 3]" in llm_service._name_bare_items(
        f'> "{ONE_WEEK}" [Item 3]\n— Employment Standards Act', [WILDFIRE]
    )

    # Prose "item 2 of the meeting" beside a side agreement name must not become a phantom clause citation.
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE} was raised in item 2 of the meeting and says "{ONE_WEEK}".', "", excerpts
    ) is None
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE} was discussed, paragraph 2, and says "{ONE_WEEK}".', "", excerpts
    ) is None

    # Contrasted-then-cited mention of the same side agreement still binds it.
    assert llm_service._evaluate_claim_grounding(
        f'Unlike the {WILDFIRE}, the {WILDFIRE} says "{ONE_WEEK}".', "", excerpts
    ) is None

    # Same-line Main Agreement after a side-agreement name blocks rewriting [Item 2] to the side agreement.
    assert "[Clause 2]" in llm_service._name_bare_items(
        f'The {WILDFIRE} applies to crews, while the Main Agreement says "foo" [Item 2].', [WILDFIRE]
    )

    # Semicolon-joined bare items inside brackets both get named.
    assert llm_service._name_bare_items(
        f'The {WILDFIRE} says "{ONE_WEEK}" [Item 2; Item 3].', [WILDFIRE]
    ) == f'The {WILDFIRE} says "{ONE_WEEK}" [{WILDFIRE}, Clause 2; {WILDFIRE}, Clause 3].'

    # Comma-separated item numbers are all checked.
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" [{WILDFIRE}, Item 3, 2].', "", excerpts
    ) == MISMATCH

    # Semicolon inside an earlier quote must not hide its trailing Main Agreement citation.
    net = "BCGEU 20th MOA Net Compensation Increases"
    net_ex = llm_service._parse_context_excerpts(
        llm_service.format_rag_context(llm_service.with_whole_side_agreements([{"text": "arbitration", "source": net}]))
    )
    net_claim = (
        f'{net} states "policy funding that is not directly tied to a collective agreement; increases resulting from an employer" '
        f'[BCGEU 20th Main Agreement, 31.4] and "increases awarded through binding interest arbitration".'
    )
    assert llm_service._evaluate_claim_grounding(net_claim, "", net_ex) == MISMATCH
    nq2 = net_claim.index('"increases awarded')
    nprev = net_claim.index("] and") + 1
    assert llm_service._extract_side_names_before(
        net_claim, llm_service._mask_quoted_spans(net_claim), nq2, nprev, {net.lower()}
    ) == []

    # Prose "Appendix 4." inside Service BC MOA must not act as an Item 4 marker; Appendix A on multi-quote line works.
    sbc = "BCGEU 20th MOA Service BC Regional Part Time As and When Regular Employees"
    sbc_ex = llm_service._parse_context_excerpts(
        llm_service.format_rag_context(llm_service.with_whole_side_agreements([{"text": "RPTAW", "source": sbc}]))
    )
    assert llm_service._evaluate_claim_grounding(
        f'It says "RPTAW employees will make every effort to schedule medical and dental appointments outside of scheduled shift hours." [{sbc}, Item 4].',
        "",
        sbc_ex,
    ) == MISMATCH
    assert llm_service._evaluate_claim_grounding(
        "It states:",
        f'> "RPTAW employees have an annual guarantee" [Clause 1] and "Basic Medical Insurance" [Appendix A]\n— {sbc}',
        sbc_ex,
    ) is None

    # PR #1127 review thread regressions:
    # 1. Same side-agreement trailing citation keeps prose side agreement in force for quote 2.
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE} states "{ONE_WEEK}" [{WILDFIRE}, Clause 3] and "{second}".', "", excerpts
    ) is None
    # 2. Mention of Main Agreement inside a side-agreement parenthetical is not a conflict.
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" (see {WILDFIRE}, signed beside the Main Agreement).', "", excerpts
    ) is None
    # 3. Prose ", Item 2 states" without comma after digit is still checked as Item 2.
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE}, Item 2 states "{ONE_WEEK}".', "", excerpts
    ) == MISMATCH
    # 4. Bare comma-separated "[Item 3, 2]" with prose side name checks every item.
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE} states "{ONE_WEEK}" [Item 3, 2].', "", excerpts
    ) == MISMATCH
    # 5. Consecutive quote+attribution groups with no blank line do not bleed side name across groups.
    no_blank = f'> "{ONE_WEEK}" (Item 2)\n— Employment Standards Act\n> "breaks" (Item 2)\n— {BREAKS}'
    rewritten_nb = llm_service._name_bare_items(no_blank, [BREAKS])
    assert "(Clause 2)\n— Employment Standards Act" in rewritten_nb
    assert f"({BREAKS}, Clause 2)\n— {BREAKS}" in rewritten_nb

    # Independent review v4 regressions:
    # 1. Bare numbers after a side-agreement name are checked and rejected.
    for bad in ("31.4", "99.9", "99", "2"):
        assert llm_service._evaluate_claim_grounding(
            f'It says "{ONE_WEEK}" [{WILDFIRE}, {bad}].', "", excerpts
        ) == MISMATCH, bad

    # 2. Inline "paragraph 11." (Net Comp) and "Group 1." (Arbitrators) are not item markers.
    assert llm_service._evaluate_claim_grounding(
        f'It says "If the parties cannot agree, the matter will be referred to an arbitrator as per paragraph 11." [{net}, Item 10].',
        "",
        net_ex,
    ) is None
    arb = "BCGEU 20th MOA Agreed List of Arbitrators"
    arb_ex = llm_service._parse_context_excerpts(
        llm_service.format_rag_context(llm_service.with_whole_side_agreements([{"text": "Group 1", "source": arb}]))
    )
    assert llm_service._evaluate_claim_grounding(
        f'It says "Final inclusion in Group 1 is by expressed agreement of the parties." [{arb}, Item 1].',
        "",
        arb_ex,
    ) == MISMATCH

    # 3. Blank line before attribution still belongs to the quote; Main Agreement lead-in blocks single-side leak.
    blank_attr = f'The {WILDFIRE} says "{ONE_WEEK}".\n> "The employer shall reply at Step 2 within 21 days" (Item 3)\n\n— BCGEU 20th Main Agreement'
    assert "(Clause 3)\n\n— BCGEU 20th Main Agreement" in llm_service._name_bare_items(blank_attr, [WILDFIRE])
    main_lead = f'The {WILDFIRE} says "{ONE_WEEK}". The Main Agreement says:\n> "The employer shall reply at Step 2 within 21 days" (Item 3)'
    assert "(Clause 3)" in llm_service._name_bare_items(main_lead, [WILDFIRE])
    two_side_blank = f'> "{ONE_WEEK}" (Item 3)\n\n— {WILDFIRE}'
    assert f"({WILDFIRE}, Clause 3)" in llm_service._name_bare_items(two_side_blank, [WILDFIRE, BREAKS])

    # 4. Semicolon-separated bare items track the nearest agreement and clear on Main Agreement.
    assert llm_service._name_bare_items(
        f"[{WILDFIRE}, Item 3; {BREAKS}, Item 2; Item 1]", [WILDFIRE, BREAKS]
    ) == f"[{WILDFIRE}, Item 3; {BREAKS}, Item 2; {BREAKS}, Clause 1]"
    assert llm_service._name_bare_items(
        f"[{WILDFIRE}, Item 3; BCGEU 20th Main Agreement; Item 2]", [WILDFIRE, BREAKS]
    ) == f"[{WILDFIRE}, Item 3; BCGEU 20th Main Agreement; Item 2]"

    # 5. [Gov BC Standards of Conduct] under — <side agreement> flags a conflict.
    conduct_ex = excerpts + [(llm_service._normalize_for_quote_match("integrity and honesty"), {llm_service._CONDUCT_TARGET})]
    assert llm_service._evaluate_claim_grounding(
        "It states:",
        f'> "integrity and honesty" [Gov BC Standards of Conduct]\n— {WILDFIRE}',
        conduct_ex,
    ) == conflict

    # 6. is_citation=False expands comma lists; switching side agreements keeps only the latest side name.
    assert llm_service._extract_citation_targets(f'[{WILDFIRE}, Item 3, 2] says "foo"', is_citation=False) == ["3", "2"]
    two_cited = f'{WILDFIRE} states "{ONE_WEEK}" [{WILDFIRE}] and {BREAKS} states "631 Seymour Street, Kamloops" [{BREAKS}] and "{second}".'
    tq3 = two_cited.index(f'"{second}"')
    tprev = two_cited.index(f"[{BREAKS}] and") + len(f"[{BREAKS}]")
    assert llm_service._extract_side_names_before(
        two_cited, llm_service._mask_quoted_spans(two_cited), tq3, tprev, {WILDFIRE.lower(), BREAKS.lower()}
    ) == [BREAKS.lower()]

    # 7. Inline prose <SIDE> states "..." [Clause 3] stays bound to the side agreement.
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE} states "The employer shall reply at Step 2 within 21 days" [Clause 3].',
        "",
        main_excerpts,
    ) == MISMATCH

    # Independent review v5 regressions:
    # 1. Plural duration units after a side-agreement name are not phantom clause citations.
    for dur in ("14 days", "2 weeks", "6 months", "3 hours", "10 minutes"):
        assert llm_service._evaluate_claim_grounding(
            f'It says "{ONE_WEEK}" [{WILDFIRE}, {dur}].', "", excerpts
        ) is None, dur
    # 2. Prose comma-separated item list checks every item.
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE}, Item 3, 2 states "{ONE_WEEK}".', "", excerpts
    ) == MISMATCH
    # 3. Dotted clause on previous Main Agreement line still blocks single-side leak.
    dotted_lead = f'The {WILDFIRE} says "{ONE_WEEK}".\nThe Main Agreement says [Clause 31.4]:\n> "The employer shall reply at Step 2 within 21 days" (Item 3)'
    assert "(Clause 3)" in llm_service._name_bare_items(dotted_lead, [WILDFIRE])
    # 4. Contrasted side agreement inside semicolon bracket does not hijack next bare item.
    assert llm_service._name_bare_items(
        f"[{WILDFIRE}, Clause 3; unlike {BREAKS}; Item 2]", [WILDFIRE, BREAKS]
    ) == f"[{WILDFIRE}, Clause 3; unlike {BREAKS}; {WILDFIRE}, Clause 2]"
    # 5. Contrasted side agreement on — attribution line does not trigger a conflict.
    assert llm_service._evaluate_claim_grounding(
        "It states:",
        f'> "{ONE_WEEK}"\n— {WILDFIRE} (consistent with {BREAKS})',
        excerpts,
    ) is None
    assert llm_service._evaluate_claim_grounding(
        "It states:",
        f'> "{ONE_WEEK}"\n— Unlike {BREAKS}, {WILDFIRE}',
        excerpts,
    ) is None

    # Independent review v6 regressions:
    # 1. Decimals, percentages, hyphenated units, times, and currency are not phantom clause targets.
    for token in ("3.5 hours", "1.5 hrs", "3.5 days", "30%", "10-minute", "10-day", "3-year", "9:00 AM", "$10,000"):
        assert llm_service._evaluate_claim_grounding(
            f'It says "{ONE_WEEK}" [{WILDFIRE}, {token}].', "", excerpts
        ) is None, token
    # 2. Contrasted side agreement in attribution/below does not claim bare items.
    assert "(Clause 2)\n— Unlike " in llm_service._name_bare_items(
        f'> "{ONE_WEEK}" (Item 2)\n— Unlike {BREAKS}, BCGEU 20th Main Agreement', [BREAKS]
    )
    assert "(Clause 2)\n— BCGEU 20th Main Agreement" in llm_service._name_bare_items(
        f'> "{ONE_WEEK}" (Item 2)\n— BCGEU 20th Main Agreement (consistent with {BREAKS})', [BREAKS]
    )
    assert "[Clause 2; Item 3]" in llm_service._name_bare_items(
        f'> "a" [Item 2; Item 3]\n— Unlike {WILDFIRE}, BCGEU 20th Main Agreement', [WILDFIRE]
    )
    # 3. Pass 2 (_name_semicolon_items) skips double-quoted spans.
    quoted_semi = f'The {WILDFIRE} says "[{WILDFIRE}, Item 3; Item 2]" verbatim.'
    assert llm_service._name_bare_items(quoted_semi, [WILDFIRE]) == quoted_semi
    # 4. Lowercased side-agreement title in prose still checks ", Item 2".
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE.lower()}, Item 2 states "{ONE_WEEK}".', "", excerpts
    ) == MISMATCH
    # 5. Intervening Article citation on the same line blocks rewriting [Item 2] to the side agreement.
    assert "[Clause 2]" in llm_service._name_bare_items(
        f'The {WILDFIRE} applies, and Article 12.1 says "foo" [Item 2].', [WILDFIRE]
    )

    # Independent review v7 regressions:
    # 1. Quote switch without repeating second side agreement in prose stops inheritance onto quote 3.
    sw = f'{WILDFIRE} states "{ONE_WEEK}" [{WILDFIRE}] and "631 Seymour Street, Kamloops" [{BREAKS}] and "{second}".'
    sq3 = sw.index(f'"{second}"')
    sprev = sw.index(f"[{BREAKS}] and") + len(f"[{BREAKS}]")
    assert llm_service._extract_side_names_before(
        sw, llm_service._mask_quoted_spans(sw), sq3, sprev, {WILDFIRE.lower(), BREAKS.lower()}
    ) == []
    # 2. Mixed parenthetical starting with a Main Agreement clause is rejected (side agreement is caught).
    assert llm_service._evaluate_claim_grounding(
        f'It says "The employer shall reply at Step 2 within 21 days" (see Clause 8.5; {WILDFIRE}).',
        "",
        main_excerpts,
    ) == MISMATCH
    # 3. Ordinals, Band lists, multi-comma currency, decimals, and employee counts are not clause targets.
    for token in ("Band 1, 2, 3, and 4", "2nd award", "1st year", "3rd attempt", "$1,000,000", "$10,000.50", "2,000 employees", "10 employees"):
        assert llm_service._evaluate_claim_grounding(
            f'It says "{ONE_WEEK}" [{WILDFIRE}, {token}].', "", excerpts
        ) is None, token
    # 4. Previous line ending with a period still blocks single-side leak.
    period_lead = f'The {WILDFIRE} says "{ONE_WEEK}".\nThe Main Agreement also governs this.\n> "The employer shall reply at Step 2 within 21 days" (Item 3)'
    assert "(Clause 3)" in llm_service._name_bare_items(period_lead, [WILDFIRE])
    # 5. Contrasted side agreement inside bracket/paren citation does not trigger a conflict.
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" (see {WILDFIRE}, unlike {BREAKS}).', "", excerpts
    ) is None
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" [{WILDFIRE}, unlike {BREAKS}].', "", excerpts
    ) is None
    # 6. Pass 1 masks quoted phrases on same_line_text.
    assert f"[{WILDFIRE}, Clause 2]" in llm_service._name_bare_items(
        f'The {WILDFIRE} says "the Main Agreement" [Item 2].', [WILDFIRE]
    )
    assert f"[{WILDFIRE}, Clause 2]" in llm_service._name_bare_items(
        f'The {WILDFIRE} says "Article 12.1 applies" [Item 2].', [WILDFIRE]
    )

    # Independent review v8 & Kilo regressions:
    # 1. Comma-space 3-digit item numbers are still checked (not skipped as thousands).
    for bad in ("3, 100", "3, 999", "3, 100.5"):
        assert llm_service._evaluate_claim_grounding(
            f'It says "{ONE_WEEK}" [{WILDFIRE}, {bad}].', "", excerpts
        ) == MISMATCH, bad
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3, 100].', "", excerpts
    ) == MISMATCH
    # 2. Trailing unit/ordinal/year/thousands after Item 3 are not turned into bogus clauses.
    for ok in ("Item 3, 14 days", "Item 3, 2nd award", "Item 3, 2026", "Item 3, 1,000"):
        assert llm_service._evaluate_claim_grounding(
            f'It says "{ONE_WEEK}" [{WILDFIRE}, {ok}].', "", excerpts
        ) is None, ok
    # 3. Comma-separated mixed parentheticals flag conflict / reject wrong agreement.
    assert llm_service._evaluate_claim_grounding(
        f'It says "{ONE_WEEK}" (see {WILDFIRE}, BCGEU 20th Main Agreement).', "", excerpts
    ) == conflict
    assert llm_service._evaluate_claim_grounding(
        f'It says "The employer shall reply at Step 2 within 21 days" (see Clause 8.5, {WILDFIRE}).',
        "",
        main_excerpts,
    ) == MISMATCH
    # 4. Multi-line blockquote walks past '>' to check Main Agreement lead-in.
    multi_bq = (
        f'The {WILDFIRE} says "{ONE_WEEK}".\nThe Main Agreement says:\n'
        '> "The employer shall reply at Step 2 within 21 days" (Item 3)\n'
        '> "The employer shall reply at Step 2 within 21 days" (Item 3)'
    )
    assert multi_bq.count("(Item 3)") == 2
    assert llm_service._name_bare_items(multi_bq, [WILDFIRE]).count("(Clause 3)") == 2
    # 5. BM25 falls back if all counted docs tokenize empty.
    empty_counted = indexing._BM25Index(["", "screen breaks kamloops"], uncounted={1})
    assert empty_counted.search("kamloops", 5) == [1]
    # 6. Prose ", item 2 of the meeting," is not a phantom clause citation.
    assert llm_service._evaluate_claim_grounding(
        f'The {WILDFIRE}, item 2 of the meeting, says "{ONE_WEEK}".', "", excerpts
    ) is None
    # 7. Semicolon inside quote 1 must not hide prose side name when quote 2 switches agreement.
    semi_sw = f'The {BREAKS} states "rest; breaks" and "second" [{WILDFIRE}, Clause 3] and "third".'
    assert llm_service._extract_side_names_before(
        semi_sw, llm_service._mask_quoted_spans(semi_sw), semi_sw.index('"third"'), semi_sw.index("] and") + 1, {BREAKS.lower(), WILDFIRE.lower()}
    ) == []


@pytest.mark.parametrize(("claim", "support", "accepted"), [
    # Issue 1140: the quote is item 3 of the Wildfire agreement, and each of these cites something else.
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Employment Standards Act, s. 3].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Employment Standards Act, s. 3).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Employment Standards Act].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Clause 3 of the Main Agreement).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Collective Agreement, Clause 3).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Article 3].', "", False),
    (f'The {WILDFIRE}, Item 2, 3 states "{ONE_WEEK}".', "", False),
    (f'The {WILDFIRE}, Item 3 and 2 states "{ONE_WEEK}".', "", False),
    (f'The {WILDFIRE}, Items 2 and 3 state "{ONE_WEEK}".', "", False),
    (f"The {WILDFIRE}, Item 2, 3 says:", f'> "{ONE_WEEK}"', False),
    ("It says:", f'> The {WILDFIRE} says "{ONE_WEEK}" [Employment Standards Act, s. 3]', False),
    ("It says:", f'> "{ONE_WEEK}" [Employment Standards Act, s. 3]\n— {WILDFIRE}', False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (the Employment Standards Act).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Collective Agreement).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [{WILDFIRE}, Employment Standards Act].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see {WILDFIRE}, Employment Standards Act s. 3).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Item 3 of the Main Agreement).', "", False),
    (f'The {WILDFIRE}, made under Clause 31.4, Item 2, 3 states "{ONE_WEEK}".', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3 of the Employment Standards Act].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [{WILDFIRE} and the Employment Standards Act].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (not Clause 2) [Employment Standards Act, s. 3].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Items 2 and 3].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Clauses 3 and 2].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see Clauses 3 and 2).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Clause 3, 2].', "", False),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Items 3 and 2].', "", False),
    ("It says:", f'> {ONE_WEEK} [{WILDFIRE}, Items 3 and 2]', False),
    (f'Items 2 and 3 of the {WILDFIRE} state "{ONE_WEEK}".', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see {WILDFIRE} and the Employment Standards Act).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (pursuant to the Employment Standards Act).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (in the Employment Standards Act).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Item 3 and Employment Standards Act).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Items 2 and 3 of the Employment Standards Act).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Items 2 and 3 of the Main Agreement).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [{WILDFIRE}, Article 3].', "", False),
    (f'The {WILDFIRE}, Items 2 and 3 of the MOA, state "{ONE_WEEK}".', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Items 2 and 3 of the MOA].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 2 of the MOA].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3 of the MOA on Remote Work].', "", False),
    (f'The {WILDFIRE}, Items 2 and 3 of the agreement, state "{ONE_WEEK}".', "", False),
    (f'The {WILDFIRE}, Items 2 and 3 of the Wildfire MOA, state "{ONE_WEEK}".', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Items 2 and 3 of the Wildfire MOA].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3 of the Remote Work MOA].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3 of the LOA].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see Item 3 of the LOA).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [{WILDFIRE}, Item 3 of the LOA].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see Item 3 of the MOA on Remote Work).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [see Item 3 of the MOA on Remote Work].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see the collective agreement).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (under the employment standards act).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Clause 3, 4 of the Employment Standards Act).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see Item 3 of the BCGEU 20th MOA on Remote Work).', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (Item 3 of the {WILDFIRE} and the Employment Standards Act).', "", False),
    # Correct citations, and notes that cite nothing, are still accepted.
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Clause 3, 14 days].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3 of the Wildfire MOA].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see Item 3 of the Wildfire MOA).', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3 of the agreement].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (reached by mutual agreement).', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (in the absence of agreement).', "", True),
    ("It says:", f"> {ONE_WEEK} (not Clause 2)\n\u2014 {WILDFIRE}", True),
    ("It says:", f"> {ONE_WEEK} (not Clause 2)\n\u2014 {WILDFIRE}, Item 3", True),
    (f'After items 2 and 3 of the meeting and the vote, the {WILDFIRE} says "{ONE_WEEK}".', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3 of the MOA].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3 of the Memorandum of Agreement].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see Item 3 of the {WILDFIRE}).', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (in force since 2022 and signed by the union).', "", True),
    (f'The {WILDFIRE} was raised in items 2 and 3 of the meeting and says "{ONE_WEEK}".', "", True),
    (f'The {WILDFIRE}, Item 2, 3 covers this, but the {WILDFIRE}, Item 3 says "{ONE_WEEK}".', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (not Clause 2) [{WILDFIRE}, Clause 3].', "", True),
    (f'The {WILDFIRE}, made under Clause 31.4, Item 3 states "{ONE_WEEK}".', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" ({WILDFIRE}, signed beside the Main Agreement).', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3, page 2].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Item 3].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [Clause 3].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (see paragraph 3).', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [{WILDFIRE}, Clause 3].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [emphasis added].', "", True),
    (f'The {WILDFIRE} says "{ONE_WEEK}" (signed beside the Main Agreement).', "", True),
    (f'The {WILDFIRE}, Item 3 says "{ONE_WEEK}".', "", True),
    ("It says:", f'> "{ONE_WEEK}" [Clause 3]\n— {WILDFIRE}', True),
])
def test_a_side_agreement_quote_cited_to_another_document_is_flagged(claim, support, accepted):
    found = [{"text": "one week", "source": WILDFIRE}, {"text": "breaks", "source": BREAKS}]
    context = llm_service.format_rag_context(llm_service.with_whole_side_agreements(found))
    reason = llm_service._evaluate_claim_grounding(claim, support, llm_service._parse_context_excerpts(context))
    assert (reason is None) == accepted, reason


@pytest.mark.parametrize("claim, support, accepted", [
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Item 3 of the LOA].', "", False),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Item 3 of the Remote Work MOA].', "", False),
    ("It says:", f"> {ONE_WEEK} [Item 3 of the LOA]\n\u2014 {WILDFIRE}", False),
    (f"The {WILDFIRE} says:", f"> {ONE_WEEK} (see Item 3 of the LOA)", False),
    (f'It says "{ONE_WEEK}" [BCGEU 20th MOA on Remote Work, Item 3].', "", False),
    (f'The {WILDFIRE} says "{ONE_WEEK}" [BCGEU 20th MOA on Remote Work, Item 3].', "", False),
    (f'It says "{ONE_WEEK}" [{WILDFIRE}, Item 3 of the MOA].', "", True),
    ("It says:", f"> {ONE_WEEK} [Item 3 of the MOA]\n\u2014 {WILDFIRE}", True),
])
def test_a_short_name_must_fit_the_side_agreement_cited_when_others_are_in_context(claim, support, accepted):
    others = [n for n in PATHS if n.startswith(("BCGEU 20th LOA", "BCGEU 20th MOA")) and n != WILDFIRE]
    sources = [WILDFIRE, next(n for n in others if " LOA " in n), *(n for n in others if "Remote" in n)]
    context = llm_service.format_rag_context(
        llm_service.with_whole_side_agreements([{"text": "one week", "source": s} for s in sources])
    )
    reason = llm_service._evaluate_claim_grounding(claim, support, llm_service._parse_context_excerpts(context))
    assert (reason is None) == accepted, reason


@pytest.mark.parametrize(
    "lead, targets",
    [
        (f"Appendix A, Items 2 and 3 of the {WILDFIRE} state", ["appendix a"]),  # never items 2 and 3 of any appendix
        (f"Under items 1, 2 and 3 of the meeting, the {WILDFIRE} says", []),
        (f"Clause 3, 14 days after the {WILDFIRE} was signed, says", ["3"]),
        (f"The {WILDFIRE}, Items 1, 2 and 3, say", ["1", "2", "3"]),
    ],
)
def test_a_list_before_a_quote_gives_the_items_cited(lead, targets):
    assert llm_service._extract_citations_before(lead, lead, len(lead), 0) == targets


def test_a_list_after_a_quote_stays_in_its_memorandum():
    for span in ("MOU 3, Clauses 1 and 2", "Appendix A, Items 1 and 2"):
        assert llm_service._expand_item_list(span) == span
    assert llm_service._expand_item_list("Items 2 and 3.") == "Clause 2, Clause 3."


def test_a_long_list_of_clauses_is_checked_quickly():
    span = "Clause " + ", ".join(f"1.{n}" for n in range(100, 160)) + " of the Employment Standards Act"
    started = time.perf_counter()
    assert llm_service._cites_another_document(span, set(), parenthetical=True)
    assert time.perf_counter() - started < 1
