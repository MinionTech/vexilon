"""Grievance draft quote check must accept valid MOU/Appendix citations and reject mis-scoped ones (#1047)."""

from pathlib import Path

import pytest

import main as app
from services import llm as llm_service
from services.prompts import format_rag_context

MAIN = "BCGEU 20th Main Agreement"
AGREEMENT = Path(__file__).parents[1] / "data" / "01_primary" / "BCGEU_20th_Main_Agreement.md"
AGREEMENT_TEXT = AGREEMENT.read_text(encoding="utf-8")


def _extract_section(start_marker: str, end_marker: str | None = None) -> str:
    start = AGREEMENT_TEXT.index(start_marker)
    end = AGREEMENT_TEXT.index(end_marker, start + len(start_marker)) if end_marker else len(AGREEMENT_TEXT)
    return AGREEMENT_TEXT[start:end].strip()


def _first_quote(section_text: str, min_len: int = 35) -> str:
    for line in section_text.splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#") or clean.startswith("|") or clean.startswith("---"):
            continue
        words = clean.split()
        if len(" ".join(words)) >= min_len:
            return " ".join(words[:10]).strip('",;:()')
    raise AssertionError(f"No suitable quote found in:\n{section_text[:200]}")


MOU_37 = _extract_section("## MEMORANDUM OF UNDERSTANDING 37", "## MEMORANDUM OF UNDERSTANDING 38")
MOU_3_FULL = _extract_section("## MEMORANDUM OF UNDERSTANDING 3", "## MEMORANDUM OF UNDERSTANDING 4")
MOU_3_CLAUSE_1_1 = MOU_3_FULL[MOU_3_FULL.index("## 1.1") : MOU_3_FULL.index("## 1.2")].strip()
MOU_1 = _extract_section("## MEMORANDUM OF UNDERSTANDING 1", "## MEMORANDUM OF UNDERSTANDING 2")
APPENDIX_4 = _extract_section("## APPENDIX 4", "## APPENDIX 6")
APPENDIX_4_CLAUSE_1_1 = APPENDIX_4[APPENDIX_4.index("## 1.1") : APPENDIX_4.index("## 1.2")].strip()
APPENDIX_4_CLAUSE_1_4 = APPENDIX_4[APPENDIX_4.index("## 1.4") : APPENDIX_4.index("## 1.5")].strip()


def _make_raw_context(header_label: str, body: str) -> str:
    return format_rag_context([{"source": MAIN, "text": f"[DRAFT] [{MAIN} - {header_label}] {body}"}])


@pytest.mark.parametrize(
    "citation",
    [
        "MOU 37",
        "Memorandum of Understanding 37",
    ],
)
def test_raw_mou_quote_passes_short_and_spelled_out(citation):
    quote = _first_quote(MOU_37)
    context = _make_raw_context("MEMORANDUM OF UNDERSTANDING 37", MOU_37)
    excerpts = llm_service._parse_context_excerpts(context)
    assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [{citation}].', "", excerpts) is None


def test_raw_mou_clause_quote_passes_and_rejects_article_citation():
    quote = _first_quote(MOU_3_CLAUSE_1_1)
    context = _make_raw_context("MEMORANDUM OF UNDERSTANDING 3 > 1.1", MOU_3_CLAUSE_1_1)
    excerpts = llm_service._parse_context_excerpts(context)
    assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [MOU 3, Clause 1.1].', "", excerpts) is None
    assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [MOU 3].', "", excerpts) is None
    assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [Article 1.1].', "", excerpts) is not None


def test_raw_appendix_quote_passes_and_rejects_article_citation():
    quote_1_4 = _first_quote(APPENDIX_4_CLAUSE_1_4)
    context_1_4 = _make_raw_context("APPENDIX 4 > 1.4", APPENDIX_4_CLAUSE_1_4)
    excerpts_1_4 = llm_service._parse_context_excerpts(context_1_4)
    assert llm_service._evaluate_claim_grounding(f'It states "{quote_1_4}" [Appendix 4, Clause 1.4].', "", excerpts_1_4) is None
    assert llm_service._evaluate_claim_grounding(f'It states "{quote_1_4}" [Appendix 4].', "", excerpts_1_4) is None

    quote_1_1 = _first_quote(APPENDIX_4_CLAUSE_1_1)
    context_1_1 = _make_raw_context("APPENDIX 4 > 1.1", APPENDIX_4_CLAUSE_1_1)
    excerpts_1_1 = llm_service._parse_context_excerpts(context_1_1)
    assert llm_service._evaluate_claim_grounding(f'It states "{quote_1_1}" [Article 1.1].', "", excerpts_1_1) is not None


def test_raw_mou_1_text_mentioning_clause_13_2_rejects_article_13_2():
    assert "13.2" in MOU_1
    quote = _first_quote(MOU_1)
    context = _make_raw_context("MEMORANDUM OF UNDERSTANDING 1", MOU_1)
    excerpts = llm_service._parse_context_excerpts(context)
    assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [MOU 1].', "", excerpts) is None
    assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [Article 13.2].', "", excerpts) is not None


def test_full_agreement_mode_scopes_mou_and_appendix_clauses(monkeypatch):
    from test_full_agreement import PATHS

    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([]))

    q_mou37 = _first_quote(MOU_37)
    assert llm_service._evaluate_claim_grounding(f'It states "{q_mou37}" [MOU 37].', "", excerpts) is None
    assert llm_service._evaluate_claim_grounding(f'It states "{q_mou37}" [Memorandum of Understanding 37].', "", excerpts) is None

    q_mou3 = _first_quote(MOU_3_CLAUSE_1_1)
    assert llm_service._evaluate_claim_grounding(f'It states "{q_mou3}" [MOU 3, Clause 1.1].', "", excerpts) is None
    assert llm_service._evaluate_claim_grounding(f'It states "{q_mou3}" [Article 1.1].', "", excerpts) is not None

    q_app4_1_1 = _first_quote(APPENDIX_4_CLAUSE_1_1)
    assert llm_service._evaluate_claim_grounding(f'It states "{q_app4_1_1}" [Appendix 4].', "", excerpts) is None
    assert llm_service._evaluate_claim_grounding(f'It states "{q_app4_1_1}" [Article 1.1].', "", excerpts) is not None

    q_app4_1_4 = _first_quote(APPENDIX_4_CLAUSE_1_4)
    assert llm_service._evaluate_claim_grounding(f'It states "{q_app4_1_4}" [Appendix 4, Clause 1.4].', "", excerpts) is None

    q_mou1 = _first_quote(MOU_1)
    assert llm_service._evaluate_claim_grounding(f'It states "{q_mou1}" [MOU 1].', "", excerpts) is None
    assert llm_service._evaluate_claim_grounding(f'It states "{q_mou1}" [Article 13.2].', "", excerpts) is not None


def test_prose_lead_in_keeps_container_scope_without_false_conflict():
    quote = _first_quote(MOU_3_CLAUSE_1_1)
    context = _make_raw_context("MEMORANDUM OF UNDERSTANDING 3 > 1.1", MOU_3_CLAUSE_1_1)
    excerpts = llm_service._parse_context_excerpts(context)
    claim = f'Under MOU 3, Clause 1.1, "{quote}" [MOU 3, Clause 1.1].'
    assert llm_service._evaluate_claim_grounding(claim, "", excerpts) is None


def test_extract_citation_targets_does_not_merge_unrelated_article_or_arbitrary_words():
    assert llm_service._extract_citation_targets("MOU 37; Article 12.1") == ["mou 37", "12.1"]
    assert llm_service._extract_citation_targets("MOU 37, Article 12.1") == ["mou 37", "12.1"]
    assert llm_service._extract_citation_targets("MOU 3, Clause 1.1") == ["mou 3 1.1"]
    assert llm_service._extract_citation_targets("Appendix 4, Section 1.4") == ["appendix 4 1.4"]
    assert llm_service._extract_citation_targets("memorandum dated January 1") == []
    assert llm_service._extract_citation_targets("Memorandum of Agreement") == []


def test_raw_excerpt_ignores_lowercase_cross_refs_and_tracks_multiple_containers():
    prose_chunk = (
        f"[DRAFT] [{MAIN} - ARTICLE 25 > 25.1] ## 25.1 General\n\n"
        "## Appendix 4, Section 1.4.\n\nSee the clause above."
    )
    ids = llm_service._extract_raw_excerpt_identifiers(prose_chunk)
    assert "25.1" in ids
    assert "appendix 4" not in ids

    multi_chunk = (
        f"[DRAFT] [{MAIN} - MEMORANDUM OF UNDERSTANDING 1] ## MEMORANDUM OF UNDERSTANDING 1\n\n"
        "Refers to Clause 13.2.\n\n"
        "## MEMORANDUM OF UNDERSTANDING 3\n\n"
        "## 1.1 Definitions\n\nLocal definition."
    )
    multi_ids = llm_service._extract_raw_excerpt_identifiers(multi_chunk)
    assert "mou 1" in multi_ids
    assert "mou 3" in multi_ids
    assert "mou 3 1.1" in multi_ids
    assert "mou 1 1.1" not in multi_ids
    assert "13.2" not in multi_ids


def test_subclause_s_dot_and_nearest_target_and_more_specific_merge():
    assert llm_service._extract_citation_targets("Appendix 4, s. 1.4") == ["appendix 4 1.4"]
    raw = 'Article 1.1 differs from Article 2.1, but Article 1.1 states "x"'
    masked = llm_service._mask_quoted_spans(raw)
    assert llm_service._extract_citations_before(raw, masked, raw.index('"'), 0) == ["1.1"]
    assert llm_service._merge_bound_targets(["mou 3"], ["mou 3 1.2"]) == (["mou 3 1.2"], False)


def test_body_bracket_does_not_hijack_chunk_container_label():
    chunk = f"[DRAFT] [{MAIN} - ARTICLE 25 > 25.1] See [Appendix 4] for details.\n\n## 25.1 General\n\nBody text."
    ids = llm_service._extract_raw_excerpt_identifiers(chunk)
    assert "25.1" in ids
    assert "appendix 4" not in ids


def test_indexer_header_stack_keeps_appendix_and_mou_containers():
    import indexing

    stack: list[tuple[int, str]] = []
    assert indexing._update_header_stack(stack, "## APPENDIX 4") == "APPENDIX 4"
    assert indexing._update_header_stack(stack, "## 1.4 ELIGIBILITY AND ENTITLEMENT") == (
        "APPENDIX 4 > 1.4 ELIGIBILITY AND ENTITLEMENT"
    )
    assert indexing._update_header_stack(stack, "## MEMORANDUM OF UNDERSTANDING 3") == (
        "MEMORANDUM OF UNDERSTANDING 3"
    )
    assert indexing._update_header_stack(stack, "# DEFINITIONS") == (
        "MEMORANDUM OF UNDERSTANDING 3 > DEFINITIONS"
    )
    assert indexing._update_header_stack(stack, "## 1.1 BOARD AND LODGING") == (
        "MEMORANDUM OF UNDERSTANDING 3 > DEFINITIONS > 1.1 BOARD AND LODGING"
    )
    assert indexing._update_header_stack(stack, "## MEMORANDUM OF UNDERSTANDING 4") == (
        "MEMORANDUM OF UNDERSTANDING 4"
    )
    assert indexing._update_header_stack(stack, "## APPENDIX 3C") == "APPENDIX 3C"
    assert indexing._update_header_stack(stack, "## APPENDIX 3D") == "APPENDIX 3D"
    # The end of a sentence in Appendix 3, not a heading.
    assert indexing._update_header_stack(stack, "## Appendix L, MOU re: PSJEP.") == "APPENDIX 3D"
    assert indexing._update_header_stack(stack, "## MEMORANDUM OF UNDERSTANDING 22") == (
        "MEMORANDUM OF UNDERSTANDING 22"
    )
    assert indexing._update_header_stack(stack, "## APPENDIX A TO MOU") == (
        "MEMORANDUM OF UNDERSTANDING 22 > APPENDIX A TO MOU"
    )
    assert indexing._update_header_stack(stack, "## APPENDIX B TO MOU 22") == (
        "MEMORANDUM OF UNDERSTANDING 22 > APPENDIX B TO MOU 22"
    )
    stack = [(2, "MEMORANDUM OF UNDERSTANDING 35"), (2, "APPENDIX 4, CLAUSE 2.2 OF THE MAIN AGREEMENT.")]
    assert indexing._update_header_stack(stack, "## APPENDIX A - SEASONAL REGULAR EMPLOYEES") == (
        "MEMORANDUM OF UNDERSTANDING 35 > APPENDIX A - SEASONAL REGULAR EMPLOYEES"
    )


def _agreement_breadcrumbs() -> list[tuple[str, str]]:
    import indexing

    stack: list[tuple[int, str]] = []
    return [
        (line.strip(), indexing._update_header_stack(stack, line.strip()))
        for line in AGREEMENT_TEXT.splitlines()
        if indexing._parse_atx_heading(line.strip()) is not None
    ]


@pytest.mark.parametrize(
    "clause",
    [
        "11.2", "11.3", "11.4", "11.5",
        "25.8", "25.9", "25.10", "25.11",
        "27.24", "27.25", "27.26", "27.27", "27.28", "27.29",
    ],
)
def test_clause_after_a_prose_appendix_reference_stays_in_its_article(clause):
    crumbs = [crumb for line, crumb in _agreement_breadcrumbs() if line.startswith(f"## {clause} ")]
    assert crumbs
    for crumb in crumbs:
        assert crumb.startswith(f"ARTICLE {clause.split('.')[0]} "), crumb


def test_prose_references_never_become_headings():
    crumbs = dict(_agreement_breadcrumbs())
    prose = [line for line in crumbs if line.startswith(("## Appendix ", "## Memorandum of Understanding "))]
    assert len(prose) >= 9
    for line in prose:
        assert line.lstrip("# ").upper() not in crumbs[line]
    assert crumbs["## appendix"] == "APPENDIX 1"


@pytest.mark.parametrize("heading", ["## Appendix A", "## Appendix A: Forms", "## Appendix 2 - Pay Grids"])
def test_title_case_appendix_heading_is_still_a_heading(heading):
    import indexing

    assert indexing._update_header_stack([], heading) == heading.lstrip("# ").upper()


@pytest.mark.parametrize("clause", ["11.2", "25.8", "25.10", "27.24", "27.28"])
def test_search_excerpt_of_a_clause_after_a_prose_reference_accepts_its_citation(clause):
    heading, crumb = next((ln, c) for ln, c in _agreement_breadcrumbs() if ln.startswith(f"## {clause} "))
    start = AGREEMENT_TEXT.index(heading)
    body = AGREEMENT_TEXT[start : AGREEMENT_TEXT.index("\n## ", start + 1)].strip()
    quote = _first_quote(body)
    excerpts = llm_service._parse_context_excerpts(_make_raw_context(crumb, body))
    assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [Article {clause}].', "", excerpts) is None


def test_memorandum_named_inside_a_heading_does_not_scope_the_excerpt():
    heading, crumb = next((ln, c) for ln, c in _agreement_breadcrumbs() if ln.startswith("### Pursuant to Memorandum"))
    assert crumb.startswith("ARTICLE 28 ")
    start = AGREEMENT_TEXT.index(heading)
    body = AGREEMENT_TEXT[start : AGREEMENT_TEXT.index("# ARTICLE 29", start)].strip()
    excerpts = llm_service._parse_context_excerpts(_make_raw_context(crumb, body))
    quote = _first_quote(body)
    assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [Article 28].', "", excerpts) is None


def _raw_verdict(crumb: str, body: str, citation: str) -> str | None:
    excerpts = llm_service._parse_context_excerpts(_make_raw_context(crumb, body))
    return llm_service._evaluate_claim_grounding(f'It states "{body}" [{citation}].', "", excerpts)


def test_continuation_window_takes_its_clause_from_the_label():
    crumb, body = "MEMORANDUM OF UNDERSTANDING 3 > DEFINITIONS > 1.1 BOARD", "The allowance is paid for each day worked away"
    assert _raw_verdict(crumb, body, "MOU 3, Clause 1.1") is None
    assert _raw_verdict(crumb, body, "MOU 3") is None
    assert _raw_verdict(crumb, body, "MOU 3, Clause 1.2") is not None
    assert _raw_verdict(crumb, body, "Article 1.1") is not None


@pytest.mark.parametrize("citation", ["MOU 22", "Appendix B"])
def test_continuation_window_of_a_memorandum_appendix_accepts_both_names(citation):
    crumb, body = "MEMORANDUM OF UNDERSTANDING 22 > APPENDIX B TO MOU 22", "The allowance is paid for each day worked away"
    assert _raw_verdict(crumb, body, citation) is None
    assert _raw_verdict(crumb, body, "MOU 3") is not None


def test_full_agreement_mode_keeps_a_memorandum_appendix_inside_its_memorandum(monkeypatch):
    from test_full_agreement import PATHS

    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([]))
    for start, end, valid, wrong in [
        ("## APPENDIX B TO MOU 22", "## MEMORANDUM OF UNDERSTANDING 25", ["MOU 22", "Appendix B"], "MOU 25"),
        ("## APPENDIX A - SEASONAL", "## MEMORANDUM OF UNDERSTANDING 36", ["MOU 35", "Appendix A"], "MOU 36"),
    ]:
        quote = _first_quote(_extract_section(start, end))
        for citation in valid:
            assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [{citation}].', "", excerpts) is None
        assert llm_service._evaluate_claim_grounding(f'It states "{quote}" [{wrong}].', "", excerpts) is not None


@pytest.mark.parametrize(("clause", "grounded"), [("1.1", True), ("1.2", False)])
def test_blockquote_attribution_narrows_quotes_that_share_a_line(clause, grounded):
    first, second = "The employer will pay the full allowance", "for each day worked away from home base"
    context = _make_raw_context("MEMORANDUM OF UNDERSTANDING 3 > 1.1 BOARD", f"## 1.1 Board\n\n{first} {second}.")
    support = f'> "{first}" [MOU 3] "{second}" [MOU 3]\n— MOU 3, Clause {clause}'
    excerpts = llm_service._parse_context_excerpts(context)
    verdict = llm_service._evaluate_claim_grounding("Allowances are paid.", support, excerpts)
    assert (verdict is None) is grounded
