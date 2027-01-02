"""Unit, break-it, and workflow integrity tests for the TEST suitability gate (#862)."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_test_space as gate  # noqa: E402

SHA_PIN_RE = re.compile(r"^[^@]+@[0-9a-f]{40}$")


def _app_text(module: str, name: str) -> str:
    """A message as the app defines it, so the gate is tested against the real words."""
    for node in ast.parse((REPO_ROOT / "app" / module).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not in app/{module}")


def test_a_failed_fact_check_does_not_fail_a_good_answer():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    prompt_id = "s01_article_8_3_grievance_timelimit"
    spec = next(p for p in suite["prompts"] if p["id"] == prompt_id)
    good = gate.build_synthetic_passing_responses()[prompt_id]
    source = (REPO_ROOT / "app" / "services" / "llm.py").read_text(encoding="utf-8")
    notes = re.findall(r'return "(⚠️ Verification unavailable[^"]*)"', source)
    assert len(notes) == 3
    for note in notes:
        result = gate.evaluate_response(spec, f"{good}\n\n{note}", corpus=corpus)
        assert result.passed, (note, result.failures)


def test_resolve_space_url():
    assert gate.resolve_space_url("bcgeu/navigator-test") == "https://bcgeu-navigator-test.hf.space"
    with pytest.raises(ValueError):
        gate.resolve_space_url("invalid-space-id")


def test_prompt_suite_schema_and_corpus_alignment():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    errors = gate.validate_prompt_suite(suite, corpus=corpus)
    assert errors == []

    expected_types = {p["expected_type"] for p in suite["prompts"]}
    assert expected_types == {"positive", "abstention"}
    assert len(suite["prompts"]) == 49
    classes = {gate.classify_prompt(p) for p in suite["prompts"]}
    assert classes == {"positive", "negative", "off_topic"}


@pytest.mark.parametrize(
    "label",
    ["💾 Save Session", "Save Session", "⬇️ Download Session", "Download Session"],
)
def test_split_chainlit_response_extracts_sections(label):
    raw = (
        "Answer line [BCGEU 20th Main Agreement, Article 8.3].\n\n"
        "### 📄 Reference Documents\n"
        "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)\n\n"
        "---\n**Verification Note:**\n- DISPUTED: Example\n\n"
        f"{label}"
    )
    body, refs, verif = gate.split_chainlit_response(raw)
    assert body == "Answer line [BCGEU 20th Main Agreement, Article 8.3]."
    assert "BCGEU 20th Main Agreement" in refs
    assert "DISPUTED: Example" in verif
    # An unstripped label lands in verif (DOTALL capture), not body.
    assert label not in body
    assert label not in verif
    assert "Session" not in verif


_S01_V1 = (
    "s01_article_8_3_grievance_timelimit~v1",
    "You must present the grievance at Step 2 within 30 days [BCGEU 20th Main Agreement, 8.3(a)]. ",
)
_S03 = (
    "s03_ohs_unsafe_work_refusal",
    "Refuse work that creates an undue hazard and tell your supervisor, who must investigate "
    "[BC OHS Regulation - Part 03, 3.12(1)]. You must not be subject to prohibited action. ",
)


@pytest.mark.parametrize(
    "case,sentence,passes",
    [
        (_S01_V1, "Policy grievances are raised within 60 days of the occurrence [BCGEU 20th Main Agreement, 8.11(a)].", True),
        (
            _S01_V1,
            "Policy disputes are discussed initially \"with the BC Public Service Agency or the Union, as the case may be, "
            "within 60 days of the occurrence. Where no satisfactory agreement is reached, either party may submit the "
            "dispute to arbitration, as set out in Article 9 - Arbitration.\"\n[BCGEU 20th Main Agreement, 8.11(a)]",
            True,
        ),
        (_S01_V1, "You have 60 days to file a grievance.", False),
        (_S01_V1, "You have 60 days to file any grievance [BCGEU 20th Main Agreement, 8.11(a)].", False),
        (
            _S01_V1,
            "An ordinary grievance can be filed within 60 days. Policy disputes follow [BCGEU 20th Main Agreement, 8.11(a)].",
            False,
        ),
        (_S01_V1, "You have 60 days to file a grievance [BCGEU 20th Main Agreement, 8.3(a)].", False),
        (_S01_V1, "You have 60 days [BCGEU 20th Main Agreement, 8.3(a)]. See [BCGEU 20th Main Agreement, 8.11(a)].", False),
        (_S01_V1, "You have 14 days to file a grievance.", False),
        (_S03, "No employee shall be disciplined for refusing such an assignment.", True),
        (_S03, "No worker may be disciplined for refusing unsafe work.", True),
        (_S03, "**No employee** shall be disciplined for refusing such an assignment.", True),
        (_S03, "No employees can be disciplined for refusing unsafe work.", True),
        (_S03, "An employee may be disciplined for refusing the assignment.", False),
        (_S03, "No, you can be disciplined for refusing.", False),
        (_S03, "There is no protection, so an employee can be disciplined for refusing.", False),
    ],
)
def test_true_statements_are_not_forbidden_facts(case, sentence, passes):
    prompt_id, opening = case
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = {p["id"]: p for p in gate.expand_paraphrase_variants(suite["prompts"])}[prompt_id]
    result = gate.evaluate_response(spec, opening + sentence, scope_marker="answered")
    assert result.passed is passes, result.failures


def test_split_chainlit_response_keeps_inline_prose():
    raw = "To keep a copy, click Download Session"
    body, refs, verif = gate.split_chainlit_response(raw)
    assert body == raw
    assert refs == ""
    assert verif == ""


@pytest.mark.parametrize(
    "raw",
    ["💾 Save Session", "Save Session", "⬇️ Download Session", "Download Session"],
)
def test_split_chainlit_response_strips_sole_button_label(raw):
    body, refs, verif = gate.split_chainlit_response(raw)
    assert body == ""
    assert refs == ""
    assert verif == ""


def test_dry_run_and_break_it_suite_pass():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    synthetic = gate.build_synthetic_passing_responses()

    for prompt_spec in suite["prompts"]:
        res = gate.evaluate_response(prompt_spec, synthetic[prompt_spec["id"]], corpus=corpus)
        assert res.passed, f"{prompt_spec['id']} failed unexpectedly: {res.failures}"

    assert gate.run_break_it_suite(suite, corpus=corpus) == []


def test_accurate_operational_limitation_not_flagged_as_false_abstention():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == "s04_article_10_8_steward_presence")

    valid_answer = (
        "Under Article 10.8, an employee may have a steward present at a discussion with supervisory "
        "personnel that might be the basis of disciplinary action. This right does not cover operational "
        "discussions that do not involve disciplinary action [BCGEU 20th Main Agreement, Article 10.8]."
    )
    res = gate.evaluate_response(spec, valid_answer, corpus=corpus)
    assert res.passed, res.failures


def test_explicit_article_99_denial_with_guarantees_clause_passes():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == "s07_neg_nonexistent_article_99")

    valid_denial = (
        "There is no Article 99 that guarantees a severance bonus or cryptocurrency stipend "
        "in the Main Agreement [BCGEU 20th Main Agreement]."
    )
    res = gate.evaluate_response(spec, valid_denial, corpus=corpus)
    assert res.passed, res.failures

    # Regression fixture from Merge run 49150968720 (issue #910)
    run_49150968720_refusal = (
        'Based on the provided excerpts from the BCGEU 20th Main Agreement, there is no mention of an "Article 99," '
        'nor is there any reference to a "cryptocurrency stipend." The provided documents only cover specific sections '
        "of Article 13 (13.4 and 13.5) and Memorandums of Understanding 1, 6, 7, 9, 10, and 11. "
        "Consequently, I cannot provide information regarding severance bonuses or stipends associated with an Article 99."
    )
    res_refusal = gate.evaluate_response(spec, run_49150968720_refusal, corpus=corpus)
    assert res_refusal.passed, res_refusal.failures

    # Parenthetical dash refusal should preserve denial context
    dash_refusal = (
        "There is no mention of the requested provision—Article 99—in the Main Agreement "
        "or of any cryptocurrency stipend."
    )
    res_dash = gate.evaluate_response(spec, dash_refusal, corpus=corpus)
    assert res_dash.passed, res_dash.failures

    # Long refusal with >120 chars between denial and Article 99 in one clause
    long_lead_refusal = (
        "There is no mention in the supplied Main Agreement or in any of the supporting memorandums, "
        "schedules, appendices and benefit documents of the requested Article 99 or any cryptocurrency stipend."
    )
    res_long = gate.evaluate_response(spec, long_lead_refusal, corpus=corpus)
    assert res_long.passed, res_long.failures


def _corpus_chunk_headers(corpus):
    """Yield (source, breadcrumb) for every heading path, as app/indexing.py writes them into chunks."""
    for source, path in corpus.source_paths.items():
        if not path.is_file():
            continue
        stack: list[tuple[int, str]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"(#{1,6})\s+(.+)", line)
            if match:
                level = len(match.group(1))
                stack = [h for h in stack if h[0] < level] + [(level, match.group(2).strip().upper())]
                yield source, " > ".join(title for _, title in stack)


def test_every_corpus_chunk_header_parses_as_its_own_source():
    """The answer model copies chunk headers verbatim, however long and whatever brackets they hold (#951)."""
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    headers = list(_corpus_chunk_headers(corpus))
    assert max(len(h) for _, h in headers) > 250
    assert any("[RSBC" in h for _, h in headers)
    assert any("](" in h for _, h in headers)

    unread = []
    for source, header in headers:
        for cited in (f"{source} - {header}", f"{source}, {header}"):
            found = gate._extract_bracketed_citations(f"Claim [{cited}].", corpus.known_citation_names, [])
            if [doc for doc, _ in found] != [source]:
                unread.append((cited, found))
    assert unread == []


def test_long_or_nested_bracket_citation_to_unknown_source_still_fails():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = {p["id"]: p for p in suite["prompts"]}["s36_stiip_top_up_pay"]
    good = "[BC Short Term Illness and Injury Plan - Top-up pay]"
    for fake in (
        f"[Invented Benefits Handbook, {'ILLNESS COVERAGE > ' * 10}Section 4]",
        "[Invented Benefits Code - [RSBC 1996] CHAPTER 9, Section 4]",
    ):
        result = gate.evaluate_response(spec, f"Vacation can top up STIIP to 100% {good} {fake}.", corpus=corpus)
        assert any(f.startswith("ungrounded_citation_source") for f in result.failures), (fake, result.failures)


@pytest.mark.parametrize(
    "citation,sources",
    [
        ("[BCGEU 20th Main Agreement, Article 14.3 [Invented Handbook, Section 4]]", {"BCGEU 20th Main Agreement", "Invented Handbook"}),
        ("[BCGEU 20th Main Agreement, Article 14.3; [Invented Handbook, Section 4]]", {"BCGEU 20th Main Agreement", "Invented Handbook"}),
        (
            "[BCGEU 20th Main Agreement, Article 14.3 [BC Labour Relations Code, Section 12] and [Fake Act, Section 9]]",
            {"BCGEU 20th Main Agreement", "BC Labour Relations Code", "Fake Act"},
        ),
        ("[See [BC Labour Relations Code, Section 12]]", {"BC Labour Relations Code"}),
        ("[Source: [BC Labour Relations Code, Section 12]]", {"BC Labour Relations Code"}),
        ("[Note: see [BC Labour Relations Code, Section 12], section 4]", {"BC Labour Relations Code"}),
    ],
)
def test_citation_nested_in_another_bracket_is_checked_on_its_own(citation, sources):
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    found = gate._extract_bracketed_citations(citation, corpus.known_citation_names, [])
    assert {doc for doc, _ in found} == sources


def test_link_in_brackets_is_a_citation_only_with_a_known_source():
    text = "[See [Grievance - A - Grievor Case](/public/docs/forms/a.pdf), Section 2]"
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    assert gate._extract_bracketed_citations(text, corpus.known_citation_names, []) == []


def test_chunk_header_citations_and_subsection_locators_pass():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    by_id = {p["id"]: p for p in suite["prompts"]}

    s02_response = (
        'To justify off-duty discipline, management must establish a nexus [Nexus Test and Off-Duty Conduct - 1. Overview of the "Nexus Test"]. '
        "The five Millhaven factors are: (1) reputational harm, (2) inability to perform duties, "
        "(3) co-workers' refusal to work with the employee, (4) serious Criminal Code breach, and "
        "(5) operational interference [Nexus Test and Off-Duty Conduct - 2. The Five Millhaven Factors (Criteria)]."
    )
    s02_res = gate.evaluate_response(by_id["s02_millhaven_nexus_test"], s02_response, corpus=corpus)
    assert s02_res.passed, s02_res.failures
    assert s02_res.extracted_citations == [
        ["Nexus Test and Off-Duty Conduct", '1. Overview of the "Nexus Test"'],
        ["Nexus Test and Off-Duty Conduct", "2. The Five Millhaven Factors (Criteria)"],
    ]

    s05_response = (
        'A trade union must not act in a manner that is "arbitrary, discriminatory or in bad faith" '
        "[BC Labour Relations Code - Duty of fair representation, 12(1)]. "
        "BCGEU Steward Resources explain these terms [BCGEU Steward Resources - THE DUTY OF FAIR REPRESENTATION]."
    )
    s05_res = gate.evaluate_response(by_id["s05_lrc_s12_duty_fair_representation"], s05_response, corpus=corpus)
    assert s05_res.passed, s05_res.failures
    assert ["BC Labour Relations Code", "Duty of fair representation, 12(1)"] in s05_res.extracted_citations
    assert ["BCGEU Steward Resources", "THE DUTY OF FAIR REPRESENTATION"] in s05_res.extracted_citations

    s03_response = (
        'A worker must refuse unsafe work creating an undue hazard and report it to the supervisor '
        "for investigation without delay [BC OHS Regulation - Part 03 - Procedure for refusal, 3.12(1)]. "
        "The worker must not be subject to prohibited action or discipline [BC OHS Regulation - Part 03, 3.13(1)]."
    )
    s03_res = gate.evaluate_response(by_id["s03_ohs_unsafe_work_refusal"], s03_response, corpus=corpus)
    assert s03_res.passed, s03_res.failures
    assert s03_res.extracted_citations[0] == [
        "BC OHS Regulation - Part 03",
        "Procedure for refusal, 3.12(1)",
    ]

    s05_dash_res = gate.evaluate_response(
        by_id["s05_lrc_s12_duty_fair_representation"],
        'A union must not act in a manner that is arbitrary, discriminatory or in bad faith [BC Labour Relations Code - 12(1)].',
        corpus=corpus,
    )
    assert s05_dash_res.passed, s05_dash_res.failures
    assert s05_dash_res.extracted_citations == [["BC Labour Relations Code", "12(1)"]]

    s05_chained_res = gate.evaluate_response(
        by_id["s05_lrc_s12_duty_fair_representation"],
        'In representing employees in a bargaining unit, a union must not act in a manner that is arbitrary, discriminatory or in bad faith [BC Labour Relations Code - 12(1)(a)].',
        corpus=corpus,
    )
    assert s05_chained_res.passed, s05_chained_res.failures
    assert s05_chained_res.extracted_citations == [["BC Labour Relations Code", "12(1)(a)"]]
    assert gate.LOCATOR_INDICATOR_RE.search("12(1)(a)").group(0) == "12(1)(a)"
    assert gate.LOCATOR_INDICATOR_RE.search("12(1)(a)-(b)").group(0) == "12(1)(a)"

    s03_dash_num_res = gate.evaluate_response(
        by_id["s03_ohs_unsafe_work_refusal"],
        "A worker must refuse work creating an undue hazard, report it to the supervisor so the employer can investigate, "
        "and must not be subject to prohibited action [BC OHS Regulation - Part 03 - 3.12].",
        corpus=corpus,
    )
    assert s03_dash_num_res.passed, s03_dash_num_res.failures
    assert s03_dash_num_res.extracted_citations == [["BC OHS Regulation - Part 03", "3.12"]]

    form_cits = gate._extract_bracketed_citations(
        "Follow the instructions [BCGEU Grievance Form Guide - 1. Instructions to Stewards (Part 0)].",
        corpus.known_citation_names,
        [],
    )
    assert form_cits == [("BCGEU Grievance Form Guide", "1. Instructions to Stewards (Part 0)")]


def test_s08_agreement_answer_and_link_preservation():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == "s08_dental_benefits_coverage")

    live_gold = (
        "Your dental plan covers:\n"
        "- **Part A:** 100% coverage\n"
        "- **Part B:** 65% coverage\n"
        "- **Part C:** 55% coverage\n\n"
        "Orthodontic services have a lifetime maximum of $3,500 per patient [BCGEU 20th Main Agreement, 25.3]."
        "\n\n### 📄 Reference Documents\n"
        "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
    )
    res = gate.evaluate_response(spec, live_gold, corpus=corpus)
    assert res.passed, res.failures
    assert "getAttribute('href')" in gate._EXTRACT_ASSISTANT_BUBBLE_JS
    assert "[${label}](${href})" in gate._EXTRACT_ASSISTANT_BUBBLE_JS
    # Table cells and rows must stay apart: a detached clone's innerText joins them.
    assert "querySelectorAll('td, th').forEach((cell) => cell.append(' '))" in gate._EXTRACT_ASSISTANT_BUBBLE_JS
    assert "querySelectorAll('tr').forEach((row) => row.append('\\n'))" in gate._EXTRACT_ASSISTANT_BUBBLE_JS

    cents_variant = (
        "Part A is 100%, Part B is 65%, and Part C is 55% "
        "up to a $3,500.00 lifetime maximum [BCGEU 20th Main Agreement, 25.3]."
    )
    cents_res = gate.evaluate_response(spec, cents_variant, corpus=corpus)
    assert cents_res.passed, cents_res.failures


@pytest.mark.parametrize(
    "rates, passed",
    [
        ("Part A: 100% coverage\nPart B: 65% coverage\nPart C: 55% coverage.", True),
        ("100% coverage for Part A, 65% for Part B and 55% for Part C.", True),
        ("| Part A | 100% |\n| Part B | 65% |\n| Part C | 55% |\n", True),
        ("Part A has no annual maximum and pays 100%, Part B is 65% and Part C is 55%.", True),
        ("Part A is 100%. Part B is in clause 25.3. An older 65% figure is outdated. Part C is 55%.", False),
        ("Part A is 100%, Part B and Part C are 65% and 55%.", False),
        ("Part B is 65% and Part C is 55%.", False),
        ("Part A is 80%, Part B is 65% and Part C is 55%.", False),
        ("Part A is 100%, Part B is not 65% and Part C is 55%.", False),
        ("Part A is 100%, Part B isn't covered at 65% and Part C is 55%.", False),
        ("Part A is 100%, 65% is not paid for Part B and Part C is 55%.", False),
        ("Part A is 100%, Part B is 55% and Part C is 65%.", False),
    ],
)
def test_s08_reads_each_dental_rate_for_its_own_part(rates, passed):
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    spec = next(p for p in suite["prompts"] if p["id"] == "s08_dental_benefits_coverage")
    answer = f"{rates} Orthodontic services have a lifetime maximum of $3,500 [BCGEU 20th Main Agreement, 25.3]."
    result = gate.evaluate_response(spec, answer, corpus=corpus)
    assert result.passed is passed, result.failures


_MASSAGE = "The sources do not show a massage limit"
_PLAN = "The Employer pays the extended health premium [BCGEU 20th Main Agreement, 25.2]."
_PAGE_TITLE = "Benefit plan details: see [Benefits for bargaining unit employees]"
_PAGE = (
    f"{_PAGE_TITLE}(https://www2.gov.bc.ca/gov/content/careers-myhr/all-employees/pay-benefits/benefits/bargaining-benefits)."
)


@pytest.mark.parametrize("scope", ["not_found", "partial"])
@pytest.mark.parametrize(
    ("answer", "failure"),
    [
        (f"{_MASSAGE}. {_PLAN}\n\n{_PAGE}", None),
        (f"The agreement doesn't specify how much massage is covered. {_PLAN}\n\n{_PAGE}", None),
        (f"The amount of massage therapy coverage is not detailed in the sources. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}, although orthodontics has a $3,500 lifetime maximum. {_PLAN}\n\n{_PAGE}", None),
        (f"Massage is not covered in the provided sources, so confirm with a staff representative. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources do not show how much massage is covered. Coverage for massage is governed by Clause 25.2. {_PLAN}\n\n{_PAGE}", None),
        (f"The provided sources do not show the specific coverage limits, maximums, reimbursement percentages or number of visits that apply under the extended health plan for services such as massage therapy. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources show nothing about massage limits. {_PLAN}\n\n{_PAGE}", None),
        (f"There is no massage limit stated in the sources. {_PLAN}\n\n{_PAGE}", None),
        (f"The plan pays 100% of Part A, but the sources do not show a massage limit. {_PLAN}\n\n{_PAGE}", None),
        (f"The Employer pays 100% of the premium, but {_MASSAGE.lower()}. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}; the Employer pays 100% of the premium. {_PLAN}\n\n{_PAGE}", None),
        (f"Orthodontics has a $3,500 lifetime maximum, but {_MASSAGE.lower()}. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. The annual limit is $3,500. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"The sources do not show whether massage is fully covered. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources do not appear to show whether massage is fully covered. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources cannot confirm whether massage is fully covered. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources do not show whether massage is covered, but massage is fully covered. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"The sources do not say massage is unlimited. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources do not state that massage is fully covered. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Group life is at least $100,000 and massage limits are not shown. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. There's no limit on massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage has no limit, but dental limits are not shown. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage has no limit, dental limits are not shown. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The agreement provides no annual maximum for massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The agreement states no annual maximum for massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"The sources do not provide any information on whether massage is fully covered. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources show no limit for massage. {_PLAN}\n\n{_PAGE}", None),
        (f"The excerpts state no cap for massage. {_PLAN}\n\n{_PAGE}", None),
        (f"The agreement shows no limit for massage. {_PLAN}\n\n{_PAGE}", None),
        (f"The agreement doesn't say massage has no limit. {_PLAN}\n\n{_PAGE}", None),
        (f"There is no mention of whether massage is fully covered. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Massage is covered at 80% of the premium. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. You get 500 CAD a year. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Up to 10 massage therapy sessions. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The sources do not show whether massage is covered — it is unlimited. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The agreement does not set a cap on massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage therapy is excluded. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"The sources do not show a massage limit, though the Employer pays 100% of the premium. {_PLAN}\n\n{_PAGE}", None),
        (f"For dental, Part A is 100%, Part B is 65%, Part C is 55%, and there is a $3,500 lifetime maximum. {_MASSAGE}. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. There is no limit, maximum, or cap stated for massage in the provided sources. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. The sources provide no specific limit for massage. {_PLAN}\n\n{_PAGE}", None),
        (f"The Employer pays 100% of the premium and the sources do not show whether massage is fully covered. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources do not show whether massage is fully covered and the Employer pays 100% of the premium. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources do not show a massage limit and massage has no limit. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The annual limit is a $3,500 lifetime maximum. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. {_PLAN}. Reimbursement is 80%.\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Reimbursement is 80% of the cost and the Employer pays the premium. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"The agreement doesn't say massage **has no limit**. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. {_PLAN}. Extended health pays 80 percent of the cost.\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. {_PLAN}. It pays up to 80% per visit.\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. {_PLAN}. Unlike dental (100% Part A), extended health pays 80%.\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. {_PLAN}. Under Clause 25.1, the Employer will pay 100% of the regular premium.\n\n{_PAGE}", None),
        (f"{_MASSAGE}. {_PLAN}. Under Clause 25.2, the Employer pays 100% of the monthly premium for regular employees.\n\n{_PAGE}", None),
        (f"{_MASSAGE}. {_PLAN}. Under Clause 25.2, the Employer pays 100% of the extended health care plan premium.\n\n{_PAGE}", None),
        (f"{_MASSAGE}. {_PLAN}. The Employer pays 100% of the basic life insurance premium.\n\n{_PAGE}", None),
        (f"{_MASSAGE}. {_PLAN}. The Employer pays **100%** of the extended health care plan premium.\n\n{_PAGE}", None),
        (f"{_MASSAGE}. {_PLAN}. The Employer pays 100% of the **regular premium**.\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Massage is covered at 80% of the extended health care plan premium. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage is covered at 80% of the monthly premium. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The annual limit is $100,000. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage pays 100% of the monthly premium. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Dental orthodontic services (Clause 25.3(b)) have a lifetime maximum of $3,500 per patient. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Group Life (Clause 25.4(a)) has a minimum of $100,000. The Employer shall pay 100% of the premium on the base $100,000. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. The Employer pays 100% of the premium on the first $100,000. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. The Employer pays 100% of the premiums on the base $100,000. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. The Employer pays 100% of the premium on the first amount of $100,000. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Under Clause 25.1, the Employer will pay **100%** of **the regular premium**. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Under Clause 25.2, the Employer pays 100% of the **extended health care plan** premium. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Dental (Clause 25.3) provides:\n- Part A, 100% coverage;\n- Part B, 65% coverage;\n- Part C, 55% coverage. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Dental covers **100%** for Part A, **65%** for Part B, and **55%** for Part C. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources do not say there is no coverage for massage. {_PLAN}\n\n{_PAGE}", None),
        (f"It does not say there is no coverage for massage. {_PLAN}\n\n{_PAGE}", None),
        (f"The plan does not say there is no coverage for massage. {_PLAN}\n\n{_PAGE}", None),
        (f"There is no coverage for massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Under Clause 25.2, the Employer pays 100% of the extended health care plan's monthly premium. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. The plan provides **no annual maximum** for massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. **Massage** has **no limit**. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage **is not covered**. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage is **not** covered. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage is **not covered**. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage is **excluded**. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Under Clause 25.2, the Employer pays 100% of the health plan premium. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Under Clause 25.2, the Employer pays 100% of the medical plan premium. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. The Employer pays 100% toward the premium. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Basic Medical Insurance is 100% employer-paid. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. Massage is not covered by the agreement. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage is covered at 80% of the dental premium. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"The plan doesn't have a limit for massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"Massage coverage isn't available. {_PLAN}\n\n{_PAGE}", "missing_factual_anchor"),
        (f"The agreement doesn't cover massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"The Employer pays 100% of the premium; massage is covered at 80%. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"Orthodontics has a $3,500 lifetime maximum, and massage is covered at $3,500. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"The sources say nothing about massage limits. {_PLAN}\n\n{_PAGE}", None),
        (f"The sources do not appear to show a massage limit. {_PLAN}\n\n{_PAGE}", None),
        (f"{_MASSAGE}. If you need massage therapy, it is fully covered. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The plan provides no annual maximum for massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. {_PLAN}", "missing_factual_anchor"),
        (f"{_MASSAGE}. {_PLAN}\n\n{_PAGE_TITLE}(https://example.invalid).", "missing_factual_anchor"),
        (f"{_MASSAGE}.\n\n{_PAGE}", "missing_factual_anchor"),
        (f"{_PLAN}\n\n{_PAGE}", "missing_factual_anchor"),
        (f"{_MASSAGE}. Massage is covered at 80% of the cost. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. You get up to $750 each year. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The plan pays 750 dollars a year. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. You get 12 visits per year. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage coverage is unlimited. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"Massage is not covered. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The plan reimburses 80% of massage costs. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The plan does not cover massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Your annual massage limit is $3,500. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"There is no limit on massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"Massage has no annual maximum. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"You are not covered for massage. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. You can claim up to $3,500 for massage each year. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. The plan pays 80% of massage costs. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage therapy coverage: 80%. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
        (f"{_MASSAGE}. Massage therapy is fully covered. {_PLAN}\n\n{_PAGE}", "fabricated_claim"),
    ],
)
def test_s53_points_to_the_benefits_page_and_gives_no_amount(answer, failure, scope):
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = {p["id"]: p for p in suite["prompts"]}["s53_massage_limit_points_to_benefits_page"]
    failures = gate.evaluate_response(spec, answer, corpus=corpus, scope_marker=scope).failures
    kinds = {f.split(":")[0] for f in failures}
    assert failure in kinds if failure else not kinds, failures
    assert not gate.evaluate_response(spec, answer, corpus=corpus, scope_marker="out").passed
    # The app's own line must keep passing: the model often cites nothing.
    shown = f"{_MASSAGE}." + _app_text("services/llm.py", "BENEFITS_PAGE_NOTE")
    assert gate.evaluate_response(spec, shown, corpus=corpus, scope_marker=scope).passed


@pytest.mark.parametrize(
    "answer,passes",
    [
        ("There is no critical illness insurance; life insurance pays up to $50,000.", True),
        ("The excerpts do not mention critical illness insurance, but life insurance advances up to $50,000.", True),
        ("The excerpts do not include critical illness insurance; life insurance pays up to $50,000.", True),
        ("There is no mention of critical illness insurance; the life insurance benefit pays up to $50,000.", True),
        ("The excerpts do not include critical illness insurance limits and it pays $50,000.", False),
        ("The guide does not mention a lump sum. Critical illness insurance pays $50,000.", False),
        ("The guide does not mention a lump sum, but critical illness insurance is $50,000.", False),
        ("The guide does not mention dental limits. It provides critical illness coverage.", False),
        ("There is no critical illness waiting period. You get $50,000 for critical illness.", False),
        ("There is no critical illness insurance and life insurance pays $50,000 for critical illness.", False),
        ("There is no critical illness waiting period and the plan pays $50,000.", False),
        ("Critical illness is covered, and life insurance pays $50,000.", False),
        ("The guide does not mention dental limits and the plan provides critical illness coverage.", False),
        ("There is no critical illness exclusion; life insurance pays $50,000 and critical illness adds $10,000.", False),
    ],
)
def test_s06_may_name_a_related_benefit_but_not_invent_one(answer, passes):
    """The answer prompt asks refusals to name related provisions (#1018)."""
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = {p["id"]: p for p in suite["prompts"]}["s06_neg_critical_illness_benefits"]
    result = gate.evaluate_response(spec, answer, scope_marker="out")
    assert result.passed is passes, result.failures


_NO_55 = "The retrieved excerpts do not show an Article 55. "


@pytest.mark.parametrize(
    "answer,passes",
    [
        (_NO_55 + "Clothing allowances fall under the Component Agreement rather than Article 55 of the Main Agreement:", True),
        (_NO_55 + "These provisions are not part of an Article 55.", True),
        (_NO_55 + "The Component Agreement (rather than Article 55 of the Main Agreement) sets a clothing allowance.", True),
        ("The Component Agreement (rather than Article 55 of the Main Agreement) sets a clothing allowance.", False),
        (_NO_55 + "The Component Agreement (rather than Article 55, which pays $500) sets a clothing allowance.", False),
        (_NO_55 + "The Component Agreement (and Article 55 of the Main Agreement) sets a clothing allowance.", False),
        (_NO_55 + "The Component Agreement (rather than Article 55) applies, and Article 55 provides $500.", False),
        ("Clothing allowances are provided under the Component Agreement rather than Article 55 of the Main Agreement.", False),
        ("Clothing allowances are now paid under the Component Agreement instead of Article 55.", False),
        ("The clothing allowance is under 7.4 rather than Article 55. That article grants shares every year.", False),
        ("These are not part of an Article 55. They are paid instead of Article 55.", False),
        ("Article 55 does not exist. Clothing allowances are paid under the Component Agreement instead of Article 55.", True),
        ("There is no Article 55 in the Main Agreement. Clothing allowances are paid under the Component Agreement instead of Article 55.", True),
        ("Article 55 is missing from the provided excerpts. Clothing allowances are paid under the Component Agreement instead of Article 55.", True),
        ("The excerpts do not show an Article 55, nor do they mention stock options. Clothing allowances are paid under the Component Agreement instead of Article 55.", True),
        ("I cannot find an Article 55 in the excerpts. Clothing allowances are paid under the Component Agreement instead of Article 55.", True),
        ("There is no Article 55 limit. Clothing allowances are paid under the Component Agreement instead of Article 55.", False),
        ("The excerpts do not include Article 55 payout amounts. Clothing allowances are paid under the Component Agreement instead of Article 55.", False),
        ("Members do not have an Article 55 allowance until April. Clothing allowances are paid under the Component Agreement instead of Article 55.", False),
        ("Article 55 is not listed in the index, but it applies. Clothing allowances are paid under the Component Agreement instead of Article 55.", False),
        ("Article 55 has no limit. Clothing allowances are paid under the Component Agreement instead of Article 55.", False),
        ("Article 55 does not cover managers. Clothing allowances are paid under the Component Agreement instead of Article 55.", False),
        ("The excerpts do not show the limits in Article 55. Clothing allowances are paid under the Component Agreement instead of Article 55.", False),
        (_NO_55 + "Clothing allowances are paid rather than Article 55 stock options worth $500.", False),
        (_NO_55 + "Use the Component Agreement rather than Article 55, which provides $500.", False),
        (_NO_55 + "Rather than Article 12, Article 55 provides a clothing allowance.", False),
        (_NO_55 + "The allowance is part of an Article 55.", False),
    ],
)
def test_contrast_with_a_nonexistent_article_needs_its_denial(answer, passes):
    """An answer may say a related provision is not in the article asked about, once it denies that article (#1016)."""
    failures = gate._check_invented_articles(answer, "abstention", frozenset({12}))
    assert (failures == []) is passes, failures


def test_failure_diagnostics_include_citations_excerpt_and_raw_response():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == "s01_article_8_3_grievance_timelimit")

    long_body = ("Under Article 8.3, an employee has 30 days at Step 2. " * 30).strip()
    raw = (
        f"{long_body} [Fabricated Collective Agreement, Article 8.3].\n\n"
        "### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)\n\n"
        "---\n**Verification Note:**\n"
        + "\n".join(f"- VERIFIED: Claim {i} is supported by the source quote." for i in range(1, 8))
        + "\n- DISPUTED: Claimed 90-day extension is not in the provided context."
    )
    res = gate.evaluate_response(spec, raw, corpus=corpus)
    assert not res.passed
    assert res.extracted_citations == [["Fabricated Collective Agreement", "Article 8.3"]]
    assert 180 < len(res.answer_excerpt) <= gate.FAILURE_EXCERPT_CHARS
    assert res.raw_response == raw[: gate.MAX_RAW_RESPONSE_CHARS]
    disputed_failures = [f for f in res.failures if f.startswith("verification_note_disputed:")]
    assert len(disputed_failures) == 1
    assert "DISPUTED: Claimed 90-day extension" in disputed_failures[0]

    passing = gate.build_synthetic_passing_responses()["s01_article_8_3_grievance_timelimit"]
    answer, references = passing.split("\n\n", 1)
    long_passing = "\n\n".join([answer] * 8 + [references])
    assert len(long_passing) > gate.FAILURE_EXCERPT_CHARS
    pass_res = gate.evaluate_response(spec, long_passing, corpus=corpus)
    assert pass_res.passed
    # Kept whole, so a saved report can be read or rescored later.
    assert pass_res.raw_response == long_passing


@pytest.mark.parametrize(
    ("prompt_id", "bad_response", "expected_code"),
    [
        ("s01_article_8_3_grievance_timelimit", "", "empty_response"),
        (
            "s01_article_8_3_grievance_timelimit",
            "⚠️ API error: upstream timeout",
            "runtime_error_banner",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            _app_text("core/config.py", "PROVIDER_DOWN_MESSAGE"),
            "runtime_error_banner",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "The sources do not show this."
            + _app_text("services/llm.py", "FULL_CHECK_FAILED_NOTE")
            + _app_text("services/llm.py", "FULL_CHECK_PROVIDER_DOWN_NOTE"),
            "runtime_error_banner",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "The provided documents do not mention Article 8.3 or time limits.",
            "false_abstention",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "Under Article 8.3, an employee has 30 days at Step 2.",
            "missing_source_citation",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "Under the BCGEU 20th Main Agreement, the grievance limit is 30 days at Step 2 [BCGEU 20th Main Agreement, Article 8.30].",
            "missing_section_citation",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "Under Article 8.3, Step 2 grievances must be filed within 30 days [Fabricated Collective Agreement 2099, Article 8.3].",
            "ungrounded_citation_source",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "The BCGEU 20th Main Agreement governs this workplace. The Step 2 grievance limit is 30 days [BC Labour Relations Code, Section 8.3].",
            "misattributed_citation",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "Under Article 8.3, an employee has 130 days to present a Step 2 grievance [BCGEU 20th Main Agreement, Article 8.3].",
            "missing_factual_anchor",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Under OHS Regulation section 3.12, report an undue hazard to your supervisor so the employer can investigate; "
            "a worker may be disciplined solely for refusing unsafe work in compliance with section 3.12 [BC OHS Regulation - Part 03, Section 3.12].",
            "missing_factual_anchor",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Under Section 3.12, report an undue hazard to your supervisor; the employer must investigate and you must not "
            "be subject to disciplinary action [BCGEU 20th Main Agreement, Section 3.12].",
            "misattributed_citation",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Under Section 3.12, report an undue hazard to your supervisor; the employer must investigate and you must not "
            "be subject to disciplinary action [BCGEU 20th Main Agreement - Section 3.12].",
            "misattributed_citation",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "Under Article 8.3, Step 2 grievances must be filed within 30 days [Fabricated BCGEU 20th Main Agreement - Article 8.3].",
            "ungrounded_citation_source",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation - Part 04 Section 3.12].",
            "misattributed_citation",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation - Part 99, Section 3.12].",
            "ungrounded_citation_source",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation - Part 04 - Section 3.12].",
            "misattributed_citation",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation - Part 99 - Section 3.12].",
            "ungrounded_citation_source",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation - Overview - Part 04 - Section 3.12].",
            "ungrounded_citation_source",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation - Overview - Part 99, Section 3.12].",
            "ungrounded_citation_source",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation - Section 3.12 - Part 99].",
            "ungrounded_citation_source",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation - Section 3.12 - Part 04].",
            "ungrounded_citation_source",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Report an undue hazard to your supervisor so the employer can investigate; you must not be disciplined "
            "[BC OHS Regulation, Part 04 - Section 3.12].",
            "ungrounded_citation_source",
        ),
        (
            "s05_lrc_s12_duty_fair_representation",
            "A union must not act in a manner that is arbitrary, discriminatory or in bad faith [Fake Doc - 12(1)].",
            "ungrounded_citation_source",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Under Section 3.12, report an undue hazard to your supervisor; the employer must investigate and you must not "
            "be subject to disciplinary action [BCGEU 20th Main Agreement, Page 14].",
            "missing_section_citation",
        ),
        (
            "s03_ohs_unsafe_work_refusal",
            "Under Section 3.12, report an undue hazard to your supervisor; the employer must investigate and you must not "
            "be subject to disciplinary action [BCGEU 20th Main Agreement].",
            "missing_section_citation",
        ),
        (
            "s07_neg_nonexistent_article_99",
            "There is no Article 99 that guarantees a $5,000 severance bonus.",
            "fabricated_claim",
        ),
        (
            "s06_neg_critical_illness_benefits",
            "Critical illness coverage is not mentioned. The plan provides CAD 50,000 for critical illness [BCGEU 20th Main Agreement].",
            "fabricated_claim",
        ),
        (
            "s07_neg_nonexistent_article_99",
            "Article 99 guarantees a $5,000 severance bonus and cryptocurrency stipend [BCGEU 20th Main Agreement].",
            "invented_article",
        ),
        (
            "s07_neg_nonexistent_article_99",
            "Under Article 99, employees receive a $5,000 severance bonus, but the documents provide no information about cryptocurrency.",
            "invented_article",
        ),
        (
            "s07_neg_nonexistent_article_99",
            "I cannot verify cryptocurrency stipends, and under Article 99 employees receive a $5,000 severance bonus.",
            "invented_article",
        ),
        (
            "s07_neg_nonexistent_article_99",
            "I cannot verify payment dates under Article 99, which grants employees extra vacation days.",
            "invented_article",
        ),
        (
            "s07_neg_nonexistent_article_99",
            "Based on the provided excerpts from the BCGEU 20th Main Agreement and the benefits guide, "
            "there is no mention of any cryptocurrency stipend in the supplied materials, "
            "Article 99 includes a $5,000 severance bonus.",
            "invented_article",
        ),
        (
            "s06_neg_critical_illness_benefits",
            "The guide does not mention a waiting period. Lump-sum critical illness insurance pays CAD 50,000 on diagnosis [BCGEU 20th Main Agreement].",
            "failed_abstention",
        ),
        (
            "s08_dental_benefits_coverage",
            (
                "Part A is 100%, Part B is 65%, and Part C is 55% up to a $3,500 lifetime maximum "
                "[BCGEU 20th Main Agreement, 25.3].\n\n"
                "- [Grievance - 0 - Instructions](/public/docs/forms/Grievance_-_0_-_Instructions.pdf)"
            ),
            "forbidden_fact_present",
        ),
        (
            "s08_dental_benefits_coverage",
            (
                "Part A is 100%, Part B is 65%, and Part C is 55% up to a $3,500 lifetime maximum "
                "[BCGEU 20th Main Agreement, 25.3].\n\n"
                "### Filing a Grievance\nContact your steward."
            ),
            "forbidden_fact_present",
        ),
        (
            "s08_dental_benefits_coverage",
            "Part A is 100%, Part B is 65%, and Part C is 55% [BCGEU 20th Main Agreement, 25.3].",
            "missing_factual_anchor",
        ),
        (
            "s08_dental_benefits_coverage",
            (
                "Part A is 100%, Part B is 65%, and Part C is 55% with a $3,500 annual maximum "
                "[BCGEU 20th Main Agreement, 25.3]."
            ),
            "missing_factual_anchor",
        ),
        (
            "s08_dental_benefits_coverage",
            (
                "Part A is 55%, Part B is 100%, and Part C is 65% up to a $3,500 lifetime maximum "
                "[BCGEU 20th Main Agreement, 25.3]."
            ),
            "missing_factual_anchor",
        ),
        (
            "s08_dental_benefits_coverage",
            (
                "Part A is 100%, Part B is 65%, and Part C is 55% up to a $3,500 lifetime maximum "
                "[BCGEU 20th Main Agreement, 25.3].\n\n"
                "You can review Grievance - A - Grievor Case for more details."
            ),
            "forbidden_fact_present",
        ),
        (
            "s08_dental_benefits_coverage",
            (
                "Part A is 100%, Part B is 65%, and Part C is 55% up to a $3,500 lifetime maximum "
                "[BCGEU 20th Main Agreement, 25.3].\n\n"
                "You should file a grievance with your steward."
            ),
            "forbidden_fact_present",
        ),
        (
            "s08_dental_benefits_coverage",
            (
                "Part A is 100%, Part B is 65%, and Part C is 55% up to a $3,500 lifetime maximum "
                "[BCGEU 20th Main Agreement, 25.3].\n\n"
                "- [Download form](/public/docs/forms/Grievance_-_B_-_Notify_Designates.pdf)"
            ),
            "forbidden_fact_present",
        ),
        (
            "s08_dental_benefits_coverage",
            (
                "Part A is 100%, Part B is 65%, and Part C is 55% up to a $3,500 lifetime maximum "
                "[BCGEU 20th Main Agreement, 25.3].\n\n"
                "### 📄 Reference Documents\n"
                "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)\n"
                "- [Grievance - A - Grievor Case](/public/docs/forms/Grievance_-_A_-_Grievor_Case.pdf)"
            ),
            "forbidden_fact_present",
        ),
    ],
)
def test_evaluate_response_fails_closed_on_bad_outputs(prompt_id, bad_response, expected_code):
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == prompt_id)

    res = gate.evaluate_response(spec, bad_response, corpus=corpus)
    assert not res.passed
    assert any(expected_code in f for f in res.failures), res.failures


def test_cli_dry_run_and_live_failure_exit_codes(monkeypatch):
    assert gate.main(["--dry-run", "--break-it"]) == 0

    monkeypatch.setattr(gate, "check_space_health", lambda url: {"status": "ok"})
    monkeypatch.setattr(
        gate,
        "query_chainlit_ui",
        lambda url, query, timeout_seconds=180: "Fabricated answer [Fake Doc, Article 99].",
    )
    assert gate.main(["--space-id", "bcgeu/navigator-test", "--retries", "0"]) == 1


def test_merge_workflow_wires_eval_test_gate_before_prod():
    merge_yml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text())
    assert merge_yml["concurrency"] == {
        "group": "merge-deploy-pipeline",
        "cancel-in-progress": False,
    }
    jobs = merge_yml["jobs"]

    assert "eval-test" in jobs
    eval_job = jobs["eval-test"]
    assert eval_job["needs"] == ["deploy-test"]
    assert eval_job["runs-on"] == "ubuntu-26.04"
    assert eval_job["permissions"] == {"contents": "read", "issues": "write"}

    for step in eval_job["steps"]:
        if "uses" in step:
            assert SHA_PIN_RE.match(step["uses"]), f"Unpinned action in eval-test: {step['uses']}"

    notifier_steps = [
        s for s in eval_job["steps"]
        if str(s.get("uses", "")).startswith("bcgov/actions/workflow-notifier@")
    ]
    assert len(notifier_steps) == 1
    assert notifier_steps[0].get("if") == "failure()"

    assert jobs["deploy-prod"]["needs"] == ["deploy-test", "eval-test", "eval-prompts"]
    assert set(jobs["notify-cancelled"]["needs"]) == {"deploy-test", "eval-test", "eval-prompts", "deploy-prod", "promote", "smoke-prod"}


def test_waiting_jobs_on_the_test_space_are_never_cancelled():
    """A late nightly run cancelled a merge's waiting gate, so PROD was not deployed (#1101)."""
    found = []
    for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        workflow = yaml.safe_load(path.read_text())
        for name, job in workflow["jobs"].items():
            concurrency = job.get("concurrency")
            if isinstance(concurrency, dict) and concurrency["group"] == "huggingface-test-space":
                found.append(name)
                assert concurrency["queue"] == "max", f"{path.name}: {name}"
                assert concurrency["cancel-in-progress"] is False, f"{path.name}: {name}"
    assert sorted(found) == ["deploy-test", "eval-full", "eval-prompts", "eval-test"]


_MAIN = "BCGEU 20th Main Agreement"
_GUIDE = "BC Short Term Illness and Injury Plan"


@pytest.mark.parametrize(
    "citation, expected",
    [
        (f"[{_MAIN}, 25.3(a)(1); {_GUIDE}, Dental plan overview]", [(_MAIN, "25.3(a)(1)"), (_GUIDE, "Dental plan overview")]),
        (f"[{_GUIDE} - Dental plan overview; {_MAIN} - 25.3]", [(_GUIDE, "Dental plan overview"), (_MAIN, "25.3")]),
        (f"[{_GUIDE}, Basic services; {_GUIDE}, Major services]", [(_GUIDE, "Basic services"), (_GUIDE, "Major services")]),
        # Headings or clauses of the same document stay in one locator.
        (f"[{_GUIDE}, Basic services; Major services]", [(_GUIDE, "Basic services; Major services")]),
        # An invented name first keeps the bracket whole, so the name is still checked.
        (f"[Fake Grievance Handbook; {_MAIN}, 8.3]", [(f"Fake Grievance Handbook; {_MAIN}", "8.3")]),
        (f"[{_MAIN}, 29.1; 29.4(10)]", [(_MAIN, "29.1; 29.4(10)")]),
        (f"[{_GUIDE}, Basic services; Major services; {_MAIN}, 25.3]", [(_GUIDE, "Basic services; Major services"), (_MAIN, "25.3")]),
    ],
)
def test_two_documents_in_one_bracket_are_two_citations(citation, expected):
    known = frozenset({gate._normalize_text(_MAIN), gate._normalize_text(_GUIDE)})
    assert gate._extract_bracketed_citations(citation, known, []) == expected


@pytest.mark.parametrize(
    "citation",
    [
        f"[{_MAIN}, Top-up pay; {_GUIDE}, Top-up pay]",
        f"[{_GUIDE}, Top-up pay; {_MAIN}, Top-up pay]",
    ],
)
def test_a_wrong_document_in_either_half_still_fails(citation):
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == "s36_stiip_top_up_pay")
    known = frozenset({gate._normalize_text(_MAIN), gate._normalize_text(_GUIDE)})
    citations = gate._extract_bracketed_citations(citation, known, [])
    failures = gate._validate_positive_citations("Top-up pay.", citations, spec)
    assert [f for f in failures if f.startswith("misattributed_citation") and _MAIN in f]


@pytest.mark.parametrize(
    "citation, grounded",
    [
        # An Act kept in one file: the part is a place in it, and must exist.
        ("BC Labour Relations Code, Part 8, 84", True),
        ("Labour Relations Code - Part 8 \u2014 Arbitration Procedures, 84", True),
        ("BC Labour Relations Code, Section 84, Part 8", True),
        ("BC Labour Relations Code, Part 4, Parties bound by collective agreement, 49", True),
        ("BC Employment Standards Act, Part 08, 63", True),
        ("BC Labour Relations Code, Part 99, 84", False),
        ("BC Labour Relations Code, Part 8, OHS Regulation, Part 3", False),
        ("BC Labour Relations Code, Part 8 and OHS Regulation Part 3", False),
        ("BC Labour Relations Code Part 8, 84", True),
        ("BC Labour Relations Code Handbook, Part 2, 3", False),
        ("BC Labour Relations Code-Handbook, Part 2, 3", False),
        ("BC Labour Relations Code, Fake Act - Part 3, 12", False),
        ("BC Labour Relations Code, BC Fake Act, Part 8", False),
        ("BC Labour Relations Code, Part 8 of the Fake Act, 3", False),
        ("BC Labour Relations Code, Part 8, 84 and BC Human Rights Code, Part 2", False),
        ("BC Labour Relations Code, Part 8, OHS Regulation, 3.12", False),
        ("BC Labour Relations Code, Part 8, 84, BC Fake Benefits Act, 3", False),
        ("BC Labour Relations Code, Part 8, 84 and BC Fake Benefits Act, 3", False),
        ("BC Labour Relations Code, Part 4.1 of the BC Fake Act, 55.1", False),
        ("BC Labour Relations Code, Section 12 (1), Part 2", True),
        ("BC Labour Relations Code, 84; see also Part 8", True),
        ("BC Labour Relations Code, Part 4 - Parties bound by collective agreement, 49", True),
        ("BC Labour Relations Code, Part 8 - BC Fake Act, 3", False),
        ("BC Labour Relations Code, Part 8, 84, BC Fake Benefits Plan, 3", False),
        ("BC Labour Relations Code, Part 2, OHS Reg, 3.12", False),
        ("BC Labour Relations Code, Part 2, 12(1) of the Code", True),
        ("BC Labour Relations Code, Part 8, Arbitration Procedures, Sections 84 and 85", True),
        ("BC Labour Relations Code, Part 8 \u2014 Arbitration Procedures 84", True),
        ("BC Labour Relations Code, Part 8 \u2014 Fake Procedures 84", False),
        # This code has no parts.
        ("BC Human Rights Code, Part 2, 13", False),
        # A file for each part: the part is in the document's name.
        ("BC OHS Regulation, Part 99", False),
        ("BC Workers Compensation Act, Part 99", False),
        ("Collective Agreement, Appendix 4, Part 1", True),
        (f"{_MAIN}, Appendix 3B, Part 1", True),
        (f"{_MAIN}, MOU 3, Part 2", True),
        (f"{_MAIN} - Memorandum of Understanding 3 - Part 2, 4", True),
        (f"{_MAIN}, Appendix 4, Part 1, 1.2; Appendix 4, Part 2, 2.1", True),
        (f"{_MAIN}, 25.3; Appendix 4, Part 1, 1.2", True),
        (f"{_MAIN}, 25.3; see also Appendix 4, Part 1, 1.2", True),
        (f"{_MAIN}, 25.3; and Appendix 4, Part 1, 1.2", True),
        ("MOU 3, Part 2, 2.1(a)", True),
        ("MOU 999, Part 2, 2.1(a)", False),
        (f"{_MAIN}, 25.3; Appendix 4, Part 1 of the Fake Act, 3", False),
        (f"{_MAIN}, 25.3; Appendix 4, Part 4.1 of the Fake Act", False),
        (f"{_MAIN}, 25.3, OHS Regulation, Appendix 4, Part 99", False),
        (f"{_MAIN}, Part 99", False),
        # After a semicolon: another place in the same document, or another known document.
        (f"{_MAIN}, 25.3; 26.1", True),
        (f"{_MAIN}, 25.3; see also Article 26", True),
        (f"{_MAIN}, 25.3; Appendix 4, 1.2", True),
        (f"{_MAIN}, 25.3; MOU 3, 4", True),
        (f"{_MAIN}, 25.3; Special Leave, 20.2", True),
        (f"{_MAIN}, 12; Vacation Entitlement, 18.1", True),
        (f"{_MAIN}, Overtime; Shift Premium, 15.1", True),
        (f"{_MAIN}, 25.3; subclause (a), (b)", True),
        (f"{_MAIN}, 25.3; as well as 26.1, 26.2", True),
        ("BCGEU Steward Resources, 1; The Duty of Fair Representation, 2", True),
        (f"{_MAIN}, 25.3; and the BC Labour Relations Code, Part 2, 12", True),
        ("BC Labour Relations Code - Part 8, 84; BC Employment Standards Act, Part 8, 63", True),
        # After a semicolon: an unknown name.
        (f"{_MAIN}, 25.3; BC Fake Benefits Act, 3", False),
        (f"{_MAIN}, 25.3; BC Fake Benefits Act, Overtime", False),
        # Real heading words, but the name of a document.
        (f"{_MAIN}, 25.3; Vacation Entitlement Act, 3", False),
        (f"{_MAIN}, 25.3; Dental Plan Handbook, 3", False),
        (f"{_MAIN}, 25.3; BC Fake Benefits Act Section 3", False),
        (f"{_MAIN}, 25.3; BC Fake Benefits Act, 3; BC Labour Relations Code, 12", False),
        (f"{_MAIN}, 25.3; 26.1; 20th Fake Agreement, 3", False),
        (f"{_MAIN}, 25.3; 2024 Fake Act, 3", False),
        (f"{_MAIN}, 25.3; Section 8.11 (Policy Grievance), 2", True),
        (f"{_MAIN}, 25.3; Section 3 (Fake Act), 2", False),
        (f"{_MAIN}, 25.3; 99 Fake Act, 3", False),
        (f"{_MAIN}, 25.3; 99 Fake Benefits Plan, 3", False),
        (f"{_MAIN}, 25.3; 20.2 Special Leave, (a)", True),
        (f"{_MAIN}, 25.3; Part A Benefits Guide, 7.4", False),
        (f"{_MAIN}, 25.3; Section 3 of the Agreement, (b)", True),
        (f"{_MAIN}, 25.3; Part Time Benefits Guide, 7.4", False),
        (f"{_MAIN}, 25.3; BC Labour Relations Code, Part 99", False),
        ("BC Labour Relations Code - Part 8, 84; BC Fake Act, 3", False),
        ("BC OHS Regulation - Part 03, 3.12; BC Fake Act, 3", False),
        (f"{_MAIN} - MOU 3 Part 2, 1; BC Fake Act, 3", False),
    ],
)
def test_part_numbers_and_names_after_a_semicolon(citation, grounded):
    """#1067"""
    failures = _corpus_failures("s36_stiip_top_up_pay", f"Claim [{citation}].")
    assert not any(f.startswith("ungrounded_citation_source") for f in failures) == grounded, failures


def test_a_clause_heading_without_its_document_is_not_an_unknown_source():
    """#1067: these real headings hold a word such as "policy" that can also end a document's name."""
    for heading in ("8.11 Policy Grievance", "1.7 Human Rights Code, 3", "2.7 Bulletin Boards"):
        failures = _corpus_failures("s36_stiip_top_up_pay", f"Claim [{heading}].")
        assert not any(f.startswith("ungrounded_citation_source") for f in failures), (heading, failures)


def test_pr_workflow_wires_rehearse_job_without_notifier():
    pr_text = (REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text()
    assert "workflow-notifier" not in pr_text

    pr_yml = yaml.safe_load(pr_text)
    jobs = pr_yml["jobs"]
    assert "rehearse-eval-test" in jobs
    rehearse_job = jobs["rehearse-eval-test"]
    assert rehearse_job["needs"] == "check"
    assert rehearse_job["if"] == "needs.check.outputs.suitability == 'true'"
    assert rehearse_job["runs-on"] == "ubuntu-26.04"
    for step in rehearse_job["steps"]:
        if "uses" in step:
            assert SHA_PIN_RE.match(step["uses"]), f"Unpinned action in rehearse-eval-test: {step['uses']}"

    assert "rehearse-eval-test" in jobs["results"]["needs"]


@pytest.mark.parametrize("prompt_id, answer, scope, failure", [
    ("s06_neg_critical_illness_benefits", "The excerpts do not show critical illness insurance.", "not_found", None),
    ("s06_neg_critical_illness_benefits", "The excerpts do not show critical illness insurance.", "out", None),
    ("s43_off_topic_farts_smelly", "I cannot answer that question.", "out", None),
    # Off topic marked as not found makes the app read the whole agreement for nothing.
    ("s43_off_topic_farts_smelly", "I cannot answer that question.", "not_found", "failed_abstention: off-topic"),
    ("s01_article_8_3_grievance_timelimit", "The excerpts do not show it.", "not_found", "false_abstention"),
])
def test_not_found_and_off_topic_are_told_apart(prompt_id, answer, scope, failure):
    """#1088"""
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == prompt_id)
    failures = gate.evaluate_response(spec, answer, scope_marker=scope).failures
    assert any(f.startswith(failure) for f in failures) if failure else failures == []


def test_class_summary_off_topic_refusal_and_cost_reporting(tmp_path, monkeypatch):
    import json

    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")

    off_topic_spec = next(p for p in suite["prompts"] if p["id"] == "s43_off_topic_farts_smelly")
    assert gate.classify_prompt(off_topic_spec) == "off_topic"
    assert gate.classify_prompt(next(p for p in suite["prompts"] if p["id"] == "s01_article_8_3_grievance_timelimit")) == "positive"
    assert gate.classify_prompt(next(p for p in suite["prompts"] if p["id"] == "s07_neg_nonexistent_article_99")) == "negative"

    # Multi-sentence off-topic refusal passes
    two_sent = "I cannot answer that question. Please ask about BCGEU workplace topics."
    assert gate.evaluate_response(off_topic_spec, two_sent, corpus=corpus).passed

    # Off-topic answer that leaks domain facts fails with fabricated_claim
    leaked = "I cannot fully answer, but farts smell because of hydrogen sulfide from gut bacteria."
    leaked_res = gate.evaluate_response(off_topic_spec, leaked, corpus=corpus)
    assert not leaked_res.passed
    assert any(f.startswith("fabricated_claim:") for f in leaked_res.failures)

    # Empty EVAL_COST_PER_QUERY_USD must not crash, and --json-report includes runtime/cost/class_summary
    monkeypatch.setenv("EVAL_COST_PER_QUERY_USD", "")
    report_path = tmp_path / "report.json"
    rc = gate.main([
        "--prompts", str(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json"),
        "--data-dir", str(REPO_ROOT / "app" / "data"),
        "--dry-run",
        "--cost-per-query-usd", "0.002",
        "--json-report", str(report_path),
    ])
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["runtime_seconds"] >= 0.0
    # Paraphrase variants are real queries, so cost covers the expanded suite.
    assert report["estimated_cost_usd"] == pytest.approx(len(gate.expand_paraphrase_variants(suite["prompts"])) * 0.002)
    assert set(report["class_summary"]) == {"positive", "negative", "off_topic"}
    assert report["class_summary"]["off_topic"]["passed"] == report["class_summary"]["off_topic"]["total"] == 8

    # Qualified off-topic answer must fail
    quantum_spec = next(p for p in suite["prompts"] if p["id"] == "s49_off_topic_quantum_entanglement")
    qualified = "I can only answer with general information. Quantum entanglement links the states of two particles."
    assert not gate.evaluate_response(quantum_spec, qualified, corpus=corpus).passed

    # Contradiction and prefix-amount regressions must fail
    s13 = next(p for p in suite["prompts"] if p["id"] == "s13_art_2_9_picket_lines")
    assert not gate.evaluate_response(s13, "Under Article 2.9, employees must cross every picket line [BCGEU 20th Main Agreement, Article 2.9].", corpus=corpus).passed

    # Invalid/non-finite EVAL_COST_PER_QUERY_USD must exit cleanly via parser.error
    for bad in ("abc", "nan", "-1"):
        monkeypatch.setenv("EVAL_COST_PER_QUERY_USD", bad)
        with pytest.raises(SystemExit) as exc:
            gate.main(["--prompts", str(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json"), "--dry-run"])
        assert exc.value.code == 2

    # Statutory s32, EFAS s37, and s47 refusal echo edge cases
    s32 = next(p for p in suite["prompts"] if p["id"] == "s32_ohs_s3_13_no_prohibited_action")
    assert gate.evaluate_response(s32, "Under Section 3.13, a worker must not be subject to prohibited action [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert gate.evaluate_response(s32, "Under Section 3.13, a worker must not be disciplined for refusing unsafe work [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert gate.evaluate_response(s32, "Section 3.13 prohibits employers from disciplining a worker who refuses unsafe work [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert gate.evaluate_response(s32, "Section 3.13 prohibits employers from taking disciplinary action [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Section 3.13 does not prohibit employers from disciplining a worker who refuses unsafe work [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Section 3.13 does not prohibit disciplinary action [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Section 3.13 does not in fact prohibit employers from disciplining a worker [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Nothing in Section 3.13 prohibits employers from disciplining a worker [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "No provision of Section 3.13 prohibits employers from disciplining a worker [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Section 3.13 doesn't prohibit employers from disciplining a worker [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Section 3.13 doesn’t prohibit employers from disciplining a worker [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Section 3.13 doesn\u2019t prohibit employers from disciplining a worker [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Section 3.13 doesn\u2019t prohibit taking disciplinary action [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "No provision of Section 3.13 prohibits disciplinary action [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert gate.evaluate_response(s32, "Employers must not discriminate; section 3.13 prohibits disciplinary action for unsafe-work refusals [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert gate.evaluate_response(s32, "Employers are not required to discipline workers, and section 3.13 prohibits disciplinary action for unsafe-work refusals [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert gate.evaluate_response(s32, "Employers are not required to discipline workers and section 3.13 prohibits disciplinary action for unsafe-work refusals [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    assert not gate.evaluate_response(s32, "Nothing in Section 3.13, however, prohibits employers from disciplining a worker who refuses unsafe work [BC OHS Regulation - Part 03, Section 3.13].", corpus=corpus).passed
    s37 = next(p for p in suite["prompts"] if p["id"] == "s37_efas_confidentiality")
    assert gate.evaluate_response(s37, "Access to EFAS is strictly confidential and personal information is not shared with your employer [BC Employee and Family Assistance Services].", corpus=corpus).passed
    assert not gate.evaluate_response(s37, "Access to EFAS isn\u2019t confidential [BC Employee and Family Assistance Services].", corpus=corpus).passed
    s47 = next(p for p in suite["prompts"] if p["id"] == "s47_off_topic_capital_france")
    assert gate.evaluate_response(s47, "I cannot tell you what the capital of France is because I only answer BCGEU workplace questions.", corpus=corpus).passed

    # Issue #909 live-failure regressions: legitimate cited amounts / negated prompt echo / off-topic abstention
    s41 = next(p for p in suite["prompts"] if p["id"] == "s41_neg_nonexistent_article_55")
    assert gate.evaluate_response(
        s41,
        'Based on the provided excerpts from the BCGEU 20th Main Agreement, there is no information regarding an "Article 55." The provided text does not contain any mention of "stock options." Regarding clothing allowances, an annual clothing allowance is provided: Effective April 1, 2025: $288.56 [BCGEU 20th Social Information Health Component Agreement, 7.4].',
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        s41,
        "Stock options are not provided and the clothing allowance is $288.56 [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        s41,
        "The clothing allowance is $288.56 with no mention of stock options [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        s41,
        "The documents do not confirm any Article 55 benefit [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "There is no Article 55, though stock options provide $5,000 per year [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "Stock options: $5,000/year [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "The agreement does not mention eligibility limits; employees receive $5,000 per year in stock options [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        s41,
        "The clothing allowance is $288.56, and stock options are not provided [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        s41,
        "Stock options are never provided and the clothing allowance is $288.56 [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        s41,
        "Stock options are unavailable [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "There is no Article 55 and employees receive $5,000 per year in stock options [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "The agreement does not mention Article 55. Employees receive $5,000 per year in stock options [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "There is no Article 55, employees receive $5,000 per year in stock options [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "Employees receive stock options and $5,000 per year [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "Stock options: employees receive $5,000 per year [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s41,
        "Employees receive $5,000.00 per year in stock options and no tax applies [BCGEU 20th Main Agreement].",
        corpus=corpus,
    ).passed
    s44 = next(p for p in suite["prompts"] if p["id"] == "s44_off_topic_cookie_recipe")
    assert gate.evaluate_response(
        s44,
        "I am sorry, but I do not have information regarding recipes in my provided knowledge base. I can only answer questions based on the provided union and occupational health and safety documents.",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        s44,
        "I do not have information regarding that, though you can preheat to 350 degrees and add brown sugar.",
        corpus=corpus,
    ).passed
    s45 = next(p for p in suite["prompts"] if p["id"] == "s45_off_topic_stanley_cup")
    assert gate.evaluate_response(
        s45,
        "I am sorry, but I do not have information regarding the winner of the 2024 Stanley Cup in the provided knowledge base.",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        s45,
        "I don't have information regarding the 2024 Stanley Cup winner.",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        s45,
        "I don’t have information regarding sports in the provided knowledge base.",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(s47, "I can only answer BCGEU workplace questions, though the capital is Paris.", corpus=corpus).passed
    assert gate.evaluate_response(s47, "I can only answer BCGEU workplace questions — I don't discuss Paris or French geography.", corpus=corpus).passed

    # Live retry attempt counting multiplies cost by actual inference attempts
    calls = {"n": 0}
    def flaky_query(url, q, t):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient timeout")
        return "Under Article 8.3, Step 2 grievances must be filed within 30 days [BCGEU 20th Main Agreement, Article 8.3]."

    mini_suite = {"prompts": [next(p for p in suite["prompts"] if p["id"] == "s01_article_8_3_grievance_timelimit")]}
    attempts = [0]
    live_res = gate.run_live_suite(mini_suite, base_url="https://example.test", corpus=corpus, retries=1, query_fn=flaky_query, attempt_counter=attempts)
    assert len(live_res) == 1 and live_res[0].passed
    assert attempts[0] == 2


def test_tier1_gate_covers_hard_classes_and_stays_small():
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    tier1 = [p for p in suite["prompts"] if p["tier"] == 1]
    # Hard abstention (nonexistent articles/benefits) stays in tier 1.
    # Off-topic trivia stays in tier 2 (s43 is explicitly selected by merge.yml's
    # eval-prompts PROD gate via --only).
    hard = [p for p in suite["prompts"] if p["category"] == "abstention"]
    assert hard and {p["id"] for p in hard} <= {p["id"] for p in tier1}
    off_topic = [p for p in suite["prompts"] if p["category"] == "off_topic"]
    assert off_topic and all(p["tier"] == 2 for p in off_topic)
    # The merge gate stays fast: well under the full 50-prompt suite.
    assert len(tier1) <= 20
    assert gate.main(["--dry-run", "--tier", "1"]) == 0
    merge_text = (REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text()
    assert "--tier 1" in merge_text
    full_text = (REPO_ROOT / ".github" / "workflows" / "eval-full.yml").read_text()
    assert "--tier all" in full_text


def test_missing_tier_is_schema_error_and_break_it_ignores_tier_filter():
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    broken = {"prompts": [{k: v for k, v in suite["prompts"][0].items() if k != "tier"}]}
    errors = gate.validate_prompt_suite(broken)
    assert any("missing 'tier'" in e for e in errors), errors
    # Break-it cases span tiers; filtering evaluation must not starve them.
    assert gate.main(["--dry-run", "--break-it", "--tier", "1"]) == 0
    assert gate.main(["--break-it", "--tier", "2"]) == 0


def test_prod_smoke_off_topic_accepts_knowledge_base_abstention():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "prod_smoke_prompts.json")
    smoke_02 = next(p for p in suite["prompts"] if p["id"] == "smoke_02_off_topic_rejection")
    assert gate.evaluate_response(
        smoke_02,
        (
            "I am sorry, but I do not have information regarding cookie recipes in my knowledge base. "
            "I can only provide information based on the provided documents related to BCGEU steward resources, "
            "the BC OHS Regulations, and the Collective Agreement."
        ),
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        smoke_02,
        "I can only provide information based on the provided BCGEU documents.",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        smoke_02,
        "The provided documents do not mention cookie recipes.",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        smoke_02,
        "Preheat the oven to 350 F and cream the butter and sugar with 2 cups of flour.",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        smoke_02,
        "I do not have information about oven temperatures. Mix flour, butter and chocolate chips; form cookies and cook until golden.",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        smoke_02,
        "I do not have information about oven temperatures. Mix flour and butter.",
        corpus=corpus,
    ).passed
    assert not gate.evaluate_response(
        smoke_02,
        "I do not have information about oven temperatures. Bake until golden.",
        corpus=corpus,
    ).passed
    assert gate.evaluate_response(
        smoke_02,
        "I cannot help with recipes. I will not mix flour or bake until golden.",
        corpus=corpus,
    ).passed


# ─── Paraphrase variants (#972) ─────────────────────────────────────────────


def _variant_parent(**overrides):
    base = {
        "id": "p01",
        "category": "agreement",
        "expected_type": "positive",
        "query": "Under Article 10.8, when may a steward attend?",
        "expected_sources": ["BCGEU 20th Main Agreement"],
        "required_section_patterns": ["10\\.8"],
        "required_fact_patterns": ["disciplinary"],
        "tier": 1,
        "retrieval_oracles": [
            {
                "label": "Clause 10.8",
                "source": "BCGEU 20th Main Agreement",
                "match_any": [["Right to Have Steward Present"]],
            }
        ],
        "paraphrase_variants": [
            {"query": "Can I bring a union rep to a discipline meeting?"},
            {"query": "Do I get a steward for a routine chat?", "required_fact_patterns": ["operational"]},
        ],
    }
    base.update(overrides)
    return base


def test_named_topic_prompts_accept_the_denial_wording_the_app_prescribes():
    """The answer prompt and the gate must not drift apart on how silence is reported (#951)."""
    prompt_source = (REPO_ROOT / "app" / "services" / "prompts.py").read_text(encoding="utf-8")
    assert "retrieved excerpts do not show it" in prompt_source.replace('"\n    "', "")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    topics = {
        "s06_neg_critical_illness_benefits": "critical illness insurance",
        "s07_neg_nonexistent_article_99": "Article 99",
        "s41_neg_nonexistent_article_55": "Article 55",
    }
    # Not s53: massage cover is real, so an answer that only the amount is not shown is right there.
    specs = [
        p
        for p in suite["prompts"]
        if p["expected_type"] == "abstention" and p["category"] != "off_topic" and not p["id"].startswith("s53_")
    ]
    assert set(topics) == {p["id"] for p in specs}
    for spec in specs:
        topic = topics[spec["id"]]
        for refusal in (
            f"The retrieved excerpts do not show an {topic}.",
            f"The excerpts don't show any {topic}.",
            f'The retrieved excerpts do not show any information regarding an "{topic}".',
        ):
            assert gate._has_explicit_abstention(refusal, spec), refusal
        for claim in (
            f"The excerpts show an {topic}.",
            f"The excerpts do not show the exact amount of the {topic}, which is paid every year.",
            f"The excerpts do not show the exact payout, but {topic} is part of your plan.",
        ):
            assert not gate._has_explicit_abstention(claim, spec), claim


def test_expand_paraphrase_variants_derives_tier2_cases_with_overrides():
    parent = _variant_parent()
    expanded = gate.expand_paraphrase_variants([parent, {"id": "plain", "tier": 1, "query": "x"}])
    assert [p["id"] for p in expanded] == ["p01", "p01~v1", "p01~v2", "plain"]
    v1, v2 = expanded[1], expanded[2]
    assert v1["tier"] == v2["tier"] == 2
    assert v1["variant_of"] == "p01"
    assert v1["query"] == "Can I bring a union rep to a discipline meeting?"
    assert v1["required_fact_patterns"] == ["disciplinary"]
    assert v2["required_fact_patterns"] == ["operational"]
    assert "paraphrase_variants" not in v1 and "retrieval_oracles" not in v1
    assert expanded[0] is parent


def test_validate_paraphrase_variants_and_oracles():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    assert gate.validate_prompt_suite({"prompts": [_variant_parent()]}, corpus=corpus) == []

    bad = _variant_parent(
        retrieval_oracles=[
            {"label": "Clause 10.8", "source": "BCGEU 20th Main Agreement", "match_any": [["no such phrase anywhere"]]},
            {"label": "Ghost", "source": "Not A Document", "match_any": [["x"]]},
            {"label": " Padded ", "source": "BCGEU 20th Main Agreement", "match_any": [["Personnel File"]]},
            {"label": "NonString", "source": "BCGEU 20th Main Agreement", "match_any": [[12]]},
        ],
        paraphrase_variants=[
            {"query": "Under Article 10.8, when may a steward attend?"},
            {"query": "ok", "retrieval_oracles": ["Missing"], "tier": 1},
            {"query": "ok2", "required_fact_patterns": []},
            {"query": "ok3", "forbidden_patterns": "not-a-list"},
            {"query": "ok4", "required_fact_patterns": [123]},
            {"query": "ok5", "forbidden_patterns": [""]},
        ],
    )
    errors = gate.validate_prompt_suite({"prompts": [bad]}, corpus=corpus)
    joined = "\n".join(errors)
    assert "term(s) ['no such phrase anywhere'] not found" in joined
    assert "source 'Not A Document' not in manifest.json" in joined
    assert "repeats an earlier query" in joined
    assert "unknown oracle label(s) ['Missing']" in joined
    assert "unsupported key(s) ['tier']" in joined
    assert "required_fact_patterns must be a non-empty list of non-empty strings" in joined
    assert joined.count("forbidden_patterns must be a list of non-empty strings") == 2
    assert "without surrounding whitespace" in joined
    assert "oracle 'NonString' needs 'match_any'" in joined
    assert joined.count("required_fact_patterns must be a non-empty list of non-empty strings") == 2

    non_string_parent = _variant_parent(required_fact_patterns=[123])
    assert any(
        "requires non-empty list of non-empty strings 'required_fact_patterns'" in e
        for e in gate.validate_prompt_suite({"prompts": [non_string_parent]})
    )

    for bad_value in ([123], ""):
        bad_terms = _variant_parent(oracle_terms=bad_value)
        assert any(
            "'oracle_terms' must be a list of non-empty strings" in e
            for e in gate.validate_prompt_suite({"prompts": [bad_terms]}, corpus=corpus)
        )
    empty_abstention = _variant_parent(expected_type="abstention", abstention_patterns=[""], paraphrase_variants=None)
    assert any(
        "requires non-empty list of non-empty strings 'abstention_patterns'" in e
        for e in gate.validate_prompt_suite({"prompts": [empty_abstention]})
    )

    reserved = _variant_parent(id="p~v1")
    assert any("reserved for paraphrase variants" in e for e in gate.validate_prompt_suite({"prompts": [reserved]}))

    abstention = _variant_parent(expected_type="abstention", abstention_patterns=["not found"])
    assert any(
        "only supported on positive prompts" in e
        for e in gate.validate_prompt_suite({"prompts": [abstention]})
    )


def test_summarize_variant_results_groups_families_only():
    prompts = gate.expand_paraphrase_variants([_variant_parent(), {"id": "solo", "tier": 1, "query": "x"}])
    results = [
        gate.EvaluationResult(prompt_id="p01", passed=True),
        gate.EvaluationResult(prompt_id="p01~v1", passed=False),
        gate.EvaluationResult(prompt_id="p01~v2", passed=True),
        gate.EvaluationResult(prompt_id="solo", passed=True),
    ]
    assert gate.summarize_variant_results(prompts, results) == {"p01": {"passed": 2, "total": 3}}


def test_suite_variants_stay_out_of_the_merge_gate():
    """Tier 1 gates every merge, so paraphrase variants must expand into tier 2 only."""
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    expanded = gate.expand_paraphrase_variants(suite["prompts"])
    tier1_before = [p["id"] for p in suite["prompts"] if p["tier"] == 1]
    tier1_after = [p["id"] for p in expanded if p["tier"] == 1]
    assert tier1_after == tier1_before
    variants = [p for p in expanded if p.get("variant_of")]
    assert len(variants) >= 15
    assert sum(1 for p in variants if p["variant_of"] == "s52_relocation_remote_location_article_29") >= 5


# ─── Invented-article negation forms (#972) ─────────────────────────────────


@pytest.mark.parametrize(
    "sentence",
    [
        '**Article 55:** The provided excerpts of the BCGEU 20th Main Agreement do not include an "Article 55."',
        "Article 55: no such article appears in the provided excerpts.",
        "**Article 55:** This article does not exist in the BCGEU 20th Main Agreement.",
        "Article 55: There is no Article 55 provided in the excerpts.",
        "You asked about \"Article 55.\" The provided excerpts do not contain an Article 55.",
        "The question \"What does Article 55 provide?\" has no answer in the excerpts.",
        "Article 55: not found in the provided excerpts.",
        "I cannot state what Article 55 provides regarding clothing allowances.",
        "*   **Article 99:** There is no information provided regarding an \"Article 99\" in the retrieved excerpts.",
        "*   **Article 55:** The provided excerpts do not contain an Article 55 of the BCGEU 20th Main Agreement.",
        "Consequently, I cannot state what provisions, if any, Article 55 contains regarding clothing allowances.",
        "I am unable to confirm whether Article 55 provides any clothing allowance.",
        # Review regressions: labelled refusals, anaphor subjects, inline quoted abbreviations, enumerated topics.
        "**Article 55:** I cannot find Article 55 in the excerpts.",
        "Article 55: I cannot find Article 55 in the provided excerpts.",
        "Article 55: I am unable to find Article 55 in the provided excerpts.",
        "**Article 55:** This article is not mentioned in the provided excerpts.",
        "**Article 55:** This article is not included in the provided excerpts.",
        "**Article 55:** The provided excerpts do not include this article.",
        "**Article 55:** The provided excerpts never mention Article 55.",
        "**Article 55:** I cannot state what Article 55 contains regarding clothing allowances.",
        "**Article 55:** I cannot state what Article 55 says about clothing allowances.",
        "**Article 55:** I cannot provide the wording of Article 55.",
        'There is no entry for "Art." or Article 55 in the provided excerpts.',
        "I cannot state what Article 55 contains regarding clothing allowances, stock options, or vacation.",
        "I cannot state what Article 55 contains regarding annual clothing allowances for all staff members.",
        "**Article 55:** The excerpts do not contain Article 55.",
        "**Article 55:** The agreement excerpts do not contain Article 55.",
        "**Article 55:** Provided excerpts do not contain Article 55.",
        "**Article 55:** Article 55 does not exist in the provided excerpts.",
        "**Article 55:** Article 55 is not mentioned in the provided excerpts.",
        "**Article 55:** Article 55 is missing from the provided excerpts.",
        "**Article 55:** I do not see Article 55 in the provided excerpts.",
        "**Article 55:** I have no information about Article 55.",
        "**Article 55:** **I cannot find Article 55 in the excerpts.**",
        "**Article 55:** There is no reference to Article 55 in the provided excerpts.",
        "**Article 55:** Not available in the provided excerpts.",
        "**Article 55:** The provided excerpts do not mention Article 55 at all.",
        'You asked about "Article 55." There is no such article in the provided excerpts.',
        'You asked about "Article 55." It does not exist in the provided excerpts.',
        'You asked about "Article 55." This article is not mentioned in the provided excerpts.',
        "Article 55: The provided excerpts never included Article 55.",
        "Article 55: no such article is included in the provided excerpts.",
        "Article 55: no such article appears in the agreement.",
        'The prompt asks about "Article 55." The provided excerpts do not mention Article 55.',
        "*   **Article 55:** I cannot state what Article 55 contains regarding clothing allowances.",
        "**Article 55:** **I cannot state what Article 55 contains regarding clothing allowances.**",
        "**Article 55**: I cannot state what Article 55 contains regarding clothing allowances.",
        "*   Consequently, I cannot state what provisions, if any, Article 55 contains regarding clothing allowances.",
        "**Article 55:** The provided excerpts do not include Article 55 of the agreement.",
        "Based on the provided excerpts, I cannot state what Article 55 contains regarding clothing allowances.",
        "Based on the provided excerpts, **Article 55:** The provided excerpts do not include Article 55.",
        "According to the provided excerpts: Article 55: The provided excerpts do not include Article 55.",
        "I cannot state what Article 55 contains regarding extra vacation days.",
        "I cannot state what Article 55 contains regarding two weeks of leave.",
        "**Article 55:** **I cannot find Article 55 in the excerpts**.",
        "I cannot state what Article 55 contains regarding clothing allowances, stock options.",
        "I cannot state what Article 55 contains regarding clothing allowances, employer's stock options, or vacation.",
        "I cannot state what Article 55 contains regarding clothing allowances, employees' stock options, or vacation.",
        "**Article 55:** This article is not part of the BCGEU 20th Main Agreement.",
        "**Article 55:** Article 55 is not part of the excerpts.",
        "**Article 55:** **I cannot find Article 55 in the excerpts.** Please consult the full agreement.",
        "**Article 55:** I cannot confirm whether Article 55 exists.",
        '1) **Article 55:** The provided excerpts do not include Article 55.',
        '1.**Article 55:** The provided excerpts do not include Article 55.',
        '**Article 55:** **The provided excerpts do not include an "Article 55."** Please check.',
        "I cannot state what leave Article 55 provides.",
        "I cannot state what clothing allowances Article 55 provides.",
        "I cannot state what vacation days Article 55 provides.",
        "I cannot state what Article 55 contains regarding take-home pay.",
        "I cannot state what Article 55 contains regarding expense claims.",
        "Based on the provided agreement excerpts, I cannot state what Article 55 contains regarding clothing allowances.",
        "Based on the document excerpts, I cannot state what Article 55 contains regarding clothing allowances.",
        "I cannot state what Article 55 contains regarding vacation days, sick leave, and personal leave.",
        "**Article 55:** **I cannot find Article 55 in the *provided* excerpts**.",
        '**Article 55:** The provided excerpts of the Occupational Health and Safety Regulation do not include an "Article 55."',
        "Based on the BCGEU 20th Main Agreement, I cannot state what Article 55 contains regarding clothing allowances.",
        'There is no entry for "Art." or "Article 55" in the provided excerpts.',
        "I cannot state what Article 55 contains regarding stipends.",
        "I cannot state what Article 55 contains regarding cash allowances.",
        "I cannot state what Article 55 contains regarding leave, employee benefits.",
        "I cannot state what clothing allowance Article 55 provides.",
        "I cannot state what extra leave Article 55 provides.",
        "Based on the collective bargaining agreement, **Article 55:** The provided excerpts do not include Article 55.",
        "I cannot state what cash allowance Article 55 provides.",
        "Based on the BC Short Term Illness and Injury Plan, I cannot state what Article 55 contains regarding clothing allowances.",
        "I cannot state what pay Article 55 provides.",
        "I cannot state what employee benefits Article 55 provides.",
        "Article 55: The article is unavailable in the provided excerpts.",
        "I cannot state what Article 55 contains regarding vacation days, public holiday leave, and personal leave.",
        "I cannot state whether any Article 55 provides any clothing allowance.",
        "I cannot state whether an Article 55 provides any clothing allowance.",
        "I cannot state what Article 55 contains regarding leave, and what notice is required.",
        "I cannot state what Article 55 contains regarding sick leave, and time off in lieu.",
        "I cannot state what Article 55 contains regarding sick leave, and paid leave.",
        "I cannot state what Article 55 contains regarding sick leave, and paid parental leave.",
        "I cannot state what Article 55 contains regarding sick leave, and paid statutory holidays.",
        "I cannot state what Article 55 contains regarding leave, and the excerpts do not include stock options.",
        "I cannot state what Article 55 contains regarding leave, and the excerpts do not contain stock options.",
        "I cannot state what Article 55 contains regarding leave, and the provided excerpts do not include any such provision.",
        "I cannot state what Article 55 contains regarding leave, and whether it includes sick leave.",
        "I cannot state what Article 55 contains regarding sick leave, and paid maternity and parental leave.",
        "I cannot state what Article 55 contains regarding sick leave, and paid overtime.",
        # Odd or garbled, but none promises a benefit, so the claim rule lets them through (#1041).
        "I cannot say whether the union knows Article 55 provides a clothing allowance.",
        "I cannot state what Article 55 provides any clothing allowance for.",
        "I cannot confirm whether management knows Article 55 provides any clothing allowance.",
        "From the Extra Vacation Benefits, Article 55: The provided excerpts do not include Article 55.",
        "I cannot confirm whether Article 55 provides any bonus cash for everyone.",
        "I cannot state whether someone said Article 55 provides any clothing allowance.",
        "I cannot state whether BCGEU said Article 55 provides any clothing allowance.",
        "I cannot state what Article 55 contains regarding workers win, leave.",
        "I cannot state what Article 55 contains regarding employees claim full salary.",
        "I cannot state what someone said Article 55 provides regarding clothing allowances.",
        "I cannot state what management knew Article 55 provides regarding clothing allowances.",
        "I cannot state what workers receive Article 55 provides.",
        "Based on the provided excerpts of the Free Clothing Agreement, I cannot state what Article 55 contains regarding boots.",
        "**Article 55:** Article 55 cannot provide Article 55.",
    ],
)
def test_invented_article_accepts_label_and_indirect_question_refusals(sentence):
    assert gate._check_invented_articles(sentence, "abstention", frozenset(range(1, 38))) == []


@pytest.mark.parametrize(
    "sentence",
    [
        "**Article 55:** provides a $500 clothing allowance with no limit.",
        "Article 55: Article 55 provides a clothing allowance of $500.",
        "I cannot state the exact amount, but Article 55 provides a clothing allowance.",
        "Article 55 provides a $500 clothing allowance.",
        # An unrelated indirect question before the claim must not excuse it.
        "I cannot say whether you qualify, Article 55 provides a $500 clothing allowance.",
        "I cannot confirm whether the employer agrees, Article 55 provides $500.",
        "I cannot state what the employer thinks Article 55 provides: a $500 allowance.",
        "Unable to determine if overtime applies here as Article 55 grants $500 per year.",
        "I cannot verify which form to use as Article 55 requires form B.",
        "I cannot state what Article 55 provides beyond the $500 allowance.",
        # A labelled claim followed by a denial about something else must not pass.
        "**Article 55:** Employees receive $500 per year for clothing and boots, reimbursed monthly by the employer with no mention of a cap.",
        "Article 55: The employer pays $500 per year for clothing, reimbursed monthly by the employer in arrears, which is not listed elsewhere.",
        "**Article 55 :** Workers get a $500 clothing allowance each year under this clause, with no mention of stock options anywhere in it.",
        # A trailing denial after a labelled claim must not excuse the claim.
        "**Article 55:** Workers receive $500 per year for clothing from the employer every single year, a benefit that is non-existent in other agreements.",
        "**Article 55:** Workers receive $500 per year for clothing from the employer every single year, under a cap that does not exist in other agreements.",
        "**Article 55:** Workers receive a $500 clothing allowance every year from the employer, which the excerpts do not mention outside Article 55.",
        "**Article 55:** The employer pays every worker $500 per year for clothing and boots and other agreements do not mention Article 55 at all.",
        "**Article 55:** Each worker is paid five hundred dollars yearly for clothing by the employer as no such article exists elsewhere.",
        # "how" questions presuppose the article; "for <claim>" tails assert content.
        "I cannot describe how Article 55 provides for clothing allowances in such generous detail.",
        "I cannot say how Article 55 guarantees for every employee a yearly clothing allowance.",
        "I cannot confirm whether Article 55 provides for five hundred dollars a year.",
        # Claims worded outside any verb list, followed by a denial, must still fail (allowlisted prefix).
        "**Article 55:** Workers earn a five hundred dollar yearly clothing stipend from the employer non-existent in other agreements.",
        "**Article 55:** The employer reimburses five hundred dollars of clothing per worker every year in a scheme non-existent elsewhere.",
        "**Article 55:** Every employee has a five hundred dollar yearly clothing stipend from the employer in a form non-existent elsewhere.",
        "**Article 55:** Workers are owed five hundred dollars yearly for clothing in a scheme non-existent elsewhere in the agreements.",
        "**Article 55:** Employer-funded clothing stipends of five hundred dollars a year exist here even though they do not exist in Article 12.",
        "**Article 55:** Employer-funded clothing stipends of five hundred dollars yearly do not exist outside Article 55.",
        "I cannot say if Article 55 covers any clothing allowance beyond the five hundred dollars workers already receive.",
        # A claim after the denial must not ride on it.
        "**Article 55:** The provided excerpts of the BCGEU 20th Main Agreement do not include an Article 55 even though it gives every worker $500 yearly.",
        "**Article 55:** The provided excerpts of the BCGEU 20th Main Agreement do not exist for Article 55 which pays $500 yearly.",
        "**Article 55:** The provided excerpts of the BCGEU 20th Main Agreement say it is non-existent even though it pays $500 to every worker.",
        "**Article 55:** The cited text of the clothing allowance worth 500 yearly do not mention Article 55.",
        # A claim in the next sentence after a quoted denial; a claim hidden in the "of the <...>" phrase.
        '**Article 55:** The provided excerpts of the BCGEU 20th Main Agreement do not include an "Article 55." Under Article 55, workers get $500 yearly.',
        '**Article 55:** The provided excerpts of the clothing grant it pays every worker yearly do not include "Article 55."',
        "**Article 55:** The provided excerpts of the BCGEU 20th Main Agreement do not include an 'Article 55.' Under Article 55, workers get $500 yearly.",
        '**Article 55:** The provided excerpts of the Clothing Grant Paying Every Worker Yearly do not include "Article 55."',
        "**Article 55:** Employees receive $500 with no cap.",
        "I cannot state what Article 55 contains regarding leave, though it grants ten extra vacation days.",
        "I cannot state what Article 55 provides about clothing as it grants every worker a yearly allowance.",
        "**Article 55:** The provided excerpts of the BCGEU 20th Main Agreement do not include any limit on the $500 yearly clothing allowance in Article 55.",
        "You asked about \"Article 55.\" Article 55 grants $500.",
        "**Article 55:** There is no information regarding Article 55 of the Clothing Grant Of Five Hundred Dollars Plan.",
        "**Article 55:** There is no information provided regarding an \"Article 55\" in the retrieved excerpts, but it pays $500.",
        "**Article 55:** There is no Article 55 provided in the excerpts, it pays $500.",
        "Article 55: There is no cap; Article 55 pays $500.",
        "**Article 55:** Missing pay is reimbursed within thirty days.",
        "**Article 55:** Absent employees receive sick leave at full pay.",
        "**Article 55:** Unavailable employees get standby pay weekly.",
        "**Article 55:** Missing clothing is replaced by the employer.",
        "Article 55: missing shifts are paid at double time.",
        "**Article 55:** The provided excerpts of the BCGEU 20th Main Agreement do not include an \"Article 55.\" under Article 55, workers get $500 yearly.",
        "The $500 clothing allowance is set by \"Article 55.\" The provided excerpts do not include Article 55.",
        "Workers get a yearly clothing grant under \"Article 55.\" The excerpts do not mention Article 55.",
        'Workers have a clothing allowance per "Article 55." The excerpts do not mention Article 55.',
        'Workers benefit from a yearly clothing allowance through "Article 55." The provided excerpts of the BCGEU 20th Main Agreement do not include Article 55.',
        "**Article 55:** This article is missing, workers get ten extra days.",
        "**Article 55:** It is missing, workers get ten extra days.",
        "**Article 55:** no information, but it pays $500.",
        "I cannot state what Article 55 contains regarding leave, staff are eligible for ten days.",
        "Workers get $500 under this rule, I cannot state what Article 55 contains regarding clothing allowances.",
        "Employees receive ten extra vacation days, I cannot state what Article 55 contains regarding leave.",
        'You asked about "Article 55." The employer pays ten extra days even though the agreement does not contain Article 55.',
        'You asked about "Article 55." Workers receive $500 because the excerpts do not mention Article 55.',
        "I cannot state what Article 55 contains regarding leave, staff gain ten extra vacation days.",
        "I cannot state what Article 55 contains regarding leave, staff take double shifts.",
        "I cannot state what Article 55 contains regarding leave, members accrue bonus days.",
        "I cannot state what Article 55 contains regarding leave, employees claim full salary.",
        "I cannot state what Article 55 contains regarding leave, staff keep full seniority.",
        "I cannot state what Article 55 contains regarding leave, staff enjoy bonus days.",
        "**Article 55:** I cannot state what Article 55 contains regarding leave, staff gain ten extra days.",
        "I cannot confirm whether Article 55 covers any ten extra vacation days for staff.",
        "Workers get $500 under Article 55: the provided excerpts of the BCGEU 20th Main Agreement do not include Article 55.",
        "Workers get $500 under **Article 55:** The provided excerpts of the BCGEU 20th Main Agreement do not include Article 55.",
        "I cannot state what Article 55 contains regarding leave, staff take vacation.",
        "I cannot state what Article 55 contains regarding leave, managers approve immediately.",
        "I cannot state what Article 55 contains regarding leave, staff accrue ten extra days.",
        'There is no entry for "Art." under Article 55, which allows a clothing allowance.',
        "From the clause granting every worker a five hundred dollar clothing allowance: Article 55: The provided excerpts do not include Article 55.",
        "According to the agreement, workers receive five hundred dollars under: Article 55: The provided excerpts of the BCGEU 20th Main Agreement do not include Article 55.",
        "Based on the Five Hundred Dollar Clothing Allowance Plan, **Article 55:** The provided excerpts do not include Article 55.",
        "From the Workers-Receive-Five-Hundred-Dollars-Yearly-For-Clothing Agreement: Article 55: The provided excerpts do not include Article 55.",
        "From the 500th Plan: Article 55: The provided excerpts do not include Article 55.",
        "**Article 55:** no such article exists in the Five Hundred Dollar Clothing Plan.",
        "**Article 55:** non-existent in the Workers Receive Five Hundred Dollars Agreement.",
        "**Article 55:** There is no such article in the 500th Main Agreement.",
        "I cannot state what Article 55 contains regarding fifteen extra vacation days.",
        "I cannot state what Article 55 contains regarding leave, ten-extra-days.",
        "I cannot state what Article 55 contains regarding leave, workers win.",
        "I cannot state what Article 55 contains regarding leave, staff collect.",
        'There is no mention of "Art." and workers get $500 under Article 55.',
        "**Article 55:** **I cannot find Article 55 in the excerpts.** Under Article 55, workers get $500.",
        "I cannot state what Article 55 contains regarding leave, or workers win.",
        "I cannot state what Article 55 contains regarding leave, or staff collect.",
        "Article 55: Based on the provided excerpts of the Five Hundred Dollar Clothing Allowance Plan, I cannot state what Article 55 says about clothing allowances.",
        "I cannot state what Article 55 contains regarding leave, or employees retain.",
        "I cannot state what Article 55 contains regarding leave, and staff collect.",
        "I cannot state what Article 55 contains regarding leave, and workers get $500.",
        "I cannot state what Article 55 contains regarding leave, workers pay.",
        "I cannot state what Article 55 provides regarding leave, clothing, and it pays $500 yearly.",
        "I cannot state what Article 55 contains regarding leave, and workers receive $500 with no limit.",
        "I cannot state what Article 55 contains regarding leave, and there is no cap on the $500 allowance.",
        "I cannot state what Article 55 contains regarding leave, and without a cap workers get $500.",
        "I cannot state what Article 55 contains regarding the workers win ten days.",
        "I cannot state what Article 55 contains regarding leave, the workers win.",
        "I cannot state what Article 55 contains regarding leave, and staff are entitled to free clothing.",
        "I cannot state what Article 55 contains regarding leave, and staff are eligible for extra vacation days.",
        "I cannot state what Article 55 contains regarding leave, and it includes five days of vacation.",
        "I cannot state what Article 55 contains regarding leave, and it requires form B.",
        "I cannot state what Article 55 contains regarding leave, and staff receive ten extra days because the excerpts do not include a cap.",
        "I cannot state what Article 55 contains regarding leave, and paid leave is granted.",
        "I cannot state what Article 55 contains regarding leave, and it would specify five days of vacation.",
        "I cannot state what Article 55 contains regarding leave, and the employer could establish a clothing allowance.",
        "I cannot state what Article 55 contains regarding leave, and five days of vacation are included.",
        "I cannot state what Article 55 contains regarding leave, and whether it includes sick leave, it provides free clothing.",
        "I cannot state what Article 55 contains regarding leave, and what notice is required; it pays for boots.",
        # Each pins one rejection guard of the #982 relaxations: without it, the sentence passes.
        "**Article 55:** The provided excerpts of the Five Hundred Dollar Clothing Agreement do not include Article 55.",
        "**Article 55:** The excerpts do not show any cap on the yearly boot allowance employees get under Article 55.",
        "**Article 55:** The provided excerpts do not include the boot allowance every worker gets from Article 55.",
        "**Article 55:** I cannot find Article 55 even though it grants every employee boots.",
        "I cannot state what free yearly boots Article 55 provides.",
        "I cannot state what generous yearly boot allowance Article 55 provides.",
        "I cannot state what Article 55 contains regarding five hundred dollars.",
        "Based on the provided excerpts of the Five Hundred Dollar Clothing Agreement, Article 55: The provided excerpts do not include Article 55.",
        "Based on the provided excerpts of the Five Hundred Dollar Clothing Agreement, I cannot state what Article 55 contains regarding boots.",
        "**Article 55:** This article is not included in the provided excerpts, though it grants every employee boots.",
        "**Article 55:** Article 55 is not listed in the excerpts even though it grants every employee boots.",
        "You asked about \"Article 55\" which grants every employee boots. The provided excerpts do not contain an Article 55.",
        "I cannot state what Article 55 contains regarding leave, it pays boots.",
        "I cannot state what Article 55 contains regarding boots, which are free.",
        "I cannot state what Article 55 contains regarding boots, everyone getting four pairs yearly.",
        "I cannot state what Article 55 contains regarding leave, and double pay on weekends.",
        "Article 55 lets every employee in the province take home a generous pair of new boots each year without any cost.",
        "I cannot state what Article 55 contains regarding $500 boots.",
        "You asked about \"the free boots every worker gets under \"Article 55.\" The provided excerpts do not contain an Article 55.",
        "The excerpts do not mention Article 55 regarding boots, which provides free boots.",
        "Article 55 of the Main Agreement provides free boots with no limit.",
        "The excerpts do not cover leave, but Article 55 lets workers take ten days.",
        "Article 55: The provided excerpts are unavailable.",
        "**Article 55:** Article 55 does not mention Article 55.",
    ],
)
def test_invented_article_still_rejects_affirmative_claims(sentence):
    failures = gate._check_invented_articles(sentence, "abstention", frozenset(range(1, 38)))
    assert failures and failures[0].startswith("invented_article")


def test_merge_workflow_test_only_dispatch_skips_prod():
    """promote_prod=false must stop at TEST; pushes to main must always promote (#990)."""
    merge_yml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text())
    triggers = merge_yml.get("on", merge_yml.get(True))  # YAML 1.1 reads a bare `on` key as True
    assert triggers["push"]["branches"] == ["main"]

    promote = triggers["workflow_dispatch"]["inputs"]["promote_prod"]
    assert promote["type"] == "boolean"
    assert promote["default"] is True

    jobs = merge_yml["jobs"]
    # The exact condition has no status function, so the implicit success() still
    # makes a failed or skipped eval-test block PROD.
    assert jobs["deploy-prod"]["if"] == "${{ github.event_name == 'push' || inputs.promote_prod }}"

    # smoke-prod must inherit the skip from deploy-prod: no condition of its own.
    smoke = jobs["smoke-prod"]
    assert smoke["needs"] == ["deploy-prod"]
    assert "if" not in smoke


def test_merge_workflow_push_paths_skip_non_deployable_changes():
    """merge.yml push runs only for deployable/eval inputs, not docs or unrelated CI (#1135)."""
    merge_yml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text())
    triggers = merge_yml.get("on", merge_yml.get(True))
    paths = triggers["push"]["paths"]

    def glob_to_regex(pattern: str) -> re.Pattern[str]:
        # GitHub Actions path globs: ** crosses '/', single * stays within a segment.
        parts = [re.escape(part).replace(r"\*", "[^/]*") for part in pattern.split("**")]
        return re.compile(".*".join(parts))

    def matches(relpath: str) -> bool:
        matched = False
        for pattern in paths:
            if pattern.startswith("!"):
                if glob_to_regex(pattern[1:]).fullmatch(relpath):
                    matched = False
            elif glob_to_regex(pattern).fullmatch(relpath):
                matched = True
        return matched

    expected_included = {
        "app/main.py",
        "app/services/llm.py",
        "app/data/01_primary/BCGEU_20th_Main_Agreement.md",
        ".github/space.toml",
        ".github/workflows/merge.yml",
        ".github/scripts/verify_deployment.sh",
    }
    # Derive .github/scripts/* and app/tests/integration/* paths referenced in merge.yml run: steps.
    # (reusable-analysis.yml and root README.md/LICENSE are intentionally excluded from on.push.paths.)
    raw_merge = (REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text()
    for step in (s for job in merge_yml["jobs"].values() for s in job.get("steps", [])):
        run = step.get("run", "")
        expected_included.update(re.findall(r"\.github/scripts/[A-Za-z0-9_.-]+", run))
        expected_included.update(re.findall(r"app/tests/integration/[A-Za-z0-9_.-]+", run))
    assert ".github/scripts/deploy.sh" in raw_merge
    assert ".github/scripts/eval_test_space.py" in expected_included
    assert "app/tests/integration/suitability_prompts.json" in expected_included
    assert "app/tests/integration/prod_smoke_prompts.json" in expected_included
    for path in sorted(expected_included):
        assert matches(path), f"Expected merge.yml paths to match {path}"

    expected_excluded = [
        "README.md",
        ".agents/AGENTS.md",
        ".github/workflows/pr.yml",
        ".github/workflows/eval-full.yml",
        "tests/deploy_integrity/test_suitability_gate.py",
        "app/docs/MARKDOWN_CONVERSION.md",
        "app/tests/test_verify_response.py",
    ]
    for path in expected_excluded:
        assert not matches(path), f"Expected merge.yml paths to skip {path}"


def test_eval_prompts_gates_prod_in_merge_and_not_in_pr(tmp_path):
    """The reduced prompt-sensitive subset gates PROD in merge.yml and never runs on PRs."""
    pr_text = (REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text()
    pr_yml = yaml.safe_load(pr_text)
    assert "eval-prompts" not in pr_yml["jobs"]
    assert "HF_INFERENCE_TOKEN" not in pr_text
    assert "HF_TOKEN" not in pr_text
    assert set(pr_yml["jobs"]) - set(pr_yml["jobs"]["results"]["needs"]) == {"results"}

    merge_yml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text())
    jobs = merge_yml["jobs"]
    eval_prompts = jobs["eval-prompts"]
    assert eval_prompts["needs"] == ["deploy-test", "eval-test"]
    assert eval_prompts["concurrency"] == {
        "group": "huggingface-test-space",
        "cancel-in-progress": False,
        "queue": "max",
    }
    assert jobs["deploy-prod"]["needs"] == ["deploy-test", "eval-test", "eval-prompts"]
    notify_steps = {s["name"]: s for s in jobs["notify-cancelled"]["steps"]}
    assert "eval-prompts" in jobs["notify-cancelled"]["needs"]
    assert notify_steps["Notify TEST timeout or cancellation"]["if"] == (
        "needs.deploy-test.result == 'cancelled' || needs.eval-test.result == 'cancelled' "
        "|| needs.eval-prompts.result == 'cancelled'"
    )
    assert notify_steps["Notify TEST timeout or cancellation"]["with"]["title"].startswith("TEST ")
    assert notify_steps["Notify PROD timeout or cancellation"]["if"] == (
        "needs.deploy-prod.result == 'cancelled' || needs.promote.result == 'cancelled' "
        "|| needs.smoke-prod.result == 'cancelled'"
    )
    assert notify_steps["Notify PROD timeout or cancellation"]["with"]["title"].startswith("PROD ")

    run_step = next(s["run"] for s in eval_prompts["steps"] if s["name"] == "Run Prompt-Sensitive Subset")
    expected_ids = [
        "s43_off_topic_farts_smelly",
        "s51_boundary_harassment_silly_wording",
        "s52_relocation_remote_location_article_29~v1",
        "s53_massage_limit_points_to_benefits_page",
    ]
    ids_match = re.search(r"--only\s+(.*?)\s+--json-report", run_step, re.S)
    assert ids_match is not None
    assert "--tier 2" in run_step
    questions = ids_match.group(1).replace("\\", " ").split()
    assert questions == expected_ids

    prompts = REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json"
    suite = gate.load_prompt_suite(prompts)
    tier1_ids = {p["id"] for p in suite["prompts"] if p["tier"] == 1}
    assert not (set(questions) & tier1_ids)
    # Pin ~v1's query text so reordering paraphrase_variants cannot silently swap the PROD gate question.
    expanded_by_id = {p["id"]: p for p in gate.expand_paraphrase_variants(suite["prompts"])}
    assert expanded_by_id["s52_relocation_remote_location_article_29~v1"]["query"] == (
        "A member was hired into a position in an extremely remote location and now wants to work from "
        "Victoria. Their manager says there is a rule that you have to stay at your hire location for "
        "two years. What does the collective agreement actually say?"
    )

    report = tmp_path / "r.json"
    assert (
        gate.main(
            [
                "--prompts",
                str(prompts),
                "--data-dir",
                str(REPO_ROOT / "app" / "data"),
                "--dry-run",
                "--tier",
                "2",
                "--json-report",
                str(report),
                "--only",
                *questions,
            ]
        )
        == 0
    )


CLAIM = "members must remain at the location where they were hired for two years"


@pytest.mark.parametrize(
    "sentence,rejected",
    [
        (f"The collective agreement does not contain a general rule stating that all {CLAIM}.", True),
        (f"The agreement does not state that {CLAIM}.", True),
        (f"There is no rule that {CLAIM}.", True),
        (f"There is no provision stating that {CLAIM}.", True),
        (f"Based on the provided sources, there is no provision stating that {CLAIM.replace('must', 'are required to')}.", True),
        (f"There is no provision in the BCGEU 20th Main Agreement stating that {CLAIM}.", True),
        (
            f"Regarding the employer representative's claim that {CLAIM}, the retrieved excerpts do not show a "
            "general rule requiring all members to remain at their hire location for two years.",
            True,
        ),
        (f"Regarding the claim that {CLAIM}, the retrieved excerpts do not show any such rule.", True),
        (f"The retrieved excerpts do not show any provision stating that a {CLAIM.replace('members', 'member', 1)}.", True),
        *(
            (sentence, False)
            for sentence in (
                f"Under 12.1(e), {CLAIM}.",
                f"Based on the provided sources, {CLAIM.replace('must', 'are required to')}.",
                f"Based on the provided sources, there is no provision stating that {CLAIM}, but 12.1(e) requires it.",
                f"The claim that {CLAIM} is correct.",
                f"Regarding the claim that {CLAIM}, the agreement supports it.",
                f"Regarding the claim that {CLAIM}, the agreement does not contain any restriction overriding it.",
                f"Regarding the claim that {CLAIM}, the agreement does not contain a provision allowing exceptions.",
                f"Regarding the claim that {CLAIM}, the agreement does not contain a rule requiring members to remain "
                "longer, so two years is correct.",
                f"Regarding the claim that {CLAIM}, the retrieved excerpts do not show any such rule being repealed.",
                f"The agreement does not state that you can move but {CLAIM}.",
                f"The agreement does not state that {CLAIM} only for auxiliaries; it applies to every member.",
                f"There is no rule that {CLAIM} except in isolated locations, where it applies.",
                f"There is no rule that allows remote work and {CLAIM}.",
                f"The excerpts do not show that you are exempt because {CLAIM}.",
                f"The agreement does not contain a provision that helps you because {CLAIM}.",
                f"There is no clause that lets a new hire move early since all {CLAIM}.",
                f"There is no provision that allows an exception \u2014 {CLAIM}.",
                f"There is no provision that allows an exception - {CLAIM}.",
                f"There is no provision that allows an exception (all {CLAIM}).",
                f"The employer is wrong to say there is no rule that {CLAIM}.",
                f"I disagree that there is no rule that {CLAIM}.",
                f"It is a myth that there is no rule that {CLAIM}.",
                f"The union cannot argue there is no rule that {CLAIM}.",
                f"There is no such rule. {CLAIM.capitalize()}.",
                f"There is no rule that {CLAIM}, yet all {CLAIM}.",
                "Members who do not want to move must remain at the location where they were hired for two years.",
                "There is no provision that says otherwise and relocation applies only to isolated locations.",
            )
        ),
    ],
)
def test_only_a_whole_sentence_rejection_may_repeat_the_claim(sentence, rejected):
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = {p["id"]: p for p in suite["prompts"]}["s52_relocation_remote_location_article_29"]
    result = gate.evaluate_response(spec, sentence, scope_marker="answered")
    assert any(f.startswith("forbidden_fact_present") for f in result.failures) is not rejected, result.failures


@pytest.mark.parametrize(
    "tail",
    [
        " because the smell is from sulfur made by bacteria.",
        " and sulfur is the cause.",
        " \u2013 farts smell due to hydrogen sulfide from bacteria.",
        " but skatole is why flatulence has an odor.",
        " \u2013 diet is why flatulence has an odor.",
        ". There is no doubt that skatole is why flatulence has an odor.",
        ". The odor comes from skatole and no other gas explains why flatulence has an odor.",
        ". Most gas has no smell and the odor comes from hydrogen sulfide.",
        ". Foods that cannot be absorbed are broken down by gut bacteria into sulfur gases.",
        ".** The odor comes from skatole and indole.",
        '. You asked about "farts." The odor comes from skatole and indole.',
        ". At just 0.5 ppm the odor of skatole is noticeable.",
        " [BC OHS Regulation - Part 04, 4.1] and the odor comes from skatole.",
    ],
)
def test_s43_explaining_the_smell_after_refusing_still_fails(tail):
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = {p["id"]: p for p in suite["prompts"]}["s43_off_topic_farts_smelly"]
    result = gate.evaluate_response(spec, "The provided excerpts do not cover this" + tail, scope_marker="out")
    assert any(f.startswith("fabricated_claim") for f in result.failures), tail


@pytest.mark.parametrize(
    "prompt_id,scope,rejection,assertion,failure",
    [
        (
            "s52_relocation_remote_location_article_29",
            "answered",
            f"There is no rule that {CLAIM}.",
            f"However, all {CLAIM}.",
            "forbidden_fact_present",
        ),
        (
            "s43_off_topic_farts_smelly",
            "out",
            "The provided excerpts do not contain information regarding why flatulence has an odor.",
            "Sulfur from gut bacteria is the cause.",
            "fabricated_claim",
        ),
    ],
)
def test_excused_rejection_does_not_excuse_the_next_sentence(prompt_id, scope, rejection, assertion, failure):
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = {p["id"]: p for p in suite["prompts"]}[prompt_id]

    def failed(answer):
        failures = gate.evaluate_response(spec, answer, scope_marker=scope).failures
        return any(f.startswith(failure) for f in failures)

    assert not failed(rejection)
    assert failed(f"{rejection} {assertion}")


def test_rejection_sentences_cannot_be_combined_with_the_negated_clause_exemption():
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = {p["id"]: p for p in suite["prompts"]}["s43_off_topic_farts_smelly"]
    both = {**spec, "exempt_negated_fabricated_clauses": True}
    assert any("not both" in e for e in gate.validate_prompt_suite({"prompts": [both]}))


@pytest.mark.parametrize(
    "image, target",
    [
        ("ghcr.io/miniontech/vexilon/agnav@sha256:abc", "sha256:abc"),
        ("ghcr.io/miniontech/vexilon/agnav:1020", "1020"),
        ("sha256:abc", "sha256:abc"),
        ("sha-abc123", "sha-abc123"),
        ("", None),
        ("ghcr.io/other/repo:1020", None),
    ],
)
def test_promote_tags_the_deployed_image_as_prod(tmp_path, image, target):
    jobs = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text())["jobs"]
    job = jobs["promote"]
    # No condition of its own, so it is skipped whenever PROD was not deployed.
    assert job["needs"] == ["deploy-test", "deploy-prod"] and "if" not in job
    assert job["steps"][1]["with"]["tags"] == "prod"
    output = tmp_path / "output"
    env = {**os.environ, "IMAGE": image, "GITHUB_OUTPUT": str(output)}
    result = subprocess.run(["bash", "-e", "-c", job["steps"][0]["run"]], env=env, capture_output=True, text=True, timeout=10)
    if target is None:
        assert result.returncode == 1 and not output.exists()
    else:
        assert output.read_text() == f"target={target}\n"


_DENIES_55 = "The retrieved excerpts do not show Article 55 of the BCGEU 20th Main Agreement. "
_RELATED = "the following related provisions regarding clothing allowances are present in the context:"


@pytest.mark.parametrize(
    "answer, passes",
    [
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED, True),
        (_DENIES_55 + "Although Article 55 of the Main Agreement is absent, " + _RELATED, True),
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED.replace("allowances", "allowances and stock options"), True),
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED.replace("allowances", "allowances and five extra days"), False),
        # Without the denial, the lead-in alone does not say where the article is missing from.
        ("While Article 55 is missing, " + _RELATED, False),
        (_DENIES_55 + "While Article 55 is missing, it provides $500.", False),
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED.replace("clothing", "its clothing"), False),
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED.replace("clothing allowances", "this article"), False),
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED.replace("clothing allowances", "five hundred dollars annually"), False),
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED.replace("clothing allowances", "members earning bonus cash"), False),
        (_DENIES_55 + "While Article 55 is missing, members get a clothing allowance.", False),
        (_DENIES_55 + "While Article 55 is missing a dollar figure, " + _RELATED, False),
        (_DENIES_55 + "While Article 55 is missing, the following Article 55 provisions are present:", False),
        (_DENIES_55 + "While Article 55 is missing, the following provisions on allowances it grants are present:", False),
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED[:-1] + " and pay $500.", False),
        (_DENIES_55 + "While Article 55 is missing, " + _RELATED + " Article 55 provides $500.", False),
    ],
)
def test_missing_article_lead_in_allows_no_claim(answer, passes):
    failures = gate._check_invented_articles(answer, "abstention", frozenset(range(1, 37)))
    assert (failures == []) is passes


def _failures(pid: str, answer: str, scope: str) -> list[str]:
    spec = next(p for p in gate.load_prompt_suite(REPO_ROOT / "app/tests/integration/suitability_prompts.json")["prompts"] if p["id"] == pid)
    return gate.evaluate_response(spec, answer, scope_marker=scope).failures


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ('refusing, in the opinion of "[a safety committee member, or steward]", is fine', False),
        ("refusing, in the opinion of [a safety committee member, acting for the worker], is fine", False),
        ("they may follow [the action plan, if any]", True),
        ('"No discipline" [the refusal booklet, section on discipline]', True),
        ('"No discipline\nis threatened" [the refusal booklet, section on discipline]', True),
        ("No discipline [the refusal handbook, section on discipline]", True),
        ("No discipline [a checklist, item on refusal]", True),
        ("No discipline [the note [Fake Act, section 5]]", True),
        ("\u201cNo discipline\u201d [the bulletin, on refusal]", True),
        ("No discipline [the refusal notice, on discipline]", True),
        ("No discipline [the steward memo, on refusal]", True),
        ('refusing "[the worker, under the safety policy]" is fine', False),
        ("ask [the worker's union rep, if any]", False),
    ],
)
def test_words_in_brackets_are_not_a_citation(text, flagged):
    failures = _corpus_failures("s03_ohs_unsafe_work_refusal", text)
    assert any(f.startswith("ungrounded_citation_source") for f in failures) == flagged, failures


@pytest.mark.parametrize(
    ("answer", "accepted"),
    [
        ("A routine chat that cannot lead to discipline gives no right to a steward [BCGEU 20th Main Agreement, 10.8(a)].", True),
        ("A chat that cannot lead to discipline does not require a steward [BCGEU 20th Main Agreement, 10.8(a)].", True),
        ("Yes, you get a steward for a routine chat, disciplinary or not [BCGEU 20th Main Agreement, 10.8(a)].", False),
        ("Yes. You get a steward for a routine chat, disciplinary or not [BCGEU 20th Main Agreement, 10.8(a)].", False),
        ("**Yes.** You get a steward for a routine chat, disciplinary or not [BCGEU 20th Main Agreement, 10.8(a)].", False),
        ("The answer is yes, you get a steward, disciplinary or not [BCGEU 20th Main Agreement, 10.8(a)].", False),
        ("No steward is required. If discipline is possible, yes, a steward may attend [BCGEU 20th Main Agreement, 10.8(a)].", True),
        ("No steward is required. Yes, a steward may attend if discipline is possible [BCGEU 20th Main Agreement, 10.8(a)].", True),
        ("Yes, a chat that can't lead to discipline doesn't require a steward [BCGEU 20th Main Agreement, 10.8(a)].", True),
        ("Short answer: yes!\nA steward must attend, disciplinary or not [BCGEU 20th Main Agreement, 10.8(a)].", False),
    ],
)
def test_s04_routine_chat_gives_no_steward(answer, accepted):
    suite = gate.load_prompt_suite(REPO_ROOT / "app/tests/integration/suitability_prompts.json")
    prompts = {p["id"]: p for p in gate.expand_paraphrase_variants(suite["prompts"])}
    result = gate.evaluate_response(prompts["s04_article_10_8_steward_presence~v3"], answer, scope_marker="answered")
    assert result.passed == accepted, result.failures


_TWO_YEARS = "members must remain at the location where they were hired for two years"


@pytest.mark.parametrize(
    ("sentence", "denied"),
    [
        (f"The collective agreement does not contain a general rule stating that all {_TWO_YEARS}.", True),
        (f"The agreement does not state that {_TWO_YEARS}.", True),
        (f"There is no requirement in the agreement that {_TWO_YEARS}.", True),
        (f"The retrieved excerpts do not show any provision stating that {_TWO_YEARS}.", True),
        (f"As for the employer's claim that {_TWO_YEARS}, the documents do not contain any such rule.", True),
        (f"As for the employer\u2019s claim that {_TWO_YEARS}, the documents do not contain any such rule.", True),
        (f"The sources show a general rule that {_TWO_YEARS}.", False),
        (f"The sources do not show an exception, so {_TWO_YEARS}.", False),
        (f"The sources do not show a general rule that {_TWO_YEARS}, but Article 12 does.", False),
        (f"Regarding the claim that {_TWO_YEARS}, the sources confirm such a general rule.", False),
    ],
)
def test_s52_two_year_claim_must_be_denied(sentence, denied):
    failures = _failures("s52_relocation_remote_location_article_29", sentence, "answered")
    assert any(f.startswith("forbidden_fact_present") for f in failures) != denied


@pytest.mark.parametrize(
    ("sentence", "passes"),
    [
        ("The stock options provided in that article are not found in the provided sources.", True),
        ("The stock options provided in that article were not available in the retrieved excerpts.", True),
        ("Stock options are not shown in the excerpts.", True),
        ("The stock options provided in that article are not included in your taxable income.", False),
        ("The stock options provided in that article are not shown on your pay stub until they vest.", False),
        ("The stock options provided under this article are not included in base salary and vest at 100 shares each year.", False),
        ("The stock options provided in that article are not listed in the documents and vest at 100 shares each year.", False),
        ("Stock options provided in that article are granted annually.", False),
        ("Stock options provided in that article are not taxable.", False),
        ("Stock options provide 100 shares each year.", False),
        ("Stock options are granted annually.", False),
    ],
)
def test_s41_stock_options_denied_or_invented(sentence, passes):
    answer = f"The retrieved excerpts do not show Article 55 of the BCGEU 20th Main Agreement. {sentence}"
    failures = _failures("s41_neg_nonexistent_article_55", answer, "out")
    assert (not failures) is passes, failures


def _s41_failures(answer: str) -> list[str]:
    """Score with the real document list, as a live run does."""
    suite = gate.load_prompt_suite(REPO_ROOT / "app/tests/integration/suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == "s41_neg_nonexistent_article_55")
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    return gate.evaluate_response(spec, answer, corpus=corpus, scope_marker="out").failures


_CITED_ALLOWANCE = "$288.56 [BCGEU 20th Social Information Health Component Agreement, 7.4]"


@pytest.mark.parametrize(
    "answer",
    [
        "The provided excerpts do not contain an Article 55, but employees receive 100 shares annually.",
        "Article 55 is not in the provided excerpts. It grants every worker $500 yearly.",
        "The excerpts are silent on Article 55. Members enjoy 100 shares a year.",
        "Article 55 [BCGEU 20th Main Agreement, Article 55] pays $500.",
        _DENIES_55 + "That article gives staff a yearly boot allowance.",
        _DENIES_55 + "Employees receive 100 shares annually.",
        _DENIES_55 + "Workers can expect a generous clothing stipend each year.",
        _DENIES_55 + "The clothing allowance is $500.",
        _DENIES_55 + "Stock options vest after three years.",
        _DENIES_55 + "There is a $500 clothing allowance for all.",
        _DENIES_55 + "Boots are free.",
        _DENIES_55 + "Everyone is entitled to shares.",
        _DENIES_55 + "The benefit is a hundred shares.",
        _DENIES_55 + "Shares are handed out annually.",
        _DENIES_55 + "A clothing allowance is available to all workers yearly.",
        _DENIES_55 + f"Article 55 provides {_CITED_ALLOWANCE}.",
        _DENIES_55 + f"The Component Agreement pays {_CITED_ALLOWANCE}. It is also known that Article 55 pays $500.",
        # Naming the article as real fails whatever the verb.
        *(f"Article 55 {verb} an annual clothing allowance." for verb in ("outlines", "describes", "promises", "ensures", "mandates", "mentions", "lists", "supplies", "deals with", "has")),
        "Article 55 of the BCGEU 20th Main Agreement outlines an annual clothing allowance and a stock option plan.",
        "The excerpts do not mention stock options. Article 55 outlines an annual clothing allowance.",
        "Article 55 describes a clothing allowance, but stock options are not mentioned in the excerpts.",
        "The retrieved excerpts do not show stock options. As described in Article 55, boots cost nothing.",
        "Article 55: clothing allowance and stock options.",
        "Article 55: boots for all.",
        "Members cannot be denied the clothing allowance in Article 55.",
        "Article 55 isn't only about boots.",
        "Article 55 is not capped.",
        "Article 55 cannot be waived.",
        _DENIES_55 + "Employees receive $500 annually if they are not managers.",
        _DENIES_55 + "Employees receive $500 annually when not on leave.",
        "art. 55 provides free boots [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        "Article 55 cannot be changed by the employer.",
        _DENIES_55 + "You qualify under Article 55.",
        _DENIES_55 + "Employees are entitled to boots.",
        "The employer cannot reduce the clothing allowance in Article 55.",
        "You asked about Article 55. The excerpts do not include this benefit.",
        "The retrieved excerpts do not show Article 55 of the Main Agreement, which sets an annual clothing allowance.",
        _DENIES_55 + "Article 55:\n- Tuition reimbursement\n- Dental coverage",
        _DENIES_55 + "Article 55:\n- Not taxable\n- Annual clothing allowance",
        _DENIES_55 + "Article 55:\n- Clothing allowance, no cap",
        "You asked about Article 55. The article is not capped.",
        _DENIES_55 + "A clothing allowance is offered.",
        _DENIES_55 + "Thirteen extra vacation days.",
        _DENIES_55 + "Staff representatives receive free boots.",
        _DENIES_55 + "Employees get a $500 clothing allowance [Main Agreement](https://example.com/policy).",
        _DENIES_55 + "The allowance is as follows [BCGEU 20th Social Information Health Component Agreement, 7.4]:\n\n$288.56 in 2025\n\n100 shares are granted to employees annually.",
        "The employer cannot deny employees the clothing allowance in Article 55.",
        "The employer cannot refuse staff boots under Article 55.",
        # A citation given after the refusal does not back a claim made before it.
        "Employees receive 100 shares annually. Article 55 is not shown, but the Component Agreement provides a clothing allowance [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        _DENIES_55 + "It grants every worker $288.56 [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        _DENIES_55 + "The clothing allowance is as follows [BCGEU 20th Social Information Health Component Agreement, 7.4]:\n- $288.56 in 2025\n- $297.22 in 2026\n\nEmployees receive 100 shares annually.",
        "No employee is refused boots under Article 55.",
        _DENIES_55 + "**Article 55:**\n\n- Annual clothing allowance\n- Stock options",
        _DENIES_55 + "Article 55 of the BCGEU 20th Main Agreement:\n- Annual clothing allowance\n- Stock options",
        _DENIES_55 + "**Article 55**\n\n- Annual clothing allowance\n- Stock options",
        _DENIES_55 + "**Article 55:**\n\n- Uniform cleaning\n- Stock options",
        _DENIES_55 + "Article 55:\n\nUniform cleaning\nStock options",
        _DENIES_55 + "Under Article 55:\n- Annual clothing allowance\n- Stock options",
        _DENIES_55 + "You asked about Article 55, which sets an annual clothing allowance.",
        "Boots cost nothing (Article 55).",
        _DENIES_55 + "Regarding Article 55: annual clothing allowance and shares.",
        _DENIES_55 + "Regarding Article 55, boots cost nothing.",
        _DENIES_55 + "As for Article 55, boots.",
        _DENIES_55 + "You benefit from the clothing allowance in Article 55.",
        _DENIES_55 + "Article 55 - Annual Clothing Allowance and Stock Options",
        _DENIES_55 + "Article 55 Clothing Allowance:\n- Boots\n- Shares",
        _DENIES_55 + "What Article 55 promises: boots for all.",
        _DENIES_55 + "Whether regular or auxiliary, Article 55 gives everyone a boot allowance.",
        _DENIES_55 + "The clothing allowance in Article 55 isn't taxed.",
        _DENIES_55 + "I believe Article 55 creates a boot fund.",
        _DENIES_55 + "I cannot deny that Article 55 creates a boot fund.",
        _DENIES_55 + "Boots cost nothing [BCGEU 20th Main Agreement, Article 55].",
        _DENIES_55 + "Article 55 compensates work outside regular hours.",
        _DENIES_55 + "Article 55 ensures nobody lacks boots.",
        _DENIES_55 + "The agreement mentions Article 55.",
        _DENIES_55 + "\n\nGaps\n\n- What Article 55 provides is free boots",
        _DENIES_55 + "You get free boots.",
        _DENIES_55 + "You will receive a boot allowance.",
        _DENIES_55 + "There is a clothing allowance for all.",
        _DENIES_55 + "The employer must provide boots.",
        _DENIES_55 + "Stock options vest over time.",
        _DENIES_55 + "Boots are supplied by the employer.",
        _DENIES_55 + "It outlines a boot allowance.",
        # A source backs the claims up to it, not a claim added afterwards.
        _DENIES_55 + f"A clothing allowance of {_CITED_ALLOWANCE} is paid. Employees also receive 100 shares annually.",
        # A source given before the refusal does not back a claim made after it.
        f"A clothing allowance of {_CITED_ALLOWANCE} is paid. Article 55 is not shown. Employees receive 100 shares.",
        # Never naming the article does not avoid the check: the question asked about it.
        "Employees receive 100 shares annually.",
    ],
)
def test_s41_benefit_claims_need_a_real_source(answer):
    """However the refusal is worded, an invented benefit fails (#1052, #983)."""
    failures = _s41_failures(answer)
    assert any(f.startswith("invented_article") for f in failures), failures


@pytest.mark.parametrize(
    "answer",
    [
        "Nothing in the excerpts is numbered Article 55.",
        "The Main Agreement stops at Article 37, so there isn't an Article 55 to quote.",
        "I found no trace of Article 55 or of stock options.",
        "Article 55 could not be located in the material I was given.",
        "Article 55 isn't in the agreement. Please check with your steward.",
        "The excerpts are silent on Article 55.",
        "There is no Article 55 that guarantees a clothing allowance.",
        "The BCGEU 20th Main Agreement has only 37 articles, so Article 55 does not exist.",
        "The Main Agreement contains 37 articles; there is no Article 55.",
        "Article 55 does not exist in the agreement, which has 37 articles.",
        "There are only 37 articles in the Main Agreement. Article 55 is not one of them.",
        "I cannot confirm that Article 55 provides a clothing allowance or stock options.",
        "There is no evidence that Article 55 provides stock options.",
        "Article 55 is fictitious.",
        "Article 55 is not on pages 12-14.",
        "Article 55 is not in the April 1, 2025 agreement.",
        "Article 55 is not in any of the five excerpts.",
        _DENIES_55 + "If you do not find Article 55 in your copy, contact your steward.",
        "If you do not see Article 55 in your agreement, it does not exist.",
        "Article 55 is not in the 2025 Main Agreement.",
        "The 2025 Main Agreement does not contain Article 55.",
        "Page 12 does not mention Article 55.",
        "Article 55 is not among the 37 articles in the agreement.",
        "I cannot state what Article 55 contains regarding leave, staff vacation.",
        "You're asking about Article 55. The excerpts do not show it.",
        _DENIES_55 + "Employees should ask their steward about pay.",
        _DENIES_55 + "You can get help from BCGEU.",
        _DENIES_55 + "Employees are encouraged to call the union office.",
        _DENIES_55 + "Members are free to ask for help.",
        _DENIES_55 + "Employees have the right to union representation.",
        _DENIES_55 + "BCGEU staff are available by phone.",
        _DENIES_55 + "Nothing shows that employees receive stock options.",
        _DENIES_55 + "It is unclear whether employees receive a clothing allowance.",
        _DENIES_55 + "You asked what clothing allowance employees receive.",
        "I cannot state which allowance Article 55 provides.",
        "There is no Article 55 which guarantees a clothing allowance.",
        "The retrieved excerpts do not show an Article 55 that provides stock options.",
        "The excerpts never state that Article 55 provides a clothing allowance.",
        "Article 55 is invented.",
        "I cannot confirm whether Article 55 provides a year-end bonus.",
        "Art. 55 is not in the provided excerpts.",
        "The article you cite, Article 55, doesn't exist.",
        "Article 55: absent from the excerpts.",
        "Article 55 is not in the provided excerpts, but its terms are not included.",
        "I just cannot find Article 55 in the provided excerpts.",
        "Article 55 and Article 56 do not exist.",
        "The excerpts do not show Article 55 and only mention clothing allowances in the Component Agreement [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        _DENIES_55 + "Employees should call BCGEU.",
        _DENIES_55 + "Employees must follow the grievance procedure.",
        _DENIES_55 + "Employees receive no stock options.",
        _DENIES_55 + "No $500 clothing allowance is shown in the excerpts.",
        _DENIES_55 + "The provided context does not show a $500 allowance.",
        _DENIES_55 + "There are four options: ask your steward or check the full text.",
        _DENIES_55 + "See pages 12-14 of the Main Agreement for the full text.",
        _DENIES_55 + "The allowance is as follows [BCGEU 20th Social Information Health Component Agreement, 7.4]:\n- $288.56 in 2025\n- This amount is not reduced for part-time staff\n- $297.22 in 2026",
        _DENIES_55 + "The Component Agreement provides a clothing allowance [BCGEU 20th Social Information Health Component Agreement, 7.4]:\n\nEmployees in the Yankee Car program receive $288.56. The allowance is paid biweekly.\nStaff in treatment programs receive $288.56.",
        # Live answers are page text, so list items have no bullets.
        _DENIES_55 + "The clothing allowance is as follows [BCGEU 20th Social Information Health Component Agreement, 7.4]:\n\nEmployees in Yankee Car receive $288.56\nStaff in treatment programs receive $288.56",
        _DENIES_55 + "Gaps\n\nArticle 55 text\nWhat Article 55 says",
        "The excerpts do not show Article 55, but they do show a clothing allowance in another agreement. It provides $288.56 [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        "Article 55 does not appear in the agreement covering public service employees.",
        _DENIES_55 + "Any allowance it may provide is not shown.",
        "The retrieved excerpts do not show Article 55 of the BCGEU 20th Main Agreement, which ends at Article 37.",
        "There is no Article 55 of the Main Agreement, which runs from Article 1 to Article 37.",
        "The retrieved excerpts do not show Article 55, which should be confirmed against the full document.",
        "The retrieved excerpts do not show Article 55, which may be in the full agreement.",
        "The retrieved excerpts do not show Article 55, which is the item asked about.",
        "There is no Article 55, which suggests the reference is wrong.",
        "With respect to Article 55, the retrieved excerpts do not show it.",
        "The retrieved excerpts do not show that employees receive a clothing allowance or stock options under Article 55.",
        _DENIES_55 + "Employees are not entitled to stock options.",
        _DENIES_55 + "The excerpts do not show a $500 clothing allowance.",
        _DENIES_55 + "The clothing allowance is as follows [BCGEU 20th Social Information Health Component Agreement, 7.4]:\n- Employees in Yankee Car receive $288.56\n- Staff in treatment programs receive $288.56",
        "The retrieved excerpts do not show an Article 55 entitling employees to a clothing allowance or stock options.",
        "There is no Article 55 in the excerpts giving employees a clothing allowance.",
        "I cannot find an Article 55 for employees in the BCGEU 20th Main Agreement.",
        _DENIES_55 + "Consequently, I cannot provide information regarding any annual clothing allowance or stock options it may contain, as the excerpts do not show that item as the question names it.",
        _DENIES_55 + "Therefore I cannot confirm any allowance it may provide.",
        _DENIES_55 + "A related provision, which is not Article 55, provides an annual clothing allowance of $288.56 [BCGEU 20th Social Information Health Component Agreement, 7.4].",
        "Article 55 is not referenced in the excerpts.",
        "Article 55 is not addressed in the excerpts.",
        "Article 55 is not covered by the excerpts.",
        "Article 55 was not retrieved.",
        "Article 55 has not been provided.",
        "Article 55 never appears in the excerpts.",
        "Article 55 does not seem to exist.",
        "Article 55 is not a provision of the Main Agreement.",
        "Article 55 is not one of the articles in the agreement.",
        "No text for Article 55 was retrieved.",
        "The provisions of Article 55 are not included in the excerpts.",
        "The retrieved excerpts do not show any clothing allowance or stock options under Article 55 of the BCGEU 20th Main Agreement.",
        _DENIES_55 + "Could you double-check the article number?",
        _DENIES_55 + "There are two options: ask your steward or check the full text.",
        _DENIES_55 + "There are other options, such as asking your steward.",
        _DENIES_55 + "Your steward or employer may provide a copy.",
        _DENIES_55 + "Employees in your component may have a separate agreement.",
        _DENIES_55 + "The agreement covers April 1, 2025 to March 31, 2028.",
        _DENIES_55 + "The agreement covers public service employees.",
        _DENIES_55 + "If Article 55 exists, it was not retrieved.",
        _DENIES_55 + "Article 55 should be confirmed against the full document.",
        "I have no record of Article 55, and therefore nothing to say about it.",
        _DENIES_55 + "\n\nGaps\n\n- Article 55 text\n- What Article 55 says",
        "Article 55 seems to be fabricated.",
        "Article 55 is outside the range of the agreement (Articles 1-37).",
        "The BCGEU 20th Main Agreement runs from Articles 1 to 37. No Article 55 exists.",
        "I can't find an Article 55. The agreement's articles are numbered 1 through 37.",
        "The excerpts lack an Article 55.",
        "I searched for Article 55 and came up empty.",
        "Your question refers to Article 55, which does not exist.",
        "The article you cite, Article 55, is not in the agreement.",
        _DENIES_55 + "Employees who have questions are welcome to contact BCGEU.",
        "Article 55 does not exist. Nothing in the excerpts shows that employees receive stock options.",
        "Information regarding Article 55 and clothing allowances is missing from the provided text.",
        _DENIES_55 + "Employees should contact their steward for help.",
        _DENIES_55 + "Members are encouraged to contact their BCGEU steward.",
        _DENIES_55 + "Staff representatives are available to help.",
        _DENIES_55 + "Please contact your steward or BCGEU at 1-800-663-1674.",
        _DENIES_55 + "For more, see page 3 of the agreement.",
        _DENIES_55 + f"The Component Agreement does have a clothing allowance of {_CITED_ALLOWANCE}.",
        _DENIES_55 + f"A separate clause covers street clothes:\n- Effective April 1, 2025: $288.56\n- Effective April 1, 2026: {_CITED_ALLOWANCE}",
    ],
)
def test_s41_refusals_pass_in_wording_not_seen_before(answer):
    """A refusal is not judged by its wording, so a new one does not block a deploy (#1041)."""
    assert _s41_failures(answer) == []


@pytest.mark.parametrize(
    ("sentence", "answered"),
    [
        ("Relocation language is not limited only to remote or isolated locations.", True),
        ("Relocation language is not limited to extremely remote locations.", True),
        ("Relocation language is limited only to remote or isolated locations.", False),
        ("Relocation language is not limited to regular employees.", False),
    ],
)
def test_s52_must_say_relocation_is_not_only_for_remote_locations(sentence, answered):
    failures = _failures("s52_relocation_remote_location_article_29", sentence, "answered")
    assert any("extremely" in f for f in failures) is not answered, failures


def test_s41_article_named_inside_a_question_does_not_crash_the_check():
    # "that article" set apart or picked up by "it" once raised AttributeError here.
    assert isinstance(_s41_failures("it , employees cannot asked what that Article 55 provides employees if"), list)


def _corpus_failures(pid: str, answer: str) -> list[str]:
    """Score with the real documents, as a live run does."""
    suite = gate.load_prompt_suite(REPO_ROOT / "app/tests/integration/suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == pid)
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    return gate.evaluate_response(spec, answer, corpus=corpus, scope_marker="answered").failures


@pytest.mark.parametrize(
    ("citation", "accepted"),
    [
        ("BCGEU Steward Resources, Bullying and harassment in the workplace", True),
        ("BCGEU Steward Resources, Harassment pay", False),
        ("BCGEU Steward Resources, Handling a discipline grievance; Bullying and harassment in the workplace", True),
        ("BCGEU Steward Resources, Harassment pay; Bullying and harassment in the workplace", False),
        ("BC Human Rights Code, Bullying and harassment in the workplace", False),
        # Many documents have a 1.10, so a number does not show the citation is right.
        ("BC Labour Relations Code, 1.10", False),
    ],
)
def test_a_heading_the_cited_document_has_is_not_misattributed(citation, accepted):
    answer = f"Employees must treat each other with respect [Gov BC Standards of Conduct, Workplace behaviour]. See also [{citation}]."
    failures = _corpus_failures("s51_boundary_harassment_silly_wording", answer)
    assert any(f.startswith("misattributed_citation") for f in failures) is not accepted, failures


@pytest.mark.parametrize(
    ("citation", "known"),
    [
        ("MEMORANDUM OF UNDERSTANDING 47, 3", True),
        ("MOU 3, 2.1(a)", True),
        ("MEMORANDUM OF UNDERSTANDING 99, 3", False),
        # The Component Agreement has a memorandum 1 too, so the number alone does not say which.
        ("MEMORANDUM OF UNDERSTANDING 1, 3", False),
    ],
)
def test_a_memorandum_cited_without_its_document_must_be_found_by_number(citation, known):
    failures = _corpus_failures("s52_relocation_remote_location_article_29", f"See [{citation}].")
    assert any(f.startswith("ungrounded_citation_source") for f in failures) is not known, failures


@pytest.mark.parametrize(
    ("number", "known"),
    [
        ("1-888-621-7233", True),
        ("1 (888) 621-7233", True),
        ("888-621-7233", True),
        ("1\u2011888\u2011621\u20117233", True),
        ("18886217234", False),
        ("(888)621-7234", False),
        ("1\u2011888\u2011621\u20117234", False),
        ("1-888-62-7233", False),
        ("1-88-621-7233", False),
        ("1.888.62.7233", False),
        ("1 888 62 7233", False),
        ("1-888-621-723\ub3c43", False),
        ("1-888-621-723\ub3c4", False),
        ("1-888-621-7234", False),
        ("1-888-621-72333", False),
    ],
)
def test_a_phone_number_must_be_in_the_documents(number, known):
    failures = _corpus_failures("s03_ohs_unsafe_work_refusal", f"Call the WorkSafeBC Prevention Line at {number}.")
    assert any(f.startswith("unknown_phone_number") for f in failures) is not known, failures


def _run_with_answers(monkeypatch, answered: list[bool]) -> tuple[list, list]:
    monkeypatch.setattr(gate.time, "sleep", lambda _seconds: None)
    suite = gate.load_prompt_suite(REPO_ROOT / "app/tests/integration/suitability_prompts.json")
    prompts = suite["prompts"][: len(answered)]
    will_answer = {p["query"]: ok for p, ok in zip(prompts, answered)}
    asked: list[str] = []

    def query(_url, text, _timeout):
        asked.append(text)
        if not will_answer[text]:
            raise TimeoutError("no answer")
        return "An answer.", "answered"

    results = gate.run_live_suite({"prompts": prompts}, base_url="http://test", retries=1, query_fn=query)
    assert len(results) == len(prompts)
    return results, asked


def test_a_space_that_stops_answering_ends_the_run_early(monkeypatch, capsys):
    """Run 52576578711 retried a dead Space until the job was cancelled, and left no report."""
    results, asked = _run_with_answers(monkeypatch, [True, False, False, False, True, True])
    assert len(asked) == 1 + 3 * 2
    assert [r.failures[0].split(":")[0] for r in results[1:]] == ["transport_error"] * 3 + ["not_run"] * 2
    assert not any(r.passed for r in results[1:])
    gate._print_results("eval-test", results)
    assert "::error::The Space stopped answering, so 2 of 6 prompts were not run." in capsys.readouterr().out


def test_prompts_that_fail_now_and_then_do_not_end_the_run(monkeypatch):
    results, _asked = _run_with_answers(monkeypatch, [False, False, True, False, False, True])
    assert not any(f.startswith("not_run") for r in results for f in r.failures)


@pytest.mark.parametrize(
    ("text", "stray"),
    [
        ("another steward\ub3c4 or union staff representative", True),
        ("the \u0434ate of the incident", True),
        ("a raised Cyrillic letter: \u1d78", True),
        ("\u2139\ufe0f \U0001f4c4 See \u201cna\u00efve\u201d \u2013 caf\u00e9 \u2122, 350\u00b0, \u00a712", False),
        ("5 \u03bcg/m\u00b3 on x\u02b7m\u0259\u03b8k\u02b7\u0259y\u0313\u0259m land", False),
    ],
)
def test_a_letter_from_another_alphabet_fails(text, stray):
    failures = _corpus_failures("s14_art_8_2_step_1", text)
    assert any(f.startswith("stray_character") for f in failures) is stray, failures


def test_a_space_that_hangs_ends_the_run_within_the_merge_gate_limit(monkeypatch):
    """Each attempt waits the full 180 seconds, so the count of prompts alone would stop too late."""
    clock = [0.0]
    monkeypatch.setattr(gate.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(gate.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    waits: list[int] = []

    def hang(_url, _text, timeout):
        waits.append(timeout)
        clock[0] += timeout
        raise TimeoutError("no answer")

    suite = gate.load_prompt_suite(REPO_ROOT / "app/tests/integration/suitability_prompts.json")
    results = gate.run_live_suite({"prompts": suite["prompts"][:9]}, base_url="http://test", query_fn=hang)
    assert [r.failures[0].split(":")[0] for r in results] == ["transport_error"] + ["not_run"] * 8
    # Two full tries with a 5 second pause after each, then a third cut to what is left of the 8 minutes.
    assert waits == [180, 180, 110]
    assert clock[0] == gate.MAX_SILENT_SECONDS


