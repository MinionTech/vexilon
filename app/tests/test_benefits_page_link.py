"""Answers about the benefit plans link to the government benefits page (#1120)."""

from pathlib import Path

import pytest

import main as app
from services import llm as llm_service
from test_full_agreement import MAIN, PATHS
from test_whole_agreement_check import Chat

NOTE = llm_service.BENEFITS_PAGE_NOTE
MASSAGE = "How much massage am I covered for?"
NOT_SHOWN = f"The sources do not show a massage limit. The Employer pays the premium [{MAIN}, 25.2]."


@pytest.fixture
def chat(monkeypatch):
    chat = Chat(monkeypatch)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    monkeypatch.setattr(
        app, "search_index_batch", lambda *_: [[{"text": "## 25.2 Extended Health Care Plan", "source": MAIN}]]
    )
    return chat


@pytest.mark.parametrize("answer", [
    NOT_SHOWN,
    f"Part A is covered at 100% [{MAIN}, 25.3(a)(1)].",
    f"Coverage continues during the leave [{MAIN}, 21.7; {MAIN}, 25.4].",
    f"Both plans are listed [{MAIN}, 25.1, 25.2].",
    f"The premiums are paid by the Employer [{MAIN}, Article 25].",
    "Under Clause 25.2, the Employer pays the premium.",
    "Clauses 25.2 and 25.3 cover this.",
    "Clause 25.3(a) of the BCGEU 20th Main Agreement covers this.",
    "The Employer pays [bcgeu 20th main agreement, 25.4].",
    "See 25.2 of the BCGEU 20th Main Agreement.",
    "Camps must be safe under Clause 25.2 [BCGEU 20th Main Agreement, 25.2].",
    "Under Clause 25.2 [BCGEU 20th Main Agreement], the Employer pays the premium.",
    "Under Clause 25.2 of the BCGEU 20th Main Agreement, the Employer pays the premium, and you must apply within 30 days [BCGEU 20th Main Agreement, 8.3].",
    "See 25.2 of the BCGEU 20th Main Agreement, and you must apply within 30 days [BCGEU 20th Main Agreement, 8.3].",
    f"The Employer pays the premium [{MAIN}, EXTENDED HEALTH CARE PLAN].",
    f"Basic life is described there [{MAIN}, Information Appendix 1 - Employee Basic Life Insurance].",
    "Under Clause 25.2, benefits follow the existing policy of the plan.",
    f"See [{MAIN}, Article 25 - Health and Welfare].",
    "Under Clause 25.2, see [the guide](https://example.com).",
    "Clause 25.2 of the collective agreement covers extended health.",
    "Clause 25.2 of **the BCGEU 20th Main Agreement**.",
    "Clause 25.2 of the **BCGEU 20th Main Agreement**.",
    f"See [{MAIN}, 25.1; Information Appendix 1 - Employee Basic Life Insurance].",
    "Coverage is in Clause 25.2. The BC OHS Regulation sets camp rules.",
    "Under Clause 25.2, the Employer must act on the claim.",
    "Under Clause 25.2, the Employer pays the monthly premium for regular employees in the Social, Information & Health Component.",
    f"Part A is 100% [{MAIN}, 25.1; 25.3].",
    f"See [{MAIN}, Article 25 - **Health and Welfare**].",
])
def test_an_answer_that_cites_a_benefit_plan_clause_gets_the_link(answer):
    assert llm_service.benefits_page_note(MASSAGE, answer, "answered") == NOTE  # the question's words do not count here


@pytest.mark.parametrize("question, answer", [
    ("My supervisor gives me unwanted shoulder massages. Is that harassment?", f"Yes [{MAIN}, 1.7]."),
    ("Can I take time off to go to the dentist?", f"Yes, up to two hours [{MAIN}, 20.11]."),
    ("Who pays for a medical exam?", f"The Employer does [{MAIN}, 25.7]."),
    ("How do I reach EFAP?", f"Call the program [{MAIN}, 25.9]."),
    ("How do I reach EFAP?", f"Call the program [{MAIN}, Article 25, 25.9]."),
    ("Who pays meals?", f"See [{MAIN}, 22.4; BC OHS Regulation - Part 25, 25.2]."),
    ("Who pays meals?", f"See [{MAIN}, 22.4; BC OHS Regulation - Part 25, Clause 25.2]."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2(a) of the BC OHS Regulation."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2 in the BC OHS Regulation."),
    ("How much leave do I get?", "The Main Agreement gives 25.4 hours of leave."),
    ("I am aggrieved by my denied dental claim", f"Dental cover is in [{MAIN}, 25.3]."),
    ("Are camps covered?", "Camps must be safe [BC OHS Regulation - Part 25, Clause 25.2]."),
    ("What is in the camp rules?", "Camps must be safe [BC OHS Regulation - Part 25, 25.2]."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2 [BC OHS Regulation - Part 25, 25.2]."),
    ("Are camps covered?", "Camps must be safe under Clauses 25.2 and 25.3 [BC OHS Regulation - Part 25, 25.2, 25.3]."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2 [BC OHS Regulation - Part 25, 25.2; BCGEU 20th Main Agreement, 10.1]."),
    ("Are gloves provided?", "Clause 25.2 of the Component Agreement requires protective equipment."),
    ("Are gloves provided?", "Clause 25.2 of the Social, Information & Health Component Agreement requires protective equipment."),
    ("What is my pay?", "Clause 25.2 of the BCGEU 20th Main Agreement Wage Scales lists the rate."),
    ("What is my pay?", "See [BCGEU 20th Main Agreement Wage Scales, 25.2]."),
    ("What is my pay?", "Clause 25.2 [BCGEU 20th Main Agreement Wage Scales]."),
    ("Are camps covered?", "Camps must be safe under Clauses 25.2 and 25.3 of the BC OHS Regulation."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2, 25.3 of the BC OHS Regulation."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2 and Article 25.3 [BC OHS Regulation - Part 25, 25.2, 25.3]."),
    ("Are camps covered?", "Under Clause 25.2, camps must be safe [BC OHS Regulation - Part 25, 25.2]."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2 (BC OHS Regulation)."),
    ("How do I top up STIIP?", f"Use banked time [{MAIN}, Appendix 4, 1.25]."),
    ("My dental claim was denied, can I grieve it?", f"Dental cover is in [{MAIN}, 25.3]."),
    ("Are camps covered?", f"See [{MAIN}, Appendix 4, 25.2]."),
    ("Are camps covered?", "The BC OHS Regulation, Clause 25.2, applies."),
    ("Are camps covered?", "Clause 25.2, BC OHS Regulation, applies."),
    ("Are camps covered?", "Clauses 25.2, 25.3, and 25.4 of the BC OHS Regulation apply."),
    ("How do I top up STIIP?", f"Under Clause 25.2, use banked time [{MAIN}, Appendix 4]."),
    ("What is in MOU 13?", f"Under Clause 25.2 [{MAIN}, MOU 13]."),
    ("What is my pay?", "Under Clause 25.2, the BCGEU 20th Main Agreement Wage Scales set the rate."),
    ("What is my pay?", "See Clause 25.2 of the BCGEU 20th Main Agreement - Wage Scales."),
    ("Are camps covered?", "Clause 25.2 of the Agreement [BC OHS Regulation - Part 25, 25.2]."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25; {MAIN}, 25.9]."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25 - Medical Examination]."),
    ("Are camps covered?", "The BCGEU 20th Main Agreement covers pay; Clause 25.2, BC OHS Regulation, covers camps."),
    ("Are camps covered?", "The BCGEU 20th Main Agreement covers pay, and Clause 25.2, BC OHS Regulation, covers camps."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2, and the BC OHS Regulation sets camp rules."),
    ("What is in Appendix 4?", "Clause 25.2, Appendix 4, covers this."),
    ("What is in MOU 13?", "Under MOU 13, Clause 25.2 applies."),
    ("What is in Appendix 4?", f"See [{MAIN}, Appendix 4 - Dental Plan]."),
    ("What is my pay?", "Clause 25.2, BCGEU 20th Main Agreement (Wage Scales), applies."),
    ("What is my pay?", "Clause 25.2, BCGEU 20th Main Agreement: Wage Scales, applies."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25: Medical Examination]."),
    ("Who pays for a medical exam?", f"The Employer does [{MAIN}, Article 25; 25.7]."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25 (Medical Examination)]."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25 - **Medical Examination**]."),
    ("What is my pay?", f"See [{MAIN}, Wage Scales, 25.2]."),
    ("What is my pay?", f"See [{MAIN}, 25.2 (Wage Scales)]."),
    ("What is in MOA 1?", f"See [{MAIN}, MOA 1, 25.2]."),
    ("What is in LOA 1?", f"See [{MAIN}, LOA 1, 25.2]."),
    ("Are camps covered?", "Camps must be safe under Clause 25.2, and the Workers Compensation Act sets camp rules."),
    ("What is my pay?", "Clause 25.2 of the BCGEU 20th Main Agreement, Wage Scales, lists the rate."),
    ("What is my pay?", "See 25.2 of the BCGEU 20th Main Agreement, Wage Scales."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25; **25.7**]."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25; s. 25.7]."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25; §25.7]."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25; cl. 25.7]."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25; art. 25.7]."),
    ("What is in MOA 1?", "Under MOA 1, Clause 25.2 applies."),
    ("What is in LOA 1?", "Under LOA 1, Clause 25.2 applies."),
    ("What is in MOA 1?", "Clause 25.2 (MOA 1) applies."),
    ("What is in LOA 1?", "Clause 25.2 (LOA 1) applies."),
    ("What is my pay?", "Clause 25.2 of the BCGEU 20th Main Agreement **Wage Scales** lists the rate."),
    ("What is my pay?", "Clause 25.2 of the BCGEU 20th Main Agreement - **Wage Scales** lists the rate."),
    ("What is my pay?", "See 25.2 of the BCGEU 20th Main Agreement **Wage Scales**."),
    ("Are camps covered?", f"Camps must be safe under Clause 25.2 [BC OHS Regulation - Part 25, 25.2; {MAIN}]."),
    ("Are camps covered?", f"Under Clause 25.2, the Employer pays 100% [{MAIN}; BC OHS Regulation, 25.2]."),
    ("What is in the policy?", "Under Clause 25.2 [the guide](https://example.com), see [Some Other Policy, 25.2]."),
    ("What is in MOA 1?", f"Under Clause 25.2, see [{MAIN}; MOA 1]."),
    ("What is in Appendix 4?", f"Under Clause 25.2, see [{MAIN}; Appendix 4]."),
    ("Are camps covered?", f"Under Clause 25.2, see [{MAIN}; BC OHS Regulation]."),
    ("What is in MOA 1?", f"Under Clause 25.2, MOA 1 applies [{MAIN}]."),
    ("Are camps covered?", f"Under Clause 25.2, see [{MAIN}] and [BC OHS Regulation, 25.2]."),
    ("What is my pay?", "Clause 25.2 of **the BCGEU 20th Main Agreement** - **Wage Scales** lists the rate."),
    ("What is my pay?", "Clause 25.2 of the **BCGEU 20th Main Agreement**, Wage Scales."),
    ("What is my pay?", "Clause 25.2 of **BCGEU 20th Main Agreement** Wage Scales lists the rate."),
    ("Who pays for a medical exam?", f"See [{MAIN}, Article 25 - _Medical Examination_]."),
    ("What is in Appendix 4?", "Clause 25.2 of the Main Agreement's Appendix 4 explains the top-up."),
    ("What is in Appendix 4?", f"Clause 25.2 of the {MAIN}, Appendix 4 lists it."),
    ("What is in MOU 13?", f"Clause 25.2 of the {MAIN}, MOU 13."),
    ("What is my pay?", f"Clause 25.2 of the {MAIN}'s Wage Scales."),
    ("Who pays for a medical exam?", f"Under Clause 25.2, see Clause 25.7 [{MAIN}, 25.7]."),
    ("Who pays for a medical exam?", f"Under Clause 25.2, see Clause 25.7 [{MAIN}, Article 25; 25.7]."),
    ("Who pays for a medical exam?", f"Under Clause 25.2, see Clause 25.7 [{MAIN}; 25.7]."),
    ("How do I top up?", f"Under Clause 25.2, the Employer pays 2.5 hours [{MAIN}, 8.3]."),
    ("Who pays for a medical exam?", f"Clause 25.2 (cf. 25.7) [{MAIN}, 25.7]."),
    ("What is the deadline for grieving a rejected dental claim?", f"Dental cover is in [{MAIN}, 25.3]."),
    ("What is the deadline for grieving a denied extended health claim?", f"Dental cover is in [{MAIN}, 25.3]."),
    ("What is the deadline for grieving my reduced extended health coverage?", f"Extended health is in [{MAIN}, 25.2]."),
])
def test_other_answers_do_not_get_the_link(question, answer):
    assert llm_service.benefits_page_note(question, answer, "answered") == ""


@pytest.mark.parametrize("scope, linked", [
    ("answered", True), ("partial", True), ("not_found", True), ("out", False), ("refer", False), (None, False),
])
def test_only_an_answer_known_not_to_be_a_refusal_gets_the_link(scope, linked):
    assert bool(llm_service.benefits_page_note(MASSAGE, NOT_SHOWN, scope)) == linked


@pytest.mark.parametrize("question", [
    MASSAGE, "What does my health plan cover?", "Are braces covered?", "Is RMT covered?",
    "My coworker said massages are covered. Are they?", "How many massage appointments are covered per year?",
    "How do I get in touch with Canada Life about my massage claim?",
    "My manager wants to touch base about my dental coverage",
    "Is vision for dependents covered?",
])
def test_an_answer_that_falls_short_gets_the_link_without_a_citation(question):
    answer = "The provided documents do not show this. Confirm with a staff representative."
    assert llm_service.benefits_page_note(question, answer, "not_found") == NOTE
    assert llm_service.benefits_page_note(question, answer, "partial") == NOTE
    for other in (
        "Is there a pet allowance?",
        "My coworker keeps giving me massages",
        "Who supplies my prescription safety glasses?",
        "What is the vision for the future?",
        "What is the union's vision statement?",
        "What is the employer's vision and mission?",
        "What is our vision for remote work?",
        "My supervisor touched me during a massage comment",
    ):
        assert llm_service.benefits_page_note(other, answer, "not_found") == ""


def test_the_line_names_the_right_clauses():
    agreement = PATHS[MAIN][0] if isinstance(PATHS[MAIN], tuple) else PATHS[MAIN]
    text = Path(agreement).read_text(encoding="utf-8")
    assert "## 25.2 Extended Health Care Plan" in text and "## 25.3 Dental Plan" in text
    assert "extended health care plan is Clause 25.2 and its dental plan is Clause 25.3" in NOTE


@pytest.mark.parametrize("question", [
    "My spouse died and I am grieving. What life insurance is paid?",
    "My spouse died and I am grieving the loss of coverage. What life insurance is paid?",
])
def test_grieving_a_death_is_not_a_grievance(question):
    assert llm_service.benefits_page_note(question, f"Group life [{MAIN}, 25.4].", "answered") == NOTE


async def test_the_link_is_shown_but_not_fact_checked(chat):
    screen = await chat.ask(MASSAGE, f"{NOT_SHOWN}\n[[scope:partial]]")
    assert screen.count(NOTE) == 1
    assert screen.index(NOT_SHOWN) < screen.index(NOTE) < screen.index("Reference Documents")
    checked = chat.verify.await_args.args[0]
    assert NOT_SHOWN in checked and "gov.bc.ca" not in checked


async def test_an_error_does_not_get_the_link(chat):
    assert NOTE not in await chat.ask(MASSAGE, app.PROVIDER_DOWN_MESSAGE)


def test_the_model_does_not_see_the_link_on_the_next_turn():
    history = [{"role": "user", "content": MASSAGE}, {"role": "assistant", "content": "Not shown." + NOTE}]
    assert llm_service._recent_turns(history)[1]["content"] == "Not shown."
    assert "Benefit plan details" not in llm_service._format_history_for_condense(history)
    assert history[1]["content"].endswith(NOTE)  # a download still has it
