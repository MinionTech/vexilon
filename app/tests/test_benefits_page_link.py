"""A question about the benefit plans gets a link to the government benefits page (#1120)."""

import json
from pathlib import Path

import pytest

import main as app
from services import llm as llm_service
from test_whole_agreement_check import Chat

NOTE = llm_service.BENEFITS_PAGE_NOTE
MASSAGE = "How much massage am I covered for?"
NOT_SHOWN = "The sources do not show a massage limit [BCGEU 20th Main Agreement, 25.2].\n[[scope:partial]]"
SUITE = Path(__file__).parent / "integration" / "suitability_prompts.json"


@pytest.fixture
def chat(monkeypatch):
    return Chat(monkeypatch)


@pytest.mark.parametrize("question", [
    MASSAGE,
    "What are my dental benefits?",
    "How often can I get new glasses?",
    "What is the annual physiotherapy limit?",
    "What happens to my benefits while I am on leave?",
    "Does the drug plan cover this?",
])
def test_a_benefit_plan_question_gets_the_link(question):
    assert llm_service.benefits_page_note(question, "partial") == NOTE


@pytest.mark.parametrize("question", [
    "Can I have time off for a dental appointment?",
    "How can I challenge my employer's denial of dental coverage?",
    "Who supplies my safety glasses?",
    "How do I top up STIIP benefits to 100% of regular pay?",
    "Can my employer make me take a drug test?",
    "What does Article 8 say about time limits?",
])
def test_other_questions_do_not_get_the_link(question):
    assert llm_service.benefits_page_note(question, "answered") == ""


@pytest.mark.parametrize("scope, linked", [
    ("answered", True), ("partial", True), ("not_found", True), (None, True), ("out", False), ("refer", False),
])
def test_a_refused_or_referred_question_does_not_get_the_link(scope, linked):
    assert bool(llm_service.benefits_page_note(MASSAGE, scope)) == linked


def test_only_the_benefit_questions_of_the_suitability_suite_get_the_link():
    prompts = json.loads(SUITE.read_text(encoding="utf-8"))["prompts"]
    questions = {
        p["id"][:3]: [p["query"], *(v["query"] for v in p.get("paraphrase_variants") or [])] for p in prompts
    }
    linked = {pid for pid, asked in questions.items() if any(llm_service.benefits_page_note(q, "answered") for q in asked)}
    assert linked == {"s06", "s08", "s53"}


async def test_the_link_is_shown_but_not_fact_checked(chat):
    screen = await chat.ask(MASSAGE, NOT_SHOWN)
    assert screen.count(NOTE) == 1
    assert screen.startswith("The sources do not show a massage limit")
    if "Reference Documents" in screen:
        assert screen.index(NOTE) < screen.index("Reference Documents")
    checked = chat.verify.await_args.args[0]
    assert "gov.bc.ca" not in checked and checked.startswith("The sources do not show a massage limit")


async def test_an_error_does_not_get_the_link(chat):
    assert NOTE not in await chat.ask(MASSAGE, app.PROVIDER_DOWN_MESSAGE)


def test_the_link_does_not_steer_the_next_search():
    history = [{"role": "user", "content": MASSAGE}, {"role": "assistant", "content": "Not shown." + NOTE}]
    assert "Benefit plan details" not in llm_service._format_history_for_condense(history)
