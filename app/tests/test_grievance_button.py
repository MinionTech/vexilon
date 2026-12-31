"""An answer about filing a grievance offers the Grievance Builder."""

import pytest

import main as app
from test_whole_agreement_check import Chat

ANSWER = "Step 1 comes first [BCGEU 20th Main Agreement, 8.4].\n[[scope:answered]]"
ASK = "How do I file a grievance?"


@pytest.fixture
def chat(monkeypatch):
    return Chat(monkeypatch)


def _buttons(chat: Chat) -> list[str]:
    return [action.name for action in chat.store["last_assistant_message"].actions]


@pytest.mark.parametrize("question", [ASK, "How can I challenge my employer's denial of dental coverage?"])
async def test_a_grievance_question_is_answered_and_offers_the_builder(chat, question):
    assert (await chat.ask(question, ANSWER)).startswith("Step 1 comes first")
    assert _buttons(chat) == ["start_grievance", "save_conversation"]
    assert not chat.store.get(app.WIZARD_SESSION_KEY)  # offered, not started


@pytest.mark.parametrize("question", ["What are my dental benefits?", "What does Article 8 say about time limits?"])
async def test_other_questions_do_not_offer_the_builder(chat, question):
    await chat.ask(question, ANSWER)
    assert _buttons(chat) == ["save_conversation"]


async def test_an_error_does_not_offer_the_builder(chat):
    await chat.ask(ASK, app.PROVIDER_DOWN_MESSAGE)
    assert _buttons(chat) == ["save_conversation"]


async def test_a_finished_draft_does_not_offer_the_builder_again(chat):
    facts = {"issue_summary": "I want to file a grievance about a written warning.", "remedy": "Remove it."}
    chat.store[app.WIZARD_SESSION_KEY] = app.wizard_state_after_failed_draft(facts)
    assert app.query_requests_grievance_forms(app.build_draft_query(facts))
    await chat.ask("retry draft", ANSWER)
    assert _buttons(chat) == ["save_conversation"]


async def test_the_button_opens_the_first_step(chat):
    await chat.ask(ASK, ANSWER)
    button = chat.store["last_assistant_message"].actions[0]
    await app.on_start_grievance(button)
    assert chat.store["last_assistant_message"].content == app.wizard_intro_message()
    assert chat.store[app.WIZARD_SESSION_KEY] == app.default_wizard_state()
    assert len(chat.systems) == 1  # opening it does not call the model


async def test_an_old_button_does_not_reset_an_intake_in_progress(chat):
    started = {**app.default_wizard_state(), "step": 3, "facts": {"issue_summary": "written warning"}}
    chat.store[app.WIZARD_SESSION_KEY] = started
    await app.on_start_grievance(app.cl.Action(name="start_grievance", payload={}))
    assert chat.store[app.WIZARD_SESSION_KEY] == started
    assert "still in progress" in chat.store["last_assistant_message"].content
