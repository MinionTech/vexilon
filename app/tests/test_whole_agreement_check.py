"""Before a member is told "not found", the whole agreement is read (#1088)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest

import main as app
from services import llm as llm_service
from test_full_agreement import AGREEMENT, MAIN, PATHS

STATUTE = {"text": "statute excerpt", "source": "Employment Standards Act"}
NOT_FOUND = "The sources do not show a relocation limit.\n[[scope:not_found]]"
FOUND = "Yes, see [BCGEU 20th Main Agreement, 12.1(e)].\n[[scope:answered]]"
CLAUSE_12_1 = "ineligible for transfer or demotion from one geographic"


@pytest.fixture(autouse=True)
def selected_articles(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)


class Chat:
    """The real chat handler over a stand-in model, which gives one reply per call."""

    def __init__(self, monkeypatch):
        self.systems: list[str] = []
        self.screens: list[str] = []  # the answer's text after every change
        self.replies: list = []
        self.scopes: list[str] = []
        self.store = {"history": []}
        self.verify = AsyncMock()

        async def model(*_, system, **__):
            self.systems.append(system)
            reply = self.replies[len(self.systems) - 1]
            if callable(reply):
                await reply()
            for start in range(0, len(reply), 7):
                yield reply[start : start + 7]

        def search(index, chunks, queries, top_ks):
            return [[STATUTE] for _ in queries]

        async def window(payload):
            self.scopes.append(payload["scope"])

        monkeypatch.setattr("chainlit.Message", self.message)
        monkeypatch.setattr("chainlit.user_session.set", self.store.__setitem__)
        monkeypatch.setattr("chainlit.user_session.get", lambda k, default=None: self.store.get(k, default))
        monkeypatch.setattr("chainlit.send_window_message", window)
        monkeypatch.setattr(app, "_ensure_startup", AsyncMock())
        monkeypatch.setattr(app, "_rate_limiter", MagicMock(is_allowed=MagicMock(return_value=(True, ""))))
        monkeypatch.setattr(app, "_index", MagicMock())
        monkeypatch.setattr(app, "_chunks", [])
        monkeypatch.setattr(app, "search_index_batch", search)
        monkeypatch.setattr(app, "unified_chat_stream", model)
        monkeypatch.setattr(app, "trigger_verification_task", self.verify)

    def message(self, content="", **_):
        msg = MagicMock(content=content, send=AsyncMock())

        async def stream_token(token, is_sequence=False):
            msg.content = token if is_sequence else msg.content + token
            self.screens.append(msg.content)

        async def update():
            self.screens.append(msg.content)

        msg.stream_token, msg.update = stream_token, update
        return msg

    async def ask(self, question, *replies):
        self.replies = list(replies)
        await app.on_message(MagicMock(content=question))
        return self.screens[-1]


@pytest.fixture
def chat(monkeypatch):
    return Chat(monkeypatch)


@pytest.mark.asyncio
async def test_not_found_is_replaced_by_an_answer_from_the_whole_agreement(chat):
    screen = await chat.ask("Can I be relocated?", NOT_FOUND, FOUND)
    first, second = chat.systems
    assert CLAUSE_12_1 not in first and "the text of those not chosen is not shown" in first
    assert llm_service._with_memorandum_citation(AGREEMENT.read_text(encoding="utf-8")).strip() in second
    assert "The context holds complete documents" in second and "not chosen is not shown" not in second
    assert second.count("statute excerpt") == 1

    # The member sees the first answer, then the notice alone, then the second answer alone.
    notice = chat.screens.index(llm_service.FULL_CHECK_MESSAGE)
    assert "do not show a relocation limit" in chat.screens[notice - 1]
    assert chat.screens[notice + 1] == FOUND[:7]
    assert screen.startswith("Yes, see [BCGEU 20th Main Agreement, 12.1(e)].")
    assert "do not show" not in screen and "[[scope" not in "".join(chat.screens)

    # Everything after the answer uses the second one and what it was read from.
    assert chat.scopes == ["answered"]
    answer, context = chat.verify.await_args.args[:2]
    assert answer.startswith("Yes, see") and CLAUSE_12_1 in context
    stored = chat.store["history"][-1]["content"]
    assert llm_service.COMPONENT_NOTE in stored and stored.replace(llm_service.COMPONENT_NOTE, "") == answer


@pytest.mark.asyncio
async def test_still_not_found_after_the_whole_agreement_is_asked_only_twice(chat):
    screen = await chat.ask("Is there a pet allowance?", NOT_FOUND, "The Main Agreement has none.[[scope:not_found]]")
    assert len(chat.systems) == 2
    assert screen.startswith("The Main Agreement has none.")
    assert chat.scopes == ["not_found"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["out", "answered", "partial", "refer"])
async def test_off_topic_and_answered_questions_are_asked_once(chat, scope):
    await chat.ask("Who won the Stanley Cup?", f"A reply.\n[[scope:{scope}]]")
    assert len(chat.systems) == 1
    assert llm_service.FULL_CHECK_MESSAGE not in chat.screens
    assert chat.scopes == [scope]


@pytest.mark.asyncio
@pytest.mark.parametrize("full", [True, False])
async def test_no_second_read_unless_articles_were_selected(chat, monkeypatch, full):
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", False)
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", full)
    await chat.ask("Can I be relocated?", NOT_FOUND)
    assert len(chat.systems) == 1


@pytest.mark.asyncio
async def test_a_failed_second_read_puts_the_first_answer_back_and_says_so(chat):
    async def fail():
        raise RuntimeError("provider down")

    screen = await chat.ask("Can I be relocated?", NOT_FOUND, fail)
    assert screen.startswith("The sources do not show a relocation limit.")
    assert llm_service.FULL_CHECK_FAILED_NOTE.strip() in screen
    assert llm_service.FULL_CHECK_PROVIDER_DOWN_NOTE not in screen


@pytest.mark.asyncio
async def test_a_second_read_stopped_by_an_outage_says_the_provider_went_down(chat):
    async def fail():
        raise openai.APIConnectionError(request=MagicMock())

    screen = await chat.ask("Can I be relocated?", NOT_FOUND, fail)
    assert screen.startswith("The sources do not show a relocation limit.")
    assert llm_service.FULL_CHECK_FAILED_NOTE.strip() + llm_service.FULL_CHECK_PROVIDER_DOWN_NOTE in screen
    assert chat.scopes == ["not_found"]
    assert CLAUSE_12_1 not in chat.verify.await_args.args[1]


@pytest.mark.asyncio
async def test_an_outage_during_the_first_read_does_not_start_a_second(chat):
    screen = await chat.ask("Can I be relocated?", f"{NOT_FOUND}\n\n{app.PROVIDER_DOWN_MESSAGE}", FOUND)
    assert len(chat.systems) == 1
    assert screen.count("AI provider") == 1


@pytest.mark.asyncio
async def test_an_unreadable_agreement_puts_the_first_answer_back(chat, monkeypatch):
    monkeypatch.setattr(app, "with_whole_agreement", MagicMock(side_effect=RuntimeError("file missing")))
    screen = await chat.ask("Can I be relocated?", NOT_FOUND)
    assert screen.startswith("The sources do not show") and "did not finish" in screen


@pytest.mark.asyncio
async def test_the_stop_button_during_the_second_read_puts_the_first_answer_back(chat):
    waiting = asyncio.Event()

    async def hang():
        waiting.set()
        await asyncio.sleep(30)

    task = asyncio.create_task(chat.ask("Can I be relocated?", NOT_FOUND, hang))
    await asyncio.wait_for(waiting.wait(), 10)
    assert chat.screens[-1] == llm_service.FULL_CHECK_MESSAGE
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert chat.screens[-1].startswith("The sources do not show") and "did not finish" in chat.screens[-1]
    # Follow-up questions and downloads read the turn from the session.
    assert [turn["role"] for turn in chat.store["history"]] == ["user", "assistant"]
    assert chat.store["history"][-1]["content"] == chat.screens[-1] == chat.store["last_assistant_message"].content


@pytest.mark.asyncio
async def test_a_list_question_reads_the_whole_agreement_from_the_start(chat):
    await chat.ask("List every deadline in the agreement", NOT_FOUND)
    assert len(chat.systems) == 1  # nothing more to read, even when it is not found
    assert CLAUSE_12_1 in chat.systems[0]
    assert "The context holds complete documents" in chat.systems[0]


@pytest.mark.parametrize("question", [
    "List every deadline in the agreement",
    "Can you give me all the time limits for grievances?",
    "What are all of the leaves I can take?",
    "I need a complete list of allowances",
    "Tell me about every premium",
    "Does overtime come up in all the articles in the collective agreement?",
    "Show me everything the agreement says about vacation",
    "Give me a list of all leaves",
    "What leaves are available? List them all.",
    "Can you list me all the leave types?",
    "Can I get a list of every allowance?",
    "List the deadlines in the agreement",
    "Could you please show me every premium?",
])
def test_recognizes_list_questions(question):
    assert llm_service.asks_for_everything(question, [])


@pytest.mark.parametrize("question", [
    "What are my dental benefits?",
    "Does overtime apply to all employees?",
    "Is my boss allowed to call me every day?",
    "Do I get a list of shifts each week?",
    "What notice must the employer give before a layoff?",
    "How is seniority listed for part-time staff?",
    "My manager won't give me all my vacation",
    "Does my employer have to give every employee a lunch break?",
    "I need all the details about my layoff",
    "We need all our vacation paid out",
    "The supervisor did not provide every employee with notice",
])
def test_ordinary_questions_are_not_list_questions(question):
    assert not llm_service.asks_for_everything(question, [])


def test_a_follow_up_is_a_list_question_once_condensed():
    assert llm_service.asks_for_everything("And for vacation?", ["List every deadline for vacation"])


def test_a_list_question_that_is_not_recognized_still_gets_a_warning():
    context = llm_service.build_answer_context([STATUTE])
    system, _ = llm_service._build_rag_prompt_and_messages(
        "Deadlines?", [], context=context, queries=[]
    )
    assert "say that not every article was checked" in system


def test_the_whole_agreement_splits_from_the_excerpts_for_the_fact_check():
    context = llm_service.with_whole_agreement(llm_service.build_answer_context([STATUTE]))
    documents, excerpts = llm_service.split_full_documents(context)
    assert documents.startswith(f"<<< SOURCE: {MAIN} | COMPLETE DOCUMENT")
    assert excerpts == llm_service.format_rag_context([STATUTE])
    assert not llm_service.holds_selected_articles(context)


@pytest.fixture
def classify(monkeypatch):
    model = AsyncMock(return_value="[[scope:not_found]]")
    monkeypatch.setattr(llm_service, "unified_chat_create", model)
    return model


@pytest.mark.asyncio
async def test_not_found_without_its_marker_still_reads_the_whole_agreement(chat, classify):
    """#951: a lost marker must not cost the member the second look."""
    screen = await chat.ask("Can I be relocated?", "The sources do not show a relocation limit.", FOUND)
    assert screen.startswith("Yes, see") and len(chat.systems) == 2
    assert chat.scopes == ["answered"]
    assert classify.await_count == 1
    asked = classify.await_args.kwargs["messages"][0]["content"]
    assert "Can I be relocated?" in asked and "do not show a relocation limit" in asked


@pytest.mark.asyncio
async def test_second_answer_without_its_marker_is_classified(chat, classify):
    classify.return_value = "[[scope:partial]]"
    await chat.ask("Can I be relocated?", NOT_FOUND, "Clause 12.8 covers part of this.")
    assert chat.scopes == ["partial"] and len(chat.systems) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [RuntimeError("down"), "I cannot tell.", TimeoutError()])
async def test_answer_stays_when_the_scope_cannot_be_classified(chat, classify, reply):
    classify.side_effect = [reply]
    screen = await chat.ask("Can I be relocated?", "Clause 12.8 covers this.")
    assert screen.startswith("Clause 12.8 covers this.")
    assert chat.scopes == ["missing"] and len(chat.systems) == 1


@pytest.mark.asyncio
async def test_slow_classification_is_given_up(chat, monkeypatch):
    async def never(**_):
        await asyncio.Event().wait()

    monkeypatch.setattr(llm_service, "unified_chat_create", never)
    monkeypatch.setattr(llm_service, "CLASSIFY_SCOPE_SECONDS", 0.01)
    await chat.ask("Can I be relocated?", "Clause 12.8 covers this.")
    assert chat.scopes == ["missing"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [FOUND, llm_service.HIGH_TRAFFIC_MESSAGE])
async def test_marked_answers_and_errors_are_not_classified(chat, classify, reply):
    await chat.ask("Can I be relocated?", reply)
    classify.assert_not_awaited()


@pytest.mark.asyncio
async def test_classifier_reply_may_lack_a_closing_bracket(chat, classify):
    classify.return_value = "[[scope:partial]"
    await chat.ask("Can I be relocated?", "Clause 12.8 covers part of this.")
    assert chat.scopes == ["partial"]


@pytest.mark.asyncio
@pytest.mark.parametrize("replies", [["Clause 12.8 covers this."], [NOT_FOUND, "Clause 12.8 covers this."]])
async def test_stop_while_classifying_keeps_the_turn(chat, classify, replies):
    classify.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await chat.ask("Can I be relocated?", *replies)
    question, answer = chat.store["history"]
    assert question["content"] == "Can I be relocated?" and answer["content"].strip() == "Clause 12.8 covers this."
    assert "last_assistant_message" in chat.store
