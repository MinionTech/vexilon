"""Questions that are only about benefits get fewer articles and no Standards of Conduct."""

import subprocess
import sys
from unittest.mock import MagicMock

import pytest

import main as app
from services import llm as llm_service
from test_full_agreement import AGREEMENT, CONDUCT, MAIN, PATHS, STANDARDS
from test_whole_agreement_check import Chat

DENTAL = [
    {"text": f"dental excerpt {n}", "source": "BC Bargaining Unit Health and Dental Benefits"} for n in range(10)
]
CLAUSE_8_5 = {"text": "shall reply in writing to an employee's grievance within 30 days", "source": MAIN}
CONDUCT_TEXT = STANDARDS.read_text(encoding="utf-8").strip()


@pytest.fixture(autouse=True)
def benefits_context(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", True)
    monkeypatch.setattr(llm_service, "BENEFITS_CONTEXT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])


async def _ask(monkeypatch, question: str, found: list[dict]):
    monkeypatch.setattr(app, "search_index_batch", lambda index, chunks, queries, top_ks: [found[:k] for k in top_ks])
    _, context, snippets = await llm_service.get_rag_context(question, [])
    return context, [s["source"] for s in snippets]


async def test_a_benefits_question_gets_the_benefits_articles_without_the_conduct_standards(monkeypatch):
    # The article behind a result that is not sent as an excerpt stays out.
    context, sources = await _ask(monkeypatch, "What are my dental benefits?", [*DENTAL, CLAUSE_8_5])
    text = AGREEMENT.read_text(encoding="utf-8")
    for start, end in (("# ARTICLE 25 - ", "# ARTICLE 26 - "), ("# ARTICLE 31 - ", "# ARTICLE 32 - ")):
        assert text[text.index(start) : text.index(end)].strip() in context
    assert '"day of rest"' in context and "dental excerpt 0" in context
    assert "\n# ARTICLE 8 - " not in context and CONDUCT_TEXT not in context
    assert MAIN in sources and CONDUCT not in sources


@pytest.mark.parametrize("question, found, enabled", [
    ("How do I grieve a denied dental claim? I want to file a grievance.", DENTAL, True),
    ("What are my dental benefits?", [*DENTAL[:5], *[CLAUSE_8_5] * 5], True),
    ("Do I still get dental benefits while we are on strike?", DENTAL, True),
    ("Can my employer cut my dental benefits as discipline?", DENTAL, True),
    ("Is my dental coverage affected if I move to a part-time position?", DENTAL, True),
    ("What are my dental benefits?", DENTAL, False),
])
async def test_grievances_mixed_questions_and_the_setting_off_get_the_usual_context(monkeypatch, question, found, enabled):
    monkeypatch.setattr(llm_service, "BENEFITS_CONTEXT_ENABLED", enabled)
    context, sources = await _ask(monkeypatch, question, found)
    assert CONDUCT_TEXT in context and CONDUCT in sources


async def test_the_model_is_not_told_of_a_document_it_does_not_have(monkeypatch):
    for enabled in (True, False):
        monkeypatch.setattr(llm_service, "BENEFITS_CONTEXT_ENABLED", enabled)
        context, _ = await _ask(monkeypatch, "What are my dental benefits?", DENTAL)
        system, _ = llm_service._build_rag_prompt_and_messages(
            "Dental?", [], persona_mode="Lookup", context=context, queries=[]
        )
        assert ("then one complete document" in system) is not enabled
        assert "each complete, then search excerpts." in system or not enabled


async def test_not_found_still_reads_the_whole_agreement(monkeypatch):
    chat = Chat(monkeypatch)
    monkeypatch.setattr(app, "search_index_batch", lambda index, chunks, queries, top_ks: [DENTAL[:k] for k in top_ks])
    await chat.ask("Is acupuncture covered?", "Not shown.\n[[scope:not_found]]", "Yes.\n[[scope:answered]]")
    first, second = chat.systems
    assert CONDUCT_TEXT not in first and "\n# ARTICLE 8 - " not in first
    assert CONDUCT_TEXT in second and "# ARTICLE 8 - " in second


def test_refuses_to_start_without_the_setting_it_narrows():
    env = {"AGNAV_BENEFITS_CONTEXT": "true", "AGNAV_SELECTED_ARTICLES": "false"}
    code = f"import os; os.environ.update({env!r}); import services.llm"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=AGREEMENT.parents[2])
    assert run.returncode != 0
    assert "AGNAV_BENEFITS_CONTEXT needs AGNAV_SELECTED_ARTICLES" in run.stderr
