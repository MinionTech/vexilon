"""Only the Main Agreement articles that search points to, each whole (#1070)."""

import re
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

import indexing
import main as app
from services import llm as llm_service
from test_full_agreement import (
    AGREEMENT, AGREEMENT_QUOTE, COMPONENT, COMPONENT_AGREEMENT, CONDUCT, CONDUCT_QUOTE, MAIN, NO_MATCH, PATHS, STANDARDS,
)

STATUTE = {"text": "statute excerpt", "source": "Employment Standards Act"}
CLAUSE_8_5 = {"text": "shall reply in writing to an employee's grievance within 30 days", "source": MAIN}


@pytest.fixture(autouse=True)
def selected_articles(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)


def test_sends_the_whole_article_and_no_other():
    context = llm_service.build_answer_context([CLAUSE_8_5, STATUTE])
    text = AGREEMENT.read_text(encoding="utf-8")
    article = text[text.index("# ARTICLE 8 - ") : text.index("# ARTICLE 9 - ")].strip()
    assert article in context
    assert "ineligible for transfer or demotion from one geographic" not in context  # 12.1(e)
    assert STANDARDS.read_text(encoding="utf-8").strip() in context
    assert COMPONENT_AGREEMENT.read_text(encoding="utf-8").strip() in context
    assert context.endswith("statute excerpt")


def test_every_title_is_listed_even_when_no_article_is_chosen():
    context = llm_service.build_answer_context([STATUTE])
    agreement = context[context.index(f"<<< SOURCE: {MAIN} | SELECTED ARTICLES") :]
    titles = agreement.split("\n\n")[0]
    for number in range(1, 38):
        assert f"ARTICLE {number} - " in titles
    assert "MEMORANDUM OF UNDERSTANDING 3: Re: Board and Lodging and Relocation Expenses" in titles
    assert "the other articles are not shown" in titles
    assert "\n# ARTICLE" not in agreement
    # Always sent: other articles rely on the definitions without saying so.
    assert '"day of rest"' in context and "DEFINITIONS; ARTICLE 1 - " in titles


@pytest.mark.parametrize("start, end, inside", [
    # Mid-sentence lines formatted as headings must not cut an article short.
    ("# ARTICLE 25 - ", "# ARTICLE 26 - ", "## 25.8 Legislative Changes"),
    ("# ARTICLE 27 - ", "# ARTICLE 28 - ", "## 27.24 Child Care Expenses"),
    # Its two charts are under the same heading, printed twice.
    ("## APPENDIX 3D\n", "## APPENDIX 3E\n", "Chart 2"),
    # A memorandum's own definitions and appendices belong to it.
    ("## MEMORANDUM OF UNDERSTANDING 22\n", "## MEMORANDUM OF UNDERSTANDING 25\n", "## APPENDIX B TO MOU 22"),
    ("## MEMORANDUM OF UNDERSTANDING 35\n", "## MEMORANDUM OF UNDERSTANDING 36\n", "## APPENDIX A - SEASONAL"),
    ("## MEMORANDUM OF UNDERSTANDING 3\n", "## MEMORANDUM OF UNDERSTANDING 4\n", '"stationary employees" are employees'),
])
def test_parts_are_complete(start, end, inside):
    text = AGREEMENT.read_text(encoding="utf-8")
    part = text[text.index(start) : text.index(end)].strip()
    assert inside in part
    assert part in [part_text for part_text, _ in llm_service._agreement_parts(AGREEMENT)]


def test_parts_together_are_the_whole_agreement_after_the_cover_pages():
    joined = " ".join(flat for _, flat in llm_service._agreement_parts(AGREEMENT))
    text = AGREEMENT.read_text(encoding="utf-8")
    assert joined == " ".join(text[text.index("# DEFINITIONS") :].split())


def test_a_memorandum_says_how_to_cite_it():
    text = AGREEMENT.read_text(encoding="utf-8")
    start = text.index("## MEMORANDUM OF UNDERSTANDING 35\n")
    words = text[start : start + 400].split("\n\n", 1)[1]
    context = llm_service.build_answer_context([{"text": words, "source": MAIN}])
    assert (
        "## MEMORANDUM OF UNDERSTANDING 35\n\n(This memorandum is part of the BCGEU 20th Main Agreement. Cite it, and "
        "any appendix in it, as [BCGEU 20th Main Agreement, Memorandum of Understanding 35].)\n\nRe: Seasonal"
    ) in context
    assert context.count("(This memorandum is part of") == 1
    # The note adds no clause number that a quote could pass with.
    excerpts = [ids for body, ids in llm_service._parse_context_excerpts(context) if "this memorandum is part of" in body]
    assert excerpts == [{"mou 35"}]
    # Also when a question needs the whole agreement.
    whole = llm_service.with_whole_agreement(context)
    headings = len(re.findall(r"(?m)^## MEMORANDUM OF UNDERSTANDING \d", text))
    assert whole.count("(This memorandum is part of") == headings > 30


def test_search_can_choose_every_part():
    """Short memorandums share a search excerpt; picking one part per excerpt made seven unreachable."""
    chunks = indexing.load_md_chunks(AGREEMENT)
    chosen = [llm_service._parts_in_excerpt(chunk["text"], AGREEMENT) for chunk in chunks]
    parts = llm_service._agreement_parts(AGREEMENT)
    assert [parts[n][0][:60] for n in range(len(parts)) if not any(n in numbers for numbers in chosen)] == []
    definitions = AGREEMENT.read_text(encoding="utf-8").index("# DEFINITIONS")
    cover = " ".join(AGREEMENT.read_text(encoding="utf-8")[:definitions].split())
    unmatched = [chunk["text"] for chunk, numbers in zip(chunks, chosen) if not numbers]
    assert [text for text in unmatched if " ".join(text.split())[-40:] not in cover] == []


@pytest.mark.asyncio
async def test_more_search_results_choose_articles_than_are_sent_as_excerpts(monkeypatch):
    asked = []

    def search(index, chunks, queries, top_ks):
        asked.append(top_ks[0])
        return [[STATUTE] + ([CLAUSE_8_5] if top_ks[0] == llm_service.SELECTED_ARTICLES_TOP_K else []) for _ in queries]

    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(app, "search_index_batch", search)
    _, context, snippets = await llm_service.get_rag_context("How long to reply to a grievance?", [])
    assert llm_service.SELECTED_ARTICLES_TOP_K in asked
    documents, excerpts = llm_service.split_full_documents(context)
    assert "# ARTICLE 8 - " in documents and documents + excerpts == context
    assert excerpts == llm_service.format_rag_context([STATUTE])
    assert [s["source"] for s in snippets] == ["Employment Standards Act", MAIN, COMPONENT, CONDUCT]


def test_split_leaves_ordinary_context_alone():
    assert llm_service.split_full_documents("excerpts") == ("", "excerpts")


def test_an_excerpt_matching_no_article_is_still_sent_and_logged(caplog):
    context = llm_service.build_answer_context([{"text": "words the agreement does not have", "source": MAIN}])
    assert context.endswith("words the agreement does not have")
    assert "matches no article" in caplog.text and "words the agreement" not in caplog.text


def test_the_model_is_told_that_silence_proves_nothing():
    system, _ = llm_service._build_rag_prompt_and_messages(
        "Overtime?", [], context=llm_service.build_answer_context([STATUTE]), queries=[]
    )
    assert "the text of those not chosen is not shown" in system
    assert "Never conclude that a document has no such rule because the sources are silent" in system
    assert "The context holds complete documents" not in system


@pytest.mark.parametrize("claim, reason", [
    (f"The Employer {AGREEMENT_QUOTE} [Article 8.5].", None),
    (f"The Employer {AGREEMENT_QUOTE} [Article 10.2].", NO_MATCH),
    (f"Conduct {CONDUCT_QUOTE} [Gov BC Standards of Conduct].", None),
    # The definitions and the list of titles must not vouch for an article number.
    ('It "means a day other than a holiday on which an employee is not ordinarily required to perform the duties of '
     'their position" [Article 14.2].', NO_MATCH),
    ('It covers "HOLIDAYS; ARTICLE 18 - ANNUAL VACATIONS" [Article 8.5].', "quoted text not found verbatim in retrieved context"),
])
def test_grievance_draft_quotes_are_checked_against_the_articles_sent(claim, reason):
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([CLAUSE_8_5]))
    assert llm_service._evaluate_claim_grounding(claim, "", excerpts) == reason


def test_refuses_to_start_without_the_setting_it_narrows():
    env = {"AGNAV_SELECTED_ARTICLES": "true", "AGNAV_FULL_AGREEMENT": "false"}
    code = f"import os; os.environ.update({env!r}); import services.llm"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=AGREEMENT.parents[2])
    assert run.returncode != 0
    assert "AGNAV_SELECTED_ARTICLES needs AGNAV_FULL_AGREEMENT" in run.stderr
