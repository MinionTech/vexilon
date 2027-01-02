"""The Social, Information & Health component agreement is sent whole with every question (#955)."""

import re
from pathlib import Path

import pytest

import main as app
from services import llm as llm_service
from test_full_agreement import MAIN, NO_MATCH, PATHS
from test_whole_agreement_check import Chat

CLAUSE_8_5 = {"text": "shall reply in writing to an employee's grievance within 30 days", "source": MAIN}
STATUTE = {"text": "statute excerpt", "source": "Employment Standards Act"}


@pytest.fixture(autouse=True, params=[True, False], ids=["selected", "whole"])
def selected(request, monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", request.param)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    return request.param


def test_what_every_question_shares_comes_first(selected):
    """Providers cache a prompt by its opening text, so the chosen articles must not come before the fixed documents."""
    first, second = (llm_service.build_answer_context([snippet]) for snippet in (CLAUSE_8_5, STATUTE))
    shared = llm_service._full_documents_block(
        llm_service.FULL_DOCUMENT_SOURCES[1:] if selected else llm_service.FULL_DOCUMENT_SOURCES
    )
    assert first.startswith(shared) and second.startswith(shared)


@pytest.mark.parametrize("quote, clause, reason", [
    ("reasonable time for a designated representative of the Union on the agenda", "2.2", None),
    ("reasonable time for a designated representative of the Union on the agenda", "3.1", NO_MATCH),
])
def test_draft_quotes_are_checked_clause_by_clause(quote, clause, reason):
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([STATUTE]))
    claim = f'The agreement says "{quote}" [Clause {clause}].'
    assert llm_service._evaluate_claim_grounding(claim, "", excerpts) == reason


VACATION = "Vacations shall be granted on the basis of service seniority within a"
COMPONENT = "BCGEU 20th Social Information Health Component Agreement"


@pytest.mark.parametrize("claim, reason", [
    (f'"{VACATION}" [{COMPONENT}, Clause 8.5]', None),
    (f'"{VACATION}" [Clause 8.5]', None),
    (f'"{VACATION}" [{MAIN}, Clause 8.5]', NO_MATCH),
    (f'Main Agreement Clause 8.5 says "{VACATION}".', NO_MATCH),
    (f'Unlike the Main Agreement, "{VACATION}" [{COMPONENT}, Clause 8.5]', None),
    (f'"{VACATION}" [Main Public Service Agreement, Clause 8.5]', NO_MATCH),
    (f'Unlike the Main Agreement, "{VACATION}" [Clause 8.5]', None),
    (f'"{VACATION}" [BCGEU 20th Administrative Professionals Component Agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [BCGEU 20th Administrative Professionals Component, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [RS&W Component Agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [SIH Component, Clause 8.5]', None),
    (f'"{VACATION}" [Environmental, Technical and Operational Component Agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Hospital & Allied Services Component Agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [RSW Component, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [the Component Agreement, Clause 8.5]', None),
    (f'"{VACATION}" [BCGEU 20th Administrative Professionals\' Component Agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Environmental, Technical and Operational (ETO) Component Agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Community Social Services Component Agreement, Clause 8.5]', NO_MATCH),
    (f'Clause 8.5 of both component agreements says "{VACATION}".', None),
    (f'Clause 8.5 is a key component of the SIH agreement: "{VACATION}".', None),
    (f'"{VACATION}" [BCGEU 20th Administrative Professionals Component Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [RSW Component s. 8.5]', NO_MATCH),
    (f'"{VACATION}" [SIH Component Clause 8.5]', None),
    (f'The health components of Clause 8.5 say "{VACATION}".', None),
    (f'The technical component of Clause 8.5 is that it "{VACATION}".', None),
    (f'Clause 8.5 of the Administrative Professionals Component says "{VACATION}".', NO_MATCH),
    (f'For technical staff in the component agreement, Clause 8.5 says "{VACATION}".', None),
    (f'"{VACATION}" [20th Social, Information and Health Services Component Agreement, Clause 8.5]', None),
    (f'"{VACATION}" [20th Social, Information & Health Component, Clause 8.5]', None),
    (f'"{CLAUSE_8_5["text"]}" [20th Social, Information & Health Component, Clause 8.5]', NO_MATCH),
    (f'Main Agreement Clause 8.5 says "{VACATION}" (for everyone).', NO_MATCH),
    (f'"{CLAUSE_8_5["text"]}" [{MAIN}, Clause 8.5] but "{VACATION}" [{COMPONENT}, Clause 8.5]', None),
    (f'"{CLAUSE_8_5["text"]}" [{MAIN}, Clause 8.5] and "{VACATION}" [{MAIN}, Clause 8.5]', NO_MATCH),
    (f'"{CLAUSE_8_5["text"]}" [{MAIN}, Clause 8.5]', None),
    (f'"{CLAUSE_8_5["text"]}" [{COMPONENT}, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [the other component agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [another component agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [a different component agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Component 12, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Component 12 agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Component 1 agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Component 6, Clause 8.5]', None),
    (f'"{VACATION}" [Social, Info & Health Component Agreement, Clause 8.5]', None),
    (f'The health component under clause 8.5 says "{VACATION}".', None),
    (f'The technical component is that clause 8.5 says "{VACATION}".', None),
    (f'The health component in clause 8.5 says "{VACATION}".', None),
    (f'The health and safety component says Clause 8.5: "{VACATION}".', None),
    (f'The Administrative Professionals component has a clause 8.5 that says "{VACATION}".', NO_MATCH),
    (f'The Retail Stores and Warehouse component is clear that clause 8.5 says "{VACATION}".', NO_MATCH),
    (f'The Environment, Technical & Operations component under clause 8.5 says "{VACATION}".', NO_MATCH),
    (f'The SIH component has a clause 8.5 that says "{VACATION}".', None),
    (f'*"{VACATION}"* [{MAIN}, Clause 8.5]', NO_MATCH),
    (f'**"{VACATION}"** [{MAIN}, Clause 8.5]', NO_MATCH),
    (f'"{VACATION} " [{MAIN}, Clause 8.5]', NO_MATCH),
    (f'SIH Clause 8.5 says "{VACATION}" (not in the Main Agreement).', None),
    (f'"{VACATION}" (not the Main Agreement) [{COMPONENT}, Clause 8.5]', None),
    (f'"{VACATION}" (not the SIH Component) [{MAIN}, Clause 8.5]', NO_MATCH),
    (f'It says "{VACATION}" [BCGEU 20th Social, Information & Health Component, 8.5].', None),
    (f'It says "{CLAUSE_8_5["text"]}" [BCGEU 20th Social, Information & Health Component, 8.5].', NO_MATCH),
    (f'"{VACATION}" [non-SIH component agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [component agreement 12, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [all component agreements, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Component 06, Clause 8.5]', None),
    (f'"{VACATION}" [the CSS component agreement, Clause 8.5]', NO_MATCH),
    (f'**"{VACATION}".** [{MAIN}, Clause 8.5] and "{CLAUSE_8_5["text"]}" [{COMPONENT}, Clause 8.5]', NO_MATCH),
    (f'Unlike the Main Agreement, **"{CLAUSE_8_5["text"]}".** [{COMPONENT}, Clause 8.5]', NO_MATCH),
    (f'Clause 8.5 of the Main Agreement, not the SIH Component, says "{VACATION}".', NO_MATCH),
    (f'"{VACATION}" [Social/Information/Health Component, Clause 8.5]', None),
    (f'"{VACATION}" [Social-Information-Health Component, Clause 8.5]', None),
    (f'"{VACATION}" (unlike Clause 12.1) [{COMPONENT}, Clause 8.5]', None),
    (f'"{VACATION}" (unlike Clause 12.1) [{MAIN}, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [**Administrative Professionals** Component Agreement, Clause 8.5]', NO_MATCH),
    (f'"{VACATION}" [Social, Information & Health Component Agreement 8.5]', None),
    (f'The Main Agreement Clause 8.5 says "{VACATION}" (a key component of the leave provisions).', NO_MATCH),
    (f'Clause 8.5 says "{VACATION}" (unlike Clause 12.1), and says "{CLAUSE_8_5["text"]}" [Clause 8.5].', None),
])
def test_a_quote_must_be_from_the_agreement_it_is_cited_to(claim, reason):
    """Clause 8.5 is vacation in the component agreement, and the grievance reply time limit in the Main Agreement."""
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([CLAUSE_8_5]))
    assert llm_service._evaluate_claim_grounding(claim, "", excerpts) == reason


def test_every_other_component_in_the_steward_guide_is_recognized():
    guide = (Path(llm_service.__file__).parents[1] / "data/03_resources/BCGEU_Steward_Resources.md").read_text("utf-8")
    names = re.findall(r"(?m)^\*\*\d+ — (.+)\*\*", guide)
    assert len(names) > 5
    for name in names:
        expected = {"ours"} if name.startswith("Social, Information") else {"other"}
        assert llm_service._components_named(f"{name} component agreement".lower()) == expected, name
    assert llm_service._components_named("the sih and rsw component agreements") == {"ours", "other"}
    assert llm_service._components_named("the health and safety component") == set()
    # A handbook excerpt mentioning Article 29 must not vouch for a Main Agreement Article 29 citation.
    ids = llm_service._ExcerptIds({"29"})
    ids.document = "BCGEU Steward Resources"
    steward_excerpts = [("each ministry has an article 29 committee pursuant to the main agreement", ids)]
    assert llm_service._evaluate_claim_grounding(
        '"each ministry has an article 29 committee" [BCGEU 20th Main Agreement, Article 29]', "", steward_excerpts
    ) == NO_MATCH
    # A referenced letter of another component does not hijack a Main Agreement MOU 36 quote.
    mou_ids = llm_service._ExcerptIds({"mou 36"})
    mou_ids.document = MAIN
    mou_excerpts = [("memorandum of understanding 36 replaces letter of understanding 2", mou_ids)]
    assert llm_service._evaluate_claim_grounding(
        'MOU 36 replaces Letter of Understanding 2 of the Administrative Professionals Component and says "replaces letter of understanding 2".',
        "",
        mou_excerpts,
    ) is None
    assert not llm_service._agreement_is_named(
        "sih component agreement", "BCGEU 20th Administrative Professionals Component Agreement"
    )
    assert llm_service._agreement_is_named("sih component agreement", COMPONENT)


@pytest.mark.parametrize("agreement, reason", [(MAIN, NO_MATCH), (COMPONENT, None)])
def test_a_block_quote_is_checked_against_its_own_attribution(agreement, reason):
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([CLAUSE_8_5]))
    support = f'> "{CLAUSE_8_5["text"]}"\n— {MAIN}, Clause 8.5\n\n> "{VACATION}"\n— {agreement}, Clause 8.5'
    assert llm_service._evaluate_claim_grounding("The rules differ.", support, excerpts) == reason


def test_an_attribution_naming_an_agreement_outranks_a_bare_clause_number():
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([CLAUSE_8_5]))
    claim, support = f'It says "{VACATION}" [Clause 8.5].', f'> "{VACATION}"\n— {{}}, Clause 8.5'
    assert llm_service._evaluate_claim_grounding(claim, support.format(MAIN), excerpts) == NO_MATCH
    assert llm_service._evaluate_claim_grounding(claim, support.format(COMPONENT), excerpts) is None
    assert llm_service._evaluate_claim_grounding(
        f'Unlike the Main Agreement, Clause 8.5 says "{VACATION}"', support.format(COMPONENT), excerpts
    ) is None
    assert llm_service._evaluate_claim_grounding(
        f'"{VACATION}" [SIH Component, Clause 8.5]', support.format(COMPONENT), excerpts
    ) is None
    assert llm_service._evaluate_claim_grounding(
        f'"{VACATION}" [SIH Component, Clause 8.5]', f'> "{VACATION}"\n— {MAIN}, Clause 8.5', excerpts
    ) is None
    assert llm_service._evaluate_claim_grounding(
        f'"{CLAUSE_8_5["text"]}" [SIH Component, Clause 8.5]', f'> "{CLAUSE_8_5["text"]}"\n— {MAIN}, Clause 8.5', excerpts
    ) == NO_MATCH


def test_the_same_words_outside_quotation_marks_are_not_the_quote():
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([CLAUSE_8_5]))
    claim = f"Unlike the Component Agreement, the employer {CLAUSE_8_5['text']}."
    support = f'> "{CLAUSE_8_5["text"]}"\n— {MAIN}, Clause 8.5'
    assert llm_service._evaluate_claim_grounding(claim, support, excerpts) is None


def test_the_cited_agreement_need_not_be_among_the_excerpts(monkeypatch):
    monkeypatch.setattr(llm_service, "SELECTED_ARTICLES_ENABLED", False)
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", False)
    context = llm_service.format_rag_context([{"text": f"## 8.5 Preference in Vacation\n\n{VACATION}", "source": COMPONENT}])
    excerpts = llm_service._parse_context_excerpts(context)
    for agreement, reason in ((COMPONENT, None), (MAIN, NO_MATCH)):
        assert llm_service._evaluate_claim_grounding(f'"{VACATION}" [{agreement}, Clause 8.5]', "", excerpts) == reason


def test_opening_pages_belong_to_no_memorandum():
    """Main's last part is a memorandum."""
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([STATUTE]))
    ids = [ids for body, ids in excerpts if body.startswith("# twentieth component agreement")]
    assert len(ids) == 1 and not [i for i in ids[0] if i.startswith(("mou ", "appendix "))]


@pytest.mark.parametrize("letter", [
    "letter of intent 1", "letter of intent 2", "letter of intent 3",
    "letter of understanding 1", "letter of understanding 2", "letter of understanding 3",
])
def test_a_letter_is_cited_by_its_own_name(letter):
    """Letter 2 mentions Article 29, and the letters follow the appendices: neither may vouch for its quotes."""
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([STATUTE]))
    bodies = [body for body, ids in excerpts if ids == {letter}]
    assert len(bodies) == 1 and bodies[0].startswith(f"# {letter}")
    words = bodies[0].replace('"', "").split()
    quotes = (" ".join(words[i : i + 10]) for i in range(8, len(words) - 10))
    quote = next(q for q in quotes if sum(q in body for body, _ in excerpts) == 1)
    other = "Letter of Intent 1" if letter != "letter of intent 1" else "Letter of Understanding 1"
    for citation, reason in ((letter.title(), None), (f"{letter.title()}, section 2", None), (other, NO_MATCH), ("Clause 29.4", NO_MATCH), ("Appendix 3", NO_MATCH)):
        claim = f'The agreement says "{quote}" [BCGEU 20th Social Information Health Component Agreement, {citation}].'
        assert llm_service._evaluate_claim_grounding(claim, "", excerpts) == reason, citation


@pytest.mark.parametrize("text, targets", [
    ("MOU 36 replaces Letter of Understanding 2 of the Administrative Professionals Component", ["mou 36"]),
    ("Letter of Understanding 2 of the Administrative Professionals' Component", []),
    ("Letter of Understanding 2 of the Environmental, Technical and Operational (ETO) Component", []),
    ("Letter of Understanding 2 of Component 12", []),
    ("Letter of Understanding 2 of the SIH Component", ["letter of understanding 2"]),
    ("Letter of Understanding 2 of the BCGEU 20th Social, Information & Health Component", ["letter of understanding 2"]),
    ("Letter of Understanding 2 of the SIH agreement and Letter of Understanding 3 of the AP Component", ["letter of understanding 2"]),
    ("Letter of Understanding 2 (Administrative Professionals Component)", []),
    ("Letter of Understanding 2, Administrative Professionals Component", []),
    ("Letter of Understanding 2, of the Administrative Professionals Component", []),
    ("Letter of Understanding 2, section 3 of the AP Component", []),
    ("Letter of Understanding 2 of the SIH and AP Components", []),
    ("Letter of Understanding 2 of the SIH Component and the AP Component", []),
    ("Letter of Understanding 2 of the AP Component and the SIH Component", []),
    ("Letter of Understanding 2 - Administrative Professionals Component", []),
    ("Letter of Understanding 2 from the AP Component", []),
    ("Letter of Understanding 2 in the AP Component", []),
    ("Letter of Understanding 2 of the Social-Information-Health Component", ["letter of understanding 2"]),
    ("Letter of Understanding 2 of the Social, Information & Health Component", ["letter of understanding 2"]),
    ("Letter of Understanding 2 of the 20th Social, Information & Health Component Agreement", ["letter of understanding 2"]),
    ("Letter of Intent 2 of the Component Agreement", ["letter of intent 2"]),
    ("a letter of intent 2 weeks before, Clause 8.5", ["8.5"]),
])
def test_only_this_components_letters_are_citations(text, targets):
    assert llm_service._extract_citation_targets(text) == targets


def test_the_model_is_told_which_agreement_applies():
    system, _ = llm_service._build_rag_prompt_and_messages(
        "Overtime?", [], context=llm_service.build_answer_context([STATUTE]), queries=[]
    )
    assert "Where the two agreements conflict, the Main Agreement applies" in system
    assert "do not apply it to them; say that their own component agreement is not in the sources" in system


@pytest.mark.parametrize("scope, shown", [
    ("answered", True), ("partial", True), ("not_found", True), (None, True), ("out", False), ("refer", False),
])
def test_answers_say_which_component_they_are_for(monkeypatch, scope, shown):
    assert bool(llm_service.component_note(scope)) == shown
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", False)
    assert llm_service.component_note(scope) == ""


def test_the_standards_of_conduct_still_vouches_for_no_clause():
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([STATUTE]))
    conduct = [ids for _, ids in excerpts if ids == {llm_service._CONDUCT_TARGET}]
    assert len(conduct) == 1


@pytest.mark.asyncio
async def test_the_component_line_is_shown_but_not_fact_checked(monkeypatch):
    chat = Chat(monkeypatch)
    note = llm_service.COMPONENT_NOTE
    answer = "Yes, see [BCGEU 20th Main Agreement, 12.1(e)].\n[[scope:answered]]"
    screen = await chat.ask("Can I be relocated?", answer)
    assert screen.count(note) == 1 and screen.index(note) < screen.index("Reference Documents")
    assert note not in chat.verify.await_args.args[0]


@pytest.mark.asyncio
async def test_an_error_message_has_no_component_line(monkeypatch):
    screen = await Chat(monkeypatch).ask("Can I be relocated?", app.PROVIDER_DOWN_MESSAGE)
    assert app.PROVIDER_DOWN_MESSAGE in screen and llm_service.COMPONENT_NOTE not in screen


def test_the_component_line_reaches_neither_the_next_search_nor_the_next_answer():
    history = [{"role": "user", "content": "Overtime?"}, {"role": "assistant", "content": "Yes." + llm_service.COMPONENT_NOTE}]
    assert llm_service.COMPONENT_NOTE.strip() not in llm_service._format_history_for_condense(history)
    _, messages = llm_service._build_rag_prompt_and_messages("And vacation?", history, context="", queries=[])
    assert [m["content"] for m in messages] == ["Overtime?", "Yes.", "And vacation?"]
