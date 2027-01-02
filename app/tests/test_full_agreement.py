"""Whole Main Agreement, component agreement (#955) and Standards of Conduct in the context (#994)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
from services import llm as llm_service

MAIN, COMPONENT, CONDUCT = llm_service.FULL_DOCUMENT_SOURCES
PRIMARY = Path(__file__).resolve().parents[1] / "data" / "01_primary"
AGREEMENT = PRIMARY / "BCGEU_20th_Main_Agreement.md"
COMPONENT_AGREEMENT = PRIMARY / "BCGEU_20th_Social_Information_Health_Component_Agreement.md"
STANDARDS = PRIMARY / "Gov_BC_Standards_of_Conduct.md"
PATHS = {MAIN: AGREEMENT, COMPONENT: COMPONENT_AGREEMENT, CONDUCT: STANDARDS}
SNIPPETS = [{"text": "main excerpt", "source": MAIN}, {"text": "statute excerpt", "source": "Employment Standards Act"}]


def test_source_name_is_the_one_the_index_uses():
    import indexing

    assert [indexing._get_source_name(path.stem) for path in PATHS.values()] == [MAIN, COMPONENT, CONDUCT]


def test_off_by_default_sends_only_excerpts():
    assert llm_service.FULL_AGREEMENT_ENABLED is False
    assert llm_service.build_answer_context(SNIPPETS) == llm_service.format_rag_context(SNIPPETS)


@pytest.mark.parametrize("snippets, tail", [(SNIPPETS, "statute excerpt"), ([], None)])
def test_sends_the_whole_documents_first_then_the_excerpts(monkeypatch, snippets, tail):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    context = llm_service.build_answer_context(snippets)
    assert context.startswith(f"<<< SOURCE: {MAIN} | COMPLETE DOCUMENT")
    assert llm_service._with_memorandum_citation(AGREEMENT.read_text(encoding="utf-8")).strip() in context
    assert "ineligible for transfer or demotion from one geographic" in context
    assert ("main excerpt" in context) == bool(snippets)
    assert COMPONENT_AGREEMENT.read_text(encoding="utf-8").strip() in context
    places = [context.index(f"<<< SOURCE: {source} | COMPLETE DOCUMENT") for source in PATHS]
    assert places == sorted(places)
    assert context.rstrip().endswith(tail or STANDARDS.read_text(encoding="utf-8").strip())


@pytest.mark.parametrize("missing", [MAIN, COMPONENT, CONDUCT])
def test_a_missing_document_fails_loudly(monkeypatch, missing):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {k: v for k, v in PATHS.items() if k != missing}, raising=False)
    with pytest.raises(RuntimeError, match=f"AGNAV_FULL_AGREEMENT is on but .*{missing}"):
        llm_service.build_answer_context(SNIPPETS)


@pytest.mark.asyncio
async def test_only_fixed_text_comes_before_the_agreement(monkeypatch):
    """Providers cache by opening text, so the question and the answer must come after the agreement."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    create = AsyncMock(return_value="ALL_CLAIMS_VERIFIED")
    monkeypatch.setattr(llm_service, "unified_chat_create", create)
    block = llm_service._full_documents_block()
    rule = SimpleNamespace(name="Constructive Dismissal", content="criteria", keywords=set())
    monkeypatch.setattr(
        llm_service, "_find_matched_doctrine_tests", lambda message, queries=None: [rule] if "relocation" in message else []
    )

    openings = set()
    # The last question adds a mandatory rule block to the prompt.
    for question, snippets in (("Dental?", SNIPPETS), ("Bereavement leave?", SNIPPETS[:1]), ("Is this relocation allowed?", SNIPPETS)):
        context = llm_service.build_answer_context(snippets)
        system, _ = llm_service._build_rag_prompt_and_messages(
            question, [], context=context, queries=[question]
        )
        assert system.count(block) == 1
        openings.add(system.split(block)[0])
        await llm_service.verify_response(f"Answer to {question}", context)
        check = create.await_args.kwargs
        assert check["system"] == (
            f"{llm_service.VERIFY_SYSTEM_PROMPT}\n\n{llm_service.VERIFY_WHOLE_DOCUMENTS_RULE}\n\n{block}"
        )
        assert "main excerpt" in check["messages"][0]["content"]
        assert block not in check["messages"][0]["content"]
        # #1107: stated only ahead of the agreement, the rule was lost and correct refusals were disputed.
        assert check["messages"][0]["content"].endswith(llm_service.VERIFY_WHOLE_DOCUMENTS_REMINDER)
    assert len(openings) == 1
    assert "MANDATORY LOGIC CHECK" in system.split(block)[1]


def test_split_leaves_ordinary_context_alone(monkeypatch):
    assert llm_service.split_full_documents("excerpts") == ("", "excerpts")
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    assert llm_service.split_full_documents("excerpts") == ("", "excerpts")


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_the_check_of_ordinary_context_gets_no_reminder(monkeypatch, enabled):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    create = AsyncMock(return_value="ALL_CLAIMS_VERIFIED")
    monkeypatch.setattr(llm_service, "unified_chat_create", create)
    await llm_service.verify_response("Answer", "excerpts")
    assert create.await_args.kwargs["messages"][0]["content"] == "RESPONSE:\nAnswer\n\nCONTEXT:\nexcerpts"


def test_usage_log_shows_cached_tokens(caplog):
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=5, prompt_tokens_details=SimpleNamespace(cached_tokens=100))
    with caplog.at_level("INFO"):
        llm_service._log_usage("m:p", usage)
        llm_service._log_usage("m:p", None)
    assert caplog.text.count("[llm-usage]") == 1
    assert "model=m:p prompt=120 cached=100 completion=5" in caplog.text


@pytest.mark.parametrize("clause, reason", [
    ("8.5", None),
    ("10.2", "quoted text does not match the cited article/section in retrieved context"),
])
def test_grievance_draft_quotes_must_come_from_the_clause_they_cite(monkeypatch, clause, reason):
    """As one excerpt, the whole agreement would accept any quote with any clause number."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([]))
    claim = f'The Employer "shall reply in writing to an employee\'s grievance within 30 days" [Article {clause}].'
    assert llm_service._evaluate_claim_grounding(claim, "", excerpts) == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_setting_reaches_the_answer_and_its_sources(monkeypatch, caplog, enabled):
    """Search finds only a statute here; the agreement must still be sent and listed as a source."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(app, "search_index_batch", lambda i, c, queries, k: [[dict(SNIPPETS[1])] for _ in queries])
    with caplog.at_level("INFO"):
        _, context, snippets = await llm_service.get_rag_context("Who pays for overtime?", [])
    assert context.startswith(f"<<< SOURCE: {MAIN} | COMPLETE DOCUMENT") == enabled
    assert context.endswith("statute excerpt")
    assert [s["source"] for s in snippets] == ["Employment Standards Act", *(PATHS if enabled else [])]
    # PRIVACY.md section 5, and no 600,000-character log lines.
    assert "statute excerpt" not in caplog.text and "ineligible for transfer" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_usage_is_requested_only_when_on(monkeypatch, enabled):
    async def stream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"))], usage=None)

    create = AsyncMock(return_value=stream())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(llm_service, "_resolve_llm_client", lambda *a: client)
    assert [t async for t in llm_service.unified_chat_stream(model="m", messages=[])] == ["hi"]
    assert create.await_args.kwargs.get("stream_options") == ({"include_usage": True} if enabled else None)


def test_opening_a_chat_fails_when_the_agreement_is_missing(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "load_precomputed_index", lambda: (MagicMock(), []), raising=False)
    monkeypatch.setattr(app, "_fetch_pdf_cache_if_missing", lambda: None, raising=False)
    monkeypatch.setattr(app, "_get_rag_source_files", lambda: [], raising=False)
    for name in ("_index", "_chunks", "_source_path_map", "INTEGRITY_WARNING"):
        monkeypatch.setattr(app, name, None, raising=False)
        monkeypatch.setattr(llm_service, name, getattr(llm_service, name))
    with pytest.raises(RuntimeError, match="AGNAV_FULL_AGREEMENT is on"):
        llm_service.startup()


@pytest.mark.asyncio
async def test_each_document_is_listed_once_when_search_finds_it(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    found = {"source": MAIN, "text": "agreement excerpt"}
    monkeypatch.setattr(app, "search_index_batch", lambda i, c, queries, k: [[dict(found)] for _ in queries])
    _, _, snippets = await llm_service.get_rag_context("Who pays for overtime?", [])
    assert [s["source"] for s in snippets] == [MAIN, COMPONENT, CONDUCT]


def test_every_clause_answers_only_to_its_own_number(monkeypatch):
    """8.4 mentions 8.3, so matching on every number in the text let 8.4 be quoted as 8.3."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    # A search excerpt spanning both clauses must not bring the loose match back.
    span = {"source": MAIN, "text": "## 8.3 Time Limits\n\n## 8.4 Step 2\n\nSubject to the time limits in Clause 8.3"}
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([span, SNIPPETS[1]]))
    assert any("statute excerpt" in text for text, _ in excerpts)

    def check(number):
        claim = f'The step is "Subject to the time limits in Clause 8.3" [Article {number}].'
        return llm_service._evaluate_claim_grounding(claim, "", excerpts)

    assert check("8.4") is None
    assert check("8.3") == "quoted text does not match the cited article/section in retrieved context"


@pytest.mark.parametrize("enabled", [True, False])
def test_prompt_wording_matches_what_is_sent(monkeypatch, enabled):
    """Told that it held only excerpts, the model hedged about a document it had in full."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    system, _ = llm_service._build_rag_prompt_and_messages(
        "Overtime?", [], context=llm_service.build_answer_context(SNIPPETS), queries=[]
    )
    for text in (
        "The context holds complete documents, each marked COMPLETE DOCUMENT",
        "say only that the sources do not show that item, as the question names it, and that it should be confirmed "
        "with a staff representative.",
        "In both cases say that it should be confirmed with a staff representative.",
        "strictly on the provided documents and excerpts",
    ):
        assert (text in system) == enabled
    for text in (
        "The context holds search excerpts, not the complete documents",
        "say only that the excerpts do not show that item",
        "strictly on the provided excerpts",
    ):
        assert (text in system) != enabled


@pytest.mark.parametrize("enabled, marker", [(True, True), (True, False), (False, True)])
def test_citation_and_marker_rules_are_repeated_after_the_documents(monkeypatch, enabled, marker):
    """Sent whole, the Standards of Conduct was cited by its web page title, and short answers lost their marker."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    system, _ = llm_service._build_rag_prompt_and_messages(
        "Overtime?", [], context=llm_service.build_answer_context(SNIPPETS), queries=[],
        include_scope_marker=marker,
    )
    after = system.split("statute excerpt")[1]
    assert (llm_service.WHOLE_DOCUMENTS_REMINDER in after) == enabled
    assert ("also say that it should be confirmed with a staff representative" in after) == enabled
    assert ("If the sources hold a related provision, name it with its citation" in after) == enabled
    # The agreement is long enough for the model to forget this one, and deny a rule it then quotes (#1128).
    assert ("do not open by saying that the sources do not show it" in after) == enabled
    assert (llm_service.SCOPE_MARKER_REMINDER in after) == (enabled and marker)


def test_conduct_quotes_do_not_pass_as_an_agreement_clause(monkeypatch):
    """The documents are joined, so the second must not be read as part of the first one's last section."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    # A search excerpt of it must not bring its clause references back.
    found = {"source": CONDUCT, "text": "must contribute to a positive work environment, see Clause 32.13"}
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([found]))
    quote = llm_service._normalize_for_quote_match("must contribute to a positive work environment")
    holders = [text for text, _ in excerpts if quote in text]
    assert len(holders) == 1
    assert holders[0].startswith("# standards of conduct")
    # The document itself refers to 32.13, 33.2 and 36.12.
    for clause in ("8.5", "32", "32.13", "33.2", "36.12"):
        claim = f'Conduct "must contribute to a positive work environment" [Article {clause}].'
        assert llm_service._evaluate_claim_grounding(claim, "", excerpts) is not None, clause


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_legacy_stream_uses_the_matching_rules(monkeypatch, enabled):
    systems = []

    async def stream(**kwargs):
        systems.append(kwargs["system"])
        yield "hi"

    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "get_rag_context", AsyncMock(return_value=([], "context", [])))
    monkeypatch.setattr(app, "unified_chat_stream", stream)
    assert [chunk async for chunk, _ in llm_service.rag_stream("Overtime?", [])]
    assert ("The context holds complete documents" in systems[0]) == enabled


CONDUCT_QUOTE = '"must contribute to a positive work environment"'
AGREEMENT_QUOTE = '"shall reply in writing to an employee\'s grievance within 30 days"'
NO_MATCH = "quoted text does not match the cited article/section in retrieved context"


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("claim, support, reason", [
    # The document has no clause numbers, so every correct quote from it used to be flagged.
    (f"Conduct {CONDUCT_QUOTE} [Gov BC Standards of Conduct, Workplace behaviour].", "", None),
    (f"The Standards of Conduct say that conduct {CONDUCT_QUOTE}.", "", None),
    ("Conduct must be positive.", f"> {CONDUCT_QUOTE}\n— Gov BC Standards of Conduct, Workplace behaviour", None),
    ("Conduct must be positive.", f"> {CONDUCT_QUOTE.strip(chr(34))} [Gov BC Standards of Conduct]", None),
    ('Staff "must always smile at the supervisor" [Gov BC Standards of Conduct].', "",
     "quoted text not found verbatim in retrieved context"),
    (f"Conduct {CONDUCT_QUOTE}.", "", "missing article/section citation alongside quote"),
    (f"Conduct {CONDUCT_QUOTE} [Article 32.13].", "", NO_MATCH),
    (f"The Employer {AGREEMENT_QUOTE} [Gov BC Standards of Conduct].", "", NO_MATCH),
    # Naming the document in passing must not displace the clause an agreement quote cites.
    (f"Contrary to the Standards of Conduct, the Employer {AGREEMENT_QUOTE} [Article 8.5].", "", None),
    (f"Under Article 8.5 and the Standards of Conduct, the Employer {AGREEMENT_QUOTE}.", "", None),
    # These words are in both documents, but only the clause has the time limit.
    ('Despite the Standards of Conduct, Article 8.5 requires a reply "in writing" within 30 days.', "", None),
    ('Despite the Standards of Conduct, Article 8.5 requires a reply "in writing" within 10 days.', "",
     "quoted text does not support the claim's stated requirement or obligation"),
    (f"Under Article 8.5 the Employer {AGREEMENT_QUOTE} (see also the Standards of Conduct).", "", None),
    (f"The Employer {AGREEMENT_QUOTE} [Article 8.5; Gov BC Standards of Conduct].", "", None),
    ("The reply was late.", f"> {AGREEMENT_QUOTE}\n— Article 8.5, read with the Standards of Conduct", None),
    # Two quotes on one blockquote line, with the clause or the document's name on the line below.
    ("The reply was late.",
     f"> {AGREEMENT_QUOTE} and {AGREEMENT_QUOTE} (see also the Standards of Conduct)\n— Article 8.5", None),
    ("The reply was late.",
     f"> {AGREEMENT_QUOTE} [Article 8.5] and {AGREEMENT_QUOTE} [Article 8.5]\n— Standards of Conduct", None),
    (f"The Employer {AGREEMENT_QUOTE} [Article 10.2; Gov BC Standards of Conduct].", "", NO_MATCH),
    # A grievance usually names the breached clause in the same sentence.
    (f"The Employer breached Article 32.1 because conduct {CONDUCT_QUOTE} [Gov BC Standards of Conduct].", "", None),
    (f"Under Article 8.5, the Standards of Conduct require that conduct {CONDUCT_QUOTE}.", "", None),
    ("This breached Article 32.1.", f"> {CONDUCT_QUOTE}\n— Gov BC Standards of Conduct", None),
    (f"The Workplace behaviour section of the Standards of Conduct states that conduct {CONDUCT_QUOTE}.", "", None),
    (f"Under the Standards of Conduct, conduct {CONDUCT_QUOTE} [Article 32.13].", "", NO_MATCH),
    (f"Conduct {CONDUCT_QUOTE} [Standards of Conduct for Political Staff].", "",
     "missing article/section citation alongside quote"),
])
def test_a_conduct_quote_is_cited_by_the_documents_name(monkeypatch, enabled, claim, support, reason):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    snippets = [
        {"source": CONDUCT, "header": "WORKPLACE BEHAVIOUR", "text": f"Conduct {CONDUCT_QUOTE[1:-1]}. See Clause 32.13. Report in writing."},
        {"source": MAIN, "text": f"## 8.5 Time Limit\n\nThe Employer {AGREEMENT_QUOTE[1:-1]}."},
    ]
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context(snippets))
    assert llm_service._evaluate_claim_grounding(claim, support, excerpts) == reason


STEWARD_QUOTE = '"shall have the right to have their steward present"'


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("claim, support, reason", [
    # The answer prompt asks for "[Document Name, 4.2(a)]", so a quote cited that way used to be flagged (#1086).
    (f"Employees {STEWARD_QUOTE} [{MAIN}, 10.8(a)].", "", None),
    (f"Employees {STEWARD_QUOTE} [{MAIN}, 10.8].", "", None),
    (f"Employees {STEWARD_QUOTE} [{MAIN}, 10.8(a)(1)].", "", None),
    (f"Employees {STEWARD_QUOTE} [{MAIN}, 10.8 Right to Have Steward Present].", "", None),
    (f"Employees {STEWARD_QUOTE} ({MAIN}, 10.8(a)).", "", None),
    (f"As [{MAIN}, 10.8(a)] says, employees {STEWARD_QUOTE}.", "", None),
    ("A steward was refused.", f"> {STEWARD_QUOTE}\n— {MAIN}, 10.8(a), p. 21", None),
    ("A steward was refused.", f"> {STEWARD_QUOTE}\n— [{MAIN}, 10.8(a)]", None),
    ("A steward was refused.", f"> {STEWARD_QUOTE.strip(chr(34))} [{MAIN}, 10.8(a)]", None),
    (f"Employees {STEWARD_QUOTE} [{MAIN} - 10.8 (a)].", "", None),
    (f"Employees {STEWARD_QUOTE} [{MAIN} 10.8(a)].", "", None),
    ("A steward was refused.", f"> {STEWARD_QUOTE}\n— *{MAIN}, 10.8(a)*", None),
    ("A steward was refused.", f"> {STEWARD_QUOTE}\n— {MAIN}, 10.8(a).", None),
    # The wrong clause is still flagged in every place a citation can stand.
    (f"Employees {STEWARD_QUOTE} [{MAIN}, 14.2(a)].", "", NO_MATCH),
    (f"Employees {STEWARD_QUOTE} ({MAIN}, 14.2(a)).", "", NO_MATCH),
    (f"As [{MAIN}, 14.2] says, employees {STEWARD_QUOTE}.", "", NO_MATCH),
    ("A steward was refused.", f"> {STEWARD_QUOTE}\n— {MAIN}, 14.2(a), p. 21", NO_MATCH),
    (f"Employees {STEWARD_QUOTE} [{MAIN}, 10.8(a) and 14.2].", "", "conflicting article/section citations bound to quote"),
    (f"Employees {STEWARD_QUOTE} [{MAIN}, 10.8(a) or 14.2 (b)].", "", "conflicting article/section citations bound to quote"),
    (f"Employees {STEWARD_QUOTE} ({MAIN}, 10.8(a) and 14.2(a)).", "", "conflicting article/section citations bound to quote"),
    ("A steward was refused.", f"> {STEWARD_QUOTE.strip(chr(34))} ({MAIN}, 10.8(a))", None),
    # A number that is not a citation does not become one.
    (f"Under Article 10.8, employees {STEWARD_QUOTE} (0.5 FTE).", "", None),
    (f"Under Article 10.8, employees {STEWARD_QUOTE} [Email, 2026.03.14].", "", None),
    (f"Under Article 10.8, employees {STEWARD_QUOTE} (March 14, 10.30 AM).", "", None),
    (f"Under Article 10.8, employees {STEWARD_QUOTE} (the agreement sets 10.55 hours).", "", None),
    (f"Under Article 10.8, employees {STEWARD_QUOTE} ({MAIN}, 0.5 FTE).", "", None),
    (f"Under Article 10.8, employees {STEWARD_QUOTE} ({MAIN}, March 14, 10.30 AM).", "", None),
    (f"Under Article 10.8, employees {STEWARD_QUOTE} ({MAIN}, raised by 2.5%).", "", None),
    (f"Employees {STEWARD_QUOTE} [{MAIN}].", "", "missing article/section citation alongside quote"),
    (f"After 10.8 hours, employees {STEWARD_QUOTE}.", "", "missing article/section citation alongside quote"),
    (f"Under Article 10.8, employees {STEWARD_QUOTE} (14.2 hours).", "", None),
    (f"Employees {STEWARD_QUOTE} [Article 10.8, 14.2].", "", None),
])
def test_a_quote_can_be_cited_by_clause_number_alone(monkeypatch, enabled, claim, support, reason):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(app, "_source_path_map", PATHS, raising=False)
    snippets = [
        {"source": MAIN, "text": f"## 10.8 Right to Have Steward Present\n\nEmployees {STEWARD_QUOTE[1:-1]}."},
        {"source": MAIN, "text": "## 14.2 Work Schedules\n\nThe annual hours of work are set by this clause."},
    ]
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context(snippets))
    assert llm_service._evaluate_claim_grounding(claim, support, excerpts) == reason


def test_a_bare_statute_section_can_have_three_digits():
    assert llm_service._extract_citation_targets("[BC Employment Standards Act, 101.1]") == ["101.1"]


def test_a_grievance_draft_flags_only_the_wrong_bare_clause_number():
    text = f"## 10.8 Right to Have Steward Present\n\nEmployees {STEWARD_QUOTE[1:-1]}."
    context = llm_service.format_rag_context([{"source": MAIN, "text": text}])
    draft = (
        "### Draft Statement\n"
        f"Employees {STEWARD_QUOTE} [{MAIN}, 10.8(a)].\n"
        f"Staff {STEWARD_QUOTE} [{MAIN}, 14.2(a)].\n"
    )
    audited = llm_service.audit_and_annotate_grieve_draft(draft, context)
    good, bad = [line for line in audited.splitlines() if line.startswith(("Employees", "Staff"))]
    assert llm_service.UNGROUNDED_CLAIM_FLAG not in good
    assert llm_service.UNGROUNDED_CLAIM_FLAG in bad


def test_a_grievance_draft_keeps_a_correct_conduct_quote_unflagged():
    context = llm_service.format_rag_context([{"source": CONDUCT, "text": f"Conduct {CONDUCT_QUOTE[1:-1]}."}])
    draft = (
        "### Draft Statement\n"
        f"Conduct {CONDUCT_QUOTE} [Gov BC Standards of Conduct, Workplace behaviour].\n"
        'Staff "must always smile at the supervisor" [Gov BC Standards of Conduct].\n'
    )
    audited = llm_service.audit_and_annotate_grieve_draft(draft, context)
    good, bad = [line for line in audited.splitlines() if line.startswith(("Conduct", "Staff"))]
    assert llm_service.UNGROUNDED_CLAIM_FLAG not in good
    assert llm_service.UNGROUNDED_CLAIM_FLAG in bad
