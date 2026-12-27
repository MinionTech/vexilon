"""Whole Main Agreement in the context (#994 trial)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import main as app
from services import llm as llm_service

MAIN = llm_service.FULL_AGREEMENT_SOURCE
AGREEMENT = Path(__file__).resolve().parents[1] / "data" / "01_primary" / "BCGEU_20th_Main_Agreement.md"
SNIPPETS = [{"text": "main excerpt", "source": MAIN}, {"text": "statute excerpt", "source": "Employment Standards Act"}]


def test_source_name_is_the_one_the_index_uses():
    import indexing

    assert indexing._get_source_name(AGREEMENT.stem) == MAIN


def test_off_by_default_sends_only_excerpts():
    assert llm_service.FULL_AGREEMENT_ENABLED is False
    assert llm_service.build_answer_context(SNIPPETS) == llm_service.format_rag_context(SNIPPETS)


@pytest.mark.parametrize("snippets, tail", [(SNIPPETS, "statute excerpt"), ([], None)])
def test_sends_the_whole_agreement_first_then_the_excerpts(monkeypatch, snippets, tail):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    context = llm_service.build_answer_context(snippets)
    assert context.startswith(f"<<< SOURCE: {MAIN} | COMPLETE DOCUMENT")
    assert AGREEMENT.read_text(encoding="utf-8").strip() in context
    assert "ineligible for transfer or demotion from one geographic" in context
    assert ("main excerpt" in context) == bool(snippets)
    assert context.rstrip().endswith(tail or AGREEMENT.read_text(encoding="utf-8").strip())


def test_missing_agreement_fails_loudly(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {}, raising=False)
    with pytest.raises(RuntimeError, match="AGNAV_FULL_AGREEMENT is on"):
        llm_service.build_answer_context(SNIPPETS)


@pytest.mark.asyncio
async def test_only_fixed_text_comes_before_the_agreement(monkeypatch):
    """Providers cache by opening text, so the question and the answer must come after the agreement."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    monkeypatch.setattr(app, "VERIFY_ENABLED", True)
    create = AsyncMock(return_value="ALL_CLAIMS_VERIFIED")
    monkeypatch.setattr(llm_service, "unified_chat_create", create)
    block = llm_service._full_agreement_block()
    rule = SimpleNamespace(name="Constructive Dismissal", content="criteria", keywords=set())
    monkeypatch.setattr(
        llm_service, "_find_matched_doctrine_tests", lambda message, queries=None: [rule] if "relocation" in message else []
    )

    openings = set()
    # The last question adds a mandatory rule block to the prompt.
    for question, snippets in (("Dental?", SNIPPETS), ("Bereavement leave?", SNIPPETS[:1]), ("Is this relocation allowed?", SNIPPETS)):
        context = llm_service.build_answer_context(snippets)
        system, _ = llm_service._build_rag_prompt_and_messages(
            question, [], persona_mode="Lookup", context=context, queries=[question]
        )
        assert system.count(block) == 1
        openings.add(system.split(block)[0])
        await llm_service.verify_response(f"Answer to {question}", context)
        check = create.await_args.kwargs
        assert check["system"] == f"{llm_service.VERIFY_SYSTEM_PROMPT}\n\n{block}"
        assert "main excerpt" in check["messages"][0]["content"]
        assert block not in check["messages"][0]["content"]
    assert len(openings) == 1
    assert "MANDATORY LOGIC CHECK" in system.split(block)[1]


def test_split_leaves_ordinary_context_alone(monkeypatch):
    assert llm_service.split_full_agreement("excerpts") == ("", "excerpts")
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    assert llm_service.split_full_agreement("excerpts") == ("", "excerpts")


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
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([]))
    claim = f'The Employer "shall reply in writing to an employee\'s grievance within 30 days" [Article {clause}].'
    assert llm_service._evaluate_claim_grounding(claim, "", excerpts) == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_setting_reaches_the_answer_and_its_sources(monkeypatch, caplog, enabled):
    """Search finds only a statute here; the agreement must still be sent and listed as a source."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", enabled)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    monkeypatch.setattr(app, "search_index_batch", lambda i, c, queries, k: [[dict(SNIPPETS[1])] for _ in queries])
    with caplog.at_level("INFO"):
        _, context, snippets = await llm_service.get_rag_context("Who pays for overtime?", [])
    assert context.startswith(f"<<< SOURCE: {MAIN} | COMPLETE DOCUMENT") == enabled
    assert context.endswith("statute excerpt")
    assert [s["source"] for s in snippets] == ["Employment Standards Act", *([MAIN] if enabled else [])]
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
async def test_agreement_is_listed_once_when_search_finds_it(monkeypatch):
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    monkeypatch.setattr(app, "_index", MagicMock())
    monkeypatch.setattr(app, "_chunks", [])
    found = {"source": MAIN, "text": "agreement excerpt"}
    monkeypatch.setattr(app, "search_index_batch", lambda i, c, queries, k: [[dict(found)] for _ in queries])
    _, _, snippets = await llm_service.get_rag_context("Who pays for overtime?", [])
    assert [s["source"] for s in snippets] == [MAIN]


def test_every_clause_answers_only_to_its_own_number(monkeypatch):
    """8.4 mentions 8.3, so matching on every number in the text let 8.4 be quoted as 8.3."""
    monkeypatch.setattr(llm_service, "FULL_AGREEMENT_ENABLED", True)
    monkeypatch.setattr(app, "_source_path_map", {MAIN: AGREEMENT}, raising=False)
    # A search excerpt spanning both clauses must not bring the loose match back.
    span = {"source": MAIN, "text": "## 8.3 Time Limits\n\n## 8.4 Step 2\n\nSubject to the time limits in Clause 8.3"}
    excerpts = llm_service._parse_context_excerpts(llm_service.build_answer_context([span, SNIPPETS[1]]))
    assert any("statute excerpt" in text for text, _ in excerpts)

    def check(number):
        claim = f'The step is "Subject to the time limits in Clause 8.3" [Article {number}].'
        return llm_service._evaluate_claim_grounding(claim, "", excerpts)

    assert check("8.4") is None
    assert check("8.3") == "quoted text does not match the cited article/section in retrieved context"
