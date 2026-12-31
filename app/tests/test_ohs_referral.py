import pytest
from main import _test_registry, TESTS_DIR, rag_review_stream
from unittest.mock import MagicMock, patch, AsyncMock
from contextlib import asynccontextmanager

def test_ohs_registry_loading():
    """Verify that the OHS referral test is loaded into the registry."""
    _test_registry.load(TESTS_DIR)
    ohs_test = next((t for t in _test_registry.tests if "Ohs" in t.name), None)
    assert ohs_test is not None

@pytest.mark.asyncio
@pytest.mark.parametrize("persona_mode", ["Lookup", "Grieve"])
async def test_rag_review_stream_triggers_ohs_logic(monkeypatch, persona_mode):
    """Verify that OHS keywords in the query trigger the OHS referral in Lookup and Grieve modes."""
    # Ensure registry is loaded
    _test_registry.load(TESTS_DIR)
    
    # Mock dependencies
    fake_index = MagicMock()
    monkeypatch.setattr("main._index", fake_index)
    
    fake_chunks = [{"text": "Agreement text", "page": 1, "source": "Main", "chunk_index": 0}]
    monkeypatch.setattr("main._chunks", fake_chunks)
    
    def mock_search_batch(*a, **kw):
        return [fake_chunks]
    monkeypatch.setattr("main.search_index_batch", mock_search_batch)
    
    all_captured_kwargs = []
    
    async def mock_create(**kwargs):
        all_captured_kwargs.append(kwargs)
        if kwargs.get("stream"):
            async def _gen():
                chunk = MagicMock()
                chunk.choices = [MagicMock(delta=MagicMock(content="Response"))]
                yield chunk
            return _gen()
        return MagicMock(choices=[MagicMock(message=MagicMock(content="unsafe work"))])

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=mock_create)
    monkeypatch.setattr("main.get_llm_client", lambda: mock_client)
    
    # Run rag_review_stream with an OHS keyword
    async for chunk in rag_review_stream("I need to refuse unsafe work", [], persona_mode=persona_mode):
        pass

    # Verify the system prompt in ANY of the calls contains the OHS referral
    found_ohs = False
    for call_kwargs in all_captured_kwargs:
        messages = call_kwargs.get("messages", [])
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        if "--- MANDATORY LOGIC CHECK: OHS SAFETY REFERRAL ---" in system:
            found_ohs = True
            assert "1-888-621-7233" in system
            assert "YOU MUST immediately advise" in system
            break
    
    assert found_ohs, "OHS Safety Referral was not found in any system prompt"


def test_ohs_guidance_states_only_sourced_presence_rights():
    """Issue #1093: the guidance claimed a right to a representative at any safety interview, which no source supports."""
    guidance = " ".join((TESTS_DIR / "ohs_safety_referral.md").read_text(encoding="utf-8").split())
    assert "steward or a JOHS committee representative" not in guidance
    assert "Do not describe a general right to have someone present at safety interviews." in guidance
    assert "If the worker keeps refusing after the employer's first investigation" in guidance
    assert "a worker member of the joint committee" in guidance
    assert "a worker selected by a trade union representing the worker" in guidance
    assert "if there is no joint committee or the worker is not represented by a trade union, any other reasonably available worker selected by the worker" in guidance
    assert "steward present at any discussion with supervisory personnel that they believe might be the basis of disciplinary action" in guidance
    assert "[BC OHS Regulation - Part 03, 3.12(4)]" in guidance
    assert "[BCGEU 20th Main Agreement, Article 10.8(a)]" in guidance

    data = TESTS_DIR.parent
    regulation = (data / "02_statutory" / "BC_OHS_Regulation_-_Part_03.md").read_text(encoding="utf-8")
    refusal = regulation.split("**3.12** (1)", 1)[1].split("**3.12.1**", 1)[0]
    assert "a worker member of the joint committee" in refusal
    assert "a worker who is selected by a trade union representing the worker" in refusal
    assert "if there is no joint committee or the worker is not represented by a trade union, any other reasonably available worker selected by the worker" in refusal

    agreement = " ".join((data / "01_primary" / "BCGEU_20th_Main_Agreement.md").read_text(encoding="utf-8").split())
    clause = agreement.split("## 10.8 Right to Have Steward Present", 1)[1].split("## 10.9", 1)[0]
    assert "steward present at any discussion with supervisory personnel which the employee believes might be the basis of disciplinary action" in clause
