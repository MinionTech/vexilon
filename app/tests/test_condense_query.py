import pytest
from unittest.mock import AsyncMock, patch, MagicMock
import main as app

@pytest.mark.asyncio
async def test_condense_query_with_block_content():
    """
    Verify that condense_query handles list-of-dict message content
    (e.g. multi-part text blocks) without raising a TypeError.
    """
    history = [
        {
            "role": "user",
            "content": [
                {"text": "Hello, ", "type": "text"},
                {"text": "world!", "type": "text"}
            ]
        }
    ]
    message = "How are you?"
    
    mock_client = MagicMock()
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="Rephrased Query"))]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)
    
    with patch("main.get_llm_client", return_value=mock_client):
        # We need to mock get_embed_model because app.py might try to load it
        with patch("main.get_embed_model"):
            condensed = await app.condense_query(message, history)
            
    assert condensed == "Rephrased Query"
    # Verify the mock was called with a string context
    args, kwargs = mock_client.chat.completions.create.call_args
    prompt = kwargs["messages"][0]["content"]
    assert "User: Hello, world!" in prompt

@pytest.mark.asyncio
async def test_condense_query_with_string_content():
    """Standard string content should still work."""
    history = [{"role": "user", "content": "Previous message"}]
    message = "Follow-up"
    
    mock_client = MagicMock()
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="Condensed String"))]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)
    
    with patch("main.get_llm_client", return_value=mock_client):
        with patch("main.get_embed_model"):
            condensed = await app.condense_query(message, history)
            
    assert condensed == "Condensed String"
    args, kwargs = mock_client.chat.completions.create.call_args
    prompt = kwargs["messages"][0]["content"]
    assert "User: Previous message" in prompt

@pytest.mark.asyncio
async def test_condense_query_handles_api_failure_gracefully():
    """If the API fails, it should return the raw message instead of crashing."""
    history = [{"role": "user", "content": "Anything"}]
    message = "The raw question"
    
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=Exception("API Down"))
    
    with patch("main.get_llm_client", return_value=mock_client):
        with patch("main.get_embed_model"):
            condensed = await app.condense_query(message, history)
            
    assert condensed == message


@pytest.mark.asyncio
async def test_condense_query_strips_citations_and_reference_documents():
    """Assistant citations and Reference Documents footers are stripped while substantive context remains."""
    history = [
        {"role": "user", "content": "What are my dental benefits?"},
        {
            "role": "assistant",
            "content": (
                "Basic services are 100% [BC Bargaining Unit Health and Dental Benefits, DENTAL BENEFITS AT A GLANCE]. "
                "The recommended practitioner is [chiropractor]. "
                "See [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md) "
                "or consult a [licensed chiropractor](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md) or "
                "submit via [My Canada Life at Work](https://my.canadalife.com/sign-in). "
                + ("Details about annual claims. " * 60)
                + "FINAL RECOMMENDATION: confirm the $500 chiropractic annual limit."
                + "\n\n### 📄 Reference Documents\n"
                "- [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md)\n"
                "- [BC Bargaining Unit Benefits Overview](/public/docs/BC_Bargaining_Unit_Benefits_Overview.md)\n"
                "- [BC Bargaining Unit Benefits Glossary](/public/docs/BC_Bargaining_Unit_Benefits_Glossary.md)"
            ),
        },
    ]
    message = "What about chiropractic?"

    mock_client = MagicMock()
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="What are my chiropractic benefits?"))]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)

    with patch("main.get_llm_client", return_value=mock_client):
        with patch("main.get_embed_model"):
            condensed = await app.condense_query(message, history)

    assert condensed == "What are my chiropractic benefits?"
    args, kwargs = mock_client.chat.completions.create.call_args
    prompt = kwargs["messages"][0]["content"]
    assert "User: What are my dental benefits?" in prompt
    assert "Reference Documents" not in prompt
    assert "DENTAL BENEFITS AT A GLANCE" not in prompt
    assert "/public/docs/" not in prompt
    assert "BC Bargaining Unit Health and Dental Benefits" not in prompt
    assert "licensed chiropractor" in prompt
    assert "[chiropractor]" in prompt
    assert "https://my.canadalife.com/sign-in" not in prompt
    assert "My Canada Life at Work" in prompt
    assert "FINAL RECOMMENDATION: confirm the $500 chiropractic annual limit." in prompt
    assert "Do not copy document titles" in prompt
    assistant_line = next(line for line in prompt.splitlines() if line.startswith("Assistant: "))
    from services import llm as llm_service
    assert len(assistant_line) <= len("Assistant: ") + llm_service._CONDENSE_ASSISTANT_MAX_CHARS

