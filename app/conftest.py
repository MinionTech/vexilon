"""
conftest.py — pytest root configuration

Adds the project root to sys.path so `import main` works from tests/
regardless of how pytest is invoked.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pytest
import os
from unittest.mock import MagicMock, AsyncMock
from contextlib import asynccontextmanager

@pytest.fixture(autouse=True)
def mock_embedding_model(request, monkeypatch):
    """
    Mocks the embedding model and tokenizer for unit tests to prevent
    large model downloads. Integration tests are skipped.
    """
    if "integration" in str(request.path):
        return
    import main as app
    import indexing
    # Only mock if we are not explicitly doing an integration test that needs the real model
    # We can check the test name or path, but it's safer to just provide a lightweight mock
    # and let integration tests skip the mock if they want.
    
    mock_model = MagicMock()

    class MockEncoding(dict):
        def __init__(self, input_ids, offset_mapping):
            super().__init__()
            self["input_ids"] = input_ids
            self["offset_mapping"] = offset_mapping
            self.input_ids = input_ids
            self.offset_mapping = offset_mapping

    # Mock tokenizer behavior for chunk_text
    def mock_tokenize(text, **kwargs):
        # Return something that looks like encoding.input_ids and encoding.offset_mapping
        tokens = [1] * (len(text) // 4 + 1) # dummy tokens
        offsets = [(i*4, min((i+1)*4, len(text))) for i in range(len(tokens))]
        return MockEncoding(tokens, offsets)
        
    mock_model.tokenizer = mock_tokenize
    mock_model.encode = MagicMock(return_value=[[0.1]*384])
    
    # We only patch if the test isn't an integration test that specifically wants the real deal
    # (By default we mock, integration tests can un-mock if needed)
    monkeypatch.setattr(app, "get_embed_model", lambda: mock_model)
    monkeypatch.setattr(indexing, "get_embed_model", lambda: mock_model)
    return mock_model

@pytest.fixture
def mock_llm_client():
    """Provides a mocked LLM client supporting OpenAI-compatible APIs (HF, Ollama)."""
    mock_client = MagicMock()
    
    # ── OpenAI / HF Style ──
    mock_chat = MagicMock()
    
    # Mock completions.create (non-streaming)
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="Mocked response content"))]
    
    # Mock completions.create (streaming vs non-streaming)
    async def _mock_openai_create(*args, **kwargs):
        if kwargs.get("stream"):
            async def _gen():
                chunk = MagicMock()
                chunk.choices = [MagicMock(delta=MagicMock(content="Mocked response content."))]
                yield chunk
            return _gen()
        return mock_completion
    
    mock_chat.completions.create = AsyncMock(side_effect=_mock_openai_create)
    mock_client.chat = mock_chat
    
    return mock_client


def _uses_live_model_call(request, marker: str) -> bool:
    """True for integration tests and tests opting in with ``marker``; those skip the autouse stubs."""
    try:
        rel_parts = Path(request.path).resolve().relative_to(Path(__file__).resolve().parent).parts
    except ValueError:
        rel_parts = ()
    # Match a path segment under app/, not any "integration" in the absolute checkout path.
    return "integration" in rel_parts or request.node.get_closest_marker(marker) is not None


@pytest.fixture(autouse=True)
def no_query_restatement(request, monkeypatch):
    """Unit tests retrieve with the member's wording only unless they opt in (#972).

    Query restatement is a live model call. Without this stub, every test that
    reaches get_rag_context would try a real provider and fall back on failure,
    which is slow and hides what the test exercises. Tests of restatement itself
    use @pytest.mark.real_restatement and mock the model call directly.
    """
    if _uses_live_model_call(request, "real_restatement"):
        return
    from services import llm as llm_service

    monkeypatch.setattr(llm_service, "restate_query", AsyncMock(return_value=[]))


@pytest.fixture(autouse=True)
def no_gap_check(request, monkeypatch):
    """Unit tests skip the live coverage gap check unless marked @pytest.mark.real_gap_check (#972)."""
    if _uses_live_model_call(request, "real_gap_check"):
        return
    from services import llm as llm_service

    monkeypatch.setattr(llm_service, "check_context_gap", AsyncMock(return_value=None))
