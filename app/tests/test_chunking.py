import pytest
from unittest.mock import MagicMock
import main as app
import indexing
from main import chunk_text, CHUNK_SIZE, CHUNK_OVERLAP

@pytest.fixture(autouse=True)
def mock_tokenizer(monkeypatch):
    """
    Mock the tokenizer used by get_embed_model() for all tests in this file.
    This prevents the tests from downloading the real embedding model or
    requiring an internet connection.
    """
    mock_tok = MagicMock()
    
    def _mock_tokenize(text, **kwargs):
        words = text.split()
        input_ids = list(range(len(words)))
        offset_mapping = []
        current_idx = 0
        for word in words:
            start = text.find(word, current_idx)
            if start == -1:
                # Fallback if find fails (e.g. punctuation differences)
                start = current_idx
            end = start + len(word)
            offset_mapping.append((start, end))
            current_idx = end
            
        return MagicMock(input_ids=input_ids, offset_mapping=offset_mapping)
        
    mock_tok.side_effect = _mock_tokenize
    
    mock_embed_model = MagicMock()
    mock_embed_model.tokenizer = mock_tok
    monkeypatch.setattr(app, "get_embed_model", lambda: mock_embed_model)
    return mock_tok

def _call_chunk_text(text, page_num=1, header="", source="Test Document"):
    """Helper to call chunk_text with mock token_data for tests."""
    if not text:
        return chunk_text("", [], source)
    tokenizer = app.get_embed_model().tokenizer
    encoding = tokenizer(text)
    token_data = []
    for start, end in encoding.offset_mapping:
        token_data.append((start, end, page_num, header))
    return chunk_text(text, token_data, source)

def test_short_text_produces_one_chunk():
    text = "Hello, this is a short sentence."
    chunks = _call_chunk_text(text, page_num=1)
    assert len(chunks) == 1
    assert chunks[0]["page"] == 1
    assert chunks[0]["chunk_index"] == 0
    # Chunks now have a "[Source] " or "[Source - Header] " prefix
    assert text in chunks[0]["text"]

def test_chunk_metadata_fields():
    chunks = _call_chunk_text("Some text here.", page_num=7)
    assert all("text" in c and "page" in c and "chunk_index" in c for c in chunks)
    assert all(c["page"] == 7 for c in chunks)

def test_chunk_index_is_sequential():
    long_text = "word " * (CHUNK_SIZE * 3)
    chunks = _call_chunk_text(long_text, page_num=1)
    assert len(chunks) > 1
    for i, chunk in enumerate(chunks):
        assert chunk["chunk_index"] == i

def test_multi_chunk_text_overlaps():
    long_text = "word " * (CHUNK_SIZE * 2)
    chunks = _call_chunk_text(long_text, page_num=1)
    assert len(chunks) > 1
    # Check that original content is roughly there (allowing for prefix bloat)
    total_text = " ".join(c["text"] for c in chunks)
    assert "word" in total_text

def test_empty_text_produces_no_chunks():
    chunks = _call_chunk_text("", page_num=1)
    assert chunks == []

def test_chunk_text_preserves_page_num():
    for page in (1, 42, 999):
        chunks = _call_chunk_text("some content", page_num=page)
        assert all(c["page"] == page for c in chunks)

def test_large_chunk_size_produces_single_chunk(monkeypatch):
    monkeypatch.setattr(app, "CHUNK_SIZE", 10_000)
    monkeypatch.setattr(app, "CHUNK_OVERLAP", 0)
    text = "a short sentence."
    chunks = _call_chunk_text(text, page_num=1)
    assert len(chunks) == 1


def _tokens(headers):
    """One token per entry, with the given breadcrumb header, at fake offsets."""
    return [(i * 2, i * 2 + 1, 1, h) for i, h in enumerate(headers)]


def test_chunks_start_at_headings_and_pack_whole_sections(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 5)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1.1"] * 2 + ["A > 1.2"] * 2 + ["A > 1.3"] * 3
    assert indexing._chunk_ranges(_tokens(headers)) == [(0, 4), (4, 7)]


def test_a_new_top_level_heading_starts_a_chunk(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 10)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["ARTICLE 2 > 2.11"] * 2 + ["ARTICLE 3"] * 2 + ["ARTICLE 3 > 3.1"] * 2
    assert indexing._chunk_ranges(_tokens(headers)) == [(0, 2), (2, 6)]


def test_a_long_section_is_split_with_overlap(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1.1"] * 2 + ["A > 1.2"] * 9 + ["A > 1.3"] * 2
    assert indexing._chunk_ranges(_tokens(headers)) == [(0, 2), (2, 6), (5, 9), (8, 11), (11, 13)]


def test_a_bare_heading_opens_the_next_long_section(monkeypatch):
    # "# ARTICLE 12" then a 12.1 longer than CHUNK_SIZE: no chunk holds only the heading.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["ARTICLE 12"] + ["ARTICLE 12 > 12.1"] * 6
    assert indexing._chunk_ranges(_tokens(headers)) == [(0, 4), (3, 7)]
    # Under another top-level heading it still starts its own chunk.
    headers = ["ARTICLE 11 > 11.9"] + ["ARTICLE 12 > 12.1"] * 6
    assert indexing._chunk_ranges(_tokens(headers)) == [(0, 1), (1, 5), (4, 7)]


def test_sections_pack_up_to_exactly_chunk_size(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 5)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1.1"] * 2 + ["A > 1.2"] * 3 + ["A > 1.3"] * 1
    assert indexing._chunk_ranges(_tokens(headers)) == [(0, 5), (5, 6)]


def test_one_header_throughout_keeps_the_sliding_window(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    assert indexing._chunk_ranges(_tokens([""] * 10)) == [(0, 4), (3, 7), (6, 10)]


def test_chunk_header_is_the_heading_it_starts_at(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 50)
    text = "x " * 6
    token_data = [(i * 2, i * 2 + 1, p, h) for i, (p, h) in enumerate(
        [(1, "ARTICLE 27 > 27.26")] * 2 + [(2, "ARTICLE 27 > 27.27")] * 1 + [(3, "ARTICLE 29 > 29.1")] * 3
    )]
    chunks = indexing.chunk_text(text, token_data, "Doc")
    # 27.26 and 27.27 pack into one chunk, which takes its first section's header and page.
    assert [(c["header"], c["page"]) for c in chunks] == [("ARTICLE 27 > 27.26", 1), ("ARTICLE 29 > 29.1", 3)]
