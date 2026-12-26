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


def _pairs(*args, **kwargs):
    """_chunk_ranges without the label."""
    return [(s, e) for s, e, _ in indexing._chunk_ranges(*args, **kwargs)]


def _tokens(headers):
    """One token per entry, with the given breadcrumb header, at fake offsets."""
    return [(i * 2, i * 2 + 1, 1, h) for i, h in enumerate(headers)]


def test_chunks_start_at_headings_and_pack_whole_sections(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 5)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1.1"] * 2 + ["A > 1.2"] * 2 + ["A > 1.3"] * 3
    assert _pairs(_tokens(headers)) == [(0, 4), (4, 7)]


def test_a_new_top_level_heading_starts_a_chunk(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 10)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["ARTICLE 2 > 2.11"] * 2 + ["ARTICLE 3"] * 2 + ["ARTICLE 3 > 3.1"] * 2
    assert _pairs(_tokens(headers)) == [(0, 2), (2, 6)]


def test_a_long_section_is_split_with_overlap(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1.1"] * 2 + ["A > 1.2"] * 9 + ["A > 1.3"] * 2
    assert _pairs(_tokens(headers)) == [(0, 2), (2, 6), (5, 9), (8, 11), (11, 13)]


def test_a_bare_heading_opens_the_next_long_section(monkeypatch):
    # "# ARTICLE 12" then a 12.1 longer than CHUNK_SIZE: no chunk holds only the heading.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["ARTICLE 12"] + ["ARTICLE 12 > 12.1"] * 6

    def parents(n):  # the first n tokens are heading lines; 12.1 is text
        return lambda s, e: e <= n

    always = parents(1)
    assert _pairs(_tokens(headers), heading_only=always) == [(0, 4), (3, 7)]
    # The first window is labelled with 12.1's breadcrumb, which names Article 12 too, so
    # "Clause 12.1" boosts the chunk holding 12.1's heading line.
    assert [lab for _, _, lab in indexing._chunk_ranges(_tokens(headers), heading_only=always)] == [1, 1]
    # A parent heading longer than CHUNK_OVERLAP still opens 12.1, while it leaves room.
    headers = ["ARTICLE 12"] * 3 + ["ARTICLE 12 > 12.1"] * 6
    assert _pairs(_tokens(headers), heading_only=parents(3)) == [(0, 4), (3, 7), (6, 9)]
    # One that fills a whole window has no room for text, so it stands alone.
    headers = ["ARTICLE 12"] * 4 + ["ARTICLE 12 > 12.1"] * 6
    assert _pairs(_tokens(headers), heading_only=parents(4)) == [(0, 4), (4, 8), (7, 10)]
    # Under another top-level heading it still starts its own chunk.
    headers = ["ARTICLE 11"] + ["ARTICLE 12 > 12.1"] * 6
    assert _pairs(_tokens(headers), heading_only=always) == [(0, 1), (1, 5), (4, 7)]


def test_a_short_provision_with_text_keeps_its_own_chunk(monkeypatch):
    # A 12.7 with body text before a long 12.8: 12.8's heading line must open its own
    # chunk, not sit inside one headed 12.7 (#1012 review).
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["ARTICLE 12 > 12.7"] + ["ARTICLE 12 > 12.8"] * 6
    never = lambda _s, _e: False  # noqa: E731
    assert _pairs(_tokens(headers), heading_only=never) == [(0, 1), (1, 5), (4, 7)]
    assert _pairs(_tokens(headers)) == [(0, 1), (1, 5), (4, 7)]
    # A heading-only sibling is not 12.8's parent either.
    always = lambda _s, _e: True  # noqa: E731
    assert _pairs(_tokens(headers), heading_only=always) == [(0, 1), (1, 5), (4, 7)]


def test_a_parent_heading_does_not_trail_a_packed_chunk(monkeypatch):
    # "## 2" (heading only) packs after 1's text, but its child "(a)" does not fit: the
    # heading opens the next chunk with its child instead of trailing 1's chunk.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 5)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1"] * 3 + ["A > 2"] + ["A > 2 > (a)"] * 3
    bare_2 = lambda s, e: (s, e) == (3, 4)  # noqa: E731
    assert indexing._chunk_ranges(_tokens(headers), heading_only=bare_2) == [(0, 3, 0), (3, 7, 3)]
    # If 2 has text of its own it stays where it packed.
    assert indexing._chunk_ranges(_tokens(headers)) == [(0, 4, 0), (4, 7, 4)]


def test_a_section_one_token_over_is_split(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    assert _pairs(_tokens(["A > 1"] * 5)) == [(0, 4), (3, 5)]
    assert _pairs(_tokens(["A > 1"] * 4)) == [(0, 4)]


def test_packing_and_windows_follow_the_budget(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 100)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    three = lambda _i: 3  # noqa: E731
    headers = ["A > 1.1"] * 2 + ["A > 1.2"] * 1 + ["A > 1.3"] * 2
    assert _pairs(_tokens(headers), budget=three) == [(0, 3), (3, 5)]
    headers = ["A > 1.1"] * 7
    assert _pairs(_tokens(headers), budget=three) == [(0, 3), (2, 5), (4, 7)]


def test_sections_pack_up_to_exactly_chunk_size(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 5)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1.1"] * 2 + ["A > 1.2"] * 3 + ["A > 1.3"] * 1
    assert _pairs(_tokens(headers)) == [(0, 5), (5, 6)]


def test_one_header_throughout_keeps_the_sliding_window(monkeypatch):
    # Main's loop also emitted (9, 10), a last window wholly inside (6, 10); it is gone.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    assert _pairs(_tokens([""] * 10)) == [(0, 4), (3, 7), (6, 10)]


def test_chunk_header_is_the_heading_it_starts_at(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 50)
    text = "x " * 6
    token_data = [(i * 2, i * 2 + 1, p, h) for i, (p, h) in enumerate(
        [(1, "ARTICLE 27 > 27.26")] * 2 + [(2, "ARTICLE 27 > 27.27")] * 1 + [(3, "ARTICLE 29 > 29.1")] * 3
    )]
    chunks = indexing.chunk_text(text, token_data, "Doc")
    # 27.26 and 27.27 pack into one chunk, which takes its first section's header and page.
    assert [(c["header"], c["page"]) for c in chunks] == [("ARTICLE 27 > 27.26", 1), ("ARTICLE 29 > 29.1", 3)]


class _WordTokenizer:
    """One token per whitespace-separated word; two special tokens, like BERT's."""

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, **_kwargs):
        return {"input_ids": list(range(len(text.split())))}


def _md_tokens(text):
    """One token per word of a Markdown text, with its heading breadcrumb ("A > B")."""
    import re

    out, stack, header = [], [], ""
    for m in re.finditer(r"[^\n]+", text):
        line = m.group(0)
        h = re.match(r"(#+)\s+(.*)", line)
        if h:
            stack = stack[: len(h.group(1)) - 1] + [h.group(2)]
            header = " > ".join(stack)
        for w in re.finditer(r"\S+", line):
            out.append((m.start() + w.start(), m.start() + w.end(), 1, header))
    return out


def test_chunk_bodies_leave_room_for_prefix_and_special_tokens(monkeypatch):
    # The encoder truncates past its limit, so prefix + body + special tokens must fit.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 50)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 2)
    monkeypatch.setenv("AGNAV_MAX_EMBED_TOKENS", "12")
    tok = _WordTokenizer()
    text = "# H\n" + "w " * 40
    chunks = indexing.chunk_text(text, _md_tokens(text), "Doc", tokenizer=tok)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c["text"].split()) + 2 <= 12, c["text"]
    # Windows still overlap: every body token reaches some chunk.
    assert chunks[-1]["text"].rstrip().endswith("w")


def test_a_prefix_that_leaves_no_room_fails_loudly(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 50)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 5)
    monkeypatch.setenv("AGNAV_MAX_EMBED_TOKENS", "8")
    text = "# A very long heading indeed\nbody text"
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        indexing.chunk_text(text, _md_tokens(text), "Doc", tokenizer=_WordTokenizer())


def test_chunk_text_absorbs_only_a_bare_heading(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 8)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 5)
    bare = "# ARTICLE 12\n## 12.1\n" + "a " * 8
    chunks = indexing.chunk_text(bare, _md_tokens(bare), "Doc")
    assert chunks[0]["text"].split("] ", 1)[1].startswith("# ARTICLE 12\n## 12.1")
    assert chunks[0]["header"] == "ARTICLE 12 > 12.1"
    with_text = "# ARTICLE 12\ntext\n## 12.1\n" + "a " * 8
    chunks = indexing.chunk_text(with_text, _md_tokens(with_text), "Doc")
    assert chunks[0]["header"] == "ARTICLE 12"
    assert chunks[1]["text"].split("] ", 1)[1].startswith("## 12.1")


def test_a_window_starts_at_a_word(monkeypatch):
    # Tokens 0-2 and 3-5 are words of three touching subwords. A window that opened on
    # token 4 ("##cedures") would re-tokenize into more tokens than it was budgeted.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 0)
    spans = [(0, 2), (2, 4), (4, 6), (7, 9), (9, 11), (11, 13), (14, 16)]
    token_data = [(a, b, 1, "A > 1") for a, b in spans]
    assert _pairs(token_data) == [(0, 4), (3, 7)]


def test_a_long_section_packs_whole_paragraphs(monkeypatch):
    # 12.1's (a)-(i) are paragraphs: a long section splits between them, not mid-clause.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1"] * 10
    assert _pairs(_tokens(headers), paragraph_starts={3, 5, 8}) == [(0, 5), (5, 10)]
    # A paragraph over the budget still gets overlapping windows.
    assert _pairs(_tokens(headers), paragraph_starts={2}) == [(0, 2), (2, 8), (7, 10)]
    # A group of at most CHUNK_OVERLAP tokens before it (a heading line) opens its first window.
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 2)
    assert _pairs(_tokens(headers), paragraph_starts={2}) == [(0, 6), (4, 10)]


def test_chunk_text_splits_a_long_section_between_paragraphs(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 8)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 2)
    text = "# A\n\n(a) one two three\n\n(b) four five six\n\n(c) seven eight"
    bodies = [c["text"].split("] ", 1)[1] for c in indexing.chunk_text(text, _md_tokens(text), "Doc")]
    assert bodies == ["# A\n\n(a) one two three", "(b) four five six\n\n(c) seven eight"]


def test_a_long_sections_short_tail_packs_with_the_next_section(monkeypatch):
    # 29.4 ends in a short paragraph: it packs with 29.5 rather than standing alone.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 2)
    headers = ["A > 1"] * 8 + ["A > 2"] * 3
    assert _pairs(_tokens(headers), paragraph_starts={6}) == [(0, 6), (6, 11)]
    # A tail longer than CHUNK_OVERLAP is a chunk of its own.
    assert _pairs(_tokens(headers), paragraph_starts={5}) == [(0, 5), (5, 8), (8, 11)]


def test_a_heading_paragraph_opens_the_next_paragraphs_window(monkeypatch):
    # Inside a long section, "# A" and a paragraph that fits alone but not with it: the
    # heading opens that paragraph's first window instead of becoming a chunk of its own.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 2)
    text = "# A\n\nx1 x2 x3 x4 x5\n\ny1 y2"
    bodies = [c["text"].split("] ", 1)[1] for c in indexing.chunk_text(text, _md_tokens(text), "Doc")]
    assert bodies == ["# A\n\nx1 x2 x3 x4", "x3 x4 x5", "y1 y2"]


def test_a_wrapped_line_does_not_end_a_paragraph(monkeypatch):
    # Only a blank line ends a paragraph: 12.1(a) wraps over several lines.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    text = "x1 x2 x3\n\ny1 y2\ny3 y4 y5"
    bodies = [c["text"].split("] ", 1)[1] for c in indexing.chunk_text(text, _md_tokens(text), "Doc")]
    assert bodies == ["x1 x2 x3", "y1 y2\ny3 y4 y5"]


def test_a_short_text_paragraph_keeps_its_own_chunk(monkeypatch):
    # Only heading lines open the next paragraph's windows; a short text paragraph that
    # cannot pack with the next one is a chunk of its own, as 12.1(d) would be.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 3)
    text = "x1 x2\n\ny1 y2 y3 y4 y5"
    bodies = [c["text"].split("] ", 1)[1] for c in indexing.chunk_text(text, _md_tokens(text), "Doc")]
    assert bodies == ["x1 x2", "y1 y2 y3 y4 y5"]


def test_a_bare_parent_heading_opens_a_child_that_fits_only_alone(monkeypatch):
    # The child fits its budget, but not together with its bare parent heading: the heading
    # opens the child's windows instead of trailing the previous chunk or standing alone.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 5)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1"] * 3 + ["A > 2"] + ["A > 2 > (a)"] * 5
    bare_2 = lambda s, e: (s, e) == (3, 4)  # noqa: E731
    assert indexing._chunk_ranges(_tokens(headers), heading_only=bare_2) == [(0, 3, 0), (3, 8, 4), (7, 9, 4)]
    headers = ["A > 1"] * 5 + ["A > 2"] + ["A > 2 > (a)"] * 5
    bare_2 = lambda s, e: (s, e) == (5, 6)  # noqa: E731
    assert indexing._chunk_ranges(_tokens(headers), heading_only=bare_2) == [(0, 5, 0), (5, 10, 6), (9, 11, 6)]


def _budget_by_header(headers, budgets):
    """budget(i) from token i's breadcrumb, as a longer prefix shrinks it in production."""
    return lambda i: budgets[headers[i]]


def test_a_bare_parent_packs_by_its_own_budget_not_its_childs(monkeypatch):
    # The deeper child has the smaller budget. Parent plus child fit the parent's budget,
    # so they pack under the parent's breadcrumb, even though they exceed the child's.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 50)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1"] * 3 + ["A > 2"] + ["A > 2 > (a)"] * 4
    budget = _budget_by_header(headers, {"A > 1": 6, "A > 2": 6, "A > 2 > (a)": 4})
    bare_2 = lambda s, e: (s, e) == (3, 4)  # noqa: E731
    assert indexing._chunk_ranges(_tokens(headers), budget=budget, heading_only=bare_2) == [(0, 3, 0), (3, 8, 3)]


def test_a_section_that_fits_the_chunk_so_far_is_packed_not_windowed(monkeypatch):
    # The chunk so far opens under a heading with a larger budget than the bare parent's.
    # The child fits there, so it packs, even though parent plus child exceed the parent's
    # own budget.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 50)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1"] * 2 + ["A > 2"] + ["A > 2 > (a)"] * 4
    budget = _budget_by_header(headers, {"A > 1": 8, "A > 2": 4, "A > 2 > (a)": 4})
    bare_2 = lambda s, e: (s, e) == (2, 3)  # noqa: E731
    assert indexing._chunk_ranges(_tokens(headers), budget=budget, heading_only=bare_2) == [(0, 7, 0)]


def test_a_heading_run_over_the_overlap_still_opens_the_text_after_it(monkeypatch):
    # #1012 review: "# A" (2 tokens) fits the overlap, but with "## 1" it does not; the run
    # of both must still open 1's text rather than stand alone as a chunk of headings.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 3)
    headers = ["A"] * 2 + ["A > 1"] * 12
    headings = lambda s, e: e <= 4  # noqa: E731
    ranges = indexing._chunk_ranges(_tokens(headers), heading_only=headings, paragraph_starts={2, 4})
    assert ranges[0][:2] == (0, 6), ranges
    assert all(not headings(s, e) for s, e, _ in ranges), ranges
    assert ranges[-1][1] == len(headers)


def test_a_heading_run_with_no_room_for_text_stands_alone(monkeypatch):
    # A run of heading lines that fills a whole window cannot carry any text with it.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1"] * 10
    headings = lambda s, e: e <= 4  # noqa: E731
    assert _pairs(_tokens(headers), heading_only=headings, paragraph_starts={4}) == [(0, 4), (4, 8), (7, 10)]


def test_only_parents_directly_before_a_section_are_carried(monkeypatch):
    # "# A" (bare), then 0's text, then a long 1: 0 is not 1's parent, so nothing is carried
    # into 1's window, not even A past it.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 2)
    headers = ["A"] + ["A > 0"] + ["A > 1"] * 6
    bare_a = lambda s, e: (s, e) == (0, 1)  # noqa: E731
    assert indexing._chunk_ranges(_tokens(headers), heading_only=bare_a) == [(0, 2, 0), (2, 6, 2), (4, 8, 2)]


def test_a_prefix_leaving_exactly_the_overlap_fails_loudly(monkeypatch):
    # "[Doc - A] " is 3 words; 2 special tokens + 3 + CHUNK_OVERLAP (5) = 10 leaves a window
    # step of zero, so it must raise. One more token of room is enough.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 50)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 5)
    text = "# A\nbody text"
    monkeypatch.setenv("AGNAV_MAX_EMBED_TOKENS", "10")
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        indexing.chunk_text(text, _md_tokens(text), "Doc", tokenizer=_WordTokenizer())
    monkeypatch.setenv("AGNAV_MAX_EMBED_TOKENS", "11")
    assert indexing.chunk_text(text, _md_tokens(text), "Doc", tokenizer=_WordTokenizer())


def test_paragraphs_pack_up_to_exactly_the_budget(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    assert _pairs(_tokens(["A > 1"] * 10), paragraph_starts={3, 6}) == [(0, 6), (6, 10)]


def test_a_chunk_takes_the_page_of_its_first_token(monkeypatch):
    # A later window starts on page 2 while its label (the section start) is on page 1.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    token_data = [(i * 2, i * 2 + 1, 1 if i < 3 else 2, "A > 1") for i in range(7)]
    chunks = indexing.chunk_text("x " * 7, token_data, "Doc")
    assert [c["page"] for c in chunks] == [1, 2]


def test_a_top_level_heading_containing_a_greater_than_sign(monkeypatch):
    # Breadcrumbs join with " > ", so "X>1" and "X>2" are different top-level headings.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 10)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["X>1 > a"] * 2 + ["X>2 > a"] * 2
    assert _pairs(_tokens(headers)) == [(0, 2), (2, 4)]


def test_bare_parents_over_the_overlap_open_a_long_child(monkeypatch):
    # #1012 review: "# A", "## B" (bare, together over the overlap), then a long "### C".
    # The three heading lines are 6 words, so an 8-word window has room for text.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 8)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 3)
    text = "# A\n\n## B\n\n### C\n\n" + " ".join(f"w{i}" for i in range(10))
    chunks = indexing.chunk_text(text, _md_tokens(text), "Doc")
    first = chunks[0]["text"]
    assert "# A" in first and "## B" in first and "### C" in first and "w0" in first, first
    for overlap in (0, 1):
        monkeypatch.setattr(indexing, "CHUNK_OVERLAP", overlap)
        chunks = indexing.chunk_text(text, _md_tokens(text), "Doc")
        assert "w0" in chunks[0]["text"], (overlap, chunks[0]["text"])


def test_a_short_text_group_before_a_paragraph_of_exactly_the_budget_stands_alone(monkeypatch):
    # The paragraph fits one window, so the short text before it is not carried into windows.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 2)
    assert _pairs(_tokens(["A > 1"] * 6), paragraph_starts={2}) == [(0, 2), (2, 6)]


def test_bare_parents_that_fill_the_childs_budget_keep_their_own_label(monkeypatch):
    # #1012 review: the deeper T4 has a longer citation prefix, so a smaller budget (4) than
    # its parents'. "# T2 ## T3" (4 words) fills T4's budget, leaving no room for its text:
    # it stands alone under its own breadcrumb, not T4's, which it does not contain.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 3)
    text = "# T2\n\n## T3\n\n### T4\n\n" + " ".join(f"w{i}" for i in range(8))
    # Budget 4 (room 13) or 5 (room 14): the parents plus "### T4" leave no room for text,
    # so the window would name T4 without holding its title (#1012 review).
    for room in ("13", "14"):
        monkeypatch.setenv("AGNAV_MAX_EMBED_TOKENS", room)
        chunks = indexing.chunk_text(text, _md_tokens(text), "Doc", tokenizer=_WordTokenizer())
        assert chunks[0]["header"] == "T2", (room, [(c["header"], c["text"]) for c in chunks])
        assert chunks[0]["text"].endswith("# T2\n\n## T3"), (room, chunks[0]["text"])
    # With room for the child's heading and a word of its text (budget 7: room 16, and a
    # CHUNK_SIZE that no longer caps it), the parents open it.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 8)
    monkeypatch.setenv("AGNAV_MAX_EMBED_TOKENS", "16")
    chunks = indexing.chunk_text(text, _md_tokens(text), "Doc", tokenizer=_WordTokenizer())
    assert chunks[0]["header"] == "T2 > T3 > T4" and "### T4" in chunks[0]["text"] and "w0" in chunks[0]["text"]


def test_carried_parents_stay_packed_for_the_next_child(monkeypatch):
    # "## 2" and "### (a)" are bare, then a long "(a) > i": both parents open i's windows.
    # Forgetting the carried parents would leave "## 2" alone as a chunk of its own.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 5)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1"] * 4 + ["A > 2"] + ["A > 2 > (a)"] + ["A > 2 > (a) > i"] * 6
    bare = lambda s, e: (s, e) in ((4, 5), (5, 6))  # noqa: E731
    assert indexing._chunk_ranges(_tokens(headers), heading_only=bare) == [(0, 4, 0), (4, 9, 6), (8, 12, 6)]


def test_a_bare_parent_and_child_of_exactly_the_budget_pack_under_the_parent(monkeypatch):
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 5)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    headers = ["A > 1"] * 3 + ["A > 2"] + ["A > 2 > (a)"] * 4
    bare_2 = lambda s, e: (s, e) == (3, 4)  # noqa: E731
    assert indexing._chunk_ranges(_tokens(headers), heading_only=bare_2) == [(0, 3, 0), (3, 8, 3)]


def test_chunk_size_caps_the_budget_below_the_encoder_room(monkeypatch):
    # The encoder has room for far more, but CHUNK_SIZE (an env setting) still bounds each body.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    monkeypatch.setenv("AGNAV_MAX_EMBED_TOKENS", "60")
    text = "# A\n" + " ".join(f"w{i}" for i in range(13))
    chunks = indexing.chunk_text(text, _md_tokens(text), "Doc", tokenizer=_WordTokenizer())
    bodies = [c["text"].split("] ", 1)[1].split() for c in chunks]
    assert len(chunks) > 1 and all(len(b) <= 4 for b in bodies), bodies


def test_a_run_with_no_word_start_keeps_the_normal_step(monkeypatch):
    # A run of touching tokens with no word start in reach (a rule of hyphens) keeps the
    # normal step instead of advancing one token per window.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    subwords = [(i, i + 1, 1, "A > 1") for i in range(6)]  # each touches the previous
    assert _pairs(subwords) == [(0, 4), (3, 6)]


def test_a_long_punctuation_run_does_not_multiply_windows(monkeypatch):
    # #1012 review: 2,000 touching tokens made ~1,500 windows when each start snapped back
    # to the window before; with the bounded look-back it is the normal count.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 512)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 100)
    run = [(i, i + 1, 1, "A > 1") for i in range(2000)]
    assert len(indexing._chunk_ranges(run)) == 5


def test_the_word_start_look_back_is_bounded(monkeypatch):
    # A word start just within the look-back is used; one just beyond it is not.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 100)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    span = indexing._MAX_WORD_SUBWORDS
    step = 99

    def run_with_gap_at(g):  # tokens touch except a word start at token g
        return [(i + (1 if i >= g else 0), i + 1 + (1 if i >= g else 0), 1, "A > 1") for i in range(150)]

    assert _pairs(run_with_gap_at(step - span))[1][0] == step - span
    assert _pairs(run_with_gap_at(step - span - 1))[1][0] == step


def test_a_window_may_start_one_token_after_the_last(monkeypatch):
    # The nearest word start is the token right after the previous window's start: the
    # window starts there rather than mid-word.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 4)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    # token 0 is a word; token 1 starts a word whose subwords run to token 5
    tokens = [(0, 1, 1, "A > 1")] + [(i + 1, i + 2, 1, "A > 1") for i in range(1, 6)]
    assert _pairs(tokens)[1][0] == 1


def test_a_child_heading_with_text_directly_under_it_counts_in_the_carry(monkeypatch):
    # #1012 review: "### T4" with its text on the next line (no blank line) is still T4's
    # heading line; parents that leave no room for it stand alone under their own name.
    monkeypatch.setattr(indexing, "CHUNK_SIZE", 6)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 3)
    monkeypatch.setenv("AGNAV_MAX_EMBED_TOKENS", "14")
    text = "# T2\n\n## T3\n\n### T4\n" + " ".join(f"w{i}" for i in range(8))
    chunks = indexing.chunk_text(text, _md_tokens(text), "Doc", tokenizer=_WordTokenizer())
    assert chunks[0]["header"] == "T2", [(c["header"], c["text"]) for c in chunks]
    assert all("### T4" in c["text"] for c in chunks if c["header"] == "T2 > T3 > T4" and "###" in c["text"])


def test_window_starts_fall_on_the_tokenizers_word_starts(monkeypatch):
    # Inside a URL every offset touches, so only the tokenizer knows its words: with no
    # whitespace in reach, a window starts on a word the tokenizer starts ("/" or the ID
    # after it), never on a later subword of an ID.
    import re

    monkeypatch.setattr(indexing, "CHUNK_SIZE", 8)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)
    monkeypatch.setattr(indexing, "_MAX_WORD_SUBWORDS", 4)
    text = "# A\na/bc/de/fghij/klmno/pq"  # every letter is unique, so bodies locate exactly
    toks = [(m.start(), m.end(), 1, "A") for m in re.finditer(r"#|A|[a-z]|/", text)]
    # The tokenizer's words: "#", "A", each "/", and each run of letters.
    starts = {i for i in range(len(toks)) if i == 0 or text[toks[i][0]] in "#A/" or text[toks[i][0] - 1] in "/\n"}
    bodies = [c["text"].split("] ", 1)[1] for c in indexing.chunk_text(text, toks, "Doc", word_starts=starts)]
    assert bodies == ["# A\na/bc/d", "de/fghij", "fghij/kl", "klmno/pq"]
    # On offsets alone no start is in reach, so the third window keeps the normal step.
    bodies = [c["text"].split("] ", 1)[1] for c in indexing.chunk_text(text, toks, "Doc")]
    assert bodies == ["# A\na/bc/d", "de/fghij", "j/klmno/", "/pq"]


def test_a_window_prefers_a_word_after_whitespace(monkeypatch):
    # #1012 review: "6.42" is three tokenizer words, so a window may legally start at
    # ".42"; a word after whitespace in reach wins, so the clause number stays whole.
    import re

    monkeypatch.setattr(indexing, "CHUNK_SIZE", 8)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 1)

    def bodies(text):
        toks = [(m.start(), m.end(), 1, "A") for m in re.finditer(r"\d+|[.#]|[A-Za-z]", text)]
        starts = set(range(len(toks)))  # every token starts a word, as "6", ".", "42" do
        return [c["text"].split("] ", 1)[1] for c in indexing.chunk_text(text, toks, "Doc", word_starts=starts)]

    # Tokens: # A b c d e 6 . 42 ...; the normal step lands on "." (token 7).
    assert bodies("# A\nb c d e 6.42 g h i j k")[1].startswith("6.42")
    # A gap holding only a dropped character (a soft hyphen) is not whitespace.
    assert bodies("# A\nb c d e 6\u00ad.42 g h i j k")[1].startswith("6")


def test_word_starts_come_from_the_tokenizers_word_ids():
    # "reclass\u00adification" is one word to the tokenizer (it drops the soft hyphen), so
    # only its first piece starts a word; a line's first token always does.
    class Encoding:
        def word_ids(self):
            return [0, 0, 1, 2, 2, 2]

    assert indexing._word_starts(Encoding(), 10) == {10, 12, 13}

    class OneWord:
        def word_ids(self):
            return [4, 4]  # a line opening mid-sequence still starts at its first token

    assert indexing._word_starts(OneWord(), 0) == {0}
