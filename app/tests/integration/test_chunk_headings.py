"""Chunks start at headings, so every Main Agreement Article heads a chunk (#1010)."""

import re

import indexing

MAIN = "BCGEU_20th_Main_Agreement.md"


def _main_chunks(chunks):
    return [c for c in chunks if (c.get("path") or "").replace("\\", "/").endswith(MAIN)]


def test_every_main_agreement_article_heads_a_chunk(loaded_corpus):
    _, chunks = loaded_corpus
    text = (indexing.DATA_DIR / "01_primary" / MAIN).read_text(encoding="utf-8")
    articles = sorted({int(n) for n in re.findall(r"^#\s*ARTICLE\s+(\d+)\b", text, re.M)})
    assert len(articles) >= 37
    headers = [c.get("header") or "" for c in _main_chunks(chunks)]
    lost = [a for a in articles if not any(re.match(rf"\s*ARTICLE\s+{a}\b", h.split(">", 1)[0], re.I) for h in headers)]
    assert not lost, f"Articles with no chunk headed by them: {lost}"


def test_article_29_opens_its_own_chunk(loaded_corpus):
    """#986: Article 29's heading line sat at the end of a chunk headed 27.27."""
    _, chunks = loaded_corpus
    matches = [c for c in _main_chunks(chunks) if re.search(r"^#\s*ARTICLE\s+29\b", c["text"].split("] ", 2)[-1], re.M)]
    assert matches, "no chunk holds Article 29's heading line"
    for c in matches:
        body = c["text"].split("] ", 2)[-1]
        assert c["header"].upper().startswith("ARTICLE 29"), c["header"]
        assert body.lstrip().upper().startswith("# ARTICLE 29"), body[:80]


def test_no_heading_is_cut_off_from_its_text(loaded_corpus):
    """#1012 review: a bare "# ARTICLE 12" before a long 12.1 became a heading-only chunk
    that the heading boost ranked first, while 12.1's text went to the next chunk.

    A heading with no text in its source (the component agreement's empty Appendix 8)
    may still stand alone: only a heading-only chunk followed by more of the same
    top-level heading is cut off from its text.
    """
    _, chunks = loaded_corpus

    def top(c):
        return (c.get("header") or "").split(">", 1)[0].strip()

    def heading_only(c):
        body = c["text"].split("] ", 2)[-1].strip()
        return bool(body) and all(re.match(r"#{1,6}\s", ln) for ln in body.splitlines() if ln.strip())

    cut_off = [
        (c.get("source"), c.get("header"))
        for c, nxt in zip(chunks, chunks[1:])
        if c.get("path") == nxt.get("path") and heading_only(c) and top(c) == top(nxt)
    ]
    assert not cut_off, cut_off
