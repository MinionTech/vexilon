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
    for c in _main_chunks(chunks):
        body = c["text"].split("] ", 2)[-1]
        if re.search(r"^#\s*ARTICLE\s+29\b", body, re.M):
            assert c["header"].upper().startswith("ARTICLE 29"), c["header"]
            assert body.lstrip().upper().startswith("# ARTICLE 29"), body[:80]
