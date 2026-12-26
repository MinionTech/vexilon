"""Chunks start at headings, so every Main Agreement Article heads a chunk (#1010)."""

import re

import indexing

MAIN = "BCGEU_20th_Main_Agreement.md"


def _body(c):
    """The chunk's text without its citation prefix."""
    prefix = indexing._chunk_text_prefix(c["source"], c.get("header") or "", c.get("path") or "")
    assert c["text"].startswith(prefix), c["text"][:120]
    return c["text"][len(prefix):]


def _main_chunks(chunks):
    return [c for c in chunks if (c.get("path") or "").replace("\\", "/").endswith(MAIN)]


def test_every_main_agreement_article_heads_a_chunk(loaded_corpus):
    _, chunks = loaded_corpus
    text = (indexing.DATA_DIR / "01_primary" / MAIN).read_text(encoding="utf-8")
    articles = sorted({int(n) for n in re.findall(r"^#\s*ARTICLE\s+(\d+)\b", text, re.M)})
    assert len(articles) >= 37
    headers = [c.get("header") or "" for c in _main_chunks(chunks)]
    lost = [a for a in articles if not any(re.match(rf"\s*ARTICLE\s+{a}\b", h.split(" > ", 1)[0], re.I) for h in headers)]
    assert not lost, f"Articles with no chunk headed by them: {lost}"


def test_article_29_opens_its_own_chunk(loaded_corpus):
    """#986: Article 29's heading line sat at the end of a chunk headed 27.27."""
    _, chunks = loaded_corpus
    matches = [c for c in _main_chunks(chunks) if re.search(r"^#\s*ARTICLE\s+29\b", _body(c), re.M)]
    assert matches, "no chunk holds Article 29's heading line"
    for c in matches:
        body = _body(c)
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
        return (c.get("header") or "").split(" > ", 1)[0].strip()

    def heading_only(c):
        body = _body(c).strip()
        return bool(body) and all(indexing._parse_atx_heading(ln.strip()) is not None for ln in body.splitlines() if ln.strip())

    cut_off = [
        (c.get("source"), c.get("header"))
        for c, nxt in zip(chunks, chunks[1:])
        if c.get("path") == nxt.get("path") and heading_only(c) and top(c) == top(nxt)
    ]
    assert not cut_off, cut_off


def test_every_chunk_fits_the_encoder(loaded_corpus):
    """#1012 review: the encoder truncates at its token limit, so a chunk whose prefix,
    body and special tokens run past it loses its tail from the dense vector."""
    _, chunks = loaded_corpus
    tokenizer = indexing.get_embed_model().tokenizer
    limit = indexing._effective_max_embed_tokens()
    over = [
        (c.get("source"), c.get("header"), n)
        for c in chunks
        if (n := len(tokenizer(c["text"], truncation=False)["input_ids"])) > limit
    ]
    assert not over, over[:10]


def test_chunks_carry_the_breadcrumb_of_the_heading_they_hold(loaded_corpus):
    """#1012 review: a Markdown chunk that opens with a heading line names that heading in
    its breadcrumb, and one that opens mid-text continues the previous chunk's
    breadcrumb. Otherwise a provision's opening text is cited (and boosted) under a
    neighbour's heading, as 31.5(a)-(e) were under 31.4."""
    _, chunks = loaded_corpus
    bad = []
    prev = None
    for c in chunks:
        if not (c.get("path") or "").endswith(".md"):
            prev = c
            continue
        body = _body(c).lstrip()
        first = body.splitlines()[0].strip() if body else ""
        parsed = indexing._parse_atx_heading(first)
        header = c.get("header") or ""
        if parsed and parsed[1]:
            if parsed[1] not in [seg.strip() for seg in header.split(" > ")]:
                bad.append(("heading", c.get("source"), header, first[:60]))
        elif not (prev and prev.get("path") == c.get("path") and prev.get("header") == header):
            bad.append(("mid-text", c.get("source"), header, first[:60]))
        prev = c
    assert not bad, bad[:20]


def test_no_chunk_ends_with_its_successors_parent_heading(loaded_corpus):
    """#1012 review: a heading-only parent packed at the end of a chunk, cut off from the
    child that opens the next one."""
    _, chunks = loaded_corpus
    bad = []
    for c, nxt in zip(chunks, chunks[1:]):
        if c.get("path") != nxt.get("path"):
            continue
        lines = [ln.strip() for ln in _body(c).splitlines() if ln.strip()]
        parsed = indexing._parse_atx_heading(lines[-1]) if lines else None
        if parsed and parsed[1] and f"{parsed[1]} > " in (nxt.get("header") or "") + " > ":
            bad.append((c.get("source"), c.get("header"), lines[-1][:60], nxt.get("header")))
    assert not bad, bad[:20]


def test_windows_inside_long_words_never_overflow_the_encoder(tmp_path):
    """#1012 review: a window starting on a later subword of a URL's hex ID re-tokenized to
    513 tokens. Window starts now fall where the tokenizer splits (whitespace or
    punctuation), so a URL slid across every window boundary in this range stays within
    the limit (the first draft of the bounded look-back overflowed at pads 316 and 328)."""
    import random

    tokenizer = indexing.get_embed_model().tokenizer
    limit = indexing._effective_max_embed_tokens()
    rng = random.Random(1)
    vocab = "the employee shall be entitled to leave with pay for each grievance under this article".split()
    over = []
    # A URL with a 22-subword hex ID.
    for word, pads in (
        ("[Form](https://www2.gov.bc.ca/assets/gov/careers/3F7CFA8AA562449EBF041EB93FFF5B12/form.pdf)", range(250, 341)),
    ):
        for pad in pads:
            body = " ".join(rng.choice(vocab) for _ in range(pad)) + " " + word + " "
            body += " ".join(rng.choice(vocab) for _ in range(900))
            doc = tmp_path / "Doc.md"
            doc.write_text("# ARTICLE 1 - TEST\n\n" + body + "\n", encoding="utf-8")
            for c in indexing.load_md_chunks(doc):
                n = len(tokenizer(c["text"], truncation=False)["input_ids"])
                if n > limit:
                    over.append((word[:12], pad, n, c["text"][:60]))
    assert not over, over[:5]


def test_the_longest_word_fits_the_window_look_back():
    """#1012 review: a window looks back at most _MAX_WORD_SUBWORDS tokens for a word start,
    so a corpus word longer than that could open a window mid-word."""
    tokenizer = indexing.get_embed_model().tokenizer
    longest = (0, "")
    for path in (p for p in indexing._get_rag_source_files() if p.suffix == ".md"):
        for line in path.read_text(encoding="utf-8").splitlines():
            ids = tokenizer(line, add_special_tokens=False).word_ids()
            run = 1
            for j in range(1, len(ids)):
                run = run + 1 if ids[j] == ids[j - 1] else 1
                if run > longest[0]:
                    longest = (run, f"{path.name}: {line[:80]}")
    assert 0 < longest[0] <= indexing._MAX_WORD_SUBWORDS, longest


def test_a_soft_hyphen_never_opens_a_window_mid_word(tmp_path):
    """#1012 review: this exact document (the review's random sequence, replayed) opened a
    window on "##ification" of "reclass\u00adification" at 513 tokens, when a window
    took the nearest guessed word start with no preference for one after whitespace."""
    import random

    tokenizer = indexing.get_embed_model().tokenizer
    limit = indexing._effective_max_embed_tokens()
    random.seed(1)
    vocab = "the employee shall be entitled to leave with pay for each grievance under this article".split()
    target = None
    for word in ["superann\u00aduation", "enti\u00adtlement", "reclass\u00adification"]:
        for pad in range(300, 470):
            body = " ".join(random.choice(vocab) for _ in range(pad)) + " " + word + " "
            body += " ".join(random.choice(vocab) for _ in range(900))
            if (word, pad) == ("reclass\u00adification", 357):
                target = body
    doc = tmp_path / "Doc.md"
    doc.write_text("# ARTICLE 1 - TEST\n\n" + target + "\n", encoding="utf-8")
    sizes = [len(tokenizer(c["text"], truncation=False)["input_ids"]) for c in indexing.load_md_chunks(doc)]
    assert max(sizes) <= limit, sizes


def _slide(tmp_path, word, pads, write):
    """Chunk sizes over limit as word slides across window boundaries of a long text."""
    import random

    tokenizer = indexing.get_embed_model().tokenizer
    limit = indexing._effective_max_embed_tokens()
    rng = random.Random(1)
    vocab = "the employee shall be entitled to leave with pay for each grievance under this article".split()
    over = []
    for pad in pads:
        body = " ".join(rng.choice(vocab) for _ in range(pad)) + " " + word + " "
        body += " ".join(rng.choice(vocab) for _ in range(900))
        for c in write(tmp_path, body):
            n = len(tokenizer(c["text"], truncation=False)["input_ids"])
            if n > limit:
                over.append((pad, n, c["text"][:70]))
    return over


# Past the 64-token look-back from any whitespace, only the tokenizer's word starts keep a
# window off a later subword (the corpus's AskMyHR links run to 111 tokens).
_LONG_URL = "https://intranet.gov.bc.ca/" + "/".join(["reclassificationsuperannuationentitlements"] * 14) + "/form.pdf"


def test_a_url_longer_than_the_look_back_never_overflows_the_encoder(tmp_path):
    def write_md(d, body):
        doc = d / "Doc.md"
        doc.write_text("# ARTICLE 1 - TEST\n\n" + body + "\n", encoding="utf-8")
        return indexing.load_md_chunks(doc)

    assert not (over := _slide(tmp_path, _LONG_URL, range(250, 420), write_md)), over[:3]


def test_a_pdf_url_longer_than_the_look_back_never_overflows_the_encoder(tmp_path):
    import fitz

    def write_pdf(d, body):
        words = body.split()
        lines = [" ".join(words[i:i + 12]) for i in range(0, len(words), 12)]
        doc = fitz.open()
        page = doc.new_page(width=4000, height=12 * len(lines) + 40)
        page.insert_text((10, 20), "\n".join(lines), fontsize=8)
        path = d / "Doc.pdf"
        doc.save(str(path))
        doc.close()
        return indexing.load_pdf_chunks(path, strict=True)

    with fitz.open() as probe:  # the URL survives extraction whole
        probe.new_page(width=4000, height=100).insert_text((10, 20), _LONG_URL, fontsize=8)
        assert _LONG_URL in probe[0].get_text()
    assert not (over := _slide(tmp_path, _LONG_URL, range(250, 420), write_pdf)), over[:3]
