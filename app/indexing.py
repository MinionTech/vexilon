import os
import re
import bisect
import json
import math
import time
import hashlib
import fitz
import logging
from pathlib import Path
from functools import lru_cache
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer

# ─── Configuration ───────────────────────────────────────────────────────────
_PKG_ROOT = Path(__file__).parent

def _resolve_data_dir() -> Path:
    if "AGNAV_DATA_DIR" in os.environ:
        return Path(os.environ["AGNAV_DATA_DIR"])
    container_sources = Path("/data/sources")
    if container_sources.exists():
        return container_sources
    pkg_sources = _PKG_ROOT / "data" / "sources"
    if pkg_sources.exists():
        return pkg_sources
    return _PKG_ROOT / "data"

def _resolve_cache_dir() -> Path:
    if "AGNAV_CACHE_DIR" in os.environ:
        return Path(os.environ["AGNAV_CACHE_DIR"])
    container_cache = Path("/data/cache")
    if container_cache.exists():
        return container_cache
    if Path("/data").exists() and os.access("/data", os.W_OK):
        return container_cache
    return _PKG_ROOT / "data" / "cache"

DATA_DIR = _resolve_data_dir()
CACHE_DIR = _resolve_cache_dir()
PDF_CACHE_DIR = CACHE_DIR  # Backward-compatibility alias
INDEX_PATH = CACHE_DIR / "index.faiss"
CHUNKS_PATH = CACHE_DIR / "chunks.json"
MANIFEST_PATH = CACHE_DIR / "manifest.json"
_GITHUB_RAW_BASE = os.getenv("AGNAV_RAW_URL_BASE", "https://raw.githubusercontent.com/MinionTech/vexilon/main")
INTEGRITY_PATH = CACHE_DIR / "integrity.json"


class FileIntegrityError(Exception):
    """Raised when source file parsing fails and strict mode is active."""
    pass


class PageMapUnreadable(OSError):
    """A same-stem page-map PDF exists but cannot be read or hashed.

    The build stops. A missing page map is not this error: there is nothing
    to stamp, and the document is indexed without page numbers.
    """

    def __init__(self, pdf_path: Path) -> None:
        self.pdf_path = pdf_path
        super().__init__(f"Cannot read page map {pdf_path}")

# Models
_DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_MODEL = os.getenv("EMBED_MODEL", _DEFAULT_EMBED_MODEL)
MAX_EMBED_TOKENS = int(os.getenv("AGNAV_MAX_EMBED_TOKENS", 512))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
# How far a window start may move back to reach a word start. The longest single word in
# the corpus (a 32-character hex ID) is 22 subwords; past this bound a window keeps its
# normal step rather than creep back one token at a time.
_MAX_WORD_SUBWORDS = 64
EMBED_DIM = int(os.getenv("EMBED_DIM", "384"))
# Bump when chunking, citation prefixes, or vector normalization change.
# Document-cache identity includes this value. A chunking change that does not
# bump it keeps serving stale chunks.
CACHE_PIPELINE_VERSION = "v6"
SIMILARITY_TOP_K = int(os.getenv("SIMILARITY_TOP_K", 40))
# Document score boosting weights
TIER1_BOOST = float(os.getenv("AGNAV_TIER1_BOOST", "1.2"))
TIER3_BOOST = float(os.getenv("AGNAV_TIER3_BOOST", "0.8"))
# Hybrid BM25 + RRF retrieval parameters
_BM25_TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|[a-z0-9]+")
_BM25_K1 = 1.5
_BM25_B = 0.75


def positive_int_env(name: str, default: int, maximum: int) -> int:
    """Read an integer setting in 1..maximum, failing loudly on anything else.

    The upper bound catches typos and values that would break later arithmetic
    (a huge RRF k overflows the float division at fusion time).
    """
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    digits = raw.strip()
    # Plain ASCII digits only: int() would also take "2_0" and "+5", hiding a typo.
    if not (digits.isascii() and digits.isdigit()):
        raise ValueError(f"{name} must be an integer from 1 to {maximum}, got {raw!r}")
    value = int(digits)
    if not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}, got {value}")
    return value


# Small RRF k keeps 1/(k+r) steep enough that a 1.5x Tier 1/Tier 3 boost
# only breaks close ties (ranks 1-2) instead of letting distant Tier 1 chunks
# override a rank-1 statutory/benefits chunk. AGNAV_RRF_K overrides it so a
# single image can be A/B tested (#992).
_RRF_K = positive_int_env("AGNAV_RRF_K", 3, maximum=1000)
# Boost chunks whose defining section breadcrumb segment starts with an explicit
# Article/clause/MOU named in the query so passing body-text or mid-title mentions
# (e.g. "APPENDIX 7 ... pursuant to Clause 3.17") do not outrank the defining section.
_HEADING_REF_BOOST = float(os.getenv("AGNAV_HEADING_REF_BOOST", "2.0"))
_EXPLICIT_HEADER_REF_RE = re.compile(
    r"(?:\b(?:(article|art\.?)\s+(\d+(?:\.\d+)?)"
    r"|(clause|section|sec\.?)\s+(\d+(?:\.\d+)?)"
    r"|(mou|memorandum\s+of\s+understanding)\s+(\d+))"
    r"|(?<![\d.,$])(\d+\.\d+))(?![\d%]|\.\d)",
    re.IGNORECASE,
)


def _extract_explicit_header_ref_patterns(query: str) -> list[re.Pattern[str]]:
    """Return compiled segment-start patterns matching defining section headings."""
    patterns: list[re.Pattern[str]] = []
    seen: set[str] = set()
    for match in _EXPLICIT_HEADER_REF_RE.finditer(query or ""):
        art_kw, art_num, sec_kw, sec_num, mou_kw, mou_num, bare_num = match.groups()
        if art_kw and art_num:
            key = f"article:{art_num}"
            if "." in art_num:
                pat = rf"^(?:article|art\.?|clause|section|sec\.?)?\s*{re.escape(art_num)}(?![\d%]|\.\d)"
            else:
                pat = rf"^(?:article|art\.?)\s+{re.escape(art_num)}(?![\d%]|\.\d)"
        elif sec_kw and sec_num:
            key = f"section:{sec_num}"
            if "." in sec_num:
                pat = rf"^(?:clause|section|sec\.?|article|art\.?)?\s*{re.escape(sec_num)}(?![\d%]|\.\d)"
            else:
                pat = rf"^(?:clause|section|sec\.?)\s+{re.escape(sec_num)}(?![\d%]|\.\d)"
        elif mou_kw and mou_num:
            key = f"mou:{mou_num}"
            pat = rf"^(?:mou|memorandum\s+of\s+understanding)\s+{re.escape(mou_num)}(?![\d%]|\.\d)"
        elif bare_num:
            key = f"section:{bare_num}"
            pat = rf"^(?:clause|section|sec\.?|article|art\.?)?\s*{re.escape(bare_num)}(?![\d%]|\.\d)"
        else:
            continue
        if key not in seen:
            seen.add(key)
            patterns.append(re.compile(pat, re.IGNORECASE))
    return patterns


def _header_matches_ref_patterns(header_text: str, patterns: list[re.Pattern[str]]) -> bool:
    """Return True when any breadcrumb segment begins with one of the ref patterns."""
    if not header_text or not patterns:
        return False
    segments = [seg.strip() for seg in header_text.split(">") if seg.strip()]
    return any(pat.search(seg) for seg in segments for pat in patterns)
_BM25_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "for", "from", "get", "gets",
    "getting", "got", "had", "has", "have", "having", "he", "her", "hers",
    "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "ours", "she", "so", "that", "the",
    "their", "theirs", "them", "they", "these", "this", "those", "to", "us",
    "was", "we", "were", "what", "when", "where", "which", "who", "whom",
    "why", "will", "with", "would", "you", "your", "yours",
})


_embed_model: Any = None
_loaded_model_name: str | None = None

def _effective_max_embed_tokens() -> int:
    """Token limit applied at encode time, including an in-process env change."""
    raw = os.getenv("AGNAV_MAX_EMBED_TOKENS")
    if raw is None:
        return MAX_EMBED_TOKENS
    try:
        return int(raw)
    except ValueError:
        return MAX_EMBED_TOKENS


def get_embed_model() -> "SentenceTransformer":
    global _embed_model, _loaded_model_name
    
    # Reload model if EMBED_MODEL env var has changed since last initialization
    current_model_name = os.getenv("EMBED_MODEL", _DEFAULT_EMBED_MODEL)
    token_limit = _effective_max_embed_tokens()
    
    if _embed_model is None or _loaded_model_name != current_model_name:
        if os.getenv("HF_SPACE_ID") or os.getenv("EXTERNAL_CI"):
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(var, "1")

        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer(current_model_name, device="cpu")
        _loaded_model_name = current_model_name
        
        if hasattr(_embed_model, "tokenizer"):
            # Agreement Navigator requires 'Fast' tokenizers for reliable character-offset mapping.
            # Most modern models (including BGE) have fast variants.
            if not getattr(_embed_model.tokenizer, "is_fast", False):
                raise RuntimeError(
                    f"Tokenizer for {current_model_name} is NOT a 'Fast' tokenizer. "
                    "Agreement Navigator requires 'Fast' tokenizers for reliable character-offset mapping."
                )
            
        logger.info(f"[embed] Embedding model '{current_model_name}' ready.")
    _embed_model.max_seq_length = token_limit
    if hasattr(_embed_model, "tokenizer"):
        _embed_model.tokenizer.model_max_length = token_limit
    return _embed_model

def _get_rag_source_files() -> list[Path]:
    if not DATA_DIR.exists():
        return []
    
    fixtures_dir = DATA_DIR / "test_fixtures"
    files = []
    # Targeted glob patterns for better performance
    for pattern in ["*.md", "*.pdf"]:
        for p in DATA_DIR.rglob(pattern):
            try:
                rel = p.relative_to(DATA_DIR)
            except ValueError:
                rel = p
            # Skip hidden files, tests, integrity files, and cache directories
            # CRITICAL: Skip any paths that may exist in sibling worktrees if context is shared
            if (not p.name.startswith(".") 
                and ".workspaces" not in p.parts
                and not p.is_relative_to(fixtures_dir) 
                and not p.name.endswith(".integrity.md")
                and "cache" not in rel.parts
                and ".pdf_cache" not in rel.parts):
                files.append(p)
                
    return sorted(files, key=lambda p: str(p))

def _get_source_name(stem: str) -> str:
    parts = stem.split("_")
    if len(parts) > 2 and parts[0].isdigit():
        return " ".join(parts[2:])
    return stem.replace("_", " ")

def _word_starts(encoding: Any, base: int) -> set[int]:
    """Indices (offset by base) of the tokens that start a word, as the tokenizer splits
    them. A line or page always opens a word: the loaders join them with a newline."""
    word_ids = encoding.word_ids()
    return {base + j for j in range(len(word_ids)) if j == 0 or word_ids[j] != word_ids[j - 1]}


def _clean_page_text(text: str) -> str:
    import re
    # Remove bclaws URLs that clog the embedding
    text = re.sub(r"https?://www\.bclaws\.gov\.bc\.ca/\S+", "", text)
    # Remove web-fetch date/time stamps (e.g. 17/03/2026, 08:44 Employment Standards Act)
    text = re.sub(r"\d{2}/\d{2}/\d{4}, \d{2}:\d{2} .*", "", text)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_toc_or_index_page(page_text: str) -> bool:
    import re
    lines = [l.strip() for l in page_text.split("\n") if l.strip()]
    if not lines:
        return False
    dot_leader_count = sum(1 for l in lines if l.count(".") >= 8 and ".." in l)
    if dot_leader_count >= 3:
        return True
    index_line_re = re.compile(r".{10,}\.\s*\d{1,3}\s*$")
    index_count = sum(1 for l in lines if index_line_re.search(l))
    if len(lines) >= 5 and index_count / len(lines) > 0.4:
        return True
    return False

_DRAFT_20TH_AGREEMENT_STEM = "BCGEU_20th_Main_Agreement"
_DRAFT_EOE_CHUNK_LABEL = "DRAFT consolidation — E&OE"


def _chunk_text_prefix(source_name: str, header: str, path: str) -> str:
    path_norm = path.replace("\\", "/").lower()
    cite = f"[{source_name} - {header}] " if header else f"[{source_name}] "
    if _DRAFT_20TH_AGREEMENT_STEM.lower() in path_norm or path_norm.endswith(
        f"{_DRAFT_20TH_AGREEMENT_STEM.lower()}.md"
    ):
        return f"[{_DRAFT_EOE_CHUNK_LABEL}] {cite}"
    return cite


def _chunk_ranges(
    token_data: list[tuple[int, int, int | None, str]],
    budget: Callable[[int], int] | None = None,
    heading_only: Callable[[int, int], bool] | None = None,
    paragraph_starts: set[int] | None = None,
    word_start: Callable[[int], bool] | None = None,
    spaced: Callable[[int], bool] | None = None,
) -> list[tuple[int, int, int]]:
    """(start, end, label) token ranges for the chunks: each starts at a heading (#1010).

    A section is a run of tokens under one heading breadcrumb. A chunk starts where a
    section starts and takes whole following sections while it stays within its budget
    and under the same top-level heading, so a provision's heading line opens the chunk
    its breadcrumb names, and a short Article never hides inside the previous Article's
    chunk. A section longer than its budget is packed the same way one level down: whole
    paragraphs, so a sub-clause such as 12.1(e) is not cut at an arbitrary token. Only a
    paragraph longer than the budget is split into windows that overlap by CHUNK_OVERLAP
    tokens. (Main's sliding window also emitted a last window lying wholly inside the one
    before it; that redundant window is gone.)

    Parent headings stay with their children: when the chunk so far ends in heading-only
    sections that are ancestors of the next section ("# ARTICLE 12", then 12.1), and the
    next section does not fit, they open the next chunk instead of trailing this one or
    standing alone. A long section's first window takes them whenever they leave room for
    its text, and is then labelled with the long section's breadcrumb, which names them
    too. Inside a long section, a run of heading lines likewise opens the windows of the
    paragraph after it whenever that leaves room for text. Only a run that fills a whole
    window stands alone.

    label is the token whose breadcrumb (and budget) the chunk takes. budget(i) is the
    most body tokens a chunk labelled at token i may hold (default CHUNK_SIZE);
    heading_only(s, e) says whether tokens s..e are only heading lines (default: never);
    paragraph_starts holds the tokens that open a paragraph (default: none, so a long
    section is one paragraph).
    """
    paragraphs = sorted(paragraph_starts or ())
    if budget is None:
        def budget(_i: int) -> int:
            return CHUNK_SIZE
    if heading_only is None:
        def heading_only(_s: int, _e: int) -> bool:
            return False
    if word_start is None:
        def word_start(i: int) -> bool:
            return token_data[i][0] != token_data[i - 1][1]
    if spaced is None:
        def spaced(i: int) -> bool:
            return token_data[i][0] != token_data[i - 1][1]
    sections: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(token_data) + 1):
        if i == len(token_data) or token_data[i][3] != token_data[start][3]:
            sections.append((start, i))
            start = i

    def hdr(i: int) -> str:
        return token_data[i][3] or ""

    def top(i: int) -> str:
        return hdr(i).split(" > ", 1)[0].strip()

    ranges: list[tuple[int, int, int]] = []
    current: tuple[int, int] | None = None
    packed: list[tuple[int, int]] = []  # the sections in current

    def parents_of(s: int) -> int | None:
        """Start of the heading-only ancestors of section s that end current, if any."""
        lead = None
        for a, b in reversed(packed):
            if not (hdr(a) and hdr(s).startswith(hdr(a) + " > ") and heading_only(a, b)):
                break
            lead = a
        return lead

    def flush(upto: int | None = None) -> None:
        if current is not None:
            end = current[1] if upto is None else upto
            if end > current[0]:
                ranges.append((current[0], end, current[0]))

    def split_long(w: int, e: int, label: int) -> tuple[int, int] | None:
        """Whole paragraphs of tokens w..e, packed within label's budget.

        Returns the last group unemitted, so a short section after it can still pack in.
        """
        size = budget(label)
        lo, hi = bisect.bisect_right(paragraphs, w), bisect.bisect_left(paragraphs, e)
        bounds = [w, *paragraphs[lo:hi], e]
        group: tuple[int, int] | None = None
        for a, b in zip(bounds, bounds[1:]):
            if group and b - group[0] <= size:
                group = (group[0], b)
                continue
            # A group opens the next paragraph's windows rather than standing alone: a short
            # one (a heading line above a long table) before a paragraph over the budget,
            # and one of only heading lines before any paragraph it cannot pack with, as
            # long as the first window still has room for text.
            carry = group is not None and (
                (a - group[0] <= CHUNK_OVERLAP and b - a > size)
                or (heading_only(group[0], a) and a - group[0] < size)
            )
            if b - a <= size and not carry:
                if group:
                    ranges.append((group[0], group[1], label))
                group = (a, b)
                continue
            x = a
            if carry:
                x = group[0]
            elif group:
                ranges.append((group[0], group[1], label))
            group = None
            while True:
                ranges.append((x, min(x + size, b), label))
                if x + size >= b:
                    break
                nxt = x + max(1, size - CHUNK_OVERLAP)
                # Start at a word: a window opening on a word's later subword ("##cedures")
                # re-tokenizes into more tokens than its budget allows. Prefer a word after
                # whitespace, so "6.42" is not cut to ".42"; inside a URL or a rule of
                # hyphens, take any word the tokenizer starts. The look-back is bounded, so a
                # run with no start in reach keeps the normal step instead of creeping back.
                floor = max(x + 1, nxt - _MAX_WORD_SUBWORDS)
                reach = range(nxt, floor - 1, -1)
                after_space = [i for i in reach if word_start(i) and spaced(i)]
                any_word = [i for i in reach if word_start(i)]
                if after_space:
                    nxt = after_space[0]
                elif any_word:
                    nxt = any_word[0]
                x = nxt
        return group

    def heading_lines(s: int, e: int) -> int:
        """Tokens of section s's own heading line(s), with or without a blank line after."""
        p = s
        while p < e and heading_only(s, p + 1):
            p += 1
        return p - s

    for s, e in sections:
        lead = parents_of(s)
        # Bare parents open the child's windows whenever they, with the child's own heading
        # line, leave room for its text; otherwise the window would name the child without
        # holding its title.
        carry = lead is not None and s - lead + heading_lines(s, e) < budget(s)
        fits = bool(current) and e - current[0] <= budget(current[0]) and top(s) == top(current[0])
        # Windows for a section over its budget, or for one that fits alone but not with
        # the bare parent heading it must not be cut off from.
        if e - s > budget(s) or (carry and not fits and e - lead > budget(lead)):
            if carry:
                flush(lead)
                w = lead
            else:
                flush()
                w = s
            tail = split_long(w, e, s)
            current, packed = None, []
            if tail and tail[1] - tail[0] <= CHUNK_OVERLAP:
                # A fragment (29.4's last paragraph) stays open for the next section to pack
                # into rather than standing alone; it starts inside s, so it keeps s's
                # breadcrumb. A substantial tail (12.1(e)-(i)) is a chunk of its own.
                current, packed = tail, [tail]
            elif tail:
                ranges.append((tail[0], tail[1], s))
        elif fits:
            current = (current[0], e)
            packed.append((s, e))
        elif lead is not None and e - lead <= budget(lead):
            flush(lead)
            current = (lead, e)
            packed = [p for p in packed if p[0] >= lead] + [(s, e)]
        else:
            flush()
            current, packed = (s, e), [(s, e)]
    flush()
    return ranges


_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n")


def chunk_text(
    full_text: str,
    token_data: list[tuple[int, int, int | None, str]],
    source_name: str,
    path: str = "",
    tokenizer: Any = None,
    word_starts: set[int] | None = None,
) -> list[dict]:
    """Chunks of full_text, each prefixed with its citation.

    With the embedding tokenizer (the loaders pass it), a chunk's body is capped so that
    its citation prefix, body and special tokens fit the encoder's token limit: the
    encoder truncates past it, and a truncated tail reaches no vector (#1012 review).
    Without it (unit tests on synthetic tokens), the body budget is CHUNK_SIZE.
    """
    chunks = []
    if not token_data:
        return chunks

    budget = None
    if tokenizer is not None:
        room = _effective_max_embed_tokens() - tokenizer.num_special_tokens_to_add(pair=False)
        budgets: dict[str, int] = {}

        def budget(i: int) -> int:
            header = token_data[i][3]
            if header not in budgets:
                prefix = _chunk_text_prefix(source_name, header, path)
                used = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
                b = min(CHUNK_SIZE, room - used)
                if b <= CHUNK_OVERLAP:
                    raise ValueError(
                        f"Citation prefix {prefix!r} leaves {b} body tokens, no more than "
                        f"CHUNK_OVERLAP ({CHUNK_OVERLAP}); raise AGNAV_MAX_EMBED_TOKENS or "
                        "shorten the heading."
                    )
                budgets[header] = b
            return budgets[header]

    def heading_only(s: int, e: int) -> bool:
        lines = [ln for ln in full_text[token_data[s][0]:token_data[e - 1][1]].splitlines() if ln.strip()]
        return bool(lines) and all(_parse_atx_heading(ln.strip()) is not None for ln in lines)

    paragraph_starts = {
        i for i in range(1, len(token_data))
        if _BLANK_LINE_RE.search(full_text, token_data[i - 1][1], token_data[i][0])
    }
    # The tokenizer's own word boundaries (the loaders pass them): characters cannot tell,
    # as it drops soft hyphens and keeps symbols such as "°" inside a word. Without them
    # (unit tests on synthetic tokens), _chunk_ranges falls back to offset gaps.
    word_start = word_starts.__contains__ if word_starts is not None else None

    def spaced(i: int) -> bool:
        gap = full_text[token_data[i - 1][1]:token_data[i][0]]
        return any(ch.isspace() for ch in gap)

    ranges = _chunk_ranges(token_data, budget, heading_only, paragraph_starts, word_start, spaced)
    for idx, (start, end, label) in enumerate(ranges):
        char_start, _, page_num, _ = token_data[start]
        header = token_data[label][3]
        _, char_end, _, _ = token_data[end - 1]
        line_prefix = _chunk_text_prefix(source_name, header, path)
        chunk_text_str = line_prefix + full_text[char_start:char_end]
        chunk: dict[str, Any] = {
            "text": chunk_text_str,
            "source": source_name,
            "header": header,
            "chunk_index": idx,
            "path": path,
        }
        if page_num is not None:
            chunk["page"] = page_num
        chunks.append(chunk)
    return chunks

def _resolve_pdf_path(md_path: Path) -> Path:
    if md_path.suffix.lower() == ".pdf":
        return md_path
    pdf_same_dir = md_path.with_suffix(".pdf")
    if pdf_same_dir.exists():
        return pdf_same_dir
    public_docs = _PKG_ROOT / "public" / "docs"
    exact_pdf = public_docs / f"{md_path.stem}.pdf"
    if exact_pdf.exists():
        return exact_pdf
    if "_-_" in md_path.stem:
        base_stem = md_path.stem.split("_-_")[0]
        prefix_pdf = public_docs / f"{base_stem}.pdf"
        if prefix_pdf.exists():
            return prefix_pdf
    return md_path


def _same_stem_page_map_pdf(md_path: Path) -> Path | None:
    """PDF whose text supplies page numbers for this Markdown file.

    A prefix PDF (one regulation file shared by many part files) is not a page
    map. ``load_md_chunks`` ignores it, and the cache identity must ignore it too.
    """
    if md_path.suffix.lower() != ".md":
        return None
    pdf_path = _resolve_pdf_path(md_path)
    if (
        pdf_path.suffix.lower() == ".pdf"
        and pdf_path.is_file()
        and pdf_path.stem == md_path.stem
    ):
        return pdf_path
    return None


_TABLE_SEPARATOR_CELL = re.compile(r"^:?-+:?$")


def _page_map_needle(
    stripped: str, pdf_pages: list[str], collapsed_pdf_pages: list[str]
) -> tuple[str, list[str], bool]:
    """Text to look for, the page texts to look in, and whether it is a table row.

    A line is looked for as written. A Markdown table row is looked for by its
    cell text joined with single spaces, in whitespace-collapsed page text. A
    separator row has no text to look for.
    """
    if not stripped.startswith("|"):
        return stripped, pdf_pages, False
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    if all(_TABLE_SEPARATOR_CELL.match(cell) for cell in cells):
        return "", collapsed_pdf_pages, True
    return " ".join(" ".join(cells).split()), collapsed_pdf_pages, True


_ATX_HEADING_RE = re.compile(r"^(#{1,6})(?:\s+(.*?)\s*)?$")


def _parse_atx_heading(stripped_line: str) -> tuple[int, str] | None:
    """Parse an ATX Markdown heading line, ignoring non-heading lines like '#tag'."""
    match = _ATX_HEADING_RE.match(stripped_line)
    if not match:
        return None
    level = len(match.group(1))
    title = re.sub(r"\s+#+$", "", match.group(2) or "").strip().upper()
    return level, title


_INDEX_CONTAINER_RE = re.compile(
    r"^(?:MEMORANDUM OF UNDERSTANDING|INFORMATION APPENDIX|APPENDIX)\s+[A-Z0-9]+(?:\.[A-Z0-9]+)*\b"
)
_INDEX_SECTION_RESET_RE = re.compile(
    r"^(?:ARTICLE\b|INFORMATION\s+APPENDIX\b|APPENDIX\s+(?:\d+[A-Z]?|[A-Z](?![A-Z]))\b|MEMORANDUM\s+OF\s+UNDERSTANDING\b)"
)
# Prose the PDF conversion turned into a heading, e.g. "## Appendix 4, Section 1.4." or
# "## Memorandum of Understanding 6 and Privatization initiatives". The agreement's real ones are in capitals.
_INDEX_PROSE_REFERENCE_RE = re.compile(
    r"^#{1,6}\s+(?:Appendix|Memorandum of Understanding)\s+[A-Z0-9]+\b(?:[.,]|\s+[a-z]|.*[.,;]$)|^#{1,6}\s+appendix$"
)
_INDEX_MOU_SUB_APPENDIX_RE = re.compile(r"^APPENDIX\s+[A-Z]\b.*\b(?:TO\s+MOU\b|SEASONAL\b)")


def _update_header_stack(stack: list[tuple[int, str]], stripped_line: str) -> str:
    """Update a Markdown heading hierarchy stack and return the joined breadcrumb."""
    parsed = _parse_atx_heading(stripped_line)
    if parsed is None or _INDEX_PROSE_REFERENCE_RE.match(stripped_line):
        return " > ".join(title for _, title in stack)
    level, title = parsed
    if _INDEX_SECTION_RESET_RE.match(title):
        if _INDEX_MOU_SUB_APPENDIX_RE.match(title):
            # Keep only enclosing MOU headers so sibling or stale appendix entries do not leak through.
            stack[:] = [entry for entry in stack if entry[1].startswith("MEMORANDUM OF UNDERSTANDING")]
        else:
            stack.clear()
    else:
        kept: list[tuple[int, str]] = []
        while stack and stack[-1][0] >= level:
            entry = stack.pop()
            if _INDEX_CONTAINER_RE.match(entry[1]):
                kept.append(entry)
        stack.extend(reversed(kept))
    if title:
        stack.append((level, title))
    return " > ".join(t for _, t in stack)


def load_md_chunks(md_path: Path) -> list[dict]:
    content = md_path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    source_name = _get_source_name(md_path.stem)
    logger.info(f"[loader] Parsing Markdown '{source_name}'...")
    tokenizer = get_embed_model().tokenizer
    token_metadata = []
    word_starts: set[int] = set()
    current_header = ""
    lines = content.split("\n")
    
    pdf_path = _same_stem_page_map_pdf(md_path)
    pdf_pages: list[str] = []
    if pdf_path is not None:
        try:
            with fitz.open(str(pdf_path)) as doc:
                for page in doc:
                    pdf_pages.append(page.get_text().replace("\n", " "))
        except Exception as exc:
            raise PageMapUnreadable(pdf_path) from exc
    # A table row's cells sit on the page in reading order with only whitespace between them.
    collapsed_pdf_pages = [" ".join(page.split()) for page in pdf_pages]
            
    
    sections: list[tuple[str, list[str]]] = []
    current_lines: list[str] = []
    header_stack: list[tuple[int, str]] = []
    for line in lines:
        stripped = line.strip()
        if _parse_atx_heading(stripped) is not None:
            if current_lines:
                sections.append((current_header, current_lines))
            current_header = _update_header_stack(header_stack, stripped)
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_header, current_lines))
    
    # Preserve each surviving section's first-pass breadcrumb so filtering a TOC
    # parent heading does not make surviving children inherit the preceding article.
    filtered_entries: list[tuple[str, str]] = []
    for header, section_lines in sections:
        section_text = "\n".join(section_lines)
        if _is_toc_or_index_page(section_text):
            continue
        for section_line in section_lines:
            filtered_entries.append((header, section_line))
    
    filtered_content = "\n".join(line for _, line in filtered_entries)
    if not filtered_content.strip():
        return []
    
    char_offset = 0
    current_pdf_page = 0
    
    for current_header, line in filtered_entries:
        stripped = line.strip()
        
        page_num: int | None = None
        if pdf_pages and stripped:
            needle, pages, is_table_row = _page_map_needle(stripped, pdf_pages, collapsed_pdf_pages)
            if len(needle) > 20:
                found = False
                for p_idx in range(current_pdf_page, min(current_pdf_page + 5, len(pages))):
                    if needle in pages[p_idx]:
                        current_pdf_page = p_idx
                        page_num = current_pdf_page + 1
                        found = True
                        break
                if not found and is_table_row:
                    # Pages a table follows may match nothing (a sideways table,
                    # for one). A row printed on exactly one later page places it.
                    later = [
                        p_idx
                        for p_idx in range(current_pdf_page + 5, len(pages))
                        if needle in pages[p_idx]
                    ]
                    if len(later) == 1:
                        current_pdf_page = later[0]
                page_num = current_pdf_page + 1
            else:
                page_num = current_pdf_page + 1
        elif pdf_pages:
            page_num = current_pdf_page + 1

        # Agreement Navigator requires 'Fast' tokenizers for reliable character-offset mapping.
        # This replaces the legacy try-except/char-length fallback blocks.
        encoding = tokenizer(
            line,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        mapping = encoding.get("offset_mapping", [])
        word_starts |= _word_starts(encoding, len(token_metadata))

        for start_off, end_off in mapping:
            token_metadata.append(
                (char_offset + start_off, char_offset + end_off, page_num, current_header)
            )
            
        char_offset += len(line) + 1

    try:
        rel_path = str(md_path.relative_to(DATA_DIR))
    except ValueError:
        rel_path = md_path.name
    return chunk_text(
        filtered_content, token_metadata, source_name, path=rel_path, tokenizer=tokenizer, word_starts=word_starts
    )

def load_pdf_chunks(pdf_path: Path, strict: bool = False) -> list[dict]:
    source_name = _get_source_name(pdf_path.stem)
    logger.info(f"[loader] Parsing PDF '{source_name}'...")
    
    chunks = []
    try:
        doc = fitz.open(str(pdf_path))
        tokenizer = get_embed_model().tokenizer
        
        full_text = ""
        token_metadata = []
        word_starts: set[int] = set()
        char_offset = 0
        
        for i, page in enumerate(doc):
            page_text = page.get_text() or ""
            page_text = _clean_page_text(page_text)
            if not page_text.strip() or _is_toc_or_index_page(page_text):
                continue
            
            page_num = i + 1
            full_text += page_text + "\n"
            
            # Agreement Navigator requires 'Fast' tokenizers for reliable character-offset mapping.
            # This replaces the legacy try-except/char-length fallback blocks.
            encoding = tokenizer(
                page_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
            )
            mapping = encoding.get("offset_mapping", [])
            word_starts |= _word_starts(encoding, len(token_metadata))

            for start_off, end_off in mapping:
                token_metadata.append(
                    (char_offset + start_off, char_offset + end_off, page_num, "")
                )

            char_offset += len(page_text) + 1
            
        try:
            rel_path = str(pdf_path.relative_to(DATA_DIR))
        except ValueError:
            rel_path = pdf_path.name
        return chunk_text(
            full_text, token_metadata, source_name, path=rel_path, tokenizer=tokenizer, word_starts=word_starts
        )
    except Exception as e:
        if strict:
            raise FileIntegrityError(f"Critical error parsing {pdf_path}: {e}")
        import traceback
        logger.error(f"[loader] CRITICAL: Error reading PDF {pdf_path}:")
        logger.error(traceback.format_exc())
        raise e

def embed_texts(texts: list[str]) -> "np.ndarray":
    import numpy as np
    model = get_embed_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype(np.float32)

_REGISTRY_CATEGORY_CACHE: dict[str, str] | None = None


def _get_registry_category_map() -> dict[str, str]:
    global _REGISTRY_CATEGORY_CACHE
    if _REGISTRY_CATEGORY_CACHE is None:
        sources_path = _PKG_ROOT / "data" / "sources.yaml"
        if not sources_path.exists():
            _REGISTRY_CATEGORY_CACHE = {}
            return _REGISTRY_CATEGORY_CACHE
        try:
            import yaml
            data = yaml.safe_load(sources_path.read_text(encoding="utf-8")) or {}
            raw_sources = data.get("sources")
            if raw_sources is None:
                raw_sources = []
                raw_sources.extend(data.get("public_sources", []))
                raw_sources.extend(data.get("manual_sources", []))
            cache: dict[str, str] = {}
            for s in raw_sources:
                cat = s.get("category", "")
                p = s.get("path", "")
                if p and cat:
                    p_norm = p.replace("\\", "/").lower()
                    cache[p_norm] = cat.lower()
                    stem = Path(p_norm).stem.lower()
                    cache[stem] = cat.lower()
                    cache[stem.replace("_", " ")] = cat.lower()
            _REGISTRY_CATEGORY_CACHE = cache
        except Exception as e:
            logger.error("Failed to load registry category map from %s: %s", sources_path, e)
            return {}
    return _REGISTRY_CATEGORY_CACHE


@lru_cache(maxsize=128)
def get_document_tier_weight(source_name: str, path: str = "") -> float:
    """
    Determine the retrieval boost weight for a document based on its tier.
    - Tier 1: Collective Agreements & Conduct/Ethics Policies (default 1.2)
    - Tier 3: Statutory and general secondary resources (default 0.8)
    - Tier 2: Core agreements, jurisprudence, forms, etc. (default 1.0)
    """
    # Normalise input paths and source names for robust matching
    path_lower = path.lower().replace("\\", "/")
    source_lower = source_name.lower()
    stem = Path(path_lower).stem if path_lower else ""

    # Check category from sources.yaml
    cat_map = _get_registry_category_map()
    cat = (
        cat_map.get(path_lower)
        or cat_map.get(stem)
        or cat_map.get(source_lower)
        or cat_map.get(source_lower.replace(" ", "_"))
        or cat_map.get(source_lower.replace("_", " "))
    )

    # Narrow side agreements (MOAs/LOAs) stay in sources.yaml category=agreement
    # for display under Primary Authority, but use Tier 2 weight (1.0) so they do
    # not outrank the Main Agreement on general questions via TIER1_BOOST.
    if cat == "agreement" and (is_side_agreement(source_lower) or is_side_agreement(stem)):
        return 1.0

    if cat in ("agreement", "conduct"):
        return TIER1_BOOST
    elif cat == "statutory":
        return TIER3_BOOST

    # Tier 1 checks:
    # 1. Core Employer Conduct Policies (Standards of Conduct, Criminal Notifications, Social Media)
    # 2. BCGEU 20th Main Agreement
    is_conduct = (
        "standards_of_conduct" in path_lower 
        or "standards of conduct" in source_lower
        or "criminal_notification" in path_lower
        or "criminal notification" in source_lower
        or "social_media_guidelines" in path_lower
        or "social media guidelines" in source_lower
    )
    is_main_agreement = (
        "20th_main_agreement" in path_lower
        or "20th main agreement" in source_lower
    )

    if is_conduct or is_main_agreement:
        return TIER1_BOOST

    # Tier 3 checks:
    # 1. Statutory regulations: '02_statutory/' folder or source names
    # 2. Other general resources: '03_resources/' folder
    is_statutory = (
        "02_statutory" in path_lower 
        or "statutory" in path_lower
        or "ohs_regulation" in path_lower
        or "workers_compensation" in path_lower
    )
    is_general_resource = (
        "03_resources" in path_lower
        and not is_conduct
    )

    if is_statutory or is_general_resource:
        return TIER3_BOOST

    # Tier 2: Default
    return 1.0

def _tokenize_bm25(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens, preserving dotted numbers (e.g. 32.14)."""
    return _BM25_TOKEN_RE.findall(text.lower())


_BM25_SYNONYM_STEMS: dict[str, str] = {
    "chiropractic": "chiropract",
    "chiropractor": "chiropract",
    "chiropractors": "chiropract",
    "naturopathic": "naturopath",
    "naturopathy": "naturopath",
    "naturopaths": "naturopath",
    "naturopath": "naturopath",
    "physiotherapy": "physiotherap",
    "physiotherapist": "physiotherap",
    "physiotherapists": "physiotherap",
    "podiatry": "podiatr",
    "podiatrist": "podiatr",
    "podiatrists": "podiatr",
    "acupuncture": "acupunctur",
    "acupuncturist": "acupunctur",
    "acupuncturists": "acupunctur",
    "psychology": "psycholog",
    "psychological": "psycholog",
    "psychologist": "psycholog",
    "psychologists": "psycholog",
    "orthotic": "orthot",
    "orthotics": "orthot",
    "stipp": "stiip",
    "wfh": "telework",
}


_QUERY_ACRONYM_ALIASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bstipp\b", re.IGNORECASE), "STIIP"),
    (re.compile(r"\bwfh\b", re.IGNORECASE), "telework work from home"),
)


def _normalize_query_aliases(query: str) -> str:
    """Normalize common acronym typos/aliases (e.g. STIPP -> STIIP) before embedding and BM25 search."""
    normalized = query
    for pattern, replacement in _QUERY_ACRONYM_ALIASES:
        normalized = pattern.sub(replacement, normalized)
    return normalized


def _normalize_bm25_token(token: str) -> str:
    """Fold verified health/paramedical discipline-to-practitioner terms for BM25 without merging labour nouns."""
    return _BM25_SYNONYM_STEMS.get(token, token)


class _BM25Index:
    """Minimal in-memory Okapi BM25 index over chunk texts.

    The texts at the uncounted positions can be found, but do not change how the others score.
    """

    def __init__(
        self, texts: list[str], k1: float = _BM25_K1, b: float = _BM25_B, uncounted: set[int] | None = None
    ) -> None:
        self.n_docs = len(texts)
        self.k1 = k1
        self.b = b
        self.doc_lens: list[int] = []
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[tuple[int, int]]] = {}

        if self.n_docs == 0:
            self.avgdl = 0.0
            return

        valid_uncounted = {i for i in uncounted if 0 <= i < self.n_docs} if uncounted else set()
        skip = valid_uncounted if len(valid_uncounted) < self.n_docs else set()
        counted = self.n_docs - len(skip)
        total_len = 0
        for doc_idx, text in enumerate(texts):
            tokens = [_normalize_bm25_token(tok) for tok in _tokenize_bm25(text)]
            self.doc_lens.append(len(tokens))
            total_len += 0 if doc_idx in skip else len(tokens)
            counts: dict[str, int] = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            for tok, tf in counts.items():
                self.postings.setdefault(tok, []).append((doc_idx, tf))

        self.avgdl = total_len / counted
        if self.avgdl == 0.0 and skip:
            # All counted docs tokenized empty; fall back to counting all docs so side agreements remain searchable.
            skip = set()
            counted = self.n_docs
            self.avgdl = sum(self.doc_lens) / counted
        for tok, posting_list in self.postings.items():
            df = sum(doc_idx not in skip for doc_idx, _ in posting_list)
            self.idf[tok] = math.log(1.0 + (counted - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int) -> list[int]:
        """Return up to top_k chunk indices with positive BM25 scores, sorted descending."""
        if self.n_docs == 0 or top_k <= 0 or self.avgdl <= 0.0:
            return []
        raw_tokens = _tokenize_bm25(query)
        if not raw_tokens:
            return []
        filtered_tokens = [tok for tok in raw_tokens if tok not in _BM25_STOPWORDS]
        selected_tokens = filtered_tokens if filtered_tokens else raw_tokens
        query_tokens = [_normalize_bm25_token(tok) for tok in selected_tokens]

        scores: dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        for tok in query_tokens:
            posting_list = self.postings.get(tok)
            if not posting_list:
                continue
            idf = self.idf[tok]
            for doc_idx, tf in posting_list:
                dl = self.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (k1 + 1.0)) / denom

        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [doc_idx for doc_idx, _ in ranked[:top_k]]


_bm25_cache: tuple[list[dict], tuple[str, ...], _BM25Index] | None = None


def _get_bm25_index(chunks: list[dict]) -> _BM25Index:
    """Return a cached BM25 index for chunks, rebuilding if chunks changed."""
    global _bm25_cache
    texts = tuple(chunk.get("text", "") for chunk in chunks)
    if _bm25_cache is not None:
        cached_chunks, cached_texts, cached_index = _bm25_cache
        if cached_chunks is chunks and cached_texts == texts:
            return cached_index
    side = {i for i, chunk in enumerate(chunks) if is_side_agreement(chunk.get("source", ""))}
    bm25_index = _BM25Index(list(texts), uncounted=side)
    _bm25_cache = (chunks, texts, bm25_index)
    return bm25_index


MAX_SIDE_AGREEMENT_RESULTS = 3


def is_side_agreement(source: str) -> bool:
    """Whether a source is a memorandum (MOA) or letter of agreement (LOA) signed beside the 20th Main Agreement."""
    return source.lower().replace("_", " ").startswith(("bcgeu 20th moa ", "bcgeu 20th loa "))


def search_index(index: "faiss.IndexFlatIP", chunks: list[dict], query: str, top_k: int | None = None) -> list[dict]:
    if top_k is None:
        top_k = SIMILARITY_TOP_K
    
    # Reuse the batch-based search implementation with score weighting
    results = search_index_batch(index, chunks, [query], [top_k])
    return results[0] if results else []

def search_index_batch(index: "faiss.IndexFlatIP", chunks: list[dict], queries: list[str], top_ks: list[int]) -> list[list[dict]]:
    """
    Search multiple queries in a single embedding pass to reduce CPU overhead.
    Combines FAISS dense candidates and in-memory BM25 lexical candidates via
    reciprocal-rank fusion (RRF) before applying document-tier score boosting.

    Side agreements never take the place of another result: up to MAX_SIDE_AGREEMENT_RESULTS of
    those that rank among a query's top results come after them, in addition to its top_k.
    """
    import faiss
    
    if not queries:
        return []

    normalized_queries = [_normalize_query_aliases(q) for q in queries]

    # 1. Batch Embed (already optimized in SentenceTransformer)
    query_vecs = embed_texts(normalized_queries)
    faiss.normalize_L2(query_vecs)
    
    # 2. Determine a larger candidate pool size for RRF + tier re-ranking
    max_k = max(top_ks)
    side = {i for i, chunk in enumerate(chunks) if is_side_agreement(chunk.get("source", ""))}
    candidate_k = max(max_k * 3, 50)
    # Ensure candidate_k does not exceed total indexed chunks
    candidate_k = min(candidate_k, len(chunks))
    if candidate_k <= 0:
        return [[] for _ in queries]
    pool_k = min(candidate_k + len(side), len(chunks))

    def rank_candidates(found: list[int]) -> dict[int, int]:
        """Ranks as if there were no side agreements; each of those ranks level with the result below it."""
        ranks: dict[int, int] = {}
        rank = 1
        for idx in found:
            if rank > candidate_k:
                break
            if idx not in ranks:
                ranks[idx] = rank
                rank += idx not in side
        return ranks

    # 3. Batch Search (FAISS native multi-vector search + in-memory BM25)
    _scores, all_indices = index.search(query_vecs, pool_k)
    bm25_index = _get_bm25_index(chunks)
    
    results = []
    for i, indices in enumerate(all_indices):
        k = top_ks[i]
        faiss_ranks = rank_candidates([int(idx) for idx in indices if 0 <= idx < len(chunks)])
        bm25_ranks = rank_candidates(bm25_index.search(normalized_queries[i], pool_k))

        rrf_scores: dict[int, float] = {}
        for chunk_idx, r in faiss_ranks.items():
            rrf_scores[chunk_idx] = rrf_scores.get(chunk_idx, 0.0) + 1.0 / (_RRF_K + r)
        for chunk_idx, r in bm25_ranks.items():
            rrf_scores[chunk_idx] = rrf_scores.get(chunk_idx, 0.0) + 1.0 / (_RRF_K + r)

        header_ref_patterns = _extract_explicit_header_ref_patterns(normalized_queries[i])

        # Apply existing document-tier score boosting (plus defining-heading boost
        # when the query names an explicit Article/clause/MOU) to fused RRF scores
        candidates = []
        for chunk_idx, fused_score in rrf_scores.items():
            chunk = chunks[chunk_idx]
            weight = get_document_tier_weight(
                chunk.get("source", ""),
                chunk.get("path", "")
            )
            if header_ref_patterns and _header_matches_ref_patterns(
                chunk.get("header") or "", header_ref_patterns
            ):
                weight *= _HEADING_REF_BOOST
            candidates.append((chunk, fused_score * weight, chunk_idx))
        
        # Sort candidates by weighted score in descending order (tie-break by chunk index)
        candidates.sort(key=lambda item: (-item[1], item[2]))
        
        # Extract the top-k chunks
        others = [item for item in candidates if item[2] not in side][:k]
        lowest = others[-1][1] if len(others) == k and others else 0.0
        extra = [item for item in candidates if item[2] in side and item[1] > lowest] if k > 0 else []
        results.append([item[0] for item in others + extra[:MAX_SIDE_AGREEMENT_RESULTS]])
        
    return results

def _effective_embed_model() -> str:
    """Model name get_embed_model() loads, including an in-process env change."""
    return os.getenv("EMBED_MODEL", _DEFAULT_EMBED_MODEL)


def _index_config() -> dict[str, Any]:
    """Fingerprint of every input that changes chunk text or embedding vectors."""
    return {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embed_model": _effective_embed_model(),
        "max_embed_tokens": _effective_max_embed_tokens(),
        "embed_dim": EMBED_DIM,
        "tiering_version": "v2",
        "pipeline_version": CACHE_PIPELINE_VERSION,
    }


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(65536):
            hasher.update(block)
    return hasher.hexdigest()


def _page_map_sha256(rel_key: str) -> str | None:
    """Hash of the same-stem PDF that stamps page numbers onto this document.

    ``None`` means there is no same-stem page map. If that PDF exists and
    cannot be read, raise ``PageMapUnreadable``. Returning ``None`` for a
    read failure would select the no-page-map identity and reuse chunks
    stamped when the PDF was readable.
    """
    pdf_path = _same_stem_page_map_pdf(DATA_DIR / rel_key)
    if pdf_path is None:
        return None
    try:
        return _hash_file(pdf_path)
    except OSError as exc:
        raise PageMapUnreadable(pdf_path) from exc


def _cache_identity_payload(rel_key: str, content_hash: str) -> dict[str, Any]:
    """Inputs that change chunk text, page numbers, or embedding vectors.

    Page numbers are read from a same-stem PDF that may live outside the source
    tree (``public/docs``). That file is not part of ``content_hash``. Leaving it
    out of this payload reuses chunks after the PDF changes.

    Call this once per document operation and derive the identity and the
    header from the returned dict. Do not memoize it on ``rel_key`` alone:
    a later build in the same process may replace the PDF.
    """
    payload = {
        "path": rel_key,
        "content_hash": content_hash,
        "config": _index_config(),
    }
    page_map = _page_map_sha256(rel_key)
    if page_map is not None:
        payload["page_map_sha256"] = page_map
    return payload


def _digest_cache_payload(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _cache_identity(rel_key: str, content_hash: str) -> str:
    """Identity is path + file bytes + config + page-map PDF, not the file bytes alone."""
    return _digest_cache_payload(_cache_identity_payload(rel_key, content_hash))


def _embedding_cache_file(identity: str) -> Path:
    return CACHE_DIR / "embeddings" / f"{identity}.npy"


def _chunk_cache_file(identity: str) -> Path:
    return CACHE_DIR / "chunks" / f"{identity}.json"


def _manifest_file_entry(rel_key: str, content_hash: str) -> dict[str, str]:
    """Per-file manifest record. Cache paths are present only when both files exist."""
    identity = _cache_identity(rel_key, content_hash)
    entry = {"content_hash": content_hash}
    embeddings = _embedding_cache_file(identity)
    chunks = _chunk_cache_file(identity)
    if embeddings.is_file() and chunks.is_file():
        entry["embeddings"] = f"embeddings/{identity}.npy"
        entry["chunks"] = f"chunks/{identity}.json"
    return entry


def _cached_chunks_usable(chunks: Any, rel_key: str) -> bool:
    """Chunks must be the dicts the build and search paths read."""
    if not isinstance(chunks, list) or len(chunks) == 0:
        return False
    for item in chunks:
        if not isinstance(item, dict):
            return False
        if not isinstance(item.get("text"), str):
            return False
        if not isinstance(item.get("source"), str):
            return False
        if item.get("path") != rel_key:
            return False
    return True


def _load_document_cache(rel_key: str, content_hash: str) -> "tuple[np.ndarray, list[dict]] | None":
    """Load one document cache, or None when the identity or payload is unusable."""
    import numpy as np
    header = _cache_identity_payload(rel_key, content_hash)
    identity = _digest_cache_payload(header)
    npy_path = _embedding_cache_file(identity)
    json_path = _chunk_cache_file(identity)
    if not npy_path.is_file() or not json_path.is_file():
        return None
    try:
        vectors = np.load(npy_path, allow_pickle=False)
        with open(json_path, encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, ValueError, EOFError, json.JSONDecodeError) as e:
        logger.warning(f"[build] Ignoring unreadable cache for {rel_key}: {e}")
        return None
    if not isinstance(payload, dict) or any(payload.get(key) != header[key] for key in header):
        logger.warning(f"[build] Ignoring cache whose identity does not match {rel_key}")
        return None
    chunks = payload.get("chunks")
    if not _cached_chunks_usable(chunks, rel_key):
        logger.warning(f"[build] Ignoring cache with unusable chunks for {rel_key}")
        return None
    if getattr(vectors, "ndim", None) != 2 or vectors.shape != (len(chunks), EMBED_DIM):
        logger.warning(
            f"[build] Cache shape {getattr(vectors, 'shape', None)} does not match "
            f"{len(chunks)} chunks of dimension {EMBED_DIM} for {rel_key}"
        )
        return None
    return np.ascontiguousarray(vectors, dtype=np.float32), chunks


def _atomic_replace(dest: Path, suffix: str, write) -> None:
    """Write via a temp file in dest's directory, then os.replace into place."""
    import tempfile
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".cache-", suffix=suffix, dir=dest.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        write(tmp)
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _save_document_cache(
    rel_key: str,
    content_hash: str,
    vectors: "np.ndarray",
    chunks: list[dict],
) -> None:
    """Persist one document cache. A write error is logged with its traceback and the build continues."""
    import numpy as np
    header = _cache_identity_payload(rel_key, content_hash)
    identity = _digest_cache_payload(header)
    npy_path = _embedding_cache_file(identity)
    json_path = _chunk_cache_file(identity)
    payload = dict(header)
    payload["chunks"] = chunks

    def write_npy(tmp: Path) -> None:
        np.save(tmp, np.ascontiguousarray(vectors, dtype=np.float32))

    def write_json(tmp: Path) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    try:
        _atomic_replace(npy_path, ".npy", write_npy)
        _atomic_replace(json_path, ".json", write_json)
    except Exception as e:
        logger.exception(
            f"[build] Could not write document cache for {rel_key}: {type(e).__name__}: {e}"
        )


def _owned_cache_name(name: str, suffix: str) -> bool:
    """True for cache files this builder writes: 64-char hex sha256 plus suffix."""
    if not name.endswith(suffix):
        return False
    stem = name[: -len(suffix)]
    return len(stem) == 64 and all(char in "0123456789abcdef" for char in stem)


# Crash leftovers from mkstemp. Younger files may belong to a live build.
_CACHE_TEMP_MAX_AGE_SECONDS = 3 * 60 * 60


def _prune_unreferenced_document_caches(manifest: dict) -> None:
    """Delete embedding and chunk files the manifest no longer references."""
    referenced: set[str] = set()
    files = manifest.get("files")
    if isinstance(files, dict):
        for entry in files.values():
            if not isinstance(entry, dict):
                continue
            for key in ("embeddings", "chunks"):
                rel = entry.get(key)
                if isinstance(rel, str):
                    referenced.add(rel)
    for folder, suffix in (("embeddings", ".npy"), ("chunks", ".json")):
        directory = CACHE_DIR / folder
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            if not child.is_file():
                continue
            rel = f"{folder}/{child.name}"
            if rel in referenced:
                continue
            if child.name.startswith(".cache-"):
                try:
                    age = time.time() - child.stat().st_mtime
                except OSError as e:
                    logger.warning(f"[build] Could not stat cache temp {rel}: {e}")
                    continue
                if age < _CACHE_TEMP_MAX_AGE_SECONDS:
                    continue
                try:
                    child.unlink()
                except OSError as e:
                    logger.warning(f"[build] Could not remove stale cache temp {rel}: {e}")
                continue
            if not _owned_cache_name(child.name, suffix):
                continue
            try:
                child.unlink()
            except OSError as e:
                logger.warning(f"[build] Could not remove unreferenced cache {rel}: {e}")


def build_index_from_vectors(vectors: "np.ndarray") -> "faiss.IndexFlatIP":
    """L2-normalize stacked embeddings and build an inner-product FAISS index."""
    import faiss
    import numpy as np
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(matrix)
    return index


def build_index(chunks: list[dict]) -> "faiss.IndexFlatIP":
    import numpy as np
    texts = [c["text"] for c in chunks]
    logger.info(f"[index] Indexing {len(texts)} chunks (Batched for memory safety)...")
    
    # 2026-05-15: Optimization to prevent OOM on 2GB limits
    batch_size = 64
    all_vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        all_vectors.append(embed_texts(batch))
        if (i // batch_size) % 5 == 0:
            logger.info(f"[index] Progress: {min(i + batch_size, len(texts))}/{len(texts)} chunks embedded...")
            
    vectors = np.vstack(all_vectors)
    logger.info("[index] Embeddings complete. Normalizing...")
    return build_index_from_vectors(vectors)

def save_index(index: "faiss.IndexFlatIP", chunks: list[dict]) -> None:
    import faiss
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    logger.info(f"[index] Saved index to {INDEX_PATH}")

def _read_stored_manifest() -> dict | None:
    if not MANIFEST_PATH.exists():
        return None
    try:
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            loaded = json.load(f)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _manifest_for(file_hashes: dict[str, str]) -> dict[str, Any]:
    return {
        "config": _index_config(),
        "files": {
            rel_key: _manifest_file_entry(rel_key, digest)
            for rel_key, digest in file_hashes.items()
        },
    }


def _chunks_for_source(source_file: Path, strict: bool) -> list[dict]:
    if source_file.suffix.lower() == ".md":
        return load_md_chunks(source_file)
    if source_file.suffix.lower() == ".pdf":
        return load_pdf_chunks(source_file, strict=strict)
    return []


def build_index_from_sources(force: bool = False) -> tuple[Any, Any] | tuple[None, None]:
    """
    Main entry point for index creation.

    Unchanged documents reuse a per-document embedding and chunk cache when the
    source path, file bytes, index configuration, and same-stem page-map PDF
    still match. Only new or modified documents are encoded. manifest.json
    records each file hash and those cache paths.

    A missing same-stem PDF is not an error. A same-stem PDF that cannot be
    read or hashed raises ``PageMapUnreadable`` and stops the build. That
    document's cache is not loaded or saved.

    force=True skips the unchanged-manifest shortcut and the per-document cache,
    re-encodes every document, and rebuilds the FAISS index. It is not a
    partial rebuild.

    In container environments, this is typically called during the build stage.
    """
    import numpy as np

    all_files = _get_rag_source_files()
    if not all_files:
        logger.warning("[build] No source files found!")
        return None, None

    file_hashes: dict[str, str] = {}
    for source_file in all_files:
        # Use relative path to avoid clashes with duplicate names in subdirs
        rel_key = str(source_file.relative_to(DATA_DIR))
        file_hashes[rel_key] = _hash_file(source_file)

    stored_manifest = _read_stored_manifest()
    current_manifest = _manifest_for(file_hashes)
    if (
        not force
        and stored_manifest == current_manifest
        and INDEX_PATH.exists()
        and CHUNKS_PATH.exists()
    ):
        logger.info("[build] Smart Refresh: No changes detected in sources or config. Skipping build.")
        return load_precomputed_index()

    logger.info(f"[build] Change detected or forced rebuild. Indexing {len(all_files)} files...")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    strict = os.getenv("AGNAV_STRICT_BUILD", "false").lower() == "true"
    chunks: list[dict] = []
    vector_blocks: list[Any] = []
    failed_files: list[str] = []
    for source_file in all_files:
        rel_key = str(source_file.relative_to(DATA_DIR))
        digest = file_hashes[rel_key]
        cached = None if force else _load_document_cache(rel_key, digest)
        if cached is not None:
            doc_vectors, doc_chunks = cached
            logger.info(f"[build] Cache hit for {rel_key} ({len(doc_chunks)} chunks)")
            vector_blocks.append(doc_vectors)
            chunks.extend(doc_chunks)
            continue
        try:
            doc_chunks = _chunks_for_source(source_file, strict)
        except PageMapUnreadable:
            raise
        except Exception as e:
            logger.error(f"[build] ERROR: Failed to index {source_file.name}: {e}")
            failed_files.append(source_file.name)
            if strict:
                raise
            continue
        if not doc_chunks:
            continue
        logger.info(f"[build] Encoding {rel_key} ({len(doc_chunks)} chunks)")
        doc_vectors = embed_texts([c["text"] for c in doc_chunks])
        doc_vectors = np.ascontiguousarray(doc_vectors, dtype=np.float32)
        if doc_vectors.shape != (len(doc_chunks), EMBED_DIM):
            raise RuntimeError(
                f"Embedding shape {doc_vectors.shape} does not match "
                f"{len(doc_chunks)} chunks of dimension {EMBED_DIM} for {rel_key}"
            )
        _save_document_cache(rel_key, digest, doc_vectors, doc_chunks)
        vector_blocks.append(doc_vectors)
        chunks.extend(doc_chunks)

    # Save integrity report
    integrity_data = {
        "timestamp": time.time(),
        "failed_files": failed_files,
        "success_count": len(all_files) - len(failed_files),
        "total_count": len(all_files)
    }
    try:
        with open(INTEGRITY_PATH, "w") as f:
            json.dump(integrity_data, f, indent=2)
    except PermissionError as e:
        logger.warning(f"[build] Could not write integrity manifest: {e}")

    if failed_files and strict:
        raise FileIntegrityError(f"Build failed due to integrity errors in: {', '.join(failed_files)}")
    
    if not chunks:
        logger.error("[build] No chunks found in source files!")
        return None, None

    index = build_index_from_vectors(np.vstack(vector_blocks))
    save_index(index, chunks)
    # Cache files exist now, so manifest entries include their relative paths.
    current_manifest = _manifest_for(file_hashes)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(current_manifest, f, indent=2)
    _prune_unreferenced_document_caches(current_manifest)
    return index, chunks

def load_precomputed_index() -> tuple[Any, Any] | tuple[None, None]:
    # Security: proactively delete legacy .pkl file (RCE risk).
    legacy_pkl = CACHE_DIR / "chunks.pkl"
    if legacy_pkl.exists():
        legacy_pkl.unlink(missing_ok=True)
        logger.warning("[startup] Deleted legacy chunks.pkl (security).")

    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        return None, None
    logger.info(f"[startup] Loading pre-computed index from {INDEX_PATH}...")
    import faiss
    index = faiss.read_index(str(INDEX_PATH))
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    logger.info(f"[startup] Pre-computed index loaded — {index.ntotal} vectors, {len(chunks)} chunks.")
    return index, chunks

def get_integrity_report() -> dict:
    if INTEGRITY_PATH.exists():
        try:
            with open(INTEGRITY_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def _fetch_pdf_cache_if_missing() -> None:
    import urllib.request
    import urllib.error
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    if INDEX_PATH.exists() and CHUNKS_PATH.exists():
        return
    base = _GITHUB_RAW_BASE
    urls = {}
    if not INDEX_PATH.exists():
        urls[INDEX_PATH] = f"{base}/data/cache/index.faiss"
    if not CHUNKS_PATH.exists():
        urls[CHUNKS_PATH] = f"{base}/data/cache/chunks.json"
    for dest_path, url in urls.items():
        logger.info(f"[fetch] Downloading {dest_path.name} from {url}...")
        try:
            urllib.request.urlretrieve(url, dest_path)
            logger.info(f"[fetch] Saved {dest_path}")
        except (urllib.error.URLError, OSError) as e:
            # Fallback attempt from legacy path if remote repo still uses .pdf_cache
            if "/data/cache/" in url:
                legacy_url = url.replace("/data/cache/", "/.pdf_cache/")
                try:
                    urllib.request.urlretrieve(legacy_url, dest_path)
                    logger.info(f"[fetch] Saved {dest_path} from legacy URL")
                    continue
                except Exception:
                    pass
            logger.warning(f"[fetch] Warning: could not fetch {dest_path.name}: {e}. Will build index from source.")
