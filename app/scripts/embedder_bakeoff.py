"""Retrieval-only embedding model bake-off (#985).

Scores candidate embedders on the same frozen chunk set, through the app's own
hybrid search (FAISS + BM25 + RRF + tier boosts), with no answer model involved,
so results are deterministic and comparable run to run.

For each candidate it reports:
  - paraphrase provision recall (#973 oracles) at PROD_TOP_K and wider k
  - golden-question top-5 / top-10 hit rate (#801)
  - the same paraphrase recall with BM25 disabled ("dense-only"; tier and heading boosts
    still apply), to isolate the embedder from keyword matching
  - corpus embed time and per-text query embedding time on CPU
  - the rank of each s52 oracle for every s52 phrasing, plus what outranks it (up to 10 chunks)

Chunks come from the image's precomputed index, which was cut with the current
embedder's tokenizer. Holding them fixed means only the vectors change.

Usage (inside the builder image, network on so candidates can download):
    python scripts/embedder_bakeoff.py [--only NAME ...] [--ablate] [--cache-dir DIR]
        [--out reports/embedder_bakeoff.json]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_APP))
sys.path.insert(0, str(_APP / "tests"))

import numpy as np  # noqa: E402

import indexing  # noqa: E402
from retrieval_eval import (  # noqa: E402
    chunk_matches,
    evaluate_retrieval,
    evaluate_variant_retrieval,
    expand_retrieval_cases,
    oracle_matches_chunk,
)
from services import llm  # noqa: E402

INTEGRATION = _APP / "tests" / "integration"
_BGE_QUERY = "Represent this sentence for searching relevant passages: "
_QWEN_TASK = (
    "Given a question about a collective agreement or employment law, "
    "retrieve the provision that governs it"
)

# Every candidate is open-weight and loads without trust_remote_code. Modern models
# get the query/document prompts their model cards specify: an unprompted one loses
# to bge-small on a technicality, which would make the comparison useless.
# Prompt-effect controls (compare each only with its prompted twin, never rank them):
#   - the plain bge rows. "bge-small (current)" is also the production setup; the
#     bge card makes the query instruction optional, and each has a "+query-instr" twin.
#   - "Qwen3-Embedding-0.6B (no-instr control)", the same Qwen3 model without its prompt.
CANDIDATES: dict[str, dict[str, Any]] = {
    "bge-small (current)": {"id": "BAAI/bge-small-en-v1.5"},
    "bge-small +query-instr": {"id": "BAAI/bge-small-en-v1.5", "query_prompt": _BGE_QUERY},
    "bge-base": {"id": "BAAI/bge-base-en-v1.5"},
    "bge-base +query-instr": {"id": "BAAI/bge-base-en-v1.5", "query_prompt": _BGE_QUERY},
    "bge-large": {"id": "BAAI/bge-large-en-v1.5"},
    "bge-large +query-instr": {"id": "BAAI/bge-large-en-v1.5", "query_prompt": _BGE_QUERY},
    "mxbai-embed-large-v1": {"id": "mixedbread-ai/mxbai-embed-large-v1", "query_prompt": _BGE_QUERY},
    "Qwen3-Embedding-0.6B (no-instr control)": {"id": "Qwen/Qwen3-Embedding-0.6B"},
    "arctic-embed-l-v2.0": {"id": "Snowflake/snowflake-arctic-embed-l-v2.0", "query_prompt": "query: "},
    "embeddinggemma-300m": {
        "id": "google/embeddinggemma-300m",
        "query_prompt": "task: search result | query: ",
        "doc_prompt": "title: none | text: ",
    },
    "bge-m3 (dense)": {"id": "BAAI/bge-m3"},
    "Qwen3-Embedding-0.6B": {
        "id": "Qwen/Qwen3-Embedding-0.6B",
        "query_prompt": f"Instruct: {_QWEN_TASK}\nQuery:",
    },
}

_MAX_SEQ = 1024  # chunks are <=512 bge tokens; leave room for other tokenizers
# Always includes PROD_TOP_K, so the summary row exists whatever PROD_TOP_K is.
# 40 matches the fused candidate depth the #985 brief asks about.
_WIDE_KS = tuple(sorted({llm.PROD_TOP_K, 10, 20, 40}))
_FOCUS_PROMPT = "s52_relocation_remote_location_article_29"


_CACHE_DIR: Path | None = None


def _cache_path(spec: dict[str, Any], texts: list[str]) -> Path | None:
    """Vectors depend on the model, its document prompt, the truncation limit and the exact chunk texts."""
    if _CACHE_DIR is None:
        return None
    h = hashlib.sha256()
    # \0 separates every field, so no two specs can hash the same concatenation.
    for field in (spec["id"], f"max_seq={_MAX_SEQ}", spec.get("doc_prompt") or ""):
        h.update(field.encode())
        h.update(b"\0")
    for t in texts:
        h.update(t.encode())
        h.update(b"\0")
    return _CACHE_DIR / f"{h.hexdigest()[:24]}.npy"


def _corpus_vectors(name: str, model, spec: dict[str, Any], texts: list[str]) -> tuple[np.ndarray, float | None]:
    """Corpus vectors from cache, or embedded now. Embed time is None when served from cache.

    Writes go to a temporary file and are renamed into place, so an interrupted run
    never leaves a truncated cache behind; an unreadable cache is recomputed.
    """
    cached = _cache_path(spec, texts)
    if cached and cached.exists():
        try:
            vecs = np.load(cached)
            if vecs.shape[0] == len(texts):
                print(f"[bakeoff]   {name}: corpus vectors from cache {cached.name}", flush=True)
                return vecs, None
            print(
                f"[bakeoff]   {name}: cache {cached.name} has {vecs.shape[0]} rows, expected {len(texts)}; recomputing",
                flush=True,
            )
        except (OSError, ValueError, EOFError) as exc:  # EOFError: zero-byte file
            print(f"[bakeoff]   {name}: unreadable cache {cached.name} ({exc}); recomputing", flush=True)
    vecs, embed_s = _embed_corpus(name, model, spec, texts)
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(f".{os.getpid()}.tmp.npy")  # unique per writer
        try:
            np.save(tmp, vecs)
            os.replace(tmp, cached)
        finally:
            tmp.unlink(missing_ok=True)  # no-op after a successful replace
    return vecs, embed_s


def _golden_eval(questions, search_fn) -> tuple[dict[str, Any], list[str]]:
    """evaluate_retrieval plus the ids of golden questions with no top-5 hit.

    evaluate_retrieval lists only top-10 misses; the ablation reports top-5, so the
    ids that explain a lower golden@5 are taken from the same searches.
    """
    seen: dict[str, list[dict]] = {}

    def recording(query: str, k: int) -> list[dict]:
        seen[query] = search_fn(query, k)
        return seen[query]

    report = evaluate_retrieval(questions, recording)
    misses = [
        q["id"]
        for q in questions
        if not any(chunk_matches(c, q["expected_source"], q["expected_terms"]) for c in seen[q["query"]][:5])
    ]
    return report, misses


def _recording_retrieve(retrieve, sizes: list[int]):
    """Wrap retrieve() to record each context's word count while it is evaluated."""

    def wrapped(query: str) -> list[dict]:
        context = retrieve(query)
        sizes.append(sum(len(c.get("text", "").split()) for c in context))
        return context

    return wrapped


# Ablation grid (#985 follow-up): the fusion and boost knobs the live search uses.
# Each is a module global read at call time, so patching it here changes nothing
# outside this process. The tier boosts are the exception: they are read inside the
# lru_cached get_document_tier_weight, so every grid cell must clear that cache.
_ABLATE_RRF_K = (3, 20, 60)
_ABLATE_TOP_K = (5, 10, 15)
_ABLATE_TIERS = (True, False)
_ABLATE_HEADING = (True, False)


def run_ablation(name: str, spec: dict[str, Any], chunks, prompts, golden, rows: list[dict[str, Any]]) -> None:
    """Append one row per grid cell to rows as it is scored, so a later failure keeps earlier rows."""
    import faiss

    model = _load_encoder(spec)
    vecs, _ = _corpus_vectors(name, model, spec, [c["text"] for c in chunks])
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    saved = {
        "embed_texts": indexing.embed_texts,
        "_RRF_K": indexing._RRF_K,
        "TIER1_BOOST": indexing.TIER1_BOOST,
        "TIER3_BOOST": indexing.TIER3_BOOST,
        "_HEADING_REF_BOOST": indexing._HEADING_REF_BOOST,
    }
    query_cache: dict[str, np.ndarray] = {}

    def query_encoder(batch: list[str]) -> np.ndarray:
        missing = [t for t in batch if t not in query_cache]
        if missing:
            for t, v in zip(missing, _encode(model, missing, spec.get("query_prompt"))):
                query_cache[t] = v
        return np.stack([query_cache[t] for t in batch])

    indexing.embed_texts = query_encoder
    try:
        for rrf_k in _ABLATE_RRF_K:
            for tiers in _ABLATE_TIERS:
                for heading in _ABLATE_HEADING:
                    indexing._RRF_K = rrf_k
                    indexing.TIER1_BOOST = saved["TIER1_BOOST"] if tiers else 1.0
                    indexing.TIER3_BOOST = saved["TIER3_BOOST"] if tiers else 1.0
                    indexing._HEADING_REF_BOOST = saved["_HEADING_REF_BOOST"] if heading else 1.0
                    # get_document_tier_weight is lru_cached: without this the tier patch is ignored
                    indexing.get_document_tier_weight.cache_clear()
                    golden_report, golden_misses = _golden_eval(
                        golden["questions"], lambda q, k: indexing.search_index(index, chunks, q, top_k=k)
                    )
                    for top_k in _ABLATE_TOP_K:
                        sizes: list[int] = []
                        rep = evaluate_variant_retrieval(
                            prompts, _recording_retrieve(_retrieve_fn(index, chunks, top_k), sizes)
                        )
                        row = {
                            "model": name,
                            "rrf_k": rrf_k,
                            "tiers": tiers,
                            "heading_boost": heading,
                            "top_k": top_k,
                            "recall": round(rep["recall"], 6),
                            "original_recall": round(rep["original_recall"], 6),
                            "variant_recall": round(rep["variant_recall"], 6),
                            "golden_top5": round(golden_report["top5_hit_rate"], 6),
                            "golden_top5_misses": golden_misses,
                            "context_words": round(float(np.mean(sizes))) if sizes else 0,
                            "misses": [f"{m['prompt_id']} v{m['variant']} {m['missing']}" for m in rep["misses"]],
                        }
                        rows.append(row)
                        print(
                            f"[ablate] {name} rrf_k={rrf_k} tiers={'on' if tiers else 'off'} "
                            f"heading={'on' if heading else 'off'} top_k={top_k}: recall={row['recall']:.1%} "
                            f"(orig {row['original_recall']:.1%}, para {row['variant_recall']:.1%}) "
                            f"golden@5={row['golden_top5']:.1%} ctx={row['context_words']}w",
                            flush=True,
                        )
    finally:
        for attr, value in saved.items():
            setattr(indexing, attr, value)
        indexing.get_document_tier_weight.cache_clear()


class _NoBM25:
    def search(self, query: str, top_k: int) -> list[int]:
        return []


def _load_encoder(spec: dict[str, Any]):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(spec["id"], device="cpu")
    # Qwen3 ships bf16 and mxbai fp16 weights; half-precision matmuls on CPUs without
    # native support are much slower than fp32 (Qwen3's corpus embed went from an
    # estimated 4h+ to about 70 minutes). The Space is CPU-only.
    model = model.float()
    model.max_seq_length = min(_MAX_SEQ, model.max_seq_length or _MAX_SEQ)
    return model


def _encode(model, texts: list[str], prompt: str | None) -> np.ndarray:
    kwargs: dict[str, Any] = {"show_progress_bar": False, "convert_to_numpy": True, "batch_size": 16}
    if prompt:
        kwargs["prompt"] = prompt
    return model.encode(texts, **kwargs).astype(np.float32)


def _retrieve_fn(index, chunks, top_k: int):
    def retrieve(query: str) -> list[dict]:
        queries = llm.split_retrieval_queries(query) or [query]
        return llm.assemble_rag_snippets(queries, index, chunks, indexing.search_index_batch, top_k)

    return retrieve


def _chunk_label(chunk: dict) -> str:
    return f"{chunk.get('source', '')} | {chunk.get('header') or ''}"[:110]


def _focus_ranks(index, chunks, prompts) -> list[dict[str, Any]]:
    """Rank of every s52 oracle in the fused list (top 40) for every s52 phrasing.

    Uses the prompt's full oracle list, not the subset each variant is scored on,
    so a provision's rank shows even for phrasings that don't require it.

    The top-40 rank is a single-query search over a larger candidate pool than the
    live one, so it is a diagnostic, not a PROD verdict. in_prod_context records
    whether each oracle is in the excerpts the live path assembles at PROD_TOP_K
    (sub-query split and merge included), the same path recall@k scores.
    """
    focus = next((p for p in prompts if p["id"] == _FOCUS_PROMPT), None)
    all_oracles = (focus or {}).get("retrieval_oracles") or []
    if not all_oracles:
        # The s52 ranks are the main evidence this harness exists for: fail, don't go quiet.
        raise RuntimeError(f"focus prompt {_FOCUS_PROMPT!r} is missing or has no retrieval_oracles")
    rows = []
    for case in expand_retrieval_cases(prompts):
        if case["prompt_id"] != _FOCUS_PROMPT:
            continue
        ranked = indexing.search_index(index, chunks, case["query"], top_k=40)
        prod = _retrieve_fn(index, chunks, llm.PROD_TOP_K)(case["query"])
        ranks, outranked_by, in_prod = {}, {}, {}
        for oracle in all_oracles:
            pos = next((i + 1 for i, c in enumerate(ranked) if oracle_matches_chunk(c, oracle)), None)
            ranks[oracle["label"]] = pos
            above = ranked[: (pos - 1) if pos else len(ranked)][:10]
            outranked_by[oracle["label"]] = [_chunk_label(c) for c in above]
            in_prod[oracle["label"]] = any(oracle_matches_chunk(c, oracle) for c in prod)
        rows.append(
            {
                "variant": case["variant"],
                "ranks": ranks,
                "in_prod_context": in_prod,
                # Chunks ranked above each oracle (first 10; all of the top 10 if it is absent).
                "outranked_by": outranked_by,
            }
        )
    return rows


def run_candidate(name: str, spec: dict[str, Any], chunks: list[dict], prompts, golden) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = _load_encoder(spec)
    load_s = time.perf_counter() - t0

    vecs, embed_s = _corpus_vectors(name, model, spec, [c["text"] for c in chunks])
    return _score_candidate(name, spec, model, vecs, chunks, prompts, golden, load_s, embed_s)


def _embed_corpus(name: str, model, spec: dict[str, Any], texts: list[str]) -> tuple[np.ndarray, float]:
    parts, step = [], 128
    t0 = time.perf_counter()
    for start in range(0, len(texts), step):
        parts.append(_encode(model, texts[start:start + step], spec.get("doc_prompt")))
        done = min(start + step, len(texts))
        elapsed = time.perf_counter() - t0
        print(f"[bakeoff]   {name}: {done}/{len(texts)} chunks, eta {elapsed / done * (len(texts) - done) / 60:.1f} min", flush=True)
    return np.vstack(parts), time.perf_counter() - t0


def _score_candidate(name, spec, model, vecs, chunks, prompts, golden, load_s, embed_s) -> dict[str, Any]:
    import faiss

    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    # Per-text query *embedding* time, measured on cache misses only. It excludes
    # FAISS/BM25 search and snippet assembly, which are the same for every model.
    query_time = {"seconds": 0.0, "texts": 0}
    query_cache: dict[str, np.ndarray] = {}

    def query_encoder(texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in query_cache]
        if missing:
            t0 = time.perf_counter()
            for t, v in zip(missing, _encode(model, missing, spec.get("query_prompt"))):
                query_cache[t] = v
            query_time["seconds"] += time.perf_counter() - t0
            query_time["texts"] += len(missing)
        return np.stack([query_cache[t] for t in texts])

    original_embed = indexing.embed_texts
    original_bm25 = indexing._get_bm25_index
    indexing.embed_texts = query_encoder
    try:
        recall = {
            k: evaluate_variant_retrieval(prompts, _retrieve_fn(index, chunks, k)) for k in _WIDE_KS
        }
        golden_report = evaluate_retrieval(
            golden["questions"],
            lambda q, k: indexing.search_index(index, chunks, q, top_k=k),
        )
        focus = _focus_ranks(index, chunks, prompts)
        indexing._get_bm25_index = lambda _chunks: _NoBM25()
        dense = evaluate_variant_retrieval(prompts, _retrieve_fn(index, chunks, llm.PROD_TOP_K))
    finally:
        indexing.embed_texts = original_embed
        indexing._get_bm25_index = original_bm25

    prod = recall[llm.PROD_TOP_K]
    return {
        "name": name,
        "model": spec["id"],
        "dim": int(vecs.shape[1]),
        "load_s": round(load_s, 1),
        # None means the vectors came from cache, so this run did not measure it.
        "corpus_embed_s": round(embed_s, 1) if embed_s is not None else None,
        "query_embed_ms_per_text": (
            round(1000 * query_time["seconds"] / query_time["texts"], 1) if query_time["texts"] else None
        ),
        "checks": prod["checks"],
        # 6 decimals: rounding to 4 first made 28/34 (82.35%) print as 82.3%.
        "recall": {str(k): round(r["recall"], 6) for k, r in recall.items()},
        "original_recall": round(prod["original_recall"], 6),
        "variant_recall": round(prod["variant_recall"], 6),
        "dense_only_recall": round(dense["recall"], 6),
        "dense_only_variant_recall": round(dense["variant_recall"], 6),
        "golden_top5": round(golden_report["top5_hit_rate"], 6),
        "golden_top10": round(golden_report["top10_hit_rate"], 6),
        "by_provision": prod["by_provision"],
        "misses": [{k: m[k] for k in ("prompt_id", "variant", "missing")} for m in prod["misses"]],
        "s52_ranks": focus,
    }


def _writable_dir(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".write-probe-{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="candidate names to run (default: all)")
    parser.add_argument("--out", default="reports/embedder_bakeoff.json")
    parser.add_argument(
        "--cache-dir",
        help="directory for corpus vectors, reused across runs. Keyed by model id, prompt, truncation and "
        "chunk text, not model revision: clear it after a model update",
    )
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="score RRF k, top_k, tier and heading boost combinations instead of the model comparison",
    )
    args = parser.parse_args()
    global _CACHE_DIR
    _CACHE_DIR = Path(args.cache_dir) if args.cache_dir else None
    out = Path(args.out)
    if out.is_dir():
        print(f"--out {out} is a directory, not a file", file=sys.stderr)
        return 2
    # Find an unusable output or cache directory now, not after the first corpus embed.
    for flag, directory in (("--out", out.parent), ("--cache-dir", _CACHE_DIR)):
        if directory is not None and not _writable_dir(directory):
            print(f"{flag} directory {directory} is not writable", file=sys.stderr)
            return 2
    try:
        if out.exists():
            with out.open("a", encoding="utf-8"):  # an existing file must be writable
                pass
    except OSError as exc:
        print(f"--out {out} is not a writable file: {exc}", file=sys.stderr)
        return 2

    _, chunks = indexing.load_precomputed_index()
    if not chunks:
        print("No precomputed chunks: build the image so the FAISS cache exists", file=sys.stderr)
        return 2
    prompts = json.loads((INTEGRATION / "suitability_prompts.json").read_text(encoding="utf-8"))["prompts"]
    golden = json.loads((INTEGRATION / "golden_questions.json").read_text(encoding="utf-8"))
    print(f"[bakeoff] chunks={len(chunks)} golden={len(golden['questions'])} PROD_TOP_K={llm.PROD_TOP_K}", flush=True)
    # The comparison reports s52 ranks for every candidate: check the fixture before
    # any model loads, not after hours of embedding. The ablation does not use it.
    if not args.ablate and not any(
        p["id"] == _FOCUS_PROMPT and (p.get("retrieval_oracles") or []) for p in prompts
    ):
        print(f"Focus prompt {_FOCUS_PROMPT!r} is missing or has no retrieval_oracles", file=sys.stderr)
        return 2

    if args.only is not None and not args.only:
        parser.error("--only needs at least one candidate name")
    names = list(dict.fromkeys(args.only)) if args.only is not None else list(CANDIDATES)
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown:
        print(f"Unknown candidates: {unknown}", file=sys.stderr)
        return 2

    results, failures = [], {}
    if args.ablate:
        rows = []
        for name in names:
            print(f"[ablate] {name} ...", flush=True)
            try:
                run_ablation(name, CANDIDATES[name], chunks, prompts, golden, rows)
            except Exception as exc:  # record and continue, as the comparison loop does
                traceback.print_exc()  # a harness bug must not look like a download failure
                failures[name] = f"{type(exc).__name__}: {exc}"[:300]
                print(f"[ablate] {name} FAILED: {failures[name]}", flush=True)
            out.write_text(json.dumps({"ablation": rows, "failures": failures}, indent=2), encoding="utf-8")
        print(f"[ablate] wrote {out}", flush=True)
        return 1 if failures or not rows else 0

    for name in names:
        print(f"[bakeoff] {name} ...", flush=True)
        try:
            r = run_candidate(name, CANDIDATES[name], chunks, prompts, golden)
        except Exception as exc:  # report and continue: one gated or broken model must not hide the rest
            traceback.print_exc()
            failures[name] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"[bakeoff] {name} FAILED: {failures[name]}", flush=True)
        else:
            results.append(r)
            print(
                f"[bakeoff] {name}: recall@{llm.PROD_TOP_K}={r['recall'][str(llm.PROD_TOP_K)]:.1%} "
                f"(orig {r['original_recall']:.1%}, para {r['variant_recall']:.1%}) "
                f"@10={r['recall']['10']:.1%} @20={r['recall']['20']:.1%} dense-only={r['dense_only_recall']:.1%} "
                f"golden@5={r['golden_top5']:.1%} "
                f"embed={'cached' if r['corpus_embed_s'] is None else str(r['corpus_embed_s']) + 's'} "
                f"query-embed={r['query_embed_ms_per_text']}ms/text",
                flush=True,
            )
        # Written after failures too, so a later crash still leaves them on disk.
        out.write_text(json.dumps({"results": results, "failures": failures}, indent=2), encoding="utf-8")

    print(f"[bakeoff] wrote {out}", flush=True)
    return 1 if failures or not results else 0


if __name__ == "__main__":
    sys.exit(main())
