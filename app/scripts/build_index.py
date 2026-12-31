#!/usr/bin/env python3
"""Build the search index, reusing the work an earlier build saved for unchanged documents."""

import argparse
import hashlib
import logging
import shutil
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
# Add project root to sys.path to import from agnav/
sys.path.append(str(APP_DIR))

import indexing  # noqa: E402

KEY_FILE = "build_key"
FOLDERS = ("embeddings", "chunks")


def build_key() -> str:
    """Hash of everything besides the documents that decides the result: code, packages and model.

    indexing.py already checks each document and the index settings.
    """
    model = Path(indexing._effective_embed_model())
    if not model.is_dir():
        raise SystemExit(f"[build_index] --reuse-from needs the model in a folder, but EMBED_MODEL is {model}")
    files = [APP_DIR / "indexing.py", APP_DIR / "uv.lock"]
    # .cache holds download timestamps.
    files += sorted(p for p in model.rglob("*") if p.is_file() and ".cache" not in p.relative_to(model).parts)
    hasher = hashlib.sha256()
    for path in files:
        hasher.update(f"{path}:{indexing._hash_file(path)}\n".encode())
    return hasher.hexdigest()


def usable(saved: Path, key: str) -> bool:
    """Whether the same code, packages and model made the work in ``saved``."""
    key_file = saved / KEY_FILE
    return key_file.is_file() and key_file.read_text().strip() == key and all((saved / f).is_dir() for f in FOLDERS)


def discard_unusable_work(key: str) -> None:
    """Remove what an earlier run left in the cache if it no longer matches."""
    if not usable(indexing.CACHE_DIR, key):
        (indexing.CACHE_DIR / KEY_FILE).unlink(missing_ok=True)
        indexing.MANIFEST_PATH.unlink(missing_ok=True)
        for folder in FOLDERS:
            shutil.rmtree(indexing.CACHE_DIR / folder, ignore_errors=True)


def reuse_saved_work(saved: Path, key: str) -> None:
    """Copy the per-document work in ``saved`` if it is usable."""
    if not usable(saved, key):
        print(f"[build_index] Nothing to reuse in {saved}.")
        return
    for folder in FOLDERS:
        shutil.copytree(saved / folder, indexing.CACHE_DIR / folder, dirs_exist_ok=True)
    print(f"[build_index] Reusing unchanged documents from {saved}.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-index", action="store_true", help="redo every document")
    parser.add_argument("--reuse-from", type=Path, help="cache of an earlier build")
    args = parser.parse_args(argv)
    # Ensure logs from indexing.py are visible (Issue #196)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    print(f"[build_index] Starting standalone index build (force={args.rebuild_index})...")
    if args.reuse_from:
        key = build_key()
        discard_unusable_work(key)
        if not args.rebuild_index:
            reuse_saved_work(args.reuse_from, key)
    indexing.build_index_from_sources(force=args.rebuild_index)
    if args.reuse_from:
        (indexing.CACHE_DIR / KEY_FILE).write_text(key)
    print("[build_index] Finished.")


if __name__ == "__main__":
    main()
