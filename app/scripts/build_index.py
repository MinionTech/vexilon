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


def build_key() -> str:
    """Hash of everything besides the documents that decides the result: code, packages and model.

    indexing.py already checks each document and the index settings.
    """
    model = Path(indexing._effective_embed_model())
    files = [APP_DIR / "indexing.py", APP_DIR / "uv.lock"]
    # .cache holds download timestamps.
    files += sorted(p for p in model.rglob("*") if p.is_file() and ".cache" not in p.relative_to(model).parts)
    hasher = hashlib.sha256()
    for path in files:
        hasher.update(f"{path.name}:{indexing._hash_file(path)}\n".encode())
    return hasher.hexdigest()


def reuse_saved_work(saved: Path, key: str) -> bool:
    """Copy the per-document work in ``saved``, unless other code, packages or model made it."""
    key_file = saved / KEY_FILE
    if not key_file.is_file() or key_file.read_text().strip() != key:
        print(f"[build_index] Nothing to reuse in {saved}.")
        return False
    for folder in ("embeddings", "chunks"):
        shutil.copytree(saved / folder, indexing.CACHE_DIR / folder, dirs_exist_ok=True)
    print(f"[build_index] Reusing unchanged documents from {saved}.")
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-index", action="store_true", help="redo every document")
    parser.add_argument("--reuse-from", type=Path, nargs="*", default=[], help="caches of earlier builds; the first usable one wins")
    args = parser.parse_args(argv)
    # Ensure logs from indexing.py are visible (Issue #196)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    print(f"[build_index] Starting standalone index build (force={args.rebuild_index})...")
    if args.reuse_from:
        key = build_key()
        any(reuse_saved_work(saved, key) for saved in args.reuse_from)
        indexing.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (indexing.CACHE_DIR / KEY_FILE).write_text(key)
    indexing.build_index_from_sources(force=args.rebuild_index)
    print("[build_index] Finished.")


if __name__ == "__main__":
    main()
