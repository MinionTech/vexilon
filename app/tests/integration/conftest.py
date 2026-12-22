"""Shared fixtures for retrieval integration tests over the real precomputed FAISS index."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import indexing


@pytest.fixture(scope="session")
def loaded_corpus():
    manifest = indexing._read_stored_manifest()
    if not manifest:
        pytest.fail("FAISS cache manifest.json is missing or unreadable")
    assert manifest.get("config") == indexing._index_config(), (
        "FAISS cache config is stale relative to current indexing configuration"
    )
    current_hashes = {
        str(f.relative_to(indexing.DATA_DIR)): indexing._hash_file(f)
        for f in indexing._get_rag_source_files()
    }
    stored_hashes = {
        k: v.get("content_hash") for k, v in manifest.get("files", {}).items()
    }
    assert stored_hashes == current_hashes, (
        "FAISS cache is stale relative to current source files in DATA_DIR"
    )

    index, chunks = indexing.load_precomputed_index()
    if index is None or not chunks:
        pytest.fail("Precomputed FAISS index and chunks must be available for retrieval eval")
    return index, chunks
