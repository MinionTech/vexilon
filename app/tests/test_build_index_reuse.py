"""scripts/build_index.py reuses an earlier build's work only for documents, code, packages and models that match."""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

import indexing

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_index.py"


@pytest.fixture
def build(tmp_path, monkeypatch):
    """Run the script on two documents in a fresh cache; return the texts it had to encode."""
    spec = importlib.util.spec_from_file_location("build_index_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    app, data, model = tmp_path / "app", tmp_path / "data", tmp_path / "model"
    for folder in (app, data, model):
        folder.mkdir()
    (app / "indexing.py").write_text("code 1")
    (app / "uv.lock").write_text("packages 1")
    (model / "weights").write_text("model 1")
    (data / "a.md").write_text("first")
    (data / "b.md").write_text("second")
    encoded: list[str] = []

    def embed(texts):
        encoded.extend(texts)
        rows = np.zeros((len(texts), indexing.EMBED_DIM), dtype=np.float32)
        rows[:, 0] = 1
        return rows

    monkeypatch.setattr(script, "APP_DIR", app)
    monkeypatch.setenv("EMBED_MODEL", str(model))
    monkeypatch.setattr(indexing, "_effective_max_embed_tokens", lambda: 512)
    monkeypatch.setattr(indexing, "DATA_DIR", data)
    monkeypatch.setattr(indexing, "embed_texts", embed)
    monkeypatch.setattr(
        indexing, "load_md_chunks", lambda path: [{"text": path.read_text(), "source": path.stem, "path": path.name}]
    )

    def run(name: str, saved: str, *args: str) -> list[str]:
        cache = tmp_path / name
        for attribute, file in {
            "CACHE_DIR": "", "PDF_CACHE_DIR": "", "INDEX_PATH": "index.faiss", "CHUNKS_PATH": "chunks.json",
            "MANIFEST_PATH": "manifest.json", "INTEGRITY_PATH": "integrity.json",
        }.items():
            monkeypatch.setattr(indexing, attribute, cache / file)
        encoded.clear()
        script.main(["--reuse-from", str(tmp_path / saved), *args])
        assert indexing.INDEX_PATH.is_file()
        return sorted(encoded)

    run.root = tmp_path
    assert run("previous", "missing") == ["first", "second"]
    return run


def test_unchanged_documents_are_not_encoded_again(build):
    assert build("next", "previous") == []


def test_a_changed_document_is_encoded_again(build):
    (build.root / "data" / "b.md").write_text("second, amended")
    assert build("next", "previous") == ["second, amended"]


@pytest.mark.parametrize("changed", ["app/indexing.py", "app/uv.lock", "model/weights"])
def test_changed_code_packages_or_model_redo_every_document(build, changed):
    (build.root / changed).write_text("2")
    assert build("next", "previous") == ["first", "second"]


def test_a_cache_without_a_key_is_ignored(build):
    (build.root / "previous" / "build_key").unlink()
    assert build("next", "previous") == ["first", "second"]


def test_a_forced_rebuild_encodes_every_document(build):
    assert build("next", "previous", "--rebuild-index") == ["first", "second"]


def test_a_model_that_is_not_a_folder_stops_the_build(build, monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    with pytest.raises(SystemExit, match="EMBED_MODEL"):
        build("next", "previous")


def test_download_timestamps_in_the_model_folder_do_not_matter(build):
    (build.root / "model" / ".cache").mkdir()
    (build.root / "model" / ".cache" / "weights.metadata").write_text("now")
    assert build("next", "previous") == []


def test_a_rerun_in_the_same_cache_does_not_keep_work_from_other_code(build):
    (build.root / "app" / "indexing.py").write_text("code 2")
    assert build("previous", "missing") == ["first", "second"]


def test_a_cache_without_its_folders_is_ignored(build):
    shutil.rmtree(build.root / "previous" / "chunks")
    assert build("next", "previous") == ["first", "second"]


def test_a_failed_build_leaves_no_key(build, monkeypatch):
    (build.root / "app" / "indexing.py").write_text("code 2")
    monkeypatch.setattr(indexing, "save_index", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        build("previous", "missing")
    assert not (build.root / "previous" / "build_key").exists()
