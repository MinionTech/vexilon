"""Invariant tests for the standalone demo's document registry and prompt prefix."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from documents import DATA_DIR, DOCUMENTS, build_system_prompt  # noqa: E402


@pytest.mark.parametrize("doc_name", list(DOCUMENTS))
def test_mode_switch_preserves_document_prefix(doc_name: str) -> None:
    entry = DOCUMENTS[doc_name]
    doc_text = (DATA_DIR / entry["path"]).read_text(encoding="utf-8")
    expected_prefix = f"=== DOCUMENT: {doc_name} ({entry['path']}) ===\n\n{doc_text}"

    qa_prompt = build_system_prompt(doc_name, mode="qa")
    grievance_prompt = build_system_prompt(doc_name, mode="grievance")

    assert qa_prompt.startswith(expected_prefix)
    assert grievance_prompt.startswith(expected_prefix)
    assert qa_prompt.endswith("=== INSTRUCTIONS ===\n\n" + qa_prompt.split("=== INSTRUCTIONS ===\n\n", 1)[1])


def test_unknown_mode_raises_value_error() -> None:
    first_doc = next(iter(DOCUMENTS))
    with pytest.raises(ValueError):
        build_system_prompt(first_doc, mode="invalid")


def test_unknown_doc_raises_key_error() -> None:
    with pytest.raises(KeyError):
        build_system_prompt("Does Not Exist", mode="qa")
