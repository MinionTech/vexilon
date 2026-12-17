"""Unit tests for .github/scripts/classify_pr_change.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / ".github" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import classify_pr_change as cpc  # noqa: E402


def test_docs_pr_is_auto_merge_eligible() -> None:
    result = cpc.classify_pr(
        changed_files=["README.md", "docs/guide.md"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=12, total_deletions=2),
    )
    assert result.change_class == "docs"
    assert result.auto_merge_eligible is True
    assert result.reasons == []


def test_tests_pr_is_auto_merge_eligible() -> None:
    result = cpc.classify_pr(
        changed_files=["app/tests/test_search.py", "tests/deploy_integrity/test_x.py"],
        deleted_files=[],
        numstat=cpc.DiffStats(
            total_additions=30,
            total_deletions=2,
            test_additions=30,
            test_deletions=2,
        ),
    )
    assert result.change_class == "tests"
    assert result.auto_merge_eligible is True


def test_patch_deps_pr_is_auto_merge_eligible() -> None:
    result = cpc.classify_pr(
        changed_files=["app/pyproject.toml", "app/uv.lock"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=10, total_deletions=10),
        pr_title="chore(deps): update dependency ruff to v0.9.1",
        head_ref="renovate/ruff-0.x",
    )
    assert result.change_class == "patch-deps"
    assert result.auto_merge_eligible is True


def test_major_deps_pr_is_human_gated() -> None:
    result = cpc.classify_pr(
        changed_files=["app/pyproject.toml", "app/uv.lock"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=10, total_deletions=10),
        pr_title="chore(deps): update major dependency fastapi to v1.0.0",
        head_ref="renovate/major-fastapi",
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert "human-gated:major-or-manual-deps" in result.reasons


def test_manual_deps_pr_is_human_gated() -> None:
    result = cpc.classify_pr(
        changed_files=["app/pyproject.toml", "app/uv.lock"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=5, total_deletions=1),
        pr_title="feat: add new dependency",
        head_ref="feat/add-dep",
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert "human-gated:major-or-manual-deps" in result.reasons


def test_renovate_config_is_human_gated() -> None:
    result = cpc.classify_pr(
        changed_files=[".github/renovate.json"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=2, total_deletions=1),
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert any(r.startswith("human-gated:renovate-config") for r in result.reasons)


def test_small_fix_pr_is_auto_merge_eligible() -> None:
    result = cpc.classify_pr(
        changed_files=["app/services/search.py", "app/tests/test_search.py"],
        deleted_files=[],
        numstat=cpc.DiffStats(
            total_additions=20,
            total_deletions=5,
            test_additions=12,
            test_deletions=0,
        ),
    )
    assert result.change_class == "small-fix"
    assert result.auto_merge_eligible is True


def test_large_pr_is_human_gated() -> None:
    result = cpc.classify_pr(
        changed_files=["app/services/a.py"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=200, total_deletions=10),
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert any(r.startswith("human-gated:size-or-scope") for r in result.reasons)


def test_workflow_pr_is_human_gated() -> None:
    result = cpc.classify_pr(
        changed_files=[".github/workflows/pr.yml"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=5, total_deletions=1),
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert any(r.startswith("human-gated:workflow") for r in result.reasons)


def test_data_pr_is_human_gated() -> None:
    result = cpc.classify_pr(
        changed_files=["app/data/sources.yaml"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=4, total_deletions=0),
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert any(r.startswith("human-gated:data") for r in result.reasons)


def test_file_deletion_tripwire_blocks_docs_pr() -> None:
    result = cpc.classify_pr(
        changed_files=["README.md", "docs/old.md"],
        deleted_files=["docs/old.md"],
        numstat=cpc.DiffStats(total_additions=20, total_deletions=5),
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert any(r.startswith("tripwire:file-deletion") for r in result.reasons)


def test_net_negative_diff_tripwire_blocks_auto_merge() -> None:
    result = cpc.classify_pr(
        changed_files=["app/main.py"],
        deleted_files=[],
        numstat=cpc.DiffStats(total_additions=2, total_deletions=15),
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert any(r.startswith("tripwire:net-negative-diff") for r in result.reasons)


def test_test_deletion_tripwire_blocks_auto_merge() -> None:
    result = cpc.classify_pr(
        changed_files=["app/tests/test_main.py"],
        deleted_files=[],
        numstat=cpc.DiffStats(
            total_additions=10,
            total_deletions=8,
            test_additions=2,
            test_deletions=8,
        ),
    )
    assert result.change_class == "human-gated"
    assert result.auto_merge_eligible is False
    assert any(r.startswith("tripwire:test-deletion") for r in result.reasons)


def test_parse_git_diff_outputs() -> None:
    name_status = (
        "M\tapp/main.py\n"
        "D\tapp/old.py\n"
        "R100\t.github/workflows/pr.yml\tdocs/old.md\n"
        "R100\tapp/tests/test_a.py\tapp/old_test.py\n"
    )
    changed, deleted = cpc.parse_git_diff_name_status(name_status)
    assert changed == [
        "app/main.py",
        "app/old.py",
        ".github/workflows/pr.yml",
        "docs/old.md",
        "app/tests/test_a.py",
        "app/old_test.py",
    ]
    assert deleted == ["app/old.py", "app/tests/test_a.py"]

    numstat = "10\t2\tapp/main.py\n5\t1\tapp/tests/test_main.py\n-\t-\timg.png\n"
    stats = cpc.parse_git_diff_numstat(numstat)
    assert stats.total_additions == 15
    assert stats.total_deletions == 3
    assert stats.test_additions == 5
    assert stats.test_deletions == 1


def test_main_writes_outputs(tmp_path: Path, monkeypatch) -> None:
    json_out = tmp_path / "class.json"
    summary_out = tmp_path / "summary.md"
    gh_out = tmp_path / "gh_output.txt"

    def fake_run_git(args: list[str]) -> str:
        if "--name-status" in args:
            return "M\tREADME.md\n"
        return "3\t1\tREADME.md\n"

    monkeypatch.setattr(cpc, "_run_git", fake_run_git)
    rc = cpc.main(
        [
            "--base-sha",
            "abc123",
            "--head-sha",
            "def456",
            "--json-out",
            str(json_out),
            "--summary-file",
            str(summary_out),
            "--github-output",
            str(gh_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["change_class"] == "docs"
    assert data["auto_merge_eligible"] is True
    assert "change_class=docs" in gh_out.read_text(encoding="utf-8")
    assert "Change-Class Auto-Merge Gate" in summary_out.read_text(encoding="utf-8")
