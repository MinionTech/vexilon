"""Unit tests for .github/scripts/run_mutation_sample.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / ".github" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_mutation_sample as rms  # noqa: E402


SAMPLE_MODULE = """\
def is_valid(x: int, flag: bool) -> bool:
    if (x + 1) > 0 and not flag:
        return True
    return False
"""


def test_collect_and_apply_mutants(tmp_path: Path) -> None:
    mod = tmp_path / "app" / "sample.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(SAMPLE_MODULE, encoding="utf-8")

    candidates = rms.collect_candidates_for_file(mod, rel_label="app/sample.py")
    kinds = {c.kind for c in candidates}
    assert {"compare", "boolop", "unary_not", "binop", "return_bool"}.issubset(kinds)

    for cand in candidates:
        mutated = rms.apply_mutant(SAMPLE_MODULE, cand)
        assert mutated != SAMPLE_MODULE


def test_evaluate_mutation_sample_restores_file_and_tracks_trend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "logic.py"
    mod.write_text(SAMPLE_MODULE, encoding="utf-8")

    call_count = {"n": 0}

    def fake_run_pytest(*_args, **_kwargs) -> str:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return "SURVIVED"  # baseline pass
        if call_count["n"] == 2:
            return "SURVIVED"  # 1 weak spot
        return "KILLED"

    monkeypatch.setattr(rms, "run_pytest", fake_run_pytest)

    report = rms.evaluate_mutation_sample(
        repo_root=tmp_path,
        app_root=app_root,
        target_files=[mod],
        sample_size=2,
        seed=42,
        baseline_score=80.0,
        max_drop=0.0,
    )

    assert mod.read_text(encoding="utf-8") == SAMPLE_MODULE
    assert report.sampled == 2
    assert report.killed == 1
    assert report.survived == 1
    assert report.mutation_score == 50.0
    assert report.score_delta == -30.0
    assert report.auto_merge_eligible is False
    assert len(report.weak_spots) == 1


def test_main_writes_outputs_and_strict_fails_on_score_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "logic.py"
    mod.write_text(SAMPLE_MODULE, encoding="utf-8")

    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"mutation_score": 90.0}), encoding="utf-8")
    json_out = tmp_path / "mutation-report.json"
    summary_out = tmp_path / "summary.md"
    gh_out = tmp_path / "gh_output.txt"

    call_count = {"n": 0}

    def fake_run_pytest(*_args, **_kwargs) -> str:
        call_count["n"] += 1
        return "SURVIVED" if call_count["n"] <= 2 else "KILLED"

    monkeypatch.setattr(rms, "run_pytest", fake_run_pytest)

    rc = rms.main(
        [
            "--repo-root",
            str(tmp_path),
            "--app-root",
            str(app_root),
            "--files",
            str(mod),
            "--sample-size",
            "2",
            "--baseline-json",
            str(baseline),
            "--json-out",
            str(json_out),
            "--summary-file",
            str(summary_out),
            "--github-output",
            str(gh_out),
            "--strict",
        ]
    )
    assert rc == 1
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["auto_merge_eligible"] is False
    assert "Weak Spots" in summary_out.read_text(encoding="utf-8")
    assert "auto_merge_eligible=false" in gh_out.read_text(encoding="utf-8")


def test_discover_changed_files_filters_eligible_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    (app_root / "tests").mkdir(parents=True)
    kept = app_root / "main.py"
    ignored_test = app_root / "tests" / "test_main.py"
    kept.write_text("x = 1\n", encoding="utf-8")
    ignored_test.write_text("assert True\n", encoding="utf-8")

    class FakeProc:
        stdout = "app/main.py\napp/tests/test_main.py\nREADME.md\n"

    monkeypatch.setattr(rms.subprocess, "run", lambda *_a, **_kw: FakeProc())
    found = rms.discover_changed_files(tmp_path, app_root, base_sha="abc123")
    assert found == [kept.resolve()]


def test_main_rejects_missing_baseline_json(tmp_path: Path) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "logic.py"
    mod.write_text(SAMPLE_MODULE, encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        rms.main(
            [
                "--repo-root",
                str(tmp_path),
                "--app-root",
                str(app_root),
                "--files",
                str(mod),
                "--baseline-json",
                str(tmp_path / "missing.json"),
            ]
        )
    assert exc_info.value.code == 2
