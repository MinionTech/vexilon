"""Unit tests for .github/scripts/run_mutation_sample.py."""

from __future__ import annotations

import ast
import json
import subprocess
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

    orig_dump = ast.dump(ast.parse(SAMPLE_MODULE), include_attributes=False)
    for cand in candidates:
        mutated = rms.apply_mutant(SAMPLE_MODULE, cand)
        mut_dump = ast.dump(ast.parse(mutated), include_attributes=False)
        assert mut_dump != orig_dump


def test_evaluate_mutation_sample_restores_file_and_tracks_trend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "logic.py"
    mod.write_text(SAMPLE_MODULE, encoding="utf-8")

    def fake_run_pytest(*_args, **_kwargs) -> str:
        text = mod.read_text(encoding="utf-8")
        if text == SAMPLE_MODULE:
            return "SURVIVED"  # baseline pass
        # Survive only the return True -> return False mutation (2 occurrences of "return False")
        if text.count("return False") == 2:
            return "SURVIVED"
        return "KILLED"

    monkeypatch.setattr(rms, "run_pytest", fake_run_pytest)

    report = rms.evaluate_mutation_sample(
        repo_root=tmp_path,
        app_root=app_root,
        target_files=[mod],
        sample_size=20,
        seed=42,
        baseline_score=95.0,
        max_drop=0.0,
    )

    assert mod.read_text(encoding="utf-8") == SAMPLE_MODULE
    assert report.sampled == report.total_candidates
    assert report.survived == 1
    assert report.killed == report.total_candidates - 1
    assert report.score_delta is not None and report.score_delta < 0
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

    def fake_run_pytest(*_args, **_kwargs) -> str:
        text = mod.read_text(encoding="utf-8")
        if text == SAMPLE_MODULE or text.count("return False") == 2:
            return "SURVIVED"
        return "KILLED"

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
            "20",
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


def test_empty_candidates_is_unmeasured_and_ineligible(tmp_path: Path) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "empty.py"
    mod.write_text("x = 1\n", encoding="utf-8")

    report = rms.evaluate_mutation_sample(
        repo_root=tmp_path,
        app_root=app_root,
        target_files=[mod],
        baseline_score=50.0,
    )
    assert report.total_candidates == 0
    assert report.mutation_score is None
    assert report.score_delta is None
    assert report.auto_merge_eligible is False


def test_timeouts_do_not_inflate_score_and_errors_block_eligibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "logic.py"
    mod.write_text("def f(x: int) -> bool:\n    return x > 0 and x < 10\n", encoding="utf-8")

    def fake_run_pytest(*_args, **_kwargs) -> str:
        text = mod.read_text(encoding="utf-8")
        if text == "def f(x: int) -> bool:\n    return x > 0 and x < 10\n":
            return "SURVIVED"
        tree = ast.parse(text)
        ops = [type(op) for n in ast.walk(tree) if isinstance(n, ast.Compare) for op in n.ops]
        if ast.Gt not in ops:
            return "TIMEOUT"
        if ast.Lt not in ops:
            return "ERROR"
        return "SURVIVED"

    monkeypatch.setattr(rms, "run_pytest", fake_run_pytest)

    report = rms.evaluate_mutation_sample(
        repo_root=tmp_path,
        app_root=app_root,
        target_files=[mod],
        sample_size=10,
        max_timeouts=0,
    )
    assert report.timed_out == 1
    assert report.errors == 1
    assert report.killed == 0
    assert report.survived == 1
    assert report.mutation_score == 0.0
    assert report.auto_merge_eligible is False


def test_baseline_failure_raises_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "logic.py"
    mod.write_text(SAMPLE_MODULE, encoding="utf-8")

    monkeypatch.setattr(rms, "run_pytest", lambda *_a, **_kw: "KILLED")
    with pytest.raises(RuntimeError, match="Baseline test suite must pass"):
        rms.evaluate_mutation_sample(
            repo_root=tmp_path,
            app_root=app_root,
            target_files=[mod],
        )


def test_run_pytest_maps_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResult:
        def __init__(self, code: int) -> None:
            self.returncode = code
            self.stdout = ""
            self.stderr = "usage error"

    monkeypatch.setattr(
        rms.subprocess, "run", lambda *_a, **_kw: FakeResult(0)
    )
    assert rms.run_pytest(["pytest"], tmp_path, 10) == "SURVIVED"

    monkeypatch.setattr(
        rms.subprocess, "run", lambda *_a, **_kw: FakeResult(1)
    )
    assert rms.run_pytest(["pytest"], tmp_path, 10) == "KILLED"

    monkeypatch.setattr(
        rms.subprocess, "run", lambda *_a, **_kw: FakeResult(4)
    )
    assert rms.run_pytest(["pytest"], tmp_path, 10) == "ERROR"

    def raise_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=10)

    monkeypatch.setattr(rms.subprocess, "run", raise_timeout)
    assert rms.run_pytest(["pytest"], tmp_path, 10) == "TIMEOUT"


def test_unparseable_file_is_skipped(tmp_path: Path) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    bad = app_root / "broken.py"
    bad.write_text("def broken(:\n", encoding="utf-8")

    report = rms.evaluate_mutation_sample(
        repo_root=tmp_path,
        app_root=app_root,
        target_files=[bad],
    )
    assert report.total_candidates == 0
    assert report.mutation_score is None


def test_main_rejects_invalid_files_and_handles_corrupt_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
                str(tmp_path / "does_not_exist.py"),
            ]
        )
    assert exc_info.value.code == 2

    corrupt_baseline = tmp_path / "bad_baseline.json"
    corrupt_baseline.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(rms, "run_pytest", lambda *_a, **_kw: "SURVIVED")

    rc = rms.main(
        [
            "--repo-root",
            str(tmp_path),
            "--app-root",
            str(app_root),
            "--files",
            str(mod),
            "--sample-size",
            "1",
            "--baseline-json",
            str(corrupt_baseline),
        ]
    )
    assert rc == 0


def test_restore_preserves_file_mode_and_empty_files_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "exec_mod.py"
    mod.write_text(SAMPLE_MODULE, encoding="utf-8")
    mod.chmod(0o755)

    # Baseline must return SURVIVED
    calls = []

    def fake_run(*_a, **_kw) -> str:
        calls.append(1)
        return "SURVIVED" if len(calls) == 1 else "KILLED"

    monkeypatch.setattr(rms, "run_pytest", fake_run)
    rms.evaluate_mutation_sample(
        repo_root=tmp_path,
        app_root=app_root,
        target_files=[mod],
        sample_size=1,
    )
    assert (mod.stat().st_mode & 0o777) == 0o755

    with pytest.raises(SystemExit) as exc_info:
        rms.main(["--repo-root", str(tmp_path), "--app-root", str(app_root), "--files"])
    assert exc_info.value.code == 2


def test_baseline_timeout_flows_to_baseline_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    app_root.mkdir()
    mod = app_root / "logic.py"
    mod.write_text(SAMPLE_MODULE, encoding="utf-8")

    seen_timeouts: list[int] = []

    def fake_run(_cmd, cwd, timeout_s: int) -> str:
        seen_timeouts.append(timeout_s)
        return "SURVIVED" if len(seen_timeouts) == 1 else "KILLED"

    monkeypatch.setattr(rms, "run_pytest", fake_run)
    rms.evaluate_mutation_sample(
        repo_root=tmp_path,
        app_root=app_root,
        target_files=[mod],
        sample_size=1,
        timeout_s=45,
        baseline_timeout_s=90,
    )
    assert seen_timeouts == [90, 45]
