"""Tests for the suitability A/B tooling (#1000): .github/scripts/suitability_ab.py,
.github/scripts/suitability_ab.sh and .github/workflows/suitability-ab.yml."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import suitability_ab as ab  # noqa: E402

SCRIPT = SCRIPT_DIR / "suitability_ab.sh"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "suitability-ab.yml"


# --- aggregator ---------------------------------------------------------------------


def _prompts(tmp_path: Path) -> Path:
    path = tmp_path / "prompts.json"
    path.write_text(
        json.dumps({"prompts": [{"id": "p1", "tier": 1}, {"id": "p2", "tier": 2}, {"id": "p3", "tier": 2}]}),
        encoding="utf-8",
    )
    return path


def _report(tmp_path: Path, name: str, passed: dict[str, bool], mode: str = "live", errors=()) -> Path:
    path = tmp_path / f"{name}.json"
    positives = [pid for pid in passed if pid != "p3"]
    results = []
    for pid, ok in passed.items():
        failures = [] if ok else ["missing_factual_anchor: x"]
        if pid in errors:
            failures = ["runtime_error_banner: matched 'An unexpected error occurred'"]
        results.append({"prompt_id": pid, "passed": ok, "failures": failures})
    path.write_text(
        json.dumps(
            {
                "mode": mode,
                "class_summary": {
                    "positive": {"passed": sum(passed[p] for p in positives), "total": len(positives)},
                    "negative": {"passed": int(passed.get("p3", False)), "total": int("p3" in passed)},
                    "off_topic": {"passed": 0, "total": 0},
                },
                "results": results,
            }
        ),
        encoding="utf-8",
    )
    return path


def _run(tmp_path: Path, reports: list[str], arms=("a=defaults", "b=AGNAV_TOP_K=15"), extra=()):
    md = tmp_path / "ab.md"
    out = tmp_path / "ab.json"
    argv = ["--prompts", str(_prompts(tmp_path)), "--markdown", str(md), "--json", str(out), *extra]
    for arm in arms:
        argv += ["--arm", arm]
    for rep in reports:
        argv += ["--report", rep]
    code = ab.main(argv)
    return code, (md.read_text() if md.exists() else ""), (json.loads(out.read_text()) if out.exists() else None)


def test_aggregates_pass_rates_per_arm_tier_class_and_differences(tmp_path):
    a1 = _report(tmp_path, "a1", {"p1": True, "p2": False, "p3": True, "p1~v2": False})
    a2 = _report(tmp_path, "a2", {"p1": True, "p2": False, "p3": True, "p1~v2": True})
    b1 = _report(tmp_path, "b1", {"p1": True, "p2": True, "p3": True, "p1~v2": True})
    b2 = _report(tmp_path, "b2", {"p1": True, "p2": True, "p3": False, "p1~v2": True})
    code, md, summary = _run(
        tmp_path, [f"a={a1}", f"a={a2}", f"b={b1}", f"b={b2}"], extra=["--note", "Image revision: abc123"]
    )

    assert code == 0
    assert summary["runs"] == 2
    a, b = summary["arms"]["a"], summary["arms"]["b"]
    assert a["overall"] == {"passed": 5, "total": 8}
    assert b["overall"] == {"passed": 7, "total": 8}
    # Variants run in tier 2 even when their base prompt (p1) is tier 1, as in eval_test_space.py.
    assert a["by_tier"] == {"1": {"passed": 2, "total": 2}, "2": {"passed": 3, "total": 6}}
    assert b["by_class"]["negative"] == {"passed": 1, "total": 2}
    assert a["runs_with_failures"] == 2 and b["runs_with_failures"] == 1
    assert [d["prompt_id"] for d in summary["differences"]] == ["p1~v2", "p2", "p3"]
    assert "## Suitability A/B\n" in md
    assert "- Image revision: abc123" in md
    assert "| `p2` | 2 | 0/2 | 2/2 |" in md
    assert "5/8 (62.5%)" in md and "7/8 (87.5%)" in md


def test_variant_tier_matches_eval_test_space():
    import eval_test_space as gate

    assert ab.VARIANT_ID_SEPARATOR == gate.VARIANT_ID_SEPARATOR
    assert ab.tier_of("s01~v2", {"s01": "1"}) == "2"
    assert ab.tier_of("s01", {"s01": "1"}) == "1"


def test_dry_run_reports_are_labelled_as_a_rehearsal(tmp_path):
    a1 = _report(tmp_path, "a1", {"p1": True}, mode="dry-run")
    b1 = _report(tmp_path, "b1", {"p1": True}, mode="dry-run")
    code, md, summary = _run(tmp_path, [f"a={a1}", f"b={b1}"])
    assert code == 0
    assert summary["modes"] == ["dry-run"]
    assert "rehearsal (dry-run, no inference: not a measurement)" in md
    assert "No prompt's pass count differs between arms." in md


def test_mostly_error_answers_fail_the_run_but_still_publish(tmp_path, capsys):
    # A bad token or provider outage makes every answer the app's error banner.
    a1 = _report(tmp_path, "a1", {"p1": False, "p2": False, "p3": True}, errors=("p1", "p2"))
    b1 = _report(tmp_path, "b1", {"p1": True, "p2": True, "p3": True})
    code, md, summary = _run(tmp_path, [f"a={a1}", f"b={b1}"])
    assert code == 3
    assert summary["arms"]["a"]["errors"] == 2 and summary["arms"]["b"]["errors"] == 0
    assert "| 2/3 |" in md  # error answers column, still published
    assert "arm a: 67%" in capsys.readouterr().err


def test_error_rate_at_threshold_passes(tmp_path):
    a1 = _report(tmp_path, "a1", {"p1": False, "p2": True, "p3": True}, errors=("p1",))
    b1 = _report(tmp_path, "b1", {"p1": True, "p2": True, "p3": True})
    code, _, _ = _run(tmp_path, [f"a={a1}", f"b={b1}"], extra=["--max-error-rate", "0.34"])
    assert code == 0


@pytest.mark.parametrize(
    "reports, arms, message",
    [
        (["a={a1}"], ("a=x", "b=y"), "no reports for arm(s): b"),
        (["a={a1}", "b={b1}", "c={b1}"], ("a=x", "b=y"), "undeclared arm(s): c"),
        (["a={a1}", "a={a1}", "b={b1}"], ("a=x", "b=y"), "different run counts"),
        (["a={a1}", "b={missing}"], ("a=x", "b=y"), "cannot read report"),
        (["a={empty}", "b={b1}"], ("a=x", "b=y"), "has no results"),
        (["a={a1}", "b={b1}"], ("a=x",), "at least two --arm"),
        (["a={a1}", "b={b1}"], ("a=x", "a=y"), "declared twice"),
        (["a={a1}", "b={b1}"], ("a=x", "b"), "--arm must be <arm>=<value>"),
    ],
)
def test_bad_input_exits_2(tmp_path, capsys, reports, arms, message):
    paths = {
        "a1": _report(tmp_path, "a1", {"p1": True}),
        "b1": _report(tmp_path, "b1", {"p1": False}),
        "missing": tmp_path / "missing.json",
        "empty": tmp_path / "empty.json",
    }
    paths["empty"].write_text(json.dumps({"mode": "live", "results": []}), encoding="utf-8")
    code, _, summary = _run(tmp_path, [r.format(**paths) for r in reports], arms=arms)
    assert code == 2
    assert summary is None
    assert message in capsys.readouterr().err


# --- check-settings ---------------------------------------------------------------


def _settings(tmp_path: Path, a: dict, b: dict, env: str):
    pa, pb, pe = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "b.env"
    pa.write_text(json.dumps(a))
    pb.write_text(json.dumps(b))
    pe.write_text(env)
    return ab.main(["check-settings", str(pa), str(pb), str(pe)])


DEFAULTS = {"AGNAV_TOP_K": 5, "AGNAV_RRF_K": 3, "AGNAV_HEADING_REF_BOOST": 2.0}


def test_check_settings_accepts_resolved_overrides(tmp_path):
    b = {**DEFAULTS, "AGNAV_TOP_K": 15, "AGNAV_RRF_K": 20}
    assert _settings(tmp_path, DEFAULTS, b, "AGNAV_TOP_K=15\nAGNAV_RRF_K=20\n") == 0


@pytest.mark.parametrize(
    "b, env, message",
    [
        ({**DEFAULTS}, "AGNAV_TOP_K=15\n", "asked for AGNAV_TOP_K=15 but the app resolved 5"),
        ({**DEFAULTS, "AGNAV_TOP_K": 15}, "AGNAV_TOP_K=15\nAGNAV_RRF_K=20\n", "AGNAV_RRF_K=20 but the app resolved 3"),
        ({**DEFAULTS}, "AGNAV_TOP_K=5\n", "resolved identical settings"),
        ({**DEFAULTS, "AGNAV_TOP_K": 15}, "AGNAV_NEW_KNOB=1\n", "AGNAV_NEW_KNOB, which the app does not report"),
    ],
)
def test_check_settings_rejects_unapplied_or_identical(tmp_path, capsys, b, env, message):
    assert _settings(tmp_path, DEFAULTS, b, env) == 1
    assert message in capsys.readouterr().err


# --- arm B settings parser (suitability_ab.sh arm-b-settings) ---------------------


def _sh(tmp_path: Path, command: str, **env_extra):
    env = {**os.environ, "AB_DIR": str(tmp_path / "ab"), **env_extra}
    return subprocess.run(["bash", str(SCRIPT), command], capture_output=True, text=True, env=env)


def _arm_b(tmp_path: Path, mode: str, body: str | None):
    extra = {"MODE": mode}
    if body is not None:
        extra["PR_BODY"] = body
    res = _sh(tmp_path, "arm-b-settings", **extra)
    out = tmp_path / "ab" / "arm-b.env"
    return res, (out.read_text() if out.exists() else None)


def test_arm_b_reads_first_marker_line_from_pr_body(tmp_path):
    body = "Fixes things.\r\n\r\nsuitability-ab: AGNAV_TOP_K=15 AGNAV_RRF_K=20\r\nsuitability-ab: AGNAV_TOP_K=9\r\n"
    res, env_file = _arm_b(tmp_path, "live", body)
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_TOP_K=15\nAGNAV_RRF_K=20\n"


def test_arm_b_accepts_decimal_boost(tmp_path):
    res, env_file = _arm_b(tmp_path, "live", "suitability-ab: AGNAV_HEADING_REF_BOOST=1.5")
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_HEADING_REF_BOOST=1.5\n"


def test_arm_b_rehearsal_uses_fixed_overrides(tmp_path):
    res, env_file = _arm_b(tmp_path, "rehearse", "suitability-ab: AGNAV_TOP_K=9")
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_TOP_K=15\nAGNAV_RRF_K=20\n"


@pytest.mark.parametrize(
    "line",
    [
        "suitability-ab: HF_TOKEN=x",
        "suitability-ab: PATH=/tmp",
        "suitability-ab: AGNAV_HF_PROVIDER=together",
        "suitability-ab: AGNAV_LLM_PROVIDER=ollama",
        "suitability-ab: AGNAV_PASSWORD=1",
        "suitability-ab: AGNAV_TOPK=15",
        "suitability-ab: AGNAV_TOP_K=abc",
        "suitability-ab: AGNAV_TOP_K=$(id)",
        "suitability-ab: AGNAV_TOP_K=`id`",
        "suitability-ab: AGNAV_TOP_K=1;id",
        "suitability-ab: AGNAV_TOP_K",
        "suitability-ab: agnav_top_k=15",
        "suitability-ab: AGNAV_TOP_K=1234567",
        "suitability-ab: *",
    ],
)
def test_arm_b_rejects_unsafe_settings(tmp_path, line):
    res, env_file = _arm_b(tmp_path, "live", line)
    assert res.returncode != 0
    assert "invalid arm B setting" in res.stderr
    assert not env_file


def test_arm_b_glob_is_not_expanded(tmp_path):
    res, _ = _arm_b(tmp_path, "live", "suitability-ab: *")
    assert "invalid arm B setting '*'" in res.stderr


def test_arm_b_live_requires_marker_line(tmp_path):
    res, _ = _arm_b(tmp_path, "live", "No settings here.")
    assert res.returncode != 0
    assert "suitability-ab: KEY=number" in res.stderr


def test_arm_b_rejects_unknown_mode(tmp_path):
    res, _ = _arm_b(tmp_path, "prod", None)
    assert res.returncode != 0
    assert "MODE must be live or rehearse" in res.stderr


# --- wait-build, against a fake gh ------------------------------------------------

FAKE_GH = """#!/bin/bash
# Fake gh for wait-build: answers from FAKE_* variables by request shape.
args="$*"
case "$args" in
  *"workflows/pr.yml/runs"*) printf '%s\\n' "${FAKE_RUN_ID:-}" ;;
  *"/jobs"*'Build & Push to GHCR'*) printf '%s\\n' "$FAKE_BUILD" ;;
  *"/jobs"*'Unit Tests'*) printf '%s\\n' "$FAKE_UNIT" ;;
  *"actions/runs/"*) printf '%s\\n' "$FAKE_RUN_STATUS" ;;
  *) echo "unexpected gh call: $args" >&2; exit 9 ;;
esac
"""


def _wait_build(tmp_path: Path, **fake):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HEAD_SHA": "abc",
        "GH_REPO": "o/r",
        "AB_BUILD_WAIT_SECONDS": "0",
        "AB_POLL_SECONDS": "0",
        "FAKE_RUN_ID": "1",
        "FAKE_UNIT": "completed success",
        "FAKE_RUN_STATUS": "in_progress",
        **fake,
    }
    return _sh(tmp_path, "wait-build", **env)


@pytest.mark.parametrize(
    "build, unit",
    [("completed success", "completed failure"), ("completed skipped", "completed success"), ("completed skipped", "completed skipped")],
)
def test_wait_build_proceeds(tmp_path, build, unit):
    res = _wait_build(tmp_path, FAKE_BUILD=build, FAKE_UNIT=unit)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "fake, message",
    [
        ({"FAKE_BUILD": "completed skipped", "FAKE_UNIT": "completed failure"}, "skipped because 'Unit Tests' is 'completed failure'"),
        ({"FAKE_BUILD": "completed skipped", "FAKE_UNIT": "completed cancelled"}, "skipped because 'Unit Tests'"),
        ({"FAKE_BUILD": "completed failure"}, "image build failure; nothing to test"),
        ({"FAKE_BUILD": "completed cancelled"}, "image build cancelled"),
        ({"FAKE_BUILD": "missing none", "FAKE_RUN_STATUS": "completed"}, "has no job named 'Build & Push to GHCR'"),
        ({"FAKE_BUILD": "in_progress none"}, "timed out waiting"),
        ({"FAKE_RUN_ID": "", "FAKE_BUILD": "x"}, "timed out waiting"),
    ],
)
def test_wait_build_fails_loudly(tmp_path, fake, message):
    res = _wait_build(tmp_path, **fake)
    assert res.returncode != 0
    assert message in res.stderr


def test_wait_build_job_names_exist_in_pr_workflow():
    pr = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text())
    names = {job.get("name") for job in pr["jobs"].values()}
    script = SCRIPT.read_text()
    for name in ("Build & Push to GHCR", "Unit Tests"):
        assert name in names
        assert f'"{name}"' in script
    # The build is skipped when unit tests fail, which wait-build must tell apart.
    assert "needs.test-unit.result == 'success'" in pr["jobs"]["build"]["if"]


# --- workflow contract ------------------------------------------------------------


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def test_workflow_gates_live_runs_on_label_and_same_repo():
    wf = _workflow()
    # PyYAML reads the bare `on` key as True.
    assert wf[True]["pull_request"]["types"] == ["opened", "synchronize", "reopened", "labeled"]
    plan = wf["jobs"]["plan"]["steps"][1]
    assert plan["env"]["HAS_LABEL"] == "${{ contains(github.event.pull_request.labels.*.name, 'suitability-ab') }}"
    assert plan["env"]["SAME_REPO"] == "${{ github.event.pull_request.head.repo.full_name == github.repository }}"
    assert '[ "$HAS_LABEL" = true ] && [ "$SAME_REPO" = true ]' in plan["run"]
    job = wf["jobs"]["ab"]
    assert job["environment"] == "${{ needs.plan.outputs.mode == 'live' && 'suitability-ab' || '' }}"
    assert job["if"] == "needs.plan.outputs.mode != 'skip'"
    assert wf["permissions"] == {}
    assert job["permissions"] == {"actions": "read", "contents": "read", "packages": "read", "pull-requests": "read"}


def test_other_labels_do_not_share_the_live_concurrency_group():
    group = _workflow()["concurrency"]["group"]
    assert "github.event.label.name != 'suitability-ab' && github.run_id" in group
    assert _workflow()["concurrency"]["cancel-in-progress"] is True


def test_pr_body_is_read_live_not_from_the_event():
    text = WORKFLOW.read_text()
    assert "github.event.pull_request.body" not in text
    step = next(s for s in _workflow()["jobs"]["ab"]["steps"] if s.get("name") == "Read arm B settings")
    assert step["env"]["PR_NUMBER"] == "${{ github.event.pull_request.number }}"


def test_workflow_has_results_gate_and_no_expressions_in_run_blocks():
    wf = _workflow()
    results = wf["jobs"]["results"]
    assert results["name"] == "Suitability A/B Results"
    assert results["needs"] == ["plan", "ab"]
    assert results["if"] == "always()"
    for job in wf["jobs"].values():
        assert job.get("secrets") != "inherit"
        for step in job.get("steps", []):
            assert "${{" not in step.get("run", ""), step.get("name")
