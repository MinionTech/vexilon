"""Tests for .github/scripts/suitability_ab.py, the A/B report aggregator (#1000)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import suitability_ab as ab  # noqa: E402


def _prompts(tmp_path: Path) -> Path:
    path = tmp_path / "prompts.json"
    path.write_text(
        json.dumps({"prompts": [{"id": "p1", "tier": 1}, {"id": "p2", "tier": 2}, {"id": "p3", "tier": 2}]}),
        encoding="utf-8",
    )
    return path


def _report(tmp_path: Path, name: str, passed: dict[str, bool], mode: str = "live") -> Path:
    path = tmp_path / f"{name}.json"
    positives = [pid for pid in passed if pid != "p3"]
    path.write_text(
        json.dumps(
            {
                "mode": mode,
                "class_summary": {
                    "positive": {"passed": sum(passed[p] for p in positives), "total": len(positives)},
                    "negative": {"passed": int(passed.get("p3", False)), "total": int("p3" in passed)},
                    "off_topic": {"passed": 0, "total": 0},
                },
                "results": [{"prompt_id": pid, "passed": ok} for pid, ok in passed.items()],
            }
        ),
        encoding="utf-8",
    )
    return path


def _run(tmp_path: Path, reports: list[str], arms=("a=defaults", "b=AGNAV_TOP_K=15")):
    md = tmp_path / "ab.md"
    out = tmp_path / "ab.json"
    argv = ["--prompts", str(_prompts(tmp_path)), "--markdown", str(md), "--json", str(out)]
    for arm in arms:
        argv += ["--arm", arm]
    for rep in reports:
        argv += ["--report", rep]
    code = ab.main(argv)
    return code, (md.read_text() if md.exists() else ""), (json.loads(out.read_text()) if out.exists() else None)


def test_aggregates_pass_rates_per_arm_tier_class_and_differences(tmp_path):
    a1 = _report(tmp_path, "a1", {"p1": True, "p2": False, "p3": True, "p2~v2": False})
    a2 = _report(tmp_path, "a2", {"p1": True, "p2": False, "p3": True, "p2~v2": True})
    b1 = _report(tmp_path, "b1", {"p1": True, "p2": True, "p3": True, "p2~v2": True})
    b2 = _report(tmp_path, "b2", {"p1": True, "p2": True, "p3": False, "p2~v2": True})
    code, md, summary = _run(tmp_path, [f"a={a1}", f"a={a2}", f"b={b1}", f"b={b2}"])

    assert code == 0
    assert summary["runs"] == 2
    a, b = summary["arms"]["a"], summary["arms"]["b"]
    assert a["overall"] == {"passed": 5, "total": 8}
    assert b["overall"] == {"passed": 7, "total": 8}
    # Variant p2~v2 counts toward its base prompt's tier.
    assert a["by_tier"] == {"1": {"passed": 2, "total": 2}, "2": {"passed": 3, "total": 6}}
    assert b["by_class"]["negative"] == {"passed": 1, "total": 2}
    assert a["runs_with_failures"] == 2 and b["runs_with_failures"] == 1
    diff_ids = [d["prompt_id"] for d in summary["differences"]]
    assert diff_ids == ["p2", "p2~v2", "p3"]
    assert "## Suitability A/B\n" in md
    assert "| `p2` | 2 | 0/2 | 2/2 |" in md
    assert "5/8 (62.5%)" in md and "7/8 (87.5%)" in md


def test_dry_run_reports_are_labelled_as_a_rehearsal(tmp_path):
    a1 = _report(tmp_path, "a1", {"p1": True}, mode="dry-run")
    b1 = _report(tmp_path, "b1", {"p1": True}, mode="dry-run")
    code, md, summary = _run(tmp_path, [f"a={a1}", f"b={b1}"])
    assert code == 0
    assert summary["modes"] == ["dry-run"]
    assert "rehearsal (dry-run, no inference: not a measurement)" in md
    assert "No prompt's pass count differs between arms." in md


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


# --- arm B settings parser (suitability_ab.sh arm-b-settings) -------------------------

SCRIPT = SCRIPT_DIR / "suitability_ab.sh"


def _arm_b(tmp_path: Path, mode: str, body: str | None):
    import os
    import subprocess

    env = {**os.environ, "MODE": mode, "AB_DIR": str(tmp_path / "ab")}
    if body is not None:
        env["PR_BODY"] = body
    res = subprocess.run(["bash", str(SCRIPT), "arm-b-settings"], capture_output=True, text=True, env=env)
    out = tmp_path / "ab" / "arm-b.env"
    return res, (out.read_text() if out.exists() else None)


def test_arm_b_reads_first_marker_line_from_pr_body(tmp_path):
    body = "Fixes things.\r\n\r\nsuitability-ab: AGNAV_TOP_K=15 AGNAV_RRF_K=20\r\nsuitability-ab: AGNAV_TOP_K=99\r\n"
    res, env_file = _arm_b(tmp_path, "live", body)
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_TOP_K=15\nAGNAV_RRF_K=20\n"


def test_arm_b_rehearsal_uses_fixed_overrides(tmp_path):
    res, env_file = _arm_b(tmp_path, "rehearse", "suitability-ab: AGNAV_TOP_K=99")
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_TOP_K=15\nAGNAV_RRF_K=20\n"


@pytest.mark.parametrize(
    "line",
    [
        "suitability-ab: HF_TOKEN=x",
        "suitability-ab: PATH=/tmp",
        "suitability-ab: AGNAV_TOP_K=$(id)",
        "suitability-ab: AGNAV_TOP_K=`id`",
        "suitability-ab: AGNAV_TOP_K=1;id",
        "suitability-ab: AGNAV_TOP_K",
        "suitability-ab: agnav_top_k=15",
        "suitability-ab: AGNAV_TOP_K=" + "9" * 65,
    ],
)
def test_arm_b_rejects_unsafe_settings(tmp_path, line):
    res, env_file = _arm_b(tmp_path, "live", line)
    assert res.returncode != 0
    assert "invalid arm B setting" in res.stderr
    assert not env_file


def test_arm_b_live_requires_marker_line(tmp_path):
    res, _ = _arm_b(tmp_path, "live", "No settings here.")
    assert res.returncode != 0
    assert "suitability-ab: AGNAV_NAME=value" in res.stderr


def test_arm_b_rejects_unknown_mode(tmp_path):
    res, _ = _arm_b(tmp_path, "prod", None)
    assert res.returncode != 0
    assert "MODE must be live or rehearse" in res.stderr


# --- workflow contract ---------------------------------------------------------------


def _workflow():
    import yaml

    return yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "suitability-ab.yml").read_text())


def test_workflow_gates_live_runs_on_label_and_same_repo():
    wf = _workflow()
    # PyYAML reads the bare `on` key as True.
    assert wf[True]["pull_request"]["types"] == ["opened", "synchronize", "reopened", "labeled"]
    plan = wf["jobs"]["plan"]
    env = plan["steps"][1]["env"]
    assert env["HAS_LABEL"] == "${{ contains(github.event.pull_request.labels.*.name, 'suitability-ab') }}"
    assert env["SAME_REPO"] == "${{ github.event.pull_request.head.repo.full_name == github.repository }}"
    script = plan["steps"][1]["run"]
    assert '[ "$HAS_LABEL" = true ] && [ "$SAME_REPO" = true ]' in script
    ab = wf["jobs"]["ab"]
    assert ab["environment"] == "${{ needs.plan.outputs.mode == 'live' && 'suitability-ab' || '' }}"
    assert ab["if"] == "needs.plan.outputs.mode != 'skip'"
    assert wf["permissions"] == {}
    assert ab["permissions"] == {"actions": "read", "contents": "read", "packages": "read"}


def test_workflow_has_results_gate_and_no_expressions_in_run_blocks():
    wf = _workflow()
    results = wf["jobs"]["results"]
    assert results["name"] == "Suitability A/B Results"
    assert results["needs"] == ["plan", "ab"]
    assert results["if"] == "always()"
    for job in wf["jobs"].values():
        for step in job.get("steps", []):
            assert "${{" not in step.get("run", ""), step.get("name")
            assert step.get("with", {}).get("secrets") != "inherit"
