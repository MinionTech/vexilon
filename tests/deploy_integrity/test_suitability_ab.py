"""Tests for the suitability A/B tooling (#1000): .github/scripts/suitability_ab.py,
.github/scripts/suitability_ab.sh and .github/workflows/suitability-ab.yml."""

from __future__ import annotations

import json
import os
import re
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


# Every script, eval, git or probe call is bounded, so a broken polling loop fails fast.
SUBPROCESS_TIMEOUT = 120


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
    # Variant families (#1000 step 3): the base prompt plus its paraphrases, per arm.
    assert a["by_family"] == {"p1": {"passed": 3, "total": 4}}
    assert b["by_family"] == {"p1": {"passed": 4, "total": 4}}
    assert "### Variant families (original + paraphrases)" in md
    assert "| `p1` | 3/4 (75.0%) | 4/4 (100.0%) |" in md


def test_variant_family_matches_eval_test_space():
    import eval_test_space as gate

    base = [
        {"id": "s01", "tier": 1, "query": "q", "expected_type": "positive",
         "paraphrase_variants": [{"query": "q1"}, {"query": "q2"}]},
        {"id": "s02", "tier": 1, "query": "q", "expected_type": "positive"},
    ]
    prompts = gate.expand_paraphrase_variants(base)
    ids = [p["id"] for p in prompts]
    assert len(ids) == 4
    outcomes = dict(zip(ids, (True, False, True, True)))
    results = [
        gate.EvaluationResult(prompt_id=pid, passed=ok, failures=[], warnings=[], answer_preview="", answer_excerpt="")
        for pid, ok in outcomes.items()
    ]
    report = {"mode": "live", "results": [{"prompt_id": pid, "passed": ok, "failures": []} for pid, ok in outcomes.items()]}
    summary = ab.aggregate({"a": "x", "b": "y"}, {"a": [report], "b": [report]}, {})
    assert summary["arms"]["a"]["by_family"] == gate.summarize_variant_results(prompts, results)


def test_variant_tier_matches_eval_test_space():
    import eval_test_space as gate

    expanded = gate.expand_paraphrase_variants(
        [{"id": "s01", "tier": 1, "query": "q", "paraphrase_variants": [{"query": "q1"}, {"query": "q2"}]}]
    )
    tiers = {"s01": "1"}
    for prompt in expanded:
        assert ab.tier_of(prompt["id"], tiers) == str(prompt["tier"]), prompt["id"]
    assert [ab.family_of(p["id"]) for p in expanded] == ["s01"] * 3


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


def test_error_prefixes_match_what_eval_test_space_emits():
    import eval_test_space as gate

    spec = {"id": "p1", "expected_type": "positive"}
    banner = gate.evaluate_response(spec, f"Answer text. {gate.ERROR_BANNER_SUBSTRINGS[0]} boom")
    empty = gate.evaluate_response(spec, "")
    assert any(f.startswith(ab.ERROR_PREFIXES) for f in banner.failures), banner.failures
    assert empty.failures and all(f.startswith(ab.ERROR_PREFIXES) for f in empty.failures), empty.failures
    def no_transport(url, query, timeout):
        raise TimeoutError("Timeout 120000ms exceeded")

    suite = {"prompts": [{"id": "p1", "query": "q", "expected_type": "positive"}]}
    [transport] = gate.run_live_suite(suite, base_url="http://x", retries=0, query_fn=no_transport)
    assert transport.failures and all(f.startswith(ab.ERROR_PREFIXES) for f in transport.failures), transport.failures
    assert ab.is_error({"failures": transport.failures})
    assert ab.is_error({"failures": empty.failures})
    assert ab.is_error({"failures": banner.failures})
    assert ab.is_error({"failures": ["transport_error: Timeout 120000ms exceeded"]})
    assert not ab.is_error({"failures": ["missing_factual_anchor: x"]})


def test_error_rate_exactly_at_default_threshold_passes(tmp_path):
    prompts = tmp_path / "five.json"
    prompts.write_text(json.dumps({"prompts": [{"id": f"p{i}", "tier": 1} for i in range(5)]}), encoding="utf-8")
    reports = []
    for arm, errs in (("a", 1), ("b", 0)):
        path = tmp_path / f"{arm}.json"
        results = [
            {"prompt_id": f"p{i}", "passed": i >= errs, "failures": ["empty_response: x"] if i < errs else []}
            for i in range(5)
        ]
        path.write_text(json.dumps({"mode": "live", "results": results}), encoding="utf-8")
        reports += ["--report", f"{arm}={path}"]
    argv = ["--prompts", str(prompts), "--arm", "a=x", "--arm", "b=y", *reports]
    assert ab.main(argv) == 0  # 1/5 = 20% is at, not above, the 20% default
    # One more error answer on arm a tips it over.
    results = [{"prompt_id": f"p{i}", "passed": False, "failures": ["empty_response: x"]} for i in range(2)]
    results += [{"prompt_id": f"p{i}", "passed": True, "failures": []} for i in range(2, 5)]
    (tmp_path / "a.json").write_text(json.dumps({"mode": "live", "results": results}), encoding="utf-8")
    assert ab.main(argv) == 3


def test_error_gate_checks_arm_b_and_sums_errors_over_runs(tmp_path, capsys):
    clean = {"p1": True, "p2": True, "p3": True}
    a1 = _report(tmp_path, "a1", clean)
    a2 = _report(tmp_path, "a2", clean)
    # Arm b breaks in run 1 only: 2 errors of 6 answers over two runs is 33%.
    b1 = _report(tmp_path, "b1", {"p1": False, "p2": False, "p3": True}, errors=("p1", "p2"))
    b2 = _report(tmp_path, "b2", clean)
    code, _, summary = _run(tmp_path, [f"a={a1}", f"a={a2}", f"b={b1}", f"b={b2}"])
    assert summary["arms"]["a"]["errors"] == 0
    assert summary["arms"]["b"]["errors"] == 2
    assert code == 3
    assert "arm b: 33%" in capsys.readouterr().err


def test_mixed_live_and_dry_run_reports_are_not_called_a_measurement(tmp_path):
    a1 = _report(tmp_path, "a1", {"p1": True}, mode="live")
    b1 = _report(tmp_path, "b1", {"p1": True}, mode="dry-run")
    code, md, summary = _run(tmp_path, [f"a={a1}", f"b={b1}"])
    assert code == 0
    assert summary["modes"] == ["dry-run", "live"]
    assert "rehearsal (dry-run, no inference: not a measurement)" in md


def test_a_prompt_missing_from_one_arm_is_listed_as_a_difference(tmp_path):
    a1 = _report(tmp_path, "a1", {"p1": True, "p2": False})
    b1 = _report(tmp_path, "b1", {"p1": True})
    code, md, summary = _run(tmp_path, [f"a={a1}", f"b={b1}"])
    assert code == 0
    assert [d["prompt_id"] for d in summary["differences"]] == ["p2"]
    assert summary["differences"][0]["b"] == {"passed": 0, "total": 0}


def test_error_rate_below_a_raised_threshold_passes(tmp_path):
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
    return subprocess.run(["bash", str(SCRIPT), command], capture_output=True, text=True, env=env, timeout=SUBPROCESS_TIMEOUT)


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


def test_arm_b_ignores_a_marker_quoted_mid_line(tmp_path):
    # This PR's own body quotes the marker inside a sentence before the real line.
    body = "Arm B reads a PR body line such as `suitability-ab: AGNAV_TOP_K=9`.\n\nsuitability-ab: AGNAV_TOP_K=15\n"
    res, env_file = _arm_b(tmp_path, "live", body)
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_TOP_K=15\n"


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
        "suitability-ab: AGNAV_TOP_K=0",
        "suitability-ab: AGNAV_TOP_K=18446744073709551631",
        "suitability-ab: AGNAV_RRF_K=18446744073709551617",
        "suitability-ab: AGNAV_HEADING_REF_BOOST=1.2.3",
        "suitability-ab: AGNAV_HEADING_REF_BOOST=.",
        "suitability-ab: AGNAV_HEADING_REF_BOOST=1234567",
        "suitability-ab: AGNAV_HEADING_REF_BOOST=1.1234567",
        "suitability-ab: AGNAV_TOP_K=51",
        "suitability-ab: AGNAV_TOP_K=15.0",
        "suitability-ab: AGNAV_RRF_K=1001",
        "suitability-ab: AGNAV_RRF_K=0",
        "suitability-ab: AGNAV_HEADING_REF_BOOST=1e3",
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
  *"/jobs"*'Check Triggers'*) printf '%s\\n' "$FAKE_CHECK" ;;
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
        "FAKE_CHECK": "completed success",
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
        ({"FAKE_BUILD": "completed skipped", "FAKE_CHECK": "completed failure"}, "'Check Triggers' is 'completed failure'"),
        ({"FAKE_BUILD": "completed skipped", "FAKE_CHECK": "completed cancelled", "FAKE_UNIT": "completed skipped"}, "'Check Triggers' is 'completed cancelled'"),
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
    for name in ("Build & Push to GHCR", "Unit Tests", "Check Triggers"):
        assert name in names
        assert f'"{name}"' in script
    # The build is skipped when unit tests fail, which wait-build must tell apart.
    assert "needs.test-unit.result == 'success'" in pr["jobs"]["build"]["if"]


def test_image_paths_match_the_pr_workflow_image_filter():
    pr = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text())
    blocks = [
        yaml.safe_load(step["with"]["filters"])
        for job in pr["jobs"].values()
        for step in job.get("steps") or []
        if isinstance(step.get("with"), dict) and "filters" in step["with"]
    ]
    images = [b["image"] for b in blocks if isinstance(b, dict) and "image" in b]
    assert len(images) == 1, f"expected one 'image' filter in pr.yml, found {len(images)}"
    filters = sorted(images[0])
    script_paths = re.search(r"^IMAGE_PATHS=\((.*)\)$", SCRIPT.read_text(), re.M).group(1).split()
    assert filters == sorted(f"{p}/**" for p in script_paths)


# --- start and eval, against fake docker, curl and eval -----------------------------

FAKE_DOCKER = """#!/bin/bash
# Fake docker: logs each call, answers inspect/exec from FAKE_* variables.
printf '%s\\n' "docker $*" >> "$FAKE_LOG"
case "$1" in
  pull|run|rm) ;;
  logs) echo "container log for $2" ;;
  image) printf '%s\\n' "$FAKE_REVISION" ;;
  inspect) echo "${FAKE_RUNNING:-true}" ;;
  exec)
    echo "INFO loading the embedding model"
    case "$2" in
      ab-a) printf '%s\\n' "$FAKE_SETTINGS_A" ;;
      ab-b) printf '%s\\n' "$FAKE_SETTINGS_B" ;;
    esac
    ;;
  *) echo "unexpected docker call: $*" >&2; exit 9 ;;
esac
"""

FAKE_GH_PR_BODY = """#!/bin/bash
printf '%s\\n' "gh $*" >> "$FAKE_LOG"
printf '%s\\n' "$FAKE_PR_BODY"
"""

FAKE_CURL = """#!/bin/bash
printf '%s\\n' "curl $*" >> "$FAKE_LOG"
# A non-2xx answer must fail the wait, so the script must pass -f.
case " $* " in *" -fsS "*|*" -f "*) ;; *) exit 22 ;; esac
[ -z "$FAKE_CURL_FAIL" ]
"""

FAKE_EVAL = """import json, os, sys, time
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write("eval " + " ".join(args) + "\\n")
report = args[args.index("--json-report") + 1]
if os.environ.get("FAKE_EVAL_SLOW_B") and os.path.basename(report).startswith("b-"):
    time.sleep(0.5)
url = args[args.index("--url") + 1] if "--url" in args else ""
if os.environ.get("FAKE_EVAL_FAIL_PORT") and url.endswith(os.environ["FAKE_EVAL_FAIL_PORT"]):
    sys.exit(1)  # crashed before writing a report
mode = "dry-run" if "--dry-run" in args else "live"
with open(report, "w") as f:
    json.dump({"mode": mode, "results": [{"prompt_id": "p1", "passed": True, "failures": []}]}, f)
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write("done " + os.path.basename(report) + "\\n")
sys.exit(1 if os.environ.get("FAKE_EVAL_EXIT_1") else 0)
"""

SETTINGS_A = '{"AGNAV_TOP_K": 5, "AGNAV_RRF_K": 3, "AGNAV_HEADING_REF_BOOST": 2.0}'
SETTINGS_B = '{"AGNAV_TOP_K": 15, "AGNAV_RRF_K": 20, "AGNAV_HEADING_REF_BOOST": 2.0}'


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env, timeout=SUBPROCESS_TIMEOUT
    ).stdout.strip()


FAKE_TIMEOUT = """#!/bin/bash
printf '%s\\n' "timeout $*" >> "$FAKE_LOG"
shift
exec "$@"
"""


def _workspace(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A git checkout with an image commit, a later docs-only head, and fakes on PATH."""
    repo = tmp_path / "repo"
    (repo / "app" / "tests" / "integration").mkdir(parents=True)
    (repo / ".github" / "scripts").mkdir(parents=True)
    (repo / "app" / "tests" / "integration" / "suitability_prompts.json").write_text(
        json.dumps({"prompts": [{"id": "p1", "tier": 1}]}), encoding="utf-8"
    )
    (repo / ".github" / "scripts" / "eval_test_space.py").write_text(FAKE_EVAL, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "image")
    image_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_text("docs\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "docs only")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL), ("gh", FAKE_GH_PR_BODY), ("timeout", FAKE_TIMEOUT)):
        (bin_dir / name).write_text(body, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    python = bin_dir / "python"
    python.write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "AB_DIR": str(repo / ".tmp" / "ab"),
        "FAKE_LOG": str(tmp_path / "calls.log"),
        "IMAGE": "ghcr.io/o/r/agnav@sha256:abc",
        "HEAD_SHA": _git(repo, "rev-parse", "HEAD"),
        "FAKE_REVISION": image_sha,
        "FAKE_SETTINGS_A": SETTINGS_A,
        "FAKE_SETTINGS_B": SETTINGS_B,
        "HF_TOKEN": "",
    }
    return repo, env


def _ab(repo: Path, env: dict[str, str], *commands: str, **extra: str):
    full = {**os.environ, **env, **extra}
    for command in commands:
        res = subprocess.run(
            ["bash", str(SCRIPT), command], capture_output=True, text=True, env=full, cwd=repo, timeout=SUBPROCESS_TIMEOUT
        )
        if res.returncode != 0:
            return res
    return res


def _calls(env: dict[str, str], prefix: str) -> list[str]:
    log = Path(env["FAKE_LOG"])
    return [line for line in log.read_text().splitlines() if line.startswith(prefix)] if log.exists() else []


def test_start_live_pins_provider_passes_token_and_waits_on_health(tmp_path):
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "arm-b-settings", "start", MODE="live", HF_TOKEN="t0k", PR_BODY="suitability-ab: AGNAV_TOP_K=15 AGNAV_RRF_K=20")
    assert res.returncode == 0, res.stderr
    runs = _calls(env, "docker run")
    assert len(runs) == 2
    for run in runs:
        assert "-e SPACE_ID=suitability-ab -e AGNAV_HF_PROVIDER=deepinfra" in run
        assert " -e HF_TOKEN " in run
    assert "--env-file" not in runs[0] and "--env-file" in runs[1]
    curls = _calls(env, "curl")
    assert curls and all("/api/health" in c for c in curls)
    # Both arms are waited for, not just the first.
    assert any("127.0.0.1:7861/" in c for c in curls) and any("127.0.0.1:7862/" in c for c in curls)
    assert "arm B resolved every override" in res.stdout


def test_start_rehearse_passes_no_token_and_waits_on_version(tmp_path):
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "arm-b-settings", "start", MODE="rehearse", HF_TOKEN="t0k")
    assert res.returncode == 0, res.stderr
    runs = _calls(env, "docker run")
    assert len(runs) == 2 and all("HF_TOKEN" not in run for run in runs)
    assert all("AGNAV_HF_PROVIDER=deepinfra" in run for run in runs)
    curls = _calls(env, "curl")
    assert curls and all("/api/version" in c for c in curls)
    # Each readiness request is bounded, so a hung arm cannot outlast the 600 s deadline.
    assert all(" --max-time 10 " in c for c in curls)
    # The settings probe runs the PR's code, so it is bounded too.
    probes = _calls(env, "timeout")
    assert len(probes) == 2 and all(p.startswith("timeout 120 docker exec ab-") for p in probes), probes


def test_start_fails_when_a_running_arm_never_answers(tmp_path):
    # The arm stays up but no readiness request succeeds: the deadline ends the wait.
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "arm-b-settings", "start", MODE="rehearse", AB_READY_SECONDS="1", FAKE_CURL_FAIL="1")
    assert res.returncode != 0
    assert "did not answer /api/version within 1s" in res.stderr


def test_start_caps_each_readiness_request_at_the_time_left(tmp_path):
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "arm-b-settings", "start", MODE="rehearse", AB_READY_SECONDS="3")
    assert res.returncode == 0, res.stderr
    curls = _calls(env, "curl")
    assert curls and all(re.search(r" --max-time [1-3] ", c) for c in curls), curls


def test_start_live_without_token_fails(tmp_path):
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "arm-b-settings", "start", MODE="live", PR_BODY="suitability-ab: AGNAV_TOP_K=15")
    assert res.returncode != 0
    assert "HF_TOKEN is empty" in res.stderr
    assert not _calls(env, "docker run")


def test_start_fails_when_arm_b_did_not_resolve_its_settings(tmp_path):
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "arm-b-settings", "start", MODE="rehearse", FAKE_SETTINGS_B=SETTINGS_A)
    assert res.returncode != 0
    assert "arm B asked for AGNAV_TOP_K=15 but the app resolved 5" in res.stderr


@pytest.mark.parametrize("changed", ["app/changed.py", "tests/changed.py"])
def test_start_fails_when_image_code_differs_from_the_head(tmp_path, changed):
    repo, env = _workspace(tmp_path)
    (repo / changed).parent.mkdir(parents=True, exist_ok=True)
    (repo / changed).write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "app change")
    res = _ab(repo, env, "arm-b-settings", "start", MODE="rehearse", HEAD_SHA=_git(repo, "rev-parse", "HEAD"))
    assert res.returncode != 0
    assert "differs from the PR head" in res.stderr
    assert not _calls(env, "docker run")


@pytest.mark.parametrize("revision, message", [("", "has no revision label"), ("f" * 40, "cannot be fetched")])
def test_start_fails_when_image_revision_is_unknown(tmp_path, revision, message):
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "arm-b-settings", "start", MODE="rehearse", FAKE_REVISION=revision)
    assert res.returncode != 0
    assert message in res.stderr


@pytest.mark.parametrize("mode, flag, absent", [("live", "--url http://127.0.0.1:786", "--dry-run"), ("rehearse", "--dry-run", "--url")])
def test_eval_runs_both_arms_each_run_in_the_right_mode(tmp_path, mode, flag, absent):
    repo, env = _workspace(tmp_path)
    extra = {"MODE": mode, "AB_RUNS": "2", "HF_TOKEN": "t0k", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15 AGNAV_RRF_K=20"}
    res = _ab(repo, env, "arm-b-settings", "start", "eval", FAKE_EVAL_EXIT_1="1", **extra)
    assert res.returncode == 0, res.stderr
    evals = _calls(env, "eval")
    assert len(evals) == 4
    assert all(flag in e and absent not in e for e in evals)
    if mode == "live":
        assert sum("127.0.0.1:7861" in e for e in evals) == 2 and sum("127.0.0.1:7862" in e for e in evals) == 2
    # Every run is aggregated, not just the last.
    summary = json.loads((repo / ".tmp" / "ab" / "ab.json").read_text())
    assert summary["runs"] == 2
    assert summary["arms"]["a"]["overall"]["total"] == 2 and summary["arms"]["b"]["overall"]["total"] == 2
    # The table names what was tested and each arm's own resolved settings.
    md = (repo / ".tmp" / "ab" / "ab.md").read_text()
    assert f"- Image revision: {env['FAKE_REVISION']}" in md
    assert "- Provider: deepinfra on both arms" in md
    row_a = next(line for line in md.splitlines() if line.startswith("| a |"))
    row_b = next(line for line in md.splitlines() if line.startswith("| b |"))
    assert "-> AGNAV_HEADING_REF_BOOST=2.0, AGNAV_RRF_K=3, AGNAV_TOP_K=5`" in row_a
    assert "-> AGNAV_HEADING_REF_BOOST=2.0, AGNAV_RRF_K=20, AGNAV_TOP_K=15`" in row_b


def test_eval_fails_when_an_arm_writes_no_report(tmp_path):
    repo, env = _workspace(tmp_path)
    extra = {"MODE": "live", "AB_RUNS": "1", "HF_TOKEN": "t0k", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15"}
    res = _ab(repo, env, "arm-b-settings", "start", "eval", FAKE_EVAL_FAIL_PORT="7862", **extra)
    assert res.returncode != 0
    assert "arm b run 1 wrote no report" in res.stderr
    assert not (repo / ".tmp" / "ab" / "ab.md").exists()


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
    # The token is a repository secret (the owner's choice); no environment gates it.
    assert "environment" not in job
    assert job["if"] == "needs.plan.outputs.mode != 'skip'"
    assert wf["permissions"] == {}
    assert job["permissions"] == {"actions": "read", "contents": "read", "packages": "read", "pull-requests": "read"}
    assert wf["jobs"]["plan"]["permissions"] == {"contents": "read"}
    assert "permissions" not in wf["jobs"]["results"]


def test_other_labels_do_not_share_the_live_concurrency_group():
    group = _workflow()["concurrency"]["group"]
    # A push or the suitability-ab label shares one group per PR and cancels the run in
    # progress; any other label gets its own group and cancels nothing.
    assert group == (
        "suitability-ab-${{ github.event.number }}-${{ github.event.action == 'labeled' "
        "&& github.event.label.name != 'suitability-ab' && github.run_id || 'ab' }}"
    )
    assert "github.event.label.name != 'suitability-ab' && github.run_id" in group
    assert _workflow()["concurrency"]["cancel-in-progress"] is True


def test_pr_body_is_read_live_not_from_the_event():
    text = WORKFLOW.read_text()
    assert "github.event.pull_request.body" not in text
    step = next(s for s in _workflow()["jobs"]["ab"]["steps"] if s.get("name") == "Read arm B settings")
    assert step["env"]["PR_NUMBER"] == "${{ github.event.pull_request.number }}"


def test_workflow_scopes_the_token_and_always_publishes_and_stops():
    wf = _workflow()
    job = wf["jobs"]["ab"]
    assert "secrets." not in json.dumps(job.get("env", {}))
    holders = [s.get("name") for s in job["steps"] if "secrets." in json.dumps(s)]
    assert holders == ["Start arms"]
    # Only live runs map the secret; a rehearsal must not pick up a repo- or org-level one.
    start = job["steps"][[s.get("name") for s in job["steps"]].index("Start arms")]
    assert start["env"]["HF_TOKEN"] == "${{ needs.plan.outputs.mode == 'live' && secrets.HF_INFERENCE_TOKEN || '' }}"
    assert job["env"]["AB_RUNS"] == "${{ needs.plan.outputs.mode == 'live' && '3' || '2' }}"
    for name in ("Publish table", "Stop arms", "Upload reports"):
        step = next(s for s in job["steps"] if s.get("name") == name)
        assert step["if"] == "always()", name


def _plan(tmp_path: Path, repo: Path | None = None, **env_extra: str):
    """Run the Choose mode step's script under bash -e with pipefail: GitHub's default shell
    is bash -e, and pipefail also catches pipelines that would race under a stricter shell."""
    script = _workflow()["jobs"]["plan"]["steps"][1]["run"]
    out = tmp_path / "plan-output"
    out.write_text("", encoding="utf-8")
    env = {**os.environ, "GITHUB_OUTPUT": str(out), "ACTION": "synchronize", "LABEL": "", "HAS_LABEL": "false",
           "SAME_REPO": "true", "BASE_SHA": "x", "HEAD_SHA": "y", **env_extra}
    res = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script], capture_output=True, text=True, env=env, cwd=repo or tmp_path,
        timeout=SUBPROCESS_TIMEOUT,
    )
    return res, out.read_text()


def test_plan_skips_other_labels_on_a_labelled_pr(tmp_path):
    # Another label on a PR that already has suitability-ab must not start a second live run.
    res, out = _plan(tmp_path, ACTION="labeled", LABEL="documentation", HAS_LABEL="true")
    assert res.returncode == 0, res.stderr
    assert out == "mode=skip\n"
    res, out = _plan(tmp_path, ACTION="labeled", LABEL="suitability-ab", HAS_LABEL="true")
    assert out == "mode=live\n"


def test_plan_never_runs_a_labelled_fork_pr_live(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    for path, mode in (("docs/x.md", "skip"), (".github/scripts/suitability_ab.sh", "rehearse")):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text("x\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", path)
        res, out = _plan(tmp_path, repo, HAS_LABEL="true", SAME_REPO="false", BASE_SHA=base, HEAD_SHA=_git(repo, "rev-parse", "HEAD"))
        assert res.returncode == 0, res.stderr
        assert out == f"mode={mode}\n"


@pytest.mark.parametrize("path, mode", [(".github/scripts/eval_test_space.py", "rehearse"), ("app/indexing.py", "skip")])
def test_plan_rehearses_only_tooling_changes(tmp_path, path, mode):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("x\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "change")
    res, out = _plan(tmp_path, repo, BASE_SHA=base, HEAD_SHA=_git(repo, "rev-parse", "HEAD"))
    assert res.returncode == 0, res.stderr
    assert out == f"mode={mode}\n"


def test_plan_fails_when_git_diff_fails(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    res, out = _plan(tmp_path, repo, BASE_SHA="0" * 40, HEAD_SHA="1" * 40)
    assert res.returncode != 0
    assert out == ""


def test_knob_probe_reads_names_the_app_defines():
    import re

    probe = re.search(r"KNOB_PROBE='(.*?)'", SCRIPT.read_text(), re.S).group(1)
    sources = {
        "indexing": (REPO_ROOT / "app" / "indexing.py").read_text(),
        "llm": (REPO_ROOT / "app" / "services" / "llm.py").read_text(),
    }
    refs = re.findall(r"\b(indexing|llm)\.([A-Za-z_][A-Za-z0-9_]*)", probe)
    assert {name for _, name in refs} == {"PROD_TOP_K", "_RRF_K", "_HEADING_REF_BOOST"}
    for module, name in refs:
        assert re.search(rf"^{name}\s*=", sources[module], re.M), f"{module}.{name} is not defined"


def test_image_is_resolved_from_this_repository():
    step = next(s for s in _workflow()["jobs"]["ab"]["steps"] if s.get("name") == "Resolve image")
    assert step["with"]["repository"] == "${{ github.repository }}"


def test_rehearsal_runs_when_the_eval_or_its_prompts_change():
    run = _workflow()["jobs"]["plan"]["steps"][1]["run"]
    import re

    pattern = re.search(r"grep -qxE '([^']+)'", run).group(1)
    for path in (
        ".github/workflows/suitability-ab.yml",
        ".github/scripts/suitability_ab.py",
        ".github/scripts/suitability_ab.sh",
        ".github/scripts/eval_test_space.py",
        ".github/scripts/requirements-eval-test.txt",
        "app/tests/integration/suitability_prompts.json",
    ):
        assert re.fullmatch(pattern, path), path
    assert not re.fullmatch(pattern, "app/indexing.py")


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


def test_each_run_waits_for_both_arms_before_the_next(tmp_path):
    repo, env = _workspace(tmp_path)
    extra = {"MODE": "live", "AB_RUNS": "2", "HF_TOKEN": "t0k", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15"}
    res = _ab(repo, env, "arm-b-settings", "start", "eval", FAKE_EVAL_SLOW_B="1", **extra)
    assert res.returncode == 0, res.stderr
    lines = Path(env["FAKE_LOG"]).read_text().splitlines()
    b1_done = lines.index("done b-1.json")
    run2 = [i for i, line in enumerate(lines) if line.startswith("eval ") and "-2.json" in line]
    assert run2 and all(i > b1_done for i in run2)


def test_settings_probe_ignores_import_logging(tmp_path):
    repo, env = _workspace(tmp_path)
    extra = {"MODE": "live", "HF_TOKEN": "t0k", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15"}
    res = _ab(repo, env, "arm-b-settings", "start", **extra)
    assert res.returncode == 0, res.stderr
    assert json.loads((repo / ".tmp" / "ab" / "settings-b.json").read_text())["AGNAV_TOP_K"] == 15


def test_start_fetches_a_squash_merged_image_revision(tmp_path):
    # Images on main carry the merged PR's head, which squash merges keep off main.
    repo, env = _workspace(tmp_path)
    upstream = tmp_path / "upstream"
    subprocess.run(["git", "clone", "-q", str(repo), str(upstream)], check=True, timeout=SUBPROCESS_TIMEOUT)
    (upstream / "NOTES.md").write_text("pr head\n", encoding="utf-8")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-qm", "merged PR head")
    pr_head = _git(upstream, "rev-parse", "HEAD")
    _git(repo, "remote", "add", "origin", str(upstream))
    extra = {"MODE": "live", "HF_TOKEN": "t0k", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15", "FAKE_REVISION": pr_head}
    res = _ab(repo, env, "arm-b-settings", "start", **extra)
    assert res.returncode == 0, res.stderr
    runs_before = len(_calls(env, "docker run"))
    missing = {**extra, "FAKE_REVISION": "1" * 40}
    res = _ab(repo, env, "arm-b-settings", "start", **missing)
    assert res.returncode != 0
    assert "cannot be fetched" in res.stderr
    assert len(_calls(env, "docker run")) == runs_before


@pytest.mark.parametrize("mode", ["live", "rehearse"])
def test_live_container_logs_stay_out_of_the_artifact(tmp_path, mode):
    repo, env = _workspace(tmp_path)
    extra = {"MODE": mode, "HF_TOKEN": "t0k" if mode == "live" else "", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15"}
    res = _ab(repo, env, "arm-b-settings", "start", "stop", **extra)
    assert res.returncode == 0, res.stderr
    uploaded = {p.name for p in (repo / ".tmp" / "ab").iterdir()}
    assert not any(name.endswith((".raw", ".err")) for name in uploaded)
    if mode == "live":
        assert not any(name.startswith("container-") for name in uploaded)
        assert "container log for ab-a" in res.stdout and "container log for ab-b" in res.stdout
    else:
        assert {"container-a.log", "container-b.log"} <= uploaded


@pytest.mark.parametrize(
    "path, mode, same_repo_mode",
    [
        ("app/tests/integration/suitability_prompts.json", "skip", "rehearse"),
        ("tests/deploy_integrity/test_x.py", "skip", "skip"),
        (".github/scripts/eval_test_space.py", "rehearse", "rehearse"),
    ],
)
def test_plan_skips_fork_prs_that_change_image_code(tmp_path, path, mode, same_repo_mode):
    # Fork builds never publish, so a fork PR changing app/ or tests/ has no image to test.
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("x\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "change")
    res, out = _plan(tmp_path, repo, SAME_REPO="false", BASE_SHA=base, HEAD_SHA=_git(repo, "rev-parse", "HEAD"))
    assert res.returncode == 0, res.stderr
    assert out == f"mode={mode}\n"
    res, out = _plan(tmp_path, repo, SAME_REPO="true", BASE_SHA=base, HEAD_SHA=_git(repo, "rev-parse", "HEAD"))
    assert out == f"mode={same_repo_mode}\n"


def test_ab_checkout_is_the_pr_head_without_credentials():
    checkout = next(s for s in _workflow()["jobs"]["ab"]["steps"] if s.get("name") == "Checkout")
    assert checkout["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"
    assert checkout["with"]["persist-credentials"] is False
    plan_checkout = next(s for s in _workflow()["jobs"]["plan"]["steps"] if "actions/checkout" in s.get("uses", ""))
    assert plan_checkout["with"]["persist-credentials"] is False


def test_no_step_running_fork_code_gets_the_github_token():
    # A fork PR's checkout holds the fork's own script, so no step running it may hold a token.
    same_repo = "github.event.pull_request.head.repo.full_name == github.repository"
    steps = {s.get("name"): s for s in _workflow()["jobs"]["ab"]["steps"]}
    holders = sorted(name for name, s in steps.items() if "github.token" in json.dumps(s))
    assert holders == ["Read arm B settings", "Wait for the PR image build"]
    assert steps["Read arm B settings"]["env"]["GH_TOKEN"] == f"${{{{ {same_repo} && github.token || '' }}}}"
    assert steps["Wait for the PR image build"]["if"] == same_repo


def test_start_fails_fast_when_an_arm_exits_before_serving(tmp_path):
    repo, env = _workspace(tmp_path)
    extra = {"MODE": "live", "HF_TOKEN": "t0k", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15", "FAKE_CURL_FAIL": "1", "FAKE_RUNNING": "false"}
    res = _ab(repo, env, "arm-b-settings", "start", **extra)
    assert res.returncode != 0
    assert "arm a exited before serving" in res.stderr


def test_knob_probe_maps_each_setting_to_its_own_value(tmp_path):
    import re

    probe = re.search(r"KNOB_PROBE='(.*?)'", SCRIPT.read_text(), re.S).group(1)
    (tmp_path / "services").mkdir()
    (tmp_path / "indexing.py").write_text("_RRF_K = 22\n_HEADING_REF_BOOST = 3.3\n", encoding="utf-8")
    (tmp_path / "services" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "services" / "llm.py").write_text("PROD_TOP_K = 11\n", encoding="utf-8")
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=tmp_path, check=True, timeout=SUBPROCESS_TIMEOUT)
    assert json.loads(res.stdout) == {"AGNAV_TOP_K": 11, "AGNAV_RRF_K": 22, "AGNAV_HEADING_REF_BOOST": 3.3}


def test_live_arm_b_settings_are_read_from_the_pr_body(tmp_path):
    repo, env = _workspace(tmp_path)
    env.pop("PR_BODY", None)
    body = "Some text\r\nsuitability-ab: AGNAV_TOP_K=15 AGNAV_RRF_K=20\r\nmore"
    res = _ab(repo, env, "arm-b-settings", MODE="live", PR_NUMBER="1008", GH_REPO="o/r", FAKE_PR_BODY=body)
    assert res.returncode == 0, res.stderr
    assert _calls(env, "gh") == ["gh pr view 1008 --repo o/r --json body --jq .body"]
    assert (repo / ".tmp" / "ab" / "arm-b.env").read_text().split() == ["AGNAV_TOP_K=15", "AGNAV_RRF_K=20"]


def test_only_ab_dir_is_uploaded_and_private_output_sits_beside_it():
    upload = next(s for s in _workflow()["jobs"]["ab"]["steps"] if s.get("name") == "Upload reports")
    assert upload["with"]["path"] == "${{ env.AB_DIR }}/"
    assert _workflow()["jobs"]["ab"]["env"]["AB_DIR"] == ".tmp/suitability-ab"
    assert 'PRIVATE_DIR="$AB_DIR.private"' in SCRIPT.read_text()


@pytest.mark.parametrize(
    "line, ok",
    [
        ('{"AGNAV_TOP_K": 5, "AGNAV_RRF_K": 3, "AGNAV_HEADING_REF_BOOST": 2.0}', True),
        ('{"AGNAV_TOP_K": 5, "AGNAV_RRF_K": 3}', False),
        ('{"AGNAV_TOP_K": 5, "AGNAV_RRF_K": 3, "AGNAV_HEADING_REF_BOOST": 2.0, "HF_TOKEN": 1}', False),
        ('{"AGNAV_TOP_K": "hf_secret", "AGNAV_RRF_K": 3, "AGNAV_HEADING_REF_BOOST": 2.0}', False),
        ('{"AGNAV_TOP_K": true, "AGNAV_RRF_K": 3, "AGNAV_HEADING_REF_BOOST": 2.0}', False),
        ('{"AGNAV_TOP_K": "15", "AGNAV_RRF_K": 3, "AGNAV_HEADING_REF_BOOST": 2.0}', False),
        ("hf_secret printed at exit", False),
        ("[5, 3, 2.0]", False),
    ],
)
def test_settings_json_passes_only_the_allowlisted_numbers(line, ok):
    assert (ab.settings_json(line) is not None) is ok


def test_settings_keys_match_the_shell_allowlist():
    import re

    allowed = re.search(r'^ALLOWED_KEYS="([^"]*)"', SCRIPT.read_text(), re.M).group(1).split()
    assert set(allowed) == ab.SETTINGS_KEYS


def test_a_probe_that_prints_something_else_never_reaches_the_artifact(tmp_path):
    repo, env = _workspace(tmp_path)
    extra = {"MODE": "live", "HF_TOKEN": "t0k", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15", "FAKE_SETTINGS_A": "hf_leaked_at_exit"}
    res = _ab(repo, env, "arm-b-settings", "start", **extra)
    assert res.returncode != 0
    assert "did not print the expected JSON" in res.stderr
    uploaded = repo / ".tmp" / "ab"
    assert not (uploaded / "settings-a.json").exists()
    assert "hf_leaked_at_exit" not in "".join(p.read_text() for p in uploaded.iterdir() if p.is_file())


def test_arms_bind_to_localhost_only(tmp_path):
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "arm-b-settings", "start", MODE="live", HF_TOKEN="t0k", PR_BODY="suitability-ab: AGNAV_TOP_K=15")
    assert res.returncode == 0, res.stderr
    runs = _calls(env, "docker run")
    assert len(runs) == 2 and all(" -p 127.0.0.1:" in run for run in runs)


def test_live_runs_install_the_browser_the_eval_drives():
    step = next(s for s in _workflow()["jobs"]["ab"]["steps"] if s.get("name") == "Install eval tools")
    assert 'if [ "$MODE" = live ]; then\n  python -m playwright install chromium --with-deps\nfi' in step["run"]


# --- input guards (#1008 review) ----------------------------------------------------


def test_arm_b_rejects_a_key_given_twice(tmp_path):
    res, env_file = _arm_b(tmp_path, "live", "suitability-ab: AGNAV_TOP_K=15 AGNAV_TOP_K=9")
    assert res.returncode != 0
    assert "AGNAV_TOP_K is given more than once" in res.stderr


def test_arm_b_accepts_the_app_bounds(tmp_path):
    res, env_file = _arm_b(tmp_path, "live", "suitability-ab: AGNAV_TOP_K=50 AGNAV_RRF_K=1000")
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_TOP_K=50\nAGNAV_RRF_K=1000\n"
    # Leading zeros are base 10, as the app's int() reads them, not octal.
    res, env_file = _arm_b(tmp_path, "live", "suitability-ab: AGNAV_TOP_K=08 AGNAV_RRF_K=0999")
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_TOP_K=08\nAGNAV_RRF_K=0999\n"


def test_arm_b_reads_the_first_marker_of_many_under_pipefail(tmp_path):
    # More matching text than a pipe buffer (~90 KB, near a PR body's limit): no stage may exit early.
    body = "suitability-ab: AGNAV_TOP_K=15\n" + "suitability-ab: AGNAV_TOP_K=9\n" * 3000
    res, env_file = _arm_b(tmp_path, "live", body)
    assert res.returncode == 0, res.stderr
    assert env_file == "AGNAV_TOP_K=15\n"


def test_trailing_slash_on_ab_dir_keeps_private_output_outside_it(tmp_path):
    repo, env = _workspace(tmp_path)
    env["AB_DIR"] = str(repo / ".tmp" / "ab") + "//"
    res = _ab(repo, env, "arm-b-settings", "start", MODE="rehearse")
    assert res.returncode == 0, res.stderr
    assert (repo / ".tmp" / "ab.private").is_dir()
    assert not list((repo / ".tmp" / "ab").rglob("*.raw"))


def test_stop_requires_a_valid_mode(tmp_path):
    res = _sh(tmp_path, "stop", MODE="")
    assert res.returncode != 0
    assert "MODE must be live or rehearse" in res.stderr
    assert not (tmp_path / "ab").exists()


def test_a_failed_arm_does_not_leave_the_other_running(tmp_path):
    repo, env = _workspace(tmp_path)
    extra = {"MODE": "live", "AB_RUNS": "1", "HF_TOKEN": "t0k", "PR_BODY": "suitability-ab: AGNAV_TOP_K=15"}
    assert _ab(repo, env, "arm-b-settings", "start", **extra).returncode == 0
    # Output to files, not pipes: run() then returns when bash exits, not when the last
    # child holding a pipe does, so an arm still running at exit shows up below.
    full = {**os.environ, **env, **extra, "FAKE_EVAL_FAIL_PORT": "7861", "FAKE_EVAL_SLOW_B": "1"}
    with open(tmp_path / "out", "w") as out, open(tmp_path / "err", "w") as err:
        code = subprocess.run(["bash", str(SCRIPT), "eval"], stdout=out, stderr=err, env=full, cwd=repo, timeout=SUBPROCESS_TIMEOUT).returncode
    assert code != 0
    assert "arm a run 1 wrote no report" in (tmp_path / "err").read_text()
    # Arm b had finished before the script failed.
    assert "done b-1.json" in Path(env["FAKE_LOG"]).read_text()


@pytest.mark.parametrize("rate", ["nan", "inf", "-0.1", "1.5"])
def test_max_error_rate_must_be_a_fraction(tmp_path, rate):
    a1 = _report(tmp_path, "a1", {"p1": True})
    b1 = _report(tmp_path, "b1", {"p1": True})
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path, [f"a={a1}", f"b={b1}"], extra=("--max-error-rate", rate))
    assert exc.value.code == 2


@pytest.mark.parametrize("name", ["prompt_id", "tier"])
def test_reserved_arm_names_are_refused(tmp_path, capsys, name):
    a1 = _report(tmp_path, "a1", {"p1": True})
    code, _, _ = _run(tmp_path, [f"a={a1}", f"{name}={a1}"], arms=("a=x", f"{name}=y"))
    assert code == 2
    assert "is reserved" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content, message",
    [
        ("[]", "has no results"),
        ("null", "has no results"),
        ('{"results": [{}]}', "lacks prompt_id or passed"),
        ('{"results": ["x"]}', "lacks prompt_id or passed"),
        ('{"results": [{"prompt_id": "p1"}]}', "lacks prompt_id or passed"),
        ('{"results": [{"passed": true}]}', "lacks prompt_id or passed"),
        ('{"results": [["prompt_id", "passed"]]}', "lacks prompt_id or passed"),
        ('{"results": [{"prompt_id": "p1", "passed": false, "failures": "transport_error: x"}]}', "failures is not a list"),
        ('{"results": [{"prompt_id": "p1", "passed": false, "failures": ""}]}', "failures is not a list"),
        ('{"results": [{"prompt_id": "p1", "passed": false, "failures": {}}]}', "failures is not a list"),
        ('{"results": [{"prompt_id": "p1", "passed": true}], "class_summary": [1]}', "class_summary is not"),
        ('{"results": [{"prompt_id": "p1", "passed": true}], "class_summary": []}', "class_summary is not"),
        ('{"results": [{"prompt_id": "p1", "passed": true}], "class_summary": 0}', "class_summary is not"),
        ('{"results": [{"prompt_id": "p1", "passed": true}], "class_summary": {"positive": [1]}}', "class_summary is not"),
        ('{"results": [{"prompt_id": "p1", "passed": true}], "class_summary": {"positive": {"passed": "x"}}}', "class_summary is not"),
        ('{"results": [{"prompt_id": "p1", "passed": true}], "class_summary": {"positive": {"total": true}}}', "class_summary is not"),
    ],
)
def test_malformed_reports_exit_2(tmp_path, capsys, content, message):
    bad = tmp_path / "bad.json"
    bad.write_text(content, encoding="utf-8")
    b1 = _report(tmp_path, "b1", {"p1": True})
    code, _, _ = _run(tmp_path, [f"a={bad}", f"b={b1}"])
    assert code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("content", ["[]", '{"prompts": []}', '{"prompts": [["id"]]}', '{"prompts": null}', '{"prompts": ["x"]}', '{"prompts": [{"tier": 1}]}', "{}"])
def test_malformed_prompts_exit_2(tmp_path, capsys, content):
    a1 = _report(tmp_path, "a1", {"p1": True})
    b1 = _report(tmp_path, "b1", {"p1": True})
    prompts = tmp_path / "bad-prompts.json"
    prompts.write_text(content, encoding="utf-8")
    argv = ["--prompts", str(prompts), "--arm", "a=x", "--arm", "b=y", "--report", f"a={a1}", "--report", f"b={b1}"]
    assert ab.main(argv) == 2
    assert "prompts" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1" + "0" * 400])
def test_settings_json_refuses_non_finite_numbers(value):
    line = f'{{"AGNAV_TOP_K": {value}, "AGNAV_RRF_K": 3, "AGNAV_HEADING_REF_BOOST": 2.0}}'
    assert ab.settings_json(line) is None


@pytest.mark.parametrize(
    "b, env, message",
    [
        ({**DEFAULTS, "AGNAV_TOP_K": 15}, "AGNAV_TOP_K\n", "is not KEY=number"),
        ({**DEFAULTS, "AGNAV_TOP_K": 15}, "AGNAV_TOP_K=abc\n", "is not KEY=number"),
        ({**DEFAULTS, "AGNAV_TOP_K": "abc"}, "AGNAV_TOP_K=15\n", "but the app resolved abc"),
        ({**DEFAULTS, "AGNAV_HEADING_REF_BOOST": float("inf")}, "AGNAV_HEADING_REF_BOOST=inf\n", "is not KEY=number"),
        ({**DEFAULTS, "AGNAV_TOP_K": float("inf")}, "AGNAV_TOP_K=15\n", "but the app resolved inf"),
    ],
)
def test_check_settings_reports_bad_values_instead_of_crashing(tmp_path, capsys, b, env, message):
    assert _settings(tmp_path, DEFAULTS, b, env) == 1
    assert message in capsys.readouterr().err


def test_check_settings_reports_a_non_object_file(tmp_path, capsys):
    pa, pb, pe = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "b.env"
    pa.write_text("[]")
    pb.write_text(json.dumps(DEFAULTS))
    pe.write_text("AGNAV_TOP_K=15\n")
    assert ab.main(["check-settings", str(pa), str(pb), str(pe)]) == 1
    assert "must each hold a JSON object" in capsys.readouterr().err


@pytest.mark.parametrize("rate", ["0", "1"])
def test_max_error_rate_bounds_are_inclusive(tmp_path, rate):
    a1 = _report(tmp_path, "a1", {"p1": True})
    b1 = _report(tmp_path, "b1", {"p1": True})
    code, _, _ = _run(tmp_path, [f"a={a1}", f"b={b1}"], extra=("--max-error-rate", rate))
    assert code == 0


@pytest.mark.parametrize("ab_dir", ["/", "//"])
def test_ab_dir_of_root_is_refused(tmp_path, ab_dir):
    res = _sh(tmp_path, "stop", MODE="rehearse", AB_DIR=ab_dir)
    assert res.returncode != 0
    assert "must not be / or empty" in res.stderr


def test_huge_numbers_are_rejected_not_crashed_on(tmp_path, capsys):
    assert ab._number(10**400) is None
    b = {**DEFAULTS, "AGNAV_TOP_K": 10**400}
    pa, pb, pe = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "b.env"
    pa.write_text(json.dumps(DEFAULTS))
    pb.write_text(json.dumps(b))
    pe.write_text("AGNAV_TOP_K=15\n")
    assert ab.main(["check-settings", str(pa), str(pb), str(pe)]) == 1
    assert "but the app resolved 1000" in capsys.readouterr().err


@pytest.mark.parametrize("runs", ["0", "10", "x"])
def test_eval_refuses_a_run_count_outside_1_to_9(tmp_path, runs):
    res = _sh(tmp_path, "eval", MODE="rehearse", AB_RUNS=runs)
    assert res.returncode != 0
    assert "AB_RUNS must be 1-9" in res.stderr


@pytest.mark.parametrize("arm", ["a=", "=x", "a= "])
def test_arm_with_an_empty_name_or_label_exits_2(tmp_path, capsys, arm):
    a1 = _report(tmp_path, "a1", {"p1": True})
    code, _, _ = _run(tmp_path, [f"a={a1}", f"b={a1}"], arms=("b=y", arm))
    assert code == 2
    assert "--arm must be <arm>=<value>" in capsys.readouterr().err


def test_stop_removes_both_arms(tmp_path):
    repo, env = _workspace(tmp_path)
    res = _ab(repo, env, "stop", MODE="rehearse")
    assert res.returncode == 0, res.stderr
    assert {"docker rm -f ab-a", "docker rm -f ab-b"} <= set(_calls(env, "docker rm"))


def test_reports_may_omit_or_null_failures_and_class_summary(tmp_path):
    for i, extra in enumerate(({}, {"class_summary": None}, {"class_summary": {}})):
        a1 = tmp_path / f"a{i}.json"
        a1.write_text(json.dumps({"mode": "live", "results": [{"prompt_id": "p1", "passed": True, "failures": None}], **extra}))
        b1 = _report(tmp_path, f"b{i}", {"p1": True})
        code, _, _ = _run(tmp_path, [f"a={a1}", f"b={b1}"])
        assert code == 0, extra
