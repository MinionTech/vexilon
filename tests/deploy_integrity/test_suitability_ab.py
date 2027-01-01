"""Tests for the pass-rate table (.github/scripts/suitability_ab.py) and the PR job that asks
prompt-sensitive questions (.github/scripts/eval_pr_prompts.sh, eval-prompts in pr.yml)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import suitability_ab as ab  # noqa: E402

SCRIPT = SCRIPT_DIR / "eval_pr_prompts.sh"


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
    assert md.startswith("# This run broke")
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
    # A dead app's remaining prompts are never asked. They are errors too, not wrong answers.
    many = {"prompts": [{"id": f"p{i}", "query": "q", "expected_type": "positive"} for i in range(5)]}
    stopped = gate.run_live_suite(many, base_url="http://x", retries=0, query_fn=no_transport)
    assert stopped[-1].failures[0].startswith("not_run")
    assert all(ab.is_error({"failures": r.failures}) for r in stopped)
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
        (["a={a1}", "b={b1}"], ("a=x",), "undeclared arm(s): b"),
        ([], (), "at least one --arm"),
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


@pytest.mark.parametrize("rate", ["0", "1"])
def test_max_error_rate_bounds_are_inclusive(tmp_path, rate):
    a1 = _report(tmp_path, "a1", {"p1": True})
    b1 = _report(tmp_path, "b1", {"p1": True})
    code, _, _ = _run(tmp_path, [f"a={a1}", f"b={b1}"], extra=("--max-error-rate", rate))
    assert code == 0


@pytest.mark.parametrize("arm", ["a=", "=x", "a= "])
def test_arm_with_an_empty_name_or_label_exits_2(tmp_path, capsys, arm):
    a1 = _report(tmp_path, "a1", {"p1": True})
    code, _, _ = _run(tmp_path, [f"a={a1}", f"b={a1}"], arms=("b=y", arm))
    assert code == 2
    assert "--arm must be <arm>=<value>" in capsys.readouterr().err


def test_reports_may_omit_or_null_failures_and_class_summary(tmp_path):
    for i, extra in enumerate(({}, {"class_summary": None}, {"class_summary": {}})):
        a1 = tmp_path / f"a{i}.json"
        a1.write_text(json.dumps({"mode": "live", "results": [{"prompt_id": "p1", "passed": True, "failures": None}], **extra}))
        b1 = _report(tmp_path, f"b{i}", {"p1": True})
        code, _, _ = _run(tmp_path, [f"a={a1}", f"b={b1}"])
        assert code == 0, extra


def test_a_single_arm_lists_every_prompt(tmp_path):
    r1 = _report(tmp_path, "r1", {"p1": True, "p2": False})
    r2 = _report(tmp_path, "r2", {"p1": True, "p2": True})
    code, md, _ = _run(tmp_path, [f"pr={r1}", f"pr={r2}"], arms=("pr=this PR's image",))
    assert code == 0
    assert "## Suitability sample\n" in md
    assert "| `p1` | 2/2 |" in md and "| `p2` | 1/2 |" in md
    assert "differs" not in md


# --- eval-prompts job -----------------------------------------------------------------

FAKE_DOCKER = """#!/bin/bash
echo "docker $*" >> "$CALLS"
[ "$1" = inspect ] && echo "${FAKE_RUNNING:-true}"
exit 0
"""
FAKE_PYTHON = """#!/bin/bash
echo "python $*" >> "$CALLS"
[[ "$1" == *eval_test_space.py ]] || exec "$REAL_PYTHON" "$@"
while [ "$1" != --json-report ]; do shift; done
# With FAKE_TOGETHER, a pass only answers once every pass has started.
touch "$2.started"
if [ -n "${FAKE_TOGETHER:-}" ]; then
    for _ in $(seq 100); do [ "$(ls "${2%/*}"/*.started | wc -l)" = "$RUNS" ] && break; sleep 0.1; done
    [ "$(ls "${2%/*}"/*.started | wc -l)" = "$RUNS" ] || exit 1
fi
[ -n "${FAKE_NO_REPORT:-}" ] || printf '%s' "$FAKE_REPORT" > "$2"
printf '%s\n' "  - PASS s06: fine" "      WARN: slow" "  - FAIL s07: bad" "      FAIL: missing_factual_anchor" "      EXCERPT: bad answer"
exit 1
"""


def _eval_prompts(tmp_path, failures=(), **extra):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"docker": FAKE_DOCKER, "python": FAKE_PYTHON, "curl": "#!/bin/bash\nexit ${FAKE_CURL:-0}\n"}.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    report = {"mode": "live", "results": [{"prompt_id": "s06", "passed": not failures, "failures": list(failures)}]}
    env = {
        **os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(tmp_path / "calls"), "REAL_PYTHON": sys.executable,
        "FAKE_REPORT": json.dumps(report), "OUT": str(tmp_path / "out"), "IMAGE": "img@sha256:1", "HF_TOKEN": "secret",
        "RUNS": "2", "POLL_SECONDS": "0", "PASS_GAP_SECONDS": "0", **extra,
    }
    result = subprocess.run([str(SCRIPT)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls").read_text() if (tmp_path / "calls").exists() else ""
    return result, calls


def test_eval_prompts_scores_wrong_answers_without_failing(tmp_path):
    result, calls = _eval_prompts(tmp_path, failures=["missing_factual_anchor: x"])
    assert result.returncode == 0, result.stderr
    assert "0/2 (0.0%)" in (tmp_path / "out" / "table.md").read_text()
    assert calls.count("eval_test_space.py") == 2
    assert "SPACE_ID=eval-prompts" in calls and "docker rm -f eval-prompts" in calls
    assert "secret" not in calls  # passed by name, never on a command line
    assert "-p 127.0.0.1:7861:7860" in calls
    # The app must run as TEST does: without these it answers from excerpts, not whole articles.
    spaces = tomllib.loads((REPO_ROOT / ".github" / "space.toml").read_text())["spaces"]
    variables = spaces["bcgeu/navigator-test"]["variables"]
    assert variables["AGNAV_SELECTED_ARTICLES"] == "true"
    for name, value in variables.items():
        assert f"-e {name}={value} " in calls
    assert "--max-error-rate 0.1" in calls
    asked = re.findall(r"--only (.*?) --json-report", calls)  # without it, a run asks all 69
    assert [len(ids.split()) for ids in asked] == [13, 13]


def test_eval_prompts_overlaps_the_passes(tmp_path):
    result, _ = _eval_prompts(tmp_path, FAKE_TOGETHER="1")
    assert result.returncode == 0, result.stderr
    assert "2/2 (100.0%)" in (tmp_path / "out" / "table.md").read_text()


def test_eval_prompts_starts_the_passes_apart(tmp_path):
    started = [tmp_path / "out" / f"{run}.json.started" for run in (1, 2)]
    _eval_prompts(tmp_path, PASS_GAP_SECONDS="1")
    assert started[1].stat().st_mtime - started[0].stat().st_mtime > 0.5


def test_eval_prompts_shows_failed_answers_and_only_those(tmp_path):
    result, _ = _eval_prompts(tmp_path, failures=["missing_factual_anchor: x"])
    shown = result.stdout.split("::group::Failed answers\n")[1].split("::endgroup::")[0].splitlines()
    assert shown == ["  - FAIL s07: bad", "      FAIL: missing_factual_anchor", "      EXCERPT: bad answer"] * 2


def test_eval_prompts_fails_when_the_answers_are_errors(tmp_path):
    result, _ = _eval_prompts(tmp_path, failures=["runtime_error_banner: x"])
    assert result.returncode == 3


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"IMAGE": ""}, "IMAGE is empty"),
        ({"HF_TOKEN": ""}, "HF_TOKEN is empty"),
        ({"FAKE_CURL": "1", "FAKE_RUNNING": "false"}, "exited before serving"),
        ({"FAKE_CURL": "1", "READY_SECONDS": "0"}, "did not answer /api/health"),
        ({"FAKE_NO_REPORT": "1"}, "wrote no report"),
    ],
)
def test_eval_prompts_fails_loudly(tmp_path, extra, message):
    result, _ = _eval_prompts(tmp_path, **extra)
    assert result.returncode == 1
    assert message in result.stderr


def test_eval_prompts_asks_questions_the_suite_has(tmp_path):
    import eval_test_space as gate

    block = re.search(r"^QUESTIONS=\(\n(.*?)^\)", SCRIPT.read_text(), re.S | re.M)
    questions = block.group(1).split()
    assert len(questions) == 13
    report = tmp_path / "r.json"
    prompts = REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json"
    argv = ["--prompts", str(prompts), "--data-dir", str(REPO_ROOT / "app" / "data"), "--dry-run", "--json-report", str(report), "--only"]
    assert gate.main([*argv, *questions]) == 0
    assert [r["prompt_id"] for r in json.loads(report.read_text())["results"]] == questions
    assert gate.main([*argv, "s99_missing"]) == 1


def test_eval_prompts_job_runs_on_prompt_files_and_never_for_forks():
    workflow = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text())
    job = workflow["jobs"]["eval-prompts"]
    assert "needs.check.outputs.prompts == 'true'" in job["if"]
    assert "head.repo.full_name == github.repository" in job["if"]
    # It measures and never blocks, so the merge check must not wait for it. Every other job blocks.
    assert set(workflow["jobs"]) - set(workflow["jobs"]["results"]["needs"]) == {"eval-prompts", "results"}
    checkout = job["steps"][0]["with"]
    assert checkout == {"ref": "${{ github.event.pull_request.head.sha }}", "persist-credentials": False}
    holders = [step["name"] for step in job["steps"] if "HF_INFERENCE_TOKEN" in str(step)]
    assert holders == ["Ask and score"]
    assert "HF_INFERENCE_TOKEN" not in str({k: v for k, v in workflow["jobs"].items() if k != "eval-prompts"})
