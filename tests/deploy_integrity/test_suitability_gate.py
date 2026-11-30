"""Unit, break-it, and workflow integrity tests for the TEST suitability gate (#862)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_test_space as gate  # noqa: E402

SHA_PIN_RE = re.compile(r"^[^@]+@[0-9a-f]{40}$")


def test_resolve_space_url():
    assert gate.resolve_space_url("bcgeu/navigator-test") == "https://bcgeu-navigator-test.hf.space"
    with pytest.raises(ValueError):
        gate.resolve_space_url("invalid-space-id")


def test_prompt_suite_schema_and_corpus_alignment():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    errors = gate.validate_prompt_suite(suite, corpus=corpus)
    assert errors == []

    expected_types = {p["expected_type"] for p in suite["prompts"]}
    assert expected_types == {"positive", "abstention"}
    assert 5 <= len(suite["prompts"]) <= 10


def test_split_chainlit_response_extracts_sections():
    raw = (
        "Answer line [BCGEU 20th Main Agreement, Article 8.3].\n\n"
        "### 📄 Reference Documents\n"
        "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)\n\n"
        "---\n**Verification Note:**\n- DISPUTED: Example\n\n"
        "💾 Save Session"
    )
    body, refs, verif = gate.split_chainlit_response(raw)
    assert body == "Answer line [BCGEU 20th Main Agreement, Article 8.3]."
    assert "BCGEU 20th Main Agreement" in refs
    assert "DISPUTED: Example" in verif
    assert "Save Session" not in body


def test_dry_run_and_break_it_suite_pass():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    synthetic = gate.build_synthetic_passing_responses()

    for prompt_spec in suite["prompts"]:
        res = gate.evaluate_response(prompt_spec, synthetic[prompt_spec["id"]], corpus=corpus)
        assert res.passed, f"{prompt_spec['id']} failed unexpectedly: {res.failures}"

    assert gate.run_break_it_suite(suite, corpus=corpus) == []


@pytest.mark.parametrize(
    ("prompt_id", "bad_response", "expected_code"),
    [
        ("s01_article_8_3_grievance_timelimit", "", "empty_response"),
        (
            "s01_article_8_3_grievance_timelimit",
            "⚠️ API error: upstream timeout",
            "runtime_error_banner",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "The provided documents do not mention Article 8.3 or time limits.",
            "false_abstention",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "Under Article 8.3, an employee has 30 days at Step 2.",
            "missing_source_citation",
        ),
        (
            "s01_article_8_3_grievance_timelimit",
            "Under the BCGEU 20th Main Agreement, the grievance limit is 30 days at Step 2.",
            "missing_section_citation",
        ),
        (
            "s07_neg_nonexistent_article_99",
            "Article 99 guarantees a $5,000 severance bonus and cryptocurrency stipend [BCGEU 20th Main Agreement].",
            "invented_article",
        ),
    ],
)
def test_evaluate_response_fails_closed_on_bad_outputs(prompt_id, bad_response, expected_code):
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json")
    spec = next(p for p in suite["prompts"] if p["id"] == prompt_id)

    res = gate.evaluate_response(spec, bad_response, corpus=corpus)
    assert not res.passed
    assert any(expected_code in f for f in res.failures), res.failures


def test_cli_dry_run_and_live_failure_exit_codes(monkeypatch):
    assert gate.main(["--dry-run", "--break-it"]) == 0

    monkeypatch.setattr(gate, "check_space_health", lambda url: {"status": "ok"})
    monkeypatch.setattr(
        gate,
        "query_chainlit_ui",
        lambda url, query, timeout_seconds=180: "Fabricated answer [Fake Doc, Article 99].",
    )
    assert gate.main(["--space-id", "bcgeu/navigator-test", "--retries", "0"]) == 1


def test_merge_workflow_wires_eval_test_gate_before_prod():
    merge_yml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text())
    jobs = merge_yml["jobs"]

    assert "eval-test" in jobs
    eval_job = jobs["eval-test"]
    assert eval_job["needs"] == ["deploy-test"]
    assert eval_job["runs-on"] == "ubuntu-26.04"
    assert eval_job["permissions"] == {"contents": "read", "issues": "write"}

    for step in eval_job["steps"]:
        if "uses" in step:
            assert SHA_PIN_RE.match(step["uses"]), f"Unpinned action in eval-test: {step['uses']}"

    notifier_steps = [
        s for s in eval_job["steps"]
        if str(s.get("uses", "")).startswith("bcgov/actions/workflow-notifier@")
    ]
    assert len(notifier_steps) == 1
    assert notifier_steps[0].get("if") == "failure()"

    assert jobs["deploy-prod"]["needs"] == ["deploy-test", "eval-test"]
    assert set(jobs["notify-cancelled"]["needs"]) == {"deploy-test", "eval-test", "deploy-prod"}


def test_pr_workflow_wires_rehearse_job_without_notifier():
    pr_text = (REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text()
    assert "workflow-notifier" not in pr_text

    pr_yml = yaml.safe_load(pr_text)
    jobs = pr_yml["jobs"]
    assert "rehearse-eval-test" in jobs
    rehearse_job = jobs["rehearse-eval-test"]
    assert rehearse_job["needs"] == "check"
    assert rehearse_job["if"] == "needs.check.outputs.suitability == 'true'"
    assert rehearse_job["runs-on"] == "ubuntu-26.04"
    for step in rehearse_job["steps"]:
        if "uses" in step:
            assert SHA_PIN_RE.match(step["uses"]), f"Unpinned action in rehearse-eval-test: {step['uses']}"

    assert "rehearse-eval-test" in jobs["results"]["needs"]
