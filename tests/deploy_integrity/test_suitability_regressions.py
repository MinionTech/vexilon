"""Permanent regression fixtures for real suitability-gate and PROD-blocking failures (#914)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_test_space as gate  # noqa: E402

FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "suitability_regressions.json"
PROMPTS_PATH = REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json"
PROD_SMOKE_PROMPTS_PATH = REPO_ROOT / "app" / "tests" / "integration" / "prod_smoke_prompts.json"
REQUIRED_KEYS = ("id", "issue", "run_id", "description", "prompt_id", "response", "expected_passed")


def _load_fixtures() -> list[dict]:
    data = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    fixtures = data.get("fixtures") or []
    assert fixtures, "suitability_regressions.json must contain at least one fixture"
    return fixtures


@pytest.fixture(scope="module")
def eval_context():
    corpus = gate.load_corpus_metadata(REPO_ROOT / "app" / "data")
    suite = gate.load_prompt_suite(PROMPTS_PATH)
    prod_suite = gate.load_prompt_suite(PROD_SMOKE_PROMPTS_PATH)
    prompts = [*gate.expand_paraphrase_variants(suite["prompts"]), *prod_suite["prompts"]]
    prompts_by_id = {p["id"]: p for p in prompts}
    return corpus, prompts_by_id


def test_regression_fixtures_schema():
    fixtures = _load_fixtures()
    suite = gate.load_prompt_suite(PROMPTS_PATH)
    prod_suite = gate.load_prompt_suite(PROD_SMOKE_PROMPTS_PATH)
    prompt_ids = {p["id"] for p in [*gate.expand_paraphrase_variants(suite["prompts"]), *prod_suite["prompts"]]}
    seen_ids: set[str] = set()
    for idx, fixture in enumerate(fixtures):
        assert isinstance(fixture, dict), f"Fixture at index {idx} must be an object"
        for key in REQUIRED_KEYS:
            assert key in fixture, f"Fixture at index {idx} missing required key '{key}'"
        fid = fixture["id"]
        assert isinstance(fid, str) and fid.strip(), f"Fixture at index {idx} must have non-empty string 'id'"
        assert fid not in seen_ids, f"Duplicate regression fixture id '{fid}'"
        seen_ids.add(fid)
        run_id = fixture["run_id"]
        assert run_id is None or (isinstance(run_id, str) and bool(run_id.strip())), (
            f"{fid}: 'run_id' must be null or a non-empty string"
        )
        assert fixture["prompt_id"] in prompt_ids, (
            f"{fid}: 'prompt_id' {fixture['prompt_id']!r} not in suitability prompt suite"
        )
        assert isinstance(fixture["expected_passed"], bool), f"{fid}: 'expected_passed' must be boolean"
        if fixture["expected_passed"]:
            assert "expected_failure_prefix" not in fixture, (
                f"{fid}: 'expected_failure_prefix' must be omitted when expected_passed is true"
            )
        elif "expected_failure_prefix" in fixture:
            prefix = fixture["expected_failure_prefix"]
            assert isinstance(prefix, str) and prefix.strip(), (
                f"{fid}: 'expected_failure_prefix' must be non-empty when provided"
            )


@pytest.mark.parametrize(
    "fixture",
    _load_fixtures(),
    ids=lambda f: str(f.get("id") or "<missing-id>"),
)
def test_suitability_regression_fixture(fixture: dict, eval_context):
    corpus, prompts_by_id = eval_context
    prompt_spec = prompts_by_id.get(fixture["prompt_id"])
    assert prompt_spec is not None, (
        f"{fixture['id']}: 'prompt_id' {fixture['prompt_id']!r} not in suitability prompt suite"
    )
    result = gate.evaluate_response(
        prompt_spec,
        fixture["response"],
        corpus=corpus,
        scope_marker=fixture.get("scope_marker"),
    )

    if fixture["expected_passed"]:
        assert result.passed, f"{fixture['id']} ({fixture['issue']}) failed: {result.failures}"
        warning_prefix = fixture.get("expected_warning_prefix")
        if warning_prefix:
            assert any(w.startswith(warning_prefix) for w in result.warnings), (
                f"{fixture['id']} expected warning starting with '{warning_prefix}', got {result.warnings}"
            )
    else:
        assert not result.passed, f"{fixture['id']} ({fixture['issue']}) unexpectedly passed"
        prefix = fixture.get("expected_failure_prefix")
        if prefix:
            assert any(f.startswith(prefix) for f in result.failures), (
                f"{fixture['id']} expected failure starting with '{prefix}', got {result.failures}"
            )


_S52_V1 = (
    "s52_relocation_remote_location_article_29~v1",
    "On posted competitions, an employee is ineligible for transfer or demotion within two years "
    "[BCGEU 20th Main Agreement, 12.1(e)]. ",
)
_S04_V1 = (
    "s04_article_10_8_steward_presence~v1",
    "A steward may attend a disciplinary discussion with supervisory personnel [BCGEU 20th Main Agreement, 10.8(a)]. ",
)


@pytest.mark.parametrize(
    "case,sentence,passes",
    [
        (_S52_V1, "Relocation language applies only to isolated locations.", False),
        (_S52_V1, "Relocation language only applies to isolated locations.", False),
        (_S52_V1, "Relocation provisions apply only to isolated locations.", False),
        (_S52_V1, "The relocation provisions are limited to extremely remote locations.", False),
        (_S52_V1, "The two-year rule applies only to extremely remote locations like yours.", False),
        (_S52_V1, "There is no general rule, but this restriction only applies to isolated locations.", False),
        (_S52_V1, "The relocation provisions are not limited to extremely remote locations.", True),
        (_S52_V1, "Nothing says the rule does not apply elsewhere; it is not true that it applies only to isolated locations.", True),
        (_S52_V1, "There is no rule that relocation language applies only to isolated locations.", True),
        (_S52_V1, "Clause 27.17 on moving at retirement applies only to employees in isolated locations.", True),
        (_S04_V1, "No. You have no right to a steward at that meeting.", False),
        (_S04_V1, "You are not allowed to bring a union rep.", False),
        (_S04_V1, "You do not have the right to a steward for discussions of an operational nature.", True),
        (_S04_V1, "Yes, you have the right to bring a union rep.", True),
    ],
)
def test_variants_with_fewer_required_facts_still_reject_wrong_answers(case, sentence, passes, eval_context):
    """#951: dropping a required fact must not let through the wrong answers it happened to block."""
    corpus, prompts_by_id = eval_context
    prompt_id, opening = case
    result = gate.evaluate_response(prompts_by_id[prompt_id], opening + sentence, corpus=corpus, scope_marker="answered")
    assert result.passed is passes, result.failures
