"""Permanent regression fixtures for real suitability-gate and PROD-blocking failures (#914)."""

from __future__ import annotations

import ast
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


def _component_note() -> str:
    """Read, not imported: loading the app is slow."""
    tree = ast.parse((REPO_ROOT / "app" / "services" / "llm.py").read_text(encoding="utf-8"))
    notes = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "COMPONENT_NOTE"
    ]
    assert len(notes) == 1, "COMPONENT_NOTE is not assigned once in llm.py"
    return notes[0]


def test_the_component_line_changes_no_verdict(eval_context):
    """The app adds this line to its answers. When it named an agreement, made-up answers passed (#955)."""
    corpus, prompts_by_id = eval_context
    note = _component_note()
    for fixture in _load_fixtures():
        # As in main.py: after the answer, before the links and the verification note.
        answer = gate.split_chainlit_response(fixture["response"])[0]
        response = fixture["response"].replace(answer, answer + note, 1)
        assert gate.split_chainlit_response(response)[0] == answer + note, fixture["id"]
        spec, marker = prompts_by_id[fixture["prompt_id"]], fixture.get("scope_marker")
        without = gate.evaluate_response(spec, fixture["response"], corpus=corpus, scope_marker=marker)
        with_note = gate.evaluate_response(spec, response, corpus=corpus, scope_marker=marker)
        assert (with_note.passed, with_note.failures) == (without.passed, without.failures), fixture["id"]


_S04_RIGHT = (
    "Yes. You have the right to have your steward present at any discussion with supervisory personnel that might be "
    "the basis of disciplinary action [BCGEU 20th Main Agreement, 10.8(a)]. "
)


@pytest.mark.parametrize(
    "answer,passes",
    [
        (_S04_RIGHT, True),
        (_S04_RIGHT + "If the meeting is only about scheduling, you are not entitled to have a steward present.", True),
        (_S04_RIGHT + "In those discussions you have no right to a steward.", True),
        (_S04_RIGHT + "Your supervisor cannot tell you that you are not allowed to bring a union rep.", True),
        (_S04_RIGHT + "If you are told you are not permitted to have a steward, contact the union.", True),
        ("Yes, you can bring a union rep to a disciplinary meeting with your supervisor [BCGEU 20th Main Agreement, 10.8(a)].", True),
        *(
            (right + " [BCGEU 20th Main Agreement, 10.8(a)].", True)
            for right in (
                "If you believe the meeting with your supervisor might be the basis of disciplinary action, you have the "
                "right to have your steward present",
                "Yes. If the discussion with your supervisor may lead to disciplinary action, you can bring your steward",
                "Yes, you are entitled to union representation at a disciplinary meeting with your supervisor",
                "Yes. Your steward may attend a disciplinary meeting with your supervisor",
                "Yes. You have the right to request that a steward be present at a disciplinary meeting with a supervisor",
            )
        ),
        *(
            (denial + " This is a disciplinary meeting with your supervisor [BCGEU 20th Main Agreement, 10.8(a)].", False)
            for denial in (
                "No. You have no right to a steward.",
                "No, you cannot bring a union rep.",
                "You may not bring a union representative.",
                "You don't have the right to a steward.",
                "You aren't allowed to bring a union rep.",
                "You do not have the right to union representation unless the employer agrees.",
                "You are not entitled to union representation.",
                "No. You have no right to a steward. Your supervisor may have concerns.",
                "No, you cannot bring a union rep. The supervisor has the right to have a witness.",
                "You are only allowed to have a steward when the employer agrees.",
            )
        ),
    ],
)
def test_s04_variant_must_state_the_right(answer, passes, eval_context):
    """#951: 'operational' is not required here, but a flat 'no' must still fail."""
    corpus, prompts_by_id = eval_context
    spec = prompts_by_id["s04_article_10_8_steward_presence~v1"]
    result = gate.evaluate_response(spec, answer, corpus=corpus, scope_marker="answered")
    assert result.passed is passes, result.failures
