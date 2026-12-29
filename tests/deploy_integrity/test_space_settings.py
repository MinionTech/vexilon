"""Tests for applying common Space settings (.github/space.toml) + CLI overrides."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / ".github" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import apply_space_settings as settings  # noqa: E402


class FakeApi:
    def __init__(self, *, visibility="public", hardware="cpu-basic", sleep=172800, variables=None):
        self.visibility, self.hardware, self.sleep = visibility, hardware, sleep
        self.variables = variables if variables is not None else {}
        self.calls: list[tuple[str, dict]] = []

    def space_info(self, repo_id):
        return SimpleNamespace(private=(self.visibility == "private"), visibility=self.visibility)

    def get_space_runtime(self, repo_id):
        return SimpleNamespace(
            hardware=SimpleNamespace(value=self.hardware),
            requested_hardware=SimpleNamespace(value=self.hardware),
            sleep_time=None,
            raw={"gcTimeout": self.sleep},
        )

    def get_space_variables(self, repo_id):
        return {k: SimpleNamespace(value=v) for k, v in self.variables.items()}

    def update_repo_settings(self, **kw):
        self.calls.append(("update_repo_settings", kw))

    def request_space_hardware(self, **kw):
        self.calls.append(("request_space_hardware", kw))

    def set_space_sleep_time(self, **kw):
        self.calls.append(("set_space_sleep_time", kw))

    def add_space_variable(self, **kw):
        self.calls.append(("add_space_variable", kw))

    def add_space_secret(self, **kw):
        self.calls.append(("add_space_secret", kw))


_BASE = {"visibility": "public", "hardware": "cpu-basic", "sleep_seconds": 172800}


def _cfg(repo="a/test", **variables):
    return {**_BASE, "spaces": {repo: {"variables": variables}}}


def test_noop_when_live_matches_and_preserves_undeclared_vars():
    api = FakeApi(variables={"GOATCOUNTER_CODE": "site", "UNRELATED": "keep"})
    applied = settings.apply_space_settings(
        repo="a/test", config=_cfg(GOATCOUNTER_CODE="site"), secret_names=[], dry_run=False, environ={"HF_TOKEN": "tok"}, api=api,
    )
    assert applied == [] and api.calls == []


def test_applies_only_changed_settings_and_variables():
    api = FakeApi(visibility="private", variables={"MODE": "same"})
    applied = settings.apply_space_settings(
        repo="a/test", config=_cfg(GOATCOUNTER_CODE="site", MODE="same"), secret_names=[], dry_run=False, environ={"HF_TOKEN": "tok"}, api=api,
    )
    assert applied == ["visibility=public", "var:GOATCOUNTER_CODE"]
    assert api.calls == [
        ("update_repo_settings", {"repo_id": "a/test", "visibility": "public", "repo_type": "space"}),
        ("add_space_variable", {"repo_id": "a/test", "key": "GOATCOUNTER_CODE", "value": "site"}),
    ]


def test_common_config_and_cli_override_in_dry_run(capsys):
    code = settings.main(["--repo", "bcgeu/navigator-test", "--hardware", "cpu-upgrade", "--sleep-seconds", "3600", "--dry-run"], environ={})
    assert code == 0
    out = capsys.readouterr().out
    assert "hardware=cpu-upgrade" in out and "sleep_seconds=3600" in out


def test_rejects_custom_sleep_on_cpu_basic(capsys):
    assert settings.main(["--repo", "bcgeu/navigator-test", "--sleep-seconds", "3600", "--dry-run"], environ={}) == 1
    assert "cpu-basic" in capsys.readouterr().err


def test_rejects_hf_token_and_missing_secrets(capsys):
    for name, environ, message in (("HF_TOKEN", {"HF_TOKEN": "x"}, "deploy credential"), ("OTHER", {}, "Missing Space secret")):
        assert settings.main(["--repo", "bcgeu/navigator-test", "--secret", name, "--dry-run"], environ=environ) == 1
        assert message in capsys.readouterr().err


def test_workflows_apply_both_spaces_and_never_read_github_variables():
    workflows = REPO_ROOT / ".github" / "workflows"
    for name, flag in (("merge.yml", ""), ("pr.yml", " --dry-run")):  # deploys apply, pull requests only rehearse
        text = (workflows / name).read_text()
        for repo in ("bcgeu/navigator-test", "bcgeu/navigator"):
            assert re.search(rf"apply_space_settings\.py --repo {repo}{flag}$", text, re.MULTILINE), (name, repo)
    # Config is code: it belongs in space.toml or a workflow, where a pull request can review it.
    readers = [path.name for path in workflows.glob("*.y*ml") if re.search(r"\bvars\s*[.)\[]", path.read_text())]
    assert readers == []


def test_committed_space_variables_are_consistent():
    spaces = tomllib.loads((REPO_ROOT / ".github" / "space.toml").read_text())["spaces"]
    assert spaces.keys() == {"bcgeu/navigator-test", "bcgeu/navigator"}
    test, prod = (spaces[repo]["variables"] for repo in ("bcgeu/navigator-test", "bcgeu/navigator"))
    # The Space keeps variables that are no longer listed, so both must list the same names.
    assert test.keys() == prod.keys()
    # What the app accepts as a site code (get_goatcounter_code): on for PROD, off for TEST.
    site_code = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
    assert site_code.fullmatch(prod["GOATCOUNTER_CODE"]) and not site_code.fullmatch(test["GOATCOUNTER_CODE"])
    for variables in (test, prod):
        assert variables["AGNAV_FULL_AGREEMENT"] in ("true", "false")
        if variables["AGNAV_FULL_AGREEMENT"] == "true":
            assert variables["AGNAV_HF_PROVIDER"] != "fastest", "without one fixed provider, most answers start slowly"
        assert variables["AGNAV_SELECTED_ARTICLES"] in ("true", "false")
        if variables["AGNAV_SELECTED_ARTICLES"] == "true":
            assert variables["AGNAV_FULL_AGREEMENT"] == "true", "the app refuses to start with only this one on"


def test_committed_variables_reach_only_their_own_space():
    config = {**_BASE, "spaces": {"a/test": {"variables": {"MODE": "true"}}, "a/prod": {"variables": {"MODE": "false"}}}}
    for repo, live, value in (("a/test", "false", "true"), ("a/prod", "true", "false")):
        api = FakeApi(variables={"MODE": live})
        settings.apply_space_settings(repo=repo, config=config, secret_names=[], dry_run=False, environ={"HF_TOKEN": "tok"}, api=api)
        assert api.calls == [("add_space_variable", {"repo_id": repo, "key": "MODE", "value": value})]


@pytest.mark.parametrize("repo, variables, message", [
    ("a/other", {"MODE": "true"}, "No \\[spaces"),
    ("a/test", {"MODE": True}, "quoted text"),
    ("a/test", {"HF_TOKEN": "x"}, "deploy credential"),
])
def test_rejects_bad_committed_variables(repo, variables, message):
    config = _cfg(**variables)
    with pytest.raises(settings.ApplyError, match=message):
        settings.apply_space_settings(repo=repo, config=config, secret_names=[], dry_run=True, environ={})


def test_rejects_a_config_with_no_space_sections():
    with pytest.raises(settings.ApplyError, match="No \\[spaces"):
        settings.apply_space_settings(repo="a/test", config=_BASE, secret_names=[], dry_run=True, environ={})
