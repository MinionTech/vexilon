"""Tests for the local suitability comparison: the twin profile in compose.yml and
.github/scripts/twin_eval.sh (#1002)."""

import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "twin_eval.sh"


def _run(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "TWIN_PROMPTS")}
    env |= {"TWIN_OUT": str(tmp_path), "TWIN_DRY_RUN": "1", "TWIN_RUNS": "1", **extra}
    return subprocess.run([str(SCRIPT)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)


def test_dry_run_compares_both_arms_and_clears_old_reports(tmp_path):
    (tmp_path / "a-9.json").write_text("{}")
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / "ab.json").read_text())
    assert summary["modes"] == ["dry-run"]
    assert summary["arms"]["b"]["label"] == "working copy"
    assert summary["arms"]["a"]["overall"]["total"] == summary["arms"]["b"]["overall"]["total"] > 50
    assert not (tmp_path / "a-9.json").exists()


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"TWIN_RUNS": "0"}, "TWIN_RUNS must be 1-9"),
        ({"TWIN_DRY_RUN": ""}, "HF_TOKEN is not set"),
        ({"TWIN_DRY_RUN": "0"}, "TWIN_DRY_RUN must be 1 or unset"),
    ],
)
def test_refuses_before_spending(tmp_path, extra, message):
    (tmp_path / "ab.md").write_text("an old table")
    result = _run(tmp_path, **extra)
    assert result.returncode == 1
    assert not (tmp_path / "ab.md").exists()
    assert message in result.stderr


def test_compose_twins_differ_only_by_image():
    services = yaml.safe_load((REPO_ROOT / "compose.yml").read_text())["services"]
    assert all(services[name]["profiles"] == ["twin"] for name in ("twin-a", "twin-b", "twin-eval"))
    a, b = services["twin-a"], services["twin-b"]
    assert a["image"] == "ghcr.io/miniontech/vexilon/agnav:prod"
    assert a["pull_policy"] == "always"  # a cached copy would compare with an old PROD
    assert (b["build"]["context"], b["build"]["target"], b["pull_policy"]) == ("./app", "runner", "build")
    assert a["environment"] == b["environment"]
    assert a["environment"]["SPACE_ID"]  # production mode
    assert "ports" not in a and "ports" not in b


def test_compose_twins_run_with_prod_settings():
    """Otherwise the comparison measures answers no member gets (#1066)."""
    spaces = tomllib.loads((REPO_ROOT / ".github" / "space.toml").read_text())["spaces"]
    prod = dict(spaces["bcgeu/navigator"]["variables"])
    del prod["GOATCOUNTER_CODE"]  # analytics: the twins must not be counted as members
    assert prod
    twin = yaml.safe_load((REPO_ROOT / "compose.yml").read_text())["services"]["twin-a"]["environment"]
    assert "GOATCOUNTER_CODE" not in twin
    # "${NAME:-default}" is what compose uses when NAME is not set.
    defaults = {k: re.sub(r"^\$\{\w+:-(.*)\}$", r"\1", v) for k, v in twin.items() if k in prod or k.startswith("AGNAV_")}
    assert defaults == prod
