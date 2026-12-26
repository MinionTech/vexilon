"""Tests for the local suitability comparison: the twin profile in compose.yml and
.github/scripts/twin_eval.sh (#1002)."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "twin_eval.sh"


def _run(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "AGNAV_TOP_K", "AGNAV_RRF_K", "TWIN_B_IMAGE")}
    env |= {"TWIN_OUT": str(tmp_path), "TWIN_DRY_RUN": "1", "TWIN_RUNS": "1", **extra}
    return subprocess.run([str(SCRIPT)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)


def test_dry_run_compares_both_arms_and_clears_old_reports(tmp_path):
    (tmp_path / "a-9.json").write_text("{}")
    result = _run(tmp_path, AGNAV_TOP_K="10")
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / "ab.json").read_text())
    assert summary["modes"] == ["dry-run"]
    assert summary["arms"]["b"]["label"] == "AGNAV_TOP_K=10"
    assert summary["arms"]["a"]["overall"]["total"] == summary["arms"]["b"]["overall"]["total"] > 50
    assert not (tmp_path / "a-9.json").exists()


@pytest.mark.parametrize(
    "extra, message",
    [
        ({}, "both arms are the same"),
        ({"AGNAV_TOP_K": "10", "TWIN_RUNS": "0"}, "TWIN_RUNS must be 1-9"),
        ({"AGNAV_TOP_K": "10", "TWIN_DRY_RUN": ""}, "HF_TOKEN is not set"),
    ],
)
def test_refuses_before_spending(tmp_path, extra, message):
    result = _run(tmp_path, **extra)
    assert result.returncode == 1
    assert message in result.stderr


def test_compose_twins_differ_only_by_what_is_compared():
    services = yaml.safe_load((REPO_ROOT / "compose.yml").read_text())["services"]
    a, b = services["twin-a"], services["twin-b"]
    assert all(services[s]["profiles"] == ["twin"] for s in ("twin-a", "twin-b", "twin-eval"))
    assert a["environment"]["SPACE_ID"]  # production mode
    assert set(b["environment"]) - set(a["environment"]) == {"AGNAV_TOP_K", "AGNAV_RRF_K"}
    assert {k: b["environment"][k] for k in a["environment"]} == a["environment"]
    assert "ports" not in a and "ports" not in b
