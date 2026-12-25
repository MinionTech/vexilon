"""AGNAV_TOP_K / AGNAV_RRF_K overrides (#991, #992): defaults unchanged, bad values fail loudly.

The module constants are read once at import, so the wiring is checked in a fresh
interpreter: that keeps the result independent of whatever the host test run has set.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from indexing import positive_int_env

_APP_DIR = Path(__file__).resolve().parents[1]
_PROBE = (
    "import json, indexing; from services import llm; "
    "print(json.dumps({'prod': llm.PROD_TOP_K, 'dev': llm.DEV_TOP_K, 'rrf': indexing._RRF_K}))"
)


def _import_values(overrides: dict[str, str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("AGNAV_TOP_K", "AGNAV_RRF_K")}
    env.update(overrides)
    env.setdefault("AGNAV_LLM_PROVIDER", "mock")
    return subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=_APP_DIR, env=env, capture_output=True, text=True, timeout=300
    )


def _values(overrides: dict[str, str]) -> dict[str, int]:
    proc = _import_values(overrides)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_defaults_are_unchanged_without_overrides():
    assert _values({}) == {"prod": 5, "dev": 3, "rrf": 3}


def test_overrides_reach_the_module_constants_in_both_modes():
    assert _values({"AGNAV_TOP_K": "15", "AGNAV_RRF_K": "20"}) == {"prod": 15, "dev": 15, "rrf": 20}


def test_out_of_range_override_stops_import():
    proc = _import_values({"AGNAV_RRF_K": "1" + "0" * 309})
    assert proc.returncode != 0
    assert "AGNAV_RRF_K must be an integer from 1 to 1000" in proc.stderr


@pytest.mark.parametrize("raw, expected", [("15", 15), (" 20 ", 20), ("1", 1), ("50", 50)])
def test_override_is_parsed(monkeypatch, raw, expected):
    monkeypatch.setenv("AGNAV_TOP_K", raw)
    assert positive_int_env("AGNAV_TOP_K", 5, maximum=50) == expected


def test_blank_override_keeps_default(monkeypatch):
    monkeypatch.setenv("AGNAV_RRF_K", "  ")
    assert positive_int_env("AGNAV_RRF_K", 3, maximum=1000) == 3


@pytest.mark.parametrize("raw", ["0", "-1", "abc", "2.5", "51", "2_0", "+5", "١٥"])
def test_invalid_override_fails_loudly(monkeypatch, raw):
    monkeypatch.setenv("AGNAV_TOP_K", raw)
    with pytest.raises(ValueError, match="AGNAV_TOP_K must be an integer from 1 to 50"):
        positive_int_env("AGNAV_TOP_K", 5, maximum=50)
