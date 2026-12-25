"""AGNAV_TOP_K / AGNAV_RRF_K overrides (#991, #992): defaults unchanged, bad values fail loudly."""

from __future__ import annotations

import pytest

import indexing
from indexing import positive_int_env
from services import llm


def test_defaults_are_unchanged_without_overrides(monkeypatch):
    monkeypatch.delenv("AGNAV_TOP_K", raising=False)
    monkeypatch.delenv("AGNAV_RRF_K", raising=False)
    assert positive_int_env("AGNAV_TOP_K", 5) == 5
    assert positive_int_env("AGNAV_RRF_K", 3) == 3


def test_module_values_match_documented_defaults():
    # The paraphrase baseline guard compares PROD_TOP_K with the committed baseline;
    # the test environment sets neither override.
    assert llm.PROD_TOP_K == 5
    assert indexing._RRF_K == 3


@pytest.mark.parametrize("raw, expected", [("15", 15), (" 20 ", 20), ("1", 1)])
def test_override_is_parsed(monkeypatch, raw, expected):
    monkeypatch.setenv("AGNAV_TOP_K", raw)
    assert positive_int_env("AGNAV_TOP_K", 5) == expected


def test_blank_override_keeps_default(monkeypatch):
    monkeypatch.setenv("AGNAV_RRF_K", "  ")
    assert positive_int_env("AGNAV_RRF_K", 3) == 3


@pytest.mark.parametrize("raw", ["0", "-1", "abc", "2.5"])
def test_invalid_override_fails_loudly(monkeypatch, raw):
    monkeypatch.setenv("AGNAV_RRF_K", raw)
    with pytest.raises(ValueError, match="AGNAV_RRF_K must be a positive integer"):
        positive_int_env("AGNAV_RRF_K", 3)
