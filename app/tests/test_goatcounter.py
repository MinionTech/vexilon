"""Unit tests for optional GoatCounter config, starter sync, and /api/goatcounter."""

import re
from pathlib import Path

from fastapi import FastAPI

from core.config import get_goatcounter_code
from middleware.cookies import get_goatcounter_config, register_routes_and_middleware
from starters import STARTER_SPECS


def test_code_unset(monkeypatch):
    monkeypatch.delenv("GOATCOUNTER_CODE", raising=False)
    assert get_goatcounter_code() == ""
    assert get_goatcounter_config() == {"goatcounter_code": None}


def test_code_empty(monkeypatch):
    monkeypatch.setenv("GOATCOUNTER_CODE", "   ")
    assert get_goatcounter_code() == ""
    assert get_goatcounter_config() == {"goatcounter_code": None}


def test_code_valid(monkeypatch):
    monkeypatch.setenv("GOATCOUNTER_CODE", "vexilon-ci")
    assert get_goatcounter_code() == "vexilon-ci"
    assert get_goatcounter_config() == {"goatcounter_code": "vexilon-ci"}


def test_code_is_normalized(monkeypatch):
    monkeypatch.setenv("GOATCOUNTER_CODE", "  Vexilon-CI  ")
    assert get_goatcounter_code() == "vexilon-ci"


def test_code_rejects_invalid(monkeypatch):
    for value in (
        "https://evil.example/count",
        "foo.bar",
        "foo_bar",
        "-abc",
        "abc-",
        "a" * 64,
        "../x",
    ):
        monkeypatch.setenv("GOATCOUNTER_CODE", value)
        assert get_goatcounter_code() == "", value
        assert get_goatcounter_config() == {"goatcounter_code": None}


def test_route_registered():
    app = FastAPI()
    register_routes_and_middleware(app)
    route = next(
        r for r in app.routes if getattr(r, "path", None) == "/api/goatcounter"
    )
    assert "GET" in route.methods
    assert route.endpoint is get_goatcounter_config


def test_route_endpoint_unset(monkeypatch):
    monkeypatch.delenv("GOATCOUNTER_CODE", raising=False)
    assert get_goatcounter_config() == {"goatcounter_code": None}


def test_route_endpoint_set(monkeypatch):
    monkeypatch.setenv("GOATCOUNTER_CODE", "vexilon-ci")
    assert get_goatcounter_config() == {"goatcounter_code": "vexilon-ci"}


def test_every_welcome_screen_button_has_its_own_event():
    index_js = (Path(__file__).resolve().parents[1] / "public" / "index.js").read_text(encoding="utf-8")
    counted = dict(re.findall(r'"(event/starter-[^"]+)": "([^"]+)"', index_js))
    assert counted == {
        f"event/starter-{spec.label.lower().replace(' ', '-')}": f"Starter: {spec.label}" for spec in STARTER_SPECS
    }
