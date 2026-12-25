"""index.js must work without crypto.randomUUID (plain HTTP on a non-localhost host).

Forces the fallback on any host, so the test does not depend on whether the
suite runs against a secure context (localhost) or not (http://app-ci:7860).
"""

from __future__ import annotations

import re

from playwright.sync_api import Page

_UUID_V4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def test_client_id_and_verification_listener_work_without_random_uuid(page: Page, app_url: str):
    page_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.add_init_script(
        "delete Crypto.prototype.randomUUID;"
        "try { delete window.crypto.randomUUID; } catch (e) {}"
        "localStorage.removeItem('vexilon_client_id');"
    )

    page.goto(app_url, wait_until="domcontentloaded")
    assert page.evaluate("() => typeof crypto.randomUUID") == "undefined"

    page.wait_for_function("() => !!localStorage.getItem('vexilon_client_id')", timeout=15000)
    client_id = page.evaluate("() => localStorage.getItem('vexilon_client_id')")
    assert _UUID_V4.match(client_id), client_id

    # The verification-done listener sits after client ID creation in index.js;
    # if the fallback threw, this message would never be recorded.
    page.evaluate(
        "() => window.postMessage({ type: 'vexilon_verification_done', status: 'verified' }, window.location.origin)"
    )
    page.wait_for_function("() => document.documentElement.dataset.verificationCount === '1'", timeout=5000)
    assert page.evaluate("() => document.documentElement.dataset.verificationStatus") == "verified"

    assert page_errors == []
