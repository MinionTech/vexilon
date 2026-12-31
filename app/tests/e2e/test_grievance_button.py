"""
tests/e2e/test_grievance_button.py — E2E: the Grievance Builder button under an answer
"""

import json

from playwright.sync_api import Page, expect

from helpers import submit_chat_with_enter, wait_for_custom_js


def test_grievance_answer_offers_a_button_that_opens_the_builder(page: Page, app_url: str) -> None:
    page.route("**/gc.zgo.at/**", lambda route: route.abort())
    page.route(
        "**/api/goatcounter",
        lambda route: route.fulfill(
            content_type="application/json", body=json.dumps({"goatcounter_code": "vexilon-ci"})
        ),
    )
    page.add_init_script("window.__counted = []; window.goatcounter = {count: (e) => window.__counted.push(e)};")
    page.goto(app_url, wait_until="domcontentloaded")
    wait_for_custom_js(page)

    textarea = page.locator("textarea")
    textarea.press_sequentially("How do I file a grievance?", delay=10)
    page.wait_for_selector("#chat-submit:not([disabled])", timeout=15000)
    submit_chat_with_enter(page, textarea)

    button = page.get_by_role("button", name="Start a grievance")
    button.wait_for(state="visible", timeout=180000)
    # Checked here because "Download Session" needs a whole answer, which the CI model can take minutes to write.
    page.get_by_role("button", name="⬇️ Download Session").click()
    # The whole event, so neither the question nor the file name can leak into it.
    assert page.evaluate("window.__counted.filter((e) => e.path === 'event/session-save')") == [
        {"path": "event/session-save", "title": "Session download", "referrer": "", "event": True}
    ]

    button.click()

    expect(page.get_by_text("What you'll walk through:")).to_be_visible(timeout=15000)
    assert page.evaluate("window.__counted.filter((e) => e.path === 'event/start-grievance').length") == 1
    # It stays on the older answer, where it reports the intake instead of restarting it.
    button.click()
    expect(page.get_by_text("still in progress")).to_be_visible(timeout=15000)
