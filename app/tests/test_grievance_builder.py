"""Unit tests for Grievance Builder wizard (Grieve persona)."""

from datetime import date

import main as app
from services.grievance_builder import (
    WIZARD_STEPS,
    build_deadline_help,
    build_draft_query,
    default_wizard_state,
    format_facts_block,
    is_builder_kickoff,
    parse_incident_date,
    process_wizard_message,
    should_activate_wizard,
    suggest_candidate_articles,
    wizard_intro_message,
    wizard_state_after_failed_draft,
    wizard_state_after_successful_draft,
)


def _complete_six_steps(*, today: date | None = None) -> dict:
    state = default_wizard_state()
    for answer in (
        "Manager suspended member for 3 days without just cause",
        "2026-03-01",
        "Article 10",
        "Supervisor upheld warning at Step 1",
        "Shop steward notes and suspension letter",
        "Rescind suspension and make member whole",
    ):
        state, _ = process_wizard_message(answer, state, today=today)
    return state


def test_is_builder_kickoff():
    assert is_builder_kickoff("start grievance builder")
    assert is_builder_kickoff(
        "I need to file a grievance for a member—start the Grievance Builder wizard and outline the steps."
    )
    assert not is_builder_kickoff("What is Article 14 for filing a grievance?")


def test_wizard_intro_lists_steps_requirements_and_draft_notice():
    intro = wizard_intro_message()
    assert "Grievance Builder" in intro
    assert "steward" in intro.lower()
    assert "staff representative" in intro.lower()
    assert "not** ready to file" in intro.lower() or "not ready to file" in intro.lower()
    assert "What you'll need" in intro
    assert "Step 1 of 6" in intro
    assert "Remaining" in intro
    assert "Review & Confirm" in intro


def test_process_wizard_advances_to_review_then_confirm():
    state = default_wizard_state()
    answers = [
        "Manager denied vacation without cause",
        "2026-03-01",
        "Article 18",
        "skip",
        "skip",
        "Make the member whole",
    ]
    for i, answer in enumerate(answers):
        state, turn = process_wizard_message(answer, state, today=date(2026, 3, 10))
        assert turn.handled
        assert not turn.generate_draft
        if i < len(WIZARD_STEPS) - 1:
            assert f"Step {i + 2} of {len(WIZARD_STEPS)}" in turn.assistant_message
            assert "Remaining" in turn.assistant_message
        else:
            assert state.get("reviewing") is True
            assert state.get("active") is True
            assert "Review & Confirm" in turn.assistant_message
            assert "Manager denied vacation without cause" in turn.assistant_message
            assert "2026-03-01" in turn.assistant_message
            assert "Article 18" in turn.assistant_message
            assert "*(skipped)*" in turn.assistant_message
            assert "Make the member whole" in turn.assistant_message
            assert "not ready to file" in turn.assistant_message.lower()

    # Unrecognized input on review screen must not generate draft.
    state, bad_turn = process_wizard_message("maybe later", state, today=date(2026, 3, 10))
    assert bad_turn.handled
    assert not bad_turn.generate_draft
    assert state.get("reviewing") is True
    assert "confirm" in bad_turn.assistant_message.lower()

    # Explicit confirm generates the draft.
    state, confirm_turn = process_wizard_message("confirm", state, today=date(2026, 3, 10))
    assert confirm_turn.handled
    assert confirm_turn.generate_draft
    assert state.get("active") is False
    assert state.get("reviewing") is False
    assert "Draft Statement" in confirm_turn.draft_query or "BCGEU PDF" in confirm_turn.draft_query
    assert "Make the member whole" in confirm_turn.draft_query


def test_back_navigation_preserves_facts_and_allows_keep():
    state = default_wizard_state()
    state, _ = process_wizard_message("Denied overtime shift", state)
    state, _ = process_wizard_message("2026-03-05", state, today=date(2026, 3, 10))
    assert state["step"] == 2

    state, back_turn = process_wizard_message("back", state)
    assert back_turn.handled
    assert not back_turn.generate_draft
    assert state["step"] == 1
    assert "Step 2 of 6" in back_turn.assistant_message
    assert "Current answer: 2026-03-05" in back_turn.assistant_message
    assert state["facts"]["issue_summary"] == "Denied overtime shift"

    # Keep preserves the existing date and returns to Step 3.
    state, keep_turn = process_wizard_message("keep", state, today=date(2026, 3, 10))
    assert keep_turn.handled
    assert state["step"] == 2
    assert state["facts"]["incident_date"] == "2026-03-05"

    # Going back from Step 1 stays on Step 1.
    state, _ = process_wizard_message("back", state)
    state, _ = process_wizard_message("back", state)
    assert state["step"] == 1 - 1
    state, first_back = process_wizard_message("back", state)
    assert state["step"] == 0
    assert "already on **Step 1 of 6**" in first_back.assistant_message


def test_edit_step_from_review_preserves_other_facts_and_returns_to_review():
    today = date(2026, 3, 10)
    state = _complete_six_steps(today=today)
    assert state["reviewing"] is True

    # Edit step 2 by number.
    state, edit_turn = process_wizard_message("edit 2", state, today=today)
    assert edit_turn.handled
    assert state["reviewing"] is False
    assert state["step"] == 1
    assert state["return_to_review"] is True
    assert "Current answer: 2026-03-01" in edit_turn.assistant_message

    state, updated_turn = process_wizard_message("2026-03-04", state, today=today)
    assert updated_turn.handled
    assert not updated_turn.generate_draft
    assert state["reviewing"] is True
    assert state["facts"]["incident_date"] == "2026-03-04"
    # Other facts remained intact.
    assert state["facts"]["issue_summary"] == "Manager suspended member for 3 days without just cause"
    assert state["facts"]["articles"] == "Article 10"
    assert state["facts"]["remedy"] == "Rescind suspension and make member whole"
    assert "Review & Confirm" in updated_turn.assistant_message

    # Edit by step name alias (e.g. "edit remedy") also returns to review.
    state, edit_remedy = process_wizard_message("edit remedy", state, today=today)
    assert state["step"] == 5
    state, back_to_review = process_wizard_message("Full back pay and clean file", state, today=today)
    assert state["reviewing"] is True
    assert state["facts"]["remedy"] == "Full back pay and clean file"
    assert "Full back pay and clean file" in back_to_review.assistant_message

    # Back from review goes to Step 6 without wiping facts.
    state, rev_back = process_wizard_message("back", state, today=today)
    assert state["reviewing"] is False
    assert state["step"] == 5
    assert state["facts"]["issue_summary"] == "Manager suspended member for 3 days without just cause"


def test_edit_step_mid_wizard_returns_to_origin_step():
    state = default_wizard_state()
    state, _ = process_wizard_message("Initial issue", state)
    state, _ = process_wizard_message("2026-03-01", state, today=date(2026, 3, 10))
    state, _ = process_wizard_message("Article 10", state)
    assert state["step"] == 3  # Step 4

    state, edit_turn = process_wizard_message("edit 1", state)
    assert state["step"] == 0
    assert state["return_step"] == 3
    assert "Return to **Step 4 of 6**" in edit_turn.assistant_message

    state, after_edit = process_wizard_message("Updated issue summary", state)
    assert state["step"] == 3
    assert state["return_step"] is None
    assert state["facts"]["issue_summary"] == "Updated issue summary"
    assert state["facts"]["articles"] == "Article 10"
    assert "Step 4 of 6" in after_edit.assistant_message


def test_edit_invalid_step_number_does_not_corrupt_state():
    state = _complete_six_steps(today=date(2026, 3, 10))
    state, turn = process_wizard_message("edit 99", state, today=date(2026, 3, 10))
    assert turn.handled
    assert state["reviewing"] is True
    assert "1 to 6" in turn.assistant_message


def test_nested_review_edit_chain_and_back_navigation():
    today = date(2026, 3, 10)
    state = _complete_six_steps(today=today)
    assert state["reviewing"] is True

    # Review -> edit 6 -> edit 6 (same step) -> edit 2 -> update Step 2 -> Step 6 -> keep -> Review.
    state, _ = process_wizard_message("edit 6", state, today=today)
    assert state["step"] == 5
    assert state["return_to_review"] is True

    state, _ = process_wizard_message("edit 6", state, today=today)
    assert state["step"] == 5
    assert state["return_to_review"] is True

    state, nested_edit = process_wizard_message("edit 2", state, today=today)
    assert state["step"] == 1
    assert state["return_step"] == 5
    assert "Return to **Step 6 of 6**" in nested_edit.assistant_message

    state, back_to_six = process_wizard_message("2026-03-03", state, today=today)
    assert state["step"] == 5
    assert state["return_to_review"] is True
    assert state["facts"]["incident_date"] == "2026-03-03"
    assert "Return to **Review & Confirm**" in back_to_six.assistant_message

    state, back_to_review = process_wizard_message("keep", state, today=today)
    assert state["reviewing"] is True
    assert state["return_to_review"] is False
    assert "2026-03-03" in back_to_review.assistant_message

    # Review -> edit 6 -> edit 2 -> back -> back -> returns cleanly to Review.
    state, _ = process_wizard_message("edit 6", state, today=today)
    state, _ = process_wizard_message("edit 2", state, today=today)
    state, unwind_one = process_wizard_message("back", state, today=today)
    assert state["step"] == 5
    assert state["return_to_review"] is True
    assert "Step 6 of 6" in unwind_one.assistant_message

    state, unwind_two = process_wizard_message("back", state, today=today)
    assert state["reviewing"] is True
    assert state["return_to_review"] is False
    assert "Review & Confirm" in unwind_two.assistant_message

    # Mid-wizard nested edit: Step 4 -> edit 1 -> edit 2 -> answer Step 2 -> Step 1 -> answer Step 1 -> Step 4.
    mid = default_wizard_state()
    mid, _ = process_wizard_message("Issue A", mid)
    mid, _ = process_wizard_message("2026-03-01", mid, today=today)
    mid, _ = process_wizard_message("Article 10", mid)
    assert mid["step"] == 3
    mid, _ = process_wizard_message("edit 1", mid)
    mid, _ = process_wizard_message("edit 2", mid)
    mid, _ = process_wizard_message("2026-03-02", mid, today=today)
    assert mid["step"] == 0
    assert mid["return_step"] == 3
    mid, _ = process_wizard_message("Issue B", mid)
    assert mid["step"] == 3
    assert mid["return_step"] is None
    assert mid["facts"]["issue_summary"] == "Issue B"
    assert mid["facts"]["incident_date"] == "2026-03-02"


def test_deadline_help_calculations_and_staff_rep_note():
    assert parse_incident_date("2026-03-01") == date(2026, 3, 1)
    assert parse_incident_date("Notified on March 1, 2026") == date(2026, 3, 1)
    assert parse_incident_date("15 March 2026") == date(2026, 3, 15)
    assert parse_incident_date("last Tuesday") is None

    # Multi-date role-aware parsing: do not treat deadline or follow-up as incident date.
    assert (
        parse_incident_date("Incident March 1, 2026; known filing deadline 2026-03-31")
        == date(2026, 3, 1)
    )
    assert (
        parse_incident_date("Incident and first awareness March 1, 2026; follow-up response 2026-03-20")
        == date(2026, 3, 1)
    )
    # Identical date where one is incident-labeled succeeds; deadline-only or all-non-incident returns None.
    assert (
        parse_incident_date("Incident March 1, 2026; known filing deadline 2026-03-01")
        == date(2026, 3, 1)
    )
    assert parse_incident_date("known filing deadline 2026-03-01") is None
    assert parse_incident_date("known filing deadline 2026-03-01; response due March 1, 2026") is None
    # Ambiguous multi-date strings fall back to None instead of guessing.
    assert parse_incident_date("2026-03-01 and 2026-03-15") is None
    assert parse_incident_date("Incident 2026-03-01; notified 2026-03-05") is None

    # Well within window (5 days elapsed).
    ok_help = build_deadline_help("2026-03-01", today=date(2026, 3, 6))
    assert "2026-03-31" in ok_help  # 30-day Step 2 limit
    assert "For standard grievances" in ok_help
    assert "Step 1" in ok_help
    assert "Clauses 8.3 / 8.9" in ok_help
    assert "Clause 8.9(a)" in ok_help
    assert "Clause 8.9(c)" in ok_help
    assert "Staff Representative" in ok_help
    assert "not legal advice" in ok_help.lower()

    # Near limit (25 days elapsed -> 5 days left to 30-day limit).
    near_help = build_deadline_help("2026-03-01", today=date(2026, 3, 26))
    assert "limit near" in near_help.lower()
    assert "5 day(s)" in near_help
    assert "depending on grievance type" in near_help.lower() or "depend on grievance type" in near_help.lower()
    assert "Clause 8.9(a)" in near_help
    assert "Clause 8.9(c)" in near_help
    assert "Staff Representative" in near_help

    # Exact deadline day (30 days elapsed -> due today, not "0 day(s) remain").
    due_today_help = build_deadline_help("2026-03-01", today=date(2026, 3, 31))
    assert "deadline today" in due_today_help.lower()
    assert "2026-03-31" in due_today_help
    assert "0 day(s)" not in due_today_help
    assert "mutual consent in writing" in due_today_help.lower()
    assert "Clause 8.14" in due_today_help
    assert "Staff Representative" in due_today_help
    assert "not legal advice" in due_today_help.lower()

    # Passed limit (35 days elapsed): grounded in Clause 8.3 / 8.9 & Clause 8.14 mutual consent, not Clause 8.6.
    passed_help = build_deadline_help("2026-03-01", today=date(2026, 4, 5))
    assert "may have passed" in passed_help.lower()
    assert "Clause 8.3" in passed_help
    assert "Clause 8.14" in passed_help
    assert "mutual consent" in passed_help.lower()
    assert "advancing existing grievances" in passed_help.lower()
    assert "Clause 8.9(a)" in passed_help
    assert "Clause 8.9(c)" in passed_help
    assert "Staff Representative" in passed_help

    # Unparseable or ambiguous multi-date text falls back cleanly with Clause 8.9/8.14/8.6 accuracy.
    unknown_help = build_deadline_help("about two weeks ago", today=date(2026, 3, 20))
    assert "within 30 days" in unknown_help.lower()
    assert "Clause 8.9(a)" in unknown_help
    assert "Clause 8.9(c)" in unknown_help
    assert "mutual consent" in unknown_help.lower()
    assert "Clause 8.14" in unknown_help
    assert "Staff Representative" in unknown_help
    assert "not legal advice" in unknown_help.lower()

    ambiguous_help = build_deadline_help("2026-03-01 and 2026-03-15", today=date(2026, 4, 5))
    assert "within 30 days" in ambiguous_help.lower()
    assert "2026-04-14" not in ambiguous_help


def test_deadline_help_shown_on_incident_date_step_without_polluting_fact():
    state = default_wizard_state()
    state, _ = process_wizard_message("Denied vacation", state)
    state, turn = process_wizard_message("2026-02-01", state, today=date(2026, 3, 10))
    assert state["facts"]["incident_date"] == "2026-02-01"
    assert "may have passed" in turn.assistant_message.lower()
    assert "Staff Representative" in turn.assistant_message
    assert "Step 3 of 6" in turn.assistant_message


def test_candidate_article_suggestions_confirm_and_reject():
    # Confirming suggested articles from facts.
    state = default_wizard_state()
    state, _ = process_wizard_message("Manager denied vacation and imposed a written warning", state)
    state, _ = process_wizard_message("2026-03-05", state, today=date(2026, 3, 10))
    state, suggest_turn = process_wizard_message("skip", state)
    assert suggest_turn.handled
    assert state["step"] == 2  # Still on Step 3 awaiting confirm/reject
    assert len(state["pending_article_suggestions"]) >= 2
    assert "Article 10" in suggest_turn.assistant_message
    assert "Article 18" in suggest_turn.assistant_message

    state, accept_turn = process_wizard_message("confirm", state)
    assert accept_turn.handled
    assert state["step"] == 3
    assert state["pending_article_suggestions"] == []
    assert "Article 10" in state["facts"]["articles"]
    assert "Step 4 of 6" in accept_turn.assistant_message

    # Rejecting suggested articles leaves field skipped and advances.
    state2 = default_wizard_state()
    state2, _ = process_wizard_message("Overtime callout was skipped", state2)
    state2, _ = process_wizard_message("2026-03-05", state2, today=date(2026, 3, 10))
    state2, suggest2 = process_wizard_message("not sure", state2)
    assert "Article 16" in suggest2.assistant_message
    state2, reject_turn = process_wizard_message("reject", state2)
    assert reject_turn.handled
    assert state2["step"] == 3
    assert state2["facts"]["articles"] == "skip"
    assert "**Contract articles:**" not in format_facts_block(state2["facts"])

    # Selecting specific suggestion numbers (e.g. "1").
    state3 = default_wizard_state()
    state3, _ = process_wizard_message("Overtime callout was skipped", state3)
    state3, _ = process_wizard_message("2026-03-05", state3, today=date(2026, 3, 10))
    state3, _ = process_wizard_message("skip", state3)
    state3, pick_turn = process_wizard_message("1", state3)
    assert state3["step"] == 3
    assert "Article 16" in state3["facts"]["articles"]
    assert "Step 4 of 6" in pick_turn.assistant_message


def test_suggest_candidate_articles_sparse_facts_still_provides_candidates():
    suggestions = suggest_candidate_articles({"issue_summary": "Unfair treatment by supervisor"})
    assert len(suggestions) >= 2
    article_6 = [reason for label, reason in suggestions if label.startswith("Article 6")]
    assert article_6
    assert "except as the agreement otherwise specifies" in article_6[0].lower()
    assert "specific limiting provision" in article_6[0].lower()
    assert "fairly" not in article_6[0].lower()


def test_invalid_numeric_candidate_selection_rejected_and_keep_works_during_suggestions():
    today = date(2026, 3, 10)
    state = default_wizard_state()
    state, _ = process_wizard_message("Overtime callout was skipped", state)
    state, _ = process_wizard_message("2026-03-05", state, today=today)
    state, _ = process_wizard_message("skip", state)
    pending_before = list(state["pending_article_suggestions"])
    assert len(pending_before) >= 2

    # Out-of-range numeric selection must be rejected, keeping suggestions and step intact.
    state, bad_pick = process_wizard_message("1, 99", state)
    assert bad_pick.handled
    assert "out of range" in bad_pick.assistant_message.lower()
    assert state["step"] == 2
    assert state["pending_article_suggestions"] == pending_before
    assert "articles" not in state["facts"]

    # Free-text article input still succeeds while suggestions are pending.
    state, custom_turn = process_wizard_message("Article 16.4", state)
    assert custom_turn.handled
    assert state["step"] == 3
    assert state["pending_article_suggestions"] == []
    assert state["facts"]["articles"] == "Article 16.4"

    # Complete remaining steps -> Review -> edit 3 -> not sure -> keep retains saved articles.
    state, _ = process_wizard_message("skip", state)
    state, _ = process_wizard_message("skip", state)
    state, _ = process_wizard_message("Pay overtime", state, today=today)
    assert state["reviewing"] is True

    state, _ = process_wizard_message("edit 3", state, today=today)
    state, _ = process_wizard_message("not sure", state, today=today)
    assert len(state["pending_article_suggestions"]) >= 2

    state, kept_turn = process_wizard_message("keep", state, today=today)
    assert kept_turn.handled
    assert state["reviewing"] is True
    assert state["pending_article_suggestions"] == []
    assert state["facts"]["articles"] == "Article 16.4"


def test_exit_and_restart_wizard_commands():
    state = _complete_six_steps(today=date(2026, 3, 10))
    state, restart_turn = process_wizard_message("restart", state)
    assert restart_turn.handled
    assert state["active"] is True
    assert state["step"] == 0
    assert state["facts"] == {}
    assert state["reviewing"] is False
    assert "Step 1 of 6" in restart_turn.assistant_message

    state, exit_turn = process_wizard_message("exit wizard", state)
    assert exit_turn.handled
    assert state["active"] is False


def test_kickoff_does_not_store_issue_summary():
    state = default_wizard_state()
    state, turn = process_wizard_message("start grievance builder", state)
    assert turn.handled
    assert state["step"] == 0
    assert "issue_summary" not in state.get("facts", {})


def test_required_step_rejects_skip():
    state = default_wizard_state()
    state, _ = process_wizard_message("Manager denied vacation", state)
    state, turn = process_wizard_message("skip", state)
    assert turn.handled
    assert "required" in turn.assistant_message.lower()


def test_format_facts_block_skips_skip_values():
    facts = {"issue_summary": "Overtime denied", "articles": "skip", "remedy": "Pay owed hours"}
    block = format_facts_block(facts)
    assert "Overtime denied" in block
    assert "**Contract articles:**" not in block


def test_should_activate_wizard_when_active():
    state = default_wizard_state()
    assert should_activate_wizard("Lookup", "anything", state)
    assert should_activate_wizard("Lookup", "grievance builder", None)
    assert not should_activate_wizard("Lookup", "what is just cause?", None)


def test_grieve_persona_loads_case_builder_prompt():
    draft_prompt = app.get_persona_prompt("Grieve", grieve_draft=True)
    assert "Grievance Builder" in draft_prompt
    assert "PDF forms" in draft_prompt or "PDF" in draft_prompt
    freeform = app.get_persona_prompt("Grieve")
    assert "Forensic Auditor" in freeform


def test_build_draft_query_includes_pdf_attachment_hint():
    facts = {step["id"]: f"value-{step['id']}" for step in WIZARD_STEPS}
    query = build_draft_query(facts)
    assert "PDF" in query


def test_wizard_state_helpers_reset_review_flags():
    failed = wizard_state_after_failed_draft({"issue_summary": "Test"})
    assert failed["pending_draft"] is True
    assert failed["reviewing"] is False
    succeeded = wizard_state_after_successful_draft()
    assert succeeded["active"] is False
    assert succeeded["reviewing"] is False


def test_wizard_treats_none_consistently_as_skip_for_optional_steps():
    state = default_wizard_state()
    for answer in (
        "Manager suspended employee for 3 days without just cause",
        "2026-03-01",
        "Article 10.1",
        "none",
        "none",
        "Rescind suspension and make member whole",
    ):
        state, turn = process_wizard_message(answer, state, today=date(2026, 3, 10))
        assert turn.handled

    assert state["facts"]["management_response"] == "skip"
    assert state["facts"]["witnesses_evidence"] == "skip"
    assert "4. **Management response:** *(skipped)*" in turn.assistant_message
    assert "5. **Witnesses & evidence:** *(skipped)*" in turn.assistant_message

    # Also verify direct dict input with literal "none" stays consistent across formatting and assessment.
    raw_none_facts = {
        "issue_summary": "Manager suspended employee for 3 days without just cause",
        "incident_date": "2026-03-01",
        "articles": "Article 10.1",
        "management_response": "none",
        "witnesses_evidence": "none",
        "remedy": "Rescind suspension",
    }
    block = format_facts_block(raw_none_facts)
    assert "Management response" not in block
    assert "Witnesses & evidence" not in block
    assessment = app.assess_grieve_facts_completeness(raw_none_facts)
    assert "management_response" in assessment["skipped_steps"]
    assert "witnesses_evidence" in assessment["skipped_steps"]


def test_required_steps_reject_empty_fact_values_like_unknown_and_none():
    from services.grievance_builder import has_required_facts

    state = default_wizard_state()
    state, turn = process_wizard_message("unknown", state)
    assert turn.handled
    assert "required" in turn.assistant_message.lower()
    assert state["step"] == 0
    assert "issue_summary" not in state["facts"]

    state, _ = process_wizard_message("Manager suspended employee without just cause", state)
    state, turn = process_wizard_message("unknown", state)
    assert turn.handled
    assert "required" in turn.assistant_message.lower()
    assert state["step"] == 1
    assert "incident_date" not in state["facts"]

    state, _ = process_wizard_message("2026-03-01", state, today=date(2026, 3, 10))
    state, _ = process_wizard_message("Article 10.1", state)
    state, _ = process_wizard_message("none", state)
    state, _ = process_wizard_message("none", state)
    state, turn = process_wizard_message("none", state)
    assert turn.handled
    assert "required" in turn.assistant_message.lower()
    assert not state.get("reviewing")
    assert not has_required_facts({"issue_summary": "x", "incident_date": "unknown", "remedy": "y"})


def test_parse_incident_date_supports_yearless_dates_and_ignores_modal_may():
    assert parse_incident_date("December 1st at 2 PM", today=date(2026, 12, 6)) == date(2026, 12, 1)
    assert parse_incident_date("1st of December", today=date(2026, 12, 6)) == date(2026, 12, 1)
    assert parse_incident_date("December 20th", today=date(2027, 1, 5)) == date(2026, 12, 20)
    assert parse_incident_date("Article 1 may apply", today=date(2026, 12, 6)) is None


def test_step1_date_and_early_facts_pre_fill_and_skip_captured_steps():
    today = date(2026, 12, 6)
    state = default_wizard_state()
    state, turn1 = process_wizard_message(
        "My supervisor yelled at me and suspended me on December 1st at 2 PM in front of Bob Bobbington Jr. Management not yet contacted.",
        state,
        today=today,
    )
    assert turn1.handled
    assert state["facts"]["incident_date"] == "December 1st, 2026 at 2 PM"
    assert state["facts"]["witnesses_evidence"] == "Bob Bobbington Jr."
    assert "management not yet contacted" in state["facts"]["management_response"].lower()
    assert "Management not yet contacted" not in state["facts"]["issue_summary"]
    # Step 2 (incident_date) is skipped; wizard jumps to Step 3 (articles) with deadline check.
    assert state["step"] == 2
    assert "Step 3 of 6" in turn1.assistant_message
    assert "Step 2 of 6" not in turn1.assistant_message
    assert "2026-12-01" in turn1.assistant_message

    # Answering Step 3 skips already-captured Steps 4 & 5 and jumps to Step 6 (remedy).
    state, turn3 = process_wizard_message("Article 10", state, today=today)
    assert state["step"] == 5
    assert "Step 6 of 6" in turn3.assistant_message
    assert "Step 4 of 6" not in turn3.assistant_message
    assert "Step 5 of 6" not in turn3.assistant_message
    assert "Management response" in turn3.assistant_message
    assert "Witnesses & evidence" in turn3.assistant_message


def test_multipart_answer_on_step2_without_date_does_not_pollute_incident_date():
    today = date(2026, 12, 6)
    state = default_wizard_state()
    state, _ = process_wizard_message("Supervisor issued an unfair written warning", state, today=today)
    assert state["step"] == 1

    state, turn2 = process_wizard_message(
        "Management not yet contacted, witness is Bob Bobbington Jr., and remedy is remove the warning and make me whole",
        state,
        today=today,
    )
    assert turn2.handled
    assert state["step"] == 1
    assert "incident_date" not in state["facts"]
    assert state["facts"]["management_response"].lower() == "management not yet contacted"
    assert state["facts"]["witnesses_evidence"] == "Bob Bobbington Jr."
    assert state["facts"]["remedy"] == "remove the warning and make me whole"
    assert "Key dates" in turn2.assistant_message
    assert "Bob Bobbington Jr." in turn2.assistant_message

    # Meta-complaint must not be saved under any step.
    state, meta_turn = process_wizard_message("Stop asking the same question", state, today=today)
    assert meta_turn.handled
    assert state["step"] == 1
    assert "incident_date" not in state["facts"]
    assert "Stop asking" not in str(state["facts"])

    # Providing the date then advances to Step 3, and skipping Step 3 goes straight to Review.
    state, date_turn = process_wizard_message("December 1st at 2 PM", state, today=today)
    assert state["facts"]["incident_date"] == "December 1st, 2026 at 2 PM"
    assert state["step"] == 2
    assert "2026-12-01" in date_turn.assistant_message

    state, _ = process_wizard_message("Article 10", state, today=today)
    assert state["reviewing"] is True
    assert state["step"] == len(WIZARD_STEPS)


def test_dec6_session_regression_flow_with_back_navigation_and_review():
    today = date(2026, 12, 6)
    state = default_wizard_state()

    # Step 1 includes incident date "December 1st at 2 PM" -> skips Step 2 to Step 3.
    state, turn1 = process_wizard_message(
        "My supervisor disciplined me without cause on December 1st at 2 PM.",
        state,
        today=today,
    )
    assert state["step"] == 2
    assert state["facts"]["incident_date"] == "December 1st, 2026 at 2 PM"
    assert "Step 3 of 6" in turn1.assistant_message

    # Back navigation from Step 3 lands on Step 2 showing the pre-filled date.
    state, back_turn = process_wizard_message("back", state, today=today)
    assert state["step"] == 1
    assert "Step 2 of 6" in back_turn.assistant_message
    assert "Current answer: December 1st, 2026 at 2 PM" in back_turn.assistant_message

    # Keeping the pre-filled date returns to Step 3.
    state, keep_turn = process_wizard_message("keep", state, today=today)
    assert state["step"] == 2
    assert "Step 3 of 6" in keep_turn.assistant_message

    # Multi-part answer given out-of-turn during Step 3 (covering Step 4, 5, 6) routes to right steps without polluting articles.
    state, routed_turn = process_wizard_message(
        "Management not yet contacted, witness Bob Bobbington Jr., remedy remove the warning",
        state,
        today=today,
    )
    assert state["step"] == 2
    assert "articles" not in state["facts"]
    assert "management not yet contacted" in state["facts"]["management_response"].lower()
    assert state["facts"]["witnesses_evidence"] == "Bob Bobbington Jr."
    assert state["facts"]["remedy"] == "remove the warning"
    assert "Contract articles" in routed_turn.assistant_message

    # Skip Step 3 -> confirm candidate articles -> jumps straight to Review & Confirm.
    state, suggest_turn = process_wizard_message("skip", state, today=today)
    assert state["step"] == 2
    assert len(state["pending_article_suggestions"]) >= 2

    # Out-of-turn message during pending article suggestions still routes instead of overwriting articles.
    state, meta_during_suggest = process_wizard_message("Stop asking the same question", state, today=today)
    assert state["step"] == 2
    assert "articles" not in state["facts"]
    assert "Contract articles" in meta_during_suggest.assistant_message

    state, review_turn = process_wizard_message("confirm", state, today=today)
    assert state["reviewing"] is True
    assert "Review & Confirm" in review_turn.assistant_message
    assert "1. **What happened:** My supervisor disciplined me without cause on December 1st at 2 PM." in review_turn.assistant_message
    assert "2. **Key dates:** December 1st, 2026 at 2 PM" in review_turn.assistant_message
    assert "4. **Management response:** Management not yet contacted" in review_turn.assistant_message
    assert "5. **Witnesses & evidence:** Bob Bobbington Jr." in review_turn.assistant_message
    assert "6. **Remedy sought:** remove the warning" in review_turn.assistant_message
    assert "Stop asking" not in review_turn.assistant_message

    # Back from Review opens Step 6 with the routed remedy preserved.
    state, rev_back = process_wizard_message("back", state, today=today)
    assert state["reviewing"] is False
    assert state["step"] == 5
    assert "Current answer: remove the warning" in rev_back.assistant_message


def test_step1_active_voice_notifications_and_remedy_mentions_not_misclassified():
    today = date(2026, 12, 6)
    for msg in (
        "My supervisor notified me of my suspension on December 1st",
        "HR contacted me about an investigation on 2026-12-01",
        "At Step 1 my manager yelled at me and suspended me on December 1st",
        "My supervisor suspended me after I was requesting back pay on December 1st",
    ):
        state = default_wizard_state()
        state, turn = process_wizard_message(msg, state, today=today)
        assert turn.handled
        assert state["facts"]["issue_summary"] == msg
        assert "management_response" not in state["facts"]
        assert state["step"] == 2  # Date extracted -> Step 2 skipped


def test_unmatched_clauses_preserved_alongside_routed_facts_and_semicolons_kept():
    today = date(2026, 12, 6)
    # Finding 2: repeating an already-captured fact during pending article suggestions does not overwrite articles.
    state = default_wizard_state()
    state, _ = process_wizard_message("Supervisor suspended me on December 1st", state, today=today)
    state, _ = process_wizard_message("skip", state, today=today)
    state, repeat_turn = process_wizard_message("December 1st", state, today=today)
    assert state["step"] == 2
    assert "articles" not in state["facts"]
    assert "already captured" in repeat_turn.assistant_message.lower()

    # Finding 3: unmatched free-form clause on Step 3/4 is preserved alongside routed witness fact.
    state, _ = process_wizard_message("confirm", state, today=today)
    assert state["step"] == 3
    state, turn4 = process_wizard_message("He laughed and walked away. Witness Bob Smith saw it.", state, today=today)
    assert state["facts"]["management_response"] == "He laughed and walked away."
    assert state["facts"]["witnesses_evidence"] == "Bob Smith"
    assert state["step"] == 5  # Step 5 skipped because witness was captured

    # Finding 4: semicolon delimiter preserved on Step 2 multi-date input.
    state2 = default_wizard_state()
    state2, _ = process_wizard_message("Suspended without cause", state2, today=today)
    state2, _ = process_wizard_message("Deadline 2026-03-31; incident 2026-03-01", state2, today=today)
    assert state2["facts"]["incident_date"] == "Deadline 2026-03-31; incident 2026-03-01"
    assert parse_incident_date(state2["facts"]["incident_date"], today=today) == date(2026, 3, 1)


def test_yearless_date_abbrev_and_descriptive_remedy_edge_cases():
    today = date(2026, 12, 6)
    assert parse_incident_date("1 Dec. at 2 PM", today=today) == date(2026, 12, 1)
    assert parse_incident_date("Management may 1) deny leave", today=today) is None

    state = default_wizard_state()
    state, _ = process_wizard_message("Management may 1) deny leave without notice", state, today=today)
    assert state["step"] == 1
    assert "incident_date" not in state["facts"]

    # Negative/descriptive "Remedy was denied" must not route to Step 6 remedy.
    state2 = default_wizard_state()
    state2, _ = process_wizard_message("Pay shorted. Remedy was denied by HR.", state2, today=today)
    assert "remedy" not in state2["facts"]


def test_pr_review_edge_cases_across_dates_articles_remedy_and_mixed_clauses():
    # 1. Cross-step "HR denied my request for back pay" at Step 4 does not populate remedy.
    state = default_wizard_state()
    state, _ = process_wizard_message("Pay shorted", state, today=date(2026, 12, 6))
    state, _ = process_wizard_message("2026-12-01", state, today=date(2026, 12, 6))
    state, _ = process_wizard_message("Article 27", state, today=date(2026, 12, 6))
    state, _ = process_wizard_message("HR denied my request for back pay", state, today=date(2026, 12, 6))
    assert state["facts"]["management_response"] == "HR denied my request for back pay"
    assert "remedy" not in state["facts"]
    assert state["step"] == 4

    # 2. Explicit "What happened:" label on Step 2 routes to issue_summary without polluting incident_date.
    s_label = default_wizard_state()
    s_label, _ = process_wizard_message("Initial issue", s_label, today=date(2026, 12, 6))
    s_label, _ = process_wizard_message("What happened: My supervisor shouted at me", s_label, today=date(2026, 12, 6))
    assert s_label["step"] == 1
    assert "incident_date" not in s_label["facts"]

    # 3. Meta-complaint paired with a date on Step 1 routes date without saving complaint as issue_summary.
    s_meta = default_wizard_state()
    s_meta, _ = process_wizard_message("I already told you, December 1st", s_meta, today=date(2026, 12, 6))
    assert s_meta["step"] == 0
    assert "issue_summary" not in s_meta["facts"]
    assert s_meta["facts"]["incident_date"] == "December 1st, 2026"

    # 4. Negated article mention ("Article 10 does not apply") is not captured as applicable article.
    s_art = default_wizard_state()
    s_art, _ = process_wizard_message(
        "My supervisor suspended me on December 1st. Article 10 does not apply.",
        s_art,
        today=date(2026, 12, 6),
    )
    assert "articles" not in s_art["facts"]
    assert s_art["step"] == 2

    # 5. Mixed Step 1 narrative + management status ("but I haven't..." / "and I have not...") preserves issue_summary.
    for msg in (
        "My supervisor suspended me on December 1st but I haven't contacted management yet",
        "My supervisor suspended me on December 1 and I have not contacted management.",
    ):
        s_mix = default_wizard_state()
        s_mix, _ = process_wizard_message(msg, s_mix, today=date(2026, 12, 6))
        assert "suspended me" in s_mix["facts"]["issue_summary"].lower()
        assert "management" in s_mix["facts"]["management_response"].lower()
        assert s_mix["step"] == 2

    # 6. Embedded date in Step 4/5 substantive answer routes date without dropping active-step text.
    s_emb = default_wizard_state()
    s_emb, _ = process_wizard_message("Unfair warning", s_emb, today=date(2026, 12, 6))
    s_emb, _ = process_wizard_message("2026-12-01", s_emb, today=date(2026, 12, 6))
    s_emb, _ = process_wizard_message("Article 10", s_emb, today=date(2026, 12, 6))
    s_emb, _ = process_wizard_message(
        "I spoke to my supervisor on December 3 and she refused to withdraw the warning.",
        s_emb,
        today=date(2026, 12, 6),
    )
    assert "refused to withdraw" in s_emb["facts"]["management_response"]
    s_emb, _ = process_wizard_message("Bob Smith and the suspension letter from December 1st", s_emb, today=date(2026, 12, 6))
    assert "Bob Smith and the suspension letter" in s_emb["facts"]["witnesses_evidence"]

    # 7. Step 2 excludes meeting/follow-up dates when routing management response.
    s_meet = default_wizard_state()
    s_meet, _ = process_wizard_message("Unfair warning", s_meet, today=date(2026, 12, 6))
    s_meet, _ = process_wizard_message("Management replied at a meeting on December 5th", s_meet, today=date(2026, 12, 6))
    assert s_meet["step"] == 1
    assert "incident_date" not in s_meet["facts"]
    assert "December 5th" in s_meet["facts"]["management_response"]

    s_role = default_wizard_state()
    s_role, _ = process_wizard_message("Unfair warning", s_role, today=date(2026, 12, 6))
    s_role, _ = process_wizard_message(
        "2026-12-01; At the follow-up meeting management replied on 2026-12-05",
        s_role,
        today=date(2026, 12, 6),
    )
    assert s_role["facts"]["incident_date"] == "2026-12-01"
    assert parse_incident_date(s_role["facts"]["incident_date"], today=date(2026, 12, 6)) == date(2026, 12, 1)
    assert "2026-12-05" in s_role["facts"]["management_response"]

    # 8. Invalid explicit-year date ("February 29, 2025") is not re-matched as yearless 2024-02-29.
    assert parse_incident_date("February 29, 2025", today=date(2025, 3, 1)) is None

    # 9. Filing deadline mentioning "incident" is excluded on Step 1.
    s_dl = default_wizard_state()
    s_dl, _ = process_wizard_message(
        "My supervisor suspended me without cause. The filing deadline for this incident is 2026-12-05.",
        s_dl,
        today=date(2026, 12, 6),
    )
    assert "incident_date" not in s_dl["facts"]
    assert s_dl["step"] == 1

    # 10. Distinct articles ("Article 1" after "Article 10") are not treated as substring duplicates.
    s_dup = default_wizard_state()
    s_dup, _ = process_wizard_message("Unfair suspension under Article 10", s_dup, today=date(2026, 12, 6))
    s_dup, _ = process_wizard_message("2026-12-01. Also Article 1 applies.", s_dup, today=date(2026, 12, 6))
    assert "Article 10" in s_dup["facts"]["articles"]
    assert "Article 1" in s_dup["facts"]["articles"].split("; ")

    # 11. Early "Articles: not sure" stays unset so Step 3 suggestion flow runs.
    s_unsure = default_wizard_state()
    s_unsure, _ = process_wizard_message(
        "My supervisor suspended me on December 1; Articles: not sure",
        s_unsure,
        today=date(2026, 12, 6),
    )
    assert "articles" not in s_unsure["facts"]
    assert s_unsure["step"] == 2

    # 12. Yearless date persists inferred year across later date changes ("December 10" on Dec 1, 2026 -> 2025),
    # including multi-date strings that mix explicit and yearless dates.
    s_yr = default_wizard_state()
    s_yr, _ = process_wizard_message("Unfair suspension", s_yr, today=date(2026, 12, 1))
    s_yr, _ = process_wizard_message("December 10", s_yr, today=date(2026, 12, 1))
    assert s_yr["facts"]["incident_date"] == "December 10, 2025"
    assert parse_incident_date(s_yr["facts"]["incident_date"], today=date(2026, 12, 3)) == date(2025, 12, 10)

    s_mix_yr = default_wizard_state()
    s_mix_yr, _ = process_wizard_message("Unfair suspension", s_mix_yr, today=date(2026, 12, 1))
    s_mix_yr, _ = process_wizard_message("Deadline 2026-03-31; incident Dec 1", s_mix_yr, today=date(2026, 12, 1))
    assert s_mix_yr["facts"]["incident_date"] == "Deadline 2026-03-31; incident Dec 1, 2026"
    assert parse_incident_date(s_mix_yr["facts"]["incident_date"], today=date(2027, 1, 5)) == date(2026, 12, 1)

    s_two_yrless = default_wizard_state()
    s_two_yrless, _ = process_wizard_message("Unfair suspension", s_two_yrless, today=date(2026, 12, 1))
    s_two_yrless, _ = process_wizard_message("Deadline is January 5; incident was December 10", s_two_yrless, today=date(2026, 12, 1))
    assert s_two_yrless["facts"]["incident_date"] == "Deadline is January 5, 2026; incident was December 10, 2025"
    assert parse_incident_date(s_two_yrless["facts"]["incident_date"], today=date(2026, 12, 3)) == date(2025, 12, 10)

    # 13. Explicit step-label prefix still strips meta-complaints for the active step.
    s_lbl_meta = default_wizard_state()
    s_lbl_meta, _ = process_wizard_message("What happened: Stop asking the same question", s_lbl_meta, today=date(2026, 12, 6))
    assert s_lbl_meta["step"] == 0
    assert "issue_summary" not in s_lbl_meta["facts"]
    s_lbl_meta, _ = process_wizard_message("What happened: I already told you, my supervisor suspended me", s_lbl_meta, today=date(2026, 12, 6))
    assert s_lbl_meta["facts"]["issue_summary"] == "my supervisor suspended me"

    # 14. Capitalized "May 1)" list marker is skipped; trailing deadline role cues exclude date;
    # negated article does not veto a subsequent applicable article; Step 1 "denied my request to remove" stays in issue_summary.
    assert parse_incident_date("May 1) Management denied leave", today=date(2026, 12, 6)) is None
    s_kilo = default_wizard_state()
    s_kilo, _ = process_wizard_message(
        "My supervisor denied my request to remove the warning. December 5, 2026, the filing deadline is due. Article 10 does not apply, but Article 12 applies.",
        s_kilo,
        today=date(2026, 12, 6),
    )
    assert "denied my request to remove the warning" in s_kilo["facts"]["issue_summary"]
    assert "remedy" not in s_kilo["facts"]
    assert "incident_date" not in s_kilo["facts"]
    assert s_kilo["facts"]["articles"] == "Article 12"


def test_coderabbit_round2_edge_cases():
    today = date(2026, 12, 6)

    # 1. Overlapping yearless "2 December" does not corrupt "shift 2 December 5, 2026".
    s_ov = default_wizard_state()
    s_ov, _ = process_wizard_message("Suspended without cause", s_ov, today=today)
    s_ov, _ = process_wizard_message("Suspension began on shift 2 December 5, 2026", s_ov, today=today)
    assert s_ov["facts"]["incident_date"] == "Suspension began on shift 2 December 5, 2026"
    assert parse_incident_date(s_ov["facts"]["incident_date"], today=today) == date(2026, 12, 5)

    # 2. Step 4 refusal "HR refused to remove the warning from my file." stays management_response, not remedy.
    s_ref = default_wizard_state()
    s_ref, _ = process_wizard_message("Written warning", s_ref, today=today)
    s_ref, _ = process_wizard_message("2026-12-01", s_ref, today=today)
    s_ref, _ = process_wizard_message("Article 10", s_ref, today=today)
    s_ref, _ = process_wizard_message("HR refused to remove the warning from my file.", s_ref, today=today)
    assert "HR refused to remove the warning" in s_ref["facts"]["management_response"]
    assert "remedy" not in s_ref["facts"]

    # 3-5. Abbreviations ("approx."), "replied", and comma before trailing deadline preserve date roles.
    s_abbr = default_wizard_state()
    s_abbr, _ = process_wizard_message(
        "My supervisor suspended me without cause. The filing deadline is approx. December 5, 2026.",
        s_abbr,
        today=today,
    )
    assert "incident_date" not in s_abbr["facts"]

    s_rep = default_wizard_state()
    s_rep, _ = process_wizard_message(
        "My supervisor suspended me without cause. Management replied on December 5, 2026.",
        s_rep,
        today=today,
    )
    assert "incident_date" not in s_rep["facts"]
    assert "December 5, 2026" in s_rep["facts"]["management_response"]

    s_comma = default_wizard_state()
    s_comma, _ = process_wizard_message(
        "My supervisor suspended me. December 1 at 2 PM, filing deadline December 31.",
        s_comma,
        today=today,
    )
    assert s_comma["facts"]["incident_date"] == "December 1, 2026 at 2 PM"

    # 6. Article negation scoped across "and" while preserving coordinated negation.
    s_art_and = default_wizard_state()
    s_art_and, _ = process_wizard_message(
        "Suspended on December 1. Article 10 does not apply and Article 12 applies.",
        s_art_and,
        today=today,
    )
    assert s_art_and["facts"]["articles"] == "Article 12"
    s_art_both = default_wizard_state()
    s_art_both, _ = process_wizard_message(
        "Suspended on December 1. Article 10 and Article 12 do not apply.",
        s_art_both,
        today=today,
    )
    assert "articles" not in s_art_both["facts"]

    # 7-8. Standalone "Articles: not sure" and unparseable "Key dates: filing deadline ..." keep Step 1 open.
    s_art_only = default_wizard_state()
    s_art_only, _ = process_wizard_message("Articles: not sure", s_art_only, today=today)
    assert s_art_only["step"] == 0
    assert "issue_summary" not in s_art_only["facts"]

    s_bad_kd = default_wizard_state()
    s_bad_kd, _ = process_wizard_message(
        "I was suspended without cause; Key dates: filing deadline December 5, 2026",
        s_bad_kd,
        today=today,
    )
    assert s_bad_kd["step"] == 1
    assert "incident_date" not in s_bad_kd["facts"]

    # 9. Step 5 witness answer preserves attached evidence even when an article is also cited.
    s_wit = default_wizard_state()
    s_wit, _ = process_wizard_message("Suspended", s_wit, today=today)
    s_wit, _ = process_wizard_message("2026-12-01", s_wit, today=today)
    s_wit, _ = process_wizard_message("Article 10", s_wit, today=today)
    s_wit, _ = process_wizard_message("skip", s_wit, today=today)
    s_wit, _ = process_wizard_message("Witness Bob Smith has the suspension letter citing Article 10.", s_wit, today=today)
    assert "has the suspension letter" in s_wit["facts"]["witnesses_evidence"]

    # 10. "unknown; witness is Bob Smith" at Step 1 routes witness but keeps Step 1 open.
    s_unk = default_wizard_state()
    s_unk, unk_turn = process_wizard_message("unknown; witness is Bob Smith", s_unk, today=today)
    assert s_unk["step"] == 0
    assert "issue_summary" not in s_unk["facts"]
    assert s_unk["facts"]["witnesses_evidence"] == "Bob Smith"
    assert "required" in unk_turn.assistant_message.lower()


def test_coderabbit_round3_edge_cases():
    today = date(2026, 12, 6)

    # 1. Reply before incident verb preserves incident date ("responded ... and suspended me on December 1, 2026").
    s_rep_inc = default_wizard_state()
    s_rep_inc, _ = process_wizard_message(
        "My manager responded to my complaint and suspended me on December 1, 2026.",
        s_rep_inc,
        today=today,
    )
    assert s_rep_inc["facts"]["incident_date"] == "December 1, 2026"

    # 2. Intervening appositive deadline label ("December 5, 2026, the filing deadline, was extended to December 10, 2026") is excluded.
    s_app = default_wizard_state()
    s_app, _ = process_wizard_message(
        "My supervisor suspended me. December 5, 2026, the filing deadline, was extended to December 10, 2026.",
        s_app,
        today=today,
    )
    assert "incident_date" not in s_app["facts"]

    # 3. Step 4 management refusal + affirmative user remedy captures both.
    s_rem = default_wizard_state()
    s_rem, _ = process_wizard_message("Written warning", s_rem, today=today)
    s_rem, _ = process_wizard_message("2026-12-01", s_rem, today=today)
    s_rem, _ = process_wizard_message("Article 10", s_rem, today=today)
    s_rem, _ = process_wizard_message("HR said no, so I want the warning removed.", s_rem, today=today)
    assert "remedy" in s_rem["facts"]

    # 4-5. Predicate "and does not apply" stays attached to same article.
    for msg in (
        "Suspended on December 1. Article 10 covers discipline and does not apply here.",
        "Suspended on December 1. Article 10 is outdated and does not apply.",
    ):
        s_neg = default_wizard_state()
        s_neg, _ = process_wizard_message(msg, s_neg, today=today)
        assert "articles" not in s_neg["facts"]

    # 6. Labeled Key dates with trailing deadline role is rejected while notification cue passes.
    assert parse_incident_date("December 5, 2026 was the filing deadline", today=today) is None
    assert parse_incident_date("December 5, 2026 was when I was notified", today=today) == date(2026, 12, 5)
    s_lbl_dl = default_wizard_state()
    s_lbl_dl, _ = process_wizard_message(
        "I was suspended without cause; Key dates: December 5, 2026 was the filing deadline",
        s_lbl_dl,
        today=today,
    )
    assert "incident_date" not in s_lbl_dl["facts"]

    # 7. Early witness clause containing evidence retains the evidence.
    s_wit_ev = default_wizard_state()
    s_wit_ev, _ = process_wizard_message(
        "I was suspended on December 1. Witness Bob Smith has the suspension letter.",
        s_wit_ev,
        today=today,
    )
    assert "has the suspension letter" in s_wit_ev["facts"]["witnesses_evidence"]

    # 8. Ambiguous combined Step 1 date + Key dates does not skip Key dates.
    s_amb = default_wizard_state()
    s_amb, _ = process_wizard_message(
        "I was suspended on December 1, 2026; Key dates: December 3, 2026",
        s_amb,
        today=today,
    )
    assert "incident_date" not in s_amb["facts"]
    assert s_amb["step"] == 1

    # 9-10. "Articles: not sure; Witness is Bob Smith" triggers suggestions; "reject; Witness is Bob Smith" skips articles.
    s_art_sugg = default_wizard_state()
    s_art_sugg, _ = process_wizard_message("Suspended", s_art_sugg, today=today)
    s_art_sugg, _ = process_wizard_message("2026-12-01", s_art_sugg, today=today)
    s_art_sugg, sugg_turn = process_wizard_message("Articles: not sure; Witness is Bob Smith", s_art_sugg, today=today)
    assert s_art_sugg["step"] == 2
    assert len(s_art_sugg["pending_article_suggestions"]) >= 2
    assert s_art_sugg["facts"]["witnesses_evidence"] == "Bob Smith"
    assert "Candidate Articles" in sugg_turn.assistant_message

    s_art_sugg, rej_turn = process_wizard_message("reject; Witness is Jane Doe", s_art_sugg, today=today)
    assert s_art_sugg["facts"]["articles"] == "skip"
    assert "Jane Doe" in s_art_sugg["facts"]["witnesses_evidence"]
    assert s_art_sugg["reviewing"] is False or s_art_sugg["step"] >= 3
    assert "Rejected article suggestions" in rej_turn.assistant_message







