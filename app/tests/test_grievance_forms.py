"""Tests for BCGEU grievance AcroForm PDF filling."""

from pathlib import Path

import pymupdf

from services.grievance_forms import (
    ARTICLE_ONE_PATTERN,
    FILENAME_CONTINUATION,
    FILENAME_FORM_A,
    FILENAME_FORM_B,
    FILENAME_FORM_C,
    FILENAME_INSTRUCTIONS,
    MIN_READABLE_FONT_SIZE,
    TEMPLATE_A,
    TEMPLATE_B,
    TEMPLATE_C,
    _format_articles,
    analyze_wizard_facts_mapping,
    build_draft_form_notice,
    build_filled_grievance_downloads,
    build_filled_grievance_downloads_with_notice,
    count_pdf_form_fields,
    extract_draft_statement,
    fill_acroform_pdf,
    inspect_pdf_field_fit,
    map_wizard_facts_to_pdf_fields,
)

SAMPLE_FACTS = {
    "issue_summary": "Supervisor denied scheduled leave without cause.",
    "incident_date": "2026-03-15",
    "articles": "Article 27",
    "management_response": "Claimed operational need at Step 1.",
    "witnesses_evidence": "Coworker on shift saw the denial; timesheet for that week",
    "remedy": "Make the member whole for the denied leave.",
}


def _read_widget_values(pdf_bytes: bytes) -> dict[str, str]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    values: dict[str, str] = {}
    for page in doc:
        for widget in page.widgets() or []:
            if widget.field_name:
                values[widget.field_name] = widget.field_value
    doc.close()
    return values


def test_format_articles_does_not_match_article_10_as_article_1():
    result = _format_articles("Article 12 discipline")
    assert "Article 12" in result
    assert ARTICLE_ONE_PATTERN.search("Article 12 discipline") is None
    assert "Article 1 and all other" in result


def test_format_articles_skips_none():
    facts = dict(SAMPLE_FACTS)
    facts["articles"] = "none"
    mapped = map_wizard_facts_to_pdf_fields(facts)
    assert mapped["A"]["Article(s) Allegedly Violated"] == ""


def test_extract_draft_statement_empty_section_falls_back():
    rag = "### 📝 Draft Statement of Grievance\n\n### 🛡️ Rebuttal\nMgmt wrong."
    assert extract_draft_statement(rag) == ""


def test_every_mapped_wizard_fact_populates_expected_pdf_fields():
    rag = (
        "### 📝 Draft Statement of Grievance\n"
        "The Union grieves that management violated **Article 27** on March 15.\n\n"
        "### 🛠️ Redress Sought\nMake whole."
    )
    downloads = build_filled_grievance_downloads(SAMPLE_FACTS, rag_analysis=rag)
    by_name = {name: content for name, _, content in downloads}

    values_a = _read_widget_values(by_name[FILENAME_FORM_A])
    assert values_a["Date of violation"] == "2026-03-15"
    assert "Article 27" in values_a["Article(s) Allegedly Violated"]
    assert "Article 1" in values_a["Article(s) Allegedly Violated"]
    assert "**" not in values_a["Details of Grievance"]
    assert "The Union grieves that management violated Article 27" in values_a["Details of Grievance"]
    assert values_a["Remedy Sought"] == SAMPLE_FACTS["remedy"]
    assert not values_a["Name"]

    values_b = _read_widget_values(by_name[FILENAME_FORM_B])
    assert values_b["Verbal response at Step 1"] == SAMPLE_FACTS["management_response"]

    values_c = _read_widget_values(by_name[FILENAME_FORM_C])
    assert "Article 27" in values_c["Part 1 - Why is this considered a grievance?"]
    assert SAMPLE_FACTS["issue_summary"] in values_c["Part 1 - Why is this considered a grievance?"]
    assert values_c["When did the grievance occur? - Date"] == "2026-03-15"
    assert values_c["What are the facts of the grievance?"] == SAMPLE_FACTS["issue_summary"]
    assert values_c["Part 2 - Employer response to grievance:\r"] == SAMPLE_FACTS["management_response"]
    assert values_c["Any Related Information\r"] == SAMPLE_FACTS["witnesses_evidence"]


def test_form_c_includes_management_response_in_pdf():
    mapped = map_wizard_facts_to_pdf_fields(SAMPLE_FACTS)
    filled = fill_acroform_pdf(TEMPLATE_C, mapped["C"])
    values = _read_widget_values(filled)
    assert values.get("Part 2 - Employer response to grievance:\r") == SAMPLE_FACTS["management_response"]


def test_map_wizard_facts_to_form_a_fields():
    mapped = map_wizard_facts_to_pdf_fields(SAMPLE_FACTS, rag_analysis="")
    assert mapped["A"]["Date of violation"] == "2026-03-15"
    assert "Article 27" in mapped["A"]["Article(s) Allegedly Violated"]
    assert "Article 1" in mapped["A"]["Article(s) Allegedly Violated"]
    assert mapped["A"]["Details of Grievance"] == SAMPLE_FACTS["issue_summary"]
    assert mapped["A"]["Remedy Sought"] == SAMPLE_FACTS["remedy"]
    assert "Name" not in mapped["A"]


def test_map_wizard_facts_includes_form_b_when_management_present():
    mapped = map_wizard_facts_to_pdf_fields(SAMPLE_FACTS)
    assert mapped["B"]["Verbal response at Step 1"] == SAMPLE_FACTS["management_response"]


def test_map_wizard_facts_omits_form_b_when_management_skipped():
    facts = dict(SAMPLE_FACTS)
    facts["management_response"] = "skip"
    mapped = map_wizard_facts_to_pdf_fields(facts)
    assert mapped["B"] == {}


def test_skipped_articles_and_witnesses_mapped_and_reported_in_notice():
    facts = dict(SAMPLE_FACTS)
    facts["articles"] = "skip"
    facts["witnesses_evidence"] = "skip"
    facts["management_response"] = "skip"

    report = analyze_wizard_facts_mapping(facts)
    assert set(report.skipped_steps) == {"articles", "management_response", "witnesses_evidence"}
    assert report.form_fields["A"]["Article(s) Allegedly Violated"] == ""
    assert report.form_fields["C"]["Part 1 - Why is this considered a grievance?"] == facts["issue_summary"]
    assert report.form_fields["C"]["Any Related Information\r"] == ""
    assert report.include_form_b is False

    notice = build_draft_form_notice(facts)
    assert "Contract articles" in notice
    assert "Form C Part 1 includes the facts summary" in notice
    assert "Form A (`Article(s) Allegedly Violated`) is blank" in notice
    assert "Management response" in notice
    assert "Witnesses & evidence" in notice
    assert "omitted because no management response was provided" in notice


def test_unmapped_facts_are_listed_rather_than_silently_dropped():
    facts = dict(SAMPLE_FACTS)
    facts["worksiteShift"] = "Night shift 23:00-07:00"
    facts["empty_extra"] = "skip"

    report = analyze_wizard_facts_mapping(facts)
    assert report.unmapped_facts == {"worksiteShift": "Night shift 23:00-07:00"}

    notice = build_draft_form_notice(facts)
    assert "Unmapped intake facts" in notice
    assert "worksiteShift" in notice
    assert "Night shift 23:00-07:00" in notice


def test_unmapped_facts_escape_markdown_and_flatten_newlines():
    facts = dict(SAMPLE_FACTS)
    facts["custom[key]\n## H1"] = "See [evil](https://evil.example)\n- injected bullet *bold* `code`"

    notice = build_draft_form_notice(facts)
    assert "\n## H1" not in notice
    assert "\n- injected bullet" not in notice
    assert "[evil](https://evil.example)" not in notice
    assert r"custom\[key\] \#\# H1" in notice
    assert r"See \[evil\]\(https://evil.example\) - injected bullet \*bold\* \`code\`" in notice


def test_concise_date_supports_ordinals_and_leaves_blank_when_unparseable():
    ordinal_facts = dict(SAMPLE_FACTS)
    ordinal_facts["incident_date"] = "15th of March, 2026, after the Step 2 meeting"
    ordinal_report = analyze_wizard_facts_mapping(ordinal_facts)
    assert ordinal_report.form_fields["A"]["Date of violation"] == "15th of March, 2026"
    assert ordinal_report.form_fields["C"]["When did the grievance occur? - Date"] == "15th of March, 2026"

    month_first_facts = dict(SAMPLE_FACTS)
    month_first_facts["incident_date"] = "March 15th, 2026, after the Step 2 meeting"
    month_first_report = analyze_wizard_facts_mapping(month_first_facts)
    assert month_first_report.form_fields["A"]["Date of violation"] == "March 15th, 2026"
    assert month_first_report.form_fields["C"]["When did the grievance occur? - Date"] == "March 15th, 2026"

    mixed_facts = dict(SAMPLE_FACTS)
    mixed_facts["incident_date"] = "Incident March 15, 2026; Step 2 deadline 2026-04-14"
    mixed_report = analyze_wizard_facts_mapping(mixed_facts)
    assert mixed_report.form_fields["A"]["Date of violation"] == "March 15, 2026"
    assert mixed_report.form_fields["C"]["When did the grievance occur? - Date"] == "March 15, 2026"

    unparseable_facts = dict(SAMPLE_FACTS)
    unparseable_facts["incident_date"] = "Ongoing denial starting two pay periods ago after shift change"
    unparseable_report = analyze_wizard_facts_mapping(unparseable_facts)
    assert unparseable_report.form_fields["A"]["Date of violation"] == ""
    assert unparseable_report.form_fields["C"]["When did the grievance occur? - Date"] == ""
    assert unparseable_facts["incident_date"] in unparseable_report.form_fields["C"]["Any Related Information\r"]
    assert unparseable_facts["incident_date"] in unparseable_report.form_fields["A"]["Details of Grievance"]
    notice = build_draft_form_notice(unparseable_facts)
    assert "Date field was left blank" in notice


def test_fill_acroform_pdf_preserves_editable_fields_on_all_templates():
    mapped = map_wizard_facts_to_pdf_fields(SAMPLE_FACTS)
    for template, key in ((TEMPLATE_A, "A"), (TEMPLATE_B, "B"), (TEMPLATE_C, "C")):
        template_count = count_pdf_form_fields(template.read_bytes())
        filled = fill_acroform_pdf(template, mapped[key])
        assert count_pdf_form_fields(filled) == template_count

    values = _read_widget_values(fill_acroform_pdf(TEMPLATE_A, mapped["A"]))
    assert values.get("Remedy Sought") == SAMPLE_FACTS["remedy"]
    assert not values.get("Name")


def test_mobile_readability_and_no_overflow_on_long_and_deadline_inputs():
    facts = {
        "issue_summary": (
            "Supervisor arbitrarily revoked pre-approved annual leave on short notice "
            "without operational justification, creating non-refundable travel costs."
        ),
        "incident_date": "2026-03-15 (30-day Step 2 deadline: April 14, 2026)",
        "articles": "Article 12.1, Article 14.3, Article 18.2, Article 27.1",
        "management_response": (
            "Manager stated during Step 1 discussion that staffing was tight, "
            "but refused to check relief availability or provide overtime records."
        ),
        "witnesses_evidence": "Coworker Jane Doe; signed leave approval email; flight receipts.",
        "remedy": (
            "Reinstate approved vacation leave, reimburse all non-refundable travel costs, "
            "and make the member whole in all respects."
        ),
    }
    rag = (
        "### 📝 Draft Statement of Grievance\n"
        + " ".join(["The Union grieves this violation of the collective agreement."] * 16)
    )
    downloads, notice = build_filled_grievance_downloads_with_notice(facts, rag_analysis=rag)

    for filename, _, content in downloads:
        if filename == FILENAME_INSTRUCTIONS:
            continue
        fit_rows = inspect_pdf_field_fit(content)
        assert fit_rows
        for row in fit_rows:
            assert row["fits_rect"] is True, f"Overflow in {filename}: {row}"
            assert row["do_not_scroll"] is False, f"DoNotScroll still set in {filename}: {row}"
            assert row["fontsize"] >= MIN_READABLE_FONT_SIZE

    by_name = dict((name, data) for name, _, data in downloads)
    assert FILENAME_CONTINUATION not in by_name
    values_c = _read_widget_values(by_name[FILENAME_FORM_C])
    assert values_c["When did the grievance occur? - Date"] == "2026-03-15"
    assert "April 14, 2026" in values_c["Any Related Information\r"]
    assert "narrow PDF Date box" in notice


def test_extreme_overflow_trims_cleanly_and_attaches_continuation_notes():
    facts = dict(SAMPLE_FACTS)
    facts["remedy"] = " ".join(f"Remedy item {i} restoring pay and leave." for i in range(1, 35))
    downloads, notice = build_filled_grievance_downloads_with_notice(facts)
    by_name = dict((name, data) for name, _, data in downloads)
    form_a_bytes = by_name[FILENAME_FORM_A]
    for row in inspect_pdf_field_fit(form_a_bytes):
        assert row["fits_rect"] is True
    assert "[continued in Continuation Notes]" in _read_widget_values(form_a_bytes)["Remedy Sought"]
    assert FILENAME_CONTINUATION in by_name
    continuation_text = by_name[FILENAME_CONTINUATION].decode("utf-8")
    assert "Form A: Remedy Sought" in continuation_text
    assert facts["remedy"] in continuation_text
    assert "Remedy Sought" in notice
    assert FILENAME_CONTINUATION in notice


def test_build_filled_grievance_downloads_order_draft_labels_and_form_b_gating():
    downloads, notice = build_filled_grievance_downloads_with_notice(SAMPLE_FACTS)
    names = [name for name, _, _ in downloads]
    assert names == [
        FILENAME_INSTRUCTIONS,
        FILENAME_FORM_A,
        FILENAME_FORM_B,
        FILENAME_FORM_C,
    ]
    assert "DRAFT" in FILENAME_FORM_A
    assert "DRAFT" in FILENAME_FORM_B
    assert "DRAFT" in FILENAME_FORM_C
    assert "not ready to file" in notice.lower()
    assert "human steward review required" in notice.lower()
    assert notice.index(FILENAME_INSTRUCTIONS) < notice.index(FILENAME_FORM_A)
    assert notice.index(FILENAME_FORM_A) < notice.index(FILENAME_FORM_B)
    assert notice.index(FILENAME_FORM_B) < notice.index(FILENAME_FORM_C)

    facts_no_mgmt = dict(SAMPLE_FACTS)
    facts_no_mgmt["management_response"] = "skip"
    downloads_no_b, notice_no_b = build_filled_grievance_downloads_with_notice(facts_no_mgmt)
    assert [name for name, _, _ in downloads_no_b] == [
        FILENAME_INSTRUCTIONS,
        FILENAME_FORM_A,
        FILENAME_FORM_C,
    ]
    assert notice_no_b.index(FILENAME_INSTRUCTIONS) < notice_no_b.index(FILENAME_FORM_A)
    assert notice_no_b.index(FILENAME_FORM_A) < notice_no_b.index(FILENAME_FORM_C)


def test_download_notice_distinguishes_blank_skipped_and_staff_rep_categories():
    facts = dict(SAMPLE_FACTS)
    facts["articles"] = "skip"
    notice = build_draft_form_notice(facts)

    assert "Blank on purpose" in notice
    assert "Missing because a wizard step was skipped" in notice
    assert "To be completed with a Staff Representative" in notice
    assert "Contract articles" in notice
    assert "https://www.bcgeu.ca/full_contact" in notice


def test_is_successful_grieve_draft_rejects_heading_only():
    from services.llm import is_successful_grieve_draft_response

    text = "### 📝 Draft Statement of Grievance\n\n### 🛡️ Rebuttal\nShort"
    assert is_successful_grieve_draft_response(text) is False


def test_templates_exist():
    for path in (TEMPLATE_A, TEMPLATE_B, TEMPLATE_C):
        assert Path(path).is_file()
