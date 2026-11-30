"""Fill official BCGEU grievance AcroForm PDFs from Grievance Builder wizard facts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf

FORMS_DIR = Path(__file__).resolve().parent.parent / "public" / "docs" / "forms"

TEMPLATE_A = FORMS_DIR / "Grievance_-_A_-_Grievor_Case.pdf"
TEMPLATE_B = FORMS_DIR / "Grievance_-_B_-_Notify_Designates.pdf"
TEMPLATE_C = FORMS_DIR / "Grievance_-_C_-_Steward_Case.pdf"
TEMPLATE_INSTRUCTIONS = FORMS_DIR / "Grievance_-_0_-_Instructions.pdf"

FILENAME_INSTRUCTIONS = "Grievance_-_0_-_Instructions.pdf"
FILENAME_FORM_A = "Grievance_-_A_-_Grievor_Case_DRAFT.pdf"
FILENAME_FORM_B = "Grievance_-_B_-_Notify_Designates_DRAFT.pdf"
FILENAME_FORM_C = "Grievance_-_C_-_Steward_Case_DRAFT.pdf"
FILENAME_CONTINUATION = "Grievance_-_Continuation_Notes_DRAFT.txt"

EMPTY_FACT_VALUES = frozenset({"skip", "none", "n/a", "na", "not sure", "unknown"})

ARTICLE_ONE_PATTERN = re.compile(r"\barticle\s*1\b", re.IGNORECASE)

DRAFT_STATEMENT_HEADINGS = (
    re.compile(r"^###\s*📝\s*Draft Statement of Grievance\s*$", re.IGNORECASE),
    re.compile(r"^###\s*Draft Statement of Grievance\s*$", re.IGNORECASE),
)

FONT_SIZE_LADDER: tuple[float, ...] = (9.0, 8.5, 8.0, 7.5, 7.0, 6.5)
MIN_READABLE_FONT_SIZE: float = FONT_SIZE_LADDER[-1]

# Narrow Date widget widths (points) from templates: Form A = 122.2, Form C = 104.0
FORM_A_DATE_INNER_WIDTH = 118.0
FORM_C_DATE_INNER_WIDTH = 100.0

CONCISE_DATE_PATTERNS = (
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    re.compile(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?(?:\s+of)?\s+"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"(?:,?\s+\d{4})?\b",
        re.IGNORECASE,
    ),
)

_MARKDOWN_ESCAPE_RE = re.compile(r"([\\`*_\[\]()<>#|~])")

MAPPED_WIZARD_FACT_LABELS: dict[str, str] = {
    "issue_summary": "What happened",
    "incident_date": "Key dates",
    "articles": "Contract articles",
    "management_response": "Management response",
    "witnesses_evidence": "Witnesses & evidence",
    "remedy": "Remedy sought",
}

OPTIONAL_SKIPPABLE_STEPS: tuple[tuple[str, str, str], ...] = (
    (
        "articles",
        "Contract articles",
        "Form A (`Article(s) Allegedly Violated`) is blank; Form C Part 1 includes the facts summary, "
        "while specific contract/statutory article citations remain to be added (verify with a Staff Representative if unsure).",
    ),
    (
        "management_response",
        "Management response",
        "Form B was omitted; complete Form B (`Verbal response at Step 1`) and Form C Part 2 once Step 1 discussion occurs.",
    ),
    (
        "witnesses_evidence",
        "Witnesses & evidence",
        "Form C (`Name of Witnesses involved` and `Any Related Information`) needs witness details and supporting documents.",
    ),
)

_AP_TOKEN_RE = re.compile(
    r"([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+Td"
    r"|\(((?:\\.|[^\\()])*)\)\s*Tj"
    r"|/\S+\s+([-+]?\d*\.?\d+)\s+Tf"
)


@dataclass
class WizardFactMappingReport:
    """Structured mapping result showing mapped fields, skipped steps, and unmapped facts."""

    form_fields: dict[str, dict[str, str]]
    mapped_facts: dict[str, list[str]] = field(default_factory=dict)
    unmapped_facts: dict[str, str] = field(default_factory=dict)
    skipped_steps: list[str] = field(default_factory=list)
    include_form_b: bool = False
    overflow_notes: list[str] = field(default_factory=list)


def _clean_fact(facts: dict[str, str], key: str) -> str:
    value = (facts.get(key) or "").strip()
    if not value or value.lower() in EMPTY_FACT_VALUES:
        return ""
    return value


def _clean_markdown_for_pdf(text: str) -> str:
    """Normalize line endings and strip inline markdown markup for plain PDF fields."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _format_articles(articles: str) -> str:
    if not articles:
        return ""
    lower = articles.lower()
    if "other relevant" in lower:
        return articles
    if ARTICLE_ONE_PATTERN.search(articles):
        return f"{articles}; and all other relevant articles"
    return f"{articles}; Article 1 and all other relevant articles"


def _escape_markdown_inline(text: str) -> str:
    """Flatten line breaks and escape Markdown metacharacters for safe notice interpolation."""
    flattened = " ".join(text.replace("\r\n", "\n").replace("\r", "\n").split())
    return _MARKDOWN_ESCAPE_RE.sub(r"\\\1", flattened)


def _fit_concise_date(
    incident: str,
    max_width: float,
    fontsize: float = 7.0,
) -> tuple[str, bool]:
    """Return a concise date fitting max_width (or '' if unparseable), plus whether shortened."""
    single_line = " ".join(incident.split())
    if not single_line:
        return "", False
    if pymupdf.get_text_length(single_line, fontname="helv", fontsize=fontsize) <= max_width - 2.0:
        return single_line, False

    matches: list[re.Match[str]] = []
    for pattern in CONCISE_DATE_PATTERNS:
        matches.extend(pattern.finditer(single_line))
    matches.sort(key=lambda m: (m.start(), -(m.end() - m.start())))

    for match in matches:
        candidate = match.group(0)
        if pymupdf.get_text_length(candidate, fontname="helv", fontsize=fontsize) <= max_width - 2.0:
            return candidate, True

    return "", True


def extract_draft_statement(rag_text: str) -> str:
    """Pull draft statement section from RAG analysis when present."""
    if not rag_text:
        return ""
    lines = rag_text.splitlines()
    capture = False
    collected: list[str] = []
    for line in lines:
        stripped = line.strip()
        if any(pattern.match(stripped) for pattern in DRAFT_STATEMENT_HEADINGS):
            capture = True
            continue
        if capture:
            if stripped.startswith("###"):
                break
            collected.append(line)
    return "\n".join(collected).strip()


def analyze_wizard_facts_mapping(
    facts: dict[str, str],
    rag_analysis: str = "",
) -> WizardFactMappingReport:
    """Map wizard facts to PDF fields while tracking skipped steps and unmapped facts."""
    issue = _clean_fact(facts, "issue_summary")
    incident = _clean_fact(facts, "incident_date")
    articles = _format_articles(_clean_fact(facts, "articles"))
    management = _clean_fact(facts, "management_response")
    witnesses_raw = _clean_fact(facts, "witnesses_evidence")
    remedy = _clean_fact(facts, "remedy")

    draft_statement = _clean_markdown_for_pdf(extract_draft_statement(rag_analysis))
    details = draft_statement or issue

    date_a, date_a_shortened = _fit_concise_date(incident, FORM_A_DATE_INNER_WIDTH)
    date_c, date_c_shortened = _fit_concise_date(incident, FORM_C_DATE_INNER_WIDTH)

    if date_a_shortened and incident and incident not in details:
        details = f"{details}\nKey dates: {incident}".strip()

    part_1_parts = []
    if articles:
        part_1_parts.append(f"Articles allegedly violated: {articles}")
    if issue:
        part_1_parts.append(issue)
    form_c_part_1 = "\n".join(part_1_parts)

    related_parts = []
    if witnesses_raw:
        related_parts.append(witnesses_raw)
    if (date_a_shortened or date_c_shortened) and incident:
        related_parts.append(f"Key dates / deadlines: {incident}")
    form_c_related = "\n".join(related_parts)

    form_a = {
        "Date of violation": date_a,
        "Article(s) Allegedly Violated": articles,
        "Details of Grievance": details,
        "Remedy Sought": remedy,
    }

    form_b: dict[str, str] = {}
    if management:
        form_b["Verbal response at Step 1"] = management

    form_c = {
        "What are the facts of the grievance?": issue,
        "When did the grievance occur? - Date": date_c,
        "Part 1 - Why is this considered a grievance?": form_c_part_1,
        "Part 2 - Employer response to grievance:\r": management,
        "Any Related Information\r": form_c_related,
    }

    mapped_facts: dict[str, list[str]] = {}
    if issue:
        targets = ["Form C: Part 1", "Form C: What are the facts of the grievance?"]
        if not draft_statement:
            targets.insert(0, "Form A: Details of Grievance")
        mapped_facts["issue_summary"] = targets
    if incident:
        targets = []
        if date_a:
            targets.append("Form A: Date of violation")
        if date_c:
            targets.append("Form C: When did the grievance occur? - Date")
        if date_a_shortened or date_c_shortened:
            targets.append("Form C: Any Related Information (full timeline)")
        mapped_facts["incident_date"] = targets
    if articles:
        mapped_facts["articles"] = ["Form A: Article(s) Allegedly Violated", "Form C: Part 1"]
    if management:
        mapped_facts["management_response"] = [
            "Form B: Verbal response at Step 1",
            "Form C: Part 2 - Employer response to grievance",
        ]
    if witnesses_raw:
        mapped_facts["witnesses_evidence"] = ["Form C: Any Related Information"]
    if remedy:
        mapped_facts["remedy"] = ["Form A: Remedy Sought"]

    skipped_steps = [
        step_id for step_id, _, _ in OPTIONAL_SKIPPABLE_STEPS if not _clean_fact(facts, step_id)
    ]

    unmapped_facts: dict[str, str] = {}
    for key, raw_val in facts.items():
        if key in MAPPED_WIZARD_FACT_LABELS:
            continue
        cleaned = _clean_fact(facts, key)
        if cleaned:
            unmapped_facts[key] = cleaned

    overflow_notes: list[str] = []
    if date_a_shortened or date_c_shortened:
        if date_a or date_c:
            overflow_notes.append(
                "Full `Key dates` text exceeded the narrow PDF Date box, so the concise date was "
                "placed in the Date field and the full timeline was preserved on Form C (`Any Related Information`)."
            )
        else:
            overflow_notes.append(
                "No concise date could be extracted for the narrow PDF Date box (Date field was left blank); "
                "the full `Key dates` text was preserved on Form C (`Any Related Information`) and Form A (`Details of Grievance`)."
            )

    return WizardFactMappingReport(
        form_fields={"A": form_a, "B": form_b, "C": form_c},
        mapped_facts=mapped_facts,
        unmapped_facts=unmapped_facts,
        skipped_steps=skipped_steps,
        include_form_b=form_b_has_mappable_data(form_b),
        overflow_notes=overflow_notes,
    )


def map_wizard_facts_to_pdf_fields(
    facts: dict[str, str],
    rag_analysis: str = "",
) -> dict[str, dict[str, str]]:
    """Map wizard fact ids to AcroForm field names per form template."""
    return analyze_wizard_facts_mapping(facts, rag_analysis=rag_analysis).form_fields


def _unescape_pdf_string(raw: str) -> str:
    """Decode PDF literal string escapes produced in widget appearance streams."""
    out: list[str] = []
    i = 0
    length = len(raw)
    while i < length:
        ch = raw[i]
        if ch == "\\" and i + 1 < length:
            nxt = raw[i + 1]
            if nxt in ("(", ")", "\\"):
                out.append(nxt)
                i += 2
                continue
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt.isdigit():
                octal = nxt
                j = i + 2
                while j < length and len(octal) < 3 and raw[j].isdigit():
                    octal += raw[j]
                    j += 1
                out.append(chr(int(octal, 8)))
                i = j
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _ap_fits_widget_rect(
    doc: pymupdf.Document,
    widget: pymupdf.Widget,
    fallback_fontsize: float,
) -> tuple[bool, dict[str, Any]]:
    """Check whether a widget's rendered /AP stream fits inside its rect without clipping."""
    ap = doc.xref_get_key(widget.xref, "AP")
    match = re.search(r"/N\s+(\d+)\s+0\s+R", ap[1] if ap else "")
    if not match:
        return True, {"lines": 0, "max_x": 0.0, "min_y": widget.rect.height, "fontsize": fallback_fontsize}

    stream = doc.xref_stream(int(match.group(1))).decode("cp1252", errors="replace")
    rect_w = float(widget.rect.width)
    rect_h = float(widget.rect.height)

    x = 0.0
    y = 0.0
    fs = fallback_fontsize
    lines = 0
    max_x = 0.0
    min_y = rect_h
    fits = True

    for tok in _AP_TOKEN_RE.finditer(stream):
        if tok.group(1) is not None:
            x += float(tok.group(1))
            y += float(tok.group(2))
        elif tok.group(4) is not None:
            fs = float(tok.group(4))
        elif tok.group(3) is not None:
            lines += 1
            text_line = _unescape_pdf_string(tok.group(3)).rstrip()
            line_w = pymupdf.get_text_length(text_line, fontname="helv", fontsize=fs) if text_line else 0.0
            end_x = x + line_w
            max_x = max(max_x, end_x)
            min_y = min(min_y, y)
            if end_x > rect_w - 1.0:
                fits = False
            if y < 1.0 + 0.15 * fs or y + 0.75 * fs > rect_h - 0.5:
                fits = False

    return fits, {
        "lines": lines,
        "max_x": round(max_x, 2),
        "rect_w": round(rect_w, 2),
        "min_y": round(min_y, 2),
        "rect_h": round(rect_h, 2),
        "fontsize": fs,
    }


def _trim_value_to_fit(
    doc: pymupdf.Document,
    widget: pymupdf.Widget,
    value: str,
    fontsize: float,
) -> str:
    """Trim overflowing text at a clean word boundary so it fits inside widget.rect."""
    suffix = "…" if widget.rect.width < 150 else " … [continued in Continuation Notes]"
    words = value.split(" ")

    # First binary-search on word boundaries for clean readability.
    if len(words) > 1:
        lo, hi = 1, len(words) - 1
        best: str | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = " ".join(words[:mid]).rstrip() + suffix
            widget.text_fontsize = fontsize
            widget.field_value = candidate
            widget.update()
            fits, _ = _ap_fits_widget_rect(doc, widget, fontsize)
            if fits:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best

    # Fallback: character-level binary search when a single unbroken token overflows.
    lo, hi = 1, len(value)
    best_chars = suffix
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = value[:mid].rstrip() + suffix
        widget.text_fontsize = fontsize
        widget.field_value = candidate
        widget.update()
        fits, _ = _ap_fits_widget_rect(doc, widget, fontsize)
        if fits:
            best_chars = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best_chars


def fill_acroform_pdf_with_report(
    template_path: Path,
    field_values: dict[str, str],
) -> tuple[bytes, dict[str, str]]:
    """
    Write field values into a PDF template without flattening the form.
    Scales font sizes within readable bounds so filled text does not overflow,
    and returns (pdf_bytes, overflow_fields) mapping any trimmed field to its original value.
    """
    doc = pymupdf.open(template_path)
    overflow_fields: dict[str, str] = {}

    for page in doc:
        for widget in page.widgets() or []:
            name = widget.field_name
            if not name or name not in field_values:
                continue
            raw_value = field_values[name]
            if not raw_value:
                continue

            value = raw_value.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not value:
                continue

            is_multiline = bool(widget.field_flags & pymupdf.PDF_TX_FIELD_IS_MULTILINE)
            if not is_multiline:
                value = " ".join(value.splitlines()).strip()

            # Allow scrolling/editing in mobile PDF readers rather than locking at box edge.
            widget.field_flags &= ~pymupdf.PDF_TX_FIELD_IS_DO_NOT_SCROLL
            widget.text_font = "Helv"

            fitted = False
            for fs in FONT_SIZE_LADDER:
                widget.text_fontsize = fs
                widget.field_value = value
                widget.update()
                ok, _ = _ap_fits_widget_rect(doc, widget, fs)
                if ok:
                    fitted = True
                    break

            if not fitted:
                trimmed = _trim_value_to_fit(doc, widget, value, MIN_READABLE_FONT_SIZE)
                widget.text_fontsize = MIN_READABLE_FONT_SIZE
                widget.field_value = trimmed
                widget.update()
                overflow_fields[name] = value

    buffer = BytesIO()
    doc.save(buffer, garbage=4, deflate=True)
    doc.close()
    return buffer.getvalue(), overflow_fields


def fill_acroform_pdf(template_path: Path, field_values: dict[str, str]) -> bytes:
    """Write field values into a PDF template without flattening the form."""
    pdf_bytes, _ = fill_acroform_pdf_with_report(template_path, field_values)
    return pdf_bytes


def inspect_pdf_field_fit(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Inspect populated text widgets in a PDF for fit, font size, and mobile flags."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    results: list[dict[str, Any]] = []
    for pno, page in enumerate(doc):
        for widget in page.widgets() or []:
            if widget.field_type != pymupdf.PDF_WIDGET_TYPE_TEXT:
                continue
            if not (widget.field_value or "").strip():
                continue
            fits, metrics = _ap_fits_widget_rect(doc, widget, float(widget.text_fontsize or 0.0))
            results.append(
                {
                    "page": pno + 1,
                    "name": widget.field_name,
                    "value": widget.field_value,
                    "fits_rect": fits,
                    "do_not_scroll": bool(widget.field_flags & pymupdf.PDF_TX_FIELD_IS_DO_NOT_SCROLL),
                    "multiline": bool(widget.field_flags & pymupdf.PDF_TX_FIELD_IS_MULTILINE),
                    **metrics,
                }
            )
    doc.close()
    return results


def form_b_has_mappable_data(form_b: dict[str, str]) -> bool:
    return any(v.strip() for v in form_b.values())


def count_pdf_form_fields(pdf_bytes: bytes) -> int:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    count = 0
    for page in doc:
        count += len(list(page.widgets() or []))
    doc.close()
    return count


def _build_continuation_notes_text(
    overflow_sections: list[tuple[str, str, str]],
    unmapped_facts: dict[str, str] | None = None,
) -> str:
    """Render full untruncated overflow text for attachment when any PDF field was trimmed."""
    lines = [
        "BCGEU Grievance Builder — Continuation Notes (DRAFT — steward review required, not ready to file)",
        "",
        "One or more fields exceeded the fixed PDF box size and were trimmed in the PDF.",
        "Complete untruncated text is preserved below:",
        "",
    ]
    for form_label, field_name, full_text in overflow_sections:
        clean_field = field_name.strip()
        lines.append(f"=== {form_label}: {clean_field} ===")
        lines.append(full_text)
        lines.append("")
    if unmapped_facts:
        lines.append("=== Unmapped Intake Facts ===")
        for key, val in unmapped_facts.items():
            lines.append(f"- {key}: {val}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_draft_form_notice(
    facts: dict[str, str],
    rag_analysis: str = "",
    overflow_notes: list[str] | None = None,
    has_continuation: bool = False,
) -> str:
    """Build a phone-friendly download notice distinguishing blank, skipped, and Staff Rep fields."""
    report = analyze_wizard_facts_mapping(facts, rag_analysis=rag_analysis)

    order_lines = [
        f"1. `{FILENAME_INSTRUCTIONS}` — Steward instructions (do not send Form C to the grievor or employer)",
        f"2. `{FILENAME_FORM_A}` — Form A: Grievor Case (draft)",
    ]
    if report.include_form_b:
        order_lines.append(
            f"3. `{FILENAME_FORM_B}` — Form B: Notify Designates (draft — included because management response was provided)"
        )
        order_lines.append(
            f"4. `{FILENAME_FORM_C}` — Form C: Confidential Steward Fact Sheet (draft — union use only)"
        )
        next_num = 5
    else:
        order_lines.append(
            f"3. `{FILENAME_FORM_C}` — Form C: Confidential Steward Fact Sheet (draft — union use only)"
        )
        order_lines.append(
            f"   *(Form B `{FILENAME_FORM_B}` was omitted because no management response was provided.)*"
        )
        next_num = 4

    if has_continuation:
        order_lines.append(
            f"{next_num}. `{FILENAME_CONTINUATION}` — Continuation Notes (draft — full untruncated text for trimmed PDF fields)"
        )

    skipped_lines = [
        f"  - **{label}** (skipped in wizard) — {guidance}"
        for step_id, label, guidance in OPTIONAL_SKIPPABLE_STEPS
        if step_id in report.skipped_steps
    ]
    if not skipped_lines:
        skipped_block = "  - None — all optional wizard steps were provided."
    else:
        skipped_block = "\n".join(skipped_lines)

    sections = [
        "**Draft grievance forms (editable PDFs — human steward review required, not ready to file)**",
        "**Download & review order:**\n" + "\n".join(order_lines),
        (
            "**Completing on a phone:**\n"
            "Open each PDF in a mobile PDF reader (Apple Files/Preview, Adobe Acrobat, or Google Drive PDF Viewer). "
            "All fields remain editable so you can tap to add details or sign."
        ),
        (
            "**What is blank — and why:**\n"
            "- **Blank on purpose (member contact & signatures):** Member personal/contact details "
            "(Name, Address, Phone, Email, Employer/Worksite, Seniority/Status), Steward contact details, "
            "and all Signatures / Date signed are left empty for privacy and must be completed outside chat.\n"
            "- **Missing because a wizard step was skipped:**\n"
            f"{skipped_block}\n"
            "- **To be completed with a Staff Representative:** Confirm collective agreement articles and filing deadlines "
            "(Instructions / Form A), `FOR BCGEU OFFICE USE ONLY` boxes (Forms A & B), Step 1/Step 2 designate names, "
            "dates, and Step 2 response (Form B), personnel-file discipline history & witness contact details (Form C), "
            "and Staff Representative merit review via your area office (https://www.bcgeu.ca/full_contact)."
        ),
    ]

    if report.unmapped_facts:
        unmapped_lines = [
            f"- **{_escape_markdown_inline(key)}**: {_escape_markdown_inline(val)}"
            for key, val in report.unmapped_facts.items()
        ]
        sections.append(
            "**Unmapped intake facts (no matching PDF field — kept here so nothing is dropped):**\n"
            + "\n".join(unmapped_lines)
        )

    combined_overflow = list(report.overflow_notes)
    if overflow_notes:
        for note in overflow_notes:
            if note not in combined_overflow:
                combined_overflow.append(note)
    if combined_overflow:
        sections.append(
            "**Text overflow / continuation notes:**\n"
            + "\n".join(f"- {note}" for note in combined_overflow)
        )

    return "\n\n".join(sections)


def build_filled_grievance_downloads_with_notice(
    facts: dict[str, str],
    rag_analysis: str = "",
) -> tuple[list[tuple[str, str, bytes]], str]:
    """
    Return (downloads, notice) where downloads are (filename, mime, content) tuples
    in review order (Instructions, Form A, Form B if present, Form C) and notice
    explains blank, skipped, Staff-Rep, and unmapped fields.
    """
    report = analyze_wizard_facts_mapping(facts, rag_analysis=rag_analysis)
    mapped = report.form_fields
    downloads: list[tuple[str, str, bytes]] = []
    overflow_notes: list[str] = []
    overflow_sections: list[tuple[str, str, str]] = []

    instructions = TEMPLATE_INSTRUCTIONS.read_bytes()
    downloads.append((FILENAME_INSTRUCTIONS, "application/pdf", instructions))

    form_specs: list[tuple[str, Path, dict[str, str], bool]] = [
        ("Form A", TEMPLATE_A, mapped["A"], True),
        ("Form B", TEMPLATE_B, mapped["B"], report.include_form_b),
        ("Form C", TEMPLATE_C, mapped["C"], True),
    ]
    filename_by_label = {
        "Form A": FILENAME_FORM_A,
        "Form B": FILENAME_FORM_B,
        "Form C": FILENAME_FORM_C,
    }
    for form_label, template, fields, enabled in form_specs:
        if not enabled:
            continue
        pdf_bytes, overflow_fields = fill_acroform_pdf_with_report(template, fields)
        downloads.append((filename_by_label[form_label], "application/pdf", pdf_bytes))
        for field_name, full_text in overflow_fields.items():
            clean_name = field_name.strip()
            overflow_sections.append((form_label, clean_name, full_text))
            overflow_notes.append(
                f"{form_label} `{clean_name}` exceeded box capacity and was trimmed to fit; "
                f"full text is preserved in `{FILENAME_CONTINUATION}`."
            )

    if overflow_sections:
        continuation_text = _build_continuation_notes_text(
            overflow_sections,
            unmapped_facts=report.unmapped_facts,
        )
        downloads.append(
            (FILENAME_CONTINUATION, "text/plain; charset=utf-8", continuation_text.encode("utf-8"))
        )

    notice = build_draft_form_notice(
        facts,
        rag_analysis=rag_analysis,
        overflow_notes=overflow_notes,
        has_continuation=bool(overflow_sections),
    )
    return downloads, notice


def build_filled_grievance_downloads(
    facts: dict[str, str],
    rag_analysis: str = "",
) -> list[tuple[str, str, bytes]]:
    """
    Return (filename, mime, content) tuples for Chainlit File elements.
    Includes instructions PDF (unchanged) and filled A/C (and B when data exists).
    """
    downloads, _ = build_filled_grievance_downloads_with_notice(facts, rag_analysis=rag_analysis)
    return downloads


DRAFT_FORM_NOTICE = build_draft_form_notice({})
