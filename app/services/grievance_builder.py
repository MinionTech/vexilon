"""Grievance Builder wizard state machine for Grieve persona."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

WIZARD_SESSION_KEY = "grieve_wizard"

BUILDER_KICKOFF_EXACT = frozenset(
    {
        "grievance builder",
        "start grievance builder",
        "build a grievance",
        "start the grievance builder wizard",
    }
)

OPTIONAL_WIZARD_STEP_IDS = frozenset({"articles", "management_response", "witnesses_evidence"})
EMPTY_FACT_VALUES = frozenset({"skip", "none", "n/a", "na", "not sure", "unknown"})

DRAFT_RETRY_COMMANDS = frozenset({"retry draft", "retry", "generate draft"})

BACK_COMMANDS = frozenset({"back", "go back", "previous", "prev"})
KEEP_COMMANDS = frozenset({"keep", "keep current", "unchanged"})
CONFIRM_REVIEW_COMMANDS = frozenset({"confirm", "generate", "generate draft", "yes", "y", "looks good", "proceed"})
ARTICLE_UNCERTAIN_INPUTS = frozenset(
    {"skip", "not sure", "unsure", "unknown", "don't know", "dont know", "idk", "?", "help", "suggest", "none", "n/a"}
)
ARTICLE_ACCEPT_ALL_COMMANDS = frozenset({"confirm", "accept", "yes", "y", "ok", "apply", "all"})
ARTICLE_REJECT_COMMANDS = frozenset({"reject", "no", "n", "none", "decline", "skip"})

PENDING_DRAFT_HELP = (
    "Draft generation did not complete. Your intake facts are saved.\n\n"
    "Type **retry draft** to try again, **restart** to re-enter facts, or **exit wizard** for freeform chat."
)

WIZARD_STEPS: tuple[dict[str, str], ...] = (
    {
        "id": "issue_summary",
        "title": "What happened",
        "prompt": (
            "Briefly describe the workplace issue or management action you are grieving "
            "(who, what, and why it may violate the collective agreement)."
        ),
    },
    {
        "id": "incident_date",
        "title": "Key dates",
        "prompt": (
            "What is the date of the incident or decision (e.g., `2026-03-15`)? "
            "Include when the member first became aware and any deadlines you know of."
        ),
    },
    {
        "id": "articles",
        "title": "Contract articles",
        "prompt": (
            "Which collective agreement article(s) might apply (e.g., Article 10, 12, 18)? "
            "Type **skip** or **not sure** to see suggested candidate articles from your facts."
        ),
    },
    {
        "id": "management_response",
        "title": "Management response",
        "prompt": (
            "Summarize any informal discussions (Step 1) or written responses from management so far. "
            "Type **skip** (or **none**) if none yet."
        ),
    },
    {
        "id": "witnesses_evidence",
        "title": "Witnesses & evidence",
        "prompt": (
            "List witnesses, documents, or other evidence to gather (Form C fact sheet). "
            "Type **skip** (or **none**) if unknown or none yet."
        ),
    },
    {
        "id": "remedy",
        "title": "Remedy sought",
        "prompt": (
            "What remedy should the union seek (e.g., make whole, remove discipline, cease violation)?"
        ),
    },
)

STEP_ALIASES: dict[str, int] = {
    "1": 0,
    "issue_summary": 0,
    "what happened": 0,
    "issue": 0,
    "summary": 0,
    "facts": 0,
    "2": 1,
    "incident_date": 1,
    "key dates": 1,
    "date": 1,
    "dates": 1,
    "timeline": 1,
    "incident": 1,
    "3": 2,
    "articles": 2,
    "contract articles": 2,
    "article": 2,
    "clauses": 2,
    "4": 3,
    "management_response": 3,
    "management response": 3,
    "management": 3,
    "response": 3,
    "employer": 3,
    "5": 4,
    "witnesses_evidence": 4,
    "witnesses & evidence": 4,
    "witnesses and evidence": 4,
    "witnesses": 4,
    "evidence": 4,
    "6": 5,
    "remedy": 5,
    "remedy sought": 5,
    "redress": 5,
}

# Candidate article rules grounded in BCGEU 20th Main Agreement headings.
ARTICLE_SUGGESTION_RULES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        (
            "discipline",
            "disciplin",
            "dismiss",
            "fired",
            "terminat",
            "suspend",
            "suspension",
            "warning",
            "reprimand",
            "probation",
            "just cause",
            "investigation meeting",
            "personnel file",
        ),
        "Article 10 (Dismissal, Suspension and Discipline)",
        "Covers just cause and burden of proof (10.1), dismissal/suspension/discipline (10.2–10.5), personnel files (10.7), and right to have a steward present (10.8).",
    ),
    (
        (
            "harass",
            "bully",
            "discriminat",
            "human rights",
            "accommodat",
            "toxic",
            "misuse of authority",
            "managerial authority",
            "sexual harassment",
        ),
        "Article 1 (Preamble — Clauses 1.7–1.10)",
        "Covers Human Rights Code protections (1.7), discrimination and sexual harassment procedures (1.8–1.9), and bullying/misuse of managerial authority (1.10).",
    ),
    (
        ("steward", "union activity", "union business", "union rep", "representation"),
        "Article 2 (Union Recognition and Rights)",
        "Covers non-discrimination for union activity (2.5), recognition and rights of stewards (2.6), and time off for union business (2.10).",
    ),
    (
        ("posting", "competition", "hiring", "promot", "selection", "panel", "transfer", "appointment", "staffing"),
        "Article 12 (Service Career Policy)",
        "Covers job postings (12.1), selection procedures (12.3), review of staffing decisions (12.5), and transfers (12.7).",
    ),
    (
        ("layoff", "laid off", "recall", "bump", "severance", "workforce adjustment"),
        "Article 13 (Layoff and Recall)",
        "Covers workforce adjustment, notice, bumping, recall rights, and severance.",
    ),
    (
        ("seniority",),
        "Article 11 (Seniority)",
        "Covers seniority calculation, seniority lists, loss of seniority, and bridging of service.",
    ),
    (
        ("hours of work", "schedule", "flextime", "rest period", "meal break", "meal period", "standby"),
        "Article 14 (Hours of Work)",
        "Covers hours of work (14.1), work schedules (14.2), rest periods (14.4), standby (14.5), and meal periods (14.6).",
    ),
    (
        ("shift", "shift premium", "shift change"),
        "Article 15 (Shift Work)",
        "Covers shift scheduling, shift premiums, and shift change notice.",
    ),
    (
        ("overtime", "callout", "call-out", "cto", "banked time"),
        "Article 16 (Overtime)",
        "Covers overtime authorization, compensation, callouts, and overtime equalization.",
    ),
    (
        ("stat holiday", "statutory holiday", "paid holiday", "holiday pay"),
        "Article 17 (Paid Holidays)",
        "Covers designated paid holidays and holiday compensation.",
    ),
    (
        ("vacation", "annual leave"),
        "Article 18 (Annual Vacations)",
        "Covers annual vacation entitlement (18.1), scheduling (18.3), and vacation pay (18.4).",
    ),
    (
        ("sick", "stiip", "ltd", "illness", "medical note", "doctor's note", "disability"),
        "Article 19 (Short-Term Illness and Injury and Long-Term Disability)",
        "Covers STIIP, LTD, and medical/sick leave entitlements.",
    ),
    (
        ("bereavement", "special leave", "family illness", "educational leave", "leave of absence"),
        "Article 20 (Special and Other Leave)",
        "Covers bereavement, family illness, educational leave, and special leave provisions.",
    ),
    (
        ("maternity", "parental", "adoption"),
        "Article 21 (Maternity, Parental and Pre-Adoption Leave)",
        "Covers maternity, parental, and pre-adoption leave entitlements.",
    ),
    (
        ("safety", "ohs", "unsafe", "hazard", "refusal", "ergonomic", "workplace injury"),
        "Article 22 (Occupational Health and Safety)",
        "Covers occupational health and safety protections, joint OHS committees, and unsafe work.",
    ),
    (
        ("contracting out", "contractor", "bargaining unit work"),
        "Article 24 (Contracting Out)",
        "Covers restrictions on contracting out bargaining unit work.",
    ),
    (
        ("benefit", "dental", "extended health", "insurance", "health and welfare"),
        "Article 25 (Health and Welfare)",
        "Covers extended health, dental, and group benefit entitlements.",
    ),
    (
        ("wage", "pay", "underpaid", "overpaid", "allowance", "travel", "meal allowance", "substitution", "acting pay"),
        "Article 27 (Payment of Wages and Allowances)",
        "Covers payment of wages, substitution/acting pay, and travel/meal allowances.",
    ),
    (
        ("classif", "reclassif", "job evaluation"),
        "Article 28 (Classification and Reclassification)",
        "Covers position classification and reclassification procedures.",
    ),
    (
        ("auxiliary", "aux "),
        "Article 31 (Auxiliary Employees)",
        "Covers auxiliary seniority, hours, recall, and conversion rights.",
    ),
)

GENERAL_FALLBACK_ARTICLES: tuple[tuple[str, str], ...] = (
    (
        "Article 6 (Employer's Rights)",
        "Retains management and directing of employees with the Employer except as the agreement otherwise specifies — a specific limiting provision must also be identified.",
    ),
    (
        "Article 8 (Grievances)",
        "Governs the grievance procedure, Step 1/Step 2 process, and filing time limits.",
    ),
    (
        "Article 1 (Preamble — Clauses 1.7–1.10)",
        "Covers fair treatment, Human Rights Code (1.7), and misuse of managerial authority (1.10).",
    ),
)

_EDIT_PREFIX_RE = re.compile(r"^(?:edit|change)\s+(?:step\s+)?(.+?)\s*$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_MONTH_PATTERN = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_MONTH_NAME_FIRST_RE = re.compile(
    rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
    re.IGNORECASE,
)
_DAY_FIRST_MONTH_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?\s+({_MONTH_PATTERN})\.?,?\s+(\d{{4}})\b",
    re.IGNORECASE,
)
_MONTH_DAY_NO_YEAR_RE = re.compile(
    rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_DAY_MONTH_NO_YEAR_RE = re.compile(
    rf"\b(\d{{1,2}})(st|nd|rd|th)?(?:\s+(of))?\s+({_MONTH_PATTERN})\.?(?!\w)",
    re.IGNORECASE,
)
_SLASH_NUMERIC_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b")
_TIME_SUFFIX_RE = re.compile(
    r"^\s*(?:at|around|@)\s+\d{1,2}(?:(?::\d{2})(?:\s*(?:a\.m\.|p\.m\.|am|pm))?|\s*(?:a\.m\.|p\.m\.|am|pm|o'clock))(?=\s|$|[,.;!?])",
    re.IGNORECASE,
)
_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

WIZARD_INTRO = """## Grievance Builder

This 6-step intake (+ review) helps you organize grievance facts and generate **editable, partially filled BCGEU grievance PDFs** (Forms A, B when applicable, and C) plus contract-backed analysis.

**What you'll walk through:**
1. What happened *(required)*
2. Key dates *(required — checks Step 1 / Step 2 timelines)*
3. Contract articles *(optional — suggests candidate articles if skipped)*
4. Management response *(optional)*
5. Witnesses & evidence *(optional)*
6. Remedy sought *(required)*
→ **Review & Confirm** before generating the draft

**What you'll need:** a brief summary of what happened, the incident or notification date, any known contract articles, management's response and witnesses/evidence if available, and the remedy sought. Member contact fields are intentionally left blank.

**Important:** Downloads are **draft working copies for human steward and Staff Representative review only**—they are **not** ready to file.

Commands at any step: **back**, **edit 1–6**, **skip** (where optional), **restart**, **exit wizard**.

---

"""


@dataclass
class WizardTurnResult:
    handled: bool = False
    generate_draft: bool = False
    draft_query: str = ""
    assistant_message: str = ""


def default_wizard_state() -> dict[str, Any]:
    return {
        "active": True,
        "step": 0,
        "facts": {},
        "pending_draft": False,
        "reviewing": False,
        "return_to_review": False,
        "return_step": None,
        "return_stack": [],
        "pending_article_suggestions": [],
    }


def is_builder_kickoff(message: str) -> bool:
    lower = (message or "").strip().lower()
    if lower in BUILDER_KICKOFF_EXACT:
        return True
    return lower.startswith("i need to file a grievance") and "builder" in lower


def wizard_state_after_failed_draft(facts: dict[str, str]) -> dict[str, Any]:
    """Retryable wizard session after draft generation failed."""
    return {
        "active": True,
        "step": len(WIZARD_STEPS),
        "facts": dict(facts),
        "pending_draft": True,
        "reviewing": False,
        "return_to_review": False,
        "return_step": None,
        "return_stack": [],
        "pending_article_suggestions": [],
    }


def wizard_state_after_successful_draft() -> dict[str, Any]:
    return {
        "active": False,
        "step": len(WIZARD_STEPS),
        "facts": {},
        "pending_draft": False,
        "reviewing": False,
        "return_to_review": False,
        "return_step": None,
        "return_stack": [],
        "pending_article_suggestions": [],
    }


def should_activate_wizard(persona: str, message: str, wizard: dict[str, Any] | None) -> bool:
    if wizard and wizard.get("active"):
        return True
    return is_builder_kickoff(message)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return datetime(year, month, day).date()
    except ValueError:
        return None


_INCIDENT_TRIGGER_RE = re.compile(
    r"\b(?:incident|occurred|happened|decision|notified|notice|aware|awareness|violation|dismiss(?:al|ed)?|suspend(?:ed|sion)?|action)\b",
    re.IGNORECASE,
)
_NON_INCIDENT_DATE_RE = re.compile(
    r"\b(?:deadline|due|limit|expires?|expiry|follow[\s-]?up|reply|response|step\s*2|hearing|meeting|target)\b",
    re.IGNORECASE,
)
_REPLY_DATE_RE = re.compile(r"\b(?:replied|responded)\b", re.IGNORECASE)


def _infer_year_for_month_day(month: int, day: int, ref_today: date) -> date | None:
    """Resolve a month-day date without explicit year relative to ref_today."""
    candidate = _safe_date(ref_today.year, month, day)
    if candidate is not None and candidate <= ref_today + timedelta(days=7):
        return candidate
    prev = _safe_date(ref_today.year - 1, month, day)
    if prev is not None:
        return prev
    return candidate


def _find_yearless_date_matches(
    raw: str,
    explicit_year_spans: list[tuple[int, int]],
    ref_today: date,
) -> list[tuple[int, int, date]]:
    """Find valid month-day matches without an explicit year outside explicit-year spans."""
    def _in_explicit_year_span(start: int, end: int) -> bool:
        return any(not (end <= exp_start or start >= exp_end) for exp_start, exp_end in explicit_year_spans)

    matches: list[tuple[int, int, date]] = []
    for m in _MONTH_DAY_NO_YEAR_RE.finditer(raw):
        if _in_explicit_year_span(m.start(), m.end()):
            continue
        month_token = m.group(1)
        # Skip "may 1)" numbered list markers regardless of capitalization.
        if month_token.lower() == "may" and raw[m.end() : m.end() + 1] == ")":
            continue
        month = _MONTH_MAP[month_token.lower()]
        d = _infer_year_for_month_day(month, int(m.group(2)), ref_today)
        if d is not None:
            matches.append((m.start(), m.end(), d))

    for m in _DAY_MONTH_NO_YEAR_RE.finditer(raw):
        if _in_explicit_year_span(m.start(), m.end()):
            continue
        month_token = m.group(4)
        # Skip lowercase modal "may" without ordinal or "of" (e.g. "Article 1 may apply").
        if month_token.lower() == "may" and not m.group(2) and not m.group(3) and not month_token[0].isupper():
            continue
        month = _MONTH_MAP[month_token.lower()]
        d = _infer_year_for_month_day(month, int(m.group(1)), ref_today)
        if d is not None:
            matches.append((m.start(), m.end(), d))
    return matches


def _extract_dated_matches(raw: str, *, today: date | None = None) -> list[tuple[int, int, date]]:
    """Find all valid, non-overlapping calendar dates in text order."""
    ref_today = today or date.today()
    candidates: list[tuple[int, int, date]] = []
    explicit_year_spans: list[tuple[int, int]] = []

    for m in _ISO_DATE_RE.finditer(raw):
        explicit_year_spans.append((m.start(), m.end()))
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d is not None:
            candidates.append((m.start(), m.end(), d))

    for m in _MONTH_NAME_FIRST_RE.finditer(raw):
        explicit_year_spans.append((m.start(), m.end()))
        month = _MONTH_MAP[m.group(1).lower()]
        d = _safe_date(int(m.group(3)), month, int(m.group(2)))
        if d is not None:
            candidates.append((m.start(), m.end(), d))

    for m in _DAY_FIRST_MONTH_RE.finditer(raw):
        explicit_year_spans.append((m.start(), m.end()))
        month = _MONTH_MAP[m.group(2).lower()]
        d = _safe_date(int(m.group(3)), month, int(m.group(1)))
        if d is not None:
            candidates.append((m.start(), m.end(), d))

    candidates.extend(_find_yearless_date_matches(raw, explicit_year_spans, ref_today))

    for m in _SLASH_NUMERIC_RE.finditer(raw):
        a, b, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        d: date | None = None
        if a > 12 and b <= 12:
            d = _safe_date(year, b, a)
        elif b > 12 and a <= 12:
            d = _safe_date(year, a, b)
        if d is not None:
            candidates.append((m.start(), m.end(), d))

    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    deduped: list[tuple[int, int, date]] = []
    last_end = -1
    for start, end, d in candidates:
        if start >= last_end:
            deduped.append((start, end, d))
            last_end = end
    return deduped


def _clause_before_match(raw: str, start: int) -> str:
    """Return the local clause text preceding a date match."""
    window_start = max(0, start - 80)
    prefix = raw[window_start:start]
    protected = _ABBREV_DOT_RE.sub(lambda m: f"{m.group(1)}\x00", prefix)
    for sep in (";", "\n", "."):
        idx = protected.rfind(sep)
        if idx != -1:
            protected = protected[idx + 1 :]
    return protected.replace("\x00", ".")


def _clause_after_match(raw: str, end: int, next_start: int | None = None) -> str:
    """Return the local clause text following a date match."""
    limit = min(next_start, end + 60) if next_start is not None else min(len(raw), end + 60)
    after = raw[end:limit]
    protected = _ABBREV_DOT_RE.sub(lambda m: f"{m.group(1)}\x00", after)
    has_next_date = next_start is not None and next_start < len(raw)
    seps = (";", "\n", ".", ",") if has_next_date and protected.count(",") == 1 else (";", "\n", ".")
    for sep in seps:
        idx = protected.find(sep)
        if idx != -1:
            protected = protected[:idx]
    return protected.replace("\x00", ".")


def _has_non_incident_role(before: str, after: str = "") -> bool:
    """Return True when local context marks a date as a deadline, reply, or meeting."""
    if _NON_INCIDENT_DATE_RE.search(before):
        return True
    reply_matches = list(_REPLY_DATE_RE.finditer(before))
    if reply_matches and not _INCIDENT_TRIGGER_RE.search(before[reply_matches[-1].end() :]):
        return True
    if after and not _INCIDENT_TRIGGER_RE.search(before) and (
        _NON_INCIDENT_DATE_RE.search(after) or _REPLY_DATE_RE.search(after)
    ):
        return True
    return False


def parse_incident_date(text: str, *, today: date | None = None) -> date | None:
    """Extract an unambiguous incident/awareness date from free-form date text."""
    raw = (text or "").strip()
    if not raw:
        return None

    matches = _extract_dated_matches(raw, today=today)
    if not matches:
        return None

    triggered: list[date] = []
    non_excluded: list[date] = []
    for idx, (start, end, d) in enumerate(matches):
        before = _clause_before_match(raw, start)
        next_start = matches[idx + 1][0] if idx + 1 < len(matches) else None
        after = _clause_after_match(raw, end, next_start)
        has_non_incident = _has_non_incident_role(before, after)
        has_trigger = bool(_INCIDENT_TRIGGER_RE.search(before))
        if has_trigger and not has_non_incident:
            triggered.append(d)
        if not has_non_incident:
            non_excluded.append(d)

    distinct_triggered = set(triggered)
    if len(distinct_triggered) == 1:
        return triggered[0]
    if len(distinct_triggered) > 1:
        return None

    distinct_non_excluded = set(non_excluded)
    if len(distinct_non_excluded) == 1:
        return non_excluded[0]

    return None


def build_deadline_help(incident_text: str, *, today: date | None = None) -> str:
    """Build Article 8 deadline guidance from incident/awareness date text."""
    ref_today = today or date.today()
    parsed = parse_incident_date(incident_text, today=ref_today)
    disclaimer = (
        "*Note: This timeline check is a prompt to verify exact deadlines and any applicable "
        "component agreement with a BCGEU **Staff Representative**—it is not legal advice.*"
    )
    route_note = (
        "For standard grievances, raise **Step 1** orally with the designated local supervisor (Clause 8.2) "
        "before presenting **Step 2** in writing within 30 days (Clause 8.3); however, under **Clause 8.9(a)** "
        "dismissals, probationary rejections, and suspensions over 20 days (or pending investigation) may go "
        "directly to arbitration within 30 days, and under **Clause 8.9(c)** other suspensions may start at "
        "Step 2 within 30 days."
    )

    if parsed is None:
        return (
            "📅 **Grievance Timeline Reference (BCGEU 20th Main Agreement, Article 8):**\n"
            f"- **Routes & initial limits (Clauses 8.2, 8.3 & 8.9(a)/(c)):** {route_note} "
            "(Some component agreements use shorter windows such as 21 days.)\n"
            "- **Extensions & advancement (Clauses 8.14 & 8.6):** Time limits may be altered only **by mutual "
            "consent of both parties in writing** (Clause 8.14). Once filed, advancing to the next level is "
            "governed by Clause 8.6.\n"
            "- If multiple dates or only a deadline were entered, list a single clear `YYYY-MM-DD` incident or awareness date for an estimate.\n"
            f"{disclaimer}"
        )

    step2_deadline = parsed + timedelta(days=30)
    component_21 = parsed + timedelta(days=21)
    days_elapsed = (ref_today - parsed).days
    days_remaining_30 = 30 - days_elapsed

    if days_elapsed < 0:
        status_line = (
            f"📅 **Timeline check ({parsed.isoformat()}):** That date is in the future relative to "
            f"{ref_today.isoformat()}. Please double-check the incident/notification date."
        )
    elif days_elapsed > 30:
        status_line = (
            f"⚠️ **Timeline warning (limit may have passed):** {days_elapsed} days have elapsed since "
            f"{parsed.isoformat()}. Depending on grievance type, route, and any component agreement, the Main Agreement "
            f"**30-day initial filing limit** (**{step2_deadline.isoformat()}**, Clauses 8.3 / 8.9) may have passed "
            f"(and a 21-day component window ended {component_21.isoformat()}). "
            "Missing the applicable 30-day limit can bar initial filing unless extended **by mutual consent "
            "in writing** (Clause 8.14) or measured from a later notification/awareness date (Clause 8.3(b)); "
            f"Clause 8.6 separately governs advancing existing grievances. {route_note}"
        )
    elif days_elapsed == 30:
        status_line = (
            f"⚠️ **Timeline warning (deadline today):** 30 days have elapsed since "
            f"{parsed.isoformat()}. Today (**{step2_deadline.isoformat()}**) is the Main Agreement "
            f"**30-day initial filing limit** (Clauses 8.3 / 8.9; a 21-day component window ended {component_21.isoformat()}, "
            "depending on grievance type, route, and component agreement). File via the applicable route today or confirm "
            "an extension **by mutual consent in writing** (Clause 8.14) or a later notification/awareness date "
            f"(Clause 8.3(b)). {route_note}"
        )
    elif days_elapsed >= 21:
        status_line = (
            f"⚠️ **Timeline warning (limit near):** {days_elapsed} days have elapsed since "
            f"{parsed.isoformat()}. **{days_remaining_30} day(s)** remain until the Main Agreement "
            f"**30-day initial filing limit** (**{step2_deadline.isoformat()}**, Clauses 8.3 / 8.9), and a 21-day "
            f"component window ({component_21.isoformat()}) is reached or passed—exact limits depend on grievance "
            f"type, route, and any component agreement. Act promptly via the applicable route: {route_note}"
        )
    elif days_elapsed >= 14:
        status_line = (
            f"⏳ **Timeline heads-up:** {days_elapsed} days have elapsed since {parsed.isoformat()}. "
            f"**{days_remaining_30} days** remain until the Main Agreement **30-day initial filing limit** "
            f"(**{step2_deadline.isoformat()}**, Clauses 8.3 / 8.9); a 21-day component window would fall on "
            f"**{component_21.isoformat()}**, depending on grievance type, route, and any component agreement. {route_note}"
        )
    else:
        status_line = (
            f"📅 **Timeline estimate ({parsed.isoformat()}):** Depending on grievance type, route, and any "
            "component agreement, the Main Agreement **30-day initial filing limit** falls around "
            f"**{step2_deadline.isoformat()}** (Clauses 8.3 / 8.9; a 21-day component window would be "
            f"**{component_21.isoformat()}**). {route_note}"
        )

    return f"{status_line}\n{disclaimer}"


def suggest_candidate_articles(facts: dict[str, str]) -> list[tuple[str, str]]:
    """Suggest candidate BCGEU Main Agreement articles based on collected facts."""
    haystack = " ".join(
        (facts.get(key) or "").strip()
        for key in ("issue_summary", "incident_date", "management_response", "witnesses_evidence", "remedy")
    ).lower()

    suggestions: list[tuple[str, str]] = []
    seen_labels: set[str] = set()
    for keywords, label, reason in ARTICLE_SUGGESTION_RULES:
        if any(kw in haystack for kw in keywords) and label not in seen_labels:
            suggestions.append((label, reason))
            seen_labels.add(label)

    for label, reason in GENERAL_FALLBACK_ARTICLES:
        if len(suggestions) >= 4:
            break
        if label not in seen_labels:
            # Always include at least 2 concrete suggestions even for sparse facts.
            if len(suggestions) < 2 or label.startswith("Article 6"):
                suggestions.append((label, reason))
                seen_labels.add(label)

    return suggestions[:5]


def _article_suggestions_prompt(suggestions: list[tuple[str, str]]) -> str:
    lines = [
        "**Suggested Candidate Articles (from your facts — BCGEU 20th Main Agreement)**\n",
        "Review these candidate articles and choose what to include:",
    ]
    for idx, (label, reason) in enumerate(suggestions, start=1):
        lines.append(f"{idx}. **{label}** — {reason}")
    lines.append(
        "\nReply with **confirm** (include all), numbers like **1, 2** (include selected), "
        "your own article(s) (e.g., `Article 10, Article 6`), or **reject** to skip articles."
    )
    lines.append("Commands: **back**, **restart**, **exit wizard**.")
    return "\n".join(lines)


def _step_prompt(
    step_index: int,
    facts: dict[str, str] | None = None,
    *,
    return_to_review: bool = False,
    return_step: int | None = None,
) -> str:
    if step_index < 0 or step_index >= len(WIZARD_STEPS):
        return ""
    total = len(WIZARD_STEPS)
    step = WIZARD_STEPS[step_index]
    step_id = step["id"]
    is_optional = step_id in OPTIONAL_WIZARD_STEP_IDS
    editing = return_to_review or return_step is not None

    if return_to_review:
        progress_line = "Remaining: Return to **Review & Confirm**"
    elif return_step is not None:
        progress_line = f"Next: Return to **Step {return_step + 1} of {total}** ({WIZARD_STEPS[return_step]['title']})"
    else:
        remaining = [
            WIZARD_STEPS[i]["title"]
            for i in range(step_index + 1, total)
            if not ((facts or {}).get(WIZARD_STEPS[i]["id"]) or "").strip()
        ]
        if remaining:
            progress_line = (
                f"Remaining ({len(remaining)} step{'s' if len(remaining) != 1 else ''} + review): "
                f"{', '.join(remaining)} → Review & Confirm"
            )
        else:
            progress_line = "Remaining: Review & Confirm"

    header = f"**Step {step_index + 1} of {total} — {step['title']}**"
    if editing:
        header += " *(editing)*"

    parts = [header, progress_line, "", step["prompt"]]

    existing = ((facts or {}).get(step_id) or "").strip()
    if existing:
        display_existing = "*(skipped)*" if existing.lower() in EMPTY_FACT_VALUES else existing
        parts.append(f"\nCurrent answer: {display_existing}\nType a new answer, or type **keep** to keep it.")

    commands = []
    if step_index > 0 or editing:
        commands.append("**back**")
    commands.append("**edit 1–6**")
    if is_optional:
        commands.append("**skip**")
    commands.extend(["**restart**", "**exit wizard**"])
    parts.append(f"\nCommands: {', '.join(commands)}.")

    return "\n".join(parts)


def _review_prompt(facts: dict[str, str], *, today: date | None = None) -> str:
    lines = ["**Review & Confirm — Grievance Intake Summary**\n"]
    for idx, step in enumerate(WIZARD_STEPS, start=1):
        val = (facts.get(step["id"]) or "").strip()
        display = "*(skipped)*" if not val or val.lower() in EMPTY_FACT_VALUES else val
        lines.append(f"{idx}. **{step['title']}:** {display}")

    incident_val = (facts.get("incident_date") or "").strip()
    if incident_val:
        lines.append("")
        lines.append(build_deadline_help(incident_val, today=today))

    lines.append(
        "\n**Draft notice:** Generated analysis and editable PDFs (Forms A/B/C) are **drafts for "
        "human steward and Staff Representative review**—not ready to file."
    )
    lines.append(
        "\nType **confirm** (or **generate draft**) to create the draft, **edit 1–6** (e.g., `edit 2`) "
        "to change any step, **back** to return to Step 6, **restart**, or **exit wizard**."
    )
    return "\n".join(lines)


def wizard_intro_message() -> str:
    return WIZARD_INTRO + _step_prompt(0)


def format_facts_block(facts: dict[str, str]) -> str:
    lines = []
    for step in WIZARD_STEPS:
        value = (facts.get(step["id"]) or "").strip()
        if value and value.lower() not in EMPTY_FACT_VALUES:
            lines.append(f"- **{step['title']}:** {value}")
    return "\n".join(lines) if lines else "- (No facts collected yet)"


def build_draft_query(facts: dict[str, str]) -> str:
    facts_block = format_facts_block(facts)
    return (
        "Grievance Builder — generate draft working documents from these steward-collected facts.\n\n"
        f"{facts_block}\n\n"
        "Produce all mandatory sections from your case builder instructions, including:\n"
        "- Draft Statement of Grievance\n"
        "- Rebuttal of Management Claims (if applicable)\n"
        "- Doctrinal Logic Audit\n"
        "- Redress Sought\n"
        "- Contract & Statutory Authority with verbatim quotes\n\n"
        "The application will attach partially filled official BCGEU PDF forms (A/B/C) "
        "for download after this analysis. Do not invent member contact information.\n\n"
        "State clearly that outputs are drafts for steward review before filing."
    )


def has_required_facts(facts: dict[str, str]) -> bool:
    for step in WIZARD_STEPS:
        if step["id"] in OPTIONAL_WIZARD_STEP_IDS:
            continue
        val = (facts.get(step["id"]) or "").strip().lower()
        if not val or val in EMPTY_FACT_VALUES:
            return False
    return True


def _first_missing_required_step(facts: dict[str, str]) -> int:
    for idx, step in enumerate(WIZARD_STEPS):
        if step["id"] in OPTIONAL_WIZARD_STEP_IDS:
            continue
        val = (facts.get(step["id"]) or "").strip().lower()
        if not val or val in EMPTY_FACT_VALUES:
            return idx
    return 0


def _parse_edit_target(msg: str, *, allow_bare_number: bool = False) -> tuple[bool, int | None]:
    """Return (is_edit_command, step_index_or_None_if_invalid)."""
    stripped = (msg or "").strip()
    if allow_bare_number and stripped.isdigit():
        num = int(stripped)
        if 1 <= num <= len(WIZARD_STEPS):
            return True, num - 1
        return True, None

    match = _EDIT_PREFIX_RE.match(stripped)
    if not match:
        return False, None
    target = match.group(1).strip().lower()
    if target in STEP_ALIASES:
        return True, STEP_ALIASES[target]
    return True, None


def _parse_article_selection(msg: str, suggestions: list[str]) -> tuple[bool, list[str] | None]:
    """Parse number-based selection (e.g. '1, 2' or 'accept 1 and 3').

    Returns (is_numeric_attempt, picked_suggestions_or_None).
    """
    cleaned = re.sub(r"\b(?:accept|select|pick|use|keep|and)\b", " ", msg.lower())
    tokens = [tok for tok in re.split(r"[\s,;]+", cleaned.strip()) if tok]
    if not tokens:
        return False, None
    is_numeric = all(re.fullmatch(r"-?\d+", tok) is not None for tok in tokens)
    if not is_numeric:
        return False, None
    picked: list[str] = []
    seen: set[int] = set()
    for tok in tokens:
        idx = int(tok) - 1
        if idx < 0 or idx >= len(suggestions):
            return True, None
        if idx not in seen:
            picked.append(suggestions[idx])
            seen.add(idx)
    return True, picked


STEP_TITLE_BY_ID: dict[str, str] = {step["id"]: step["title"] for step in WIZARD_STEPS}

_ABBREV_DOT_RE = re.compile(
    r"\b(Jr|Sr|Dr|Mr|Mrs|Ms|St|Art|No|approx|e\.g|i\.e|a\.m|p\.m|"
    r"Jan|Feb|Mar|Apr|Aug|Sep|Sept|Oct|Nov|Dec)\.",
    re.IGNORECASE,
)
_CUE_SPLIT_RE = re.compile(
    r"(?:[,;]+\s*(?:(?:and|but)\s+)?|(?<=[.!?])\s+(?:(?:and|but)\s+)?|\s+(?:and|but)\s+)"
    r"(?=(?:"
    r"(?:what happened|issue(?:\s+summary)?|key\s+dates?|incident\s+date|date(?:\s+of\s+(?:incident|violation|event|awareness))?|"
    r"(?:contract\s+)?articles?|clauses?|management(?:'s)?\s+response|employer(?:'s)?\s+response|"
    r"step\s*1(?:\s+(?:response|discussion|status))?|witness(?:es)?(?:\s*(?:&|and)\s*evidence)?|"
    r"evidence|(?:supporting\s+)?documents?|proof|remedy(?:\s+sought)?|redress(?:\s+sought)?)"
    r"\s*(?:[:=-]|\bis\b|\bare\b|\bwas\b|\bwere\b)"
    r"|witness(?:es)?\s+[A-Z]"
    r"|remedy\s+(?:sought|to|make|rescind|remove|pay|back|reimburse|reinstate|restore|cease)\b"
    r"|(?:(?:i|we)\s+)?(?:(?:management|employer|supervisor|manager|hr)\s+(?:has\s+|have\s+)?"
    r"(?:not\s+(?:yet\s+)?|never\s+|yet\s+to\s+be\s+)(?:contacted|notified|informed|approached|spoken\s+to|talked\s+to|responded|replied)\b"
    r"|(?:not\s+(?:yet\s+)?|haven't|have\s+not|hasn't|has\s+not|didn't|did\s+not)\s+"
    r"(?:contacted?|notified?|spoken\s+to|talked\s+to|met\s+with|heard\s+(?:back\s+)?from|gotten\s+a\s+response\s+from)\s+"
    r"(?:management|employer|supervisor|manager|hr)\b)"
    r"|no\s+(?:witness(?:es)?|evidence|management\s+response|response\s+from\s+management|step\s*1)\b"
    r"))",
    re.IGNORECASE,
)
_EXPLICIT_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("issue_summary", re.compile(r"^(?:what happened|issue(?:\s+summary)?|summary|facts)\s*[:=-]\s*(.+)$", re.IGNORECASE)),
    ("incident_date", re.compile(r"^(?:key\s+dates?|incident\s+date|date(?:\s+of\s+(?:incident|violation|event|awareness))?)\s*(?:[:=-]|\bis\b|\bwas\b)\s*(.+)$", re.IGNORECASE)),
    ("articles", re.compile(r"^(?:contract\s+articles?|articles?|clauses?)\s*(?:[:=-]|\bis\b|\bare\b)\s*(.+)$", re.IGNORECASE)),
    ("management_response", re.compile(r"^(?:management(?:'s)?\s+response|employer(?:'s)?\s+response|step\s*1(?:\s+(?:response|discussion|status))?)\s*(?:[:=-]|\bis\b|\bwas\b)\s*(.+)$", re.IGNORECASE)),
    ("witnesses_evidence", re.compile(r"^(?:witness(?:es)?(?:\s*(?:&|and)\s*evidence)?|evidence|(?:supporting\s+)?documents?|proof)\s*(?:[:=-]|\bis\b|\bare\b|\bwas\b|\bwere\b)\s*(.+)$", re.IGNORECASE)),
    ("remedy", re.compile(r"^(?:remedy(?:\s+sought)?|redress(?:\s+sought)?)\s*(?:[:=-]|\bis\b|\bwere\b)\s*(.+)$", re.IGNORECASE)),
)
_META_COMPLAINT_RE = re.compile(
    r"(?:\bstop\s+asking\s+(?:the\s+)?(?:same|this|that|repeated|duplicate)\s+question\b"
    r"|\b(?:i\s+)?already\s+(?:told\s+you|answered(?:\s+(?:that|this|it))?|gave\s+(?:you|that|this)|said\s+(?:that|this|it)|provided\s+(?:that|this|it)|mentioned\s+(?:that|this|it)|explained\s+(?:that|this|it))\b"
    r"|\byou\s+(?:just\s+|already\s+)?asked\s+(?:that|this|the\s+same)\b"
    r"|\b(?:same|duplicate)\s+question\s+again\b"
    r"|\brepeating\s+yourself\b)",
    re.IGNORECASE,
)
_ARTICLE_MENTION_RE = re.compile(
    r"\b(?:articles?|art\.?|clauses?)\s+\d+(?:\.\d+)*(?:\s*(?:,|and|&|-|–|to)\s*(?:articles?\s+|art\.?\s+|clauses?\s+)?\d+(?:\.\d+)*)*\b",
    re.IGNORECASE,
)
_ARTICLE_NEGATION_RE = re.compile(
    r"\b(?:does\s+not\s+apply|doesn't\s+apply|do\s+not\s+apply|don't\s+apply|not\s+applicable|not\s+violated|was\s+not\s+violated)\b",
    re.IGNORECASE,
)
_MGMT_STATUS_RE = re.compile(
    r"(?:\b(?:management|employer|supervisor|manager|hr)\s+(?:has\s+|have\s+)?"
    r"(?:not\s+(?:yet\s+)?|never\s+|yet\s+to\s+be\s+)(?:contacted|notified|informed|approached|spoken\s+to|talked\s+to|responded|replied)\b"
    r"|\b(?:not\s+(?:yet\s+)?|haven't|have\s+not|hasn't|has\s+not|didn't|did\s+not)\s+"
    r"(?:contacted?|notified?|spoken\s+to|talked\s+to|met\s+with|heard\s+(?:back\s+)?from|gotten\s+a\s+response\s+from)\s+"
    r"(?:management|employer|supervisor|manager|hr)\b"
    r"|\bno\s+(?:management|employer|supervisor|step\s*1)\s+(?:response|reply|discussion|meeting|contact)\b"
    r"|\bmanagement\s+not\s+yet\s+contacted\b"
    r"|\bstep\s*1\s+(?:not\s+(?:yet\s+)?(?:done|held|completed|started)|has\s+not\s+occurred)\b)",
    re.IGNORECASE,
)
_MGMT_EXPLICIT_RESPONSE_RE = re.compile(
    r"(?:\b(?:at|during|in)\s+step\s*1\b"
    r"|\b(?:management|employer|supervisor|manager|hr)\s+(?:responded|replied|claimed|stated|maintained|upheld)\b)",
    re.IGNORECASE,
)
_MGMT_PURE_CLAUSE_RE = re.compile(
    r"^(?:(?:at|during|in)\s+step\s*1\b.*(?:responded|replied|claimed|stated|maintained|upheld|said|denied)"
    r"|(?:management|employer|hr)\s+(?:responded|replied|claimed|stated|maintained|upheld)\b)",
    re.IGNORECASE,
)
_MGMT_GENERAL_ACTION_RE = re.compile(
    r"\b(?:management|employer|supervisor|manager|hr)\s+(?:said|told|denied|refused|rejected|agreed|offered)\b",
    re.IGNORECASE,
)
_NAME_FIRST_TOKEN = r"(?!Manager\b|Supervisor\b|Director\b|Management\b|Employer\b|Union\b|Steward\b|Witness(?:es)?\b)[A-Z][A-Za-z'’-]+"
_NAME_TOKEN = r"(?!Jr\b|Sr\b|II\b|III\b|IV\b)[A-Z][A-Za-z'’-]+"
_NAME_SUFFIX = r"(?:Jr\.?|Sr\.?|II|III|IV)"
_PERSON_NAME = rf"{_NAME_FIRST_TOKEN}(?:\s+{_NAME_TOKEN})*(?:\s+{_NAME_SUFFIX})?"
_MULTI_WORD_NAME = rf"{_NAME_FIRST_TOKEN}(?:\s+{_NAME_TOKEN})+(?:\s+{_NAME_SUFFIX})?"
_WITNESS_CUE_RE = re.compile(
    rf"\b(?i:witness(?:es)?(?:\s+(?:include|includes|included|was|were|is|are))?|witnessed\s+by|observed\s+by|corroborated\s+by)\s+"
    rf"({_PERSON_NAME}(?:\s*(?:,|(?i:and))\s*{_PERSON_NAME})*)"
)
_WITNESS_IN_FRONT_RE = re.compile(
    rf"\b(?i:in\s+front\s+of)\s+({_MULTI_WORD_NAME}(?:\s*(?:,|(?i:and))\s*{_MULTI_WORD_NAME})*)"
)
_WITNESS_SUBJECT_RE = re.compile(
    rf"({_MULTI_WORD_NAME})\s+(?i:witnessed|saw|overheard|was\s+present|was\s+there)\b"
)
_NO_WITNESS_RE = re.compile(
    r"\bno\s+(?:witness(?:es)?|evidence)(?:\s+yet)?(?:\s+or\s+(?:evidence|witness(?:es)?))?\b",
    re.IGNORECASE,
)
_EVIDENCE_HAVE_RE = re.compile(
    r"\b(?:i\s+have|we\s+have|attached|saved|kept)\s+(?:the\s+|an?\s+|copies\s+of\s+)?"
    r"(?:emails?|texts?|text\s+messages?|screenshots?|photos?|recordings?|notes?|letters?|pay\s*stubs?|schedules?|documents?|messages?)\b",
    re.IGNORECASE,
)
_EVIDENCE_NOUN_RE = re.compile(
    r"\b(?:emails?|texts?|text\s+messages?|screenshots?|photos?|recordings?|notes?|letters?|pay\s*stubs?|schedules?|documents?|messages?|suspension\s+letter)\b",
    re.IGNORECASE,
)
_REMEDY_EXPLICIT_RE = re.compile(
    r"(?:^(?:remedy|redress)\s+(?:is|sought|requested|wanted|should\s+be|[:=-])\s*(.+)"
    r"|\b(?:remedy|redress)\s+(?:is|sought|requested|wanted|should\s+be)\s+(.+)"
    r"|^(?:remedy|redress)\s+(?!for\b|to\s+the\b|was\b|were\b|has\b|have\b|had\b|did\b|does\b|never\b|not\b)(.+)"
    r"|\b(?:seeking|i\s+want|we\s+want|asking\s+for|requesting)\s+(?:to\s+)?(?:be\s+made\s+whole|make\s+(?:me|the\s+member)\s+whole|rescind\b.+|remove\b.+|back\s+pay\b.*|reimburse\b.+|reinstate\b.+|an?\s+apology\b.*|cease\b.+)"
    r"|\b(?:i|we)\s+want\s+(?:the\s+)?(?:warning|discipline|suspension)\s+(?:removed|rescinded)\b)",
    re.IGNORECASE,
)
_REMEDY_PURE_START_RE = re.compile(
    r"^(?:remedy|redress|seeking|i\s+want|we\s+want|asking\s+for|requesting|make\s+(?:me|the\s+member|grievor)\s+whole)\b",
    re.IGNORECASE,
)
_REMEDY_GENERAL_RE = re.compile(
    r"\b(?:make\s+(?:me|the\s+member|grievor)\s+whole|rescind\s+(?:the\s+)?(?:warning|discipline|suspension|termination|letter)|"
    r"remove\s+(?:the\s+)?(?:warning|discipline|letter)\s+from|cease\s+and\s+desist)\b",
    re.IGNORECASE,
)
_REMEDY_STEP_ONLY_RE = re.compile(r"\b(?:back\s+pay|full\s+compensation)\b", re.IGNORECASE)


@dataclass
class _MessageExtraction:
    facts: dict[str, str]
    current_clauses: list[str]
    had_meta_complaint: bool = False
    had_out_of_turn: bool = False


def _split_message_clauses(raw: str) -> list[str]:
    """Split a multi-part user message into clauses while preserving abbreviations."""
    clauses: list[str] = []
    for line in re.split(r"[\n;]+", raw):
        line = line.strip()
        if not line:
            continue
        for cue_part in _CUE_SPLIT_RE.split(line):
            cue_part = cue_part.strip()
            if not cue_part:
                continue
            protected = _ABBREV_DOT_RE.sub(lambda m: f"{m.group(1)}\x00", cue_part)
            for sent in re.split(r"(?<=[.!?])\s+", protected):
                restored = sent.replace("\x00", ".").strip().strip(",").strip()
                if restored:
                    clauses.append(restored)
    return clauses


def _extract_date_spans(clause: str, *, today: date | None) -> list[str]:
    matches = _extract_dated_matches(clause, today=today)
    spans: list[str] = []
    for idx, (start, end, _) in enumerate(matches):
        before = _clause_before_match(clause, start)
        next_start = matches[idx + 1][0] if idx + 1 < len(matches) else None
        after = _clause_after_match(clause, end, next_start)
        if _has_non_incident_role(before, after):
            continue
        time_match = _TIME_SUFFIX_RE.match(clause[end:])
        full_end = end + time_match.end() if time_match else end
        spans.append(clause[start:full_end].strip())
    return spans


def _persist_inferred_year(val: str, *, today: date | None = None) -> str:
    """Persist inferred 4-digit years on yearless dates so later turns stay consistent."""
    cleaned = val.strip()
    if not cleaned:
        return val
    ref_today = today or date.today()
    explicit_year_spans: list[tuple[int, int]] = []
    for pattern in (_ISO_DATE_RE, _MONTH_NAME_FIRST_RE, _DAY_FIRST_MONTH_RE, _SLASH_NUMERIC_RE):
        explicit_year_spans.extend((m.start(), m.end()) for m in pattern.finditer(cleaned))
    yearless = _find_yearless_date_matches(cleaned, explicit_year_spans, ref_today)
    if not yearless:
        return val
    # Deduplicate overlapping yearless matches and insert inferred years right-to-left.
    yearless.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    deduped: list[tuple[int, int, date]] = []
    last_end = -1
    for start, end, d in yearless:
        if start >= last_end:
            deduped.append((start, end, d))
            last_end = end
    updated = cleaned
    for _, end, d in reversed(deduped):
        updated = f"{updated[:end]}, {d.year}{updated[end:]}"
    return updated


def _extract_witness_value(clause: str, *, allow_evidence_have: bool) -> str | None:
    for pattern in (_WITNESS_CUE_RE, _WITNESS_IN_FRONT_RE, _WITNESS_SUBJECT_RE):
        m = pattern.search(clause)
        if m:
            if _EVIDENCE_NOUN_RE.search(clause):
                return clause.strip().rstrip(".")
            val = m.group(1).strip().rstrip(",;")
            if val.endswith(".") and not re.search(r"\b(?:Jr|Sr)\.$", val, re.IGNORECASE):
                val = val.rstrip(".")
            return val
    if _NO_WITNESS_RE.search(clause):
        return clause.strip().rstrip(".")
    if allow_evidence_have and _EVIDENCE_HAVE_RE.search(clause):
        return clause.strip()
    return None


def _extract_remedy_value(clause: str, *, allow_general: bool, allow_step_only: bool = False) -> str | None:
    m = _REMEDY_EXPLICIT_RE.search(clause)
    if m:
        return (m.group(1) or m.group(2) or m.group(3) or m.group(0)).strip()
    is_mgmt_refusal = bool(
        _MGMT_GENERAL_ACTION_RE.search(clause)
        or _MGMT_EXPLICIT_RESPONSE_RE.search(clause)
        or re.search(r"\b(?:refused|denied|rejected|declined)\s+to\b", clause, re.IGNORECASE)
    )
    if allow_general and not is_mgmt_refusal and _REMEDY_GENERAL_RE.search(clause):
        return clause.strip()
    if allow_step_only and _REMEDY_STEP_ONLY_RE.search(clause):
        return clause.strip()
    return None


def _extract_article_mentions(clause: str) -> list[str]:
    matches = list(_ARTICLE_MENTION_RE.finditer(clause))
    boundary_re = re.compile(r"(?:[;,]+|\b(?:but|however)\b)", re.IGNORECASE)
    boundary_with_and_re = re.compile(r"(?:[;,]+|\b(?:but|however|and)\b)", re.IGNORECASE)
    mentions: list[str] = []
    for idx, m in enumerate(matches):
        prev_end = matches[idx - 1].end() if idx > 0 else 0
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(clause)
        before = clause[max(prev_end, m.start() - 25) : m.start()]
        b_re_before = boundary_with_and_re if idx > 0 else boundary_re
        for bmatch in b_re_before.finditer(before):
            before = before[bmatch.end() :]
        after = clause[m.end() : min(next_start, m.end() + 60)]
        b_re_after = boundary_with_and_re if idx + 1 < len(matches) else boundary_re
        bmatch = b_re_after.search(after)
        if bmatch:
            after = after[: bmatch.start()]
        if _ARTICLE_NEGATION_RE.search(before + " " + after):
            continue
        mentions.append(m.group(0).strip())
    return mentions


def _strip_meta_complaint(clause: str) -> tuple[str, bool]:
    if not _META_COMPLAINT_RE.search(clause):
        return clause, False
    stripped = _META_COMPLAINT_RE.sub(" ", clause)
    stripped = re.sub(r"^[\s,.;:!?-]+|[\s,.;:!?-]+$", "", stripped)
    return " ".join(stripped.split()), True


def _strip_mgmt_status(clause: str) -> str:
    stripped = _MGMT_STATUS_RE.sub(" ", clause)
    stripped = re.sub(r"\b(?:i|we|yet|still|and|but)\b", " ", stripped, flags=re.IGNORECASE)
    return re.sub(r"[\s.,:;!?-]+", "", stripped)


def _record_extracted(bucket: dict[str, list[str]], step_id: str, value: str) -> None:
    val = value.strip()
    if not val:
        return
    items = bucket.setdefault(step_id, [])
    if not any(val.lower() == existing.lower() for existing in items):
        items.append(val)


def _strip_date_connectors(clause: str, date_spans: list[str]) -> str:
    """Remove extracted date spans and trivial connectors to test if anything else remains."""
    remainder = clause
    for span in date_spans:
        remainder = remainder.replace(span, " ")
    remainder = re.sub(
        r"\b(?:on|at|around|date|incident|occurred|happened|was|is|the)\b",
        " ",
        remainder,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[\s.,:;!?-]+", "", remainder)


def _extract_facts_from_message(
    msg: str,
    current_step_id: str,
    *,
    today: date | None = None,
) -> _MessageExtraction:
    """Parse a message into per-step extracted facts and clauses for the active step."""
    clauses = _split_message_clauses(msg)
    bucket: dict[str, list[str]] = {}
    current_clauses: list[str] = []
    had_meta_complaint = False
    had_out_of_turn = False

    for clause in clauses:
        labeled_step: str | None = None
        labeled_value = clause
        for step_id, pattern in _EXPLICIT_LABEL_PATTERNS:
            m = pattern.match(clause)
            if m:
                labeled_step = step_id
                labeled_value = m.group(1).strip()
                break

        scan_text, stripped_meta = _strip_meta_complaint(labeled_value if labeled_step is not None else clause)
        if stripped_meta:
            had_meta_complaint = True
        if not scan_text:
            continue

        if labeled_step is not None:
            if labeled_step == "articles" and labeled_step != current_step_id:
                if scan_text.lower() in (ARTICLE_UNCERTAIN_INPUTS - ARTICLE_REJECT_COMMANDS):
                    had_out_of_turn = True
                    continue
            if labeled_step == "incident_date" and labeled_step != current_step_id:
                if parse_incident_date(scan_text, today=today) is None:
                    had_out_of_turn = True
                    continue
            if labeled_step == current_step_id:
                current_clauses.append(scan_text)
                if labeled_step != "issue_summary":
                    continue
            else:
                _record_extracted(
                    bucket,
                    labeled_step,
                    _persist_inferred_year(scan_text, today=today) if labeled_step == "incident_date" else scan_text,
                )
                if labeled_step != "issue_summary":
                    continue

        date_spans = _extract_date_spans(scan_text, today=today)
        article_matches = _extract_article_mentions(scan_text)
        mgmt_status_match = _MGMT_STATUS_RE.search(scan_text)
        mgmt_status_matched = bool(mgmt_status_match)
        mgmt_matched = bool(
            mgmt_status_matched
            or _MGMT_EXPLICIT_RESPONSE_RE.search(scan_text)
            or (current_step_id != "issue_summary" and _MGMT_GENERAL_ACTION_RE.search(scan_text))
        )
        witness_val = _extract_witness_value(
            scan_text,
            allow_evidence_have=(current_step_id != "issue_summary"),
        )
        remedy_val = _extract_remedy_value(
            scan_text,
            allow_general=(current_step_id != "issue_summary"),
            allow_step_only=(current_step_id == "remedy"),
        )

        other_hits = 0
        if date_spans and current_step_id != "incident_date":
            routed_dates = ", ".join(_persist_inferred_year(s, today=today) for s in date_spans)
            _record_extracted(bucket, "incident_date", routed_dates)
            other_hits += 1
        if article_matches and current_step_id != "articles":
            _record_extracted(bucket, "articles", "; ".join(article_matches))
            other_hits += 1
        if mgmt_matched and current_step_id != "management_response" and (
            current_step_id != "issue_summary" or mgmt_status_matched or bool(_MGMT_PURE_CLAUSE_RE.search(scan_text))
        ):
            mgmt_text = (
                mgmt_status_match.group(0).strip()
                if current_step_id == "issue_summary" and mgmt_status_match and _strip_mgmt_status(scan_text)
                else scan_text
            )
            _record_extracted(bucket, "management_response", mgmt_text)
            other_hits += 1
        if witness_val and current_step_id != "witnesses_evidence":
            _record_extracted(bucket, "witnesses_evidence", witness_val)
            other_hits += 1
        if remedy_val and current_step_id != "remedy" and (
            current_step_id != "issue_summary" or bool(_REMEDY_PURE_START_RE.search(scan_text))
        ):
            _record_extracted(bucket, "remedy", remedy_val)
            other_hits += 1

        if labeled_step == "issue_summary":
            continue

        pure_date = bool(date_spans) and not _strip_date_connectors(scan_text, date_spans)
        pure_article = bool(article_matches) and len(" ".join(article_matches)) >= len(scan_text.strip(". ")) - 2
        pure_mgmt = (mgmt_status_matched and not _strip_mgmt_status(scan_text)) or (
            mgmt_matched and bool(_MGMT_PURE_CLAUSE_RE.search(scan_text))
        )
        pure_witness = bool(witness_val) and scan_text.lower().startswith(("witness", "no witness", "no evidence"))
        pure_remedy = bool(remedy_val) and bool(_REMEDY_PURE_START_RE.search(scan_text))

        if current_step_id == "issue_summary":
            if not (pure_date or pure_article or pure_mgmt or pure_witness or pure_remedy):
                current_clauses.append(scan_text)
        elif current_step_id == "incident_date":
            if date_spans:
                current_clauses.append(_persist_inferred_year(scan_text, today=today))
            elif not (pure_article or pure_mgmt or pure_witness or pure_remedy or mgmt_matched or witness_val or remedy_val or article_matches):
                current_clauses.append(scan_text)
        elif current_step_id == "articles":
            if article_matches:
                current_clauses.append("; ".join(article_matches) if other_hits else scan_text)
            elif not (pure_date or pure_mgmt or pure_witness or pure_remedy):
                current_clauses.append(scan_text)
        elif current_step_id == "management_response":
            if mgmt_matched:
                current_clauses.append(scan_text)
            elif not (pure_date or pure_article or pure_witness or pure_remedy):
                current_clauses.append(scan_text)
        elif current_step_id == "witnesses_evidence":
            if witness_val:
                current_clauses.append(scan_text)
            elif not (pure_date or pure_article or pure_mgmt or pure_remedy):
                current_clauses.append(scan_text)
        elif current_step_id == "remedy":
            if remedy_val:
                current_clauses.append(remedy_val if other_hits else scan_text)
            elif not (pure_date or pure_article or pure_mgmt or pure_witness):
                current_clauses.append(scan_text)

    merged_facts: dict[str, str] = {}
    for step_id, items in bucket.items():
        if step_id == "incident_date" and len(items) > 1:
            combined_dates = "; ".join(items)
            if parse_incident_date(combined_dates, today=today) is None:
                had_out_of_turn = True
                continue
            merged_facts[step_id] = combined_dates
            continue
        sep = "; " if step_id in {"articles", "witnesses_evidence"} else ". "
        merged_facts[step_id] = sep.join(items)
    return _MessageExtraction(
        facts=merged_facts,
        current_clauses=current_clauses,
        had_meta_complaint=had_meta_complaint,
        had_out_of_turn=had_out_of_turn,
    )


def _split_fact_entries(value: str) -> list[str]:
    return [tok.strip() for tok in re.split(r"[;]+", value) if tok.strip()]


def _merge_routed_facts(
    facts: dict[str, str],
    extracted: dict[str, str],
    *,
    current_step_id: str,
) -> list[tuple[str, str]]:
    """Merge extracted cross-step facts into facts dict without overwriting filled steps."""
    newly_captured: list[tuple[str, str]] = []
    for step_id, val in extracted.items():
        if step_id == current_step_id:
            continue
        existing = (facts.get(step_id) or "").strip()
        if not existing or existing.lower() in EMPTY_FACT_VALUES:
            facts[step_id] = val
            newly_captured.append((step_id, val))
        elif step_id in {"witnesses_evidence", "articles"}:
            existing_norm = {entry.lower() for entry in _split_fact_entries(existing)}
            new_entries = [entry for entry in _split_fact_entries(val) if entry.lower() not in existing_norm]
            if new_entries:
                added = "; ".join(new_entries)
                facts[step_id] = f"{existing}; {added}"
                newly_captured.append((step_id, added))
    return newly_captured


def _format_captured_summary(newly_captured: list[tuple[str, str]], *, today: date | None = None) -> str:
    if not newly_captured:
        return ""
    lines = ["✓ Captured from your message:"]
    incident_val = ""
    for step_id, val in newly_captured:
        lines.append(f"- **{STEP_TITLE_BY_ID[step_id]}:** {val}")
        if step_id == "incident_date":
            incident_val = val
    block = "\n".join(lines)
    if incident_val:
        block += "\n\n" + build_deadline_help(incident_val, today=today)
    return block


def _get_return_stack(state: dict[str, Any]) -> list[int | str]:
    raw = state.get("return_stack")
    if isinstance(raw, list):
        return [
            entry
            for entry in raw
            if entry == "review" or (isinstance(entry, int) and 0 <= entry < len(WIZARD_STEPS))
        ]
    stack: list[int | str] = []
    if state.get("return_to_review"):
        stack.append("review")
    ret_step = state.get("return_step")
    if isinstance(ret_step, int) and 0 <= ret_step < len(WIZARD_STEPS):
        stack.append(ret_step)
    return stack


def _sync_return_state(state: dict[str, Any], stack: list[int | str]) -> None:
    state["return_stack"] = list(stack)
    top = stack[-1] if stack else None
    state["return_to_review"] = top == "review"
    state["return_step"] = top if isinstance(top, int) else None


def _advance_after_step(
    state: dict[str, Any],
    facts: dict[str, str],
    current_step: int,
    *,
    prefix: str = "",
    newly_captured_ids: frozenset[str] = frozenset(),
    today: date | None = None,
) -> tuple[dict[str, Any], WizardTurnResult]:
    """Move state forward after completing or keeping a step."""
    stack = _get_return_stack(state)

    state["facts"] = facts
    state["pending_article_suggestions"] = []

    if stack:
        dest = stack.pop()
        if dest == "review":
            if has_required_facts(facts):
                _sync_return_state(state, stack)
                state["reviewing"] = True
                state["step"] = len(WIZARD_STEPS)
                msg = f"{prefix}\n\n" if prefix else ""
                return state, WizardTurnResult(
                    handled=True,
                    assistant_message=msg + _review_prompt(facts, today=today),
                )
            _sync_return_state(state, [])
            missing_idx = _first_missing_required_step(facts)
            state["step"] = missing_idx
            state["reviewing"] = False
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    "Required facts are missing for a draft. "
                    + _step_prompt(missing_idx, facts)
                ),
            )
        if isinstance(dest, int) and 0 <= dest < len(WIZARD_STEPS):
            _sync_return_state(state, stack)
            state["step"] = dest
            state["reviewing"] = False
            msg = f"{prefix}\n\n" if prefix else ""
            return state, WizardTurnResult(
                handled=True,
                assistant_message=msg
                + _step_prompt(
                    dest,
                    facts,
                    return_to_review=bool(state.get("return_to_review")),
                    return_step=state.get("return_step"),
                ),
            )

    _sync_return_state(state, [])
    next_step = current_step + 1
    while next_step < len(WIZARD_STEPS) and (facts.get(WIZARD_STEPS[next_step]["id"]) or "").strip():
        next_step += 1

    skipped_prior = [
        WIZARD_STEPS[i]["title"]
        for i in range(current_step + 1, min(next_step, len(WIZARD_STEPS)))
        if WIZARD_STEPS[i]["id"] not in newly_captured_ids
    ]
    if skipped_prior:
        note = (
            "✓ Using already-captured "
            + ", ".join(f"**{t}**" for t in skipped_prior)
            + " (type **back** or **edit 1–6** to change)."
        )
        prefix = f"{prefix}\n\n{note}" if prefix else note

    state["step"] = next_step

    if next_step >= len(WIZARD_STEPS):
        if not has_required_facts(facts):
            missing_idx = _first_missing_required_step(facts)
            state["step"] = missing_idx
            state["reviewing"] = False
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    "Required facts are missing for a draft. "
                    + _step_prompt(missing_idx, facts)
                ),
            )
        state["reviewing"] = True
        msg = f"{prefix}\n\n" if prefix else ""
        return state, WizardTurnResult(
            handled=True,
            assistant_message=msg + _review_prompt(facts, today=today),
        )

    state["reviewing"] = False
    msg = f"{prefix}\n\n" if prefix else ""
    return state, WizardTurnResult(
        handled=True,
        assistant_message=msg + _step_prompt(next_step, facts),
    )


def _handle_review_message(
    msg: str,
    lower: str,
    state: dict[str, Any],
    facts: dict[str, str],
    *,
    today: date | None = None,
) -> tuple[dict[str, Any], WizardTurnResult]:
    if lower in CONFIRM_REVIEW_COMMANDS:
        if not has_required_facts(facts):
            missing_idx = _first_missing_required_step(facts)
            state["reviewing"] = False
            _sync_return_state(state, [])
            state["step"] = missing_idx
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    "Required facts are missing before generating a draft. "
                    + _step_prompt(missing_idx, facts)
                ),
            )
        state["active"] = False
        state["reviewing"] = False
        _sync_return_state(state, [])
        state["pending_article_suggestions"] = []
        state["step"] = len(WIZARD_STEPS)
        state["facts"] = facts
        return state, WizardTurnResult(
            handled=True,
            generate_draft=True,
            draft_query=build_draft_query(facts),
            assistant_message=(
                "✓ Intake confirmed. Generating **partial forms and fact sheet** "
                "(draft for human steward review—not ready to file)…"
            ),
        )

    if lower in BACK_COMMANDS:
        target = len(WIZARD_STEPS) - 1
        state["reviewing"] = False
        _sync_return_state(state, [])
        state["step"] = target
        return state, WizardTurnResult(handled=True, assistant_message=_step_prompt(target, facts))

    is_edit, edit_idx = _parse_edit_target(msg, allow_bare_number=True)
    if is_edit:
        if edit_idx is None:
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    f"Step not recognized. Choose a step from **1 to {len(WIZARD_STEPS)}** "
                    "(e.g., `edit 2` or `edit articles`), or type **confirm** to generate the draft."
                ),
            )
        state["reviewing"] = False
        _sync_return_state(state, ["review"])
        state["pending_article_suggestions"] = []
        state["step"] = edit_idx
        return state, WizardTurnResult(
            handled=True,
            assistant_message=_step_prompt(edit_idx, facts, return_to_review=True),
        )

    if is_builder_kickoff(msg):
        return state, WizardTurnResult(handled=True, assistant_message=_review_prompt(facts, today=today))

    return state, WizardTurnResult(
        handled=True,
        assistant_message=(
            "Please type **confirm** to generate the draft, **edit 1–6** (e.g., `edit 2`) to change a step, "
            "**back** to return to Step 6, **restart**, or **exit wizard**."
        ),
    )


def _handle_pending_article_suggestions(
    msg: str,
    lower: str,
    state: dict[str, Any],
    facts: dict[str, str],
    suggestions: list[str],
    *,
    today: date | None = None,
) -> tuple[dict[str, Any], WizardTurnResult]:
    if lower in ARTICLE_ACCEPT_ALL_COMMANDS:
        facts["articles"] = "; ".join(suggestions)
        return _advance_after_step(
            state,
            facts,
            2,
            prefix=f"✓ Added suggested articles: **{facts['articles']}**",
            today=today,
        )

    if lower in ARTICLE_REJECT_COMMANDS:
        facts["articles"] = "skip"
        return _advance_after_step(
            state,
            facts,
            2,
            prefix="✓ Rejected article suggestions; leaving **Contract articles** skipped.",
            today=today,
        )

    is_numeric, picked = _parse_article_selection(msg, suggestions)
    if is_numeric:
        if picked is None:
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    f"Selection out of range. Enter number(s) from **1 to {len(suggestions)}** "
                    "(e.g., `1` or `1, 2`), **confirm** for all, your own article(s) (e.g., `Article 10`), or **reject**."
                ),
            )
        facts["articles"] = "; ".join(picked)
        return _advance_after_step(
            state,
            facts,
            2,
            prefix=f"✓ Added selected article(s): **{facts['articles']}**",
            today=today,
        )

    if not msg:
        return state, WizardTurnResult(
            handled=True,
            assistant_message="Reply with **confirm**, numbers (e.g. **1, 2**), your own article(s), or **reject**.",
        )

    extraction = _extract_facts_from_message(msg, "articles", today=today)
    newly_captured = _merge_routed_facts(facts, extraction.facts, current_step_id="articles")
    if not extraction.current_clauses and (newly_captured or extraction.facts or extraction.had_meta_complaint or extraction.had_out_of_turn):
        state["facts"] = facts
        parts = []
        if newly_captured:
            parts.append(_format_captured_summary(newly_captured, today=today))
        elif extraction.facts:
            parts.append("Those details are already captured.")
        elif extraction.had_meta_complaint:
            parts.append("I didn't save that as an answer.")
        parts.append(
            "**Contract articles** still needs a choice: reply with **confirm**, numbers (e.g. **1, 2**), "
            "your own article(s), or **reject**."
        )
        return state, WizardTurnResult(handled=True, assistant_message="\n\n".join(parts))

    if extraction.current_clauses and (extraction.facts or extraction.had_meta_complaint or extraction.had_out_of_turn):
        extracted_article = " ".join(extraction.current_clauses).strip()
        art_lower = extracted_article.lower()
        prefix_extra = _format_captured_summary(newly_captured, today=today)
        if art_lower in ARTICLE_ACCEPT_ALL_COMMANDS:
            facts["articles"] = "; ".join(suggestions)
            return _advance_after_step(
                state,
                facts,
                2,
                prefix="\n\n".join(p for p in (f"✓ Added suggested articles: **{facts['articles']}**", prefix_extra) if p),
                newly_captured_ids=frozenset(sid for sid, _ in newly_captured),
                today=today,
            )
        if art_lower in ARTICLE_REJECT_COMMANDS:
            facts["articles"] = "skip"
            return _advance_after_step(
                state,
                facts,
                2,
                prefix="\n\n".join(p for p in ("✓ Rejected article suggestions; leaving **Contract articles** skipped.", prefix_extra) if p),
                newly_captured_ids=frozenset(sid for sid, _ in newly_captured),
                today=today,
            )
        is_numeric, picked = _parse_article_selection(extracted_article, suggestions)
        if is_numeric:
            if picked is None:
                state["facts"] = facts
                return state, WizardTurnResult(
                    handled=True,
                    assistant_message=(
                        f"Selection out of range. Enter number(s) from **1 to {len(suggestions)}** "
                        "(e.g., `1` or `1, 2`), **confirm** for all, your own article(s) (e.g., `Article 10`), or **reject**."
                    ),
                )
            facts["articles"] = "; ".join(picked)
            return _advance_after_step(
                state,
                facts,
                2,
                prefix="\n\n".join(p for p in (f"✓ Added selected article(s): **{facts['articles']}**", prefix_extra) if p),
                newly_captured_ids=frozenset(sid for sid, _ in newly_captured),
                today=today,
            )
        facts["articles"] = extracted_article
    else:
        facts["articles"] = msg
    prefix_parts = [f"✓ Saved **Contract articles:** {facts['articles']}"]
    if newly_captured:
        prefix_parts.append(_format_captured_summary(newly_captured, today=today))
    return _advance_after_step(
        state,
        facts,
        2,
        prefix="\n\n".join(prefix_parts),
        newly_captured_ids=frozenset(sid for sid, _ in newly_captured),
        today=today,
    )


def process_wizard_message(
    message: str,
    wizard: dict[str, Any] | None,
    *,
    today: date | None = None,
) -> tuple[dict[str, Any], WizardTurnResult]:
    """Advance wizard state from a user message. Pure function (no Chainlit)."""
    today = today or date.today()
    state = dict(wizard) if wizard else default_wizard_state()
    facts: dict[str, str] = dict(state.get("facts") or {})
    step = int(state.get("step", 0))
    msg = (message or "").strip()
    lower = msg.lower()

    if lower in {"exit wizard", "freeform", "exit"}:
        if state.get("active") or state.get("pending_draft"):
            state["active"] = False
            state["pending_draft"] = False
            state["reviewing"] = False
            _sync_return_state(state, [])
            state["pending_article_suggestions"] = []
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    "Exited Grievance Builder wizard. You can continue in **Lookup** mode "
                    "for forensic analysis and contract research."
                ),
            )
        return state, WizardTurnResult(handled=False)

    if lower == "restart":
        if state.get("active") or state.get("pending_draft"):
            fresh = default_wizard_state()
            return fresh, WizardTurnResult(handled=True, assistant_message=WIZARD_INTRO + _step_prompt(0))
        return state, WizardTurnResult(handled=False)

    if not state.get("active", True):
        return state, WizardTurnResult(handled=False)

    if state.get("reviewing"):
        return _handle_review_message(msg, lower, state, facts, today=today)

    if step >= len(WIZARD_STEPS):
        return state, WizardTurnResult(handled=False)

    stack = _get_return_stack(state)
    _sync_return_state(state, stack)

    if is_builder_kickoff(msg):
        return state, WizardTurnResult(
            handled=True,
            assistant_message=_step_prompt(
                step,
                facts,
                return_to_review=bool(state.get("return_to_review")),
                return_step=state.get("return_step"),
            ),
        )

    if lower in BACK_COMMANDS:
        state["pending_article_suggestions"] = []
        if stack:
            dest = stack.pop()
            _sync_return_state(state, stack)
            if dest == "review":
                state["reviewing"] = True
                state["step"] = len(WIZARD_STEPS)
                return state, WizardTurnResult(handled=True, assistant_message=_review_prompt(facts, today=today))
            if isinstance(dest, int):
                state["step"] = dest
                return state, WizardTurnResult(
                    handled=True,
                    assistant_message=_step_prompt(
                        dest,
                        facts,
                        return_to_review=bool(state.get("return_to_review")),
                        return_step=state.get("return_step"),
                    ),
                )
        if step > 0:
            state["step"] = step - 1
            return state, WizardTurnResult(handled=True, assistant_message=_step_prompt(step - 1, facts))
        return state, WizardTurnResult(
            handled=True,
            assistant_message="You are already on **Step 1 of 6**.\n\n" + _step_prompt(0, facts),
        )

    is_edit, edit_idx = _parse_edit_target(msg, allow_bare_number=False)
    if is_edit:
        if edit_idx is None:
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    f"Step not recognized. Choose a step from **1 to {len(WIZARD_STEPS)}** "
                    "(e.g., `edit 1` or `edit dates`)."
                ),
            )
        state["pending_article_suggestions"] = []
        if edit_idx != step and (not stack or stack[-1] != step):
            stack.append(step)
        _sync_return_state(state, stack)
        state["step"] = edit_idx
        return state, WizardTurnResult(
            handled=True,
            assistant_message=_step_prompt(
                edit_idx,
                facts,
                return_to_review=bool(state.get("return_to_review")),
                return_step=state.get("return_step"),
            ),
        )

    step_def = WIZARD_STEPS[step]
    pending_suggestions = list(state.get("pending_article_suggestions") or [])

    if lower in KEEP_COMMANDS:
        existing_val = (facts.get(step_def["id"]) or "").strip()
        if existing_val:
            return _advance_after_step(
                state,
                facts,
                step,
                prefix=f"✓ Kept **{step_def['title']}**.",
                today=today,
            )
        if step_def["id"] == "articles" and pending_suggestions:
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    "No saved answer to keep for **Contract articles** yet.\n\n"
                    + _article_suggestions_prompt(
                        [(label, reason) for label, reason in suggest_candidate_articles(facts) if label in pending_suggestions]
                        or suggest_candidate_articles(facts)
                    )
                ),
            )
        return state, WizardTurnResult(
            handled=True,
            assistant_message=(
                f"No saved answer to keep for **{step_def['title']}** yet.\n\n"
                + _step_prompt(
                    step,
                    facts,
                    return_to_review=bool(state.get("return_to_review")),
                    return_step=state.get("return_step"),
                )
            ),
        )

    if step_def["id"] == "articles" and pending_suggestions:
        return _handle_pending_article_suggestions(
            msg,
            lower,
            state,
            facts,
            pending_suggestions,
            today=today,
        )

    if step_def["id"] == "articles" and lower in ARTICLE_UNCERTAIN_INPUTS:
        suggestions = suggest_candidate_articles(facts)
        state["facts"] = facts
        state["pending_article_suggestions"] = [label for label, _ in suggestions]
        return state, WizardTurnResult(
            handled=True,
            assistant_message=_article_suggestions_prompt(suggestions),
        )

    if lower in EMPTY_FACT_VALUES:
        if step_def["id"] not in OPTIONAL_WIZARD_STEP_IDS:
            return state, WizardTurnResult(
                handled=True,
                assistant_message=(
                    f"**{step_def['title']}** is required for a useful draft. "
                    "Please provide an answer, or type **exit wizard** for freeform chat."
                ),
            )
        facts[step_def["id"]] = "skip"
        return _advance_after_step(state, facts, step, today=today)

    if not msg:
        return state, WizardTurnResult(
            handled=True,
            assistant_message="Please enter a response, **back**, **edit 1–6**, **skip** (where allowed), **restart**, or **exit wizard**.",
        )

    extraction = _extract_facts_from_message(msg, step_def["id"], today=today)
    newly_captured = _merge_routed_facts(facts, extraction.facts, current_step_id=step_def["id"])

    if not extraction.current_clauses and (newly_captured or extraction.facts or extraction.had_meta_complaint or extraction.had_out_of_turn):
        state["facts"] = facts
        parts: list[str] = []
        if newly_captured:
            parts.append(_format_captured_summary(newly_captured, today=today))
        elif extraction.facts:
            parts.append("Those details are already captured.")
        elif extraction.had_meta_complaint:
            parts.append("I didn't save that as an answer.")
        parts.append(f"**{step_def['title']}** still needs an answer.")
        parts.append(
            _step_prompt(
                step,
                facts,
                return_to_review=bool(state.get("return_to_review")),
                return_step=state.get("return_step"),
            )
        )
        return state, WizardTurnResult(handled=True, assistant_message="\n\n".join(parts))

    if extraction.current_clauses and (extraction.facts or extraction.had_meta_complaint or extraction.had_out_of_turn):
        joiner = "; " if step_def["id"] == "incident_date" else " "
        val = joiner.join(extraction.current_clauses)
    else:
        val = msg
    if step_def["id"] == "articles" and val.strip().lower() in ARTICLE_UNCERTAIN_INPUTS:
        suggestions = suggest_candidate_articles(facts)
        state["facts"] = facts
        state["pending_article_suggestions"] = [label for label, _ in suggestions]
        captured_summary = _format_captured_summary(newly_captured, today=today)
        prompt_msg = _article_suggestions_prompt(suggestions)
        return state, WizardTurnResult(
            handled=True,
            assistant_message=f"{captured_summary}\n\n{prompt_msg}" if captured_summary else prompt_msg,
        )
    if val.strip().lower() in EMPTY_FACT_VALUES:
        state["facts"] = facts
        if step_def["id"] not in OPTIONAL_WIZARD_STEP_IDS:
            parts = []
            if newly_captured:
                parts.append(_format_captured_summary(newly_captured, today=today))
            parts.append(
                f"**{step_def['title']}** is required for a useful draft. "
                "Please provide an answer, or type **exit wizard** for freeform chat."
            )
            return state, WizardTurnResult(handled=True, assistant_message="\n\n".join(parts))
        facts[step_def["id"]] = "skip"
        return _advance_after_step(
            state,
            facts,
            step,
            prefix=_format_captured_summary(newly_captured, today=today),
            newly_captured_ids=frozenset(sid for sid, _ in newly_captured),
            today=today,
        )
    if step_def["id"] == "incident_date":
        val = _persist_inferred_year(val, today=today)
    facts[step_def["id"]] = val

    prefix_parts: list[str] = []
    if step_def["id"] == "incident_date" and not state.get("return_to_review"):
        prefix_parts.append(build_deadline_help(facts[step_def["id"]], today=today))
    elif state.get("return_to_review") or state.get("return_step") is not None:
        prefix_parts.append(f"✓ Updated **{step_def['title']}**.")

    captured_summary = _format_captured_summary(newly_captured, today=today)
    if captured_summary:
        prefix_parts.append(captured_summary)

    return _advance_after_step(
        state,
        facts,
        step,
        prefix="\n\n".join(prefix_parts),
        newly_captured_ids=frozenset(sid for sid, _ in newly_captured),
        today=today,
    )
