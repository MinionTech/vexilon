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
_MONTH_NAME_FIRST_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.IGNORECASE,
)
_DAY_FIRST_MONTH_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r",?\s+(\d{4})\b",
    re.IGNORECASE,
)
_SLASH_NUMERIC_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b")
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


def _extract_dated_matches(raw: str) -> list[tuple[int, int, date]]:
    """Find all valid, non-overlapping calendar dates in text order."""
    candidates: list[tuple[int, int, date]] = []

    for m in _ISO_DATE_RE.finditer(raw):
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d is not None:
            candidates.append((m.start(), m.end(), d))

    for m in _MONTH_NAME_FIRST_RE.finditer(raw):
        month = _MONTH_MAP[m.group(1).lower()]
        d = _safe_date(int(m.group(3)), month, int(m.group(2)))
        if d is not None:
            candidates.append((m.start(), m.end(), d))

    for m in _DAY_FIRST_MONTH_RE.finditer(raw):
        month = _MONTH_MAP[m.group(2).lower()]
        d = _safe_date(int(m.group(3)), month, int(m.group(1)))
        if d is not None:
            candidates.append((m.start(), m.end(), d))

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
    for sep in (";", "\n", "."):
        idx = prefix.rfind(sep)
        if idx != -1:
            prefix = prefix[idx + 1 :]
    return prefix


def parse_incident_date(text: str) -> date | None:
    """Extract an unambiguous incident/awareness date from free-form date text."""
    raw = (text or "").strip()
    if not raw:
        return None

    matches = _extract_dated_matches(raw)
    if not matches:
        return None

    triggered: list[date] = []
    non_excluded: list[date] = []
    for start, _, d in matches:
        clause = _clause_before_match(raw, start)
        has_non_incident = bool(_NON_INCIDENT_DATE_RE.search(clause))
        has_trigger = bool(_INCIDENT_TRIGGER_RE.search(clause))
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
    parsed = parse_incident_date(incident_text)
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
        remaining = [WIZARD_STEPS[i]["title"] for i in range(step_index + 1, total)]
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
        if not val or val == "skip":
            return False
    return True


def _first_missing_required_step(facts: dict[str, str]) -> int:
    for idx, step in enumerate(WIZARD_STEPS):
        if step["id"] in OPTIONAL_WIZARD_STEP_IDS:
            continue
        val = (facts.get(step["id"]) or "").strip().lower()
        if not val or val == "skip":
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

    facts["articles"] = msg
    return _advance_after_step(
        state,
        facts,
        2,
        prefix=f"✓ Saved **Contract articles:** {msg}",
        today=today,
    )


def process_wizard_message(
    message: str,
    wizard: dict[str, Any] | None,
    *,
    today: date | None = None,
) -> tuple[dict[str, Any], WizardTurnResult]:
    """Advance wizard state from a user message. Pure function (no Chainlit)."""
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

    if lower == "skip" or (step_def["id"] in OPTIONAL_WIZARD_STEP_IDS and lower in EMPTY_FACT_VALUES):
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

    facts[step_def["id"]] = msg
    prefix = ""
    if step_def["id"] == "incident_date" and not state.get("return_to_review"):
        prefix = build_deadline_help(msg, today=today)
    elif state.get("return_to_review") or state.get("return_step") is not None:
        prefix = f"✓ Updated **{step_def['title']}**."

    return _advance_after_step(state, facts, step, prefix=prefix, today=today)
