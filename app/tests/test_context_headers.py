"""Excerpt headers sent to the answer model must name every clause the excerpt holds (#1034)."""

from services.llm import _parse_context_excerpts
from services.prompts import format_rag_context

MAIN_8_4 = {
    "source": "BCGEU 20th Main Agreement",
    "header": "ARTICLE 8 - GRIEVANCES > 8.4 STEP 2",
    "page": 28,
    "text": (
        "[DRAFT consolidation — E&OE] [BCGEU 20th Main Agreement - ARTICLE 8 - GRIEVANCES > 8.4 STEP 2] "
        "## 8.4 Step 2\n\n(a) Subject to the time limits in Clause 8.3, the employee may present a grievance.\n\n"
        "## 8.5 Time Limit to Reply at Step 2\n\n(a) Within 21 days of receiving the grievance at Step 2.\n\n"
        "## 8.6 Failure to Act\n\nThe grievance will be deemed to have been abandoned."
    ),
}


def _header(chunk: dict) -> str:
    return format_rag_context([chunk]).split("\n", 1)[0]


def test_header_lists_clauses_the_label_leaves_out():
    assert _header(MAIN_8_4) == (
        "<<< SOURCE: BCGEU 20th Main Agreement | Page: 28 | Headings in this excerpt: "
        "8.4 Step 2; 8.5 Time Limit to Reply at Step 2; 8.6 Failure to Act >>>"
    )


def test_a_clause_the_excerpt_opens_partway_through_is_listed_first():
    chunk = {
        "source": "Doc",
        "header": "ARTICLE 29 > 29.4 COSTS",
        "text": "[Doc - ARTICLE 29 > 29.4 COSTS] the last paragraph of 29.4.\n\n## 29.5 Meetings ##\n\nMonthly.",
    }
    assert _header(chunk) == "<<< SOURCE: Doc | Headings in this excerpt: 29.4 COSTS (continued); 29.5 Meetings >>>"


def test_header_is_unchanged_when_the_label_names_every_heading():
    chunk = {
        "source": "Doc",
        "header": "ARTICLE 9 > 9.1 NOTIFICATION",
        "text": "[Doc - ARTICLE 9 > 9.1 NOTIFICATION] # ARTICLE 9\n\n## 9.1 Notification\n\nText with #1 in it.",
    }
    assert _header(chunk) == "<<< SOURCE: Doc >>>"
    assert _header({"text": "No headings.", "page": 5}) == "<<< SOURCE: Unknown | Page: 5 >>>"


def test_a_heading_with_an_angle_bracket_keeps_excerpts_separable():
    """The verifier's reader splits excerpts on headers and ends a header at the first '>'."""
    chunk = {"source": "Doc", "header": "A", "text": "[Doc - A] intro\n\n## 1.2 Loads > 10 kg\n\nLift with care."}
    context = format_rag_context([chunk, MAIN_8_4])
    assert _header(chunk) == "<<< SOURCE: Doc | Headings in this excerpt: A (continued); 1.2 Loads - 10 kg >>>"
    excerpts = _parse_context_excerpts(context)
    assert len(excerpts) == 2
    assert not any("headings in this excerpt" in text for text, _ in excerpts)


def test_a_linked_heading_is_listed_without_its_url():
    chunk = {"source": "Doc", "header": "A", "text": "[Doc - A] intro\n\n### [Managers' resources](/gov/content/x)\n\nText."}
    assert _header(chunk) == "<<< SOURCE: Doc | Headings in this excerpt: A (continued); Managers' resources >>>"
