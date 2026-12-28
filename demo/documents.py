"""Document picker registry for the stripped-down whole-document demo.

Adding a new agreement later is one Markdown file under app/data/ plus one
entry here — no chunking, embeddings, or re-indexing.
"""

from functools import lru_cache
from pathlib import Path
from typing import TypedDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "app" / "data"
GRIEVANCE_FORM_GUIDE = DATA_DIR / "forms" / "BCGEU_Grievance_Form_Guide.md"


class _RequiredDocumentEntry(TypedDict):
    description: str
    path: str


class DocumentEntry(_RequiredDocumentEntry, total=False):
    include_form_guide: bool


DOCUMENTS: dict[str, DocumentEntry] = {
    "BCGEU 20th Main Agreement": {
        "description": "Full 20th Main Agreement (~154K tokens) plus Grievance Form Guide.",
        "path": "01_primary/BCGEU_20th_Main_Agreement.md",
        "include_form_guide": True,
    },
    "Social/Health Component": {
        "description": "20th Social, Information & Health Component Agreement (~20K tokens).",
        "path": "01_primary/BCGEU_20th_Social_Information_Health_Component_Agreement.md",
        "include_form_guide": False,
    },
    "Wage Scales (20th Main)": {
        "description": "20th Main Agreement Wage Scales (~21K tokens).",
        "path": "01_primary/BCGEU_20th_Main_Agreement_Wage_Scales.md",
        "include_form_guide": False,
    },
    "Standards of Conduct": {
        "description": "BC Gov Standards of Conduct (~6K tokens).",
        "path": "01_primary/Gov_BC_Standards_of_Conduct.md",
        "include_form_guide": False,
    },
    "Social Media Guidelines": {
        "description": "BC Gov Social Media Guidelines for Personal Use (~7.5K tokens).",
        "path": "01_primary/Gov_BC_Social_Media_Guidelines_for_Personal_Use.md",
        "include_form_guide": False,
    },
}

DEFAULT_DOC = "BCGEU 20th Main Agreement"

QA_RULES = """You are AgNav, a union collective-agreement assistant for BCGEU members.
Answer using ONLY the reference document(s) provided above.

Rules:
1. Cite the exact Article, Clause, Section, or Appendix number (for example, Article 10.8, Article 12.1(e), Article 29.1) for every factual claim.
2. Quote short key phrases verbatim when precision matters.
3. If the question is off-topic (unrelated to the union, workplace, or the provided document) OR asks about a clause/benefit that does not exist in the provided document, clearly refuse/abstain and say it is not in the provided document. Never invent clauses or benefits.
4. Keep answers clear, direct, and plain-language for members."""

GRIEVANCE_RULES = """You are AgNav in Grievance Draft mode for BCGEU members.
Using ONLY the reference document(s) and Grievance Form Guide provided above:

1. If the member has not given enough facts (who, what happened, when, location/worksite, remedy sought), ask brief follow-up questions for the missing details first.
2. Once you have the facts, produce a concise copy-paste draft mapped to the fields in the BCGEU Grievance Form Guide, citing the exact Article/Clause numbers that appear to apply.
3. Remind the member to confirm the draft and filing deadline with their steward before submitting. Never invent clauses."""


@lru_cache(maxsize=None)
def _read_doc_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def build_system_prompt(doc_name: str, mode: str = "qa") -> str:
    """Build a strictly static prefix for prompt caching.

    Document text comes first and mode-specific rules come last so toggling
    between Q&A and grievance draft mode preserves the cached document prefix.
    No timestamps, request IDs, or dynamic text go in this block.
    """
    if mode not in {"qa", "grievance"}:
        raise ValueError(f"Unsupported mode: {mode!r}")
    if doc_name not in DOCUMENTS:
        raise KeyError(f"Unknown document: {doc_name!r}")

    entry = DOCUMENTS[doc_name]
    doc_text = _read_doc_text(DATA_DIR / entry["path"])

    parts = [f"=== DOCUMENT: {doc_name} ({entry['path']}) ===\n\n{doc_text}"]
    if entry.get("include_form_guide", False) or mode == "grievance":
        guide_text = _read_doc_text(GRIEVANCE_FORM_GUIDE)
        parts.append(
            "\n\n=== DOCUMENT: BCGEU Grievance Form Guide "
            f"(forms/BCGEU_Grievance_Form_Guide.md) ===\n\n{guide_text}"
        )
    rules = GRIEVANCE_RULES if mode == "grievance" else QA_RULES
    parts.append(f"\n\n=== INSTRUCTIONS ===\n\n{rules}")
    return "".join(parts)
