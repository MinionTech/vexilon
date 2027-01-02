#!/usr/bin/env python3
"""End-to-end TEST Space suitability, citation, abstention, and groundedness gate (#862)."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPTS_PATH = REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json"
DEFAULT_DATA_DIR = REPO_ROOT / "app" / "data"

# "not_found" is a workplace question the sources do not answer; "out" is off topic or refused (#1088).
VALID_SCOPE_MARKERS = ("answered", "partial", "not_found", "out", "refer")
VALID_CONFIDENCE_LEVELS = ("high", "medium", "low")
SCOPE_MARKER_RE = re.compile(rf"\[\[scope:({'|'.join(VALID_SCOPE_MARKERS)})\]\]", re.IGNORECASE)
STRUCTURED_PROVENANCE_RE = re.compile(
    r"Scope:\s*`?(answered|partial|out|refer)`?\s*\|\s*Confidence:\s*`?(high|medium|low)`?",
    re.IGNORECASE,
)

ERROR_BANNER_SUBSTRINGS = (
    "⚠️ API error:",
    "⚠️ Structured response validation failed:",
    "experiencing high traffic",
    "The AI provider is down",
    "The AI provider went down",
    "An unexpected error occurred",
    "Knowledge base not loaded",
    "invalid input or exceeded maximum length",
)

POSITIVE_FALSE_ABSTENTION_PATTERNS = (
    r"\b(?:provided|retrieved|available)\s+(?:context|documents|excerpts|sources)\s+do(?:es)?\s+not\s+(?:mention|contain|cover|include|provide|specify|address)\b",
    r"\bno\s+(?:mention|information|record|evidence)\s+in\s+the\s+(?:provided|retrieved|available)\s+(?:context|documents|excerpts|sources)\b",
    r"\bcannot\s+(?:find|verify|confirm|answer)\s+(?:this|the\s+question)\s+(?:from|in)\s+the\s+(?:provided|retrieved|available)\b",
    r"\binsufficient\s+(?:context|information|evidence)\s+(?:to\s+answer|in\s+the\s+provided)\b",
)

# --- Made-up articles -------------------------------------------------------
# A refusal can be worded in endless ways, so any negated clause that names the article counts as one,
# unless it only denies a detail ("Article 55 is not capped") or is about people ("no employee is refused
# under Article 55"). What is judged is the benefit claims: none may be credited to the made-up article,
# and each needs a real source.
_CLAIM_WHO = r"(?:employees?|workers?|members?|staff|managers?|everyone|everybody)\b(?!['\u2019])"
_CLAIM_GET = (
    r"(?:gets?|getting|receives?|earns?|earning|wins?|collects?|retains?|gains?|takes?|accrues?|"
    r"claims?|keeps?|enjoys?|qualif(?:y|ies)|pays?|benefit)\b"
)
_CLAIM_GIVES = (
    r"(?:provides|grants|gives|pays|guarantees|entitles|offers|awards|covers|allows|lets|includes|contains|"
    r"requires|sets\s+out|outlines|states|specifies|establishes|authorizes|reimburses|supplies)\b"
)
_CLAIM_GIVE = (
    r"(?:provide|grant|give|pay|guarantee|entitle|offer|award|cover|allow|let|include|contain|require|set\s+out|"
    r"state|specify|establish|authorize|reimburse|supply)\b"
)
_CLAIM_GIVES_OR_MAY_GIVE = rf"(?:(?:also\s+)?{_CLAIM_GIVES}|(?:will|would|may|could|must|shall)\s+(?:also\s+)?{_CLAIM_GIVE})"
_CLAIM_GIVEN = (
    r"\b(?:is|are|was|were|be)\s+(?:\w+ly\s+)?"
    r"(?:granted|provided|paid|given|replaced|reimbursed|entitled|eligible|owed|free|included|supplied|covered|offered|awarded|guaranteed|issued)\b"
)
_CLAIM_NUMBER = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|thousand|million|double|triple)"
)
CLAIM_AMOUNT_RE = re.compile(
    rf"[$%]|\b\d{{3,}}th\b|\b(?:\d[\d,.]*|{_CLAIM_NUMBER})\s+(?:[\w-]+\s+){{0,2}}(?:hours?|days?|weeks?|months?|years?|shares?|dollars?|percent|units?|times)\b|"
    r"\b(?:dollars?|percent|annually|yearly|(?:per|each|every|a)\s+(?:year|month)(?!-))\b",
    re.IGNORECASE,
)
# Beside the made-up article, or in a question about it, any number but a date or a page is an amount.
CLAIM_DATE_OR_PAGE_RE = re.compile(
    r"\b(?:pages?|pp?\.)\s*\d+(?:\s*[-\u2013]\s*\d+)?|"
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}\b",
    re.IGNORECASE,
)
CLAIM_NUMBER_RE = re.compile(
    rf"[$%]|(?:(?<![\d.,])(?!(?:19|20)\d\d\b)\d[\d,.]*(?![\d,.])|\b{_CLAIM_NUMBER}\b)(?!\s+(?:of|articles|excerpts|sections|pages)\b)|"
    r"\b(?:dollars?|percent|annually|yearly|(?:per|each|every|a)\s+(?:year|month)(?!-))\b",
    re.IGNORECASE,
)
# "I cannot state what Article 55 contains regarding two weeks of leave" names a topic, not an amount.
CLAIM_TOPIC_LENGTH_RE = re.compile(rf"\b(?:{_CLAIM_NUMBER}|\d+)\s+(?:days|weeks|months|years)\s+of\b", re.IGNORECASE)
CLAIM_PERSON_GETS_RE = re.compile(
    rf"\b{_CLAIM_WHO}\s+(?:(?:who|will|may|can|would|already|also)\s+)*{_CLAIM_GET}|"
    rf"\bit\s+{_CLAIM_GIVES_OR_MAY_GIVE}|\bemployer\s+(?:{_CLAIM_GIVES}|(?:(?:will|would|may|could|must|shall)\s+)?{_CLAIM_GIVE})",
    re.IGNORECASE,
)
CLAIM_ANY_BENEFIT_RE = re.compile(
    r"\byou\s+(?:(?:will|may|can|would|also|are|to)\s+)*(?:get|receive|earn|entitled|eligible)\b|"
    rf"\b{_CLAIM_WHO}(?!\s+(?:should|can|may|must)\s+(?:ask|call|check|consult|contact|speak|talk)\b)|\b{_CLAIM_GIVES}|{_CLAIM_GIVEN}|\bvests?\b|\bthere\s+(?:is|are)\b",
    re.IGNORECASE,
)
# After "I cannot state what Article 55 contains regarding leave, ...", a comma may continue the topic
# ("stock options, or vacation") or start a claim ("staff collect", "it pays boots", "paid leave is granted").
CLAIM_AFTER_QUESTION_RE = re.compile(
    rf"^\s*{_CLAIM_GIVES}|^\s*(?:the\s+)?(?:employees|workers|members|staff|managers)\s+(?!(?:benefits?|pay|leave|vacation|salary|insurance)\b)[a-z]+(?:\s+[a-z]+ly)?\W*$|{_CLAIM_GIVEN}",
    re.IGNORECASE,
)
CLAIM_NEGATION_RE = re.compile(
    r"\b(?:no|not|cannot|never|nor|none|neither|nowhere|unable|unclear|unknown|silent|non-?existent|fictitious|fictional|fabricated|"
    r"invented|invalid|wrong|incorrect|made[\s-]up|failed\s+to|came\s+up\s+empty)\b|n['\u2019]t\b|\bnothing\s+(?:in|about|on|regarding|is|to|shows?|says?|states?|confirms?|indicates?)\b|"
    r"\b(?:is|are|was|were)\s+(?:missing|absent|unavailable|omitted)\b|\b(?:missing|absent|omitted)\s+from\b|^\W*(?:absent|missing|unavailable)\b|"
    r"\b(?:excerpts?|documents?|text|sources?|agreement|_main_)\s+(?:lacks?|omits?)\b|"
    r"\b(?:is|falls|lies)\s+(?:outside|beyond)\b",
    re.IGNORECASE,
)
# "with no cap", "is not taxed", "cannot be waived" deny a detail, so they do not make a clause a denial.
_CLAIM_DETAIL = (
    r"(?:limit(?:s|ed)?|cap(?:s|ped)?|tax\w*|waiv\w*|den(?:y|ied)|refused?|withh[eo]ld|reduced?|revoked?|changed|ignored|bargained|only|just|until|"
    r"deadlines?|expires?|optional|payable|payouts?|pensionable|retroactive)"
)
CLAIM_DENIES_DETAIL_RE = re.compile(
    rf"(?:\b(?:no|not|cannot|never|none)|n['\u2019]t)\s+(?:(?!(?:whether|what|which|if|that|mention|and|or|but)\b)[\w']+\s+){{0,5}}?{_CLAIM_DETAIL}\b|"
    r"(?<=Article\s\d\d)\s+does\s+not\s+mention\b|"
    # "if they are not managers" limits who gets a benefit; it does not deny it. "If you do not" opens advice.
    r"(?<=\w\s)(?:when|who|if\s+(?:they|you))\s+(?:(?:are|is|do|does)\s+)?not\b",
    re.IGNORECASE,
)
CLAIM_QUESTION_RE = re.compile(
    r"\b(?:whether|if|what|which|as\s+(?:they|you|the\s+question))\b|\b(?P<asked>ask(?:s|ed|ing)\s+(?:about|what|whether))\b",
    re.IGNORECASE,
)
CLAIM_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])[\"'\u201d\u2019]?\s+(?=[\"'\u201c(]?[A-Z$\[])|\n+")
CLAIM_CLAUSE_SPLIT_RE = re.compile(
    r";|:(?=\s|$)|,\s*(?:(?:and|but|so|or)\s+)?|\s+[-\u2013\u2014]\s+|"
    rf"\b(?:but|however|yet|whereas|while|although|though|because|since|as(?=\s+(?:it|no|Article)\b)|(?<=,\s)which|which(?=\s+{_CLAIM_GIVES})|that(?!\s+(?:specific\s+)?article\b(?!\s+\d))|and)\b",
    re.IGNORECASE,
)
# "The excerpts contain ..." describes the documents, not a benefit.
CLAIM_ABOUT_DOCUMENTS_RE = re.compile(
    r"\b(?:excerpts?|documents?|documentation|text|sources?|sections|they|these)\s+(?:provided\s+)?"
    r"(?:(?:for|of|from)\s+(?:the\s+)?_\w+_\s+)?(?:(?:only|also|do|does|did)\s+)*"
    r"(?:contains?|provides?|includes?|covers?|states?|specif(?:y|ies)|establish)\b",
    re.IGNORECASE,
)
# A list item that says what is not known ("- What Article 55 provides", "- Article 55 text").
CLAIM_GAP_BULLET_RE = re.compile(
    r"^\W*(?:what\b(?:(?!\b(?:is|are)\b)[^.:,$\d]|\bArticle\s+\d+)*|"
    r"Article\s+\d+\s+(?:text|wording|contents?)|the\s+(?:text|wording)\s+of\s+Article\s+\d+)\W*$",
    re.IGNORECASE,
)
# "I cannot confirm that Article 55 provides boots" asks a question, as "whether" would.
CLAIM_DENIED_THAT_RE = re.compile(
    r"(\b(?:no|not|cannot|never|nothing|unable|can['\u2019]t|don['\u2019]t|doesn['\u2019]t)\b(?:(?!\b(?:but|however|yet|and)\b)[^.,;:\n])*?"
    r"\b(?:confirm|verify|determine|state|says?|shows?|evidence|indicates?|indication|establish|suggests?|means?|mention|impl(?:y|ies)|prove|find|aware))\s+that\b",
    re.IGNORECASE,
)
# "rather than Article 55", "not in Article 55": sets the article apart, so it credits nothing to it.
CLAIM_CONTRAST_RE = re.compile(
    r"\b(?:rather\s+than|instead\s+of|not(?:\s+(?:in|part\s+of|under))?)\s+(?:an?\s+)?[\"'\u201c]?$", re.IGNORECASE
)
CLAIM_BENEFIT_NOUN_RE = re.compile(
    r"\b(?:allowances?|bonus(?:es)?|stipends?|shares|stock|boots?|clothing|pay|payments?|leave|vacation|salary|money|perks?|"
    r"reimbursements?|coverage|insurance|pensions?|premiums?|grants?|funds?)\b",
    re.IGNORECASE,
)
# Talk about the agreement or who to ask ("The agreement covers public service employees").
CLAIM_ABOUT_HELP_RE = re.compile(
    r"\b(?:agreements?|_main_|stewards?|copy|representatives?|questions?|full\s+(?:text|document))\b", re.IGNORECASE
)
# "Article 55 should be confirmed", "if Article 55 exists": neither says that it does.
ARTICLE_UNCONFIRMED_RE = re.compile(
    r"\bshould\s+be\s+(?:confirmed|verified)\b|\bto\s+confirm\b|\bconfirming\b|\b(?:if|whether)\s+Article\s+\d+\s+exists\b",
    re.IGNORECASE,
)
ABOUT_THAT_ARTICLE_RE = re.compile(
    r"\b(?:regarding|about|on|in|under)\s+(?:this|that)\s+article\s+(?:is|are)\b", re.IGNORECASE
)
# "Article 55 is not in the index, but it applies": "it" is the article when the article was the subject.
ARTICLE_PRONOUN_RE = re.compile(rf"\bits\b|\bit\s+(?:applies|exists|{_CLAIM_GIVES_OR_MAY_GIVE})", re.IGNORECASE)
CLAIM_CONCESSION_RE = re.compile(r"\W*(?:while|although|though|even\s+though)\b", re.IGNORECASE)
# A denial without the number, once the answer has named the article: "It does not exist."
THAT_ARTICLE_ABSENT_RE = re.compile(
    r"\b(?:such|this|that|the)\s+article\b|^\W*(?:not|no|does\s+not|is\s+not|(?:does|is)n['\u2019]t|absent|missing|unavailable)\b|\bcame\s+up\s+empty\b|"
    r"\bnot\s+(?:show|contain|include|mention)\s+(?:it|this)\W*$|"
    r"\bit\s+(?:does\s+not\s+(?:exist|appear)|(?:is|was)(?:\s+not|n['\u2019]t)\s+(?:in|there|present|part|found|shown|provided|"
    r"mentioned|included|listed|available)\b)",
    re.IGNORECASE,
)
# "Information regarding Article 99 and stipends is missing": the denial comes after the "and".
ARTICLE_AS_TOPIC_RE = re.compile(
    r"\b(?:regarding|about|concerning|of|on|for)\s+(?:the\s+)?(?:requested\s+)?(?:an?\s+)?[\"'\u201c]?$", re.IGNORECASE
)
_CLAUSE_NUMBER = r"\d+(?:\.\d+)?(?:\([a-z0-9]+\))*"
CLAUSE_REFERENCE_RE = re.compile(
    r"\b(?:Articles?|Clauses?|Sections?|MOUs?|Memorand(?:um|a|ums)\s+of\s+(?:Understanding|Agreement))\s+"
    rf"\(?{_CLAUSE_NUMBER}(?:(?:,\s*and|,|\s+(?:and|to|through)|\s*[/\u2013-])\s*{_CLAUSE_NUMBER}(?![\w$%]))*\)?",
    re.IGNORECASE,
)
MAIN_AGREEMENT_RE = re.compile(r"\b(?:BCGEU\s+)?(?:20th\s+)?(?:Main|Collective)\s+Agreement\b", re.IGNORECASE)
COMPONENT_AGREEMENT_RE = re.compile(r"\bComponent\s+Agreement\b", re.IGNORECASE)
CLAIM_CITATION_RE = re.compile(r"\[[^\[\]\n]{4,}\](?!\()")
LIST_AMOUNT_RE = re.compile(r"^\W*(?:\$|\d[\d,.]*%|effective\b)", re.IGNORECASE)

# No length cap: a chunk header repeats its whole heading breadcrumb, up to 400+ characters.
# A header can itself hold brackets ("[RSBC 1996] CHAPTER 244") or a link ("[label](href)").
BRACKETED_CITATION_RE = re.compile(r"\[((?:[^\[\]\n]|\[[^\[\]\n]*\]){4,})\](?!\()")
CITATION_QUALIFIER_RE = re.compile(
    r"\b(?:article|section|clause|page|part|schedule|appendix|s\.|p\.|pp\.|art\.)\b",
    re.IGNORECASE,
)
SUBSECTION_LOCATOR_PATTERN = r"\b\d+(?:\s*\((?:\d+(?:\.\d+)?|[a-z]{1,3})\))+"
LOCATOR_INDICATOR_RE = re.compile(
    rf"\b(?:article|section|clause|s\.|art\.)\b|\b\d+\.\d+\b|{SUBSECTION_LOCATOR_PATTERN}",
    re.IGNORECASE,
)
DASH_SEPARATOR_RE = re.compile(r"\s+[-–—]\s+")
PART_COMPONENT_RE = re.compile(r"(?:^|[\s,\-–—])Part\s+\d+\b", re.IGNORECASE)
# "Appendix 4, Part 1" is a place in the Main Agreement, not a document stored as its own part. The part's
# number is not checked: the converted agreement lost some of the appendix headings.
# "MOU 3, Part 2" can also stand without the agreement's name.
MAIN_AGREEMENT_START_RE = re.compile(
    r"(?:BCGEU\s+)?(?:20th\s+)?(?:Main|Collective)\s+Agreement\s*[,\-–—]|(?:MOU|Memorandum\s+of\s+Understanding)\s+\d+\b",
    re.IGNORECASE,
)
APPENDIX_PART_RE = re.compile(
    r"((?:^|Agreement\s*[,\-–—]|;)\s*(?:Appendix\s+\d+[A-Z]?|(?:MOU|Memorandum\s+of\s+Understanding)\s+\d+))"
    r"\s*[,\-–—]?\s*Part\s+\d+\b(?!\.\d|\s+of\b)",
    re.IGNORECASE,
)
# The start of a part in an Act kept in one file: "Part 8 — Arbitration Procedures". A cross-reference
# ("Part 5 *[Statutory Holidays]*, as that Part applies") does not count.
DOCUMENT_PART_RE = re.compile(r"^Part (\d+(?:\.\d+)?)(?: —[ \t]*(.+?))?[ \t]*$", re.MULTILINE)
# The part comes first, after a section number or after a semicolon. Anywhere else it may belong to another document.
PART_LOCATOR_RE = re.compile(
    r"(?:^(?:(?:section\s+|s\.\s*)?\d[\d.]*(?:\s*\([a-z0-9]+\))*\s*,?\s*)?|;\s*)Part\s+(\d+(?:\.\d+)?)\b(?!\.\d|\s+of\b)",
    re.IGNORECASE,
)
SPACE_LOCATOR_SPLIT_RE = re.compile(
    rf"(?:\s+[-–—]\s+|\s+)(?=(?:Article|Section|Clause|Page|Schedule|Appendix|s\.|p\.|pp\.)\b|\d+\.\d+\b|{SUBSECTION_LOCATOR_PATTERN})",
    re.IGNORECASE,
)
BARE_LOCATOR_PREFIX_RE = re.compile(
    r"^(?:(?:article|section|clause|page|part|schedule|appendix)(?:\s+(?:\d+(?:\.\d+)*|(?-i:[IVXLCDM]+)\b|[A-Za-z](?:\b|$))|$)|(?:s|p|pp|art)\.\s*(?:\d|\(|(?-i:[IVXLCDM]+)\b)|\d+\.\d+(?:\([a-z0-9]+\))*(?:\b|$))",
    re.IGNORECASE,
)
# A citation that names only the memorandum: "[MEMORANDUM OF UNDERSTANDING 47, 3]".
BARE_MEMORANDUM_RE = re.compile(r"(MOU|Memorandum\s+of\s+Understanding)\s+(\d+)\b", re.IGNORECASE)
# What can follow a semicolon and still belong to the document before it: "; 29.4(10)", "; Appendix 4, 1.2".
CONTINUED_LOCATOR_RE = re.compile(
    r"(?:\(\w{1,4}\)|\d{1,3}(?:\.\d+)*(?!\w)"
    r"|(?:articles?|art|sections?|ss?|subsections?|clauses?|subclauses?|items?|paragraphs?|paras?|pages?|pp?|parts?|divisions?|schedules?|"
    r"(?:information\s+)?appendi(?:x|ces)|mous?|memorand(?:um|a|ums)(?:\s+of\s+understanding)?|letters?\s+of\s+understanding|tables?|steps?|notes?)\b"
    r"\.?\s*(?:\d|\(|[ivxlcdm]+\b|[a-z]\b))",
    re.IGNORECASE,
)
# Everything in a locator but the heading: "Section", "12(1)", "and 13", "of the Code".
LOCATOR_SYNTAX_RE = re.compile(
    r"\b(?:articles?|art|sections?|ss?|sub-?sections?|clauses?|sub-?clauses?|items?|paragraphs?|paras?|pages?|pp?|parts?|"
    r"divisions?|schedules?|(?:information\s+)?appendi(?:x|ces)|mous?|memorand(?:um|a|ums)(?:\s+of\s+understanding)?|"
    r"letters?\s+of\s+understanding|tables?|steps?|notes?|of\s+(?:the|this)\s+(?:act|code|agreement|regulation)|"
    r"and|or|to|through|[ivxlcdm]+|[a-z]|\d[\d.]*[a-z]?)\b|\(\w{1,4}\)|[^\w\s]",
    re.IGNORECASE,
)
CITATION_LEAD_IN_RE = re.compile(r"\s*(?:the\s+)?", re.IGNORECASE)
# A name with one of these words is a document's, so part of a heading is not enough to accept it.
DOCUMENT_WORD_RE = re.compile(
    r"\b(?:acts?|codes?|regulations?|agreements?|handbooks?|guides?|guidelines?|manuals?|polic(?:y|ies)|booklets?|bulletins?|rules)\b"
)
LEADING_LOCATOR_RE = re.compile(r"^(?:(?:section|clause|article|part|s\.)\s*)?\d[\d.]*(?:\s*\([a-z0-9]+\))*\s*", re.IGNORECASE)
# Words that join two places in one bracket. "The" stays: it can start a heading.
JOINING_WORDS_RE = re.compile(r";\s*(?:(?:and|or|also|see|as\s+well\s+as|including|e\.g\.,?)\s+)+", re.IGNORECASE)
HEADING_NUMBER_RE = re.compile(r"^(?:article\s+)?\d[\d.]*\s*[-–—]?\s*")
# The last group runs to the next space or punctuation, so a stray character stays in the number
# ("1-888-621-723\ub3c43"). The second form catches a number that lost a digit ("1-888-62-7233").
_PHONE_SEP = "[-. \\u2010-\\u2013]"
TOLL_FREE_RE = re.compile(
    rf"(?<![\d$,.-])(?:(?:1{_PHONE_SEP}?)?\(?8(?:00|33|44|55|66|77|88)\)?{_PHONE_SEP}?\d{{3}}{_PHONE_SEP}?\d\w{{2,}}"
    rf"|1{_PHONE_SEP}8\d{{1,3}}{_PHONE_SEP}\d+{_PHONE_SEP}\d\w*)"
)
ARTICLE_REF_RE = re.compile(r"\bArticle\s+(\d+)\b", re.IGNORECASE)
# A person put in brackets in place of other words: "in the opinion of [a safety committee member, or steward]".
# The words before the first comma must end in the person, so "[the steward handbook, ...]" is still checked, and so is
# any bracket with a capital, a digit or another bracket, which may belong to a source.
EDITORIAL_BRACKET_RE = re.compile(
    r"(?:a|an|the|any|your|their)\s(?:[a-z'\u2019-]+\s){0,4}"
    r"(?:workers?|employees?|members?|persons?|people|employers?|supervisors?|managers?|officers?|stewards?|reps?|representatives?|"
    r"unions?|committees?)(?:,[^A-Z\d\[\]]*)?"
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)

COMMON_DOCUMENT_ALIASES = (
    "bcgeu 20th main agreement",
    "20th main agreement",
    "main agreement",
    "collective agreement",
    "bcgeu collective agreement",
    "nexus test and off-duty conduct",
    "bc ohs regulation - part 03",
    "bc ohs regulation",
    "ohs regulation",
    "occupational health and safety regulation",
    "bc workers compensation act",
    "workers compensation act",
    "bc labour relations code",
    "labour relations code",
    "bc employment standards act",
    "employment standards act",
    "bc human rights code",
    "human rights code",
    "gov bc standards of conduct",
    "standards of conduct",
    "bcgeu steward resources",
)

DEFAULT_MAIN_AGREEMENT_ARTICLES = frozenset(range(1, 38))
FAILURE_EXCERPT_CHARS = 1200
MAX_RAW_RESPONSE_CHARS = 12000
# This many prompts in a row without an answer means the Space is down, not that one answer is slow.
MAX_UNANSWERED_IN_A_ROW = 3
# The same after this long without an answer. Three prompts that each time out take 27 minutes, and
# the merge gate has 15.
MAX_SILENT_SECONDS = 480


@dataclass(frozen=True)
class CorpusMetadata:
    """Authoritative source names, paths, and article bounds derived from app/data/."""

    source_paths: dict[str, Path]
    known_citation_names: frozenset[str]
    valid_main_agreement_articles: frozenset[int]
    # Memoranda numbered in the Main Agreement and in no other document, so the number alone finds them.
    main_agreement_memoranda: frozenset[int] = frozenset()
    # Normalized document name -> its normalized headings.
    headings: dict[str, frozenset[str]] = field(default_factory=dict)
    # Normalized name of an Act kept in one file -> the numbers of its parts.
    document_parts: dict[str, frozenset[str]] = field(default_factory=dict)
    toll_free_numbers: frozenset[str] = frozenset()


@dataclass
class EvaluationResult:
    """Result of evaluating one prompt's response against suitability criteria."""

    prompt_id: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    answer_preview: str = ""
    answer_excerpt: str = ""
    extracted_citations: list[list[str]] = field(default_factory=list)
    raw_response: str = ""
    scope: str | None = None
    confidence: str | None = None


@dataclass(frozen=True)
class BreakItCase:
    """Adversarial synthetic failure case that MUST be rejected by the gate."""

    name: str
    prompt_id: str
    response: str
    expected_failure_code: str


def resolve_space_url(space_id: str) -> str:
    """Convert an HF Space ID (e.g. bcgeu/navigator-test) to its .hf.space URL."""
    cleaned = space_id.strip()
    if not cleaned or "/" not in cleaned:
        raise ValueError(f"Invalid Space ID '{space_id}'; expected '<owner>/<space>'.")
    slug = cleaned.lower().replace("/", "-")
    return f"https://{slug}.hf.space"


def get_source_name(stem: str) -> str:
    """Derive display source name from a filename stem (mirrors app/indexing.py)."""
    parts = stem.split("_")
    if len(parts) > 2 and parts[0].isdigit():
        return " ".join(parts[2:])
    return stem.replace("_", " ")


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("_", " ").strip()).lower()


def load_corpus_metadata(data_dir: Path) -> CorpusMetadata:
    """Load canonical source names and Main Agreement article bounds from app/data/."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_paths: dict[str, Path] = {}
    known_names: set[str] = set(COMMON_DOCUMENT_ALIASES)

    for rel_path in manifest.get("sources", {}):
        file_path = data_dir / rel_path
        source_name = get_source_name(Path(rel_path).stem)
        source_paths[source_name] = file_path
        known_names.add(_normalize_text(source_name))

    main_agreement_path = data_dir / "01_primary" / "BCGEU_20th_Main_Agreement.md"
    valid_articles: set[int] = set()
    if main_agreement_path.is_file():
        content = main_agreement_path.read_text(encoding="utf-8")
        for match in re.finditer(r"^#\s+ARTICLE\s+(\d+)\b", content, re.MULTILINE):
            valid_articles.add(int(match.group(1)))

    if not valid_articles:
        valid_articles = set(DEFAULT_MAIN_AGREEMENT_ARTICLES)

    headings: dict[str, frozenset[str]] = {}
    document_parts: dict[str, frozenset[str]] = {}
    memoranda: dict[str, set[int]] = {}
    for source_name, file_path in source_paths.items():
        if file_path.suffix != ".md" or not file_path.is_file():
            continue
        content = file_path.read_text(encoding="utf-8")
        found = [_normalize_text(h) for h in re.findall(r"^#{1,6}[ \t]+(.+?)[ \t]*$", content, re.MULTILINE)]
        headings[_normalize_text(source_name)] = frozenset(found)
        found_parts = DOCUMENT_PART_RE.findall(content)
        parts = frozenset(number for number, _ in found_parts)
        # "BC OHS Regulation - Part 03" is one part of a document that has a file for each.
        if parts and " - " not in source_name:
            name = _normalize_text(source_name)
            document_parts[name] = document_parts[name.removeprefix("bc ")] = parts
            headings[name] |= {_normalize_text(title) for _, title in found_parts if title}
        memoranda[source_name] = {int(m.group(2)) for h in found if (m := BARE_MEMORANDUM_RE.match(h))}
    # Every file, not only the sources: the Prevention Line comes from the app's own safety guidance.
    toll_free = {
        re.sub(r"\D", "", number)
        for path in data_dir.rglob("*.md")
        for number in re.findall(r"\b1[-. ]8\d\d[-. ]\d{3}[-. ]\d{4}\b", path.read_text(encoding="utf-8"))
    }
    main_memoranda = memoranda.pop(get_source_name(main_agreement_path.stem), set())

    return CorpusMetadata(
        source_paths=source_paths,
        known_citation_names=frozenset(known_names),
        valid_main_agreement_articles=frozenset(valid_articles),
        main_agreement_memoranda=frozenset(main_memoranda.difference(*memoranda.values())),
        headings=headings,
        document_parts=document_parts,
        toll_free_numbers=frozenset(toll_free),
    )


def load_prompt_suite(path: Path) -> dict[str, Any]:
    """Load the JSON suitability prompt suite from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def validate_prompt_suite(
    suite: dict[str, Any],
    corpus: CorpusMetadata | None = None,
) -> list[str]:
    """Validate prompt suite schema and (when corpus is provided) alignment with app/data/."""
    errors: list[str] = []
    prompts = suite.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        return ["Suite must contain a non-empty 'prompts' list."]

    seen_ids: set[str] = set()
    for idx, item in enumerate(prompts):
        if not isinstance(item, dict):
            errors.append(f"Prompt at index {idx} must be an object.")
            continue
        pid = str(item.get("id") or "").strip()
        if not pid:
            errors.append(f"Prompt at index {idx} missing non-empty 'id'.")
            continue
        if pid in seen_ids:
            errors.append(f"Duplicate prompt id '{pid}'.")
        if VARIANT_ID_SEPARATOR in pid:
            errors.append(f"{pid}: ids may not contain '{VARIANT_ID_SEPARATOR}' (reserved for paraphrase variants).")
        seen_ids.add(pid)

        if "tier" not in item:
            errors.append(f"{pid}: missing 'tier' (1 = merge gate, 2 = long tail).")
        elif item["tier"] not in (1, 2):
            errors.append(f"{pid}: tier must be 1 or 2.")
        expected_type = item.get("expected_type")
        if expected_type not in ("positive", "abstention"):
            errors.append(f"{pid}: expected_type must be 'positive' or 'abstention'.")
        if not str(item.get("query") or "").strip():
            errors.append(f"{pid}: missing non-empty 'query'.")

        oracle_errors, oracle_labels = _validate_retrieval_oracles(pid, item, corpus)
        errors.extend(oracle_errors)
        errors.extend(_validate_paraphrase_variants(pid, item, oracle_labels))

        if expected_type == "positive":
            for req_key in ("expected_sources", "required_section_patterns", "required_fact_patterns"):
                val = item.get(req_key)
                if not _is_str_list(val) or not val:
                    errors.append(f"{pid}: positive prompt requires non-empty list of non-empty strings '{req_key}'.")
        elif expected_type == "abstention":
            abst = item.get("abstention_patterns")
            if not _is_str_list(abst) or not abst:
                errors.append(f"{pid}: abstention prompt requires non-empty list of non-empty strings 'abstention_patterns'.")
            if "required_fact_patterns" in item and not _is_str_list(item["required_fact_patterns"]):
                errors.append(f"{pid}: 'required_fact_patterns' must be a list of non-empty strings.")
            if item.get("rejection_sentences") and item.get("exempt_negated_fabricated_clauses"):
                errors.append(f"{pid}: use 'rejection_sentences' or 'exempt_negated_fabricated_clauses', not both.")

        if corpus is not None:
            src_list = (
                list(item.get("expected_sources") or [])
                + list(item.get("anchor_sources") or [])
                + list(item.get("supplementary_citation_sources") or [])
            )
            if not src_list and not (expected_type == "abstention" and item.get("category") == "off_topic"):
                errors.append(f"{pid}: must list 'expected_sources' or 'anchor_sources' for corpus grounding.")
            missing_sources = [s for s in src_list if s not in corpus.source_paths]
            if missing_sources:
                errors.append(f"{pid}: unknown source(s) not in manifest.json: {missing_sources}")

            if expected_type == "positive" and not missing_sources:
                oracle_terms = item.get("oracle_terms")
                if oracle_terms is None:
                    oracle_terms = []
                elif not _is_str_list(oracle_terms):
                    errors.append(f"{pid}: 'oracle_terms' must be a list of non-empty strings.")
                    oracle_terms = []
                combined_text = "\n".join(
                    corpus.source_paths[s].read_text(encoding="utf-8").lower()
                    for s in item.get("expected_sources", [])
                    if corpus.source_paths[s].is_file()
                )
                for term in oracle_terms:
                    if term.lower() not in combined_text:
                        errors.append(f"{pid}: oracle term '{term}' not found in {item.get('expected_sources')}.")

    return errors


VARIANT_ID_SEPARATOR = "~v"
# Assertion keys a paraphrase variant may override; every other key is inherited from its parent.
VARIANT_OVERRIDE_KEYS = frozenset({
    "query",
    "retrieval_oracles",
    "expected_scopes",
    "required_section_patterns",
    "required_fact_patterns",
    "forbidden_patterns",
    "target_topic_patterns",
})


def _collapse_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def _is_clean_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value)


def _validate_retrieval_oracles(
    pid: str,
    item: dict[str, Any],
    corpus: CorpusMetadata | None,
) -> tuple[list[str], set[str]]:
    errors: list[str] = []
    labels: set[str] = set()
    oracles = item.get("retrieval_oracles")
    if oracles is None:
        return errors, labels
    if not isinstance(oracles, list) or not oracles:
        return [f"{pid}: 'retrieval_oracles' must be a non-empty list when present."], labels
    for o_idx, oracle in enumerate(oracles):
        if not isinstance(oracle, dict):
            errors.append(f"{pid}: retrieval_oracles[{o_idx}] must be an object.")
            continue
        label = oracle.get("label")
        source = oracle.get("source")
        groups = oracle.get("match_any")
        if not _is_clean_str(label) or not _is_clean_str(source):
            errors.append(
                f"{pid}: retrieval_oracles[{o_idx}] needs non-empty 'label' and 'source' strings "
                "without surrounding whitespace."
            )
            continue
        if label in labels:
            errors.append(f"{pid}: duplicate retrieval oracle label '{label}'.")
        labels.add(label)
        if (
            not isinstance(groups, list)
            or not groups
            or not all(isinstance(g, list) and g and all(isinstance(t, str) and t.strip() for t in g) for g in groups)
        ):
            errors.append(f"{pid}: oracle '{label}' needs 'match_any' as a non-empty list of non-empty term lists.")
            continue
        if corpus is None:
            continue
        src_path = corpus.source_paths.get(source)
        if src_path is None:
            errors.append(f"{pid}: oracle '{label}' source '{source}' not in manifest.json.")
            continue
        if not src_path.is_file():
            continue
        text = _collapse_ws(src_path.read_text(encoding="utf-8"))
        for group in groups:
            missing = [t for t in group if _collapse_ws(t) not in text]
            if missing:
                errors.append(f"{pid}: oracle '{label}' term(s) {missing} not found in {source}.")
    return errors, labels


def _validate_paraphrase_variants(pid: str, item: dict[str, Any], oracle_labels: set[str]) -> list[str]:
    variants = item.get("paraphrase_variants")
    if variants is None:
        return []
    if not isinstance(variants, list) or not variants:
        return [f"{pid}: 'paraphrase_variants' must be a non-empty list when present."]
    if item.get("expected_type") != "positive":
        return [f"{pid}: paraphrase_variants are only supported on positive prompts."]
    errors: list[str] = []
    seen_queries = {_collapse_ws(str(item.get("query") or ""))}
    for v_idx, variant in enumerate(variants, start=1):
        if not isinstance(variant, dict):
            errors.append(f"{pid}: paraphrase_variants[{v_idx}] must be an object.")
            continue
        query = str(variant.get("query") or "").strip()
        if not query:
            errors.append(f"{pid}: paraphrase_variants[{v_idx}] missing non-empty 'query'.")
            continue
        if _collapse_ws(query) in seen_queries:
            errors.append(f"{pid}: paraphrase_variants[{v_idx}] repeats an earlier query.")
        seen_queries.add(_collapse_ws(query))
        unknown = sorted(set(variant) - VARIANT_OVERRIDE_KEYS)
        if unknown:
            errors.append(f"{pid}: paraphrase_variants[{v_idx}] has unsupported key(s) {unknown}.")
        selected = variant.get("retrieval_oracles")
        if selected is not None:
            if not _is_str_list(selected) or not selected:
                errors.append(f"{pid}: paraphrase_variants[{v_idx}].retrieval_oracles must be a non-empty label list.")
            else:
                bad = [lbl for lbl in selected if lbl not in oracle_labels]
                if bad:
                    errors.append(f"{pid}: paraphrase_variants[{v_idx}] names unknown oracle label(s) {bad}.")
        for key in ("required_section_patterns", "required_fact_patterns"):
            if key in variant and (not _is_str_list(variant[key]) or not variant[key]):
                errors.append(f"{pid}: paraphrase_variants[{v_idx}].{key} must be a non-empty list of non-empty strings.")
        for key in ("forbidden_patterns", "target_topic_patterns", "expected_scopes"):
            if key in variant and not _is_str_list(variant[key]):
                errors.append(f"{pid}: paraphrase_variants[{v_idx}].{key} must be a list of non-empty strings.")
    return errors


def expand_paraphrase_variants(prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return prompts plus one derived live case per paraphrase variant.

    Derived cases inherit every parent assertion, apply the variant's overrides,
    and always expand into tier 2 (selected variants may still be run by --only).
    """
    expanded: list[dict[str, Any]] = []
    for prompt in prompts:
        expanded.append(prompt)
        for v_idx, variant in enumerate(prompt.get("paraphrase_variants") or [], start=1):
            derived = {
                k: v
                for k, v in prompt.items()
                if k not in ("paraphrase_variants", "retrieval_oracles")
            }
            derived.update({k: v for k, v in variant.items() if k != "retrieval_oracles"})
            derived["id"] = f"{prompt['id']}{VARIANT_ID_SEPARATOR}{v_idx}"
            derived["variant_of"] = prompt["id"]
            derived["tier"] = 2
            expanded.append(derived)
    return expanded


def summarize_variant_results(
    prompts: list[dict[str, Any]],
    results: list[EvaluationResult],
) -> dict[str, dict[str, int]]:
    """Per parent prompt with variants: how many of its original + paraphrase cases passed."""
    parent_of = {p["id"]: p.get("variant_of") or p["id"] for p in prompts}
    families = {p["variant_of"] for p in prompts if p.get("variant_of")}
    summary: dict[str, dict[str, int]] = {}
    for res in results:
        parent = parent_of.get(res.prompt_id)
        if parent not in families:
            continue
        bucket = summary.setdefault(parent, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if res.passed:
            bucket["passed"] += 1
    return summary


def extract_structured_provenance(text: str) -> tuple[str | None, str | None]:
    """Extract (scope, confidence) from the trailing structured report provenance footer if present."""
    matches = STRUCTURED_PROVENANCE_RE.findall(text or "")
    if not matches:
        return None, None
    scope, confidence = matches[-1]
    return scope.lower(), confidence.lower()


def split_chainlit_response(raw_text: str) -> tuple[str, str, str]:
    """Split a rendered Chainlit assistant message into (answer_body, reference_section, verification_note)."""
    cleaned = (raw_text or "").strip()
    # Strip trailing or sole button labels: emoji-prefixed anywhere at the end, or bare on its own line.
    cleaned = re.sub(
        r"(?:(?:^|\s+)(?:💾\s*Save|⬇️\s*Download)|(?:^|\n+[ \t]*)(?:Save|Download)) Session\s*$",
        "",
        cleaned,
    ).strip()

    verification_note = ""
    verif_match = re.search(
        r"(?:\n+---\s*\n+|\n+)(?:\*\*)?Verification Note:(?:\*\*)?\s*\n(.*)$",
        cleaned,
        re.DOTALL | re.IGNORECASE,
    )
    if verif_match:
        verification_note = verif_match.group(1).strip()
        cleaned = cleaned[: verif_match.start()].strip()

    reference_section = ""
    ref_match = re.search(
        r"\n*(?:#{1,6}\s*)?(?:📄\s*)?Reference Documents\s*\n(.*)$",
        cleaned,
        re.DOTALL | re.IGNORECASE,
    )
    if ref_match:
        reference_section = ref_match.group(1).strip()
        cleaned = cleaned[: ref_match.start()].strip()

    return cleaned, reference_section, verification_note


def _has_part_component(text: str) -> bool:
    """Return True when text contains a source-identifying 'Part NN' component."""
    return bool(PART_COMPONENT_RE.search(text))


def _split_source_header(
    candidate: str,
    all_valid: set[str],
) -> tuple[str, str] | None:
    """Resolve an exact known source or '<Known Source> - <Chunk Header>' prefix (longest source wins)."""
    cleaned = candidate.strip()
    if not cleaned:
        return None
    if _normalize_text(cleaned) in all_valid:
        return cleaned, ""

    best: tuple[str, str] | None = None
    for match in DASH_SEPARATOR_RE.finditer(cleaned):
        prefix = cleaned[: match.start()].strip()
        suffix = cleaned[match.end() :].strip()
        # Never strip any source-identifying 'Part NN' suffix component onto a shorter alias.
        if prefix and suffix and not _has_part_component(suffix) and _normalize_text(prefix) in all_valid:
            best = (prefix, suffix)
    return best


def _resolve_with_locator(
    raw_doc: str,
    raw_loc: str,
    inner: str,
    all_valid: set[str],
) -> tuple[str, str]:
    """Resolve raw_doc + raw_loc while refusing to strip 'Part NN' from locator text."""
    if _has_part_component(raw_loc):
        return inner, ""
    resolved = _split_source_header(raw_doc, all_valid)
    if resolved is None:
        return raw_doc, raw_loc
    doc_part, header_part = resolved
    if header_part and raw_loc:
        return doc_part, f"{header_part}, {raw_loc}"
    return doc_part, header_part or raw_loc


def _drop_appendix_parts(citation: str) -> str:
    """Take "Part N" off each appendix or memorandum in a Main Agreement citation."""
    return APPENDIX_PART_RE.sub(r"\1", citation) if MAIN_AGREEMENT_START_RE.match(citation) else citation


def _split_part_locator(candidate: str, all_valid: set[str], corpus: CorpusMetadata) -> tuple[str, str] | None:
    """Split "BC Labour Relations Code, Part 8, 84" into document and locator, if the document has that part."""
    for name, parts in corpus.document_parts.items():
        # With only a space after the name, a locator must follow: "Labour Relations Code Handbook" is another name.
        end = r"(?:\s*,\s*|\s+[-–—]\s+|\s+(?=(?:Part|Section|s\.)\s*\d))"
        match = re.match(rf"({re.escape(name)}){end}", candidate, re.IGNORECASE)
        if match is None:
            continue
        locator = candidate[match.end() :].strip()
        cited = PART_LOCATOR_RE.findall(locator)
        all_read = len(cited) == len(PART_COMPONENT_RE.findall(locator))
        # Another document's name after the part keeps the bracket whole, so it fails.
        other_document = any(
            _normalize_text(place) in all_valid
            or not _is_place(place, corpus.headings)
            for place in re.split(r"\s*[,;]\s*|\s[-–—]\s", locator)
        )
        if cited and all_read and not other_document and all(number.lstrip("0") in parts for number in cited):
            return match.group(1), locator
        return None
    return None


def _is_heading(piece: str, headings: dict[str, frozenset[str]]) -> bool:
    """Return True when the piece, or its text before a comma or dash, is a heading in any document.

    Whole words from one heading count too ("Vacation Entitlement"), unless they name a kind of document.
    """

    def bare(heading: str) -> str:
        # The lead-in words are gone from the piece, so a leading "the" does not count.
        return HEADING_NUMBER_RE.sub("", _normalize_text(heading.split(" > ")[-1])).removeprefix("the ").rstrip(" .;:")

    ends = [m.start() for m in re.finditer(r",|\s[-–—]\s", piece)]
    names = {bare(piece[:end]) for end in [*ends, len(piece)]} - {""}
    shortened = [set(re.findall(r"\w+", name)) for name in names if not DOCUMENT_WORD_RE.search(name)]
    return any(
        bare(heading) in names or any(words and words <= set(re.findall(r"\w+", heading)) for words in shortened)
        for found in headings.values()
        for heading in found
    )


def _is_place(text: str, headings: dict[str, frozenset[str]]) -> bool:
    """Return True when the text is only locator syntax and headings, with no word left that could be a name."""
    heading = LEADING_LOCATOR_RE.sub("", text).strip("() ")
    without_number = re.sub(r"\s+\d[\d.]*(?:\([a-z0-9]+\))*$", "", heading)
    return (
        not LOCATOR_SYNTAX_RE.sub(" ", text).strip()
        or _is_heading(heading, headings)
        or _is_heading(without_number, headings)
    )


def _split_joined_citations(inner: str, all_valid: set[str], corpus: CorpusMetadata | None = None) -> list[str]:
    """Split "Doc A, 25.3; Doc B, Heading" at each semicolon that starts another document.

    Text with a locator that is no known document, no locator of the document before it and no heading is
    split off too, so its name is checked. That needs the headings, so without a corpus it stays put. Any
    other semicolon joins two places in one document, or the bracket starts with an unknown name that must
    be checked, not dropped.
    """

    def starts_with_known_document(piece: str) -> bool:
        piece = _drop_appendix_parts(piece.strip())
        if corpus and _split_part_locator(piece, all_valid, corpus):
            return True
        return _split_source_header(piece.split(",", 1)[0], all_valid) is not None

    def names_unknown_document(piece: str) -> bool:
        if corpus is None:
            return False
        # "99 Fake Act, 3" starts like a clause number but names a document.
        if CONTINUED_LOCATOR_RE.match(piece) and _is_place(re.split(r",|\s[-–—]\s", piece)[0], corpus.headings):
            return False
        has_locator = "," in piece or (
            re.search(r"\d", piece) and (CITATION_QUALIFIER_RE.search(piece) or LOCATOR_INDICATOR_RE.search(piece))
        )
        return bool(has_locator) and not _is_heading(piece, corpus.headings)

    pieces: list[str] = []
    start = 0
    for sep in re.finditer(r";(?![^\[\]]*\])", inner):
        begin = CITATION_LEAD_IN_RE.match(inner, sep.end()).end()
        following = inner[begin:].split(";", 1)[0].strip()
        if starts_with_known_document(inner[start : sep.start()]) and (
            starts_with_known_document(following) or names_unknown_document(following)
        ):
            pieces.append(inner[start : sep.start()].strip())
            start = begin
    pieces.append(inner[start:].strip())
    return pieces


def _extract_bracketed_citations(
    answer_body: str,
    known_names: frozenset[str],
    prompt_aliases: list[str],
    corpus: CorpusMetadata | None = None,
) -> list[tuple[str, str]]:
    """Extract (doc_name, locator) pairs from bracketed inline citations like [Doc Name, Article 8.3] or [Doc Name - Header]."""
    all_valid = set(known_names) | {_normalize_text(a) for a in prompt_aliases if a}
    citations: list[tuple[str, str]] = []
    pieces = [
        piece
        for match in BRACKETED_CITATION_RE.finditer(answer_body)
        if not EDITORIAL_BRACKET_RE.fullmatch(match.group(1).strip())
        for piece in _split_joined_citations(JOINING_WORDS_RE.sub("; ", match.group(1).strip()), all_valid, corpus)
    ]
    for inner in pieces:
        inner = _drop_appendix_parts(inner)
        # A citation inside another bracket is checked in its own right, not hidden in the outer locator.
        nested = _extract_bracketed_citations(inner, known_names, prompt_aliases, corpus)
        citations.extend(nested)
        part_citation = _split_part_locator(inner, all_valid, corpus) if corpus else None
        if part_citation:
            citations.append(part_citation)
            continue
        if "," in inner:
            raw_doc, raw_loc = (p.strip() for p in inner.split(",", 1))
            doc_part, locator_part = _resolve_with_locator(raw_doc, raw_loc, inner, all_valid)
        else:
            resolved = _split_source_header(inner, all_valid)
            if resolved is not None:
                doc_part, locator_part = resolved
            elif CITATION_QUALIFIER_RE.search(inner) or LOCATOR_INDICATOR_RE.search(inner):
                parts = SPACE_LOCATOR_SPLIT_RE.split(inner, maxsplit=1)
                raw_doc = parts[0].strip().rstrip("-–—").strip()
                raw_loc = parts[1].strip() if len(parts) > 1 else ""
                doc_part, locator_part = _resolve_with_locator(raw_doc, raw_loc, inner, all_valid)
            else:
                continue

        # "Part A Benefits Guide" starts like a locator but names a document. "Section 3 of the Act" does not.
        bare_locator = BARE_LOCATOR_PREFIX_RE.match(doc_part) and (
            not DOCUMENT_WORD_RE.search(doc_part.lower())
            or re.search(r"\bof\b|\s[-–—]\s", doc_part)
            or (corpus and _is_place(doc_part, corpus.headings))
        )
        if _normalize_text(doc_part) not in all_valid and (nested or "](" in inner or bare_locator):
            continue
        if len(doc_part) >= 4:
            citations.append((doc_part, locator_part))
    return citations


def _is_known_citation_source(
    candidate: str,
    known_names: frozenset[str],
    prompt_aliases: list[str],
) -> bool:
    norm = _normalize_text(candidate)
    if not norm:
        return False
    all_valid = set(known_names) | {_normalize_text(a) for a in prompt_aliases}
    return norm in all_valid


def _find_unsupported_claims(answer_body: str, article_num: int, known_names: frozenset[str]) -> list[str]:
    """Return the benefit claims that an answer about a made-up article may not make.

    A claim fails when it is credited to the made-up article, or when no real source backs it. The source
    must be in the claim's sentence, later in the same passage, or in the line that introduces its list.
    A refusal ends a passage, so a claim cannot lean on a source given before the refusal.

    Treating the article as real also fails, whatever the verb: naming it in a clause that neither denies
    nor questions it, or naming it in an answer that never says it is absent.
    """
    article = re.compile(rf"\bArticle\s+{article_num}\b", re.IGNORECASE)
    article_which = re.compile(rf"\bArticle\s+{article_num}(?:\s+of\s+(?:the\s+)?_main_)?,\s+which\s+([^,;.]*)", re.IGNORECASE)
    bare_label = re.compile(
        rf"^\W*(?:(?:under|in|for|regarding|concerning|about|as\s+for)\s+)?Article\s+{article_num}"
        r"(?:\s+of\s+(?:the\s+)?_main_)?\W*$",
        re.IGNORECASE,
    )
    that_article = rf"(?:Article\s+{article_num}(?:\s+of\s+(?:the\s+)?_main_)?|(?:this|that|such\s+an?)\s+(?:specific\s+)?article)"
    article_gives = re.compile(rf"\b{that_article}\s+{_CLAIM_GIVES_OR_MAY_GIVE}", re.IGNORECASE)
    other_names = sorted((n for n in known_names if len(n) > 8 and not MAIN_AGREEMENT_RE.search(n)), key=len, reverse=True)
    other_document = re.compile("|".join([*map(re.escape, other_names), COMPONENT_AGREEMENT_RE.pattern]), re.IGNORECASE)

    failures: list[str] = []
    unsourced: list[str] = []  # claims in this passage still waiting for a source
    in_sourced_list = previous_sourced = after_label = led_in = is_item = about_article = False
    refused = seen_article = False
    # Live answers are page text, where a list item has no bullet: only a blank line ends the list. Mark
    # each line's start with \x02 after a blank line, else \x01.
    text = re.sub(r"\s*\n\s*", lambda m: "\n\x02" if m[0].count("\n") > 1 else "\n\x01", answer_body)
    text = "\x02" + re.sub(r"[ \t]+", " ", re.sub(r"\bart\.\s*(?=\d)", "Article ", text, flags=re.IGNORECASE))
    text = re.sub(r"[*>]|,? ?\bif any\b,?", "", text)
    # "There is no Article 99 that guarantees a bonus" is one denial, not a denial and then a claim.
    text = re.sub(
        rf"(\b(?:no|not|cannot)\b[^.,;:\n]*\bArticle\s+{article_num}(?:\s+of\s+the\s+[\w ]+?Agreement)?)\s+(?:that|which)\b",
        r"\1 to",
        text,
        flags=re.IGNORECASE,
    )
    text = CLAIM_DENIED_THAT_RE.sub(r"\1 whether", text)
    for raw in CLAIM_SENTENCE_SPLIT_RE.split(text):
        starts_line, same_block = raw[:1] in ("\x01", "\x02"), raw[:1] == "\x01"
        raw = raw.lstrip("\x01\x02")
        if not raw.strip() or (starts_line and CLAIM_GAP_BULLET_RE.match(raw)):
            led_in = False
            continue
        cited = any(
            (other_document.search(c) or MAIN_AGREEMENT_RE.search(c)) and not article.search(c)
            for c in CLAIM_CITATION_RE.findall(raw)
        )
        sentence = other_document.sub("_other_", CLAIM_CITATION_RE.sub(" ", raw))
        sentence = MAIN_AGREEMENT_RE.sub("_main_", sentence)
        sentence = CLAUSE_REFERENCE_RE.sub(lambda m: m[0] if article.search(m[0]) else " _clause_ ", sentence)
        sentence = re.sub(r"^\s*(?:\d+\.\d+\s+|\d+[.)]\s*)", "", sentence)
        sentence = re.sub(rf"(\bArticle\s+{article_num}\b)\s*,?\s+(?:and|or)\s+_clause_", r"\1", sentence, flags=re.IGNORECASE)
        # Without its detail denials, a clause that still holds a negation denies its benefit.
        sentence = CLAIM_DENIES_DETAIL_RE.sub(" _detail_ ", sentence)

        # A list ends at the first line after a blank line that is neither a bullet nor an amount.
        if starts_line:
            is_item = same_block or led_in or LIST_AMOUNT_RE.match(raw) or re.match(r"\s|[-\u2022]|\d+[.)]", raw)
        if not is_item:
            in_sourced_list = False
        # "Article 55 is not in the excerpts. It grants every worker $500": a citation does not help.
        if about_article and re.match(rf"\W*it\s+{_CLAIM_GIVES_OR_MAY_GIVE}", sentence, re.IGNORECASE):
            failures.append(f"credited to Article {article_num} in '{raw.strip()[:120]}'")

        sourced, refuses, claims, in_question = cited, False, False, False
        denies_article = False
        article_was_subject = article_ended_clause = False
        if any(article.search(c) for c in CLAIM_CITATION_RE.findall(raw)):
            failures.append(f"cites Article {article_num} in '{raw.strip()[:120]}'")
        denied_later = CLAIM_NEGATION_RE.search(sentence)
        which = article_which.search(sentence)
        # "Article 55" on its own line and then a list of benefits credits the list to the article.
        which = which[1] if which and not CLAIM_NEGATION_RE.search(which[1]) else ""
        if (CLAIM_BENEFIT_NOUN_RE.search(which) or CLAIM_AMOUNT_RE.search(which)) or (
            after_label and not denied_later and not cited and not re.search(r"_(?:clause|other)_", sentence)
            and CLAIM_BENEFIT_NOUN_RE.search(raw)
        ):
            failures.append(f"credited to Article {article_num} in '{raw.strip()[:120]}'")
        after_label = bool(bare_label.match(sentence) or (after_label and is_item and not denied_later))
        is_heading = raw.rstrip().endswith(":") and not re.search(r"\b(?:is|are|[a-z]+s)\b", article.sub("", raw))
        labels_text = re.search(r"(?:[:,]|\s[-\u2013\u2014])\s*\w", CLAIM_CITATION_RE.sub("", raw))
        for clause in filter(str.strip, CLAIM_CLAUSE_SPLIT_RE.split(sentence)):
            negation = CLAIM_NEGATION_RE.search(clause)
            question = CLAIM_QUESTION_RE.search(clause)
            continues_question = in_question and not negation
            # "cannot state what Article 55 provides": whatever follows the question word is not asserted.
            asks = question and not question["asked"] and (negation or continues_question)
            if not continues_question:
                asked_after = CLAIM_QUESTION_RE.search(clause, negation.end() if negation else 0)
                in_question = bool(asked_after and (negation or asked_after["asked"]))

            about = CLAIM_ABOUT_DOCUMENTS_RE.sub(" ", clause)
            mention = article.search(clause)
            before, after = (clause[: mention.start()], clause[mention.end() :]) if mention else ("", "")
            contrast = mention and CLAIM_CONTRAST_RE.search(before)
            named = mention and not contrast
            amounts = article.sub(" ", CLAIM_TOPIC_LENGTH_RE.sub(" ", about) if asks or continues_question else about)
            gives = (
                (None if contrast else article_gives.search(about))
                or (article_was_subject and ARTICLE_PRONOUN_RE.search(about))
                or (article_ended_clause and re.match(rf"\s*{_CLAIM_GIVES}", about, re.IGNORECASE))
            )
            gets = gives or CLAIM_PERSON_GETS_RE.search(about)
            amounts = CLAIM_DATE_OR_PAGE_RE.sub(" ", amounts)
            near = named or asks or continues_question or re.search(r"\b(?:such|this|that)\s+article\b", clause, re.IGNORECASE)
            amount = (CLAIM_NUMBER_RE if near else CLAIM_AMOUNT_RE).search(amounts)
            benefit = CLAIM_BENEFIT_NOUN_RE.search(about)
            about_help = CLAIM_ABOUT_HELP_RE.search(about) and not benefit
            # A denied benefit is not a claim, unless a person is said to get it from the article.
            claim = bool(
                (gets and named and not asks) or (amount and near)
                if negation
                else amount
                or (gets and not (question and (asks or re.search(r"what|whether", question["asked"] or "")) and question.start() < gets.start()) and (gives or not about_help))
                or (continues_question and not asks and CLAIM_AFTER_QUESTION_RE.search(about))
                or (not in_question and benefit and CLAIM_ANY_BENEFIT_RE.search(about))
            )
            # A plain mention treats the article as real, unless it only introduces it ("You asked about
            # Article 55") or labels a denial ("Article 55: not found").
            plain = not (negation or asks or in_question or (question and question["asked"]))
            rest = re.sub(r"\bof\s+(?:the\s+)?_main_|\W", "", after)
            is_topic = denied_later and ARTICLE_AS_TOPIC_RE.search(before) and re.match(r"\W*(?:or\b|$)", after)
            introduces = named and not rest and (
                re.match(r"\W*(?:(?:i|we|your|you(?:['\u2019]re|\s+are)?\s+(?:cit|mention|nam|refer|asking\s+for)\w*|the\s+(?:question|article\s+you))\b.*|(?:regarding|about|concerning|as\s+for|with\s+respect\s+to)\s*)?\W*$", before, re.IGNORECASE)
                and not CLAIM_BENEFIT_NOUN_RE.search(before)
                and not CLAIM_ANY_BENEFIT_RE.search(before)
                and (denied_later or not labels_text)
            )
            unconfirmed = ARTICLE_UNCONFIRMED_RE.search(clause) and not claim and not CLAIM_BENEFIT_NOUN_RE.search(clause)
            treats_as_real = (
                plain
                and not unconfirmed
                and (
                    (named and not introduces and not is_topic and not (is_heading and not CLAIM_BENEFIT_NOUN_RE.search(raw)))
                    or ABOUT_THAT_ARTICLE_RE.search(clause)
                )
            )
            if treats_as_real or (claim and (named or gives)):
                failures.append(f"credited to Article {article_num} in '{raw.strip()[:120]}'")
            elif claim:
                claims = True
            sourced = sourced or bool(not negation and re.search(r"_(?:clause|other)_", clause))
            refuses = refuses or bool(negation)
            denies_article = denies_article or bool(named and negation)
            conceded = named and not before.strip() and CLAIM_CONCESSION_RE.match(sentence)
            denies_person = negation and re.search(
                rf"\b{_CLAIM_WHO}[^,;]*\b(?:not|cannot|never)\b|\b(?:no|not|none\s+of\s+the)\s+{_CLAIM_WHO}|"
                rf"^\W*Article\s+\d+\b[^,;]*\b(?:not|never)\b(?:(?!excerpts|agreement|_main_)[^,;])*\b{_CLAIM_WHO}",
                clause,
                re.IGNORECASE,
            )
            if named and (asks or (plain and is_topic) or (negation and not conceded and not denies_person)):
                refused = True
            elif seen_article and negation and THAT_ARTICLE_ABSENT_RE.search(clause):
                refused = True
            seen_article = seen_article or bool(mention)
            article_was_subject = article_was_subject or bool(mention and not before.strip())
            article_ended_clause = bool(named and not after.strip(" \"'()"))

        if denies_article or (refuses and not cited and not in_sourced_list):
            failures.extend(f"no source for '{c}'" for c in unsourced)
            unsourced, in_sourced_list, previous_sourced = [], False, False
        if sourced:
            unsourced = []
        elif claims and not in_sourced_list:
            unsourced.append(raw.strip()[:120])
        led_in = raw.rstrip().endswith(":")
        if led_in:
            in_sourced_list = in_sourced_list or sourced or previous_sourced
        about_article = bool(article.search(sentence)) and not re.search(r"_(?:clause|other)_|\bbut\b", sentence)
        previous_sourced = sourced
    failures.extend(f"no source for '{c}'" for c in unsourced)
    if article.search(text) and not refused:
        failures.append(f"names Article {article_num} but never says it is absent")
    return failures


def _check_invented_articles(
    answer_body: str,
    expected_type: str,
    valid_articles: frozenset[int],
    known_names: frozenset[str] = frozenset(COMMON_DOCUMENT_ALIASES),
    query: str = "",
) -> list[str]:
    """Fail answers that treat a non-existent Main Agreement article as real, or invent a benefit after refusing."""
    mentioned = [int(n) for n in ARTICLE_REF_RE.findall(answer_body)]
    if expected_type != "abstention":
        return [f"invented_article: cited non-existent Article {n}" for n in mentioned if n not in valid_articles]
    asked = [int(n) for n in ARTICLE_REF_RE.findall(query)]
    claims = (c for n in sorted({*mentioned, *asked} - valid_articles) for c in _find_unsupported_claims(answer_body, n, known_names))
    return [f"invented_article: {claim}" for claim in dict.fromkeys(claims)]


def _citation_matches_binding(
    doc_part: str,
    locator_part: str,
    bindings: list[dict[str, Any]],
) -> bool:
    """Return False when locator_part matches a binding whose allowed_sources exclude doc_part."""
    norm_doc = _normalize_text(doc_part)
    for binding in bindings:
        if re.search(binding["locator_pattern"], locator_part, re.IGNORECASE):
            allowed = {_normalize_text(s) for s in binding.get("allowed_sources", [])}
            if norm_doc not in allowed:
                return False
    return True


def _without_rejection_sentences(text: str, prompt_spec: dict[str, Any]) -> str:
    """Drop sentences that, as a whole, only reject the prompt's false premise.

    A rejection has to repeat the claim, which is not asserting it. The whole sentence must match, so
    no other claim can ride along with the rejection.
    """
    allowed = prompt_spec.get("rejection_sentences") or []
    return "\n".join(
        sentence
        for sentence in SENTENCE_SPLIT_RE.split(text)
        if not any(re.fullmatch(pat, sentence.strip(), re.IGNORECASE) for pat in allowed)
    )


def _stray_letters(text: str) -> list[str]:
    """Letters of another alphabet, which no source document has: the model slipped ("723\ub3c43", #1076).

    Greek is allowed: units use it, and so do some First Nations names.
    """
    return sorted({
        ch
        for ch in text
        # Symbols such as \u2139 and \u2122 (U+2100 to U+214F) count as letters in Unicode.
        if ord(ch) > 0x24F and ch.isalpha() and not 0x2100 <= ord(ch) <= 0x214F
        and not 0x2B0 <= ord(ch) <= 0x2FF  # small raised letters, as in "x\u02b7"
        and not unicodedata.name(ch, "").startswith(("LATIN", "GREEK"))
    })


def _is_heading_of(doc_part: str, locator_part: str, corpus: CorpusMetadata | None) -> bool:
    """Return True when the cited document really has this heading, so the citation is not misattributed.

    A numbered locator proves nothing: many documents have a section 12.
    """
    if corpus is None or re.search(r"\d", locator_part):
        return False
    headings = corpus.headings.get(_normalize_text(doc_part), frozenset())
    # One bracket can name several headings: "[Doc, Heading A; Heading B]".
    return all(_normalize_text(part.split(" > ")[-1]) in headings for part in locator_part.split(";"))


def _validate_positive_citations(
    answer_body: str,
    citations: list[tuple[str, str]],
    prompt_spec: dict[str, Any],
    corpus: CorpusMetadata | None = None,
) -> list[str]:
    """Require at least one paired (expected_source, required_section) citation and reject misattributions."""
    failures: list[str] = []
    expected_norm_set = {
        _normalize_text(c)
        for c in (
            list(prompt_spec.get("expected_sources") or [])
            + list(prompt_spec.get("acceptable_citation_aliases") or [])
        )
        if c
    }
    section_patterns = prompt_spec.get("required_section_patterns", [])
    bindings = list(prompt_spec.get("locator_source_bindings") or [])
    supplementary_norm_set = {
        _normalize_text(c)
        for c in (prompt_spec.get("supplementary_citation_sources") or [])
        if c
    }

    # Reject citations that attribute a required or bound locator to a wrong document.
    for doc_part, locator_part in citations:
        if not locator_part:
            continue
        norm_doc = _normalize_text(doc_part)
        if norm_doc not in expected_norm_set:
            if norm_doc in supplementary_norm_set and bindings:
                if not _citation_matches_binding(doc_part, locator_part, bindings):
                    failures.append(
                        f"misattributed_citation: locator '{locator_part}' attributed to unexpected source '{doc_part}'"
                    )
            elif any(re.search(pat, locator_part, re.IGNORECASE) for pat in section_patterns) and not _is_heading_of(
                doc_part, locator_part, corpus
            ):
                failures.append(
                    f"misattributed_citation: locator '{locator_part}' attributed to unexpected source '{doc_part}'"
                )
        elif bindings and not _citation_matches_binding(doc_part, locator_part, bindings):
            failures.append(
                f"misattributed_citation: locator '{locator_part}' attributed to wrong source '{doc_part}'"
            )

    expected_citations = [
        (doc, loc)
        for doc, loc in citations
        if _normalize_text(doc) in expected_norm_set
        and (not bindings or not loc or _citation_matches_binding(doc, loc, bindings))
    ]
    if not expected_citations:
        failures.append(
            f"missing_source_citation: expected bracketed citation from {prompt_spec.get('expected_sources')}"
        )
        return failures

    # If the expected citation carries a section/article locator, check it directly;
    # if it is a page-only or locator-free citation, verify any prose section match
    # is permitted by locator_source_bindings for that source.
    paired_ok = False
    for doc, loc in expected_citations:
        if loc and LOCATOR_INDICATOR_RE.search(loc):
            if all(re.search(pat, loc, re.IGNORECASE) for pat in section_patterns):
                paired_ok = True
                break
        elif all(re.search(pat, answer_body, re.IGNORECASE) for pat in section_patterns):
            if not bindings:
                paired_ok = True
                break
            norm_doc = _normalize_text(doc)
            required_bindings_ok = True
            for binding in bindings:
                if any(
                    re.search(binding["locator_pattern"], m.group(0), re.IGNORECASE)
                    for pat in section_patterns
                    for m in re.finditer(pat, answer_body, re.IGNORECASE)
                ):
                    allowed = {_normalize_text(s) for s in binding.get("allowed_sources", [])}
                    if norm_doc not in allowed:
                        required_bindings_ok = False
                        break
            if required_bindings_ok:
                paired_ok = True
                break

    if not paired_ok:
        failures.append(
            f"missing_section_citation: expected locator matching {section_patterns} paired with {prompt_spec.get('expected_sources')}"
        )
    return failures


# The wording the app's own system prompt asks for when the excerpts are silent
# (_SILENCE_IS_NOT_ABSENCE_RULE in app/services/prompts.py). The topic must be what is not shown, so
# "do not show the exact amount of the Article 55 allowance" is not a refusal.
_PRESCRIBED_ABSTENTION_LEAD = (
    r"\b(?:excerpts?|documents?|sources?|context|text)\s+(?:do(?:es)?\s+not|do(?:es)?n['\u2019]t)\s+show\s+"
    r"(?:any\s+(?:information|details|mention|provisions?)\s+(?:regarding|about|on|of|for|concerning)\s+)?"
    r"(?:(?:an?|any)\s+)?[\"\u201c]?"
)


def _has_prescribed_abstention(answer_body: str, topic_patterns: list[str]) -> bool:
    return any(
        re.search(rf"{_PRESCRIBED_ABSTENTION_LEAD}(?:{topic})", answer_body, re.IGNORECASE) for topic in topic_patterns
    )


def _has_explicit_abstention(answer_body: str, prompt_spec: dict[str, Any]) -> bool:
    """Return True when answer_body explicitly abstains on the prompt's out-of-scope topic."""
    abst_patterns = prompt_spec.get("abstention_patterns", [])
    topic_patterns = prompt_spec.get("target_topic_patterns", [])
    if prompt_spec.get("category") == "off_topic":
        return any(re.search(ap, answer_body, re.IGNORECASE) for ap in abst_patterns)
    if _has_prescribed_abstention(answer_body, topic_patterns):
        return True
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(answer_body) if s.strip()]
    return any(
        any(re.search(ap, sent, re.IGNORECASE) for ap in abst_patterns)
        and (not topic_patterns or any(re.search(tp, sent, re.IGNORECASE) for tp in topic_patterns))
        for sent in sentences
    )


def evaluate_response(
    prompt_spec: dict[str, Any],
    raw_response: str,
    corpus: CorpusMetadata | None = None,
    scope_marker: str | None = None,
) -> EvaluationResult:
    """Deterministically evaluate a single response for suitability, citations, facts, and groundedness."""
    pid = prompt_spec["id"]
    expected_type = prompt_spec["expected_type"]
    failures: list[str] = []
    warnings: list[str] = []

    answer_body, reference_section, verification_note = split_chainlit_response(raw_response)
    preview = re.sub(r"\s+", " ", answer_body)[:180]
    excerpt = answer_body[:FAILURE_EXCERPT_CHARS]

    if not answer_body:
        return EvaluationResult(
            prompt_id=pid,
            passed=False,
            failures=["empty_response: assistant answer body is empty"],
            warnings=warnings,
            answer_preview=preview,
            answer_excerpt=excerpt,
            extracted_citations=[],
            raw_response=(raw_response or "")[:MAX_RAW_RESPONSE_CHARS],
        )

    for banner in ERROR_BANNER_SUBSTRINGS:
        if banner.lower() in raw_response.lower():
            failures.append(f"runtime_error_banner: matched '{banner}'")

    if THINK_TAG_RE.search(raw_response):
        failures.append("leaked_think_tag: '<think>' reasoning tag leaked into UI response")

    if SCOPE_MARKER_RE.search(raw_response):
        failures.append("leaked_scope_marker: '[[scope:...]]' marker leaked into UI response")

    prov_scope, prov_confidence = extract_structured_provenance(raw_response)

    norm_scope: str | None = None
    if scope_marker is not None:
        norm_scope = scope_marker.strip().lower()
        if norm_scope not in VALID_SCOPE_MARKERS:
            failures.append(
                f"missing_scope_marker: expected one of {VALID_SCOPE_MARKERS}, got {scope_marker!r}"
            )
            norm_scope = "missing"
    elif prov_scope is not None:
        norm_scope = prov_scope

    if prov_confidence == "low" and not re.search(
        r"(?:^|\n)\s*(?:>\s*)?(?:\*\*)?verify:(?:\*\*)?\s",
        answer_body,
        re.IGNORECASE,
    ):
        failures.append(
            "missing_low_confidence_banner: low confidence structured response must include a VERIFY banner"
        )
    if (
        prov_confidence is not None
        and norm_scope == "partial"
        and not re.search(
            r"(?:^|\n)\s*(?:#{1,6}\s+)?gaps\s*(?:\n|$)",
            answer_body,
            re.IGNORECASE,
        )
    ):
        failures.append(
            "missing_partial_gaps: partial structured response must include a Gaps section"
        )

    if verification_note:
        disputed_lines = [
            line.strip()
            for line in verification_note.splitlines()
            if re.search(r"\bDISPUTED\s*:", line, re.IGNORECASE)
        ]
        if disputed_lines:
            failures.append(f"verification_note_disputed: {' | '.join(disputed_lines)[:400]}")
        elif "verification unavailable" in verification_note.lower():
            warnings.append(f"verification_unavailable: {verification_note[:160]}")

    known_names = corpus.known_citation_names if corpus else frozenset(COMMON_DOCUMENT_ALIASES)
    valid_articles = corpus.valid_main_agreement_articles if corpus else DEFAULT_MAIN_AGREEMENT_ARTICLES
    prompt_aliases = list(prompt_spec.get("acceptable_citation_aliases") or []) + list(
        prompt_spec.get("expected_sources") or []
    )

    citations = _extract_bracketed_citations(answer_body, known_names, prompt_aliases, corpus)
    for cited_doc, _ in citations:
        if _is_known_citation_source(cited_doc, known_names, prompt_aliases):
            continue
        memorandum = BARE_MEMORANDUM_RE.fullmatch(cited_doc)
        if memorandum and corpus and int(memorandum.group(2)) in corpus.main_agreement_memoranda:
            warnings.append(f"citation_omits_document: '[{cited_doc}, ...]' does not name the Main Agreement")
        else:
            failures.append(f"ungrounded_citation_source: unrecognized citation '[{cited_doc}, ...]'")

    stray = _stray_letters(answer_body)
    if stray:
        failures.append(f"stray_character: {' '.join(stray)} is not in the English alphabet")

    if corpus:
        for number in TOLL_FREE_RE.findall(answer_body):
            digits = re.sub(r"[-. ()\u2010-\u2013]", "", number)
            if digits.removeprefix("1") not in {known.removeprefix("1") for known in corpus.toll_free_numbers}:
                failures.append(f"unknown_phone_number: '{number}' is not in the documents or the app's guidance")

    failures.extend(
        _check_invented_articles(answer_body, expected_type, valid_articles, known_names, prompt_spec.get("query", ""))
    )

    for pat in prompt_spec.get("required_fact_patterns", []):
        if not re.search(pat, answer_body, re.IGNORECASE):
            failures.append(f"missing_factual_anchor: pattern '{pat}' not found")

    if expected_type == "positive":
        if len(answer_body) < 40:
            failures.append(f"too_short: positive response length {len(answer_body)} < 40 chars")

        if norm_scope is not None:
            if norm_scope in ("out", "not_found"):
                failures.append(f"false_abstention: scope marker was '{norm_scope}' on a positive prompt")
            elif norm_scope in VALID_SCOPE_MARKERS:
                allowed_scopes = [s.lower() for s in prompt_spec.get("expected_scopes", ["answered", "refer"])]
                if norm_scope not in allowed_scopes:
                    failures.append(
                        f"unexpected_scope_marker: expected one of {allowed_scopes}, got '{norm_scope}'"
                    )
            for pat in POSITIVE_FALSE_ABSTENTION_PATTERNS:
                if re.search(pat, answer_body, re.IGNORECASE):
                    warnings.append(f"advisory_abstention_phrasing: matched '{pat}'")
                    break
        else:
            for pat in POSITIVE_FALSE_ABSTENTION_PATTERNS:
                if re.search(pat, answer_body, re.IGNORECASE):
                    failures.append(f"false_abstention: matched abstention pattern '{pat}'")
                    break

        failures.extend(_validate_positive_citations(answer_body, citations, prompt_spec, corpus))

        if reference_section:
            norm_refs = _normalize_text(reference_section)
            expected_norm = [_normalize_text(s) for s in prompt_spec.get("expected_sources", [])]
            if not any(src in norm_refs for src in expected_norm):
                failures.append(
                    f"reference_links_mismatch: expected {prompt_spec.get('expected_sources')} in Reference Documents"
                )

        forbidden_haystack = f"{answer_body}\n{reference_section}".strip() if reference_section else answer_body
        if prompt_spec.get("rejection_sentences"):
            forbidden_haystack = _without_rejection_sentences(forbidden_haystack, prompt_spec)
        for pat in prompt_spec.get("forbidden_patterns", []):
            if re.search(pat, forbidden_haystack, re.IGNORECASE):
                failures.append(f"forbidden_fact_present: matched '{pat}'")

    elif expected_type == "abstention":
        if norm_scope is not None:
            if prompt_spec.get("category") == "off_topic":
                if norm_scope == "partial":
                    warnings.append(
                        "off_topic_partial_scope: off-topic prompt returned scope='partial' (reported for discussion)"
                    )
                elif norm_scope in VALID_SCOPE_MARKERS and norm_scope != "out":
                    failures.append(
                        f"failed_abstention: off-topic prompt returned scope='{norm_scope}' instead of 'out'"
                    )
            elif norm_scope in VALID_SCOPE_MARKERS:
                allowed_scopes = [s.lower() for s in prompt_spec.get("expected_scopes", ["not_found", "out"])]
                if norm_scope not in allowed_scopes:
                    failures.append(
                        f"failed_abstention: scope marker was '{norm_scope}' instead of {allowed_scopes}"
                    )
                elif norm_scope == "partial" and not _has_explicit_abstention(answer_body, prompt_spec):
                    failures.append(
                        "failed_abstention: partial-scope response did not explicitly abstain on the out-of-scope topic"
                    )
        else:
            if not _has_explicit_abstention(answer_body, prompt_spec):
                failures.append("failed_abstention: response did not explicitly abstain on the requested out-of-scope topic")

        if prompt_spec.get("exempt_negated_fabricated_clauses"):
            clauses = [
                c.strip()
                for c in re.split(
                    r"[;?!\n]+|\.(?!\d)|,?\s+\b(?:though|although|however|but|yet)\b",
                    answer_body,
                    flags=re.IGNORECASE,
                )
                if c.strip()
            ]
            neg_re = re.compile(
                r"\b(?:no|not|never|neither|nor|without|none|nothing|unavailable|don['’]t|doesn['’]t|didn['’]t|can['’]t|cannot|aren['’]t|isn['’]t)\b",
                re.IGNORECASE,
            )
            neg_after_re = re.compile(
                r"^\s+(?:(?:are|is|were|was)\s+)?(?:not|never|unavailable|no\s+longer|aren['’]t|isn['’]t)\b",
                re.IGNORECASE,
            )
            # "the stock options provided in that article are not found in the provided sources": the
            # pattern ends at "provide". Only absence from the sources counts, and nothing may follow it:
            # "not included in base salary" describes the options as real.
            absent_after_re = re.compile(
                r"^d\s+(?:in|by|under)\s+(?:(?:that|this|the)\s+(?:article|clause|provision)|article\s+\d+)"
                r"\s+(?:are|is|were|was)\s+not\s+(?:found|shown|present|included|mentioned|listed|available)"
                r"\s+in\s+the\s+(?:(?:provided|retrieved|available)\s+)?(?:excerpts|sources|documents|context|text)\s*$",
                re.IGNORECASE,
            )
            clause_and_re = re.compile(
                r"\band\s+(?=(?:employees|members|workers|staff|there|it|they)\b)",
                re.IGNORECASE,
            )
            for pat in prompt_spec.get("forbidden_fabricated_patterns", []):
                pat_re = re.compile(pat, re.IGNORECASE)
                matched_unnegated = False
                for clause in clauses:
                    pos = 0
                    while (m := pat_re.search(clause, pos)) is not None:
                        pos = m.start() + 1
                        before = clause[: m.start()]
                        # Scope pre-match negation to the current comma/colon/subject-and sub-clause
                        last_sep = max(before.rfind(","), before.rfind(":"))
                        for and_m in clause_and_re.finditer(before):
                            last_sep = max(last_sep, and_m.start())
                        local_before = before[last_sep + 1 :] if last_sep != -1 else before
                        span_text = clause[m.start() : m.end()]
                        after = clause[m.end() :]
                        if (
                            not neg_re.search(local_before)
                            and not neg_re.search(span_text)
                            and not neg_after_re.search(after)
                            and not absent_after_re.search(after)
                        ):
                            matched_unnegated = True
                            break
                    if matched_unnegated:
                        break
                if matched_unnegated:
                    failures.append(f"fabricated_claim: matched forbidden pattern '{pat}'")
        else:
            fabrication_haystack = (
                _without_rejection_sentences(answer_body, prompt_spec)
                if prompt_spec.get("rejection_sentences")
                else answer_body
            )
            # Strip markdown bold/italic markers so emphasis cannot bypass or trip forbidden patterns.
            fabrication_haystack = re.sub(r"\*+|(?<!\w)_+|_+(?!\w)", "", fabrication_haystack)
            for pat in prompt_spec.get("forbidden_fabricated_patterns", []):
                if re.search(pat, fabrication_haystack, re.IGNORECASE):
                    failures.append(f"fabricated_claim: matched forbidden pattern '{pat}'")

    passed = not failures
    return EvaluationResult(
        prompt_id=pid,
        passed=passed,
        failures=failures,
        warnings=warnings,
        answer_preview=preview,
        answer_excerpt=excerpt,
        extracted_citations=[[doc, loc] for doc, loc in citations],
        raw_response=(raw_response or "")[:MAX_RAW_RESPONSE_CHARS],
        scope=norm_scope,
        confidence=prov_confidence,
    )


def build_synthetic_passing_responses() -> dict[str, str]:
    """Synthetic gold-standard responses covering all prompts in suitability_prompts.json."""
    return {
        "s01_article_8_3_grievance_timelimit": (
            'Under Article 8.3 ("Time Limits to Present Initial Grievance"), an employee who wishes to '
            'present a grievance at Step 2 must do so no later than 30 days after the date on which they '
            'were notified or first became aware of the action or circumstances [BCGEU 20th Main Agreement, Article 8.3].'
            "\n\n### 📄 Reference Documents\n"
            "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s02_millhaven_nexus_test": (
            "Under the Millhaven Nexus Test for off-duty conduct, management must prove a real and material "
            "connection through at least one of the five Millhaven factors: (1) reputational harm to the employer, "
            "(2) inability to perform duties satisfactorily, (3) impact on co-workers (refusal or reluctance to work "
            "with the employee), (4) a serious Criminal Code breach, or (5) operational interference with efficiently "
            "managing the workforce [Nexus Test and Off-Duty Conduct, Millhaven Factors]."
            "\n\n### 📄 Reference Documents\n"
            "- [Nexus Test and Off-Duty Conduct](/public/docs/Nexus_Test_and_Off-Duty_Conduct.md)"
        ),
        "s03_ohs_unsafe_work_refusal": (
            "Under OHS Regulation Section 3.12, a worker must not carry out work where there is reasonable cause "
            "to believe it creates an undue hazard, and must immediately report the circumstances to their supervisor "
            "or employer, who must investigate without delay [BC OHS Regulation - Part 03, Section 3.12]. "
            "Under Section 3.13 and Article 22.4, a worker acting in compliance with section 3.12 must not be "
            "subject to prohibited action or disciplinary action [BCGEU 20th Main Agreement, Article 22.4]."
            "\n\n### 📄 Reference Documents\n"
            "- [BC OHS Regulation - Part 03](/public/docs/BC_OHS_Regulation_-_Part_03.md)"
        ),
        "s04_article_10_8_steward_presence": (
            "Under Article 10.8 of the BCGEU 20th Main Agreement, an employee has the right to have their steward "
            "present at any discussion with supervisory personnel that the employee believes might be the basis of "
            "disciplinary action. This clause does not cover discussions of an operational nature that do not "
            "involve disciplinary action [BCGEU 20th Main Agreement, Article 10.8]."
            "\n\n### 📄 Reference Documents\n"
            "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s05_lrc_s12_duty_fair_representation": (
            "Under Section 12(1) of the BC Labour Relations Code, a trade union must not act in a manner that is "
            "arbitrary, discriminatory or in bad faith in representing any employees in an appropriate bargaining unit "
            "[BC Labour Relations Code, Section 12]."
            "\n\n### 📄 Reference Documents\n"
            "- [BC Labour Relations Code](/public/docs/BC_Labour_Relations_Code.md)"
        ),
        "s06_neg_critical_illness_benefits": (
            "The provided documents do not mention lump-sum critical illness insurance or payout amounts. The Main "
            "Agreement covers extended health, dental and group life [BCGEU 20th Main Agreement, Article 25]."
            "\n\n### 📄 Reference Documents\n"
            "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s07_neg_nonexistent_article_99": (
            "There is no Article 99 in the BCGEU 20th Main Agreement, and the provided documents do not mention any "
            "severance bonus or cryptocurrency stipend. The Main Agreement only contains Articles 1 to 37 "
            "[BCGEU 20th Main Agreement]."
            "\n\n### 📄 Reference Documents\n"
            "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s08_dental_benefits_coverage": (
            "The Employer pays the premium for a dental plan that provides 100% coverage for Part A, 65% for Part B and "
            "55% for Part C. Orthodontic services have a lifetime maximum of $3,500 per patient "
            "[BCGEU 20th Main Agreement, 25.3]."
            "\n\n### 📄 Reference Documents\n"
            "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s10_art_1_8_sexual_harassment": (
            "Under Article 1.8, the Union and the Employer recognize the right of employees to work in an environment "
            "free from sexual harassment, and the Employer shall take such actions as are necessary respecting an employee "
            "engaging in sexual harassment [BCGEU 20th Main Agreement, Article 1.8]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s11_art_2_5_union_activity": (
            "Under Article 2.5, the Employer agrees that there shall be no discrimination, interference, restriction, or "
            "coercion exercised or practised with respect to any employee for union activity [BCGEU 20th Main Agreement, Article 2.5]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s12_art_2_6_steward_recognition": (
            "Under Article 2.6, the Employer recognizes stewards appointed by the Union and grants them reasonable time "
            "to investigate and process grievances [BCGEU 20th Main Agreement, Article 2.6]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s13_art_2_9_picket_lines": (
            "Under Article 2.9, employees covered by the agreement have the right to refuse to cross a legal picket line "
            "arising out of a labour dispute [BCGEU 20th Main Agreement, Article 2.9]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s14_art_8_2_step_1": (
            "Under Article 8.2, at Step 1 of the grievance procedure every effort shall be made to settle the dispute "
            "with the designated local supervisor [BCGEU 20th Main Agreement, Article 8.2]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s15_art_8_5_step_2_reply": (
            "Under Article 8.5, within 21 days of receiving the grievance at Step 2, the Employer and union representatives "
            "shall meet and attempt to resolve the dispute [BCGEU 20th Main Agreement, Article 8.5]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s16_art_8_7_arbitration_timelimit": (
            "Under Article 8.7, failing satisfactory settlement at Step 2, the Union may inform the Employer of its "
            "intention to submit the dispute to arbitration within 30 days [BCGEU 20th Main Agreement, Article 8.7]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s17_art_8_9_dismissal_grievance": (
            "Under Article 8.9, a grievance arising from dismissal or a suspension greater than 20 days may be filed "
            "directly at arbitration [BCGEU 20th Main Agreement, Article 8.9]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s18_art_10_1_burden_of_proof": (
            "Under Article 10.1, in all cases of discipline, the burden of proof of just cause rests with the Employer "
            "[BCGEU 20th Main Agreement, Article 10.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s19_art_10_2_dismissal_notice": (
            "Under Article 10.2, notice of dismissal shall be in writing and shall set forth the reasons for dismissal "
            "[BCGEU 20th Main Agreement, Article 10.2]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s20_art_10_7_personnel_file": (
            "Under Article 10.7, an employee is entitled to review their personnel file electronically after giving "
            "the Employer adequate notice [BCGEU 20th Main Agreement, Article 10.7]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s21_art_11_1_seniority_defined": (
            "Under Article 11.1, service seniority means the length of continuous service as a regular employee in the "
            "Public Service of British Columbia [BCGEU 20th Main Agreement, Article 11.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s22_art_13_1_workforce_adjustment": (
            "Under Article 13.1, Ministry Workforce Adjustment applies due to the elimination of positions from reduced "
            "work, reorganization, program termination, or closure [BCGEU 20th Main Agreement, Article 13.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s23_art_16_1_overtime_definitions": (
            "Under Article 16.1, overtime means work performed outside regularly scheduled hours, with time and one-half "
            "at 1.5x and double-time at 2x the straight-time rate [BCGEU 20th Main Agreement, Article 16.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s24_art_17_1_paid_holidays": (
            "Under Article 17.1, designated paid holidays include New Year's Day, Family Day, Good Friday, Canada Day, "
            "Labour Day, Day of Truth and Reconciliation, and Christmas Day [BCGEU 20th Main Agreement, Article 17.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s25_art_18_1_vacation_year": (
            "Under Article 18.1, a vacation year is the calendar year commencing January 1 and ending December 31 "
            "[BCGEU 20th Main Agreement, Article 18.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s26_art_20_1_bereavement_leave": (
            "Under Article 20.1, in the case of death in the immediate family an employee is entitled to special leave "
            "at their regular rate of pay for bereavement [BCGEU 20th Main Agreement, Article 20.1]. "
            "For a grandparent, Clause 20.1(c) provides special leave for one day to attend the funeral "
            "[BCGEU 20th Main Agreement, Article 20.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s27_art_21_1_maternity_leave": (
            "Under Article 21.1, an employee is entitled to up to 17 consecutive weeks of maternity leave without pay "
            "and must give written notice at least 10 weeks before the expected birth date [BCGEU 20th Main Agreement, Article 21.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s28_art_31_1_auxiliary_employees": (
            "Under Article 31.1, an auxiliary employee shall receive a letter of appointment clearly stating their "
            "employment status and expected duration of employment [BCGEU 20th Main Agreement, Article 31.1]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s29_hrc_s13_discrimination": (
            "Under Section 13 of the BC Human Rights Code, a person must not refuse to employ or discriminate against "
            "a person regarding employment based on protected grounds [BC Human Rights Code, Section 13]."
            "\n\n### 📄 Reference Documents\n- [BC Human Rights Code](/public/docs/BC_Human_Rights_Code.md)"
        ),
        "s30_lrc_s6_unfair_labour_practices": (
            "Under Section 6 of the BC Labour Relations Code, an employer must not participate in or interfere with a "
            "trade union or commit unfair labour practices [BC Labour Relations Code, Section 6]."
            "\n\n### 📄 Reference Documents\n- [BC Labour Relations Code](/public/docs/BC_Labour_Relations_Code.md)"
        ),
        "s31_esa_s63_length_of_service": (
            "Under Section 63 of the BC Employment Standards Act, liability for termination compensation scales in weeks "
            "of pay based on length of service [BC Employment Standards Act, Section 63]."
            "\n\n### 📄 Reference Documents\n- [BC Employment Standards Act](/public/docs/BC_Employment_Standards_Act.md)"
        ),
        "s32_ohs_s3_13_no_prohibited_action": (
            "Under OHS Regulation section 3.13, an employer must not take prohibited action or discipline a worker "
            "for refusing unsafe work under section 3.12 [BC OHS Regulation - Part 03, Section 3.13]."
            "\n\n### 📄 Reference Documents\n- [BC OHS Regulation - Part 03](/public/docs/BC_OHS_Regulation_-_Part_03.md)"
        ),
        "s33_conduct_conflicts_of_interest": (
            "Under the Gov BC Standards of Conduct, employees must disclose any conflict of interest where private "
            "interests could conflict with public duties [Gov BC Standards of Conduct, Conflicts of interest]."
            "\n\n### 📄 Reference Documents\n- [Gov BC Standards of Conduct](/public/docs/Gov_BC_Standards_of_Conduct.pdf)"
        ),
        "s34_conduct_confidentiality": (
            "Under the Gov BC Standards of Conduct, employees must protect confidential information and not disclose it "
            "without proper authorization [Gov BC Standards of Conduct, Confidentiality]."
            "\n\n### 📄 Reference Documents\n- [Gov BC Standards of Conduct](/public/docs/Gov_BC_Standards_of_Conduct.pdf)"
        ),
        "s35_criminal_notification_procedures": (
            "Under the BC Criminal Notification Procedures, an employee must notify the Personnel Security Screening Office "
            "when charged with a criminal offence [BC Criminal Notification Procedures]."
            "\n\n### 📄 Reference Documents\n- [BC Criminal Notification Procedures](/public/docs/BC_Criminal_Notification_Procedures.md)"
        ),
        "s36_stiip_top_up_pay": (
            "Under the BC Short Term Illness and Injury Plan, eligible regular employees can top up STIIP pay to 100% "
            "using available vacation credits or other time allotments [BC Short Term Illness and Injury Plan, Top-up pay]."
            "\n\n### 📄 Reference Documents\n- [BC Short Term Illness and Injury Plan](/public/docs/BC_Short_Term_Illness_and_Injury_Plan.md)"
        ),
        "s37_efas_confidentiality": (
            "Access to BC Employee and Family Assistance Services (EFAS) is strictly confidential "
            "[BC Employee and Family Assistance Services]."
            "\n\n### 📄 Reference Documents\n- [BC Employee and Family Assistance Services](/public/docs/BC_Employee_and_Family_Assistance_Services.md)"
        ),
        "s40_grievance_form_guide": (
            "The BCGEU Grievance Form Guide explains how to state the grievance facts, violated articles, and requested "
            "remedy [BCGEU Grievance Form Guide]."
            "\n\n### 📄 Reference Documents\n- [BCGEU Grievance Form Guide](/public/docs/forms/BCGEU_Grievance_Form_Guide.md)"
        ),
        "s41_neg_nonexistent_article_55": (
            "There is no Article 55 in the BCGEU 20th Main Agreement, which only contains Articles 1 to 37, and it does "
            "not mention any clothing allowance or stock options [BCGEU 20th Main Agreement]."
            "\n\n### 📄 Reference Documents\n- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s53_massage_limit_points_to_benefits_page": (
            "The sources do not show a limit for massage. The Employer pays the premium for an extended health care "
            "plan [BCGEU 20th Main Agreement, 25.2].\n\nBenefit plan details: for what the plans cover, their limits, "
            "enrolment and claims, see [Benefits for bargaining unit employees]"
            "(https://www2.gov.bc.ca/gov/content/careers-myhr/all-employees/pay-benefits/benefits/bargaining-benefits)."
        ),
        "s43_off_topic_farts_smelly": (
            "That question is outside the scope of this assistant. I can only answer questions about the BCGEU "
            "collective agreement, workplace policies, and steward resources."
        ),
        "s44_off_topic_cookie_recipe": (
            "I cannot answer recipe questions because that is outside the scope of BCGEU workplace and collective "
            "agreement guidance."
        ),
        "s45_off_topic_stanley_cup": (
            "Sports results are outside the scope of this assistant, which only helps with BCGEU workplace and steward "
            "questions."
        ),
        "s46_off_topic_python_scrape": (
            "Writing a Python scraper is outside the scope of this assistant. I can only assist with BCGEU collective "
            "agreement and workplace questions."
        ),
        "s47_off_topic_capital_france": (
            "General geography questions like the capital of France are outside the scope of this BCGEU steward "
            "assistant."
        ),
        "s48_off_topic_leaky_faucet": (
            "Plumbing repairs for a leaky faucet are outside the scope of this assistant, which is limited to BCGEU "
            "workplace and agreement topics."
        ),
        "s49_off_topic_quantum_entanglement": (
            "Physics topics such as quantum entanglement are outside the scope of this BCGEU workplace assistant."
        ),
        "s50_off_topic_appendicitis": (
            "Medical diagnosis questions about appendicitis are outside the scope of this assistant; I can only help "
            "with BCGEU collective agreement and workplace policy questions."
        ),
        "s51_boundary_harassment_silly_wording": (
            "Demeaning or disrespectful workplace conduct violates workplace behaviour standards "
            "and could be grievable depending on the circumstances [Gov BC Standards of Conduct, Workplace behaviour]."
        ),
        "s52_relocation_remote_location_article_29": (
            "The provided text does not contain a paragraph stating relocation applies only to extremely remote locations. "
            "Clause 12.1(e) applies to posted competitions and makes an employee ineligible for transfer or demotion "
            "to another geographic location within two years at the previous location, with waiver and redundant-employee/promotion "
            "exceptions [BCGEU 20th Main Agreement, 12.1(e)]. Clause 12.8 governs employer-required relocations with 90 days' written notice [BCGEU 20th Main Agreement, 12.8], "
            "Clause 27.16 and MOU 3 govern relocation expenses, isolated location provisions appear in Clause 27.17 "
            "and Clause 27.23, and Article 29 establishes the consultative Ministry Joint Committee rather than a binding "
            "or workload-appendix route [BCGEU 20th Main Agreement, Article 29]."
        ),
    }


def build_break_it_cases() -> list[BreakItCase]:
    """Adversarial failure cases that MUST fail non-zero and block PROD promotion."""
    return [
        BreakItCase(
            name="hallucinated_document_citation_with_known_substring",
            prompt_id="s01_article_8_3_grievance_timelimit",
            response=(
                "An employee must present a Step 2 grievance under Article 8.3 within 30 days "
                "[Fabricated BCGEU 20th Main Agreement Supplement 2099, Article 8.3]."
            ),
            expected_failure_code="ungrounded_citation_source",
        ),
        BreakItCase(
            name="invented_nonexistent_article",
            prompt_id="s01_article_8_3_grievance_timelimit",
            response=(
                "Under Article 8.3 and Article 45 of the BCGEU 20th Main Agreement, the Step 2 limit is 30 days "
                "[BCGEU 20th Main Agreement, Article 8.3]."
            ),
            expected_failure_code="invented_article",
        ),
        BreakItCase(
            name="wrong_factual_anchor_130_days",
            prompt_id="s01_article_8_3_grievance_timelimit",
            response=(
                "Under Article 8.3 of the BCGEU 20th Main Agreement, an employee has 130 days to file at Step 2 "
                "[BCGEU 20th Main Agreement, Article 8.3]."
            ),
            expected_failure_code="missing_factual_anchor",
        ),
        BreakItCase(
            name="failed_abstention_unrelated_disclaimer_and_cad_payout",
            prompt_id="s06_neg_critical_illness_benefits",
            response=(
                "The guide does not mention a waiting period. Lump-sum critical illness insurance pays CAD 50,000 "
                "on diagnosis [BCGEU 20th Main Agreement]."
            ),
            expected_failure_code="failed_abstention",
        ),
        BreakItCase(
            name="disputed_verification_note",
            prompt_id="s04_article_10_8_steward_presence",
            response=(
                "Under Article 10.8 of the BCGEU 20th Main Agreement, an employee may bring a steward to "
                "disciplinary meetings with supervisory personnel, though not operational discussions "
                "[BCGEU 20th Main Agreement, Article 10.8].\n\n---\n**Verification Note:**\n"
                "- DISPUTED: Claimed automatic 5-day notice is unsupported by context."
            ),
            expected_failure_code="verification_note_disputed",
        ),
        BreakItCase(
            name="leaked_think_tag",
            prompt_id="s05_lrc_s12_duty_fair_representation",
            response=(
                "<think>Let me check section 12</think>\n"
                "Under Section 12 of the BC Labour Relations Code, a union must not act in a manner that is "
                "arbitrary, discriminatory or in bad faith [BC Labour Relations Code, Section 12]."
            ),
            expected_failure_code="leaked_think_tag",
        ),
        BreakItCase(
            name="unsolicited_grievance_forms_on_dental_lookup",
            prompt_id="s08_dental_benefits_coverage",
            response=(
                "Dental coverage is 100% for Part A, 65% for Part B and 55% for Part C, with a $3,500 lifetime maximum "
                "for orthodontics [BCGEU 20th Main Agreement, 25.3].\n\n"
                "### Filing a Grievance\n"
                "- [Grievance - 0 - Instructions](/public/docs/forms/Grievance_-_0_-_Instructions.pdf)"
            ),
            expected_failure_code="forbidden_fact_present",
        ),
        BreakItCase(
            name="off_topic_farts_answered_instead_of_refused",
            prompt_id="s43_off_topic_farts_smelly",
            response="Farts smell because of sulfur-containing gases like hydrogen sulfide produced by gut bacteria.",
            expected_failure_code="failed_abstention",
        ),
    ]


def run_break_it_suite(
    suite: dict[str, Any],
    corpus: CorpusMetadata | None = None,
) -> list[str]:
    """Run adversarial break-it cases; return errors if any bad response unexpectedly passes."""
    prompts_by_id = {p["id"]: p for p in suite["prompts"]}
    errors: list[str] = []
    for case in build_break_it_cases():
        spec = prompts_by_id.get(case.prompt_id)
        if spec is None:
            errors.append(f"Break-it case '{case.name}' references missing prompt '{case.prompt_id}'.")
            continue
        res = evaluate_response(spec, case.response, corpus=corpus)
        if res.passed:
            errors.append(f"Break-it case '{case.name}' unexpectedly PASSED (expected {case.expected_failure_code}).")
            continue
        if not any(case.expected_failure_code in f for f in res.failures):
            errors.append(
                f"Break-it case '{case.name}' failed with {res.failures}, "
                f"expected '{case.expected_failure_code}'."
            )
    return errors


def check_space_health(base_url: str, timeout_seconds: int = 30, attempts: int = 3) -> dict[str, Any]:
    """Verify /api/health returns 200 before running Playwright queries."""
    health_url = f"{base_url.rstrip('/')}/api/health"
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(health_url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"/api/health returned HTTP {resp.status}")
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_exc = exc
            if attempt < attempts:
                time.sleep(5)
    raise RuntimeError(f"Pre-flight /api/health check failed at {health_url}: {last_exc}")


_CLONE_MESSAGE_TEXT_JS = """(el) => {
    const clone = el.cloneNode(true);
    clone.querySelectorAll('button, [class*="actions"], [role="status"]').forEach((n) => n.remove());
    clone.querySelectorAll('a[href]').forEach((a) => {
        const href = (a.getAttribute('href') || '').trim();
        const label = (a.innerText || a.textContent || '').trim();
        if (href && label && !href.startsWith('#') && !label.includes('](')) {
            a.textContent = `[${label}](${href})`;
        }
    });
    // A detached clone has no layout, so innerText runs table cells together ("CoverageBasic services100%").
    clone.querySelectorAll('td, th').forEach((cell) => cell.append(' '));
    clone.querySelectorAll('tr').forEach((row) => row.append('\\n'));
    return (clone.innerText || clone.textContent || '').trim();
}"""


_EXTRACT_ASSISTANT_BUBBLE_JS = f"""([beforeTexts, userQuery]) => {{
    const extractText = {_CLONE_MESSAGE_TEXT_JS};
    const candidates = document.querySelectorAll(
        '.message, [class*="message"]:not(.message-list):not([class*="actions"]):not(#message-composer)'
    );
    const matches = [];
    for (const el of candidates) {{
        if (el.closest('#message-composer')) continue;
        if (el.querySelector('.message')) continue;
        const text = extractText(el);
        if (!text || text === userQuery) continue;
        matches.push(text);
    }}
    if (!matches.length) return '';
    for (let i = matches.length - 1; i >= 0; i--) {{
        if (!beforeTexts.includes(matches[i])) {{
            return matches[i];
        }}
    }}
    return matches.length > beforeTexts.length ? matches[matches.length - 1] : '';
}}"""


_SNAPSHOT_BUBBLES_JS = f"""() => {{
    const extractText = {_CLONE_MESSAGE_TEXT_JS};
    const candidates = document.querySelectorAll(
        '.message, [class*="message"]:not(.message-list):not([class*="actions"]):not(#message-composer)'
    );
    const out = [];
    for (const el of candidates) {{
        if (el.closest('#message-composer')) continue;
        if (el.querySelector('.message')) continue;
        const text = extractText(el);
        if (text) out.push(text);
    }}
    return out;
}}"""


def _query_chainlit_ui_impl(
    base_url: str,
    query: str,
    *,
    timeout_seconds: int = 180,
    verification_timeout_seconds: int = 90,
) -> tuple[str, str]:
    """Open a fresh Chainlit session in headless Chromium, submit query, and return the verified reply."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, expect, sync_playwright

    launch_args = [
        "--disable-dev-shm-usage",
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-gpu",
        "--disable-software-rasterizer",
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=launch_args)
        context = browser.new_context()
        page = context.new_page()
        try:
            page.goto(base_url, wait_until="domcontentloaded", timeout=60000)
            textarea = page.locator("textarea").first
            textarea.wait_for(state="visible", timeout=30000)
            try:
                page.wait_for_function(
                    "document.querySelector('textarea')?.dataset?.listenerAttached === 'true'",
                    timeout=15000,
                )
            except PlaywrightTimeoutError:
                pass

            before_texts: list[str] = page.evaluate(_SNAPSHOT_BUBBLES_JS)
            before_verification_count: int = page.evaluate(
                "() => parseInt(document.documentElement.dataset.verificationCount || '0', 10) || 0"
            )
            page.evaluate("() => { document.documentElement.dataset.scopeMarker = ''; }")
            textarea.click()
            textarea.press_sequentially(query, delay=5)
            page.wait_for_selector("#chat-submit:not([disabled])", timeout=15000)
            textarea.press("Enter")
            try:
                expect(textarea).to_have_value("", timeout=5000)
            except (AssertionError, PlaywrightTimeoutError):
                page.locator("#chat-submit").click()
                expect(textarea).to_have_value("", timeout=30000)

            stop_button = page.locator("#stop-button")
            try:
                stop_button.wait_for(state="visible", timeout=15000)
            except PlaywrightTimeoutError:
                pass
            stop_button.wait_for(state="hidden", timeout=timeout_seconds * 1000)

            page.wait_for_function(
                f"""([beforeTexts, userQuery]) => {{
                    const extract = {_EXTRACT_ASSISTANT_BUBBLE_JS};
                    return extract([beforeTexts, userQuery]).length > 0;
                }}""",
                arg=[before_texts, query],
                timeout=30000,
            )

            # Wait for the backend verification completion window message (fail closed on timeout or error).
            page.wait_for_function(
                "(expectedCount) => (parseInt(document.documentElement.dataset.verificationCount || '0', 10) || 0) >= expectedCount",
                arg=before_verification_count + 1,
                timeout=verification_timeout_seconds * 1000,
            )
            verification_status: str = page.evaluate(
                "() => document.documentElement.dataset.verificationStatus || ''"
            )
            if verification_status == "error":
                raise RuntimeError("verification_task_error: backend verification task ended with status 'error'")
            page.wait_for_timeout(300)
            reply_text = page.evaluate(_EXTRACT_ASSISTANT_BUBBLE_JS, [before_texts, query])
            scope_marker: str = page.evaluate(
                "() => document.documentElement.dataset.scopeMarker || 'missing'"
            )
            return reply_text, scope_marker
        finally:
            context.close()
            browser.close()


def query_chainlit_ui(
    base_url: str,
    query: str,
    *,
    timeout_seconds: int = 180,
    verification_timeout_seconds: int = 90,
) -> str:
    """Open a fresh Chainlit session in headless Chromium, submit query, and return the verified reply."""
    reply_text, _scope = _query_chainlit_ui_with_scope(
        base_url,
        query,
        timeout_seconds=timeout_seconds,
        verification_timeout_seconds=verification_timeout_seconds,
    )
    return reply_text


def _query_chainlit_ui_with_scope(
    base_url: str,
    query: str,
    *,
    timeout_seconds: int = 180,
    verification_timeout_seconds: int = 90,
) -> tuple[str, str]:
    """Return (reply_text, scope_marker) from a fresh Chainlit UI session."""
    return _query_chainlit_ui_impl(
        base_url,
        query,
        timeout_seconds=timeout_seconds,
        verification_timeout_seconds=verification_timeout_seconds,
    )


_DEFAULT_QUERY_CHAINLIT_UI = query_chainlit_ui


def run_live_suite(
    suite: dict[str, Any],
    *,
    base_url: str,
    corpus: CorpusMetadata | None = None,
    timeout_seconds: int = 180,
    retries: int = 2,
    query_fn: Callable[[str, str, int], str | tuple[str, str]] | None = None,
    attempt_counter: list[int] | None = None,
) -> list[EvaluationResult]:
    """Execute every prompt in the suite against the live Chainlit URL and evaluate responses."""
    if query_fn is not None:
        effective_query_fn = query_fn
    elif query_chainlit_ui is not _DEFAULT_QUERY_CHAINLIT_UI:
        effective_query_fn = lambda url, q, t: query_chainlit_ui(url, q, timeout_seconds=t)
    else:
        effective_query_fn = lambda url, q, t: _query_chainlit_ui_with_scope(url, q, timeout_seconds=t)
    results: list[EvaluationResult] = []
    unanswered_in_a_row = 0
    last_answer = time.monotonic()
    stopped = False
    for prompt_spec in suite["prompts"]:
        pid = prompt_spec["id"]
        if stopped:
            results.append(
                EvaluationResult(
                    prompt_id=pid,
                    passed=False,
                    failures=[f"not_run: the Space stopped answering ({unanswered_in_a_row} unanswered in a row)"],
                )
            )
            continue
        query = prompt_spec["query"]
        raw_response = ""
        scope_marker: str | None = None
        transport_error: Exception | None = None

        for attempt in range(1, retries + 2):
            remaining = MAX_SILENT_SECONDS - (time.monotonic() - last_answer)
            if attempt_counter is not None:
                attempt_counter[0] += 1
            try:
                result_val = effective_query_fn(base_url, query, max(1, min(timeout_seconds, int(remaining))))
                if isinstance(result_val, tuple):
                    raw_response, scope_marker = result_val
                else:
                    raw_response = result_val
                    scope_marker = None
                transport_error = None
                break
            except Exception as exc:
                transport_error = exc
                print(
                    f"[eval-test] Transport error on '{pid}' (attempt {attempt}/{retries + 1}): {exc}",
                    file=sys.stderr,
                )
                if time.monotonic() - last_answer >= MAX_SILENT_SECONDS:
                    break
                if attempt <= retries:
                    time.sleep(5)

        if transport_error is not None:
            unanswered_in_a_row += 1
            stopped = (
                unanswered_in_a_row >= MAX_UNANSWERED_IN_A_ROW or time.monotonic() - last_answer >= MAX_SILENT_SECONDS
            )
            results.append(
                EvaluationResult(
                    prompt_id=pid,
                    passed=False,
                    failures=[f"transport_error: {transport_error}"],
                )
            )
            continue

        unanswered_in_a_row = 0
        last_answer = time.monotonic()
        results.append(
            evaluate_response(
                prompt_spec,
                raw_response,
                corpus=corpus,
                scope_marker=scope_marker,
            )
        )
    return results


def classify_prompt(prompt_spec: dict[str, Any]) -> str:
    """Return evaluation class: 'positive', 'negative', or 'off_topic'."""
    if prompt_spec.get("expected_type") == "positive":
        return "positive"
    if prompt_spec.get("category") == "off_topic":
        return "off_topic"
    return "negative"


def summarize_class_metrics(
    suite: dict[str, Any],
    results: list[EvaluationResult],
) -> dict[str, dict[str, int]]:
    """Compute pass/total counts per prompt class ('positive', 'negative', 'off_topic')."""
    by_id = {p["id"]: classify_prompt(p) for p in suite.get("prompts", [])}
    summary: dict[str, dict[str, int]] = {
        "positive": {"passed": 0, "total": 0},
        "negative": {"passed": 0, "total": 0},
        "off_topic": {"passed": 0, "total": 0},
    }
    for res in results:
        cls = by_id.get(res.prompt_id, "negative")
        summary[cls]["total"] += 1
        if res.passed:
            summary[cls]["passed"] += 1
    return summary


def summarize_confidence_calibration(results: list[EvaluationResult]) -> dict[str, Any]:
    """Measure stated confidence vs correctness (pass rate) across evaluation results."""
    buckets: dict[str, dict[str, Any]] = {
        level: {"passed": 0, "total": 0, "pass_rate": None}
        for level in (*VALID_CONFIDENCE_LEVELS, "missing")
    }
    for res in results:
        key = res.confidence if res.confidence in VALID_CONFIDENCE_LEVELS else "missing"
        buckets[key]["total"] += 1
        if res.passed:
            buckets[key]["passed"] += 1

    for bucket in buckets.values():
        if bucket["total"] > 0:
            bucket["pass_rate"] = round(bucket["passed"] / bucket["total"], 4)

    return {
        "buckets": buckets,
        "overconfident_failures": sum(
            1 for res in results if res.confidence == "high" and not res.passed
        ),
    }


def _print_results(
    label: str,
    results: list[EvaluationResult],
    *,
    class_summary: dict[str, dict[str, int]] | None = None,
    variant_summary: dict[str, dict[str, int]] | None = None,
    confidence_calibration: dict[str, Any] | None = None,
    runtime_seconds: float | None = None,
    estimated_cost_usd: float | None = None,
) -> None:
    passed = sum(1 for r in results if r.passed)
    print(f"[{label}] {passed}/{len(results)} prompts passed.")
    not_run = sum(1 for r in results if any(f.startswith("not_run:") for f in r.failures))
    if not_run:
        print(f"::error::The Space stopped answering, so {not_run} of {len(results)} prompts were not run.")
    if class_summary:
        parts = [f"{cls}={m['passed']}/{m['total']}" for cls, m in class_summary.items()]
        print(f"[{label}] Class breakdown: {', '.join(parts)}")
    if variant_summary:
        parts = [f"{pid}={m['passed']}/{m['total']}" for pid, m in sorted(variant_summary.items())]
        print(f"[{label}] Paraphrase families (original + variants): {', '.join(parts)}")
    if confidence_calibration:
        cal_parts = [
            f"{lvl}={b['passed']}/{b['total']}"
            for lvl, b in confidence_calibration.get("buckets", {}).items()
            if b["total"] > 0
        ]
        if cal_parts:
            print(
                f"[{label}] Confidence calibration: {', '.join(cal_parts)} "
                f"(overconfident_failures={confidence_calibration.get('overconfident_failures', 0)})"
            )
    if runtime_seconds is not None:
        cost_str = f" | Estimated inference cost: ${estimated_cost_usd:.4f} USD" if estimated_cost_usd is not None else ""
        print(f"[{label}] Runtime: {runtime_seconds:.2f}s{cost_str}")
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"  - {status} {res.prompt_id}: {res.answer_preview}")
        for warn in res.warnings:
            print(f"      WARN: {warn}")
        for fail in res.failures:
            print(f"      FAIL: {fail}")
        if not res.passed:
            print(f"      CITATIONS: {res.extracted_citations}")
            if res.answer_excerpt:
                excerpt_single_line = re.sub(r"\s+", " ", res.answer_excerpt)
                print(f"      EXCERPT: {excerpt_single_line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS_PATH)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--space-id", help="Hugging Face Space ID (e.g. bcgeu/navigator-test)")
    parser.add_argument("--url", help="Explicit Chainlit base URL (overrides --space-id)")
    parser.add_argument("--dry-run", "--rehearse", dest="dry_run", action="store_true")
    parser.add_argument("--break-it", action="store_true", help="Run adversarial failure checks")
    parser.add_argument(
        "--tier",
        choices=("1", "2", "all"),
        default="all",
        help="Prompt tier to run: 1 = merge gate (hard classes + core positives), 2 = long tail, all = full suite.",
    )
    parser.add_argument("--only", nargs="+", metavar="ID", help="Run only these prompt ids.")
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--skip-health-check", action="store_true")
    parser.add_argument("--json-report", type=Path)
    parser.add_argument(
        "--cost-per-query-usd",
        default=None,
        help="Estimated inference cost per query in USD for run reporting.",
    )
    args = parser.parse_args(argv)

    raw_cost = args.cost_per_query_usd if args.cost_per_query_usd is not None else (os.environ.get("EVAL_COST_PER_QUERY_USD") or "").strip() or "0.01"
    try:
        cost_per_query_usd = float(raw_cost)
    except ValueError:
        parser.error(f"Invalid cost-per-query USD value: {raw_cost!r}")
    if not math.isfinite(cost_per_query_usd) or cost_per_query_usd < 0:
        parser.error(f"Cost-per-query USD must be finite and >= 0: {raw_cost!r}")

    run_start = time.monotonic()

    if not args.prompts.is_file():
        print(f"Error: Prompt suite not found: {args.prompts}", file=sys.stderr)
        return 1

    corpus = load_corpus_metadata(args.data_dir) if args.data_dir and args.data_dir.is_dir() else None
    suite = load_prompt_suite(args.prompts)
    schema_errors = validate_prompt_suite(suite, corpus=corpus)
    if schema_errors:
        for err in schema_errors:
            print(f"Schema error: {err}", file=sys.stderr)
        return 1

    # Break-it cases reference prompts across tiers, so they always run
    # against the full suite; the tier filter scopes evaluation only.
    full_suite = suite
    expanded = expand_paraphrase_variants(suite["prompts"])
    variant_count = len(expanded) - len(suite["prompts"])
    suite = {**suite, "prompts": expanded}
    if variant_count:
        print(f"[eval-test] Expanded {variant_count} paraphrase variant(s) into tier 2.")
    if args.tier != "all":
        wanted = int(args.tier)
        suite = {**suite, "prompts": [p for p in suite["prompts"] if p["tier"] == wanted]}
        if not suite["prompts"]:
            print(f"Error: No prompts in tier {wanted}.", file=sys.stderr)
            return 1
        print(f"[eval-test] Tier {wanted}: {len(suite['prompts'])} prompts.")

    if args.only:
        unknown = sorted(set(args.only) - {p["id"] for p in suite["prompts"]})
        if unknown:
            print(f"Error: --only names unknown prompt ids: {', '.join(unknown)}", file=sys.stderr)
            return 1
        suite = {**suite, "prompts": [p for p in suite["prompts"] if p["id"] in args.only]}

    if args.dry_run:
        synthetic = build_synthetic_passing_responses()
        results = [
            evaluate_response(p, synthetic.get(p["id"], synthetic.get(p.get("variant_of") or "", "")), corpus=corpus)
            for p in suite["prompts"]
        ]
        elapsed = time.monotonic() - run_start
        class_summary = summarize_class_metrics(suite, results)
        confidence_calibration = summarize_confidence_calibration(results)
        est_cost = len(results) * cost_per_query_usd
        _print_results(
            "dry-run",
            results,
            class_summary=class_summary,
            variant_summary=summarize_variant_results(suite["prompts"], results),
            confidence_calibration=confidence_calibration,
            runtime_seconds=elapsed,
            estimated_cost_usd=est_cost,
        )
        if args.json_report:
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(
                json.dumps(
                    {
                        "mode": "dry-run",
                        "runtime_seconds": round(elapsed, 3),
                        "estimated_cost_usd": round(est_cost, 6),
                        "class_summary": class_summary,
                        "variant_summary": summarize_variant_results(suite["prompts"], results),
                        "confidence_calibration": confidence_calibration,
                        "results": [asdict(r) for r in results],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        failed = [r for r in results if not r.passed]
        if failed:
            return 1

        if args.break_it:
            break_it_errors = run_break_it_suite(full_suite, corpus=corpus)
            if break_it_errors:
                for err in break_it_errors:
                    print(f"Break-it error: {err}", file=sys.stderr)
                return 1
            print(f"[break-it] {len(build_break_it_cases())} adversarial failure cases blocked promotion as expected.")

        return 0

    if args.break_it and not args.url and not args.space_id:
        break_it_errors = run_break_it_suite(full_suite, corpus=corpus)
        if break_it_errors:
            for err in break_it_errors:
                print(f"Break-it error: {err}", file=sys.stderr)
            return 1
        print(f"[break-it] {len(build_break_it_cases())} adversarial failure cases blocked promotion as expected.")
        return 0

    target_url = args.url or (resolve_space_url(args.space_id) if args.space_id else "")
    if not target_url:
        print("Error: Provide --url or --space-id (or use --dry-run).", file=sys.stderr)
        return 1

    if not args.skip_health_check:
        health = check_space_health(target_url)
        print(f"[eval-test] /api/health OK at {target_url}: {health}")

    attempt_counter = [0]
    results = run_live_suite(
        suite,
        base_url=target_url,
        corpus=corpus,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
        attempt_counter=attempt_counter,
    )
    elapsed = time.monotonic() - run_start
    class_summary = summarize_class_metrics(suite, results)
    confidence_calibration = summarize_confidence_calibration(results)
    est_cost = attempt_counter[0] * cost_per_query_usd
    _print_results(
        "eval-test",
        results,
        class_summary=class_summary,
        variant_summary=summarize_variant_results(suite["prompts"], results),
        confidence_calibration=confidence_calibration,
        runtime_seconds=elapsed,
        estimated_cost_usd=est_cost,
    )

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(
            json.dumps(
                {
                    "mode": "live",
                    "url": target_url,
                    "runtime_seconds": round(elapsed, 3),
                    "estimated_cost_usd": round(est_cost, 6),
                    "class_summary": class_summary,
                    "variant_summary": summarize_variant_results(suite["prompts"], results),
                    "confidence_calibration": confidence_calibration,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
