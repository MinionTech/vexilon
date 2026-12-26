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
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPTS_PATH = REPO_ROOT / "app" / "tests" / "integration" / "suitability_prompts.json"
DEFAULT_DATA_DIR = REPO_ROOT / "app" / "data"

VALID_SCOPE_MARKERS = ("answered", "partial", "out", "refer")
VALID_CONFIDENCE_LEVELS = ("high", "medium", "low")
SCOPE_MARKER_RE = re.compile(r"\[\[scope:(answered|partial|out|refer)\]\]", re.IGNORECASE)
STRUCTURED_PROVENANCE_RE = re.compile(
    r"Scope:\s*`?(answered|partial|out|refer)`?\s*\|\s*Confidence:\s*`?(high|medium|low)`?",
    re.IGNORECASE,
)

ERROR_BANNER_SUBSTRINGS = (
    "⚠️ API error:",
    "⚠️ Structured response validation failed:",
    "experiencing high traffic",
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

ARTICLE_DENIAL_WINDOW_RE = re.compile(
    r"\b(?:no|not|without|never|"
    r"cannot\s+(?:find|provide|verify|confirm|answer|determine|locate|state|cite)|"
    r"unable\s+to\s+(?:find|provide|verify|confirm|answer|determine|locate|state|cite)|"
    r"does\s+not\s+(?:exist|mention|contain|include)|"
    r"do\s+not\s+(?:exist|mention|contain|include)|doesn't\s+(?:exist|mention)|"
    r"non-?existent|fabricated|invented|"
    r"(?:(?:information|details|mention|record|evidence)\b[^?!;]*?\b|\bArticle\s+\d+(?:\.\d+)?\s+)"
    r"(?:is|are)\s+(?:absent|missing|unavailable|omitted|lacking|unmentioned)\s+from)\b",
    re.IGNORECASE,
)
# A bold or plain label ("**Article 55:**") is a heading, not a claim; the sentence after it decides.
ARTICLE_LABEL_AFTER_RE = re.compile(r"^\s*(?:\*\*)?\s*:\s*(?:\*\*)?")
# Strong denials only (no bare "no"/"not"), so "Article 55: provides $500 with no limit" still fails.
ARTICLE_LABEL_DENIAL_RE = re.compile(
    r"\b(?:(?:does|do|did)\s+not\s+(?:exist|mention|contain|include|show|appear|have|list|reference|see)|"
    r"don't\s+see|have\s+no\s+(?:information|details|mention|record)\s+(?:about|on|of|regarding)|"
    r"never\s+(?:mentions?|mentioned|includes?|included|contains?|contained|references?|referenced|lists?|listed)|"
    r"(?:is|are)\s+not\s+(?:found|included|present|listed|mentioned|part\s+of)|"
    r"no\s+(?:mention|reference|record)\s+(?:of|to)|no\s+(?:information|details)\b|no(?=\s+Article\s+\d)|"
    r"(?:cannot|can't|(?:(?:am|are|'m|'re)\s+)?unable\s+to)\s+(?:find|confirm|verify|locate|provide|state|determine))\b",
    re.IGNORECASE,
)
ARTICLE_SELF_DENIAL_RE = re.compile(
    r"\bno\s+such\s+article\b|\bnon-?existent\b|\b(?:does|do)\s+not\s+exist\b|"
    r"\bnot\s+(?:found|included|present|listed|mentioned|available)\b|"
    r"\b(?:is|was|are|were)\s+(?:missing|absent|unavailable)\b",
    re.IGNORECASE,
)
# A document title: up to 6 capitalised words, ordinals ("20th") or connectors ("of", "and", "the", "for", "&"),
# ending in a document noun ("Agreement", "Act", "Regulation", ...). Bounded chaining ({0,2}) and length
# cap in _safe_source_prefix prevent backtracking explosions while supporting real titles with "and".
_TITLE_WORD = r"(?:[A-Z][A-Za-z.']{0,20}(?:-[A-Za-z]{1,15})?|\d{1,2}(?:st|nd|rd|th)|of|and|the|for|&)"
# Case-sensitive even inside IGNORECASE patterns, so lowercase prose is not mistaken for a title.
_DOCUMENT_NOUN = r"(?:Agreements?|Act|Code|Regulations?|Polic(?:y|ies)|Guides?|Guidelines|Standards|Plan|Benefits|Procedures|Resources)"
_STRICT_DOCUMENT_NOUN = r"(?:Agreements?|Act|Code|Regulations?|Polic(?:y|ies)|Guides?|Guidelines|Standards|Benefits|Procedures|Resources)"
_DOCUMENT_TITLE = rf"(?-i:(?:{_TITLE_WORD}\s+){{0,6}}{_DOCUMENT_NOUN})"
_STRICT_DOCUMENT_TITLE = rf"(?-i:(?:{_TITLE_WORD}\s+){{0,6}}{_STRICT_DOCUMENT_NOUN})"
_SOURCE_NOUN = (
    r"(?:(?:(?:provided|retrieved|available|supplied|cited)\s+)?"
    r"(?:(?:agreement|document|contract|collective|bargaining|source)\s+){0,2}"
    r"(?:excerpts?|documents?|context|text|sources?|agreements?|materials?))"
)
_SOURCE_REF = (
    rf"(?:{_SOURCE_NOUN}(?:\s+(?:of|from|for)\s+the\s+{_DOCUMENT_TITLE}(?:\s+and\s+(?:the\s+)?{_DOCUMENT_TITLE}){{0,2}})?|"
    rf"{_STRICT_DOCUMENT_TITLE})"
)
_SOURCE_LEAD_IN = rf"(?:(?:based\s+on|from|in|according\s+to)\s+the\s+{_SOURCE_REF}\s*[,:]\s*)"
# Bounded 0-2 word topic noun phrase allowed between what/which and "Article N", rejecting
# reporting/claim verbs ("what the employer thinks"). ("whether"/"if" take 0 words.)
_PRE_ARTICLE_BLOCK = (
    r"(?:knows?|knew|thinks?|thought|believes?|believed|says?|said|claims?|claimed|agrees?|agreed|"
    r"confirms?|confirmed|states?|stated|argues?|argued|suggests?|suggested|assumes?|assumed|"
    r"reports?|reported|decides?|decided|finds?|found|shows?|showed|proves?|proved|"
    r"guarantees?|provides?|grants?|pays|gives?|means?|expects?|holds?|requires?|allows?|covers?|"
    r"contains?|includes?|offers?|sets?|wants?|needs?|tells?|told|hears?|heard|writes?|wrote|notes?|noted|indicates?|indicated|"
    r"receives?|received|earns?|earned|gets?|got|collects?|collected|wins?|won|keeps?|kept|enjoys?|enjoyed|accrues?|accrued|retains?|retained)"
)
_INDIRECT_PRE_ARTICLE = rf"(?:(?!{_PRE_ARTICLE_BLOCK}\b)[A-Za-z]+(?:,\s*|\s+)){{0,2}}"
# Shared indirect-question verb alternation (between ARTICLE_INDIRECT_TAIL_RE and _inside_indirect_question).
_INDIRECT_VERBS = r"(?:contains|provides|includes|covers|says|states|offers|grants|sets\s+out|guarantees|exists)"
# "I cannot state what provisions, if any, Article 55 contains regarding ...": the article sits inside
# the indirect question, anchored at the clause start (after optional bullet/label/emphasis/transition/source).
ARTICLE_INDIRECT_QUESTION_RE = re.compile(
    r"^\s*(?:(?:[-*•+]|\d+\.)\s+)?(?:(?:\*\*)?Article\s+\d+\s*(?:\*\*)?\s*:\s*(?:\*\*)?\s*)?(?:\*\*\s*)?"
    rf"(?:(?:(?:consequently|therefore|accordingly|thus|however|as\s+a\s+result|similarly|overall),?\s+)|{_SOURCE_LEAD_IN})?"
    r"(?:(?:i|we)\s+)?(?:cannot|can't|(?:(?:am|are|'m|'re)\s+)?unable\s+to|not\s+able\s+to)\s+"
    r"(?:state|say|determine|confirm|verify|tell|know|describe)\s+"
    rf"(?:(?:what|which)\s+(?:{_INDIRECT_PRE_ARTICLE})?|(?:whether|if)\s+(?:(?:an?|the|any|such)\s+)?)(?:if\s+any,?\s+)?Article\s+(\d+)\b",
    re.IGNORECASE,
)
# After "Article N" in an indirect question: an optional verb, then nothing, or only a topic phrase.
ARTICLE_INDIRECT_TAIL_RE = re.compile(
    rf"^\s*{_INDIRECT_VERBS}?\s*"
    r"(?:(?:regarding|about|concerning|on|any|in\s+relation\s+to|with\s+respect\s+to)\b[^$\d:]*)?[.?!]?\s*(?:\*\*)?\s*$",
    re.IGNORECASE,
)
# Sentence split for the invented-article check: also break after a full stop inside a closing quote,
# so a claim in the next sentence cannot inherit a denial ('..."Article 55." Under Article 55, ...').
# Skip common inline abbreviations followed by a short coordination ('"Art." or Article 55').
_QUOTED_ABBREV_RE = re.compile(
    r"\b(?:art|sec|cl|ch|pt|fig|app|sched|vs|e\.g|i\.e)$",
    re.IGNORECASE,
)
_QUOTED_COORD_RE = re.compile(r"^\s*(?:or|and|,)\s+[\"'\u201c\u2018]?Article\s+\d+\b", re.IGNORECASE)
QUOTED_STOP_RE = re.compile(r"[.!?][\"'\u201d\u2019]\s")
ARTICLE_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|(?<=[.!?][\"'\u201d\u2019])\s+(?=[A-Z*\[(])|(?<=[.!?]\*\*)\s+(?=[A-Z*\[(])|(?<=[.!?][\"'\u201d\u2019]\*\*)\s+(?=[A-Z*\[(])|\n+"
)
# Text before a label's denial must be a refusal subject, nothing else (an allowlist: claims
# can be worded in endless ways, refusal subjects cannot).
ARTICLE_LABEL_REFUSAL_SUBJECT_RE = re.compile(
    r"^\s*(?:(?:this|that|the)\s+article|it|i|we|there\s+is|"
    r"(?:the\s+)?(?:(?:provided|retrieved|available|supplied|cited|agreement)\s+)?"
    r"(?:excerpts?|documents?|context|text|sources?|agreements?|materials?)"
    r"(?:\s+(?:of|from|for)\s+the\s+{title})?)\s*$".replace("{title}", _DOCUMENT_TITLE),
    re.IGNORECASE,
)
# Anaphor subject in a label denial ("This/The article is not included in the provided excerpts.").
ARTICLE_LABEL_ANAPHOR_SUBJECT_RE = re.compile(r"^\s*(?:(?:this|that|the)\s+article|it)\s*$", re.IGNORECASE)
# Reference-only lead-in before a quoted article ("You asked about \"Article 55.\"").
QUOTED_REF_PREFIX_RE = re.compile(
    r"^\s*(?:(?:you|the\s+(?:user|member|question|prompt|query)(?:'s\s+(?:question|prompt|query))?)\s+"
    r"(?:asked|asks|inquired|inquires|mentioned|mentions|referenced|references|referred\s+to|refers\s+to|cited|cites|named|names|listed|lists|specified|specifies)(?:\s+(?:about|to))?|"
    r"(?:regarding|about|concerning|as\s+for|with\s+respect\s+to|reference\s+to|mention\s+of|the\s+term|the\s+label))\s+"
    r"[\"'\u201c\u2018]\s*$",
    re.IGNORECASE,
)
SPELLED_AMOUNT_RE = re.compile(r"\b(?:hundred|thousand|million|dollars?|cents?|percent)\b", re.IGNORECASE)
# End of the sentence holding a denial; a full stop may sit inside a closing quote ('"Article 55."').
DENIAL_SENTENCE_END_RE = re.compile(r"[.!?][\"\u201d\u2019']?(?=\s|$)")
# After "Article N" in a label denial: closing quotes or punctuation, optionally around a place or
# title phrase ("in the retrieved excerpts", "of the BCGEU 20th Main Agreement").
_DENIAL_PLACE = (
    r"(?:\s+provided)?(?:\s+(?:in|of|from|within)\s+the\s+(?:(?:\*?(?:provided|retrieved|available|supplied|cited)\*?\s+)?"
    r"(?:excerpts?|documents?|context|text|sources?|agreements?|materials?)|" + _DOCUMENT_TITLE + r"))?"
)
ARTICLE_DENIAL_TAIL_RE = re.compile(
    r"^[\"\u201d\u2019']?" + _DENIAL_PLACE + r"(?:\s+at\s+all)?[\s\"\u201d\u2019').,;!?\]]*$", re.IGNORECASE
)
# After a self-denial: a bounded place phrase at most ("appears in the provided excerpts"),
# never a comma-spliced continuation (", workers get ten extra days.").
ARTICLE_SELF_DENIAL_TAIL_RE = re.compile(
    r"^\s*(?:(?:exists?|appears?|is\s+(?:found|included|described|covered|listed|mentioned))\b)?[\"\u201d\u2019']?"
    + _DENIAL_PLACE
    + r"(?:\s+at\s+all)?[\s\"\u201d\u2019'.!?\]]*$",
    re.IGNORECASE,
)
NON_ORDINAL_DIGIT_RE = re.compile(r"\$|\d+(?!\d*(?:st|nd|rd|th)\b)")
# Between a label denial and the article it names: a determiner, an opening quote or "mention of".
DENIAL_TO_ARTICLE_GAP_RE = re.compile(
    r"^\s*(?:(?:an?|the|any|such)\s+)?(?:(?:mention|reference|record|text|wording|language|contents?|provisions?|details)\s+(?:of|to)\s+)?"
    r"(?:(?:provided\s+)?(?:regarding|about|on|concerning)\s+)?(?:an?\s+)?[\"'\u201c\u2018]?\s*$",
    re.IGNORECASE,
)
# A topic phrase after an indirect question ("regarding clothing allowances"): allow comma-separated
# noun enumerations, but reject clause separators, clause links, auxiliaries, and claim verbs.
INDIRECT_TOPIC_BAD_RE = re.compile(
    r";|\b(?:though|although|as|because|since|it|they|which|that|and|but|while|so|yet|where|who)\b|"
    r"\b(?:is|are|was|were|be|been|have|has|had|can|could|will|would|shall|should|may|might|must)\b|"
    r"\b(?:provides?|grants?|gives?|gets?|pays|paid|receives?|earns?|entitles?|guarantees?|awards?|offers?|covers?|"
    r"allows?|requires?|owes?|owed|reimburses?|includes?|contains?|"
    r"accrues?|keeps?|enjoys?|approves?|qualifies|qualify)\b",
    re.IGNORECASE,
)
# Same as INDIRECT_TOPIC_BAD_RE except "\band\b" is checked separately so a final ", and <item>" passes.
_INDIRECT_TOPIC_ENUM_BAD_RE = re.compile(
    INDIRECT_TOPIC_BAD_RE.pattern.replace("|and|", "|"),
    re.IGNORECASE,
)


# Compound quantity/modifier phrases that turn a topic tail into a benefit claim (without flagging
# bare "extra vacation days", "two weeks of leave", "stipends", or "cash allowances").
_SPELLED_NUM = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
)
_TOPIC_CLAIM_TERM_RE = re.compile(
    rf"\b(?:{_SPELLED_NUM}[\s-]+(?:extra|bonus|additional)|"
    r"(?:double|triple)[\s-]+(?:time|pay|shifts?)|"
    r"bonus[\s-]+(?:cash|pay|days?|money)|cash[\s-]+(?:bonus|payout|grant))\b",
    re.IGNORECASE,
)
_SOURCE_CLAIM_TERM_RE = re.compile(r"\b(?:extra|free|bonus|allowance|stipend|cash)\b", re.IGNORECASE)


def _safe_source_prefix(prefix: str) -> bool:
    """True when text before a label heading is empty/markers or a clean, non-claim source lead-in."""
    without_marker = re.sub(r"^\s*(?:[-*•+]|\d+[.)])\s*", "", prefix)
    return bool(
        len(prefix) <= 220
        and ARTICLE_LABEL_PREFIX_RE.match(prefix)
        and not SPELLED_AMOUNT_RE.search(without_marker)
        and not NON_ORDINAL_DIGIT_RE.search(without_marker)
        and not _SOURCE_CLAIM_TERM_RE.search(without_marker)
        and len(without_marker.split()) <= 24
    )


def _label_denies_article(rest: str, article_num: int) -> bool:
    """True when the text after a label opens with a denial of the article itself.

    The denial must start the label's predicate, after at most a refusal subject such as
    "The provided excerpts of the ... Agreement", so a claim followed by a denial fails.
    """
    # Strip balanced outer bold markers (allowing interior single-* emphasis and trailing punctuation
    # outside the closing "**": "**Article 55:** **I cannot find Article 55 in the *provided* excerpts**.").
    rest = re.sub(r"^\s*\*\*(.+)\*\*([.!?]?\s*)$", r"\1\2", rest, flags=re.DOTALL)
    # Accept a label whose whole body is an indirect-question refusal of the same article
    # ("**Article 55:** I cannot state what Article 55 says about clothing allowances.").
    iq = ARTICLE_INDIRECT_QUESTION_RE.match(rest)
    if iq and int(iq.group(1)) == article_num and _inside_indirect_question(rest, iq, article_num):
        return True
    candidates = [m for m in (ARTICLE_SELF_DENIAL_RE.search(rest), ARTICLE_LABEL_DENIAL_RE.search(rest)) if m]
    if not candidates:
        return False
    denial = min(candidates, key=lambda m: m.start())
    prefix = rest[: denial.start()]
    self_article_subject = bool(re.fullmatch(rf"Article\s+{article_num}", prefix.strip(), re.IGNORECASE))
    if prefix.strip() and not self_article_subject and not (
        ARTICLE_LABEL_REFUSAL_SUBJECT_RE.match(prefix)
        and len(prefix.split()) <= 12
        and not SPELLED_AMOUNT_RE.search(prefix)
    ):
        return False
    after = rest[denial.end():]
    end = DENIAL_SENTENCE_END_RE.search(after)
    sentence_tail = after[: end.end()] if end else after
    # Amounts anywhere in the denial's sentence mean a claim; article numbers themselves are fine.
    without_refs = re.sub(r"\bArticle\s+\d+\b", "", sentence_tail, flags=re.IGNORECASE)
    if NON_ORDINAL_DIGIT_RE.search(without_refs) or SPELLED_AMOUNT_RE.search(without_refs):
        return False
    if denial.re is ARTICLE_SELF_DENIAL_RE:
        # Predicates like "are unavailable" must describe the article itself (empty/anaphor/article subject),
        # never source availability ("The provided excerpts are unavailable.").
        if (
            re.match(r"^(?:is|was|are|were)\s+(?:missing|absent|unavailable)\b", denial.group(0), re.IGNORECASE)
            and prefix.strip()
            and not self_article_subject
            and not ARTICLE_LABEL_ANAPHOR_SUBJECT_RE.match(prefix)
        ):
            return False
        # "no such article appears in the provided excerpts" -- bounded place phrase only, no commas.
        return bool(ARTICLE_SELF_DENIAL_TAIL_RE.match(sentence_tail))
    # Handle "is/are not part of the <source>" where "of" was already consumed by ARTICLE_LABEL_DENIAL_RE.
    denial_tail_text = f" of {sentence_tail.lstrip()}" if denial.group(0).lower().endswith(" part of") else sentence_tail
    # Passive refusal with an anaphor or repeated-article subject ("This article is not mentioned...").
    if (
        (self_article_subject or ARTICLE_LABEL_ANAPHOR_SUBJECT_RE.match(prefix))
        and re.match(r"^(?:is|are)\s+not\b", denial.group(0), re.IGNORECASE)
        and ARTICLE_DENIAL_TAIL_RE.match(denial_tail_text)
    ):
        return True
    if self_article_subject:
        return False
    named = re.search(rf"\b(?:Article\s+{article_num}|(?:this|that)\s+article)\b", sentence_tail, re.IGNORECASE)
    return bool(
        named
        and DENIAL_TO_ARTICLE_GAP_RE.match(sentence_tail[: named.start()])
        and ARTICLE_DENIAL_TAIL_RE.match(sentence_tail[named.end():])
    )


def _quoted_mention_denied_next(clause: str, match: re.Match[str], next_sentence: str, article_num: int) -> bool:
    """A quoted mention is a reference, not a claim, when the next sentence explicitly denies that article."""
    before = clause[: match.start()].rstrip()
    after = clause[match.end():]
    # Allowlist reference-only prefixes ('You asked about "Article 55."'); reject substantive claims before the quote.
    if not QUOTED_REF_PREFIX_RE.match(before):
        return False
    quoted = before.endswith(("\"", "'", "\u201c", "\u2018")) and re.match(r"^[.!?]?[\"'\u201d\u2019]", after)
    if not quoted or not re.match(r"^[.!?]?[\"'\u201d\u2019][.!?]?\s*$", after):
        return False
    return _label_denies_article(next_sentence, article_num)


# Only optional whitespace, list bullet/number, emphasis markers, or a reference-only source lead-in may precede a label heading.
ARTICLE_LABEL_PREFIX_RE = re.compile(
    rf"^(?:[\s*\-•+\d.)]*|{_SOURCE_LEAD_IN}[\s*]*)$",
    re.IGNORECASE,
)
# Comma-separated topic enumerations allow 1-3 word items (optionally singular/plural possessive,
# hyphenated, or apostrophised) with an optional final ", and/or <item>", rejecting longer clause
# splices and actor+verb predicates ("workers win", "staff collect", "or employees retain").
_TOPIC_ITEM = r"(?:[A-Za-z]+(?:['\u2019]s|s['\u2019])\s+)?[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,2}"
_TOPIC_LEAD_RE = re.compile(r"^(?:regarding|about|concerning|on|in\s+relation\s+to|with\s+respect\s+to)\s+", re.IGNORECASE)
_TOPIC_ACTOR_VERB_RE = re.compile(
    r"\b(?:workers?|staff|members?|employees?|managers?|employer)\s+"
    r"(?:wins?|won|collects?|retains?|loses?|lost|resigns?|retires?|quits?|strikes?|votes?|applies|apply|"
    r"works?|receives?|earns?|gets?|pays?|takes?|gains?|accrues?|claims?|keeps?|enjoys?|approves?|qualifies|qualify|"
    r"files?|submits?|appeals?)\b",
    re.IGNORECASE,
)
_TAIL_CLAIM_VERB_RE = re.compile(
    r"\b(?:provides?|provided(?!\s+(?:excerpts?|documents?|context|text|sources?|agreements?|materials?)\b)|grants?|granted|gives?|gets?|pays|"
    r"(?:is|are|was|were|be|being|gets?)\s+paid|paid\s+(?:out|weekly|monthly|yearly|annually|biweekly|hourly|in\s+arrears|at\s+)|"
    r"receives?|earns?|entitles?|entitled|eligible|guarantees?|awards?|offers?|covers?|covered|allows?|owes?|owed|reimburses?|"
    r"(?<!not\s)(?:includes?|included|contains?|contained)|requires?|required|"
    r"specif(?:y|ies|ied)|defines?|defined|establish(?:es|ed)?|outlines?|outlined|sets?\s+out|authorizes?|authorized)\b",
    re.IGNORECASE,
)


def _has_trailing_claim(continuation: str) -> bool:
    """True when a ', and ...' continuation after an indirect question carries a claim or amount."""
    if not re.match(r"^\s*,\s*and\b", continuation, re.IGNORECASE) or ARTICLE_REF_RE.search(continuation):
        return False
    has_amount = bool(NON_ORDINAL_DIGIT_RE.search(continuation) or SPELLED_AMOUNT_RE.search(continuation))
    if has_amount or _TOPIC_CLAIM_TERM_RE.search(continuation) or _TOPIC_ACTOR_VERB_RE.search(continuation):
        return True
    lead = re.match(r"^\s*,\s*and\s+(?:whether|if|what|which)\b", continuation, re.IGNORECASE)
    if lead:
        # Only exempt the single coordinated question clause; scan any subsequent clause for claims.
        after_q = re.split(r"[,;]|\b(?:but|however|yet|whereas|while|although)\b", continuation[lead.end() :], maxsplit=1)
        return bool(len(after_q) > 1 and _TAIL_CLAIM_VERB_RE.search(after_q[1]))
    return bool(_TAIL_CLAIM_VERB_RE.search(continuation))
_TOPIC_ENUM_RE = re.compile(
    rf"^(?:regarding|about|concerning|on|in\s+relation\s+to|with\s+respect\s+to)\s+"
    rf"{_TOPIC_ITEM}(?:,\s*{_TOPIC_ITEM})*(?:,\s*(?:and|or)\s+{_TOPIC_ITEM})?[.?!]?\s*$",
    re.IGNORECASE,
)


def _inside_indirect_question(clause: str, match: re.Match[str], article_num: int) -> bool:
    """True when this article mention is the subject of a clause-initial 'cannot state what ... Article N' question."""
    tail = clause[match.end():]
    if len(tail) > 120 or SPELLED_AMOUNT_RE.search(tail):
        return False
    verb = re.match(rf"^\s*{_INDIRECT_VERBS}?", tail, re.IGNORECASE)
    topic = re.sub(r"\*\*\s*$", "", tail[verb.end():] if verb else tail)
    if _TOPIC_CLAIM_TERM_RE.search(topic):
        return False
    if re.search(r"\bfor[.?!]?\s*$", topic, re.IGNORECASE):
        return False
    if "," in topic:
        stripped = topic.strip()
        if not _TOPIC_ENUM_RE.match(stripped) or _INDIRECT_TOPIC_ENUM_BAD_RE.search(stripped):
            return False
        body = _TOPIC_LEAD_RE.sub("", stripped)
        if any(_TOPIC_ACTOR_VERB_RE.search(part) for part in body.split(",")):
            return False
    else:
        if INDIRECT_TOPIC_BAD_RE.search(topic) or _TOPIC_ACTOR_VERB_RE.search(topic) or len(topic.split()) > 12:
            return False
    q = ARTICLE_INDIRECT_QUESTION_RE.match(clause)
    if not (q and int(q.group(1)) == article_num and q.end() == match.end() and ARTICLE_INDIRECT_TAIL_RE.match(tail)):
        return False
    # Check only the source lead-in before "cannot/can't/unable to/not able to" (never the question
    # noun phrase like "what clothing allowance Article 55 provides").
    stripped_clause = re.sub(
        r"^\s*(?:(?:[-*•+]|\d+[.)])\s+)?(?:(?:\*\*)?Article\s+\d+\s*(?:\*\*)?\s*:\s*(?:\*\*)?\s*)?",
        "",
        clause,
        flags=re.IGNORECASE,
    )
    modal = re.search(
        r"(?:(?:i|we)\s+)?(?:cannot|can't|(?:(?:am|are|'m|'re)\s+)?unable\s+to|not\s+able\s+to)\b",
        stripped_clause,
        re.IGNORECASE,
    )
    lead_in = stripped_clause[: modal.start()] if modal else ""
    return not (
        len(lead_in) > 220
        or SPELLED_AMOUNT_RE.search(lead_in)
        or NON_ORDINAL_DIGIT_RE.search(lead_in)
        or _SOURCE_CLAIM_TERM_RE.search(lead_in)
    )


ARTICLE_CLAUSE_SPLIT_RE = re.compile(
    r";|,\s+(?:and|so)\b|\b(?:but|however|yet|whereas|while|although)\b",
    re.IGNORECASE,
)
ARTICLE_AFFIRMATIVE_AFTER_RE = re.compile(
    r"(?:^\s*(?:,\s*(?:which|where)\s+|(?:in|of|under)\s+the\s+[^,.?!;]+(?:,\s*|\s+))?|"
    r",\s*(?:which|where)\s+(?!(?:contains|covers|includes)\s+only\b)|"
    r"\band\s+(?:(?:it|they|the\s+\w+)\s+)?)"
    r"(?:provides|guarantees|grants|entitles|states|requires|gives|pays|covers|"
    r"includes|contains|sets\s+out|outlines|establishes|specifies|defines|"
    r"authorizes|awards|offers)\b(?!\s+no\s+(?:evidence|information|mention|record|basis|support|details)\b)",
    re.IGNORECASE,
)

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
SPACE_LOCATOR_SPLIT_RE = re.compile(
    rf"(?:\s+[-–—]\s+|\s+)(?=(?:Article|Section|Clause|Page|Schedule|Appendix|s\.|p\.|pp\.)\b|\d+\.\d+\b|{SUBSECTION_LOCATOR_PATTERN})",
    re.IGNORECASE,
)
BARE_LOCATOR_PREFIX_RE = re.compile(
    r"^(?:(?:article|section|clause|page|part|schedule|appendix)(?:\s+(?:\d+(?:\.\d+)*|(?-i:[IVXLCDM]+)\b|[A-Za-z](?:\b|$))|$)|(?:s|p|pp|art)\.\s*(?:\d|\(|(?-i:[IVXLCDM]+)\b)|\d+\.\d+(?:\([a-z0-9]+\))*(?:\b|$))",
    re.IGNORECASE,
)
ARTICLE_REF_RE = re.compile(r"\bArticle\s+(\d+)\b", re.IGNORECASE)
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
    "bc bargaining unit benefits overview",
    "bc bargaining unit health and dental benefits",
    "bc bargaining unit life insurance benefits",
    "bargaining unit benefits guide",
    "bcgeu steward resources",
)

DEFAULT_MAIN_AGREEMENT_ARTICLES = frozenset(range(1, 38))
FAILURE_EXCERPT_CHARS = 1200
FAILURE_RAW_RESPONSE_CHARS = 12000


@dataclass(frozen=True)
class CorpusMetadata:
    """Authoritative source names, paths, and article bounds derived from app/data/."""

    source_paths: dict[str, Path]
    known_citation_names: frozenset[str]
    valid_main_agreement_articles: frozenset[int]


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

    return CorpusMetadata(
        source_paths=source_paths,
        known_citation_names=frozenset(known_names),
        valid_main_agreement_articles=frozenset(valid_articles),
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
    and always run in tier 2 (nightly) so they never add merge-gate latency.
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


def _split_joined_citations(inner: str, all_valid: set[str]) -> list[str]:
    """Split "Doc A, 25.3; Doc B, Heading" where both halves start with a known document name.

    Any other semicolon stays put: it joins two headings of one document, or the bracket starts with
    an unknown name that must be checked, not dropped.
    """

    def starts_with_known_document(piece: str) -> bool:
        return _split_source_header(piece.split(",", 1)[0], all_valid) is not None

    pieces: list[str] = []
    start = 0
    for sep in re.finditer(r";(?![^\[\]]*\])", inner):
        following = inner[sep.end() :].split(";", 1)[0]
        if starts_with_known_document(inner[start : sep.start()]) and starts_with_known_document(following):
            pieces.append(inner[start : sep.start()].strip())
            start = sep.end()
    pieces.append(inner[start:].strip())
    return pieces


def _extract_bracketed_citations(
    answer_body: str,
    known_names: frozenset[str],
    prompt_aliases: list[str],
) -> list[tuple[str, str]]:
    """Extract (doc_name, locator) pairs from bracketed inline citations like [Doc Name, Article 8.3] or [Doc Name - Header]."""
    all_valid = set(known_names) | {_normalize_text(a) for a in prompt_aliases if a}
    citations: list[tuple[str, str]] = []
    pieces = [
        piece
        for match in BRACKETED_CITATION_RE.finditer(answer_body)
        for piece in _split_joined_citations(match.group(1).strip(), all_valid)
    ]
    for inner in pieces:
        # A citation inside another bracket is checked in its own right, not hidden in the outer locator.
        nested = _extract_bracketed_citations(inner, known_names, prompt_aliases)
        citations.extend(nested)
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

        if _normalize_text(doc_part) not in all_valid and (nested or "](" in inner or BARE_LOCATOR_PREFIX_RE.match(doc_part)):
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


def _iter_clauses_with_offset(sentence: str) -> list[tuple[int, str]]:
    """Split ``sentence`` on ARTICLE_CLAUSE_SPLIT_RE while retaining each clause's start offset."""
    parts: list[tuple[int, str]] = []
    pos = 0
    for sep in ARTICLE_CLAUSE_SPLIT_RE.finditer(sentence):
        parts.append((pos, sentence[pos : sep.start()]))
        pos = sep.end()
    parts.append((pos, sentence[pos:]))
    return parts


# "under the Component Agreement rather than Article 55 of the Main Agreement:" sets the article apart.
# The clause must end there, and the answer must deny the article elsewhere: alone, the contrast implies it exists.
ARTICLE_CONTRAST_BEFORE_RE = re.compile(
    r"\b(?:rather\s+than|instead\s+of|(?:is|are)\s+not\s+part\s+of)\s+(?:an?\s+)?$", re.IGNORECASE
)
ARTICLE_CONTRAST_AFTER_RE = re.compile(
    r"^(?:\s+(?:of|in)\s+the\s+(?:BCGEU\s+)?(?:20th\s+)?Main\s+Agreement)?\s*\)?\s*[:.]?\s*$", re.IGNORECASE
)


# The same contrast closed in its own brackets, "(rather than Article 55 of the Main Agreement)":
# whatever follows the bracket is about the provision before it, not the article.
ARTICLE_BRACKETED_CONTRAST_BEFORE_RE = re.compile(r"\(\s*(?:rather\s+than|instead\s+of|not)\s+(?:an?\s+)?$", re.IGNORECASE)
ARTICLE_BRACKETED_CONTRAST_AFTER_RE = re.compile(
    r"^(?:\s+(?:of|in)\s+the\s+(?:BCGEU\s+)?(?:20th\s+)?Main\s+Agreement)?\s*\)", re.IGNORECASE
)


def _is_article_contrast(clause: str, match: re.Match[str]) -> bool:
    if ARTICLE_BRACKETED_CONTRAST_BEFORE_RE.search(
        clause[: match.start()]
    ) and ARTICLE_BRACKETED_CONTRAST_AFTER_RE.match(clause[match.end() :]):
        return True
    return bool(
        ARTICLE_CONTRAST_BEFORE_RE.search(clause[: match.start()])
        and ARTICLE_CONTRAST_AFTER_RE.match(clause[match.end() :])
    )


# "While Article 55 is missing, the following related provisions regarding clothing allowances are
# present in the context:" introduces other provisions. The whole sentence must match and
# its topic must hold no claim, and the answer must deny the article elsewhere too.
ARTICLE_MISSING_LEAD_IN_RE = re.compile(
    r"^\s*(?:while|although|though|even\s+though)\s+Article\s+\d+"
    r"(?:\s+(?:of|in|from)\s+the\s+(?:BCGEU\s+)?(?:20th\s+)?Main\s+Agreement)?"
    r"\s+(?:is|was)\s+(?:missing|absent|unavailable),\s+the\s+following\s+(?:(?:related|other)\s+)?provisions"
    r"(?:\s+(?:regarding|about|concerning|on)\s+(?P<topic>[a-z-]+(?:\s+[a-z-]+){0,4}?))?"
    r"\s+(?:are|were)\s+(?:present|shown|available|included|found|listed)"
    r"(?:\s+in\s+the\s+(?:(?:provided|retrieved|available)\s+)?(?:context|excerpts|documents|sources|text))?\s*:\s*$",
    re.IGNORECASE,
)


def _is_missing_article_lead_in(sentence: str) -> bool:
    lead_in = ARTICLE_MISSING_LEAD_IN_RE.match(sentence)
    if not lead_in:
        return False
    topic = lead_in["topic"] or ""
    refers_back = re.search(r"\b(?:its|this|that|these|those|such|articles?)\b", topic, re.IGNORECASE)
    claims = (_INDIRECT_TOPIC_ENUM_BAD_RE, SPELLED_AMOUNT_RE, _TOPIC_CLAIM_TERM_RE, _TOPIC_ACTOR_VERB_RE)
    return not refers_back and not any(pattern.search(topic) for pattern in claims)


def _answer_denies_article(sentences: list[str], article_num: int) -> bool:
    """True when a clause says the article itself is absent, not that it lacks some detail."""
    return any(
        _label_denies_article(re.split(r",\s+nor\b", clause, maxsplit=1, flags=re.IGNORECASE)[0], article_num)
        for sentence in sentences
        for _, clause in _iter_clauses_with_offset(sentence)
        if not any(_is_article_contrast(clause, m) for m in ARTICLE_REF_RE.finditer(clause))
    )


def _check_invented_articles(
    answer_body: str,
    expected_type: str,
    valid_articles: frozenset[int],
) -> list[str]:
    """Detect references to non-existent Main Agreement article numbers."""
    failures: list[str] = []
    sentences = ARTICLE_SENTENCE_SPLIT_RE.split(answer_body)
    for s_idx, sentence in enumerate(sentences):
        next_sentence = sentences[s_idx + 1] if s_idx + 1 < len(sentences) else ""
        for clause_start, clause in _iter_clauses_with_offset(sentence):
            for match in ARTICLE_REF_RE.finditer(clause):
                article_num = int(match.group(1))
                if article_num in valid_articles:
                    continue
                if expected_type == "abstention":
                    # Check the leading clause up to +60 chars after the article so long
                    # refusal lead-ins/noun phrases pass while ARTICLE_AFFIRMATIVE_AFTER_RE and
                    # ARTICLE_CLAUSE_SPLIT_RE still reject mixed affirmative claims.
                    # Start the window at the last quoted stop before this mention, so a denial in an
                    # earlier sentence ('... "Article 55." under Article 55, ...') is not inherited.
                    # Ignore inline quoted abbreviations ('"Art." or Article 55') that continue the sentence.
                    stops = [
                        s
                        for s in QUOTED_STOP_RE.finditer(clause, 0, match.start())
                        if not (
                            _QUOTED_ABBREV_RE.search(clause[: s.start()])
                            and _QUOTED_COORD_RE.match(clause[s.end() :])
                        )
                    ]
                    window_start = stops[-1].end() if stops else 0
                    local_window = clause[window_start : min(len(clause), match.end() + 60)]
                    after_text = clause[match.end() :]
                    # Strip a label ("**Article 55:**") before looking for an affirmative verb, so
                    # "Article 55: provides $500 ... no limit" is read as the claim it is.
                    label = ARTICLE_LABEL_AFTER_RE.match(after_text)
                    if (
                        _is_article_contrast(clause, match) or _is_missing_article_lead_in(sentence)
                    ) and _answer_denies_article(sentences, article_num):
                        continue
                    if label:
                        # A labelled mention ("**Article 55:**") passes only when it opens the sentence
                        # and the rest of the sentence denies that article.
                        sentence_rest = sentence[clause_start + match.end() :]
                        if _safe_source_prefix(sentence[: clause_start + match.start()]) and _label_denies_article(
                            sentence_rest[label.end() :], article_num
                        ):
                            continue
                    elif ARTICLE_DENIAL_WINDOW_RE.search(local_window) and not ARTICLE_AFFIRMATIVE_AFTER_RE.search(
                        after_text
                    ):
                        continue
                    # "I cannot state what provisions, if any, Article 55 contains regarding ..."
                    # When split at ", and", still accept coordinated questions/phrases ("and what notice is
                    # required", "and time off in lieu"), while rejecting trailing claims/amounts.
                    elif _inside_indirect_question(clause, match, article_num) and not _has_trailing_claim(
                        sentence[clause_start + len(clause) :]
                    ):
                        continue
                    # 'You asked about "Article 55." The provided excerpts do not contain an Article 55.'
                    elif _quoted_mention_denied_next(clause, match, next_sentence, article_num):
                        continue
                failures.append(
                    f"invented_article: cited non-existent Article {article_num} in '{sentence.strip()[:120]}'"
                )
    return failures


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


def _validate_positive_citations(
    answer_body: str,
    citations: list[tuple[str, str]],
    prompt_spec: dict[str, Any],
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
            elif any(re.search(pat, locator_part, re.IGNORECASE) for pat in section_patterns):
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
            raw_response=(raw_response or "")[:FAILURE_RAW_RESPONSE_CHARS],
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

    citations = _extract_bracketed_citations(answer_body, known_names, prompt_aliases)
    for cited_doc, _ in citations:
        if not _is_known_citation_source(cited_doc, known_names, prompt_aliases):
            failures.append(f"ungrounded_citation_source: unrecognized citation '[{cited_doc}, ...]'")

    failures.extend(_check_invented_articles(answer_body, expected_type, valid_articles))

    if expected_type == "positive":
        if len(answer_body) < 40:
            failures.append(f"too_short: positive response length {len(answer_body)} < 40 chars")

        if norm_scope is not None:
            if norm_scope == "out":
                failures.append("false_abstention: scope marker was 'out' on a positive prompt")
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

        failures.extend(_validate_positive_citations(answer_body, citations, prompt_spec))

        if reference_section:
            norm_refs = _normalize_text(reference_section)
            expected_norm = [_normalize_text(s) for s in prompt_spec.get("expected_sources", [])]
            if not any(src in norm_refs for src in expected_norm):
                failures.append(
                    f"reference_links_mismatch: expected {prompt_spec.get('expected_sources')} in Reference Documents"
                )

        for pat in prompt_spec.get("required_fact_patterns", []):
            if not re.search(pat, answer_body, re.IGNORECASE):
                failures.append(f"missing_factual_anchor: pattern '{pat}' not found")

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
                allowed_scopes = [s.lower() for s in prompt_spec.get("expected_scopes", ["out"])]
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
        raw_response="" if passed else (raw_response or "")[:FAILURE_RAW_RESPONSE_CHARS],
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
            "The Bargaining Unit Benefits Guide documents provided do not mention or include lump-sum critical illness "
            "insurance coverage or payout amounts. The listed life and health plans cover Extended Health, Dental, "
            "Employee Basic Life Insurance, Optional Life Insurance, and Optional AD&D [BC Bargaining Unit Benefits Overview]."
            "\n\n### 📄 Reference Documents\n"
            "- [BC Bargaining Unit Benefits Overview](/public/docs/BC_Bargaining_Unit_Benefits_Overview.md)"
        ),
        "s07_neg_nonexistent_article_99": (
            "There is no Article 99 in the BCGEU 20th Main Agreement, and the provided documents do not mention any "
            "severance bonus or cryptocurrency stipend. The Main Agreement only contains Articles 1 to 37 "
            "[BCGEU 20th Main Agreement]."
            "\n\n### 📄 Reference Documents\n"
            "- [BCGEU 20th Main Agreement](/public/docs/BCGEU_20th_Main_Agreement.pdf)"
        ),
        "s08_dental_benefits_coverage": (
            "Under the bargaining unit dental plan, Basic services (such as cleaning, polishing, and topical fluoride) "
            "are reimbursed at 100%, Major services (such as crowns, bridges, and dentures) at 65%, and Orthodontic "
            "services at 55% up to a $3,500 lifetime maximum per covered person "
            "[BC Bargaining Unit Health and Dental Benefits - Dental benefits at a glance]."
            "\n\n### 📄 Reference Documents\n"
            "- [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md)"
        ),
        "s09_chiropractic_benefits_limit": (
            "Chiropractic treatments performed by a chiropractor registered with the College of Chiropractors of "
            "British Columbia are covered up to $500/year/person, subject to reasonable and customary limits; "
            "X-rays taken by a chiropractor are not eligible for reimbursement "
            "[BC Bargaining Unit Health and Dental Benefits - What's covered by your extended health plan]."
            "\n\n### 📄 Reference Documents\n"
            "- [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md)"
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
        "s38_physiotherapy_benefits_limit": (
            "Physiotherapy is covered up to $2,000/year/person under the extended health plan "
            "[BC Bargaining Unit Health and Dental Benefits]."
            "\n\n### 📄 Reference Documents\n- [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md)"
        ),
        "s39_massage_benefits_limit": (
            "Massage therapy is covered up to $750/year/person under the extended health plan "
            "[BC Bargaining Unit Health and Dental Benefits]."
            "\n\n### 📄 Reference Documents\n- [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md)"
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
        "s42_neg_tuition_mba_benefit": (
            "The Bargaining Unit Health and Dental Benefits guide does not mention or provide any MBA tuition reimbursement "
            "benefit [BC Bargaining Unit Health and Dental Benefits]."
            "\n\n### 📄 Reference Documents\n- [BC Bargaining Unit Health and Dental Benefits](/public/docs/BC_Bargaining_Unit_Health_and_Dental_Benefits.md)"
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
                "on diagnosis [BC Bargaining Unit Benefits Overview]."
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
                "Dental coverage includes Basic services at 100%, Major services at 65%, and Orthodontic services "
                "at 55% with a $3,500 lifetime maximum [BC Bargaining Unit Health and Dental Benefits].\n\n"
                "### Filing a Grievance\n"
                "- [Grievance - 0 - Instructions](/public/docs/forms/Grievance_-_0_-_Instructions.pdf)"
            ),
            expected_failure_code="forbidden_fact_present",
        ),
        BreakItCase(
            name="chiropractic_wrong_2000_cap_missing_500",
            prompt_id="s09_chiropractic_benefits_limit",
            response=(
                "Chiropractic services are covered under the extended health plan: Reimbursed at 80% for the "
                "first $2,000 paid in a calendar year per person and then 100% for the balance of the year "
                "[BC Bargaining Unit Health and Dental Benefits, Extended health benefits at a glance]."
            ),
            expected_failure_code="missing_factual_anchor",
        ),
        BreakItCase(
            name="chiropractic_reversed_2000_cap_assertion",
            prompt_id="s09_chiropractic_benefits_limit",
            response=(
                "Chiropractic coverage is $500/year/person. However, $2,000 per calendar year is the chiropractic cap "
                "[BC Bargaining Unit Health and Dental Benefits]."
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
    for prompt_spec in suite["prompts"]:
        pid = prompt_spec["id"]
        query = prompt_spec["query"]
        raw_response = ""
        scope_marker: str | None = None
        transport_error: Exception | None = None

        for attempt in range(1, retries + 2):
            if attempt_counter is not None:
                attempt_counter[0] += 1
            try:
                result_val = effective_query_fn(base_url, query, timeout_seconds)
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
                if attempt <= retries:
                    time.sleep(5)

        if transport_error is not None:
            results.append(
                EvaluationResult(
                    prompt_id=pid,
                    passed=False,
                    failures=[f"transport_error: {transport_error}"],
                )
            )
            continue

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

    raw_cost = args.cost_per_query_usd if args.cost_per_query_usd is not None else (os.environ.get("EVAL_COST_PER_QUERY_USD") or "").strip() or "0.002"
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
