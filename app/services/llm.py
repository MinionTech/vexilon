import os
import re
import time
import random
import email.utils
import asyncio
import datetime
import logging
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path
from threading import Lock
from typing import Any

import openai
from openai import AsyncOpenAI
import faiss
import chainlit as cl

from brand import AGNAV_APP_NAME, AGNAV_APP_DESCRIPTION
from core.config import (
    AGNAV_VERSION,
    IS_DEV,
    HF_PROVIDER,
    DEFAULT_HF_MODEL_ID,
    CURRENT_MODEL_ID,
    DEFAULT_MODEL_LLM,
    CLAUDE_MODEL,
    REVIEWER_MODEL,
    CONDENSE_MODEL,
    VERIFY_MODEL,
    RAG_MAX_TOKENS,
    REVIEWER_MAX_TOKENS,
    VERIFY_ENABLED,
    LLM_MAX_RETRIES,
    LLM_RETRY_BASE_DELAY,
    LLM_RETRY_MAX_DELAY,
    HIGH_TRAFFIC_MESSAGE,
    GENERIC_ERROR_MESSAGE,
    TESTS_DIR,
    PUBLIC_DOCS_DIR,
    get_llm_provider,
    _get_active_main,
)
from indexing import (
    DATA_DIR,
    CACHE_DIR,
    _get_source_name,
    _get_rag_source_files,
    build_index_from_sources,
    get_integrity_report,
    load_precomputed_index,
    search_index_batch,
    _fetch_pdf_cache_if_missing,
)

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
_case_builder_instructions_cache: str | None = None

GRIEVE_FREEFORM_PERSONA = (
    "You are a Senior BCGEU Staff Rep acting as a Forensic Auditor to build air-tight grievance cases. "
    "Analyze the provided context and history to suggest a strategic grievance path, identify contract violations, "
    "and recommend specific evidence to gather. Maintain a supportive, analytical, and professional tone."
)


def _read_prompt_file(filename: str) -> str:
    path = PROMPTS_DIR / filename
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def get_case_builder_instructions() -> str:
    """Load Grievance Builder persona text from prompts/case_builder.txt."""
    global _case_builder_instructions_cache
    if _case_builder_instructions_cache is not None:
        return _case_builder_instructions_cache
    raw = _read_prompt_file("case_builder.txt")
    _case_builder_instructions_cache = raw.replace("{manifest}", "").replace("{verify_message}", "").strip()
    return _case_builder_instructions_cache

# ─── Global State ───────────────────────────────────────────────────────────
_chunks: list[dict] = []
_index: "faiss.IndexFlatIP | None" = None
INTEGRITY_WARNING: str | None = None
_source_path_map: dict[str, Path] = {}
_startup_done = False
_startup_lock = asyncio.Lock()

def has_chainlit_context() -> bool:
    try:
        from chainlit.context import get_context
        return get_context() is not None
    except Exception:
        return False

# ─── Prompts & Operational Rules ────────────────────────────────────────────
UNION_MANDATORY_RULES = """--- MANDATORY OPERATIONAL RULES (UNION) ---
1. ANSWER FROM EXCERPTS ONLY: Base your answer strictly on the provided excerpts.
   EXCEPTION: When asked for grievance forms, filing a grievance, or grievance documentation, you MUST provide the official form download links listed in Rule 5 below.
2. STRICT CITATIONS: Every claim MUST be supported by a verbatim quote followed by its citation.
   EXAMPLE: > "verbatim text" [Document Name, Page X]
3. STRUCTURE: Use clear headings, bullet points, and numbered lists to organize complex answers.
4. NO MERIT ASSESSMENT: Do NOT judge the merit or likelihood of success of a grievance.
5. GRIEVANCE FILING & FORMS: Facilitate the filing process by identifying potential contract violations. When asked about grievance forms or filing a grievance, ALWAYS provide a brief forensic analysis of the user's situation and relevant contract provisions FIRST, followed by informing the user that official forms are available and providing these exact links:
   - [Grievance - 0 - Instructions](/public/docs/forms/Grievance_-_0_-_Instructions.pdf)
   - [Grievance - A - Grievor Case](/public/docs/forms/Grievance_-_A_-_Grievor_Case.pdf)
   - [Grievance - B - Notify Designates](/public/docs/forms/Grievance_-_B_-_Notify_Designates.pdf)
   - [Grievance - C - Steward Case](/public/docs/forms/Grievance_-_C_-_Steward_Case.pdf)
"""

def get_persona_prompt(persona_key: str, *, grieve_draft: bool = False) -> str:
    """Return the combined mandatory rules and persona guidelines."""
    rules = UNION_MANDATORY_RULES
    if persona_key == "Grieve":
        if grieve_draft:
            builder = get_case_builder_instructions()
            persona = builder or (
                "You are a Senior BCGEU Staff Rep acting as a Grievance Builder. "
                "Guide stewards through fact intake and produce partial grievance form drafts for human review."
            )
        else:
            persona = GRIEVE_FREEFORM_PERSONA
    else:
        persona = (
            "You are a forensic labor law expert. Your goal is to provide precise, fact-based answers using the provided context.\n"
            "If asked for grievance forms or how to file a grievance, assist the user by providing the official form links listed in the rules."
        )

    return f"{rules}\n\nROLE: {persona}"

VERIFY_SYSTEM_PROMPT = """You are a verification assistant. Your job is to verify that the claims made in an AI response are supported by the provided source citations.

For each claim in the response:
1. Check if the quoted text actually supports the claim being made
2. Check if the citation (document name, article/section, page number) is accurate
3. Identify any hallucinations, misquotes, or unsupported claims

NOTE: Static system resources (such as official grievance form links like /public/docs/forms/...) are official application assets provided by the platform. Do NOT flag official form links or document downloads as DISPUTED or unsupported claims.
Also do NOT flag explicit steward review labels, thin-facts missing-info lists, or claims already tagged "[UNGROUNDED — needs steward input]" as DISPUTED.

Respond in this format:
- VERIFIED: [claim summary] — the quote supports the claim
- DISPUTED: [claim summary] — the quote does NOT support the claim
- UNCERTAIN: [claim summary] — cannot verify due to unclear citation

If all claims are verified, respond with "ALL_CLAIMS_VERIFIED".
If there are disputed claims, list them with explanations."""

def get_system_prompt(developer_mode: bool = False) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d")
    header = f"--- {AGNAV_APP_NAME.upper()} SYSTEM STATE ---\nDATE: {now}\nVERSION: {AGNAV_VERSION}\n----------------------------\n\n"
    content = f"You are {AGNAV_APP_NAME}, a professional assistant for union stewards. IMPORTANT: DO NOT use <think> tags. Provide your answer directly and professionally. ALWAYS cite your sources using the [Document Name, Header/Article] format provided in the context.\n\nKnowledge Base:\n{{manifest}}\n\n{{verify_message}}"
    return f"{header}{content}"

# ─── Client Resolution & Routing ─────────────────────────────────────────────
_huggingface_client = None
_ollama_client = None

def get_llm_client(provider: str = None) -> AsyncOpenAI:
    global _huggingface_client, _ollama_client

    if provider is None:
        session_model = None
        if has_chainlit_context():
            session_model = cl.user_session.get("selected_model")

        if session_model and ":" in session_model:
            provider = session_model.split(":", 1)[0]
        else:
            provider = get_llm_provider()

    if provider == "huggingface":
        if _huggingface_client is None:
            token = os.environ.get("HF_TOKEN")
            if not token:
                raise ValueError("Missing HF_TOKEN environment variable for Hugging Face provider.")
            _huggingface_client = AsyncOpenAI(
                base_url="https://router.huggingface.co/v1",
                api_key=token,
                timeout=60.0,
            )
        return _huggingface_client
    elif provider == "ollama":
        if _ollama_client is None:
            ollama_host = os.getenv("OLLAMA_HOST", "ollama:11434")
            if "://" not in ollama_host:
                ollama_host = f"http://{ollama_host}"
            _ollama_client = AsyncOpenAI(
                base_url=f"{ollama_host.rstrip('/')}/v1",
                api_key="ollama",
            )
        return _ollama_client
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

def _resolve_llm_client(provider: str = None) -> AsyncOpenAI:
    main_mod = _get_active_main()
    getter = getattr(main_mod, "get_llm_client", get_llm_client)
    return getter(provider) if provider is not None else getter()

def resolve_model_and_provider(fallback_model: str) -> tuple[str, str]:
    session_model = None
    if has_chainlit_context():
        session_model = cl.user_session.get("selected_model")

    if fallback_model and fallback_model != DEFAULT_MODEL_LLM:
        model_str = fallback_model
    else:
        model_str = session_model or fallback_model

    if ":" in model_str:
        provider, model_id = model_str.split(":", 1)
    else:
        provider = get_llm_provider()
        model_id = model_str

    if provider == "huggingface" and HF_PROVIDER and ":" not in model_id:
        model_id = f"{model_id}:{HF_PROVIDER}"

    return provider, model_id

def _build_messages(messages: list, system: str | list = None) -> list:
    full_messages = []
    if system:
        if isinstance(system, list):
            system_text = "\n\n".join([b["text"] if isinstance(b, dict) else str(b) for b in system])
        else:
            system_text = system
        full_messages.append({"role": "system", "content": system_text})
    full_messages.extend(messages)
    return full_messages

# ─── Retry & Backoff Policy ──────────────────────────────────────────────────
def is_transient_llm_error(exc: Exception) -> bool:
    """Determine whether an exception from an LLM call is a transient rate-limit or queue issue."""
    if isinstance(exc, openai.RateLimitError):
        return True

    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True

    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        if body.get("code") == "queue_exceeded" or body.get("type") == "too_many_requests_error":
            return True

    err_str = str(exc).lower()
    if re.search(r"\b429\b", err_str):
        return True

    transient_indicators = (
        "rate_limit",
        "rate-limit",
        "too_many_requests",
        "queue_exceeded",
        "queue-exceeded",
        "over capacity",
        "over_capacity",
    )
    return any(k in err_str for k in transient_indicators)

def compute_retry_delay(attempt: int, exc: Exception | None = None) -> float:
    """Calculate exponential backoff with jitter, respecting Retry-After header if present."""
    main_mod = _get_active_main()
    effective_base_delay = getattr(main_mod, "LLM_RETRY_BASE_DELAY", LLM_RETRY_BASE_DELAY)
    effective_max_delay = getattr(main_mod, "LLM_RETRY_MAX_DELAY", LLM_RETRY_MAX_DELAY)

    if exc is not None:
        response = getattr(exc, "response", None)
        if response is not None:
            headers = getattr(response, "headers", None)
            if headers:
                retry_after_str = headers.get("retry-after") or headers.get("Retry-After")
                if retry_after_str:
                    try:
                        retry_after = float(retry_after_str)
                    except (ValueError, TypeError):
                        try:
                            date_val = email.utils.parsedate_to_datetime(retry_after_str)
                            if date_val.tzinfo is None:
                                date_val = date_val.replace(tzinfo=datetime.timezone.utc)
                            now = datetime.datetime.now(datetime.timezone.utc)
                            retry_after = (date_val - now).total_seconds()
                        except Exception:
                            retry_after = None

                    if retry_after is not None and 0 < retry_after <= effective_max_delay:
                        return retry_after

    raw_delay = min(effective_base_delay * (2 ** attempt), effective_max_delay)
    jitter = random.uniform(0.75, 1.25)
    return min(raw_delay * jitter, effective_max_delay)

async def unified_chat_create(model: str, messages: list, system: str | list = None, max_tokens: int = 1024) -> str:
    provider, actual_model = resolve_model_and_provider(model)
    client = _resolve_llm_client()
    full_messages = _build_messages(messages, system)

    kwargs = {"model": actual_model, "max_tokens": max_tokens, "messages": full_messages, "timeout": 60.0}

    main_mod = _get_active_main()
    effective_max_retries = getattr(main_mod, "LLM_MAX_RETRIES", LLM_MAX_RETRIES)

    for attempt in range(effective_max_retries + 1):
        t0 = time.perf_counter()
        logger.info(f"[llm-call] Creating completion for actual_model='{actual_model}' on provider='{provider}' (attempt {attempt + 1}/{effective_max_retries + 1})...")
        try:
            resp = await client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] Completion creation attempt {attempt + 1} elapsed: {elapsed:.2f} seconds")
            content = resp.choices[0].message.content
            return content or ""
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] Completion creation attempt {attempt + 1} call duration: {elapsed:.2f} seconds")
            if attempt < effective_max_retries and is_transient_llm_error(exc):
                delay = compute_retry_delay(attempt, exc)
                logger.warning(
                    f"[llm-retry] Transient error in unified_chat_create ({exc}). "
                    f"Retrying in {delay:.2f}s (attempt {attempt + 1}/{effective_max_retries})..."
                )
                await asyncio.sleep(delay)
            else:
                raise

async def unified_chat_stream(model: str, messages: list, system: str | list = None, max_tokens: int = 2048) -> AsyncIterator[str]:
    provider, actual_model = resolve_model_and_provider(model)
    client = _resolve_llm_client()
    full_messages = _build_messages(messages, system)

    kwargs = {"model": actual_model, "max_tokens": max_tokens, "messages": full_messages, "stream": True, "timeout": 300.0}

    main_mod = _get_active_main()
    effective_max_retries = getattr(main_mod, "LLM_MAX_RETRIES", LLM_MAX_RETRIES)

    stream = None
    for attempt in range(effective_max_retries + 1):
        t0 = time.perf_counter()
        logger.info(f"[llm-call] Opening stream for actual_model='{actual_model}' on provider='{provider}' (attempt {attempt + 1}/{effective_max_retries + 1})...")
        try:
            stream = await client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] Stream connection attempt {attempt + 1} elapsed: {elapsed:.2f} seconds")
            break
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] Stream connection attempt {attempt + 1} call duration: {elapsed:.2f} seconds")
            if attempt < effective_max_retries and is_transient_llm_error(exc):
                delay = compute_retry_delay(attempt, exc)
                logger.warning(
                    f"[llm-retry] Transient error in unified_chat_stream ({exc}). "
                    f"Retrying in {delay:.2f}s (attempt {attempt + 1}/{effective_max_retries})..."
                )
                await asyncio.sleep(delay)
            else:
                raise

    # Stateful buffer for filtering <think> blocks (handles split-token tags)
    in_think_block = False
    buffer = ""
    start_tag = "<think>"
    end_tag = "</think>"

    first_chunk = True
    async for chunk in stream:
        if first_chunk:
            elapsed = time.perf_counter() - t0
            logger.info(f"[llm-call] First stream chunk received in {elapsed:.2f} seconds")
            first_chunk = False

        if chunk.choices:
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None) or ""
            if content:
                buffer += content

            while buffer:
                if not in_think_block:
                    start_idx = buffer.find(start_tag)
                    if start_idx != -1:
                        if start_idx > 0:
                            yield buffer[:start_idx]
                        in_think_block = True
                        buffer = buffer[start_idx + len(start_tag):]
                    else:
                        partial_idx = buffer.find("<")
                        if partial_idx != -1 and len(buffer[partial_idx:]) < len(start_tag):
                            if partial_idx > 0:
                                yield buffer[:partial_idx]
                            buffer = buffer[partial_idx:]
                            break
                        else:
                            yield buffer
                            buffer = ""
                else:
                    end_idx = buffer.find(end_tag)
                    if end_idx != -1:
                        in_think_block = False
                        buffer = buffer[end_idx + len(end_tag):]
                    else:
                        partial_end_idx = buffer.find("<")
                        if partial_end_idx != -1 and len(buffer[partial_end_idx:]) < len(end_tag):
                            buffer = buffer[partial_end_idx:]
                            break
                        else:
                            buffer = ""
                            break

    if buffer and not in_think_block:
        yield buffer

async def verify_response(assistant_response: str, context: str) -> str:
    main_mod = _get_active_main()
    effective_verify_enabled = getattr(main_mod, "VERIFY_ENABLED", VERIFY_ENABLED)
    effective_verify_model = getattr(main_mod, "VERIFY_MODEL", VERIFY_MODEL)

    if not effective_verify_enabled:
        return ""
    try:
        raw_verification = await unified_chat_create(
            model=effective_verify_model,
            max_tokens=512,
            system=VERIFY_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"RESPONSE:\n{assistant_response}\n\nCONTEXT:\n{context}"}],
        )
        if not raw_verification:
            return "ALL_CLAIMS_VERIFIED"

        # Filter out false-alarm DISPUTED lines regarding explicit static form URLs or downloads
        lines = [line.strip() for line in raw_verification.split("\n") if line.strip()]
        filtered_lines = []
        for line in lines:
            line_lower = line.lower()
            if "disputed:" in line_lower and any(kw in line_lower for kw in ("/public/docs/forms/", "form download link")):
                continue
            filtered_lines.append(line)

        def _normalize_line(line: str) -> str:
            cleaned = line.strip()
            if cleaned.startswith(("- ", "* ")):
                cleaned = cleaned[2:].strip()
            return cleaned

        normalized_lines = [_normalize_line(line) for line in filtered_lines]
        if not normalized_lines or all(
            verification_line.startswith("VERIFIED:") or verification_line == "ALL_CLAIMS_VERIFIED"
            for verification_line in normalized_lines
        ):
            return "ALL_CLAIMS_VERIFIED"
        return "\n".join(filtered_lines)
    except Exception as exc:
        if is_transient_llm_error(exc):
            return "⚠️ Verification unavailable due to high traffic."
        return f"⚠️ Verification unavailable: {exc}"

def is_error_assistant_response(accumulated: str) -> bool:
    """True when the assistant output is a user-facing error instead of a substantive answer."""
    if not (accumulated or "").strip():
        return True
    return any(
        err in accumulated
        for err in (HIGH_TRAFFIC_MESSAGE, GENERIC_ERROR_MESSAGE, "⚠️ API error:")
    )


def is_successful_grieve_draft_response(accumulated: str) -> bool:
    """True when RAG produced substantive grievance analysis (not only reference links)."""
    if is_error_assistant_response(accumulated):
        return False
    main_part = accumulated.split("### 📄 Reference Documents", 1)[0].strip()
    from services.grievance_forms import extract_draft_statement

    statement = extract_draft_statement(main_part)
    if len(statement) < 25:
        return False
    lower = main_part.lower()
    return any(
        token in lower
        for token in (
            "rebuttal",
            "redress sought",
            "doctrinal logic audit",
            "contract & statutory",
        )
    )


DRAFT_REVIEW_LABEL = "partial draft for steward and Staff Representative review, not ready to file"
THIN_FACTS_DRAFT_LABEL = "thin-facts partial draft for steward and Staff Representative review, not ready to file"
UNGROUNDED_CLAIM_FLAG = "[UNGROUNDED — needs steward input]"

_EMPTY_WIZARD_VALUES = frozenset({"", "skip", "none", "n/a", "na", "not sure", "unknown"})
_OPTIONAL_WIZARD_STEPS = frozenset({"articles", "management_response", "witnesses_evidence"})
_ARTICLE_OR_SECTION_RE = re.compile(
    r"\b(?:article|art\.?|clause|clauses|section|sections|sec\.?|part|appendix|mou|memorandum)\s+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*"
    r"|\bss?\.\s*\d+(?:\.\d+)*\b",
    re.IGNORECASE,
)
_SOURCE_HEADER_RE = re.compile(r"<<<\s*SOURCE:[^>]*>>>", re.IGNORECASE)
_INLINE_QUOTE_RE = re.compile(r'"([^"\n]{8,})"')
_ABBREV_END_RE = re.compile(r"\b(?:art|sec|no|p|pp|s|ss|v|e\.g|i\.e|etc|mr|ms|dr|wm|co|ltd)\.$", re.IGNORECASE)

_DOCTRINAL_TEST_DEFINITIONS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "William Scott Test",
        ("just cause", "discipline", "dismiss", "discharge", "suspend", "suspension", "terminat", "warning", "reprimand", "william scott", "wm. scott"),
        (
            "1. Has the employee given just cause for some form of discipline? (employer burden of proof)",
            "2. Was the employer's penalty excessive in all the circumstances? (proportionality & mitigating factors)",
            "3. If excessive, what alternative measure is just and equitable?",
        ),
    ),
    (
        "KVP Test",
        ("kvp", "unilateral rule", "policy", "management directive", "rule breach", "dress code", "attendance policy"),
        (
            "1. Consistency with the collective agreement",
            "2. Reasonableness of the rule",
            "3. Clear and unequivocal wording",
            "4. Brought to the employee's attention before enforcement",
            "5. Notification that breach could result in discipline or discharge",
            "6. Consistent enforcement since introduction",
        ),
    ),
    (
        "Millhaven Nexus Audit",
        ("off-duty", "millhaven", "nexus", "social media", "facebook", "arrest", "outside of work", "off-site"),
        (
            "1. Actual or potential harm to employer's reputation or product",
            "2. Inability to perform assigned duties satisfactorily",
            "3. Refusal, reluctance, or inability of co-workers to work with the member",
            "4. Serious Criminal Code breach injurious to employer/employee reputation",
            "5. Operational interference / difficulty managing business and workforce",
        ),
    ),
    (
        "Meiorin Duty to Accommodate",
        ("meiorin", "accommodat", "duty to accommodate", "human rights", "disability", "medical restriction", "bfor", "bona fide occupational"),
        (
            "1. Prima facie discrimination (protected characteristic, adverse impact, nexus)",
            "2. Rational connection of standard or rule to job performance",
            "3. Good-faith adoption in belief standard is necessary",
            "4. Reasonably necessary to point of undue hardship (individualized accommodation explored)",
        ),
    ),
    (
        "Constructive Dismissal",
        ("constructive dismissal", "demotion", "pay cut", "relocation", "hours reduced", "fundamental change"),
        (
            "1. Unilateral employer action without consent or contractual right",
            "2. Substantial or fundamental change to employment",
            "3. Affects an essential term (pay, duties, seniority, or location)",
            "4. Reasonable person would treat essential terms as substantially changed",
        ),
    ),
    (
        "Harassment Threshold",
        ("harass", "bully", "toxic", "intimidation", "verbal abuse"),
        (
            "1. Improper unwelcome conduct",
            "2. Course of conduct or single severe incident",
            "3. Objective reasonable-person standard",
            "4. Work interference or hostile/intimidating environment",
            "5. Distinction from legitimate management action",
        ),
    ),
)

_THIN_FACT_DESCRIPTIONS: dict[str, str] = {
    "issue_summary": "Detailed summary of what happened (who, what, and why it may violate the collective agreement).",
    "incident_date": "Incident or member-awareness date (needed for Article 8 Step 1/Step 2 timelines).",
    "articles": "Confirmed collective agreement article(s) allegedly violated.",
    "management_response": "Management's Step 1 / informal response or stated justification.",
    "witnesses_evidence": "Witness names, documents, or supporting evidence (Form C fact sheet).",
    "remedy": "Specific remedy/redress sought.",
}


def _clean_wizard_fact(facts: dict[str, str] | None, key: str) -> str:
    """Return trimmed wizard fact value, or '' when empty/skipped/unknown."""
    if not facts:
        return ""
    value = (facts.get(key) or "").strip()
    if value.lower() in _EMPTY_WIZARD_VALUES:
        return ""
    return value


def assess_grieve_facts_completeness(facts: dict[str, str] | None) -> dict[str, Any]:
    """Evaluate wizard facts for thinness, missing items, and skipped articles."""
    from services.grievance_builder import WIZARD_STEPS, parse_incident_date, suggest_candidate_articles

    safe_facts = dict(facts or {})
    skipped_steps: list[str] = []
    missing_facts: list[str] = []
    required_missing = False

    for step in WIZARD_STEPS:
        step_id = step["id"]
        cleaned = _clean_wizard_fact(safe_facts, step_id)
        if not cleaned:
            skipped_steps.append(step_id)
            missing_facts.append(_THIN_FACT_DESCRIPTIONS.get(step_id, step["title"]))
            if step_id not in _OPTIONAL_WIZARD_STEPS:
                required_missing = True

    issue_summary = _clean_wizard_fact(safe_facts, "issue_summary")
    brief_summary = bool(issue_summary) and (len(issue_summary.split()) < 8 or len(issue_summary) < 40)
    if brief_summary:
        missing_facts.append(
            "More specific incident details (current summary is very brief: add who, what happened, and context)."
        )

    incident_date = _clean_wizard_fact(safe_facts, "incident_date")
    unparseable_date = bool(incident_date) and parse_incident_date(incident_date) is None
    if unparseable_date:
        missing_facts.append(
            "Clear calendar date (YYYY-MM-DD) of the incident or member awareness for Article 8 timeline verification."
        )

    articles_skipped = "articles" in skipped_steps
    management_skipped = "management_response" in skipped_steps
    optional_skipped_count = sum(1 for sid in _OPTIONAL_WIZARD_STEPS if sid in skipped_steps)

    is_thin = bool(
        required_missing
        or brief_summary
        or unparseable_date
        or optional_skipped_count >= 2
    )
    considered_articles = suggest_candidate_articles(safe_facts) if articles_skipped else []

    return {
        "is_thin": is_thin,
        "missing_facts": missing_facts,
        "skipped_steps": skipped_steps,
        "articles_skipped": articles_skipped,
        "management_skipped": management_skipped,
        "considered_articles": considered_articles,
    }


def _infer_facts_from_draft_query(message: str) -> dict[str, str]:
    """Best-effort extraction of wizard facts from a formatted draft query string."""
    from services.grievance_builder import WIZARD_STEPS

    title_to_id = {step["title"].lower(): step["id"] for step in WIZARD_STEPS}
    extracted: dict[str, str] = {}
    for line in (message or "").splitlines():
        match = re.match(r"^\s*-\s*\*\*([^*:]+):\*\*\s*(.+?)\s*$", line)
        if not match:
            continue
        label = match.group(1).strip().lower()
        val = match.group(2).strip()
        step_id = title_to_id.get(label)
        if step_id:
            extracted[step_id] = val
    return extracted


def build_grieve_draft_prompt_guidance(
    message: str,
    wizard_facts: dict[str, str] | None = None,
) -> str:
    """Build dynamic Grieve draft prompt instructions for thin facts, skipped articles, and audits."""
    facts = dict(wizard_facts) if wizard_facts is not None else _infer_facts_from_draft_query(message)
    if not facts:
        return ""

    assessment = assess_grieve_facts_completeness(facts)
    parts: list[str] = [
        "--- GRIEVANCE BUILDER QUALITY CHECKS ---",
        f"- Visible Draft Label: Start with `{DRAFT_REVIEW_LABEL}` and keep human-review caveats visible.",
        "- Verbatim Grounding: Every material claim in Draft Statement and Rebuttal MUST cite a verbatim quote with Article/Section from retrieved context, or end with `[UNGROUNDED — needs steward input]`.",
        "- Doctrinal Logic Audit: Name the applicable test (or explicitly state `None applies`), map collected facts to each element, and list missing or uncertain elements.",
    ]

    if assessment["articles_skipped"]:
        considered_lines = [
            f"  - {label}: {reason}" for label, reason in assessment["considered_articles"]
        ]
        parts.append(
            "- Contract Articles Skipped at Intake: Do NOT assert an unverified violation. Explicitly explain which candidate articles were considered and why (subject to steward/Staff Representative confirmation):\n"
            + "\n".join(considered_lines)
        )

    if assessment["is_thin"]:
        missing_lines = [f"  - {item}" for item in assessment["missing_facts"]]
        parts.append(
            f"- Thin-Facts Checkpoint Triggered: Label the output as a `{THIN_FACTS_DRAFT_LABEL}` and list these missing facts explicitly rather than padding gaps with generic language:\n"
            + "\n".join(missing_lines)
        )

    return "\n".join(parts)


def _normalize_for_quote_match(text: str) -> str:
    """Normalize quotes, markdown emphasis, and whitespace for verbatim context matching."""
    cleaned = (
        (text or "")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    cleaned = _SOURCE_HEADER_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[*_`]+", "", cleaned)
    return " ".join(cleaned.lower().split())


def _quote_matches_context(quote: str, norm_context: str) -> bool:
    """Return True when a verbatim quote (or ellipsis segments) appears in normalized context."""
    if not norm_context:
        return False
    segments = [
        _normalize_for_quote_match(seg).strip(" \"'.,;:()[]")
        for seg in re.split(r"\.\.\.|…", quote)
    ]
    non_empty = [seg for seg in segments if len(seg) >= 8]
    if not non_empty:
        return False
    return all(seg in norm_context for seg in non_empty)


def _extract_quotes(text: str) -> list[str]:
    """Extract double-quoted excerpts and blockquote lines from markdown text."""
    normalized_quotes = (
        (text or "")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    quotes = [m.group(1).strip() for m in _INLINE_QUOTE_RE.finditer(normalized_quotes)]
    for line in normalized_quotes.splitlines():
        stripped = line.strip()
        if stripped.startswith(">"):
            inner = stripped.lstrip(">").strip().strip('"').strip()
            if len(inner) >= 8:
                quotes.append(inner)
    return quotes


def _split_prose_sentences(line: str) -> list[str]:
    """Split a markdown prose line into sentences without breaking inside quotes or citations."""
    text = line.strip()
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    in_quotes = False
    normalized = text.replace("\u201c", '"').replace("\u201d", '"')
    n = len(normalized)
    for idx, ch in enumerate(normalized):
        if ch == '"':
            was_in_quotes = in_quotes
            in_quotes = not in_quotes
            if was_in_quotes and idx > 0 and normalized[idx - 1] in ".!?":
                if idx + 1 < n and normalized[idx + 1] in " \t":
                    tail = text[idx + 1 :].lstrip()
                    if tail and (tail[0].isupper() or tail[0] in "\"'([*"):
                        sentences.append(text[start : idx + 1].strip())
                        start = idx + 1
            continue
        if in_quotes or ch not in ".!?":
            continue
        if idx + 1 < n and normalized[idx + 1] not in " \t":
            continue
        fragment = text[start : idx + 1]
        if ch == "." and _ABBREV_END_RE.search(fragment.strip()):
            continue
        tail = text[idx + 1 :].lstrip()
        if tail and not tail[0].isupper() and tail[0] not in "\"'([*":
            continue
        sentences.append(fragment.strip())
        start = idx + 1
    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def _is_nonclaim_line(line: str, *, is_rebuttal: bool, management_skipped: bool) -> bool:
    """Return True for headings, quotes, attribution lines, already-flagged lines, or meta-notes."""
    stripped = line.strip()
    if not stripped or stripped.startswith((">", "#", "---", "—")):
        return True
    lower = stripped.lower()
    if "ungrounded" in lower or "needs steward input" in lower or "steward/staff rep confirmation" in lower:
        return True
    if stripped.startswith("**") and stripped.endswith("**"):
        return True
    if "articles considered" in lower or "no contract violation is asserted" in lower:
        return True
    if is_rebuttal and management_skipped and any(
        phrase in lower
        for phrase in (
            "no management response",
            "management response was skipped",
            "no management claims",
            "management claims were not provided",
        )
    ):
        return True
    return False


def _evaluate_claim_grounding(claim_text: str, support_text: str, norm_context: str) -> str | None:
    """Return None when claim + support has a context-verified verbatim quote and article/section, else reason."""
    combined = f"{claim_text}\n{support_text}".strip()
    has_citation = _ARTICLE_OR_SECTION_RE.search(combined) is not None
    quotes = _extract_quotes(combined)
    if not norm_context:
        return "no retrieved context available to verify quote"
    if not quotes:
        return "missing verbatim quote with article/section from retrieved context"
    matched_quote = any(_quote_matches_context(q, norm_context) for q in quotes)
    if not matched_quote:
        return "quoted text not found verbatim in retrieved context"
    if not has_citation:
        return "missing article/section citation alongside quote"
    return None


def _collect_adjacent_quote_block(lines: list[str], idx: int) -> tuple[str, int]:
    """Collect any immediately following blockquote (> ...) and attribution (— ...) lines."""
    support: list[str] = []
    cursor = idx + 1
    while cursor < len(lines):
        nxt = lines[cursor].strip()
        if nxt.startswith((">", "—")):
            support.append(lines[cursor])
            cursor += 1
        else:
            break
    return "\n".join(support), cursor


def _annotate_claim_units(
    content: str,
    support_block: str,
    norm_context: str,
    *,
    is_rebuttal: bool,
    management_skipped: bool,
) -> tuple[str, list[str]]:
    """Evaluate each sentence in a claim line and flag ungrounded material claims."""
    units = _split_prose_sentences(content) or [content]
    annotated_units: list[str] = []
    flagged: list[str] = []
    for unit_idx, unit in enumerate(units):
        if (
            len(unit) < 20
            or len(unit.split()) < 4
            or _is_nonclaim_line(unit, is_rebuttal=is_rebuttal, management_skipped=management_skipped)
        ):
            annotated_units.append(unit)
            continue
        unit_support = support_block if unit_idx == len(units) - 1 else ""
        reason = _evaluate_claim_grounding(unit, unit_support, norm_context)
        if reason:
            annotated_units.append(f"{unit} [UNGROUNDED — needs steward input: {reason}]")
            flagged.append(unit)
        else:
            annotated_units.append(unit)
    return " ".join(annotated_units), flagged


def _annotate_claims_section(
    body: str,
    norm_context: str,
    *,
    is_rebuttal: bool = False,
    management_skipped: bool = False,
) -> tuple[str, list[str]]:
    """Flag material claims in Draft Statement or Rebuttal that lack verbatim context quotes + citation."""
    lines = body.splitlines()
    out_lines: list[str] = []
    flagged: list[str] = []
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        if _is_nonclaim_line(line, is_rebuttal=is_rebuttal, management_skipped=management_skipped):
            out_lines.append(line)
            idx += 1
            continue

        support_block, next_idx = _collect_adjacent_quote_block(lines, idx)
        bullet_match = re.match(r"^(\s*(?:[-*]|\d+\.)\s+)(.+)$", line)
        if bullet_match:
            prefix, content = bullet_match.group(1), bullet_match.group(2)
        else:
            leading_len = len(line) - len(line.lstrip())
            prefix, content = line[:leading_len], line.strip()

        annotated, line_flagged = _annotate_claim_units(
            content,
            support_block,
            norm_context,
            is_rebuttal=is_rebuttal,
            management_skipped=management_skipped,
        )
        flagged.extend(line_flagged)
        out_lines.append(prefix + annotated)

        if support_block:
            out_lines.extend(lines[idx + 1 : next_idx])
        idx = next_idx

    return "\n".join(out_lines).strip(), flagged


def _split_grieve_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split markdown into preamble before first ### heading and ordered (heading, body) sections."""
    preamble_lines: list[str] = []
    sections: list[tuple[str, str]] = []
    current_heading: str | None = None
    current_body: list[str] = []

    for line in (text or "").splitlines():
        if line.strip().startswith("### "):
            if current_heading is not None:
                sections.append((current_heading, "\n".join(current_body).strip()))
            current_heading = line.strip()
            current_body = []
        elif current_heading is None:
            preamble_lines.append(line)
        else:
            current_body.append(line)

    if current_heading is not None:
        sections.append((current_heading, "\n".join(current_body).strip()))

    return "\n".join(preamble_lines).strip(), sections


def _reassemble_grieve_sections(preamble: str, sections: list[tuple[str, str]]) -> str:
    """Reassemble preamble and ### sections cleanly."""
    blocks: list[str] = []
    if preamble.strip():
        blocks.append(preamble.strip())
    for heading, body in sections:
        blocks.append(f"{heading}\n{body}".strip() if body.strip() else heading)
    return "\n\n".join(blocks).strip()


def _find_section_index(sections: list[tuple[str, str]], *keywords: str) -> int | None:
    for idx, (heading, _) in enumerate(sections):
        lower = heading.lower()
        if any(kw in lower for kw in keywords):
            return idx
    return None


def _infer_doctrinal_tests(
    facts: dict[str, str],
    draft_text: str,
) -> list[tuple[str, tuple[str, ...]]]:
    """Infer applicable doctrinal tests from facts and draft text."""
    haystack = " ".join(
        [
            _clean_wizard_fact(facts, "issue_summary"),
            _clean_wizard_fact(facts, "articles"),
            _clean_wizard_fact(facts, "management_response"),
            _clean_wizard_fact(facts, "remedy"),
            draft_text,
        ]
    ).lower()

    matched: list[tuple[str, tuple[str, ...]]] = []
    for name, keywords, elements in _DOCTRINAL_TEST_DEFINITIONS:
        if any(kw in haystack for kw in keywords):
            matched.append((name, elements))
    return matched


def _build_doctrinal_audit_supplement(
    facts: dict[str, str],
    draft_text: str,
    *,
    need_test_name: bool,
    need_mapping: bool,
    need_missing_list: bool,
) -> str:
    """Build structured Doctrinal Logic Audit lines for any omitted audit elements."""
    inferred = _infer_doctrinal_tests(facts, draft_text)
    issue = _clean_wizard_fact(facts, "issue_summary")
    mgmt = _clean_wizard_fact(facts, "management_response")
    evidence = _clean_wizard_fact(facts, "witnesses_evidence")

    lines: list[str] = []
    if not inferred:
        if need_test_name:
            lines.append(
                "- **Applicable Test:** None applies — no specialized arbitral doctrine "
                "(e.g., KVP, Millhaven, William Scott, or Meiorin) is established from the current intake facts; "
                "treat as a contract/statutory interpretation grievance unless a Staff Representative identifies a doctrinal test."
            )
        if need_mapping:
            lines.append(
                "- **Fact-to-Element Mapping:** "
                f"Intake facts supplied: summary ({'present' if issue else 'missing'}), "
                f"management rationale ({'present' if mgmt else 'skipped/missing'}), "
                f"supporting evidence ({'present' if evidence else 'skipped/missing'})."
            )
        if need_missing_list:
            missing_items = assess_grieve_facts_completeness(facts)["missing_facts"]
            detail = "; ".join(missing_items) if missing_items else "Confirm contractual breach elements and any management justification with steward."
            lines.append(f"- **Missing or Uncertain Elements:** {detail}")
        return "\n".join(lines)

    test_name, elements = inferred[0]
    if need_test_name:
        lines.append(f"- **Applicable Test:** {test_name}")
    if need_mapping:
        lines.append("- **Fact-to-Element Mapping:**")
        context_note = issue or "No detailed incident summary provided"
        for element in elements:
            if "burden" in element.lower() or "unilateral" in element.lower() or "conduct" in element.lower():
                status = f"Partially raised by intake summary ({context_note}); management rationale: {mgmt or 'missing/skipped — uncertain'}"
            elif "consistent" in element.lower() or "attention" in element.lower() or "notified" in element.lower() or "mitigating" in element.lower():
                status = f"Uncertain / missing — evidence supplied: {evidence or 'none provided at intake'}"
            else:
                status = "Uncertain / needs steward verification against workplace records and witness facts"
            lines.append(f"  - {element}: {status}")
    if need_missing_list:
        missing_elements = [el for el in elements]
        lines.append(
            "- **Missing or Uncertain Elements:** "
            + "; ".join(missing_elements)
            + " (steward must verify supporting facts and records before filing)."
        )
    return "\n".join(lines)


def _ensure_doctrinal_logic_audit(
    sections: list[tuple[str, str]],
    facts: dict[str, str],
    full_draft_text: str,
) -> list[tuple[str, str]]:
    """Ensure Doctrinal Logic Audit names a test (or none applies), maps facts to elements, and lists missing/uncertain elements."""
    idx = _find_section_index(sections, "doctrinal logic audit", "logic audit")
    existing_body = sections[idx][1] if idx is not None else ""
    lower = existing_body.lower()

    has_test_named = any(
        token in lower
        for token in (
            "kvp",
            "millhaven",
            "william scott",
            "wm. scott",
            "meiorin",
            "constructive dismissal",
            "harassment threshold",
            "none applies",
            "no specialized",
            "no doctrinal test",
            "not applicable",
        )
    )
    mapping_lines = sum(
        1
        for line in existing_body.splitlines()
        if line.strip().startswith(("-", "*")) or re.match(r"^\d+\.", line.strip())
    )
    has_mapping = mapping_lines >= 2 or any(
        token in lower
        for token in ("fact-to-element", "element", "factor", "question 1", "satisfied", "criteria")
    )
    has_missing = any(
        token in lower
        for token in ("missing", "uncertain", "not yet established", "needs verification", "insufficient facts")
    )

    if idx is not None and has_test_named and has_mapping and has_missing:
        return sections

    supplement = _build_doctrinal_audit_supplement(
        facts,
        full_draft_text,
        need_test_name=not has_test_named,
        need_mapping=not has_mapping,
        need_missing_list=not has_missing,
    )
    updated_sections = list(sections)
    if idx is not None:
        heading, body = updated_sections[idx]
        new_body = f"{body}\n\n{supplement}".strip() if body.strip() else supplement
        updated_sections[idx] = (heading, new_body)
        return updated_sections

    new_section = ("### ⚖️ Doctrinal Logic Audit", supplement)
    insert_at = _find_section_index(updated_sections, "redress sought", "contract & statutory", "reference documents")
    if insert_at is None:
        updated_sections.append(new_section)
    else:
        updated_sections.insert(insert_at, new_section)
    return updated_sections


def _ensure_skipped_articles_rationale(
    sections: list[tuple[str, str]],
    assessment: dict[str, Any],
) -> list[tuple[str, str]]:
    """When wizard articles were skipped, ensure considered candidate articles and reasons are documented."""
    if not assessment.get("articles_skipped"):
        return sections

    idx = _find_section_index(sections, "draft statement")
    if idx is None:
        return sections

    heading, body = sections[idx]
    lower = body.lower()
    if "articles considered" in lower or ("considered" in lower and ("skipped" in lower or "candidate" in lower)):
        return sections

    considered = assessment.get("considered_articles") or []
    lines = [
        "**Articles Considered (Contract articles step skipped — no violation assumed without steward confirmation):**"
    ]
    for label, reason in considered:
        lines.append(f"- **{label}** — considered because: {reason} *(unconfirmed; needs steward/Staff Rep review)*")

    updated = list(sections)
    updated[idx] = (heading, f"{body}\n\n" + "\n".join(lines) if body.strip() else "\n".join(lines))
    return updated


def _strip_existing_status_preamble(existing_preamble: str) -> str:
    """Remove any previously emitted draft status / thin-facts checkpoint lines from preamble."""
    kept: list[str] = []
    in_checkpoint_list = False
    for line in (existing_preamble or "").splitlines():
        lower = line.lower().strip()
        if (
            DRAFT_REVIEW_LABEL in lower
            or "draft status:" in lower
            or "grounding audit:" in lower
            or "key intake facts are missing or brief" in lower
        ):
            continue
        if lower.startswith("**thin-facts checkpoint"):
            in_checkpoint_list = True
            continue
        if in_checkpoint_list:
            if lower.startswith("- "):
                continue
            if not lower:
                continue
            in_checkpoint_list = False
        kept.append(line)
    return "\n".join(kept).strip()


def _build_draft_status_banner(
    assessment: dict[str, Any],
    ungrounded_count: int,
    existing_preamble: str,
) -> str:
    """Build visible draft status and thin-facts checkpoint banner."""
    if assessment["is_thin"]:
        lines = [
            f"> **DRAFT STATUS:** This is a **{THIN_FACTS_DRAFT_LABEL}**.",
            "> Key intake facts are missing or brief. Supply the missing facts below rather than relying on generic assumptions.",
        ]
        if assessment["missing_facts"]:
            lines.append("")
            lines.append("**Thin-Facts Checkpoint — Missing or Incomplete Facts:**")
            for item in assessment["missing_facts"]:
                lines.append(f"- {item}")
    else:
        lines = [
            f"> **DRAFT STATUS:** This is a **{DRAFT_REVIEW_LABEL}**."
        ]

    if ungrounded_count > 0:
        lines.append(
            f"> **Grounding Audit:** {ungrounded_count} material claim(s) in Draft Statement / Rebuttal "
            "lack a verified verbatim quote with article/section from retrieved context and are flagged "
            "`[UNGROUNDED — needs steward input]`."
        )

    banner = "\n".join(lines)
    remaining_pre = _strip_existing_status_preamble(existing_preamble)
    return f"{banner}\n\n{remaining_pre}".strip() if remaining_pre else banner


def audit_and_annotate_grieve_draft(
    draft_text: str,
    context: str,
    facts: dict[str, str] | None = None,
) -> str:
    """Run post-generation grounding, skipped-article, doctrinal-audit, and thin-facts checks on a Grieve draft."""
    if not (draft_text or "").strip() or is_error_assistant_response(draft_text):
        return draft_text

    assessment = assess_grieve_facts_completeness(facts)
    norm_context = _normalize_for_quote_match(context)
    preamble, sections = _split_grieve_sections(draft_text)

    ungrounded_claims: list[str] = []
    updated_sections: list[tuple[str, str]] = []
    for heading, body in sections:
        h_lower = heading.lower()
        if "draft statement" in h_lower:
            annotated_body, flagged = _annotate_claims_section(
                body,
                norm_context,
                is_rebuttal=False,
                management_skipped=assessment["management_skipped"],
            )
            ungrounded_claims.extend(flagged)
            updated_sections.append((heading, annotated_body))
        elif "rebuttal" in h_lower:
            annotated_body, flagged = _annotate_claims_section(
                body,
                norm_context,
                is_rebuttal=True,
                management_skipped=assessment["management_skipped"],
            )
            ungrounded_claims.extend(flagged)
            updated_sections.append((heading, annotated_body))
        else:
            updated_sections.append((heading, body))

    updated_sections = _ensure_skipped_articles_rationale(updated_sections, assessment)
    updated_sections = _ensure_doctrinal_logic_audit(updated_sections, dict(facts or {}), draft_text)
    banner = _build_draft_status_banner(assessment, len(ungrounded_claims), preamble)
    return _reassemble_grieve_sections(banner, updated_sections)


async def trigger_verification_task(
    accumulated: str,
    context: str,
    message_obj: cl.Message,
    background_tasks: set[asyncio.Task],
) -> None:
    """Launch async background verification task if verification is enabled."""
    is_error_response = is_error_assistant_response(accumulated)
    main_mod = _get_active_main()
    effective_verify_enabled = getattr(main_mod, "VERIFY_ENABLED", VERIFY_ENABLED)
    if effective_verify_enabled and accumulated and not is_error_response:
        verify_fn = getattr(main_mod, "verify_response", verify_response)
        async def verify_and_update():
            try:
                report = await verify_fn(accumulated, context)
                if report and "ALL_CLAIMS_VERIFIED" not in report:
                    message_obj.content += f"\n\n---\n**Verification Note:**\n{report}"
                    await message_obj.update()
            except Exception as e:
                logger.error(f"[chat] Background verification task failed: {e}", exc_info=True)

        task = asyncio.create_task(verify_and_update())
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)

# ─── Test Doctrine & Registry ───────────────────────────────────────────────
class TestDoctrine:
    def __init__(self, name: str, keywords: set[str], content: str, file_path: Path):
        self.name = name
        self.keywords = keywords
        self.content = content
        self.file_path = file_path

class TestRegistry:
    def __init__(self):
        self.tests: list[TestDoctrine] = []
        self._lock = Lock()

    def load(self, directory: Path) -> None:
        if not directory.exists():
            return
        with self._lock:
            self.tests = []
            for f in directory.glob("*.md"):
                if f.name == "index.md":
                    continue
                try:
                    text = f.read_text(encoding="utf-8")
                    lines = text.split("\n")
                    keywords = set()
                    content_start = 0
                    for i, line in enumerate(lines):
                        if line.startswith("**Keywords:**"):
                            kw_line = line.replace("**Keywords:**", "").strip()
                            keywords = {k.strip().lower() for k in kw_line.split(",") if k.strip()}
                            content_start = i + 1
                            break
                    self.tests.append(TestDoctrine(
                        name=f.stem.replace("_", " ").title(),
                        keywords=keywords,
                        content="\n".join(lines[content_start:]).strip(),
                        file_path=f
                    ))
                except Exception as e:
                    logger.error(f"[registry] Failed to load {f.name}: {e}")

    def find_matches(self, query: str) -> list[TestDoctrine]:
        q_lower = query.lower()
        with self._lock:
            return [test for test in self.tests if any(k in q_lower for k in test.keywords)]

_test_registry = TestRegistry()

# ─── RAG Context & Helpers ──────────────────────────────────────────────────
@contextlib.asynccontextmanager
async def status_step(name: str, remove_on_exit: bool = False):
    """Safe context manager to show Chainlit steps only when a UI context exists."""
    if has_chainlit_context():
        async with cl.Step(name=name) as step:
            steps_list = cl.user_session.get("steps_to_remove")
            if isinstance(steps_list, list):
                steps_list.append(step)
            try:
                yield step
            finally:
                if remove_on_exit:
                    await step.remove()
    else:
        class DummyStep:
            def __init__(self):
                self.output = ""
            async def update(self):
                pass
            async def remove(self):
                pass
        yield DummyStep()

async def clear_active_status_steps() -> None:
    """Wipe any registered intermediate UI steps to keep chat history clean."""
    if not has_chainlit_context():
        return
    steps_to_remove = cl.user_session.get("steps_to_remove") or []
    for s in steps_to_remove:
        try:
            await s.remove()
        except Exception as e:
            logger.error(f"[chat] Failed to remove step: {e}")
    cl.user_session.set("steps_to_remove", [])

def _format_history(history: list[dict]) -> str:
    """Format conversation history list into a standardized string for LLM prompts."""
    history_text = ""
    for turn in history[-5:]:
        role = (turn["role"] if isinstance(turn, dict) else turn.role).capitalize()
        content = turn["content"] if isinstance(turn, dict) else turn.content
        if isinstance(content, list):
            content = "".join([p.get("text", "") if isinstance(p, dict) else str(p) for p in content])
        history_text += f"{role}: {content}\n"
    return history_text

async def condense_query(message: str, history: list[dict]) -> str:
    """Turn the conversation history and new message into a standalone search query."""
    if not history:
        return message

    history_text = _format_history(history)
    prompt = f"CONVERSATION HISTORY:\n{history_text}\nUSER MESSAGE: {message}\n\nTask: Condense into a standalone search query."
    try:
        resp_text = await unified_chat_create(
            model=CONDENSE_MODEL,
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp_text.strip().strip('"')
    except Exception:
        return message

def _get_active_index():
    main_mod = _get_active_main()
    if main_mod and hasattr(main_mod, "_index"):
        return main_mod._index
    return _index

def _get_active_chunks():
    main_mod = _get_active_main()
    if main_mod and hasattr(main_mod, "_chunks"):
        return main_mod._chunks
    return _chunks

def _get_active_search_batch():
    main_mod = _get_active_main()
    if main_mod and hasattr(main_mod, "search_index_batch"):
        return main_mod.search_index_batch
    return search_index_batch

def _get_active_test_registry():
    main_mod = _get_active_main()
    if main_mod and hasattr(main_mod, "_test_registry"):
        return main_mod._test_registry
    return _test_registry

async def get_rag_context(message: str, history: list[dict]) -> tuple[list[str], str, list[dict]]:
    if history and (not IS_DEV or os.getenv("AGNAV_FORCE_CONDENSE") == "true"):
        async with status_step("context synthesis...") as step:
            condensed = await condense_query(message, history)
            step.output = f'Condensed query: "{condensed}"'
    else:
        condensed = message

    queries = [condensed]

    async with status_step("retrieval...") as step:
        top_k_count = 3 if IS_DEV else 5
        curr_index = _get_active_index()
        curr_chunks = _get_active_chunks()
        search_fn = _get_active_search_batch()
        all_res = await asyncio.to_thread(search_fn, curr_index, curr_chunks, queries, [top_k_count] * len(queries))
        seen = set()
        context_parts = []
        unique_snippets = []
        for res_list in all_res:
            for c in res_list:
                if c["text"] not in seen:
                    seen.add(c["text"])
                    unique_snippets.append(c)
                    source = c.get("source", "Unknown")
                    page = c.get("page")
                    if page is not None:
                        context_parts.append(
                            f"<<< SOURCE: {source} | Page: {page} >>>\n{c['text']}"
                        )
                    else:
                        context_parts.append(f"<<< SOURCE: {source} >>>\n{c['text']}")

        sources_found = set(c.get("source", "Unknown") for c in unique_snippets)
        step.output = f"Retrieved {len(unique_snippets)} matching excerpts from {len(sources_found)} reference documents."

    return queries, "\n\n".join(context_parts), unique_snippets

def format_rag_error_message(exc: Exception) -> str:
    """Map exceptions to user-facing error messages, hiding internal error details."""
    if is_transient_llm_error(exc):
        return HIGH_TRAFFIC_MESSAGE
    return GENERIC_ERROR_MESSAGE

async def rag_stream(message: str, history: list[dict]) -> AsyncIterator[tuple[str, str]]:
    """Yields (chunk, context) for tests and legacy callers."""
    curr_index = _get_active_index()
    if curr_index is None:
        yield "⚠️ Knowledge base not loaded.", ""
        return
    try:
        main_mod = _get_active_main()
        ctx_fn = getattr(main_mod, "get_rag_context", get_rag_context)
        queries, context, snippets = await ctx_fn(message, history)
        system = get_system_prompt().format(manifest="", verify_message="") + f"\n\nContext:\n{context}"

        capped = []
        for h in history[-2:]:
            c = h["content"] if isinstance(h["content"], str) else str(h["content"])
            capped.append({"role": h["role"], "content": c[:300] + "..." if len(c) > 300 else c})
        messages = capped + [{"role": "user", "content": message}]

        has_yielded_context = False
        stream_fn = getattr(main_mod, "unified_chat_stream", unified_chat_stream)
        async for chunk in stream_fn(
            model=CLAUDE_MODEL,
            max_tokens=RAG_MAX_TOKENS,
            system=system,
            messages=messages
        ):
            if not has_yielded_context:
                yield "", context
                has_yielded_context = True
            yield chunk, ""
    except Exception as exc:
        logger.error(f"[rag] Stream error: {exc}", exc_info=True)
        yield f"⚠️ API error: {exc}", ""

async def rag_review_stream(
    message: str,
    history: list[dict],
    persona_mode: str = "Lookup",
    context: str | None = None,
    queries: list[str] | None = None,
    grieve_draft: bool = False,
    wizard_facts: dict[str, str] | None = None,
) -> AsyncIterator[str]:
    try:
        main_mod = _get_active_main()
        if not context or not queries:
            ctx_fn = getattr(main_mod, "get_rag_context", get_rag_context)
            q_new, c_new, s_new = await ctx_fn(message, history)
            context = context or c_new
            queries = queries or q_new

        base_persona = get_persona_prompt(persona_mode, grieve_draft=grieve_draft)
        audit_rules = ""
        if grieve_draft:
            draft_guidance = build_grieve_draft_prompt_guidance(message, wizard_facts=wizard_facts)
            if draft_guidance:
                audit_rules += f"\n\n{draft_guidance}\n"
        registry = _get_active_test_registry()
        matched_tests = registry.find_matches(message + " " + queries[0])
        for test in matched_tests:
            audit_rules += f"\n\n--- MANDATORY LOGIC CHECK: {test.name.upper()} ---\n"
            audit_rules += f"This case involves potential issues related to {test.name}. You MUST follow the EXPLAIN/QUESTION/APPLY/CITE pattern (Explain the principle, ask the relevant Question, Apply it to the facts, and Cite the source).\n"
            audit_rules += f"Criteria:\n{test.content}\n"

        master_rules = get_system_prompt().format(manifest="", verify_message="")
        system = (
            f"{master_rules}\n\n{base_persona}\n\n{audit_rules}\n\n"
            f"--- KNOWLEDGE BASE CONTEXT ---\n{context}"
        )

        capped = []
        for h in history[-2:]:
            c = h["content"] if isinstance(h["content"], str) else str(h["content"])
            capped.append({"role": h["role"], "content": c[:300] + "..." if len(c) > 300 else c})
        messages = capped + [{"role": "user", "content": message}]

        stream_fn = getattr(main_mod, "unified_chat_stream", unified_chat_stream)
        async for text in stream_fn(
            model=REVIEWER_MODEL,
            max_tokens=REVIEWER_MAX_TOKENS,
            system=system,
            messages=messages
        ):
            yield text
    except Exception as exc:
        logger.error(f"[rag] Pipeline error: {exc}", exc_info=True)
        yield format_rag_error_message(exc)

# ─── Documents & Index Lifecycle ─────────────────────────────────────────────
def _get_download_source_files() -> list[Path]:
    """Scan DATA_DIR for PDF and MD files. Excludes test_fixtures/."""
    if not DATA_DIR.exists():
        return []
    fixtures_dir = DATA_DIR / "test_fixtures"
    files = [
        p for p in DATA_DIR.rglob("*")
        if p.suffix.lower() in (".pdf", ".md")
        and not p.is_relative_to(fixtures_dir)
        and not p.name.endswith(".integrity.md")
    ]
    return sorted(list(set(files)), key=lambda p: str(p))

def resolve_pdf_path(md_path: Path) -> Path:
    """Resolve the matching PDF file path for a given Markdown source path."""
    if md_path.suffix.lower() == ".pdf":
        return md_path

    main_mod = _get_active_main()
    effective_docs_dir = getattr(main_mod, "PUBLIC_DOCS_DIR", PUBLIC_DOCS_DIR)

    pdf_same_dir = md_path.with_suffix(".pdf")
    if pdf_same_dir.exists():
        return pdf_same_dir

    exact_pdf = effective_docs_dir / f"{md_path.stem}.pdf"
    if exact_pdf.exists():
        return exact_pdf

    for found_pdf in effective_docs_dir.rglob(f"{md_path.stem}.pdf"):
        if found_pdf.is_file():
            return found_pdf

    if "_-_" in md_path.stem:
        base_stem = md_path.stem.split("_-_")[0]
        prefix_pdf = effective_docs_dir / f"{base_stem}.pdf"
        if prefix_pdf.exists():
            return prefix_pdf

        for found_pdf in effective_docs_dir.rglob(f"{base_stem}.pdf"):
            if found_pdf.is_file():
                return found_pdf

    return md_path

def build_reference_links(snippets: list[dict], source_path_map: dict[str, Path] | None = None) -> list[str]:
    """Build clean reference document links for retrieved sources."""
    main_mod = _get_active_main()
    active_path_map = source_path_map or getattr(main_mod, "_source_path_map", _source_path_map)
    effective_docs_dir = getattr(main_mod, "PUBLIC_DOCS_DIR", PUBLIC_DOCS_DIR)

    ref_links = []
    seen_sources = set()
    for s in snippets:
        source_name = s.get("source", "")
        if source_name and source_name not in seen_sources and source_name != "Unknown":
            md_path = active_path_map.get(source_name)
            if md_path:
                download_path = resolve_pdf_path(md_path)
                if download_path.exists():
                    try:
                        rel_path = download_path.relative_to(effective_docs_dir)
                        rel_url = f"/public/docs/{rel_path}"
                    except ValueError:
                        rel_url = f"/public/docs/{download_path.name}"
                    clean_title = source_name.replace("_", " ")
                    ref_links.append(f"- [{clean_title}]({rel_url})")
            seen_sources.add(source_name)
    return ref_links

def startup(force_rebuild: bool = False):
    global _index, _chunks, INTEGRITY_WARNING, _source_path_map

    provider = get_llm_provider()
    logger.info(f"[startup] AgNav {AGNAV_VERSION} starting...")
    logger.info(f"[startup] Provider: {provider}")
    logger.info(f"[startup] Default Model: {DEFAULT_MODEL_LLM}")
    logger.info(f"[startup] Build Integrity: {AGNAV_VERSION}")

    main_mod = _get_active_main()
    active_test_registry = getattr(main_mod, "_test_registry", _test_registry)
    active_test_registry.load(TESTS_DIR)

    import indexing
    indexing.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        test_file = indexing.CACHE_DIR / "permissions_test"
        test_file.touch()
        test_file.unlink()
    except Exception as e:
        logger.warning(f"[startup] {CACHE_DIR} is not writable: {e}. Indexing may fail.")

    fetch_cache_fn = getattr(main_mod, "_fetch_pdf_cache_if_missing", _fetch_pdf_cache_if_missing)
    load_index_fn = getattr(main_mod, "load_precomputed_index", load_precomputed_index)
    build_index_fn = getattr(main_mod, "build_index_from_sources", build_index_from_sources)

    fetch_cache_fn()
    _index, _chunks = load_index_fn()
    if _index is None or force_rebuild:
        _index, _chunks = build_index_fn(force=True)
    if _index is not None:
        get_files_fn = getattr(main_mod, "_get_rag_source_files", _get_rag_source_files)
        get_name_fn = getattr(main_mod, "_get_source_name", _get_source_name)
        all_files = get_files_fn()
        _source_path_map = {get_name_fn(p.stem): p for p in all_files}
        report_fn = getattr(main_mod, "get_integrity_report", get_integrity_report)
        report = report_fn()
        failed_files = report.get("failed_files", []) if isinstance(report, dict) else []
        INTEGRITY_WARNING = (
            f"Integrity check failed for: {', '.join(failed_files)}"
            if failed_files
            else None
        )

    # Sync state into main module if present
    if main_mod:
        main_mod._index = _index
        main_mod._chunks = _chunks
        main_mod._source_path_map = _source_path_map
        main_mod.INTEGRITY_WARNING = INTEGRITY_WARNING

    get_download_files_fn = getattr(main_mod, "_get_download_source_files", _get_download_source_files)
    doc_list = get_download_files_fn()
    logger.info(f"[startup] {len(doc_list)} reference documents found.")

async def _ensure_startup() -> None:
    global _startup_done
    if _startup_done:
        return
    async with _startup_lock:
        if _startup_done:
            return
        await asyncio.to_thread(startup)
        _startup_done = True
