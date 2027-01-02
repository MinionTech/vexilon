import os
import copy
import asyncio
import logging

from patches import apply_patches
apply_patches()

import chainlit as cl
from chainlit.config import config as _cl_config
from chainlit.server import app as cl_app

from brand import AGNAV_APP_NAME, AGNAV_APP_DESCRIPTION, get_brand as _get_brand
_cl_config.ui.name = AGNAV_APP_NAME
_cl_config.ui.description = AGNAV_APP_DESCRIPTION

# ─── Backward-Compatible Re-exports ──────────────────────────────────────────
from core.config import *  # noqa: F401, F403
from core.security import *  # noqa: F401, F403
from services.llm import *  # noqa: F401, F403
from services.prompts import get_case_builder_instructions  # noqa: F401
from services.persistence import *  # noqa: F401, F403
from services.grievance_forms import (  # noqa: F401
    build_filled_grievance_downloads_with_notice,
)
from services.grievance_builder import (  # noqa: F401
    WIZARD_SESSION_KEY,
    build_draft_query,
    default_wizard_state,
    process_wizard_message,
    wizard_intro_message,
    should_activate_wizard,
    wizard_state_after_failed_draft,
    wizard_state_after_successful_draft,
    PENDING_DRAFT_HELP,
    DRAFT_RETRY_COMMANDS,
)
from middleware.cookies import *  # noqa: F401, F403
from indexing import (  # noqa: F401
    _get_source_name,
    _get_rag_source_files,
    build_index_from_sources,
    get_integrity_report,
    load_precomputed_index,
    search_index_batch,
    _fetch_pdf_cache_if_missing,
    DATA_DIR,
    CACHE_DIR,
    PDF_CACHE_DIR,
    get_embed_model,
    EMBED_DIM,
    chunk_text,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from starters import GRIEVANCE_BUILDER_MESSAGE, chainlit_starters, resolve_starter
from core.security import (  # noqa: F401
    _rate_limiter,
    _parse_client_uuid,
    _client_id,
)
from services.llm import (  # noqa: F401
    _index,
    _chunks,
    INTEGRITY_WARNING,
    _test_registry,
    _ensure_startup,
    _get_download_source_files,
)

logger = logging.getLogger(__name__)
_background_tasks: set[asyncio.Task] = set()

# Register middleware and API routes
register_routes_and_middleware(cl_app)

# ─── Auth ───────────────────────────────────────────────────────────────────
if os.getenv("AGNAV_PASSWORD"):
    _agn_user = os.getenv("AGNAV_USERNAME", "admin")
    _agn_password = os.environ["AGNAV_PASSWORD"]
    logger.info(f"[startup] Authentication enabled for user '{_agn_user}'")

    @cl.password_auth_callback
    async def auth_callback(username: str, password: str) -> "cl.User | None":
        if username == _agn_user and password == _agn_password:
            return cl.User(identifier=username)
        return None

@cl.set_starters
async def set_starters(user: cl.User | None = None):
    return chainlit_starters()

@cl.on_chat_start
async def on_chat_start():
    await _ensure_startup()

    cl.user_session.set("history", [])
    cl.user_session.set("selected_model", get_default_model_setting())

    if INTEGRITY_WARNING:
        await cl.Message(content=INTEGRITY_WARNING, author="system").send()

@cl.on_window_message
async def on_window_message(data):
    if not isinstance(data, dict) or data.get("type") != "vexilon_client_id":
        return
    client_uuid = _parse_client_uuid(data.get("clientId"))
    if client_uuid:
        cl.user_session.set("client_uuid", client_uuid)

@cl.action_callback("starter_query")
async def on_action(action: cl.Action):
    query = action.payload.get("value")
    if not query:
        return
    await cl.Message(content=f"**Query:** {query}", author="System").send()
    await on_message(cl.Message(content=query))
    await action.remove()

@cl.action_callback("start_grievance")
async def on_start_grievance(action: cl.Action):
    """Open the Grievance Builder, as its welcome-screen starter does."""
    await on_message(cl.Message(content=GRIEVANCE_BUILDER_MESSAGE))

@cl.action_callback("save_conversation")
async def on_save_conversation(action: cl.Action):
    await trigger_session_save(_client_id())

@cl.action_callback("load_conversation")
async def on_load_conversation(action: cl.Action):
    allowed, rate_msg = _rate_limiter.is_allowed(_client_id())
    if not allowed:
        await cl.Message(content=rate_msg, author="System").send()
        return

    task = asyncio.create_task(ask_for_session_file(_client_id()))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

async def _keep_stopped_turn(out: cl.Message, message: str, history: list[dict], answer: str) -> None:
    """The handler ends when the member presses stop, so keep the turn for follow-ups and downloads."""
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    cl.user_session.set("history", history)
    cl.user_session.set("last_assistant_message", out)
    out.content = answer
    await out.update()


async def _check_whole_agreement(
    out: cl.Message,
    first_answer: str,
    message: str,
    history: list[dict],
    context: str,
    queries: list[str],
) -> tuple[str, str | None, str]:
    """Replace a "not found" answer from selected articles with one from the whole agreement (#1088).

    Returns the answer to keep, its scope, and the context it came from. If the second answer
    fails or is stopped, the first one goes back on screen with a note that the check did not finish.
    """
    logger.info("[full-agreement] not found in the selected articles; reading the whole agreement")
    fallback = first_answer.rstrip() + FULL_CHECK_FAILED_NOTE
    scope_filter = ScopeMarkerStreamFilter()
    answer = ""

    async def show(text: str) -> None:
        nonlocal answer
        if not answer.strip():
            # The first words take the place of the notice.
            answer = text.lstrip()
            await out.stream_token(answer, is_sequence=True)
        else:
            answer += text
            await out.stream_token(text)

    try:
        await out.stream_token(FULL_CHECK_MESSAGE, is_sequence=True)
        whole = await asyncio.to_thread(with_whole_agreement, context)
        async for chunk in rag_review_stream(message, history, context=whole, queries=queries):
            await show(scope_filter.process(chunk))
        await show(scope_filter.flush())
    except asyncio.CancelledError:
        await _keep_stopped_turn(out, message, history, fallback)
        raise
    except Exception as exc:
        logger.error(f"[full-agreement] second answer failed: {exc}", exc_info=True)
        answer = ""
    if is_error_assistant_response(answer):
        if PROVIDER_DOWN_MESSAGE in answer:
            fallback += FULL_CHECK_PROVIDER_DOWN_NOTE
        await out.stream_token(fallback, is_sequence=True)
        return fallback, "not_found", context
    scope = scope_filter.scope
    if scope is None:
        try:
            scope = await classify_missing_scope(message, answer)
        except asyncio.CancelledError:
            await _keep_stopped_turn(out, message, history, answer)
            raise
    return answer, scope, whole


@cl.on_message
async def on_message(message: cl.Message) -> None:
    cl.user_session.set("steps_to_remove", [])

    if (message.content or "").strip() == VEXILON_SAVE_SENTINEL:
        await trigger_session_save(_client_id())
        return

    await _ensure_startup()

    if message.elements:
        for element in message.elements:
            if (
                element.mime in ["text/markdown", "text/plain", "application/json", "application/octet-stream"]
                or element.name.lower().endswith((".md", ".json"))
            ):
                try:
                    with open(element.path, "r", encoding="utf-8") as f:
                        file_content = f.read()
                    await trigger_session_load(file_content, _client_id())
                    await cl.Message(content="✓ Session restored successfully.", author="System").send()
                except Exception as e:
                    logger.error(f"[load] Failed to read uploaded session file: {e}")
                    await cl.Message(content="Failed to read the uploaded session file.", author="System").send()
                return

    msg_str = (message.content or "").strip()
    if not msg_str:
        return

    prev_msg = cl.user_session.get("last_assistant_message")
    if prev_msg:
        try:
            prev_msg.actions = []
            await prev_msg.update()
        except Exception:
            pass

    starter_spec = resolve_starter(msg_str)
    if starter_spec:
        logger.info("[chat] Starter '%s' selected", starter_spec.label)
        if starter_spec.informational and starter_spec.assistant_reply:
            allowed, rate_msg = _rate_limiter.is_allowed(_client_id())
            if not allowed:
                await cl.Message(
                    content=rate_msg
                    or "⚠️ Rate limit exceeded. Please wait before sending another message."
                ).send()
                return
            reply_content = starter_spec.assistant_reply
            if starter_spec.starts_wizard:
                existing = cl.user_session.get(WIZARD_SESSION_KEY) or {}
                if existing.get("active") or existing.get("pending_draft"):
                    reply_content = (
                        "Your grievance intake is still in progress. "
                        "Continue below, or type **restart** to begin again."
                    )
                else:
                    cl.user_session.set(WIZARD_SESSION_KEY, default_wizard_state())
                    reply_content = wizard_intro_message()
            reply = cl.Message(content=reply_content)
            await reply.send()
            history: list[dict] = cl.user_session.get("history") or []
            history.append({"role": "user", "content": msg_str})
            history.append({"role": "assistant", "content": reply_content})
            cl.user_session.set("history", history)
            cl.user_session.set("last_assistant_message", reply)
            return

    allowed, rate_msg = _rate_limiter.is_allowed(_client_id())
    if not allowed:
        await cl.Message(content=rate_msg or "⚠️ Rate limit exceeded. Please wait before sending another message.").send()
        return

    sanitized, flagged = sanitize_input(msg_str)
    if flagged:
        await cl.Message(content="⚠️ Your request contained invalid input or exceeded maximum length.").send()
        return

    history: list[dict] = cl.user_session.get("history") or []
    grieve_draft = False
    draft_wizard_snapshot: dict | None = None
    draft_facts: dict[str, str] = {}

    wizard = cl.user_session.get(WIZARD_SESSION_KEY)
    if wizard and wizard.get("pending_draft"):
        lower = sanitized.strip().lower()
        if lower == "restart":
            new_state, turn = process_wizard_message("restart", wizard)
            cl.user_session.set(WIZARD_SESSION_KEY, new_state)
            if turn.assistant_message:
                await cl.Message(content=turn.assistant_message, author="System").send()
            return
        if lower in {"exit wizard", "freeform", "exit"}:
            new_state, turn = process_wizard_message(sanitized, wizard)
            cl.user_session.set(WIZARD_SESSION_KEY, new_state)
            if turn.assistant_message:
                await cl.Message(content=turn.assistant_message, author="System").send()
            return
        if lower in DRAFT_RETRY_COMMANDS:
            grieve_draft = True
            draft_wizard_snapshot = copy.deepcopy(wizard)
            draft_facts = dict((draft_wizard_snapshot or {}).get("facts") or {})
            sanitized = build_draft_query(draft_facts)
    elif wizard and wizard.get("active"):
        new_state, turn = process_wizard_message(sanitized, wizard)
        cl.user_session.set(WIZARD_SESSION_KEY, new_state)
        if turn.handled:
            if turn.generate_draft:
                grieve_draft = True
                draft_wizard_snapshot = copy.deepcopy(new_state)
                draft_facts = dict((draft_wizard_snapshot or {}).get("facts") or {})
            if turn.assistant_message:
                await cl.Message(content=turn.assistant_message, author="System").send()
            history.append({"role": "user", "content": sanitized})
            if turn.assistant_message:
                history.append({"role": "assistant", "content": turn.assistant_message})
            cl.user_session.set("history", history)
            if not turn.generate_draft:
                return
            sanitized = turn.draft_query
    elif should_activate_wizard(sanitized, wizard):
        fresh = default_wizard_state()
        new_state, turn = process_wizard_message(sanitized, fresh)
        cl.user_session.set(WIZARD_SESSION_KEY, new_state)
        if turn.generate_draft:
            grieve_draft = True
            draft_wizard_snapshot = copy.deepcopy(new_state)
            draft_facts = dict((draft_wizard_snapshot or {}).get("facts") or {})
        if turn.assistant_message:
            await cl.Message(content=turn.assistant_message, author="System").send()
        history.append({"role": "user", "content": sanitized})
        if turn.assistant_message:
            history.append({"role": "assistant", "content": turn.assistant_message})
        cl.user_session.set("history", history)
        if not turn.generate_draft:
            return
        sanitized = turn.draft_query

    out = cl.Message(content="")
    await out.send()

    accumulated = ""
    provisional_banner_sent = False
    word_count = len(sanitized.split())
    char_count = len(sanitized)
    logger.info(f"[chat] Starting stream (Grievance draft: {grieve_draft}, Words: {word_count}, Chars: {char_count})")
    try:
        queries, context, snippets = await get_rag_context(sanitized, history)
        effective_context = context if context is not None else ""
        effective_queries = queries if queries is not None else []
        include_grievance_forms = grieve_draft or query_requests_grievance_forms(sanitized)
        out.elements = []

        first_token_received = False
        detected_scope = None
        detected_confidence = None
        scope_filter = ScopeMarkerStreamFilter()
        if STRUCTURED_RESPONSE_ENABLED and not grieve_draft:
            try:
                async with slow_answer_notice(effective_context):
                    structured_resp, rendered_report = await rag_structured_response(
                        sanitized,
                        history,
                        context=effective_context,
                        queries=effective_queries,
                        snippets=snippets,
                    )
                await clear_active_status_steps()
                accumulated = rendered_report
                await out.stream_token(rendered_report)
                detected_scope = structured_resp.scope
                detected_confidence = structured_resp.confidence
            except StructuredResponseError as exc:
                await clear_active_status_steps()
                logger.error(f"[structured-response] Validation failed loudly: {exc}")
                accumulated = format_structured_response_error(exc)
                out.content = accumulated
            except Exception as exc:
                await clear_active_status_steps()
                logger.error(f"[structured-response] Pipeline error: {exc}", exc_info=True)
                accumulated = format_rag_error_message(exc)
                out.content = accumulated
        else:
            stream_kwargs: dict = {
                "context": effective_context,
                "queries": effective_queries,
                "grieve_draft": grieve_draft,
            }
            if grieve_draft:
                stream_kwargs["wizard_facts"] = draft_facts
            async with slow_answer_notice(effective_context) as clear_slow_notice:
                async for chunk in rag_review_stream(
                    sanitized,
                    history,
                    **stream_kwargs,
                ):
                    if not chunk:
                        continue
                    visible_chunk = scope_filter.process(chunk)
                    if not visible_chunk:
                        continue
                    if not first_token_received and visible_chunk.strip():
                        first_token_received = True
                        await clear_slow_notice()
                        await clear_active_status_steps()
                        if grieve_draft and not is_error_assistant_response(visible_chunk):
                            await out.stream_token(build_provisional_grieve_banner(draft_facts) + "\n\n")
                            provisional_banner_sent = True

                    accumulated += visible_chunk
                    await out.stream_token(visible_chunk)

            tail_chunk = scope_filter.flush()
            if tail_chunk:
                if not first_token_received and tail_chunk.strip():
                    first_token_received = True
                    await clear_active_status_steps()
                    if grieve_draft and not is_error_assistant_response(tail_chunk):
                        await out.stream_token(build_provisional_grieve_banner(draft_facts) + "\n\n")
                        provisional_banner_sent = True
                accumulated += tail_chunk
                await out.stream_token(tail_chunk)

            fallback_scope, cleaned_accumulated = extract_and_strip_scope_markers(accumulated)
            detected_scope = scope_filter.scope or fallback_scope
            if fallback_scope is not None:
                accumulated = cleaned_accumulated
                out.content = accumulated
            if detected_scope is None and not grieve_draft and not is_error_assistant_response(accumulated):
                try:
                    detected_scope = await classify_missing_scope(sanitized, accumulated)
                except asyncio.CancelledError:
                    await _keep_stopped_turn(out, sanitized, history, accumulated)
                    raise

            if (
                detected_scope == "not_found"
                and not grieve_draft
                and holds_selected_articles(effective_context)
                and not is_error_assistant_response(accumulated)
            ):
                accumulated, detected_scope, effective_context = await _check_whole_agreement(
                    out, accumulated, sanitized, history, effective_context, effective_queries
                )

        corrected = name_main_agreement_memorandums(accumulated)
        if corrected != accumulated:
            logger.info("[citations] named a memorandum of the Main Agreement correctly")
            accumulated = out.content = corrected

        ref_links = (
            []
            if is_error_assistant_response(accumulated)
            else build_reference_links(
                snippets, answer=accumulated, include_grievance_forms=include_grievance_forms
            )
        )
        if not grieve_draft and not is_error_assistant_response(accumulated):
            benefits_note = benefits_page_note(sanitized, accumulated, detected_scope)
            if benefits_note:
                accumulated += benefits_note
                await out.stream_token(benefits_note)
            scope_note = component_note(detected_scope)
            if scope_note:
                accumulated += scope_note
                await out.stream_token(scope_note)
        if ref_links:
            ref_section = "\n\n### 📄 Reference Documents\n" + "\n".join(ref_links)
            accumulated += ref_section
            await out.stream_token(ref_section)
    except Exception as exc:
        logger.error(f"[chat] Unexpected error: {exc}", exc_info=True)
        accumulated = format_rag_error_message(exc)
        out.content = accumulated
        detected_scope = scope_filter.scope if "scope_filter" in locals() else None

    normalized_scope = record_scope_telemetry(locals().get("detected_scope"))
    if locals().get("detected_confidence") is not None:
        record_confidence_telemetry(locals().get("detected_confidence"))
    try:
        await cl.send_window_message({"type": "vexilon_scope_marker", "scope": normalized_scope})
    except Exception as exc:
        logger.debug(f"[scope-telemetry] Could not send window message: {exc}")

    effective_context = effective_context if "effective_context" in locals() else ""
    effective_queries = effective_queries if "effective_queries" in locals() else []
    raw_draft_for_forms = accumulated
    if grieve_draft and is_successful_grieve_draft_response(accumulated):
        accumulated = audit_and_annotate_grieve_draft(
            accumulated,
            effective_context,
            draft_facts,
        )
        out.content = accumulated
    elif provisional_banner_sent:
        incomplete_banner = (
            f"> **DRAFT STATUS:** Incomplete draft — generation did not complete "
            f"({DRAFT_REVIEW_LABEL}).\n\n"
        )
        accumulated = incomplete_banner + accumulated
        out.content = accumulated

    out.actions = [
        cl.Action(
            name="save_conversation",
            value="save",
            payload={},
            label="⬇️ Download Session"
        )
    ]
    if (
        query_requests_grievance_forms(sanitized)
        and not grieve_draft
        and not is_error_assistant_response(accumulated)
    ):
        out.actions.insert(0, cl.Action(name="start_grievance", payload={}, label="Start a grievance"))
    await out.update()

    verification_context = build_verification_context(effective_context, sanitized, effective_queries)
    # The fact-check would dispute these: no source mentions them.
    await trigger_verification_task(
        accumulated.replace(BENEFITS_PAGE_NOTE, "").replace(COMPONENT_NOTE, ""), verification_context, out, _background_tasks
    )

    history.append({"role": "user", "content": sanitized})
    history.append({"role": "assistant", "content": accumulated})
    cl.user_session.set("history", history)
    cl.user_session.set("last_assistant_message", out)

    if grieve_draft:
        if is_successful_grieve_draft_response(accumulated):
            pdf_generated = False
            clean_forms_draft = strip_grieve_review_markers(raw_draft_for_forms)
            try:
                downloads, form_notice = build_filled_grievance_downloads_with_notice(
                    draft_facts, rag_analysis=clean_forms_draft
                )
                out.elements = [
                    cl.File(name=filename, content=content, mime=mime, display="inline")
                    for filename, mime, content in downloads
                ]
                pdf_generated = True
                form_section = f"\n\n{form_notice}"
                accumulated += form_section
                out.content = accumulated
            except Exception as exc:
                logger.error(f"[grieve] Failed to build grievance PDFs: {exc}", exc_info=True)
                wizard_still_matches = cl.user_session.get(WIZARD_SESSION_KEY) == draft_wizard_snapshot
                if wizard_still_matches:
                    err_note = (
                        "\n\n⚠️ Could not generate editable PDF forms. "
                        "Your intake facts are saved — type **retry draft** to try again."
                    )
                else:
                    err_note = (
                        "\n\n⚠️ Could not generate editable PDF forms for this superseded draft. "
                        "Your newer wizard session remains active."
                    )
                accumulated += err_note
                out.content = accumulated
            await out.update()
            wizard_unchanged = cl.user_session.get(WIZARD_SESSION_KEY) == draft_wizard_snapshot
            if wizard_unchanged:
                if pdf_generated:
                    cl.user_session.set(WIZARD_SESSION_KEY, wizard_state_after_successful_draft())
                else:
                    cl.user_session.set(WIZARD_SESSION_KEY, wizard_state_after_failed_draft(draft_facts))
                    await cl.Message(content=PENDING_DRAFT_HELP, author="System").send()
        else:
            if cl.user_session.get(WIZARD_SESSION_KEY) == draft_wizard_snapshot:
                cl.user_session.set(WIZARD_SESSION_KEY, wizard_state_after_failed_draft(draft_facts))
                await cl.Message(content=PENDING_DRAFT_HELP, author="System").send()
            else:
                await cl.Message(
                    content=(
                        "Draft generation did not complete for the earlier request. "
                        "Your newer wizard session remains active."
                    ),
                    author="System",
                ).send()

    await clear_active_status_steps()
    logger.info(f"[chat] Stream completed. Total length: {len(accumulated)}")
