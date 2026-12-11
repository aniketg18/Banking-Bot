"""Top-level entry point for the custom RAG pipeline.

answer(question, session_id) -> dict with the same shape the chat
controller expects from the LangChain agent, so swapping between the
two pipelines at the controller level is a one-line branch.

Flow (every step logged with which stage fired):

  check_input()              <- REUSED  (services/guardrails/input_guard.py)
       |
  check_greeting_intent()    <- RELOCATED keyword patterns (custom_rag/routing)
       | (no match)
  classify_intent()          <- NEW embedding-similarity router
       |
       +-- tool_calling -> handle_tool_calling()   <- reuses services/auth + tools/
       |
       +-- faq         -> vector_search.search() + faq_responder.generate_faq_answer()
       |
  check_output()             <- REUSED  (services/guardrails/output_guard.py)
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from custom_rag.context.session_history import (
    format_history_for_prompt,
    get_recent_turns,
)
from custom_rag.retrieval.vector_search import search as vector_search
from custom_rag.routing.greeting_intent import check_greeting_intent
from custom_rag.routing.intent_router import classify_intent
from custom_rag.tool_bridge import (
    handle_appointment_flow,
    handle_tool_calling,
    looks_like_appointment_trigger,
    match_account_type,
)
from services import auth
from services.appointment import get_appointment_state
from services.auth.masking import extract_digits
from services.guardrails.input_guard import check_input
from services.guardrails.output_guard import check_output
from tools import report_lost_card
from utils.logger import get_logger

logger = get_logger(__name__)

PIPELINE_NAME = "custom_rag"


def _looks_like_bare_auth_input(text: str) -> bool:
    """True for short, content-free auth replies - a bare account-type
    word ("savings"), a bare 10-digit phone, or a bare 4-digit OTP.

    These carry almost no semantic signal for the embedding-similarity
    classifier to work with (a phone number's embedding doesn't look
    like "account action" OR "policy question" - it looks like noise),
    so we route them deterministically instead of risking a
    misclassification that would stall the login flow.
    """
    stripped = text.strip()
    if len(stripped.split()) > 4:
        return False  # anything longer is a real sentence - let the classifier handle it
    if _DEFINITIONAL_RE.search(stripped):
        # "what is savings account" is 4 words and CONTAINS "savings",
        # but it's a QUESTION about the account type, not a selection
        # of it. Without this guard, match_account_type()'s substring
        # search below treated it exactly like someone bare-typing
        # "savings" at the account-type prompt, and silently started a
        # login flow nobody asked for.
        return False
    if match_account_type(stripped):
        return True
    digits = extract_digits(stripped)
    return len(digits) in (4, 10)


# Generic "what is X" / "define X" / "explain X" phrasing is almost
# never an account ACTION request in natural English, no matter which
# banking noun follows - "what is a credit card" and "what is a
# cheque book" are both informational, even though "card" and "cheque
# book" are also action targets elsewhere (report_lost_card,
# request_cheque_book). The embedding classifier keeps scoring these
# close to tool_calling purely because TOOL_CALLING_EXAMPLES is full of
# that same account/card vocabulary - a thin-margin risk for this
# WHOLE class of phrasing, not just one example we happened to test.
# Bypassing the classifier here for unambiguous definitional wording
# sidesteps that risk entirely, the same way the bare-auth bypass
# below sidesteps it for login replies.
#
# The exclusion is "does this also sound like it's about MY OWN data"
# (contains my/mine/I've/I'm) - "what's my balance" must still reach
# the classifier/tool_calling, only "what is a balance" (generic,
# hypothetical) should be forced to faq.
_DEFINITIONAL_RE = re.compile(
    r"^\s*(what\s+is|what'?s|what\s+are|define|explain|tell\s+me\s+about|"
    r"how\s+does)\b",
    re.IGNORECASE,
)
_PERSONAL_RE = re.compile(r"\b(my|mine|i've|i\s+have|i'm)\b", re.IGNORECASE)


def _looks_like_definitional_question(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if not _DEFINITIONAL_RE.search(stripped):
        return False
    return not _PERSONAL_RE.search(stripped)


# Markers of a previous bot prompt that expects a specific bare reply
# next turn, mapped to the action to run when that bare reply arrives.
# This is the SAME kind of deterministic continuation as the bare-auth
# bypass above, just for mid-flow service-request prompts instead of
# login. Without this, a bare "1234" after "share the last 4 digits of
# the card" has no semantic content for the classifier to route on, and
# falls through to the generic fallback - exactly the bug this fixes.
_LOST_CARD_PROMPT_MARKER = "last 4 digits of the card"


def _detect_followup_action(session_id: str, cleaned: str) -> str | None:
    """Return a tool-bridge action key if the PRIOR assistant turn was
    asking for a specific bare reply and this message looks like it.

    NOTE: the chat controller persists the CURRENT user message to
    ``chat_messages`` *before* calling this pipeline, so
    ``get_recent_turns`` always returns the current turn itself as the
    last entry. The bot's previous reply - the one we actually need to
    inspect - is the entry right before that.
    """
    if not session_id:
        return None
    history = get_recent_turns(session_id, limit=3)
    if len(history) < 2 or history[-2].get("role") != "assistant":
        return None
    last_bot_text = history[-2].get("content", "")
    digits = extract_digits(cleaned)
    if _LOST_CARD_PROMPT_MARKER in last_bot_text and len(digits) == 4:
        return "lost_card_last4"
    return None


# Display-level grouping for the UI's route badge. Internally we track
# the granular intent (greeting/meta/thanks/goodbye/list_docs/
# tool_calling/faq/rejected) for logs, but the UI only needs to show
# one of these three buckets.
_ROUTE_DISPLAY_MAP = {
    "greeting": "greeting",
    "meta": "greeting",
    "thanks": "greeting",
    "goodbye": "greeting",
    "list_docs": "greeting",
    "tool_calling": "tool calling",
    "faq": "faq",
    "rejected": "rejected",
}


def _display_route(intent: str) -> str:
    return _ROUTE_DISPLAY_MAP.get(intent, intent)


@dataclass
class CustomPipelineResponse:
    answer: str
    pipeline: str = PIPELINE_NAME
    intent: str = ""
    route: str = ""        # display bucket: greeting | faq | tool calling | rejected
    latency_ms: int = 0
    error: str = ""
    sources: list = field(default_factory=list)


def answer(question: str, session_id: str) -> CustomPipelineResponse:
    started = time.perf_counter()
    logger.info(
        "[pipeline=custom_rag] turn start | session=%s q=%r",
        session_id, question,
    )

    # ---- 1. Input guardrail - REUSED ----
    decision = check_input(question)
    if not decision.allowed:
        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "[pipeline=custom_rag] input guardrail rejected | reason=%s",
            decision.reason,
        )
        return CustomPipelineResponse(
            answer=decision.user_message,
            intent="rejected",
            route=_display_route("rejected"),
            latency_ms=latency_ms,
            error=f"input:{decision.reason}",
        )

    cleaned = question.strip()

    # Read login stage early - BEFORE the greeting router - so a
    # mid-login reply can never be hijacked by it. "ok"/"thanks"/"hi"
    # all match a greeting pattern, and the greeting router used to
    # run unconditionally, so typing any of those while the bot was
    # waiting for your phone number or OTP would derail the login with
    # a canned "you're welcome" instead of re-prompting for what was
    # actually needed. Cancelling mid-login is still possible - that's
    # handled separately by CANCEL_RE inside handle_tool_calling.
    stage = auth.get_auth_state(session_id).stage if session_id else "anon"
    mid_login = stage in ("awaiting_phone", "awaiting_otp")
    # Same reasoning as mid_login: once an appointment booking is
    # underway, a bare slot-fill reply ("3pm", "andheri") or filler
    # word ("ok") must not be hijacked by the greeting router or the
    # embedding classifier - both have already caused real bugs for
    # mid_login in exactly this way. mid_appointment can only be True
    # for an already-authenticated session - book_appointment() never
    # sets stage="collecting" without checking auth first - so it
    # never actually collides with mid_login in practice.
    mid_appointment = (
        get_appointment_state(session_id).stage == "collecting"
        if session_id else False
    )

    # ---- 2. Greeting/meta/thanks/goodbye - RELOCATED keyword router ----
    if not mid_login and not mid_appointment:
        greeting = check_greeting_intent(cleaned)
        if greeting.matched:
            latency_ms = int((time.perf_counter() - started) * 1000)
            logger.info(
                "[pipeline=custom_rag] intent=%s (greeting router) | session=%s "
                "latency_ms=%s",
                greeting.intent, session_id, latency_ms,
            )
            return CustomPipelineResponse(
                answer=greeting.canned_response,
                intent=greeting.intent,
                route=_display_route(greeting.intent),
                latency_ms=latency_ms,
            )

    # ---- 3. tool_calling vs faq ----
    # Priority order for routing, all BEFORE the embedding classifier
    # gets a vote:
    #   (a) a bare reply continuing a specific prior bot prompt
    #       (e.g. "1234" right after "share the last 4 digits of the
    #       card") - zero semantic content, must be handled by context.
    #   (b) mid-login stage, or a bare account-type/phone/OTP reply -
    #       same reasoning, different flow.
    #   (c) otherwise, ask the embedding-similarity classifier.
    followup = _detect_followup_action(session_id, cleaned)

    if followup == "lost_card_last4":
        digits = extract_digits(cleaned)
        answer_text = report_lost_card.invoke(
            {"session_id": session_id, "last_4_digits": digits}
        )
        intent, confidence, sources = "tool_calling", 1.0, []
    elif mid_appointment:
        intent, confidence = "tool_calling", 1.0
        answer_text = handle_appointment_flow(cleaned, session_id)
        sources = []
    elif mid_login or _looks_like_bare_auth_input(cleaned):
        intent, confidence = "tool_calling", 1.0
        answer_text = handle_tool_calling(cleaned, session_id)
        sources = []
    elif looks_like_appointment_trigger(cleaned):
        # Deterministic, same tier as the bare-auth bypass above - a
        # fresh "book an appointment" message must not depend on the
        # embedding classifier guessing right every time.
        intent, confidence = "tool_calling", 1.0
        answer_text = handle_appointment_flow(cleaned, session_id)
        sources = []
    else:
        if _looks_like_definitional_question(cleaned):
            # Deterministic faq short-circuit - see
            # _looks_like_definitional_question above. Skips the
            # embedding classifier entirely for this phrasing, so it
            # can't fall victim to a thin-margin misread.
            intent, confidence = "faq", 1.0
        else:
            intent, confidence = classify_intent(cleaned)

        if intent == "tool_calling":
            answer_text = handle_tool_calling(cleaned, session_id)
            sources = []
        else:
            # The controller already persisted THIS turn's user message
            # before calling the pipeline, so it's always the last
            # entry here - drop it so the prompt doesn't show the
            # current question twice (once as "history", once as the
            # question itself).
            history_turns = get_recent_turns(session_id)[:-1]
            history_text = format_history_for_prompt(history_turns)
            chunks = vector_search(cleaned, top_k=5)
            from custom_rag.generation.faq_responder import generate_faq_answer
            answer_text = generate_faq_answer(
                cleaned, chunks, history_text=history_text,
            )
            sources = chunks

    # ---- 4. Output guardrail - REUSED ----
    out = check_output(answer_text, had_relevant_context=bool(sources))
    final_answer = out.cleaned_answer

    latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "[pipeline=custom_rag] turn done | session=%s intent=%s "
        "confidence=%.3f sources=%s latency_ms=%s guardrail=%s",
        session_id, intent, confidence, len(sources), latency_ms, out.reason,
    )

    return CustomPipelineResponse(
        answer=final_answer,
        intent=intent,
        route=_display_route(intent),
        latency_ms=latency_ms,
        sources=sources,
        error="" if out.allowed else f"output:{out.reason}",
    )
