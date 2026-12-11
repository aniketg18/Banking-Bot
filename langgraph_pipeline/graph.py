"""The ``langgraph_pipeline`` graph itself - nodes + conditional edges.

Shape:

    classify
       |-- greeting/meta/thanks/goodbye/list_docs --> greeting_node --> END
       |-- tool_calling --------------------------- --> tool_node ------> END
       |-- appointment ------> appointment_node --[ready_to_confirm]--> await_appointment_approval --> END
       |                                       `--[else]--------------> END
       |-- chequebook -------> chequebook_node --[ready_to_confirm]--> await_chequebook_approval --> END
       |                                     `--[else]----------------> END
       `-- faq -------------------------------------> faq_attempt_node
                                                           |
                                                       faq_grade_node
                                                       /     |       \\
                                                   END   retry (loop  insufficient_info_node
                                                          back to              |
                                                     faq_attempt_node)        END

``classify`` runs the SAME kind of deterministic pre-checks
custom_rag's pipeline_service.py does, in the SAME priority order:
mid-login bypass, then the greeting regex, then a bare-auth-reply
bypass, then a definitional-question bypass, then the embedding
classifier as the final fallback. No LLM anywhere in classify,
greeting_node, or tool_node.

``faq_attempt_node`` <-> ``faq_grade_node`` is the only loop in this
graph, bounded by an explicit ``faq_attempts`` counter in state (1
initial + up to 3 retries = 4 total, per the agreed retry design) -
``recursion_limit`` passed by pipeline_service.py at invoke time is a
SEPARATE, additional hard backstop, not the counting mechanism.
"""
from __future__ import annotations

import re
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from langgraph_pipeline.appointment import handle_appointment_flow, looks_like_appointment_trigger
from langgraph_pipeline.chequebook import (
    confirm_chequebook_request,
    handle_chequebook_request,
    looks_like_chequebook_trigger,
)
from langgraph_pipeline.faq import (
    MAX_FAQ_ATTEMPTS,
    generate_answer,
    grade_answer,
    grade_retrieval,
    rewrite_query,
    vector_search,
)
from langgraph_pipeline.greeting import check_greeting
from langgraph_pipeline.passbook import (
    confirm_passbook_request,
    handle_passbook_request,
    looks_like_passbook_trigger,
)
from langgraph_pipeline.intent_classifier import classify_intent
from langgraph_pipeline.state import PipelineState
from langgraph_pipeline.tool_bridge import handle_tool_calling, looks_like_bare_auth_input
from services import auth
from services.appointment import get_appointment_state
from utils.logger import get_logger

logger = get_logger(__name__)

# Same "what is X" / "define X" bypass custom_rag uses, ported as an
# own copy for the same decoupling reason as everywhere else in this
# package.
_DEFINITIONAL_RE = re.compile(
    r"^\s*(what\s+is|what'?s|what\s+are|define|explain|tell\s+me\s+about|"
    r"how\s+does)\b",
    re.IGNORECASE,
)
_PERSONAL_RE = re.compile(r"\b(my|mine|i've|i\s+have|i'm)\b", re.IGNORECASE)

MAX_APPROVAL_REPROMPTS = 3  # same convention as the main agent's identical cap

# Own copy of the main agent's deterministic yes/no classifier (same
# decoupling reasoning as everywhere else in this package) - never
# the LLM's judgment call on whether to actually book something.
#
# Unanchored (\b...\b, not ^...) and checked for BOTH signals at
# once - a reply like "yes no" contains the word "yes" at position 0,
# so an anchored ^-match alone would wrongly call that "approve". If
# the reply contains both an approve word and a reject word anywhere,
# that's a contradiction, not a decision - treat it as unclear and
# re-prompt instead of guessing which one the customer meant.
_APPROVE_RE = re.compile(
    r"\b(yes|yeah|yep|yup|confirm(ed)?|go\s*ahead|sure|ok(ay)?|book\s*it)\b",
    re.IGNORECASE,
)
_REJECT_RE = re.compile(
    r"\b(no|nope|nah|cancel|don'?t|stop|never\s*mind|nevermind)\b",
    re.IGNORECASE,
)


def _classify_approval_decision(text: str) -> str:
    t = (text or "").strip()
    approve = bool(_APPROVE_RE.search(t))
    reject = bool(_REJECT_RE.search(t))
    if approve and reject:
        return "unclear"
    if approve:
        return "approve"
    if reject:
        return "reject"
    return "unclear"


def _looks_like_definitional_question(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped or not _DEFINITIONAL_RE.search(stripped):
        return False
    return not _PERSONAL_RE.search(stripped)


def _latest_question(state: PipelineState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            content = m.content
            return content if isinstance(content, str) else str(content)
    return ""


def _format_history(state: PipelineState, max_turns: int = 6) -> str:
    msgs = state["messages"][:-1]  # exclude the current question itself
    recent = msgs[-max_turns:]
    lines = []
    for m in recent:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        content = m.content if isinstance(m.content, str) else str(m.content)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
#  Nodes
# ---------------------------------------------------------------------------
def classify_node(state: PipelineState) -> dict:
    session_id = state["session_id"]
    question = _latest_question(state)

    # Mid-login / mid-appointment bypasses - FIRST, before anything
    # else, so "ok"/"thanks" or a bare slot-fill reply ("3pm") can
    # never be hijacked by the greeting router or the embedding
    # classifier (same reasoning as custom_rag's identical guards).
    auth_state = auth.get_auth_state(session_id)
    if auth_state.stage in ("awaiting_phone", "awaiting_otp"):
        return {"intent": "tool_calling"}

    if get_appointment_state(session_id).stage in ("collecting", "awaiting_approval"):
        return {"intent": "appointment"}

    greeting = check_greeting(question)
    if greeting.matched:
        return {"intent": greeting.intent}

    if looks_like_bare_auth_input(question):
        return {"intent": "tool_calling"}

    if looks_like_appointment_trigger(question):
        return {"intent": "appointment"}

    if looks_like_chequebook_trigger(question):
        return {"intent": "chequebook"}

    if looks_like_passbook_trigger(question):
        return {"intent": "passbook"}

    if _looks_like_definitional_question(question):
        return {"intent": "faq"}

    intent, _confidence = classify_intent(question)
    return {"intent": intent}


def greeting_node(state: PipelineState) -> dict:
    question = _latest_question(state)
    decision = check_greeting(question)
    # IMPORTANT: also append the reply to messages - this pipeline's
    # checkpoint IS the conversation memory (see state.py), so the
    # bot's own turns must be recorded too, not just the user's. Every
    # terminal node in this graph does this for the same reason.
    return {
        "answer": decision.canned_response,
        "messages": [AIMessage(content=decision.canned_response)],
    }


def tool_node(state: PipelineState) -> dict:
    question = _latest_question(state)
    answer_text = handle_tool_calling(question, state["session_id"])
    return {"answer": answer_text, "messages": [AIMessage(content=answer_text)]}


def appointment_node(state: PipelineState) -> dict:
    session_id = state["session_id"]
    question = _latest_question(state)
    answer_text, outcome = handle_appointment_flow(question, session_id)

    result: dict = {
        "answer": answer_text,
        "messages": [AIMessage(content=answer_text)],
        "appointment_outcome": outcome,
        "appointment_fingerprint": None,
    }
    if outcome == "ready_to_confirm":
        # Captured NOW, while guaranteed fresh - must survive the
        # interrupt() pause in await_appointment_approval unchanged
        # (see state.py's docstring for why this has to live in
        # STATE, not a local that would get recomputed on resume).
        from services.appointment import get_appointment_state as _get_appt_state
        from services.appointment import pending_fields
        result["appointment_fingerprint"] = pending_fields(_get_appt_state(session_id))
    return result


def await_appointment_approval(state: PipelineState) -> dict:
    """Pauses for the authenticated customer's explicit yes/no on the
    appointment ``appointment_node`` just staged as fully valid.
    Relays the deterministic summary/result verbatim - never through
    the LLM - same reasoning as the main agent's identical node: this
    is a financial confirmation step, not a place for paraphrasing.
    """
    session_id = state["session_id"]
    summary_text = state["messages"][-1].content
    fingerprint = state.get("appointment_fingerprint") or {}

    prompt = summary_text
    for _ in range(MAX_APPROVAL_REPROMPTS):
        decision_text = interrupt({"kind": "appointment_approval", "prompt": prompt})
        decision = _classify_approval_decision(decision_text)

        if decision == "approve":
            from services.appointment import confirm_pending_appointment
            result = confirm_pending_appointment(session_id, expected_fields=fingerprint)
            return {
                "answer": result.user_message,
                "messages": [AIMessage(content=result.user_message)],
                "appointment_outcome": result.outcome,
            }

        if decision == "reject":
            from services.appointment import cancel_appointment_booking
            result = cancel_appointment_booking(session_id)
            return {
                "answer": result.user_message,
                "messages": [AIMessage(content=result.user_message)],
                "appointment_outcome": result.outcome,
            }

        prompt = (
            "I need a clear yes or no before I can do anything else. "
            "Please reply 'yes' to confirm the appointment above, or "
            "'no' to cancel it - I'll help with anything else right "
            "after."
        )

    # Exhausted re-prompts - treat as abandoned, not approved.
    logger.info(
        "langgraph_pipeline appointment approval abandoned after %s "
        "unclear replies | session=%s",
        MAX_APPROVAL_REPROMPTS, session_id,
    )
    from services.appointment import cancel_appointment_booking
    result = cancel_appointment_booking(session_id)
    text = (
        "I didn't get a clear yes or no, so I haven't booked this "
        "appointment. " + result.user_message
    )
    return {
        "answer": text,
        "messages": [AIMessage(content=text)],
        "appointment_outcome": result.outcome,
    }


def chequebook_node(state: PipelineState) -> dict:
    session_id = state["session_id"]
    question = _latest_question(state)
    staged = handle_chequebook_request(question, session_id)

    return {
        "answer": staged["message"],
        "messages": [AIMessage(content=staged["message"])],
        "chequebook_outcome": staged["outcome"],
        "chequebook_leaves": staged["leaves"],
    }


def await_chequebook_approval(state: PipelineState) -> dict:
    """Pauses for the authenticated customer's explicit yes/no before
    actually submitting the cheque-book request ``chequebook_node``
    just staged - same interrupt()-based pattern as
    ``await_appointment_approval``, including WHY ``leaves`` has to
    be read from state rather than a local: this function re-runs
    from the top on every resume, and only state survives that."""
    session_id = state["session_id"]
    summary_text = state["messages"][-1].content
    leaves = state.get("chequebook_leaves") or 25

    prompt = summary_text
    for _ in range(MAX_APPROVAL_REPROMPTS):
        decision_text = interrupt({"kind": "chequebook_approval", "prompt": prompt})
        decision = _classify_approval_decision(decision_text)

        if decision == "approve":
            result_text = confirm_chequebook_request(session_id, leaves)
            return {
                "answer": result_text,
                "messages": [AIMessage(content=result_text)],
                "chequebook_outcome": "confirmed",
            }

        if decision == "reject":
            text = "Okay, I haven't submitted that cheque-book request. What else can I help with?"
            return {
                "answer": text,
                "messages": [AIMessage(content=text)],
                "chequebook_outcome": "cancelled",
            }

        prompt = (
            "I need a clear yes or no before I can do anything else. "
            "Please reply 'yes' to confirm the cheque-book request "
            "above, or 'no' to cancel it - I'll help with anything "
            "else right after."
        )

    logger.info(
        "langgraph_pipeline chequebook approval abandoned after %s "
        "unclear replies | session=%s",
        MAX_APPROVAL_REPROMPTS, session_id,
    )
    text = (
        "I didn't get a clear yes or no, so I haven't submitted that "
        "cheque-book request. What else can I help with?"
    )
    return {
        "answer": text,
        "messages": [AIMessage(content=text)],
        "chequebook_outcome": "cancelled",
    }


def passbook_node(state: PipelineState) -> dict:
    session_id = state["session_id"]
    question = _latest_question(state)
    staged = handle_passbook_request(question, session_id)

    return {
        "answer": staged["message"],
        "messages": [AIMessage(content=staged["message"])],
        "passbook_outcome": staged["outcome"],
    }


def await_passbook_approval(state: PipelineState) -> dict:
    """Pauses for the authenticated customer's explicit yes/no before
    actually submitting the passbook request ``passbook_node`` just
    staged - same interrupt()-based pattern as the appointment and
    cheque-book approval nodes."""
    session_id = state["session_id"]
    summary_text = state["messages"][-1].content

    prompt = summary_text
    for _ in range(MAX_APPROVAL_REPROMPTS):
        decision_text = interrupt({"kind": "passbook_approval", "prompt": prompt})
        decision = _classify_approval_decision(decision_text)

        if decision == "approve":
            result_text = confirm_passbook_request(session_id)
            return {
                "answer": result_text,
                "messages": [AIMessage(content=result_text)],
                "passbook_outcome": "confirmed",
            }

        if decision == "reject":
            text = "Okay, I haven't submitted that passbook request. What else can I help with?"
            return {
                "answer": text,
                "messages": [AIMessage(content=text)],
                "passbook_outcome": "cancelled",
            }

        prompt = (
            "I need a clear yes or no before I can do anything else. "
            "Please reply 'yes' to confirm the passbook request above, "
            "or 'no' to cancel it - I'll help with anything else right "
            "after."
        )

    logger.info(
        "langgraph_pipeline passbook approval abandoned after %s "
        "unclear replies | session=%s",
        MAX_APPROVAL_REPROMPTS, session_id,
    )
    text = (
        "I didn't get a clear yes or no, so I haven't submitted that "
        "passbook request. What else can I help with?"
    )
    return {
        "answer": text,
        "messages": [AIMessage(content=text)],
        "passbook_outcome": "cancelled",
    }


def faq_attempt_node(state: PipelineState) -> dict:
    attempts = state.get("faq_attempts", 0) + 1
    question = _latest_question(state)
    prev_query = state.get("faq_query") or question
    prev_reason = state.get("faq_grade_reason")
    prev_kind = state.get("faq_grade_kind")

    if attempts == 1:
        query = question
    elif prev_kind == "retrieval":
        # Last attempt failed because nothing relevant was retrieved -
        # rewrite the SEARCH query, not just regenerate against the
        # same (already-known-weak) evidence.
        query = rewrite_query(question, prev_query, prev_reason or "")
    else:
        # Last attempt failed on groundedness - the retrieved evidence
        # was fine, only the ANSWER needs correcting.
        query = prev_query

    chunks = vector_search(query, top_k=5)
    history_text = _format_history(state)
    feedback = prev_reason if attempts > 1 else None
    answer = generate_answer(question, chunks, history_text=history_text, feedback=feedback)

    logger.info(
        "langgraph_pipeline faq attempt %s/%s | query=%r chunks=%s",
        attempts, MAX_FAQ_ATTEMPTS, query, len(chunks),
    )
    return {
        "faq_query": query,
        "faq_chunks": chunks,
        "faq_answer": answer,
        "faq_attempts": attempts,
    }


def faq_grade_node(state: PipelineState) -> dict:
    chunks = state.get("faq_chunks") or []
    answer = state.get("faq_answer") or ""

    ok, reason = grade_retrieval(chunks)
    if not ok:
        logger.info("langgraph_pipeline faq grade FAILED (retrieval) | %s", reason)
        return {"faq_grade_reason": reason, "faq_grade_kind": "retrieval"}

    ok, reason = grade_answer(answer, chunks)
    if not ok:
        logger.info("langgraph_pipeline faq grade FAILED (groundedness) | %s", reason)
        return {"faq_grade_reason": reason, "faq_grade_kind": "groundedness"}

    logger.info("langgraph_pipeline faq grade PASSED")
    return {
        "faq_grade_reason": None,
        "faq_grade_kind": None,
        "answer": answer,
        "messages": [AIMessage(content=answer)],
    }


def insufficient_info_node(state: PipelineState) -> dict:
    text = (
        "I don't have enough reliable information to answer that "
        "confidently right now. Could you rephrase the question, "
        "or ask something else?"
    )
    return {"answer": text, "messages": [AIMessage(content=text)]}


# ---------------------------------------------------------------------------
#  Conditional edges
# ---------------------------------------------------------------------------
def route_after_classify(state: PipelineState) -> str:
    intent = state.get("intent")
    if intent in ("greeting", "meta", "thanks", "goodbye", "list_docs"):
        return "greeting_node"
    if intent == "tool_calling":
        return "tool_node"
    if intent == "appointment":
        return "appointment_node"
    if intent == "chequebook":
        return "chequebook_node"
    if intent == "passbook":
        return "passbook_node"
    return "faq_attempt_node"


def route_after_appointment(state: PipelineState) -> str:
    if state.get("appointment_outcome") == "ready_to_confirm":
        return "await_appointment_approval"
    return END


def route_after_chequebook(state: PipelineState) -> str:
    if state.get("chequebook_outcome") == "ready_to_confirm":
        return "await_chequebook_approval"
    return END


def route_after_passbook(state: PipelineState) -> str:
    if state.get("passbook_outcome") == "ready_to_confirm":
        return "await_passbook_approval"
    return END


def route_after_grade(state: PipelineState) -> str:
    if state.get("faq_grade_reason") is None:
        return END
    if state.get("faq_attempts", 0) >= MAX_FAQ_ATTEMPTS:
        return "insufficient_info_node"
    return "faq_attempt_node"


# ---------------------------------------------------------------------------
#  Build
# ---------------------------------------------------------------------------
def build_pipeline_graph(checkpointer: BaseCheckpointSaver):
    graph = StateGraph(PipelineState)
    graph.add_node("classify", classify_node)
    graph.add_node("greeting_node", greeting_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("appointment_node", appointment_node)
    graph.add_node("await_appointment_approval", await_appointment_approval)
    graph.add_node("chequebook_node", chequebook_node)
    graph.add_node("await_chequebook_approval", await_chequebook_approval)
    graph.add_node("passbook_node", passbook_node)
    graph.add_node("await_passbook_approval", await_passbook_approval)
    graph.add_node("faq_attempt_node", faq_attempt_node)
    graph.add_node("faq_grade_node", faq_grade_node)
    graph.add_node("insufficient_info_node", insufficient_info_node)

    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "greeting_node": "greeting_node",
            "tool_node": "tool_node",
            "appointment_node": "appointment_node",
            "chequebook_node": "chequebook_node",
            "passbook_node": "passbook_node",
            "faq_attempt_node": "faq_attempt_node",
        },
    )
    graph.add_edge("greeting_node", END)
    graph.add_edge("tool_node", END)
    graph.add_conditional_edges(
        "appointment_node",
        route_after_appointment,
        {"await_appointment_approval": "await_appointment_approval", END: END},
    )
    graph.add_edge("await_appointment_approval", END)
    graph.add_conditional_edges(
        "chequebook_node",
        route_after_chequebook,
        {"await_chequebook_approval": "await_chequebook_approval", END: END},
    )
    graph.add_edge("await_chequebook_approval", END)
    graph.add_conditional_edges(
        "passbook_node",
        route_after_passbook,
        {"await_passbook_approval": "await_passbook_approval", END: END},
    )
    graph.add_edge("await_passbook_approval", END)
    graph.add_edge("faq_attempt_node", "faq_grade_node")
    graph.add_conditional_edges(
        "faq_grade_node",
        route_after_grade,
        {
            END: END,
            "faq_attempt_node": "faq_attempt_node",
            "insufficient_info_node": "insufficient_info_node",
        },
    )
    graph.add_edge("insufficient_info_node", END)

    return graph.compile(checkpointer=checkpointer)
