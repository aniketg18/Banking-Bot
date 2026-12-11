"""Entry point for ``langgraph_pipeline`` - ``answer(question,
session_id)``, same call shape as ``custom_rag.pipeline_service.answer``
so the controller-level branch is a one-liner.

Memory model (read this before touching anything else in this file):
this pipeline's checkpointer IS its conversation memory - a STABLE
``thread_id`` per session (``f"langgraph:{session_id}"``), and every
turn's ``graph.invoke()`` call sends ONLY the new ``HumanMessage``, so
``add_messages`` naturally accumulates the growing conversation. BUT
every OTHER state field (intent, the whole FAQ retry loop's scratch
fields, the final answer) is explicit PER-TURN scratch work, not
memory - and because LangGraph merges whatever you pass as `invoke()`
input into the EXISTING checkpointed state (not replacing it), those
fields MUST be explicitly reset to their initial values on every
single call below. Forgetting this would silently carry stale values
like ``faq_attempts`` across turns and corrupt the retry budget.

Pending-intent replay (login-interrupt continuity) - added after
testing surfaced it missing here: this pipeline had the exact same gap
``services/chatbot/agent_service.py`` had before it was fixed there -
asking "book an appointment" while anon, logging in, then getting "how
can I help?" instead of the booking continuing. Reuses
``services.chatbot.pending_intent`` directly (NOT duplicated) - unlike
the routing/decision logic elsewhere in this package, that module is
pure, generic chat_sessions persistence with zero pipeline-specific
behavior in it, the same category as services/auth and
services/appointment, which this package already shares freely.
Capture/replay logic itself IS pipeline-specific (adapted below for
the checkpointer-as-memory design - no manual history rebuilding
needed, the SAME thread_id's checkpoint already has the prior turn's
messages by the time the replay runs).

Appointment approval (interrupt()-based) - added after the user asked
for the same human-in-the-loop concept used by the main agent's Pass
2. Reuses ``services.chatbot.interrupt_state`` directly for the same
reason as ``pending_intent`` above - pure, generic chat_sessions
persistence with zero pipeline-specific logic. Resume detection uses
the SAME ``get_state().tasks[].interrupts`` technique proven in
``services/chatbot/agent_service.py`` - ``.invoke()``'s own return
value is unreliable for this on the installed langgraph version (a
resumed call that pauses again can return a bare ``None`` even though
it's still paused).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from langgraph_pipeline.checkpointer import build_checkpointer
from langgraph_pipeline.faq import MAX_FAQ_ATTEMPTS
from langgraph_pipeline.graph import build_pipeline_graph
from services import auth
from services.chatbot import interrupt_state, pending_intent
from services.guardrails.input_guard import check_input
from services.guardrails.output_guard import check_output
from utils.logger import get_logger

logger = get_logger(__name__)

PIPELINE_NAME = "langgraph"

# Bare login-menu answers - must never overwrite a captured
# pending_intent (own copy of the same tiny check agent_service.py
# uses - small enough that duplicating it is simpler than importing
# from another pipeline's module for a 1-line helper).
_ACCOUNT_TYPE_WORDS = {
    "savings", "current", "salary", "home loan", "fixed deposit",
    "1", "2", "3", "4", "5",
}


def _looks_like_account_type_answer(text: str) -> bool:
    return (text or "").strip().lower() in _ACCOUNT_TYPE_WORDS

_PAUSE_KIND_TO_INTENT = {
    "appointment_approval": "appointment",
    "chequebook_approval": "chequebook",
    "passbook_approval": "passbook",
}

_ROUTE_DISPLAY_MAP = {
    "greeting": "greeting",
    "meta": "greeting",
    "thanks": "greeting",
    "goodbye": "greeting",
    "list_docs": "greeting",
    "tool_calling": "tool calling",
    "appointment": "tool calling",
    "chequebook": "tool calling",
    "passbook": "tool calling",
    "faq": "faq",
    "rejected": "rejected",
}


def _display_route(intent: str) -> str:
    return _ROUTE_DISPLAY_MAP.get(intent, intent)


@dataclass
class LanggraphPipelineResponse:
    answer: str
    pipeline: str = PIPELINE_NAME
    intent: str = ""
    route: str = ""
    latency_ms: int = 0
    error: str = ""
    sources: list = field(default_factory=list)


_lock = threading.Lock()
_graph = None


def _get_graph():
    global _graph
    with _lock:
        if _graph is None:
            checkpointer = build_checkpointer()
            _graph = build_pipeline_graph(checkpointer)
        return _graph


def _recursion_limit() -> int:
    # 2 graph steps per FAQ attempt (faq_attempt_node + faq_grade_node),
    # up to MAX_FAQ_ATTEMPTS of them, plus classify/greeting/tool/
    # appointment/insufficient_info and some headroom. A separate,
    # additional backstop - NOT the retry-counting mechanism (that's
    # faq_attempts in state, checked explicitly in route_after_grade).
    return (MAX_FAQ_ATTEMPTS * 2) + 6


def _fresh_input(text: str, session_id: str) -> dict:
    """The full per-turn scratch-field reset (see module docstring) -
    used for every FRESH invoke, never for a resume (a resume passes
    ``Command(resume=...)`` instead, which doesn't go through this at
    all)."""
    return {
        "messages": [HumanMessage(content=text)],
        "session_id": session_id,
        "intent": None,
        "faq_query": None,
        "faq_chunks": None,
        "faq_answer": None,
        "faq_attempts": 0,
        "faq_grade_reason": None,
        "faq_grade_kind": None,
        "answer": None,
        "appointment_outcome": None,
        "appointment_fingerprint": None,
        "chequebook_outcome": None,
        "chequebook_leaves": None,
        "passbook_outcome": None,
    }


def _invoke_and_extract(graph, invoke_input, config: dict) -> dict:
    """Run one graph step (fresh input or a ``Command(resume=...)``)
    and return a dict describing what happened. ``.invoke()``'s own
    return value is NOT reliable for detecting a pause on this
    langgraph version - get_state() is the only trustworthy source
    (see module docstring)."""
    graph.invoke(invoke_input, config=config)
    snapshot = graph.get_state(config)
    paused_tasks = [t for t in snapshot.tasks if t.interrupts]
    if paused_tasks:
        payload = paused_tasks[0].interrupts[0].value or {}
        return {
            "paused": True,
            "answer": str(payload.get("prompt") or ""),
            "kind": str(payload.get("kind") or "unknown"),
        }

    final_state = snapshot.values
    return {
        "paused": False,
        "answer": final_state.get("answer") or (
            "I couldn't produce an answer. Please try rephrasing."
        ),
        "intent": final_state.get("intent") or "",
        "had_context": bool(final_state.get("faq_chunks")),
    }


def answer(question: str, session_id: str) -> LanggraphPipelineResponse:
    started = time.perf_counter()
    logger.info(
        "[pipeline=langgraph] turn start | session=%s q=%r", session_id, question,
    )

    decision = check_input(question)
    if not decision.allowed:
        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "[pipeline=langgraph] input guardrail rejected | reason=%s",
            decision.reason,
        )
        return LanggraphPipelineResponse(
            answer=decision.user_message,
            intent="rejected",
            route=_display_route("rejected"),
            latency_ms=latency_ms,
            error=f"input:{decision.reason}",
        )

    cleaned = question.strip()
    graph = _get_graph()
    thread_id = f"langgraph:{session_id}"  # STABLE - this is the memory, see module docstring
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": _recursion_limit(),
    }

    # ---- Resume path: this session has a paused appointment approval ----
    pending = interrupt_state.get_pending_interrupt(session_id)
    if pending is not None:
        current_auth = auth.get_auth_state(session_id)
        if (
            current_auth.stage != "authenticated"
            or current_auth.authenticated_customer_id != pending.customer_id
        ):
            logger.warning(
                "[pipeline=langgraph] dropping stale/mismatched pending "
                "interrupt | session=%s",
                session_id,
            )
            interrupt_state.clear_pending_interrupt(session_id)
            pending = None

    # Capture BEFORE running the graph - purely a function of this
    # turn's own text + the stage it arrived in. Skipped on a resume
    # turn (a yes/no reply is never a new intent to capture).
    stage_before = auth.get_auth_state(session_id).stage
    if pending is None and stage_before == "anon" and not _looks_like_account_type_answer(cleaned):
        pending_intent.save_pending_intent(session_id, cleaned)

    try:
        if pending is not None:
            result = _invoke_and_extract(graph, Command(resume=cleaned), config)
        else:
            result = _invoke_and_extract(graph, _fresh_input(cleaned, session_id), config)

        if result["paused"]:
            customer_id = auth.get_auth_state(session_id).authenticated_customer_id or ""
            interrupt_state.save_pending_interrupt(
                session_id, thread_id=thread_id, customer_id=customer_id,
            )
            latency_ms = int((time.perf_counter() - started) * 1000)
            paused_intent = _PAUSE_KIND_TO_INTENT.get(result.get("kind", ""), "appointment")
            logger.info(
                "[pipeline=langgraph] paused on %s | session=%s",
                result.get("kind", "unknown"), session_id,
            )
            return LanggraphPipelineResponse(
                answer=result["answer"],
                intent=paused_intent,
                route=_display_route(paused_intent),
                latency_ms=latency_ms,
            )

        interrupt_state.clear_pending_interrupt(session_id)
        answer_text, intent, had_context = (
            result["answer"], result["intent"], result["had_context"],
        )

        stage_after = auth.get_auth_state(session_id).stage

        # Login was abandoned (cancel mid-phone/OTP) - drop whatever
        # was captured, it's moot now and must not replay later
        # against an unrelated future login.
        if stage_before in ("awaiting_phone", "awaiting_otp") and stage_after == "anon":
            pending_intent.clear_pending_intent(session_id)

        # Login just succeeded THIS turn - replay the captured intent,
        # if any, as a second turn on the SAME thread_id. No manual
        # history rebuilding needed: the checkpoint already has this
        # turn's OTP exchange by the time this runs.
        if stage_before == "awaiting_otp" and stage_after == "authenticated":
            saved_intent = pending_intent.get_pending_intent(session_id)
            if saved_intent:
                pending_intent.clear_pending_intent(session_id)
                logger.info(
                    "[pipeline=langgraph] replaying pending intent | "
                    "session=%s intent=%r",
                    session_id, saved_intent,
                )
                result2 = _invoke_and_extract(
                    graph, _fresh_input(saved_intent, session_id), config,
                )
                if result2["paused"]:
                    # The replayed intent itself completed a
                    # ready-to-confirm appointment - still need
                    # explicit approval, same as any other path.
                    customer_id = (
                        auth.get_auth_state(session_id).authenticated_customer_id or ""
                    )
                    interrupt_state.save_pending_interrupt(
                        session_id, thread_id=thread_id, customer_id=customer_id,
                    )
                    answer_text = answer_text + "\n\n" + result2["answer"]
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    paused_intent2 = _PAUSE_KIND_TO_INTENT.get(
                        result2.get("kind", ""), "appointment"
                    )
                    logger.info(
                        "[pipeline=langgraph] paused on %s (via replay) | "
                        "session=%s",
                        result2.get("kind", "unknown"), session_id,
                    )
                    return LanggraphPipelineResponse(
                        answer=answer_text,
                        intent=paused_intent2,
                        route=_display_route(paused_intent2),
                        latency_ms=latency_ms,
                    )
                answer_text = answer_text + "\n\n" + result2["answer"]
                intent = result2["intent"]
                had_context = result2["had_context"]
    except Exception as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.exception("[pipeline=langgraph] turn failed | latency_ms=%s", latency_ms)
        return LanggraphPipelineResponse(
            answer=(
                "Our chat models are briefly unavailable. Please try "
                "again in a moment."
            ),
            latency_ms=latency_ms,
            error=str(exc),
        )

    out = check_output(answer_text, had_relevant_context=had_context)
    final_answer = out.cleaned_answer

    latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "[pipeline=langgraph] turn done | session=%s intent=%s latency_ms=%s "
        "guardrail=%s",
        session_id, intent, latency_ms, out.reason,
    )
    return LanggraphPipelineResponse(
        answer=final_answer,
        intent=intent,
        route=_display_route(intent),
        latency_ms=latency_ms,
        error="" if out.allowed else f"output:{out.reason}",
    )
