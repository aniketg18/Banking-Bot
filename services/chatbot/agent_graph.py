"""LangGraph ``StateGraph`` replacing the manual tool-calling loop that
used to live in ``AgentService.answer()`` (Pass 1), now extended with
a human-in-the-loop approval step for appointment booking (Pass 2).

Node shape mirrors the old ``for round in range(MAX_TOOL_ROUNDS): ...
else: <forced final reply>`` loop exactly:

  call_model     - bind the CURRENT stage's tools (re-read live from
                   ``auth.get_auth_state`` every round, never trusted
                   from checkpointed state - auth can change via paths
                   outside this graph) and invoke the LLM. On Groq's
                   tool_use_failed / "Tool call validation failed"
                   error, retry once without tools using the
                   fallback-aware chain (the old code's equivalent
                   branch referenced an undefined ``self._llm`` and
                   would have crashed - fixed here, not replicated).
  execute_tools  - run each requested tool with session_id injected
                   server-side, exactly like the old loop. Tools are
                   invoked via the full ``ToolCall``-shaped dict so the
                   return value is already a real ``ToolMessage``
                   (letting ``book_appointment``/``cancel_appointment``
                   expose their structured ``.artifact`` outcome without
                   changing ``.content`` for any other tool).
  await_appointment_approval (Pass 2) - reached only when a tool call
                   this round staged an appointment as fully valid
                   ("ready_to_confirm"). Pauses on a real
                   ``langgraph.types.interrupt()`` and relays the
                   staged summary to the authenticated customer
                   VERBATIM (no LLM rephrasing of a security-sensitive
                   confirmation). Re-prompts (via further interrupt()
                   calls, same node) on an unclear reply, up to
                   MAX_APPROVAL_REPROMPTS, then gives up and cancels.
                   On a clear yes/no, calls
                   confirm_pending_appointment()/cancel_appointment_
                   booking() and reports the deterministic result
                   directly, again without any LLM rephrasing.
  force_final    - the old loop's ``else:`` branch: once the round cap
                   is spent and the model still wants a tool, force one
                   last plain-text reply.

Edges:
  call_model -> END                           (no tool_calls)
  call_model -> execute_tools                 (has tool_calls, any
                                                 round)
  execute_tools -> await_appointment_approval  (appointment_outcome ==
                                                 "ready_to_confirm")
  execute_tools -> call_model                  (rounds_used < cap)
  execute_tools -> force_final                 (rounds_used >= cap)
  await_appointment_approval -> END
  force_final -> END

Requires a checkpointer that supports ``interrupt()`` pause/resume
across SEPARATE ``.invoke()`` calls (not just within one) - see
``agent_service.py``, which compiles this graph with a MongoDB-backed
one so a pending approval survives across chat turns (and app
restarts), never an in-memory one.
"""
from __future__ import annotations

import re
from typing import List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from services import auth
from services.chatbot.agent_state import AgentState
from tools import STAGE_TOOLS
from utils.logger import get_logger

logger = get_logger(__name__)

MAX_TOOL_ROUNDS = 6  # identical cap to the old manual loop
MAX_APPROVAL_REPROMPTS = 3  # same shape as auth's 3-attempt OTP cap

# Tool names whose structured artifact (from response_format=
# "content_and_artifact") is captured into state["appointment_outcome"].
_APPOINTMENT_TOOL_NAMES = {"book_appointment", "cancel_appointment"}

_TOOL_USE_FAILED_MARKERS = ("tool_use_failed", "Tool call validation failed")

_APPROVE_RE = re.compile(
    r"^\s*(yes|yeah|yep|yup|confirm(ed)?|go\s*ahead|sure|ok(ay)?|book\s*it)\b",
    re.IGNORECASE,
)
_REJECT_RE = re.compile(
    r"^\s*(no|nope|nah|cancel|don'?t|stop|never\s*mind|nevermind)\b",
    re.IGNORECASE,
)

# A local copy (deliberately NOT imported from custom_rag, which must
# stay fully decoupled from the LangChain agent) of the same shape of
# pattern custom_rag/tool_bridge.py uses to deterministically detect
# appointment intent. Used ONLY to decide when to force a tool call
# (see call_model's tool_choice logic below) - never to answer on its
# own, and never for routing/control-flow the way custom_rag uses it.
_APPOINTMENT_TRIGGER_RE = re.compile(
    r"\b(book|schedule|set\s*up|arrange)\b(?:\s+\S+){0,2}\s+(appointment|meeting|visit)\b|"
    r"\bmeet\s+(a\s+)?(bank\s+)?(officer|representative|staff)\b|"
    r"\bvisit\s+(the|a|my)\s+branch\b",
    re.IGNORECASE,
)


def _classify_decision(text: str) -> str:
    """Deterministic yes/no/unclear read of the customer's reply to an
    approval prompt - never the LLM's judgment call, consistent with
    how every other control-flow decision in this codebase (auth,
    appointment slot-filling) is a plain regex/if-else, not something
    an LLM decides."""
    t = (text or "").strip()
    if _APPROVE_RE.match(t):
        return "approve"
    if _REJECT_RE.match(t):
        return "reject"
    return "unclear"


def build_agent_graph(
    primary: BaseChatModel,
    fallback_models: List[BaseChatModel],
    *,
    checkpointer: Optional[BaseCheckpointSaver] = None,
):
    """Compile the graph once per ``AgentService`` instance, mirroring
    the old single ``build_llm_pair()`` call in ``__init__``.

    ``checkpointer`` defaults to an in-memory one (fine for ad-hoc use/
    tests, but loses any pending appointment approval on restart and
    can't be resumed from a different process). ``agent_service.py``
    passes a MongoDB-backed one explicitly for real use - see its
    module docstring for why a durable checkpointer matters here.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    def _current_stage_tools(session_id: str):
        """Re-read the LIVE auth stage and look up its tool set - same
        per-round re-bind the old loop did, since a tool call earlier
        in the SAME turn (e.g. submit_otp) can change the stage mid-turn.
        """
        current_stage = auth.get_auth_state(session_id).stage
        tools = STAGE_TOOLS.get(current_stage, STAGE_TOOLS["anon"])
        return current_stage, tools, {t.name: t for t in tools}

    def _with_tools(tools, tool_choice: Optional[str] = None):
        primary_with_tools = primary.bind_tools(tools, tool_choice=tool_choice)
        fallbacks_with_tools = [
            m.bind_tools(tools, tool_choice=tool_choice) for m in fallback_models
        ]
        return (
            primary_with_tools.with_fallbacks(fallbacks_with_tools)
            if fallbacks_with_tools
            else primary_with_tools
        )

    def _without_tools():
        return primary.with_fallbacks(fallback_models) if fallback_models else primary

    def call_model(state: AgentState) -> dict:
        session_id = state["session_id"]
        rounds_used = state.get("rounds_used", 0) + 1
        messages = state["messages"]
        current_stage, _tools, tools_by_name = _current_stage_tools(session_id)

        # Force a tool call (never a free-text guess) on the FIRST
        # round of a turn when appointment intent is clearly in play -
        # either a booking is already mid-flow, or the user's latest
        # message itself reads as "book an appointment...". This is
        # what stops the model from reasoning about a date/branch on
        # its own (e.g. guessing a day-of-week) instead of calling
        # book_appointment and letting the deterministic validator in
        # appointment_service.py actually check it. Only the FIRST
        # round is forced - once a tool has already returned a result
        # this turn, a plain-text reply relaying it is often correct
        # and must stay allowed.
        tool_choice = None
        if rounds_used == 1 and current_stage == "authenticated":
            from services.appointment import get_appointment_state
            appt_state = get_appointment_state(session_id)
            mid_appointment_flow = appt_state.stage in ("collecting", "awaiting_approval")
            last_human_text = next(
                (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
                "",
            )
            appointment_relevant = mid_appointment_flow or bool(
                _APPOINTMENT_TRIGGER_RE.search(str(last_human_text))
            )
            if appointment_relevant and any(
                t in _APPOINTMENT_TOOL_NAMES for t in tools_by_name
            ):
                tool_choice = "any"

        try:
            response = _with_tools(_tools, tool_choice=tool_choice).invoke(messages)
        except Exception as invoke_exc:
            err_text = str(invoke_exc)
            if not any(marker in err_text for marker in _TOOL_USE_FAILED_MARKERS):
                raise
            logger.warning(
                "Agent tool-use-failed | stage=%s tools=%s - retrying "
                "without tools",
                current_stage, list(tools_by_name.keys()),
            )
            corrective = SystemMessage(
                content=(
                    "Your previous tool call was invalid for the "
                    f"current stage ({current_stage}). The only "
                    f"tools available are: {sorted(tools_by_name.keys())}. "
                    "Respond with plain text now. If the user's intent "
                    "requires a tool you don't have, tell them clearly "
                    "what step they need to take instead."
                )
            )
            response = _without_tools().invoke(messages + [corrective])
            return {"messages": [corrective, response], "rounds_used": rounds_used}

        return {"messages": [response], "rounds_used": rounds_used}

    def execute_tools(state: AgentState) -> dict:
        session_id = state["session_id"]
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        current_stage, _tools, tools_by_name = _current_stage_tools(session_id)

        tool_messages: list[ToolMessage] = []
        tool_names_called: list[str] = []
        appointment_outcome = None
        appointment_fingerprint = None

        for tool_call in tool_calls:
            name = tool_call["name"]
            tool_names_called.append(name)

            if name not in tools_by_name:
                tool_messages.append(
                    ToolMessage(
                        content=(
                            f"Error: tool {name!r} is not available at "
                            f"this stage ({current_stage})."
                        ),
                        tool_call_id=tool_call.get("id", ""),
                        name=name,
                    )
                )
                continue

            # Inject session_id server-side, hidden from the LLM - same
            # as the old loop. Invoking via the full ToolCall-shaped
            # dict (rather than a plain args dict) returns a real
            # ToolMessage, which is what exposes .artifact for
            # response_format="content_and_artifact" tools while
            # leaving .content identical for every other tool.
            call_with_session = {
                **tool_call,
                "args": {
                    **(tool_call.get("args") or {}),
                    "session_id": session_id,
                },
            }
            try:
                tool_message = tools_by_name[name].invoke(call_with_session)
            except Exception as exc:
                logger.exception("Tool %s raised", name)
                tool_message = ToolMessage(
                    content=f"Error running tool {name}: {exc}",
                    tool_call_id=tool_call.get("id", ""),
                    name=name,
                )

            if name in _APPOINTMENT_TOOL_NAMES:
                artifact = getattr(tool_message, "artifact", None)
                if artifact:
                    appointment_outcome = artifact
                    if artifact == "ready_to_confirm":
                        # Captured into STATE (not a local) right now,
                        # while it's guaranteed fresh - this exact
                        # snapshot must survive unchanged across the
                        # interrupt() pause in await_appointment_approval,
                        # which re-runs from the top on every resume.
                        # See agent_state.py's docstring.
                        from services.appointment import (
                            get_appointment_state,
                            pending_fields,
                        )
                        appointment_fingerprint = pending_fields(
                            get_appointment_state(session_id)
                        )

            tool_messages.append(tool_message)

        return {
            "messages": tool_messages,
            "tool_names_called": tool_names_called,
            "appointment_outcome": appointment_outcome,
            "appointment_fingerprint": appointment_fingerprint,
        }

    def await_appointment_approval(state: AgentState) -> dict:
        """Pause for the authenticated customer's explicit yes/no on
        the appointment ``execute_tools`` just staged as fully valid.
        Relays the tool's own deterministic summary verbatim (never
        rephrased by the LLM) and, likewise, reports the final
        confirm/cancel result verbatim - this is a security/financial
        confirmation step, not a place to let the LLM paraphrase
        reference IDs or dates.
        """
        session_id = state["session_id"]
        summary_text = state["messages"][-1].content
        fingerprint = state.get("appointment_fingerprint") or {}

        prompt = summary_text
        for _ in range(MAX_APPROVAL_REPROMPTS):
            decision_text = interrupt(
                {"kind": "appointment_approval", "prompt": prompt}
            )
            decision = _classify_decision(decision_text)

            if decision == "approve":
                from services.appointment import confirm_pending_appointment
                result = confirm_pending_appointment(
                    session_id, expected_fields=fingerprint,
                )
                return {
                    "messages": [AIMessage(content=result.user_message)],
                    "appointment_outcome": result.outcome,
                    "system_answered": True,
                }

            if decision == "reject":
                from services.appointment import cancel_appointment_booking
                result = cancel_appointment_booking(session_id)
                return {
                    "messages": [AIMessage(content=result.user_message)],
                    "appointment_outcome": result.outcome,
                    "system_answered": True,
                }

            prompt = (
                "Sorry, I didn't quite catch that. Please reply 'yes' "
                "to confirm the appointment above, or 'no' to cancel it."
            )

        # Exhausted re-prompts - treat as abandoned, not approved.
        logger.info(
            "Appointment approval abandoned after %s unclear replies | "
            "session=%s",
            MAX_APPROVAL_REPROMPTS, session_id,
        )
        from services.appointment import cancel_appointment_booking
        result = cancel_appointment_booking(session_id)
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I didn't get a clear yes or no, so I haven't "
                        "booked this appointment. " + result.user_message
                    )
                )
            ],
            "appointment_outcome": result.outcome,
            "system_answered": True,
        }

    def force_final(state: AgentState) -> dict:
        forced = SystemMessage(
            content=(
                "You've used your tool-call budget for this turn. "
                "Produce a final plain-text reply now without any more "
                "tool calls."
            )
        )
        response = _without_tools().invoke(state["messages"] + [forced])
        return {"messages": [forced, response]}

    def route_after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        return "execute_tools" if tool_calls else END

    def route_after_tools(state: AgentState) -> str:
        if state.get("appointment_outcome") == "ready_to_confirm":
            return "await_appointment_approval"
        if state.get("rounds_used", 0) >= MAX_TOOL_ROUNDS:
            return "force_final"
        return "call_model"

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("await_appointment_approval", await_appointment_approval)
    graph.add_node("force_final", force_final)
    graph.set_entry_point("call_model")
    graph.add_conditional_edges(
        "call_model", route_after_model, {"execute_tools": "execute_tools", END: END},
    )
    graph.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {
            "await_appointment_approval": "await_appointment_approval",
            "call_model": "call_model",
            "force_final": "force_final",
        },
    )
    graph.add_edge("await_appointment_approval", END)
    graph.add_edge("force_final", END)

    return graph.compile(checkpointer=checkpointer)
