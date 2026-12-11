"""Tool-calling Banking Assistant agent (replaces rag_service for M17+).

Flow per turn:
  1. Load session memory (last N messages).
  2. Snapshot the current auth stage - this selects the allowed tool set.
  3. Build the prompt: system + stage context + history + current user msg.
  4. Hand the messages to the compiled LangGraph (``agent_graph.py``),
     which runs the call-model/execute-tools loop (hard cap at
     MAX_TOOL_ROUNDS) and returns the final transcript.
  5. Return the final answer with metadata (latency, model, any sources
     from search_banking_knowledge if invoked).

``session_id`` is InjectedToolArg on every tool, so the LLM cannot pass
a session other than its own.

Pass 2 - human-in-the-loop appointment approval
-------------------------------------------------
The graph can now PAUSE mid-turn (``langgraph.types.interrupt()``,
inside ``agent_graph.await_appointment_approval``) to ask the
authenticated customer to explicitly approve a fully-staged
appointment before anything is reserved/persisted. That pause has to
survive to the customer's NEXT chat message - a completely separate
``answer()`` call, quite possibly after the app itself restarted - so
two things changed from Pass 1:

  - The graph is compiled with a MongoDB-backed checkpointer
    (``langgraph_checkpoint_mongodb.MongoDBSaver``), not the in-memory
    one, specifically so a pending approval is durable. It writes to
    its OWN ``checkpoints``/``checkpoint_writes`` collections in the
    same database - never ``chat_messages``, which has a different
    schema and write pattern entirely.
  - ``answer()`` now checks, at the TOP of every turn, whether THIS
    session has a pending interrupt (``interrupt_state.py``, a
    chat_sessions sub-document mirroring how auth_state/
    appointment_state already work). If so, it resumes that exact
    paused graph execution with the user's raw reply
    (``Command(resume=...)``) instead of starting a fresh one.

Security: a pending interrupt is tied to the customer_id that was
authenticated when it was created. If the session's current auth no
longer matches (logged out, or a different customer logged in on the
same session_id), the resume is refused and the interrupt is dropped -
the turn falls through to a normal fresh invocation instead. Within
the graph itself, ``confirm_pending_appointment`` separately re-checks
that the staged details haven't changed since the customer was shown
them (see ``services/appointment/appointment_service.py``).

Pending-intent replay (login-interrupt continuity)
-----------------------------------------------------
Separately from the appointment-approval interrupt above: whenever the
user asks for something while anon (``"book an appointment"``,
``"what's my balance"``, ...), that request gets captured
(``pending_intent.py``, same chat_sessions-sub-document pattern) the
moment the stage is still "anon". It's overwritten by each subsequent
anon-stage message EXCEPT a bare account-type answer ("Savings", "2",
...), which is login mechanics, not an independent request - so the
captured text settles on the last substantive thing the user actually
asked for, right before the login menu/phone/OTP mechanics took over.

The moment a turn's stage transitions awaiting_otp -> authenticated
(login just succeeded), ``answer()`` checks for a captured intent and,
if present, clears it and runs a SECOND internal turn through the
graph using it as the question - as if the user had just re-sent their
original request - then concatenates both replies into one answer, so
the customer sees the login confirmation AND the continuation in one
go instead of being asked "how can I help?" and having to repeat
themselves. Cleared early (on ``cancel_authentication``/``logout``) so
a stale request never replays against an unrelated later login.
"""
from __future__ import annotations

import threading
import time
from typing import Optional, Sequence
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.types import Command

from config.settings import settings
from database.mongo_client import get_client
from prompts.agent_system_prompt import BANKING_AGENT_SYSTEM_PROMPT
from schemas.chat_schemas import ChatResponse
from services import auth
from services.chatbot import interrupt_state, pending_intent
from services.chatbot.agent_graph import MAX_TOOL_ROUNDS, build_agent_graph
from services.chatbot.llm_factory import (
    build_llm_pair,
    model_chain_summary,
)
from services.guardrails import check_output
from utils.logger import get_logger

logger = get_logger(__name__)

GROUNDED_ANSWER_MARKER = "Note: based on illustrative sample content."

# Bare login-menu answers - never let these overwrite a captured
# pending_intent (see answer()'s capture step and the module docstring
# above). Loose/simple on purpose: worst case a message that happens
# to be exactly one of these words with no other context is skipped
# from capture, which is a narrow, low-harm edge case.
_ACCOUNT_TYPE_WORDS = {
    "savings", "current", "salary", "home loan", "fixed deposit",
    "1", "2", "3", "4", "5",
}


def _looks_like_account_type_answer(text: str) -> bool:
    return (text or "").strip().lower() in _ACCOUNT_TYPE_WORDS


def _classify_tier(model_name: str) -> str:
    """Return the fallback-chain tier that produced ``model_name``.

    Compares against the configured primary / Groq-fallback / Gemini
    model names from ``.env``. Normalises Google's "models/foo" prefix
    since langchain_google_genai returns both forms.
    """
    if not model_name:
        return "unknown"
    name = model_name.replace("models/", "")
    if name == settings.groq_model_primary:
        return "primary"
    if name == settings.groq_model_fallback:
        return "fallback"
    if settings.gemini_model and name == settings.gemini_model:
        return "gemini"
    return "unknown"


def _extract_model_name(response) -> str:
    """Best-effort read of the model that produced ``response``.

    LangChain chat models usually attach the model name under
    ``response_metadata["model_name"]`` (Groq) or
    ``response_metadata["model"]`` (Gemini). Fall back to the
    configured primary when neither key is present.
    """
    meta = getattr(response, "response_metadata", None) or {}
    for key in ("model_name", "model", "model_id"):
        if meta.get(key):
            return str(meta[key])
    return settings.groq_model_primary

ACCOUNT_TYPE_CHIPS = [
    "Savings", "Current", "Salary", "Home Loan", "Fixed Deposit",
]
AUTHENTICATED_CHIPS = [
    "What's my balance?",
    "Show my recent transactions",
    "Show my account details",
    "Book an appointment",
    # "Others" opens the secondary chip row in the UI (cheque book,
    # passbook, lost card, switch account). It's a client-side toggle,
    # NOT a prompt submitted to the agent.
    "Others",
    "Log me out",
]


def _compute_suggested_replies(
    *,
    session_id: str,
    tools_called: list[str],
    answer_text: str,
) -> list[str]:
    """Pick clickable chips to render under the bot's reply.

    Rules of thumb:
      - Post-turn stage == anon AND bot asked about account type -> 5 account chips
      - Post-turn stage == authenticated, no booking in progress -> common data-lookup chips
      - Mid-appointment booking -> no chips at all. Showing "What's my
        balance?"/"Log me out" etc. while the bot is waiting for a
        specific answer (a branch, a date) is actively misleading -
        clicking one would derail the booking instead of answering
        what was actually asked.
      - Phone/OTP stages -> no chips (we never pre-fill credentials)
    """
    stage = auth.get_auth_state(session_id).stage
    if stage == "anon":
        lowered = answer_text.lower()
        if "which account" in lowered or "savings" in lowered and "current" in lowered:
            return list(ACCOUNT_TYPE_CHIPS)
        return []
    if stage == "authenticated":
        from services.appointment import get_appointment_state
        if get_appointment_state(session_id).stage in ("collecting", "awaiting_approval"):
            return []
        return list(AUTHENTICATED_CHIPS)
    # awaiting_phone / awaiting_otp: do not suggest credentials as chips.
    return []


def _stage_context_message(session_id: str) -> SystemMessage:
    """A directive instruction describing the current stage.

    Placed AFTER history + just before the user's current message so the
    LLM sees it as the most-recent system guidance. Each stage names the
    tool the LLM should call for the expected user input.
    """
    state = auth.get_auth_state(session_id)
    if state.stage == "authenticated":
        from repositories.account_repository import AccountRepository
        from repositories.customer_repository import CustomerRepository
        customer = (
            CustomerRepository().find_by_id(state.authenticated_customer_id)
            if state.authenticated_customer_id else None
        )
        who = customer.holder_name if customer else "the user"
        # Include ALL accounts this customer owns so the LLM knows
        # which switch_account_type targets are valid without a round
        # trip. Lightweight - at most 5 rows per customer.
        other_types: list[str] = []
        if state.authenticated_customer_id:
            all_accs = AccountRepository().find_by_customer(
                state.authenticated_customer_id
            )
            for a in all_accs:
                if a.account_type != state.authenticated_account_type:
                    other_types.append(a.account_type_display)
        other_types_str = (
            ", ".join(other_types) if other_types else "none"
        )
        msg = (
            "CURRENT STAGE = authenticated. "
            f"The user is logged in as {who} for the "
            f"{state.authenticated_account_type} account "
            f"({state.authenticated_account_number}). "
            f"Other account types they own on this same phone: "
            f"{other_types_str}. "
            "For account-data questions call the appropriate data tool. "
            "For a switch to one of the other account types above call "
            "switch_account_type (no new OTP). For logout intent call "
            "logout. For general policy questions call "
            "search_banking_knowledge. For EMI / loan math call "
            "calculate_loan_emi. For service requests (cheque book, "
            "passbook, block card) call the matching request tool. For "
            "booking a branch appointment (or meeting a bank officer) "
            "call book_appointment, passing whichever of purpose/"
            "branch/date/time the user has given you so far - it's "
            "fine to pass just one or two at a time. Do NOT re-ask for "
            "phone or OTP."
        )
        from services.appointment import get_appointment_state
        appt_state = get_appointment_state(session_id)
        if appt_state.stage == "awaiting_approval":
            # Normal path: the graph's await_appointment_approval node
            # handles this turn directly via interrupt()/resume and
            # never re-enters call_model at all, so this branch is only
            # a defensive fallback (e.g. a pending interrupt record got
            # dropped/expired while this stage was somehow left set).
            msg += (
                " An appointment summary was already shown to the user "
                "and is awaiting their yes/no - do NOT call "
                "book_appointment again. If they've clearly answered "
                "yes or no here, call book_appointment once more with "
                "no new details to re-evaluate the pending request."
            )
        elif appt_state.stage == "collecting":
            still_needed = [
                label for label, value in (
                    ("the purpose of the visit", appt_state.pending_purpose),
                    ("which branch", appt_state.pending_branch),
                    ("the date", appt_state.pending_date),
                    ("the time", appt_state.pending_time),
                )
                if not value
            ]
            still_needed_str = ", ".join(still_needed) or "nothing, ready to confirm"
            msg += (
                " An appointment booking is already IN PROGRESS - "
                f"still missing: {still_needed_str}. Ask the user for "
                "just that (don't re-ask for details already given), "
                "then call book_appointment again with the new piece "
                "filled in. If they want to stop, call cancel_appointment."
            )
    elif state.stage == "awaiting_phone":
        msg = (
            "CURRENT STAGE = awaiting_phone. "
            "The user already chose account type "
            f"'{state.pending_account_type}'. You are now waiting for a "
            "10-digit phone number. If their message contains 10 "
            "consecutive digits (possibly with spaces or hyphens or a "
            "'+91' prefix), extract just the 10 digits and call "
            "submit_phone(phone=<digits>). If they clearly want to "
            "abandon the login ('cancel', 'nevermind', 'stop'), call "
            "cancel_authentication. Do NOT re-ask for account type - "
            "that's already set. Do NOT present any menu. "
            "IMPORTANT: After submit_phone returns successfully, STOP "
            "immediately and reply with its status message asking for "
            "the OTP. Do NOT also call submit_otp in the same turn - "
            "wait for the user's next message to receive the OTP."
        )
    elif state.stage == "awaiting_otp":
        from services.auth.masking import mask_phone
        msg = (
            "CURRENT STAGE = awaiting_otp. "
            f"Phone {mask_phone(state.pending_phone or '')} is verified "
            f"for a {state.pending_account_type} account. You are now "
            "waiting for a 4-digit OTP. If the user's message contains "
            "4 consecutive digits, extract them and call "
            "submit_otp(otp=<digits>). If they clearly want to cancel, "
            "call cancel_authentication. Do NOT re-ask for phone or "
            "account type. Do NOT present a menu. After submit_otp "
            "returns, respond to the user with the tool's status "
            "message and STOP - do not call any further tool in the "
            "same turn (tool availability will change)."
        )
    else:
        msg = (
            "CURRENT STAGE = anon. "
            "If the user wants to access their account data ('my "
            "balance', 'my account', 'my transactions'), FIRST ask them "
            "to pick an account type using a numbered menu (1. Savings, "
            "2. Current, 3. Salary, 4. Home Loan, 5. Fixed Deposit). "
            "If they have ALREADY told you the account type in their "
            "message, call start_account_access directly - no menu "
            "needed. For general policy/FAQ questions call "
            "search_banking_knowledge."
        )
    return SystemMessage(content=msg)


class AgentService:
    def __init__(self) -> None:
        # Keep primary + fallbacks SEPARATE so we can bind tools to each
        # before chaining. If we bound tools to a RunnableWithFallbacks
        # directly, only the primary would receive them - when it 429s
        # the fallback would be invoked without a tools list, producing
        # a plain text reply with no tool_calls (and we'd loop forever).
        self._primary, self._fallback_models = build_llm_pair()
        logger.info(
            "Agent LLM pair built | primary+%s fallbacks=%s",
            type(self._primary).__name__,
            [type(m).__name__ for m in self._fallback_models],
        )
        # MongoDB-backed checkpointer (Pass 2) - durable across app
        # restarts/processes, required so a pending appointment
        # approval survives to the customer's next chat message. Own
        # dedicated collections (defaults: checkpoints/checkpoint_writes)
        # in the SAME app database - never chat_messages. For an
        # ordinary turn with no pending interrupt, a fresh thread_id is
        # still used per turn (see answer()), so the checkpointer only
        # meaningfully retains anything across turns for the narrow
        # appointment-approval window; chat_messages / the `history`
        # param remain the single source of conversational history.
        checkpointer = MongoDBSaver(get_client(), db_name=settings.mongodb_database)
        self._graph = build_agent_graph(
            self._primary, self._fallback_models, checkpointer=checkpointer,
        )

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------
    def answer(
        self,
        question: str,
        *,
        session_id: str,
        history: Optional[Sequence[BaseMessage]] = None,
    ) -> ChatResponse:
        """Run one agent turn. Returns a ``ChatResponse`` ready to persist.

        May internally run the graph TWICE: once for ``question``
        itself, and - only when this turn is the one where login just
        succeeded and there's a captured pending intent - a second
        time to replay that intent, with both replies concatenated
        into a single answer. See the module docstring.
        """
        started = time.perf_counter()
        logger.info(
            "Agent start | session=%s q=%r history_turns=%s",
            session_id, question, len(history) if history else 0,
        )

        stage_before = auth.get_auth_state(session_id).stage

        # Capture BEFORE running the graph - purely a function of this
        # turn's own text + the stage it arrived in, independent of
        # what the graph ends up doing with it.
        if stage_before == "anon" and not _looks_like_account_type_answer(question):
            pending_intent.save_pending_intent(session_id, question)

        response, is_paused, had_error = self._run_turn(
            question, session_id=session_id, history=history, allow_resume=True,
        )
        if is_paused or had_error:
            return self._finalize_latency(response, started)

        if "cancel_authentication" in response.tools_called or "logout" in response.tools_called:
            pending_intent.clear_pending_intent(session_id)

        stage_after = auth.get_auth_state(session_id).stage
        if stage_before == "awaiting_otp" and stage_after == "authenticated":
            saved_intent = pending_intent.get_pending_intent(session_id)
            if saved_intent:
                pending_intent.clear_pending_intent(session_id)
                logger.info(
                    "Replaying pending intent after login | session=%s "
                    "intent=%r",
                    session_id, saved_intent,
                )
                extended_history = list(history or []) + [
                    HumanMessage(content=question),
                    AIMessage(content=response.answer),
                ]
                continuation, _cont_paused, cont_error = self._run_turn(
                    saved_intent, session_id=session_id,
                    history=extended_history, allow_resume=False,
                )
                if cont_error:
                    logger.warning(
                        "Pending-intent replay failed | session=%s err=%s",
                        session_id, continuation.error,
                    )
                else:
                    response = ChatResponse(
                        answer=response.answer + "\n\n" + continuation.answer,
                        sources=continuation.sources,
                        latency_ms=0,  # overwritten by _finalize_latency
                        model_used=continuation.model_used,
                        model_tier=continuation.model_tier,
                        error=continuation.error,
                        tools_called=(
                            list(response.tools_called)
                            + list(continuation.tools_called)
                        ),
                        suggested_replies=continuation.suggested_replies,
                    )

        return self._finalize_latency(response, started)

    @staticmethod
    def _finalize_latency(response: ChatResponse, started: float) -> ChatResponse:
        """Overwrite latency_ms with the TOTAL wall-clock time for this
        user-facing turn (covers both internal graph calls when a
        pending-intent replay happened), not whichever sub-call's own
        internal timer happened to be reported last."""
        latency_ms = int((time.perf_counter() - started) * 1000)
        return response.model_copy(update={"latency_ms": latency_ms})

    def _run_turn(
        self,
        question: str,
        *,
        session_id: str,
        history: Optional[Sequence[BaseMessage]],
        allow_resume: bool,
    ) -> tuple[ChatResponse, bool, bool]:
        """Run ONE pass through the graph (fresh, or resuming a pending
        approval interrupt when ``allow_resume``) and return
        ``(response, is_paused, had_error)``. ``answer()`` calls this
        once normally, and a second time (with ``allow_resume=False``)
        to replay a captured pending intent right after login.
        """
        started = time.perf_counter()
        stage_before = auth.get_auth_state(session_id).stage

        tool_names_called: list[str] = []
        rounds_used = 0
        try:
            # Resume path: this session has a paused appointment-
            # approval interrupt. Only honor it if the CURRENT auth
            # still matches who it was created for - otherwise drop it
            # and fall through to a normal fresh turn (e.g. the
            # customer logged out, or a different customer is now on
            # this session_id). Skipped entirely for the pending-intent
            # replay sub-call (allow_resume=False) - that call is
            # always a fresh, synthetic turn.
            pending = interrupt_state.get_pending_interrupt(session_id) if allow_resume else None
            if pending is not None:
                current_auth = auth.get_auth_state(session_id)
                if (
                    current_auth.stage != "authenticated"
                    or current_auth.authenticated_customer_id != pending.customer_id
                ):
                    logger.warning(
                        "Dropping stale/mismatched pending interrupt | "
                        "session=%s",
                        session_id,
                    )
                    interrupt_state.clear_pending_interrupt(session_id)
                    pending = None

            if pending is not None:
                thread_id = pending.thread_id
                invoke_input = Command(resume=question)
            else:
                thread_id = f"{session_id}:{uuid4().hex}"
                # Build the base messages. Stage context goes AFTER
                # history so it's the latest system guidance the LLM
                # reads. Each FRESH turn gets its own thread_id so the
                # checkpointer's add_messages reducer never accumulates
                # across turns - conversational memory still comes
                # entirely from `history` (rebuilt fresh from
                # chat_messages by the caller), exactly as in Pass 1.
                base_messages: list[BaseMessage] = [
                    SystemMessage(content=BANKING_AGENT_SYSTEM_PROMPT),
                ]
                if history:
                    base_messages.extend(history)
                base_messages.append(_stage_context_message(session_id))
                base_messages.append(HumanMessage(content=question))
                invoke_input = {
                    "messages": base_messages,
                    "session_id": session_id,
                    "tool_names_called": [],
                    "appointment_outcome": None,
                    "appointment_fingerprint": None,
                    "rounds_used": 0,
                    "system_answered": False,
                }

            config = {
                "configurable": {"thread_id": thread_id},
                # 2 graph steps per tool round (call_model +
                # execute_tools), plus the approval/forced-final nodes
                # and some headroom.
                "recursion_limit": (MAX_TOOL_ROUNDS * 2) + 6,
            }
            self._graph.invoke(invoke_input, config=config)

            # .invoke()'s return value is NOT a reliable way to detect
            # a pause on this langgraph version - a resumed call that
            # pauses AGAIN (e.g. an unclear approval reply) can return
            # a bare None even though the graph is still paused.
            # get_state() is the reliable source: any task with a
            # non-empty .interrupts means still paused, and
            # .interrupts[0].value is the payload passed to interrupt().
            snapshot = self._graph.get_state(config)
            paused_tasks = [t for t in snapshot.tasks if t.interrupts]

            if paused_tasks:
                tool_names_called = list(
                    snapshot.values.get("tool_names_called") or []
                )
                customer_id = (
                    auth.get_auth_state(session_id).authenticated_customer_id or ""
                )
                interrupt_state.save_pending_interrupt(
                    session_id, thread_id=thread_id, customer_id=customer_id,
                )
                payload = paused_tasks[0].interrupts[0].value or {}
                latency_ms = int((time.perf_counter() - started) * 1000)
                answer_text = str(payload.get("prompt") or "")
                logger.info(
                    "Agent paused on interrupt | session=%s thread=%s",
                    session_id, thread_id,
                )
                return (
                    ChatResponse(
                        answer=answer_text,
                        sources=[],
                        latency_ms=latency_ms,
                        model_used="system",
                        model_tier="system",
                        tools_called=tool_names_called,
                        suggested_replies=[],
                    ),
                    True,
                    False,
                )

            interrupt_state.clear_pending_interrupt(session_id)
            final_state = snapshot.values
            messages = final_state["messages"]
            tool_names_called = list(final_state.get("tool_names_called") or [])
            rounds_used = final_state.get("rounds_used", 0)
            system_answered = bool(final_state.get("system_answered"))
            response = messages[-1]
        except Exception as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            logger.exception("Agent failure | latency_ms=%s", latency_ms)
            return (
                ChatResponse(
                    answer=(
                        "Our chat models are briefly unavailable. Please "
                        "try again in a moment."
                    ),
                    sources=[],
                    latency_ms=latency_ms,
                    model_used="error",
                    model_tier="error",
                    error=str(exc),
                    tools_called=list(tool_names_called),
                ),
                False,
                True,
            )

        latency_ms = int((time.perf_counter() - started) * 1000)
        answer_text = response.content if hasattr(response, "content") else ""
        if not isinstance(answer_text, str):
            answer_text = str(answer_text)

        # Output guardrail (credential-leak scrub).
        out = check_output(answer_text, had_relevant_context=True)
        if not out.allowed:
            logger.warning("Agent output blocked | reason=%s", out.reason)
            if system_answered:
                blocked_model, blocked_tier = "system", "system"
            else:
                blocked_model = _extract_model_name(response)
                blocked_tier = _classify_tier(blocked_model)
            return (
                ChatResponse(
                    answer=out.cleaned_answer,
                    sources=[],
                    latency_ms=latency_ms,
                    model_used=blocked_model,
                    model_tier=blocked_tier,
                    error=f"output:{out.reason}",
                    tools_called=list(tool_names_called),
                ),
                False,
                False,
            )

        # Suggest quick replies based on the POST-turn stage so chips
        # match what the bot just asked for.
        suggestions = _compute_suggested_replies(
            session_id=session_id,
            tools_called=tool_names_called,
            answer_text=out.cleaned_answer,
        )

        # Figure out which model in the fallback chain actually answered
        # the final turn so both logs and the UI can reflect it. A
        # system_answered turn never called an LLM at all (the
        # approval node's own deterministic confirm/cancel message) -
        # _extract_model_name would otherwise silently fall back to
        # "the configured primary model" since there's no real
        # response_metadata to read, which is simply wrong here.
        if system_answered:
            used_model_name = "system"
            tier = "system"
        else:
            used_model_name = _extract_model_name(response)
            tier = _classify_tier(used_model_name)

        if tier == "fallback":
            logger.warning(
                "LLM fallback used | model=%s (Groq primary unavailable)",
                used_model_name,
            )
        elif tier == "gemini":
            logger.warning(
                "LLM cross-provider fallback used | model=%s "
                "(both Groq models unavailable)",
                used_model_name,
            )

        logger.info(
            "Agent done | session=%s stage_before=%s rounds=%s tools=%s "
            "latency_ms=%s answered_len=%s suggestions=%s model=%s tier=%s",
            session_id, stage_before, rounds_used, tool_names_called,
            latency_ms, len(out.cleaned_answer), len(suggestions),
            used_model_name, tier,
        )

        return (
            ChatResponse(
                answer=out.cleaned_answer,
                # Sources shown only on grounded policy answers from
                # search_banking_knowledge. Simple, keeps the UI unchanged.
                sources=[],
                latency_ms=latency_ms,
                model_used=used_model_name,
                model_tier=tier,
                tools_called=list(tool_names_called),
                suggested_replies=suggestions,
            ),
            False,
            False,
        )


# Process-wide singleton so the model + retriever load once.
_agent_lock = threading.Lock()
_agent: Optional[AgentService] = None


def get_agent_service() -> AgentService:
    global _agent
    with _agent_lock:
        if _agent is None:
            _agent = AgentService()
        return _agent
