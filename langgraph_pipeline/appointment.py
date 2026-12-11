"""Appointment booking for ``langgraph_pipeline`` - the previously
deferred piece, now added.

Now gated by an interrupt()-based approval step (graph.py's
``await_appointment_approval`` node), mirroring the main LangChain
agent's Pass 2 design: this module calls ``stage_appointment`` (not
the auto-confirming ``book_appointment``) and returns the structured
outcome alongside the message, so the graph can pause and ask the
authenticated customer to explicitly confirm before anything is
reserved/persisted. custom_rag is unaffected either way - it calls
``book_appointment`` directly, never this module.

OWN COPY of custom_rag/appointment_extraction.py's slot-extraction
approach (same decoupling reasoning as every other file in this
package), using services/chatbot/llm_factory.py's LangChain-based
LLM-with-fallback chain instead of a raw Groq SDK client - consistent
with how faq.py generates answers, since this pipeline isn't trying
to be LangChain-free.

Reuses services/appointment/appointment_service.py's book_appointment
directly (shared, generic, pipeline-agnostic service - the same one
custom_rag and the main agent's tool both ultimately call) - the
actual booking rules (date/time validation, slot capacity, etc.)
never need to be reimplemented here.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage

from services import appointment as appointment_service
from services import auth
from services.chatbot.llm_factory import build_llm_pair
from utils.logger import get_logger

logger = get_logger(__name__)

APPOINTMENT_RE = re.compile(
    r"\b(book|schedule|set\s*up|arrange)\b(?:\s+\S+){0,2}\s+(appointment|meeting|visit)\b|"
    r"\bmeet\s+(a\s+)?(bank\s+)?(officer|representative|staff)\b|"
    r"\bvisit\s+(the|a|my)\s+branch\b",
    re.IGNORECASE,
)
CANCEL_RE = re.compile(r"\b(cancel|nevermind|never\s*mind|stop)\b", re.IGNORECASE)


def looks_like_appointment_trigger(text: str) -> bool:
    return bool(APPOINTMENT_RE.search(text or ""))


_SYSTEM_PROMPT = """\
You extract appointment-booking details from a bank customer's message.

Return ONLY a JSON object with exactly these four keys: \
"purpose", "branch", "date", "time".

Rules:
- Use the RAW phrase the user said, verbatim, for any field they \
mentioned (e.g. "next monday", "3pm", "andheri", "loan consultation"). \
Do NOT convert, resolve, or calculate dates/times yourself - just \
copy the phrase.
- Use null (JSON null, not the string "null") for any field the \
user's CURRENT message does not mention, even if it's needed and \
even if it's visible in "already known" context below.
- Do not invent a value for a field that wasn't actually said.
- Respond with ONLY the JSON object - no explanation, no markdown \
code fences, no extra keys.
"""

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


class ExtractedSlots(TypedDict):
    purpose: Optional[str]
    branch: Optional[str]
    date: Optional[str]
    time: Optional[str]


_EMPTY: ExtractedSlots = {"purpose": None, "branch": None, "date": None, "time": None}

_lock = threading.Lock()
_primary = None
_fallbacks: Optional[list] = None


def _get_llm_chain():
    global _primary, _fallbacks
    with _lock:
        if _primary is None:
            _primary, _fallbacks = build_llm_pair()
    return _primary.with_fallbacks(_fallbacks) if _fallbacks else _primary


def _as_str_or_none(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() != "null" else None


def extract_appointment_slots(message: str, known: dict) -> ExtractedSlots:
    """Pull purpose/branch/date/time phrases out of ``message``. Never
    resolves relative dates/times itself (that's deliberately kept in
    services/appointment/appointment_service.py, plain Python, no
    LLM) - just copies whatever raw phrase the customer used."""
    still_needed = [k for k, v in known.items() if not v]
    user_content = (
        f"Already known so far: {json.dumps(known)}\n"
        f"Still needed: {', '.join(still_needed) or '(nothing - all set)'}\n"
        f"Customer's message: {message!r}"
    )
    try:
        response = _get_llm_chain().invoke(
            [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user_content)]
        )
        raw = response.content if isinstance(response.content, str) else str(response.content)
        cleaned = _JSON_FENCE_RE.sub("", raw).strip()
        parsed = json.loads(cleaned)
        result: ExtractedSlots = {
            "purpose": _as_str_or_none(parsed.get("purpose")),
            "branch": _as_str_or_none(parsed.get("branch")),
            "date": _as_str_or_none(parsed.get("date")),
            "time": _as_str_or_none(parsed.get("time")),
        }
        logger.info("langgraph_pipeline appointment extraction OK | extracted=%s", result)
        return result
    except Exception as exc:
        logger.warning("langgraph_pipeline appointment extraction failed | error=%s", exc)
        return dict(_EMPTY)  # type: ignore[return-value]


def handle_appointment_flow(user_text: str, session_id: str) -> tuple[str, str]:
    """Dispatcher for the appointment node. Returns ``(message,
    outcome)`` - ``outcome`` is one of the AppointmentOutcome values
    from services/appointment/schemas.py, or "login_redirect" for the
    not-yet-authenticated fallback case (not a real appointment
    outcome - signals "nothing to approve, the login flow handled
    this instead").

    Calls ``stage_appointment`` (NOT ``book_appointment``) so reaching
    "ready_to_confirm" never auto-books - graph.py's conditional edge
    reads this outcome and routes to the approval node instead.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated":
        from langgraph_pipeline.tool_bridge import handle_tool_calling
        return handle_tool_calling(user_text, session_id), "login_redirect"

    if CANCEL_RE.search(user_text):
        result = appointment_service.cancel_appointment_booking(session_id)
        return result.user_message, result.outcome

    from services.appointment import get_appointment_state
    appt_state = get_appointment_state(session_id)
    known = {
        "purpose": appt_state.pending_purpose,
        "branch": appt_state.pending_branch,
        "date": appt_state.pending_date,
        "time": appt_state.pending_time,
    }
    extracted = extract_appointment_slots(user_text, known)
    result = appointment_service.stage_appointment(
        session_id,
        purpose=extracted["purpose"],
        branch=extracted["branch"],
        date=extracted["date"],
        time=extracted["time"],
    )
    return result.user_message, result.outcome
