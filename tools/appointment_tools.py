"""LangChain tools for appointment booking.

Thin wrappers around ``services/appointment`` - the exact same shared,
deterministic logic the custom_rag pipeline calls directly via
``tool_bridge.handle_appointment_flow``. Nothing booking-specific is
implemented here; this file only translates between the LLM's
tool-call convention and the plain Python service functions.

One consolidated tool (``book_appointment``) rather than several
step-by-step ones like the login flow has - unlike phone-then-OTP,
there's no required ORDER between purpose/branch/date/time, so the
LLM can fill in one, several, or all four in a single call, and the
tool call simply be repeated on a later turn for whatever's still
missing.

Pass 2: this tool calls ``stage_appointment`` (validate + merge only),
NOT ``book_appointment`` (which would auto-reserve + persist). Once
all four slots are valid, ``agent_graph.py`` sees the "ready_to_confirm"
artifact and pauses on a real ``interrupt()`` for the authenticated
customer's explicit approval BEFORE anything is actually booked -
custom_rag is unaffected since it never calls this tool, it calls
``book_appointment`` directly.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.tools import InjectedToolArg, tool
from typing_extensions import Annotated

from services import appointment as appointment_service


@tool(response_format="content_and_artifact")
def book_appointment(
    session_id: Annotated[str, InjectedToolArg],
    purpose: Optional[str] = None,
    branch: Optional[str] = None,
    date: Optional[str] = None,
    time: Optional[str] = None,
) -> tuple[str, str]:
    """Book (or continue booking) a branch appointment for the
    authenticated customer.

    Call this as soon as the user expresses ANY intent to book an
    appointment, meet a bank officer, or visit a branch - pass
    whichever of the four details they've already given you in THIS
    message (they may give one, several, or all four at once). Do
    NOT wait to collect all four yourself first - the tool tells you
    exactly what's still missing in its reply, and you should ask the
    user for just that, then call this tool again next turn with the
    new piece filled in. Previously given details are remembered
    automatically - you never need to repeat them yourself.

    Dates and times may be given in natural language exactly as the
    user said them (e.g. "next Monday", "3pm", "25th Nov") - do not
    try to calculate or convert them yourself, the tool resolves them.

    If the booking can't be completed (unrecognised branch, invalid
    date/time, or the slot is fully booked), the tool's reply explains
    exactly what to ask the user to clarify - relay that, don't guess.

    Once purpose, branch, date and time are ALL valid, this does NOT
    book anything yet - it hands back a summary and a confirmation
    question. Relay that question to the user VERBATIM and wait; do
    not call this tool again yourself and do not ask your own
    confirmation question - the system handles the approval step
    directly.

    Args:
        purpose: What the visit is for, in the user's own words (e.g.
            "loan consultation", "open a new account"). Only pass this
            if mentioned in the CURRENT message.
        branch: Which branch, as the user said it (e.g. "Andheri",
            "the Baner branch"). Only pass if mentioned now.
        date: The date as the user said it, verbatim. Only pass if
            mentioned now.
        time: The time as the user said it, verbatim. Only pass if
            mentioned now.
    """
    # stage_appointment (not book_appointment): validates + merges but
    # never reserves/persists. See module docstring - the graph takes
    # over from "ready_to_confirm" and pauses for explicit approval.
    result = appointment_service.stage_appointment(
        session_id, purpose=purpose, branch=branch, date=date, time=time,
    )
    # content_and_artifact: content is the prose the LLM relays as
    # before; artifact is the structured outcome (e.g. "confirmed",
    # "needs_clarification") so graph-level logic can read it without
    # re-parsing the prose.
    return result.user_message, result.outcome


@tool(response_format="content_and_artifact")
def cancel_appointment(session_id: Annotated[str, InjectedToolArg]) -> tuple[str, str]:
    """Cancel an appointment booking that's currently in progress
    (i.e. the user has already given some details but hasn't finished).

    Call this when the user clearly wants to stop booking ("cancel",
    "nevermind", "forget the appointment"). Does nothing if there's no
    booking in progress, and never touches an appointment that's
    already been confirmed.
    """
    result = appointment_service.cancel_appointment_booking(session_id)
    return result.user_message, result.outcome
