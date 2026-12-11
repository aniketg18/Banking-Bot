"""Appointment-booking state machine.

Deterministic flow, invoked by BOTH pipelines (never by an LLM
directly - see custom_rag/appointment_extraction.py and
tools/appointment_tools.py for the two thin callers). Mirrors
services/auth/auth_service.py's shape on purpose:

    idle
     |
     | book_appointment(purpose=?, branch=?, date=?, time=?)
     |  -> validates whichever args were given, merges into pending_*
     v
    collecting  (repeat - fields fill in over however many turns)
     |
     | once purpose + branch + date + time are ALL present and valid
     | -> atomically reserve a seat in the slot
     v
    idle  (reset immediately on success - "confirmed" is a one-turn
           outcome, never a persisted stage; see models/appointment_state.py)

Every validation below is plain if/else - no exceptions used for
control flow, only to catch a date/time parsing library failing on
genuinely unparseable text.

Pass 2 (LangGraph human-in-the-loop) split
-------------------------------------------
``book_appointment()`` used to validate AND reserve+persist in one
atomic call. It's now a thin composition of two separately-callable
halves, so the LangChain agent's graph can pause for the authenticated
customer's explicit approval BETWEEN them, without touching
custom_rag at all:

  stage_appointment(...)              - validate + merge pending_*.
                                         Returns "ready_to_confirm"
                                         instead of booking anything
                                         once all 4 slots are valid.
  confirm_pending_appointment(...)    - the actual reserve_slot +
                                         insert + reset-to-idle tail.
                                         Re-validates slot availability
                                         itself (a slot open when the
                                         summary was shown may not
                                         still be open when approval
                                         comes back minutes later).

``book_appointment()`` calls stage_appointment() then immediately
confirm_pending_appointment() - identical outcomes/messages to before,
for custom_rag and any other direct caller. Only
``tools/appointment_tools.py`` (the LangChain tool) calls
stage_appointment() on its own and lets the graph decide when (or
whether) to call confirm_pending_appointment().
"""
from __future__ import annotations

import re
from datetime import date as date_cls, datetime, timedelta, timezone
from typing import Optional

from dateutil import parser as dateutil_parser

from models.appointment_state import AppointmentState
from models.banking_appointment import BankingAppointment
from repositories.account_repository import AccountRepository
from repositories.appointment_repository import AppointmentRepository
from repositories.appointment_slot_repository import AppointmentSlotRepository
from services import auth
from services.appointment.schemas import AppointmentActionResult
from utils.ids import generate_id, utc_now
from utils.logger import get_logger

logger = get_logger(__name__)

SLOTS_PER_HOUR = 3                 # stand-in for "N staff available at once"
BUSINESS_HOUR_START = 9            # 9 AM
BUSINESS_HOUR_END = 17             # 5 PM (last bookable start hour is 16)
MAX_DAYS_AHEAD = 60
CLOSED_WEEKDAY = 6                 # Sunday (datetime.weekday(): Mon=0 .. Sun=6

LOGIN_REQUIRED_MSG = (
    "You'll need to log in first. Which account would you like to "
    "access - Savings, Current, Salary, Home Loan, or Fixed Deposit?"
)

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_RELATIVE_DAYS = {"today": 0, "tonight": 0, "tomorrow": 1}
_TIME_HINT_RE = re.compile(r"\d|noon|midnight|\bam\b|\bpm\b", re.IGNORECASE)

# Pulls out ONLY a well-formed time token - e.g. "3pm", "3:30 pm",
# "15:00", "noon" - and nothing else. Every alternative requires
# either an am/pm marker, a ":MM" component, or a literal noon/
# midnight, same reasoning as the function's own docstring already
# gives for refusing vague phrasing like "morning": a bare hour
# number alone ("4") is just as ambiguous (4 AM or 4 PM?) and must
# never be guessed either.
#
# The negative lookbehind excludes any digit that's glued to a
# stray symbol (a dash, @, #, etc. with no separating space) - this
# is what actually matters: dateutil's fuzzy parser doesn't raise on
# input like "-3apm" or "-2@30pm", it just can't find a recognizable
# TIME token in them and silently falls back to returning the
# unmodified default hour (9:00) while reinterpreting the stray
# digits as something else entirely (a day-of-month, in the "-3apm"
# case) - a parse that LOOKS successful but is actually meaningless.
# Requiring the token to start cleanly (start-of-string or
# whitespace) closes that gap: neither garbled string matches
# anything below, so both correctly fall through to "ask again"
# instead of booking a silently-wrong time.
_TIME_EXTRACT_RE = re.compile(
    r"(?<![\w@#$%^&*\-+=/\\.])(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)\b|"
    r"(?<![\w@#$%^&*\-+=/\\.])(\d{1,2}):(\d{2})\b|"
    r"\bnoon\b|\bmidnight\b",
    re.IGNORECASE,
)

# Appointment "purpose" is free text a human bank employee will
# eventually read and that gets echoed back verbatim in the
# confirmation message AND persisted to banking_appointments - it
# must never be allowed to silently carry profanity or a literal
# threat through to either place. Deliberately a plain keyword list
# (no ML classifier) - fast, dependency-free, and transparent about
# exactly what it catches; it isn't meant to be exhaustive, just to
# stop the clearly egregious cases from being accepted as a
# legitimate business purpose.
_BLOCKED_PURPOSE_RE = re.compile(
    r"\bf+u+c+k+\w*\b|\bf\*+ck\w*\b|\bsh[i1]t\w*\b|\bb[i1]tch\w*\b|"
    r"\ba[s$]+h[o0]le\w*\b|\bbastard\w*\b|\bmotherf\w*\b|\bc[u\*]nt\w*\b|"
    r"\bd[i1]ck(?:head)?\w*\b|\bwh[o0]re\w*\b|\bslut\w*\b|\br[a@]pe\w*\b|"
    r"\bnigg\w*\b|\bf[a@]gg?[o0]t\w*\b|"
    r"\bkill\s+(you|him|her|them|myself|everyone)\b|"
    r"\b(rob|robbing|robbery)\b.{0,20}\bbank\b|"
    r"\bbomb\w*\b|\bterroris[mt]\w*\b|\bhijack\w*\b|\bhostage\w*\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
#  AppointmentState persistence (sub-doc on chat_sessions, mirrors auth)
# ---------------------------------------------------------------------------
def _sessions():
    from database.mongo_client import get_db
    return get_db()["chat_sessions"]


def get_appointment_state(session_id: str) -> AppointmentState:
    if not session_id:
        return AppointmentState(stage="idle")
    row = _sessions().find_one(
        {"session_id": session_id}, {"appointment_state": 1},
    )
    sub = (row or {}).get("appointment_state")
    if not sub:
        return AppointmentState(stage="idle")
    return AppointmentState(**sub)


def _save_appointment_state(session_id: str, state: AppointmentState) -> None:
    state.updated_at = utc_now()
    _sessions().update_one(
        {"session_id": session_id},
        {"$set": {"appointment_state": state.model_dump()}},
    )


# ---------------------------------------------------------------------------
#  Parsing + validation helpers - all plain functions, no exceptions
#  used for branching (only to catch dateutil failing on nonsense text)
# ---------------------------------------------------------------------------
_BRANCH_FILLER_WORDS = {
    "branch", "the", "a", "an", "at", "in", "near", "nearby", "office",
    # Generic location vocabulary - these happen to also appear inside
    # a couple of real branch names ("Delhi Connaught Place"), but
    # they're common English words, not what actually DISTINGUISHES
    # one branch from another. Without excluding them, unrelated
    # input like "nonexistent place" would spuriously match "Place"
    # from "Connaught Place" on a single shared generic word.
    "place", "city", "road", "area", "center", "centre", "nagar",
    "town", "zone", "sector", "colony",
}


def _match_branch(raw: str) -> Optional[str]:
    """Word-overlap match against real branch names already seeded on
    banking_accounts - e.g. "baner branch" or just "andheri" both
    match "Pune Baner" / "Mumbai Andheri East".

    Plain substring matching isn't enough here: "baner branch" is
    NOT a substring of "pune baner" (or vice versa) even though it
    obviously refers to the same place, because people append the
    word "branch" itself when naming one. Stripping filler words and
    comparing the remaining words against each branch name's words
    handles that. Returns None (ambiguous) rather than guessing when
    two branches tie on the same overlap - e.g. a bare "mumbai" alone
    matches four different branches equally well.
    """
    text = (raw or "").strip().lower()
    if not text:
        return None
    input_words = {
        w for w in re.findall(r"[a-z]+", text) if w not in _BRANCH_FILLER_WORDS
    }
    if not input_words:
        return None

    branches = AccountRepository().collection.distinct("branch")
    scored: list[tuple[int, str]] = []
    for b in branches:
        branch_words = set(re.findall(r"[a-z]+", b.lower()))
        overlap = len(input_words & branch_words)
        if overlap > 0:
            scored.append((overlap, b))
    if not scored:
        return None
    scored.sort(key=lambda pair: -pair[0])
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None  # ambiguous - e.g. bare "mumbai" matches several equally
    return scored[0][1]


def _known_branches_display() -> str:
    branches = sorted(set(AccountRepository().collection.distinct("branch")))
    return ", ".join(branches) if branches else "(no branches on file)"


def _parse_date(raw: str) -> Optional[str]:
    """Best-effort parse of a free-text date into "YYYY-MM-DD".

    Handles relative terms (today/tomorrow/this Friday/next Monday)
    with plain date arithmetic FIRST - deliberately not left to the
    LLM or to dateutil, since exact date math is a well-known LLM
    weak spot and dateutil doesn't understand relative phrases at
    all. Falls back to dateutil's fuzzy parser for anything else
    (e.g. "25 Nov", "2026-11-25", "Nov 25th").
    """
    text = (raw or "").strip().lower()
    if not text:
        return None
    today = datetime.now(timezone.utc).date()

    if text in _RELATIVE_DAYS:
        return (today + timedelta(days=_RELATIVE_DAYS[text])).isoformat()
    if text == "day after tomorrow":
        return (today + timedelta(days=2)).isoformat()

    m = re.match(r"^(next|this)\s+(\w+)$", text)
    if m and m.group(2) in _WEEKDAYS:
        target = _WEEKDAYS[m.group(2)]
        delta = (target - today.weekday()) % 7
        if delta == 0:
            delta = 7  # naming a weekday always means the NEXT one, never today
        if m.group(1) == "next":
            delta += 7
        return (today + timedelta(days=delta)).isoformat()

    try:
        dt = dateutil_parser.parse(
            text, fuzzy=True,
            default=datetime.combine(today, datetime.min.time()),
        )
        resolved = dt.date()
        if resolved < today:
            # A bare "DD Mon" with no year defaults to the CURRENT
            # year, which lands in the past whenever the named month
            # has already passed this year (e.g. saying "14 Jan" in
            # December resolves to the January that already
            # happened). Roll forward one year - a genuinely past
            # date (not just an unspecified-year date) still gets
            # correctly rejected afterwards by _date_in_range, just
            # for being too far ahead instead of too far behind.
            try:
                resolved = resolved.replace(year=resolved.year + 1)
            except ValueError:
                pass  # Feb 29 rolling into a non-leap year - leave as-is
        return resolved.isoformat()
    except (ValueError, OverflowError, TypeError):
        return None


def _date_rejection_reason(iso_date: str) -> Optional[str]:
    """Return the SPECIFIC reason a date can't be booked, or None if
    it's fine. A single generic "pick a date within 60 days" message
    used to cover three different reasons (already past, too far
    ahead, or a Sunday) - vague enough that even the LLM relaying it
    sometimes guessed the wrong reason back to the user. Naming the
    actual reason removes the guesswork."""
    today = datetime.now(timezone.utc).date()
    try:
        d = date_cls.fromisoformat(iso_date)
    except ValueError:
        return "that date couldn't be parsed"
    if d < today:
        return "that date has already passed"
    if d > today + timedelta(days=MAX_DAYS_AHEAD):
        return f"please pick a date within the next {MAX_DAYS_AHEAD} days"
    if d.weekday() == CLOSED_WEEKDAY:
        return "branches are closed on Sundays - please pick Monday to Saturday"
    return None


def _parse_time(raw: str) -> Optional[str]:
    """Best-effort parse of a free-text time into "HH:00", snapped to
    the hour (the slot-capacity model is per-hour, not per-minute).

    Deliberately refuses to guess on purely vague phrasing ("morning",
    "afternoon", "sometime") - those have no single correct hour, and
    guessing one risks silently booking the wrong time. Only attempts
    a parse when the text actually contains a digit or a recognisable
    time word (am/pm/noon/midnight).
    """
    text = (raw or "").strip().lower()
    if not text or not _TIME_HINT_RE.search(text):
        return None
    match = _TIME_EXTRACT_RE.search(text)
    if not match:
        # Contains a digit/am/pm/noon/midnight SOMEWHERE (passed the
        # hint check above) but not in a shape that's actually a
        # time - e.g. "-3apm", "-2@30pm", or a bare ambiguous "4".
        # Ask again rather than letting dateutil's fuzzy parser guess.
        return None
    # dateutil's parser doesn't actually recognise the bare words
    # "noon"/"midnight" (it raises ValueError on them) despite
    # _TIME_HINT_RE/_TIME_EXTRACT_RE both accepting them - a
    # pre-existing gap found while fixing the garbage-input issue
    # above, not something the extraction regex above caused.
    if match.group(0) == "noon":
        return "12:00"
    if match.group(0) == "midnight":
        return "00:00"
    try:
        dt = dateutil_parser.parse(
            match.group(0), fuzzy=True, default=datetime(2000, 1, 1, 9, 0),
        )
    except (ValueError, OverflowError, TypeError):
        return None
    hour = dt.hour + (1 if dt.minute >= 30 else 0)
    return f"{hour % 24:02d}:00"


def _time_in_business_hours(hhmm: str) -> bool:
    try:
        hour = int(hhmm.split(":")[0])
    except (ValueError, IndexError):
        return False
    return BUSINESS_HOUR_START <= hour < BUSINESS_HOUR_END


def _display_date(iso_date: str) -> str:
    try:
        return date_cls.fromisoformat(iso_date).strftime("%A, %d %b %Y")
    except ValueError:
        return iso_date


def _display_time(hhmm: str) -> str:
    try:
        return datetime.strptime(hhmm, "%H:%M").strftime("%I:%M %p").lstrip("0")
    except ValueError:
        return hhmm


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------
def pending_fields(state: AppointmentState) -> dict:
    """Snapshot of the four scratch fields, used as the "fingerprint"
    an approval must match - see ``confirm_pending_appointment``'s
    ``expected_fields``."""
    return {
        "purpose": state.pending_purpose,
        "branch": state.pending_branch,
        "date": state.pending_date,
        "time": state.pending_time,
    }


def stage_appointment(
    session_id: str,
    *,
    purpose: Optional[str] = None,
    branch: Optional[str] = None,
    date: Optional[str] = None,
    time: Optional[str] = None,
) -> AppointmentActionResult:
    """Validate + merge whichever slots were provided this turn. Safe
    to call repeatedly - already-valid pending fields are never
    discarded just because this turn's message didn't repeat them.

    Never reserves a slot or writes to banking_appointments - once all
    four slots are valid and present, returns "ready_to_confirm" and
    stops. Callers that want the old one-shot behavior should use
    ``book_appointment`` instead, which calls this and then
    ``confirm_pending_appointment`` immediately.
    """
    auth_state = auth.get_auth_state(session_id)
    if auth_state.stage != "authenticated" or not auth_state.authenticated_account_number:
        return AppointmentActionResult(
            outcome="login_required", user_message=LOGIN_REQUIRED_MSG,
        )

    state = get_appointment_state(session_id)
    problems: list[str] = []

    if purpose:
        p = purpose.strip()
        if _BLOCKED_PURPOSE_RE.search(p):
            logger.warning(
                "Appointment purpose rejected (offensive/threatening "
                "content) | session=%s",
                session_id,
            )
            problems.append(
                "the purpose of your visit - please rephrase it without "
                "offensive or threatening language"
            )
        elif p and len(p) <= 200:
            state.pending_purpose = p
        else:
            problems.append(
                "the purpose of your visit (keep it under 200 characters)"
            )

    if branch:
        matched = _match_branch(branch)
        if matched:
            state.pending_branch = matched
        else:
            problems.append(
                f"the branch - I couldn't match '{branch}'. "
                f"Known branches: {_known_branches_display()}"
            )

    if date:
        parsed_date = _parse_date(date)
        if parsed_date is None:
            problems.append(
                f"the date - I couldn't understand '{date}'. "
                "Try something like '25 Nov' or 'next Monday'."
            )
        else:
            reason = _date_rejection_reason(parsed_date)
            if reason:
                problems.append(f"the date - {reason}.")
            else:
                state.pending_date = parsed_date

    if time:
        parsed_time = _parse_time(time)
        if parsed_time is None:
            problems.append(
                f"the time - I couldn't understand '{time}'. "
                "Try something like '3 PM' or '15:00'."
            )
        elif not _time_in_business_hours(parsed_time):
            problems.append(
                "the time - our branches take appointments between "
                "9 AM and 5 PM."
            )
        else:
            state.pending_time = parsed_time

    state.stage = "collecting"
    _save_appointment_state(session_id, state)

    if problems:
        logger.info(
            "Appointment booking | session=%s needs_clarification=%s",
            session_id, problems,
        )
        return AppointmentActionResult(
            outcome="needs_clarification",
            user_message="Could you clarify: " + "; ".join(problems) + "?",
            appointment_state=state,
        )

    missing = []
    if not state.pending_purpose:
        missing.append("the purpose of your visit")
    if not state.pending_branch:
        missing.append("which branch")
    if not state.pending_date:
        missing.append("the date")
    if not state.pending_time:
        missing.append("the time")

    if missing:
        return AppointmentActionResult(
            outcome="awaiting_more_info",
            user_message="Sure - I just need " + ", ".join(missing) + ".",
            appointment_state=state,
        )

    # All four present and individually valid - ready, but NOT booked
    # yet. Mark the stage distinctly so a session can't be mistaken
    # for a plain in-progress "collecting" one.
    state.stage = "awaiting_approval"
    _save_appointment_state(session_id, state)
    logger.info(
        "Appointment ready to confirm | session=%s branch=%s date=%s time=%s",
        session_id, state.pending_branch, state.pending_date, state.pending_time,
    )
    return AppointmentActionResult(
        outcome="ready_to_confirm",
        user_message=(
            "Here's what I have for your appointment:\n"
            f"  Purpose: {state.pending_purpose}\n"
            f"  Branch: {state.pending_branch}\n"
            f"  Date: {_display_date(state.pending_date)}\n"
            f"  Time: {_display_time(state.pending_time)}\n"
            "Shall I go ahead and book this? Reply 'yes' to confirm or "
            "'no' to cancel."
        ),
        appointment_state=state,
    )


def confirm_pending_appointment(
    session_id: str,
    *,
    expected_fields: Optional[dict] = None,
) -> AppointmentActionResult:
    """Reserve the slot and persist the appointment for whatever is
    currently staged on this session. This is the only place that
    writes to ``banking_appointments`` - always re-checks slot
    capacity itself, never trusts that a slot shown as available in an
    earlier summary is still available now.

    ``expected_fields`` (optional): when given, must match the
    session's CURRENT pending_* fields exactly (see ``pending_fields``)
    or the booking is refused with "details_changed" instead of
    proceeding. This is the approval-integrity check for the LangChain
    graph's human-in-the-loop flow - an approval is only honored for
    the exact details the customer actually saw and agreed to, never
    for anything that may have changed underneath it since.
    """
    auth_state = auth.get_auth_state(session_id)
    if auth_state.stage != "authenticated" or not auth_state.authenticated_account_number:
        return AppointmentActionResult(
            outcome="login_required", user_message=LOGIN_REQUIRED_MSG,
        )

    state = get_appointment_state(session_id)

    if expected_fields is not None and pending_fields(state) != expected_fields:
        logger.warning(
            "Appointment approval details mismatch | session=%s "
            "expected=%s actual=%s",
            session_id, expected_fields, pending_fields(state),
        )
        return AppointmentActionResult(
            outcome="details_changed",
            user_message=(
                "The appointment details changed since I last showed "
                "you a summary, so I didn't book anything. Please "
                "review and confirm again."
            ),
            appointment_state=state,
        )

    missing = (
        not state.pending_purpose or not state.pending_branch
        or not state.pending_date or not state.pending_time
    )
    if missing:
        return AppointmentActionResult(
            outcome="awaiting_more_info",
            user_message="There's no appointment ready to confirm yet.",
            appointment_state=state,
        )

    # All four present - try to claim the slot. Always re-checked here,
    # never assumed from an earlier staging step.
    reserved = AppointmentSlotRepository().reserve_slot(
        state.pending_branch, state.pending_date, state.pending_time,
        SLOTS_PER_HOUR,
    )
    if not reserved:
        state.pending_date = None
        state.pending_time = None
        state.stage = "collecting"
        _save_appointment_state(session_id, state)
        logger.info(
            "Appointment slot full | session=%s branch=%s date=%s time=%s",
            session_id, state.pending_branch, state.pending_date, state.pending_time,
        )
        return AppointmentActionResult(
            outcome="slot_full",
            user_message=(
                "That slot is fully booked. Could you share a "
                "different date or time? (Your branch and purpose are "
                "still saved.)"
            ),
            appointment_state=state,
        )

    now = utc_now()
    appt = BankingAppointment(
        appointment_id=generate_id("appt"),
        customer_id=auth_state.authenticated_customer_id or "",
        account_number=auth_state.authenticated_account_number,
        branch=state.pending_branch,
        purpose=state.pending_purpose,
        appointment_date=state.pending_date,
        appointment_time=state.pending_time,
        status="scheduled",
        created_at=now,
    )
    AppointmentRepository().insert(appt)

    # Reset immediately - "confirmed" lives only in this turn's
    # outcome, never persisted as a stage. See module docstring.
    cleared = AppointmentState(stage="idle")
    _save_appointment_state(session_id, cleared)

    logger.info(
        "Appointment confirmed | session=%s appointment_id=%s branch=%s "
        "date=%s time=%s",
        session_id, appt.appointment_id, appt.branch,
        appt.appointment_date, appt.appointment_time,
    )
    return AppointmentActionResult(
        outcome="confirmed",
        user_message=(
            "Your appointment is confirmed.\n"
            f"  Reference: {appt.appointment_id}\n"
            f"  Branch: {appt.branch}\n"
            f"  Date: {_display_date(appt.appointment_date)}\n"
            f"  Time: {_display_time(appt.appointment_time)}\n"
            f"  Purpose: {appt.purpose}\n"
            "We look forward to seeing you."
        ),
        appointment_state=cleared,
        appointment_id=appt.appointment_id,
    )


def book_appointment(
    session_id: str,
    *,
    purpose: Optional[str] = None,
    branch: Optional[str] = None,
    date: Optional[str] = None,
    time: Optional[str] = None,
) -> AppointmentActionResult:
    """Advance (or complete) an appointment booking by however many
    slots were provided this turn, in one call - the original,
    unchanged entry point used by custom_rag and (indirectly) by the
    LangChain tool's own convenience wrapper. Identical observable
    behavior to before the Pass 2 split: validates/merges slots, and
    the moment all four are valid, reserves + persists immediately,
    with no separate approval step.
    """
    staged = stage_appointment(
        session_id, purpose=purpose, branch=branch, date=date, time=time,
    )
    if staged.outcome != "ready_to_confirm":
        return staged
    return confirm_pending_appointment(session_id)


def cancel_appointment_booking(session_id: str) -> AppointmentActionResult:
    """Abort an in-progress booking (stage "collecting" or, for the
    LangChain graph's approval flow, "awaiting_approval" - a rejected
    approval is just a cancel). Mirrors auth.cancel_authentication -
    never touches anything already confirmed, because nothing is
    written to banking_appointments until the flow is already
    complete."""
    state = get_appointment_state(session_id)
    if state.stage not in ("collecting", "awaiting_approval"):
        return AppointmentActionResult(
            outcome="nothing_to_cancel",
            user_message="There's no appointment booking in progress.",
            appointment_state=state,
        )
    cleared = AppointmentState(stage="idle")
    _save_appointment_state(session_id, cleared)
    return AppointmentActionResult(
        outcome="cancelled",
        user_message="Okay, I've cancelled that appointment request. What else can I help with?",
        appointment_state=cleared,
    )
