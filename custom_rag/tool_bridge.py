"""Tool-calling branch for the custom pipeline - keyword-matched, no LLM.

Reuses two things directly, exactly as scoped:
  - ``services/auth/*`` - the banking auth state machine. Pure business
    logic, never depended on LangChain, so reusing it isn't "reusing
    the LangChain pipeline" - it's reusing the bank's login rules.
  - ``tools/*`` functions - called via their ``.invoke()`` method
    (the normal way to call a ``@tool``-wrapped function directly,
    with no LLM, no ``bind_tools``, no agent loop involved).

WHICH specific tool to call is decided here by keyword matching, not
an LLM - consistent with the greeting router's keyword-based design.
"""
from __future__ import annotations

import re

from services import auth
from services.appointment import book_appointment, cancel_appointment_booking
from services.auth.masking import extract_digits
from tools import (
    get_my_account_details,
    get_my_balance,
    get_my_transactions,
    list_my_accounts,
    logout,
    report_lost_card,
    request_cheque_book,
    request_passbook,
)

ACCOUNT_TYPE_PATTERNS: dict[str, str] = {
    "savings": r"\bsavings?\b",
    "current": r"\bcurrent\b",
    "salary": r"\bsalary\b",
    "home_loan": r"\bhome\s*loan\b",
    "fixed_deposit": r"\bfixed\s*deposit|fd\b",
}

LOGOUT_RE = re.compile(
    r"\blog\s*(me\s+)?out\b|\bsign\s*(me\s+)?out\b|\blogout\b",
    re.IGNORECASE,
)
CANCEL_RE = re.compile(r"\b(cancel|nevermind|never\s*mind|stop)\b", re.IGNORECASE)
BALANCE_RE = re.compile(r"\bbalance|how\s+much\s+(do\s+i\s+have|money)\b", re.IGNORECASE)
TRANSACTIONS_RE = re.compile(r"\btransactions?|activity|statement\b", re.IGNORECASE)
ACCOUNT_DETAILS_RE = re.compile(
    r"\baccount\s+details?\b|\bfull\s+details?\b|\bmy\s+details?\b|"
    r"\b(give|show)\s+me\s+(the\s+)?details?\b",
    re.IGNORECASE,
)
# Explicit intent to change which account is "active" - NOT just any
# sentence that happens to mention an account-type word. Required so
# "check my savings banlance" (typo on "balance") can't fall through
# every specific-action regex above and land here, where a bare
# mention of "savings" used to be read as "switch to savings" and
# silently return "you're already on your Savings account" instead of
# a useful answer.
SWITCH_ACCOUNT_RE = re.compile(
    r"\b(switch|change|move|go)\s+to\b|\buse\s+my\b|\baccess\s+my\b",
    re.IGNORECASE,
)
LIST_ACCOUNTS_RE = re.compile(
    r"\bwhat\s+accounts?\s+do\s+i\s+have|\ball\s+(my\s+)?accounts?\b|"
    r"\bhow\s+many\s+accounts?\s+(do\s+)?i\s+have\b",
    re.IGNORECASE,
)
# A bare "\bpassbook\b" used to match ANY sentence containing that
# word anywhere - including "order pizza for me in passbook", which
# actually submitted a real request to banking_service_requests from
# nonsense input. These now require a request-signal word (need/want/
# request/req/get/send/give/order/issue/apply) to appear within a few
# words of "cheque book"/"passbook", in either order - close enough to
# plausibly belong to the same request, not just co-occurring
# somewhere in an unrelated sentence.
_REQUEST_SIGNAL = r"(?:need|want|like|req(?:uest)?|require|get|send|give|order|issue|apply)"
CHEQUE_BOOK_RE = re.compile(
    rf"\b{_REQUEST_SIGNAL}\b(?:\s+\S+){{0,3}}\s+(?:cheque|check)\s*book\b|"
    rf"\b(?:cheque|check)\s*book\b(?:\s+\S+){{0,3}}\s+\b{_REQUEST_SIGNAL}\b",
    re.IGNORECASE,
)
PASSBOOK_RE = re.compile(
    rf"\b{_REQUEST_SIGNAL}\b(?:\s+\S+){{0,3}}\s+passbook\b|"
    rf"\bpassbook\b(?:\s+\S+){{0,3}}\s+\b{_REQUEST_SIGNAL}\b",
    re.IGNORECASE,
)
LOST_CARD_RE = re.compile(r"\blost\s+(my\s+)?card|stolen\s+card|block\s+(my\s+)?card\b", re.IGNORECASE)
APPOINTMENT_RE = re.compile(
    # (?:\s+\S+){0,2} tolerates filler words between the verb and the
    # noun - "book ANOTHER appointment", "book a NEW appointment" -
    # not just the bare article "a"/"an" that used to be required.
    r"\b(book|schedule|set\s*up|arrange)\b(?:\s+\S+){0,2}\s+(appointment|meeting|visit)\b|"
    r"\bmeet\s+(a\s+)?(bank\s+)?(officer|representative|staff)\b|"
    r"\bvisit\s+(the|a|my)\s+branch\b",
    re.IGNORECASE,
)

_4_DIGIT_RE = re.compile(r"\b\d{4}\b")


def match_account_type(text: str) -> str | None:
    for acct_type, pattern in ACCOUNT_TYPE_PATTERNS.items():
        if re.search(pattern, text, re.IGNORECASE):
            return acct_type
    return None


# Backwards-compatible private alias (same function).
_match_account_type = match_account_type


def _extract_10_digit_phone(text: str) -> str | None:
    digits = extract_digits(text)
    return digits if len(digits) == 10 else None


def _extract_4_digit(text: str) -> str | None:
    m = _4_DIGIT_RE.search(text)
    return m.group() if m else None


def _is_switch_request(user_text: str) -> bool:
    """True when the user clearly means 'switch my active account',
    not just mentioning an account-type word in passing.

    Two cases count as a real switch request:
      - the WHOLE message is just the account type, nothing else to
        disambiguate ("savings", "my savings account") - a bare
        mention like this IS the request, and this must keep working
        (it's how a logged-in user quickly jumps accounts).
      - an explicit switch verb is present anywhere ("switch to",
        "use my", "access my").

    Anything longer that merely CONTAINS an account-type word - e.g.
    "check my savings balance" - must NOT count. That's a request
    about a specific account, not a request to change which one is
    active, even though both sentences contain the word "savings".
    """
    stripped = user_text.strip()
    if len(stripped.split()) <= 3 and match_account_type(stripped):
        return True
    return bool(SWITCH_ACCOUNT_RE.search(user_text))


def looks_like_appointment_trigger(text: str) -> bool:
    """Deterministic check for "the user wants to start booking an
    appointment" - used as its own pre-classifier tier in
    pipeline_service.py, the SAME priority level as
    _looks_like_bare_auth_input/_looks_like_definitional_question.

    This has to be checked BEFORE the embedding classifier, not just
    inside handle_tool_calling's authenticated branch - otherwise a
    fresh "book an appointment..." message only ever reaches this
    regex if classify_intent already guessed "tool_calling" on its
    own, which it won't reliably do for every phrasing. Exactly the
    same lesson as lost-card/passbook needing their own deterministic
    triggers earlier this session.
    """
    return bool(APPOINTMENT_RE.search(text))


def handle_appointment_flow(user_text: str, session_id: str) -> str:
    """Dispatcher for the appointment-booking flow - the one place in
    this file that uses an LLM, and only for slot EXTRACTION (see
    custom_rag/appointment_extraction.py's docstring for exactly why
    that's safe). Whether to call this function at all is decided
    deterministically (looks_like_appointment_trigger, the mid-flow
    check in pipeline_service.py, or the APPOINTMENT_RE check inside
    handle_tool_calling below) - never by the LLM.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated":
        # Not logged in yet - reuse the existing login state machine
        # exactly as every other action does, rather than spending an
        # LLM extraction call on a user who isn't authenticated yet.
        return handle_tool_calling(user_text, session_id)

    if CANCEL_RE.search(user_text):
        return cancel_appointment_booking(session_id).user_message

    from custom_rag.appointment_extraction import extract_appointment_slots
    from services.appointment import get_appointment_state

    state = get_appointment_state(session_id)
    known = {
        "purpose": state.pending_purpose,
        "branch": state.pending_branch,
        "date": state.pending_date,
        "time": state.pending_time,
    }
    extracted = extract_appointment_slots(user_text, known)
    result = book_appointment(
        session_id,
        purpose=extracted["purpose"],
        branch=extracted["branch"],
        date=extracted["date"],
        time=extracted["time"],
    )
    return result.user_message


def handle_tool_calling(user_text: str, session_id: str) -> str:
    """Deterministic, keyword-routed dispatcher for the account-action
    branch. Returns the final reply text (already formatted - these
    tool outputs are templated strings, no LLM pass needed for pure
    data lookups, which also means zero hallucination risk here)."""
    state = auth.get_auth_state(session_id)
    stage = state.stage

    if stage == "awaiting_phone":
        phone = _extract_10_digit_phone(user_text)
        if phone:
            return auth.submit_phone(session_id, phone).user_message
        acct_type = _match_account_type(user_text)
        if acct_type:
            return auth.pick_account_type(session_id, acct_type).user_message
        if CANCEL_RE.search(user_text):
            auth.cancel_authentication(session_id)
            return "Login cancelled. What else can I help with?"
        return "Please share your 10-digit registered phone number."

    if stage == "awaiting_otp":
        otp = _extract_4_digit(user_text)
        if otp:
            return auth.submit_otp(session_id, otp).user_message
        if CANCEL_RE.search(user_text):
            auth.cancel_authentication(session_id)
            return "Login cancelled. What else can I help with?"
        return "Please share the 4-digit OTP you received."

    if stage == "authenticated":
        if LOGOUT_RE.search(user_text):
            return logout.invoke({"session_id": session_id})
        if BALANCE_RE.search(user_text):
            return get_my_balance.invoke({"session_id": session_id})
        if TRANSACTIONS_RE.search(user_text):
            return get_my_transactions.invoke({"session_id": session_id, "limit": 5})
        if ACCOUNT_DETAILS_RE.search(user_text):
            return get_my_account_details.invoke({"session_id": session_id})
        if LIST_ACCOUNTS_RE.search(user_text):
            return list_my_accounts.invoke({"session_id": session_id})
        if CHEQUE_BOOK_RE.search(user_text):
            return request_cheque_book.invoke(
                {"session_id": session_id, "number_of_leaves": 25}
            )
        if PASSBOOK_RE.search(user_text):
            return request_passbook.invoke({"session_id": session_id})
        if LOST_CARD_RE.search(user_text):
            last4 = _extract_4_digit(user_text)
            if last4:
                return report_lost_card.invoke(
                    {"session_id": session_id, "last_4_digits": last4}
                )
            return "Please share the last 4 digits of the card you'd like to block."
        if APPOINTMENT_RE.search(user_text):
            return handle_appointment_flow(user_text, session_id)
        if _is_switch_request(user_text):
            acct_type = _match_account_type(user_text)
            if acct_type:
                return auth.switch_authenticated_account(session_id, acct_type).user_message
        return (
            "I can help with your balance, recent transactions, account "
            "details, cheque book, passbook, reporting a lost card, or "
            "booking a branch appointment. What would you like?"
        )

    # stage == "anon"
    acct_type = _match_account_type(user_text)
    if acct_type:
        return auth.start_phone_verification(session_id, acct_type).user_message
    return (
        "Which account would you like to access? Savings, Current, "
        "Salary, Home Loan, or Fixed Deposit."
    )
