"""Tool-calling node logic for ``langgraph_pipeline`` - keyword-matched,
no LLM, auth-stage-gated. OWN COPY of
``custom_rag/tool_bridge.py``'s dispatch logic (decoupling reasoning
in greeting.py's docstring applies here too).

Reuses two things directly, same as custom_rag does, and for the same
reason - these are shared, generic, pipeline-agnostic services, not
"the custom_rag pipeline":
  - ``services/auth/*`` - the banking auth state machine.
  - ``tools/*`` functions - called via their ``.invoke()`` method, no
    LLM, no ``bind_tools``, no agent loop. WHICH tool to call is
    decided here by regex, never by a model.

Auth-stage gating (important, do not weaken): ``handle_tool_calling``
branches on the session's LIVE ``auth.get_auth_state(session_id).stage``
FIRST, and only ever reaches the balance/transactions/account-details/
etc. branch when ``stage == "authenticated"``. An anon session can
only ever reach the account-type-selection branch, no matter what
tool-shaped words appear in their message - there is no path in this
function that lets an anon or mid-login session invoke an
authenticated-only tool. This mirrors ``tools/__init__.py``'s
``STAGE_TOOLS`` mapping exactly; it isn't a separate, parallel
permission system, it's the same one.

Scope note: appointment booking is deliberately NOT included in this
first pass (see langgraph_pipeline/__init__.py) - APPOINTMENT_RE/
handle_appointment_flow intentionally don't exist here yet.
"""
from __future__ import annotations

import re

from services import auth
from services.auth.masking import extract_digits
from tools import (
    get_my_account_details,
    get_my_balance,
    get_my_transactions,
    list_my_accounts,
    logout,
    report_lost_card,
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
SWITCH_ACCOUNT_RE = re.compile(
    r"\b(switch|change|move|go)\s+to\b|\buse\s+my\b|\baccess\s+my\b",
    re.IGNORECASE,
)
LIST_ACCOUNTS_RE = re.compile(
    r"\bwhat\s+accounts?\s+do\s+i\s+have|\ball\s+(my\s+)?accounts?\b|"
    r"\bhow\s+many\s+accounts?\s+(do\s+)?i\s+have\b",
    re.IGNORECASE,
)
# NOTE: cheque-book and passbook requests used to be matched here
# too, but those branches were removed - both now ALWAYS go through
# langgraph_pipeline/chequebook.py and langgraph_pipeline/passbook.py's
# interrupt()-based approval flows (classify_node checks their
# trigger functions before this dispatcher is ever reached), so there
# is exactly one place either can be decided, not two drifting copies.
LOST_CARD_RE = re.compile(r"\blost\s+(my\s+)?card|stolen\s+card|block\s+(my\s+)?card\b", re.IGNORECASE)

_4_DIGIT_RE = re.compile(r"\b\d{4}\b")


def match_account_type(text: str) -> str | None:
    for acct_type, pattern in ACCOUNT_TYPE_PATTERNS.items():
        if re.search(pattern, text, re.IGNORECASE):
            return acct_type
    return None


def _extract_10_digit_phone(text: str) -> str | None:
    digits = extract_digits(text)
    return digits if len(digits) == 10 else None


def _extract_4_digit(text: str) -> str | None:
    m = _4_DIGIT_RE.search(text)
    return m.group() if m else None


def _is_switch_request(user_text: str) -> bool:
    stripped = user_text.strip()
    if len(stripped.split()) <= 3 and match_account_type(stripped):
        return True
    return bool(SWITCH_ACCOUNT_RE.search(user_text))


def looks_like_bare_auth_input(text: str) -> bool:
    """True for a short, content-free auth reply (bare account-type
    word, bare 10-digit phone, bare 4-digit OTP) - used by
    ``graph.py``'s classify node to route these deterministically
    instead of risking a misclassification by the embedding
    classifier, same reasoning as custom_rag's identical guard."""
    stripped = text.strip()
    if len(stripped.split()) > 4:
        return False
    if match_account_type(stripped):
        return True
    digits = extract_digits(stripped)
    return len(digits) in (4, 10)


def handle_tool_calling(user_text: str, session_id: str) -> str:
    """Deterministic, keyword-routed, AUTH-STAGE-GATED dispatcher.
    Returns the final reply text - these tool outputs are templated
    strings, no LLM pass needed, zero hallucination risk."""
    state = auth.get_auth_state(session_id)
    stage = state.stage

    if stage == "awaiting_phone":
        phone = _extract_10_digit_phone(user_text)
        if phone:
            return auth.submit_phone(session_id, phone).user_message
        acct_type = match_account_type(user_text)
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
        # Every branch below is ONLY reachable when stage ==
        # "authenticated" - that check happened above, not per-branch,
        # but it's the SAME effect as tools/__init__.py's STAGE_TOOLS
        # gating: an anon or mid-login session can never fall through
        # to this block at all.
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
        if LOST_CARD_RE.search(user_text):
            last4 = _extract_4_digit(user_text)
            if last4:
                return report_lost_card.invoke(
                    {"session_id": session_id, "last_4_digits": last4}
                )
            return "Please share the last 4 digits of the card you'd like to block."
        if _is_switch_request(user_text):
            acct_type = match_account_type(user_text)
            if acct_type:
                return auth.switch_authenticated_account(session_id, acct_type).user_message
        return (
            "I can help with your balance, recent transactions, account "
            "details, cheque book, passbook, or reporting a lost card. "
            "What would you like?"
        )

    # stage == "anon" - the ONLY tool reachable here is starting login.
    if LOGOUT_RE.search(user_text):
        return (
            "You're not logged in right now, so there's nothing to log "
            "out of. Which account would you like to access - Savings, "
            "Current, Salary, Home Loan, or Fixed Deposit?"
        )
    acct_type = match_account_type(user_text)
    if acct_type:
        return auth.start_phone_verification(session_id, acct_type).user_message
    return (
        "Which account would you like to access? Savings, Current, "
        "Salary, Home Loan, or Fixed Deposit."
    )
