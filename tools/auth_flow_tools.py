"""LangChain tools for the banking authentication state machine.

Each tool is a thin wrapper around ``services/auth``. The tool contract
with the LLM is:
  - The LLM provides only the user-visible argument (account_type,
    phone, otp).
  - ``session_id`` is injected server-side via ``InjectedToolArg`` so the
    LLM can NEVER see or pass someone else's session.
  - The tool returns a human-readable status string the LLM can echo or
    rephrase to the user.
"""
from __future__ import annotations

from langchain_core.tools import InjectedToolArg, tool
from typing_extensions import Annotated

from services import auth
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
#  start_account_access(account_type)
# ---------------------------------------------------------------------------
@tool
def start_account_access(
    account_type: str,
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Begin verification so the user can access account-specific data.

    Call this when the user has told you WHICH account they want to work
    with (Savings / Current / Salary / Home Loan / Fixed Deposit). The
    tool switches the session into the phone-entry step; your next reply
    should ASK the user for their 10-digit registered phone number.

    If the user hasn't told you which account yet, do NOT call this tool -
    ask them with a numbered menu first. Valid types: savings, current,
    salary, home_loan, fixed_deposit (case-insensitive, you may also
    write "Home Loan" etc.).

    Args:
        account_type: The account type the user chose.

    Returns:
        A status line describing the next step for the user.
    """
    result = auth.start_phone_verification(session_id, account_type)
    return result.user_message


# ---------------------------------------------------------------------------
#  submit_phone(phone)
# ---------------------------------------------------------------------------
@tool
def submit_phone(
    phone: str,
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Submit the user's 10-digit phone number for verification.

    Call this ONLY after ``start_account_access`` has been called and the
    user has shared their phone. Extract the digits from phrases like
    "my number is 9811004192" - pass ONLY the digits (no spaces, no
    country code). The tool returns one of these outcomes in its text:

      - Success: it asks the user for their 4-digit OTP. Then your next
        job is to wait for the OTP and call ``submit_otp``.
      - Not registered: the phone isn't in the system. Tell the user to
        register first.
      - No matching account: the phone exists but doesn't have the
        account type they picked. The message lists what they DO have -
        ask the user to pick one of those instead.
      - Invalid format: not a 10-digit number. Ask the user to re-enter.
      - Locked: too many wrong OTPs earlier. The message states how many
        seconds until unlock.

    The user's phone is automatically masked in the chat (90XXXXXX47)
    before persisting - you don't need to mask it yourself.

    Args:
        phone: The 10-digit phone, digits only.

    Returns:
        A status line you should relay to the user (you may rephrase).
    """
    result = auth.submit_phone(session_id, phone)
    return result.user_message


# ---------------------------------------------------------------------------
#  submit_otp(otp)
# ---------------------------------------------------------------------------
@tool
def submit_otp(
    otp: str,
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Submit the 4-digit OTP the user entered.

    Call this ONLY after ``submit_phone`` has succeeded (state must be
    awaiting_otp). On success the user is authenticated and you can
    start answering account-specific questions. On failure you'll get
    back how many attempts remain, or a lockout notice.

    Args:
        otp: The 4-digit code, digits only.

    Returns:
        A status line: verified success | wrong OTP with remaining tries
        | locked out notice.
    """
    result = auth.submit_otp(session_id, otp)
    return result.user_message


# ---------------------------------------------------------------------------
#  pick_account_type(account_type)
# ---------------------------------------------------------------------------
@tool
def pick_account_type(
    account_type: str,
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Change the account type the user wants to log in to, during the
    phone-entry step.

    Call this specifically when ``submit_phone`` returned the
    "no_matching_account" outcome and the user then picked one of the
    account types the phone actually has (e.g. "yes, savings" / "show
    Current instead"). The service remembers the previously-validated
    phone, so this does NOT re-ask for the phone - it transitions
    straight to the OTP step for the new account type.

    Also usable before any phone has been shared - it then just
    updates the pending type and asks for the phone.

    Args:
        account_type: One of savings, current, salary, home_loan,
            fixed_deposit (case-insensitive).
    """
    result = auth.pick_account_type(session_id, account_type)
    return result.user_message


# ---------------------------------------------------------------------------
#  cancel_authentication()
# ---------------------------------------------------------------------------
@tool
def cancel_authentication(
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Abandon an in-progress authentication flow.

    Call this when the user clearly wants to stop the login (phrases
    like "cancel", "nevermind", "forget it", "stop"). Safe to call at
    any stage - it only clears awaiting_phone / awaiting_otp state.
    Does NOT log out an already-authenticated user (use ``logout`` for
    that).

    Returns:
        Confirmation that the flow was cancelled.
    """
    auth.cancel_authentication(session_id)
    return "Okay, I cancelled the login. What else can I help with?"


# ---------------------------------------------------------------------------
#  logout()
# ---------------------------------------------------------------------------
@tool
def logout(
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Log the user out of their authenticated account.

    Call this when the user asks to log out, switch users, or "login as
    someone else". After this the user has to re-authenticate for any
    account-data tool to work again.

    Returns:
        Confirmation that they've been logged out.
    """
    auth.logout(session_id)
    return "You've been logged out. Tell me what you'd like to do next."



# ---------------------------------------------------------------------------
#  switch_account_type(account_type) - no-OTP same-customer switch
# ---------------------------------------------------------------------------
@tool
def switch_account_type(
    account_type: str,
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Switch to a DIFFERENT account type for the SAME logged-in
    customer without re-entering OTP.

    Call this ONLY when the user is already authenticated and asks to
    view another of their own accounts (e.g. "show my fixed deposit",
    "switch to my home loan"). The user has already proven ownership
    of the phone number during the original login, so a new OTP is not
    required when moving between account types owned by the same
    customer.

    If the user wants to log in as a DIFFERENT CUSTOMER entirely,
    they must log out first and use start_account_access - do not use
    this tool for that case.

    Args:
        account_type: One of savings, current, salary, home_loan,
            fixed_deposit (case-insensitive). You may also receive
            "Home Loan", "home-loan", etc.
    """
    result = auth.switch_authenticated_account(session_id, account_type)
    return result.user_message
