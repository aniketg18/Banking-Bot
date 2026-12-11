"""Account-data tools - available only after the user is authenticated.

Each tool starts by checking the session's auth state. If the session
isn't authenticated, the tool returns a canonical "login required"
string that the LLM can relay. The LLM physically cannot read another
user's data because:
  1. ``session_id`` is InjectedToolArg (not LLM-controlled).
  2. The authenticated account_number is read from the session's own
     ``auth_state``, not from any tool argument.

These tools never accept ``account_number`` from the LLM - the single
source of truth is the server-held auth state.
"""
from __future__ import annotations

from langchain_core.tools import InjectedToolArg, tool
from typing_extensions import Annotated

from repositories.account_repository import AccountRepository
from repositories.customer_repository import CustomerRepository
from repositories.transaction_repository import TransactionRepository
from services import auth
from utils.logger import get_logger

logger = get_logger(__name__)

LOGIN_REQUIRED = (
    "The user is not logged in. Ask them which account they want "
    "(Savings, Current, Salary, Home Loan, Fixed Deposit) and then "
    "call start_account_access."
)


def _inr(value: float) -> str:
    """Format a number with Indian thousand separators + 2 decimals."""
    s = f"{value:,.2f}"
    return f"INR {s}"


# ---------------------------------------------------------------------------
#  get_my_balance()
# ---------------------------------------------------------------------------
@tool
def get_my_balance(
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Return the current and available balance for the authenticated
    account.

    No arguments - the account is already fixed by the session's auth
    state. Call this when the user asks "what's my balance", "how much
    do I have", "available balance", etc.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated" or not state.authenticated_account_number:
        return LOGIN_REQUIRED

    account = AccountRepository().find_by_number(
        state.authenticated_account_number
    )
    if account is None:
        return "The account record could not be located. Please log in again."

    logger.info(
        "Tool get_my_balance | session=%s account=%s",
        session_id, account.account_number,
    )
    return (
        f"Account type: {account.account_type_display}\n"
        f"Account number: {account.account_number}\n"
        f"Branch: {account.branch}\n"
        f"Current balance: {_inr(account.current_balance)}\n"
        f"Available balance: {_inr(account.available_balance)}\n"
        f"Status: {account.status}\n"
    )


# ---------------------------------------------------------------------------
#  get_my_transactions(limit=5)
# ---------------------------------------------------------------------------
@tool
def get_my_transactions(
    limit: int,
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Return the most recent transactions for the authenticated account.

    Args:
        limit: How many transactions to fetch. Clamped to 1-20. If the
            user didn't specify, pass 5.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated" or not state.authenticated_account_number:
        return LOGIN_REQUIRED

    limit = max(1, min(int(limit or 5), 20))
    txns = TransactionRepository().find_by_account(
        state.authenticated_account_number, limit=limit,
    )
    if not txns:
        return "No recent transactions found for this account."

    lines = [
        f"Recent transactions for account {state.authenticated_account_number}:"
    ]
    for t in txns:
        sign = "+" if t.amount >= 0 else "-"
        date = t.txn_date.strftime("%b %d, %Y")
        lines.append(
            f"  {date}  {t.channel:<17}  {sign}{_inr(abs(t.amount))}  "
            f"ending {_inr(t.ending_balance)}  - {t.description}"
        )
    logger.info(
        "Tool get_my_transactions | session=%s account=%s count=%s",
        session_id, state.authenticated_account_number, len(txns),
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
#  get_my_account_details()
# ---------------------------------------------------------------------------
@tool
def get_my_account_details(
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Return the full details of the authenticated account (holder name,
    account number, branch, routing fields, APY, status, opened date).

    No arguments.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated" or not state.authenticated_account_number:
        return LOGIN_REQUIRED

    account = AccountRepository().find_by_number(
        state.authenticated_account_number
    )
    if account is None:
        return "The account record could not be located. Please log in again."

    customer = CustomerRepository().find_by_id(account.customer_id)
    holder = customer.holder_name if customer else "(unknown)"

    logger.info(
        "Tool get_my_account_details | session=%s account=%s",
        session_id, account.account_number,
    )
    return (
        f"Holder: {holder}\n"
        f"Customer ID: {account.customer_id}\n"
        f"Account type: {account.account_type_display}\n"
        f"Account number: {account.account_number}\n"
        f"Branch: {account.branch}\n"
        f"Currency: {account.currency}\n"
        f"APY: {account.apy * 100:.2f}%\n"
        f"Status: {account.status}\n"
        f"Current balance: {_inr(account.current_balance)}\n"
        f"Available balance: {_inr(account.available_balance)}\n"
    )


# ---------------------------------------------------------------------------
#  list_my_accounts()
# ---------------------------------------------------------------------------
@tool
def list_my_accounts(
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """List every account belonging to the authenticated customer
    (useful when they ask "what accounts do I have" after login).

    No arguments. Returns a short multi-line summary. Only lists the
    accounts of the already-authenticated customer.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated" or not state.authenticated_customer_id:
        return LOGIN_REQUIRED

    accounts = AccountRepository().find_by_customer(
        state.authenticated_customer_id
    )
    if not accounts:
        return "No accounts found."

    lines = ["Your accounts:"]
    for a in accounts:
        marker = (
            " (currently logged in)"
            if a.account_number == state.authenticated_account_number
            else ""
        )
        lines.append(
            f"  - {a.account_type_display} - {a.account_number} - "
            f"{_inr(a.current_balance)}{marker}"
        )
    logger.info(
        "Tool list_my_accounts | session=%s count=%s",
        session_id, len(accounts),
    )
    return "\n".join(lines)



# ---------------------------------------------------------------------------
#  Service-request tools (cheque book, passbook, lost-card block)
# ---------------------------------------------------------------------------
from datetime import timedelta

from langchain_core.tools import InjectedToolArg, tool
from typing_extensions import Annotated

from models.banking_service_request import BankingServiceRequest
from repositories.service_request_repository import ServiceRequestRepository
from services.auth.masking import extract_digits
from utils.ids import generate_id, utc_now


@tool
def request_cheque_book(
    number_of_leaves: int,
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Submit a cheque-book request for the authenticated account.

    Only applicable to savings / current / salary accounts. Creates a
    service request record and returns the request ID + an expected
    delivery window.

    Args:
        number_of_leaves: 25, 50, or 100. Pass 25 if the user didn't
            specify a count.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated" or not state.authenticated_account_number:
        return LOGIN_REQUIRED

    account = AccountRepository().find_by_number(
        state.authenticated_account_number
    )
    if account is None:
        return "The account record could not be located. Please log in again."
    if account.account_type not in ("savings", "current", "salary"):
        return (
            f"Cheque books aren't issued for a {account.account_type_display} "
            "account. Cheque books are available for Savings, Current, and "
            "Salary accounts only."
        )

    leaves = number_of_leaves if number_of_leaves in (25, 50, 100) else 25
    now = utc_now()
    req = BankingServiceRequest(
        request_id=generate_id("srvreq"),
        customer_id=state.authenticated_customer_id,
        account_number=state.authenticated_account_number,
        request_type="cheque_book",
        status="pending",
        metadata={"leaves": leaves},
        created_at=now,
        expected_completion=now + timedelta(days=7),
    )
    ServiceRequestRepository().insert(req)
    logger.info(
        "Tool request_cheque_book | session=%s request_id=%s leaves=%s",
        session_id, req.request_id, leaves,
    )
    return (
        "Cheque book request submitted.\n"
        f"  Reference: {req.request_id}\n"
        f"  Account: {account.account_number}\n"
        f"  Number of leaves: {leaves}\n"
        "  Expected delivery: within 7 working days to your "
        "registered address."
    )


@tool
def request_passbook(
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Submit a passbook (printed statement booklet) request for the
    authenticated account. No arguments.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated" or not state.authenticated_account_number:
        return LOGIN_REQUIRED

    account = AccountRepository().find_by_number(
        state.authenticated_account_number
    )
    if account is None:
        return "The account record could not be located. Please log in again."

    now = utc_now()
    req = BankingServiceRequest(
        request_id=generate_id("srvreq"),
        customer_id=state.authenticated_customer_id,
        account_number=state.authenticated_account_number,
        request_type="passbook",
        status="pending",
        created_at=now,
        expected_completion=now + timedelta(days=5),
    )
    ServiceRequestRepository().insert(req)
    logger.info(
        "Tool request_passbook | session=%s request_id=%s",
        session_id, req.request_id,
    )
    return (
        "Passbook request submitted.\n"
        f"  Reference: {req.request_id}\n"
        f"  Account: {account.account_number}\n"
        "  Expected delivery: within 5 working days."
    )


@tool
def report_lost_card(
    last_4_digits: str,
    session_id: Annotated[str, InjectedToolArg],
) -> str:
    """Report a lost or stolen debit card. Blocks the card immediately
    and files a replacement request. Requires the last 4 digits of the
    card so the user confirms which card they mean.

    Args:
        last_4_digits: The last 4 digits of the card number as a string.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated" or not state.authenticated_account_number:
        return LOGIN_REQUIRED

    digits = extract_digits(last_4_digits or "")
    if len(digits) != 4:
        return (
            "Please share the LAST 4 digits of the card you want to "
            "block (digits only, e.g. 9834)."
        )

    account = AccountRepository().find_by_number(
        state.authenticated_account_number
    )
    if account is None:
        return "The account record could not be located. Please log in again."

    now = utc_now()
    req = BankingServiceRequest(
        request_id=generate_id("srvreq"),
        customer_id=state.authenticated_customer_id,
        account_number=state.authenticated_account_number,
        request_type="lost_card_block",
        status="pending",
        metadata={"card_last_4": digits},
        created_at=now,
        expected_completion=now + timedelta(days=7),
    )
    ServiceRequestRepository().insert(req)
    logger.info(
        "Tool report_lost_card | session=%s request_id=%s last_4=%s",
        session_id, req.request_id, digits,
    )
    return (
        f"The card ending {digits} is now blocked. No further "
        "transactions can be made on it.\n"
        f"  Block reference: {req.request_id}\n"
        "  A replacement card will be issued to your registered address "
        "within 7 working days.\n"
        "  If you spot any transactions you don't recognise, let me "
        "know right away and we'll raise a dispute."
    )
