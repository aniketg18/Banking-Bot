"""Banking authentication state machine.

Deterministic flow, invoked by the chat controller (never by the LLM
directly). States:

    anon
     |
     | start_phone_verification(session_id, account_type)
     v
    awaiting_phone
     |
     | submit_phone(session_id, raw_phone)
     |  -> validates phone exists AND has the pending account_type
     v
    awaiting_otp
     |
     | submit_otp(session_id, raw_otp)
     |  -> compares with the account's seeded OTP
     |  -> on miss: decrement attempts; 3 misses -> 60s lockout
     v
    authenticated
     |
     | logout(session_id) -> back to anon

Rate limits are tracked per-phone in ``auth_rate_limits`` so a locked
phone stays locked even if the user starts a new chat session.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from database.mongo_client import get_db
from models.auth_rate_limit import AuthRateLimit
from models.auth_state import AuthStage, AuthState
from models.banking_account import AccountType
from repositories.account_repository import AccountRepository
from repositories.auth_rate_limit_repository import AuthRateLimitRepository
from repositories.customer_repository import CustomerRepository
from services.auth.masking import (
    extract_digits,
    mask_phone,
    normalise_indian_phone,
)
from services.auth.schemas import (
    StartVerificationResult,
    SubmitOtpResult,
    SubmitPhoneResult,
)
from utils.ids import utc_now
from utils.logger import get_logger

logger = get_logger(__name__)

MAX_ATTEMPTS = 3
LOCKOUT_SECONDS = 60
VALID_ACCOUNT_TYPES: tuple[AccountType, ...] = (
    "savings", "current", "salary", "home_loan", "fixed_deposit",
)
TYPE_DISPLAY = {
    "savings":       "Savings",
    "current":       "Current",
    "salary":        "Salary",
    "home_loan":     "Home Loan",
    "fixed_deposit": "Fixed Deposit",
}


# ---------------------------------------------------------------------------
#  AuthState persistence helpers (sub-doc on chat_sessions)
# ---------------------------------------------------------------------------
def _sessions():
    return get_db()["chat_sessions"]


def get_auth_state(session_id: str) -> AuthState:
    """Read the auth sub-doc off the session. Returns a fresh anon state
    if the session doesn't exist yet or has never been authenticated."""
    row = _sessions().find_one(
        {"session_id": session_id},
        {"auth_state": 1},
    )
    sub = (row or {}).get("auth_state")
    if not sub:
        return AuthState(stage="anon")
    return AuthState(**sub)


def _save_auth_state(session_id: str, state: AuthState) -> None:
    state.updated_at = utc_now()
    _sessions().update_one(
        {"session_id": session_id},
        {"$set": {"auth_state": state.model_dump()}},
    )


def _set_stage(session_id: str, state: AuthState, stage: AuthStage) -> AuthState:
    state.stage = stage
    _save_auth_state(session_id, state)
    return state


# ---------------------------------------------------------------------------
#  Rate-limit helpers
# ---------------------------------------------------------------------------
def _rl_repo() -> AuthRateLimitRepository:
    return AuthRateLimitRepository()


def _rl_now() -> datetime:
    return datetime.now(timezone.utc)


def _rl_load_or_init(phone: str) -> AuthRateLimit:
    """Read the rate-limit row for a phone. Creates a fresh one if missing
    or if a previous lockout has fully expired."""
    repo = _rl_repo()
    row = repo.find_by_phone(phone)
    now = _rl_now()
    if row is None:
        return AuthRateLimit(
            phone=phone, attempts_left=MAX_ATTEMPTS, locked_until=None,
            updated_at=now,
        )
    # Lockout expired -> reset the counter.
    if row.locked_until is not None and row.locked_until <= now:
        row.attempts_left = MAX_ATTEMPTS
        row.locked_until = None
    return row


def _rl_persist(record: AuthRateLimit) -> None:
    record.updated_at = _rl_now()
    _rl_repo().upsert(record)


def _lockout_seconds_remaining(record: AuthRateLimit) -> int:
    if record.locked_until is None:
        return 0
    delta = (record.locked_until - _rl_now()).total_seconds()
    return max(0, int(delta))


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------
def start_phone_verification(
    session_id: str, account_type: str,
) -> StartVerificationResult:
    """Begin the phone-entry step for a chosen account type."""
    account_type_norm = (account_type or "").strip().lower().replace(" ", "_")
    if account_type_norm not in VALID_ACCOUNT_TYPES:
        return StartVerificationResult(
            outcome="invalid_account_type",
            user_message=(
                "That's not an account type I recognise. Please choose one "
                "of: Savings, Current, Salary, Home Loan, Fixed Deposit."
            ),
        )

    state = get_auth_state(session_id)
    # Clear any half-finished prior flow but keep logged-in info
    # separate - caller should have sent `logout` first if authenticated.
    state.stage = "awaiting_phone"
    state.pending_account_type = account_type_norm  # type: ignore[assignment]
    state.pending_phone = None
    state.pending_customer_id = None
    state.pending_account_number = None
    _save_auth_state(session_id, state)

    logger.info(
        "Auth start_phone_verification | session=%s account_type=%s",
        session_id, account_type_norm,
    )
    return StartVerificationResult(
        outcome="ok",
        user_message=(
            f"Great - to access your {TYPE_DISPLAY[account_type_norm]} "
            "account, please share your 10-digit registered phone number."
        ),
        auth_state=state,
    )


def submit_phone(session_id: str, raw_phone: str) -> SubmitPhoneResult:
    """Validate a phone number entered during the awaiting_phone stage."""
    state = get_auth_state(session_id)
    if state.stage != "awaiting_phone":
        return SubmitPhoneResult(
            outcome="invalid_format",
            user_message=(
                "There's no phone-entry step active right now. Tell me which "
                "account you'd like to access first."
            ),
            auth_state=state,
        )

    phone = normalise_indian_phone(raw_phone)
    masked = mask_phone(phone) if phone else ""

    if len(phone) != 10:
        return SubmitPhoneResult(
            outcome="invalid_format",
            user_message=(
                "That doesn't look like a 10-digit phone number. Please share "
                "your registered phone as 10 digits (e.g. 9811004192)."
            ),
            masked_phone=masked,
            auth_state=state,
        )

    # Rate-limit: if the phone has an active lockout, bounce immediately.
    rl = _rl_load_or_init(phone)
    seconds_left = _lockout_seconds_remaining(rl)
    if seconds_left > 0:
        return SubmitPhoneResult(
            outcome="locked",
            user_message=(
                f"This number has too many wrong OTP attempts. "
                f"Please try again in {seconds_left} second(s)."
            ),
            masked_phone=masked,
            locked_until=rl.locked_until,
            seconds_until_unlock=seconds_left,
            auth_state=state,
        )

    # Does this phone exist?
    customer = CustomerRepository().find_by_phone(phone)
    if customer is None:
        logger.info(
            "Auth submit_phone miss | session=%s phone=%s (not registered)",
            session_id, masked,
        )
        return SubmitPhoneResult(
            outcome="not_registered",
            user_message=(
                f"The phone number {masked} isn't registered with us. "
                "Please register your account first, then try again."
            ),
            masked_phone=masked,
            auth_state=state,
        )

    # Does this phone have the pending account type?
    pending_type: str = state.pending_account_type or ""
    account = AccountRepository().find_by_customer_and_type(
        customer.customer_id, pending_type,
    )
    if account is None:
        # Save phone + customer on the state so a follow-up
        # ``pick_account_type`` can resolve WITHOUT re-asking for the
        # phone. Stage STAYS as awaiting_phone - the user only needs
        # to pick a valid account type from the list below.
        state.pending_phone = phone
        state.pending_customer_id = customer.customer_id
        _save_auth_state(session_id, state)

        all_accs = AccountRepository().find_by_customer(customer.customer_id)
        available = [a.account_type_display for a in all_accs]
        return SubmitPhoneResult(
            outcome="no_matching_account",
            user_message=(
                f"The number {masked} is registered, but doesn't have a "
                f"{TYPE_DISPLAY.get(pending_type, pending_type)} account. "
                f"You have: {', '.join(available) or 'no accounts'}. "
                "Which of those would you like to use? (No need to share "
                "your phone again.)"
            ),
            masked_phone=masked,
            customer_name=customer.holder_name,
            available_account_types=available,
            auth_state=state,
        )

    # Transition to awaiting_otp with the resolved identifiers.
    state.stage = "awaiting_otp"
    state.pending_phone = phone
    state.pending_customer_id = customer.customer_id
    state.pending_account_number = account.account_number
    _save_auth_state(session_id, state)

    logger.info(
        "Auth submit_phone ok | session=%s phone=%s customer=%s account=%s",
        session_id, masked, customer.customer_id, account.account_number,
    )
    return SubmitPhoneResult(
        outcome="ok",
        user_message=(
            f"Thanks {customer.holder_name.split()[0]}. An OTP was sent to "
            f"{masked}. Please share the 4-digit code to log in."
        ),
        masked_phone=masked,
        customer_name=customer.holder_name,
        account_number=account.account_number,
        auth_state=state,
    )


def submit_otp(session_id: str, raw_otp: str) -> SubmitOtpResult:
    """Validate the OTP entered during the awaiting_otp stage."""
    state = get_auth_state(session_id)
    if state.stage != "awaiting_otp":
        return SubmitOtpResult(
            outcome="not_awaiting",
            user_message=(
                "There's no OTP step active right now. Tell me which account "
                "you'd like to access and I'll start the verification."
            ),
            auth_state=state,
        )

    phone = state.pending_phone or ""
    account_number = state.pending_account_number or ""

    # Lockout check (phone-wide).
    rl = _rl_load_or_init(phone)
    seconds_left = _lockout_seconds_remaining(rl)
    if seconds_left > 0:
        return SubmitOtpResult(
            outcome="locked",
            user_message=(
                "Too many wrong attempts on this number. "
                f"Please try again in {seconds_left} second(s)."
            ),
            locked_until=rl.locked_until,
            seconds_until_unlock=seconds_left,
            auth_state=state,
        )

    otp_input = extract_digits(raw_otp or "")

    # Format check BEFORE the attempt counter so typos / stray text
    # don't eat retries. Only genuine 4-digit guesses count.
    if len(otp_input) != 4:
        return SubmitOtpResult(
            outcome="invalid_format",
            user_message=(
                "That doesn't look like a 4-digit OTP. Please share just "
                "the 4 digits you received (e.g. 6666)."
            ),
            attempts_left=rl.attempts_left,
            auth_state=state,
        )

    account = AccountRepository().find_by_number(account_number)
    customer = (
        CustomerRepository().find_by_id(state.pending_customer_id)
        if state.pending_customer_id else None
    )
    if account is None or customer is None:
        # Shouldn't happen (we checked on submit_phone) but handle defensively.
        return SubmitOtpResult(
            outcome="incorrect",
            user_message="Something went wrong on our side. Please start over.",
            auth_state=state,
        )

    # OTP is per-customer (not per-account-type), so switching between
    # the user's accounts in the same session doesn't need a fresh code.
    if otp_input == customer.otp:
        # Success - reset rate limit, transition to authenticated.
        rl.attempts_left = MAX_ATTEMPTS
        rl.locked_until = None
        _rl_persist(rl)

        state.stage = "authenticated"
        state.authenticated_account_number = account.account_number
        state.authenticated_account_type = account.account_type
        state.authenticated_customer_id = account.customer_id
        # Clear the "pending" copy; promote the authenticated identifiers.
        state.pending_account_type = None
        state.pending_phone = None
        state.pending_customer_id = None
        state.pending_account_number = None
        _save_auth_state(session_id, state)

        logger.info(
            "Auth submit_otp OK | session=%s account=%s",
            session_id, account.account_number,
        )
        return SubmitOtpResult(
            outcome="ok",
            user_message=(
                f"Verified. You are now logged in to your "
                f"{account.account_type_display} account."
            ),
            account_number=account.account_number,
            auth_state=state,
        )

    # Wrong OTP: decrement attempts.
    rl.attempts_left = max(0, rl.attempts_left - 1)
    if rl.attempts_left == 0:
        rl.locked_until = _rl_now() + timedelta(seconds=LOCKOUT_SECONDS)
        _rl_persist(rl)
        logger.info(
            "Auth submit_otp lockout | session=%s phone=%s locked_until=%s",
            session_id, mask_phone(phone), rl.locked_until,
        )
        return SubmitOtpResult(
            outcome="locked",
            user_message=(
                f"You have used all {MAX_ATTEMPTS} attempts. "
                f"Please try again after {LOCKOUT_SECONDS} seconds."
            ),
            attempts_left=0,
            locked_until=rl.locked_until,
            seconds_until_unlock=LOCKOUT_SECONDS,
            auth_state=state,
        )

    _rl_persist(rl)
    logger.info(
        "Auth submit_otp miss | session=%s phone=%s attempts_left=%s",
        session_id, mask_phone(phone), rl.attempts_left,
    )
    return SubmitOtpResult(
        outcome="incorrect",
        user_message=(
            f"That OTP is incorrect. You have {rl.attempts_left} "
            f"attempt(s) left."
        ),
        attempts_left=rl.attempts_left,
        auth_state=state,
    )


def pick_account_type(
    session_id: str, new_account_type: str,
) -> StartVerificationResult:
    """Change the pending account type during awaiting_phone.

    Primary use case: the user's phone was validated by a prior
    ``submit_phone`` call but didn't have the originally-requested
    account type. The service remembered the phone + customer_id on
    the state - this function just resolves the account for the new
    type without re-asking for the phone.

    Also works when called before a phone has been shared (just
    updates the pending type and asks the user to share a phone).
    """
    requested = (new_account_type or "").strip().lower().replace(" ", "_")
    if requested not in VALID_ACCOUNT_TYPES:
        return StartVerificationResult(
            outcome="invalid_account_type",
            user_message=(
                "That's not an account type I recognise. Try Savings, "
                "Current, Salary, Home Loan, or Fixed Deposit."
            ),
        )

    state = get_auth_state(session_id)

    # Fast path: phone already validated earlier in this flow. Resolve
    # the new account without a second submit_phone round-trip.
    if state.pending_phone and state.pending_customer_id:
        account = AccountRepository().find_by_customer_and_type(
            state.pending_customer_id, requested,
        )
        if account is None:
            all_accs = AccountRepository().find_by_customer(
                state.pending_customer_id
            )
            available = [a.account_type_display for a in all_accs]
            return StartVerificationResult(
                outcome="invalid_account_type",
                user_message=(
                    "You don't have a "
                    f"{TYPE_DISPLAY[requested]} account on this number. "
                    f"You have: {', '.join(available) or 'none'}. "
                    "Please pick one of those."
                ),
            )
        state.stage = "awaiting_otp"
        state.pending_account_type = requested  # type: ignore[assignment]
        state.pending_account_number = account.account_number
        _save_auth_state(session_id, state)
        logger.info(
            "Auth pick_account_type resolved | session=%s type=%s "
            "account=%s (reusing validated phone)",
            session_id, requested, account.account_number,
        )
        return StartVerificationResult(
            outcome="ok",
            user_message=(
                f"Switched to {TYPE_DISPLAY[requested]}. Please share "
                "the 4-digit OTP to log in."
            ),
            auth_state=state,
        )

    # No phone yet - just update the type and ask for the phone.
    state.stage = "awaiting_phone"
    state.pending_account_type = requested  # type: ignore[assignment]
    _save_auth_state(session_id, state)
    return StartVerificationResult(
        outcome="ok",
        user_message=(
            f"Got it - {TYPE_DISPLAY[requested]}. Please share your "
            "10-digit registered phone number."
        ),
        auth_state=state,
    )


def cancel_authentication(session_id: str) -> AuthState:
    """Abort an in-progress awaiting_phone / awaiting_otp flow.
    Leaves an already-authenticated session untouched."""
    state = get_auth_state(session_id)
    if state.stage in ("awaiting_phone", "awaiting_otp"):
        state.stage = "anon"
        state.pending_account_type = None
        state.pending_phone = None
        state.pending_customer_id = None
        state.pending_account_number = None
        _save_auth_state(session_id, state)
        logger.info("Auth cancelled | session=%s", session_id)
    return state


def logout(session_id: str) -> AuthState:
    """Fully reset the session's auth state."""
    state = AuthState(stage="anon", updated_at=utc_now())
    _save_auth_state(session_id, state)
    logger.info("Auth logout | session=%s", session_id)
    return state


@dataclass
class SwitchAccountResult:
    outcome: Literal[
        "ok", "invalid_account_type", "not_authenticated",
        "no_matching_account", "already_on_account",
    ]
    user_message: str
    new_account_number: Optional[str] = None


def switch_authenticated_account(
    session_id: str, account_type: str,
) -> "SwitchAccountResult":
    """Switch an authenticated session to a DIFFERENT account owned by
    the SAME customer. No new OTP is required because the user already
    proved ownership of the phone number during login.

    Returns a canonical result the LLM can relay. Cross-customer
    switching is NOT supported here - the user must log out first and
    re-authenticate as the other customer.
    """
    state = get_auth_state(session_id)
    if state.stage != "authenticated" or not state.authenticated_customer_id:
        return SwitchAccountResult(
            outcome="not_authenticated",
            user_message=(
                "You need to log in first. Which account type would you "
                "like to access?"
            ),
        )

    requested = (account_type or "").strip().lower().replace(" ", "_")
    if requested not in VALID_ACCOUNT_TYPES:
        return SwitchAccountResult(
            outcome="invalid_account_type",
            user_message=(
                "That's not an account type I recognise. Try Savings, "
                "Current, Salary, Home Loan, or Fixed Deposit."
            ),
        )

    if requested == state.authenticated_account_type:
        return SwitchAccountResult(
            outcome="already_on_account",
            user_message=(
                "You're already on your "
                f"{TYPE_DISPLAY[requested]} account."
            ),
            new_account_number=state.authenticated_account_number,
        )

    from repositories.account_repository import AccountRepository
    target = AccountRepository().find_by_customer_and_type(
        state.authenticated_customer_id, requested,
    )
    if target is None:
        all_accs = AccountRepository().find_by_customer(
            state.authenticated_customer_id
        )
        available = [a.account_type_display for a in all_accs]
        return SwitchAccountResult(
            outcome="no_matching_account",
            user_message=(
                f"You don't have a {TYPE_DISPLAY[requested]} account "
                f"with us. Your accounts: {', '.join(available) or 'none'}."
            ),
        )

    # Mutate only the authenticated_* fields; customer_id stays the same.
    state.authenticated_account_number = target.account_number
    state.authenticated_account_type = target.account_type
    _save_auth_state(session_id, state)

    logger.info(
        "Auth switch_account | session=%s new_account=%s type=%s",
        session_id, target.account_number, target.account_type,
    )
    return SwitchAccountResult(
        outcome="ok",
        user_message=(
            "Switched to your "
            f"{target.account_type_display} account "
            f"({target.account_number}). No OTP needed - you're already "
            "signed in. How can I help?"
        ),
        new_account_number=target.account_number,
    )


def is_awaiting_phone(session_id: str) -> bool:
    return get_auth_state(session_id).stage == "awaiting_phone"


def is_awaiting_otp(session_id: str) -> bool:
    return get_auth_state(session_id).stage == "awaiting_otp"


def is_authenticated(session_id: str) -> bool:
    return get_auth_state(session_id).stage == "authenticated"
