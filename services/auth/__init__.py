"""Banking authentication state machine (phone + OTP, 3 tries, 60s lockout).

Deterministic flow driven by the chat controller. The LLM never calls
these directly; in Phase 3 we expose them as tools the agent chooses
to invoke based on the conversation.
"""
from services.auth.auth_service import (
    LOCKOUT_SECONDS,
    MAX_ATTEMPTS,
    VALID_ACCOUNT_TYPES,
    SwitchAccountResult,
    cancel_authentication,
    get_auth_state,
    is_authenticated,
    is_awaiting_otp,
    is_awaiting_phone,
    logout,
    pick_account_type,
    start_phone_verification,
    submit_otp,
    submit_phone,
    switch_authenticated_account,
)
from services.auth.masking import (
    extract_digits,
    mask_in_text,
    mask_otp,
    mask_phone,
    normalise_indian_phone,
)
from services.auth.schemas import (
    StartVerificationResult,
    SubmitOtpResult,
    SubmitPhoneResult,
)

__all__ = [
    # State machine
    "start_phone_verification",
    "submit_phone",
    "submit_otp",
    "pick_account_type",
    "switch_authenticated_account",
    "SwitchAccountResult",
    "cancel_authentication",
    "logout",
    # Reads
    "get_auth_state",
    "is_awaiting_phone",
    "is_awaiting_otp",
    "is_authenticated",
    # Masking
    "mask_phone",
    "mask_otp",
    "mask_in_text",
    "extract_digits",
    "normalise_indian_phone",
    # Result schemas
    "StartVerificationResult",
    "SubmitPhoneResult",
    "SubmitOtpResult",
    # Constants
    "MAX_ATTEMPTS",
    "LOCKOUT_SECONDS",
    "VALID_ACCOUNT_TYPES",
]
