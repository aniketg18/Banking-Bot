"""Result schemas returned by the auth service.

Rich dataclasses so the agent (Phase 3) can pattern-match on
``outcome`` and relay meaningful messages. The ``user_message``
field is pre-formatted text the LLM is free to include verbatim or
rephrase.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Optional

from models.auth_state import AuthState


# ---------------------------------------------------------------------------
#  submit_phone
# ---------------------------------------------------------------------------
PhoneOutcome = Literal[
    "ok",
    "invalid_format",
    "not_registered",
    "no_matching_account",
    "locked",
]


@dataclass
class SubmitPhoneResult:
    outcome: PhoneOutcome
    user_message: str
    masked_phone: str = ""
    customer_name: Optional[str] = None
    account_number: Optional[str] = None
    # For "no_matching_account": the types the phone DOES have.
    available_account_types: Optional[list[str]] = None
    # For "locked":
    locked_until: Optional[datetime] = None
    seconds_until_unlock: Optional[int] = None
    auth_state: Optional[AuthState] = None


# ---------------------------------------------------------------------------
#  submit_otp
# ---------------------------------------------------------------------------
OtpOutcome = Literal[
    "ok",
    "incorrect",
    "locked",
    "not_awaiting",
    "invalid_format",
]


@dataclass
class SubmitOtpResult:
    outcome: OtpOutcome
    user_message: str
    account_number: Optional[str] = None
    attempts_left: Optional[int] = None
    locked_until: Optional[datetime] = None
    seconds_until_unlock: Optional[int] = None
    auth_state: Optional[AuthState] = None


# ---------------------------------------------------------------------------
#  start_phone_verification
# ---------------------------------------------------------------------------
StartOutcome = Literal["ok", "invalid_account_type"]


@dataclass
class StartVerificationResult:
    outcome: StartOutcome
    user_message: str
    auth_state: Optional[AuthState] = None
