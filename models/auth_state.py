"""AuthState - per-session banking authentication state.

Persisted as a sub-document on ``chat_sessions.auth_state`` so the
flow survives page reloads. The LLM never drives transitions - the
``services/auth`` module does, deterministically, based on the user's
input while the session is in one of the "awaiting_*" stages.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from models.banking_account import AccountType
from models.base import MongoModel

AuthStage = Literal[
    "anon",
    "awaiting_phone",
    "awaiting_otp",
    "authenticated",
]


class AuthState(MongoModel):
    stage: AuthStage = "anon"

    # Set when the user picks the account type they want to access.
    pending_account_type: Optional[AccountType] = None

    # Set after phone validation passes.
    pending_phone: Optional[str] = None
    pending_customer_id: Optional[str] = None
    pending_account_number: Optional[str] = None  # resolved via (phone, type)

    # Set when OTP verifies - caller is now logged in to this account.
    authenticated_account_number: Optional[str] = None
    authenticated_account_type: Optional[AccountType] = None
    authenticated_customer_id: Optional[str] = None

    updated_at: Optional[datetime] = None
