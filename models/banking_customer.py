"""BankingCustomer - one row per customer in the synthetic dataset.

Phone is the login identifier the user types in chat. ``email`` and
``home_branch`` are informational only. We never persist OTPs on the
customer row - those live on each account (per-type OTPs).
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from models.base import MongoModel


class BankingCustomer(MongoModel):
    customer_id: str
    holder_name: str
    phone: str            # 10-digit, no formatting. Used as login identifier.
    email: Optional[str] = None
    home_branch: str
    # Demo-only credential. Real banks never persist OTPs in plaintext;
    # they generate short-lived TOTP codes server-side. For this synthetic
    # dataset each customer has ONE 4-digit OTP shared across all their
    # account types, so account switching doesn't need a fresh code.
    otp: str
    created_at: datetime
