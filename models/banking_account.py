"""BankingAccount - one row per account. Multiple accounts per customer.

``otp`` is the hardcoded demo OTP for this account. Single-account
customers all share ``4444``; multi-account customers get per-type
values (savings=6666, home_loan=7777, current=8888, salary=9999,
fixed_deposit=5555). This is synthetic/demo only - real banking never
stores OTPs in the account row.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from models.base import MongoModel

AccountType = Literal[
    "savings", "current", "salary", "home_loan", "fixed_deposit"
]
AccountStatus = Literal["active", "frozen", "closed"]


class BankingAccount(MongoModel):
    account_number: str              # e.g. "6740-5521-9834"
    customer_id: str
    # Denormalised from banking_customers for convenience + enforceable
    # uniqueness. Same ``phone`` may appear on multiple account rows
    # (one per account_type) but (phone, account_type) is unique.
    phone: str

    account_type: AccountType
    account_type_display: str        # "Savings", "Home Loan", etc.

    currency: str = "INR"
    current_balance: float
    available_balance: float
    apy: float                       # annual percentage yield (0.045 = 4.5%)

    branch: str
    status: AccountStatus = "active"

    opened_at: datetime
    last_transaction_date: Optional[datetime] = None
