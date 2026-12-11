"""BankingTransaction - one row per account activity entry.

Amounts are signed: positive for credits, negative for debits. The
``ending_balance`` is the balance AFTER this transaction posts, so the
latest transaction's ``ending_balance`` should match the account's
``current_balance``.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from models.base import MongoModel

TxnChannel = Literal[
    "UPI", "IMPS", "NEFT", "Debit Card", "ATM", "Bill Pay",
    "ACH Credit", "Internal Transfer", "Interest Credit",
    "Loan EMI", "Cheque",
]


class BankingTransaction(MongoModel):
    transaction_id: str
    account_number: str

    txn_date: datetime
    description: str
    channel: TxnChannel
    amount: float                    # signed: + credit, - debit
    ending_balance: float

    created_at: datetime
