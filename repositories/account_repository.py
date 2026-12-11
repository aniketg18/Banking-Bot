"""Repository for the ``banking_accounts`` collection."""
from __future__ import annotations

from typing import Optional

from models.banking_account import BankingAccount
from repositories.base import BaseRepository


class AccountRepository(BaseRepository):
    collection_name = "banking_accounts"

    def insert(self, account: BankingAccount) -> str:
        self.collection.insert_one(account.model_dump())
        return account.account_number

    def find_by_number(self, account_number: str) -> Optional[BankingAccount]:
        raw = self.collection.find_one({"account_number": account_number})
        return BankingAccount(**raw) if raw else None

    def find_by_customer(self, customer_id: str) -> list[BankingAccount]:
        """Every account belonging to one customer, newest first."""
        cursor = self.collection.find({"customer_id": customer_id}).sort(
            "opened_at", -1
        )
        return [BankingAccount(**r) for r in cursor]

    def find_by_customer_and_type(
        self, customer_id: str, account_type: str,
    ) -> Optional[BankingAccount]:
        """One account per (customer, type) in our seed. Returns first match."""
        raw = self.collection.find_one(
            {"customer_id": customer_id, "account_type": account_type}
        )
        return BankingAccount(**raw) if raw else None
