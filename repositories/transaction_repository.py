"""Repository for the ``banking_transactions`` collection."""
from __future__ import annotations

from models.banking_transaction import BankingTransaction
from repositories.base import BaseRepository


class TransactionRepository(BaseRepository):
    collection_name = "banking_transactions"

    def insert_many(self, transactions: list[BankingTransaction]) -> int:
        if not transactions:
            return 0
        self.collection.insert_many([t.model_dump() for t in transactions])
        return len(transactions)

    def find_by_account(
        self, account_number: str, *, limit: int = 10,
    ) -> list[BankingTransaction]:
        """Most-recent-first, capped at ``limit``."""
        cursor = (
            self.collection.find({"account_number": account_number})
            .sort("txn_date", -1)
            .limit(max(1, min(limit, 100)))
        )
        return [BankingTransaction(**r) for r in cursor]
