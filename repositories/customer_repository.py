"""Repository for the ``banking_customers`` collection."""
from __future__ import annotations

from typing import Optional

from models.banking_customer import BankingCustomer
from repositories.base import BaseRepository


class CustomerRepository(BaseRepository):
    collection_name = "banking_customers"

    def insert(self, customer: BankingCustomer) -> str:
        self.collection.insert_one(customer.model_dump())
        return customer.customer_id

    def find_by_id(self, customer_id: str) -> Optional[BankingCustomer]:
        raw = self.collection.find_one({"customer_id": customer_id})
        return BankingCustomer(**raw) if raw else None

    def find_by_phone(self, phone: str) -> Optional[BankingCustomer]:
        """Login lookup. ``phone`` is the exact 10-digit string."""
        raw = self.collection.find_one({"phone": phone})
        return BankingCustomer(**raw) if raw else None

    def list_all(self) -> list[BankingCustomer]:
        return [BankingCustomer(**r) for r in self.collection.find({})]
