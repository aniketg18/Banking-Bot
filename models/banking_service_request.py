"""BankingServiceRequest - one row per action the user asked for.

Captures cheque-book requests, passbook requests, lost-card blocks,
etc. This is the demo stand-in for a real bank's ops ticketing system.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field

from models.base import MongoModel

ServiceRequestType = Literal[
    "cheque_book",
    "passbook",
    "lost_card_block",
]

ServiceRequestStatus = Literal["pending", "processing", "completed"]


class BankingServiceRequest(MongoModel):
    request_id: str
    customer_id: str
    account_number: str

    request_type: ServiceRequestType
    status: ServiceRequestStatus = "pending"
    metadata: dict = Field(default_factory=dict)

    created_at: datetime
    expected_completion: Optional[datetime] = None
