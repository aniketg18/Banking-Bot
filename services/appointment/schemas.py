"""Result schema returned by the appointment service - mirrors
``services/auth/schemas.py``'s shape so both pipelines can relay
``result.user_message`` the exact same way auth results already are.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from models.appointment_state import AppointmentState

AppointmentOutcome = Literal[
    "login_required",
    "needs_clarification",   # a provided value failed validation
    "awaiting_more_info",    # still missing one or more slots
    "ready_to_confirm",      # all 4 slots valid - awaiting explicit approval
                             # (Pass 2 / LangChain graph only; book_appointment()
                             # never returns this to its callers - it resolves
                             # it immediately into "confirmed"/"slot_full")
    "details_changed",       # approval resumed but pending fields changed
                             # since the summary was shown - refused, not booked
    "slot_full",
    "confirmed",
    "cancelled",
    "nothing_to_cancel",
]


@dataclass
class AppointmentActionResult:
    outcome: AppointmentOutcome
    user_message: str
    appointment_state: Optional[AppointmentState] = None
    appointment_id: Optional[str] = None
