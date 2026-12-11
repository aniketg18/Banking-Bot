"""Appointment-booking state machine - pipeline-agnostic, same
pattern as services/auth. Called directly by both the LangChain
tool wrapper (tools/appointment_tools.py) and the custom_rag
dispatcher (custom_rag/tool_bridge.py).

``stage_appointment`` / ``confirm_pending_appointment`` / ``pending_fields``
are the Pass 2 split used by the LangChain agent's human-in-the-loop
approval graph - see ``appointment_service``'s module docstring.
custom_rag keeps using ``book_appointment`` exactly as before."""
from services.appointment.appointment_service import (
    SLOTS_PER_HOUR,
    book_appointment,
    cancel_appointment_booking,
    confirm_pending_appointment,
    get_appointment_state,
    pending_fields,
    stage_appointment,
)
from services.appointment.schemas import AppointmentActionResult

__all__ = [
    "book_appointment",
    "stage_appointment",
    "confirm_pending_appointment",
    "pending_fields",
    "cancel_appointment_booking",
    "get_appointment_state",
    "AppointmentActionResult",
    "SLOTS_PER_HOUR",
]
