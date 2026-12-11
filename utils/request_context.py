"""Per-request correlation ID stored in a contextvar so logs stay traceable."""
from __future__ import annotations

from contextvars import ContextVar

from utils.ids import generate_id

_request_id: ContextVar[str] = ContextVar("request_id", default="")


def new_request_id() -> str:
    """Generate and set a new request ID for the current context."""
    rid = generate_id("req")
    _request_id.set(rid)
    return rid


def get_request_id() -> str:
    """Return the current request ID, empty string if not set."""
    return _request_id.get()


def set_request_id(rid: str) -> None:
    """Override the current request ID (used when resuming from the UI)."""
    _request_id.set(rid)
