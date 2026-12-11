"""Passbook request flow for ``langgraph_pipeline`` - gated by the
SAME interrupt()-based approval pattern as ``chequebook.py``, added
after the user flagged that passbook requests went straight through
with no confirmation step, same as cheque-book did before.

Simpler than chequebook.py even: ``tools.request_passbook`` takes no
arguments beyond ``session_id`` (no leaves/account-type-eligibility
check - any authenticated account can request one), so there's no
extra per-request detail to carry through the interrupt() pause.

OWN COPY of the PASSBOOK_RE trigger pattern ``tool_bridge.py`` used
to also define - that branch was removed from there, same reasoning
as chequebook.py's docstring: a passbook request now ALWAYS goes
through this module, so there is exactly one place it can happen.
"""
from __future__ import annotations

import re
from typing import TypedDict

from langgraph_pipeline._fuzzy import closest_distance
from services import auth
from tools import request_passbook

_REQUEST_SIGNAL = r"(?:need|want|like|req(?:uest)?|require|get|send|give|order|issue|apply)"
PASSBOOK_RE = re.compile(
    rf"\b{_REQUEST_SIGNAL}\b(?:\s+\S+){{0,3}}\s+passbooks?\b|"
    rf"\bpassbooks?\b(?:\s+\S+){{0,3}}\s+\b{_REQUEST_SIGNAL}\b",
    re.IGNORECASE,
)
_REQUEST_SIGNAL_RE = re.compile(_REQUEST_SIGNAL, re.IGNORECASE)
_PASSBOOK_TARGETS = ("passbook",)
_MAX_TYPO_DISTANCE = 2


class PassbookStage(TypedDict):
    message: str
    outcome: str               # "ready_to_confirm" | "login_redirect"


def looks_like_passbook_trigger(text: str) -> bool:
    t = text or ""
    if PASSBOOK_RE.search(t):
        return True
    # Typo-tolerant fallback - same reasoning as
    # chequebook.py's identical fallback.
    if not _REQUEST_SIGNAL_RE.search(t):
        return False
    for tok in re.findall(r"[a-zA-Z]+", t.lower()):
        if len(tok) >= 5 and closest_distance(tok, _PASSBOOK_TARGETS) <= _MAX_TYPO_DISTANCE:
            return True
    return False


def handle_passbook_request(user_text: str, session_id: str) -> PassbookStage:
    """Stage (never submit) a passbook request. Returns the message to
    show plus an outcome graph.py's conditional edge reads to decide
    whether to route to the approval node at all - "login_redirect"
    is terminal, nothing to approve."""
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated":
        from langgraph_pipeline.tool_bridge import handle_tool_calling
        return {
            "message": handle_tool_calling(user_text, session_id),
            "outcome": "login_redirect",
        }

    message = (
        f"You're about to request a passbook for account "
        f"{state.authenticated_account_number}. Shall I go ahead? "
        "Reply 'yes' to confirm or 'no' to cancel."
    )
    return {"message": message, "outcome": "ready_to_confirm"}


def confirm_passbook_request(session_id: str) -> str:
    """Actually submit the request - only ever called AFTER the
    interrupt()-based approval node gets an explicit 'yes'."""
    return request_passbook.invoke({"session_id": session_id})
