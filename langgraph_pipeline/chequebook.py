"""Cheque-book request flow for ``langgraph_pipeline`` - gated by the
SAME interrupt()-based approval pattern as ``appointment.py``'s
booking flow, added at the user's explicit request after live
testing surfaced that a cheque-book request went straight through
with no confirmation step at all.

Much simpler than the appointment flow: there's nothing to collect
across turns (number_of_leaves defaults immediately, or is read off
the same message that triggered the request), so there's no
"collecting" stage to persist - the trigger goes straight to
"ready_to_confirm" in a single call, and graph.py's interrupt()-based
approval node handles the pause/resume the same way it does for
appointments.

OWN COPY of the CHEQUE_BOOK_RE trigger pattern ``tool_bridge.py``
used to also define for the SAME phrase - two regexes drifting apart
over time is an acceptable tradeoff for keeping this flow's
single-purpose approval logic out of tool_bridge.py's generic
dispatcher (same decoupling reasoning as everywhere else in this
package). tool_bridge.py's own cheque-book branch was removed - this
module is now the only path for a cheque-book request in this
pipeline, so there is exactly one place this can happen, not two.

Reuses ``tools.request_cheque_book`` directly (the SAME @tool object
the main LangChain agent binds, called the same way custom_rag and
this pipeline's own tool_bridge.py call every other account-action
tool - via ``.invoke()``, no LLM). Only WHEN it's called changed
(after explicit approval), never HOW.
"""
from __future__ import annotations

import re
from typing import Optional, TypedDict

from langgraph_pipeline._fuzzy import closest_distance
from services import auth
from tools import request_cheque_book

_REQUEST_SIGNAL = r"(?:need|want|like|req(?:uest)?|require|get|send|give|order|issue|apply)"
CHEQUE_BOOK_RE = re.compile(
    rf"\b{_REQUEST_SIGNAL}\b(?:\s+\S+){{0,3}}\s+(?:cheq(?:ue)?|check)\s*books?\b|"
    rf"\b(?:cheq(?:ue)?|check)\s*books?\b(?:\s+\S+){{0,3}}\s+\b{_REQUEST_SIGNAL}\b",
    re.IGNORECASE,
)
_LEAVES_RE = re.compile(r"\b(25|50|100)\b")
_REQUEST_SIGNAL_RE = re.compile(_REQUEST_SIGNAL, re.IGNORECASE)
_CHEQUEBOOK_TARGETS = ("chequebook", "checkbook")
_MAX_TYPO_DISTANCE = 2


class ChequebookStage(TypedDict):
    message: str
    outcome: str               # "ready_to_confirm" | "login_redirect" | "ineligible"
    leaves: Optional[int]


def looks_like_chequebook_trigger(text: str) -> bool:
    t = text or ""
    if CHEQUE_BOOK_RE.search(t):
        return True
    # Typo-tolerant fallback - catches merged/garbled spellings the
    # regex above can't ("cheqbook", "chequbook", "checkbok", ...)
    # without hand-adding a new regex alternative for every variant.
    # Still requires a request-signal word present somewhere in the
    # message, same as the regex does, so an unrelated word that
    # happens to be close to "chequebook" can't trigger this alone.
    if not _REQUEST_SIGNAL_RE.search(t):
        return False
    for tok in re.findall(r"[a-zA-Z]+", t.lower()):
        if len(tok) >= 6 and closest_distance(tok, _CHEQUEBOOK_TARGETS) <= _MAX_TYPO_DISTANCE:
            return True
    return False


def _extract_leaves(text: str) -> int:
    m = _LEAVES_RE.search(text or "")
    return int(m.group(1)) if m else 25


def handle_chequebook_request(user_text: str, session_id: str) -> ChequebookStage:
    """Stage (never submit) a cheque-book request. Returns the message
    to show plus an outcome graph.py's conditional edge reads to
    decide whether to route to the approval node at all - "ineligible"
    and "login_redirect" are both terminal, nothing to approve.
    """
    state = auth.get_auth_state(session_id)
    if state.stage != "authenticated":
        from langgraph_pipeline.tool_bridge import handle_tool_calling
        return {
            "message": handle_tool_calling(user_text, session_id),
            "outcome": "login_redirect",
            "leaves": None,
        }

    from repositories.account_repository import AccountRepository
    account = AccountRepository().find_by_number(state.authenticated_account_number)
    if account is None:
        return {
            "message": "The account record could not be located. Please log in again.",
            "outcome": "ineligible",
            "leaves": None,
        }
    if account.account_type not in ("savings", "current", "salary"):
        return {
            "message": (
                f"Cheque books aren't issued for a {account.account_type_display} "
                "account. Cheque books are available for Savings, Current, and "
                "Salary accounts only."
            ),
            "outcome": "ineligible",
            "leaves": None,
        }

    leaves = _extract_leaves(user_text)
    message = (
        f"You're about to request a new cheque book ({leaves} leaves) for "
        f"account {account.account_number}. Shall I go ahead? Reply 'yes' "
        "to confirm or 'no' to cancel."
    )
    return {"message": message, "outcome": "ready_to_confirm", "leaves": leaves}


def confirm_chequebook_request(session_id: str, leaves: int) -> str:
    """Actually submit the request - only ever called AFTER the
    interrupt()-based approval node gets an explicit 'yes'."""
    return request_cheque_book.invoke(
        {"session_id": session_id, "number_of_leaves": leaves}
    )
