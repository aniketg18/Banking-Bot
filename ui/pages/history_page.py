"""Chat History page - keyword search across every saved message.

Backed by the MongoDB text index ``chat_messages.content_text``. When the
search box is empty, shows the most recent sessions so the user can jump
back to any past conversation. Clicking any result opens that session on
the Chat page.
"""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Iterable
from zoneinfo import ZoneInfo

import streamlit as st

from controllers import session_controller
from models.message import ChatMessage
from models.session import ChatSession
from ui.pages.chat_page import load_session_into_state

IST = ZoneInfo("Asia/Kolkata")
MAX_SNIPPET_CHARS = 220
RECENT_SESSION_LIMIT = 25


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------
def render() -> None:
    _init_state()

    st.markdown(
        '<h2 class="chat-title-inline">Search &amp; History</h2>',
        unsafe_allow_html=True,
    )
    query = st.text_input(
        "Search",
        placeholder="Search in past conversations - try 'debit card' or 'savings'",
        label_visibility="collapsed",
        key="history_query",
    )

    query = (query or "").strip()
    if query:
        _render_search_results(query)
    else:
        _render_recent_sessions()


# ---------------------------------------------------------------------------
#  State
# ---------------------------------------------------------------------------
def _init_state() -> None:
    if "history_query" not in st.session_state:
        st.session_state.history_query = ""
    if "history_delete_confirm_id" not in st.session_state:
        st.session_state.history_delete_confirm_id = None


# ---------------------------------------------------------------------------
#  Search view
# ---------------------------------------------------------------------------
def _render_search_results(query: str) -> None:
    results = session_controller.search_messages(query, max_sessions=30)

    if not results:
        st.info(
            f"No messages matched **{html.escape(query)}**. Try a different "
            "keyword or clear the box to see recent chats."
        )
        return

    total_sessions = len(results)
    total_matches = sum(r["total_matches_in_session"] for r in results)
    st.caption(
        f"Found {total_matches} match(es) across {total_sessions} session(s)."
    )

    for row in results:
        _render_result_card(row, query=query)


def _render_result_card(row: dict, *, query: str) -> None:
    session: ChatSession = row["session"]
    matches: list[ChatMessage] = row["matches"]
    extras = row["total_matches_in_session"] - len(matches)

    with st.container(border=True):
        header_col, open_col = st.columns([5, 1], gap="small")
        with header_col:
            title = session.session_title or "Untitled chat"
            st.markdown(f"**{html.escape(title)}**")
            st.caption(
                f"`{session.session_id}`  &middot;  "
                f"{session.message_count} message(s)  &middot;  "
                f"last activity {_format_ist(session.last_message_at or session.created_at)}"
            )
        with open_col:
            if st.button(
                "Open",
                key=f"open_result_{session.session_id}",
                use_container_width=True,
                type="primary",
            ):
                _jump_to_chat(session.session_id)

        for msg in matches:
            _render_match_snippet(msg, query=query)

        if extras > 0:
            st.caption(f"+ {extras} more match(es) in this session")


def _render_match_snippet(msg: ChatMessage, *, query: str) -> None:
    who = "You" if msg.role == "user" else "Assistant"
    snippet = _extract_snippet(msg.content, query)
    highlighted = _highlight_terms(snippet, query)
    when = _format_ist(msg.created_at)
    st.markdown(
        f"<div class='history-snippet'>"
        f"<span class='history-snippet-who'>{who}</span>"
        f"<span class='history-snippet-when'>&middot; {when}</span>"
        f"<div class='history-snippet-text'>{highlighted}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
#  Recent-sessions view (empty-query state)
# ---------------------------------------------------------------------------
def _render_recent_sessions() -> None:
    sessions = session_controller.list_recent_sessions(limit=RECENT_SESSION_LIMIT)
    if not sessions:
        st.info(
            "No chats yet. Head to the Chat page and ask a banking question "
            "to start one."
        )
        return

    st.caption(f"Showing the {len(sessions)} most recent conversation(s).")

    for s in sessions:
        is_confirming = (
            st.session_state.history_delete_confirm_id == s.session_id
        )
        with st.container(border=True):
            title_col, open_col, del_col = st.columns([5, 1, 1], gap="small")
            with title_col:
                title = s.session_title or "Untitled chat"
                st.markdown(f"**{html.escape(title)}**")
                st.caption(
                    f"`{s.session_id}`  &middot;  "
                    f"{s.message_count} message(s)  &middot;  "
                    f"status {s.status}  &middot;  "
                    f"last activity {_format_ist(s.last_message_at or s.created_at)}"
                )
            with open_col:
                if st.button(
                    "Open",
                    key=f"open_recent_{s.session_id}",
                    use_container_width=True,
                    type="primary",
                ):
                    _jump_to_chat(s.session_id)
            with del_col:
                del_label = "Confirm" if is_confirming else "Delete"
                if st.button(
                    del_label,
                    key=f"del_recent_{s.session_id}",
                    use_container_width=True,
                ):
                    if is_confirming:
                        _delete_session(s.session_id)
                    else:
                        st.session_state.history_delete_confirm_id = s.session_id
                        st.rerun()


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------
def _jump_to_chat(session_id: str) -> None:
    load_session_into_state(session_id)
    st.session_state.page = "chat"
    st.rerun()


def _delete_session(session_id: str) -> None:
    summary = session_controller.delete_session(session_id)
    st.session_state.history_delete_confirm_id = None
    if st.session_state.get("current_session_id") == session_id:
        st.session_state.current_session_id = None
        st.session_state.chat_history = []
    st.toast(
        f"Deleted session - removed {summary['messages_removed']} message(s)",
        icon="🗑️",
    )
    st.rerun()


def _format_ist(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST).strftime("%b %d, %Y %H:%M IST")


def _extract_snippet(text: str, query: str) -> str:
    """Return a window around the first matching term, up to MAX_SNIPPET_CHARS."""
    text = text.replace("\n", " ").strip()
    if len(text) <= MAX_SNIPPET_CHARS:
        return text

    terms = _query_terms(query)
    lower = text.lower()
    first_hit = -1
    for term in terms:
        pos = lower.find(term.lower())
        if pos != -1 and (first_hit == -1 or pos < first_hit):
            first_hit = pos
    if first_hit == -1:
        return text[:MAX_SNIPPET_CHARS] + "..."

    half = MAX_SNIPPET_CHARS // 2
    start = max(0, first_hit - half)
    end = min(len(text), start + MAX_SNIPPET_CHARS)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def _highlight_terms(text: str, query: str) -> str:
    """HTML-escape, then wrap query terms in <mark> for the snippet view."""
    escaped = html.escape(text)
    terms = _query_terms(query)
    if not terms:
        return escaped
    # Longest first so "savings account" doesn't get overshadowed by "account".
    terms_sorted = sorted(set(terms), key=len, reverse=True)
    pattern = re.compile(
        "(" + "|".join(re.escape(t) for t in terms_sorted) + ")",
        flags=re.IGNORECASE,
    )
    return pattern.sub(r"<mark>\1</mark>", escaped)


def _query_terms(query: str) -> list[str]:
    """Split the query the same way MongoDB's text index does (roughly):
    alphanumeric tokens, min length 2, lower-cased."""
    tokens: Iterable[str] = re.findall(r"\w{2,}", query or "", flags=re.UNICODE)
    return [t for t in tokens if t]
