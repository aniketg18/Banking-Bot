"""Chat page — compact two-card layout, session-id labels, trash-can delete."""
from __future__ import annotations

import html
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import streamlit as st
import streamlit.components.v1 as components

from controllers import session_controller
from controllers.chat_controller import ask
from schemas.chat_schemas import ChatSource
from services import auth
from services.auth.masking import mask_in_text

IST = ZoneInfo("Asia/Kolkata")

# Chat bordered container height. Picked so title + bordered card +
# sticky chat input all fit inside a ~650 px laptop viewport.
CHAT_SCROLL_HEIGHT = 370

# Session column stacks a 2-column top row (New chat btn + collapse
# toggle, ~44 px) + Streamlit's natural gap (~8 px) + the bordered list.
# To make the session-list bottom border land at the same y-coordinate
# as the chat-area bottom border, subtract that top-row cost.
_SESSION_TOP_ROW_PX = 44
_INTER_BLOCK_GAP_PX = 8
SESSIONS_SCROLL_HEIGHT = CHAT_SCROLL_HEIGHT - _SESSION_TOP_ROW_PX - _INTER_BLOCK_GAP_PX


def render() -> None:
    _init_state()

    # Widened from [3.3, 1.4] - that ratio was sized for the original
    # 2-segment toggle (LangChain / Custom RAG) and wrapped the third
    # "LangGraph" segment onto its own line once added.
    header_col, toggle_col = st.columns([2.5, 2.2], gap="small")
    with header_col:
        _render_compact_header()
    with toggle_col:
        _render_pipeline_toggle()

    # Two layouts — collapsed rail gives the message area nearly the full width.
    if st.session_state.session_rail_collapsed:
        col_sidebar, col_chat = st.columns([0.18, 4.6], gap="small")
        with col_sidebar:
            _render_collapsed_rail()
    else:
        col_sidebar, col_chat = st.columns([1.1, 3.6], gap="small")
        with col_sidebar:
            _render_session_sidebar()

    with col_chat:
        _render_messages_area()

    # Phase 2 of the two-phase render: the previous rerun queued a
    # prompt and painted the user bubble + typing indicator INSIDE
    # the chat container. Now we run the agent, store the response,
    # and rerun once more to swap the typing bubble for the real one.
    pending_question = st.session_state.pending_agent_question
    if pending_question:
        _run_agent_for_pending(pending_question)
        st.session_state.pending_agent_question = None
        st.rerun()

    # Chip (welcome or suggestion) clicks arrive via pending_chip_prompt.
    # Treat identically to typed input.
    pending_chip = st.session_state.pop("pending_chip_prompt", None)
    if pending_chip:
        _queue_user_message(pending_chip)
        st.rerun()

    # Lock the input + chips while an agent call is mid-flight so the
    # user can't queue more messages before the current reply arrives.
    # Without this, submits pile up and the DB ends up with u/u/u then
    # a/a/a instead of alternating u/a/u/a.
    waiting_for_agent = bool(st.session_state.get("pending_agent_question"))
    prompt = st.chat_input(
        "Thinking - please wait..." if waiting_for_agent
        else "Ask a banking question...",
        disabled=waiting_for_agent,
    )
    if prompt:
        _queue_user_message(prompt)
        st.rerun()

    _auto_scroll_to_bottom()


# ---------------------------------------------------------------------------
#  State
# ---------------------------------------------------------------------------
def _init_state() -> None:
    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "session_delete_confirm_id" not in st.session_state:
        st.session_state.session_delete_confirm_id = None
    if "session_rail_collapsed" not in st.session_state:
        st.session_state.session_rail_collapsed = False
    if "pending_chip_prompt" not in st.session_state:
        st.session_state.pending_chip_prompt = None
    if "show_more_actions" not in st.session_state:
        st.session_state.show_more_actions = False
    # Two-phase chat render: when a prompt is in-flight we keep it
    # here so the next render can show a typing bubble INSIDE the
    # chat container BEFORE the agent is invoked. Once the agent
    # returns, this is cleared.
    if "pending_agent_question" not in st.session_state:
        st.session_state.pending_agent_question = None
    # Remember which fallback tier served the last reply, so we can
    # toast the user when it changes.
    if "last_model_tier" not in st.session_state:
        st.session_state.last_model_tier = None
    # Which answer pipeline this session is currently using. Default
    # stays the existing LangChain agent - flipping the switch routes
    # every SUBSEQUENT turn through the custom RAG pipeline instead.
    if "chat_pipeline" not in st.session_state:
        st.session_state.chat_pipeline = "langchain"


def _toggle_rail() -> None:
    st.session_state.session_rail_collapsed = (
        not st.session_state.session_rail_collapsed
    )


def _format_ist_short(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST).strftime("%b %d · %H:%M")


def _safe_markdown(text: str) -> str:
    """Pre-process assistant text before handing it to ``st.markdown``.

    Streamlit's renderer treats ``$...$`` as LaTeX math, which stacks
    characters vertically when the content has newlines or spaces. We
    escape every ``$`` so dollar figures like ``$10,000`` render as text.
    """
    if not text:
        return text
    return text.replace("$", r"\$")


# ---------------------------------------------------------------------------
#  Header — title + badge inline, no second row
# ---------------------------------------------------------------------------
def _render_compact_header() -> None:
    active = st.session_state.current_session_id is not None
    badge = (
        '  <span class="session-badge">Session Active</span>' if active else ""
    )
    st.markdown(
        f'<h2 class="chat-title-inline">Chat with Banking Assistant{badge}</h2>',
        unsafe_allow_html=True,
    )


_PIPELINE_OPTION_LABELS = ["LangChain", "Custom RAG", "LangGraph"]
_PIPELINE_LABEL_TO_KEY = {
    "LangChain": "langchain",
    "Custom RAG": "custom_rag",
    "LangGraph": "langgraph",
}
_PIPELINE_KEY_TO_LABEL = {v: k for k, v in _PIPELINE_LABEL_TO_KEY.items()}
_PIPELINE_TOAST_NAME = {
    "langchain": "LangChain agent",
    "custom_rag": "custom RAG pipeline",
    "langgraph": "LangGraph pipeline",
}


def _render_pipeline_toggle() -> None:
    """Switch at the top of the Chat page: LangChain agent (default),
    the custom LangChain-free RAG pipeline, or the LangGraph learning
    pipeline. Flips ONLY which pipeline future turns route through -
    it never touches the chat history, the session, or the auth
    state, all of which are shared infrastructure across all three.
    """
    current_label = _PIPELINE_KEY_TO_LABEL.get(
        st.session_state.chat_pipeline, "LangChain"
    )
    choice = st.segmented_control(
        "Pipeline",
        _PIPELINE_OPTION_LABELS,
        default=current_label,
        label_visibility="collapsed",
        key="pipeline_toggle",
    )
    if choice is None:
        choice = current_label
    new_pipeline = _PIPELINE_LABEL_TO_KEY[choice]
    if new_pipeline != st.session_state.chat_pipeline:
        st.session_state.chat_pipeline = new_pipeline
        st.toast(
            f"Switched to the {_PIPELINE_TOAST_NAME[new_pipeline]}.",
            icon="🔀",
        )


# ---------------------------------------------------------------------------
#  Left — session list (session_id labels, trash-can delete)
# ---------------------------------------------------------------------------
def _render_session_sidebar() -> None:
    # Top row: New chat button + collapse-rail toggle.
    btn_new, btn_collapse = st.columns([4, 1], gap="small")
    with btn_new:
        if st.button("New chat", use_container_width=True, type="primary"):
            _start_new_chat()
            st.rerun()
    with btn_collapse:
        if st.button(
            "«",
            key="collapse_rail",
            help="Hide session list - widen chat area",
            use_container_width=True,
        ):
            _toggle_rail()
            st.rerun()

    sessions = session_controller.list_recent_sessions(limit=50)
    with st.container(height=SESSIONS_SCROLL_HEIGHT, border=True):
        if not sessions:
            st.caption("_No saved chats yet._")
            return
        for s in sessions:
            _render_session_row(s)


def _render_collapsed_rail() -> None:
    """Thin column shown when the session list is collapsed.

    Only the expand-rail toggle. Clicking brings the full session list back.
    """
    if st.button(
        "»",
        key="expand_rail",
        help="Show session list",
        use_container_width=True,
    ):
        _toggle_rail()
        st.rerun()


def _render_session_row(s) -> None:
    is_current = s.session_id == st.session_state.current_session_id
    is_confirming = st.session_state.session_delete_confirm_id == s.session_id

    # Show a short session_id snippet that fits on ONE line in the narrow rail.
    label_id = s.session_id[:14] + "…"
    marker = "• " if is_current else "  "
    label = f"{marker}{label_id}"

    tooltip_title = s.session_title or "New chat"
    tooltip = (
        f"{tooltip_title}\n"
        f"id: {s.session_id}\n"
        f"{s.message_count} messages · {s.status}\n"
        f"Last: {_format_ist_short(s.last_message_at or s.created_at)}"
    )

    open_col, del_col = st.columns([5, 1], gap="small")
    with open_col:
        if st.button(
            label,
            key=f"open_{s.session_id}",
            use_container_width=True,
            help=tooltip,
        ):
            _open_session(s.session_id)
            st.rerun()

    with del_col:
        # Trash-can icon for delete (toggles to a confirm icon on first click).
        del_label = "✓" if is_confirming else "🗑"
        del_help = (
            "Confirm permanent deletion of this session"
            if is_confirming
            else "Delete this session permanently"
        )
        if st.button(
            del_label,
            key=f"del_{s.session_id}",
            help=del_help,
            use_container_width=True,
            type="primary" if is_confirming else "secondary",
        ):
            if is_confirming:
                _delete_session(s.session_id)
            else:
                st.session_state.session_delete_confirm_id = s.session_id
                st.rerun()


def _start_new_chat() -> None:
    if st.session_state.current_session_id and st.session_state.chat_history:
        session_controller.end_session(st.session_state.current_session_id)
    st.session_state.current_session_id = None
    st.session_state.chat_history = []
    st.session_state.session_delete_confirm_id = None


def _open_session(session_id: str) -> None:
    load_session_into_state(session_id)


def load_session_into_state(session_id: str) -> None:
    """Load a session's messages into Streamlit state so the Chat page
    renders it. Safe to call from other pages (e.g. History) - it only
    touches ``st.session_state``.

    Reconstructs ``model_tier`` for older messages that were saved
    before the field existed: we infer it from ``model_used`` using the
    same classifier the agent service uses when answering new turns.
    """
    from services.chatbot.agent_service import _classify_tier
    st.session_state.current_session_id = session_id
    st.session_state.session_delete_confirm_id = None
    msgs = session_controller.get_messages(session_id)
    rebuilt: list[dict] = []
    for m in msgs:
        md = m.metadata or {}
        # Prefer the tier that was explicitly saved with the message.
        # Fall back to inferring from ``model_used`` for old rows.
        if m.role == "assistant":
            if m.model_used == "error":
                tier = "error"
            elif m.model_used == "custom_rag_pipeline":
                tier = "custom"
            elif m.model_used == "langgraph_pipeline":
                tier = "langgraph"
            else:
                tier = md.get("model_tier") or _classify_tier(m.model_used or "")
        else:
            tier = "primary"  # not used for user bubbles
        rebuilt.append(
            {
                "role": m.role,
                "content": m.content,
                "latency_ms": m.latency_ms,
                "model_used": m.model_used,
                "model_tier": tier,
                "error": md.get("error"),
                "sources": [],
                "route": md.get("route", ""),
            }
        )
    st.session_state.chat_history = rebuilt


def _delete_session(session_id: str) -> None:
    summary = session_controller.delete_session(session_id)
    st.session_state.session_delete_confirm_id = None
    if st.session_state.current_session_id == session_id:
        st.session_state.current_session_id = None
        st.session_state.chat_history = []
    st.toast(
        f"Deleted session · removed {summary['messages_removed']} message(s)",
        icon="🗑️",
    )
    st.rerun()


# ---------------------------------------------------------------------------
#  Right — messages
# ---------------------------------------------------------------------------
# Quick-starter chips shown on an empty session. Clicking one submits
# the full text as the user's first message.
WELCOME_CHIPS: list[tuple[str, str]] = [
    ("💰", "Check my account balance"),
    ("📜", "Show my recent transactions"),
    ("ℹ️", "Tell me about minimum balance rules"),
    ("💸", "Help with UPI, NEFT, IMPS transfers"),
    ("📅", "Book an appointment"),
    ("🧾", "Calculate loan EMI at 7% interest"),
]

# Secondary chips that appear UNDER the primary chip row when the
# "Others" chip is clicked. Each submits as a normal message.
SECONDARY_ACTION_CHIPS: list[str] = [
    "I need a cheque book",
    "Send me a passbook",
    "I lost my card",
    "Switch to another account",
]


def _toast_tier_change(prev_tier: str, new_tier: str, model_name: str) -> None:
    """One-line Streamlit toast letting the user know the fallback chain
    switched tiers since the previous reply.
    """
    pretty = {
        "primary":  "primary (Groq 120b)",
        "fallback": "fallback (Groq 20b)",
        "gemini":   "Gemini (cross-provider)",
    }
    if new_tier == "fallback":
        st.toast(
            f"Switched to {pretty.get(new_tier, new_tier)} — primary model "
            "is throttled.",
            icon="🔁",
        )
    elif new_tier == "gemini":
        st.toast(
            f"Switched to {pretty.get(new_tier, new_tier)} — both Groq "
            "models are throttled.",
            icon="🪁",
        )
    elif new_tier == "primary" and prev_tier in {"fallback", "gemini"}:
        st.toast(
            f"Back to {pretty.get(new_tier, new_tier)}.",
            icon="✅",
        )


def _render_typing_bubble() -> None:
    """Inline typing indicator inside the chat container.

    Rendered between phase 1 (user bubble queued) and phase 2 (agent
    runs). Three bouncing dots replace the generic ``st.spinner()``
    that used to appear below the chat container as an empty strip.
    """
    st.markdown(
        '<div class="chat-row typing-row">'
        '  <div class="chat-avatar">B</div>'
        '  <div class="chat-col">'
        '    <div class="chat-bubble assistant typing-bubble">'
        '      <span class="typing-dot"></span>'
        '      <span class="typing-dot"></span>'
        '      <span class="typing-dot"></span>'
        '    </div>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )


def _render_welcome_card() -> None:
    """Shown when the chat history is empty."""
    st.markdown(
        """
        <div class="welcome-card">
            <div class="welcome-title">Hi! I'm your Banking Assistant.</div>
            <div class="welcome-sub">
                Ask about accounts, loans, UPI/NEFT, KYC, or just tap one of
                these to get started.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    waiting = bool(st.session_state.get("pending_agent_question"))
    # Two chips per row - wider than 3-up, so long labels like
    # "Help with UPI, NEFT, IMPS transfers" don't get clipped.
    cols = st.columns(2, gap="small")
    for i, (emoji, text) in enumerate(WELCOME_CHIPS):
        with cols[i % 2]:
            if st.button(
                f"{emoji}  {text}",
                key=f"welcome_chip_{i}",
                use_container_width=True,
                disabled=waiting,
            ):
                st.session_state.pending_chip_prompt = text
                st.rerun()


def _render_suggestion_chips(suggestions: list[str]) -> None:
    """Render clickable chips underneath the latest bot bubble.

    One chip is special: "Others". Clicking it doesn't submit a
    message - it toggles the secondary action row (cheque book,
    passbook, lost card, account switch).

    Chips are DISABLED while an agent call is pending so the user
    can't stack several submissions on top of each other.
    """
    if not suggestions:
        return
    cols = st.columns(min(len(suggestions), 3), gap="small")
    show_more = st.session_state.get("show_more_actions", False)
    waiting = bool(st.session_state.get("pending_agent_question"))
    for i, text in enumerate(suggestions):
        with cols[i % len(cols)]:
            label = (
                f"{text} ▲" if (text == "Others" and show_more)
                else (f"{text} ▼" if text == "Others" else text)
            )
            if st.button(
                label,
                key=f"suggest_chip_{i}_{hash(text) & 0xffff}",
                use_container_width=True,
                disabled=waiting,
            ):
                if text == "Others":
                    st.session_state.show_more_actions = not show_more
                    st.rerun()
                else:
                    # Any other chip -> submit as the user's next turn.
                    st.session_state.pending_chip_prompt = text
                    st.session_state.show_more_actions = False
                    st.rerun()

    # Secondary row, only when Others is in suggestions AND toggled on.
    if show_more and "Others" in suggestions:
        more_cols = st.columns(
            min(len(SECONDARY_ACTION_CHIPS), 4), gap="small"
        )
        for i, text in enumerate(SECONDARY_ACTION_CHIPS):
            with more_cols[i % len(more_cols)]:
                if st.button(
                    text,
                    key=f"more_chip_{i}_{hash(text) & 0xffff}",
                    use_container_width=True,
                    disabled=waiting,
                ):
                    st.session_state.pending_chip_prompt = text
                    st.session_state.show_more_actions = False
                    st.rerun()


def _render_messages_area() -> None:
    # ONE bordered scrollable container for the messages area.
    with st.container(height=CHAT_SCROLL_HEIGHT, border=True):
        if not st.session_state.chat_history:
            _render_welcome_card()
        last_idx = len(st.session_state.chat_history) - 1
        for i, msg in enumerate(st.session_state.chat_history):
            _render_bubble(msg, is_latest=(i == last_idx))

        # Typing bubble - rendered only while the agent is running.
        # pending_agent_question is set at phase-1 queue time and
        # cleared after phase-2 runs the agent.
        if st.session_state.get("pending_agent_question"):
            _render_typing_bubble()

        # Suggestion chips under the LATEST bot bubble (if the response
        # attached any). Hidden while an agent call is pending so the
        # user can't stack a second request on top.
        if (
            st.session_state.chat_history
            and not st.session_state.get("pending_agent_question")
        ):
            last = st.session_state.chat_history[-1]
            if last.get("role") == "assistant":
                suggestions = last.get("suggested_replies") or []
                if suggestions:
                    _render_suggestion_chips(suggestions)

        # Anchor for auto-scroll — the JS below scrolls this into view on rerun.
        st.markdown(
            '<div class="chat-scroll-anchor" style="height:1px;"></div>',
            unsafe_allow_html=True,
        )


def _queue_user_message(prompt: str) -> None:
    """Phase 1 of the two-phase render.

    Append the (masked, if applicable) user bubble to chat_history and
    stash the RAW prompt so the next rerun can render a typing bubble
    inside the chat container and then run the agent.
    """
    session_id_before = st.session_state.current_session_id

    display_prompt = prompt
    if session_id_before:
        stage_before = auth.get_auth_state(session_id_before).stage
        if stage_before == "awaiting_phone":
            display_prompt = mask_in_text(prompt, "phone")
        elif stage_before == "awaiting_otp":
            display_prompt = mask_in_text(prompt, "otp")

    st.session_state.chat_history.append(
        {"role": "user", "content": display_prompt}
    )
    st.session_state.pending_agent_question = prompt


def _run_agent_for_pending(prompt: str) -> None:
    """Phase 2 of the two-phase render.

    Called on the SECOND rerun after the user hit send. The user
    bubble and a typing-indicator bubble have already been painted
    inside the chat container at this point, so the user sees
    'Thinking...' in the right place while the LLM runs.
    """
    session_id_before = st.session_state.current_session_id
    pipeline = st.session_state.get("chat_pipeline", "langchain")
    response, session_id = ask(
        prompt, session_id=session_id_before, pipeline=pipeline,
    )

    # Retroactive masking for the live bubble if the agent chained an
    # auth tool call that extracted digits from free-form text.
    if response.tools_called:
        if "submit_phone" in response.tools_called:
            st.session_state.chat_history[-1]["content"] = mask_in_text(
                st.session_state.chat_history[-1]["content"], "phone"
            )
        if "submit_otp" in response.tools_called:
            st.session_state.chat_history[-1]["content"] = mask_in_text(
                st.session_state.chat_history[-1]["content"], "otp"
            )

    if session_id and session_id != session_id_before:
        st.session_state.current_session_id = session_id

    # Surface a small toast when the fallback chain actually switched
    # models since the last assistant turn. Primary-to-primary is
    # silent (99 % of the time).
    prev_tier = st.session_state.get("last_model_tier")
    new_tier = response.model_tier
    if prev_tier and new_tier != prev_tier and new_tier not in {"error", "unknown", "system"}:
        _toast_tier_change(prev_tier, new_tier, response.model_used)
    elif prev_tier is None and new_tier in {"fallback", "gemini"}:
        # Very first reply of the session is already on a fallback -
        # worth telling the user even without a "previous" baseline.
        _toast_tier_change("primary", new_tier, response.model_used)
    st.session_state.last_model_tier = new_tier

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": response.answer,
            "sources": response.sources,
            "latency_ms": response.latency_ms,
            "model_used": response.model_used,
            "model_tier": response.model_tier,
            "error": response.error,
            "suggested_replies": response.suggested_replies,
            "route": response.route,
        }
    )


def _auto_scroll_to_bottom() -> None:
    """Scrolls the chat message container to its bottom after each rerun.

    Uses ``scrollTop`` on the INNER scrollable ancestor only - never
    ``scrollIntoView`` on the anchor - because scrollIntoView will
    scroll the document itself when the anchor is far down the DOM,
    pushing the Chat page header out of the viewport. We also zero the
    document scroll explicitly so returning to the Chat tab always
    lands at the top.
    """
    if not st.session_state.get("chat_history"):
        return
    st.markdown('<div class="collapse-component">', unsafe_allow_html=True)
    components.html(
        """
        <script>
            function scrollChatToBottom() {
                const doc = window.parent.document;

                // 1. Keep the document itself at scrollTop=0. overflow:hidden
                //    only hides the scrollbar - programmatic scroll still
                //    shifts content.
                doc.documentElement.scrollTop = 0;
                doc.body.scrollTop = 0;

                // 2. Find the chat anchor, then walk up to the nearest
                //    scrollable ancestor and set its scrollTop directly.
                const anchors = doc.querySelectorAll('.chat-scroll-anchor');
                if (!anchors.length) return;
                const anchor = anchors[anchors.length - 1];

                let el = anchor.parentElement;
                while (el && el !== doc.body) {
                    const style = window.getComputedStyle(el);
                    const overflowY = style.overflowY;
                    const scrollable = overflowY === 'auto' || overflowY === 'scroll';
                    if (scrollable && el.scrollHeight > el.clientHeight) {
                        el.scrollTop = el.scrollHeight;
                        return;
                    }
                    el = el.parentElement;
                }
            }
            scrollChatToBottom();
            setTimeout(scrollChatToBottom, 80);
            setTimeout(scrollChatToBottom, 250);
            setTimeout(scrollChatToBottom, 600);
        </script>
        """,
        height=0,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
#  Bubbles
# ---------------------------------------------------------------------------
def _render_bubble(msg: dict, *, is_latest: bool = False) -> None:
    # Only the very last bubble gets the "fresh-arrival" fade so older
    # messages don't re-animate on every rerun (feels flickery).
    fresh = " fresh-bubble" if is_latest else ""

    if msg["role"] == "user":
        safe = html.escape(msg["content"]).replace("\n", "<br>")
        st.markdown(
            f"""
            <div class="chat-row user{fresh}">
                <div class="chat-col">
                    <div class="chat-bubble user">{safe}</div>
                </div>
                <div class="chat-avatar user">U</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f"""
        <div class="chat-row{fresh}">
            <div class="chat-avatar">B</div>
            <div class="chat-col">
                <div class="chat-bubble assistant">
        """,
        unsafe_allow_html=True,
    )
    # Streamlit's markdown interprets bare `$` as the start of a LaTeX math
    # block, which was stacking "$10,000" vertically on currency figures.
    # Escaping the dollar sign disables math-mode for the whole bubble.
    st.markdown(_safe_markdown(msg["content"]))
    st.markdown("</div>", unsafe_allow_html=True)

    sources = msg.get("sources") or []
    if sources:
        # Group by filename so the user can tell which documents the
        # answer actually drew from (vs. single-chunk outliers from
        # unrelated files that happened to score high).
        by_file: dict[str, list[ChatSource]] = {}
        for s in sources:
            if isinstance(s, ChatSource):
                by_file.setdefault(s.source_filename, []).append(s)

        header = (
            f"Sources — {len(by_file)} document(s), {len(sources)} chunk(s)"
        )
        with st.expander(header, expanded=False):
            # Sort documents by their best chunk's score (descending).
            ordered = sorted(
                by_file.items(),
                key=lambda kv: max((c.score or 0) for c in kv[1]),
                reverse=True,
            )
            for filename, chunks in ordered:
                chunks_sorted = sorted(
                    chunks, key=lambda c: c.chunk_index or 0
                )
                chunk_descs = ", ".join(
                    f"chunk {c.chunk_index} ({(c.score or 0):.2f})"
                    for c in chunks_sorted
                )
                best = max((c.score or 0) for c in chunks)
                st.caption(
                    f"**{filename}** · top score {best:.2f} · {chunk_descs}"
                )

    # Footer line: latency · model · tier badge · optional error
    tier = msg.get("model_tier") or "primary"
    tier_label_map = {
        "primary":  "primary",
        "fallback": "fallback",
        "gemini":   "gemini (3rd)",
        "custom":   "custom RAG",
        "langgraph": "LangGraph",
        "system":   "awaiting approval",
        "error":    "error",
        "unknown":  "unknown",
    }
    tier_label = tier_label_map.get(tier, tier)
    model_used = msg.get("model_used") or "—"
    footer_html = (
        f'<div class="chat-footer">'
        f'<span>{msg.get("latency_ms", 0)} ms</span>'
        f'<span class="footer-dot">·</span>'
        f'<code>{html.escape(model_used)}</code>'
        f'<span class="model-tier-badge tier-{tier}">{tier_label}</span>'
    )
    # Route badge - only the custom RAG pipeline populates this
    # (greeting / faq / tool calling / rejected). The LangChain agent
    # leaves it empty, so nothing extra renders for those messages.
    route = msg.get("route") or ""
    if route:
        route_css = route.replace(" ", "-").lower()
        footer_html += (
            f'<span class="footer-dot">·</span>'
            f'<span class="route-badge route-{html.escape(route_css)}">'
            f'{html.escape(route)}</span>'
        )
    if msg.get("error"):
        footer_html += (
            f'<span class="footer-dot">·</span>'
            f'<span class="footer-err">⚠️ {html.escape(str(msg["error"]))[:120]}</span>'
        )
    footer_html += "</div>"
    st.markdown(footer_html, unsafe_allow_html=True)
    st.markdown("</div></div>", unsafe_allow_html=True)
