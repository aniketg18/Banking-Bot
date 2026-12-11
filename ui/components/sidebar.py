"""Left-hand sidebar: brand header + 3 navigation buttons. Nothing else."""
from __future__ import annotations

import streamlit as st

NAV_ITEMS: list[tuple[str, str]] = [
    ("upload", "📤  Upload"),
    ("chat", "💬  Chat"),
    ("history", "🔍  Search & History"),
]


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
                <div class="brand-icon">🏦</div>
                <div>
                    <div class="brand-title">Banking Assistant</div>
                    <div class="brand-subtitle">Your banking copilot</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for key, label in NAV_ITEMS:
            is_active = st.session_state.get("page") == key
            button_type = "primary" if is_active else "secondary"
            if st.button(
                label,
                key=f"nav_{key}",
                use_container_width=True,
                type=button_type,
            ):
                st.session_state.page = key
                st.rerun()
