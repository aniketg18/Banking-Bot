"""Streamlit entrypoint — sidebar navigation across Upload / Chat / History."""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path when Streamlit launches this file directly.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from ui.components.sidebar import render_sidebar  # noqa: E402
from ui.pages import chat_page, history_page, upload_page  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

PAGE_RENDERERS = {
    "upload": upload_page.render,
    "chat": chat_page.render,
    "history": history_page.render,
}


def _inject_css() -> None:
    css_path = Path(__file__).parent / "static" / "styles.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Banking RAG Assistant",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={},
    )
    _inject_css()

    if "page" not in st.session_state:
        st.session_state.page = "upload"

    render_sidebar()

    current = st.session_state.page
    renderer = PAGE_RENDERERS.get(current, upload_page.render)
    renderer()


if __name__ == "__main__":
    logger.info("Streamlit app booting")
    main()
