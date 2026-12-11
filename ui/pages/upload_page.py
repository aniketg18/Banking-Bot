"""Upload Documents page — M5 + M6 + M7 + M8 wired end-to-end.

Carries the same LangChain / Custom RAG toggle as the Chat page. Each
pipeline has its own ingestion path, its own Mongo collections, and
its own documents table below - they never share data, so you can
upload the SAME file to both and compare independently.
"""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import streamlit as st

import controllers.custom_rag_controller as custom_rag_controller
from controllers.document_controller import (
    delete_document,
    ingest_batch,
    list_documents,
)
from schemas.custom_rag_schemas import (
    CustomChunkingConfig,
    CustomDocumentListItem,
)
from schemas.document_schemas import ChunkingConfig, DocumentListItem

CHUNKING_STRATEGIES = [
    "Recursive Character Splitting",
    "Character Splitting",
    "Token-Based Splitting",
    "Semantic Chunking",
]
EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
]

CUSTOM_CHUNKING_TECHNIQUES = ["Recursive", "Semantic"]
CUSTOM_ALLOWED_TYPES = [
    "pdf", "docx", "xlsx", "csv", "txt", "md", "png", "jpg", "jpeg",
]

IST = ZoneInfo("Asia/Kolkata")


def _format_ist(dt: datetime) -> str:
    """UTC in Mongo → IST for display. Kept here so the UI is the only place
    aware of the user's timezone."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST).strftime("%Y-%m-%d %H:%M")


def _build_chunking_config() -> ChunkingConfig:
    return ChunkingConfig(
        strategy=st.session_state["cfg_strategy"],
        chunk_size=int(st.session_state["cfg_size"]),
        chunk_overlap=int(st.session_state["cfg_overlap"]),
        embedding_model=st.session_state["cfg_embedding_model"],
    )


def render() -> None:
    _init_upload_state()

    title_col, toggle_col = st.columns([3.3, 1.4], gap="small")
    with title_col:
        st.title("Upload Documents")
    with toggle_col:
        _render_pipeline_toggle()

    if st.session_state.upload_pipeline == "custom_rag":
        st.caption(
            "Custom RAG pipeline — Docling extraction, hand-rolled "
            "chunking, direct sentence-transformers embeddings. Stored "
            "in its own collections, fully separate from the LangChain path."
        )
        _render_custom_rag_upload()
    else:
        st.caption(
            "LangChain pipeline — add your banking documents and "
            "configure the chunking + embedding pipeline."
        )
        _render_langchain_upload()


def _init_upload_state() -> None:
    if "upload_pipeline" not in st.session_state:
        st.session_state.upload_pipeline = "langchain"


def _render_pipeline_toggle() -> None:
    options = ["LangChain", "Custom RAG"]
    current_idx = 0 if st.session_state.upload_pipeline == "langchain" else 1
    choice = st.segmented_control(
        "Pipeline",
        options,
        default=options[current_idx],
        label_visibility="collapsed",
        key="upload_pipeline_toggle",
    )
    if choice is None:
        choice = options[current_idx]
    new_pipeline = "langchain" if choice == "LangChain" else "custom_rag"
    if new_pipeline != st.session_state.upload_pipeline:
        st.session_state.upload_pipeline = new_pipeline
        st.rerun()


# ---------------------------------------------------------------------------
#  LangChain pipeline upload UI (unchanged from before)
# ---------------------------------------------------------------------------
def _render_langchain_upload() -> None:
    # ---- Drag-drop card ----
    with st.container(border=True):
        uploaded_files = st.file_uploader(
            "Drag and drop files here or click to upload",
            type=["pdf", "docx", "xlsx", "csv", "txt", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="uploaded_files",
        )
        st.markdown(
            """
            <div class="format-pills">
                <span class="format-pill">PDF</span>
                <span class="format-pill">DOCX</span>
                <span class="format-pill">XLSX</span>
                <span class="format-pill">CSV</span>
                <span class="format-pill">TXT</span>
                <span class="format-pill">PNG</span>
                <span class="format-pill">JPG</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # ---- Chunking + embedding configuration ----
    with st.container(border=True):
        st.markdown("### ⚙️ Chunking + Embedding Configuration")
        col_a, col_b = st.columns(2)
        with col_a:
            st.selectbox("Chunking Strategy", CHUNKING_STRATEGIES, key="cfg_strategy")
            st.number_input(
                "Chunk Overlap", min_value=0, max_value=1000, value=100, step=10,
                key="cfg_overlap",
            )
        with col_b:
            st.number_input(
                "Chunk Size", min_value=128, max_value=4096, value=512, step=64,
                key="cfg_size",
            )
            st.selectbox("Embedding Model", EMBEDDING_MODELS, key="cfg_embedding_model")

        if st.session_state["cfg_strategy"] == "Semantic Chunking":
            st.info(
                "ℹ️ Semantic chunking ignores chunk size and overlap — it uses "
                "embedding-similarity breakpoints. First run downloads the "
                "embedding model (~90 MB)."
            )

        _render_primary_action(bool(uploaded_files), uploaded_files)

    st.write("")

    # ---- Uploaded documents table ----
    with st.container(border=True):
        st.markdown("### 📄 Uploaded Documents (LangChain pipeline)")
        _render_documents_table()


# ---------------------------------------------------------------------------
#  Custom RAG pipeline upload UI
# ---------------------------------------------------------------------------
def _render_custom_rag_upload() -> None:
    with st.container(border=True):
        uploaded_files = st.file_uploader(
            "Drag and drop files here or click to upload",
            type=CUSTOM_ALLOWED_TYPES,
            accept_multiple_files=True,
            key="custom_uploaded_files",
        )
        st.markdown(
            """
            <div class="format-pills">
                <span class="format-pill">PDF</span>
                <span class="format-pill">DOCX</span>
                <span class="format-pill">XLSX</span>
                <span class="format-pill">CSV</span>
                <span class="format-pill">TXT</span>
                <span class="format-pill">MD</span>
                <span class="format-pill">PNG</span>
                <span class="format-pill">JPG</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    with st.container(border=True):
        st.markdown("### ⚙️ Custom Chunking Configuration")
        col_a, col_b = st.columns(2)
        with col_a:
            st.selectbox(
                "Chunking Technique", CUSTOM_CHUNKING_TECHNIQUES,
                key="custom_cfg_technique",
            )
            st.number_input(
                "Chunk Overlap", min_value=0, max_value=500, value=50, step=10,
                key="custom_cfg_overlap",
            )
        with col_b:
            st.number_input(
                "Chunk Size", min_value=100, max_value=2000, value=500, step=50,
                key="custom_cfg_size",
            )
            st.text_input(
                "Extraction engine", value="Docling (auto, with plain-text fallback)",
                disabled=True,
            )

        if st.session_state.get("custom_cfg_technique") == "Semantic":
            st.info(
                "ℹ️ Semantic chunking ignores chunk size/overlap — it splits at "
                "embedding-similarity breakpoints between sentences instead."
            )

        has_files = bool(uploaded_files)
        if has_files:
            label = f"🚀  Ingest {len(uploaded_files)} file(s) via custom pipeline"
            if st.button(label, type="primary", use_container_width=True, key="custom_ingest_btn"):
                _run_custom_pipeline(uploaded_files)
        else:
            st.button(
                "Drop files above to ingest via the custom pipeline",
                type="primary", use_container_width=True, disabled=True,
                key="custom_ingest_btn_disabled",
            )

    st.write("")

    with st.container(border=True):
        st.markdown("### 📄 Uploaded Documents (Custom RAG pipeline)")
        _render_custom_documents_table()


def _run_custom_pipeline(uploaded_files) -> None:
    config = CustomChunkingConfig(
        technique=st.session_state.get("custom_cfg_technique", "Recursive").lower(),
        chunk_size=int(st.session_state.get("custom_cfg_size", 500)),
        chunk_overlap=int(st.session_state.get("custom_cfg_overlap", 50)),
    )
    payloads = [(uf.name, uf.getvalue()) for uf in uploaded_files]
    with st.status(
        f"Ingesting {len(payloads)} file(s) via the custom pipeline "
        f"(Docling extraction + {config.technique} chunking)...",
        expanded=True,
    ) as status:
        results = custom_rag_controller.ingest_batch(payloads, config)
        new_count = sum(1 for r in results if r.success and not r.duplicate)
        dup_count = sum(1 for r in results if r.success and r.duplicate)
        failed = sum(1 for r in results if not r.success)

        for r in results:
            if not r.success:
                status.write(f"❌ **{r.filename}** — {r.error}")
                continue
            dup_tag = " _(duplicate — existing row)_" if r.duplicate else ""
            line = (
                f"✅ **{r.filename}** — `{r.document_id}`{dup_tag} · "
                f"extracted via `{r.extraction_method}` · "
                f"{r.total_chunks} chunks ({r.chunking_technique}) · "
            )
            if r.vector_dimensions:
                line += f"🧠 {r.vector_dimensions}-d via `{r.embedding_model}` "
            line += f"→ `{r.processing_status}`"
            status.write(line)

        parts = []
        if new_count:
            parts.append(f"{new_count} new")
        if dup_count:
            parts.append(f"{dup_count} duplicate")
        if failed:
            parts.append(f"{failed} failed")
        status.update(
            label="Finished: " + ", ".join(parts),
            state="complete" if failed == 0 else "error",
        )


# ---------------------------------------------------------------------------
#  Action buttons
# ---------------------------------------------------------------------------
def _render_primary_action(has_files: bool, uploaded_files) -> None:
    """Single, obvious action: ingest + chunk + embed the uploaded files."""
    if has_files:
        label = f"🚀  Ingest + chunk + embed {len(uploaded_files)} file(s)"
        if st.button(label, type="primary", use_container_width=True):
            _run_full_pipeline(uploaded_files, _build_chunking_config())
    else:
        st.button(
            "Drop files above to ingest, chunk, and embed",
            type="primary",
            use_container_width=True,
            disabled=True,
        )


# ---------------------------------------------------------------------------
#  Handlers
# ---------------------------------------------------------------------------
def _run_full_pipeline(uploaded_files, config: ChunkingConfig) -> None:
    payloads: list[tuple[str, bytes]] = [(uf.name, uf.getvalue()) for uf in uploaded_files]
    with st.status(
        f"Ingesting {len(payloads)} file(s) + chunking ({config.strategy}) + embedding…",
        expanded=True,
    ) as status:
        results = ingest_batch(payloads, chunking_config=config)
        new_count = sum(1 for r in results if r.success and not r.duplicate)
        dup_count = sum(1 for r in results if r.success and r.duplicate)
        failed = sum(1 for r in results if not r.success)

        for r in results:
            if not r.success:
                status.write(f"❌ **{r.filename}** — {r.error}")
                continue
            dup_tag = " _(dedup — re-chunked existing row)_" if r.duplicate else ""
            line = (
                f"✅ **{r.filename}** — `{r.document_id}`{dup_tag} · "
                f"{r.chars_extracted:,} chars · "
            )
            if r.chunking_error:
                line += f"⚠️ chunking: {r.chunking_error}"
            elif r.chunks_created:
                line += f"{r.chunks_created} chunks ({r.chunking_strategy})"

            if r.embedding_error:
                line += f" · ⚠️ embedding: {r.embedding_error}"
            elif r.embedded:
                line += (
                    f" · 🧠 {r.vector_dimensions}-d via `{r.embedding_model}`"
                )
            line += f" → `{r.processing_status}`"
            status.write(line)

        parts = []
        if new_count:
            parts.append(f"{new_count} new")
        if dup_count:
            parts.append(f"{dup_count} duplicate")
        if failed:
            parts.append(f"{failed} failed")
        status.update(
            label="Finished: " + ", ".join(parts),
            state="complete" if failed == 0 else "error",
        )


def _render_documents_table() -> None:
    page_size = 25
    current_page = st.session_state.get("doc_table_page", 1)
    page = list_documents(page=current_page, size=page_size)

    if "hidden_doc_ids" not in st.session_state:
        st.session_state.hidden_doc_ids = set()
    if "delete_confirm_id" not in st.session_state:
        st.session_state.delete_confirm_id = None

    visible_items = [
        d for d in page.items if d.document_id not in st.session_state.hidden_doc_ids
    ]

    if not visible_items:
        if page.items:
            st.caption(
                f"All {len(page.items)} document(s) are hidden from view. "
                "Click **Restore hidden** below to bring them back."
            )
        else:
            st.caption("No documents yet. Upload above to see them here.")
        _render_restore_button()
        return

    _render_card_grid(visible_items)
    _render_restore_button()

    total_pages = max(1, (page.total + page_size - 1) // page_size)
    hidden = len(st.session_state.hidden_doc_ids)
    st.caption(
        f"Showing {len(visible_items)} of {page.total} documents · "
        f"page {current_page}/{total_pages}"
        + (f" · {hidden} hidden" if hidden else "")
    )


def _render_card_grid(items: list[DocumentListItem]) -> None:
    """Two-column card grid — each card holds one document + its actions."""
    cols_per_row = 2
    for row_start in range(0, len(items), cols_per_row):
        cols = st.columns(cols_per_row, gap="medium")
        for i, item in enumerate(items[row_start:row_start + cols_per_row]):
            with cols[i]:
                with st.container(border=True):
                    _render_card(item)


def _render_card(item: DocumentListItem) -> None:
    status_class = {
        "completed":  "ok",
        "failed":     "fail",
        "seeded":     "info",
        "extracted":  "info",
        "chunked":    "info",
        "extracting": "warn",
        "chunking":   "warn",
        "embedding":  "warn",
    }.get(item.processing_status, "")

    badges = [
        f'<span class="doc-badge info">{item.file_type.upper()}</span>',
        f'<span class="doc-badge {status_class}">{item.processing_status}</span>',
        f'<span class="doc-badge">{item.file_size / 1024:.1f} KB</span>',
        f'<span class="doc-badge">{item.total_chunks} chunks</span>',
    ]
    if item.vector_dimensions:
        badges.append(f'<span class="doc-badge">{item.vector_dimensions}d</span>')
    if item.is_seed:
        badges.append('<span class="doc-badge seed">seed</span>')

    strategy = item.chunking_strategy or "—"
    extraction = item.extraction_method or "—"

    st.markdown(
        f"""
        <div class="doc-card">
            <div class="doc-card-title">{item.filename}</div>
            <div class="doc-card-id">{item.document_id}</div>
            <div class="doc-meta-row">{"".join(badges)}</div>
            <div class="doc-card-times">
                Strategy: <b>{strategy}</b> · Extraction: <b>{extraction}</b><br/>
                Created {_format_ist(item.created_at)} ·
                Updated {_format_ist(item.updated_at)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button(
            "Hide",
            key=f"hide_{item.document_id}",
            help="Hide this row for the current browser session (data stays in DB)",
            use_container_width=True,
        ):
            st.session_state.hidden_doc_ids.add(item.document_id)
            st.rerun()
    with action_cols[1]:
        is_confirming = st.session_state.delete_confirm_id == item.document_id
        button_label = "Confirm?" if is_confirming else "Delete"
        button_help = (
            "Click once more to permanently delete this document, "
            "its chunks, and its files"
            if is_confirming
            else "Permanently delete from MongoDB + disk"
        )
        if st.button(
            button_label,
            key=f"del_{item.document_id}",
            help=button_help,
            use_container_width=True,
            type="primary" if is_confirming else "secondary",
        ):
            if is_confirming:
                delete_document(item.document_id)
                st.session_state.delete_confirm_id = None
                st.session_state.hidden_doc_ids.discard(item.document_id)
                st.toast(f"Deleted {item.filename}", icon="🗑️")
                st.rerun()
            else:
                st.session_state.delete_confirm_id = item.document_id
                st.rerun()


def _render_restore_button() -> None:
    if st.session_state.get("hidden_doc_ids"):
        if st.button(
            f"Restore {len(st.session_state.hidden_doc_ids)} hidden",
            type="secondary",
        ):
            st.session_state.hidden_doc_ids.clear()
            st.rerun()


# ---------------------------------------------------------------------------
#  Custom RAG documents table
# ---------------------------------------------------------------------------
def _render_custom_documents_table() -> None:
    page_size = 25
    current_page = st.session_state.get("custom_doc_table_page", 1)
    page = custom_rag_controller.list_documents(page=current_page, size=page_size)

    if "custom_hidden_doc_ids" not in st.session_state:
        st.session_state.custom_hidden_doc_ids = set()
    if "custom_delete_confirm_id" not in st.session_state:
        st.session_state.custom_delete_confirm_id = None

    visible_items = [
        d for d in page.items
        if d.document_id not in st.session_state.custom_hidden_doc_ids
    ]

    if not visible_items:
        if page.items:
            st.caption(
                f"All {len(page.items)} document(s) are hidden from view. "
                "Click **Restore hidden** below to bring them back."
            )
        else:
            st.caption(
                "No documents yet in the custom pipeline. Upload above to "
                "see them here."
            )
        _render_custom_restore_button()
        return

    _render_custom_card_grid(visible_items)
    _render_custom_restore_button()

    total_pages = max(1, (page.total + page_size - 1) // page_size)
    hidden = len(st.session_state.custom_hidden_doc_ids)
    st.caption(
        f"Showing {len(visible_items)} of {page.total} documents · "
        f"page {current_page}/{total_pages}"
        + (f" · {hidden} hidden" if hidden else "")
    )


def _render_custom_card_grid(items: list[CustomDocumentListItem]) -> None:
    cols_per_row = 2
    for row_start in range(0, len(items), cols_per_row):
        cols = st.columns(cols_per_row, gap="medium")
        for i, item in enumerate(items[row_start:row_start + cols_per_row]):
            with cols[i]:
                with st.container(border=True):
                    _render_custom_card(item)


def _render_custom_card(item: CustomDocumentListItem) -> None:
    status_class = {
        "completed":  "ok",
        "failed":     "fail",
        "pending":    "info",
        "extracting": "warn",
        "chunking":   "warn",
        "embedding":  "warn",
    }.get(item.processing_status, "")

    badges = [
        f'<span class="doc-badge info">{item.file_type.upper()}</span>',
        f'<span class="doc-badge {status_class}">{item.processing_status}</span>',
        f'<span class="doc-badge">{item.file_size_bytes / 1024:.1f} KB</span>',
        f'<span class="doc-badge">{item.total_chunks} chunks</span>',
    ]
    if item.vector_dimensions:
        badges.append(f'<span class="doc-badge">{item.vector_dimensions}d</span>')

    technique = item.chunking_technique or "—"
    extraction = item.extraction_method or "—"

    st.markdown(
        f"""
        <div class="doc-card">
            <div class="doc-card-title">{item.filename}</div>
            <div class="doc-card-id">{item.document_id}</div>
            <div class="doc-meta-row">{"".join(badges)}</div>
            <div class="doc-card-times">
                Technique: <b>{technique}</b> · Extraction: <b>{extraction}</b><br/>
                Created {_format_ist(item.created_at)} ·
                Updated {_format_ist(item.updated_at)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button(
            "Hide",
            key=f"custom_hide_{item.document_id}",
            help="Hide this row for the current browser session (data stays in DB)",
            use_container_width=True,
        ):
            st.session_state.custom_hidden_doc_ids.add(item.document_id)
            st.rerun()
    with action_cols[1]:
        is_confirming = st.session_state.custom_delete_confirm_id == item.document_id
        button_label = "Confirm?" if is_confirming else "Delete"
        button_help = (
            "Click once more to permanently delete this document, "
            "its chunks, and its files"
            if is_confirming
            else "Permanently delete from MongoDB + disk"
        )
        if st.button(
            button_label,
            key=f"custom_del_{item.document_id}",
            help=button_help,
            use_container_width=True,
            type="primary" if is_confirming else "secondary",
        ):
            if is_confirming:
                custom_rag_controller.delete_document(item.document_id)
                st.session_state.custom_delete_confirm_id = None
                st.session_state.custom_hidden_doc_ids.discard(item.document_id)
                st.toast(f"Deleted {item.filename}", icon="🗑️")
                st.rerun()
            else:
                st.session_state.custom_delete_confirm_id = item.document_id
                st.rerun()


def _render_custom_restore_button() -> None:
    if st.session_state.get("custom_hidden_doc_ids"):
        if st.button(
            f"Restore {len(st.session_state.custom_hidden_doc_ids)} hidden",
            type="secondary",
            key="custom_restore_btn",
        ):
            st.session_state.custom_hidden_doc_ids.clear()
            st.rerun()
