"""
Idempotent index bootstrap for every collection.

Vector Search indexes on ``document_embeddings.embedding`` and
``chat_embeddings.embedding`` are NOT created here — those must be defined
through the Atlas UI (or Atlas Admin API) and are added in Milestone 9.
"""
from __future__ import annotations

from pymongo import ASCENDING, DESCENDING, TEXT

from database.mongo_client import get_db
from utils.logger import get_logger

logger = get_logger(__name__)


# ----- Per-collection index specs -----
_INDEX_SPECS: dict[str, list[dict]] = {
    "banking_documents": [
        {"keys": [("document_id", ASCENDING)], "unique": True, "name": "uniq_document_id"},
        {
            "keys": [
                ("knowledge_base_id", ASCENDING),
                ("visibility", ASCENDING),
                ("created_at", DESCENDING),
            ],
            "name": "kb_visibility_created",
        },
        {
            "keys": [("owner_user_id", ASCENDING), ("created_at", DESCENDING)],
            "name": "owner_created",
            "sparse": True,
        },
        {"keys": [("processing_status", ASCENDING)], "name": "status"},
        {"keys": [("is_seed", ASCENDING)], "name": "is_seed", "sparse": True},
        {
            "keys": [("content_hash", ASCENDING)],
            "unique": True,
            "sparse": True,
            "name": "uniq_content_hash",
        },
    ],
    "document_embeddings": [
        {"keys": [("chunk_id", ASCENDING)], "unique": True, "name": "uniq_chunk_id"},
        {
            "keys": [("document_id", ASCENDING), ("chunk_index", ASCENDING)],
            "name": "doc_chunk_order",
        },
        {
            "keys": [
                ("knowledge_base_id", ASCENDING),
                ("embedding_model", ASCENDING),
                ("index_version", ASCENDING),
            ],
            "name": "vector_prefilter",
        },
        {
            "keys": [("visibility", ASCENDING), ("owner_user_id", ASCENDING)],
            "name": "visibility_owner",
        },
    ],
    "chat_sessions": [
        {"keys": [("session_id", ASCENDING)], "unique": True, "name": "uniq_session_id"},
        {
            "keys": [("status", ASCENDING), ("last_message_at", DESCENDING)],
            "name": "status_activity",
        },
        {"keys": [("last_message_at", DESCENDING)], "name": "activity_desc"},
    ],
    "chat_messages": [
        {"keys": [("message_id", ASCENDING)], "unique": True, "name": "uniq_message_id"},
        {
            "keys": [("session_id", ASCENDING), ("sequence_number", ASCENDING)],
            "name": "session_order",
        },
        {"keys": [("content", TEXT)], "name": "content_text"},
    ],
    "chat_embeddings": [
        {
            "keys": [("chat_embedding_id", ASCENDING)],
            "unique": True,
            "name": "uniq_chat_embedding_id",
        },
        {
            "keys": [("session_id", ASCENDING), ("created_at", DESCENDING)],
            "name": "session_recency",
        },
        {"keys": [("message_id", ASCENDING)], "name": "message_id"},
    ],
    "rag_experiments": [
        {
            "keys": [("experiment_id", ASCENDING)],
            "unique": True,
            "name": "uniq_experiment_id",
        },
        {"keys": [("created_at", DESCENDING)], "name": "recent_experiments"},
    ],
    "banking_customers": [
        {
            "keys": [("customer_id", ASCENDING)],
            "unique": True,
            "name": "uniq_customer_id",
        },
        {
            "keys": [("phone", ASCENDING)],
            "unique": True,
            "name": "uniq_customer_phone",
        },
    ],
    "banking_accounts": [
        {
            "keys": [("account_number", ASCENDING)],
            "unique": True,
            "name": "uniq_account_number",
        },
        {
            "keys": [("customer_id", ASCENDING), ("account_type", ASCENDING)],
            "name": "customer_account_type",
        },
        # Uniqueness rule from the user: same phone may appear on multiple
        # accounts (multi-account customer) but NOT twice for the same
        # account_type under the same phone.
        {
            "keys": [("phone", ASCENDING), ("account_type", ASCENDING)],
            "unique": True,
            "name": "uniq_phone_account_type",
        },
        {
            "keys": [("phone", ASCENDING)],
            "name": "phone_lookup",
        },
    ],
    "banking_transactions": [
        {
            "keys": [("transaction_id", ASCENDING)],
            "unique": True,
            "name": "uniq_transaction_id",
        },
        {
            "keys": [("account_number", ASCENDING), ("txn_date", DESCENDING)],
            "name": "account_txn_recent",
        },
    ],
    "banking_service_requests": [
        {
            "keys": [("request_id", ASCENDING)],
            "unique": True,
            "name": "uniq_request_id",
        },
        {
            "keys": [("customer_id", ASCENDING), ("created_at", DESCENDING)],
            "name": "customer_requests_recent",
        },
    ],
    "auth_rate_limits": [
        {
            "keys": [("phone", ASCENDING)],
            "unique": True,
            "name": "uniq_phone",
        },
    ],
    # ---- Custom RAG pipeline (separate from the LangChain path above) ----
    "custom_rag_documents": [
        {
            "keys": [("document_id", ASCENDING)],
            "unique": True,
            "name": "uniq_custom_document_id",
        },
        {
            "keys": [("content_hash", ASCENDING)],
            "unique": True,
            "sparse": True,
            "name": "uniq_custom_content_hash",
        },
        {"keys": [("processing_status", ASCENDING)], "name": "custom_status"},
    ],
    "custom_rag_chunks": [
        {
            "keys": [("chunk_id", ASCENDING)],
            "unique": True,
            "name": "uniq_custom_chunk_id",
        },
        {
            "keys": [("document_id", ASCENDING), ("chunk_index", ASCENDING)],
            "name": "custom_doc_chunk_order",
        },
    ],
    # ---- Appointment booking (shared by both pipelines) ----
    "banking_appointments": [
        {
            "keys": [("appointment_id", ASCENDING)],
            "unique": True,
            "name": "uniq_appointment_id",
        },
        {
            "keys": [("customer_id", ASCENDING), ("created_at", DESCENDING)],
            "name": "customer_appointments_recent",
        },
    ],
    "appointment_slot_capacity": [
        {
            "keys": [
                ("branch", ASCENDING),
                ("appointment_date", ASCENDING),
                ("appointment_time", ASCENDING),
            ],
            "unique": True,
            "name": "uniq_slot",
        },
    ],
}


def create_all_indexes() -> list[tuple[str, str]]:
    """Create every non-vector index. Safe to run repeatedly."""
    db = get_db()
    created: list[tuple[str, str]] = []

    for coll_name, specs in _INDEX_SPECS.items():
        coll = db[coll_name]
        existing = {idx["name"] for idx in coll.list_indexes()}
        for spec in specs:
            name = spec["name"]
            if name in existing:
                logger.debug("Index exists: %s.%s", coll_name, name)
                continue
            keys = spec["keys"]
            kwargs = {k: v for k, v in spec.items() if k not in {"keys"}}
            coll.create_index(keys, **kwargs)
            logger.info("Created index %s.%s", coll_name, name)
            created.append((coll_name, name))

    return created
