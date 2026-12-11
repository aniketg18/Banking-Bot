"""
Milestone 9 — create / verify the Atlas Vector Search index.

Atlas Vector Search lives in Atlas's search platform (not the regular MongoDB
index subsystem), so we use ``create_search_index`` with ``type='vectorSearch'``.

The index is created on ``Banking_rag.document_embeddings.embedding`` with
384 dimensions (matches sentence-transformers/all-MiniLM-L6-v2 and
BAAI/bge-small-en-v1.5). Filter fields allow pre-filtering before vector
scoring — critical for scoping by knowledge_base, visibility, and model.

Run with:
    python -m scripts.create_vector_index

If creation fails (older Atlas tier), fall back to creating the index from
the Atlas UI with the JSON printed at the end.
"""
from __future__ import annotations

import time

from pymongo.operations import SearchIndexModel

from database.mongo_client import get_db
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)

INDEX_NAME = "banking_rag_vector_index"
TARGET_COLLECTION = "document_embeddings"

# ---- Index definition ----
# * Stores 384-d dense vectors (all-MiniLM-L6-v2 / bge-small-en-v1.5 dim).
# * Cosine similarity — our vectors are L2-normalised so cosine == dot.
# * Filter fields enable $vectorSearch pre-filtering (KB scope, visibility,
#   model correctness, experiment version, per-user privacy).
_INDEX_DEFINITION = {
    "fields": [
        {
            "type": "vector",
            "path": "embedding",
            "numDimensions": 384,
            "similarity": "cosine",
        },
        {"type": "filter", "path": "knowledge_base_id"},
        {"type": "filter", "path": "visibility"},
        {"type": "filter", "path": "embedding_model"},
        {"type": "filter", "path": "index_version"},
        {"type": "filter", "path": "owner_user_id"},
    ]
}

_MANUAL_INSTRUCTIONS = f"""
Manual fallback (if the programmatic create failed):

  1. Open Atlas → your cluster → "Atlas Search" tab.
  2. Click "Create Search Index".
  3. Choose "Atlas Vector Search" → "JSON Editor".
  4. Database:     Banking_rag
     Collection:   {TARGET_COLLECTION}
     Index Name:   {INDEX_NAME}
  5. Paste this JSON:

{_INDEX_DEFINITION!r}

  6. Click "Next" → "Create Search Index".
  7. Wait 1-2 minutes for status to become 'READY'. Re-run:
         python -m scripts.create_vector_index
     to verify, then proceed.
"""


def _find_existing(coll, name: str) -> dict | None:
    """Return the matching search index doc or None."""
    try:
        for idx in coll.list_search_indexes():
            if idx.get("name") == name:
                return idx
    except Exception as exc:  # pragma: no cover - older driver / cluster
        logger.warning("list_search_indexes failed: %s", exc)
    return None


def _wait_ready(coll, name: str, timeout_s: int = 180) -> bool:
    """Poll until the named search index reports ready / queryable."""
    deadline = time.time() + timeout_s
    last_status = None
    while time.time() < deadline:
        idx = _find_existing(coll, name)
        if idx is None:
            logger.info("Index %s not visible yet…", name)
        else:
            queryable = idx.get("queryable") is True
            status = idx.get("status", "UNKNOWN")
            if queryable or status == "READY":
                return True
            if status != last_status:
                logger.info("Index %s status: %s", name, status)
                last_status = status
        time.sleep(5)
    return False


def main() -> None:
    new_request_id()
    db = get_db()
    coll = db[TARGET_COLLECTION]

    existing = _find_existing(coll, INDEX_NAME)
    if existing:
        logger.info(
            "Index already exists | name=%s status=%s queryable=%s",
            INDEX_NAME,
            existing.get("status"),
            existing.get("queryable"),
        )
        if existing.get("queryable") is True or existing.get("status") == "READY":
            print(f"\n✅ Vector index '{INDEX_NAME}' is READY.")
            return
        print(f"\n⏳ Vector index '{INDEX_NAME}' exists; waiting for READY…")
    else:
        logger.info("Creating vector search index | name=%s", INDEX_NAME)
        try:
            coll.create_search_index(
                SearchIndexModel(
                    definition=_INDEX_DEFINITION,
                    name=INDEX_NAME,
                    type="vectorSearch",
                )
            )
        except Exception as exc:
            logger.error("create_search_index failed: %s", exc)
            print(_MANUAL_INSTRUCTIONS)
            raise
        print(f"\n⏳ Vector index '{INDEX_NAME}' created. Atlas is building it now…")

    ready = _wait_ready(coll, INDEX_NAME, timeout_s=240)
    if ready:
        print(f"✅ Vector index '{INDEX_NAME}' is READY and queryable.")
    else:
        print(
            f"⚠️  Vector index '{INDEX_NAME}' is still building after 4 minutes. "
            "Check the Atlas UI → Atlas Search tab for progress. Re-run this "
            "script to verify once it completes."
        )


if __name__ == "__main__":
    main()
