"""Create / verify the Atlas Vector Search index for the CUSTOM RAG
pipeline's chunk collection. Mirrors ``scripts/create_vector_index.py``
(the LangChain path's index) but targets ``custom_rag_chunks`` with its
own index name, kept fully separate from ``document_embeddings``.

Run with:
    python -m scripts.create_custom_rag_vector_index
"""
from __future__ import annotations

import time

from pymongo.operations import SearchIndexModel

from database.mongo_client import get_db
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)

INDEX_NAME = "custom_rag_vector_index"
TARGET_COLLECTION = "custom_rag_chunks"

_INDEX_DEFINITION = {
    "fields": [
        {
            "type": "vector",
            "path": "embedding",
            "numDimensions": 384,
            "similarity": "cosine",
        },
    ]
}

_MANUAL_INSTRUCTIONS = f"""
Manual fallback (if the programmatic create failed):

  1. Open Atlas -> your cluster -> "Atlas Search" tab.
  2. Click "Create Search Index" -> "Atlas Vector Search" -> "JSON Editor".
  3. Database:     Banking_rag
     Collection:   {TARGET_COLLECTION}
     Index Name:   {INDEX_NAME}
  4. Paste this JSON:

{_INDEX_DEFINITION!r}

  5. Click "Next" -> "Create Search Index".
  6. Wait 1-2 minutes, then re-run:
         python -m scripts.create_custom_rag_vector_index
"""


def _find_existing(coll, name: str) -> dict | None:
    try:
        for idx in coll.list_search_indexes():
            if idx.get("name") == name:
                return idx
    except Exception as exc:
        logger.warning("list_search_indexes failed: %s", exc)
    return None


def _wait_ready(coll, name: str, timeout_s: int = 180) -> bool:
    deadline = time.time() + timeout_s
    last_status = None
    while time.time() < deadline:
        idx = _find_existing(coll, name)
        if idx is None:
            logger.info("Index %s not visible yet...", name)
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
            INDEX_NAME, existing.get("status"), existing.get("queryable"),
        )
        if existing.get("queryable") is True or existing.get("status") == "READY":
            print(f"\nVector index '{INDEX_NAME}' is READY.")
            return
        print(f"\nVector index '{INDEX_NAME}' exists; waiting for READY...")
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
        print(f"\nVector index '{INDEX_NAME}' created. Atlas is building it now...")

    ready = _wait_ready(coll, INDEX_NAME, timeout_s=240)
    if ready:
        print(f"Vector index '{INDEX_NAME}' is READY and queryable.")
    else:
        print(
            f"Vector index '{INDEX_NAME}' is still building after 4 minutes. "
            "Check Atlas UI -> Atlas Search tab. Re-run this script to verify."
        )


if __name__ == "__main__":
    main()
