"""
Milestone 4 — create non-vector indexes on all collections.

Run with:
    python -m scripts.create_indexes

Vector Search indexes (document_embeddings.embedding, chat_embeddings.embedding)
are created from the Atlas UI in Milestone 9 — pymongo cannot create them.
"""
from __future__ import annotations

from database.indexes import _INDEX_SPECS, create_all_indexes
from database.mongo_client import get_db
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)


def main() -> None:
    new_request_id()
    logger.info("Applying index specifications")
    created = create_all_indexes()
    logger.info(
        "Index pass complete — %s newly created, %s already existed",
        len(created),
        sum(len(v) for v in _INDEX_SPECS.values()) - len(created),
    )
    _print_index_report()


def _print_index_report() -> None:
    db = get_db()
    print()
    print("=" * 78)
    print(f"  Database: {db.name}")
    print("=" * 78)

    for coll_name in sorted(_INDEX_SPECS):
        coll = db[coll_name]
        indexes = list(coll.list_indexes())
        print(f"\n  {coll_name}  ({coll.count_documents({})} documents)")
        for idx in indexes:
            flags = []
            if idx.get("unique"):
                flags.append("unique")
            if idx.get("sparse"):
                flags.append("sparse")
            flags_str = f"  [{', '.join(flags)}]" if flags else ""
            key_str = ", ".join(f"{k}:{v}" for k, v in idx["key"].items())
            print(f"    • {idx['name']:<28}  {key_str}{flags_str}")

    print()
    print("=" * 78)
    print(
        "  NOTE: Vector Search indexes on *.embedding fields are not shown here.\n"
        "        They are defined in the Atlas UI (Database > Search > Create Index)\n"
        "        and are added in Milestone 9."
    )
    print("=" * 78)
    print()


if __name__ == "__main__":
    main()
