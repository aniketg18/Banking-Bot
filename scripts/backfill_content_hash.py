"""
One-shot maintenance script.

Single-pass backfill:
  Walk every row in ``banking_documents`` ordered oldest-first. For each row
  missing ``content_hash``, compute the SHA-256 of its file:
    - If the hash is already seen in this run (or in the DB), that row is a
      duplicate: delete the DB row AND its on-disk files.
    - Otherwise write the hash onto the row.

Idempotent: safe to re-run; it only acts on rows without a hash.

Run with:
    python -m scripts.backfill_content_hash
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from database.mongo_client import get_db
from utils.ids import utc_now
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_on_disk(storage_reference: str, extracted_ref: str | None) -> int:
    """Best-effort removal of on-disk files for a deleted row."""
    removed = 0
    for p in (storage_reference, extracted_ref):
        if not p:
            continue
        path = Path(p)
        if path.exists():
            try:
                path.unlink()
                removed += 1
            except OSError as exc:
                logger.warning("Could not delete %s: %s", path, exc)
    return removed


def main() -> None:
    new_request_id()
    db = get_db()
    coll = db["banking_documents"]

    total_before = coll.count_documents({})
    logger.info("Backfill starting | total_rows=%s", total_before)

    # Seed the set with hashes already present.
    seen_hashes: set[str] = {
        row["content_hash"]
        for row in coll.find(
            {"content_hash": {"$ne": None}},
            projection={"content_hash": 1},
        )
    }
    logger.info("Hashes already present: %s", len(seen_hashes))

    # Process rows missing a hash, oldest first.
    cursor = coll.find({"content_hash": {"$in": [None, ""]}}).sort("created_at", 1)
    rows_missing = list(cursor)
    logger.info("Rows missing content_hash: %s", len(rows_missing))

    hashed = 0
    duplicates_removed = 0
    files_removed = 0
    skipped_no_file = 0

    for row in rows_missing:
        doc_id = row.get("document_id", "<unknown>")
        ref = row.get("storage_reference")
        if not ref:
            logger.warning("Skip %s: no storage_reference", doc_id)
            skipped_no_file += 1
            continue
        path = Path(ref)
        if not path.exists():
            logger.warning("Skip %s: file missing (%s)", doc_id, path)
            skipped_no_file += 1
            continue

        digest = _hash_file(path)
        if digest in seen_hashes:
            logger.info(
                "Duplicate %s (hash %s…) — removing row + files",
                doc_id, digest[:12],
            )
            files_removed += _remove_on_disk(
                ref, row.get("extracted_text_reference")
            )
            coll.delete_one({"_id": row["_id"]})
            duplicates_removed += 1
        else:
            coll.update_one(
                {"_id": row["_id"]},
                {"$set": {"content_hash": digest, "updated_at": utc_now()}},
            )
            seen_hashes.add(digest)
            hashed += 1
            logger.info("Hashed %s (%s…)", doc_id, digest[:12])

    total_after = coll.count_documents({})
    hashed_count = coll.count_documents({"content_hash": {"$ne": None}})

    print()
    print("=" * 72)
    print(f"  Rows before backfill:          {total_before}")
    print(f"  Rows after backfill:           {total_after}")
    print(f"  Rows with content_hash now:    {hashed_count}")
    print(f"  Rows hashed in this run:       {hashed}")
    print(f"  Duplicate rows removed:        {duplicates_removed}")
    print(f"  On-disk files removed:         {files_removed}")
    print(f"  Skipped (missing storage ref): {skipped_no_file}")
    print("=" * 72)
    print()


if __name__ == "__main__":
    main()
