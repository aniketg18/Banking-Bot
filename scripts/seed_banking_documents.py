"""
Milestone 3 — seed 3 synthetic banking FAQ documents.

What this script does:
1. Writes three plain-text FAQ documents to ``storage/originals/``.
2. Inserts a corresponding record into the ``banking_documents`` collection
   with ``processing_status="seeded"``. These rows are placeholders — the
   real extraction/chunking/embedding will fill the remaining fields when
   the M5+ ingestion pipeline processes these files.

Run with:
    python -m scripts.seed_banking_documents
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from config.settings import settings
from database.mongo_client import get_db
from utils.ids import generate_id, utc_now
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)

# ============================================================
#  Synthetic banking FAQ content — illustrative only.
# ============================================================

_SAVINGS_ACCOUNT_TEXT = """\
SAVINGS ACCOUNT RULES

Minimum Balance Requirement
A savings account at this illustrative bank requires a monthly average balance (MAB) of
INR 10,000 for metro branches and INR 5,000 for non-metro branches. If the MAB is not
maintained in a given month, a non-maintenance charge of INR 150 to INR 500 may be levied
depending on the shortfall amount.

Interest Rate
Interest is calculated on the daily closing balance and credited quarterly.
- Balances up to INR 1,00,000:            3.0 % p.a.
- Balances INR 1,00,001 to INR 10,00,000: 3.5 % p.a.
- Balances above INR 10,00,000:            4.0 % p.a.

Eligibility
Individuals aged 18 years and above can open a savings account with KYC documents. Minors
above 10 years can open an account with a guardian. NRIs can open NRE/NRO savings accounts
subject to FEMA regulations.

Documents Required
1. PAN card (mandatory for transactions above INR 50,000)
2. Aadhaar card
3. Latest passport-size photograph
4. Address proof (Aadhaar, passport, voter ID, or recent utility bill)

Transaction Limits
Online transactions are free and unlimited. Branch cash deposits above INR 50,000 require
PAN quoting. Daily ATM withdrawal limit is INR 40,000. Daily UPI / IMPS transfer limit is
INR 1,00,000 for a standard account.

Note: This document is illustrative sample content and does not represent the policies of
any real bank.
"""

_FUND_TRANSFER_TEXT = """\
FUND TRANSFER METHODS — NEFT / IMPS / UPI

National Electronic Funds Transfer (NEFT)
NEFT is a batch-based electronic funds transfer service operating 24x7 since December 2019.
Transactions are settled in half-hourly batches. Beneficiary credit normally completes
within 2 hours of batch settlement. Maximum limit per transaction via internet banking is
INR 10,00,000. There is no minimum amount. NEFT via internet / mobile banking is free for
individual customers. Branch NEFT may attract INR 2 to INR 25 depending on the amount.

Immediate Payment Service (IMPS)
IMPS allows instant 24x7 interbank fund transfer using account number + IFSC, mobile
number + MMID, or Aadhaar number. Credit is immediate. Maximum limit is INR 5,00,000 per
transaction for retail customers. Charges range from INR 2.50 to INR 25 plus GST depending
on amount slab.

Unified Payments Interface (UPI)
UPI enables instant real-time payments using a UPI ID (VPA) or QR code. Service is 24x7
with no charges for peer-to-peer transfers up to INR 1,00,000 per transaction. Daily limit
is INR 1,00,000. Newly registered UPI users may be subject to a 24-hour cooling period
during which limits are reduced.

Beneficiary Addition
NEFT / IMPS beneficiaries added through internet banking are subject to a 30-minute
cooling period, during which only up to INR 50,000 may be transferred to the new
beneficiary. After this period, standard transaction limits apply.

Note: This document is illustrative sample content and does not represent the policies of
any real bank.
"""

_DEBIT_CARD_BLOCK_TEXT = """\
DEBIT CARD BLOCK PROCEDURE

When to Block Your Card
Block your debit card immediately if:
1. The card is lost or stolen.
2. You suspect the card has been cloned or skimmed.
3. You notice unauthorised transactions on your account.
4. The card is damaged and unreadable.
5. You observe suspicious card activity.

How to Block Your Card
There are four ways to block a debit card:
1. Mobile Banking App — Log in, open Cards, select Manage Cards, choose Block Card. Pick a
   reason and confirm.
2. SMS — Send BLOCK <last 4 digits of card> to the bank's registered short code
   (example: 567676).
3. Toll-free Helpline — Call 1800-XXX-XXXX (24x7) and follow the IVR.
4. Branch Visit — Submit a written block request with a self-attested ID at any branch.

After Blocking
Once blocked, the card cannot be reactivated. A replacement card is issued automatically
within 7 working days to the address on record. A courier charge of approximately INR 150
may apply depending on the card variant.

Dispute of Unauthorised Transactions
If you notice unauthorised transactions, raise a dispute within 3 working days via the
mobile banking app or by calling the toll-free helpline. Per RBI guidelines, customer
liability is zero if the unauthorised transaction is reported within 3 working days of
receiving communication from the bank.

Note: This document is illustrative sample content and does not represent the policies of
any real bank. Helpline numbers and short codes above are placeholders.
"""

SEED_DOCUMENTS: list[dict] = [
    {
        "filename": "savings_account_rules.txt",
        "text": _SAVINGS_ACCOUNT_TEXT,
    },
    {
        "filename": "fund_transfer_methods.txt",
        "text": _FUND_TRANSFER_TEXT,
    },
    {
        "filename": "debit_card_block_procedure.txt",
        "text": _DEBIT_CARD_BLOCK_TEXT,
    },
]

KNOWLEDGE_BASE_ID = "general_banking_faq"
DISCLAIMER = "Illustrative sample content — not real bank policy."


def _write_text_file(folder: Path, filename: str, text: str) -> Path:
    """Write the seed text to disk; return the path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    path.write_text(text, encoding="utf-8")
    return path


def seed() -> None:
    new_request_id()
    logger.info("Starting banking FAQ seed")

    storage_dir = Path(settings.storage_dir).resolve()
    db = get_db()
    docs_coll = db["banking_documents"]

    # --- Idempotency: delete any previous seed rows so reruns are clean. ---
    deleted = docs_coll.delete_many({"is_seed": True}).deleted_count
    if deleted:
        logger.info("Removed %s previous seed row(s) for idempotency", deleted)

    records_to_insert: list[dict] = []

    for doc in SEED_DOCUMENTS:
        file_path = _write_text_file(storage_dir, doc["filename"], doc["text"])
        file_size = file_path.stat().st_size
        content_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
        now = utc_now()

        record = {
            "document_id": generate_id("doc"),
            "content_hash": content_hash,
            "knowledge_base_id": KNOWLEDGE_BASE_ID,
            "owner_user_id": None,
            "visibility": "public",
            "filename": doc["filename"],
            "file_type": "txt",
            "file_size": file_size,
            "storage_reference": str(file_path),
            # Seeds are plain-text — the raw file IS the extracted text,
            # so we point both references at the same file and declare the
            # row ready for chunking (status=extracted, is_seed=True).
            "extraction_method": "plain_text",
            "extracted_text_reference": str(file_path),
            "chunking_strategy": None,
            "chunk_size": None,
            "chunk_overlap": None,
            "embedding_model": None,
            "vector_dimensions": None,
            "total_chunks": 0,
            "processing_status": "extracted",
            "processing_errors": None,
            "index_version": None,
            "is_seed": True,
            "disclaimer": DISCLAIMER,
            "created_at": now,
            "updated_at": now,
        }
        records_to_insert.append(record)
        logger.info(
            "Prepared seed: filename=%s size=%s bytes id=%s",
            doc["filename"],
            file_size,
            record["document_id"],
        )

    result = docs_coll.insert_many(records_to_insert)
    logger.info("Inserted %s seed rows into banking_documents", len(result.inserted_ids))

    _print_verification(db)


def _print_verification(db) -> None:
    """Print a verification table of what's actually in the database."""
    print()
    print("=" * 72)
    print(f"  Database:            {db.name}")
    print(f"  Atlas cluster:       {db.client.address}")
    print("=" * 72)

    collections = db.list_collection_names()
    print(f"  Collections ({len(collections)}):")
    for coll_name in sorted(collections):
        count = db[coll_name].count_documents({})
        print(f"    - {coll_name:<25} {count} document(s)")

    print()
    print("  Seed documents:")
    print(f"  {'filename':<34} {'size':>8} {'status':<10} {'document_id'}")
    print(f"  {'-' * 34} {'-' * 8} {'-' * 10} {'-' * 38}")
    for row in db["banking_documents"].find({"is_seed": True}).sort("filename", 1):
        print(
            f"  {row['filename']:<34} "
            f"{row['file_size']:>7}B "
            f"{row['processing_status']:<10} "
            f"{row['document_id']}"
        )
    print("=" * 72)
    print()


if __name__ == "__main__":
    seed()
