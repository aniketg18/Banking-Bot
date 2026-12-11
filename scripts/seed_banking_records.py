"""M17 Phase 1 - seed synthetic customers, accounts, transactions.

Seeds 15 customers (10 single-account, 5 multi-account) and their
accounts and transactions into the ``banking_customers``,
``banking_accounts`` and ``banking_transactions`` collections.

OTP rules (demo only - never use this pattern in production):
  - Single-account customers:    OTP = 4444
  - Multi-account customers get per-type OTPs:
       savings       -> 6666
       home_loan     -> 7777
       current       -> 8888
       salary        -> 9999
       fixed_deposit -> 5555

Idempotent: a re-run wipes the three collections and re-seeds. Uses a
fixed random seed so transaction data is reproducible across runs.

Run with:
    python -m scripts.seed_banking_records
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from typing import Iterable

from database.mongo_client import get_db
from models.banking_account import BankingAccount
from models.banking_customer import BankingCustomer
from models.banking_transaction import BankingTransaction, TxnChannel
from repositories.account_repository import AccountRepository
from repositories.customer_repository import CustomerRepository
from repositories.transaction_repository import TransactionRepository
from utils.ids import generate_id, utc_now
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)

RNG_SEED = 42
BASE_TIME = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)

TYPE_DISPLAY = {
    "savings":       "Savings",
    "current":       "Current",
    "salary":        "Salary",
    "home_loan":     "Home Loan",
    "fixed_deposit": "Fixed Deposit",
}

# Demo-only OTPs - one per customer (not per account type), stored on
# banking_customers. Each customer gets a unique 4-digit code so tests
# can exercise multiple personas side-by-side. Real banks would generate
# short-lived TOTPs server-side, never persist them.
# Keyed by phone so the seed below stays readable alongside the customer
# tuples.
PHONE_TO_OTP: dict[str, str] = {
    # Single-account customers
    "9811004192": "1234",   # Aarav
    "9820419820": "2345",   # Clara
    "9834582914": "3456",   # Julian
    "9867671038": "4567",   # Nadia
    "9876790451": "5678",   # Liam
    "9823456789": "6789",   # Priya
    "9845123456": "7890",   # Rajesh
    "9867891234": "8901",   # Sneha
    "9889112233": "9012",   # Vikram
    "9890001122": "1357",   # Zara
    # Multi-account customers (same OTP covers all their accounts)
    "9811223344": "2468",   # Arjun
    "9822334455": "3579",   # Meera
    "9833445566": "4680",   # Rohan
    "9844556677": "5791",   # Ishaan
    "9855667788": "6802",   # Kavya
}

TYPE_APY = {
    "savings":       0.035,
    "current":       0.0025,
    "salary":        0.0030,
    "home_loan":     0.0865,   # loan rate (you pay this)
    "fixed_deposit": 0.0725,
}


# ---------------------------------------------------------------------------
#  Customer + account specification
# ---------------------------------------------------------------------------
# Each tuple: (holder_name, phone, home_branch, account_specs)
# account_specs: list of (type, opening_balance) tuples.
# A single-element list means single-account customer (OTP = 4444).
# A multi-element list means multi-account customer (per-type OTPs).

SINGLE_ACCOUNT_CUSTOMERS: list[tuple[str, str, str, list[tuple[str, float]]]] = [
    ("Aarav S. Deshmukh",   "9811004192", "Mumbai Andheri East",   [("savings",       72_450.00)]),
    ("Clara M. Lindqvist",  "9820419820", "Pune Koregaon Park",    [("current",      148_600.00)]),
    ("Julian R. Navarro",   "9834582914", "Bangalore Indiranagar", [("salary",        41_280.00)]),
    ("Nadia K. Al-Mansoor", "9867671038", "Hyderabad Banjara Hills",[("fixed_deposit", 500_000.00)]),
    ("Liam O. Gallagher",   "9876790451", "Chennai T. Nagar",      [("savings",      204_320.00)]),
    ("Priya S. Iyer",       "9823456789", "Mumbai Powai",          [("salary",        63_900.00)]),
    ("Rajesh K. Mehta",     "9845123456", "Delhi Connaught Place", [("current",       87_210.00)]),
    ("Sneha T. Kulkarni",   "9867891234", "Pune Baner",            [("savings",       29_540.00)]),
    ("Vikram A. Singh",     "9889112233", "Gurugram Cyber Hub",    [("home_loan",   3_750_000.00)]),
    ("Zara H. Khan",        "9890001122", "Mumbai Bandra West",    [("fixed_deposit", 250_000.00)]),
]

# For multi-account customers, each account_specs entry (type, balance)
# produces one account row with the TYPE-SPECIFIC OTP.
MULTI_ACCOUNT_CUSTOMERS: list[tuple[str, str, str, list[tuple[str, float]]]] = [
    (
        "Arjun R. Gupta", "9811223344", "Mumbai Fort",
        [("savings", 118_450.00), ("home_loan", 2_430_000.00)],
    ),
    (
        "Meera P. Sharma", "9822334455", "Bangalore Whitefield",
        [("savings", 54_200.00), ("current", 212_800.00)],
    ),
    (
        "Rohan V. Desai", "9833445566", "Pune Hinjewadi",
        [("salary", 88_650.00), ("fixed_deposit", 750_000.00)],
    ),
    (
        "Ishaan T. Verma", "9844556677", "Delhi Saket",
        [
            ("savings",   36_900.00),
            ("home_loan", 4_120_000.00),
            ("current",   95_400.00),
        ],
    ),
    (
        "Kavya L. Nair", "9855667788", "Chennai Adyar",
        [
            ("current",       108_250.00),
            ("salary",         77_300.00),
            ("fixed_deposit", 400_000.00),
        ],
    ),
]


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------
def _account_number(rng: random.Random) -> str:
    """Formatted like the source CSV: 'nnnn-nnnn-nnnn'."""
    return "-".join(f"{rng.randint(1000, 9999)}" for _ in range(3))


def _build_customer(
    rng: random.Random,
    name: str,
    phone: str,
    branch: str,
    account_specs: list[tuple[str, float]],
) -> tuple[BankingCustomer, list[BankingAccount]]:
    customer_id = f"CUST-{rng.randint(100_000, 999_999)}"
    otp = PHONE_TO_OTP.get(phone, "0000")
    customer = BankingCustomer(
        customer_id=customer_id,
        holder_name=name,
        phone=phone,
        email=f"{name.lower().replace(' ', '').replace('.', '')}@example.com",
        home_branch=branch,
        otp=otp,
        created_at=BASE_TIME - timedelta(days=rng.randint(180, 1800)),
    )

    accounts: list[BankingAccount] = []
    for acc_type, opening in account_specs:
        # Current balance drifts a touch from opening to feel realistic.
        drift = rng.uniform(-0.08, 0.12) * opening
        current_balance = round(opening + drift, 2)
        available = round(current_balance - rng.uniform(0, max(0, current_balance * 0.02)), 2)

        accounts.append(
            BankingAccount(
                account_number=_account_number(rng),
                customer_id=customer_id,
                phone=phone,
                account_type=acc_type,
                account_type_display=TYPE_DISPLAY[acc_type],
                currency="INR",
                current_balance=current_balance,
                available_balance=available,
                apy=TYPE_APY[acc_type],
                branch=branch,
                status="active",
                opened_at=BASE_TIME - timedelta(days=rng.randint(60, 1500)),
                last_transaction_date=None,  # set after transactions are generated
            )
        )

    return customer, accounts


# Realistic transaction templates per channel. One per (channel, amount-sign).
_TXN_TEMPLATES: dict[str, list[tuple[TxnChannel, str, float, float]]] = {
    # (channel, description, min_amount, max_amount) — amount is positive here;
    # sign decided per txn flavour below
    "credit": [
        ("ACH Credit",      "Salary credit from Tata Consultancy Services", 35_000,  90_000),
        ("ACH Credit",      "Salary credit from Infosys BPM",                38_000,  75_000),
        ("UPI",             "UPI inward from Rahul (@phonepe)",                 500,  18_000),
        ("IMPS",            "IMPS inward from account ...4421",               1_000,  60_000),
        ("NEFT",            "NEFT inward from Apex Logistics Ltd",            2_500,  45_000),
        ("Interest Credit", "Quarterly interest credit",                        150,   2_800),
        ("Internal Transfer", "Transfer from Savings to Current",              1_000,  25_000),
    ],
    "debit": [
        ("UPI",             "UPI to Big Bazaar (QR)",                            120,   3_500),
        ("UPI",             "UPI to Swiggy order #SW221",                        180,   1_200),
        ("UPI",             "UPI to Zomato (dinner)",                            150,   1_500),
        ("Debit Card",      "POS at Reliance Trends",                            500,   8_000),
        ("Debit Card",      "POS at Starbucks Koregaon Park",                    250,     950),
        ("ATM",             "ATM withdrawal - Andheri East",                    1_000,  20_000),
        ("Bill Pay",        "Electricity bill MSEDCL",                           400,   4_500),
        ("Bill Pay",        "Gas bill Mahanagar Gas",                            300,   1_800),
        ("NEFT",            "NEFT to HDFC beneficiary ...3341",                  500,  30_000),
        ("IMPS",            "IMPS to ICICI beneficiary ...9004",                 500,  25_000),
        ("Loan EMI",        "Home Loan EMI debit",                            18_000,  48_000),
    ],
}


def _generate_transactions(
    rng: random.Random, account: BankingAccount, *, count: int,
) -> list[BankingTransaction]:
    """Generate ``count`` back-dated transactions ending at
    ``account.current_balance``. Txns are generated newest-first so each
    earlier txn's ``ending_balance`` matches the next one's pre-amount
    balance. Loan accounts get EMI-flavoured activity.
    """
    now = BASE_TIME
    txns: list[BankingTransaction] = []
    running_balance = account.current_balance

    # For loan accounts emphasize EMI + prepayments.
    is_loan = account.account_type == "home_loan"
    # For FD accounts, mostly interest credits + initial funding.
    is_fd = account.account_type == "fixed_deposit"

    for i in range(count):
        days_back = (i + 1) * rng.randint(2, 5)
        date = now - timedelta(days=days_back, minutes=rng.randint(0, 59 * 24))

        if is_loan:
            # 70% debits (EMI), 30% small adjustments/charges
            if rng.random() < 0.7:
                channel, desc, lo, hi = (
                    "Loan EMI", "Home Loan EMI debit", 18_000, 48_000
                )
                amount = -round(rng.uniform(lo, hi), 2)
            else:
                channel, desc, lo, hi = (
                    "Bill Pay", "Loan processing charge", 200, 1_500
                )
                amount = -round(rng.uniform(lo, hi), 2)
        elif is_fd:
            # Mostly interest credits, small
            channel, desc, lo, hi = (
                "Interest Credit", "Monthly interest accrual", 500, 3_500
            )
            amount = round(rng.uniform(lo, hi), 2)
        else:
            flavour = "credit" if rng.random() < 0.4 else "debit"
            channel, desc, lo, hi = rng.choice(_TXN_TEMPLATES[flavour])
            amt = round(rng.uniform(lo, hi), 2)
            amount = amt if flavour == "credit" else -amt

        ending = round(running_balance, 2)
        txns.append(
            BankingTransaction(
                transaction_id=generate_id("txn"),
                account_number=account.account_number,
                txn_date=date,
                description=desc,
                channel=channel,
                amount=amount,
                ending_balance=ending,
                created_at=utc_now(),
            )
        )
        # Walk backwards: before this txn posted, balance was ending - amount.
        running_balance = round(running_balance - amount, 2)

    # Return newest-first (already generated that way).
    return txns


# ---------------------------------------------------------------------------
#  Driver
# ---------------------------------------------------------------------------
def _wipe(db) -> None:
    for coll in ("banking_customers", "banking_accounts", "banking_transactions"):
        n = db[coll].delete_many({}).deleted_count
        logger.info("Wiped collection | %s removed=%s", coll, n)


def seed() -> None:
    new_request_id()
    rng = random.Random(RNG_SEED)
    logger.info("Starting banking records seed | rng_seed=%s", RNG_SEED)

    db = get_db()
    _wipe(db)

    customer_repo = CustomerRepository()
    account_repo = AccountRepository()
    txn_repo = TransactionRepository()

    all_customers: list[BankingCustomer] = []
    all_accounts: list[BankingAccount] = []
    all_txns: list[BankingTransaction] = []

    specs: Iterable[tuple[str, str, str, list[tuple[str, float]]]] = (
        SINGLE_ACCOUNT_CUSTOMERS + MULTI_ACCOUNT_CUSTOMERS
    )
    for name, phone, branch, account_specs in specs:
        customer, accounts = _build_customer(rng, name, phone, branch, account_specs)
        customer_repo.insert(customer)
        all_customers.append(customer)
        for account in accounts:
            # 8-12 transactions per account; fewer for FDs.
            count = 4 if account.account_type == "fixed_deposit" else rng.randint(8, 12)
            txns = _generate_transactions(rng, account, count=count)
            if txns:
                account.last_transaction_date = txns[0].txn_date
            account_repo.insert(account)
            all_accounts.append(account)
            all_txns.extend(txns)

    if all_txns:
        txn_repo.insert_many(all_txns)

    logger.info(
        "Seed complete | customers=%s accounts=%s transactions=%s",
        len(all_customers), len(all_accounts), len(all_txns),
    )
    _print_summary(db)


def _print_summary(db) -> None:
    print()
    print("=" * 90)
    print(f"  Database: {db.name}")
    print("=" * 90)
    print(f"  banking_customers    : {db['banking_customers'].count_documents({})} rows")
    print(f"  banking_accounts     : {db['banking_accounts'].count_documents({})} rows")
    print(f"  banking_transactions : {db['banking_transactions'].count_documents({})} rows")
    print("-" * 90)

    print("\n  Customers & accounts (OTP is per customer, in banking_customers):")
    print(f"  {'phone':<12} {'otp':<5} {'customer':<24} {'type':<16} "
          f"{'account_number':<17} {'balance':>14}")
    print("  " + "-" * 88)
    for c in db["banking_customers"].find({}).sort("phone", 1):
        accts = list(
            db["banking_accounts"].find({"customer_id": c["customer_id"]})
            .sort("account_type", 1)
        )
        multi = " (multi)" if len(accts) > 1 else ""
        first = True
        for a in accts:
            holder = (c["holder_name"] + multi) if first else ""
            phone = c["phone"] if first else ""
            otp = c["otp"] if first else ""
            print(
                f"  {phone:<12} {otp:<5} {holder:<24} "
                f"{a['account_type_display']:<16} {a['account_number']:<17} "
                f"{a['current_balance']:>14,.2f}"
            )
            first = False
    print()


if __name__ == "__main__":
    seed()
