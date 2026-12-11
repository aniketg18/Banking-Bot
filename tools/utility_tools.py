"""Utility tools that don't need authentication - just deterministic math."""
from __future__ import annotations

from langchain_core.tools import tool

from utils.logger import get_logger

logger = get_logger(__name__)


@tool
def calculate_loan_emi(
    principal: float,
    annual_rate_percent: float,
    tenure_months: int,
) -> str:
    """Calculate the equated monthly instalment (EMI) for a loan using
    the standard amortisation formula. Deterministic math - prefer this
    tool whenever the user asks for EMI, loan affordability, or a
    repayment breakdown. Never do the arithmetic yourself; your mental
    math has rounding drift at longer tenures.

    Args:
        principal: Loan amount in INR (positive number).
        annual_rate_percent: Annual interest rate, as a percentage
            (e.g. pass 7.5 for 7.5% per year, NOT 0.075).
        tenure_months: Total number of monthly instalments.

    Returns:
        A multi-line summary with the monthly EMI, total payable, and
        total interest.
    """
    if principal <= 0:
        return "Loan principal must be a positive amount."
    if annual_rate_percent < 0:
        return "Interest rate cannot be negative."
    if tenure_months <= 0:
        return "Tenure in months must be positive."

    r = float(annual_rate_percent) / 1200.0  # monthly rate as fraction
    n = int(tenure_months)
    principal = float(principal)

    if r == 0:
        emi = principal / n
    else:
        growth = (1 + r) ** n
        emi = principal * r * growth / (growth - 1)

    total_payable = emi * n
    total_interest = total_payable - principal
    years = n / 12.0

    logger.info(
        "Tool calculate_loan_emi | p=%.2f r=%.2f%% n=%s emi=%.2f",
        principal, annual_rate_percent, n, emi,
    )
    return (
        "Loan EMI breakdown\n"
        f"  Principal:        INR {principal:,.2f}\n"
        f"  Annual rate:      {annual_rate_percent:.2f}% p.a.\n"
        f"  Tenure:           {n} months ({years:.1f} years)\n"
        f"  Monthly EMI:      INR {emi:,.2f}\n"
        f"  Total payable:    INR {total_payable:,.2f}\n"
        f"  Total interest:   INR {total_interest:,.2f}"
    )
