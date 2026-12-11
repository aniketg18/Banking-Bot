"""Masking helpers for phone numbers and OTPs.

Everything shown to the user in the chat bubble (and everything
persisted in ``chat_messages.content``) must be the masked form.
Raw values live only in the auth service's working memory + the
auth_state record and are never echoed back.
"""
from __future__ import annotations


def mask_phone(phone: str) -> str:
    """Show the first 2 and last 2 characters, X the rest.

    Examples:
        9811004192 -> 98XXXXXX92
        98765      -> 98X65
        123        -> XXX   (too short to partial-mask)
    """
    if not phone:
        return ""
    phone = phone.strip()
    if len(phone) < 5:
        return "X" * len(phone)
    return phone[:2] + "X" * (len(phone) - 4) + phone[-2:]


def mask_otp(otp: str) -> str:
    """Pure star-out. 4444 -> XXXX."""
    return "X" * len(otp.strip()) if otp else ""


# ---------------------------------------------------------------------------
#  In-text masking (for free-form user input like "my number is 9811004192")
# ---------------------------------------------------------------------------
import re  # noqa: E402

_PHONE_RE = re.compile(r"\b\d{10}\b")
_PHONE_WITH_CC_RE = re.compile(r"\b91\d{10}\b")
_OTP_RE = re.compile(r"\b\d{4}\b")


def mask_in_text(text: str, mode: str) -> str:
    """Return ``text`` with phone (mode='phone') or OTP (mode='otp')
    digit sequences replaced by their masked forms. Leaves everything
    else intact, so "my number is 9811004192" becomes
    "my number is 98XXXXXX92".

    Use ``mode='phone'`` when the user was asked for a phone, ``mode='otp'``
    when the user was asked for an OTP. Called from BOTH the controller
    (before persisting) and the UI (for live display) so the two paths
    stay in lock-step.
    """
    if not text:
        return text
    if mode == "phone":
        # Longest first so "919811004192" matches before the inner 10-digit.
        text = _PHONE_WITH_CC_RE.sub(
            lambda m: mask_phone(m.group()[2:]), text
        )
        text = _PHONE_RE.sub(lambda m: mask_phone(m.group()), text)
        return text
    if mode == "otp":
        return _OTP_RE.sub(lambda m: mask_otp(m.group()), text)
    return text


def extract_digits(value: str) -> str:
    """Strip everything except ``0-9``. Used to normalise phone/OTP input.

    "+91 98110 04192" -> "919811004192"
    "  4-4-4-4  "     -> "4444"
    """
    if not value:
        return ""
    return "".join(ch for ch in value if ch.isdigit())


def normalise_indian_phone(raw: str) -> str:
    """Strip to digits, then drop a leading country code '91' if the
    result is 12 digits. Returns '' if nothing usable remains.
    """
    digits = extract_digits(raw)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    return digits
