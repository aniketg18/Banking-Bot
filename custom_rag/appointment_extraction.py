"""Scoped slot-extraction for appointment booking - custom_rag only.

This is the ONE place an LLM is used for an "action" in the custom_rag
pipeline, and its job is deliberately narrow: given the user's raw
message and which slots are still missing, pull out whatever purpose/
branch/date/time phrases are actually present in the text. Nothing
more.

What this function does NOT do, on purpose:
  - decide whether to call book_appointment at all (that's a
    deterministic keyword check in tool_bridge.py, same as every
    other action)
  - resolve relative dates/times ("next monday", "3pm") into exact
    values - it returns the RAW phrase, and
    services/appointment/appointment_service.py (plain Python, no
    LLM) does that date/time math deterministically. LLMs are a
    known weak spot for exact date arithmetic, so that job is kept
    out of its hands entirely.
  - validate anything - validation is also entirely in
    services/appointment/appointment_service.py.
  - write to any database.

If the model call fails, times out, or returns unparseable text, this
returns all-None - the caller treats that exactly like "nothing new
was said this turn" and just asks again, same as a normal missing-slot
turn would.
"""
from __future__ import annotations

import json
import re
from typing import Optional, TypedDict

from groq import Groq

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = """\
You extract appointment-booking details from a bank customer's message.

Return ONLY a JSON object with exactly these four keys: \
"purpose", "branch", "date", "time".

Rules:
- Use the RAW phrase the user said, verbatim, for any field they \
mentioned (e.g. "next monday", "3pm", "andheri", "loan consultation"). \
Do NOT convert, resolve, or calculate dates/times yourself - just \
copy the phrase.
- Use null (JSON null, not the string "null") for any field the \
user's CURRENT message does not mention, even if it's needed and \
even if it's visible in "already known" context below.
- Do not invent a value for a field that wasn't actually said.
- Respond with ONLY the JSON object - no explanation, no markdown \
code fences, no extra keys.
"""

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


class ExtractedSlots(TypedDict):
    purpose: Optional[str]
    branch: Optional[str]
    date: Optional[str]
    time: Optional[str]


_EMPTY: ExtractedSlots = {"purpose": None, "branch": None, "date": None, "time": None}

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=settings.groq_api_key)
    return _client


def extract_appointment_slots(
    message: str, known: dict[str, Optional[str]],
) -> ExtractedSlots:
    """Pull purpose/branch/date/time phrases out of ``message``.

    ``known`` is the caller's current pending_* values (may be all
    None) - passed only as context to help the model disambiguate a
    terse one-word reply ("andheri" when only branch is still
    missing), never used to override anything itself.
    """
    still_needed = [k for k, v in known.items() if not v]
    user_content = (
        f"Already known so far: {json.dumps(known)}\n"
        f"Still needed: {', '.join(still_needed) or '(nothing - all set)'}\n"
        f"Customer's message: {message!r}"
    )
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    client = _get_client()
    for model_name in (settings.groq_model_primary, settings.groq_model_fallback):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.0,
                # These Groq "oss" models spend tokens on internal
                # reasoning before emitting the final JSON answer - a
                # too-small budget (200 was observed cutting them off
                # mid-reasoning, leaving an EMPTY response) causes
                # exactly the kind of transient-looking failure that's
                # actually a parameter bug, not real flakiness.
                max_tokens=500,
            )
            raw = (resp.choices[0].message.content or "").strip()
            cleaned = _JSON_FENCE_RE.sub("", raw).strip()
            parsed = json.loads(cleaned)
            result: ExtractedSlots = {
                "purpose": _as_str_or_none(parsed.get("purpose")),
                "branch": _as_str_or_none(parsed.get("branch")),
                "date": _as_str_or_none(parsed.get("date")),
                "time": _as_str_or_none(parsed.get("time")),
            }
            logger.info(
                "Appointment slot extraction OK | model=%s extracted=%s",
                model_name, result,
            )
            return result
        except Exception as exc:
            logger.warning(
                "Appointment slot extraction failed on %s | error=%s",
                model_name, exc,
            )
            continue

    logger.warning("Appointment slot extraction - both models failed, returning empty")
    return dict(_EMPTY)  # type: ignore[return-value]


def _as_str_or_none(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() != "null" else None
