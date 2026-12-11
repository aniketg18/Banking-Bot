"""Keyword/regex greeting-meta-thanks-goodbye detector for
``langgraph_pipeline``.

OWN COPY of ``custom_rag/routing/greeting_intent.py``'s logic,
deliberately NOT imported from there - same decoupling discipline
already applied when building the main agent's appointment work (a
change to custom_rag's wording must never silently change this
pipeline's behavior, and vice versa). The patterns/replies start
identical; they're free to diverge over time.

Zero LLM calls in this file, by design - greeting/meta/thanks/goodbye
replies are fixed and instant.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

GREETING_PATTERNS = [
    r"^\s*(hi+|hello+|hey+|yo|hola|namaste|salut|sup)\s*[.!?]*\s*$",
    r"^\s*(hi+|hello+|hey+)\s+(there|everyone|folks|assistant|bot|friend)\s*[.!?]*\s*$",
    r"^\s*(hi+|hello+|hey+)[,\s]+how\s+(are\s+)?(you|u|ya)(\s+doing)?\s*[.!?]*\s*$",
    r"^\s*(hi+|hello+|hey+)[,\s]+how'?s\s+it\s+going\s*[.!?]*\s*$",
    r"^\s*good\s+(morning|afternoon|evening|day)\s*[.!?]*\s*$",
    r"^\s*how\s+(are\s+)?(you|u|ya)(\s+doing)?\s*[.!?]*\s*$",
    r"^\s*how'?s\s+it\s+going\s*[.!?]*\s*$",
    r"^\s*(what'?s\s+up|wassup|sup)\s*[?!.]*\s*$",
    r"^\s*(are\s+you\s+there|anyone\s+there)\s*[.!?]*\s*$",
]

_META_FILLER = r"(\s+(for\s+me|with\s+me|with|me|please))?"

META_PATTERNS = [
    rf"^\s*what\s+can\s+(you|u)\s+(do|help|assist|answer|tell){_META_FILLER}\s*[?!.]*\s*$",
    rf"^\s*how\s+can\s+(you|u)\s+(help|assist){_META_FILLER}\s*[?!.]*\s*$",
    r"^\s*can\s+(you|u)\s+(assist|help)\s+me\s*[?!.]*\s*$",
    rf"^\s*can\s+(you|u)\s+help{_META_FILLER}\s*[?!.]*\s*$",
    r"^\s*who\s+are\s+(you|u)\s*[?!.]*\s*$",
    r"^\s*what\s+are\s+(you|u)\s*[?!.]*\s*$",
    r"^\s*are\s+(you|u)\s+(a\s+)?(bot|ai|chatbot)\s*[?!.]*\s*$",
    r"^\s*help\s*[.!?]*\s*$",
    r"\bwhat\s+topics?\s+(do\s+(you|u)|can\s+(you|u))\b",
    r"\byour\s+capabilit(y|ies)\b",
    r"\bcan\s+(you|u)\s+handle\s+general\b",
    r"\bintroduce\s+yourself\b",
    r"\bwhat\s+can\s+i\s+ask\b",
    r"^\s*i\s+need\s+help\s*[?!.]*\s*$",
]

LIST_DOCS_PATTERNS = [
    r"\bwhat\s+documents?\s+(do\s+(you|u)\s+have|are\s+(there|loaded|uploaded))\b",
    r"\bwhat\s+(files|docs|chunks)\s+(do\s+(you|u)|are)\b",
    r"\blist\s+(your|the|all|available)?\s*(documents?|files?|docs?|chunks?)\b",
    r"\bwhich\s+documents?\s+(do\s+(you|u)|are)\b",
    r"\bshow\s+me\s+(the|your)\s+(documents?|files?|sources?)\b",
    r"\btell\s+me\s+about\s+the\s+(documents?|chunks?|files?)\b",
    r"\bwhat\s+(chunks|sources)\s+(do\s+(you|u)|are)\b",
    r"\bchunks?\s+documents?\b",
]

THANKS_PATTERNS = [
    r"^\s*(thanks+|thank\s+you|thx|ty)\s*[.!?]*\s*$",
    r"^\s*(great|awesome|perfect|nice|cool|ok|okay)\s*[.!?]*\s*$",
]

GOODBYE_PATTERNS = [
    r"^\s*(bye|goodbye|good\s+bye|see\s+you|cya)\s*[.!?]*\s*$",
]

GREETING_REPLY = (
    "Hi. I'm the Banking Assistant (LangGraph pipeline). I answer "
    "questions from the banking knowledge base - savings accounts, "
    "fund transfers (NEFT / IMPS / UPI), debit cards, and related "
    "topics. What would you like to know?"
)

META_REPLY = (
    "I'm a banking knowledge assistant. I can answer questions about "
    "banking policies and procedures from the uploaded documents, "
    "help with your account (balance, transactions, cheque book, "
    "passbook, lost card), and handle general banking FAQ questions. "
    "What would you like to do?"
)

THANKS_REPLY = "You're welcome. Happy to help with any other banking questions."
GOODBYE_REPLY = "Goodbye. Come back any time with banking questions."


@dataclass
class GreetingDecision:
    matched: bool
    intent: str = ""            # greeting | meta | thanks | goodbye | list_docs
    canned_response: str = ""


def _match_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def _list_docs_reply() -> str:
    try:
        from repositories.custom_rag_document_repository import (
            CustomRagDocumentRepository,
        )
        docs, _ = CustomRagDocumentRepository().list_paginated(page=1, size=100)
    except Exception:
        return (
            "I couldn't read the documents list right now. "
            "Please try again in a moment."
        )
    completed = [d for d in docs if d.processing_status == "completed"]
    if not completed:
        return (
            "There are no completed documents in the knowledge base yet. "
            "Upload some banking documents to get started."
        )
    lines = ["Here's what I currently have in the knowledge base:\n"]
    for d in completed:
        lines.append(
            f"- **{d.filename}** - {d.total_chunks} chunks - "
            f"technique `{d.chunking_technique}` - extracted via `{d.extraction_method}`"
        )
    lines.append("\nAsk me anything from these documents.")
    return "\n".join(lines)


def check_greeting(question: str) -> GreetingDecision:
    """First routing layer - checked before the tool_calling / FAQ
    classifier runs, and only when the session isn't mid-login (the
    caller is responsible for that bypass - see graph.py's classify
    node, mirroring custom_rag/pipeline_service.py's mid_login guard)."""
    q = (question or "").strip()
    if not q:
        return GreetingDecision(matched=False)

    if _match_any(q, GREETING_PATTERNS):
        return GreetingDecision(True, "greeting", GREETING_REPLY)
    if _match_any(q, LIST_DOCS_PATTERNS):
        return GreetingDecision(True, "list_docs", _list_docs_reply())
    if _match_any(q, META_PATTERNS):
        return GreetingDecision(True, "meta", META_REPLY)
    if _match_any(q, THANKS_PATTERNS):
        return GreetingDecision(True, "thanks", THANKS_REPLY)
    if _match_any(q, GOODBYE_PATTERNS):
        return GreetingDecision(True, "goodbye", GOODBYE_REPLY)
    return GreetingDecision(matched=False)
