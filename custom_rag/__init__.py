"""Custom RAG pipeline - a second, independent answer path alongside the
LangChain-based agent in ``services/chatbot/agent_service.py``.

Everything in this package is deliberately free of LangChain imports.
The only code reused from elsewhere in the app is:
  - ``services/guardrails/input_guard.py`` and ``output_guard.py``
    (plain regex/string validators, zero LangChain dependency)
  - ``services/auth/*`` (banking auth state machine - pure business
    logic, never depended on LangChain)
  - ``tools/*`` functions, called directly (not via an LLM tool-call
    loop) for the tool-calling branch

Chunking, embeddings, retrieval, session-history shaping, intent
routing, and generation are all custom-built here.

Entry point: ``custom_rag.pipeline_service.answer(question, session_id)``.
"""
