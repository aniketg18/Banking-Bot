# Banking Assistant Bot

## Project Overview

This project is a Python-based banking chatbot built with Streamlit and MongoDB Atlas. It implements the SAME assistant three separate times, using three different architectures — a LangChain tool-calling agent, a zero-framework custom RAG pipeline written in plain Python, and a LangGraph-orchestrated graph — so each approach can be compared side by side on identical data, identical guardrails, and identical UI. The project was built step by step to learn agent tool-calling, retrieval-augmented generation without a framework, LangGraph's graph/node/edge model, checkpointer-based memory, human-in-the-loop approval flows, and production concerns like auth, rate limiting, and guardrails.

## Key Features

- Three independently switchable chat pipelines (LangChain / Custom RAG / LangGraph), toggled live in the same session
- OTP-style login flow (account type → phone → OTP) with auth-stage gating on every account-action tool
- Balance, transactions, account details, cheque book request, passbook request, lost-card reporting
- Appointment booking with slot extraction, business-hour/weekday/date-range validation, double-booking protection
- Human-in-the-loop approval (`interrupt()`-based) before anything is actually booked or submitted — appointment, cheque book, and passbook requests all pause for an explicit yes/no
- Document upload → OCR/extraction → chunking → embedding → MongoDB Atlas Vector Search, with a document management UI
- Primary/fallback LLM chains (Groq primary → Groq fallback → Google Gemini) via `with_fallbacks()`
- Bounded FAQ retrieve → generate → grade → retry loop (1 initial attempt + up to 3 retries) with a rule-based + LLM-judge grader that separates "was anything relevant retrieved" from "is the answer actually grounded in it"
- Typo-tolerant intent/trigger detection (embedding similarity + Levenshtein-distance fallback)
- Input/output guardrails: length limits, prompt-injection detection, offensive/threatening-content filtering on free-text fields, hallucination-aware output checks
- Rate limiting (Redis, with an in-memory fallback when `REDIS_URL` is unset)
- Retrieval evaluation harness (Hit@K, MRR, nDCG)

## Project Structure

```
Banking BOT/
├── controllers/            # Orchestration layer - one ask() entry point per pipeline
│   ├── chat_controller.py       # routes to langchain / custom_rag / langgraph
│   └── session_controller.py
├── services/
│   ├── chatbot/                 # LangChain agent: agent_graph.py, agent_service.py,
│   │                             #   interrupt_state.py, pending_intent.py, llm_factory.py
│   ├── auth/                    # Shared OTP login state machine (all 3 pipelines)
│   ├── appointment/              # Shared appointment service (stage/confirm/cancel)
│   ├── guardrails/               # Shared input/output guardrails
│   ├── document_processing/, chunking/, embeddings/, retrieval/, context/
│   └── rate_limiting/
├── custom_rag/              # Zero-LangChain, zero-LangGraph pipeline
│   ├── pipeline_service.py       # entry point: answer(question, session_id)
│   ├── tool_bridge.py, appointment_extraction.py
│   └── routing/, retrieval/, generation/, chunking/, embeddings/, ingestion/, context/
├── langgraph_pipeline/      # Independent LangGraph pipeline
│   ├── graph.py                  # the ONLY file in this package using LangGraph directly
│   ├── pipeline_service.py       # entry point, checkpointer-as-memory orchestration
│   ├── checkpointer.py, state.py
│   ├── greeting.py, tool_bridge.py, intent_classifier.py, _fuzzy.py
│   └── appointment.py, chequebook.py, passbook.py, faq.py
├── tools/                   # LangChain @tool-wrapped account actions (shared)
├── models/                  # Pydantic models (Model layer)
├── schemas/                 # UI <-> controller DTOs
├── repositories/            # Data access - only layer touching pymongo directly
├── prompts/                 # Prompt templates
├── ui/                      # Streamlit (View layer): app.py, pages/, components/, static/
├── database/                # Mongo client + index bootstrap
├── config/                  # Settings (pydantic-settings, loads .env)
├── evaluation/               # Hit@K, MRR, nDCG retrieval evaluation
├── experiments/              # Fixed eval dataset
├── scripts/                 # Seed data + index creation scripts
├── utils/                   # logger, ids, request context
├── tests/
├── logs/                    # gitignored except .gitkeep
├── storage/                 # gitignored except .gitkeep (uploaded originals)
├── run.py                   # Streamlit entrypoint
├── requirements.txt
├── .env.example             # template - copy to .env and fill in your own keys
└── README.md
```

## Pipelines

| Pipeline | Entry point | Approach |
|---|---|---|
| LangChain agent | `services/chatbot/agent_service.py` | LLM decides which tool to call via `bind_tools()`; migrated to a LangGraph graph (`call_model` -> `execute_tools` loop) with an `interrupt()`-based approval node for appointment booking |
| Custom RAG | `custom_rag/pipeline_service.py` | No LangChain, no LangGraph. Hand-written regex/embedding routing, raw Groq SDK calls, raw pymongo `$vectorSearch`, manual chat history reconstruction |
| LangGraph pipeline | `langgraph_pipeline/pipeline_service.py` | Explicit `StateGraph` with nodes and conditional edges; one stable `thread_id` per session with the checkpointer itself acting as conversation memory; `interrupt()`-gated approval for appointment, cheque book, and passbook requests |

## MongoDB Collections

| Collection | Used by | Purpose |
|---|---|---|
| `banking_documents` | all | Document metadata + ingestion status |
| `document_embeddings` | LangChain agent | Chunks + vectors, Atlas Vector Search index |
| `custom_rag_chunks` | Custom RAG + LangGraph | Chunks + vectors for the zero-LangChain / LangGraph pipelines' own retrieval |
| `chat_sessions` | all | Session state, auth stage, appointment stage, pending interrupts/intents |
| `chat_messages` | all | Persisted conversation turns |
| `banking_customers` / `banking_accounts` | all | Seeded demo customer + account data |
| `banking_appointments` | all | Confirmed appointment bookings |
| `banking_service_requests` | all | Cheque book / passbook / lost-card requests |
| `checkpoints` / `checkpoint_writes` | LangChain agent | LangGraph checkpointer (appointment approval interrupt) |
| `langgraph_pipeline_checkpoints` / `_checkpoint_writes` | LangGraph pipeline | Full conversation checkpointer (this pipeline's memory) |

## Concepts Demonstrated

- LLM tool-calling agents with `bind_tools()` and `with_fallbacks()` for cross-provider resilience
- LangGraph: `StateGraph`, nodes, conditional edges, checkpointers, `interrupt()` / `Command(resume=...)` for human-in-the-loop workflows
- Building retrieval-augmented generation entirely without a framework (routing, retrieval, prompt assembly, generation all hand-written)
- MongoDB Atlas Vector Search via both `langchain-mongodb` and raw pymongo aggregation pipelines
- Two different conversation-memory designs: fresh `thread_id` + rebuilt history vs. one stable `thread_id` with the checkpointer as memory
- Embedding-based intent classification (cosine similarity against example centroids) with a deterministic regex layer checked first
- Retry-bounded RAG grading that separates retrieval-relevance failures from answer-groundedness failures
- Typo-tolerant trigger matching using Levenshtein edit distance
- OTP-based authentication state machine with stage-gated tool access
- Human-in-the-loop approval flows that only commit a side effect (booking, submitting a request) after explicit user confirmation
- Input/output guardrails: prompt-injection detection, offensive-content filtering, hallucination-aware output checks
- Document ingestion pipeline: OCR, multi-format extraction, configurable chunking, embeddings, vector indexing
- Rate limiting with a pluggable Redis / in-memory backend
- Retrieval evaluation (Hit@K, MRR, nDCG)

## Technologies Used

- Python
- Streamlit
- LangChain / langchain-core / langchain-groq / langchain-google-genai / langchain-mongodb
- LangGraph / langgraph-checkpoint-mongodb
- MongoDB Atlas
- PyMongo
- Pydantic / pydantic-settings
- Groq API (raw SDK in Custom RAG, langchain-groq elsewhere)
- Google Gemini API
- sentence-transformers
- PyMuPDF, python-docx, openpyxl, Docling, Tesseract OCR (pytesseract)
- Redis
- pytest

## Getting Started

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in your own values:
   ```
   MONGODB_URI=your-mongodb-connection-string
   MONGODB_DATABASE=Banking_rag
   GROQ_API_KEY=your-groq-key
   GOOGLE_API_KEY=your-google-key
   ```

4. Seed demo data (optional, for local testing):
   ```powershell
   python scripts\seed_banking_records.py
   python scripts\seed_banking_documents.py
   python scripts\create_vector_index.py
   python scripts\create_custom_rag_vector_index.py
   ```

5. Run the app:
   ```powershell
   python run.py
   ```

   Open `http://localhost:8501` and use the pipeline toggle at the top of the chat page to switch between LangChain / Custom RAG / LangGraph mid-session.

## Known Limitations

- The embedding-based intent classifier can under-trigger on short, ambiguous, or heavily typo'd phrasing - mitigated with explicit examples and a Levenshtein fuzzy-match fallback, not fully solved
- Lost-card reporting does not currently have a human-in-the-loop approval step (appointment booking, cheque book, and passbook requests do)
- No automated pytest suite yet covers the three pipelines end to end - verification during development was done with scripted, fresh-process checks instead
