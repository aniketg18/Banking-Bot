"""A third, independent chat pipeline - sibling to ``custom_rag/``,
built with LangGraph (nodes, conditional edges, a checkpointer) as a
hands-on learning exercise, separate from both the main LangChain
agent (``services/chatbot/``) and the zero-LangChain custom pipeline
(``custom_rag/``). Neither of those is touched by anything in here.

Entry point: ``langgraph_pipeline.pipeline_service.answer(question,
session_id)`` - same call shape as ``custom_rag.pipeline_service.answer``.

Design, in one paragraph: a ``classify`` node decides greeting vs.
tool_calling vs. faq using the SAME KIND of deterministic regex /
embedding-similarity logic custom_rag already uses (own copies here,
not imports - see each file's docstring for why), then routes via a
conditional edge to a greeting node (regex, no LLM), a tool node
(regex-dispatched, auth-stage-gated, no LLM), or a retrieve-generate-
grade loop for FAQ (the only place an LLM runs its own judgment, with
a bounded rewrite-and-retry loop). Conversation memory for THIS
pipeline is the checkpointer itself (a stable thread_id per session,
MongoDB-backed) - deliberately different from how the main agent
works, see checkpointer.py and pipeline_service.py for why that's
safe here specifically.
"""
