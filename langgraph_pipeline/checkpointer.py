"""MongoDB-backed checkpointer for ``langgraph_pipeline``.

Dedicated collections, explicitly DIFFERENT names from the main
agent's appointment-approval checkpointer
(``checkpoints``/``checkpoint_writes``, built in
``services/chatbot/agent_service.py``) - same database, but kept
separate so the two independent graphs' checkpoint data can never mix
or get confused with each other during debugging.

Unlike the main agent (where the checkpointer only matters for a
pending appointment approval, and ordinary turns get a fresh
thread_id), THIS checkpointer is the pipeline's actual conversation
memory - see state.py and pipeline_service.py for why that's a safe,
deliberate difference here.
"""
from __future__ import annotations

from langgraph.checkpoint.mongodb import MongoDBSaver

from config.settings import settings
from database.mongo_client import get_client

CHECKPOINT_COLLECTION_NAME = "langgraph_pipeline_checkpoints"
WRITES_COLLECTION_NAME = "langgraph_pipeline_checkpoint_writes"


def build_checkpointer() -> MongoDBSaver:
    return MongoDBSaver(
        get_client(),
        db_name=settings.mongodb_database,
        checkpoint_collection_name=CHECKPOINT_COLLECTION_NAME,
        writes_collection_name=WRITES_COLLECTION_NAME,
    )
