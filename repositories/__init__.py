"""Data-access layer - the only package that imports pymongo."""
from repositories.account_repository import AccountRepository
from repositories.appointment_repository import AppointmentRepository
from repositories.appointment_slot_repository import AppointmentSlotRepository
from repositories.auth_rate_limit_repository import AuthRateLimitRepository
from repositories.base import BaseRepository
from repositories.chat_embedding_repository import ChatEmbeddingRepository
from repositories.custom_rag_chunk_repository import CustomRagChunkRepository
from repositories.custom_rag_document_repository import (
    CustomRagDocumentRepository,
)
from repositories.customer_repository import CustomerRepository
from repositories.document_embedding_repository import DocumentEmbeddingRepository
from repositories.document_repository import DocumentRepository
from repositories.experiment_repository import ExperimentRepository
from repositories.message_repository import MessageRepository
from repositories.service_request_repository import ServiceRequestRepository
from repositories.session_repository import SessionRepository
from repositories.transaction_repository import TransactionRepository

__all__ = [
    "BaseRepository",
    "DocumentRepository",
    "DocumentEmbeddingRepository",
    "SessionRepository",
    "MessageRepository",
    "ChatEmbeddingRepository",
    "ExperimentRepository",
    "CustomerRepository",
    "AccountRepository",
    "TransactionRepository",
    "AuthRateLimitRepository",
    "ServiceRequestRepository",
    "CustomRagDocumentRepository",
    "CustomRagChunkRepository",
    "AppointmentRepository",
    "AppointmentSlotRepository",
]
