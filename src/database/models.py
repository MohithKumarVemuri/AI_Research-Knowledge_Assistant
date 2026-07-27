"""
ORM schemas.

Document        -> one row per uploaded PDF, tracks processing lifecycle.
ChatMessage     -> conversation history, keyed by session_id, powers memory.
QueryLog        -> one row per question asked, powers analytics.
"""
import datetime
import enum

from sqlalchemy import Column, String, Integer, DateTime, Enum, ForeignKey, Text
from sqlalchemy.orm import relationship

from src.database.base import Base


class ProcessingStatus(str, enum.Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    PROCESSED = "PROCESSED"
    FAILED = "FAILED"


class Document(Base):
    __tablename__ = "documents"

    doc_id = Column(String, primary_key=True, index=True)
    file_name = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    upload_timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    total_pages = Column(Integer, default=0)
    total_chunks = Column(Integer, default=0)
    processing_status = Column(Enum(ProcessingStatus), default=ProcessingStatus.PENDING)
    category = Column(String, nullable=True)          # filled in by the TF classifier
    category_confidence = Column(Integer, nullable=True)  # stored as percentage int (0-100)
    query_count = Column(Integer, default=0)           # incremented on every QA hit, for analytics

    messages = relationship("ChatMessage", back_populates="document")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, index=True, nullable=False)
    doc_id = Column(String, ForeignKey("documents.doc_id"), nullable=True)
    role = Column(String, nullable=False)   # "user" | "assistant"
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    document = relationship("Document", back_populates="messages")


class QueryLog(Base):
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, index=True)
    query_type = Column(String)   # "qa" | "compare" | "summarize" | "search"
    doc_ids = Column(String)      # comma-separated doc ids touched by this query
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
