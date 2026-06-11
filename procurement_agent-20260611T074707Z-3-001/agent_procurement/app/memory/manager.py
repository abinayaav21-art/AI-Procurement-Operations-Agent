"""
Memory system: short-term (in-session) and long-term (SQLite/Postgres).
"""
import json
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, Text, DateTime, select, desc
from sqlalchemy.orm import sessionmaker
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class LongTermMemory(Base):
    __tablename__ = "long_term_memory"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    key: Mapped[str] = mapped_column(String(256), index=True)
    value: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(64), default="general")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class DocumentRecord(Base):
    __tablename__ = "documents"
    doc_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(256))
    filepath: Mapped[str] = mapped_column(String(512))
    file_type: Mapped[str] = mapped_column(String(16))
    chunk_count: Mapped[int] = mapped_column(default=0)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


import os
os.makedirs("data", exist_ok=True)

engine = create_async_engine(settings.DATABASE_URL, echo=False)
async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database initialized")


class MemoryManager:
    # In-memory short-term store per session
    _sessions: Dict[str, List[Dict]] = {}

    # --- Short-term memory ---
    def get_session_history(self, session_id: str) -> List[Dict]:
        return self._sessions.get(session_id, [])

    def add_to_session(self, session_id: str, role: str, content: str):
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        self._sessions[session_id].append({"role": role, "content": content})
        # Keep last 20 messages in memory
        if len(self._sessions[session_id]) > 20:
            self._sessions[session_id] = self._sessions[session_id][-20:]

    def clear_session(self, session_id: str):
        self._sessions.pop(session_id, None)

    # --- Long-term (DB) memory ---
    async def save_message(self, session_id: str, role: str, content: str, metadata: Dict = None):
        async with async_session() as sess:
            msg = ConversationMessage(
                id=str(uuid.uuid4()),
                session_id=session_id,
                role=role,
                content=content,
                metadata_json=json.dumps(metadata) if metadata else None,
            )
            sess.add(msg)
            await sess.commit()

    async def get_session_messages(self, session_id: str, limit: int = 20) -> List[Dict]:
        async with async_session() as sess:
            result = await sess.execute(
                select(ConversationMessage)
                .where(ConversationMessage.session_id == session_id)
                .order_by(desc(ConversationMessage.created_at))
                .limit(limit)
            )
            msgs = result.scalars().all()
            return [
                {"role": m.role, "content": m.content, "created_at": m.created_at.isoformat()}
                for m in reversed(msgs)
            ]

    async def store_long_term(self, key: str, value: Any, category: str = "general"):
        async with async_session() as sess:
            existing = await sess.execute(
                select(LongTermMemory).where(LongTermMemory.key == key)
            )
            record = existing.scalar_one_or_none()
            val_str = json.dumps(value) if not isinstance(value, str) else value
            if record:
                record.value = val_str
                record.updated_at = datetime.utcnow()
            else:
                sess.add(LongTermMemory(
                    id=str(uuid.uuid4()), key=key, value=val_str, category=category
                ))
            await sess.commit()

    async def get_long_term(self, key: str) -> Optional[Any]:
        async with async_session() as sess:
            result = await sess.execute(
                select(LongTermMemory).where(LongTermMemory.key == key)
            )
            record = result.scalar_one_or_none()
            if record:
                try:
                    return json.loads(record.value)
                except Exception:
                    return record.value
            return None

    # --- Document registry ---
    async def register_document(self, doc_id: str, filename: str, filepath: str,
                                  file_type: str, chunk_count: int, metadata: Dict = None):
        async with async_session() as sess:
            rec = DocumentRecord(
                doc_id=doc_id, filename=filename, filepath=filepath,
                file_type=file_type, chunk_count=chunk_count,
                metadata_json=json.dumps(metadata) if metadata else None,
            )
            sess.add(rec)
            await sess.commit()

    async def list_documents(self) -> List[Dict]:
        async with async_session() as sess:
            result = await sess.execute(select(DocumentRecord).order_by(desc(DocumentRecord.uploaded_at)))
            docs = result.scalars().all()
            return [
                {
                    "doc_id": d.doc_id, "filename": d.filename, "file_type": d.file_type,
                    "chunk_count": d.chunk_count, "uploaded_at": d.uploaded_at.isoformat(),
                }
                for d in docs
            ]

    async def get_document(self, doc_id: str) -> Optional[Dict]:
        async with async_session() as sess:
            result = await sess.execute(select(DocumentRecord).where(DocumentRecord.doc_id == doc_id))
            doc = result.scalar_one_or_none()
            if doc:
                return {"doc_id": doc.doc_id, "filename": doc.filename, "filepath": doc.filepath,
                        "file_type": doc.file_type, "chunk_count": doc.chunk_count}
            return None

    async def delete_document(self, doc_id: str):
        async with async_session() as sess:
            result = await sess.execute(select(DocumentRecord).where(DocumentRecord.doc_id == doc_id))
            doc = result.scalar_one_or_none()
            if doc:
                await sess.delete(doc)
                await sess.commit()


memory_manager = MemoryManager()
