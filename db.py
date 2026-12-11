"""Database models, session factory, and LangGraph checkpointer wiring.

Uses SQLAlchemy 2 for app records (users, sessions, conversations, messages,
tickets, bookings) and LangGraph's PostgresSaver for graph checkpoints.
Tests can point the same layer at `sqlite:///:memory:` for fast offline runs.
"""

from collections.abc import Mapping
from contextlib import contextmanager
import os
import threading
from typing import Any, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
import psycopg
from psycopg_pool import ConnectionPool
from sqlalchemy import BigInteger, Float, ForeignKey, Integer, String, Text, create_engine, delete, event, func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

import config


def is_postgres_url(url: str) -> bool:
    return url.startswith("postgresql://") or url.startswith("postgresql+") or url.startswith("postgres://")


def _sqlalchemy_url(url: str) -> str:
    """Normalize PostgreSQL URLs to use psycopg3 (`postgresql+psycopg://`)."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def _psycopg_url(url: str) -> str:
    """Normalize PostgreSQL URLs for psycopg_pool (`postgresql://`)."""
    if url.startswith("postgresql+psycopg://"):
        return "postgresql://" + url[len("postgresql+psycopg://"):]
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url


class Base(DeclarativeBase):
    pass


class UserRow(Base):
    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(255), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)


class SessionRow(Base):
    __tablename__ = "sessions"

    token: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)


class ConversationRow(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    user_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False, index=True)


class ConversationMessageRow(Base):
    __tablename__ = "conversation_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    ts: Mapped[int] = mapped_column(BigInteger, nullable=False)


class TicketRow(Base):
    __tablename__ = "tickets"

    ticket_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    customer_name: Mapped[str] = mapped_column(String(255), nullable=False)
    customer_phone: Mapped[str] = mapped_column(String(64), nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "content": self.content,
            "description": self.description,
            "customer_name": self.customer_name,
            "customer_phone": self.customer_phone,
            "email": self.email,
            "status": self.status,
            "created_at": self.created_at,
        }


class BookingRow(Base):
    __tablename__ = "bookings"

    booking_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    time: Mapped[str] = mapped_column(String(64), nullable=False)
    customer_name: Mapped[str] = mapped_column(String(255), nullable=False)
    customer_phone: Mapped[str] = mapped_column(String(64), nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "booking_id": self.booking_id,
            "reason": self.reason,
            "time": self.time,
            "customer_name": self.customer_name,
            "customer_phone": self.customer_phone,
            "email": self.email,
            "note": self.note,
            "status": self.status,
        }


class UserMemoryRow(Base):
    __tablename__ = "user_memories"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    namespace: Mapped[str] = mapped_column(String(32), nullable=False, default="preference")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[float] = mapped_column(Float, nullable=False)
    last_accessed_at: Mapped[float] = mapped_column(Float, nullable=False)
    expires_at: Mapped[float] = mapped_column(Float, nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "namespace": self.namespace,
            "content": self.content,
            "created_at": self.created_at,
            "last_accessed_at": self.last_accessed_at,
            "expires_at": self.expires_at,
        }


_lock = threading.Lock()
_sqlite_memory_lock = threading.RLock()
_active_url: Optional[str] = None
_engine = None
_session_factory = None
_is_sqlite_memory: bool = False
_pg_pool: Optional[ConnectionPool] = None
_checkpointer = None


def get_database_url() -> str:
    return _active_url if _active_url is not None else os.getenv("DATABASE_URL", config.DATABASE_URL)


def configure_database(url: Optional[str] = None) -> None:
    """Reset active DB handles and switch the target database URL."""
    global _active_url
    close_database()
    with _lock:
        _active_url = url


def _create_engine_locked(url: str):
    global _is_sqlite_memory
    sa_url = _sqlalchemy_url(url)
    kwargs: dict[str, Any] = {}
    is_mem = False
    if sa_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if sa_url in ("sqlite:///:memory:", "sqlite://"):
            # Share one in-memory SQLite DB across worker threads (e.g. FastAPI/Starlette TestClient).
            kwargs["poolclass"] = StaticPool
            is_mem = True
    else:
        kwargs["pool_pre_ping"] = True

    engine = create_engine(sa_url, **kwargs)
    if sa_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fks(dbapi_conn, _connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    try:
        Base.metadata.create_all(engine)
    except OperationalError as exc:
        engine.dispose()
        raise RuntimeError(
            f"Could not connect to PostgreSQL at {url}. Start it with: docker compose up -d"
        ) from exc
    _is_sqlite_memory = is_mem
    return engine


def get_engine():
    global _engine, _session_factory
    with _lock:
        if _engine is None:
            _engine = _create_engine_locked(get_database_url())
            _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)
        return _engine


@contextmanager
def get_session() -> Session:
    """Provide a short-lived SQLAlchemy session for one unit of work."""
    global _session_factory
    if _session_factory is None:
        get_engine()
    if _is_sqlite_memory:
        # StaticPool shares one SQLite DBAPI connection across parallel worker threads.
        with _sqlite_memory_lock:
            session = _session_factory()
            try:
                yield session
            finally:
                session.close()
        return
    session = _session_factory()
    try:
        yield session
    finally:
        session.close()


def get_checkpointer():
    """Return the active LangGraph checkpointer (PostgresSaver in prod, InMemorySaver in SQLite tests)."""
    global _pg_pool, _checkpointer
    with _lock:
        if _checkpointer is not None:
            return _checkpointer
        url = get_database_url()
        if is_postgres_url(url):
            try:
                # autocommit=True is required by PostgresSaver.setup() DDL/migrations.
                pool = ConnectionPool(
                    conninfo=_psycopg_url(url),
                    min_size=1,
                    max_size=10,
                    open=True,
                    kwargs={"autocommit": True, "prepare_threshold": 0},
                )
                saver = PostgresSaver(pool)
                saver.setup()
            except psycopg.OperationalError as exc:
                raise RuntimeError(
                    "Could not connect to PostgreSQL for checkpoints. Start it with: docker compose up -d"
                ) from exc
            _pg_pool = pool
            _checkpointer = saver
        else:
            _checkpointer = InMemorySaver()
        return _checkpointer


def init_database() -> None:
    """Create app tables and initialize the checkpointer schema if on PostgreSQL."""
    get_engine()
    if is_postgres_url(get_database_url()):
        get_checkpointer()


def delete_thread_checkpoints(thread_id: str) -> None:
    """Remove persisted LangGraph checkpoints for one conversation thread."""
    saver = get_checkpointer()
    if hasattr(saver, "delete_thread"):
        saver.delete_thread(thread_id)


def close_database() -> None:
    """Close PostgreSQL pools and dispose the SQLAlchemy engine cleanly."""
    global _engine, _session_factory, _is_sqlite_memory, _pg_pool, _checkpointer
    with _lock:
        if _pg_pool is not None:
            _pg_pool.close()
            _pg_pool = None
        _checkpointer = None
        if _engine is not None:
            _engine.dispose()
            _engine = None
        _session_factory = None
        _is_sqlite_memory = False


class TableView(Mapping):
    """Read/clear dict-like view over a table for inspection and test resets.

    Tools write directly through explicit `get_session()` transactions; this
    wrapper keeps existing `TICKETS` / `BOOKINGS` inspection and `.clear()` working.
    """

    def __init__(self, model: type[Base], pk_field: str):
        self._model = model
        self._pk_field = pk_field

    def __getitem__(self, key: str) -> dict[str, Any]:
        with get_session() as db:
            row = db.get(self._model, key)
            if row is None:
                raise KeyError(key)
            return row.to_dict()

    def __iter__(self):
        pk_col = getattr(self._model, self._pk_field)
        with get_session() as db:
            keys = db.scalars(select(pk_col)).all()
        return iter(keys)

    def __len__(self) -> int:
        with get_session() as db:
            return int(db.scalar(select(func.count()).select_from(self._model)) or 0)

    def clear(self) -> None:
        with get_session() as db:
            db.execute(delete(self._model))
            db.commit()
