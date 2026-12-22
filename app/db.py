"""Database engine and session helpers."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


@lru_cache(maxsize=None)
def get_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_settings().database_url
    return create_engine(url, pool_pre_ping=True, future=True)


@lru_cache(maxsize=None)
def _session_factory(database_url: str) -> sessionmaker[Session]:
    return sessionmaker(
        bind=get_engine(database_url),
        class_=Session,
        expire_on_commit=False,
        autoflush=False,
    )


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a request-scoped SQLAlchemy session."""
    factory = _session_factory(get_settings().database_url)
    with factory() as session:
        yield session


@contextmanager
def session_scope() -> Iterator[Session]:
    """Context manager for scripts/workers that commit or roll back."""
    factory = _session_factory(get_settings().database_url)
    with factory() as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise


def clear_db_caches() -> None:
    """Reset cached engine/session factory (useful in tests)."""
    get_engine.cache_clear()
    _session_factory.cache_clear()
