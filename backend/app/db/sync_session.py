"""Synchronous session for CPU-bound work run from API handlers in a threadpool."""

from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings


@lru_cache
def _factory():
    url = settings.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    return sessionmaker(bind=create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5))


@contextmanager
def sync_session():
    session = _factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
