from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from config import DATABASE_URL


class Base(DeclarativeBase):
    pass


DB_URL = DATABASE_URL or "sqlite:///./study_companion.db"

# Removed {"connect_timeout": 5} because asyncpg doesn't accept it this way
engine = create_engine(
    DB_URL,
    connect_args=(
        {"check_same_thread": False}
        if DB_URL.startswith("sqlite")
        else {}
    ),
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def create_db_and_tables() -> None:
    import app.models

    Base.metadata.create_all(bind=engine)