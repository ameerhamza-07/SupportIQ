"""Lazy PostgreSQL engine and short-lived SQLAlchemy sessions."""
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import URL, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_database_url(
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> URL:
    values = dotenv_values(
        PROJECT_ROOT / ".env" if env_file is None else env_file,
        interpolate=False,
    )
    env = os.environ if environ is None else environ

    def get(name, default=""):
        return env.get(name, values.get(name) or default)

    username = get("SUPPORTIQ_DB_USER", "supportiq_app")
    password = get("SUPPORTIQ_DB_PASSWORD")
    database = get("SUPPORTIQ_DB_NAME", "supportiq")
    host = get("SUPPORTIQ_DB_HOST", "127.0.0.1")
    try:
        port = int(get("SUPPORTIQ_DB_PORT", "5432"))
    except ValueError:
        raise ValueError("Database port must be an integer.") from None
    if not 1 <= port <= 65535:
        raise ValueError("Database port must be between 1 and 65535.")
    if not username or not password or not database or not host:
        raise ValueError("Database credentials or connection settings are missing.")
    # URL.create accepts raw passwords safely, including @, : and /.
    return URL.create("postgresql+psycopg", username=username, password=password,
                      host=host, port=port, database=database)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_engine(
        load_database_url(),
        pool_pre_ping=True,
        pool_size=3,
        max_overflow=2,
        pool_timeout=10,
        connect_args={"connect_timeout": 5},
        echo=False,
        hide_parameters=True,
    )


def make_session_factory(engine: Engine):
    return sessionmaker(bind=engine, autoflush=True, expire_on_commit=False)


@lru_cache(maxsize=1)
def get_session_factory():
    return make_session_factory(get_engine())


def get_db_session():
    """Future FastAPI dependency: caller owns the transaction."""
    with get_session_factory()() as session:
        yield session
