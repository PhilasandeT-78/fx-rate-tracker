"""Database helpers for the Supabase (Postgres) connection."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from sqlalchemy import Engine, create_engine, text

SCHEMA_FILE = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"


def normalise_url(url: str) -> str:
    """Point SQLAlchemy at the psycopg (v3) driver whatever prefix Supabase gave us."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def get_engine(url: str | None = None) -> Engine:
    url = url or os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy .env.example to .env and add your Supabase connection string."
        )
    return create_engine(
        normalise_url(url),
        pool_pre_ping=True,
        # Supabase's transaction pooler (port 6543) doesn't support prepared statements.
        connect_args={"prepare_threshold": None},
    )


def init_schema(engine: Engine) -> None:
    """Create tables if they don't exist yet."""
    statements = [s.strip() for s in SCHEMA_FILE.read_text().split(";") if s.strip()]
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
