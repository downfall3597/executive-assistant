"""SQLite connection + schema setup.

This file owns the schema for the app's *own* persistent state - as of this version, just the
daily brief cache (daily_briefs). Long-term memory moved to a plain Markdown file
(app/memory/memory_file.py) rather than a database table - see that module's docstring for why.

This intentionally does NOT own the LangGraph checkpointer's tables - SqliteSaver manages those
itself, in the same physical .db file (SQLite handles multiple independent connections/tables in
one file fine), but through its own connection and its own internal schema. Keeping them
separate avoids two parts of the app fighting over one schema definition.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_briefs (
    date TEXT PRIMARY KEY,              -- 'YYYY-MM-DD'
    content_markdown TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    event_count INTEGER NOT NULL,
    email_count INTEGER NOT NULL
);
"""


def get_connection(path: Path | None = None) -> sqlite3.Connection:
    db_path = path or settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def connection(path: Path | None = None):
    """`with connection() as conn: ...` - commits on success, always closes."""
    conn = get_connection(path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
