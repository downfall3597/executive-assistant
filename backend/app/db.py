"""SQLite connection + schema setup.

This file owns the schema for the app's *own* persistent state: long-term memory facts
(memory_facts/memory_fts), a de-dup guard for ingestion (ingested_sources), and the daily brief
cache (daily_briefs, wired up in Milestone 5). It intentionally does NOT own the LangGraph
checkpointer's tables - SqliteSaver manages those itself, in the same physical .db file
(SQLite handles multiple independent connections/tables in one file fine), but through its own
connection and its own internal schema. Keeping them separate avoids two parts of the app
fighting over one schema definition.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,                  -- 'gmail' | 'calendar' | 'chat'
    source_ref TEXT,                       -- message/event id; NULL for pure chat-derived facts
    text TEXT NOT NULL,
    entities TEXT NOT NULL DEFAULT '[]',   -- JSON array of normalized strings
    importance INTEGER NOT NULL DEFAULT 3, -- 1 (trivial) .. 5 (critical)
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    superseded_by INTEGER REFERENCES memory_facts(id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    text, entities, content='memory_facts', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS memory_facts_ai AFTER INSERT ON memory_facts BEGIN
    INSERT INTO memory_fts(rowid, text, entities) VALUES (new.id, new.text, new.entities);
END;

CREATE TRIGGER IF NOT EXISTS memory_facts_ad AFTER DELETE ON memory_facts BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, text, entities)
    VALUES ('delete', old.id, old.text, old.entities);
END;

CREATE TRIGGER IF NOT EXISTS memory_facts_au AFTER UPDATE ON memory_facts BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, text, entities)
    VALUES ('delete', old.id, old.text, old.entities);
    INSERT INTO memory_fts(rowid, text, entities) VALUES (new.id, new.text, new.entities);
END;

-- Guards against re-extracting the same Gmail/Calendar item on every brief run, even on days
-- where extraction found nothing worth keeping (so memory_facts alone can't tell us "already
-- looked at this").
CREATE TABLE IF NOT EXISTS ingested_sources (
    source TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (source, source_ref)
);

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
