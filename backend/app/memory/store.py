"""memory_facts CRUD. FTS5 sync is automatic via triggers in app/db.py's schema - nothing here
touches memory_fts directly.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import dataclass


@dataclass
class MemoryFact:
    id: int
    source: str
    source_ref: str | None
    text: str
    entities: list[str]
    importance: int
    created_at: str
    updated_at: str
    superseded_by: int | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "MemoryFact":
        return cls(
            id=row["id"],
            source=row["source"],
            source_ref=row["source_ref"],
            text=row["text"],
            entities=json.loads(row["entities"]),
            importance=row["importance"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            superseded_by=row["superseded_by"],
        )


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def insert_fact(
    conn: sqlite3.Connection,
    source: str,
    text: str,
    entities: list[str],
    importance: int = 3,
    source_ref: str | None = None,
) -> int:
    now = _now()
    cur = conn.execute(
        "INSERT INTO memory_facts (source, source_ref, text, entities, importance, "
        "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (source, source_ref, text, json.dumps(entities), importance, now, now),
    )
    return cur.lastrowid


def touch_fact(conn: sqlite3.Connection, fact_id: int) -> None:
    """Bump updated_at on a duplicate sighting, without creating a new row."""
    conn.execute("UPDATE memory_facts SET updated_at = ? WHERE id = ?", (_now(), fact_id))


def supersede_fact(conn: sqlite3.Connection, old_fact_id: int, new_fact_id: int) -> None:
    conn.execute(
        "UPDATE memory_facts SET superseded_by = ? WHERE id = ?", (new_fact_id, old_fact_id)
    )


def get_fact(conn: sqlite3.Connection, fact_id: int) -> MemoryFact | None:
    row = conn.execute("SELECT * FROM memory_facts WHERE id = ?", (fact_id,)).fetchone()
    return MemoryFact.from_row(row) if row else None


def list_active_facts(conn: sqlite3.Connection, limit: int = 200) -> list[MemoryFact]:
    rows = conn.execute(
        "SELECT * FROM memory_facts WHERE superseded_by IS NULL "
        "ORDER BY importance DESC, updated_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [MemoryFact.from_row(r) for r in rows]


def is_source_ingested(conn: sqlite3.Connection, source: str, source_ref: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM ingested_sources WHERE source = ? AND source_ref = ?",
        (source, source_ref),
    ).fetchone()
    return row is not None


def mark_source_ingested(conn: sqlite3.Connection, source: str, source_ref: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO ingested_sources (source, source_ref, ingested_at) "
        "VALUES (?, ?, ?)",
        (source, source_ref, _now()),
    )
