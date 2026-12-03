"""FTS5 keyword retrieval of relevant facts for a given chat message.

No embeddings/vector DB here by design - at this app's scale (one user, low hundreds/thousands
of facts over its lifetime), keyword/stem matching on short factual statements is a good fit, and
avoids an embeddings API cost+latency on every message plus an extra service to run locally. See
the plan doc for the full tradeoff; this is flagged as the natural v2 upgrade if it's ever needed.
"""
from __future__ import annotations

import re
import sqlite3

from app.memory.fts_utils import fts_quote
from app.memory.store import MemoryFact

_WORD_RE = re.compile(r"[A-Za-z0-9_@.]+")

# A tiny stopword list - without this, a common word like "the" appearing in an unrelated fact
# can outrank/pollute results for queries that happen to contain it too (len > 2 alone isn't a
# strong enough filter). Not meant to be exhaustive, just enough to cut the obvious noise.
_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "with", "that", "this", "when", "what",
    "how", "did", "does", "has", "have", "had", "about", "from", "into", "than", "then",
    "they", "them", "their", "you", "your", "can", "will", "would", "should", "could",
}


def _tokenize(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS]


def retrieve_context(conn: sqlite3.Connection, query_text: str, limit: int = 8) -> list[MemoryFact]:
    tokens = _tokenize(query_text)
    if not tokens:
        return []
    match_query = " OR ".join(fts_quote(t) for t in tokens)
    rows = conn.execute(
        "SELECT mf.* FROM memory_fts f JOIN memory_facts mf ON mf.id = f.rowid "
        "WHERE f.text MATCH ? AND mf.superseded_by IS NULL "
        "ORDER BY mf.importance DESC, rank LIMIT ?",
        (match_query, limit),
    ).fetchall()
    return [MemoryFact.from_row(r) for r in rows]


def format_context_for_prompt(facts: list[MemoryFact]) -> str:
    if not facts:
        return ""
    return "\n".join(f"- {f.text}" for f in facts)
