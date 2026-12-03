"""Long-term memory as a single plain Markdown file, not a database.

Deliberately the simplest possible design: one human-readable file (data/memory.md) holding
whatever the assistant has decided is worth remembering. There's no search/retrieval index at
all - the whole file is read and included in the system prompt on every turn (see
app/llm/agent.py), so the model always sees everything it has written down so far and decides
for itself, using that context, whether something is new enough to write down via the `remember`
tool (app/llm/tools.py). This sidesteps the FTS5-vs-vector-DB retrieval question entirely:
there's no retrieval step to defend, just "show the model what it already knows."

Trade-off, spelled out rather than hidden: this doesn't scale forever. If memory.md grows large
enough that dumping its full content into every prompt becomes expensive, or starts diluting
the model's attention, that's the point to introduce an actual retrieval step (keyword or
embeddings-based) instead of reading the whole file. For a single-user local demo, that point is
far off - and the file is human-readable, so you can just open it and see exactly what the
assistant currently "knows."
"""
from __future__ import annotations

import datetime as dt
import logging

from app.config import settings

logger = logging.getLogger(__name__)

MEMORY_PATH = settings.db_path.parent / "memory.md"

_HEADER = (
    "# Assistant Memory\n\n"
    "Durable facts the assistant has decided are worth remembering across conversations.\n\n"
)


def read_memory() -> str:
    """Returns the full current memory content, or "" if nothing's been saved yet."""
    if not MEMORY_PATH.exists():
        return ""
    return MEMORY_PATH.read_text(encoding="utf-8").strip()


def append_memory_note(note: str) -> None:
    """Appends one new, timestamped bullet. Used by the `remember` tool - the agent calls this
    itself, mid-conversation, when it decides something is worth keeping. No dedup check here
    by design: the model already sees the full current file in its system prompt before deciding
    to call this, so it has the context needed to judge for itself whether something's already
    covered - simpler than a separate automated dedup pass, at the cost of relying on the
    model's judgment rather than enforcing it in code."""
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MEMORY_PATH.exists():
        MEMORY_PATH.write_text(_HEADER, encoding="utf-8")

    timestamp = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    with MEMORY_PATH.open("a", encoding="utf-8") as f:
        f.write(f"- [{timestamp}] {note.strip()}\n")
    logger.info("Memory note added: %s", note.strip())


def rewrite_memory(new_content: str) -> None:
    """Replaces the whole file - used by the daily brief job, which asks the LLM to return a
    freshly merged version of memory.md (existing content + today's new Calendar/Gmail data) in
    one call, rather than running a separate extraction+dedup algorithm per item."""
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEMORY_PATH.write_text(new_content.strip() + "\n", encoding="utf-8")
    logger.info("Memory file rewritten by daily brief merge (%d chars).", len(new_content))
