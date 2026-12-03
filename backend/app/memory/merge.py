"""Bounded (not O(n^2)) dedup/merge of newly extracted candidate facts against existing memory.

For each candidate fact:
  1. FTS5-query at most MAX_CANDIDATES_TO_COMPARE existing *active* facts, matched by the
     candidate's own entities - this hits the FTS index, so cost is independent of how large
     memory has grown, not a full table scan.
  2. Cheap deterministic pass first: difflib.SequenceMatcher ratio against each match.
       > DUP_THRESHOLD   -> duplicate: discard candidate, just bump the existing row's updated_at.
       < NEW_THRESHOLD for all matches -> genuinely new: insert.
       otherwise (ambiguous) -> one batched LLM call decides duplicate / update / unrelated.
  3. On 'update', the new fact is inserted and the old one is soft-superseded (kept for
     history, excluded from retrieval via `superseded_by IS NULL`).

Total work per candidate: one FTS query + <=10 string comparisons, occasionally one LLM call.
"""
from __future__ import annotations

import difflib
import sqlite3
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from app.memory.extraction import CandidateFact
from app.memory.fts_utils import fts_quote
from app.memory.store import MemoryFact, insert_fact, supersede_fact, touch_fact

DUP_THRESHOLD = 0.8
NEW_THRESHOLD = 0.3
MAX_CANDIDATES_TO_COMPARE = 10


class MergeDecision(BaseModel):
    action: Literal["duplicate", "update", "unrelated"] = Field(
        description="'duplicate' if it just restates an existing fact, 'update' if it "
        "supersedes/contradicts one, 'unrelated' if it's genuinely new information."
    )
    matched_fact_index: int | None = Field(
        default=None,
        description="Index into the provided list of candidate matches, required if action "
        "is 'duplicate' or 'update'.",
    )


def _find_similar_facts(
    conn: sqlite3.Connection, entities: list[str], limit: int = MAX_CANDIDATES_TO_COMPARE
) -> list[MemoryFact]:
    terms = [fts_quote(e) for e in entities if e.strip()]
    if not terms:
        return []
    match_query = " OR ".join(terms)
    rows = conn.execute(
        "SELECT mf.* FROM memory_fts f JOIN memory_facts mf ON mf.id = f.rowid "
        "WHERE f.entities MATCH ? AND mf.superseded_by IS NULL "
        "ORDER BY rank LIMIT ?",
        (match_query, limit),
    ).fetchall()
    return [MemoryFact.from_row(r) for r in rows]


def _ask_llm_to_decide(
    model: BaseChatModel, candidate: CandidateFact, matches: list[MemoryFact]
) -> MergeDecision:
    structured_model = model.with_structured_output(MergeDecision)
    matches_text = "\n".join(f"[{i}] {m.text}" for i, m in enumerate(matches))
    prompt = (
        f"New fact: {candidate.text}\n\n"
        f"Existing facts it might relate to:\n{matches_text}\n\n"
        "Does the new fact just restate one of these ('duplicate'), supersede/contradict one "
        "('update'), or is it genuinely unrelated new information ('unrelated')? If "
        "'duplicate' or 'update', set matched_fact_index to that fact's [n]."
    )
    result = structured_model.invoke(prompt)
    if isinstance(result, MergeDecision):
        return result
    if isinstance(result, dict):
        return MergeDecision.model_validate(result)
    return MergeDecision(action="unrelated", matched_fact_index=None)


def merge_fact(
    conn: sqlite3.Connection,
    model: BaseChatModel,
    candidate: CandidateFact,
    source: str,
    source_ref: str | None,
) -> int:
    """Returns the id of the row that now represents this fact (new or touched-existing)."""
    matches = _find_similar_facts(conn, candidate.entities)

    if not matches:
        return insert_fact(
            conn, source, candidate.text, candidate.entities, candidate.importance, source_ref
        )

    scored = [(difflib.SequenceMatcher(None, candidate.text, m.text).ratio(), m) for m in matches]
    best_ratio, best_match = max(scored, key=lambda pair: pair[0])

    if best_ratio > DUP_THRESHOLD:
        touch_fact(conn, best_match.id)
        return best_match.id

    if all(ratio < NEW_THRESHOLD for ratio, _ in scored):
        return insert_fact(
            conn, source, candidate.text, candidate.entities, candidate.importance, source_ref
        )

    # Ambiguous band - ask the model once, batched against all current matches.
    decision = _ask_llm_to_decide(model, candidate, matches)

    if decision.action == "duplicate" and decision.matched_fact_index is not None:
        matched = matches[decision.matched_fact_index]
        touch_fact(conn, matched.id)
        return matched.id

    if decision.action == "update" and decision.matched_fact_index is not None:
        new_id = insert_fact(
            conn, source, candidate.text, candidate.entities, candidate.importance, source_ref
        )
        supersede_fact(conn, matches[decision.matched_fact_index].id, new_id)
        return new_id

    return insert_fact(
        conn, source, candidate.text, candidate.entities, candidate.importance, source_ref
    )
