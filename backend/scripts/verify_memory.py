"""Milestone 3 smoke test: feeds synthetic text through extraction + merge (including one
intentional contradiction), then inspects the resulting memory_facts and FTS5 retrieval.
Uses a throwaway temp database, not the app's real data/assistant.db. Needs GEMINI_API_KEY (it
makes real LLM calls for extraction + merge decisions).

    python backend/scripts/verify_memory.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import connection  # noqa: E402
from app.llm.model_factory import get_chat_model  # noqa: E402
from app.memory.extraction import extract_facts  # noqa: E402
from app.memory.merge import merge_fact  # noqa: E402
from app.memory.retrieval import format_context_for_prompt, retrieve_context  # noqa: E402
from app.memory.store import get_fact, list_active_facts  # noqa: E402

SOURCE_TEXTS = [
    ("chat", "t1", "My interview with Mindtickle is on Friday Dec 4 at 5pm IST over Google Meet."),
    ("chat", "t2", "Actually, the Mindtickle interview got rescheduled to Monday Dec 8 at 11am IST."),
    ("chat", "t3", "I prefer my calendar invites to include a Google Meet link, not Zoom."),
    ("chat", "t4", "Thanks, sounds good!"),  # should yield ~0 facts - just chit-chat
]


def main() -> None:
    model = get_chat_model()

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "verify_memory.db"
        with connection(db_path) as conn:
            print("Extraction + merge:")
            for source, ref, text in SOURCE_TEXTS:
                candidates = extract_facts(model, text)
                print(f"\n  [{ref}] {text!r}")
                if not candidates:
                    print("    -> no facts extracted")
                for c in candidates:
                    fact_id = merge_fact(conn, model, c, source=source, source_ref=ref)
                    stored = get_fact(conn, fact_id)
                    status = "superseded-old" if stored.superseded_by else "active"
                    print(f"    -> fact #{fact_id} ({status}, importance={c.importance}): {c.text!r}")

            print("\nActive facts after all turns (superseded ones excluded):")
            for f in list_active_facts(conn):
                print(f"  #{f.id} [{f.source}] {f.text!r} (importance={f.importance})")

            print("\nRetrieval test - query 'when is the Mindtickle interview':")
            results = retrieve_context(conn, "when is the Mindtickle interview")
            print(format_context_for_prompt(results) or "  (nothing matched)")

            print("\nRetrieval test - query 'what calendar invite format do I like':")
            results = retrieve_context(conn, "what calendar invite format do I like")
            print(format_context_for_prompt(results) or "  (nothing matched)")


if __name__ == "__main__":
    main()
