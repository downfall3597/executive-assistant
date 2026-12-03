"""Milestone 2 smoke test: a terminal chat loop against the LangGraph agent, no web server.

Run after run_oauth_flow.py and after setting GEMINI_API_KEY in backend/.env:

    python backend/scripts/chat_repl.py

Try, in the same session (proves multi-turn tool chaining via the SqliteSaver checkpointer):
  you> what's on my calendar today
  you> create a test event called "assistant demo" tomorrow at 2pm for 30 minutes
  you> actually move that to 3pm
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402

from app.auth.google_oauth import get_credentials  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import connection  # noqa: E402
from app.llm.agent import build_agent  # noqa: E402
from app.llm.message_utils import extract_text  # noqa: E402
from app.llm.model_factory import get_chat_model  # noqa: E402
from app.llm.tools import build_tools  # noqa: E402
from app.memory.extraction import extract_facts  # noqa: E402
from app.memory.merge import merge_fact  # noqa: E402
from app.memory.retrieval import format_context_for_prompt, retrieve_context  # noqa: E402
from app.services.calendar_service import CalendarService  # noqa: E402
from app.services.gmail_service import GmailService  # noqa: E402

THREAD_ID = "repl-session"


def make_get_memory_context():
    def get_memory_context(query_text: str) -> str:
        with connection() as conn:
            facts = retrieve_context(conn, query_text)
            return format_context_for_prompt(facts)

    return get_memory_context


def remember_turn(model, user_text: str, assistant_text: str) -> None:
    """Extraction + merge after every turn - what makes memory 'update with every interaction'
    rather than only on Gmail/Calendar ingestion. Synchronous here since this is a script; the
    FastAPI route runs the same call inside a BackgroundTasks job so it doesn't block the reply.
    """
    combined = f"User said: {user_text}\nAssistant replied: {assistant_text}"
    candidates = extract_facts(model, combined)
    if not candidates:
        return
    with connection() as conn:
        for candidate in candidates:
            merge_fact(conn, model, candidate, source="chat", source_ref=None)


def main() -> None:
    creds = get_credentials(settings.google_token_path, settings.google_client_secret_path)
    calendar_service = CalendarService(creds)
    gmail_service = GmailService(creds)
    tools = build_tools(calendar_service, gmail_service)
    model = get_chat_model()

    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(settings.db_path)) as checkpointer:
        agent = build_agent(model, tools, checkpointer, get_memory_context=make_get_memory_context())
        config = {"configurable": {"thread_id": THREAD_ID}}

        print("Executive assistant REPL. Type 'exit' or Ctrl+C to quit.\n")
        while True:
            try:
                user_text = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text or user_text.lower() in {"exit", "quit"}:
                break

            result = agent.invoke(
                {"messages": [HumanMessage(content=user_text)]}, config=config
            )
            reply = result["messages"][-1]
            reply_text = extract_text(reply)
            print(f"assistant> {reply_text}\n")

            remember_turn(model, user_text, reply_text)


if __name__ == "__main__":
    main()
