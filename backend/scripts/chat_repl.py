"""Milestone 2 smoke test: a terminal chat loop against the LangGraph agent, no web server.

Run after run_oauth_flow.py and after setting GEMINI_API_KEY in backend/.env:

    python backend/scripts/chat_repl.py

Try, in the same session (proves multi-turn tool chaining via the SqliteSaver checkpointer):
  you> what's on my calendar today
  you> create a test event called "assistant demo" tomorrow at 2pm for 30 minutes
  you> actually move that to 3pm

And to see memory in action (the agent decides itself whether to call the `remember` tool):
  you> remember that I prefer afternoon meetings over morning ones
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402

from app.auth.google_oauth import get_credentials  # noqa: E402
from app.config import settings  # noqa: E402
from app.llm.agent import build_agent  # noqa: E402
from app.llm.message_utils import extract_text  # noqa: E402
from app.llm.model_factory import get_chat_model  # noqa: E402
from app.llm.tools import build_tools  # noqa: E402
from app.services.calendar_service import CalendarService  # noqa: E402
from app.services.gmail_service import GmailService  # noqa: E402

THREAD_ID = "repl-session"


def main() -> None:
    creds = get_credentials(settings.google_token_path, settings.google_client_secret_path)
    calendar_service = CalendarService(creds)
    gmail_service = GmailService(creds)
    tools = build_tools(calendar_service, gmail_service)
    model = get_chat_model()

    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(settings.db_path)) as checkpointer:
        agent = build_agent(model, tools, checkpointer)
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
            print(f"assistant> {extract_text(reply)}\n")


if __name__ == "__main__":
    main()
