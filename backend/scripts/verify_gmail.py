"""Milestone 1 smoke test: list the 5 most recent messages with parsed headers. Run after
run_oauth_flow.py:

    python backend/scripts/verify_gmail.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth.google_oauth import get_credentials  # noqa: E402
from app.config import settings  # noqa: E402
from app.services.gmail_service import GmailService  # noqa: E402


def main() -> None:
    creds = get_credentials(settings.google_token_path, settings.google_client_secret_path)
    svc = GmailService(creds)

    print("5 most recent messages:")
    refs = svc.list_messages(max_results=5)
    if not refs:
        print("  (none)")
    for ref in refs:
        msg = svc.get_message(ref["id"])
        print(f"  - [{msg['date']}] {msg['from']} -> {msg['subject']!r}")


if __name__ == "__main__":
    main()
