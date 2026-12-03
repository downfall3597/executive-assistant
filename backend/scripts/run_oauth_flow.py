"""One-off interactive Google OAuth consent. Run this once from a terminal (needs a browser):

    python backend/scripts/run_oauth_flow.py

Opens a browser for you to log in and consent; saves the resulting token to
credentials/token.json. The running server only ever does a *silent* refresh of that token - if
it expires beyond refresh, rerun this script.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable

from app.auth.google_oauth import get_credentials  # noqa: E402
from app.config import settings  # noqa: E402


def main() -> None:
    creds = get_credentials(settings.google_token_path, settings.google_client_secret_path)
    print(f"OAuth success. Token saved to: {settings.google_token_path}")
    print(f"Scopes granted: {creds.scopes}")


if __name__ == "__main__":
    main()
