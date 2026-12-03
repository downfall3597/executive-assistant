"""Google OAuth2 credential handling for a local/desktop app.

Two entry points, deliberately kept separate:

- `get_credentials()` — used by one-off terminal scripts. Will happily launch an interactive
  browser consent flow if there's no usable token yet.
- `try_get_credentials_silent()` — used by the running FastAPI server at startup. Never launches
  a browser (there may be no TTY/display); only loads an existing token and silently refreshes it.
  If that's not possible, the server surfaces `needs_auth` via /api/health instead of crashing.
"""
from __future__ import annotations

from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

# One combined consent flow covers both APIs used by this app.
# - calendar.events: full CRUD on events (not calendar management itself).
# - gmail.modify: read/search/send/draft/label/trash. Deliberately does NOT include the broader
#   https://mail.google.com/ scope needed for permanent delete - "delete" in this app means
#   move-to-trash (reversible), which gmail.modify already covers.
SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/gmail.modify",
]


def get_credentials(
    token_path: Path,
    client_secret_path: Path,
    scopes: list[str] = SCOPES,
) -> Credentials:
    """Load, refresh, or interactively obtain credentials. Safe to call from a terminal script."""
    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not client_secret_path.exists():
                raise FileNotFoundError(
                    f"Google OAuth client secret not found at {client_secret_path}.\n"
                    "In Google Cloud Console: APIs & Services -> Credentials -> Create "
                    "Credentials -> OAuth client ID -> Application type 'Desktop app'. "
                    f"Download the JSON and save it to {client_secret_path}, then rerun this."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), scopes)
            creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json())

    return creds


def try_get_credentials_silent(
    token_path: Path,
    scopes: list[str] = SCOPES,
) -> Credentials | None:
    """Load + silently refresh only. Returns None if interactive consent would be required -
    and also None, rather than raising, if the token file is unreadable or the refresh call
    itself fails (e.g. a revoked/dead refresh token, exactly what happens after ~7 days in
    OAuth consent screen "Testing" status). This is called from the server's startup path
    (see app/main.py's lifespan) with no try/except around it - without the guard here, a dead
    token would crash the whole app at startup instead of degrading to the intended
    `needs_auth` state that /api/health is supposed to report."""
    if not token_path.exists():
        return None
    try:
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            token_path.write_text(creds.to_json())
    except Exception:
        return None
    return creds if creds and creds.valid else None
