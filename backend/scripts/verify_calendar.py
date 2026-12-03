"""Milestone 1 smoke test: list today's real events, then a create -> read -> delete round trip
against a throwaway event. Run after run_oauth_flow.py:

    python backend/scripts/verify_calendar.py
"""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth.google_oauth import get_credentials  # noqa: E402
from app.config import settings  # noqa: E402
from app.services.calendar_service import CalendarService  # noqa: E402


def main() -> None:
    creds = get_credentials(settings.google_token_path, settings.google_client_secret_path)
    svc = CalendarService(creds)

    now = dt.datetime.now(dt.timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    day_end = now.replace(hour=23, minute=59, second=59, microsecond=0)

    print("Today's events:")
    events = svc.list_events(day_start.isoformat(), day_end.isoformat())
    if not events:
        print("  (none)")
    for e in events:
        start = e.get("start", {}).get("dateTime", e.get("start", {}).get("date"))
        print(f"  - {e.get('summary', '(no title)')} | {start}")

    print("\nCreate -> read -> delete round trip:")
    created = svc.create_event(
        summary="[assistant-verify] throwaway test event",
        start_iso=(now + dt.timedelta(hours=1)).isoformat(),
        end_iso=(now + dt.timedelta(hours=2)).isoformat(),
        description="Created by verify_calendar.py - safe to ignore, will self-delete.",
    )
    print(f"  created id={created['id']}")

    fetched = svc.get_event(created["id"])
    print(f"  fetched summary={fetched['summary']!r}")

    svc.delete_event(created["id"])
    print("  deleted OK")


if __name__ == "__main__":
    main()
