"""Thin wrapper over the Google Calendar API giving the CRUD operations the agent's tools call."""
from __future__ import annotations

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


class CalendarServiceError(Exception):
    """Raised on any Calendar API failure. Caught by the tool layer and fed back to the LLM as
    text, so a bad tool call reports a clean error instead of crashing the agent loop."""


class CalendarService:
    def __init__(self, credentials: Credentials, calendar_id: str = "primary"):
        self._service = build("calendar", "v3", credentials=credentials)
        self._calendar_id = calendar_id

    def list_events(self, time_min: str, time_max: str, max_results: int = 50) -> list[dict]:
        """List events in [time_min, time_max). Both are ISO8601 datetimes."""
        try:
            events: list[dict] = []
            page_token = None
            while True:
                resp = (
                    self._service.events()
                    .list(
                        calendarId=self._calendar_id,
                        timeMin=time_min,
                        timeMax=time_max,
                        maxResults=max_results,
                        singleEvents=True,
                        orderBy="startTime",
                        pageToken=page_token,
                    )
                    .execute()
                )
                events.extend(resp.get("items", []))
                page_token = resp.get("nextPageToken")
                if not page_token or len(events) >= max_results:
                    break
            return events[:max_results]
        except HttpError as e:
            raise CalendarServiceError(f"Failed to list events: {e}") from e

    def get_event(self, event_id: str) -> dict:
        try:
            return (
                self._service.events()
                .get(calendarId=self._calendar_id, eventId=event_id)
                .execute()
            )
        except HttpError as e:
            raise CalendarServiceError(f"Failed to get event {event_id}: {e}") from e

    def create_event(
        self,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        location: str = "",
        attendees: list[str] | None = None,
        timezone: str | None = None,
    ) -> dict:
        body: dict = {
            "summary": summary,
            "description": description,
            "location": location,
            "start": {"dateTime": start_iso, **({"timeZone": timezone} if timezone else {})},
            "end": {"dateTime": end_iso, **({"timeZone": timezone} if timezone else {})},
        }
        if attendees:
            body["attendees"] = [{"email": a} for a in attendees]
        try:
            return (
                self._service.events()
                .insert(calendarId=self._calendar_id, body=body)
                .execute()
            )
        except HttpError as e:
            raise CalendarServiceError(f"Failed to create event: {e}") from e

    def update_event(self, event_id: str, updates: dict) -> dict:
        """Partial update (PATCH) - only fields present in `updates` are changed."""
        try:
            return (
                self._service.events()
                .patch(calendarId=self._calendar_id, eventId=event_id, body=updates)
                .execute()
            )
        except HttpError as e:
            raise CalendarServiceError(f"Failed to update event {event_id}: {e}") from e

    def delete_event(self, event_id: str) -> dict:
        try:
            self._service.events().delete(
                calendarId=self._calendar_id, eventId=event_id
            ).execute()
            return {"deleted": True, "event_id": event_id}
        except HttpError as e:
            raise CalendarServiceError(f"Failed to delete event {event_id}: {e}") from e
