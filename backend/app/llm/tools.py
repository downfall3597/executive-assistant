"""LangChain @tool wrappers around the Calendar/Gmail service layer.

Each tool's JSON schema (what the model actually sees) is auto-derived by the @tool decorator
from the function's type hints + docstring - there are no hand-written JSON schemas to keep in
sync with the Python signatures.

Every tool catches the service layer's domain exceptions and returns {"error": "..."} instead of
raising - a failed tool call becomes text the model can react to (apologize, retry, ask the user),
rather than crashing the agent loop.
"""
from __future__ import annotations

from langchain_core.tools import tool

from app.memory.memory_file import append_memory_note
from app.services.calendar_service import CalendarService, CalendarServiceError
from app.services.gmail_service import GmailService, GmailServiceError


def build_tools(calendar_service: CalendarService, gmail_service: GmailService) -> list:
    """Returns the full tool list, closing over already-authenticated service instances."""

    @tool
    def list_events(time_min: str, time_max: str) -> dict:
        """List calendar events between time_min and time_max (both ISO8601 datetimes,
        e.g. '2026-12-03T00:00:00-08:00'). Returns events sorted by start time."""
        try:
            events = calendar_service.list_events(time_min, time_max)
        except CalendarServiceError as e:
            return {"error": str(e)}
        return {
            "events": [
                {
                    "id": e["id"],
                    "summary": e.get("summary", ""),
                    "start": e.get("start"),
                    "end": e.get("end"),
                    "location": e.get("location", ""),
                }
                for e in events
            ]
        }

    @tool
    def get_event(event_id: str) -> dict:
        """Get full details of a single calendar event by its id."""
        try:
            return calendar_service.get_event(event_id)
        except CalendarServiceError as e:
            return {"error": str(e)}

    @tool
    def create_event(
        summary: str, start_iso: str, end_iso: str, description: str = "", location: str = ""
    ) -> dict:
        """Create a new calendar event. start_iso/end_iso are ISO8601 datetimes
        (e.g. '2026-12-04T14:00:00-08:00')."""
        try:
            return calendar_service.create_event(
                summary, start_iso, end_iso, description, location
            )
        except CalendarServiceError as e:
            return {"error": str(e)}

    @tool
    def update_event(
        event_id: str, summary: str = "", start_iso: str = "", end_iso: str = ""
    ) -> dict:
        """Update an existing calendar event. Only pass the fields that should change."""
        updates: dict = {}
        if summary:
            updates["summary"] = summary
        if start_iso:
            updates["start"] = {"dateTime": start_iso}
        if end_iso:
            updates["end"] = {"dateTime": end_iso}
        try:
            return calendar_service.update_event(event_id, updates)
        except CalendarServiceError as e:
            return {"error": str(e)}

    @tool
    def delete_event(event_id: str) -> dict:
        """Delete a calendar event by id."""
        try:
            return calendar_service.delete_event(event_id)
        except CalendarServiceError as e:
            return {"error": str(e)}

    @tool
    def search_emails(query: str, max_results: int = 10) -> dict:
        """Search Gmail using Gmail's query syntax, e.g. 'is:unread newer_than:1d' or
        'from:someone@example.com'. Returns matching messages with headers + snippet; use
        get_email for the full plain-text body."""
        try:
            refs = gmail_service.search_messages(query, max_results=max_results)
            messages = [gmail_service.get_message(r["id"]) for r in refs]
        except GmailServiceError as e:
            return {"error": str(e)}
        return {
            "messages": [
                {
                    "id": m["id"],
                    "from": m["from"],
                    "subject": m["subject"],
                    "date": m["date"],
                    "snippet": m["snippet"],
                }
                for m in messages
            ]
        }

    @tool
    def get_email(message_id: str) -> dict:
        """Get the full content (headers + plain-text body) of a single email by id."""
        try:
            return gmail_service.get_message(message_id)
        except GmailServiceError as e:
            return {"error": str(e)}

    @tool
    def send_email(to: str, subject: str, body: str, cc: str = "", bcc: str = "") -> dict:
        """Send an email via Gmail."""
        try:
            return gmail_service.send_message(to, subject, body, cc=cc or None, bcc=bcc or None)
        except GmailServiceError as e:
            return {"error": str(e)}

    @tool
    def create_email_draft(to: str, subject: str, body: str) -> dict:
        """Create a Gmail draft without sending it."""
        try:
            return gmail_service.create_draft(to, subject, body)
        except GmailServiceError as e:
            return {"error": str(e)}

    @tool
    def archive_email(message_id: str) -> dict:
        """Archive an email: removes it from the inbox but keeps it (not a delete)."""
        try:
            return gmail_service.archive_message(message_id)
        except GmailServiceError as e:
            return {"error": str(e)}

    @tool
    def trash_email(message_id: str) -> dict:
        """Delete an email by moving it to Trash (reversible)."""
        try:
            return gmail_service.trash_message(message_id)
        except GmailServiceError as e:
            return {"error": str(e)}

    @tool
    def remember(note: str) -> dict:
        """Save a durable fact worth remembering across future conversations - e.g. a stated
        preference, a contact's details, a recurring commitment. Only call this for things
        actually worth keeping long-term, and check the memory already shown to you in the
        system prompt first so you don't save an obvious duplicate."""
        append_memory_note(note)
        return {"saved": True}

    return [
        list_events,
        get_event,
        create_event,
        update_event,
        delete_event,
        search_emails,
        get_email,
        remember,
        send_email,
        create_email_draft,
        archive_email,
        trash_email,
    ]
