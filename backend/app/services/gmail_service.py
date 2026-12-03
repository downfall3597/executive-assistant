"""Thin wrapper over the Gmail API giving the CRUD operations the agent's tools call.

Note on "delete": this app exposes `trash_message` (reversible, covered by the gmail.modify
scope) as the default delete tool, not permanent deletion (which needs the much broader
https://mail.google.com/ scope). That's a deliberate v1 scope-minimization choice, not an
oversight - see google_oauth.py.
"""
from __future__ import annotations

import base64
from email.mime.text import MIMEText

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


class GmailServiceError(Exception):
    """Raised on any Gmail API failure. Caught by the tool layer and fed back to the LLM as
    text, so a bad tool call reports a clean error instead of crashing the agent loop."""


class GmailService:
    def __init__(self, credentials: Credentials):
        self._service = build("gmail", "v1", credentials=credentials)

    # ---- read ----

    def list_messages(
        self,
        query: str | None = None,
        label_ids: list[str] | None = None,
        max_results: int = 20,
    ) -> list[dict]:
        """Returns lightweight refs ({'id', 'threadId'}); call get_message() for full content."""
        try:
            resp = (
                self._service.users()
                .messages()
                .list(userId="me", q=query, labelIds=label_ids, maxResults=max_results)
                .execute()
            )
            return resp.get("messages", [])
        except HttpError as e:
            raise GmailServiceError(f"Failed to list messages: {e}") from e

    def search_messages(self, query: str, max_results: int = 20) -> list[dict]:
        """Search using Gmail's query syntax, e.g. 'is:unread newer_than:1d'."""
        return self.list_messages(query=query, max_results=max_results)

    def get_message(self, message_id: str) -> dict:
        try:
            raw = (
                self._service.users()
                .messages()
                .get(userId="me", id=message_id, format="full")
                .execute()
            )
        except HttpError as e:
            raise GmailServiceError(f"Failed to get message {message_id}: {e}") from e
        return self._parse_message(raw)

    def _parse_message(self, raw: dict) -> dict:
        payload = raw.get("payload", {})
        headers = {h["name"]: h["value"] for h in payload.get("headers", [])}
        return {
            "id": raw.get("id"),
            "thread_id": raw.get("threadId"),
            "label_ids": raw.get("labelIds", []),
            "snippet": raw.get("snippet", ""),
            "from": headers.get("From", ""),
            "to": headers.get("To", ""),
            "subject": headers.get("Subject", ""),
            "date": headers.get("Date", ""),
            "body": self._extract_plain_text_body(payload),
        }

    def _extract_plain_text_body(self, payload: dict) -> str:
        """Recursively walk MIME parts for the first text/plain body; best-effort for a demo."""
        if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
            data = payload["body"]["data"]
            return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
        for part in payload.get("parts", []) or []:
            text = self._extract_plain_text_body(part)
            if text:
                return text
        return ""

    # ---- write ----

    def send_message(
        self, to: str, subject: str, body: str, cc: str | None = None, bcc: str | None = None
    ) -> dict:
        message = MIMEText(body)
        message["to"] = to
        message["subject"] = subject
        if cc:
            message["cc"] = cc
        if bcc:
            message["bcc"] = bcc
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        try:
            return (
                self._service.users().messages().send(userId="me", body={"raw": raw}).execute()
            )
        except HttpError as e:
            raise GmailServiceError(f"Failed to send message: {e}") from e

    def create_draft(self, to: str, subject: str, body: str) -> dict:
        message = MIMEText(body)
        message["to"] = to
        message["subject"] = subject
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        try:
            return (
                self._service.users()
                .drafts()
                .create(userId="me", body={"message": {"raw": raw}})
                .execute()
            )
        except HttpError as e:
            raise GmailServiceError(f"Failed to create draft: {e}") from e

    def modify_labels(
        self,
        message_id: str,
        add_labels: list[str] | None = None,
        remove_labels: list[str] | None = None,
    ) -> dict:
        body = {"addLabelIds": add_labels or [], "removeLabelIds": remove_labels or []}
        try:
            return (
                self._service.users()
                .messages()
                .modify(userId="me", id=message_id, body=body)
                .execute()
            )
        except HttpError as e:
            raise GmailServiceError(f"Failed to modify labels on {message_id}: {e}") from e

    def archive_message(self, message_id: str) -> dict:
        return self.modify_labels(message_id, remove_labels=["INBOX"])

    def trash_message(self, message_id: str) -> dict:
        """Reversible delete - moves to Trash. See module docstring for why this (not permanent
        delete) is the default 'delete' operation exposed to the agent."""
        try:
            return self._service.users().messages().trash(userId="me", id=message_id).execute()
        except HttpError as e:
            raise GmailServiceError(f"Failed to trash message {message_id}: {e}") from e
