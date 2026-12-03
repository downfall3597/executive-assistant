"""Pydantic request/response schemas for the HTTP API."""
from __future__ import annotations

from pydantic import BaseModel


class ChatRequest(BaseModel):
    message: str
    conversation_id: str = "default"


class ChatResponse(BaseModel):
    reply: str
    conversation_id: str


class HealthResponse(BaseModel):
    status: str
    google_auth: str  # "connected" | "needs_auth"


class BriefResponse(BaseModel):
    status: str  # "ready" | "not_ready"
    content_markdown: str | None = None
    generated_at: str | None = None
    event_count: int | None = None
    email_count: int | None = None
