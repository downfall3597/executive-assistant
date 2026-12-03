"""The /api/brief/today endpoint. Reads whatever the Milestone 5 scheduler has (or hasn't yet)
written to the daily_briefs table - this route itself never generates anything, it just reports
status, so it works correctly (returning not_ready) even before M5 exists.
"""
from __future__ import annotations

import datetime as dt

from fastapi import APIRouter

from app.db import connection
from app.models import BriefResponse

router = APIRouter()


@router.get("/api/brief/today", response_model=BriefResponse)
def brief_today() -> BriefResponse:
    today = dt.date.today().isoformat()
    with connection() as conn:
        row = conn.execute("SELECT * FROM daily_briefs WHERE date = ?", (today,)).fetchone()

    if row is None:
        return BriefResponse(status="not_ready")

    return BriefResponse(
        status="ready",
        content_markdown=row["content_markdown"],
        generated_at=row["generated_at"],
        event_count=row["event_count"],
        email_count=row["email_count"],
    )
