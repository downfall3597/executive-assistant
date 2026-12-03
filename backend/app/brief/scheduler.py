"""Daily 9:00 AM brief job, started from FastAPI's lifespan (see app/main.py).

Two paths both call the same generate_daily_brief():
  - a cron trigger firing at 09:00 every day (misfire_grace_time means a brief run missed by a
    bit - e.g. the process was busy - still fires late instead of being silently skipped).
  - a one-time "catch-up" check, run once at process startup: if today's brief doesn't exist
    yet, generate it immediately. Without this, a local app that wasn't running at exactly 9am
    (laptop closed overnight) would show no brief all day until the next 9am - not what you want
    from "whenever the user next opens the frontend."

The catch-up call is synchronous and runs inline during startup (blocking it briefly on real
Calendar/Gmail/LLM calls) - acceptable for a local single-user app where startup happening a few
seconds later is a non-issue; a multi-user production service would defer this to a background
task instead so it never blocks the server from accepting requests.
"""
from __future__ import annotations

import datetime as dt
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from langchain_core.language_models.chat_models import BaseChatModel

from app.brief.generator import generate_daily_brief
from app.db import connection
from app.services.calendar_service import CalendarService
from app.services.gmail_service import GmailService

logger = logging.getLogger(__name__)


def _run_brief_job(
    model: BaseChatModel, calendar_service: CalendarService, gmail_service: GmailService
) -> None:
    try:
        result = generate_daily_brief(model, calendar_service, gmail_service)
        logger.info(
            "Daily brief generated for %s (%d events, %d emails)",
            result["date"], result["event_count"], result["email_count"],
        )
    except Exception:
        logger.exception("Daily brief generation failed")


def start_scheduler(
    model: BaseChatModel, calendar_service: CalendarService, gmail_service: GmailService
) -> AsyncIOScheduler:
    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        _run_brief_job,
        CronTrigger(hour=9, minute=0),
        args=[model, calendar_service, gmail_service],
        id="daily_brief",
        misfire_grace_time=3600,
    )
    scheduler.start()

    today = dt.date.today().isoformat()
    with connection() as conn:
        already_have_todays_brief = (
            conn.execute("SELECT 1 FROM daily_briefs WHERE date = ?", (today,)).fetchone()
            is not None
        )
    if not already_have_todays_brief:
        _run_brief_job(model, calendar_service, gmail_service)

    return scheduler
