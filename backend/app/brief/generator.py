"""Generates the daily brief: today's calendar events + important/unread emails, summarized by
the LLM. Email importance is scored with a free heuristic (no labeled training data needed) -
see _score_email_importance - rather than another LLM call per message, which would be slow and
expensive for little benefit over simple metadata signals.
"""
from __future__ import annotations

import datetime as dt
import logging
import re

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import settings
from app.db import connection
from app.llm.message_utils import extract_text
from app.memory.memory_file import read_memory, rewrite_memory
from app.services.calendar_service import CalendarService
from app.services.gmail_service import GmailService

logger = logging.getLogger(__name__)

URGENCY_KEYWORDS = {
    "urgent", "asap", "action required", "deadline", "today", "reminder", "important",
}
TOP_EMAILS_LIMIT = 7
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def _score_email_importance(msg: dict, vip_senders: list[str], todays_contacts: set[str]) -> int:
    """+3 VIP sender or shares one of today's events; +2 Gmail-flagged important/starred;
    +1 urgency keyword in subject; -1 looks like bulk/automated mail. All signals come free
    from metadata already on hand - no extra API calls, no training data."""
    score = 0
    sender = msg.get("from", "").lower()
    subject = msg.get("subject", "").lower()
    labels = set(msg.get("label_ids", []))

    match = _EMAIL_RE.search(sender)
    sender_email = match.group(0) if match else sender

    if any(v and v in sender for v in vip_senders) or sender_email in todays_contacts:
        score += 3
    if "IMPORTANT" in labels or "STARRED" in labels:
        score += 2
    if any(kw in subject for kw in URGENCY_KEYWORDS):
        score += 1
    if "noreply" in sender or "no-reply" in sender or "notifications@" in sender:
        score -= 1

    return score


def _collect_todays_contacts(events: list[dict]) -> set[str]:
    contacts: set[str] = set()
    for e in events:
        for attendee in e.get("attendees", []) or []:
            if attendee.get("email"):
                contacts.add(attendee["email"].lower())
        organizer_email = e.get("organizer", {}).get("email")
        if organizer_email:
            contacts.add(organizer_email.lower())
    return contacts


def _merge_into_memory(model: BaseChatModel, events: list[dict], top_emails: list[dict]) -> None:
    """One LLM call: hand the model its own current memory.md plus today's new Calendar/Gmail
    data, and ask it to return the full updated file. Replaces a separate per-item extraction +
    dedup algorithm with a single pass where the model does the merging itself, using the
    existing file as its own context for what's already known - the same principle as the
    `remember` tool (app/llm/tools.py), just applied to a batch of Gmail/Calendar data instead
    of one chat turn."""
    if not events and not top_emails:
        logger.info("Memory merge skipped: no events or flagged emails today.")
        return

    existing_memory = read_memory()
    event_lines = [f"- {e.get('summary', '(no title)')}" for e in events]
    email_lines = [
        f"- From {m['from']}: \"{m['subject']}\" - {m['body'][:500]}" for m in top_emails
    ]

    prompt = (
        "Below is the assistant's current long-term memory file, followed by today's new "
        "calendar events and emails. Return the FULL updated memory file content (Markdown, "
        "keep the '# Assistant Memory' header), adding any new durable facts worth keeping "
        "(preferences, contacts, recurring commitments, important deadlines), updating anything "
        "the new data contradicts, and leaving everything else unchanged. Skip anything trivial. "
        "If nothing here is worth adding, return the current memory file unchanged.\n\n"
        f"--- Current memory ---\n{existing_memory or '(empty)'}\n\n"
        f"--- Today's calendar events ---\n{chr(10).join(event_lines) or '(none)'}\n\n"
        f"--- Today's flagged emails ---\n{chr(10).join(email_lines) or '(none)'}\n"
    )
    updated = extract_text(model.invoke(prompt)).strip()
    if updated:
        rewrite_memory(updated)


def _summarize_with_llm(
    model: BaseChatModel, events: list[dict], top_emails: list[dict], remaining_count: int
) -> str:
    event_lines = [
        f"- {e.get('summary', '(no title)')} at "
        f"{e.get('start', {}).get('dateTime', e.get('start', {}).get('date', ''))} "
        f"(location: {e.get('location') or 'n/a'})"
        for e in events
    ]
    email_lines = [
        f"- From {m['from']}: \"{m['subject']}\" - {m['snippet']}" for m in top_emails
    ]
    remaining_note = f", +{remaining_count} other unread not shown" if remaining_count else ""

    prompt = (
        "Write a concise executive morning brief from the data below. Structure: today's key "
        "meetings in chronological order, then flagged emails needing attention. Markdown "
        "bullet points, no preamble, no sign-off.\n\n"
        f"Today's calendar events ({len(events)} total):\n"
        + ("\n".join(event_lines) or "(none)")
        + f"\n\nFlagged emails ({len(top_emails)} shown{remaining_note}):\n"
        + ("\n".join(email_lines) or "(none)")
    )
    return extract_text(model.invoke(prompt))


def generate_daily_brief(
    model: BaseChatModel,
    calendar_service: CalendarService,
    gmail_service: GmailService,
) -> dict:
    today = dt.date.today()
    logger.info("Generating daily brief for %s.", today.isoformat())
    day_start = dt.datetime.combine(today, dt.time.min).astimezone()
    day_end = dt.datetime.combine(today, dt.time.max).astimezone()

    events = calendar_service.list_events(day_start.isoformat(), day_end.isoformat())
    todays_contacts = _collect_todays_contacts(events)

    refs = gmail_service.search_messages("is:unread newer_than:1d", max_results=30)
    emails = [gmail_service.get_message(r["id"]) for r in refs]
    logger.info("Pulled %d event(s) and %d unread email(s).", len(events), len(emails))

    scored = sorted(
        ((_score_email_importance(m, settings.vip_sender_list, todays_contacts), m) for m in emails),
        key=lambda pair: pair[0],
        reverse=True,
    )
    top_emails = [m for _, m in scored[:TOP_EMAILS_LIMIT]]
    remaining_count = max(0, len(emails) - len(top_emails))

    content_markdown = _summarize_with_llm(model, events, top_emails, remaining_count)
    generated_at = dt.datetime.now().astimezone().isoformat()

    _merge_into_memory(model, events, top_emails)

    with connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO daily_briefs "
            "(date, content_markdown, generated_at, event_count, email_count) "
            "VALUES (?, ?, ?, ?, ?)",
            (today.isoformat(), content_markdown, generated_at, len(events), len(emails)),
        )
    logger.info("Daily brief for %s stored.", today.isoformat())

    return {
        "date": today.isoformat(),
        "content_markdown": content_markdown,
        "generated_at": generated_at,
        "event_count": len(events),
        "email_count": len(emails),
    }
