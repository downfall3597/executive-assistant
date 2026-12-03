"""Generates the daily brief: today's calendar events + important/unread emails, summarized by
the LLM. Email importance is scored with a free heuristic (no labeled training data needed) -
see _score_email_importance - rather than another LLM call per message, which would be slow and
expensive for little benefit over simple metadata signals.
"""
from __future__ import annotations

import datetime as dt
import re
import sqlite3

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import settings
from app.db import connection
from app.llm.message_utils import extract_text
from app.memory.extraction import extract_facts
from app.memory.merge import merge_fact
from app.memory.store import is_source_ingested, mark_source_ingested
from app.services.calendar_service import CalendarService
from app.services.gmail_service import GmailService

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


def _ingest_for_memory(
    conn: sqlite3.Connection, model: BaseChatModel, source: str, items: list[dict], text_fn
) -> None:
    """Extraction + merge over today's pulled data, skipping anything already ingested on a
    prior day's brief run (even if that prior run found zero facts in it) - keeps this bounded
    to genuinely new items instead of re-spending LLM calls on the same email every morning."""
    for item in items:
        ref = item.get("id")
        if not ref or is_source_ingested(conn, source, ref):
            continue
        for candidate in extract_facts(model, text_fn(item)):
            merge_fact(conn, model, candidate, source=source, source_ref=ref)
        mark_source_ingested(conn, source, ref)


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
    day_start = dt.datetime.combine(today, dt.time.min).astimezone()
    day_end = dt.datetime.combine(today, dt.time.max).astimezone()

    events = calendar_service.list_events(day_start.isoformat(), day_end.isoformat())
    todays_contacts = _collect_todays_contacts(events)

    refs = gmail_service.search_messages("is:unread newer_than:1d", max_results=30)
    emails = [gmail_service.get_message(r["id"]) for r in refs]

    scored = sorted(
        ((_score_email_importance(m, settings.vip_sender_list, todays_contacts), m) for m in emails),
        key=lambda pair: pair[0],
        reverse=True,
    )
    top_emails = [m for _, m in scored[:TOP_EMAILS_LIMIT]]
    remaining_count = max(0, len(emails) - len(top_emails))

    content_markdown = _summarize_with_llm(model, events, top_emails, remaining_count)
    generated_at = dt.datetime.now().astimezone().isoformat()

    with connection() as conn:
        _ingest_for_memory(conn, model, "calendar", events, lambda e: e.get("summary", ""))
        _ingest_for_memory(
            conn, model, "gmail", top_emails,
            lambda m: f"Subject: {m['subject']}\n{m['body'][:2000]}",
        )
        conn.execute(
            "INSERT OR REPLACE INTO daily_briefs "
            "(date, content_markdown, generated_at, event_count, email_count) "
            "VALUES (?, ?, ?, ?, ?)",
            (today.isoformat(), content_markdown, generated_at, len(events), len(emails)),
        )

    return {
        "date": today.isoformat(),
        "content_markdown": content_markdown,
        "generated_at": generated_at,
        "event_count": len(events),
        "email_count": len(emails),
    }
