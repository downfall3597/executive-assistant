"""FastAPI app entrypoint.

`lifespan` is where the pieces that need to live for the whole process get set up once and torn
down cleanly: the Google credentials (loaded silently - this process never launches an
interactive browser consent, see app/auth/google_oauth.py), the LangGraph SqliteSaver
checkpointer (its context manager is entered at startup and exited at shutdown, not per-request),
and the compiled agent. Everything is stashed on `app.state` so route handlers can reach it.

Run with:  uvicorn app.main:app --reload --app-dir backend
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver

from app.api import routes_brief, routes_chat, routes_health
from app.auth.google_oauth import try_get_credentials_silent
from app.brief.scheduler import start_scheduler
from app.config import PROJECT_ROOT, settings
from app.llm.agent import build_agent
from app.llm.model_factory import get_chat_model
from app.llm.tools import build_tools
from app.logging_config import setup_logging
from app.services.calendar_service import CalendarService
from app.services.gmail_service import GmailService

setup_logging()  # as early as possible - before any other module logs anything
logger = logging.getLogger(__name__)

FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)

    creds = try_get_credentials_silent(settings.google_token_path)
    app.state.google_auth_ok = creds is not None
    logger.info(
        "Startup: Google auth %s", "connected" if app.state.google_auth_ok else "needs_auth"
    )

    # SqliteSaver.from_conn_string is a context manager, not a plain constructor - entered once
    # here for the whole app lifetime (not per-request) and exited on shutdown.
    checkpointer_cm = SqliteSaver.from_conn_string(str(settings.db_path))
    checkpointer = checkpointer_cm.__enter__()

    scheduler = None
    if creds is not None:
        calendar_service = CalendarService(creds)
        gmail_service = GmailService(creds)
        tools = build_tools(calendar_service, gmail_service)
        model = get_chat_model()
        app.state.model = model
        app.state.agent = build_agent(model, tools, checkpointer)
        scheduler = start_scheduler(model, calendar_service, gmail_service)
        logger.info("Startup: agent + daily brief scheduler ready.")
    else:
        app.state.model = None
        app.state.agent = None
        logger.warning("Startup: no agent built - Google auth incomplete.")

    try:
        yield
    finally:
        logger.info("Shutting down.")
        if scheduler is not None:
            scheduler.shutdown(wait=False)
        checkpointer_cm.__exit__(None, None, None)


app = FastAPI(title="Executive Assistant", lifespan=lifespan)


@app.middleware("http")
async def no_cache_for_frontend(request, call_next):
    """StaticFiles sets an ETag/Last-Modified but no Cache-Control - without one, browsers fall
    back to heuristic caching and can silently keep serving a stale index.html/app.js/style.css
    without even a conditional request to check. Harmless for a production app with versioned
    asset URLs, but actively confusing here: editing the frontend during development can leave a
    browser tab showing old behavior with no error, because it never re-fetched the file at all.
    Forcing no-cache on everything non-API makes "did I actually get the latest file" never a
    question worth debugging."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


# API routes registered before the static mount below, so /api/* is matched first.
app.include_router(routes_health.router)
app.include_router(routes_chat.router)
app.include_router(routes_brief.router)

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
