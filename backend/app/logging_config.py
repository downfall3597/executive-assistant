"""Central logging setup.

Writes a human-readable log to data/app.log (rotated, so it can't grow unbounded) as well as
the console, so there's a durable record of what the assistant actually did - every tool call
(with arguments and result), every chat turn, every memory write, every daily brief run -
without needing to have been watching the terminal live when it happened. Call setup_logging()
once, as early as possible (main.py does this at module level, before the FastAPI app is even
constructed).
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from app.config import settings

LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"
LOG_PATH = settings.db_path.parent / "app.log"


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:
        return  # already configured - avoids duplicate handlers if called more than once

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    root.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = RotatingFileHandler(
        LOG_PATH, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # Known harmless warning on every googleapiclient call ("file_cache is only supported
    # with oauth2client<4.0.0") - not a real signal, just noise obscuring the actual log.
    logging.getLogger("googleapiclient.discovery_cache").setLevel(logging.ERROR)
