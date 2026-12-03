"""Central app configuration, loaded from environment variables / .env.

Everything downstream (OAuth, services, LLM, scheduler) reads settings from here rather than
touching os.environ directly, so there's one place to see what the app depends on.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config.py -> backend/ -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / "backend" / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Google OAuth
    google_client_secret_path: Path = PROJECT_ROOT / "credentials" / "client_secret.json"
    google_token_path: Path = PROJECT_ROOT / "credentials" / "token.json"

    # Storage
    db_path: Path = PROJECT_ROOT / "data" / "assistant.db"

    # Daily brief heuristic
    vip_senders: str = ""  # comma-separated email addresses

    # .env (see .env.example) sets these as relative paths like "./credentials/token.json".
    # A relative Path only resolves correctly if the process cwd happens to be the project root -
    # true for scripts run as `python backend/scripts/foo.py` from root, but NOT true when
    # uvicorn is launched from inside backend/ (as the README's run command does). Normalizing
    # every path setting to be absolute, regardless of source, makes behavior independent of cwd
    # - found by hitting this exact mismatch when the live server silently failed to find a
    # token file that very much existed, just not relative to the server's cwd.
    @field_validator("google_client_secret_path", "google_token_path", "db_path", mode="after")
    @classmethod
    def _resolve_relative_to_project_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @property
    def vip_sender_list(self) -> list[str]:
        return [s.strip().lower() for s in self.vip_senders.split(",") if s.strip()]


settings = Settings()
