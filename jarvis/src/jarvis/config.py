from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)


@dataclass(frozen=True, slots=True)
class Settings:
    telegram_bot_token: str
    gemini_api_key: str
    gemini_model: str
    shell_command_timeout_seconds: int
    google_calendar_credentials_file: str
    google_calendar_token_file: str
    calendar_timezone: str

    @staticmethod
    def _resolve_project_path(path_value: str) -> str:
        path_candidate = Path(path_value)
        if path_candidate.is_absolute():
            return str(path_candidate)
        return str((PROJECT_ROOT / path_candidate).resolve())

    @classmethod
    def from_env(cls) -> "Settings":
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required in .env.")

        gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required in .env.")

        gemini_model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash").strip() or "gemini-1.5-flash"
        timeout_raw = os.getenv("SHELL_COMMAND_TIMEOUT_SECONDS", "30").strip() or "30"
        try:
            shell_timeout_seconds = int(timeout_raw)
        except ValueError as exc:
            raise ValueError("SHELL_COMMAND_TIMEOUT_SECONDS must be an integer.") from exc
        if shell_timeout_seconds <= 0:
            raise ValueError("SHELL_COMMAND_TIMEOUT_SECONDS must be positive.")
        if shell_timeout_seconds > 300:
            raise ValueError("SHELL_COMMAND_TIMEOUT_SECONDS cannot exceed 300.")

        credentials_file_raw = os.getenv("GOOGLE_CALENDAR_CREDENTIALS_FILE", "credentials.json").strip() or "credentials.json"
        token_file_raw = os.getenv("GOOGLE_CALENDAR_TOKEN_FILE", "token.json").strip() or "token.json"
        calendar_timezone = os.getenv("CALENDAR_TIMEZONE", "UTC").strip() or "UTC"

        return cls(
            telegram_bot_token=token,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            shell_command_timeout_seconds=shell_timeout_seconds,
            google_calendar_credentials_file=cls._resolve_project_path(credentials_file_raw),
            google_calendar_token_file=cls._resolve_project_path(token_file_raw),
            calendar_timezone=calendar_timezone,
        )
