from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

DEFAULT_CALENDAR_SCOPES = ("https://www.googleapis.com/auth/calendar",)
MAX_UPCOMING_EVENTS_RESULTS = 50
MAX_EVENT_DURATION_MINUTES = 24 * 60

FlowFactory = Callable[..., Any]
ServiceBuilder = Callable[..., Any]


class CalendarAgent:
    name = "CalendarAgent"

    def __init__(
        self,
        credentials_file: str = "credentials.json",
        token_file: str = "token.json",
        timezone_name: str = "UTC",
        scopes: Sequence[str] | None = None,
        flow_factory: FlowFactory | None = None,
        service_builder: ServiceBuilder | None = None,
    ) -> None:
        credentials_path = Path(credentials_file)
        token_path = Path(token_file)
        if not credentials_path.name:
            raise ValueError("credentials_file path cannot be empty.")
        if not token_path.name:
            raise ValueError("token_file path cannot be empty.")

        try:
            if timezone_name.strip().upper() in {"UTC", "ETC/UTC", "Z"}:
                self._timezone = timezone.utc
                self._timezone_name = "UTC"
            else:
                self._timezone = ZoneInfo(timezone_name)
                self._timezone_name = timezone_name
        except Exception as exc:
            raise ValueError(
                f"Invalid calendar timezone: {timezone_name}. "
                "Use UTC or install tzdata for IANA timezone support on this system."
            ) from exc

        self._credentials_path = credentials_path
        self._token_path = token_path
        self._scopes = tuple(scopes or DEFAULT_CALENDAR_SCOPES)
        self._flow_factory = flow_factory or InstalledAppFlow.from_client_secrets_file
        self._service_builder = service_builder or build

        self._service_lock = Lock()
        self._service: Any | None = None

    def _load_credentials(self) -> Credentials:
        credentials: Credentials | None = None

        if self._token_path.exists():
            credentials = Credentials.from_authorized_user_file(str(self._token_path), list(self._scopes))

        if credentials is None or not credentials.valid:
            if credentials and credentials.expired and credentials.refresh_token:
                credentials.refresh(Request())
            else:
                if not self._credentials_path.exists():
                    raise FileNotFoundError(
                        "Google Calendar credentials file not found. "
                        f"Expected at: {self._credentials_path}"
                    )

                flow = self._flow_factory(str(self._credentials_path), list(self._scopes))
                credentials = flow.run_local_server(port=0)

            self._token_path.parent.mkdir(parents=True, exist_ok=True)
            self._token_path.write_text(credentials.to_json(), encoding="utf-8")

        return credentials

    def _get_service(self) -> Any:
        with self._service_lock:
            if self._service is not None:
                return self._service

            credentials = self._load_credentials()
            self._service = self._service_builder("calendar", "v3", credentials=credentials)
            return self._service

    @staticmethod
    def _normalize_iso_datetime(datetime_string: str) -> datetime:
        cleaned = datetime_string.strip()
        if not cleaned:
            raise ValueError("Datetime string cannot be empty.")

        if cleaned.endswith("Z"):
            cleaned = f"{cleaned[:-1]}+00:00"

        try:
            parsed = datetime.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(
                "Datetime must be ISO 8601 format with timezone offset, "
                "for example 2026-04-08T14:30:00+05:30."
            ) from exc

        if parsed.tzinfo is None:
            raise ValueError(
                "Datetime must include timezone offset in ISO 8601 format, "
                "for example 2026-04-08T14:30:00+05:30."
            )

        return parsed

    @staticmethod
    def _extract_meeting_link(event: dict[str, Any]) -> str:
        direct_link = event.get("hangoutLink")
        if isinstance(direct_link, str) and direct_link.strip():
            return direct_link.strip()

        conference_data = event.get("conferenceData")
        if isinstance(conference_data, dict):
            entry_points = conference_data.get("entryPoints")
            if isinstance(entry_points, list):
                for entry in entry_points:
                    if not isinstance(entry, dict):
                        continue
                    uri = entry.get("uri")
                    if isinstance(uri, str) and uri.strip():
                        return uri.strip()

        return "N/A"

    def _format_event_datetime(self, event_section: dict[str, Any]) -> str:
        raw_datetime = event_section.get("dateTime")
        if isinstance(raw_datetime, str) and raw_datetime.strip():
            parsed = self._normalize_iso_datetime(raw_datetime)
            return parsed.astimezone(self._timezone).isoformat()

        raw_date = event_section.get("date")
        if isinstance(raw_date, str) and raw_date.strip():
            return f"{raw_date} (all-day)"

        return "N/A"

    def get_upcoming_events(self, max_results: int) -> str:
        """Get upcoming events from the primary calendar and return summary, start, end, and meeting link details."""
        if max_results <= 0:
            raise ValueError("max_results must be positive.")
        if max_results > MAX_UPCOMING_EVENTS_RESULTS:
            raise ValueError(f"max_results cannot exceed {MAX_UPCOMING_EVENTS_RESULTS}.")

        service = self._get_service()
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        response = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=now_utc,
                maxResults=max_results,
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )

        events = response.get("items", [])
        if not events:
            return "No upcoming events found."

        lines: list[str] = []
        for index, event in enumerate(events, start=1):
            summary = event.get("summary") or "(no title)"
            if not isinstance(summary, str):
                summary = "(no title)"

            start_text = self._format_event_datetime(event.get("start", {}))
            end_text = self._format_event_datetime(event.get("end", {}))
            meeting_link = self._extract_meeting_link(event)
            lines.append(
                f"{index}. Summary: {summary.strip()} | Start: {start_text} | End: {end_text} | Meeting: {meeting_link}"
            )

        return "\n".join(lines)

    def schedule_event(self, summary: str, start_time: str, duration_minutes: int) -> str:
        """Schedule an event where start_time must be ISO 8601 with timezone offset, e.g. 2026-04-08T14:30:00+05:30."""
        cleaned_summary = summary.strip()
        if not cleaned_summary:
            raise ValueError("summary cannot be empty.")

        if duration_minutes <= 0:
            raise ValueError("duration_minutes must be positive.")
        if duration_minutes > MAX_EVENT_DURATION_MINUTES:
            raise ValueError(f"duration_minutes cannot exceed {MAX_EVENT_DURATION_MINUTES}.")

        start_datetime = self._normalize_iso_datetime(start_time)
        end_datetime = start_datetime + timedelta(minutes=duration_minutes)

        event_payload = {
            "summary": cleaned_summary,
            "start": {
                "dateTime": start_datetime.isoformat(),
                "timeZone": self._timezone_name,
            },
            "end": {
                "dateTime": end_datetime.isoformat(),
                "timeZone": self._timezone_name,
            },
            "conferenceData": {
                "createRequest": {
                    "requestId": uuid4().hex,
                    "conferenceSolutionKey": {"type": "hangoutsMeet"},
                }
            },
        }

        service = self._get_service()
        created_event = (
            service.events()
            .insert(
                calendarId="primary",
                body=event_payload,
                conferenceDataVersion=1,
            )
            .execute()
        )

        meeting_link = self._extract_meeting_link(created_event)
        html_link = created_event.get("htmlLink")
        if not isinstance(html_link, str) or not html_link.strip():
            html_link = "N/A"

        return (
            f"Scheduled event '{cleaned_summary}' from {start_datetime.isoformat()} to {end_datetime.isoformat()}. "
            f"Meeting: {meeting_link}. Calendar link: {html_link}."
        )
