from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.agents.calendar_agent import CalendarAgent


class FakeCredentials:
    def __init__(self, payload: str = '{"token": "fake"}') -> None:
        self.valid = True
        self.expired = False
        self.refresh_token = None
        self._payload = payload

    def to_json(self) -> str:
        return self._payload


class FakeFlow:
    def __init__(self, credentials: FakeCredentials) -> None:
        self._credentials = credentials
        self.run_local_server_calls: list[int] = []

    def run_local_server(self, port: int) -> FakeCredentials:
        self.run_local_server_calls.append(port)
        return self._credentials


class FakeExecutable:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def execute(self) -> dict[str, Any]:
        return self._payload


class FakeEventsResource:
    def __init__(self, list_payload: dict[str, Any], insert_payload: dict[str, Any]) -> None:
        self._list_payload = list_payload
        self._insert_payload = insert_payload
        self.list_calls: list[dict[str, Any]] = []
        self.insert_calls: list[dict[str, Any]] = []

    def list(self, **kwargs: Any) -> FakeExecutable:
        self.list_calls.append(kwargs)
        return FakeExecutable(self._list_payload)

    def insert(self, **kwargs: Any) -> FakeExecutable:
        self.insert_calls.append(kwargs)
        return FakeExecutable(self._insert_payload)


class FakeCalendarService:
    def __init__(self, list_payload: dict[str, Any], insert_payload: dict[str, Any]) -> None:
        self._events_resource = FakeEventsResource(list_payload=list_payload, insert_payload=insert_payload)

    def events(self) -> FakeEventsResource:
        return self._events_resource


def test_calendar_agent_bootstraps_token_via_local_server_flow(tmp_path: Path) -> None:
    credentials_path = tmp_path / "credentials.json"
    token_path = tmp_path / "token.json"
    credentials_path.write_text("{}", encoding="utf-8")

    fake_credentials = FakeCredentials(payload='{"token": "generated"}')
    fake_flow = FakeFlow(fake_credentials)

    captured_flow_args: dict[str, Any] = {}

    def fake_flow_factory(credentials_file: str, scopes: list[str]) -> FakeFlow:
        captured_flow_args["credentials_file"] = credentials_file
        captured_flow_args["scopes"] = scopes
        return fake_flow

    agent = CalendarAgent(
        credentials_file=str(credentials_path),
        token_file=str(token_path),
        flow_factory=fake_flow_factory,
        service_builder=lambda *args, **kwargs: None,
    )

    loaded_credentials = agent._load_credentials()

    assert loaded_credentials is fake_credentials
    assert fake_flow.run_local_server_calls == [0]
    assert captured_flow_args["credentials_file"] == str(credentials_path)
    assert token_path.exists()
    assert token_path.read_text(encoding="utf-8") == '{"token": "generated"}'


def test_get_upcoming_events_formats_summary_times_and_links(monkeypatch: Any, tmp_path: Path) -> None:
    list_payload = {
        "items": [
            {
                "summary": "Standup",
                "start": {"dateTime": "2026-04-10T09:00:00+00:00"},
                "end": {"dateTime": "2026-04-10T09:15:00+00:00"},
                "hangoutLink": "https://meet.google.com/abc-defg-hij",
            },
            {
                "summary": "Planning",
                "start": {"dateTime": "2026-04-10T10:00:00+00:00"},
                "end": {"dateTime": "2026-04-10T11:00:00+00:00"},
                "conferenceData": {
                    "entryPoints": [
                        {
                            "uri": "https://teams.example/join/123",
                        }
                    ]
                },
            },
        ]
    }
    insert_payload = {"id": "unused"}
    fake_service = FakeCalendarService(list_payload=list_payload, insert_payload=insert_payload)

    agent = CalendarAgent(
        credentials_file=str(tmp_path / "credentials.json"),
        token_file=str(tmp_path / "token.json"),
        service_builder=lambda *args, **kwargs: fake_service,
    )
    monkeypatch.setattr(agent, "_load_credentials", lambda: object())

    rendered = agent.get_upcoming_events(max_results=2)

    assert "Summary: Standup" in rendered
    assert "Start: 2026-04-10T09:00:00+00:00" in rendered
    assert "Meeting: https://meet.google.com/abc-defg-hij" in rendered
    assert "Summary: Planning" in rendered
    assert "Meeting: https://teams.example/join/123" in rendered
    assert fake_service.events().list_calls[0]["maxResults"] == 2


def test_schedule_event_requires_timezone_offset(tmp_path: Path) -> None:
    fake_service = FakeCalendarService(list_payload={"items": []}, insert_payload={"id": "unused"})
    agent = CalendarAgent(
        credentials_file=str(tmp_path / "credentials.json"),
        token_file=str(tmp_path / "token.json"),
        service_builder=lambda *args, **kwargs: fake_service,
    )

    with pytest.raises(ValueError, match="timezone offset"):
        agent.schedule_event(
            summary="Design review",
            start_time="2026-04-10T09:00:00",
            duration_minutes=45,
        )


def test_schedule_event_creates_calendar_event(monkeypatch: Any, tmp_path: Path) -> None:
    insert_payload = {
        "id": "evt-123",
        "hangoutLink": "https://meet.google.com/new-room",
        "htmlLink": "https://calendar.google.com/event?eid=evt-123",
    }
    fake_service = FakeCalendarService(list_payload={"items": []}, insert_payload=insert_payload)

    agent = CalendarAgent(
        credentials_file=str(tmp_path / "credentials.json"),
        token_file=str(tmp_path / "token.json"),
        timezone_name="UTC",
        service_builder=lambda *args, **kwargs: fake_service,
    )
    monkeypatch.setattr(agent, "_load_credentials", lambda: object())

    result_text = agent.schedule_event(
        summary="Team Sync",
        start_time="2026-04-10T09:00:00+00:00",
        duration_minutes=30,
    )

    insert_call = fake_service.events().insert_calls[0]
    body = insert_call["body"]
    assert body["summary"] == "Team Sync"
    assert body["start"]["dateTime"] == "2026-04-10T09:00:00+00:00"
    assert body["end"]["dateTime"] == "2026-04-10T09:30:00+00:00"
    assert body["start"]["timeZone"] == "UTC"
    assert "Scheduled event 'Team Sync'" in result_text
    assert "https://meet.google.com/new-room" in result_text