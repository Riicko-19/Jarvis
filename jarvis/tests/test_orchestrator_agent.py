from __future__ import annotations

from typing import Any

import google.api_core.exceptions as google_api_exceptions

from jarvis.agents.orchestrator_agent import OrchestratorAgent
from jarvis.agents.shell_execution_agent import ShellCommandRequest, ShellCommandResult
from jarvis.contracts import AgentEnvelope


class FakeGeminiResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeGeminiChat:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def send_message(self, prompt: str) -> FakeGeminiResponse:
        self.prompts.append(prompt)
        return FakeGeminiResponse(text=f"Jarvis response: {prompt}")


class FakeGeminiQuotaError(google_api_exceptions.GoogleAPIError):
    @property
    def code(self) -> int:
        return 429

    @property
    def message(self) -> str:
        return "Quota exceeded"


class FailingGeminiChat:
    def send_message(self, prompt: str) -> FakeGeminiResponse:
        del prompt
        raise FakeGeminiQuotaError("Quota exceeded")


class FailingGeminiModel:
    def start_chat(self, history: list[Any]) -> FailingGeminiChat:
        assert history == []
        return FailingGeminiChat()


class FakeGeminiModel:
    def __init__(self) -> None:
        self.start_chat_calls = 0
        self.chats: list[FakeGeminiChat] = []

    def start_chat(self, history: list[Any]) -> FakeGeminiChat:
        assert history == []
        self.start_chat_calls += 1
        chat = FakeGeminiChat()
        self.chats.append(chat)
        return chat


class FakeShellExecutionAgent:
    def __init__(self, dangerous_commands: set[str] | None = None) -> None:
        self.dangerous_commands = dangerous_commands or set()
        self.executed_requests: list[ShellCommandRequest] = []

    def is_dangerous_command(self, command: str) -> bool:
        return command in self.dangerous_commands

    def execute(self, request: ShellCommandRequest) -> ShellCommandResult:
        self.executed_requests.append(request)
        return ShellCommandResult(
            command=request.command,
            exit_code=0,
            stdout="ok",
            stderr="",
            timed_out=False,
        )


class FakeCalendarAgent:
    def __init__(self) -> None:
        self.upcoming_calls: list[int] = []
        self.schedule_calls: list[tuple[str, str, int]] = []

    def get_upcoming_events(self, max_results: int) -> str:
        self.upcoming_calls.append(max_results)
        return f"upcoming {max_results}"

    def schedule_event(self, summary: str, start_time: str, duration_minutes: int) -> str:
        self.schedule_calls.append((summary, start_time, duration_minutes))
        return f"scheduled {summary}"


def build_orchestrator(
    monkeypatch: Any,
    tools: list[Any] | None = None,
    shell_agent: Any | None = None,
    calendar_agent: Any | None = None,
) -> tuple[OrchestratorAgent, FakeGeminiModel, dict[str, Any]]:
    fake_model = FakeGeminiModel()
    captured_kwargs: dict[str, Any] = {}

    def fake_model_factory(**kwargs: Any) -> FakeGeminiModel:
        captured_kwargs.update(kwargs)
        return fake_model

    monkeypatch.setattr("jarvis.agents.orchestrator_agent.genai.configure", lambda **kwargs: None)

    orchestrator = OrchestratorAgent(
        api_key="test-key",
        tools=tools,
        shell_execution_agent=shell_agent,
        calendar_agent=calendar_agent,
        model_factory=fake_model_factory,
    )
    return orchestrator, fake_model, captured_kwargs


def test_orchestrator_reuses_start_chat_for_same_conversation(monkeypatch: Any) -> None:
    orchestrator, fake_model, _ = build_orchestrator(monkeypatch)

    first = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={"chat_id": 1001, "user_id": 2002, "text": "first"},
    )
    second = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={"chat_id": 1001, "user_id": 2002, "text": "second"},
    )

    first_response = orchestrator.handle(first)
    second_response = orchestrator.handle(second)

    assert fake_model.start_chat_calls == 1
    assert fake_model.chats[0].prompts == ["first", "second"]
    assert first_response.payload["text"] == "Jarvis response: first"
    assert second_response.payload["text"] == "Jarvis response: second"


def test_orchestrator_handle_raw_roundtrip(monkeypatch: Any) -> None:
    orchestrator, _, _ = build_orchestrator(monkeypatch)

    incoming = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={"chat_id": 11, "user_id": 22, "text": "diagnostics"},
    )

    outgoing_raw = orchestrator.handle_raw(incoming.to_json())
    outgoing = AgentEnvelope.from_json(outgoing_raw)

    assert outgoing.source == "OrchestratorAgent"
    assert outgoing.target == "TelegramGatewayAgent"
    assert outgoing.action == "assistant_text"
    assert outgoing.payload["text"] == "Jarvis response: diagnostics"
    assert outgoing.payload["model"] == "gemini-1.5-flash"


def test_orchestrator_model_is_tool_ready(monkeypatch: Any) -> None:
    def shell_tool() -> str:
        return "tool output"

    orchestrator, fake_model, captured_kwargs = build_orchestrator(monkeypatch, tools=[shell_tool])

    assert captured_kwargs["model_name"] == "gemini-1.5-flash"
    assert "loyal local assistant" in captured_kwargs["system_instruction"]
    assert captured_kwargs["tools"] == [shell_tool]

    orchestrator.register_tools([])

    request = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={"chat_id": 77, "user_id": 88, "text": "memory reset check"},
    )
    orchestrator.handle(request)

    assert fake_model.start_chat_calls == 1


def test_orchestrator_registers_shell_and_calendar_tools_for_gemini(monkeypatch: Any) -> None:
    shell_agent = FakeShellExecutionAgent()
    calendar_agent = FakeCalendarAgent()
    _, _, captured_kwargs = build_orchestrator(
        monkeypatch,
        shell_agent=shell_agent,
        calendar_agent=calendar_agent,
    )

    tool_names = {tool.__name__ for tool in captured_kwargs["tools"]}
    assert "execute_shell_command" in tool_names
    assert "get_upcoming_events" in tool_names
    assert "schedule_event" in tool_names


def test_orchestrator_requires_confirmation_for_dangerous_shell_command() -> None:
    shell_agent = FakeShellExecutionAgent(dangerous_commands={"del /f secret.txt"})
    orchestrator = OrchestratorAgent(
        api_key="test-key",
        shell_execution_agent=shell_agent,
        model_factory=lambda **_: FakeGeminiModel(),
    )

    request = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={"chat_id": 1, "user_id": 2, "text": "/exec del /f secret.txt"},
    )

    response = orchestrator.handle(request)

    assert response.action == "execution_confirmation_required"
    assert response.payload["command"] == "del /f secret.txt"
    assert "confirm" in response.payload["text"]
    assert shell_agent.executed_requests == []


def test_orchestrator_executes_after_confirmation() -> None:
    shell_agent = FakeShellExecutionAgent(dangerous_commands={"del /f secret.txt"})
    orchestrator = OrchestratorAgent(
        api_key="test-key",
        shell_execution_agent=shell_agent,
        model_factory=lambda **_: FakeGeminiModel(),
    )

    request = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="confirm_shell_execution",
        payload={
            "chat_id": 1,
            "user_id": 2,
            "command": "del /f secret.txt",
            "approved": True,
        },
    )

    response = orchestrator.handle(request)

    assert response.action == "assistant_text"
    assert "Command succeeded" in response.payload["text"]
    assert len(shell_agent.executed_requests) == 1
    assert shell_agent.executed_requests[0].command == "del /f secret.txt"


def test_orchestrator_cancels_command_when_not_approved() -> None:
    shell_agent = FakeShellExecutionAgent(dangerous_commands={"del /f secret.txt"})
    orchestrator = OrchestratorAgent(
        api_key="test-key",
        shell_execution_agent=shell_agent,
        model_factory=lambda **_: FakeGeminiModel(),
    )

    request = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="confirm_shell_execution",
        payload={
            "chat_id": 1,
            "user_id": 2,
            "command": "del /f secret.txt",
            "approved": False,
        },
    )

    response = orchestrator.handle(request)

    assert response.action == "assistant_text"
    assert response.payload["text"] == "Command cancelled."
    assert shell_agent.executed_requests == []


def test_orchestrator_handles_calendar_upcoming_command(monkeypatch: Any) -> None:
    calendar_agent = FakeCalendarAgent()
    orchestrator, _, _ = build_orchestrator(monkeypatch, calendar_agent=calendar_agent)

    request = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={"chat_id": 1, "user_id": 2, "text": "/calendar upcoming 3"},
    )

    response = orchestrator.handle(request)

    assert response.action == "assistant_text"
    assert response.payload["text"] == "upcoming 3"
    assert calendar_agent.upcoming_calls == [3]


def test_orchestrator_handles_calendar_schedule_command(monkeypatch: Any) -> None:
    calendar_agent = FakeCalendarAgent()
    orchestrator, _, _ = build_orchestrator(monkeypatch, calendar_agent=calendar_agent)

    request = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={
            "chat_id": 1,
            "user_id": 2,
            "text": "/calendar schedule Team Sync | 2026-04-09T10:00:00+05:30 | 30",
        },
    )

    response = orchestrator.handle(request)

    assert response.action == "assistant_text"
    assert response.payload["text"] == "scheduled Team Sync"
    assert calendar_agent.schedule_calls == [("Team Sync", "2026-04-09T10:00:00+05:30", 30)]


def test_orchestrator_surfaces_google_api_error_in_response() -> None:
    orchestrator = OrchestratorAgent(
        api_key="test-key",
        model_factory=lambda **_: FailingGeminiModel(),
    )

    request = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={"chat_id": 1, "user_id": 2, "text": "tell me a joke"},
    )

    response = orchestrator.handle(request)

    assert response.action == "assistant_text"
    assert response.payload["text"] == "Gemini API error (429): Quota exceeded"
