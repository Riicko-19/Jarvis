import asyncio
from dataclasses import dataclass

from jarvis.agents.telegram_gateway_agent import TelegramGatewayAgent
from jarvis.contracts import AgentEnvelope


@dataclass(slots=True)
class FakeChat:
    id: int


@dataclass(slots=True)
class FakeUser:
    id: int


class FakeMessage:
    def __init__(self, text: str) -> None:
        self.text = text
        self.replies: list[str] = []

    async def reply_text(self, text: str) -> None:
        self.replies.append(text)


class FakeUpdate:
    def __init__(self, text: str, chat_id: int, user_id: int) -> None:
        self.message = FakeMessage(text)
        self.effective_chat = FakeChat(id=chat_id)
        self.effective_user = FakeUser(id=user_id)


class FakeOrchestrator:
    def __init__(self) -> None:
        self.received_raw_envelopes: list[str] = []

    def handle_raw(self, raw_envelope: str) -> str:
        self.received_raw_envelopes.append(raw_envelope)
        incoming = AgentEnvelope.from_json(raw_envelope)
        return AgentEnvelope.new(
            source="OrchestratorAgent",
            target="TelegramGatewayAgent",
            action="assistant_text",
            payload={
                "chat_id": incoming.payload["chat_id"],
                "user_id": incoming.payload["user_id"],
                "text": "Jarvis mocked response",
            },
        ).to_json()


class FailingOrchestrator:
    def handle_raw(self, raw_envelope: str) -> str:
        del raw_envelope
        raise RuntimeError("Synthetic orchestrator failure")


class ConfirmationOrchestrator:
    def __init__(self) -> None:
        self.received_raw_envelopes: list[str] = []

    def handle_raw(self, raw_envelope: str) -> str:
        self.received_raw_envelopes.append(raw_envelope)
        incoming = AgentEnvelope.from_json(raw_envelope)

        if incoming.action == "user_text":
            return AgentEnvelope.new(
                source="OrchestratorAgent",
                target="TelegramGatewayAgent",
                action="execution_confirmation_required",
                payload={
                    "chat_id": incoming.payload["chat_id"],
                    "user_id": incoming.payload["user_id"],
                    "command": "del /f secret.txt",
                    "text": "Dangerous command detected. Reply confirm or cancel.",
                },
            ).to_json()

        if incoming.action == "confirm_shell_execution":
            approved = incoming.payload["approved"]
            if approved:
                reply = "executed"
            else:
                reply = "cancelled"
            return AgentEnvelope.new(
                source="OrchestratorAgent",
                target="TelegramGatewayAgent",
                action="assistant_text",
                payload={
                    "chat_id": incoming.payload["chat_id"],
                    "user_id": incoming.payload["user_id"],
                    "text": reply,
                },
            ).to_json()

        raise AssertionError(f"Unexpected action {incoming.action}")


def test_gateway_routes_text_through_orchestrator_pipeline() -> None:
    orchestrator = FakeOrchestrator()
    gateway = TelegramGatewayAgent(bot_token="test-token", orchestrator_agent=orchestrator)
    update = FakeUpdate(text="status report", chat_id=1001, user_id=2002)

    asyncio.run(gateway.handle_text(update, None))

    assert len(orchestrator.received_raw_envelopes) == 1
    incoming = AgentEnvelope.from_json(orchestrator.received_raw_envelopes[0])
    assert incoming.source == "TelegramGatewayAgent"
    assert incoming.target == "OrchestratorAgent"
    assert incoming.action == "user_text"
    assert incoming.payload["text"] == "status report"
    assert update.message.replies == ["Jarvis mocked response"]


def test_gateway_returns_fallback_when_orchestrator_fails() -> None:
    gateway = TelegramGatewayAgent(bot_token="test-token", orchestrator_agent=FailingOrchestrator())
    update = FakeUpdate(text="status report", chat_id=1001, user_id=2002)

    asyncio.run(gateway.handle_text(update, None))

    assert update.message.replies == ["Jarvis reasoning core failed for this message. Please retry."]


def test_gateway_handles_confirmation_flow_for_dangerous_commands() -> None:
    orchestrator = ConfirmationOrchestrator()
    gateway = TelegramGatewayAgent(bot_token="test-token", orchestrator_agent=orchestrator)

    first_update = FakeUpdate(text="/exec del /f secret.txt", chat_id=1001, user_id=2002)
    asyncio.run(gateway.handle_text(first_update, None))

    assert first_update.message.replies == ["Dangerous command detected. Reply confirm or cancel."]
    assert len(orchestrator.received_raw_envelopes) == 1
    first_incoming = AgentEnvelope.from_json(orchestrator.received_raw_envelopes[0])
    assert first_incoming.action == "user_text"

    second_update = FakeUpdate(text="confirm", chat_id=1001, user_id=2002)
    asyncio.run(gateway.handle_text(second_update, None))

    assert second_update.message.replies == ["executed"]
    assert len(orchestrator.received_raw_envelopes) == 2
    second_incoming = AgentEnvelope.from_json(orchestrator.received_raw_envelopes[1])
    assert second_incoming.action == "confirm_shell_execution"
    assert second_incoming.payload["command"] == "del /f secret.txt"
    assert second_incoming.payload["approved"] is True


def test_gateway_reprompts_when_confirmation_reply_is_invalid() -> None:
    orchestrator = ConfirmationOrchestrator()
    gateway = TelegramGatewayAgent(bot_token="test-token", orchestrator_agent=orchestrator)

    first_update = FakeUpdate(text="/exec del /f secret.txt", chat_id=1001, user_id=2002)
    asyncio.run(gateway.handle_text(first_update, None))

    second_update = FakeUpdate(text="maybe", chat_id=1001, user_id=2002)
    asyncio.run(gateway.handle_text(second_update, None))

    assert second_update.message.replies == ["Reply with 'confirm' to execute pending command, or 'cancel' to abort."]
    assert len(orchestrator.received_raw_envelopes) == 1


def test_agent_envelope_json_roundtrip() -> None:
    envelope = AgentEnvelope.new(
        source="TelegramGatewayAgent",
        target="OrchestratorAgent",
        action="user_text",
        payload={"chat_id": 1001, "user_id": 2002, "text": "hello"},
    )

    decoded = AgentEnvelope.from_json(envelope.to_json())

    assert decoded.source == "TelegramGatewayAgent"
    assert decoded.target == "OrchestratorAgent"
    assert decoded.action == "user_text"
    assert decoded.payload["text"] == "hello"
