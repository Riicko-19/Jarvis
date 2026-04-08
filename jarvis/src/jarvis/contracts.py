from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

AgentName = Literal[
    "TelegramGatewayAgent",
    "OrchestratorAgent",
    "ShellExecutionAgent",
    "CalendarAgent",
]

VALID_AGENT_NAMES = {
    "TelegramGatewayAgent",
    "OrchestratorAgent",
    "ShellExecutionAgent",
    "CalendarAgent",
}


@dataclass(frozen=True, slots=True)
class AgentEnvelope:
    trace_id: str
    source: AgentName
    target: AgentName
    action: str
    payload: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def new(
        cls,
        source: AgentName,
        target: AgentName,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> "AgentEnvelope":
        if not action.strip():
            raise ValueError("Action cannot be empty.")
        return cls(
            trace_id=str(uuid.uuid4()),
            source=source,
            target=target,
            action=action.strip(),
            payload=payload or {},
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "trace_id": self.trace_id,
                "source": self.source,
                "target": self.target,
                "action": self.action,
                "payload": self.payload,
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, raw: str) -> "AgentEnvelope":
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON for AgentEnvelope.") from exc

        if not isinstance(decoded, dict):
            raise ValueError("AgentEnvelope JSON must decode to an object.")

        required_fields = {"trace_id", "source", "target", "action", "payload"}
        missing_fields = sorted(required_fields.difference(decoded.keys()))
        if missing_fields:
            raise ValueError(f"Missing required envelope fields: {missing_fields}")

        source = str(decoded["source"])
        target = str(decoded["target"])
        if source not in VALID_AGENT_NAMES:
            raise ValueError(f"Invalid source agent: {source}")
        if target not in VALID_AGENT_NAMES:
            raise ValueError(f"Invalid target agent: {target}")

        action = str(decoded["action"]).strip()
        if not action:
            raise ValueError("Action cannot be empty.")

        payload = decoded["payload"]
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a JSON object.")

        trace_id = str(decoded["trace_id"]).strip()
        if not trace_id:
            raise ValueError("trace_id cannot be empty.")

        return cls(
            trace_id=trace_id,
            source=source,  # type: ignore[arg-type]
            target=target,  # type: ignore[arg-type]
            action=action,
            payload=payload,
        )
