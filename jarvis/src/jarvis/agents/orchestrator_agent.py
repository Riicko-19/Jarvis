from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from threading import Lock
from typing import Any

import google.api_core.exceptions as google_api_exceptions
import google.generativeai as genai

from jarvis.agents.calendar_agent import CalendarAgent
from jarvis.agents.shell_execution_agent import ShellCommandRequest, ShellCommandResult, ShellExecutionAgent
from jarvis.contracts import AgentEnvelope

LOGGER = logging.getLogger(__name__)

JARVIS_SYSTEM_INSTRUCTION = (
    "You are Jarvis, a highly capable, concise, and loyal local assistant. "
    "Be practical, direct, and safety-aware in every response. "
    "When planning or scheduling events, enforce ISO 8601 datetimes with timezone offsets "
    "for all tool calls, for example 2026-04-08T14:30:00+05:30."
)

ToolFunction = Callable[..., Any]
ModelFactory = Callable[..., Any]
SHELL_COMMAND_PREFIXES = ("/exec ", "exec ", "shell ", "shell:", "run command:")
CALENDAR_COMMAND_PREFIXES = ("/calendar ", "calendar ")


class OrchestratorAgent:
    name = "OrchestratorAgent"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-1.5-flash",
        tools: Sequence[ToolFunction] | None = None,
        shell_execution_agent: ShellExecutionAgent | None = None,
        calendar_agent: CalendarAgent | None = None,
        shell_command_timeout_seconds: int = 30,
        system_instruction: str = JARVIS_SYSTEM_INSTRUCTION,
        model_factory: ModelFactory | None = None,
    ) -> None:
        cleaned_api_key = api_key.strip()
        if not cleaned_api_key:
            raise ValueError("Gemini API key cannot be empty.")

        cleaned_model_name = model_name.strip()
        if not cleaned_model_name:
            raise ValueError("Gemini model name cannot be empty.")

        cleaned_instruction = system_instruction.strip()
        if not cleaned_instruction:
            raise ValueError("System instruction cannot be empty.")
        if shell_command_timeout_seconds <= 0:
            raise ValueError("shell_command_timeout_seconds must be positive.")
        if shell_command_timeout_seconds > 300:
            raise ValueError("shell_command_timeout_seconds cannot exceed 300.")

        self.model_name = cleaned_model_name
        self._api_key = cleaned_api_key
        self._system_instruction = cleaned_instruction
        self._custom_tools: list[ToolFunction] = list(tools or [])
        self._shell_execution_agent = shell_execution_agent
        self._calendar_agent = calendar_agent
        self._shell_command_timeout_seconds = shell_command_timeout_seconds
        self._model_tools = self._build_model_tools()
        self._model_factory: ModelFactory = model_factory or genai.GenerativeModel

        self._session_index_lock = Lock()
        self._chat_sessions: dict[str, Any] = {}
        self._chat_locks: dict[str, Lock] = {}

        genai.configure(api_key=self._api_key)
        self._model = self._create_model()

    def _build_model_tools(self) -> list[ToolFunction]:
        runtime_tools: list[ToolFunction] = []
        if self._shell_execution_agent is not None:
            runtime_tools.append(self.execute_shell_command)
        if self._calendar_agent is not None:
            runtime_tools.extend(
                [
                    self.get_upcoming_events,
                    self.schedule_event,
                ]
            )
        runtime_tools.extend(self._custom_tools)
        return runtime_tools

    def _create_model(self) -> Any:
        model_kwargs: dict[str, Any] = {
            "model_name": self.model_name,
            "system_instruction": self._system_instruction,
        }
        if self._model_tools:
            model_kwargs["tools"] = self._model_tools
        return self._model_factory(**model_kwargs)

    def register_tools(self, tools: Sequence[ToolFunction]) -> None:
        self._custom_tools = list(tools)
        self._model_tools = self._build_model_tools()
        self._model = self._create_model()
        with self._session_index_lock:
            self._chat_sessions.clear()
            self._chat_locks.clear()

    def handle_raw(self, raw_envelope: str) -> str:
        envelope = AgentEnvelope.from_json(raw_envelope)
        response_envelope = self.handle(envelope)
        return response_envelope.to_json()

    def handle(self, envelope: AgentEnvelope) -> AgentEnvelope:
        if envelope.target != "OrchestratorAgent":
            raise ValueError("OrchestratorAgent received envelope with incorrect target.")

        if envelope.action == "user_text":
            return self._handle_user_text(envelope)
        if envelope.action == "confirm_shell_execution":
            return self._handle_shell_confirmation(envelope)

        raise ValueError(f"Unsupported orchestrator action: {envelope.action}")

    def _handle_user_text(self, envelope: AgentEnvelope) -> AgentEnvelope:
        self._validate_user_text_request_envelope(envelope)

        prompt = self._extract_prompt(envelope.payload)
        chat_id = envelope.payload["chat_id"]
        user_id = envelope.payload["user_id"]

        calendar_response = self._handle_calendar_command(prompt)
        if calendar_response is not None:
            return self._build_assistant_text_envelope(
                chat_id=chat_id,
                user_id=user_id,
                response_text=calendar_response,
                request_trace_id=envelope.trace_id,
            )

        shell_command = self._extract_shell_command(prompt)
        if shell_command is not None:
            return self._handle_shell_execution_request(
                envelope=envelope,
                chat_id=chat_id,
                user_id=user_id,
                shell_command=shell_command,
            )

        if not prompt:
            response_text = "Please send a non-empty message so I can help."
        else:
            conversation_key = self._build_conversation_key(chat_id=chat_id, user_id=user_id)
            chat_session, chat_lock = self._get_or_create_chat_session(conversation_key)
            response_text = self._send_prompt(chat_session, chat_lock, prompt)

        return self._build_assistant_text_envelope(
            chat_id=chat_id,
            user_id=user_id,
            response_text=response_text,
            request_trace_id=envelope.trace_id,
        )

    def _handle_shell_confirmation(self, envelope: AgentEnvelope) -> AgentEnvelope:
        self._validate_shell_confirmation_envelope(envelope)

        chat_id = envelope.payload["chat_id"]
        user_id = envelope.payload["user_id"]
        shell_command = str(envelope.payload["command"]).strip()
        approved = envelope.payload["approved"]

        if not approved:
            return self._build_assistant_text_envelope(
                chat_id=chat_id,
                user_id=user_id,
                response_text="Command cancelled.",
                request_trace_id=envelope.trace_id,
            )

        return self._execute_shell_command(
            chat_id=chat_id,
            user_id=user_id,
            shell_command=shell_command,
            request_trace_id=envelope.trace_id,
        )

    def _handle_shell_execution_request(
        self,
        envelope: AgentEnvelope,
        chat_id: Any,
        user_id: Any,
        shell_command: str,
    ) -> AgentEnvelope:
        if self._shell_execution_agent is None:
            return self._build_assistant_text_envelope(
                chat_id=chat_id,
                user_id=user_id,
                response_text="ShellExecutionAgent is not configured.",
                request_trace_id=envelope.trace_id,
            )

        if self._shell_execution_agent.is_dangerous_command(shell_command):
            return AgentEnvelope.new(
                source="OrchestratorAgent",
                target="TelegramGatewayAgent",
                action="execution_confirmation_required",
                payload={
                    "chat_id": chat_id,
                    "user_id": user_id,
                    "command": shell_command,
                    "text": (
                        "Dangerous command detected and blocked pending approval:\n"
                        f"{shell_command}\n"
                        "Reply with 'confirm' to run it, or 'cancel' to abort."
                    ),
                    "request_trace_id": envelope.trace_id,
                },
            )

        return self._execute_shell_command(
            chat_id=chat_id,
            user_id=user_id,
            shell_command=shell_command,
            request_trace_id=envelope.trace_id,
        )

    def _execute_shell_command(
        self,
        chat_id: Any,
        user_id: Any,
        shell_command: str,
        request_trace_id: str,
    ) -> AgentEnvelope:
        if self._shell_execution_agent is None:
            raise RuntimeError("ShellExecutionAgent is required for command execution.")

        try:
            result = self._shell_execution_agent.execute(
                ShellCommandRequest(
                    command=shell_command,
                    timeout_seconds=self._shell_command_timeout_seconds,
                )
            )
        except Exception as exc:
            response_text = f"Command execution failed before completion: {exc}"
        else:
            response_text = self._format_shell_command_result(result)

        return self._build_assistant_text_envelope(
            chat_id=chat_id,
            user_id=user_id,
            response_text=response_text,
            request_trace_id=request_trace_id,
        )

    def execute_shell_command(self, command: str) -> str:
        """Execute a local shell command with timeout controls; dangerous commands are blocked without explicit user confirmation."""
        if self._shell_execution_agent is None:
            return "ShellExecutionAgent is not configured."

        cleaned_command = command.strip()
        if not cleaned_command:
            raise ValueError("command cannot be empty.")

        if self._shell_execution_agent.is_dangerous_command(cleaned_command):
            return (
                "Dangerous command blocked. Ask the user to run '/exec <command>' and reply 'confirm' "
                "to authorize execution."
            )

        result = self._shell_execution_agent.execute(
            ShellCommandRequest(
                command=cleaned_command,
                timeout_seconds=self._shell_command_timeout_seconds,
            )
        )
        return self._format_shell_command_result(result)

    def get_upcoming_events(self, max_results: int = 5) -> str:
        """Fetch upcoming events from Google Calendar; outputs include summary, start, end, and meeting link in ISO 8601 timezone-aware form."""
        if self._calendar_agent is None:
            return "CalendarAgent is not configured."
        return self._calendar_agent.get_upcoming_events(max_results=max_results)

    def schedule_event(self, summary: str, start_time: str, duration_minutes: int) -> str:
        """Create a Google Calendar event where start_time must be ISO 8601 with timezone offset, e.g. 2026-04-08T14:30:00+05:30."""
        if self._calendar_agent is None:
            return "CalendarAgent is not configured."
        return self._calendar_agent.schedule_event(
            summary=summary,
            start_time=start_time,
            duration_minutes=duration_minutes,
        )

    def _build_assistant_text_envelope(
        self,
        chat_id: Any,
        user_id: Any,
        response_text: str,
        request_trace_id: str,
    ) -> AgentEnvelope:
        return AgentEnvelope.new(
            source="OrchestratorAgent",
            target="TelegramGatewayAgent",
            action="assistant_text",
            payload={
                "chat_id": chat_id,
                "user_id": user_id,
                "text": response_text,
                "model": self.model_name,
                "request_trace_id": request_trace_id,
            },
        )

    @staticmethod
    def _validate_user_text_request_envelope(envelope: AgentEnvelope) -> None:
        if envelope.action != "user_text":
            raise ValueError("Orchestrator user text validator received non-user_text action.")

        chat_id = envelope.payload.get("chat_id")
        user_id = envelope.payload.get("user_id")
        if chat_id is None:
            raise ValueError("Incoming payload missing chat_id.")
        if user_id is None:
            raise ValueError("Incoming payload missing user_id.")

        text = envelope.payload.get("text")
        if text is None:
            raise ValueError("Incoming payload missing text.")
        if not isinstance(text, str):
            raise ValueError("Incoming payload text must be a string.")

    @staticmethod
    def _validate_shell_confirmation_envelope(envelope: AgentEnvelope) -> None:
        if envelope.action != "confirm_shell_execution":
            raise ValueError("Orchestrator confirmation validator received wrong action.")

        command = envelope.payload.get("command")
        approved = envelope.payload.get("approved")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Shell confirmation payload must include non-empty command.")
        if not isinstance(approved, bool):
            raise ValueError("Shell confirmation payload approved must be boolean.")

        chat_id = envelope.payload.get("chat_id")
        user_id = envelope.payload.get("user_id")
        if chat_id is None:
            raise ValueError("Shell confirmation payload missing chat_id.")
        if user_id is None:
            raise ValueError("Shell confirmation payload missing user_id.")

    @staticmethod
    def _extract_prompt(payload: dict[str, Any]) -> str:
        raw_text = payload.get("text", "")
        if not isinstance(raw_text, str):
            raise ValueError("Incoming payload text must be a string.")
        return raw_text.strip()

    @staticmethod
    def _extract_shell_command(prompt: str) -> str | None:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            return None

        lowered_prompt = cleaned_prompt.lower()
        for prefix in SHELL_COMMAND_PREFIXES:
            if lowered_prompt.startswith(prefix):
                extracted = cleaned_prompt[len(prefix) :].strip()
                return extracted or None

        return None

    def _handle_calendar_command(self, prompt: str) -> str | None:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            return None

        lowered_prompt = cleaned_prompt.lower()
        calendar_payload: str | None = None
        for prefix in CALENDAR_COMMAND_PREFIXES:
            if lowered_prompt.startswith(prefix):
                calendar_payload = cleaned_prompt[len(prefix) :].strip()
                break

        if calendar_payload is None:
            return None

        if not calendar_payload:
            return self._calendar_usage_text()

        if self._calendar_agent is None:
            return "CalendarAgent is not configured."

        lowered_payload = calendar_payload.lower()

        if lowered_payload.startswith("upcoming"):
            tokens = calendar_payload.split()
            max_results = 5
            if len(tokens) > 1:
                try:
                    max_results = int(tokens[1])
                except ValueError:
                    return "Invalid max_results value. Usage: /calendar upcoming <max_results>."
            try:
                return self.get_upcoming_events(max_results=max_results)
            except Exception as exc:
                return f"Failed to fetch upcoming events: {exc}"

        if lowered_payload.startswith("schedule"):
            raw_schedule = calendar_payload[len("schedule") :].strip()
            fields = [field.strip() for field in raw_schedule.split("|")]
            if len(fields) != 3:
                return (
                    "Invalid schedule format. "
                    "Usage: /calendar schedule <summary> | <start_time_iso8601_with_offset> | <duration_minutes>."
                )

            summary, start_time, duration_raw = fields
            try:
                duration_minutes = int(duration_raw)
            except ValueError:
                return "duration_minutes must be an integer."

            try:
                return self.schedule_event(
                    summary=summary,
                    start_time=start_time,
                    duration_minutes=duration_minutes,
                )
            except Exception as exc:
                return f"Failed to schedule event: {exc}"

        return self._calendar_usage_text()

    @staticmethod
    def _calendar_usage_text() -> str:
        return (
            "Calendar commands:\n"
            "- /calendar upcoming <max_results>\n"
            "- /calendar schedule <summary> | <start_time_iso8601_with_offset> | <duration_minutes>"
        )

    @staticmethod
    def _format_shell_command_result(result: ShellCommandResult) -> str:
        if result.timed_out:
            parts = [
                "Command timed out.",
                f"Command: {result.command}",
            ]
            if result.stdout:
                parts.append(f"stdout:\n{result.stdout}")
            if result.stderr:
                parts.append(f"stderr:\n{result.stderr}")
            return "\n".join(parts)

        status_text = "succeeded" if result.exit_code == 0 else "failed"
        parts = [
            f"Command {status_text} with exit code {result.exit_code}.",
            f"Command: {result.command}",
        ]
        if result.stdout:
            parts.append(f"stdout:\n{result.stdout}")
        if result.stderr:
            parts.append(f"stderr:\n{result.stderr}")
        if not result.stdout and not result.stderr:
            parts.append("No output captured.")
        return "\n".join(parts)

    @staticmethod
    def _build_conversation_key(chat_id: Any, user_id: Any) -> str:
        return f"{chat_id}:{user_id}"

    def _get_or_create_chat_session(self, conversation_key: str) -> tuple[Any, Lock]:
        with self._session_index_lock:
            existing_session = self._chat_sessions.get(conversation_key)
            if existing_session is not None:
                return existing_session, self._chat_locks[conversation_key]

            chat_session = self._model.start_chat(history=[])
            self._chat_sessions[conversation_key] = chat_session
            chat_lock = Lock()
            self._chat_locks[conversation_key] = chat_lock
            return chat_session, chat_lock

    def _send_prompt(self, chat_session: Any, chat_lock: Lock, prompt: str) -> str:
        try:
            with chat_lock:
                model_response = chat_session.send_message(prompt)
        except google_api_exceptions.GoogleAPIError as exc:
            status_code = self._extract_google_api_status_code(exc)
            clean_message = self._extract_google_api_message(exc)
            LOGGER.error(
                "Gemini API error while generating response. status=%s message=%s",
                status_code,
                clean_message,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
            return f"Gemini API error ({status_code}): {clean_message}"
        except Exception as exc:
            raise RuntimeError("Gemini chat request failed.") from exc

        response_text = self._extract_response_text(model_response)
        if not response_text:
            raise RuntimeError("Gemini returned an empty response.")
        LOGGER.info("Orchestrator response generated using model %s", self.model_name)
        return response_text

    @staticmethod
    def _extract_google_api_status_code(exc: google_api_exceptions.GoogleAPIError) -> str:
        raw_code = getattr(exc, "code", None)
        if callable(raw_code):
            try:
                raw_code = raw_code()
            except Exception:
                raw_code = None

        if raw_code is None:
            return "unknown"

        code_name = getattr(raw_code, "name", None)
        if isinstance(code_name, str) and code_name.strip():
            return code_name.strip()
        return str(raw_code)

    @staticmethod
    def _extract_google_api_message(exc: google_api_exceptions.GoogleAPIError) -> str:
        raw_message = getattr(exc, "message", None) or str(exc)
        cleaned_message = " ".join(str(raw_message).split())
        if not cleaned_message:
            return "No details provided by Gemini API."
        if len(cleaned_message) > 400:
            return f"{cleaned_message[:400]}..."
        return cleaned_message

    @staticmethod
    def _extract_response_text(model_response: Any) -> str:
        direct_text = getattr(model_response, "text", None)
        if isinstance(direct_text, str) and direct_text.strip():
            return direct_text.strip()

        candidates = getattr(model_response, "candidates", None)
        if not isinstance(candidates, list):
            return ""

        text_chunks: list[str] = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None)
            if not isinstance(parts, list):
                continue
            for part in parts:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str) and part_text.strip():
                    text_chunks.append(part_text.strip())

        return "\n".join(text_chunks)
