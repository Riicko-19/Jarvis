from __future__ import annotations

from dataclasses import dataclass
import re
import subprocess

MAX_COMMAND_OUTPUT_CHARS = 4000


@dataclass(frozen=True, slots=True)
class ShellCommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool


@dataclass(frozen=True, slots=True)
class ShellCommandRequest:
    command: str
    timeout_seconds: int = 30
    cwd: str | None = None


class ShellExecutionAgent:
    name = "ShellExecutionAgent"

    _dangerous_tokens = {
        "rm",
        "del",
        "rmdir",
        "rd",
        "remove-item",
        "format",
        "mkfs",
    }

    @classmethod
    def is_dangerous_command(cls, command: str) -> bool:
        normalized = command.strip().lower()
        if not normalized:
            return False

        raw_tokens = re.split(r"[\s;&|]+", normalized)
        for raw_token in raw_tokens:
            token = raw_token.strip()
            if not token:
                continue
            base_name = token.split("/")[-1].split("\\")[-1]
            if base_name in cls._dangerous_tokens:
                return True
        return False

    @staticmethod
    def _trim_output(raw_output: str | None) -> str:
        if raw_output is None:
            return ""
        cleaned = raw_output.strip()
        if len(cleaned) <= MAX_COMMAND_OUTPUT_CHARS:
            return cleaned
        return f"{cleaned[:MAX_COMMAND_OUTPUT_CHARS]}\n...[truncated]"

    @staticmethod
    def _validate_request(request: ShellCommandRequest) -> None:
        if not request.command.strip():
            raise ValueError("Shell command cannot be empty.")
        if request.timeout_seconds <= 0:
            raise ValueError("Shell command timeout_seconds must be positive.")
        if request.timeout_seconds > 300:
            raise ValueError("Shell command timeout_seconds cannot exceed 300.")

    def execute(self, request: ShellCommandRequest) -> ShellCommandResult:
        self._validate_request(request)

        try:
            completed = subprocess.run(
                request.command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=request.timeout_seconds,
                cwd=request.cwd,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr = exc.stderr if isinstance(exc.stderr, str) else ""
            return ShellCommandResult(
                command=request.command,
                exit_code=-1,
                stdout=self._trim_output(stdout),
                stderr=self._trim_output(stderr),
                timed_out=True,
            )
        except OSError as exc:
            raise RuntimeError(f"Shell execution failed to start: {exc}") from exc

        return ShellCommandResult(
            command=request.command,
            exit_code=completed.returncode,
            stdout=self._trim_output(completed.stdout),
            stderr=self._trim_output(completed.stderr),
            timed_out=False,
        )
