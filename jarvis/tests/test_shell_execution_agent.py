from __future__ import annotations

import sys

from jarvis.agents.shell_execution_agent import ShellCommandRequest, ShellExecutionAgent


def test_shell_execution_agent_flags_dangerous_commands() -> None:
    assert ShellExecutionAgent.is_dangerous_command("rm -rf ./tmp")
    assert ShellExecutionAgent.is_dangerous_command("del /f sample.txt")
    assert not ShellExecutionAgent.is_dangerous_command("echo safe")


def test_shell_execution_agent_executes_command() -> None:
    agent = ShellExecutionAgent()
    command = f'"{sys.executable}" -c "print(12345)"'

    result = agent.execute(ShellCommandRequest(command=command, timeout_seconds=30))

    assert not result.timed_out
    assert result.exit_code == 0
    assert "12345" in result.stdout


def test_shell_execution_agent_times_out() -> None:
    agent = ShellExecutionAgent()
    command = f'"{sys.executable}" -c "import time; time.sleep(2)"'

    result = agent.execute(ShellCommandRequest(command=command, timeout_seconds=1))

    assert result.timed_out
    assert result.exit_code == -1
