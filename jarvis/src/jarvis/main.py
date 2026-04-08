from __future__ import annotations

import logging

from jarvis.agents.calendar_agent import CalendarAgent
from jarvis.agents.orchestrator_agent import OrchestratorAgent
from jarvis.agents.shell_execution_agent import ShellExecutionAgent
from jarvis.agents.telegram_gateway_agent import TelegramGatewayAgent
from jarvis.config import Settings


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def main() -> None:
    configure_logging()

    try:
        settings = Settings.from_env()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    shell_execution_agent = ShellExecutionAgent()
    calendar_agent = CalendarAgent(
        credentials_file=settings.google_calendar_credentials_file,
        token_file=settings.google_calendar_token_file,
        timezone_name=settings.calendar_timezone,
    )
    orchestrator_agent = OrchestratorAgent(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_model,
        shell_execution_agent=shell_execution_agent,
        calendar_agent=calendar_agent,
        shell_command_timeout_seconds=settings.shell_command_timeout_seconds,
    )
    gateway_agent = TelegramGatewayAgent(
        bot_token=settings.telegram_bot_token,
        orchestrator_agent=orchestrator_agent,
    )
    gateway_agent.run()


if __name__ == "__main__":
    main()
