# Jarvis (Atomic Agents)

This folder contains a local AI assistant implementation using isolated atomic agents and strict JSON envelopes.

## Agent Layout

- TelegramGatewayAgent: Handles Telegram input and output.
- OrchestratorAgent: Reasoning core using Gemini chat sessions and tool handoff.
- ShellExecutionAgent: Local command execution with safety controls (Phase 3).
- CalendarAgent: Google Calendar OAuth and event management (Phase 4).

## Phase Status

- Phase 1 Gateway: Implemented and testable.
- Phase 2 Reasoning: Implemented and testable.
- Phase 3 Execution: Implemented and testable.
- Phase 4 Planner: Implemented and testable.
- Phase 5 Daemon: Implemented and testable.

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -e .[dev]` from this folder.
3. Copy `.env.example` to `.env`.
4. Set `TELEGRAM_BOT_TOKEN` in `.env`.
5. Set `GEMINI_API_KEY` in `.env`.
6. Optional: set `SHELL_COMMAND_TIMEOUT_SECONDS` in `.env`.
7. Put Google OAuth client credentials at `credentials.json` in this folder.
8. Optional: set `GOOGLE_CALENDAR_CREDENTIALS_FILE`, `GOOGLE_CALENDAR_TOKEN_FILE`, and `CALENDAR_TIMEZONE`.
9. Run `python -m jarvis.main`.

## Phase 5 Verification

- Run tests with `pytest -q`.
- Start the bot.
- Send a message to your bot in Telegram.
- Expected output format: Gemini response using Jarvis persona.
- Follow-up prompts in the same chat reuse a persistent `start_chat()` session.
- Run a shell command with `/exec echo hello`.
- For dangerous commands such as `/exec del /f sample.txt`, Jarvis requests explicit `confirm` or `cancel`.
- List events with `/calendar upcoming 5`.
- Schedule event with `/calendar schedule Team Sync | 2026-04-09T10:00:00+05:30 | 30`.
- `start_time` for scheduling must be ISO 8601 with timezone offset.

## Deployment

Jarvis supports two deployment paths because ShellExecutionAgent changes trust boundaries.

### Path A: Docker Sandbox (Safe)

- Shell commands execute inside the container sandbox.
- Containerized shell commands cannot access host files such as Desktop or Downloads unless you mount them.
- This repository includes `Dockerfile` and `docker-compose.yml`.
- Ensure `.env` and `credentials.json` exist in this folder.
- Ensure `token.json` exists in this folder before first compose run.
- Start in background: `docker compose up -d`.
- View logs: `docker compose logs -f jarvis`.
- Stop: `docker compose down`.

### Path B: Bare-Metal Daemon (Powerful)

- Shell commands execute directly on your host OS with the service account permissions.
- This repository includes a `jarvis.service` template for Linux systemd.
- Copy project to target host path (example: `/opt/jarvis`) and create virtualenv at `/opt/jarvis/.venv`.
- Update placeholders in `jarvis.service` (`<JARVIS_USER>`, `<JARVIS_GROUP>`, and paths if needed).
- Install service file: `sudo cp jarvis.service /etc/systemd/system/jarvis.service`.
- Reload systemd: `sudo systemctl daemon-reload`.
- Enable on boot: `sudo systemctl enable jarvis.service`.
- Start now: `sudo systemctl start jarvis.service`.
- Check status: `sudo systemctl status jarvis.service`.
