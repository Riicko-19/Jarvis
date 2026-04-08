from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from telegram import Update
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from jarvis.contracts import AgentEnvelope

if TYPE_CHECKING:
    from jarvis.agents.orchestrator_agent import OrchestratorAgent

LOGGER = logging.getLogger(__name__)


class TelegramGatewayAgent:
    name = "TelegramGatewayAgent"
    _confirm_tokens = {"confirm", "yes", "y", "approve", "approved"}
    _cancel_tokens = {"cancel", "no", "n", "abort", "deny"}

    def __init__(self, bot_token: str, orchestrator_agent: "OrchestratorAgent") -> None:
        token = bot_token.strip()
        if not token:
            raise ValueError("Telegram bot token cannot be empty.")
        if orchestrator_agent is None:
            raise ValueError("OrchestratorAgent instance is required.")
        self._bot_token = token
        self._orchestrator_agent = orchestrator_agent
        self._pending_confirmations: dict[str, str] = {}

    @staticmethod
    def _build_conversation_key(chat_id: int, user_id: int) -> str:
        return f"{chat_id}:{user_id}"

    def _build_orchestrator_envelope(self, update: Update, user_text: str) -> AgentEnvelope:
        chat_id = update.effective_chat.id if update.effective_chat else -1
        user_id = update.effective_user.id if update.effective_user else -1
        return AgentEnvelope.new(
            source="TelegramGatewayAgent",
            target="OrchestratorAgent",
            action="user_text",
            payload={
                "chat_id": chat_id,
                "user_id": user_id,
                "text": user_text,
            },
        )

    async def handle_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if update.message is None:
            LOGGER.warning("/start command received without a message payload.")
            return
        await update.message.reply_text(
            "Jarvis gateway online. Send text and I will reason and respond. "
            "Use '/exec <command>' for local shell execution. "
            "Use '/calendar upcoming <n>' or '/calendar schedule <summary> | <start_iso_with_offset> | <duration_minutes>' "
            "for calendar operations."
        )

    @classmethod
    def _parse_confirmation_reply(cls, user_text: str) -> bool | None:
        normalized = user_text.strip().lower()
        if normalized in cls._confirm_tokens:
            return True
        if normalized in cls._cancel_tokens:
            return False
        return None

    @staticmethod
    def _build_shell_confirmation_envelope(
        chat_id: int,
        user_id: int,
        command: str,
        approved: bool,
    ) -> AgentEnvelope:
        return AgentEnvelope.new(
            source="TelegramGatewayAgent",
            target="OrchestratorAgent",
            action="confirm_shell_execution",
            payload={
                "chat_id": chat_id,
                "user_id": user_id,
                "command": command,
                "approved": approved,
            },
        )

    def _extract_orchestrator_text(self, response_envelope: AgentEnvelope) -> str:
        if response_envelope.source != "OrchestratorAgent":
            raise ValueError("Gateway received response from unexpected source agent.")
        if response_envelope.target != "TelegramGatewayAgent":
            raise ValueError("Gateway received response envelope with incorrect target.")

        if response_envelope.action == "assistant_text":
            payload_text = response_envelope.payload.get("text")
            if not isinstance(payload_text, str):
                raise ValueError("Gateway response payload text must be a string.")

            cleaned_text = payload_text.strip()
            if not cleaned_text:
                raise ValueError("Gateway response payload text cannot be empty.")
            return cleaned_text

        if response_envelope.action == "execution_confirmation_required":
            payload_text = response_envelope.payload.get("text")
            payload_command = response_envelope.payload.get("command")
            payload_chat_id = response_envelope.payload.get("chat_id")
            payload_user_id = response_envelope.payload.get("user_id")

            if not isinstance(payload_text, str):
                raise ValueError("Execution confirmation payload text must be a string.")
            if not isinstance(payload_command, str) or not payload_command.strip():
                raise ValueError("Execution confirmation payload command must be non-empty string.")
            if not isinstance(payload_chat_id, int):
                raise ValueError("Execution confirmation payload chat_id must be int.")
            if not isinstance(payload_user_id, int):
                raise ValueError("Execution confirmation payload user_id must be int.")

            key = self._build_conversation_key(payload_chat_id, payload_user_id)
            self._pending_confirmations[key] = payload_command.strip()

            cleaned_text = payload_text.strip()
            if not cleaned_text:
                raise ValueError("Execution confirmation payload text cannot be empty.")
            return cleaned_text

        raise ValueError("Gateway received unsupported action from orchestrator.")

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if update.message is None:
            LOGGER.warning("Received update without message payload: %s", update)
            return

        user_text = update.message.text
        if user_text is None:
            LOGGER.warning("Received message without text payload: %s", update.message)
            return

        chat_id = update.effective_chat.id if update.effective_chat else -1
        user_id = update.effective_user.id if update.effective_user else -1
        conversation_key = self._build_conversation_key(chat_id, user_id)

        pending_command = self._pending_confirmations.get(conversation_key)
        if pending_command is not None:
            approval = self._parse_confirmation_reply(user_text)
            if approval is None:
                await update.message.reply_text("Reply with 'confirm' to execute pending command, or 'cancel' to abort.")
                return
            self._pending_confirmations.pop(conversation_key, None)
            envelope = self._build_shell_confirmation_envelope(
                chat_id=chat_id,
                user_id=user_id,
                command=pending_command,
                approved=approval,
            )
        else:
            envelope = self._build_orchestrator_envelope(update, user_text)

        LOGGER.info("Gateway envelope created: %s", envelope.to_json())

        try:
            orchestrator_response_raw = await asyncio.to_thread(self._orchestrator_agent.handle_raw, envelope.to_json())
            orchestrator_response = AgentEnvelope.from_json(orchestrator_response_raw)
            response_text = self._extract_orchestrator_text(orchestrator_response)
        except Exception:
            LOGGER.exception("Gateway reasoning pipeline failed for chat_id=%s", envelope.payload.get("chat_id"))
            response_text = "Jarvis reasoning core failed for this message. Please retry."

        await update.message.reply_text(response_text)

    async def handle_error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        if context.error is None:
            LOGGER.error("Telegram application error with unknown exception. Update: %s", update)
            return
        LOGGER.error(
            "Telegram application error. Update: %s. Error: %s",
            update,
            context.error,
            exc_info=(type(context.error), context.error, context.error.__traceback__),
        )

    def build_application(self) -> Application:
        application = ApplicationBuilder().token(self._bot_token).build()
        application.add_handler(CommandHandler("start", self.handle_start))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text))
        application.add_error_handler(self.handle_error)
        return application

    def run(self) -> None:
        LOGGER.info("Starting TelegramGatewayAgent long polling.")
        application = self.build_application()
        application.run_polling(drop_pending_updates=True)
