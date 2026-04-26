"""
core/brain.py
Daemon's central intelligence — orchestrates LLM backends and conversation.
"""

import logging
from enum import Enum
from typing import Optional

import anthropic
from anthropic.types import MessageParam, TextBlock
import ollama
from dotenv import load_dotenv
import os

load_dotenv()
logger = logging.getLogger(__name__)


class Backend(Enum):
    CLAUDE = "claude"
    OLLAMA = "ollama"


class DaemonBrain:
    """
    Orchestrates communication with LLM backends.
    Primary: Claude API
    Fallback: Ollama (local)
    """

    SYSTEM_PROMPT = """You are Daemon, a personal AI assistant.
You are precise, direct, and loyal. You have access to tools and memory.
You communicate in English unless explicitly asked to switch languages.
You are running on Linux (Ubuntu 26.04) and are deeply integrated with your user's system.
Keep responses concise and actionable unless detail is specifically requested."""

    def __init__(self, config: dict):
        self.config = config
        self.history: list[dict] = []
        self.max_history = config.get("memory", {}).get("short_term_limit", 20)

        # Claude client
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set in .env")
        self.claude = anthropic.Anthropic(api_key=api_key)
        self.claude_model = config.get("llm", {}).get("claude_model", "claude-opus-4-6")

        # Ollama config
        self.ollama_model = config.get("llm", {}).get("local", "qwen3:14b")
        self.ollama_available = self._check_ollama()

        logger.info(f"Brain initialized | Claude: {self.claude_model} | "
                    f"Ollama: {self.ollama_model} ({'available' if self.ollama_available else 'unavailable'})")

    def _check_ollama(self) -> bool:
        """Check if Ollama is running and model is available."""
        try:
            models = ollama.list()
            available = any(self.ollama_model in m.model for m in models.models)
            if not available:
                logger.warning(f"Ollama model '{self.ollama_model}' not found. Run: ollama pull {self.ollama_model}")
            return available
        except Exception:
            logger.warning("Ollama not running. Start with: ollama serve")
            return False

    def _trim_history(self):
        """Keep history within limit, always preserve pairs (user+assistant)."""
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def think(self, user_input: str, backend: Optional[Backend] = None) -> str:
        """
        Process user input and return Daemon's response.
        Auto-selects backend if not specified.
        """
        self.history.append({"role": "user", "content": user_input})
        self._trim_history()

        # Auto-select backend
        if backend is None:
            primary = self.config.get("llm", {}).get("primary", "claude")
            if primary == "ollama" and self.ollama_available:
                backend = Backend.OLLAMA
            else:
                backend = Backend.CLAUDE

        try:
            if backend == Backend.CLAUDE:
                response = self._think_claude()
            else:
                response = self._think_ollama()
        except Exception as e:
            logger.error(f"Backend {backend.value} failed: {e}")
            # Fallback
            if backend == Backend.CLAUDE and self.ollama_available:
                logger.info("Falling back to Ollama")
                response = self._think_ollama()
            elif backend == Backend.OLLAMA:
                logger.info("Falling back to Claude")
                response = self._think_claude()
            else:
                response = "I encountered an error processing your request."

        self.history.append({"role": "assistant", "content": response})
        return response

    def _think_claude(self) -> str:
        """Send conversation to Claude API."""
        messages: list[MessageParam] = [
            MessageParam(role=msg["role"], content=msg["content"])
            for msg in self.history
        ]
        response = self.claude.messages.create(
            model=self.claude_model,
            max_tokens=self.config.get("llm", {}).get("max_tokens", 2048),
            system=self.SYSTEM_PROMPT,
            messages=messages,
        )
        block = response.content[0]
        if isinstance(block, TextBlock):
            return block.text
        return ""

    def _think_ollama(self) -> str:
        """Send conversation to local Ollama model."""
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}] + self.history
        response = ollama.chat(
            model=self.ollama_model,
            messages=messages,
        )
        return response.message.content or ""

    def clear_history(self):
        """Reset conversation history."""
        self.history = []
        logger.info("Conversation history cleared")

    def get_history(self) -> list[dict]:
        return self.history.copy()