"""
core/brain.py
Daemon's central intelligence — orchestrates LLM backends and conversation.
"""

import logging
from enum import Enum
from typing import Optional

import anthropic
from anthropic.types import MessageParam, TextBlock, ToolParam
from typing import Any

import ollama
from dotenv import load_dotenv
import os

from core.memory import DaemonMemory

def make_tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> ToolParam:
    return ToolParam(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": required,
        }
    )

MEMORY_TOOLS: list[ToolParam] = [
    make_tool(
        name="remember",
        description="Store a fact in long-term memory. Use when user shares something important — name, preferences, personal facts.",
        properties={
            "key": {"type": "string", "description": "Short identifier, e.g. 'user_name', 'user_os'"},
            "value": {"type": "string", "description": "The value to store"},
        },
        required=["key", "value"]
    ),
    make_tool(
        name="recall",
        description="Retrieve a specific fact from long-term memory by key.",
        properties={
            "key": {"type": "string", "description": "The key to look up"},
        },
        required=["key"]
    ),
    make_tool(
        name="forget",
        description="Remove a fact from long-term memory.",
        properties={
            "key": {"type": "string", "description": "The key to remove"},
        },
        required=["key"]
    ),
]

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
        
        # Memory
        self.memory = DaemonMemory(config)
        
        # Optionally resume last session
        if config.get("memory", {}).get("resume_last_session", False):
            self.history = self.memory.load_last_session()

    @property
    def _system_prompt(self) -> str:
        """Dynamic system prompt — injects persistent facts."""
        base = self.SYSTEM_PROMPT
        facts = self.memory.get_facts_as_context()
        return f"{base}\n\n{facts}" if facts else base
    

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

    def think(self, user_input: str, backend: Backend | None = None) -> str:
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
        """Send conversation to Claude API with tool support."""
        from anthropic.types import MessageParam, TextBlock, ToolUseBlock

        messages: list[MessageParam] = [
            MessageParam(role=msg["role"], content=msg["content"])
            for msg in self.history
        ]

        response = self.claude.messages.create(
            model=self.claude_model,
            max_tokens=self.config.get("llm", {}).get("max_tokens", 2048),
            system=self._system_prompt,
            messages=messages,
            tools=MEMORY_TOOLS,
        )

        # Handle tool use
        if response.stop_reason == "tool_use":
            tool_results = []
            text_parts = []

            for block in response.content:
                if isinstance(block, ToolUseBlock):
                    result = self._handle_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
                elif isinstance(block, TextBlock):
                    text_parts.append(block.text)

            # Send tool results back to Claude for final response
            messages.append(MessageParam(role="assistant", content=response.content))
            messages.append(MessageParam(role="user", content=tool_results))

            follow_up = self.claude.messages.create(
                model=self.claude_model,
                max_tokens=self.config.get("llm", {}).get("max_tokens", 2048),
                system=self._system_prompt,
                messages=messages,
                tools=MEMORY_TOOLS,
            )

            for block in follow_up.content:
                if isinstance(block, TextBlock):
                    return block.text

        # Normal response
        for block in response.content:
            if isinstance(block, TextBlock):
                return block.text

        return ""

    def _handle_tool(self, name: str, inputs: dict) -> str:
        """Execute a memory tool call."""
        if name == "remember":
            self.memory.remember(inputs["key"], inputs["value"])
            return f"Stored: {inputs['key']} = {inputs['value']}"
        elif name == "recall":
            value = self.memory.recall(inputs["key"])
            return value if value else f"No memory found for key '{inputs['key']}'"
        elif name == "forget":
            success = self.memory.forget(inputs["key"])
            return f"Forgotten: {inputs['key']}" if success else f"Key '{inputs['key']}' not found"
        return "Unknown tool"

    def _think_ollama(self) -> str:
        """Send conversation to local Ollama model."""
        # Inject facts into system prompt so Ollama knows them
        messages = [{"role": "system", "content": self._system_prompt}] + self.history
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