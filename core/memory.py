"""
core/memory.py
Daemon's memory system.
Short-term: in-memory conversation history (handled by brain.py)
Long-term: persistent storage — JSON now, ChromaDB later for semantic search
"""

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class DaemonMemory:
    """
    Manages Daemon's persistent memory across sessions.
    
    Structure on disk:
    data/memory/
    ├── sessions/
    │   ├── 2026-04-26_session_<uuid>.json
    │   └── ...
    └── facts.json   ← long-term facts Daemon should always remember
    """

    def __init__(self, config: dict):
        base_path = Path(config.get("memory", {}).get("persist_path", "data/memory"))
        self.sessions_path = base_path / "sessions"
        self.facts_path = base_path / "facts.json"

        # Create dirs if they don't exist
        self.sessions_path.mkdir(parents=True, exist_ok=True)

        # Current session
        self.session_id = str(uuid.uuid4())[:8]
        self.session_start = datetime.now()
        self.session_file = self.sessions_path / (
            f"{self.session_start.strftime('%Y-%m-%d')}_session_{self.session_id}.json"
        )

        # Load persistent facts
        self.facts: dict = self._load_facts()

        logger.info(f"Memory initialized | Session: {self.session_id} | "
                    f"Facts loaded: {len(self.facts)}")

    # ── Session persistence ──────────────────────────────────────────────────

    def save_session(self, history: list[dict]) -> None:
        """Save current conversation history to disk."""
        if not history:
            return

        session_data = {
            "session_id": self.session_id,
            "started_at": self.session_start.isoformat(),
            "ended_at": datetime.now().isoformat(),
            "message_count": len(history),
            "messages": history,
        }

        with open(self.session_file, "w", encoding="utf-8") as f:
            json.dump(session_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Session saved: {self.session_file.name} "
                    f"({len(history)} messages)")

    def load_last_session(self) -> list[dict]:
        """Load the most recent session's messages for context continuity."""
        sessions = sorted(self.sessions_path.glob("*.json"), reverse=True)

        # Skip current session file if it already exists
        sessions = [s for s in sessions if self.session_id not in s.name]

        if not sessions:
            logger.info("No previous sessions found")
            return []

        with open(sessions[0], "r", encoding="utf-8") as f:
            data = json.load(f)

        messages = data.get("messages", [])
        logger.info(f"Loaded last session: {sessions[0].name} "
                    f"({len(messages)} messages)")
        return messages

    def list_sessions(self) -> list[dict]:
        """Return metadata of all saved sessions."""
        sessions = []
        for path in sorted(self.sessions_path.glob("*.json"), reverse=True):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            sessions.append({
                "file": path.name,
                "session_id": data.get("session_id"),
                "started_at": data.get("started_at"),
                "message_count": data.get("message_count", 0),
            })
        return sessions

    # ── Long-term facts ──────────────────────────────────────────────────────

    def _load_facts(self) -> dict:
        """Load persistent facts from disk."""
        if not self.facts_path.exists():
            return {}
        with open(self.facts_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_facts(self) -> None:
        """Persist facts to disk."""
        with open(self.facts_path, "w", encoding="utf-8") as f:
            json.dump(self.facts, f, indent=2, ensure_ascii=False)

    def remember(self, key: str, value: str) -> None:
        """Store a long-term fact. Example: remember('user_name', 'Dominik')"""
        self.facts[key] = {
            "value": value,
            "stored_at": datetime.now().isoformat(),
        }
        self._save_facts()
        logger.info(f"Fact stored: '{key}' = '{value}'")

    def recall(self, key: str) -> str | None:
        """Retrieve a long-term fact by key."""
        entry = self.facts.get(key)
        return entry["value"] if entry else None

    def forget(self, key: str) -> bool:
        """Remove a long-term fact."""
        if key in self.facts:
            del self.facts[key]
            self._save_facts()
            logger.info(f"Fact forgotten: '{key}'")
            return True
        return False

    def get_facts_as_context(self) -> str:
        """
        Format all facts as a string to inject into system prompt.
        Daemon will always 'know' these things.
        """
        if not self.facts:
            return ""
        lines = ["[Persistent memory — facts you always know:]"]
        for key, entry in self.facts.items():
            lines.append(f"  - {key}: {entry['value']}")
        return "\n".join(lines)