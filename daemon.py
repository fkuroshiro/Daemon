"""
daemon.py
Daemon — entry point.
"""

import logging
import yaml
from core.brain import DaemonBrain

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("daemon")


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    logger.info("Daemon initializing...")
    config = load_config()
    brain = DaemonBrain(config)
    logger.info("Daemon ready. Type 'quit' to exit.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "bye"):
                brain.memory.save_session(brain.history)  # ← save on exit
                logger.info("Daemon shutting down.")
                break

            response = brain.think(user_input)
            print(f"\nDaemon: {response}")

        except KeyboardInterrupt:
            brain.memory.save_session(brain.history)  # ← save on Ctrl+C too
            logger.info("Daemon shutting down.")
            break


if __name__ == "__main__":
    main()