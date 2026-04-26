# Daemon

> A personal AI assistant built with Python and Claude API.

Daemon is a voice-activated AI assistant designed to be modular,
extensible, and deeply personal. Named after both the mythological
concept of a personal guiding spirit and the Unix background process.

## Stack
- **Brain**: Claude API (primary) + Ollama/Qwen3 (local fallback)
- **STT**: OpenAI Whisper
- **TTS**: pyttsx3 (ElevenLabs planned)
- **Wake word**: Picovoice Porcupine ("Hey Daemon")
- **Memory**: Short-term (conversation) + Long-term (ChromaDB)
- **Platform**: Ubuntu 26.04, Python 3.13

## Setup
\`\`\`bash
git clone git@github.com:username/daemon.git
cd daemon
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in your API keys in .env
python daemon.py
\`\`\`

## Architecture
\`\`\`
Voice Input → Wake Word → STT → Brain (LLM) → Tools → TTS → Voice Output
                                     ↕
                                  Memory
\`\`\`

## Roadmap
- [x] Project structure
- [ ] Brain (Claude API + Ollama)
- [ ] Wake word detection
- [ ] Voice I/O
- [ ] Memory system
- [ ] Tools: system, web, weather
- [ ] Fine-tuned local model
\`\`\`