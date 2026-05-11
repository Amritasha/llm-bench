#!/usr/bin/env bash
# Quick-start: installs Ollama and pulls the benchmark model.
# Run once before your first benchmark.

set -euo pipefail

MODEL="${1:-llama3.2:1b}"

echo "==> Checking for Ollama..."
if ! command -v ollama &>/dev/null; then
  echo "    Ollama not found. Installing..."
  curl -fsSL https://ollama.com/install.sh | sh
else
  echo "    Ollama already installed: $(ollama --version)"
fi

echo "==> Starting Ollama server in background..."
# If already running, skip — the wait loop below will confirm it's ready.
if curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; then
  echo "    Ollama already running."
  OLLAMA_PID=""
else
  ollama serve &>/dev/null &
  OLLAMA_PID=$!
fi

echo "    Waiting for API to be ready..."
_deadline=30
_elapsed=0
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
  if [ $_elapsed -ge $_deadline ]; then
    echo "ERROR: Ollama did not start within ${_deadline}s" >&2
    exit 1
  fi
  sleep 1
  _elapsed=$((_elapsed + 1))
done

echo "==> Pulling model: $MODEL"
ollama pull "$MODEL"

echo ""
echo "Setup complete. Run the benchmark with:"
echo "  python main.py"
echo ""
if [ -n "$OLLAMA_PID" ]; then
  echo "(Ollama is running as PID $OLLAMA_PID. Stop it with: kill $OLLAMA_PID)"
fi
