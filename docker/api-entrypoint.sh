#!/bin/sh
# The API container's start. Runs in the checkout, mounted at its own path.
set -eu
[ -f pyproject.toml ] && [ -d src/agentic_ml ] || {
  echo "api-entrypoint: $(pwd) isn't the checkout; compose.yaml mounts it at its own path" >&2
  exit 64
}
# v1's client calls Ollama at 127.0.0.1:11434, in v1's code: forward it to the host's Ollama.
socat TCP-LISTEN:11434,bind=127.0.0.1,fork,reuseaddr "TCP:${OLLAMA_UPSTREAM}" &
# the checkout belongs to the host's user; git only reads it here
git config --global --add safe.directory "$(pwd)"
mkdir -p "${TMPDIR:?compose.yaml sets TMPDIR inside the checkout}"
export PYTHONPATH="$(pwd)/src"
exec python -c 'import sys; from agentic_ml.cli import main; sys.argv[0] = "agentic-ml"; sys.exit(main())' "$@"
