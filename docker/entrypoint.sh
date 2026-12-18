#!/usr/bin/env bash
# Starts the Scholar Agent app inside the container.
#
#   OPENAI_API_KEY  required, passed at run time (never stored in the image)
#   APP_PASSWORD    optional, visitors must enter it
#   DEMO_MINUTES    optional; if above 0, the app stops after that many minutes,
#                   and 'docker run --rm' then removes the container
set -euo pipefail
cd /app

if [ -z "${OPENAI_API_KEY:-}" ] || [[ "${OPENAI_API_KEY}" == sk-...* ]]; then
  echo "OPENAI_API_KEY is not set. Start the container with your key, for example:" >&2
  echo "  docker run --rm -p 8501:8501 -e OPENAI_API_KEY=sk-your-key scholar-agent:cpu" >&2
  exit 1
fi

# pipeline.serve starts loading the models, then runs Streamlit in the same process
app=(python -m pipeline.serve --server.address=0.0.0.0 --server.port=8501 --server.headless=true
     --server.fileWatcherType=none)

minutes="${DEMO_MINUTES:-0}"
if ! [[ "$minutes" =~ ^[0-9]+$ ]]; then
  echo "DEMO_MINUTES must be a whole number of minutes, not '$minutes'." >&2
  exit 1
fi

echo "Scholar Agent is starting; the models load in the background."
if [ "$minutes" -gt 0 ]; then
  export DEMO_ENDS_AT=$(( $(date +%s) + minutes * 60 ))
  echo "Demo mode: the app stops in ${minutes} minutes."
  # timeout forwards stop signals to the app and ends it when time is up
  exec timeout --signal=TERM --kill-after=15s "${minutes}m" "${app[@]}"
fi
exec "${app[@]}"
