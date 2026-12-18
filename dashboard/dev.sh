#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
if ! curl -fsS --max-time 2 http://127.0.0.1:8765/api/data/index.json >/dev/null; then
  .venv-ml/bin/python -m tools.dashboard_server &
  api_pid=$!
  trap 'kill "$api_pid" 2>/dev/null || true' EXIT
fi
cd dashboard
./node_modules/.bin/vite --host 127.0.0.1 "$@"
