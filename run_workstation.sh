#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Starting CorridorSense v2.0 Workstation on http://127.0.0.1:8000 ..."
echo "Press Ctrl+C to stop."
exec .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
