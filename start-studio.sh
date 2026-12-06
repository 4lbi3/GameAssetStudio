#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Starting Game Asset Studio (ComfyUI :8188 | Studio UI :8190 | Audio Studio :8192)..."
docker compose up -d
echo "Studio ready at http://127.0.0.1:8190"
