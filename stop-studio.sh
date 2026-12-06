#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Stopping Game Asset Studio and releasing GPU VRAM..."
docker compose down
