#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
python_bin="${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}"
if [[ -x "$root/.venv/bin/python" ]]; then
  python_bin="$root/.venv/bin/python"
fi
exec "${python_bin:-python3}" "$root/scripts/start_studio.py" "$@"
