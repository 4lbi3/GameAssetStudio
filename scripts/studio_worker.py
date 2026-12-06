#!/usr/bin/env python3
"""Persistent warm worker for GameAssetStudio batch jobs (eliminates cold Python/import startup).

Protocol (line-delimited JSON on stdin/stdout):
- On startup: emits {"event": "ready", "pid": <int>}
- Commands read from stdin:
  * {"cmd": "ping"} -> {"event": "pong"}
  * {"cmd": "run_batch", "job_id": "...", "args": [...]}
      Streams {"event": "log", "job_id": "...", "line": "..."} per output line,
      then emits {"event": "done", "job_id": "...", "exit_code": <int>}
  * {"cmd": "shutdown"} -> {"event": "bye"} and exits 0
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import studio as studio_cli  # noqa: E402


class _JsonLineLogStream(io.TextIOBase):
    """Forward written lines as structured NDJSON log events over the preserved protocol pipe."""

    def __init__(self, proto_out: io.TextIOBase, job_id: str) -> None:
        super().__init__()
        self._proto_out = proto_out
        self._job_id = job_id
        self._buf = ""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            clean = line.rstrip("\r")
            if clean:
                _emit_proto(self._proto_out, {"event": "log", "job_id": self._job_id, "line": clean})
        return len(s)

    def flush(self) -> None:
        if self._buf:
            clean = self._buf.rstrip("\r\n")
            self._buf = ""
            if clean:
                _emit_proto(self._proto_out, {"event": "log", "job_id": self._job_id, "line": clean})


def _emit_proto(out_stream: io.TextIOBase, payload: dict[str, Any]) -> None:
    out_stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
    out_stream.flush()


def _execute_batch_command(job_id: str, args: list[str], proto_out: io.TextIOBase) -> int:
    stream = _JsonLineLogStream(proto_out, job_id)
    rc = 1
    try:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            rc = int(studio_cli.main(["batch", *[str(a) for a in args]]) or 0)
    except SystemExit as exc:
        code = exc.code
        rc = int(code) if isinstance(code, int) else (0 if code is None else 1)
    except Exception:
        stream.write(traceback.format_exc())
        rc = 1
    finally:
        stream.flush()
    return rc


def main() -> int:
    proto_out = sys.stdout
    # Keep subprocess child stdout pure JSON lines on protocol pipe even if libraries write elsewhere
    _emit_proto(proto_out, {"event": "ready", "pid": os.getpid()})

    while True:
        raw = sys.stdin.readline()
        if not raw:
            break
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _emit_proto(proto_out, {"event": "error", "error": f"invalid_json: {exc}"})
            continue
        if not isinstance(msg, dict):
            _emit_proto(proto_out, {"event": "error", "error": "command must be a JSON object"})
            continue

        cmd = str(msg.get("cmd") or "").strip().lower()
        if cmd == "ping":
            _emit_proto(proto_out, {"event": "pong"})
        elif cmd == "shutdown":
            _emit_proto(proto_out, {"event": "bye"})
            return 0
        elif cmd == "run_batch":
            job_id = str(msg.get("job_id") or "")
            args = list(msg.get("args") or [])
            rc = _execute_batch_command(job_id, args, proto_out)
            _emit_proto(proto_out, {"event": "done", "job_id": job_id, "exit_code": rc})
        else:
            _emit_proto(proto_out, {"event": "error", "error": f"unknown_cmd: {cmd}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
