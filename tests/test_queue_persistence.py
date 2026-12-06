"""Unit tests for persistent FIFO queue recovery semantics (studio_ui/server.py)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

STUDIO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = STUDIO_ROOT / "studio_ui"
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

import server as studio_server  # noqa: E402


def test_queue_recovery_marks_running_interrupted_and_keeps_queued_and_complete(
    tmp_path: Path,
    monkeypatch,
) -> None:
    jobs_root = tmp_path / "studio_jobs"
    jobs_root.mkdir(parents=True)
    queue_file = jobs_root / "_queue.json"
    initial_payload = {
        "paused": True,
        "items": [
            {
                "job_id": "20261122_000001_done",
                "kind": "stills",
                "items_total": 1,
                "status": "complete",
                "created_at": 100.0,
            },
            {
                "job_id": "20261122_000002_inflight",
                "kind": "stills",
                "items_total": 1,
                "status": "running",
                "created_at": 200.0,
                "started_at": 201.0,
            },
            {
                "job_id": "20261122_000003_pending",
                "kind": "fusions",
                "items_total": 3,
                "status": "queued",
                "created_at": 300.0,
            },
        ],
    }
    queue_file.write_text(json.dumps(initial_payload, indent=2), encoding="utf-8")

    monkeypatch.setattr(studio_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(studio_server, "QUEUE_FILE", queue_file)
    monkeypatch.setattr(studio_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(studio_server, "_check_models_status", lambda: {})

    state = studio_server.StudioState()

    assert state.queue_paused is True
    by_id = {it["job_id"]: it for it in state.queue_items}
    assert by_id["20261122_000001_done"]["status"] == "complete"
    assert by_id["20261122_000002_inflight"]["status"] == "interrupted"
    assert "restart" in by_id["20261122_000002_inflight"]["error"].lower()
    assert by_id["20261122_000003_pending"]["status"] == "queued"

    # Also verify _list_jobs_sync safely ignores _queue.json / _queue.json.tmp
    (jobs_root / "_queue.json.tmp").write_text("{}", encoding="utf-8")
    (jobs_root / "20261122_000001_done").mkdir(exist_ok=True)
    listed = studio_server._list_jobs_sync()
    assert [j["job_id"] for j in listed] == ["20261122_000001_done"]

    reloaded = json.loads(queue_file.read_text(encoding="utf-8"))
    assert reloaded["paused"] is True
    assert any(it["job_id"] == "20261122_000002_inflight" and it["status"] == "interrupted" for it in reloaded["items"])
