"""Slice 68 tests: Multi-agent shared Studio safety (project-scoped queue, cancel, GPU guard wait, MCP & SKILL parity)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def _isolate_studio_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    jobs_root = tmp_path / "studio_jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", tmp_path / "projects")
    monkeypatch.setattr(ui_server, "UI_KITS_ROOT", tmp_path / "ui_kits")
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", tmp_path / "world_kits")
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", tmp_path / "vfx_kits")
    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", tmp_path / "audio_kits")
    monkeypatch.setattr(ui_server, "VOICE_IDENTITIES_ROOT", tmp_path / "voice_identities")
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", tmp_path / "directional_characters")
    monkeypatch.setattr(ui_server, "SCENES_ROOT", tmp_path / "scenes")
    monkeypatch.setattr(ui_server, "STAGED_EDITS_ROOT", tmp_path / "_staged_edits")
    monkeypatch.setattr(ui_server, "OUTPUT_ROOT", tmp_path)
    return jobs_root


def test_slice68_coalescing_never_merges_across_projects(tmp_path: Path) -> None:
    m_a = tmp_path / "anim_a.json"
    m_b = tmp_path / "anim_b.json"
    m_a2 = tmp_path / "anim_a2.json"
    for p in (m_a, m_b, m_a2):
        p.write_text(json.dumps({"animations": [{"name": p.stem}]}), encoding="utf-8")

    # Directional gpu_wan items across two projects
    d1 = {"job_id": "d1", "kind": "directional_character", "project_id": "proj_a", "status": "queued", "extra_args": ["k1", "--anim-mode", "gpu_wan"]}
    d2 = {"job_id": "d2", "kind": "directional_character", "project_id": "proj_b", "status": "queued", "extra_args": ["k2", "--anim-mode", "gpu_wan"]}
    d3 = {"job_id": "d3", "kind": "directional_character", "project_id": "proj_a", "status": "queued", "extra_args": ["k3", "--anim-mode", "gpu_wan"]}
    dir_batch = ui_server._collect_coalescable_dir_batch([d1, d2, d3], d1)
    assert [it["job_id"] for it in dir_batch] == ["d1", "d3"]

    # Animation items across two projects
    a1 = {"job_id": "a1", "kind": "animations", "project_id": "proj_a", "status": "queued", "manifest_path": str(m_a)}
    a2 = {"job_id": "a2", "kind": "animations", "project_id": "proj_b", "status": "queued", "manifest_path": str(m_b)}
    a3 = {"job_id": "a3", "kind": "animations", "project_id": "proj_a", "status": "queued", "manifest_path": str(m_a2)}
    anim_batch = ui_server._collect_coalescable_anim_batch([a1, a2, a3], a1)
    assert [it["job_id"] for it in anim_batch] == ["a1", "a3"]

    # VFX items across two projects
    v1 = {"job_id": "v1", "kind": "vfx_kit", "project_id": "proj_a", "status": "queued", "extra_args": ["vk1"], "summary_path": str(tmp_path / "s1.json")}
    v2 = {"job_id": "v2", "kind": "vfx_kit", "project_id": "proj_b", "status": "queued", "extra_args": ["vk2"], "summary_path": str(tmp_path / "s2.json")}
    v3 = {"job_id": "v3", "kind": "vfx_kit", "project_id": "proj_a", "status": "queued", "extra_args": ["vk3"], "summary_path": str(tmp_path / "s3.json")}
    vfx_batch = ui_server._collect_coalescable_vfx_batch([v1, v2, v3], v1)
    assert [it["job_id"] for it in vfx_batch] == ["v1", "v3"]


@pytest.mark.asyncio
async def test_slice68_queue_visibility_and_scoped_cancel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    jobs_root = _isolate_studio_roots(monkeypatch, tmp_path)
    state = ui_server.StudioState()
    state.queue_paused = True

    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        st = await (await client.get("/api/state")).json()
        assert st["server_version"] == "0.69.0"
        assert st["schema_version"] == 69
        assert st["capabilities"]["multi_agent_queue_isolation"] is True

        # Active running job owned by proj_b + queued items across proj_a and proj_b
        state.queue_items = [
            {
                "job_id": "job_active_b",
                "project_id": "proj_b",
                "kind": "stills",
                "items_total": 1,
                "extra_args": [],
                "status": "running",
                "created_at": 100.0,
            }
        ]
        state.job["running"] = True
        state.job["job_id"] = "job_active_b"
        state.job["project_id"] = "proj_b"

        q1 = await state.enqueue_batch_job(
            job_id="job_q_a1",
            kind="stills",
            items_total=2,
            manifest_path=jobs_root / "job_q_a1" / "manifest.json",
            summary_path=jobs_root / "job_q_a1" / "batch_summary.json",
            extra_args=[],
            project_id="proj_a",
        )
        assert q1["queue_status"] == "paused"
        assert q1["queue_position"] == 1
        assert q1["jobs_ahead"] == 1
        assert q1["active_job_id"] == "job_active_b"
        assert q1["active_job_project_id"] == "proj_b"

        q2 = await state.enqueue_batch_job(
            job_id="job_q_b2",
            kind="stills",
            items_total=1,
            manifest_path=jobs_root / "job_q_b2" / "manifest.json",
            summary_path=jobs_root / "job_q_b2" / "batch_summary.json",
            extra_args=[],
            project_id="proj_b",
        )
        assert q2["queue_position"] == 2
        assert q2["jobs_ahead"] == 2

        # /api/queue global and project-filtered
        r_q_all = await client.get("/api/queue")
        assert r_q_all.status == 200
        d_all = await r_q_all.json()
        assert d_all["active_job_project_id"] == "proj_b"
        assert d_all["queued_count"] == 2

        r_q_a = await client.get("/api/queue", params={"project_id": "proj_a"})
        d_a = await r_q_a.json()
        assert d_a["project_id"] == "proj_a"
        assert d_a["project_queued_count"] == 1
        assert len(d_a["items"]) == 1
        assert d_a["items"][0]["job_id"] == "job_q_a1"
        assert d_a["items"][0]["queue_position"] == 1

        # /api/job_state?job_id=...
        r_js = await client.get("/api/job_state", params={"job_id": "job_q_b2"})
        d_js = await r_js.json()
        assert d_js["queue_position"] == 2
        assert d_js["jobs_ahead"] == 2
        assert d_js["active_job_id"] == "job_active_b"
        assert d_js["active_job_project_id"] == "proj_b"
        assert d_js["queried_project_id"] == "proj_b"

        # Scoped DELETE /api/queue/{job_id}?project_id=... rejects mismatched project
        r_del_bad = await client.delete("/api/queue/job_q_a1", params={"project_id": "proj_b"})
        assert r_del_bad.status == 409
        assert (await r_del_bad.json())["error"] == "queued_project_mismatch"

        # Scoped POST /api/cancel rejects wrong job_id and wrong project_id
        r_c_bad_jid = await client.post("/api/cancel", json={"jobId": "wrong_job", "projectId": "proj_b"})
        assert r_c_bad_jid.status == 409
        assert (await r_c_bad_jid.json())["error"] == "active_job_mismatch"
        assert state.job["running"] is True

        r_c_bad_pid = await client.post("/api/cancel", json={"projectId": "proj_a"})
        assert r_c_bad_pid.status == 409
        assert (await r_c_bad_pid.json())["error"] == "active_project_mismatch"
        assert state.job["running"] is True

        # Scoped cancelAll for proj_a leaves proj_b active and proj_b queued intact
        r_c_proj_a = await client.post("/api/cancel", json={"projectId": "proj_a", "cancelAll": True})
        assert r_c_proj_a.status == 200
        d_ca = await r_c_proj_a.json()
        assert d_ca["cancelled_active"] is False
        assert d_ca["cancelled_queued_count"] == 1
        assert state.job["running"] is True
        statuses = {it["job_id"]: it["status"] for it in state.queue_items}
        assert statuses == {"job_active_b": "running", "job_q_a1": "cancelled", "job_q_b2": "queued"}

        # Matching DELETE /api/queue/job_q_b2?project_id=proj_b succeeds
        r_del_ok = await client.delete("/api/queue/job_q_b2", params={"project_id": "proj_b"})
        assert r_del_ok.status == 200

        # Matching active job_id + project_id cancels active job
        r_c_match = await client.post("/api/cancel", json={"jobId": "job_active_b", "projectId": "proj_b"})
        assert r_c_match.status == 200
        d_cm = await r_c_match.json()
        assert d_cm["cancelled_active"] is True
        assert state.job["running"] is False

        # Unscoped POST /api/cancel (Web UI compatibility) still works on active jobs
        state.queue_items.append({
            "job_id": "job_ui_stop",
            "project_id": "proj_x",
            "kind": "stills",
            "items_total": 1,
            "extra_args": [],
            "status": "running",
            "created_at": 200.0,
        })
        state.job["running"] = True
        state.job["job_id"] = "job_ui_stop"
        state.job["project_id"] = "proj_x"
        r_c_ui = await client.post("/api/cancel", json={})
        assert r_c_ui.status == 200
        assert (await r_c_ui.json())["cancelled_active"] is True
        assert state.job["running"] is False


@pytest.mark.asyncio
async def test_slice68_gpu_guard_wait_for_gpu_s(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _isolate_studio_roots(monkeypatch, tmp_path)

    async def _noop_unload(_state):
        return False

    monkeypatch.setattr(ui_server, "_unload_audio_service_best_effort", _noop_unload)
    monkeypatch.setattr(
        ui_server.ai_inpaint,
        "stage_ai_edit",
        lambda *a, **kw: {"ok": True, "edit_id": "edit_wait_ok", "status": "staged"},
    )

    state = ui_server.StudioState()
    state.job["running"] = True
    state.job["job_id"] = "batch_holder_1"
    state.job["project_id"] = "proj_holder"

    app = ui_server.build_app(state)
    payload_base = {
        "target": {"target_type": "job_still", "source_id": "job1", "item_id": "still:hero"},
        "prompt": "clean gauntlet",
        "maskRects": [{"x": 0, "y": 0, "w": 8, "h": 8}],
        "simulateOffline": False,
    }
    async with TestClient(TestServer(app)) as client:
        # 1. Default waitForGpuS=0 -> immediate 409 with busy_job_id / busy_project_id
        r0 = await client.post("/api/workbench/inpaint/preview", json=payload_base)
        assert r0.status == 409
        d0 = await r0.json()
        assert d0["error"] == "gpu_busy"
        assert d0["busy_job_id"] == "batch_holder_1"
        assert d0["busy_project_id"] == "proj_holder"
        assert "GPU is busy running" in d0["message"]

        # 2. Short waitForGpuS while still busy -> 409 after waiting
        r_short = await client.post("/api/workbench/inpaint/preview", json={**payload_base, "waitForGpuS": 0.1})
        assert r_short.status == 409
        d_short = await r_short.json()
        assert d_short["error"] == "gpu_busy"
        assert d_short["waited_s"] >= 0.05

        # 3. waitForGpuS=2.0 while background task releases GPU after 0.12s -> 200
        async def _release_gpu():
            await asyncio.sleep(0.12)
            state.job["running"] = False

        releaser = asyncio.create_task(_release_gpu())
        r_ok = await client.post("/api/workbench/inpaint/preview", json={**payload_base, "waitForGpuS": 2.0})
        await releaser
        assert r_ok.status == 200
        d_ok = await r_ok.json()
        assert d_ok["edit_id"] == "edit_wait_ok"


def test_slice68_mcp_forwarding_and_skill_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(mcp_server.TOOLS) == 126

    captured: list[tuple[str, str, dict | None]] = []

    def _fake_http(path: str, method: str = "GET", body: dict | None = None):
        captured.append((method, path, body))
        if path == "/api/state":
            return {"server_version": "0.69.0", "schema_version": 69, "capabilities": {}, "telemetry": {}, "comfy": {}, "job": {}, "queue": {}}
        if path.startswith("/api/job_state"):
            return {
                "job": {"running": True, "job_id": "other_active", "project_id": "proj_other"},
                "queue": {"active_job_id": "other_active", "active_job_project_id": "proj_other", "items": []},
                "queried_item": {"job_id": "my_q_job", "project_id": "proj_mine", "status": "queued"},
                "queue_position": 2,
                "jobs_ahead": 2,
                "queried_project_id": "proj_mine",
                "active_job_id": "other_active",
                "active_job_project_id": "proj_other",
            }
        if path.startswith("/api/job_assets/"):
            return {"assets": [], "summary": {}}
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)

    st = mcp_server._handle_tool_call("get_studio_status", {})
    assert st["mcp_schema_version"] == 69

    mcp_server._handle_tool_call("manage_queue", {"action": "status", "project_id": "proj_mine"})
    assert captured[-1] == ("GET", "/api/queue?project_id=proj_mine", None)

    mcp_server._handle_tool_call("manage_queue", {"action": "cancel_active", "job_id": "j1", "project_id": "proj_mine", "cancel_all": True})
    assert captured[-1] == ("POST", "/api/cancel", {"cancelAll": True, "jobId": "j1", "projectId": "proj_mine"})

    mcp_server._handle_tool_call("manage_queue", {"action": "remove_queued", "job_id": "j2", "project_id": "proj_mine"})
    assert captured[-1] == ("DELETE", "/api/queue/j2?project_id=proj_mine", None)

    mcp_server._handle_tool_call("ai_inpaint_preview", {"target_type": "job_still", "source_id": "s1", "prompt": "p", "wait_for_gpu_s": 45})
    assert captured[-1][1] == "/api/workbench/inpaint/preview" and captured[-1][2]["waitForGpuS"] == 45.0

    mcp_server._handle_tool_call("ai_outpaint_preview", {"target_type": "job_still", "source_id": "s1", "wait_for_gpu_s": 30})
    assert captured[-1][1] == "/api/workbench/outpaint/preview" and captured[-1][2]["waitForGpuS"] == 30.0

    mcp_server._handle_tool_call("ai_upscale_preview", {"target_type": "job_still", "source_id": "s1", "wait_for_gpu_s": 25})
    assert captured[-1][1] == "/api/workbench/upscale/preview" and captured[-1][2]["waitForGpuS"] == 25.0

    # wait_for_job reports queue position and owning active project on timeout
    monkeypatch.setattr(mcp_server.time, "sleep", lambda _s: None)
    tick = {"n": 0}

    def _fast_mono() -> float:
        tick["n"] += 1
        return 0.0 if tick["n"] <= 2 else 999.0

    monkeypatch.setattr(mcp_server.time, "monotonic", _fast_mono)
    res_wait = mcp_server._handle_tool_call("wait_for_job", {"job_id": "my_q_job", "timeout_s": 5})
    assert res_wait["timed_out"] is True
    assert res_wait["project_id"] == "proj_mine"
    assert res_wait["queue_position"] == 2
    assert res_wait["jobs_ahead"] == 2
    assert res_wait["active_job_id"] == "other_active"
    assert res_wait["active_job_project_id"] == "proj_other"

    # 3-way SKILL.md SHA-256 parity
    repo_skill = STUDIO_ROOT / "skills" / "game-asset-studio" / "SKILL.md"
    gemini_skill = Path.home() / ".gemini" / "config" / "skills" / "game-asset-studio" / "SKILL.md"
    codex_skill = Path.home() / ".codex" / "skills" / "game-asset-studio" / "SKILL.md"
    expected_sha = hashlib.sha256(repo_skill.read_bytes()).hexdigest()
    assert "Multi-Agent / Shared Studio Coordination (Slice 68)" in repo_skill.read_text(encoding="utf-8")
    if os.environ.get("STUDIO_CHECK_LOCAL_SKILL_MIRRORS") == "1":
        for mirror in (gemini_skill, codex_skill):
            if mirror.is_file():
                assert hashlib.sha256(mirror.read_bytes()).hexdigest() == expected_sha
