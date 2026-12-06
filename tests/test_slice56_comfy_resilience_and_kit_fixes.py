"""Slice 56 regression suite: ComfyUI HTTP timeout/retry resilience, queue idle
backoff after failure, pixel-art auto_pose_guide default, and Godot Combat Kit / shader skill docs.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_wait_for_prompt_and_ready_survive_transient_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio_cli.time, "sleep", lambda _s: None)

    calls = {"n": 0}

    def _fake_hist(url: str, data=None, timeout: int = 120):
        assert timeout >= 60
        calls["n"] += 1
        if calls["n"] <= 2:
            raise TimeoutError("simulated ComfyUI swap pause")
        return {"pid_1": {"outputs": {"9": {"images": [{"filename": "ok.png"}]}}}}

    monkeypatch.setattr(studio_cli, "http_json", _fake_hist)
    entry = studio_cli.wait_for_prompt("http://127.0.0.1:8188", "pid_1", timeout_s=30)
    assert calls["n"] == 3 and "outputs" in entry

    ready_calls = {"n": 0}

    def _fake_stats(url: str, data=None, timeout: int = 120):
        ready_calls["n"] += 1
        if ready_calls["n"] < 3:
            raise ConnectionError("busy")
        return {"system": {"os": "linux"}}

    monkeypatch.setattr(studio_cli, "http_json", _fake_stats)
    studio_cli._wait_for_comfy_ready("http://127.0.0.1:8188", max_wait_s=10.0, req_timeout=15)
    assert ready_calls["n"] == 3

    def _always_down(url: str, data=None, timeout: int = 120):
        raise TimeoutError("down")

    monkeypatch.setattr(studio_cli, "http_json", _always_down)
    with pytest.raises(TimeoutError):
        studio_cli._wait_for_comfy_ready("http://127.0.0.1:8188", max_wait_s=0.0, req_timeout=5)


@pytest.mark.asyncio
async def test_pixel_character_kit_auto_pose_guide_default_and_queue_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = tmp_path / "jobs"
    proj_root = tmp_path / "projects"
    chars_root = tmp_path / "characters"
    for d in (jobs_root, proj_root, chars_root):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", proj_root)
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", chars_root)

    src_job = "20261125_050000_fighter"
    (jobs_root / src_job).mkdir()
    Image.new("RGBA", (64, 64), (210, 90, 50, 255)).save(jobs_root / src_job / "kenji.png", "PNG")

    state = ui_server.StudioState()
    state.queue_paused = True

    # Offline http=None exits _wait_for_comfy_queue_idle immediately
    await state._wait_for_comfy_queue_idle(max_wait_s=5.0)

    # Active queue_running polls until cleared
    polls = {"n": 0}

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self.status = 200
            self._payload = payload

        async def json(self) -> dict:
            return self._payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args) -> bool:
            return False

    class _FakeHttp:
        def get(self, url: str, timeout=None):
            polls["n"] += 1
            return _FakeResp({"queue_running": [["x"]] if polls["n"] < 3 else []})

    state.http = _FakeHttp()  # type: ignore[assignment]
    await state._wait_for_comfy_queue_idle(max_wait_s=5.0, poll_s=0.01)
    assert polls["n"] == 3
    state.http = None

    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        # 1. Pixel-art character kit (pixelArtGrid=96) omits auto poseGuide by default
        r_px = await client.post(
            "/api/run/character_kit",
            json={
                "sourceJobId": src_job,
                "sourceFile": "kenji.png",
                "pixelArtGrid": 96,
                "poses": ["guard_block", "punch_strike"],
            },
        )
        assert r_px.status == 200
        m_px = json.loads((jobs_root / (await r_px.json())["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert all("poseGuide" not in f for f in m_px["fusions"])

        # 2. Explicit autoPoseGuide=True on pixelArtGrid=96 still honors caller opt-in
        r_opt = await client.post(
            "/api/run/character_kit",
            json={
                "sourceJobId": src_job,
                "sourceFile": "kenji.png",
                "pixelArtGrid": 96,
                "autoPoseGuide": True,
                "poses": ["punch_strike"],
            },
        )
        assert r_opt.status == 200
        m_opt = json.loads((jobs_root / (await r_opt.json())["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert "poseGuide" in m_opt["fusions"][0]

        # 3. Painted/HD-2D humanoid (pixelArtGrid=0) still enables autoPoseGuide by default
        r_hd = await client.post(
            "/api/run/character_kit",
            json={
                "sourceJobId": src_job,
                "sourceFile": "kenji.png",
                "pixelArtGrid": 0,
                "poses": ["punch_strike"],
            },
        )
        assert r_hd.status == 200
        m_hd = json.loads((jobs_root / (await r_hd.json())["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert "poseGuide" in m_hd["fusions"][0]


def test_godot_polish_skill_documents_combat_kit_and_atlas_unpack() -> None:
    gd_skill = (ROOT / "skills" / "godot4-2d-polish-and-shaders" / "SKILL.md").read_text(encoding="utf-8")
    gd_ref = (ROOT / "skills" / "godot4-2d-polish-and-shaders" / "references" / "shaders_and_juice.md").read_text(encoding="utf-8")
    assert "GodotCombatKit" in gd_skill
    assert "unpack_atlas_frame" in gd_skill and "unpack_atlas_frame" in gd_ref
