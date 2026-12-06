"""Slice 58 suite: truthful wait_for_job/status, VFX batch contact sheets, scoped prompts, and dual-track skills."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import character_identity, projects, style_guide, vfx_kit  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


@pytest.mark.asyncio
async def test_api_state_and_job_state_queried_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", tmp_path / "projects")
    monkeypatch.setattr(ui_server, "PROFILES_DIR", tmp_path / "profiles")
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", tmp_path / "vfx_kits")
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", tmp_path / "world_kits")
    monkeypatch.setattr(ui_server, "UI_KITS_ROOT", tmp_path / "ui_kits")
    monkeypatch.setattr(ui_server, "UI_LAYOUTS_ROOT", tmp_path / "ui_layouts")
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", tmp_path / "dir_kits")
    monkeypatch.setattr(ui_server, "MODULAR_CHARS_ROOT", tmp_path / "mod_chars")
    monkeypatch.setattr(ui_server, "ANIMATION_RIGS_ROOT", tmp_path / "rigs")
    monkeypatch.setattr(ui_server, "SCENES_ROOT", tmp_path / "scenes")

    state = ui_server.StudioState()
    state.queue_items = [
        {"job_id": f"job_{i:02d}", "kind": "stills", "status": "complete", "created_at": float(i)}
        for i in range(45)
    ]
    state.queue_items[0]["status"] = "failed"
    state.queue_items[0]["error"] = "OOM during sampling"
    app = ui_server.build_app(state)

    async with TestClient(TestServer(app)) as client:
        r_state = await client.get("/api/state")
        assert r_state.status == 200
        d_state = await r_state.json()
        assert d_state["server_version"] == ui_server.STUDIO_VERSION
        assert d_state["schema_version"] == ui_server.SCHEMA_VERSION
        assert d_state["capabilities"]["max_cell_size"] == 512

        # job_00 is outside the last-40 snapshot window, but ?job_id= returns it cleanly
        r_js = await client.get("/api/job_state?job_id=job_00")
        assert r_js.status == 200
        d_js = await r_js.json()
        assert d_js["queried_item"]["job_id"] == "job_00"
        assert d_js["queried_item"]["status"] == "failed"
        assert d_js["queried_item"]["error"] == "OOM during sampling"


def test_mcp_wait_for_job_truthful_terminal_status(monkeypatch: pytest.MonkeyPatch) -> None:
    def _mock_factory(terminal_status: str, error_text: str | None = None):
        def _fake_http(path: str, method: str = "GET", body: Any = None) -> Any:
            if path.startswith("/api/job_state"):
                return {
                    "job": {"running": False, "job_id": "other_job", "stage": "idle"},
                    "queue": {"paused": False, "items": []},
                    "queried_item": {
                        "job_id": "target_job",
                        "status": terminal_status,
                        "error": error_text,
                    },
                }
            if path.startswith("/api/job_assets/"):
                return {"assets": [], "review_counts": {}, "log_tail": []}
            if path == "/api/state":
                return {
                    "server_version": "0.58.0",
                    "schema_version": 58,
                    "capabilities": {"max_cell_size": 512},
                    "telemetry": {},
                    "comfy": {},
                    "job": {},
                    "queue": {},
                }
            if path == "/api/packs":
                return {"packs": []}
            raise AssertionError(f"Unexpected path: {path}")

        return _fake_http

    monkeypatch.setattr(mcp_server, "_http_json", _mock_factory("failed", "Comfy worker exited 1"))
    res_fail = mcp_server._handle_tool_call("wait_for_job", {"job_id": "target_job", "timeout_s": 5})
    assert res_fail["ok"] is False
    assert res_fail["completed"] is False
    assert res_fail["status"] == "failed"
    assert res_fail["error"] == "Comfy worker exited 1"

    monkeypatch.setattr(mcp_server, "_http_json", _mock_factory("interrupted", "Interrupted by container restart"))
    res_int = mcp_server._handle_tool_call("wait_for_job", {"job_id": "target_job", "timeout_s": 5})
    assert res_int["ok"] is False
    assert res_int["completed"] is False
    assert res_int["status"] == "interrupted"

    monkeypatch.setattr(mcp_server, "_http_json", _mock_factory("complete", None))
    res_ok = mcp_server._handle_tool_call("wait_for_job", {"job_id": "target_job", "timeout_s": 5})
    assert res_ok["ok"] is True
    assert res_ok["completed"] is True
    assert res_ok["status"] == "complete"

    res_st = mcp_server._handle_tool_call("get_studio_status", {})
    assert res_st["server_version"] == "0.58.0"
    assert res_st["schema_version"] == 58
    assert res_st["mcp_schema_version"] >= 58
    assert res_st["capabilities"]["max_cell_size"] == 512


def test_vfx_batch_contact_sheet_renders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs_root = tmp_path / "jobs"
    vfx_root = tmp_path / "vfx_kits"
    jobs_root.mkdir(parents=True)
    vfx_root.mkdir(parents=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", vfx_root)

    kit = vfx_kit.create_vfx_kit(
        vfx_root,
        name="Ink Splash",
        kit_id="ink_splash",
        generation_mode="fast_kinematics",
        generate_gpu=False,
    )
    job_id = "20261126_083000_vfx_batch"
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True)
    (jdir / "vfx_batch_spec.json").write_text(
        json.dumps({"kits": [{"kit_id": kit["id"]}]}),
        encoding="utf-8",
    )

    sheet_res = ui_server._build_job_contact_sheet_sync(job_id)
    assert sheet_res["ok"] is True
    assert sheet_res["asset_count"] == 1
    assert (jdir / "_contact_sheet.png").is_file()
    with Image.open(jdir / "_contact_sheet.png") as im:
        assert im.width >= 192 and im.height >= 192


def test_scoped_prompt_composition_garments_and_portraits() -> None:
    ident = {
        "name": "Iron Monk",
        "equipment": ["red apron", "white floral blouse", "black boots", "wooden ladle"],
        "anatomy_traits": ["human woman"],
    }
    prompts, neg = character_identity.build_identity_pose_prompts(ident, ["punch_strike", "hurt_pose"])
    punch = prompts["punch_strike"].lower()
    assert "actively wielding and keeping wooden ladle clearly visible in the hands" in punch
    assert "wearing red apron and white floral blouse and black boots cleanly intact" in punch
    assert "gun" not in punch and "firearm" not in punch
    assert "wielding and keeping red apron" not in punch
    assert "handgun" in neg.lower()

    proj = {
        "id": "sf4_proj",
        "name": "SF4 Test",
        "perspective": "2d_side",
        "style_guide": {
            "enabled": True,
            "art_direction": "Street Fighter IV ink brush painting",
            "line_style": "crisp_dark_ink",
            "shading_style": "painted",
            "proportions": "compact heroic 1:5 full-body fighting ratio",
            "camera_notes": "wide full-body 2D side fighting stance from head to boots",
            "subject_rules": {"human": "faithful likeness"},
        },
    }
    d_portrait = style_guide.compile_style_directives(
        proj, asset_category="portrait", subject_type="human", subject_prompt="close-up bust portrait"
    )
    assert "head to boots" not in d_portrait["positive_suffix"].lower()
    assert "full-body" not in d_portrait["positive_suffix"].lower()
    assert "floating cleanly in empty open air" not in d_portrait["positive_suffix"].lower()
    assert "crisp dark ink" in d_portrait["positive_suffix"].lower()

    d_still = style_guide.compile_style_directives(
        proj, asset_category="still", subject_type="human", subject_prompt="standing fighting pose"
    )
    assert "wide full-body 2d side fighting stance" in d_still["positive_suffix"].lower()


def test_all_three_skills_cover_hd_and_pixel_tracks() -> None:
    studio_skill = (ROOT / "skills" / "game-asset-studio" / "SKILL.md").read_text(encoding="utf-8")
    art_skill = (ROOT / "skills" / "2d-game-art-direction" / "SKILL.md").read_text(encoding="utf-8")
    godot_skill = (ROOT / "skills" / "godot4-2d-polish-and-shaders" / "SKILL.md").read_text(encoding="utf-8")

    assert "Track B" in studio_skill and "Hard 2-retry cap" in studio_skill and "cell_size=512" in studio_skill
    assert "Track B" in art_skill and "1280×720" in art_skill
    assert "Option 1B" in godot_skill and "default_texture_filter = 1" in godot_skill
