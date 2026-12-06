#!/usr/bin/env python3
"""Slice 52 regression tests: MCP agent controls, reference-locked stills, contact sheet image responses, and skill docs."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "studio_runtime"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from studio_mcp import server as mcp_server
from studio_ui import server as ui_server


@pytest.mark.asyncio
async def test_api_run_stills_ref_image_and_contact_sheet_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs_root = tmp_path / "studio_jobs"
    projs_root = tmp_path / "projects"
    chars_root = tmp_path / "characters"
    for d in (jobs_root, projs_root, chars_root):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", projs_root)
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", chars_root)

    src_job = jobs_root / "20261125_000100_hero"
    src_job.mkdir(parents=True)
    hero_png = src_job / "pyrolynx_concept_nvfp4_s1_rgba_128.png"
    Image.new("RGBA", (128, 128), (196, 48, 42, 255)).save(hero_png)
    (src_job / "manifest.json").write_text(
        json.dumps({"defaults": {"profile": "arcade_fighter_sprite.json", "cutout": "birefnet"}}),
        encoding="utf-8",
    )

    state = ui_server.StudioState()
    state.queue_paused = True
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        r_ref = await client.post(
            "/api/run/stills",
            json={
                "promptsText": "pyrolynx_asleep: curled sleeping volcanic bobcat",
                "profile": "arcade_fighter_sprite.json",
                "refJobId": src_job.name,
                "refFile": hero_png.name,
                "width": 640,
                "height": 640,
                "pixelColors": 48,
                "quant": "nvfp4",
            },
        )
        assert r_ref.status == 200
        d_ref = await r_ref.json()
        manifest = json.loads((jobs_root / d_ref["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["sourceJobId"] == src_job.name
        assert manifest["sourceHeroFile"] == hero_png.name
        assert manifest["defaults"]["width"] == 640
        assert manifest["defaults"]["pixelColors"] == 48
        item = manifest["stills"][0]
        assert item["mode"] == "style"
        assert item["heroRef"] == str(hero_png)
        assert Path(item["ref1"]).is_file()

        r_cs = await client.get(f"/api/jobs/{src_job.name}/contact_sheet?max_items=8&thumb_size=128")
        assert r_cs.status == 200
        cs = await r_cs.json()
        assert cs["ok"] is True
        assert cs["asset_count"] == 1
        assert (src_job / "_contact_sheet.png").is_file()
        assert len(base64.b64decode(cs["png_b64"])) > 64


def test_mcp_new_tools_dispatch_and_native_image_block(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict | None]] = []
    poll_state = {"n": 0}

    def _fake_http(path: str, method: str = "GET", body: dict | None = None):
        calls.append((method, path, body))
        if path.startswith("/api/job_state"):
            poll_state["n"] += 1
            running = poll_state["n"] < 2
            return {
                "job": {"running": running, "id": "job_wait_1" if running else None, "stage": "complete"},
                "queue": {"items": [{"job_id": "job_wait_1", "status": "running" if running else "complete"}]},
            }
        if path == "/api/job_assets/job_wait_1":
            return {"assets": [{"id": "still:kai", "name": "kai", "file": "kai.png"}], "review_counts": {"pending": 1}}
        if path.startswith("/api/jobs/job_wait_1/contact_sheet"):
            return {
                "ok": True,
                "job_id": "job_wait_1",
                "sheet_file": "_contact_sheet.png",
                "local_path": "output/studio_jobs/job_wait_1/_contact_sheet.png",
                "asset_count": 1,
                "png_b64": base64.b64encode(b"FAKEPNGDATA").decode("ascii"),
            }
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)

    # 1. wait_for_job polls internally until complete and resolves assets + paths
    w_res = mcp_server._handle_tool_call("wait_for_job", {"job_id": "job_wait_1", "timeout_s": 10, "poll_interval_s": 0.2})
    assert w_res["completed"] is True and w_res["timed_out"] is False
    assert w_res["file_paths"] == ["output/studio_jobs/job_wait_1/kai.png"]

    # 2. get_job_contact_sheet emits native MCP image block in _handle_request without keeping png_b64 in text JSON
    rpc_resp = mcp_server._handle_request({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {"name": "get_job_contact_sheet", "arguments": {"job_id": "job_wait_1", "include_image": True}},
    })
    assert rpc_resp is not None
    content = rpc_resp["result"]["content"]
    assert len(content) == 2
    assert content[0]["type"] == "text"
    assert "png_b64" not in content[0]["text"]
    assert content[1]["type"] == "image"
    assert content[1]["mimeType"] == "image/png"

    # 3. Upgraded generate_stills & generate_character_kit parameter forwarding
    mcp_server._handle_tool_call("generate_stills", {
        "prompts": "kai: trainer",
        "width": 640,
        "height": 640,
        "pixel_colors": 48,
        "ref_job_id": "j0",
        "ref_file": "hero.png",
    })
    assert calls[-1][2]["refJobId"] == "j0" and calls[-1][2]["width"] == 640 and calls[-1][2]["pixelColors"] == 48

    mcp_server._handle_tool_call("generate_character_kit", {
        "source_job_id": "j0",
        "source_file": "hero.png",
        "use_project_style": False,
        "auto_pose_guide": False,
        "pose_guide_prompt": "low crouch",
        "pose_guide_target": "attack_pose",
    })
    assert calls[-1][2]["useProjectStyle"] is False
    assert calls[-1][2]["autoPoseGuide"] is False
    assert calls[-1][2]["poseGuideTarget"] == "attack_pose"

    # 4. New single-component & profile & reference tools
    mcp_server._handle_tool_call("save_profile", {"profile_name": "tt_pixel_sprite", "pixel_art_grid": 64, "pixel_colors": 48})
    assert calls[-1] == ("POST", "/api/profiles", {
        "profileName": "tt_pixel_sprite",
        "description": "",
        "mode": "concept",
        "quant": "nvfp4",
        "easyCache": 0.15,
        "steps": 20,
        "cfg": 3.5,
        "width": 768,
        "height": 768,
        "cutout": "birefnet",
        "exportSize": 384,
        "padMargin": 16,
        "pixelArtGrid": 64,
        "pixelColors": 48,
        "stylePrefix": "",
        "negativePrompt": "",
    })

    mcp_server._handle_tool_call("reroll_world_component", {"kit_id": "wk1", "comp_id": "tile_primary", "seed": 77})
    assert calls[-1][1] == "/api/world_kits/wk1/components/tile_primary/reroll"

    mcp_server._handle_tool_call("regenerate_direction", {"kit_id": "dk1", "direction": "w", "tier": "pbr20"})
    assert calls[-1][1] == "/api/directional_characters/dk1/regenerate_direction"

    mcp_server._handle_tool_call("pin_project_style_reference", {"project_id": "p1", "job_id": "j0", "filename": "hero.png", "role": "character"})
    assert calls[-1][1] == "/api/projects/p1/references" and calls[-1][2]["jobId"] == "j0"


def test_skill_files_document_slice50_to_52_controls() -> None:
    skill_md = (ROOT / "skills" / "game-asset-studio" / "SKILL.md").read_text(encoding="utf-8")
    ref_md = (ROOT / "skills" / "game-asset-studio" / "references" / "profiles_and_enums.md").read_text(encoding="utf-8")
    for tok in (
        "wait_for_job",
        "get_job_contact_sheet",
        "save_profile",
        "reroll_world_component",
        "regenerate_direction",
        "pin_project_style_reference",
        "batch_animate_sprites",
        "batch_generate_vfx_kits",
        "subject_rules",
        "pixel_high",
        "identity_mannequin_drift",
    ):
        assert tok in skill_md or tok in ref_md, f"Missing {tok!r} in game-asset-studio skill docs"
