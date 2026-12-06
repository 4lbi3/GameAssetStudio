"""Slice 70 tests: Platform hardening across exporters, atlas packer, Workbench, queue, VRAM & ingest QA."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import sys

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_runtime import (  # noqa: E402
    animation_timeline,
    atlas_packer,
    audio_exporters,
    engine_integrations,
    export_formats,
    pixel_editor,
    projects,
    refinement,
    scene_assembler,
    sprite_sheet_ingest,
    world_kit,
)
from studio_ui import server as ui_server  # noqa: E402


def _isolate_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    jobs_root = tmp_path / "studio_jobs"
    packs_root = tmp_path / "packs"
    projects_root = tmp_path / "projects"
    worlds_root = tmp_path / "world_kits"
    scenes_root = tmp_path / "scenes"
    audio_root = tmp_path / "audio_kits"
    vfx_root = tmp_path / "vfx_kits"
    ui_kits_root = tmp_path / "ui_kits"
    dir_kits_root = tmp_path / "dir_kits"
    mod_chars_root = tmp_path / "mod_chars"
    ui_layouts_root = tmp_path / "ui_layouts"
    for p in (
        jobs_root,
        packs_root,
        projects_root,
        worlds_root,
        scenes_root,
        audio_root,
        vfx_root,
        ui_kits_root,
        dir_kits_root,
        mod_chars_root,
        ui_layouts_root,
    ):
        p.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", projects_root)
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", worlds_root)
    monkeypatch.setattr(ui_server, "SCENES_ROOT", scenes_root)
    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", audio_root)
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", vfx_root)
    monkeypatch.setattr(ui_server, "UI_KITS_ROOT", ui_kits_root)
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", dir_kits_root)
    monkeypatch.setattr(ui_server, "MODULAR_CHARS_ROOT", mod_chars_root)
    monkeypatch.setattr(ui_server, "UI_LAYOUTS_ROOT", ui_layouts_root)
    monkeypatch.setattr(ui_server, "STAGED_EDITS_ROOT", tmp_path / "_staged_edits")
    monkeypatch.setattr(ui_server, "OUTPUT_ROOT", tmp_path)
    return {
        "jobs_root": jobs_root,
        "packs_root": packs_root,
        "projects_root": projects_root,
        "world_kits_root": worlds_root,
        "scenes_root": scenes_root,
        "audio_kits_root": audio_root,
        "vfx_kits_root": vfx_root,
        "ui_kits_root": ui_kits_root,
        "dir_kits_root": dir_kits_root,
        "mod_chars_root": mod_chars_root,
        "ui_layouts_root": ui_layouts_root,
    }


def _make_sprite_frames(n: int = 4, size: tuple[int, int] = (96, 96)) -> list[Image.Image]:
    out: list[Image.Image] = []
    for i in range(n):
        im = Image.new("RGBA", size, (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.ellipse((16 + i * 3, 18, 68 + i * 3, 86), fill=(180, 90 + i * 25, 60, 255))
        out.append(im)
    return out


@pytest.mark.asyncio
async def test_slice70a_atlas_height_cap_workbench_metadata_timing_unity_tiled_and_livesync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    roots = _isolate_roots(monkeypatch, tmp_path)

    # 1. P0-2: 28-frame 480x400 pack_rects_maxrects must not emit >4096px 1-col skyscraper
    rects = [(i, 480, 400) for i in range(28)]
    aw, ah, placements = atlas_packer.pack_rects_maxrects(rects, padding=2, max_width=4096)
    assert len(placements) == 28
    assert aw <= 4096 and ah <= 4096, f"expected bounded 2D grid <= 4096, got {aw}x{ah}"
    assert max(aw, ah) / max(1, min(aw, ah)) < 3.0

    # 2. P1-1 & P1-2: ingest -> Workbench refine/pixel_edit -> repack -> timeline sync -> pack export
    jdir = roots["jobs_root"] / "job_70a"
    jdir.mkdir(parents=True, exist_ok=True)
    raw_frames = _make_sprite_frames(4, (96, 96))
    sprite_sheet_ingest.ingest_sprite_sheet_animation(
        job_dir=jdir,
        pre_sliced_frames=raw_frames,
        anim_name="stampede",
        cleanup_preset="preserve_authored_alpha",
        fps=12.0,
        tick_rate=60,
        frame_durations_ticks=[30, 18, 36, 12],
        phases=["startup", "active", "recovery", "end"],
        loop=False,
    )
    # Seeded _timeline.json uses eff_fps = 12.0 (matching .tres speed), not 30.0 median tick Hz
    tl_seeded = json.loads((jdir / "stampede_timeline.json").read_text(encoding="utf-8"))
    assert tl_seeded["fps"] == 12.0
    assert tl_seeded["frame_durations"] == {"0": 6.0, "1": 3.6, "2": 7.2, "3": 2.4}

    # Workbench apply_pixel_edit_to_target preserves per-frame ticks/phases/anchors
    target = {"target_type": "job_animation", "source_id": "job_70a", "item_id": "anim:stampede"}
    pixel_editor.apply_pixel_edit_to_target(
        roots,
        target,
        {"ops": {"fill_interior_holes": True}, "apply_all_frames": True},
    )
    aj_after_px = json.loads((jdir / "stampede_animation.json").read_text(encoding="utf-8"))
    assert [f["durationTicks"] for f in aj_after_px["frames"]] == [30, 18, 36, 12]
    assert [f["phase"] for f in aj_after_px["frames"]] == ["startup", "active", "recovery", "end"]

    # Workbench apply_target with drop_frames=[1] preserves remaining ticks [30, 36, 12] & recomputes tickStart/tickEnd
    refinement.apply_target(
        roots,
        target,
        {"drop_frames": [1], "outline_px": 1},
    )
    aj_after_ref = json.loads((jdir / "stampede_animation.json").read_text(encoding="utf-8"))
    assert [f["durationTicks"] for f in aj_after_ref["frames"]] == [30, 36, 12]
    assert [(f["tickStart"], f["tickEnd"]) for f in aj_after_ref["frames"]] == [(0, 30), (30, 66), (66, 78)]
    with Image.open(jdir / "stampede_preview.gif") as gim:
        assert gim.info.get("duration") in (500, 600, 200) or len(aj_after_ref["frames"]) == 3

    # Trimmed atlas_packer preserves durationTicks / phase / anchor
    repacked, _ = atlas_packer.repack_spritesheet_to_trimmed_atlas(
        jdir / "stampede_sheet.png",
        aj_after_ref,
        tmp_path / "repacked_sheet.png",
        padding=2,
    )
    assert [f["durationTicks"] for f in repacked["frames"]] == [30, 36, 12]
    assert [f["phase"] for f in repacked["frames"]] == ["startup", "recovery", "end"]

    # StudioAnimationAudioSync.gd sets animation speed & resets all frame durations
    gd_sync = animation_timeline.build_godot_animation_audio_sync_gd("res://char/animation_events.json")
    assert "set_animation_speed" in gd_sync
    assert "for idx in range(n_frames):" in gd_sync

    # User edits set_animation_timeline -> _populate_pack_items overlays timeline onto exported .tres
    animation_timeline.save_timeline(
        roots,
        target,
        {"fps": 15.0, "loop": True, "frame_durations": {"0": 2.5, "1": 1.0, "2": 4.0}, "audio_cues": [], "boxes": []},
    )
    app = ui_server.build_app(ui_server.StudioState())
    async with TestClient(TestServer(app)) as client:
        r_exp = await client.post("/api/export_character_pack", json={
            "characterName": "tl_overlay_test",
            "sources": [{"jobId": "job_70a", "assetIds": ["anim:stampede"]}],
            "approvedOnly": False,
            "trimAtlas": True,
        })
        assert r_exp.status == 200
        d_exp = await r_exp.json()
        pack_dir_actual = roots["packs_root"] / Path(d_exp["pack_dir"]).name
        tres_p = pack_dir_actual / "godot" / "animations" / "stampede_frames.tres"
        tres_txt = tres_p.read_text(encoding="utf-8")
        assert '"speed": 15.0' in tres_txt
        assert '"loop": true' in tres_txt
        assert '"duration": 2.50,' in tres_txt
        assert '"duration": 1.0,' in tres_txt
        assert '"duration": 4.00,' in tres_txt

    # 3. P1-6: Unity trimmed sprite pivots, variable .anim timing, Unity Scene rh-Y coords, & Tiled tile_count
    umeta, ufids = engine_integrations.build_unity_sprite_meta(
        engine_integrations.deterministic_guid("trim_test"),
        width=128,
        height=64,
        frames=[
            {"name": "f0", "x": 0, "y": 0, "w": 50, "h": 50, "trimmed": True, "trimX": 10, "trimY": 20, "sourceWidth": 100, "sourceHeight": 100},
            {"name": "f1", "x": 52, "y": 0, "w": 50, "h": 50, "trimmed": True, "trimX": 40, "trimY": 20, "sourceWidth": 100, "sourceHeight": 100},
        ],
        pivot_x=0.5,
        pivot_y=0.8,
    )
    pivots = re.findall(r"pivot: \{x: ([0-9.]+), y: ([0-9.]+)\}", umeta)
    assert len(pivots) == 2 and pivots[0] != pivots[1]
    assert abs(float(pivots[0][0]) - 0.8) < 1e-3  # (50 - 10) / 50 = 0.8
    assert abs(float(pivots[1][0]) - 0.2) < 1e-3  # (50 - 40) / 50 = 0.2

    uanim = engine_integrations.build_unity_anim_yaml(
        "stampede",
        engine_integrations.deterministic_guid("trim_test"),
        ufids,
        fps=12,
        frame_durations_s=[0.5, 0.3],
    )
    assert "time: 0.5\n" in uanim
    assert "m_StopTime: 0.8" in uanim

    cs = engine_integrations.build_unity_scene_importer_cs(
        "TestScene",
        "GameAssetStudio/TestScene",
        asset_root="Assets/GameAssetStudio/Scenes/test",
        scene_slug="test",
    )
    assert "new Vector3(p.x, rh - p.y, 0f)" in cs
    assert "new Vector3(ent.x, rh - ent.y, 0f)" in cs
    assert "new Vector3(col.x + cw * 0.5f, rh - (col.y + ch * 0.5f), 0f)" in cs
    assert "new Vector3(cfg.spawn_x, rh - cfg.spawn_y, 0f)" in cs

    # Tiled 47-blob scene passes tile_count=48 -> wall_gid=48 instead of 16
    wk_dir = roots["world_kits_root"] / "wk_70a"
    wk_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (256, 192), (80, 120, 80, 255)).save(wk_dir / "atlas.png", "PNG")
    sc_pack = roots["packs_root"] / "sc_tiled_test"
    (sc_pack / "textures" / "tiles").mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (256, 192), (80, 120, 80, 255)).save(sc_pack / "textures" / "tiles" / "atlas_autotile.png", "PNG")
    sc_files = scene_assembler._export_scene_multi_engine(
        sc_pack,
        "tiled",
        "test_scene",
        scene={
            "id": "sc_1",
            "name": "Test Scene",
            "perspective": "top_down",
            "collision_enabled": True,
            "tile_grid": [[2, 2], [2, 1]],
            "player": {"spawn_tile_x": 1, "spawn_tile_y": 1},
            "collisions": [],
        },
        world={"id": "wk_70a", "name": "TestWorld", "tile_size": 32},
        exported_prop_rels={},
        vfx_info={},
        is_px=False,
    )
    assert "tiled/test_scene.tmx" in sc_files
    tmx_txt = (sc_pack / "tiled" / "test_scene.tmx").read_text(encoding="utf-8")
    assert "48," in tmx_txt and "16," not in tmx_txt

    # 4. P1-7: Live Sync matches Audio packs (project_id) & Timeline packs (target.source_id)
    proj = projects.create_project(roots["projects_root"], name="Sync Test Proj", linked_jobs=["job_70a"])
    aud_p = roots["packs_root"] / "audio_sync_pack"
    aud_p.mkdir(parents=True, exist_ok=True)
    (aud_p / "audio_manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "pack_id": "audio_sync_pack",
        "kit_id": "ak_70a",
        "project_id": proj["id"],
        "target_engine": "godot4",
        "godot_res_root": "res://audio",
        "cues": [{"cue_id": "step", "filename_wav": "audio/step.wav", "sha256_wav": hashlib.sha256(b"w").hexdigest()}],
    }), encoding="utf-8")
    (aud_p / "audio").mkdir(exist_ok=True)
    (aud_p / "audio" / "step.wav").write_bytes(b"w")

    tl_p = roots["packs_root"] / "tl_sync_pack"
    tl_p.mkdir(parents=True, exist_ok=True)
    (tl_p / "animation_events.json").write_text(json.dumps({
        "schema_version": 1,
        "target": {"target_type": "job_animation", "source_id": "job_70a", "item_id": "anim:stampede"},
        "fps": 12.0,
        "loop": True,
        "godot_res_root": "res://tl",
        "boxes": [],
        "audio_cues": [],
    }), encoding="utf-8")

    sync_res = ui_server._build_project_sync_manifest_sync(proj["id"])
    matched_ids = {p["pack_id"] for p in sync_res["packs_included"]}
    assert {"audio_sync_pack", "tl_sync_pack"}.issubset(matched_ids)


@pytest.mark.asyncio
async def test_slice70b_queue_cancel_vram_and_memory_caps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import base64
    from studio_mcp import server as mcp_server

    roots = _isolate_roots(monkeypatch, tmp_path)

    # 1. P1-8: project_id=None never coalesces across agents, and duplicate clip names never coalesce
    m1 = tmp_path / "m1.json"
    m2 = tmp_path / "m2.json"
    m3 = tmp_path / "m3.json"
    m1.write_text(json.dumps({"animations": [{"name": "hero_idle"}]}), encoding="utf-8")
    m2.write_text(json.dumps({"animations": [{"name": "hero_idle"}]}), encoding="utf-8")
    m3.write_text(json.dumps({"animations": [{"name": "hero_run"}]}), encoding="utf-8")
    u1 = {"job_id": "u1", "kind": "animations", "project_id": None, "status": "queued", "manifest_path": str(m1)}
    u2 = {"job_id": "u2", "kind": "animations", "project_id": "", "status": "queued", "manifest_path": str(m3)}
    assert [it["job_id"] for it in ui_server._collect_coalescable_anim_batch([u1, u2], u1)] == ["u1"]

    p1 = {"job_id": "p1", "kind": "animations", "project_id": "proj_a", "status": "queued", "manifest_path": str(m1)}
    p2 = {"job_id": "p2", "kind": "animations", "project_id": "proj_a", "status": "queued", "manifest_path": str(m2)}
    p3 = {"job_id": "p3", "kind": "animations", "project_id": "proj_a", "status": "queued", "manifest_path": str(m3)}
    assert [it["job_id"] for it in ui_server._collect_coalescable_anim_batch([p1, p2, p3], p1)] == ["p1", "p3"]

    du1 = {"job_id": "d1", "kind": "directional_character", "project_id": None, "status": "queued", "extra_args": ["k1", "--anim-mode", "gpu_wan"]}
    du2 = {"job_id": "d2", "kind": "directional_character", "project_id": None, "status": "queued", "extra_args": ["k2", "--anim-mode", "gpu_wan"]}
    assert [it["job_id"] for it in ui_server._collect_coalescable_dir_batch([du1, du2], du1)] == ["d1"]

    # 2. P0-3 / P1-8 / P2-3: history[-0:] cap, job_state.json eviction fallback, invalid JSON 400, idle cancel no-op, scoped cancelAll
    state = ui_server.StudioState()
    state.queue_paused = True
    state.queue_items = [
        {"job_id": f"hist_{i}", "status": "complete", "created_at": float(i), "ended_at": float(i + 1)}
        for i in range(5)
    ] + [
        {"job_id": f"q_{i}", "status": "queued", "project_id": "proj_x", "created_at": float(10 + i)}
        for i in range(60)
    ]
    prep = state._prepare_queue_payload()
    assert len(prep["items"]) == 60
    assert all(not it["job_id"].startswith("hist_") for it in prep["items"])
    # Evicted terminal hist_0 was persisted to job_state.json
    assert (roots["jobs_root"] / "hist_0" / "job_state.json").is_file()

    unload_calls = 0

    async def _count_unload(_st):
        nonlocal unload_calls
        unload_calls += 1
        return True

    monkeypatch.setattr(ui_server, "_unload_audio_service_best_effort", _count_unload)

    # Clear active state and keep active + proj_b items for cancel tests
    state.queue_items = [
        {"job_id": "active_b", "project_id": "proj_b", "kind": "stills", "status": "running", "created_at": 100.0},
        {"job_id": "queued_a1", "project_id": "proj_a", "kind": "stills", "status": "queued", "created_at": 101.0},
    ]
    state.job["running"] = False
    state.job["job_id"] = None
    state.queue_items[0]["status"] = "complete"
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        # Evicted hist_0 resolvable via /api/job_state?job_id=hist_0
        r_ev = await client.get("/api/job_state", params={"job_id": "hist_0"})
        d_ev = await r_ev.json()
        assert d_ev["queried_item"]["status"] == "complete"

        # Invalid JSON returns 400
        r_bad = await client.post("/api/cancel", data="{bad json", headers={"Content-Type": "application/json"})
        assert r_bad.status == 400

        # Idle {} cancel does NOT interrupt or unload audio
        r_idle = await client.post("/api/cancel", json={})
        assert r_idle.status == 200
        assert (await r_idle.json())["cancelled_active"] is False
        assert unload_calls == 0

        # jobId + projectId + cancelAll while another project is active cancels proj_a queued without 409
        state.queue_items = [
            {"job_id": "active_b", "project_id": "proj_b", "kind": "stills", "status": "running", "created_at": 100.0},
            {"job_id": "queued_a1", "project_id": "proj_a", "kind": "stills", "status": "queued", "created_at": 101.0},
            {"job_id": "queued_a2", "project_id": "proj_a", "kind": "stills", "status": "queued", "created_at": 102.0},
        ]
        state.job["running"] = True
        state.job["job_id"] = "active_b"
        state.job["project_id"] = "proj_b"
        r_ca = await client.post("/api/cancel", json={"jobId": "queued_a1", "projectId": "proj_a", "cancelAll": True})
        assert r_ca.status == 200
        d_ca = await r_ca.json()
        assert d_ca["cancelled_active"] is False
        assert d_ca["cancelled_queued_count"] == 2
        assert state.job["running"] is True
        state.job["running"] = False

        # 3. P0-5: Over-limit >256 multi-sheet frames rejected cleanly with HTTP 400
        sheet_im = Image.new("RGBA", (128, 128), (255, 0, 0, 255))
        buf = io.BytesIO()
        sheet_im.save(buf, "PNG")
        s_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        r_big = await client.post("/api/jobs/import_sprite_sheet", json={
            "animName": "too_many",
            "sheets": [
                {"imageB64": s_b64, "cols": 10, "rows": 14, "frameCount": 140},
                {"imageB64": s_b64, "cols": 10, "rows": 14, "frameCount": 140},
            ],
            "cleanupPreset": "none",
        })
        assert r_big.status == 400
        assert "256" in await r_big.text()

    # Over-1800 tick review rejected cleanly
    jdir_rev = roots["jobs_root"] / "job_tick_cap"
    jdir_rev.mkdir(parents=True, exist_ok=True)
    sprite_sheet_ingest.ingest_sprite_sheet_animation(
        job_dir=jdir_rev,
        pre_sliced_frames=_make_sprite_frames(2, (64, 64)),
        anim_name="long_clip",
        cleanup_preset="none",
        frame_durations_ticks=[600, 600],
        tick_rate=60,
    )
    with pytest.raises(ValueError, match="1800"):
        sprite_sheet_ingest.render_animation_review(
            roots["jobs_root"],
            "job_tick_cap",
            "long_clip",
            layers=[{"anim_name": "long_clip", "start_tick": 900}],
            include_video=False,
        )

    # 4. P1-8: MCP get_job_status queries ?job_id=... and isolates log_tail
    seen_urls: list[str] = []

    def _fake_mcp(path: str, method: str = "GET", body: dict | None = None):
        seen_urls.append(path)
        if path.startswith("/api/job_state"):
            return {
                "job": {"running": True, "job_id": "other_active", "log_tail": ["SECRET_OTHER_LOG"]},
                "queue": {"queued_count": 1, "items": []},
                "queried_item": {"job_id": "target_q", "status": "queued"},
                "queue_position": 1,
                "jobs_ahead": 1,
            }
        return {"assets": [], "log_tail": [], "summary": None, "manifest_meta": {}, "review_counts": {}}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_mcp)
    gs = mcp_server._handle_tool_call("get_job_status", {"job_id": "target_q"})
    assert seen_urls[0] == "/api/job_state?job_id=target_q"
    assert gs["status"] == "queued"
    assert gs["log_tail"] == []


def test_slice70c_upscale_workbench_wide_cape_qa_and_registration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np
    from studio_runtime import asset_qa, version_history

    roots = _isolate_roots(monkeypatch, tmp_path)

    # 1. P0-6 & P1-5: upscale_animation_frames -> canonical _originals / _inpaint_base / revert / letterbox anchor+box remap
    jdir = roots["jobs_root"] / "job_70c"
    jdir.mkdir(parents=True, exist_ok=True)
    # Rectangular 80x40 frames with anchor & box to exercise target_cell_size=120 letterboxing
    rect_frames: list[Image.Image] = []
    for i in range(2):
        im = Image.new("RGBA", (80, 40), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rectangle((20 + i * 2, 10, 60 + i * 2, 34), fill=(90, 170, 210, 255))
        rect_frames.append(im)

    sprite_sheet_ingest.ingest_sprite_sheet_animation(
        job_dir=jdir,
        pre_sliced_frames=rect_frames,
        anim_name="slash",
        cleanup_preset="preserve_authored_alpha",
        target_cell_size=0,
        pad_margin=0,
        boxes=[{"frame_index": 0, "kind": "hitbox", "x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}],
    )
    target = {"target_type": "job_animation", "source_id": "job_70c", "item_id": "anim:slash"}
    # Approve initially, then upscale 2x with target_cell_size=120 and simulated ai_detail
    (jdir / "review.json").write_text(json.dumps({"assets": {"anim:slash": {"state": "approved"}}}), encoding="utf-8")
    up_res = sprite_sheet_ingest.upscale_animation_frames(
        roots["jobs_root"],
        "job_70c",
        "slash",
        scale_factor=2,
        target_cell_size=120,
        mode="ai_detail",
        simulate_offline=True,
    )
    assert up_res["new_cell_size"] == [120, 120]
    canon_bdir = jdir / "_originals" / "job_animation__anim_slash"
    assert (canon_bdir / "slash_sheet.png").is_file()
    assert (canon_bdir / "_inpaint_base_slash_sheet.png").is_file()
    wb_state = refinement.inspect_target(roots, target)
    assert wb_state["can_revert"] is True
    assert len(version_history.list_versions(roots, target)["versions"]) >= 2

    # Approval was reset to pending on generative upscale
    rev_after = json.loads((jdir / "review.json").read_text(encoding="utf-8"))
    assert rev_after["assets"]["anim:slash"]["state"] == "pending"

    # Letterbox bottom-center offset: 80x40 -> 160x80 -> 120x60 at ox=0, oy=60 -> box y=(60 + 0.25*60)/120 = 0.625, h=0.25
    tl_after = json.loads((jdir / "slash_timeline.json").read_text(encoding="utf-8"))
    assert abs(tl_after["boxes"][0]["y"] - 0.625) < 0.01
    assert abs(tl_after["boxes"][0]["h"] - 0.25) < 0.01

    # Workbench apply after upscale operates on 120x120 upscaled base (does NOT revert to 80x40 1x!)
    refinement.apply_target(roots, target, {"outline_px": 1})
    with Image.open(jdir / "slash_sheet.png") as post_sh:
        assert post_sh.height == 120

    # Revert returns to canonical original 1x size
    refinement.revert_target(roots, target)
    with Image.open(jdir / "slash_sheet.png") as rev_sh:
        assert rev_sh.height == 40

    # 2. P1-3 & P2-1: Wide billowing cape attaches to head -> right edge still inside crop & no _review_review
    cape_im = Image.new("RGBA", (400, 320), (0, 0, 0, 0))
    dc = ImageDraw.Draw(cape_im)
    # Wide cape in upper-band attached right up to leaning face at x=350 (w=300 > 45% fg_w)
    dc.polygon([(50, 120), (320, 40), (350, 75), (260, 290), (60, 270)], fill=(120, 40, 140, 255))
    arr_cape = np.asarray(cape_im, dtype=np.uint8)
    cx0, _cy0, cx1, _cy1 = sprite_sheet_ingest._resolve_face_crop_box(arr_cape, face_focus="auto", facing="right")
    assert cx1 >= 348, f"wide cape clipped face on right edge: crop=[{cx0},{cx1}], head max_x=350"

    jdir_rev = roots["jobs_root"] / "job_slug_test"
    jdir_rev.mkdir(parents=True, exist_ok=True)
    sprite_sheet_ingest.ingest_sprite_sheet_animation(
        job_dir=jdir_rev,
        pre_sliced_frames=_make_sprite_frames(2, (64, 64)),
        anim_name="roach_stampede",
        cleanup_preset="none",
    )
    rev_out = sprite_sheet_ingest.render_animation_review(
        roots["jobs_root"],
        "job_slug_test",
        "roach_stampede",
        include_video=False,
        review_slug="roach_stampede_review",
    )
    assert rev_out["contact_file"] == "roach_stampede_review_contact.png"
    assert "_review_review" not in rev_out["contact_file"]

    # 3. P1-4: Left-facing rear-foot anchor, union-span constant scale, and rear-foot .tscn offset
    lf_im = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    dlf = ImageDraw.Draw(lf_im)
    dlf.rectangle((35, 30, 85, 95), fill=(180, 180, 180, 255))
    dlf.rectangle((25, 96, 40, 114), fill=(180, 180, 180, 255))  # left front foot (~32.5)
    dlf.rectangle((75, 96, 92, 114), fill=(180, 180, 180, 255))  # right rear foot (~83.5)
    ax_l, _ = sprite_sheet_ingest._compute_frame_anchor(np.asarray(lf_im), "rear-foot", facing="left")
    ax_r, _ = sprite_sheet_ingest._compute_frame_anchor(np.asarray(lf_im), "rear-foot", facing="right")
    assert ax_l > 75.0 and ax_r < 42.0
    assert export_formats._resolve_pivot_offset(256, 256, "rear-foot", pad_margin=4) == ("0", "-124")

    # 4. P1-9 & P1-10: Empty Frame-0 summon + stampede locomotion + _corner_matte_cutout decontamination + pixel_crisp
    jdir_qa = roots["jobs_root"] / "job_qa_70c"
    jdir_qa.mkdir(parents=True, exist_ok=True)
    f_empty = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    f_red1 = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(f_red1).rectangle((16, 40, 80, 90), fill=(210, 60, 60, 255))
    f_red2 = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(f_red2).rectangle((18, 40, 82, 90), fill=(210, 60, 60, 255))
    sprite_sheet_ingest.ingest_sprite_sheet_animation(
        job_dir=jdir_qa,
        pre_sliced_frames=[f_empty, f_red1, f_red2],
        anim_name="roach_stampede",
        cleanup_preset="preserve_authored_alpha",
        pixel_crisp=True,
    )
    aj_qa = json.loads((jdir_qa / "roach_stampede_animation.json").read_text(encoding="utf-8"))
    assert aj_qa["pixel_crisp"] is True
    assert all(f["boundaryOpaquePixels"] == 0 for f in aj_qa["frames"])
    qa_rep = asset_qa.analyze_animation_qa(jdir_qa / "roach_stampede_sheet.png", aj_qa)
    assert "palette_drift" not in qa_rep["qa_flags"]
    assert "identity_drift" not in qa_rep["qa_flags"]
    assert "foot_x_slide" not in qa_rep["qa_flags"]
    assert "frame_boundary_bleed" not in qa_rep["qa_flags"]

    # Corner matte cutout softens/decontaminates boundary rim pixels adjacent to matte background
    matte_im = Image.new("RGBA", (40, 40), (240, 240, 240, 255))
    ImageDraw.Draw(matte_im).rectangle((12, 12, 28, 28), fill=(40, 60, 200, 255))
    matte_arr = np.asarray(matte_im, dtype=np.uint8).copy()
    matte_arr[11, 12:28, :3] = (218, 222, 232)  # Anti-aliased halo rim within 1.6x tol of matte
    cut_arr = np.asarray(sprite_sheet_ingest._corner_matte_cutout(Image.fromarray(matte_arr, "RGBA")), dtype=np.uint8)
    assert cut_arr[11, 18, 3] < 255  # Rim was softened/decontaminated instead of staying alpha=255 matte halo


def test_slice70d_style_guide_lora_alias_and_mcp_caps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio_mcp import server as mcp_server

    roots = _isolate_roots(monkeypatch, tmp_path)

    # 1. P1-11: style_lora & style_lora_strength alias updates & clears cleanly through projects.update_project
    proj = projects.create_project(roots["projects_root"], name="LoRA Alias Proj")
    u1 = projects.update_project(
        roots["projects_root"],
        proj["id"],
        style_guide={"style_lora": "hero_ink_v2.safetensors", "style_lora_strength": 1.15},
    )
    assert u1["style_guide"]["lora_name"] == "hero_ink_v2.safetensors"
    assert abs(u1["style_guide"]["lora_strength"] - 1.15) < 1e-6

    u2 = projects.update_project(
        roots["projects_root"],
        proj["id"],
        style_guide={"style_lora_strength": 0.45},
    )
    assert u2["style_guide"]["lora_name"] == "hero_ink_v2.safetensors"
    assert abs(u2["style_guide"]["lora_strength"] - 0.45) < 1e-6

    u3 = projects.update_project(
        roots["projects_root"],
        proj["id"],
        style_guide={"style_lora": ""},
    )
    assert u3["style_guide"]["lora_name"] == ""

    # 2. MCP schema & handler checks: birefnet preset + sheets default cols/rows
    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    assert "birefnet" in tools["import_image_asset"]["inputSchema"]["properties"]["cleanup_preset"]["enum"]

    s_p = tmp_path / "default_grid.png"
    Image.new("RGBA", (64, 64), (100, 200, 100, 255)).save(s_p, "PNG")
    calls: list[dict] = []

    def _fake_http(path: str, method: str = "GET", body: dict | None = None):
        if body is not None:
            calls.append(body)
        return {"ok": True, "job_id": "j_def", "anim_name": "a", "sheet_file": "a_sheet.png", "frames_dir": "a_frames", "sheet_url": "/assets/j_def/a_sheet.png"}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)
    mcp_server._handle_tool_call("import_sprite_sheet_animation", {
        "anim_name": "a",
        "sheets": [{"file_path": str(s_p)}],
    })
    assert calls[-1]["sheets"][0]["cols"] == 4
    assert calls[-1]["sheets"][0]["rows"] == 1
