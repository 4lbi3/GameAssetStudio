"""Slice 37 regression tests for the 4 Studio fixes surfaced by ShoppeKeeperV2."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest
from scipy import ndimage

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import generate_directional_character  # noqa: E402
from studio_runtime import (  # noqa: E402
    asset_qa,
    directional_character,
    pack_spritesheet,
    projects,
    world_kit,
    world_kit_exporters,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "studio_jobs",
        "chars_root": tmp_path / "characters",
        "worlds_root": tmp_path / "world_kits",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "vfx_root": tmp_path / "vfx_kits",
        "dir_kits_root": tmp_path / "directional_characters",
        "mod_chars_root": tmp_path / "modular_characters",
        "rigs_root": tmp_path / "animation_rigs",
        "snapshots_root": tmp_path / "snapshots",
        "packs_root": tmp_path / "packs",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def _write_hero_png(path: Path, size: int = 128) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((40, 20, 88, 108), fill=(72, 110, 175, 255), outline=(18, 16, 27, 255), width=2)
    d.ellipse((48, 8, 80, 38), fill=(230, 185, 145, 255), outline=(18, 16, 27, 255), width=2)
    im.save(path, "PNG")
    return path


def test_pixel_ortho_and_world_tile_profiles_under_top_down_style_bible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", r["worlds_root"])
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", r["vfx_root"])
    monkeypatch.setattr(ui_server, "UI_KITS_ROOT", r["ui_kits_root"])
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", r["dir_kits_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})

    ref_job = r["jobs_root"] / "20261124_000001_ref"
    _write_hero_png(ref_job / "hero_ref.png")

    captured_enqueues: list[dict[str, Any]] = []
    state = ui_server.StudioState()

    async def _fake_enqueue(**kw):
        captured_enqueues.append(kw)
        return {"queue_status": "queued", "queue_position": len(captured_enqueues)}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    async def _run() -> None:
        async with TestClient(TestServer(app)) as client:
            # Project 1: top_down with EMPTY camera_notes (previously triggered "3/4 overhead")
            r_p1 = await client.post("/api/projects", json={
                "name": "ShoppeV2 EmptyCam",
                "perspective": "top_down",
                "style_guide": {
                    "enabled": True,
                    "art_direction": "cozy gothic medieval pixel art",
                    "shading_style": "pixel_clustered",
                    "line_style": "pixel_outline",
                    "outline_px": 1,
                    "outline_color": "#12101B",
                    "camera_notes": "",
                    "use_style_references": True,
                },
            })
            assert r_p1.status == 200
            pid1 = (await r_p1.json())["project"]["id"]

            # Project 2: top_down with explicit 3/4 character camera_notes + pinned style reference
            r_p2 = await client.post("/api/projects", json={
                "name": "ShoppeV2 ExplicitCam",
                "perspective": "top_down",
                "style_guide": {
                    "enabled": True,
                    "art_direction": "cozy gothic medieval pixel art",
                    "shading_style": "pixel_clustered",
                    "line_style": "pixel_outline",
                    "camera_notes": "2D top-down RPG 3/4 overhead game camera perspective",
                    "use_style_references": True,
                },
            })
            assert r_p2.status == 200
            pid2 = (await r_p2.json())["project"]["id"]
            _write_hero_png(r["projects_root"] / pid2 / "style_refs" / "hero.png")
            projects.add_project_reference(r["projects_root"], pid2, custom_file="hero.png", role="style", label="Hero")

            # Issue 1: pixel_ortho_prop.json must stay flat orthographic under BOTH projects
            for pid in (pid1, pid2):
                resp = await client.post("/api/run/stills", json={
                    "promptsText": "disp_table: sturdy oak display table",
                    "profile": "pixel_ortho_prop.json",
                    "tier": "pbr20",
                    "projectId": pid,
                })
                assert resp.status == 200
                mdata = json.loads(Path(captured_enqueues[-1]["manifest_path"]).read_text(encoding="utf-8"))
                assert mdata["projectStyleGuide"]["asset_category"] == "world_prop"
                prompt = mdata["stills"][0]["prompt"]
                neg = mdata["stills"][0]["negative"]
                assert "3/4 overhead" not in prompt.lower()
                assert "flat front-facing orthographic" in prompt.lower()
                assert "zero 45-degree corner tilt" in prompt.lower()
                assert "isometric" in neg.lower()
                assert "45-degree diagonal base" in neg.lower()

            # Issue 2: world_tile_texture.json must stay seamless full-bleed (no #1B1E24 floating cube)
            resp_tile = await client.post("/api/run/stills", json={
                "promptsText": "floor_oak: warm oak planks floor",
                "profile": "world_tile_texture.json",
                "tier": "pbr20",
                "projectId": pid2,
                "useProjectStyleRefs": True,
            })
            assert resp_tile.status == 200
            tmdata = json.loads(Path(captured_enqueues[-1]["manifest_path"]).read_text(encoding="utf-8"))
            assert tmdata["projectStyleGuide"]["asset_category"] == "world_tile"
            assert tmdata["projectStyleGuide"]["reference_paths"] == []
            tstill = tmdata["stills"][0]
            assert tstill.get("mode") != "style"
            assert "#1b1e24" not in tstill["prompt"].lower()
            assert "floating cleanly in empty open air" not in tstill["prompt"].lower()
            assert "3/4 overhead" not in tstill["prompt"].lower()
            assert "seamless" in tstill["prompt"].lower()
            assert "edge to edge" in tstill["prompt"].lower()
            assert "90-degree orthographic" in tstill["prompt"].lower()
            assert "ground plane" not in tstill["negative"].lower()
            assert "floor tiles" not in tstill["negative"].lower()
            assert "isometric cube" in tstill["negative"].lower()

    asyncio.run(_run())


def test_export_world_kit_approved_only_promotes_approved_variant(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    worlds_root = r["worlds_root"]
    packs_root = r["packs_root"]

    wk = world_kit.create_world_kit(
        worlds_root,
        name="Tier2 Planks",
        kit_id="wk_variant_export",
        perspective="top_down",
        tile_size=64,
        pixel_crisp=True,
        generate_gpu=False,
    )
    assert wk["id"] == "wk_variant_export"

    # Zero approved components -> must fail cleanly
    with pytest.raises(ValueError, match="No matching approved/ready"):
        world_kit_exporters.export_world_kit_pack(
            worlds_root, packs_root, wk["id"], target_engine="godot4", approved_only=True
        )

    # Approve ONLY tile_variant_a (leaving tile_primary, tile_secondary, atlas_autotile pending)
    kit_obj = world_kit.get_world_kit(worlds_root, wk["id"])
    assert kit_obj is not None
    for comp in kit_obj["components"]:
        comp["review_state"] = "approved" if comp["id"] == "tile_variant_a" else "pending"
    world_kit.save_world_kit_raw(worlds_root, kit_obj)

    # 1. Godot 4 approved_only export promotes tile_variant_a -> tile_primary/tile_secondary & synthesizes atlases
    gd_res = world_kit_exporters.export_world_kit_pack(
        worlds_root,
        packs_root,
        wk["id"],
        target_engine="godot4",
        approved_only=True,
        godot_res_root="res://world/tier2",
    )
    assert gd_res["tile_substitutions"]["tile_primary"] == "tile_variant_a"
    assert gd_res["tile_substitutions"]["tile_secondary"] == "tile_variant_a"
    assert gd_res["tile_substitutions"]["atlas_autotile"] == "synthesized_from_approved_tiles"

    with zipfile.ZipFile(packs_root / f"{gd_res['pack_id']}.zip", "r") as zf:
        names = set(zf.namelist())
        for req_file in (
            "textures/tiles/tile_variant_a.png",
            "textures/tiles/tile_primary.png",
            "textures/tiles/tile_secondary.png",
            "textures/tiles/atlas_autotile.png",
            "textures/tiles/atlas_blob.png",
            "tileset/world_tileset.tres",
            "world_manifest.json",
        ):
            assert req_file in names

    # 2. Generic approved_only export succeeds with only tile_variant_a approved
    gen_res = world_kit_exporters.export_world_kit_pack(
        worlds_root, packs_root, wk["id"], target_engine="generic", approved_only=True
    )
    assert gen_res["components_exported"] == 1
    with zipfile.ZipFile(packs_root / f"{gen_res['pack_id']}.zip", "r") as zf:
        assert "textures/tiles/tile_variant_a.png" in zf.namelist()

    # 3. Unity approved_only export also succeeds with promoted tiles
    uni_res = world_kit_exporters.export_world_kit_pack(
        worlds_root, packs_root, wk["id"], target_engine="unity", approved_only=True
    )
    assert any(p.endswith("Textures/atlas_autotile.png") for p in uni_res["engine_files"])
    assert any(p.endswith("Textures/tile_primary.png") for p in uni_res["engine_files"])


def test_directional_character_unsaved_character_id_falls_back_to_source_hero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    job_id = "20261124_030000_villager_anchor"
    _write_hero_png(r["jobs_root"] / job_id / "villager_hero.png")

    # 1. Direct runtime fallback when source_job_id + source_file are present
    kit = directional_character.create_directional_kit(
        r["dir_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Village Shopper",
        kit_id="char_villager_fallback",
        character_id="char_villager_unsaved",
        source_job_id=job_id,
        source_file="villager_hero.png",
        direction_mode="4dir",
        actions=["idle", "walk"],
        generate_gpu=False,
    )
    assert kit["character_id"] is None
    assert kit["requested_character_id"] == "char_villager_unsaved"
    assert kit["character_identity_fallback"] is True
    assert kit["source_job_id"] == job_id
    assert kit["source_file"] == "villager_hero.png"
    assert (r["dir_kits_root"] / "char_villager_fallback" / "assets" / "hero_ref.png").is_file()

    # 2. Unsaved character_id WITHOUT source_job_id + source_file still fails with clear message
    with pytest.raises(FileNotFoundError, match="save_character_identity"):
        directional_character.create_directional_kit(
            r["dir_kits_root"],
            r["jobs_root"],
            r["chars_root"],
            name="Missing Both",
            kit_id="char_missing_both",
            character_id="char_villager_unsaved",
            generate_gpu=True,
        )

    # 3. HTTP /api/directional_characters/generate accepts unsaved characterId + sourceJobId + sourceFile cleanly
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", r["dir_kits_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})

    state = ui_server.StudioState()
    captured_enqueues: list[dict[str, Any]] = []

    async def _fake_enqueue(**kw):
        captured_enqueues.append(kw)
        return {"queue_status": "queued", "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/api/directional_characters/generate", json={
                "name": "HTTP Unsaved Char",
                "kitId": "http_unsaved_char",
                "characterId": "unsaved_id_123",
                "sourceJobId": job_id,
                "sourceFile": "villager_hero.png",
                "actions": ["idle", "walk"],
                "generateGpu": True,
            })
            assert resp.status == 200
            data = await resp.json()
            assert data["directional_kit"]["character_id"] is None
            assert data["directional_kit"]["requested_character_id"] == "unsaved_id_123"
            assert data["directional_kit"]["character_identity_fallback"] is True

    asyncio.run(_run_http())


def test_wan_attack_no_reversed_duplicate_and_pixel_pinhole_healed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    monkeypatch.setattr(generate_directional_character, "STUDIO_ROOT", STUDIO_ROOT)
    monkeypatch.setattr(generate_directional_character, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(generate_directional_character, "DIR_ROOT", r["dir_kits_root"])
    monkeypatch.setattr(generate_directional_character, "CHARS_ROOT", r["chars_root"])
    monkeypatch.setattr(generate_directional_character, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(generate_directional_character, "WORLDS_ROOT", r["worlds_root"])
    monkeypatch.setattr(generate_directional_character, "VFX_ROOT", r["vfx_root"])
    monkeypatch.setattr(generate_directional_character, "UI_KITS_ROOT", r["ui_kits_root"])
    monkeypatch.setattr(generate_directional_character.studio_cli, "free_comfy_memory", lambda *a, **k: None)

    hero_job = r["jobs_root"] / "20261124_040000_player_hero"
    hero_path = _write_hero_png(hero_job / "player.png")

    directional_character.create_directional_kit(
        r["dir_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Shopkeeper Player",
        kit_id="shopkeeper_attack_test",
        source_job_id="20261124_040000_player_hero",
        source_file="player.png",
        direction_mode="4dir",
        actions=["idle", "attack"],
        anim_mode="gpu_wan",
        cell_size=128,
        pixel_crisp=True,
        generate_gpu=True,
    )

    kdir = r["dir_kits_root"] / "shopkeeper_attack_test"
    # Pre-seed ready directions + reuse Stage A so only Stage B (gpu_wan) needs to build manifest_anims.json
    captured_stage_b: list[dict[str, Any]] = []

    def _fake_run_batch(args: list[str]) -> None:
        mpath = Path(args[0])
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        if "fusions" in mdata:
            fus_recs = []
            for item in mdata["fusions"]:
                cut_p = _write_hero_png(Path(item["out"]) / f"{item['name']}_clean.png")
                fus_recs.append({"name": item["name"], "cutout_png": str(cut_p), "raw_png": str(cut_p)})
            spath = Path(args[args.index("--summary-out") + 1])
            spath.write_text(json.dumps({"ok": True, "fusions": fus_recs}), encoding="utf-8")
            return
        if "animations" in mdata:
            captured_stage_b.append(mdata)
            for item in mdata["animations"]:
                out_d = Path(item["out"])
                out_d.mkdir(parents=True, exist_ok=True)
                sheet = Image.new("RGBA", (512, 256), (90, 120, 160, 255))
                sheet.save(out_d / f"{item['name']}_sheet.png", "PNG")
                (out_d / f"{item['name']}_animation.json").write_text(
                    json.dumps({
                        "name": item["name"],
                        "frameCount": 8,
                        "fps": 12,
                        "loop": bool(item["loop"]),
                        "cellWidth": 128,
                        "cellHeight": 128,
                    }),
                    encoding="utf-8",
                )
            spath = Path(args[args.index("--summary-out") + 1])
            spath.write_text(json.dumps({"ok": True, "animations": []}), encoding="utf-8")

    monkeypatch.setattr(generate_directional_character, "_run_studio_batch", _fake_run_batch)
    monkeypatch.setattr(
        generate_directional_character.directional_character,
        "run_directional_character_qa",
        lambda *_a, **_k: {"qa_score": 100, "qa_grade": "pass", "qa_flags": []},
    )

    generate_directional_character.run_generation(
        "shopkeeper_attack_test",
        anim_mode="gpu_wan",
        job_id="20261124_040001_dir_shopkeeper",
    )

    assert len(captured_stage_b) == 1
    anim_jobs = captured_stage_b[0]["animations"]
    attack_jobs = [a for a in anim_jobs if str(a["name"]).startswith("attack_")]
    assert len(attack_jobs) >= 1
    for aj in attack_jobs:
        assert aj["returnToStart"] is False
        assert aj["loop"] is False

    # 2. Server /api/run/animate for attack/hurt without endFile also keeps returnToStart=False
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})
    state = ui_server.StudioState()
    anim_enqueues: list[dict[str, Any]] = []

    async def _fake_anim_enqueue(**kw):
        anim_enqueues.append(kw)
        return {"queue_status": "queued", "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_anim_enqueue)
    app = ui_server.build_app(state)

    async def _run_anim_http() -> None:
        async with TestClient(TestServer(app)) as client:
            for preset in ("attack", "hurt"):
                resp = await client.post("/api/run/animate", json={
                    "sourceJobId": "20261124_040000_player_hero",
                    "sourceFile": "player.png",
                    "preset": preset,
                })
                assert resp.status == 200
                mdata = json.loads(Path(anim_enqueues[-1]["manifest_path"]).read_text(encoding="utf-8"))
                assert mdata["animations"][0]["returnToStart"] is False

    asyncio.run(_run_anim_http())

    # 3. pack_animation on pixel-art BiRefNet frames heals tiny interior pinholes and avoids reversed_duplicate_recovery
    frames_dir = tmp_path / "raw_attack_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for fi in range(8):
        im = Image.new("RGB", (256, 256), (27, 30, 36))
        d = ImageDraw.Draw(im)
        # Body block + forward weapon swing displacement across all 8 frames
        d.rectangle((72, 48, 176, 208), fill=(52, 86, 148))
        arm_x = 170 + fi * 9
        d.rectangle((arm_x, 96, arm_x + 28, 128), fill=(210, 175, 95))
        # Dark interior pocket that triggers a small BiRefNet pinhole inside body
        d.rectangle((116, 112, 130, 126), fill=(27, 30, 36))
        im.save(frames_dir / f"frame_{fi:03d}.png", "PNG")

    def _fake_predict_alpha(rgb_in: Image.Image, **_kw) -> Image.Image:
        arr = np.asarray(rgb_in.convert("RGB"), dtype=np.uint8)
        bg_diff = np.abs(arr.astype(np.int16) - np.array([27, 30, 36], dtype=np.int16)).max(axis=2)
        a = np.where(bg_diff > 10, 255, 0).astype(np.uint8)
        # Force a 14x14 cutout pinhole inside the dark pocket (> genuine_min_px, <= 4% grid hole)
        a[112:126, 116:130] = 0
        return Image.fromarray(a, mode="L")

    monkeypatch.setattr(pack_spritesheet, "predict_alpha_birefnet", _fake_predict_alpha)
    monkeypatch.setattr(pack_spritesheet, "create_session", lambda *_a, **_k: object())

    out_anim_dir = tmp_path / "packed_attack"
    meta = pack_spritesheet.pack_animation(
        frames_dir,
        out_anim_dir,
        name="attack_e",
        target_frames=8,
        cols=4,
        cell_size=256,
        fps=10,
        cutout="birefnet",
        pixel_art_grid=64,
        pixel_colors=32,
        loop=False,
        pingpong=False,
        return_to_start=False,
    )
    sheet_path = out_anim_dir / meta["spriteSheet"]
    assert sheet_path.is_file()
    with Image.open(sheet_path) as sim:
        s_arr = np.asarray(sim.convert("RGBA"), dtype=np.uint8)
    for idx in range(8):
        c = idx % 4
        r_idx = idx // 4
        cell_a = s_arr[r_idx * 256:(r_idx + 1) * 256, c * 256:(c + 1) * 256, 3] > 127
        holes = ndimage.binary_fill_holes(cell_a) & (~cell_a)
        assert int(holes.sum()) == 0, f"Frame {idx} still has interior pinhole px={int(holes.sum())}"

    anim_json = json.loads((out_anim_dir / "attack_e_animation.json").read_text(encoding="utf-8"))
    qa_res = asset_qa.analyze_animation_qa(sheet_path, anim_json)
    assert "reversed_duplicate_recovery" not in qa_res["qa_flags"]
    assert qa_res["qa_grade"] == "pass"
