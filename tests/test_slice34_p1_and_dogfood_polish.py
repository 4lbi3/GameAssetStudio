"""Slice 34 regression tests covering Audit 16 P1 fixes (P1-1..P1-12) and Dogfood Round 1 polish (#1..#23)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import re
import sys
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import generate_directional_character, studio as studio_cli
from studio_mcp import server as mcp_server
from studio_runtime import (
    ai_inpaint,
    ai_outpaint_upscale,
    animation_rig,
    birefnet_cutout,
    character_identity,
    directional_character,
    export_validator,
    lora_trainer,
    material_maps,
    modular_character,
    pack_spritesheet,
    project_snapshots,
    projects,
    skinned_mesh,
    style_guide,
    ui_kit,
    vfx_kit,
    vfx_kit_exporters,
    world_kit,
    world_kit_exporters,
)
from studio_ui import server as ui_server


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


def _make_hero_sprite(size: int = 128) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    # Torso
    dr.rectangle([size // 2 - 14, int(size * 0.36), size // 2 + 14, int(size * 0.66)], fill=(65, 115, 195, 255))
    # Head
    dr.ellipse([size // 2 - 12, int(size * 0.16), size // 2 + 12, int(size * 0.36)], fill=(230, 190, 155, 255))
    # Legs
    dr.rectangle([size // 2 - 12, int(size * 0.66), size // 2 - 2, int(size * 0.90)], fill=(55, 65, 90, 255))
    dr.rectangle([size // 2 + 2, int(size * 0.66), size // 2 + 12, int(size * 0.90)], fill=(55, 65, 90, 255))
    # Arms
    dr.rectangle([size // 2 - 26, int(size * 0.38), size // 2 - 14, int(size * 0.62)], fill=(140, 155, 180, 255))
    dr.rectangle([size // 2 + 14, int(size * 0.38), size // 2 + 26, int(size * 0.62)], fill=(180, 195, 215, 255))
    return im


def test_p1_1_skinned_mesh_work_size_bridge_alpha_and_stage_landmarks(tmp_path: Path) -> None:
    assert skinned_mesh.CANONICAL_WORK_SIZE == 384
    r = _make_roots(tmp_path)
    hero = _make_hero_sprite(256)
    rig = animation_rig.BUILTIN_RIGS["humanoid_standard"]

    mesh, canon_im = skinned_mesh.build_geodesic_skinned_mesh(hero, rig)
    assert mesh["width"] == 384 and mesh["height"] == 384

    # Deform front arm across torso and verify valid unpremultiplied RGBA + crisp seam (no alpha overshoot)
    pose = animation_rig.evaluate_rig_pose(rig, "attack", 0.5)
    deformed = skinned_mesh.rasterize_skinned_mesh(canon_im, mesh, pose, out_size=256)
    arr = np.asarray(deformed, dtype=np.uint8)
    assert arr.shape == (256, 256, 4)
    assert int((arr[:, :, 3] > 200).sum()) > 500

    # Modular character hydration exposes normalized fitted landmarks and strips them on save
    jdir = r["jobs_root"] / "j_hero"
    jdir.mkdir(parents=True, exist_ok=True)
    hero_p = jdir / "hero_concept_q6_s1_rgba_256.png"
    hero.save(hero_p, "PNG")
    mc = modular_character.create_modular_character(
        r["mod_chars_root"],
        r["rigs_root"],
        name="Skinned Knight",
        rig_id="humanoid_standard",
        source_sprite_path=hero_p,
        render_default_clips=False,
    )
    loaded = modular_character.get_modular_character(r["mod_chars_root"], mc["id"])
    assert loaded is not None
    assert isinstance(loaded.get("skinned_mesh_rest_pose_norm"), dict)
    assert "head" in loaded["skinned_mesh_rest_pose_norm"]
    hx, hy = loaded["skinned_mesh_rest_pose_norm"]["head"]
    assert 0.2 <= hx <= 0.8 and 0.05 <= hy <= 0.6

    raw_saved = json.loads((r["mod_chars_root"] / mc["id"] / "modular_character.json").read_text(encoding="utf-8"))
    assert "skinned_mesh_rest_pose_norm" not in raw_saved

    js_studios = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_studios.js").read_text(encoding="utf-8")
    assert "skinned_mesh_rest_pose_norm" in js_studios


def test_p1_2_birefnet_anchor_cli_and_studio_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify CLI --anchor bottom-center parses cleanly and passes through
    called: list[dict] = []

    def _fake_export(src, dst, model, **kwargs):
        called.append({"src": src, "dst": dst, **kwargs})
        return {"export_size": kwargs.get("export_size", 512), "foreground_pct": 42.0, "clipped_edges": [], "edge_clipped": False}

    monkeypatch.setattr(birefnet_cutout, "export_clean_sprite", _fake_export)
    src_p = tmp_path / "in.png"
    dst_p = tmp_path / "out.png"
    src_p.write_bytes(b"png")
    monkeypatch.setattr(
        sys, "argv",
        ["birefnet_cutout.py", str(src_p), str(dst_p), "--anchor", "bottom-center"],
    )
    assert birefnet_cutout.main() == 0
    assert called[-1]["anchor"] == "bottom-center"

    # Profile-based anchor inference in scripts/studio.py
    assert studio_cli._infer_cutout_anchor({"name": "HD2D Monster Sprite"}, None, "hd2d_monster_sprite.json") == "bottom-center"
    assert studio_cli._infer_cutout_anchor({"name": "Top-Down RPG Character"}, None, "topdown_rpg_sprite.json") == "bottom-center"
    assert studio_cli._infer_cutout_anchor({"name": "World Props"}, None, "prop_barrel.json") == "center"
    assert studio_cli._infer_cutout_anchor({"name": "UI Item Icon"}, None, "custom_ui_icon.json") == "center"

    # Verify studio_cli.cutout_birefnet_docker passes --anchor in subprocess command
    cmds: list[list[str]] = []
    fake_model = STUDIO_ROOT / "models" / "birefnet" / "BiRefNet-general-epoch_244.onnx"
    monkeypatch.setattr(studio_cli, "_host_has_onnxruntime", lambda: True)
    orig_is_file = Path.is_file

    def _mock_is_file(self: Path) -> bool:
        if self == fake_model:
            return True
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _mock_is_file)
    monkeypatch.setattr(studio_cli.subprocess, "run", lambda cmd, check=True: cmds.append(list(cmd)))
    studio_cli.run_birefnet_cutout(src_p, dst_p, anchor="bottom-center")
    assert cmds and "--anchor" in cmds[-1] and cmds[-1][cmds[-1].index("--anchor") + 1] == "bottom-center"


def test_p1_3_asymmetric_auto_mirror_guard_and_transition_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = _make_roots(tmp_path)
    jdir = r["jobs_root"] / "j_knight"
    jdir.mkdir(parents=True, exist_ok=True)
    hero_p = jdir / "knight_concept_q6_s1_rgba_256.png"
    _make_hero_sprite(256).save(hero_p, "PNG")

    ident = character_identity.save_character_identity(
        r["chars_root"],
        {
            "character_id": "shield_knight",
            "display_name": "Vanguard Shield Knight",
            "species_archetype": "humanoid armored knight",
            "equipment": ["longsword in right hand", "kite shield in left hand"],
            "source_job_id": "j_knight",
            "source_file": hero_p.name,
        },
        hero_p,
    )
    assert character_identity.detect_asymmetric_equipment(ident) is True

    # Omitted auto_mirror -> automatically False for asymmetric gear (west is NOT mirrored from east)
    dk = directional_character.create_directional_kit(
        r["dir_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Shield Knight Turnaround",
        character_id="shield_knight",
        direction_mode="4dir",
        actions=["idle"],
        auto_mirror=None,
        generate_gpu=False,
    )
    assert dk["auto_mirror"] is False
    assert dk["asymmetric_equipment_detected"] is True
    by_dir = {d["direction"]: d for d in dk["directions"]}
    assert by_dir["w"]["source_kind"] == "procedural_turnaround"

    # Explicit auto_mirror=True still works when caller explicitly requests it
    dk_explicit = directional_character.create_directional_kit(
        r["dir_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Explicit Mirror Knight",
        character_id="shield_knight",
        direction_mode="4dir",
        actions=["idle"],
        auto_mirror=True,
        generate_gpu=False,
    )
    assert dk_explicit["auto_mirror"] is True

    # *_to_idle transition templates produce recovery/settle text instead of static idle fallback
    idle_tpl = generate_directional_character._motion_template("humanoid", "idle")
    att_rec = generate_directional_character._motion_template("humanoid", "attack_to_idle")
    hurt_rec = generate_directional_character._motion_template("humanoid", "hurt_to_idle")
    assert att_rec != idle_tpl and "recovery" in att_rec
    assert hurt_rec != idle_tpl and "recovery" in hurt_rec

    # HTTP /api/directional_characters/generate omitting autoMirror enables auto detection
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", r["dir_kits_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    app = ui_server.build_app(ui_server.StudioState())

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/api/directional_characters/generate",
                json={
                    "name": "API Shield Knight",
                    "characterId": "shield_knight",
                    "directionMode": "4dir",
                    "actions": ["idle"],
                    "generateGpu": False,
                },
            )
            assert resp.status == 200
            data = await resp.json()
            assert data["directional_kit"]["auto_mirror"] is False

    asyncio.run(_run_http())


def test_p1_4_p1_6_p1_7_p1_10_frontend_wiring_and_cache_bust() -> None:
    html = (STUDIO_ROOT / "studio_ui" / "index.html").read_text(encoding="utf-8")
    js_core = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_core.js").read_text(encoding="utf-8")
    js_studios = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_studios.js").read_text(encoding="utf-8")
    js_wb = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_workbench.js").read_text(encoding="utf-8")

    # P1-4: death/hurt/jump/transition_one_way exposed & FLF2V end keyframe enabled for all one-way/strike presets
    for opt in ('value="hurt"', 'value="death"', 'value="jump"', 'value="transition_one_way"'):
        assert opt in html
    assert '"transition_one_way"' in js_core and "_ANIM_END_KEYFRAME_PRESETS.has(payload.preset)" in js_core

    # P1-6: Scene Assembler reads blob_atlas_url / iso_atlas_url, state.directionalKits, /assets/
    assert "world.blob_atlas_url" in js_studios and "world.iso_atlas_url" in js_studios
    assert "state.directionalKits" in js_studios and "state.dirKits" not in js_studios
    assert "/output/studio_jobs/" not in js_studios and "/assets/${encodeURIComponent(pl.hero_job_id)}" in js_studios

    # P1-7: Container buttons, parent selector, bar label_position, _uilRespRect sibling snapping
    for container_attr in ('data-uil-add="vbox"', 'data-uil-add="hbox"', 'data-uil-add="grid_container"', 'data-uil-add="margin_container"'):
        assert container_attr in html
    assert 'id="uilElParentSel"' in html and 'id="uilElLabelPosSel"' in html
    assert 'label_position' in js_studios and 'lpos === "above"' in js_studios and 'lpos === "left"' in js_studios
    assert "_uilRespRect(probeEl" in js_studios and "xGuides.push(" in js_studios

    # P1-10 workbench JS: no 64-stroke truncation + passes frameIndex
    assert ".slice(0, 64)" not in js_wb and "frameIndex:" in js_wb

    # Cache bust query param stays versioned cleanly on core scripts
    assert re.search(r"app_core\.js\?v=[A-Za-z0-9_.-]+", html)
    assert re.search(r"app_studios\.js\?v=[A-Za-z0-9_.-]+", html)
    assert re.search(r"app_workbench\.js\?v=[A-Za-z0-9_.-]+", html)


def test_p1_5_world_kit_pixel_seams_iso_diamond_and_godot_tile_layout(tmp_path: Path) -> None:
    # 1. Pixel-crisp tile wrapping has zero blended mid-tone colors
    checker = Image.new("RGBA", (64, 64), (10, 20, 30, 255))
    arr = np.asarray(checker, dtype=np.uint8).copy()
    arr[:32, :32] = (200, 120, 40, 255)
    arr[32:, 32:] = (200, 120, 40, 255)
    checker_im = Image.fromarray(arr, "RGBA")
    tiled = world_kit.make_seamless_tile(checker_im, 64, pixel_crisp=True)
    uniq = {tuple(px[:3]) for px in np.asarray(tiled).reshape(-1, 4)}
    assert uniq.issubset({(10, 20, 30), (200, 120, 40)})

    # 2. Isometric diamond uses 1-period rotation & clean mask=0 / mask=15 without edge grid darkening
    prim = Image.new("RGBA", (128, 128), (180, 140, 90, 255))
    sec = Image.new("RGBA", (128, 128), (50, 70, 110, 255))
    iso_atlas = world_kit.build_isometric_tile_atlas(prim, sec, 128, pixel_crisp=False)
    ia = np.asarray(iso_atlas, dtype=np.uint8)
    # Cell (0,0) = mask 0 -> pure secondary color at center & near lower edge (no bevel darkening)
    cell0 = ia[0:64, 0:128]
    c0_center = cell0[32, 64, :3]
    assert abs(int(c0_center[2]) - 110) < 4 and abs(int(c0_center[0]) - 50) < 4
    # Cell (3,3) = mask 15 -> pure primary at center & bottom diamond rim (no darkening at ny>0, d>0.88)
    cell15 = ia[3 * 64:4 * 64, 3 * 128:4 * 128]
    c15_rim = cell15[58, 64, :3]
    assert abs(int(c15_rim[0]) - 180) < 4 and abs(int(c15_rim[1]) - 140) < 4

    # 3. Godot 4 isometric export emits tile_layout = 5
    r = _make_roots(tmp_path)
    wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Iso Vault",
        kit_id="iso_vault",
        perspective="isometric",
        tile_size=128,
        generate_gpu=False,
    )
    assert wk["status"] == "ready"
    gd = world_kit_exporters.export_world_kit_pack(r["worlds_root"], r["packs_root"], "iso_vault", target_engine="godot4")
    gd_zip = r["packs_root"] / f"{gd['pack_id']}.zip"
    assert export_validator.validate_export_pack(gd_zip)["ok"] is True
    with zipfile.ZipFile(gd_zip, "r") as zf:
        ts_txt = zf.read("tileset/world_tileset.tres").decode("utf-8")
        assert "tile_shape = 1" in ts_txt
        assert "tile_layout = 5" in ts_txt


def test_p1_8_ui_kit_pixel_crisp_stepped_corners() -> None:
    yy, xx = np.mgrid[0:40, 0:60].astype(np.float32)
    sdf = ui_kit._box_sdf(xx + 0.5, yy + 0.5, 0.0, 0.0, 60.0, 40.0, 8.0, "pixel_crisp")
    # Center pixel well inside (< 0)
    assert float(sdf[20, 30]) < -10.0
    # Extreme corner (0.5, 0.5) must be stepped OUTSIDE (> 0)
    assert float(sdf[0, 0]) > 0.0
    assert float(sdf[0, 59]) > 0.0
    assert float(sdf[39, 0]) > 0.0
    assert float(sdf[39, 59]) > 0.0
    # Flat edge midpoint (0.5, 30) remains INSIDE (< 0)
    assert float(sdf[2, 30]) < 0.0


def test_p1_9_vfx_smoke_alpha_pot_grid_end_fade_and_material_multirow(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)

    # 1. Dark charcoal smoke mixed with bright orange fire on #1B1E24 matte retains high alpha
    raw_mix = Image.new("RGBA", (128, 128), (27, 30, 36, 255))
    dr = ImageDraw.Draw(raw_mix)
    # Dark charcoal smoke cloud on left
    dr.ellipse([20, 28, 72, 92], fill=(64, 62, 66, 255))
    # Bright fire core on right
    dr.ellipse([64, 40, 108, 88], fill=(255, 165, 30, 255))
    ext = vfx_kit.extract_vfx_rgba(raw_mix, blend_mode="alpha", target_size=128)
    smoke_alpha = int(np.asarray(ext)[60, 40, 3])
    assert smoke_alpha >= 180, f"Dark charcoal smoke over-erased: alpha={smoke_alpha}"

    # 2. pot_grid with 12 frames -> cols=4, rows=4 (true POT 512x512) + Godot anim_speed clamp + fade
    vk = vfx_kit.create_vfx_kit(
        r["vfx_root"],
        name="Pot Grid Slash",
        kit_id="pot_slash",
        effect_type="slash",
        frame_count=12,
        frame_size=128,
        atlas_layout="pot_grid",
        loop=False,
        generate_gpu=False,
    )
    assert vk["cols"] == 4 and vk["rows"] == 4
    with Image.open(r["vfx_root"] / "pot_slash" / "assets" / "sheet_vfx.png") as sh:
        assert sh.size == (512, 512)

    gd_vfx = vfx_kit_exporters.export_vfx_kit_pack(r["vfx_root"], r["packs_root"], "pot_slash", target_engine="godot4")
    with zipfile.ZipFile(r["packs_root"] / f"{gd_vfx['pack_id']}.zip", "r") as zf:
        part_txt = zf.read("scenes/vfx_particles.tscn").decode("utf-8")
        assert "anim_speed_min = 0.75" in part_txt

    # 3. Non-looping pack_vfx_sequence_frames smooths bright tail frames -> zero abrupt_end_frame
    seq_dir = r["vfx_root"] / "packed_fade"
    (seq_dir / "assets").mkdir(parents=True, exist_ok=True)
    raw_seq = []
    for _ in range(8):
        f_im = Image.new("RGB", (128, 128), (0, 0, 0))
        d = ImageDraw.Draw(f_im)
        d.ellipse([24, 24, 104, 104], fill=(255, 210, 90))
        raw_seq.append(f_im)
    packed = vfx_kit.pack_vfx_sequence_frames(
        raw_seq, seq_dir, frame_count=8, frame_size=128, loop=False, blend_mode="additive", atlas_layout="pot_grid"
    )
    qa_pack = vfx_kit.run_vfx_kit_qa(seq_dir, {"frame_files": packed["frame_rels"], "loop": False})
    assert "abrupt_end_frame" not in qa_pack["qa_summary"]["flags"]

    # 4. Multi-row VFX sheet generates non-neutral normal pixels across rows 0..2
    mat_res = material_maps.generate_material_maps(r, {"target_type": "vfx_kit", "source_id": "pot_slash"})
    assert mat_res["ok"] is True
    norm_p = material_maps.resolve_material_file_path(r, {"target_type": "vfx_kit", "source_id": "pot_slash"}, "normal")
    with Image.open(norm_p) as nim:
        narr = np.asarray(nim, dtype=np.uint8)
    row2_region = narr[2 * 128:3 * 128, 0:128]
    # Frame 8 in row 2 must have real computed normals (not empty [128, 128, 255] neutral fill)
    non_neutral = int(((row2_region[:, :, 0] != 128) | (row2_region[:, :, 1] != 128)).sum())
    assert non_neutral > 50


def test_p1_10_material_maps_solid_core_frame_brush_and_micromap(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)

    # 1. Wide (64px) glowing orb preserves solid bright core in auto_glow emissive map (not hollow ring)
    orb = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    dr = ImageDraw.Draw(orb)
    dr.ellipse([24, 24, 104, 104], fill=(255, 240, 140, 255))
    dr.ellipse([44, 44, 84, 84], fill=(255, 255, 235, 255))
    maps, _ = material_maps.compute_material_maps(orb)
    em_arr = np.asarray(maps["emissive"], dtype=np.uint8)
    assert int(em_arr[64, 64].max()) >= 140, f"Wide glow orb hollowed at center: {em_arr[64, 64]}"

    # 2. Frame-scoped brush painting on a 2-frame animation sheet modifies only target frame + keeps micro-normals
    jdir = r["jobs_root"] / "j_anim"
    jdir.mkdir(parents=True, exist_ok=True)
    fr0 = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    fr1 = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for fr_im in (fr0, fr1):
        fd = ImageDraw.Draw(fr_im)
        fd.rectangle([8, 8, 56, 56], fill=(120, 130, 145, 255))
        fd.rectangle([20, 20, 44, 44], fill=(210, 220, 230, 255))
    sheet = Image.new("RGBA", (128, 64), (0, 0, 0, 0))
    sheet.alpha_composite(fr0, (0, 0))
    sheet.alpha_composite(fr1, (64, 0))
    sheet.save(jdir / "orb_sheet.png", "PNG")
    (jdir / "orb_anim_meta.json").write_text(
        json.dumps({
            "columns": 2,
            "rows": 1,
            "cellWidth": 64,
            "cellHeight": 64,
            "frames": [
                {"index": 0, "x": 0, "y": 0, "w": 64, "h": 64},
                {"index": 1, "x": 64, "y": 0, "w": 64, "h": 64},
            ],
        }),
        encoding="utf-8",
    )
    target = {"target_type": "job_animation", "source_id": "j_anim", "item_id": "orb"}
    material_maps.generate_material_maps(r, target, save=True)
    h_path = material_maps.resolve_material_file_path(r, target, "height")
    n_path = material_maps.resolve_material_file_path(r, target, "normal")
    before_h0 = np.asarray(Image.open(h_path))[:, :64].copy()

    paint_res = material_maps.apply_material_brush_strokes(
        r,
        target,
        channel="height",
        strokes=[{"x": 0.5, "y": 0.5, "radius": 0.25, "value": 1.0, "mode": "paint"}],
        frame_index=1,
    )
    assert paint_res["ok"] is True
    after_h = np.asarray(Image.open(h_path))
    after_n = np.asarray(Image.open(n_path))
    # Frame 0 height must remain byte-identical when painting frame_index=1
    assert np.array_equal(after_h[:, :64], before_h0)
    # Frame 1 center got painted higher
    assert int(after_h[32, 96, 0]) > int(before_h0[32, 32, 0])
    # Albedo micro-normals around inner square border [x=20..44] in Frame 0 stay preserved
    border_n = after_n[18:23, 28:36]
    assert int(np.abs(border_n.astype(np.int16) - np.array([128, 128, 255])).max()) >= 8


def test_p1_11_inpaint_outpaint_lora_keys_neg_cond_and_esrgan_schema() -> None:
    sl_by_name = {"name": "dark_painterly.safetensors", "strength": 0.65}
    g1 = ai_inpaint.build_qwen_inpaint_graph(
        "m.png", "mask.png", "pos", "neg", style_lora=sl_by_name, uploaded_style_ref="ref.png"
    )
    assert g1["7"]["inputs"]["lora_name"] == "dark_painterly.safetensors"
    assert abs(g1["7"]["inputs"]["strength_model"] - 0.65) < 1e-6
    assert "image1" not in g1["31"]["inputs"] and "image2" not in g1["31"]["inputs"]

    g_enc = ai_inpaint.build_qwen_inpaint_encode_graph("m.png", "pos", "neg", "p.pt", "n.pt", uploaded_style_ref="ref.png")
    assert "image1" not in g_enc["31"]["inputs"] and "image2" not in g_enc["31"]["inputs"]

    g_cond = ai_inpaint.build_qwen_inpaint_from_cond_graph("m.png", "mask.png", "p.pt", "n.pt", style_lora=sl_by_name)
    assert g_cond["7"]["inputs"]["lora_name"] == "dark_painterly.safetensors"

    g_up = ai_outpaint_upscale.build_qwen_upscale_graph("m.png", "pos", "neg", style_lora=sl_by_name)
    assert g_up["6b"]["inputs"]["lora_name"] == "dark_painterly.safetensors"
    assert "image1" not in g_up["31"]["inputs"]

    g_up_cond = ai_outpaint_upscale.build_qwen_upscale_from_cond_graph("m.png", "p.pt", "n.pt", style_lora=sl_by_name)
    assert g_up_cond["6b"]["inputs"]["lora_name"] == "dark_painterly.safetensors"

    up_tool = next(t for t in mcp_server.TOOLS if t["name"] == "ai_upscale_preview")
    assert "esrgan" in up_tool["inputSchema"]["properties"]["mode"]["enum"]


def test_p1_12_snapshots_review_orphan_prune_and_lora_yaml_arch(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    proj = projects.create_project(r["projects_root"], name="Snapshot Game", project_id="snap_proj")
    pdir = r["projects_root"] / "snap_proj"
    ref_dir = pdir / "style_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_im = ref_dir / "ref.png"
    _make_hero_sprite(64).save(ref_im, "PNG")

    jdir = r["jobs_root"] / "j_rev"
    jdir.mkdir(parents=True, exist_ok=True)
    hero_p = jdir / "knight_concept_q6_s1_rgba_128.png"
    _make_hero_sprite(128).save(hero_p, "PNG")
    (jdir / "manifest.json").write_text(json.dumps({"stills": [{"name": "knight"}]}), encoding="utf-8")
    (jdir / "review.json").write_text(
        json.dumps({"assets": {"still:knight": {"state": "approved", "note": "great"}}}),
        encoding="utf-8",
    )
    projects.attach_job_to_project(r["projects_root"], "snap_proj", "j_rev")

    snap = project_snapshots.create_project_snapshot(r, r["snapshots_root"], "snap_proj", include_assets=False)
    sid = snap["snapshot"]["snapshot_id"]

    # Mutate after snapshot: delete review.json & add orphan files in project dir
    (jdir / "review.json").unlink()
    orphan_file = pdir / "extra_dir" / "orphan.txt"
    orphan_file.parent.mkdir(parents=True, exist_ok=True)
    orphan_file.write_text("stale", encoding="utf-8")

    project_snapshots.restore_project_snapshot(r, r["snapshots_root"], "snap_proj", sid, create_pre_restore_backup=True)
    assert (jdir / "review.json").is_file()
    restored_rev = json.loads((jdir / "review.json").read_text(encoding="utf-8"))
    assert restored_rev["assets"]["still:knight"]["state"] == "approved"
    assert not orphan_file.exists()

    # LoRA YAML includes arch: field
    proj_snap = projects.get_project(r["projects_root"], "snap_proj")
    assert proj_snap is not None
    ds = lora_trainer.prepare_project_lora_dataset(
        proj_snap, r, r["packs_root"], trigger_token="TOK_SNAP", base_model="qwen_2512", include_unapproved=True
    )
    yaml_txt = Path(ds["yaml_path"]).read_text(encoding="utf-8")
    assert "arch: qwen_image" in yaml_txt


def test_dogfood_round1_remaining_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = _make_roots(tmp_path)

    # #5: Painterly dungeon brief does NOT force pixel_crisp=True
    wk_draft = world_kit.suggest_world_kit_from_brief("hand-painted dark fantasy dungeon stone crypt")
    assert wk_draft["pixel_crisp"] is False
    wk_px = world_kit.suggest_world_kit_from_brief("16-bit pixel art dungeon cavern")
    assert wk_px["pixel_crisp"] is True

    # #1: telemetry.comfy_online stays synced with comfy.ws_connected when idle (no false Offline reset)
    st_obj = ui_server.StudioState()
    st_obj.comfy["ws_connected"] = True
    st_obj._has_polled_gpu = True
    st_obj.http = object()  # non-None dummy to mirror live StudioState without polling HTTP while idle

    async def _run_tel_tick() -> None:
        task = asyncio.create_task(st_obj.telemetry_loop())
        try:
            await asyncio.sleep(0.05)
            assert st_obj.telemetry.get("comfy_online") is True
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    asyncio.run(_run_tel_tick())

    # #6: MCP get_job_status status_summary reports queued=0 for historical completed items
    def _fake_http(path: str, method: str = "GET", body=None):
        return {
            "job": {"running": False, "stage": "idle", "log_tail": []},
            "queue": {"queued_count": 0, "items": [{"job_id": "j1", "status": "completed"}]},
        }

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)
    st_res = mcp_server._handle_tool_call("get_job_status", {})
    assert "queued=0" in st_res["status_summary"]

    # #13 & #23: Style Bible exclude_materials + VFX excluded from global project palette override
    proj = projects.create_project(
        r["projects_root"],
        name="Dark Iron Game",
        project_id="dark_iron",
        palette=["#1E3A8A", "#64748B", "#94A3B8"],
        style_guide={"art_direction": "hand-painted dark fantasy", "materials": "heavy brushed iron plate armor"},
    )
    d_still_excl = style_guide.compile_style_directives(proj, asset_category="still", roots=r, exclude_materials=True)
    assert "heavy brushed iron" not in d_still_excl["positive_suffix"]
    d_vfx = style_guide.compile_style_directives(proj, asset_category="vfx", roots=r)
    assert "unified color palette" not in d_vfx["positive_suffix"]

    # #17: suggest_vfx_from_brief picks slash + requested golden/white colors
    vfx_draft = vfx_kit.suggest_vfx_from_brief("golden-white sword slash impact")
    assert vfx_draft["effect_type"] == "slash"
    assert vfx_draft["primary_color"] == "#FDE68A"
    assert vfx_draft["secondary_color"] == "#F8FAFC"

    # #18: suggest_design_system_from_brief picks Dark Fantasy Dungeon UI, NOT Survival Horror
    ui_draft = ui_kit.suggest_design_system_from_brief("dark fantasy dungeon RPG HUD")
    assert "Fantasy" in ui_draft["name"] and "Horror" not in ui_draft["name"]
    assert ui_draft["geometry_style"] == "ornate_bevel"

    # #22: analyze_project_consistency skips assets marked rejected in review.json
    jdir = r["jobs_root"] / "j_cons"
    jdir.mkdir(parents=True, exist_ok=True)
    good_im = Image.new("RGBA", (128, 128), (30, 58, 138, 255))
    bad_im = Image.new("RGBA", (128, 128), (255, 20, 220, 255))
    good_im.save(jdir / "good_knight_concept_q6_s1_rgba_128.png", "PNG")
    bad_im.save(jdir / "rejected_slime_concept_q6_s2_rgba_128.png", "PNG")
    (jdir / "review.json").write_text(
        json.dumps({
            "assets": {
                "still:good_knight": {"state": "approved"},
                "still:rejected_slime": {"state": "rejected"},
            }
        }),
        encoding="utf-8",
    )
    projects.attach_job_to_project(r["projects_root"], "dark_iron", "j_cons")
    proj_updated = projects.get_project(r["projects_root"], "dark_iron")
    assert proj_updated is not None
    report = style_guide.analyze_project_consistency(proj_updated, r)
    ids = [a["asset_id"] for a in report["assets"]]
    assert any("good_knight" in aid for aid in ids)
    assert not any("rejected_slime" in aid for aid in ids)

    # #11: _close_cyclic_loop_seam avoids 50/50 limb ghosting while smoothing walk cycle
    frames_walk = []
    for k in range(8):
        im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        # Body stays fixed, leg shifts
        d.rectangle([26, 16, 38, 40], fill=(120, 140, 180, 255))
        lx = 22 if k % 2 == 0 else 36
        d.rectangle([lx, 40, lx + 8, 56], fill=(200, 80, 60, 255))
        frames_walk.append(im)
    closed = pack_spritesheet._close_cyclic_loop_seam(frames_walk, blend_frames=2)
    assert len(closed) == 8
    # Diverged pixel in frame -1 from shifted leg must not crossfade above ~25% opacity
    div_alpha = int(np.asarray(closed[-1])[48, 25, 3])
    assert div_alpha < 80
