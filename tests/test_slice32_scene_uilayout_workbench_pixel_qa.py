"""Slice 32 Regression Tests: Scene Assembler (Audit 07), UI Layout Builder (Audit 09), Workbench Fixes (Audit 11), Pixel Tools/QA & World Reroll (Audits 12 & 06)."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

from studio_runtime import (
    ai_inpaint,
    ai_outpaint_upscale,
    asset_qa,
    export_validator,
    pixel_editor,
    refinement,
    scene_assembler,
    ui_kit,
    ui_layout_builder,
    ui_layout_exporters,
    version_history,
    vfx_kit,
    world_kit,
    world_kit_exporters,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_PRESETS_DIR = REPO_ROOT / "profiles" / "ui_presets"


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "characters",
        "dir_kits_root": tmp_path / "dir_kits",
        "mod_chars_root": tmp_path / "modular_characters",
        "worlds_root": tmp_path / "worlds",
        "scenes_root": tmp_path / "scenes",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "vfx_root": tmp_path / "vfx_kits",
        "packs_root": tmp_path / "packs",
        "staged_root": tmp_path / "staged",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def _make_dummy_job_still(jobs_root: Path, job_id: str = "job_s32", stem: str = "hero", w: int = 128, h: int = 128) -> Path:
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((24, 24, w - 24, h - 24), fill=(90, 140, 210, 255))
    img_path = jdir / f"{stem}_concept_q4_s101_rgba_00001.png"
    im.save(img_path, "PNG")
    (jdir / "manifest.json").write_text(json.dumps({"jobId": job_id, "assets": [{"id": stem, "file": img_path.name}]}), encoding="utf-8")
    return img_path


def _make_dummy_job_anim(jobs_root: Path, job_id: str = "job_anim32", name: str = "walk", frames_n: int = 4) -> Path:
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    cw, ch = 64, 64
    frames = []
    for i in range(frames_n):
        fr = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        d = ImageDraw.Draw(fr)
        d.rectangle((14 + i * 2, 16, 42 + i * 2, 52), fill=(210, 130 + i * 20, 70, 255))
        frames.append(fr)
    sheet, gif_frames, cols, rows, fmeta = refinement._pack_sheet_and_gif(frames, fps=10, loop=True)
    sheet_path = jdir / f"{name}_sheet.png"
    sheet.save(sheet_path, "PNG")
    gif_frames[0].save(jdir / f"{name}_preview.gif", save_all=True, append_images=gif_frames[1:], duration=100, loop=0)
    refinement._build_frames_board(frames).save(jdir / f"{name}_frames_board.png", "PNG")
    anim_meta = {
        "formatVersion": 1,
        "name": name,
        "spriteSheet": sheet_path.name,
        "cellWidth": cw,
        "cellHeight": ch,
        "columns": cols,
        "rows": rows,
        "frameCount": frames_n,
        "fps": 10,
        "loop": True,
        "frames": fmeta,
    }
    (jdir / f"{name}_animation.json").write_text(json.dumps(anim_meta), encoding="utf-8")
    (jdir / "manifest.json").write_text(json.dumps({"jobId": job_id}), encoding="utf-8")
    return sheet_path


def test_track_a_scene_tile_map_data_resize_qa_and_exports(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Ruins Biome",
        primary_terrain_prompt="mossy temple stone floor",
        secondary_terrain_prompt="clover grass",
        backdrop_prompt="misty forest skyline",
        props=[{"id": "prop_pillar", "name": "Stone Pillar", "shape": "pillar", "prompt": "mossy pillar"}],
        generate_gpu=False,
    )

    # 1. Binary TileMapLayer helper encoding: 2-byte version(0) + N * 12 bytes
    packed_str = world_kit_exporters.pack_godot_tile_map_data([(0, 0, 2, 3, 1, 0), (-1, 4, 3, 3, 3, 0)])
    assert packed_str.startswith("PackedByteArray(") and packed_str.endswith(")")
    raw_bytes = bytes(int(tok.strip()) for tok in packed_str[len("PackedByteArray("):-1].split(","))
    assert len(raw_bytes) == 2 + 2 * 12
    assert struct.unpack("<H", raw_bytes[:2])[0] == 0
    assert struct.unpack("<hhHHHH", raw_bytes[2:14]) == (0, 0, 2, 3, 1, 0)
    assert struct.unpack("<hhHHHH", raw_bytes[14:26]) == (-1, 4, 3, 3, 3, 0)

    # 2. World Godot export contains populated TileMapLayer binary data and validates cleanly
    wk_exp = world_kit_exporters.export_world_kit_pack(r["worlds_root"], r["packs_root"], wk["id"], target_engine="godot4")
    wk_zip = r["packs_root"] / f"{wk_exp['pack_id']}.zip"
    with zipfile.ZipFile(wk_zip, "r") as zf:
        demo_txt = zf.read("scenes/world_demo.tscn").decode("utf-8")
        assert 'type="TileMapLayer"' in demo_txt
        assert "tile_map_data = PackedByteArray(" in demo_txt
    val_wk = export_validator.validate_export_pack(wk_zip)
    assert val_wk["ok"] is True

    # 3. Export validator warns if a TileMapLayer omits tile_map_data
    bad_zip = tmp_path / "bad_tilemap.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("scenes/broken.tscn", '[gd_scene format=3]\n\n[node name="Root" type="Node2D"]\n\n[node name="GroundTiles" type="TileMapLayer" parent="."]\n')
    bad_val = export_validator.validate_export_pack(bad_zip)
    assert any("missing binary `tile_map_data`" in w for w in bad_val["warnings"])

    # 4. Resize tile grid beyond legacy 32x24 cap and build playable scene with TileMapData + QA
    resized = scene_assembler.resize_tile_grid([[1, 1], [1, 2]], 64, 48)
    assert len(resized) == 48 and len(resized[0]) == 64

    sc = scene_assembler.create_scene(
        r["scenes_root"],
        r["worlds_root"],
        r["vfx_root"],
        r["ui_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="SideScroller Test",
        world_kit_id=wk["id"],
        perspective="side_scroller",
        tile_grid=resized,
        dir_kits_root=r["dir_kits_root"],
    )
    assert sc["qa_summary"] is not None

    sc_exp = scene_assembler.export_scene_pack(
        r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"], r["packs_root"],
        sc["id"], target_engine="godot4", dir_kits_root=r["dir_kits_root"],
    )
    sc_zip = r["packs_root"] / f"{sc_exp['pack_id']}.zip"
    with zipfile.ZipFile(sc_zip, "r") as zf:
        play_txt = zf.read("scenes/playable_scene.tscn").decode("utf-8")
        assert 'type="TileMapLayer"' in play_txt
        assert "tile_map_data = PackedByteArray(" in play_txt
    assert export_validator.validate_export_pack(sc_zip)["ok"] is True

    # 5. Scene QA detects spawn-in-wall, prop-in-wall, floating prop, and missing platformer locomotion clips
    empty_grid = [[0 for _ in range(12)] for _ in range(8)]
    empty_grid[2][3] = 2  # wall at spawn (3,2) & prop
    broken_scene = {
        "perspective": "side_scroller",
        "tile_grid": empty_grid,
        "player": {
            "spawn_tile_x": 3,
            "spawn_tile_y": 2,
            "clips": [{"clip_name": "idle_pose"}],
        },
        "props": [
            {"id": "prop_pillar", "tile_x": 3, "tile_y": 2},
            {"id": "prop_pillar", "tile_x": 6, "tile_y": 1},  # above empty tile (6,2) -> floating
        ],
    }
    qa_bad = scene_assembler.run_scene_qa(broken_scene)
    assert "player_spawn_in_wall" in qa_bad["flags"]
    assert "prop_in_wall" in qa_bad["flags"]
    assert "floating_prop" in qa_bad["flags"]
    assert "missing_platformer_locomotion_clips" in qa_bad["warnings"]

    pit_scene = {
        "perspective": "side_scroller",
        "tile_grid": [[0] * 10 for _ in range(6)],
        "player": {"spawn_tile_x": 4, "spawn_tile_y": 1, "clips": []},
        "props": [],
    }
    assert "player_spawn_over_pit" in scene_assembler.run_scene_qa(pit_scene)["flags"]


def test_track_b_ui_layout_containers_wrap_mobile_qa_and_uxml(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    uk = ui_kit.create_ui_kit(
        r["ui_kits_root"],
        presets_dir=UI_PRESETS_DIR,
        name="Fantasy HUD",
        description="fantasy gold parchment hud",
        generate_icons=True,
    )

    elements = [
        {"id": "hud_vbox", "type": "vbox", "label": "HUD Column", "anchor": "top_left", "x": 16, "y": 16, "width": 320, "height": 220, "gap": 10},
        {"id": "long_lbl", "type": "label", "parent_id": "hud_vbox", "text": "Ancient Sanctum Guardian HP & Stamina Status Text Wrapped", "x": 12, "y": 12, "width": 290, "height": 54},
        {"id": "hp_bar", "type": "bar", "parent_id": "hud_vbox", "label": "Health", "label_position": "above", "x": 12, "y": 80, "width": 260, "height": 24, "fill_ratio": 0.72},
        {"id": "btn_a", "type": "button", "text": "Inventory", "x": 400, "y": 40, "width": 120, "height": 42},
        {"id": "btn_b", "type": "button", "text": "Skills", "x": 440, "y": 50, "width": 120, "height": 42},
    ]
    layout = ui_layout_builder.create_ui_layout(
        r["ui_layouts_root"],
        ui_kits_root=r["ui_kits_root"],
        name="Parented Test HUD",
        ui_kit_id=uk["id"],
        elements=elements,
    )

    # Hierarchical child rect stays nested relative to parent container
    elems_by_id = {e["id"]: e for e in layout["elements"]}
    rx, ry, _, _ = ui_layout_builder.compute_responsive_rect(
        elems_by_id["hp_bar"], 1280, 720, 1280, 720, elements_by_id=elems_by_id
    )
    assert rx == 32 and ry == 96

    # Render PNG succeeds with bundled font + above-bar label
    im = ui_layout_builder.render_ui_layout_image(
        layout, ui_kits_root=r["ui_kits_root"], viewport_width=1280, viewport_height=720
    )
    assert im.size == (1280, 720)

    # QA includes mobile_checks and detects sibling overlap between btn_a and btn_b
    qa_res = ui_layout_builder.run_ui_layout_qa(layout, kit=uk, include_mobile=True)
    assert len(qa_res["mobile_checks"]) >= 2
    assert any("btn_a<->btn_b" in ov for ov in qa_res["viewport_checks"][0]["overlaps"])

    # Godot export copies .ttf fonts and emits nested parent paths
    gd_exp = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="godot4"
    )
    gd_zip = r["packs_root"] / f"{gd_exp['pack_id']}.zip"
    with zipfile.ZipFile(gd_zip, "r") as zf:
        names = zf.namelist()
        assert any(n.endswith(".ttf") for n in names)
        tscn_files = [n for n in names if n.endswith(".tscn")]
        assert tscn_files
        tscn_txt = zf.read(tscn_files[0]).decode("utf-8")
        assert 'type="VBoxContainer"' in tscn_txt
        assert 'parent="HudVbox"' in tscn_txt or 'parent="hud_vbox"' in tscn_txt.lower()
    assert export_validator.validate_export_pack(gd_zip)["ok"] is True

    # Unity export includes native UI Toolkit UXML + USS files and validates cleanly
    uni_exp = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="unity"
    )
    uni_zip = r["packs_root"] / f"{uni_exp['pack_id']}.zip"
    with zipfile.ZipFile(uni_zip, "r") as zf:
        names = zf.namelist()
        assert any(n.endswith("_Layout.uxml") for n in names)
        assert any(n.endswith("_Layout.uss") for n in names)
    assert export_validator.validate_export_pack(uni_zip)["ok"] is True


def test_track_c_workbench_inpaint_outpaint_esrgan_and_revert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = _make_roots(tmp_path)
    _make_dummy_job_still(r["jobs_root"], "job_s32", "hero", w=512, h=512)
    _make_dummy_job_anim(r["jobs_root"], "job_anim32", "walk", frames_n=4)

    # 1. Local mask bounding-box crop-and-stitch stays tight for small masks on large sprites
    small_mask = np.zeros((1024, 1024), dtype=np.uint8)
    small_mask[480:500, 480:500] = 255
    cx0, cy0, cx1, cy1 = ai_inpaint._compute_mask_crop_box(small_mask, 1024, 1024)
    assert (cx1 - cx0) < 400 and (cy1 - cy0) < 400
    assert cx0 <= 480 and cx1 >= 500 and cy0 <= 480 and cy1 >= 500

    # 2. skip_birefnet keeps opaque interior untouched; exterior-seeded removal preserves isolated internal #1B1E24
    raw = Image.new("RGBA", (64, 64), (*ai_inpaint.MATTE_RGB, 255))
    d = ImageDraw.Draw(raw)
    d.rectangle((10, 10, 54, 54), fill=(180, 190, 210, 255))
    d.rectangle((26, 26, 36, 36), fill=(*ai_inpaint.MATTE_RGB, 255))  # isolated dark visor inside sprite

    opaque_out = ai_inpaint._extract_inpaint_alpha(raw, "recolor visor", skip_birefnet=True)
    assert int(np.asarray(opaque_out)[:, :, 3].min()) == 255

    # Fake cached BiRefNet prediction so _extract_inpaint_alpha exercises exterior-seeded flood-fill
    fake_models = tmp_path / "models"
    (fake_models / "birefnet").mkdir(parents=True, exist_ok=True)
    (fake_models / "birefnet" / "BiRefNet-general-epoch_244.onnx").write_bytes(b"stub")
    monkeypatch.setattr(ai_inpaint, "MODELS_DIR", fake_models)

    class _FakeBirefMod:
        @staticmethod
        def get_cached_session(_p: Path) -> object:
            return object()

        @staticmethod
        def predict_alpha_birefnet(_rgb: Image.Image, _p: Path, session: object = None) -> Image.Image:
            # Make outer border < 14 alpha while internal visor & body start at 255
            alpha = np.full((64, 64), 255, dtype=np.uint8)
            alpha[:6, :] = 0
            alpha[-6:, :] = 0
            alpha[:, :6] = 0
            alpha[:, -6:] = 0
            return Image.fromarray(alpha, "L")

    monkeypatch.setattr(ai_inpaint, "_birefnet_module", lambda: _FakeBirefMod)
    removed_out = ai_inpaint._extract_inpaint_alpha(raw, "remove outer matte glow", skip_birefnet=False)
    rem_a = np.asarray(removed_out)[:, :, 3]
    assert int(rem_a[2, 2]) == 0          # exterior border connected matte deleted
    assert int(rem_a[30, 30]) == 255      # isolated internal #1B1E24 visor preserved!

    # 3. Qwen inpaint graph wires style_lora and uploaded_style_ref cleanly
    g = ai_inpaint.build_qwen_inpaint_graph(
        "m.png",
        "k.png",
        "golden trim",
        "blur",
        style_lora={"filename": "pixel_lora.safetensors", "strength": 0.65},
        uploaded_style_ref="style_ref.png",
        expand_px=0,
    )
    assert g["7"]["class_type"] == "LoraLoaderModelOnly"
    assert g["12"]["class_type"] == "LoadImage"
    assert g["30"]["inputs"]["image2"] == ["12", 0]
    assert g["23"]["inputs"]["expand"] == 0

    # 4. Outpaint with feather_px=8 on opaque backdrop leaves no transparent moat
    opaque_wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Opaque Canyon",
        primary_terrain_prompt="red canyon rock floor",
        secondary_terrain_prompt="desert sand",
        backdrop_prompt="canyon sunset",
        props=[],
        generate_gpu=False,
    )
    staged_out = ai_outpaint_upscale.stage_ai_outpaint(
        r,
        r["staged_root"],
        {"target_type": "world_component", "source_id": opaque_wk["id"], "item_id": "tile_primary"},
        expand_left=32,
        expand_right=32,
        feather_px=8,
        simulate_offline=True,
    )
    after_arr = np.asarray(
        Image.open(r["staged_root"] / staged_out["edit_id"] / "after.png").convert("RGBA")
    )
    assert int(after_arr[:, :, 3].min()) == 255

    # Outpaint on loosely padded sprite warns excessive_empty_margin_before_outpaint & rescales pivot on apply
    padded_target = {"target_type": "job_still", "source_id": "job_s32", "item_id": "hero"}
    huge_pad = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(huge_pad).rectangle((60, 60, 140, 140), fill=(120, 180, 220, 255))
    huge_pad.save(r["jobs_root"] / "job_s32" / "hero_concept_q4_s101_rgba_00001.png", "PNG")
    refinement.apply_target(r, padded_target, {"pivot_x": 0.5, "pivot_y": 0.5})
    staged_spr = ai_outpaint_upscale.stage_ai_outpaint(
        r, r["staged_root"], padded_target, expand_left=100, expand_right=0, simulate_offline=True
    )
    assert "excessive_empty_margin_before_outpaint" in staged_spr["qa_warnings"]
    ai_inpaint.apply_staged_edit(r, r["staged_root"], staged_spr["edit_id"])
    rpx, rpy = refinement.get_job_item_pivot(r["jobs_root"] / "job_s32", "still:hero")
    assert rpx is not None and abs(rpx - ((0.5 * 200 + 100) / 300.0)) < 0.01

    # 5. ESRGAN graph builder + simulated upscale
    eg = ai_outpaint_upscale.build_esrgan_upscale_graph("in.png", "4x-UltraSharp.pth")
    assert eg["1"]["class_type"] == "UpscaleModelLoader"
    assert eg["3"]["class_type"] == "ImageUpscaleWithModel"
    up_res = ai_outpaint_upscale.stage_ai_upscale(
        r, r["staged_root"], {"target_type": "world_component", "source_id": opaque_wk["id"], "item_id": "tile_primary"},
        scale_factor=2, mode="esrgan", simulate_offline=True,
    )
    assert up_res["upscale_mode"] == "esrgan" and up_res["width"] == opaque_wk["tile_size"] * 2

    # 6. Animation apply_target rebuilds _frames_board.png & revert_target preserves Undo/Redo version history
    anim_target = {"target_type": "job_animation", "source_id": "job_anim32", "item_id": "anim:walk"}
    board_path = r["jobs_root"] / "job_anim32" / "walk_frames_board.png"
    old_board_bytes = board_path.read_bytes()
    refinement.apply_target(r, anim_target, {"trim_start": 1})
    assert board_path.read_bytes() != old_board_bytes

    still_target = {"target_type": "job_still", "source_id": "job_s32", "item_id": "hero"}
    rev_res = refinement.revert_target(r, still_target)
    assert rev_res["can_revert"] is False
    hist = version_history.list_versions(r, still_target)
    assert any(v["action"] == "revert" for v in hist["versions"])


def test_track_d_pixel_editor_pixel_qa_and_world_reroll(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)

    # 1. Uniform strided palette extraction samples across top & bottom halves
    tall = np.zeros((200, 64, 4), dtype=np.uint8)  # 12800 opaque pixels (> 4096 cap)
    tall[:100, :, :] = (20, 40, 80, 255)
    for y in range(100, 200):
        tall[y, :, :] = (220, 120 + (y % 40), 40, 255)
    pal = pixel_editor.extract_palette(Image.fromarray(tall, "RGBA"), max_colors=8)
    assert any(c["hex"].startswith("#D") or c["hex"].startswith("#E") for c in pal["colors"])

    # 2. Bresenham integer outline ellipse: exact 1px cardinal boundary, no filled center
    el_arr = np.zeros((32, 32, 4), dtype=np.uint8)
    pixel_editor.draw_pixel_ellipse(el_arr, 16, 16, 10, 6, (255, 100, 50, 255), filled=False)
    assert el_arr[16, 16, 3] == 0
    assert el_arr[10, 16, 3] == 255 and el_arr[22, 16, 3] == 255
    assert el_arr[16, 6, 3] == 255 and el_arr[16, 26, 3] == 255
    # Top vertex neighbor horizontally adjacent is part of 1px cap, row 11 center col 16 is transparent
    assert el_arr[11, 16, 3] == 0

    # 3. Dither strength < 1.0 stays strictly within palette_hex
    grad = np.zeros((24, 24, 4), dtype=np.uint8)
    for y in range(24):
        for x in range(24):
            grad[y, x] = (x * 10, y * 10, 120, 255)
    pal_hex = ["#102030", "#F0D090", "#40A0D0"]
    allowed_rgb = {tuple(pixel_editor.parse_color(h)[:3]) for h in pal_hex}
    for mode in ("none", "bayer_4x4", "floyd_steinberg"):
        d_im = pixel_editor.apply_dither_to_palette(Image.fromarray(grad, "RGBA"), pal_hex, mode=mode, strength=0.45)
        d_arr = np.asarray(d_im)
        uniq = {tuple(int(c) for c in px) for px in d_arr[:, :, :3].reshape(-1, 3)}
        assert uniq.issubset(allowed_rgb), f"{mode} introduced unmapped colors: {uniq - allowed_rgb}"

    # 4. Pixel-perfect L-corner pruning, Selout outline, and movable symmetry axis
    pruned = pixel_editor.prune_l_corners([(2, 2), (3, 2), (3, 3), (4, 3), (4, 4)])
    assert (3, 2) not in pruned and (4, 3) not in pruned
    assert (2, 2) in pruned and (3, 3) in pruned and (4, 4) in pruned

    box = np.zeros((16, 16, 4), dtype=np.uint8)
    box[4:12, 4:12] = (180, 140, 90, 255)
    sel = pixel_editor.apply_pixel_outline(Image.fromarray(box, "RGBA"), mode="selout")
    sel_arr = np.asarray(sel)
    assert sel_arr[3, 6, 3] == 255 and 10 <= int(sel_arr[3, 6, 0]) < 140

    sym_arr = np.zeros((20, 20, 4), dtype=np.uint8)
    pixel_editor.draw_pixel_point(sym_arr, 2, 5, (255, 255, 0, 255), symmetry_x=True, symmetry_axis_x=5)
    assert sym_arr[5, 8, 3] == 255 and sym_arr[5, 17, 3] == 0

    # 5. Pixel art QA: detects overflow, mixels, orphan speckles while clean 1x pixel art passes
    mixel_arr = np.zeros((48, 48, 4), dtype=np.uint8)
    # 2x-upscaled base blocks (few clean zones on even 2x grid)
    mixel_arr[8:40, 8:40] = (50, 90, 140, 255)
    mixel_arr[14:34, 14:34] = (140, 180, 90, 255)
    # Inject 1px mixel strokes across 2x boundaries + > 32 unique colors
    for k in range(34):
        x_i = 9 + (k % 15) * 2
        y_i = 9 + (k // 15) * 2
        mixel_arr[y_i, x_i] = (240 - k * 3, 30 + k * 4, 80 + k, 255)
    pqa = asset_qa.analyze_pixel_art_quality(Image.fromarray(mixel_arr, "RGBA"), max_palette=32)
    assert "pixel_palette_overflow" in pqa["flags"]
    assert "mixel_inconsistent_scale" in pqa["flags"]
    still_qa = asset_qa.analyze_still_qa(Image.fromarray(mixel_arr, "RGBA"), pixel_art=True, max_palette=32)
    assert "pixel_qa" in still_qa and "mixel_inconsistent_scale" in still_qa["qa_flags"]

    # Clean 1x native pixel art passes cleanly without mixel false positive
    clean1x = np.zeros((32, 32, 4), dtype=np.uint8)
    clean1x[8:24, 8:24] = (60, 110, 160, 255)
    clean1x[9:23, 9:23] = (90, 150, 200, 255)
    clean_pqa = asset_qa.analyze_pixel_art_quality(Image.fromarray(clean1x, "RGBA"), max_palette=32)
    assert clean_pqa["mixel_inconsistent"] is False and clean_pqa["flags"] == []

    # 6. World component reroll updates tile pixels & rebuilds atlas_blob.png
    wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Reroll Test",
        primary_terrain_prompt="dungeon cobblestone",
        secondary_terrain_prompt="cavern dirt",
        backdrop_prompt="",
        props=[{"id": "prop_crate", "name": "Crate", "shape": "crate", "prompt": "wooden crate"}],
        generate_gpu=False,
    )
    kdir = world_kit.safe_world_dir(r["worlds_root"], wk["id"])
    old_prim = (kdir / "assets" / "tiles" / "tile_primary.png").read_bytes()
    old_blob = (kdir / "assets" / "tiles" / "atlas_blob.png").read_bytes()
    wk_rerolled = world_kit.reroll_world_component(r["worlds_root"], wk["id"], "tile_primary", seed=777)
    assert (kdir / "assets" / "tiles" / "tile_primary.png").read_bytes() != old_prim
    assert (kdir / "assets" / "tiles" / "atlas_blob.png").read_bytes() != old_blob
    assert wk_rerolled["qa_summary"]["avg_score"] > 0
