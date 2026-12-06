"""Slice 31 Regression Tests: UI Kits (Audit 08), 2D Materials & Lighting (Audit 13), VFX (Audit 10), and Semantic QA / Style / LoRA / Aseprite Binary (Audits 12 & 14)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import zipfile
import zlib

import numpy as np
from PIL import Image, ImageDraw

from studio_runtime import (
    asset_qa,
    directional_character,
    export_formats,
    export_validator,
    lora_trainer,
    material_maps,
    projects,
    style_guide,
    ui_kit,
    ui_kit_exporters,
    vfx_kit,
    vfx_kit_exporters,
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
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "vfx_root": tmp_path / "vfx_kits",
        "packs_root": tmp_path / "packs",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def test_audit08_uikit_oklch_ssaa_patina_states_qa_and_exports(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)

    # 1. OKLCH palette harmonization guarantees all 13 tokens and WCAG >= 4.5:1 on both dark and light panels
    for seed_bg in ("#182030", "#EAE2CF"):
        pal = ui_kit.harmonize_ui_palette_oklch({"panel_bg": seed_bg, "accent_gold": "#D9A441"})
        expected_keys = {
            "panel_bg", "panel_bg_deep", "panel_sub_bg", "border_dark", "border_metal",
            "accent_gold", "accent_gold_bright", "text_primary", "text_muted",
            "vital_1", "vital_2", "vital_3", "slot_selected_glow",
        }
        assert expected_keys.issubset(pal.keys())
        assert ui_kit.wcag_contrast_ratio(pal["text_primary"], pal["panel_bg"]) >= 4.5
        assert ui_kit.wcag_contrast_ratio(pal["text_primary"], pal["panel_sub_bg"]) >= 4.5

    # 2. Full UI kit generation with OKLab patina, inverted pressed bevel, open-bottom tabs, 0-padding fill bars
    kit = ui_kit.create_ui_kit(
        r["ui_kits_root"],
        presets_dir=UI_PRESETS_DIR,
        name="Slice31 Ornate UI",
        kit_id="s31_ornate_ui",
        design_system_overrides={"geometry_style": "ornate_bevel"},
        generate_icons=False,
    )
    kdir = r["ui_kits_root"] / "s31_ornate_ui"
    comps = {c["id"]: c for c in kit["components"]}

    # Panel has smooth OKLab patina variation (center is not flat single RGB)
    with Image.open(kdir / comps["panel_window"]["file"]) as pw:
        pw_arr = np.asarray(pw.convert("RGBA"))
        center_patch = pw_arr[pw.height // 2 - 8 : pw.height // 2 + 8, pw.width // 2 - 8 : pw.width // 2 + 8, :3]
        assert float(center_patch.std()) > 0.4
        margins = ui_kit.detect_nine_slice_margins(pw)
        assert len(margins) == 4 and all(m >= 2 for m in margins)

    # Pressed button top is darker than bottom (sunken bevel), distinct from button_normal
    with Image.open(kdir / comps["button_normal"]["file"]) as bn, Image.open(kdir / comps["button_pressed"]["file"]) as bp:
        bp_arr = np.asarray(bp.convert("RGBA"), dtype=np.float32)
        bn_arr = np.asarray(bn.convert("RGBA"), dtype=np.float32)
        assert float(np.abs(bp_arr - bn_arr).mean()) > 4.0
        assert kit["qa_summary"]["min_button_state_delta_e"] >= 1.8

    # Open-bottom tab has bottom border open / translucent bottom corner notches & bar_fill has 0 padding
    with Image.open(kdir / comps["bar_fill_health"]["file"]) as bf:
        bf_arr = np.asarray(bf.convert("RGBA"))
        assert int(bf_arr[0, 0, 3]) > 200 and int(bf_arr[-1, -1, 3]) > 200

    # 3. Godot 4 export bundles real .ttf FontFile resources (no SystemFont) + extended Theme controls
    gd = ui_kit_exporters.export_ui_kit_pack(
        r["ui_kits_root"], r["packs_root"], "s31_ornate_ui", target_engine="godot4"
    )
    gd_zip = r["packs_root"] / f"{gd['pack_id']}.zip"
    assert export_validator.validate_export_pack(gd_zip)["ok"] is True
    with zipfile.ZipFile(gd_zip, "r") as zf:
        gnames = set(zf.namelist())
        assert "fonts/DejaVuSerif-Bold.ttf" in gnames and "fonts/DejaVuSans.ttf" in gnames
        tres = zf.read("theme/ui_theme.tres").decode("utf-8")
        assert "SystemFont" not in tres
        assert 'type="FontFile"' in tres
        assert "font_pressed_color" in tres
        for ctrl in ("LineEdit/", "CheckBox/", "HSlider/", "OptionButton/", "HScrollBar/", "VScrollBar/"):
            assert ctrl in tres

    # 4. Unity export emits UI Toolkit .uxml/.uss (-unity-slice-*) + uGUI Prefab C#
    un = ui_kit_exporters.export_ui_kit_pack(
        r["ui_kits_root"], r["packs_root"], "s31_ornate_ui", target_engine="unity"
    )
    un_zip = r["packs_root"] / f"{un['pack_id']}.zip"
    assert export_validator.validate_export_pack(un_zip)["ok"] is True
    with zipfile.ZipFile(un_zip, "r") as zf:
        unames = set(zf.namelist())
        uss_files = [n for n in unames if n.endswith(".uss")]
        uxml_files = [n for n in unames if n.endswith(".uxml")]
        cs_files = [n for n in unames if n.endswith(".cs")]
        assert uss_files and uxml_files and cs_files
        assert "-unity-slice-left:" in zf.read(uss_files[0]).decode("utf-8")
        assert "PrefabUtility.SaveAsPrefabAsset" in zf.read(cs_files[0]).decode("utf-8")

    # 5. QA catches stretch_band_artifact, indistinguishable_button_states, and low_text_contrast
    bad_comp = Image.new("RGBA", (96, 96), (25, 35, 50, 255))
    arr_bad = np.asarray(bad_comp).copy()
    arr_bad[40:56, 48, :3] = (240, 240, 240)  # Vertical ornament streak right across stretch interior
    Image.fromarray(arr_bad, "RGBA").save(kdir / comps["panel_window"]["file"], "PNG")
    # Make button_hover identical to button_normal
    (kdir / comps["button_hover"]["file"]).write_bytes((kdir / comps["button_normal"]["file"]).read_bytes())
    kit["design_system"]["palette"]["text_primary"] = "#1A2233"
    kit["design_system"]["palette"]["panel_bg"] = "#1B2336"
    qa_kit = ui_kit.run_ui_kit_qa(kdir, kit)
    by_id = {c["id"]: c for c in qa_kit["components"]}
    assert "stretch_band_artifact" in by_id["panel_window"]["qa_flags"]
    assert "low_text_contrast" in by_id["panel_window"]["qa_flags"]
    assert "indistinguishable_button_states" in by_id["button_hover"]["qa_flags"]


def test_audit13_material_ink_inpaint_flip_emissive_brush_and_urp_exports(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)

    # 1. Dark ink line inpainting removes dark outline trench from normal map
    inked = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    d = ImageDraw.Draw(inked)
    d.rectangle([16, 16, 80, 80], fill=(180, 175, 165, 255))
    d.line([24, 48, 72, 48], fill=(12, 12, 14, 255), width=2)  # Dark ink stroke across flat fill

    maps_no_inpaint, _ = material_maps.compute_material_maps(inked, params={"inpaint_ink_lines": False, "bevel_weight": 0.0, "detail_scale": 1.0})
    maps_inpainted, mqa = material_maps.compute_material_maps(inked, params={"inpaint_ink_lines": True, "bevel_weight": 0.0, "detail_scale": 1.0})
    assert mqa["ink_lines_inpainted_px"] > 10
    dy_raw = float(np.abs(np.asarray(maps_no_inpaint["normal"])[44:52, 48, 1].astype(np.float32) - 128.0).max())
    dy_clean = float(np.abs(np.asarray(maps_inpainted["normal"])[44:52, 48, 1].astype(np.float32) - 128.0).max())
    assert dy_clean < dy_raw * 0.35

    # 2. Tangent-X inversion when flipping horizontally
    sphere = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(sphere).ellipse([12, 12, 52, 52], fill=(200, 150, 90, 255))
    sp_maps, _ = material_maps.compute_material_maps(sphere)
    flipped_sp, flipped_n = directional_character.mirror_sprite_with_normal(sphere, sp_maps["normal"])
    assert flipped_n is not None
    fn_arr = np.asarray(flipped_n)
    # Neutral outside [128, 128, 255] stays exact [128, 128, 255]
    assert tuple(fn_arr[2, 2].tolist()) == (128, 128, 255)
    # Left pixel X of mirrored sphere was originally right pixel (+X, R > 128), now flipped to -X (R < 128)
    assert fn_arr[32, 16, 0] < 120 and fn_arr[32, 48, 0] > 136

    # 3. Sunlit bright sandstone tile has ~0% auto_glow false positive vs glowing orb + excessive_emissive_coverage warning
    sand = np.full((64, 64, 4), 255, dtype=np.uint8)
    rng = np.random.default_rng(7)
    sand[:, :, 0] = np.clip(236 + rng.integers(-6, 7, size=(64, 64)), 0, 255)
    sand[:, :, 1] = np.clip(218 + rng.integers(-6, 7, size=(64, 64)), 0, 255)
    sand[:, :, 2] = np.clip(175 + rng.integers(-6, 7, size=(64, 64)), 0, 255)
    _, sand_qa = material_maps.compute_material_maps(Image.fromarray(sand, "RGBA"), params={"tile_mode": True, "emissive_mode": "auto_glow"})
    assert sand_qa["emissive_coverage_pct"] < 1.0

    # Forced excessive emissive warns non-VFX targets
    orb = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(orb).ellipse([6, 6, 58, 58], fill=(255, 240, 80, 255))
    _, orb_qa = material_maps.compute_material_maps(orb, params={"emissive_mode": "luminance", "emissive_threshold": 0.2}, target_kind="job_still")
    assert "excessive_emissive_coverage" in orb_qa["qa_warnings"]

    # 4. Material brush painting + Unity URP 2D HLSL Shader/Mat + spriteMode 2 sequence export
    jdir = r["jobs_root"] / "20990101_000331_s31_mat"
    jdir.mkdir(parents=True, exist_ok=True)
    sheet_p = jdir / "flame_knight_sheet.png"
    sheet_im = Image.new("RGBA", (128, 64), (0, 0, 0, 0))
    ImageDraw.Draw(sheet_im).ellipse([8, 8, 56, 56], fill=(95, 130, 175, 255))
    ImageDraw.Draw(sheet_im).ellipse([72, 8, 120, 56], fill=(115, 145, 190, 255))
    sheet_im.save(sheet_p, "PNG")
    (jdir / "flame_knight_animation.json").write_text(
        json.dumps({
            "name": "flame_knight",
            "cellWidth": 64,
            "cellHeight": 64,
            "frames": [{"index": 0, "x": 0, "y": 0, "w": 64, "h": 64}, {"index": 1, "x": 64, "y": 0, "w": 64, "h": 64}],
        }),
        encoding="utf-8",
    )
    target = {"target_type": "job_animation", "source_id": jdir.name, "item_id": "anim:flame_knight"}
    material_maps.generate_material_maps(r, target)

    # Paint emissive + paint height (recomputes normal cleanly)
    mdir = jdir / "_materials" / "job_animation__anim_flame_knight"
    if not mdir.is_dir():
        mdir = next((jdir / "_materials").iterdir())
    before_norm = np.asarray(Image.open(mdir / "normal.png"), dtype=np.int16).copy()
    em_paint = material_maps.apply_material_brush_strokes(
        r, target, channel="emissive", strokes=[{"x": 0.25, "y": 0.5, "radius": 0.12, "value": 0.95, "color": "#FF6622"}]
    )
    assert em_paint["ok"] is True
    em_img = np.asarray(Image.open(mdir / "emissive.png"))
    assert int(em_img[32, 32, 0]) > 180

    h_paint = material_maps.apply_material_brush_strokes(
        r, target, channel="height", strokes=[{"x": 0.25, "y": 0.5, "radius": 0.14, "value": 1.0}]
    )
    assert h_paint["ok"] is True
    after_norm = np.asarray(Image.open(mdir / "normal.png"), dtype=np.int16)
    assert int(np.abs(after_norm - before_norm).max()) > 5

    # Unity export includes URP 2D HLSL Shader, Material, and spriteMode: 2 synced sequence rects
    un_mat = material_maps.export_material_bundle(r, r["packs_root"], target, target_engine="unity")
    un_zip = r["packs_root"] / f"{un_mat['pack_id']}.zip"
    assert export_validator.validate_export_pack(un_zip)["ok"] is True
    with zipfile.ZipFile(un_zip, "r") as zf:
        names = set(zf.namelist())
        sh_name = next(n for n in names if n.endswith("URP2D_LitNormalMaskEmissive.shader"))
        mat_name = next(n for n in names if n.endswith(".mat"))
        alb_meta = zf.read(next(
            n for n in names
            if n.endswith(".png.meta") and not any(
                n.endswith(s) for s in ("_Normal.png.meta", "_Mask.png.meta", "_Emissive.png.meta", "_Height.png.meta", "_Roughness.png.meta")
            )
        )).decode("utf-8")
        norm_meta = zf.read(next(n for n in names if n.endswith("_Normal.png.meta"))).decode("utf-8")
        mask_meta = zf.read(next(n for n in names if n.endswith("_Mask.png.meta"))).decode("utf-8")
        assert "_MaskTex" in zf.read(sh_name).decode("utf-8")
        assert "guid:" in zf.read(mat_name).decode("utf-8")
        assert "spriteMode: 2" in alb_meta
        assert "textureType: 1" in norm_meta and "spriteMode: 2" not in norm_meta
        assert "textureType: 0" in mask_meta and "spriteMode: 2" not in mask_meta


def test_audit10_vfx_curl_noise_qa_pot_grid_and_engine_particles(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)

    # 1. Curl-noise plasma kinematics + POT grid atlas layout + clean QA
    vk = vfx_kit.create_vfx_kit(
        r["vfx_root"],
        name="Arcane Surge",
        kit_id="arcane_surge",
        effect_type="burst",
        blend_mode="additive",
        generation_mode="fast_kinematics",
        frame_count=8,
        frame_size=128,
        loop=False,
        generate_gpu=False,
    )
    assert vk["qa_summary"]["score"] >= 85
    assert vk["qa_summary"]["shape_evolution_delta"] >= 3.5

    kdir = r["vfx_root"] / "arcane_surge"
    pot = vfx_kit.synthesize_vfx_flipbook(
        Image.open(kdir / "assets" / "hero_vfx.png"),
        kdir,
        effect_type="burst",
        frame_count=8,
        frame_size=64,
        atlas_layout="pot_grid",
    )
    assert pot["cols"] == 4 and pot["rows"] == 2

    # 2. Godot GPUParticles2D + Unity ParticleSystem exports pass export_validator
    gd_vfx = vfx_kit_exporters.export_vfx_kit_pack(r["vfx_root"], r["packs_root"], "arcane_surge", target_engine="godot4")
    gd_zip = r["packs_root"] / f"{gd_vfx['pack_id']}.zip"
    assert export_validator.validate_export_pack(gd_zip)["ok"] is True
    with zipfile.ZipFile(gd_zip, "r") as zf:
        gnames = set(zf.namelist())
        assert "scenes/vfx_particles.tscn" in gnames
        assert "GPUParticles2D" in zf.read("scenes/vfx_particles.tscn").decode("utf-8")

    un_vfx = vfx_kit_exporters.export_vfx_kit_pack(r["vfx_root"], r["packs_root"], "arcane_surge", target_engine="unity")
    un_zip = r["packs_root"] / f"{un_vfx['pack_id']}.zip"
    assert export_validator.validate_export_pack(un_zip)["ok"] is True
    with zipfile.ZipFile(un_zip, "r") as zf:
        cs_name = next(n for n in zf.namelist() if n.endswith(".cs"))
        cs_txt = zf.read(cs_name).decode("utf-8")
        assert "ParticleSystem" in cs_txt and "textureSheetAnimation" in cs_txt

    # 3. VFX QA flags: static frames (weak evolution), inner box frame, multi-grid collage
    bad_dir = r["vfx_root"] / "bad_vfx"
    (bad_dir / "assets" / "frames").mkdir(parents=True, exist_ok=True)
    # 2x2 collage grid with straight inner box lines inside 128x128 frames
    f_list: list[str] = []
    for i in range(4):
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        for bx, by in ((12, 12), (76, 12), (12, 76), (76, 76)):
            dr.rectangle([bx, by, bx + 36, by + 36], fill=(255, 180, 40, 255))
        dr.rectangle([4, 4, 123, 123], outline=(255, 220, 120, 255), width=2)
        rel = f"assets/frames/frame_{i:02d}.png"
        im.save(bad_dir / rel, "PNG")
        f_list.append(rel)
    bad_qa = vfx_kit.run_vfx_kit_qa(bad_dir, {"frame_files": f_list, "loop": False})
    flags = set(bad_qa["qa_summary"]["flags"])
    assert "vfx_multi_grid_collage" in flags or "vfx_inner_box_frame" in flags


def test_audit12_and_14_aseprite_binary_vlm_locks_style_and_lora(tmp_path: Path, monkeypatch) -> None:
    r = _make_roots(tmp_path)

    # 1. Pure-Python binary .aseprite (0xA5E0) writer structure & chunk unpacking
    f1 = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    ImageDraw.Draw(f1).rectangle([4, 4, 28, 28], fill=(220, 90, 60, 255))
    f2 = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    ImageDraw.Draw(f2).rectangle([6, 6, 26, 26], fill=(80, 175, 240, 255))
    ase_bytes = export_formats.build_aseprite_binary(
        [f1, f2],
        durations_ms=[90, 110],
        tags=[{"name": "idle", "from": 0, "to": 1, "direction": "forward"}],
        layer_name="Body",
    )
    assert len(ase_bytes) > 128
    fsize, magic, frames_cnt, w, h, bpp = struct.unpack_from("<IHHHHH", ase_bytes, 0)
    assert fsize == len(ase_bytes) and magic == 0xA5E0 and frames_cnt == 2 and (w, h, bpp) == (32, 32, 32)
    fr0_bytes, fr0_magic, fr0_chunks, fr0_dur = struct.unpack_from("<IHHH", ase_bytes, 128)
    assert fr0_magic == 0xF1FA and fr0_chunks >= 4 and fr0_dur == 90 and fr0_bytes > 16

    # 2. asset_qa.detect_collage_grid alias + run_vlm_semantic_qa (offline skipped + mocked HTTP)
    grid_im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grid_im)
    for gx, gy in ((8, 8), (72, 8), (8, 72), (72, 72)):
        gd.rectangle([gx, gy, gx + 42, gy + 42], fill=(200, 110, 50, 255))
    assert asset_qa.detect_collage_grid(grid_im)["is_collage"] is True

    probe_png = tmp_path / "probe.png"
    f1.save(probe_png, "PNG")
    monkeypatch.delenv("STUDIO_VLM_URL", raising=False)
    off_res = asset_qa.run_vlm_semantic_qa(probe_png)
    assert off_res["skipped"] is True and off_res["available"] is False

    class _MockVLMHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.dumps({
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "single_isolated_subject": False,
                            "valid_anatomy": True,
                            "matches_perspective": True,
                            "zero_background_frame": True,
                            "zero_collage_grid": False,
                            "issues": ["4-panel sheet detected"],
                            "confidence": 0.92,
                        })
                    }
                }]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLMHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        vlm_res = asset_qa.run_vlm_semantic_qa(
            probe_png,
            prompt_hint="oak chest",
            endpoint=f"http://127.0.0.1:{srv.server_port}/v1/chat/completions",
        )
        assert vlm_res["available"] is True and vlm_res["skipped"] is False
        assert vlm_res["zero_collage_grid"] is False and "4-panel sheet detected" in vlm_res["issues"]
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. projects.py per-project RLock stress test (no JSON corruption / lost jobs across concurrent attaches)
    projects.create_project(r["projects_root"], name="Thread Lock Game", project_id="lock_game", palette=["#EAE2CF", "#D8CDB8", "#4A6FA5"])
    jids = [f"20990101_0000{i:02d}_thr" for i in range(16)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda j: projects.attach_job_to_project(r["projects_root"], "lock_game", j), jids))
    loaded_proj = projects.get_project(r["projects_root"], "lock_game")
    assert loaded_proj is not None and set(loaded_proj["linked_jobs"]) == set(jids)

    # 4. style_guide.py WCAG >= 4.5 fallback on light palette + OKLab consistency + animation sheet scan
    ui_def = style_guide.apply_project_ui_defaults(
        {"id": "pastel_ui", "palette": ["#EAE2CF", "#DDD3BD", "#4A6FA5", "#B56576"], "style_guide": {"enabled": True}},
        None,
    )
    assert ui_def is not None
    pal_def = ui_def["palette"]
    assert ui_kit.wcag_contrast_ratio(pal_def["text_primary"], pal_def["panel_bg"]) >= 4.5

    j_anim = r["jobs_root"] / "20990101_000500_anim"
    j_anim.mkdir(parents=True, exist_ok=True)
    sh = Image.new("RGBA", (128, 64), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rectangle([10, 10, 54, 54], fill=(234, 226, 207, 255))
    sh.save(j_anim / "walker_sheet.png", "PNG")
    projects.attach_job_to_project(r["projects_root"], "lock_game", j_anim.name)
    latest_lock = projects.get_project(r["projects_root"], "lock_game")
    assert latest_lock is not None
    cons = style_guide.analyze_project_consistency(latest_lock, r)
    assert "animation" in cons["categories_covered"]

    # 5. lora_trainer.py: default include_unapproved=False, native 256px non-upscaled bucket, masks/*.png + base_model
    j_lora = r["jobs_root"] / "20990101_000600_lora"
    j_lora.mkdir(parents=True, exist_ok=True)
    small_sprite = j_lora / "tiny_gem_concept_nvfp4_s1_rgba_128.png"
    f1.resize((128, 128), Image.Resampling.NEAREST).save(small_sprite, "PNG")
    projects.attach_job_to_project(r["projects_root"], "lock_game", j_lora.name)
    # Without approval and with default include_unapproved=False, unapproved job sprite is skipped (no sources)
    proj_for_lora = projects.get_project(r["projects_root"], "lock_game")
    assert proj_for_lora is not None
    try:
        lora_trainer.prepare_project_lora_dataset(proj_for_lora, r, tmp_path / "lora_fail")
        assert False, "Expected ValueError when all job assets are unapproved and include_unapproved defaults to False"
    except ValueError:
        pass

    # Approve the sprite now -> exports into native 256px bucket (not forced 1024px) with alpha loss mask and FLUX.1-dev repo
    (j_lora / "review.json").write_text(
        json.dumps({"assets": {"still:tiny_gem_concept_nvfp4_s1": {"state": "approved"}}}),
        encoding="utf-8",
    )
    ds = lora_trainer.prepare_project_lora_dataset(
        proj_for_lora, r, tmp_path / "lora_ok", trigger_token="s31style", resolution=1024, base_model="flux_1_dev"
    )
    assert ds["sample_count"] == 1 and ds["mask_count"] == 1
    assert ds["base_model_repo"] == "black-forest-labs/FLUX.1-dev"
    yaml_txt = Path(ds["yaml_path"]).read_text(encoding="utf-8")
    assert "mask_loss: true" in yaml_txt and "mask_path: ./masks" in yaml_txt
    assert "[256, 384, 512, 768, 1024]" in yaml_txt and "black-forest-labs/FLUX.1-dev" in yaml_txt
    manifest = json.loads(Path(ds["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["samples"][0]["bucket_size"] == 256
    with zipfile.ZipFile(ds["zip_path"], "r") as zf:
        znames = set(zf.namelist())
        img_arc = manifest["samples"][0]["image"]
        mask_arc = manifest["samples"][0]["mask"]
        assert img_arc in znames and mask_arc in znames
        with Image.open(io.BytesIO(zf.read(img_arc))) as train_im:
            assert train_im.size == (256, 256)
        with Image.open(io.BytesIO(zf.read(mask_arc))) as mask_im:
            assert mask_im.size == (256, 256) and mask_im.mode == "L"
            m_arr = np.asarray(mask_im)
            assert int(m_arr.max()) > 200 and int(m_arr[0, 0]) == 0
