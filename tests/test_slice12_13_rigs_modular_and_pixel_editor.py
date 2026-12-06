"""Unit & integration tests for Slice 12 (Modular Rigs & Transitions) and Slice 13 (Pixel Editor, Outpaint & Upscale)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_runtime import (  # noqa: E402
    ai_inpaint,
    ai_outpaint_upscale,
    animation_rig,
    directional_character,
    modular_character,
    modular_character_exporters,
    pixel_editor,
    refinement,
    version_history,
    vfx_kit,
)


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "jobs_root": tmp_path / "jobs",
        "worlds_root": tmp_path / "worlds",
        "vfx_root": tmp_path / "vfx",
        "ui_kits_root": tmp_path / "ui_kits",
        "dir_kits_root": tmp_path / "dir_kits",
        "projects_root": tmp_path / "projects",
        "rigs_root": tmp_path / "rigs",
        "mod_root": tmp_path / "modular_chars",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def test_animation_rig_crud_fk_multiphase_and_transition_continuity(tmp_path: Path) -> None:
    rigs_root = tmp_path / "rigs"
    builtin = animation_rig.list_rigs(rigs_root)
    ids = {r["id"] for r in builtin}
    assert {"humanoid_standard", "quadruped_standard", "flying_standard"}.issubset(ids)

    # Built-in rig cannot be deleted
    with pytest.raises(ValueError):
        animation_rig.delete_custom_rig(rigs_root, "humanoid_standard")

    # Custom rig create -> list -> get -> delete
    custom = animation_rig.create_custom_rig(
        rigs_root, name="Nimble Rogue Rig", base_rig_id="humanoid_standard"
    )
    assert custom["is_builtin"] is False
    assert any(r["id"] == custom["id"] for r in animation_rig.list_rigs(rigs_root))
    fetched = animation_rig.get_rig(rigs_root, custom["id"])
    assert fetched is not None and len(fetched["bones"]) == 11

    # Walk contact swap & seamless cyclic wrap t=0.0 == t=1.0
    p_w0 = animation_rig.evaluate_rig_pose(fetched, "walk", 0.0, direction="e")
    p_w5 = animation_rig.evaluate_rig_pose(fetched, "walk", 0.5, direction="e")
    p_w1 = animation_rig.evaluate_rig_pose(fetched, "walk", 1.0, direction="e")
    assert p_w0["front_leg"]["local_angle_deg"] < 0 < p_w5["front_leg"]["local_angle_deg"]
    assert abs(p_w0["front_leg"]["world_x"] - p_w1["front_leg"]["world_x"]) < 1e-4

    # Attack anticipation pullback -> snap strike
    p_ant = animation_rig.evaluate_rig_pose(fetched, "attack", 0.24, direction="e")
    p_str = animation_rig.evaluate_rig_pose(fetched, "attack", 0.48, direction="e")
    assert p_ant["front_arm"]["local_angle_deg"] < -30.0
    assert p_str["front_arm"]["local_angle_deg"] > 50.0

    # Transition boundary continuity: attack(1.0) == trans(0.0) and trans(1.0) == idle(0.0)
    tr_clip = animation_rig.synthesize_transition_clip(fetched, "attack", "idle")
    att_end = animation_rig.evaluate_rig_pose(fetched, "attack", 1.0, direction="e")
    tr_start = animation_rig.evaluate_rig_pose(fetched, "attack_to_idle", 0.0, direction="e", custom_clip=tr_clip)
    tr_end = animation_rig.evaluate_rig_pose(fetched, "attack_to_idle", 1.0, direction="e", custom_clip=tr_clip)
    idle_start = animation_rig.evaluate_rig_pose(fetched, "idle", 0.0, direction="e")
    for bid in ("torso", "front_arm", "weapon_socket", "front_leg"):
        assert abs(att_end[bid]["world_angle_deg"] - tr_start[bid]["world_angle_deg"]) < 1e-3
        assert abs(idle_start[bid]["world_angle_deg"] - tr_end[bid]["world_angle_deg"]) < 1e-3

    # Delete custom rig works cleanly
    assert animation_rig.delete_custom_rig(rigs_root, custom["id"])["deleted"] is True
    assert animation_rig.get_rig(rigs_root, custom["id"]) is None

    # Directional character supports "run" & transition actions while still validating bad action names
    assert "run" in directional_character.ALLOWED_ACTIONS
    with pytest.raises(ValueError):
        directional_character.create_directional_kit(
            tmp_path / "dirs", tmp_path / "jobs", tmp_path / "chars",
            name="Invalid Act", actions=["laser_dance"], generate_gpu=False,
        )


def test_modular_character_loadouts_heuristic_split_and_godot_generic_exports(tmp_path: Path) -> None:
    roots = _make_roots(tmp_path)
    mod_root, rigs_root = roots["mod_root"], roots["rigs_root"]
    packs_root = tmp_path / "packs"

    ch = modular_character.create_modular_character(
        mod_root,
        rigs_root,
        name="Paladin Vanguard",
        char_id="paladin_van",
        rig_id="humanoid_standard",
        cell_size=128,
        palette=["#2E6B5E", "#E6B84D", "#C84B52"],
        render_default_clips=True,
    )
    assert ch["active_loadout"] == "paladin"
    assert ch["art_source"] == "starter_placeholder"
    assert ch["qa_summary"]["uses_placeholder_geometry"] is True
    assert "placeholder_starter_geometry" in ch["qa_summary"]["flags"]
    assert ch["qa_summary"]["avg_score"] <= 65
    assert ch["qa_summary"]["clips_checked"] > 0 and not ch["qa_summary"]["empty_clips"]
    pal_clip = next(c for c in ch["clips"] if c["action"] == "idle" and c["direction"] == "e")
    pal_bytes = (mod_root / ch["id"] / pal_clip["sheet_file"]).read_bytes()

    # Swap to mage loadout (frost staff + ranger hood + arcane vestments) & re-render
    ch_mage = modular_character.update_modular_character(mod_root, char_id="paladin_van", loadout="mage")
    assert ch_mage["active_loadout"] == "mage"
    ch_mage = modular_character.render_modular_clips(
        mod_root, rigs_root, "paladin_van",
        actions=["idle", "walk", "attack"],
        transitions=["attack_to_idle"],
        directions=["e", "w"],
    )
    mage_clip = next(c for c in ch_mage["clips"] if c["action"] == "idle" and c["direction"] == "e")
    mage_bytes = (mod_root / ch["id"] / mage_clip["sheet_file"]).read_bytes()
    assert pal_bytes != mage_bytes

    # Attach custom variant PNG on weapon slot & test slot tint
    custom_im = Image.new("RGBA", (32, 64), (0, 0, 0, 0))
    ImageDraw.Draw(custom_im).rectangle((10, 4, 22, 58), fill=(240, 120, 40, 255))
    buf = io.BytesIO()
    custom_im.save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    ch_cust = modular_character.add_slot_variant(
        mod_root, roots, char_id="paladin_van", slot="weapon", variant_id="sun_spear", label="Sun Spear", png_b64=b64
    )
    assert any(v["variant_id"] == "sun_spear" for s in ch_cust["slots"] if s["slot"] == "weapon" for v in s["variants"])

    # Export to Godot 4 (SpriteFrames + Live Hierarchical Swappable Rig) and Generic ZIP
    gd_res = modular_character_exporters.export_modular_character_pack(
        mod_root, rigs_root, packs_root, "paladin_van", target_engine="godot4", godot_res_root="res://chars/paladin"
    )
    assert gd_res["ok"] is True
    assert "scenes/modular_rig.tscn" in gd_res["godot_files"]
    assert "resources/rig_animations.tres" in gd_res["godot_files"]
    gd_pack = tmp_path / "gd_unpacked"
    with zipfile.ZipFile(packs_root / f"{gd_res['pack_id']}.zip") as zf:
        zf.extractall(gd_pack)
    tscn_txt = (gd_pack / "scenes" / "modular_rig.tscn").read_text(encoding="utf-8")
    gd_txt = (gd_pack / "scenes" / "modular_rig.gd").read_text(encoding="utf-8")
    lib_txt = (gd_pack / "resources" / "rig_animations.tres").read_text(encoding="utf-8")
    assert '[node name="SkeletonRoot" type="Node2D"' in tscn_txt
    assert "func set_equipment_slot(" in gd_txt and "func apply_loadout(" in gd_txt
    assert '[gd_resource type="AnimationLibrary"' in lib_txt and 'resource_name = "attack_to_idle"' in lib_txt

    gen_res = modular_character_exporters.export_modular_character_pack(
        mod_root, rigs_root, packs_root, "paladin_van", target_engine="generic"
    )
    assert "rig_skeleton.json" in gen_res["engine_files"]

    # Heuristic sprite splitter honestly tags source_kind="heuristic_split" and clears placeholder QA warning
    flat = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(flat).rounded_rectangle((36, 16, 92, 118), radius=12, fill=(90, 140, 210, 255))
    split_ch = modular_character.import_sprite_as_heuristic_layers(
        mod_root, rigs_root, char_name="Split Sprite", sprite_im=flat
    )
    torso_slot = next(s for s in split_ch["slots"] if s["slot"] == "torso")
    assert any(v["source_kind"] == "heuristic_split" for v in torso_slot["variants"])
    assert split_ch["active_loadout"] == "hero_sprite"
    assert split_ch["qa_summary"]["uses_placeholder_geometry"] is False
    assert "placeholder_starter_geometry" not in split_ch["qa_summary"]["flags"]
    assert split_ch["qa_summary"]["avg_score"] >= 90


def test_pixel_editor_drawing_symmetry_palette_dither_outline_and_curves(tmp_path: Path) -> None:
    roots = _make_roots(tmp_path)
    jdir = roots["jobs_root"] / "20990101_000120_px_job"
    jdir.mkdir(parents=True, exist_ok=True)
    still_p = jdir / "gem_concept_nvfp4_s1_rgba_32.png"

    # 32x32 sprite with gradient fill inside center circle & fully transparent border
    im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    arr0 = np.asarray(im, dtype=np.uint8).copy()
    yy, xx = np.mgrid[0:32, 0:32]
    inside = ((xx - 16) ** 2 + (yy - 16) ** 2) <= 9 ** 2
    arr0[inside, 0] = np.clip(40 + xx[inside] * 8, 0, 255).astype(np.uint8)
    arr0[inside, 1] = np.clip(60 + yy[inside] * 7, 0, 255).astype(np.uint8)
    arr0[inside, 2] = 190
    arr0[inside, 3] = 255
    orig_im = Image.fromarray(arr0, "RGBA")
    orig_im.save(still_p, "PNG")
    orig_sha = hashlib.sha256(still_p.read_bytes()).hexdigest()

    # Palette extraction
    pal = pixel_editor.extract_palette(orig_im, max_colors=8)
    assert pal["unique_colors"] > 1 and len(pal["colors"]) >= 2

    # Crisp symmetry drawing + Bresenham line + flood fill (zero AA blur)
    drawn, _ = pixel_editor.apply_pixel_ops_to_image(
        orig_im,
        {
            "symmetry_x": True,
            "pixels": [{"x": 4, "y": 5, "color": "#FF2244"}],
            "lines": [{"x0": 4, "y0": 15, "x1": 6, "y1": 15, "color": "#22FF88"}],
        },
    )
    d_arr = np.asarray(drawn, dtype=np.uint8)
    assert tuple(d_arr[5, 4]) == (255, 34, 68, 255)
    assert tuple(d_arr[5, 27]) == (255, 34, 68, 255)  # Horizontal mirror at 31 - 4 = 27!
    assert tuple(d_arr[15, 5]) == (34, 255, 136, 255)

    # Bayer 4x4 and Floyd-Steinberg dithering preserve exact alpha channel bit-for-bit
    target_pal = ["#1A2233", "#3FA7D6", "#F4C95D", "#E86A33"]
    allowed_rgb = {(0x1A, 0x22, 0x33), (0x3F, 0xA7, 0xD6), (0xF4, 0xC9, 0x5D), (0xE8, 0x6A, 0x33)}
    for mode in ("bayer_4x4", "floyd_steinberg"):
        dith = pixel_editor.apply_dither_to_palette(orig_im, target_pal, mode=mode, strength=1.0)
        q_arr = np.asarray(dith, dtype=np.uint8)
        assert np.array_equal(q_arr[:, :, 3], arr0[:, :, 3])
        assert not np.any(q_arr[~inside, :3] != 0)
        if mode == "floyd_steinberg":
            fg_cols = {tuple(int(v) for v in px) for px in q_arr[inside, :3]}
            assert fg_cols.issubset(allowed_rgb)

    # 4-neighbor vs 8-neighbor outline
    box = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    ImageDraw.Draw(box).rectangle((5, 5, 10, 10), fill=(200, 120, 60, 255))
    o4 = np.asarray(pixel_editor.apply_pixel_outline(box, mode="4neighbor", color_hex="#111111"), dtype=np.uint8)
    o8 = np.asarray(pixel_editor.apply_pixel_outline(box, mode="8neighbor", color_hex="#111111"), dtype=np.uint8)
    assert o4[4, 4, 3] == 0 and o8[4, 4, 3] == 255  # Corner pixel filled only in 8neighbor!

    # Curves + palette swap + commit onto target + Slice 10B Undo back to exact original bytes
    target = {"target_type": "job_still", "source_id": jdir.name, "item_id": "still:gem"}
    (jdir / "review.json").write_text(
        json.dumps({"assets": {"still:gem": {"state": "approved", "updated_by": "user"}}}),
        encoding="utf-8",
    )
    committed = pixel_editor.apply_pixel_edit_to_target(
        roots,
        target,
        {
            "ops": {
                "symmetry_x": True,
                "pixels": [{"x": 2, "y": 2, "color": "#F4C95D"}],
                "corrections": {"gamma": 1.25, "sharpen": 0.6, "temperature": 0.25},
                "pixel_outline": {"enabled": True, "mode": "4neighbor", "color": "#141820"},
            }
        },
    )
    assert committed["applied_pixel_edit"] is True
    assert committed["approval_reset"] is True and committed["review_state"] == "pending"
    assert hashlib.sha256(still_p.read_bytes()).hexdigest() != orig_sha

    undone = version_history.undo_target(roots, target)
    assert undone["undone"] is True
    assert hashlib.sha256(still_p.read_bytes()).hexdigest() == orig_sha


def test_ai_outpaint_and_upscale_inner_exact_stale_409_and_undo(tmp_path: Path) -> None:
    roots = _make_roots(tmp_path)
    jdir = roots["jobs_root"] / "20990101_000121_out_job"
    jdir.mkdir(parents=True, exist_ok=True)
    still_p = jdir / "shield_concept_nvfp4_s2_rgba_64.png"

    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((6, 6, 58, 58), fill=(52, 132, 210, 255), outline=(220, 232, 248, 255), width=2)
    im.save(still_p, "PNG")
    orig_arr = np.asarray(im, dtype=np.uint8)
    orig_sha = hashlib.sha256(still_p.read_bytes()).hexdigest()
    (jdir / "review.json").write_text(
        json.dumps({"assets": {"still:shield": {"state": "approved", "updated_by": "user"}}}),
        encoding="utf-8",
    )

    target = {"target_type": "job_still", "source_id": jdir.name, "item_id": "still:shield"}
    staged_root = tmp_path / "staged"

    # 1. Stage simulated AI Outpaint expanding 16px on all 4 edges -> 96x96
    op_res = ai_outpaint_upscale.stage_ai_outpaint(
        roots,
        staged_root,
        target,
        expand_top=16, expand_bottom=16, expand_left=16, expand_right=16,
        prompt="extend blue glow aura",
        simulate_offline=True,
    )
    assert op_res["edit_kind"] == "ai_outpaint"
    assert (op_res["width"], op_res["height"]) == (96, 96)
    assert op_res["preservation_metrics"]["inner_pixels_changed"] == 0
    assert op_res["preservation_metrics"]["outer_pixels_changed"] > 0

    with Image.open(staged_root / op_res["edit_id"] / "after.png") as aim:
        out_arr = np.asarray(aim.convert("RGBA"), dtype=np.uint8)
        assert np.array_equal(out_arr[16:80, 16:80], orig_arr)

    # Stale guard blocks applying if target changed on disk before commit
    still_p.write_bytes(still_p.read_bytes() + b"\x00")  # alter digest intentionally
    with pytest.raises(ai_inpaint.StaleEditError):
        ai_inpaint.apply_staged_edit(roots, staged_root, op_res["edit_id"])

    # Restore clean file, re-stage outpaint, apply, then Undo back to 64x64 exact!
    im.save(still_p, "PNG")
    op2 = ai_outpaint_upscale.stage_ai_outpaint(
        roots, staged_root, target, expand_left=16, expand_right=16, simulate_offline=True
    )
    applied_op = ai_inpaint.apply_staged_edit(roots, staged_root, op2["edit_id"])
    assert applied_op["edit_kind"] == "ai_outpaint"
    assert (applied_op["width"], applied_op["height"]) == (96, 64)
    assert applied_op["review_state"] == "pending"

    # Undo restores original 64x64 bytes bit-exact!
    undone_op = version_history.undo_target(roots, target)
    assert (undone_op["width"], undone_op["height"]) == (64, 64)
    assert hashlib.sha256(still_p.read_bytes()).hexdigest() == orig_sha

    # 2. Upscale capabilities, EPX Scale2x, Qwen graph schema, and VFX kit apply/undo
    caps = ai_outpaint_upscale.inspect_upscale_capabilities(STUDIO_ROOT / "models")
    assert caps["ok"] is True and "pixel_epx" in caps["modes"] and "ai_detail" in caps["modes"]

    epx_2 = ai_outpaint_upscale.upscale_pixel_epx(im, scale=2)
    epx_4 = ai_outpaint_upscale.upscale_pixel_epx(im, scale=4)
    assert epx_2.size == (128, 128) and epx_4.size == (256, 256)

    qgraph = ai_outpaint_upscale.build_qwen_upscale_graph(
        "src.png", "crisp game detail", "blur", style_lora={"lora_name": "custom_cel.safetensors", "lora_strength": 0.65}
    )
    assert "6b" in qgraph and qgraph["40"]["inputs"]["denoise"] <= 0.65

    # VFX kit 2x EPX upscale -> updates frame_size from 64 to 128 -> Undo restores 64!
    vk = vfx_kit.create_vfx_kit(
        roots["vfx_root"], name="Up VFX", kit_id="up_vfx", effect_type="burst", frame_size=64, frame_count=6, generate_gpu=False
    )
    vtarget = {"target_type": "vfx_kit", "source_id": vk["id"], "item_id": vk["id"]}
    up_vfx = ai_outpaint_upscale.stage_ai_upscale(
        roots, staged_root, vtarget, scale_factor=2, mode="pixel_epx", simulate_offline=True
    )
    assert (up_vfx["width"], up_vfx["height"]) == (128, 128)
    ap_vfx = ai_inpaint.apply_staged_edit(roots, staged_root, up_vfx["edit_id"])
    assert (ap_vfx["width"], ap_vfx["height"]) == (128, 128)
    assert vfx_kit.get_vfx_kit(roots["vfx_root"], vk["id"])["frame_size"] == 128

    un_vfx = version_history.undo_target(roots, vtarget)
    assert (un_vfx["width"], un_vfx["height"]) == (64, 64)
    assert vfx_kit.get_vfx_kit(roots["vfx_root"], vk["id"])["frame_size"] == 64
