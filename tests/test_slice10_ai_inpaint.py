"""Slice 10 unit & workflow tests for local masked AI inpainting and sprite outlines."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from studio_runtime import ai_inpaint, directional_character, refinement


def _make_sprite(size: int = 128) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((32, 24, 96, 108), fill=(72, 130, 82, 255))
    d.rectangle((48, 36, 80, 48), fill=(235, 195, 75, 255))
    d.ellipse((98, 48, 114, 64), fill=(250, 90, 220, 255))
    return im


def test_mask_rasterization_and_bit_exact_outside_preservation() -> None:
    # 1) Pixel coordinates (> 1.0)
    hard_mask, soft_mask = ai_inpaint.build_mask_image(
        128,
        128,
        mask_rects=[{"x": 92, "y": 42, "w": 28, "h": 28}],
        mask_strokes=[{"points": [[20, 20], [32, 28]], "radius": 5}],
        expand_px=2,
        feather_px=4,
    )
    assert hard_mask.shape == (128, 128)
    assert soft_mask.shape == (128, 128)
    assert hard_mask.dtype == np.uint8
    assert soft_mask.dtype == np.float32
    assert int(hard_mask[56, 106]) > 0
    assert int(hard_mask[20, 20]) > 0
    assert int(hard_mask[10, 100]) == 0
    assert float(soft_mask.min()) >= 0.0 and float(soft_mask.max()) <= 1.0

    # 2) Normalized [0..1] coordinates including edge clamping at x=1.0 (must not raise)
    norm_hard, norm_soft = ai_inpaint.build_mask_image(
        128,
        128,
        mask_rects=[{"x": 1.0, "y": 0.25, "w": 0.15, "h": 0.15}],
        mask_strokes=[{"x": 0.2, "y": 0.3, "r": 0.06}],
        expand_px=1,
        feather_px=2,
    )
    assert int(norm_hard[38, 127]) > 0
    assert int(norm_hard[38, 25]) > 0
    assert float(norm_soft.max()) <= 1.0

    orig = _make_sprite(128)
    edited = Image.new("RGBA", (128, 128), (15, 240, 200, 255))
    comp, metrics = ai_inpaint.composite_inpainted_region(orig, edited, hard_mask, soft_mask)

    assert metrics["outside_mask_pixels_changed"] == 0
    orig_arr = np.array(orig)
    comp_arr = np.array(comp)
    outside = hard_mask == 0
    assert np.array_equal(orig_arr[outside], comp_arr[outside])
    inside = hard_mask > 0
    assert not np.array_equal(orig_arr[inside], comp_arr[inside])


def test_outline_outer_auto_dark_and_rim_light() -> None:
    im = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((28, 28, 68, 68), fill=(110, 150, 95, 255))
    arr = np.array(im)

    outer_arr = refinement._apply_outline_rgba(arr, outline_px=2, mode="outer", hex_color="#141820")
    assert int(arr[48, 27, 3]) == 0
    assert int(outer_arr[48, 27, 3]) == 255
    assert tuple(int(c) for c in outer_arr[48, 27, :3]) == (20, 24, 32)
    assert np.array_equal(outer_arr[48, 48], arr[48, 48])

    auto_dark = refinement._apply_outline_rgba(arr, outline_px=2, mode="auto_dark", hex_color="#ff00ff")
    assert int(auto_dark[48, 27, 3]) == 255
    assert int(auto_dark[48, 27, 0]) < 60 and int(auto_dark[48, 27, 2]) < 60

    rim_arr = refinement._apply_outline_rgba(arr, outline_px=1, mode="rim_light", hex_color="#ffffff")
    assert int(rim_arr[48, 27, 3]) > 0
    assert int(rim_arr[48, 27, :3].mean()) > int(outer_arr[48, 27, :3].mean())

    zero_arr = refinement._apply_outline_rgba(arr, outline_px=0, mode="outer", hex_color="#141820")
    assert np.array_equal(zero_arr, arr)


def test_build_qwen_inpaint_graph_structure() -> None:
    graph = ai_inpaint.build_qwen_inpaint_graph(
        "matte_input.png",
        "mask_input.png",
        "remove stray purple orb and keep background transparent",
        "blurry, artifact",
        seed=44101,
        tier="fast8",
        quant="q4",
        denoise=0.92,
        expand_px=4,
        prefix="pytest_inpaint",
    )
    class_types = {node["class_type"] for node in graph.values()}
    assert "ImageToMask" in class_types
    assert "GrowMask" in class_types
    assert "SetLatentNoiseMask" in class_types
    assert "DifferentialDiffusion" in class_types
    assert "VAEEncode" in class_types
    assert "KSampler" in class_types

    grow_nodes = [n for n in graph.values() if n["class_type"] == "GrowMask"]
    assert grow_nodes[0]["inputs"]["expand"] == 4

    ksampler_nodes = [n for n in graph.values() if n["class_type"] == "KSampler"]
    assert ksampler_nodes[0]["inputs"]["seed"] == 44101
    assert ksampler_nodes[0]["inputs"]["steps"] == 8
    assert float(ksampler_nodes[0]["inputs"]["denoise"]) == 0.92


def test_stage_apply_and_revert_directional_direction_and_single_clip_frame(tmp_path: Path) -> None:
    roots = {
        "jobs_root": tmp_path / "jobs",
        "worlds_root": tmp_path / "worlds",
        "vfx_root": tmp_path / "vfx",
        "ui_kits_root": tmp_path / "ui_kits",
        "dir_kits_root": tmp_path / "directional_characters",
        "chars_root": tmp_path / "characters",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    staged_root = tmp_path / "staged_edits"
    staged_root.mkdir(parents=True, exist_ok=True)

    kit_id = "unit_moss_knight"
    directional_character.create_directional_kit(
        roots["dir_kits_root"],
        roots["chars_root"],
        roots["jobs_root"],
        name="Unit Moss Knight",
        kit_id=kit_id,
        direction_mode="4dir",
        actions=["walk"],
        auto_mirror=False,
        anim_mode="fast_procedural",
        cell_size=128,
        generate_gpu=False,
    )
    kit_dir = roots["dir_kits_root"] / kit_id

    # Stamp a clear magenta stray orb onto dir_e and onto frame 4 of walk_e_sheet
    dir_path = kit_dir / "assets" / "directions" / "dir_e.png"
    with Image.open(dir_path) as dim:
        d_im = dim.convert("RGBA")
        ImageDraw.Draw(d_im).ellipse((96, 46, 116, 66), fill=(250, 60, 200, 255))
        d_im.save(dir_path, "PNG")
    orig_dir_arr = np.array(Image.open(dir_path).convert("RGBA"))

    sheet_path = kit_dir / "assets" / "animations" / "walk_e_sheet.png"
    with Image.open(sheet_path) as sim:
        s_im = sim.convert("RGBA")
        # Frame 4 sits at col=0, row=1 -> x=0..128, y=128..256
        ImageDraw.Draw(s_im).rectangle((96, 128 + 30, 118, 128 + 52), fill=(255, 60, 180, 255))
        s_im.save(sheet_path, "PNG")
    orig_sheet = np.array(Image.open(sheet_path).convert("RGBA"))

    # 1) Directional single still target ("directional_direction")
    staged_dir = ai_inpaint.stage_ai_edit(
        roots,
        staged_root,
        {"target_type": "directional_direction", "source_id": kit_id, "item_id": "e"},
        prompt="erase stray purple orb",
        mask_rects=[{"x": 96, "y": 46, "w": 20, "h": 20}],
        expand_px=2,
        feather_px=2,
        simulate_offline=True,
    )
    edit_id_dir = staged_dir["edit_id"]
    assert staged_dir["preservation_metrics"]["outside_mask_pixels_changed"] == 0
    assert ai_inpaint.get_staged_edit(staged_root, edit_id_dir) is not None

    # Original file is untouched while only staged
    assert np.array_equal(np.array(Image.open(dir_path).convert("RGBA")), orig_dir_arr)

    applied_dir = ai_inpaint.apply_staged_edit(roots, staged_root, edit_id_dir)
    assert applied_dir["ok"] is True and applied_dir["applied_inpaint"] is True
    after_dir_arr = np.array(Image.open(dir_path).convert("RGBA"))
    assert not np.array_equal(orig_dir_arr, after_dir_arr)
    # Center body area far outside mask stays bit-exact
    assert np.array_equal(orig_dir_arr[40:90, 40:80], after_dir_arr[40:90, 40:80])

    # Following AI inpaint with outline preview/apply preserves the AI-inpainted mask region (does NOT revert to pre-inpaint orb)
    target_dir = {"target_type": "directional_direction", "source_id": kit_id, "item_id": "e"}
    prev_out = refinement.preview_target(roots, target_dir, {"outline_px": 2, "outline_mode": "outer", "outline_color": "#141820"})
    app_out = refinement.apply_target(roots, target_dir, {"outline_px": 2, "outline_mode": "outer", "outline_color": "#141820"})
    assert app_out["applied"] is True and prev_out["foreground_pct"] > 0
    outlined_arr = np.array(Image.open(dir_path).convert("RGBA"))
    # Interior of the AI-erased orb mask stays modified relative to orig_dir_arr (not restored back to orb)
    assert not np.array_equal(outlined_arr[48:64, 98:114], orig_dir_arr[48:64, 98:114])
    # Revert Original after both AI Inpaint + Outline still restores untouched orig_dir_arr; re-run AI inpaint afterward? No, discard test below works on dir_path!

    # Discard test on second stage leaves dir_e untouched
    staged_discard = ai_inpaint.stage_ai_edit(
        roots,
        staged_root,
        target_dir,
        prompt="golden glowing armor pauldrons",
        mask_rects=[{"x": 40, "y": 40, "w": 24, "h": 24}],
        simulate_offline=True,
    )
    disc_res = ai_inpaint.discard_staged_edit(staged_root, staged_discard["edit_id"])
    assert disc_res["ok"] is True and disc_res["discarded"] is True
    assert ai_inpaint.get_staged_edit(staged_root, staged_discard["edit_id"]) is None
    assert np.array_equal(np.array(Image.open(dir_path).convert("RGBA")), outlined_arr)

    # Revert Original restores pre-edit bytes
    refinement.revert_target(roots, target_dir)
    reverted_dir_arr = np.array(Image.open(dir_path).convert("RGBA"))
    assert np.array_equal(reverted_dir_arr, orig_dir_arr)

    # 2) Directional clip single-frame edit ("directional_clip", frame_index=4)
    def _slice_frame(sheet_arr: np.ndarray, idx: int) -> np.ndarray:
        col, row = idx % 4, idx // 4
        return sheet_arr[row * 128 : (row + 1) * 128, col * 128 : (col + 1) * 128]

    staged_clip = ai_inpaint.stage_ai_edit(
        roots,
        staged_root,
        {"target_type": "directional_clip", "source_id": kit_id, "item_id": "walk_e"},
        prompt="erase pink square glitch",
        mask_rects=[{"x": 94, "y": 28, "w": 26, "h": 26}],
        frame_index=4,
        expand_px=1,
        feather_px=2,
        simulate_offline=True,
    )
    assert staged_clip["frame_index"] == 4
    assert staged_clip["preservation_metrics"]["outside_mask_pixels_changed"] == 0

    ai_inpaint.apply_staged_edit(roots, staged_root, staged_clip["edit_id"])
    new_sheet = np.array(Image.open(sheet_path).convert("RGBA"))
    orig_f4 = _slice_frame(orig_sheet, 4)
    new_f4 = _slice_frame(new_sheet, 4)
    assert not np.array_equal(orig_f4, new_f4)
    assert np.array_equal(orig_f4[:, :80], new_f4[:, :80])
    for sib in (0, 1, 2, 3, 5, 6, 7):
        assert np.array_equal(_slice_frame(orig_sheet, sib), _slice_frame(new_sheet, sib)), f"sibling frame {sib} changed"

    refinement.revert_target(roots, {"target_type": "directional_clip", "source_id": kit_id, "item_id": "walk_e"})
    reverted_sheet = np.array(Image.open(sheet_path).convert("RGBA"))
    assert np.array_equal(reverted_sheet, orig_sheet)


def test_apply_resets_approval_and_blocks_stale_preview(tmp_path: Path) -> None:
    import json
    import pytest

    roots = {
        "jobs_root": tmp_path / "jobs",
        "worlds_root": tmp_path / "worlds",
        "vfx_root": tmp_path / "vfx",
        "ui_kits_root": tmp_path / "ui_kits",
        "dir_kits_root": tmp_path / "directional_characters",
        "chars_root": tmp_path / "characters",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    staged_root = tmp_path / "staged_edits"
    staged_root.mkdir(parents=True, exist_ok=True)

    # 1) Directional kit: mark approved, apply edit_a -> must reset to pending; stale edit_b -> must raise StaleEditError
    kid = "unit_approved_knight"
    directional_character.create_directional_kit(
        roots["dir_kits_root"],
        roots["chars_root"],
        roots["jobs_root"],
        name="Approved Knight",
        kit_id=kid,
        direction_mode="4dir",
        actions=["idle"],
        auto_mirror=False,
        anim_mode="fast_procedural",
        cell_size=128,
        generate_gpu=False,
    )
    kit_obj = directional_character.get_directional_kit(roots["dir_kits_root"], kid)
    assert kit_obj is not None
    kit_obj["review_state"] = "approved"
    kit_obj["review_updated_by"] = "user"
    kit_obj["approval_source"] = "human"
    directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit_obj)

    target_dir = {"target_type": "directional_direction", "source_id": kid, "item_id": "e"}
    prev_a = ai_inpaint.stage_ai_edit(
        roots,
        staged_root,
        target_dir,
        prompt="erase test mark",
        mask_rects=[{"x": 40, "y": 40, "w": 24, "h": 24}],
        simulate_offline=True,
    )
    prev_b = ai_inpaint.stage_ai_edit(
        roots,
        staged_root,
        target_dir,
        prompt="alternate gold pauldrons",
        mask_rects=[{"x": 50, "y": 50, "w": 24, "h": 24}],
        simulate_offline=True,
    )
    assert prev_a["source_sha256"] and prev_a["source_sha256"] == prev_b["source_sha256"]

    applied_a = ai_inpaint.apply_staged_edit(roots, staged_root, prev_a["edit_id"])
    assert applied_a["approval_reset"] is True
    assert applied_a["review_state"] == "pending"

    kit_after = directional_character.get_directional_kit(roots["dir_kits_root"], kid)
    assert kit_after is not None
    assert kit_after["review_state"] == "pending"
    assert kit_after["review_updated_by"] is None
    assert kit_after["approval_source"] is None

    dir_e_path = roots["dir_kits_root"] / kid / "assets" / "directions" / "dir_e.png"
    bytes_after_a = dir_e_path.read_bytes()

    with pytest.raises(ai_inpaint.StaleEditError, match="stale"):
        ai_inpaint.apply_staged_edit(roots, staged_root, prev_b["edit_id"])
    assert dir_e_path.read_bytes() == bytes_after_a

    # 2) Job still target: approved review.json entry must reset to pending
    jid = "20990101_000001_unit_job"
    jdir = roots["jobs_root"] / jid
    jdir.mkdir(parents=True, exist_ok=True)
    hero_name = "hero_still_concept_nvfp4_s1_rgba_128.png"
    hero_item_id = "still:hero_still"
    _make_sprite(128).save(jdir / hero_name, "PNG")
    (jdir / "review.json").write_text(
        json.dumps({"assets": {hero_item_id: {"state": "approved", "updated_by": "user", "note": "good"}}}),
        encoding="utf-8",
    )
    job_stage = ai_inpaint.stage_ai_edit(
        roots,
        staged_root,
        {"target_type": "job_still", "source_id": jid, "item_id": hero_item_id},
        prompt="erase pink dot",
        mask_rects=[{"x": 96, "y": 46, "w": 20, "h": 20}],
        simulate_offline=True,
    )
    ai_inpaint.apply_staged_edit(roots, staged_root, job_stage["edit_id"])
    rev_after = json.loads((jdir / "review.json").read_text(encoding="utf-8"))
    assert rev_after["assets"][hero_item_id]["state"] == "pending"
    assert rev_after["assets"][hero_item_id]["updated_by"] == "system:ai_inpaint"
