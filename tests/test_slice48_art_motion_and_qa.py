"""Slice 48 regression suite: Spatial ControlNet/DWpose, Wan-Control/VACE, temporal video matting, and honest QA calibration."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_runtime import asset_qa, character_identity, pose_control, temporal_matting, world_kit  # noqa: E402


def test_pose_control_openpose_depth_mannequin_and_action_sequences(tmp_path: Path) -> None:
    # 1. OpenPose/DWpose skeleton renders on pure black background for poses & 8-dir turnarounds
    for role in ("ko_knockdown", "punch_strike", "kick_strike", "n", "ne", "e", "se", "s", "sw", "w", "nw"):
        p = pose_control.render_openpose_skeleton(role, tmp_path / f"op_{role}.png", size=256)
        assert p.is_file()
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        assert arr.shape == (256, 256, 3)
        # Background corners are pure black (0,0,0), skeleton has vivid colored limbs
        assert int(arr[0, 0].max()) == 0
        assert int((arr.max(axis=2) > 150).sum()) >= 60

    # 2. Default pose guide uses neutral monochrome grayscale depth mannequin (zero orange/colored sticks!)
    dm_path = character_identity.render_default_pose_guide("ko_knockdown", tmp_path / "dm_ko.png", size=512)
    assert dm_path is not None and dm_path.is_file()
    with Image.open(dm_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    fg = arr.max(axis=2) > 65
    assert int(fg.sum()) > 1000
    chroma = arr[fg].max(axis=1).astype(np.int16) - arr[fg].min(axis=1).astype(np.int16)
    assert int(chroma.max()) <= 12, f"Monochrome depth mannequin leaked colored stick pixels (max chroma={chroma.max()})"

    # 3. Action pose video sequences generate smooth multi-frame motion for Wan-Control/VACE
    for act in ("walk", "attack", "jump", "death"):
        frames = pose_control.render_action_pose_sequence(act, tmp_path / f"seq_{act}", frame_count=9, width=256, height=256)
        assert len(frames) == 9 and all(fp.is_file() for fp in frames)
        a0 = np.asarray(Image.open(frames[0]).convert("RGB"), dtype=np.float32)
        a4 = np.asarray(Image.open(frames[4]).convert("RGB"), dtype=np.float32)
        assert float(np.abs(a4 - a0).mean()) > 0.35, f"Action sequence {act} had no visible pose motion"


def test_qwen_diffsynth_controlnet_and_wan_control_vace_graphs(tmp_path: Path) -> None:
    # 1. QwenImageDiffsynthControlnet wires ModelPatchLoader + LoadImage -> UNET model input
    g_edit = studio_cli.build_edit_2511_prompt(
        ["hero.png"], "knight kicking", "blurry", 42, "nvfp4", 8, False, 768, 768, "k_kick",
        controlnet_patch="qwen_image_union_diffsynth_lora.safetensors",
        control_image_name="ctrl_kick.png",
        control_strength=0.85,
    )
    assert g_edit["6c"]["class_type"] == "ModelPatchLoader"
    assert g_edit["6d"]["class_type"] == "LoadImage" and g_edit["6d"]["inputs"]["image"] == "ctrl_kick.png"
    assert g_edit["6e"]["class_type"] == "QwenImageDiffsynthControlnet"
    assert g_edit["6e"]["inputs"]["model_patch"] == ["6c", 0]
    assert g_edit["40"]["inputs"]["model"] == ["6e", 0]
    assert "image2" not in g_edit["30"]["inputs"]  # pose guide kept OUT of Qwen-Edit vision tokens!

    g_cond = studio_cli.build_edit_2511_from_cond_prompt(
        "pos.pt", "neg.pt", ["hero.png"], 42, "nvfp4", 8, False, 768, 768, "k_kick_c",
        controlnet_patch="qwen_image_union_diffsynth_lora.safetensors",
        control_image_name="ctrl_kick.png",
    )
    assert g_cond["6e"]["class_type"] == "QwenImageDiffsynthControlnet"
    assert g_cond["40"]["inputs"]["model"] == ["6e", 0]

    # 2. _prepare_batch_image_item keeps poseGuide out of refs_raw when ControlNet patch is present,
    #    and applies ANTI_STICK_GUIDE_NEGATIVE when falling back to soft depth mannequin
    hero = tmp_path / "hero.png"
    guide = tmp_path / "guide.png"
    Image.new("RGBA", (64, 64), (100, 120, 140, 255)).save(hero, "PNG")
    pose_control.render_monochrome_depth_mannequin("kick_strike", guide, size=256)
    raw_item = {
        "name": "k_kick",
        "mode": "style",
        "prompt": "high kick",
        "out": str(tmp_path / "out"),
        "ref1": str(hero),
        "poseGuide": str(guide),
        "poseRole": "kick_strike",
    }
    _, prep_cn, _ = studio_cli._prepare_batch_image_item(
        raw_item, {}, tmp_path, 1, {}, "fusions", controlnet_patch="qwen_image_edit_diffsynth_controlnet.safetensors"
    )
    assert len(prep_cn["refs_raw"]) == 1  # hero only, NO pose guide in vision tokens
    assert prep_cn["controlnet_patch"] == "qwen_image_edit_diffsynth_controlnet.safetensors"
    assert prep_cn["control_image_path"] is not None and Path(prep_cn["control_image_path"]).is_file()

    # Base Qwen-Image-2512 depth patch is safely skipped on Edit-2511 (falls back to neutral depth mannequin)
    _, prep_base_patch, _ = studio_cli._prepare_batch_image_item(
        raw_item, {}, tmp_path, 1, {}, "fusions", controlnet_patch="qwen_image_depth_diffsynth_controlnet.safetensors"
    )
    assert prep_base_patch["controlnet_patch"] is None
    assert len(prep_base_patch["refs_raw"]) == 2
    assert "floating golden hook" in prep_base_patch["negative_prompt"]

    # Active Wan Fun-Control action inference skips idle/turn180 and activates for attack/walk_cycle
    assert studio_cli._infer_motion_control_action("golem_attack", "attack") == "attack"
    assert studio_cli._infer_motion_control_action("knight_walk_cycle", "walk_cycle") == "walk"
    assert studio_cli._infer_motion_control_action("golem_idle", "idle") is None
    assert studio_cli._infer_motion_control_action("golem_attack", "attack", "none") is None

    # Mannequin-copy identity drop (palette_sim=0.355, accent_ret=0.0) accepts reroll recovering hero identity
    assert studio_cli._should_accept_fusion_reroll(
        role_low="punch_strike",
        old_clipped=False,
        old_edges_n=0,
        new_clipped=False,
        new_edges_n=0,
        old_delta={"canvas_mask_iou": 0.30, "canvas_rgb_mad": 55.0},
        new_delta={"canvas_mask_iou": 0.58, "canvas_rgb_mad": 41.0},
        old_pal_sim=0.3555,
        new_pal_sim=0.68,
        old_ko_ar=None,
        new_ko_ar=None,
        old_accent_ret=0.0,
        new_accent_ret=0.72,
    ) is True

    _, prep_soft, _ = studio_cli._prepare_batch_image_item(
        raw_item, {}, tmp_path, 1, {}, "fusions", controlnet_patch=None
    )
    assert len(prep_soft["refs_raw"]) == 2
    assert "floating golden hook" in prep_soft["negative_prompt"]

    # 3. Wan 2.2 Fun Control & Wan VACE graphs match exact ComfyUI node schemas
    ctrl_frames = [f"pose_{i:04d}.png" for i in range(5)]
    g_fun = studio_cli.build_wan22_fun_control_prompt(
        "hero.png", ctrl_frames, "knight sword slash", "static", 77, 512, 512, 17, 4, 1.0, 5.0, False, "atk_fun"
    )
    assert g_fun["67"]["class_type"] == "Wan22FunControlToVideo"
    assert g_fun["67"]["inputs"]["ref_image"] == ["62", 0]
    assert g_fun["67"]["inputs"]["control_video"] == ["cv_cat_4", 0]

    # Two-phase Fun-Control separates High-Noise and Low-Noise 14B graphs to halve peak host RAM
    g_fun_hi = studio_cli.build_wan22_fun_control_phase_high_prompt(
        "hero.png", ctrl_frames, "knight sword slash", "static", 77, 512, 512, 17, 20, 3.5, 8.0, True,
        "_batch_latents/fc_1/hi", save_pos_cond_rel="_cond_cache/fc_1/pos.pt", save_neg_cond_rel="_cond_cache/fc_1/neg.pt",
    )
    assert g_fun_hi["67"]["class_type"] == "Wan22FunControlToVideo"
    assert g_fun_hi["70"]["class_type"] == "SaveLatent"
    assert "56" not in g_fun_hi  # Low-Noise UNET NOT loaded during Phase A
    g_fun_lo = studio_cli.build_wan22_fun_control_phase_low_prompt(
        "in_hi.latent", "_cond_cache/fc_1/pos.pt", "_cond_cache/fc_1/neg.pt", 20, 3.5, 8.0, True, "atk_fun_lo",
    )
    assert g_fun_lo["70"]["class_type"] == "LoadLatent"
    assert g_fun_lo["67_pos"]["class_type"] == "StudioLoadConditioningBatch"
    assert "37" not in g_fun_lo  # High-Noise UNET NOT loaded during Phase B
    assert g_fun["57"]["class_type"] == "KSamplerAdvanced" and g_fun["58"]["class_type"] == "KSamplerAdvanced"

    g_vace = studio_cli.build_wan_vace_prompt(
        "hero.png", ctrl_frames, "knight sword slash", "static", 77, 512, 512, 17, 8, 3.5, 5.0, "atk_vace"
    )
    assert g_vace["67"]["class_type"] == "WanVaceToVideo"
    assert g_vace["67"]["inputs"]["reference_image"] == ["62", 0]
    assert g_vace["67"]["inputs"]["control_video"] == ["vcv_cat_4", 0]
    assert g_vace["57"]["class_type"] == "KSampler"


def test_temporal_video_matting_recovers_flicker_suppresses_spikes_and_stabilizes_exposure(tmp_path: Path) -> None:
    # 1. Backend discovery detects matanyone / sam_video / built-in temporal_flow
    assert temporal_matting.resolve_temporal_matting_backend(tmp_path)["backend"] == "temporal_flow"
    (tmp_path / "matting").mkdir()
    (tmp_path / "matting" / "matanyone_v1.onnx").write_bytes(b"fake")
    assert temporal_matting.resolve_temporal_matting_backend(tmp_path)["backend"] == "matanyone"

    # 2. Motion-compensated bidirectional alpha propagation recovers 1-frame blade dropout + kills matte spike + stabilizes exposure
    bg = np.array([27, 30, 36], dtype=np.uint8)
    rgbs: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    for i in range(5):
        rgb = np.broadcast_to(bg, (96, 96, 3)).copy()
        prob = np.zeros((96, 96), dtype=np.float32)
        # Main knight torso (bright steel)
        rgb[24:76, 34:62] = (140, 150, 170)
        prob[24:76, 34:62] = 0.98
        # Thin bright sword blade extending right
        rgb[42:48, 62:88] = (210, 225, 240)
        prob[42:48, 62:88] = 0.95
        if i == 2:
            # Simulate BiRefNet 1-frame dropout flicker on thin blade + 1-frame matte noise spike in corner
            prob[42:48, 62:88] = 0.22
            rgb[6:14, 6:14] = (32, 35, 42)  # close to matte
            prob[6:14, 6:14] = 0.65
        if i == 3:
            # Simulate 30% exposure pulse on foreground
            rgb[24:76, 34:62] = np.clip(rgb[24:76, 34:62].astype(np.float32) * 1.30, 0, 255).astype(np.uint8)
        rgbs.append(rgb)
        probs.append(prob)

    out_rgbs, out_alphas, stats = temporal_matting.refine_sequence_temporal_matting(
        rgbs, probs, bg_rgb=(27.0, 30.0, 36.0), pixel_art_grid=0, stabilize_exposure=True
    )
    assert stats["recovered_flicker_px"] >= 100
    assert stats["suppressed_spike_px"] >= 40
    assert stats["exposure_adjusted_frames"] >= 1
    # Blade alpha on frame 2 recovered solidly (was 56/255, now >= 200/255)
    assert float(out_alphas[2][43:47, 64:86].mean()) >= 200.0
    # Corner matte noise spike on frame 2 suppressed (was 166/255, now < 30/255)
    assert float(out_alphas[2][7:13, 7:13].mean()) < 30.0
    # Exposure pulse on frame 3 damped closer to frame 0 median
    assert float(out_rgbs[3][30:70, 40:56].mean()) < float(rgbs[3][30:70, 40:56].mean()) - 8.0


def test_honest_qa_calibration_foot_x_slide_action_motion_pose_holes_and_backdrop(tmp_path: Path) -> None:
    def _make_sheet(name: str, frame_draw_fn: Any, n_frames: int = 6, cell: int = 128) -> tuple[Path, dict[str, Any]]:
        sheet = Image.new("RGBA", (cell * n_frames, cell), (0, 0, 0, 0))
        frames_meta = []
        for i in range(n_frames):
            fr = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
            frame_draw_fn(ImageDraw.Draw(fr), i, cell)
            sheet.alpha_composite(fr, (i * cell, 0))
            frames_meta.append({"index": i, "x": i * cell, "y": 0, "w": cell, "h": cell})
        sp = tmp_path / f"{name}_sheet.png"
        sheet.save(sp, "PNG")
        return sp, {"name": name, "cellWidth": cell, "cellHeight": cell, "fps": 12, "loop": True, "frames": frames_meta}

    # 1. Active attack clip with tiny motion (~1.8 mean_frame_delta, like golem_attack) fails pass via insufficient_action_motion
    def _barely_moving(dr: ImageDraw.ImageDraw, i: int, c: int) -> None:
        dr.rectangle([36, 20, 92, 114], fill=(120, 140, 160, 255))
        # Tiny 1-pixel shimmer in arm (mean_frame_delta ~ 1.7-2.2)
        shift = 1 if (i % 2 == 1) else 0
        dr.rectangle([92, 50 + shift, 98, 66 + shift], fill=(220, 180, 90, 255))

    sp_atk, meta_atk = _make_sheet("golem_attack", _barely_moving)
    qa_atk = asset_qa.analyze_animation_qa(sp_atk, meta_atk)
    assert "insufficient_action_motion" in qa_atk["qa_flags"] or "static_animation" in qa_atk["qa_flags"]
    assert qa_atk["qa_grade"] != "pass"

    # 2. Grounded walk with severe horizontal foot X slide triggers foot_x_slide; aerial jump does not
    def _sliding_feet(dr: ImageDraw.ImageDraw, i: int, c: int) -> None:
        dr.rectangle([42, 24, 86, 86], fill=(100, 130, 180, 255))
        fx = 24 + (i % 2) * 52  # 52px horizontal foot jump!
        dr.rectangle([fx, 86, fx + 24, 118], fill=(80, 60, 50, 255))

    sp_idle, meta_idle = _make_sheet("knight_idle", _sliding_feet)
    qa_idle = asset_qa.analyze_animation_qa(sp_idle, meta_idle)
    assert "foot_x_slide" in qa_idle["qa_flags"]

    sp_jump, meta_jump = _make_sheet("knight_jump", _sliding_feet)
    qa_jump = asset_qa.analyze_animation_qa(sp_jump, meta_jump)
    assert "foot_x_slide" not in qa_jump["qa_flags"]

    # 3. Clean lower leg-arch negative space is exempted; central torso punch-through hole STILL fails
    leg_arch = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    dl = ImageDraw.Draw(leg_arch)
    dl.rectangle([76, 36, 180, 168], fill=(120, 140, 180, 255))  # torso
    dl.rectangle([76, 168, 108, 232], fill=(90, 100, 130, 255))  # left leg
    dl.rectangle([148, 168, 180, 232], fill=(90, 100, 130, 255))  # right leg
    dl.rectangle([76, 224, 180, 234], fill=(90, 100, 130, 255))  # ground shadow connecting boots -> enclosed leg arch
    qa_arch = asset_qa.analyze_still_qa(leg_arch)
    assert "interior_alpha_holes" not in qa_arch["qa_flags"]
    assert qa_arch["qa_metrics"]["interior_alpha_holes"]["exempt_negative_space_count"] == 1

    # 4. 8x upscaled crisp pixel sprite detects estimated_pixel_size == 8 (not misclassified!)
    px_base = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    dp = ImageDraw.Draw(px_base)
    dp.rectangle([8, 6, 24, 26], fill=(40, 90, 170, 255))
    dp.rectangle([12, 10, 20, 18], fill=(220, 200, 90, 255))
    px_8x = px_base.resize((256, 256), Image.Resampling.NEAREST)
    pqa = asset_qa.analyze_pixel_art_quality(px_8x, max_palette=32)
    assert pqa["estimated_pixel_size"] == 8

    # 5. Seamless horizontal backdrop wrap QA catches hard split seams and passes smooth scrolling wraps
    seam_ok = Image.new("RGB", (256, 128), (40, 60, 100))
    arr_ok = np.asarray(seam_ok, dtype=np.uint8).copy()
    xs = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    wave = (np.sin(xs) * 20.0).astype(np.int16)
    arr_ok[:, :, 2] = np.clip(100 + wave[None, :], 0, 255).astype(np.uint8)
    ok_res = asset_qa.analyze_backdrop_seam_qa(Image.fromarray(arr_ok, "RGB"))
    assert ok_res["flagged"] is False and ok_res["seam_delta"] < 5.0

    seam_bad = Image.new("RGB", (256, 128), (30, 40, 80))
    ImageDraw.Draw(seam_bad).rectangle([128, 0, 255, 127], fill=(220, 160, 80))
    bad_res = asset_qa.analyze_backdrop_seam_qa(seam_bad)
    assert bad_res["flagged"] is True and "backdrop_horizontal_seam" in bad_res["flags"]

    qa_bd = asset_qa.analyze_still_qa(seam_bad, asset_category="world_backdrop")
    assert "backdrop_horizontal_seam" in qa_bd["qa_flags"]
