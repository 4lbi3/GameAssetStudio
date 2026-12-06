"""Unit tests for deterministic sprite & animation QA checks (studio_runtime/asset_qa.py)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = STUDIO_ROOT / "studio_runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

import asset_qa  # noqa: E402


def _make_ellipse_sprite(
    path: Path,
    size: int = 384,
    bbox: tuple[int, int, int, int] = (72, 72, 312, 312),
    color: tuple[int, int, int, int] = (220, 90, 40, 255),
) -> Path:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.ellipse(bbox, fill=color)
    im.save(path, "PNG")
    return path


def _make_anim_sheet(
    path: Path,
    frames_rgba: list[Image.Image],
    cols: int = 4,
    loop: bool = True,
    pingpong: bool = False,
) -> tuple[Path, dict]:
    n = len(frames_rgba)
    cw, ch = frames_rgba[0].size
    rows = max(1, math.ceil(n / cols))
    sheet = Image.new("RGBA", (cw * cols, ch * rows), (0, 0, 0, 0))
    meta_frames = []
    for idx, fr in enumerate(frames_rgba):
        r, c = divmod(idx, cols)
        sheet.paste(fr, (c * cw, r * ch))
        meta_frames.append({"index": idx, "x": c * cw, "y": r * ch, "w": cw, "h": ch})
    sheet.save(path, "PNG")
    anim_json = {
        "name": path.stem.replace("_sheet", ""),
        "cellWidth": cw,
        "cellHeight": ch,
        "columns": cols,
        "rows": rows,
        "frameCount": n,
        "loop": loop,
        "pingpong": pingpong,
        "frames": meta_frames,
    }
    return path, anim_json


def test_still_qa_clean_sprite_passes_and_matches_palette(tmp_path: Path) -> None:
    spr = _make_ellipse_sprite(tmp_path / "hero.png", bbox=(72, 72, 312, 312), color=(220, 90, 40, 255))
    ref = _make_ellipse_sprite(tmp_path / "ref.png", bbox=(80, 64, 304, 304), color=(220, 90, 40, 255))
    qa = asset_qa.analyze_still_qa(spr, ref_png_path=ref)
    assert qa["qa_grade"] == "pass"
    assert qa["qa_score"] == 100
    assert qa["qa_flags"] == []
    assert qa["qa_metrics"]["clipped_edges"] == []
    assert qa["qa_metrics"]["palette_similarity"] >= 0.99


def test_still_qa_detects_empty_foreground(tmp_path: Path) -> None:
    empty = tmp_path / "empty.png"
    Image.new("RGBA", (384, 384), (0, 0, 0, 0)).save(empty, "PNG")
    qa = asset_qa.analyze_still_qa(empty)
    assert qa["qa_score"] == 0
    assert qa["qa_grade"] == "fail"
    assert "empty_foreground" in qa["qa_flags"]


def test_still_qa_detects_clipped_edges(tmp_path: Path) -> None:
    spr = _make_ellipse_sprite(tmp_path / "clipped.png", bbox=(60, 0, 383, 300))
    qa = asset_qa.analyze_still_qa(spr)
    assert "edge_clipped" in qa["qa_flags"]
    assert "top" in qa["qa_metrics"]["clipped_edges"]
    assert "right" in qa["qa_metrics"]["clipped_edges"]
    assert qa["qa_grade"] != "pass"


def test_still_qa_detects_stray_alpha_islands(tmp_path: Path) -> None:
    p = tmp_path / "stray.png"
    im = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.ellipse((96, 96, 288, 288), fill=(210, 80, 40, 255))
    # 6 disconnected 5x5 islands (150 px total >= 60 px, count >= 4)
    offsets = [(12, 12), (360, 12), (12, 360), (360, 360), (180, 12), (180, 360)]
    for ox, oy in offsets:
        draw.rectangle((ox, oy, ox + 4, oy + 4), fill=(210, 80, 40, 255))
    im.save(p, "PNG")
    qa = asset_qa.analyze_still_qa(p)
    assert "stray_alpha_islands" in qa["qa_flags"]
    assert qa["qa_metrics"]["stray_islands"] >= 4
    assert qa["qa_metrics"]["stray_pixels"] >= 60


def test_still_qa_detects_alpha_fringe(tmp_path: Path) -> None:
    p = tmp_path / "fringe.png"
    im = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    # Large semi-transparent halo around smaller solid core (>25% fringe_pct)
    draw.ellipse((62, 62, 322, 322), fill=(200, 100, 50, 90))
    draw.ellipse((122, 122, 262, 262), fill=(200, 100, 50, 255))
    im.save(p, "PNG")
    qa = asset_qa.analyze_still_qa(p)
    assert "alpha_fringe" in qa["qa_flags"]
    assert qa["qa_metrics"]["fringe_pct"] > 25.0


def test_still_qa_detects_subject_too_small_and_too_large(tmp_path: Path) -> None:
    small = _make_ellipse_sprite(tmp_path / "small.png", bbox=(172, 172, 212, 212))
    qa_small = asset_qa.analyze_still_qa(small)
    assert "subject_too_small" in qa_small["qa_flags"]
    assert qa_small["qa_metrics"]["foreground_pct"] < 8.0

    p_large = tmp_path / "large.png"
    im = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((10, 10, 374, 374), fill=(180, 180, 180, 255))
    im.save(p_large, "PNG")
    qa_large = asset_qa.analyze_still_qa(p_large)
    assert "subject_too_large" in qa_large["qa_flags"]
    assert qa_large["qa_metrics"]["foreground_pct"] > 82.0


def test_still_qa_detects_color_drift(tmp_path: Path) -> None:
    ref = _make_ellipse_sprite(tmp_path / "ref_red.png", color=(220, 40, 30, 255))
    cyan = _make_ellipse_sprite(tmp_path / "pose_cyan.png", color=(20, 220, 240, 255))
    qa = asset_qa.analyze_still_qa(cyan, ref_png_path=ref)
    assert "color_drift" in qa["qa_flags"]
    assert qa["qa_metrics"]["palette_similarity"] < 0.1


def _clean_frame(glow_level: int, top_pad: int = 0) -> Image.Image:
    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    # Fixed bottom baseline at y=220; subtle chest glow + minor top breathe
    draw.ellipse((68, 60 + top_pad, 188, 220), fill=(180, 70, 40, 255))
    draw.ellipse((98, 105, 158, 165), fill=(glow_level, 200, 60, 255))
    return im


def test_animation_qa_clean_loop_passes(tmp_path: Path) -> None:
    frames = [
        _clean_frame(glow_level=140 + int(45 * math.sin(2 * math.pi * i / 8)), top_pad=int(round(2 * math.sin(2 * math.pi * i / 8))))
        for i in range(8)
    ]
    sheet, meta = _make_anim_sheet(tmp_path / "fox_idle_sheet.png", frames, loop=True, pingpong=False)
    qa = asset_qa.analyze_animation_qa(sheet, meta)
    assert qa["qa_grade"] == "pass"
    assert qa["qa_flags"] == []
    assert qa["qa_metrics"]["mean_frame_delta"] >= 1.5
    assert qa["qa_metrics"]["baseline_jitter_px"] == 0


def test_animation_qa_detects_static_and_empty(tmp_path: Path) -> None:
    static_frames = [_clean_frame(160) for _ in range(8)]
    s_path, s_meta = _make_anim_sheet(tmp_path / "static_sheet.png", static_frames)
    qa_static = asset_qa.analyze_animation_qa(s_path, s_meta)
    assert "static_animation" in qa_static["qa_flags"]
    assert qa_static["qa_grade"] != "pass"

    empty_frames = [Image.new("RGBA", (256, 256), (0, 0, 0, 0)) for _ in range(4)]
    e_path, e_meta = _make_anim_sheet(tmp_path / "empty_sheet.png", empty_frames)
    qa_empty = asset_qa.analyze_animation_qa(e_path, e_meta)
    assert "empty_foreground" in qa_empty["qa_flags"]
    assert qa_empty["qa_score"] == 0
    assert qa_empty["qa_grade"] == "fail"


def test_animation_qa_detects_foot_slide_and_frame_jump(tmp_path: Path) -> None:
    frames = [_clean_frame(140 + (i % 2) * 20) for i in range(8)]
    # Frame 4 hops 18px vertically (foot slide) and 48px horizontally (frame jump)
    bad = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(bad)
    draw.ellipse((116, 42, 236, 202), fill=(180, 70, 40, 255))
    frames[4] = bad
    sheet, meta = _make_anim_sheet(tmp_path / "slide_jump_sheet.png", frames)
    qa = asset_qa.analyze_animation_qa(sheet, meta)
    assert "foot_slide" in qa["qa_flags"]
    assert "frame_jump" in qa["qa_flags"]
    assert qa["qa_metrics"]["baseline_jitter_px"] > 6
    assert qa["qa_metrics"]["max_centroid_jump_px"] > 25.6


def test_animation_qa_detects_scale_pumping_and_palette_drift(tmp_path: Path) -> None:
    frames = [_clean_frame(140 + i * 5) for i in range(8)]
    # Frame 4 shrinks sharply & swaps color to cyan
    tiny_cyan = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(tiny_cyan).ellipse((100, 140, 156, 220), fill=(20, 210, 240, 255))
    frames[4] = tiny_cyan
    sheet, meta = _make_anim_sheet(tmp_path / "pump_drift_sheet.png", frames)
    qa = asset_qa.analyze_animation_qa(sheet, meta)
    assert "scale_pumping" in qa["qa_flags"]
    assert "palette_drift" in qa["qa_flags"]
    assert qa["qa_metrics"]["scale_pump_pct"] > 30.0
    assert qa["qa_metrics"]["min_palette_sim"] < 0.5


def test_animation_qa_loop_seam_vs_pingpong(tmp_path: Path) -> None:
    # Standard non-pingpong loop where frame 7 shifts far away from frame 0 -> seam pop
    frames = [_clean_frame(150) for _ in range(8)]
    bad_end = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(bad_end).ellipse((68, 60, 188, 220), fill=(20, 230, 240, 255))
    frames[-1] = bad_end
    sheet_std, meta_std = _make_anim_sheet(tmp_path / "seam_std_sheet.png", frames, loop=True, pingpong=False)
    qa_std = asset_qa.analyze_animation_qa(sheet_std, meta_std)
    assert "loop_seam_pop" in qa_std["qa_flags"]

    # Pingpong sequence where consecutive step delta is ~28 and wrap delta (F7 == F1) equals one step
    def _step_frame(val: int) -> Image.Image:
        im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        ImageDraw.Draw(im).ellipse((68, 60, 188, 220), fill=(val, val, 40, 255))
        return im

    # Unique frames 0..4, mirrored back 3, 2, 1 so frame 7 == frame 1 (step = 26)
    vals = [100, 126, 152, 178, 204, 178, 152, 126]
    pp_frames = [_step_frame(v) for v in vals]
    sheet_pp, meta_pp = _make_anim_sheet(tmp_path / "pp_sheet.png", pp_frames, loop=True, pingpong=True)
    qa_pp = asset_qa.analyze_animation_qa(sheet_pp, meta_pp)
    assert "loop_seam_pop" not in qa_pp["qa_flags"]


def test_run_job_qa_sync_caches_and_forces_recompute(tmp_path: Path) -> None:
    job_dir = tmp_path / "job_01"
    job_dir.mkdir()
    spr = _make_ellipse_sprite(job_dir / "boar_concept_nvfp4_s1_rgba_384.png")
    assets = [{"id": "still:boar", "name": "boar", "kind": "still", "status": "ready", "file": spr.name}]

    rep1 = asset_qa.run_job_qa_sync(job_dir, assets, force=False)
    assert (job_dir / "qa_report.json").is_file()
    assert rep1["summary"]["pass"] == 1
    t1 = rep1["summary"]["updated_at"]

    # Mutate cached qa_report.json score slightly to prove cache hit when file mtime unchanged
    cached = json.loads((job_dir / "qa_report.json").read_text(encoding="utf-8"))
    cached["assets"]["still:boar"]["qa_score"] = 97
    (job_dir / "qa_report.json").write_text(json.dumps(cached), encoding="utf-8")

    rep2 = asset_qa.run_job_qa_sync(job_dir, assets, force=False)
    assert rep2["assets"]["still:boar"]["qa_score"] == 97
    assert rep2["summary"]["updated_at"] != ""

    rep3 = asset_qa.run_job_qa_sync(job_dir, assets, force=True)
    assert rep3["assets"]["still:boar"]["qa_score"] == 100
    assert rep3["summary"]["updated_at"] != t1


def test_still_qa_flags_insufficient_pose_change_and_missing_accent(tmp_path: Path) -> None:
    hero = tmp_path / "hero.png"
    im_h = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    dh = ImageDraw.Draw(im_h)
    dh.ellipse((110, 90, 260, 310), fill=(70, 90, 60, 255))
    dh.rectangle((240, 80, 285, 290), fill=(250, 175, 25, 255))
    im_h.save(hero, "PNG")

    # Near-duplicate hurt_pose -> insufficient_pose_change
    near_dup = tmp_path / "hero_hurt_pose.png"
    im_h.save(near_dup, "PNG")
    # Save shifted by 1 px so path differs
    im_dup2 = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    im_dup2.paste(im_h, (2, 0))
    im_dup2.save(near_dup, "PNG")
    qa_dup = asset_qa.analyze_still_qa(near_dup, ref_png_path=hero, pose_kind="hurt_pose")
    assert "insufficient_pose_change" in qa_dup["qa_flags"]
    assert qa_dup["qa_grade"] != "pass"
    assert qa_dup["human_review_required"] is True

    # Pose missing vibrant amber accent (dropped weapon) -> missing_accent_feature
    unarmed = tmp_path / "hero_attack_pose.png"
    im_u = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    ImageDraw.Draw(im_u).ellipse((150, 100, 310, 310), fill=(70, 90, 60, 255))
    im_u.save(unarmed, "PNG")
    qa_drop = asset_qa.analyze_still_qa(unarmed, ref_png_path=hero, pose_kind="attack_pose")
    assert "missing_accent_feature" in qa_drop["qa_flags"]
    assert qa_drop["qa_metrics"]["accent_retention"] < 0.30
    assert qa_drop["qa_grade"] != "pass"


def test_animation_qa_detects_overexposure_flash_and_static_tail(tmp_path: Path) -> None:
    # Flash washout in middle frames
    flash_frames = [_clean_frame(140 + (i % 2) * 20) for i in range(8)]
    flash = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(flash).ellipse((68, 60, 188, 220), fill=(252, 248, 232, 255))
    flash_frames[4] = flash
    s_flash, m_flash = _make_anim_sheet(tmp_path / "flash_sheet.png", flash_frames, loop=False)
    qa_flash = asset_qa.analyze_animation_qa(s_flash, m_flash)
    assert "overexposure_flash" in qa_flash["qa_flags"]
    assert qa_flash["qa_metrics"]["max_luma_spike_pct"] > 20.0
    assert qa_flash["qa_grade"] != "pass"

    # Static lead/tail segments (>45% consecutive frame pairs static while middle burst moves significantly)
    base = _clean_frame(140)
    peak_im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(peak_im).ellipse((96, 60, 216, 220), fill=(180, 70, 40, 255))
    mid_im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(mid_im).ellipse((82, 60, 202, 220), fill=(180, 70, 40, 255))
    tail_frames = [base] * 5 + [mid_im, peak_im, mid_im] + [base] * 8
    s_tail, m_tail = _make_anim_sheet(tmp_path / "tail_sheet.png", tail_frames, loop=False)
    qa_tail = asset_qa.analyze_animation_qa(s_tail, m_tail)
    assert "static_tail_or_lead" in qa_tail["qa_flags"]
    assert qa_tail["qa_metrics"]["static_segment_ratio"] > 0.45
    assert qa_tail["human_review_required"] is True


def test_retroactive_v1_regression_defects_flagged_if_present() -> None:
    jobs = STUDIO_ROOT / "output" / "studio_jobs"
    boar_hero = jobs / "20261122_155927_qual_creatures_3" / "iron_boar_concept_nvfp4_s9101_rgba_384.png"
    boar_hurt = jobs / "20261122_160156_qual_iron_boar_kit" / "qual_iron_boar_hurt_pose_style_q4_s9704_rgba_384.png"
    if boar_hero.is_file() and boar_hurt.is_file():
        qa_bh = asset_qa.analyze_still_qa(boar_hurt, ref_png_path=boar_hero, pose_kind="hurt_pose")
        assert "insufficient_pose_change" in qa_bh["qa_flags"]
        assert qa_bh["qa_grade"] != "pass"

    mk_hero = jobs / "20261122_155927_qual_creatures_3" / "moss_knight_concept_nvfp4_s9303_rgba_384.png"
    mk_atk_pose = jobs / "20261122_160157_qual_moss_knight_kit" / "qual_moss_knight_attack_pose_style_q4_s11603_rgba_384.png"
    if mk_hero.is_file() and mk_atk_pose.is_file():
        qa_ma = asset_qa.analyze_still_qa(mk_atk_pose, ref_png_path=mk_hero, pose_kind="attack_pose")
        assert "structure_shift_review" in qa_ma["qa_flags"]
        assert qa_ma["qa_grade"] != "pass"

    mk_atk_sheet = jobs / "20261122_161641_qual_moss_knight_attack" / "qual_moss_knight_attack_sheet.png"
    mk_atk_meta = jobs / "20261122_161641_qual_moss_knight_attack" / "qual_moss_knight_attack_animation.json"
    if mk_atk_sheet.is_file() and mk_atk_meta.is_file():
        qa_ms = asset_qa.analyze_animation_qa(mk_atk_sheet, json.loads(mk_atk_meta.read_text(encoding="utf-8")))
        assert "overexposure_flash" in qa_ms["qa_flags"]
        assert qa_ms["qa_grade"] != "pass"

