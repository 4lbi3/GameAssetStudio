"""Unit tests for Character Identity specs and asymmetric attack packing (Slice 4)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = STUDIO_ROOT / "studio_runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

import character_identity as ci  # noqa: E402
import pack_spritesheet as ps  # noqa: E402


def _make_armed_sprite(path: Path, with_amber_spear: bool = True, shift_x: int = 0) -> Path:
    im = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Dark mossy body
    d.ellipse((110 + shift_x, 90, 260 + shift_x, 310), fill=(70, 90, 60, 255))
    if with_amber_spear:
        # Vibrant amber horn + halberd blade + shaft (~8%+ foreground area, high S/V)
        d.polygon([(170 + shift_x, 36), (195 + shift_x, 36), (185 + shift_x, 96)], fill=(250, 175, 25, 255))
        d.rectangle((240 + shift_x, 90, 285 + shift_x, 290), fill=(245, 165, 20, 255))
    im.save(path, "PNG")
    return path


def test_identity_color_signature_persistence_and_prompts(tmp_path: Path) -> None:
    hero_png = _make_armed_sprite(tmp_path / "moss_hero.png", with_amber_spear=True)
    sig = ci.extract_hero_color_signature(hero_png)
    assert sig["foreground_pct"] > 20.0
    assert sig["accent_frac"] >= 0.08
    assert len(sig["accent_bins"]) >= 1

    chars_root = tmp_path / "characters"
    saved = ci.save_character_identity(
        chars_root,
        {
            "character_id": "moss_knight_test",
            "display_name": "Moss Knight Test",
            "hero_job_id": "job_01",
            "hero_file": hero_png.name,
            "species_archetype": "bipedal beetle knight",
            "anatomy_traits": ["exactly one single central amber helmet horn"],
            "equipment": ["glowing amber halberd in right hand", "round bark shield on left forearm"],
            "color_palette": ["mossy olive green armor", "glowing amber blade"],
            "negative_locks": ["two horns", "empty hands"],
        },
        hero_png,
    )
    assert saved["character_id"] == "moss_knight_test"
    assert (chars_root / "moss_knight_test" / "identity.json").is_file()

    loaded = ci.load_character_identity(chars_root, "moss_knight_test")
    assert loaded["anatomy_traits"] == ["exactly one single central amber helmet horn"]
    assert len(ci.list_character_identities(chars_root)) == 1

    with pytest.raises(ValueError):
        ci.load_character_identity(chars_root, "../escape")

    prompts, neg = ci.build_identity_pose_prompts(loaded, ["front", "back", "attack_pose", "hurt_pose"])
    assert "exactly one single central amber helmet horn" in prompts["front"]
    assert "glowing amber halberd in right hand" in prompts["attack_pose"]
    assert "off-balance" in prompts["hurt_pose"]
    assert "two horns" in neg and "empty hands" in neg


def test_pose_change_vs_ref_distinguishes_duplicate_vs_shifted(tmp_path: Path) -> None:
    hero = _make_armed_sprite(tmp_path / "hero.png", shift_x=0)
    near_dup = _make_armed_sprite(tmp_path / "dup.png", shift_x=2)
    lunge = _make_armed_sprite(tmp_path / "lunge.png", shift_x=64)

    d_dup = ci.compute_pose_change_vs_ref(near_dup, hero)
    d_lunge = ci.compute_pose_change_vs_ref(lunge, hero)
    assert d_dup["canvas_mask_iou"] > 0.90
    assert d_dup["canvas_rgb_mad"] < 12.0
    assert d_lunge["canvas_mask_iou"] < 0.65


def test_pack_animation_trim_static_and_return_to_start_attack_curve(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()

    def _draw_lunge(offset_x: int, arm_ext: int) -> Image.Image:
        im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.ellipse((60 + offset_x, 70, 140 + offset_x, 220), fill=(180, 90, 40, 255))
        d.rectangle((130 + offset_x, 120, 155 + offset_x + arm_ext, 145), fill=(250, 190, 40, 255))
        return im

    # 21 frames: F00..F02 nearly frozen at start, F03..F18 lunge out, F19..F20 hold attack_pose
    for i in range(21):
        if i <= 2:
            fr = _draw_lunge(0, 0)
        elif i >= 18:
            fr = _draw_lunge(48, 40)
        else:
            t = (i - 2) / 16.0
            fr = _draw_lunge(int(round(48 * t)), int(round(40 * t)))
        fr.save(raw_dir / f"f_{i:04d}.png", "PNG")

    meta = ps.pack_animation(
        raw_dir,
        out_dir,
        "knight_attack",
        cell_size=256,
        cols=4,
        fps=12,
        loop=False,
        pingpong=False,
        target_frames=16,
        cutout="none",
        trim_static=True,
        return_to_start=True,
    )
    assert meta["frameCount"] == 16
    assert meta["loop"] is False
    assert meta["returnToStart"] is True
    assert meta["trimStatic"] is True
    assert meta["rawFramesAvailable"] == 21
    assert meta["meanPeakMotionDiff"] > 5.0

    # Verify F00 starts in idle, F09 reaches peak forward pose, F15 returns smoothly back to F00
    with Image.open(out_dir / "knight_attack_sheet.png") as sim:
        f0 = np.asarray(sim.crop((0, 0, 256, 256)), dtype=np.float32)
        f9 = np.asarray(sim.crop((256, 2 * 256, 512, 3 * 256)), dtype=np.float32)
        f15 = np.asarray(sim.crop((3 * 256, 3 * 256, 4 * 256, 4 * 256)), dtype=np.float32)
    assert float(np.abs(f9 - f0).mean()) > 5.0
    assert float(np.abs(f15 - f0).mean()) < 1.0
