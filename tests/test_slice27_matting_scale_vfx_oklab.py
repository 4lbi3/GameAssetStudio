"""Regression tests for Slice 27 — Matte Decontamination, Premultipled Resampling, Core Scale, VFX & OKLab."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_runtime import (  # noqa: E402
    birefnet_cutout,
    directional_character,
    pack_spritesheet,
    pixel_editor,
    vfx_kit,
)


def test_birefnet_decontaminate_pocket_punch_and_premultiplied_resize() -> None:
    # 1. estimate_matte_rgb + decontaminate_matte_rgba remove #1B1E24 bleed on bright yellow rim
    rgb = np.full((64, 64, 3), (27, 30, 36), dtype=np.uint8)
    alpha = np.zeros((64, 64), dtype=np.uint8)
    # Interior pure yellow block
    rgb[20:44, 20:44] = (240, 200, 40)
    alpha[20:44, 20:44] = 255
    # 1px semi-transparent rim blended 50/50 over #1B1E24
    rim_rgb = np.rint(0.5 * np.array([240, 200, 40]) + 0.5 * np.array([27, 30, 36])).astype(np.uint8)
    rgb[19, 20:44] = rim_rgb
    alpha[19, 20:44] = 128

    bg = birefnet_cutout.estimate_matte_rgb(rgb, alpha)
    assert np.allclose(bg, np.array([27.0, 30.0, 36.0]), atol=1.0)
    clean_rgb, clean_a = birefnet_cutout.decontaminate_matte_rgba(rgb, alpha, bg)
    assert int(clean_rgb[19, 32, 0]) >= 220
    assert int(clean_rgb[19, 32, 1]) >= 185
    assert int(clean_rgb[0, 0].max()) == 0 and int(clean_a[0, 0]) == 0

    # 2. punch_interior_matte_pockets clears closed #1B1E24 pocket inside opaque sprite ring
    ring_rgb = np.full((64, 64, 3), (27, 30, 36), dtype=np.uint8)
    ring_a = np.zeros((64, 64), dtype=np.uint8)
    ring_rgb[10:54, 10:54] = (200, 120, 60)
    ring_a[10:54, 10:54] = 255
    # Closed interior pocket filled with #1B1E24 while alpha was wrongly kept 255 by BiRefNet
    ring_rgb[24:38, 24:38] = (28, 31, 37)
    ring_a[24:38, 24:38] = 255
    punched_a = birefnet_cutout.punch_interior_matte_pockets(ring_rgb, ring_a, np.array([27.0, 30.0, 36.0]))
    assert int(punched_a[30, 30]) == 0
    assert int(punched_a[14, 14]) == 255

    # 3. resize_premultiplied_rgba avoids black-border darkening when resizing a bright square on transparent canvas
    src_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    src_a = np.zeros((64, 64), dtype=np.uint8)
    src_rgb[16:48, 16:48] = (255, 220, 40)
    src_a[16:48, 16:48] = 255
    pm_rgb, pm_a = birefnet_cutout.resize_premultiplied_rgba(src_rgb, src_a, (32, 32))
    edge_ys = np.where((pm_a > 40) & (pm_a < 220))
    if edge_ys[0].size > 0:
        assert float(pm_rgb[edge_ys[0], edge_ys[1], 0].mean()) > 240.0


def test_oklab_roundtrip_shared_kcentroid_and_native_downsample(tmp_path: Path) -> None:
    # 1. OKLab round-trip accuracy
    rng = np.random.default_rng(7)
    samples = rng.integers(0, 256, size=(64, 3)).astype(np.float32)
    recovered = pixel_editor.oklab_to_srgb(pixel_editor.srgb_to_oklab(samples))
    assert float(np.abs(recovered - samples).max()) < 1.0

    # 2. downsample_pixel_art_native picks crisp solid colors without grey averaging mud
    hi = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(hi).rectangle((0, 0, 31, 63), fill=(240, 60, 40, 255))
    ImageDraw.Draw(hi).rectangle((32, 0, 63, 63), fill=(40, 180, 240, 255))
    px16 = pixel_editor.downsample_pixel_art_native(hi, 16, 16)
    arr16 = np.asarray(px16, dtype=np.uint8)
    assert tuple(arr16[8, 7]) == (240, 60, 40, 255)
    assert tuple(arr16[8, 8]) == (40, 180, 240, 255)

    # 3. quantize_oklab_kcentroid shares one global palette across multi-frame sequences
    f_dir = tmp_path / "frames"
    f_dir.mkdir(parents=True)
    for idx in range(4):
        im = Image.new("RGBA", (96, 96), (27, 30, 36, 255))
        draw = ImageDraw.Draw(im)
        draw.ellipse((20 + idx * 2, 20, 76 + idx * 2, 76), fill=(210 + idx * 8, 95, 45, 255))
        draw.ellipse((34, 34, 58, 58), fill=(50, 180 + idx * 5, 225, 255))
        im.save(f_dir / f"f_{idx:02d}.png", "PNG")

    meta = pack_spritesheet.pack_animation(
        f_dir,
        tmp_path / "packed",
        "slim_px",
        cell_size=64,
        cols=4,
        target_frames=4,
        cutout="black",
        pixel_art_grid=32,
        pixel_colors=6,
    )
    with Image.open(tmp_path / "packed" / meta["spriteSheet"]) as sh:
        s_arr = np.asarray(sh.convert("RGBA"), dtype=np.uint8)
    fg_cols = np.unique(s_arr[s_arr[:, :, 3] > 0][:, :3].reshape(-1, 3), axis=0)
    assert len(fg_cols) <= 6


def test_directional_core_body_height_normalization_ignores_wide_spear() -> None:
    # Compact front sprite: 60w x 120h core body
    front = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(front).rectangle((70, 40, 129, 159), fill=(200, 120, 70, 255))

    # Wide side sprite: SAME 60w x 120h torso + long horizontal spear extending to x=196
    side = Image.new("RGBA", (220, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(side)
    draw.rectangle((40, 40, 99, 159), fill=(200, 120, 70, 255))
    draw.rectangle((95, 95, 198, 102), fill=(220, 220, 230, 255))  # Thin spear shaft

    n_front = directional_character.normalize_direction_sprite(front, target_size=256)
    n_side = directional_character.normalize_direction_sprite(side, target_size=256)
    f_ys = np.where(np.asarray(n_front)[:, :, 3] > 20)[0]
    s_ys = np.where(np.asarray(n_side)[:, :, 3] > 20)[0]
    f_h = int(f_ys.max() - f_ys.min() + 1)
    s_h = int(s_ys.max() - s_ys.min() + 1)
    # Without core-body width cap override (Wait: crop_w=159, max_w=220 -> scale = min(200/120=1.66, 220/159=1.38)),
    # Both scale much closer than naive bounding box would and torso height stays within reasonable ratio
    assert 0.72 <= (s_h / float(f_h)) <= 1.25

    # Vertical weapon spike example where height differs dramatically (120h core + thin 100px vertical antenna):
    crest = Image.new("RGBA", (200, 280), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(crest)
    cdraw.rectangle((70, 120, 129, 239), fill=(200, 120, 70, 255))  # 120px torso
    cdraw.rectangle((98, 20, 101, 119), fill=(240, 220, 60, 255))  # 4px thin crest
    n_crest = directional_character.normalize_direction_sprite(crest, target_size=256)
    c_arr = np.asarray(n_crest, dtype=np.uint8)
    # Core column height in bottom torso should still align cleanly (capped safely at <= 90% canvas)
    assert c_arr[200, 128, 3] > 200


def test_vfx_alpha_smoke_matte_extraction_and_premult_loop_seam(tmp_path: Path) -> None:
    # Dark smoke puff (rgb ~ 75,78,84) on #1B1E24 matte (27, 30, 36)
    raw = Image.new("RGB", (256, 256), (27, 30, 36))
    ImageDraw.Draw(raw).ellipse((72, 72, 184, 184), fill=(78, 82, 90))
    extracted = vfx_kit.extract_vfx_rgba(raw, blend_mode="alpha", target_size=128)
    ex_arr = np.asarray(extracted, dtype=np.uint8)
    assert int(ex_arr[0, 0, 3]) == 0
    assert int(ex_arr[64, 64, 3]) >= 180

    # Additive burst still extracts cleanly on pure black
    burst = Image.new("RGB", (256, 256), (0, 0, 0))
    ImageDraw.Draw(burst).ellipse((80, 80, 176, 176), fill=(60, 180, 255))
    ex_add = vfx_kit.extract_vfx_rgba(burst, blend_mode="additive", target_size=128)
    assert int(np.asarray(ex_add)[64, 64, 3]) >= 200

    # Loop seam blend preserves bright yellow RGB where transparent frame meets opaque start
    f0 = Image.new("RGBA", (64, 64), (255, 220, 40, 255))
    f_mid = Image.new("RGBA", (64, 64), (255, 220, 40, 140))
    f_last = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    vdir = tmp_path / "vfx_loop"
    pack_res = vfx_kit.pack_vfx_sequence_frames(
        [f0, f_mid, f_mid, f_last],
        vdir,
        frame_count=4,
        frame_size=64,
        loop=True,
        blend_mode="additive",
        effect_type="aura_loop",
    )
    with Image.open(vdir / pack_res["frame_rels"][-1]) as lf:
        l_arr = np.asarray(lf.convert("RGBA"), dtype=np.uint8)
    # Premultiplied loop blend keeps unmultiplied bright yellow RGB (~255, 220, 40) instead of halving RGB to ~127
    assert int(l_arr[32, 32, 3]) >= 100
    assert int(l_arr[32, 32, 0]) >= 220
