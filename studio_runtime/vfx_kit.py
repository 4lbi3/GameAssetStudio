"""Open-ended VFX Flipbook Studio core (extraction, kinematics synthesis, GIF preview, QA, brief synthesis)."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$")
ALLOWED_EFFECT_TYPES = {"burst", "slash", "aura_loop", "projectile", "smoke_plume"}
ALLOWED_BLEND_MODES = {"additive", "alpha"}
ALLOWED_GENERATION_MODES = {"gpu_video", "fast_kinematics"}
ALLOWED_ATLAS_LAYOUTS = {"strip", "compact", "pot_grid"}
ALLOWED_FRAME_COUNTS = {6, 8, 12, 16}
ALLOWED_FRAME_SIZES = {64, 128, 256}
VALID_REVIEW_STATES = {"pending", "approved", "rejected"}
VALID_RECOMMEND_STATES = {"approve", "reject", "needs_review"}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def validate_safe_id(raw: str, field_name: str = "kit_id") -> str:
    val = str(raw or "").strip()
    if (
        not val
        or val in (".", "..")
        or ".." in val
        or "/" in val
        or "\\" in val
        or not SAFE_ID_RE.match(val)
    ):
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    return val


def sanitize_slug(name: str, fallback: str = "vfx_kit") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return (cleaned[:56] if cleaned else fallback)


def safe_vfx_dir(vfx_root: Path, kit_id: str) -> Path:
    kid = validate_safe_id(kit_id, "kit_id")
    root = vfx_root.resolve()
    target = (root / kid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid VFX kit directory path")
    return target


def safe_vfx_asset_path(vfx_root: Path, kit_id: str, relpath: str) -> Path:
    kdir = safe_vfx_dir(vfx_root, kit_id)
    cleaned = str(relpath or "").replace("\\", "/").lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid asset path: {relpath!r}")
    target = (kdir / cleaned).resolve()
    target.relative_to(kdir)
    return target


def _hex_to_rgb(hex_str: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(hex_str or "").strip()
    if not HEX_COLOR_RE.match(s):
        return fallback
    return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))


# --- Alpha / Additive Extraction & Flipbook Synthesis ---

def extract_vfx_rgba(
    raw_im: Image.Image,
    *,
    blend_mode: str = "additive",
    target_size: int = 256,
    pixel_crisp: bool = False,
) -> Image.Image:
    """Convert raw black-backdrop or #1B1E24-matte VFX image into clean unpremultiplied RGBA."""
    try:
        from studio_runtime.birefnet_cutout import decontaminate_matte_rgba, resize_premultiplied_rgba  # noqa: PLC0415
    except ImportError:
        from birefnet_cutout import decontaminate_matte_rgba, resize_premultiplied_rgba  # type: ignore[no-redef]

    raw_rgba = raw_im.convert("RGBA")
    raw_arr = np.asarray(raw_rgba, dtype=np.float32)

    if blend_mode == "additive" or float(raw_arr[:, :, 3].min()) > 250.0:
        rgb = raw_arr[:, :, :3]
        if blend_mode == "additive":
            b_rgb = np.concatenate([
                rgb[:4, :].reshape(-1, 3),
                rgb[-4:, :].reshape(-1, 3),
                rgb[:, :4].reshape(-1, 3),
                rgb[:, -4:].reshape(-1, 3),
            ], axis=0)
            bg_rgb = np.minimum(28.0, np.percentile(b_rgb, 92, axis=0) + 2.0).astype(np.float32)
            rgb_sub = np.maximum(0.0, rgb - bg_rgb[None, None, :])
            max_c = rgb_sub.max(axis=2)
            denom = max(1.0, 255.0 - float(bg_rgb.max()))
            alpha = np.clip(max_c / denom, 0.0, 1.0)
            rgb_clean = np.clip(rgb_sub / np.maximum(alpha[:, :, None], 0.08), 0.0, 255.0)
            rgb_clean[alpha <= 0.01] = 0.0
            rgb_u8 = np.clip(np.rint(rgb_clean), 0, 255).astype(np.uint8)
            alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
        else:
            b_rgb = np.concatenate([
                rgb[:4, :].reshape(-1, 3),
                rgb[-4:, :].reshape(-1, 3),
                rgb[:, :4].reshape(-1, 3),
                rgb[:, -4:].reshape(-1, 3),
            ], axis=0)
            bg_rgb = np.median(b_rgb, axis=0).astype(np.float32)
            dist = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=2)
            chroma = rgb.max(axis=2) - rgb.min(axis=2)
            luma_diff = np.abs(rgb.mean(axis=2) - float(bg_rgb.mean()))
            # Detect neutral gray (~128) matte vs dark matte so charcoal smoke stays high-contrast against gray matte
            eff_dist = np.maximum(dist, np.maximum(luma_diff * 1.35, chroma * 1.25))
            border_dist = np.concatenate([dist[:4, :].ravel(), dist[-4:, :].ravel(), dist[:, :4].ravel(), dist[:, -4:].ravel()])
            bg_noise = min(14.0, float(np.percentile(border_dist, 92)) + 4.0)
            hi_dist = max(bg_noise + 22.0, min(bg_noise + 52.0, float(np.percentile(eff_dist, 95))))
            alpha = np.clip((eff_dist - bg_noise) / max(22.0, hi_dist - bg_noise), 0.0, 1.0)
            alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
            rgb_u8, alpha_u8 = decontaminate_matte_rgba(rgb.astype(np.uint8), alpha_u8, bg_rgb)
    else:
        rgb_u8 = raw_arr[:, :, :3].astype(np.uint8)
        alpha_u8 = raw_arr[:, :, 3].astype(np.uint8)

    if (rgb_u8.shape[1], rgb_u8.shape[0]) != (target_size, target_size):
        if pixel_crisp:
            rs_im = Image.fromarray(np.dstack([rgb_u8, alpha_u8]), "RGBA").resize((target_size, target_size), Image.Resampling.NEAREST)
            rs_arr = np.asarray(rs_im, dtype=np.float32)
        else:
            rs_rgb, rs_a = resize_premultiplied_rgba(rgb_u8, alpha_u8, (target_size, target_size))
            rs_arr = np.dstack([rs_rgb, rs_a]).astype(np.float32)
    else:
        rs_arr = np.dstack([rgb_u8, alpha_u8]).astype(np.float32)

    # Zero outer 3px edge mask cleanly to guarantee zero edge clipping across rotations/pulses
    h, w = rs_arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge_dist = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    edge_fade = np.clip((edge_dist - 2.0) / 5.0, 0.0, 1.0)
    rs_arr[:, :, 3] = np.clip(rs_arr[:, :, 3] * edge_fade, 0.0, 255.0)
    rs_arr[rs_arr[:, :, 3] <= 0.5, :3] = 0.0
    return Image.fromarray(np.clip(np.rint(rs_arr), 0, 255).astype(np.uint8), "RGBA")


def render_procedural_vfx_hero(
    *,
    effect_type: str,
    primary_color: str = "#38BDF8",
    secondary_color: str = "#F59E0B",
    size: int = 256,
    pixel_crisp: bool = False,
) -> Image.Image:
    """Render clean deterministic luminous core RGBA for offline tests or fast drafts."""
    c1 = _hex_to_rgb(primary_color, (56, 189, 248))
    c2 = _hex_to_rgb(secondary_color, (255, 224, 130))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cy) / (size * 0.5)
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    if effect_type == "slash":
        arc_band = np.exp(-((r - 0.54) / 0.14) ** 2)
        crescent = np.clip(np.cos(ang + 0.35), 0.0, 1.0) ** 1.3
        field = arc_band * crescent + np.exp(-((r - 0.52) / 0.07) ** 2) * crescent * 0.7
    elif effect_type == "aura_loop":
        ring = np.exp(-((r - 0.62) / 0.08) ** 2)
        inner = np.exp(-((r - 0.36) / 0.06) ** 2) * 0.65
        spokes = 0.5 + 0.5 * np.cos(ang * 6.0)
        field = ring * (0.65 + 0.35 * spokes) + inner * (0.6 + 0.4 * spokes)
    elif effect_type == "projectile":
        tail = np.clip(0.65 - dx, 0.0, 1.4) / 1.4
        cone = np.exp(-(dy / (0.14 + 0.16 * np.clip(-dx + 0.5, 0.0, 1.0))) ** 2) * np.clip(1.0 - np.abs(dx) * 1.15, 0.0, 1.0)
        head = np.exp(-np.hypot(dx - 0.25, dy) ** 2 / 0.04)
        field = np.clip(cone * tail + head * 1.1, 0.0, 1.2)
    elif effect_type == "smoke_plume":
        p1 = np.exp(-((r / 0.52) ** 2))
        puffs = 0.7 + 0.3 * np.sin(dx * 7.0) * np.cos(dy * 7.0)
        field = np.clip(p1 * puffs, 0.0, 1.0)
    else:  # burst
        rays = 0.68 + 0.32 * (np.cos(ang * 8.0) ** 2)
        core = np.exp(-((r / 0.34) ** 2))
        halo = np.exp(-((r / 0.56) ** 2)) * rays * 0.75
        field = np.clip(core + halo, 0.0, 1.15)

    field = np.clip(field, 0.0, 1.0) * np.clip((0.88 - r) / 0.16, 0.0, 1.0)
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    for ch in range(3):
        col = c1[ch] * (1.0 - field * 0.65) + min(255, int(c2[ch] * 0.7 + 75)) * (field * 0.65)
        arr[:, :, ch] = np.clip(col, 0, 255).astype(np.uint8)
    arr[:, :, 3] = np.clip(field * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, "RGBA")
    if pixel_crisp:
        im = im.resize((48, 48), Image.Resampling.NEAREST).resize((size, size), Image.Resampling.NEAREST)
    return im


def _paste_transformed(
    hero: Image.Image,
    *,
    frame_size: int,
    scale: float,
    angle_deg: float,
    dx_px: float,
    dy_px: float,
    alpha_mul: float,
    pixel_crisp: bool,
) -> Image.Image:
    resample = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.BICUBIC
    target_dim = max(8, int(round(frame_size * scale)))
    scaled = hero.resize((target_dim, target_dim), resample)
    rotated = scaled.rotate(angle_deg, resample=resample, expand=True)
    canvas = Image.new("RGBA", (frame_size, frame_size), (0, 0, 0, 0))
    px = int(round((frame_size - rotated.width) * 0.5 + dx_px))
    py = int(round((frame_size - rotated.height) * 0.5 + dy_px))
    canvas.alpha_composite(rotated, (px, py))

    arr = np.asarray(canvas, dtype=np.float32)
    arr[:, :, 3] = np.clip(arr[:, :, 3] * max(0.0, min(1.0, alpha_mul)), 0.0, 255.0)
    # Keep outer 2px border clear of clipping across rotations
    h, w = arr.shape[:2]
    arr[:2, :, 3] = 0.0
    arr[h - 2:, :, 3] = 0.0
    arr[:, :2, 3] = 0.0
    arr[:, w - 2:, 3] = 0.0
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def _curl_noise_plasma_layer(
    frame_size: int,
    t: float,
    *,
    effect_type: str,
    loop: bool,
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    pixel_crisp: bool = False,
) -> np.ndarray:
    """Synthesize smooth float32 analytical shockwaves and curl-noise plasma energy (RGBA uint8)."""
    w = h = int(frame_size)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    r = np.hypot(gx, gy) + 1e-5
    ang = np.arctan2(gy, gx)

    phase = 2.0 * math.pi * t
    # Stream-function divergence-free swirl perturbation
    psi = (
        0.55 * np.sin(3.2 * gx + phase) * np.cos(3.2 * gy - phase)
        + 0.30 * np.cos(5.4 * (gx + gy) - phase * 1.0)
    )
    curl_u = np.gradient(psi, axis=0)
    curl_v = -np.gradient(psi, axis=1)
    ax_p = gx + curl_u * (0.28 if effect_type != "aura_loop" else 0.18)
    ay_p = gy + curl_v * (0.28 if effect_type != "aura_loop" else 0.18)
    rp = np.hypot(ax_p, ay_p)
    ap = np.arctan2(ay_p, ax_p)

    lobe_mod = 0.0
    if effect_type == "burst":
        ring_r = 0.18 + 0.56 * (t ** 0.72) if not loop else (0.36 + 0.14 * math.sin(phase))
        ring_w = 0.11 + 0.07 * t
        shock = np.exp(-((rp - ring_r) / max(0.05, ring_w)) ** 2)
        rays = 0.5 + 0.5 * np.cos(5.0 * ap + phase * 1.5 + rp * 4.0)
        core = np.exp(-(rp / (0.14 + 0.22 * (1.0 - t))) ** 2)
        lobe_mod = np.clip(shock * (0.45 + 0.55 * rays) * max(0.15, 1.0 - t * 0.72) + core * max(0.0, 1.0 - t * 1.15), 0.0, 1.0)
    elif effect_type == "slash":
        sw_ang = -1.2 + 2.5 * t
        da = np.arctan2(np.sin(ap - sw_ang), np.cos(ap - sw_ang))
        arc_band = np.exp(-((rp - (0.34 + 0.24 * math.sin(math.pi * t))) / 0.13) ** 2)
        trail = np.exp(-(da / (0.55 + 0.45 * math.sin(math.pi * t))) ** 2)
        lobe_mod = np.clip(arc_band * trail * max(0.12, math.sin(math.pi * max(0.05, min(0.95, t)))), 0.0, 1.0)
    elif effect_type == "aura_loop":
        # Non-axisymmetric 3-lobe swirling filaments that morph radius & curl smoothly for true cyclic evolution
        wisp_ring = np.exp(-((rp - (0.42 + 0.12 * np.sin(3.0 * ap - phase))) / 0.12) ** 2)
        lobe = np.maximum(0.0, np.cos(3.0 * ap - phase)) ** 1.6
        lobe_mod = np.clip(wisp_ring * (0.35 + 0.75 * lobe), 0.0, 1.0)
    elif effect_type == "projectile":
        shift_x = ((t - 0.5) * 0.36) if not loop else (0.18 * math.sin(phase))
        tail_x = ax_p - shift_x
        head = np.exp(-(np.hypot(tail_x - 0.16, ay_p) / (0.16 + 0.05 * math.sin(phase))) ** 2)
        plume = np.exp(-(ay_p / (0.14 + 0.10 * np.maximum(0.0, -tail_x))) ** 2) * np.clip((-tail_x + 0.20) * 1.6, 0.0, 1.0) * (tail_x < 0.22)
        wave = 0.6 + 0.4 * np.sin(8.0 * tail_x - phase * 2.0 + 3.0 * ay_p)
        lobe_mod = np.clip(np.maximum(head, plume * wave), 0.0, 1.0)
    else:  # smoke_plume
        cy_s = (0.24 - 0.48 * t) if not loop else (-0.12 * math.sin(phase))
        puff_r = 0.24 + 0.34 * (t ** 0.75)
        billow = np.hypot(ax_p * 0.9, ay_p - cy_s) / max(0.1, puff_r)
        lobe_mod = np.clip(np.exp(-billow ** 2) * (0.55 + 0.45 * np.sin(3.5 * ap + phase)), 0.0, 1.0)

    # Smooth edge fade so border pixels strictly stay transparent, plus non-looping tail dissipation
    edge_falloff = np.clip((0.92 - np.maximum(np.abs(gx), np.abs(gy))) / 0.12, 0.0, 1.0)
    tail_fade = 1.0 if loop else (max(0.03, 1.0 - (t ** 1.55) * 0.96) if t >= 0.45 else 1.0)
    val = lobe_mod * edge_falloff * tail_fade
    if pixel_crisp:
        val = np.where(val > 0.32, np.round(val * 3.0) / 3.0, 0.0)
    a_u8 = np.clip(np.rint(val * 245.0), 0, 255).astype(np.uint8)
    blend_w = np.clip(val * 1.4, 0.0, 1.0)[..., None]
    rgb = (
        np.array(c1, dtype=np.float32)[None, None, :] * (1.0 - blend_w)
        + np.array(c2, dtype=np.float32)[None, None, :] * blend_w
    )
    rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    out = np.dstack([rgb_u8, a_u8])
    out[:2, :, 3] = 0
    out[h - 2:, :, 3] = 0
    out[:, :2, 3] = 0
    out[:, w - 2:, 3] = 0
    return out


def _vfx_grid_dims(frame_count: int, atlas_layout: str = "strip") -> tuple[int, int]:
    fc = max(1, int(frame_count))
    layout = str(atlas_layout or "strip").strip().lower()
    if layout == "pot_grid":
        cols = 4 if fc <= 16 else 8
        rows_needed = int(math.ceil(fc / float(cols)))
        rows = 1
        while rows < rows_needed:
            rows *= 2
        return cols, rows
    if layout == "strip":
        return fc, 1
    cols = max(1, int(math.ceil(math.sqrt(float(fc)))))
    rows = int(math.ceil(fc / float(cols)))
    return cols, rows


def synthesize_vfx_flipbook(
    hero_rgba: Image.Image,
    kit_dir: Path,
    *,
    effect_type: str,
    frame_count: int,
    frame_size: int,
    fps: int = 16,
    loop: bool = False,
    blend_mode: str = "additive",
    pixel_crisp: bool = False,
    primary_color: str = "#38BDF8",
    secondary_color: str = "#F59E0B",
    atlas_layout: str = "strip",
) -> dict[str, Any]:
    """Synthesize frame sequence PNGs, atlas sprite sheet PNG, and animated GIF preview."""
    frames_dir = kit_dir / "assets" / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_p in frames_dir.glob("frame_*.png"):
        old_p.unlink(missing_ok=True)

    c1 = _hex_to_rgb(primary_color, (56, 189, 248))
    c2 = _hex_to_rgb(secondary_color, (255, 224, 130))
    cols, rows = _vfx_grid_dims(frame_count, atlas_layout)
    sheet = Image.new("RGBA", (cols * frame_size, rows * frame_size), (0, 0, 0, 0))

    rendered_frames: list[Image.Image] = []
    frame_rels: list[str] = []

    for i in range(frame_count):
        t = i / float(frame_count) if loop else (i / max(1.0, float(frame_count - 1)))

        if effect_type == "aura_loop":
            phase = 2.0 * math.pi * t
            scale = 0.68 + 0.14 * math.sin(phase)
            angle = 360.0 * t
            dx_px, dy_px = 0.0, 0.0
            alpha_mul = 0.85 + 0.15 * math.cos(phase)
        elif effect_type == "slash":
            scale = 0.56 + 0.30 * math.sin(math.pi * t)
            angle = -68.0 + 126.0 * (t ** 0.82)
            dx_px = (t - 0.5) * frame_size * 0.14
            dy_px = -math.sin(math.pi * t) * frame_size * 0.04
            alpha_mul = math.sin(math.pi * max(0.08, min(0.92, t * 0.9 + 0.05))) if t < 0.85 else max(0.05, (1.0 - t) / 0.15 * 0.35)
        elif effect_type == "projectile":
            scale = 0.62 + 0.12 * math.sin(2.0 * math.pi * t)
            angle = 6.0 * math.sin(2.0 * math.pi * t)
            dx_px = ((t - 0.5) * frame_size * 0.24) if not loop else (math.sin(2.0 * math.pi * t) * frame_size * 0.10)
            dy_px = math.cos(2.0 * math.pi * t) * frame_size * 0.04
            alpha_mul = 0.92 if loop else max(0.08, math.sin(math.pi * (0.1 + 0.85 * t)))
        elif effect_type == "smoke_plume":
            scale = 0.44 + 0.44 * (t ** 0.75)
            angle = t * (360.0 if loop else 42.0)
            dx_px = math.sin(2.0 * math.pi * t) * frame_size * 0.06
            dy_px = (0.10 - 0.26 * t) * frame_size if not loop else -math.sin(2.0 * math.pi * t) * frame_size * 0.06
            alpha_mul = (0.75 + 0.2 * math.sin(2.0 * math.pi * t)) if loop else max(0.05, 1.0 - (t ** 1.7) * 0.94)
        else:  # burst
            scale = 0.34 + 0.54 * (t ** 0.55)
            angle = t * (360.0 if loop else 36.0)
            dx_px, dy_px = 0.0, 0.0
            alpha_mul = (0.8 + 0.2 * math.sin(2.0 * math.pi * t)) if loop else (min(1.0, (t + 0.2) * 3.0) * max(0.05, 1.0 - (t ** 1.8) * 0.95))

        fr = _paste_transformed(
            hero_rgba,
            frame_size=frame_size,
            scale=scale,
            angle_deg=angle,
            dx_px=dx_px,
            dy_px=dy_px,
            alpha_mul=alpha_mul,
            pixel_crisp=pixel_crisp,
        )

        # Blend smooth float32 analytical shockwave + curl-noise plasma advection over hero silhouette
        plasma_arr = _curl_noise_plasma_layer(
            frame_size, t, effect_type=effect_type, loop=loop, c1=c1, c2=c2, pixel_crisp=pixel_crisp,
        )
        plasma_im = Image.fromarray(plasma_arr, "RGBA")
        fr.alpha_composite(plasma_im)

        rel = f"assets/frames/frame_{i:02d}.png"
        fr.save(kit_dir / rel, "PNG")
        frame_rels.append(rel)
        rendered_frames.append(fr)

        col = i % cols
        row = i // cols
        sheet.alpha_composite(fr, (col * frame_size, row * frame_size))

    sheet_rel = "assets/sheet_vfx.png"
    sheet.save(kit_dir / sheet_rel, "PNG")

    # Save animated GIF preview on dark background so additive glow renders clearly
    gif_frames: list[Image.Image] = []
    bg_color = (10, 12, 18, 255) if blend_mode == "additive" else (24, 28, 36, 255)
    for fr in rendered_frames:
        bg = Image.new("RGBA", (frame_size, frame_size), bg_color)
        bg.alpha_composite(fr)
        gif_frames.append(bg.convert("P", palette=Image.Palette.ADAPTIVE))
    gif_rel = "assets/preview_vfx.gif"
    duration_ms = max(30, int(round(1000.0 / max(1, int(fps)))))
    gif_frames[0].save(
        kit_dir / gif_rel,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
    )

    return {
        "cols": cols,
        "rows": rows,
        "frame_rels": frame_rels,
        "sheet_rel": sheet_rel,
        "gif_rel": gif_rel,
    }


def compute_shape_evolution_delta(arrays: list[np.ndarray]) -> float:
    """Measure normalized silhouette shape evolution across frames (distinct from uniform zoom/shift)."""
    if len(arrays) < 2:
        return 0.0
    norm_masks: list[np.ndarray] = []
    for arr in arrays:
        mask = (arr[:, :, 3] > 24.0).astype(np.uint8) * 255
        ys, xs = np.where(mask > 0)
        if ys.size < 4:
            norm_masks.append(np.zeros((48, 48), dtype=np.float32))
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = Image.fromarray(mask[y0:y1, x0:x1], mode="L").resize((48, 48), Image.Resampling.BILINEAR)
        norm_masks.append(np.asarray(crop, dtype=np.float32) / 255.0)
    diffs = [float(np.abs(norm_masks[i] - norm_masks[i - 1]).mean()) * 100.0 for i in range(1, len(norm_masks))]
    return round(sum(diffs) / max(1, len(diffs)), 2)


def pack_vfx_sequence_frames(
    raw_frames: list[Image.Image],
    kit_dir: Path,
    *,
    frame_count: int,
    frame_size: int,
    fps: int = 16,
    loop: bool = False,
    blend_mode: str = "additive",
    pixel_crisp: bool = False,
    effect_type: str = "burst",
    atlas_layout: str = "strip",
) -> dict[str, Any]:
    """Extract clean RGBA from multi-frame GPU/video output and pack spritesheet + animated GIF."""
    if not raw_frames:
        raise ValueError("raw_frames must contain at least one image")
    fc = int(frame_count)
    fsz = int(frame_size)
    n_raw = len(raw_frames)

    indices: list[int] = []
    for i in range(fc):
        if fc == 1 or n_raw == 1:
            indices.append(0)
        elif loop and n_raw > fc:
            indices.append(min(n_raw - 1, int(round(i * (n_raw - 1) / float(fc)))))
        else:
            indices.append(min(n_raw - 1, int(round(i * (n_raw - 1) / float(fc - 1)))))

    extracted: list[Image.Image] = [
        extract_vfx_rgba(
            raw_frames[idx],
            blend_mode=blend_mode,
            target_size=fsz,
            pixel_crisp=pixel_crisp,
        )
        for idx in indices
    ]

    if not loop and len(extracted) >= 3:
        fg_pcts = [float((np.asarray(im)[:, :, 3] > 18).mean()) for im in extracted]
        peak_fg = max(fg_pcts) if fg_pcts else 0.0
        if peak_fg > 0.0 and fg_pcts[-1] > peak_fg * 0.35:
            for offset, mul in ((-3, 0.72), (-2, 0.38), (-1, 0.06)):
                arr = np.asarray(extracted[offset], dtype=np.float32).copy()
                arr[:, :, 3] = np.clip(arr[:, :, 3] * mul, 0.0, 255.0)
                if offset == -1:
                    arr[:, :, 3] = np.where(arr[:, :, 3] < 16.0, 0.0, arr[:, :, 3])
                arr[arr[:, :, 3] <= 0.5, :3] = 0.0
                extracted[offset] = Image.fromarray(arr.astype(np.uint8), "RGBA")
    elif loop and len(extracted) >= 4:
        k_blend = max(2, min(3, len(extracted) // 3))
        orig_heads = [np.asarray(extracted[i], dtype=np.float32) for i in range(k_blend)]
        for s in range(k_blend):
            idx = len(extracted) - k_blend + s
            a_src = np.asarray(extracted[idx], dtype=np.float32)
            a_dst = orig_heads[s]
            delta = float(np.abs(a_src - a_dst).mean())
            if delta > 4.0:
                t = 0.5 * (1.0 - math.cos(math.pi * float(s + 1) / float(k_blend + 1)))
                as_f = a_src[:, :, 3:4] / 255.0
                ad_f = a_dst[:, :, 3:4] / 255.0
                pms = a_src[:, :, :3] * as_f
                pmd = a_dst[:, :, :3] * ad_f
                a_mix = np.clip(a_src[:, :, 3:4] * (1.0 - t) + a_dst[:, :, 3:4] * t, 0.0, 255.0)
                pm_mix = pms * (1.0 - t) + pmd * t
                rgb_mix = np.clip(pm_mix / np.maximum(a_mix / 255.0, 1e-4), 0.0, 255.0)
                rgb_mix[a_mix[:, :, 0] < 1.0] = 0.0
                blended = np.dstack([np.rint(rgb_mix), np.rint(a_mix)]).astype(np.uint8)
                extracted[idx] = Image.fromarray(blended, "RGBA")

    frames_dir = kit_dir / "assets" / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_p in frames_dir.glob("frame_*.png"):
        old_p.unlink(missing_ok=True)

    cols, rows = _vfx_grid_dims(fc, atlas_layout)
    sheet = Image.new("RGBA", (cols * fsz, rows * fsz), (0, 0, 0, 0))
    frame_rels: list[str] = []

    for i, fr in enumerate(extracted):
        rel = f"assets/frames/frame_{i:02d}.png"
        fr.save(kit_dir / rel, "PNG")
        frame_rels.append(rel)
        sheet.alpha_composite(fr, ((i % cols) * fsz, (i // cols) * fsz))

    sheet_rel = "assets/sheet_vfx.png"
    sheet.save(kit_dir / sheet_rel, "PNG")

    gif_frames: list[Image.Image] = []
    bg_color = (10, 12, 18, 255) if blend_mode == "additive" else (24, 28, 36, 255)
    for fr in extracted:
        bg = Image.new("RGBA", (fsz, fsz), bg_color)
        bg.alpha_composite(fr)
        gif_frames.append(bg.convert("P", palette=Image.Palette.ADAPTIVE))
    gif_rel = "assets/preview_vfx.gif"
    duration_ms = max(30, int(round(1000.0 / max(1, int(fps)))))
    gif_frames[0].save(
        kit_dir / gif_rel,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
    )

    return {
        "cols": cols,
        "rows": rows,
        "frame_rels": frame_rels,
        "sheet_rel": sheet_rel,
        "gif_rel": gif_rel,
        "effect_type": effect_type,
    }


# --- Brief-to-VFX Drafting ---

_VFX_RECIPES: list[dict[str, Any]] = [
    {
        "keywords": ("plasma", "lightning", "electric", "arc", "burst", "explosion", "nova", "blast", "hit", "impact"),
        "name": "Azure Plasma Discharge VFX",
        "effect_type": "burst",
        "blend_mode": "additive",
        "frame_count": 8,
        "fps": 18,
        "loop": False,
        "primary_color": "#38BDF8",
        "secondary_color": "#E0F2FE",
        "prompt": "intense radial electric azure plasma energy burst with crisp branching lightning arcs and white-hot center fading to pure black",
    },
    {
        "keywords": ("slash", "sword", "blade", "cleave", "swipe", "cut", "katana"),
        "name": "Crimson Crescent Slash VFX",
        "effect_type": "slash",
        "blend_mode": "additive",
        "frame_count": 8,
        "fps": 20,
        "loop": False,
        "primary_color": "#F43F5E",
        "secondary_color": "#FDE68A",
        "prompt": "sharp sweeping glowing crimson and gold energy crescent sword slash arc fading cleanly to pure black",
    },
    {
        "keywords": ("heal", "aura", "rune", "circle", "buff", "shield", "magic", "loop", "portal"),
        "name": "Emerald Arcane Aura VFX",
        "effect_type": "aura_loop",
        "blend_mode": "additive",
        "frame_count": 8,
        "fps": 12,
        "loop": True,
        "primary_color": "#34D399",
        "secondary_color": "#FCD34D",
        "prompt": "symmetrical glowing emerald and gold arcane rune ring circle aura with delicate radiant sigils isolated on pure pitch black",
    },
    {
        "keywords": ("fire", "fireball", "bolt", "missile", "comet", "laser", "projectile", "shot"),
        "name": "Solar Ember Projectile VFX",
        "effect_type": "projectile",
        "blend_mode": "additive",
        "frame_count": 8,
        "fps": 18,
        "loop": True,
        "primary_color": "#FB923C",
        "secondary_color": "#FEF08A",
        "prompt": "horizontally aligned blazing golden orange fireball energy comet facing right with crisp plasma tail on pure black",
    },
    {
        "keywords": ("smoke", "dust", "poison", "cloud", "steam", "fog", "plume"),
        "name": "Toxic Puff Smoke VFX",
        "effect_type": "smoke_plume",
        "blend_mode": "alpha",
        "frame_count": 8,
        "fps": 12,
        "loop": False,
        "primary_color": "#84CC16",
        "secondary_color": "#D9F99D",
        "prompt": "stylized swirling billowing toxic lime-green and charcoal puff cloud isolated on clean dark matte backdrop",
    },
]


_VFX_COLOR_WORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("gold", "golden", "amber", "holy", "sun", "solar"), "#FDE68A", "golden"),
    (("white", "silver", "ivory", "holy"), "#F8FAFC", "white"),
    (("crimson", "red", "scarlet", "blood", "ruby"), "#EF4444", "crimson"),
    (("emerald", "green", "toxic", "lime", "acid", "poison", "venom"), "#22C55E", "emerald"),
    (("violet", "purple", "amethyst", "void", "shadow", "arcane"), "#A855F7", "violet"),
    (("orange", "flame", "fire", "ember", "lava"), "#F97316", "fiery orange"),
    (("cyan", "azure", "blue", "frost", "ice", "cold", "lightning"), "#38BDF8", "electric azure"),
)


def _extract_vfx_brief_colors(low: str) -> tuple[str | None, str | None, list[str]]:
    found: list[tuple[int, str, str]] = []
    for kws, hx, label in _VFX_COLOR_WORDS:
        best_pos = None
        for kw in kws:
            m = re.search(rf"\b{re.escape(kw)}\b", low)
            if m and (best_pos is None or m.start() < best_pos):
                best_pos = m.start()
        if best_pos is not None:
            found.append((best_pos, hx, label))
    found.sort(key=lambda x: x[0])
    p_hex = found[0][1] if found else None
    s_hex = found[1][1] if len(found) > 1 else None
    labels = [x[2] for x in found[:2]]
    return p_hex, s_hex, labels


def suggest_vfx_from_brief(brief: str) -> dict[str, Any]:
    text = str(brief or "").strip()
    low = text.lower()
    is_px = "pixel" in low or "16-bit" in low or "8-bit" in low
    generic_kw = {"hit", "impact", "burst", "loop"}
    chosen = None
    best_score = 0
    for rec in _VFX_RECIPES:
        score = 0
        for kw in rec["keywords"]:
            if re.search(rf"\b{re.escape(kw)}\b", low) or (len(kw) >= 4 and kw in low):
                score += 1 if kw in generic_kw else 3
        if score > best_score:
            best_score = score
            chosen = rec

    req_p, req_s, color_labels = _extract_vfx_brief_colors(low)
    color_phrase = " and ".join(color_labels) if color_labels else ""

    if chosen is not None:
        p_hex = req_p or chosen["primary_color"]
        s_hex = req_s or (p_hex if req_p and not req_s and chosen["secondary_color"] != "#FDE68A" else chosen["secondary_color"])
        if color_phrase:
            prompt_txt = f"{'crisp 16-bit pixel art, ' if is_px else ''}{text} ({color_phrase} energy {chosen['effect_type'].replace('_', ' ')}) fading cleanly to pure black"
        else:
            prompt_txt = f"{'crisp 16-bit pixel art, ' if is_px else ''}{chosen['prompt']}"
        return {
            "name": chosen["name"],
            "effect_type": chosen["effect_type"],
            "blend_mode": chosen["blend_mode"],
            "frame_count": chosen["frame_count"],
            "frame_size": 128 if is_px else 256,
            "fps": chosen["fps"],
            "loop": chosen["loop"],
            "pixel_crisp": is_px,
            "primary_color": p_hex,
            "secondary_color": s_hex,
            "prompt": prompt_txt,
        }

    short_label = " ".join(w.capitalize() for w in re.findall(r"[A-Za-z0-9]+", text)[:4]) or "Energy Effect"
    return {
        "name": f"{short_label} VFX",
        "effect_type": "aura_loop" if "loop" in low else "burst",
        "blend_mode": "alpha" if "smoke" in low or "dust" in low else "additive",
        "frame_count": 8,
        "frame_size": 128 if is_px else 256,
        "fps": 16,
        "loop": "loop" in low,
        "pixel_crisp": is_px,
        "primary_color": req_p or "#38BDF8",
        "secondary_color": req_s or "#FDE68A",
        "prompt": f"{'crisp 16-bit pixel art, ' if is_px else ''}{text or 'radiant glowing energy burst'}",
    }


# --- QA, Manifest, & CRUD ---

def _detect_vfx_frame_defects(arrays: list[np.ndarray]) -> dict[str, Any]:
    """Detect padded inner-box landscape paintings and multi-panel grid collages inside VFX frames."""
    has_inner_box = False
    has_collage_grid = False
    collage_components_max = 0
    for a in arrays:
        alpha = a[:, :, 3] > 24.0
        h, w = alpha.shape
        ys, xs = np.where(alpha)
        if ys.size >= 16:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            bw, bh = x1 - x0, y1 - y0
            if bw >= w * 0.45 and bh >= h * 0.45:
                sub = alpha[y0:y1, x0:x1]
                fill_ratio = float(sub.mean())
                top_cov = float(sub[0, :].mean())
                bot_cov = float(sub[-1, :].mean())
                left_cov = float(sub[:, 0].mean())
                right_cov = float(sub[:, -1].mean())
                if fill_ratio >= 0.86 and min(top_cov, bot_cov, left_cov, right_cov) >= 0.78:
                    has_inner_box = True

        labeled, count = ndimage.label(alpha)
        if count >= 4:
            areas = np.bincount(labeled.ravel())[1:]
            min_area = max(16, int(w * h * 0.005))
            sig = [i + 1 for i, ar in enumerate(areas) if ar >= min_area]
            collage_components_max = max(collage_components_max, len(sig))
            if len(sig) >= 4:
                sig_areas = np.array([areas[i - 1] for i in sig], dtype=np.float32)
                area_cv = float(np.std(sig_areas) / max(1e-4, np.mean(sig_areas)))
                slices = ndimage.find_objects(labeled)
                ys_c = []
                xs_c = []
                solidities = []
                for lbl_id in sig:
                    sl = slices[lbl_id - 1]
                    if sl is not None:
                        ys_c.append(0.5 * (sl[0].start + sl[0].stop))
                        xs_c.append(0.5 * (sl[1].start + sl[1].stop))
                        bw_c = max(1, int(sl[1].stop - sl[1].start))
                        bh_c = max(1, int(sl[0].stop - sl[0].start))
                        solidities.append(float(areas[lbl_id - 1]) / float(bw_c * bh_c))
                panel_min_area = max(24, int(w * h * 0.025))
                panel_count = sum(1 for a_sz in sig_areas if float(a_sz) >= panel_min_area)
                med_area = float(np.median(sig_areas)) if len(sig_areas) else 0.0
                max_over_med = float(sig_areas.max()) / max(1.0, med_area) if len(sig_areas) else 0.0
                med_solidity = float(np.median(np.array(solidities, dtype=np.float32))) if solidities else 0.0
                if (
                    area_cv < 0.65
                    and ys_c
                    and xs_c
                    and panel_count >= 4
                    and max_over_med <= 2.5
                    and med_solidity >= 0.45
                ):
                    y_bins = len({int(round(y / max(12.0, h * 0.22))) for y in ys_c})
                    x_bins = len({int(round(x / max(12.0, w * 0.22))) for x in xs_c})
                    if y_bins >= 2 and x_bins >= 2:
                        has_collage_grid = True
                        break
    return {
        "has_inner_box": has_inner_box,
        "has_collage_grid": has_collage_grid,
        "collage_components_max": collage_components_max,
    }


def run_vfx_kit_qa(kit_dir: Path, kit: dict[str, Any]) -> dict[str, Any]:
    """Verify non-empty frames, kinematics shape evolution, clean borders, collage/box framing, and loop continuity."""
    flags: list[str] = []
    score = 100
    arrays: list[np.ndarray] = []

    for rel in kit.get("frame_files", []):
        fp = (kit_dir / rel).resolve()
        if not fp.is_file():
            flags.append("missing_frame")
            score -= 50
            continue
        with Image.open(fp) as im:
            arrays.append(np.asarray(im.convert("RGBA"), dtype=np.float32))

    motion_delta = 0.0
    shape_evolution_delta = 0.0
    loop_seam_delta = 0.0
    peak_fg = 0.0
    tail_fg = 0.0
    clipped_frames = 0
    defect_info = {"has_inner_box": False, "has_collage_grid": False, "collage_components_max": 0}

    if arrays:
        fgs = [float((a[:, :, 3] > 18.0).mean()) * 100.0 for a in arrays]
        peak_fg = max(fgs)
        tail_fg = fgs[-1]
        if any(fg < 0.35 for fg in fgs[:-1]):
            flags.append("empty_vfx_frame")
            score -= 25

        deltas = [float(np.abs(arrays[i][:, :, 3] - arrays[i - 1][:, :, 3]).mean()) for i in range(1, len(arrays))]
        motion_delta = round(sum(deltas) / max(1, len(deltas)), 2) if deltas else 0.0
        shape_evolution_delta = compute_shape_evolution_delta(arrays)
        if len(arrays) > 1 and motion_delta < 0.8:
            flags.append("frozen_vfx_flipbook")
            score -= 35
        elif len(arrays) > 1 and shape_evolution_delta < 3.5:
            flags.append("weak_vfx_shape_evolution")
            score -= 15

        defect_info = _detect_vfx_frame_defects(arrays)
        if defect_info["has_inner_box"]:
            flags.append("vfx_inner_box_frame")
            score -= 25
        if defect_info["has_collage_grid"]:
            flags.append("vfx_multi_grid_collage")
            score -= 25

        for a in arrays:
            alpha = a[:, :, 3]
            if (alpha[0, :] > 24).any() or (alpha[-1, :] > 24).any() or (alpha[:, 0] > 24).any() or (alpha[:, -1] > 24).any():
                clipped_frames += 1
        if clipped_frames > 0:
            flags.append("vfx_edge_clipped")
            score -= 20

        if kit.get("loop", False) and len(arrays) > 1:
            loop_seam_delta = round(float(np.abs(arrays[0][:, :, 3] - arrays[-1][:, :, 3]).mean()), 2)
            if loop_seam_delta > 28.0:
                flags.append("high_loop_seam")
                score -= 20
        elif not kit.get("loop", False) and peak_fg > 0 and (tail_fg > peak_fg * 0.55):
            flags.append("abrupt_end_frame")
            score -= 15

    score = max(0, min(100, score))
    grade = "A" if score >= 90 else ("B" if score >= 75 else ("C" if score >= 60 else "D"))
    kit["qa_summary"] = {
        "checked_at": _now_iso(),
        "score": score,
        "grade": grade,
        "frames_checked": len(arrays),
        "motion_delta": motion_delta,
        "shape_evolution_delta": shape_evolution_delta,
        "loop_seam_delta": loop_seam_delta,
        "peak_fg_pct": round(peak_fg, 2),
        "tail_fg_pct": round(tail_fg, 2),
        "clipped_frames": clipped_frames,
        "collage_components_max": defect_info["collage_components_max"],
        "flags": flags,
        "human_review_required": True,
    }
    return kit


def write_vfx_manifest(kit_dir: Path, kit: dict[str, Any]) -> Path:
    manifest = {
        "schema_version": 1,
        "kit_id": kit["id"],
        "name": kit["name"],
        "project_id": kit.get("project_id"),
        "effect_type": kit["effect_type"],
        "blend_mode": kit["blend_mode"],
        "generation_mode": kit.get("generation_mode") or "fast_kinematics",
        "frame_source": kit.get("frame_source") or "procedural_kinematics",
        "frame_count": kit["frame_count"],
        "frame_size": kit["frame_size"],
        "atlas_layout": kit.get("atlas_layout") or "strip",
        "cols": kit["cols"],
        "rows": kit["rows"],
        "fps": kit["fps"],
        "loop": kit["loop"],
        "pixel_crisp": kit["pixel_crisp"],
        "sheet_file": kit["sheet_file"],
        "gif_file": kit["gif_file"],
        "frame_files": kit["frame_files"],
        "review_state": kit["review_state"],
        "qa_summary": kit.get("qa_summary"),
        "generated_at": kit.get("updated_at"),
    }
    mpath = kit_dir / "vfx_manifest.json"
    _write_json_atomic(mpath, manifest)
    return mpath


def _hydrate_vfx_kit(vfx_root: Path, data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    out.setdefault("generation_mode", "fast_kinematics")
    out.setdefault("frame_source", "procedural_kinematics")
    kid = out["id"]
    out["sheet_url"] = f"/api/vfx_kits/{kid}/assets/{out['sheet_file']}" if out.get("sheet_file") else ""
    out["gif_url"] = f"/api/vfx_kits/{kid}/assets/{out['gif_file']}" if out.get("gif_file") else ""
    out["frame_urls"] = [f"/api/vfx_kits/{kid}/assets/{rel}" for rel in out.get("frame_files", [])]
    return out


def create_vfx_kit(
    vfx_root: Path,
    *,
    name: str,
    kit_id: str | None = None,
    description: str = "",
    project_id: str = "",
    effect_type: str = "burst",
    blend_mode: str = "additive",
    generation_mode: str = "auto",
    frame_count: int = 8,
    frame_size: int = 256,
    fps: int = 16,
    loop: bool = False,
    pixel_crisp: bool = False,
    atlas_layout: str = "strip",
    primary_color: str = "#38BDF8",
    secondary_color: str = "#FDE68A",
    prompt: str = "",
    generate_gpu: bool = True,
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("VFX kit name is required")
    eff = str(effect_type or "burst").strip().lower()
    if eff not in ALLOWED_EFFECT_TYPES:
        raise ValueError(f"Unsupported effect_type {eff!r}; allowed: {sorted(ALLOWED_EFFECT_TYPES)}")
    blend = str(blend_mode or "additive").strip().lower()
    if blend not in ALLOWED_BLEND_MODES:
        raise ValueError(f"Unsupported blend_mode {blend!r}; allowed: {sorted(ALLOWED_BLEND_MODES)}")
    fc = int(frame_count)
    if fc not in ALLOWED_FRAME_COUNTS:
        raise ValueError(f"Unsupported frame_count {fc!r}; allowed: {sorted(ALLOWED_FRAME_COUNTS)}")
    gmode_in = str(generation_mode or "auto").strip().lower()
    if gmode_in == "auto":
        gmode = "fast_kinematics" if (bool(pixel_crisp) or not generate_gpu) else "gpu_video"
    elif gmode_in in ALLOWED_GENERATION_MODES:
        gmode = gmode_in
    else:
        raise ValueError(f"Unsupported generation_mode {gmode_in!r}; allowed: {sorted(ALLOWED_GENERATION_MODES)}")
    fsz = int(frame_size)
    if fsz not in ALLOWED_FRAME_SIZES:
        raise ValueError(f"Unsupported frame_size {fsz!r}; allowed: {sorted(ALLOWED_FRAME_SIZES)}")
    alayout = str(atlas_layout or "strip").strip().lower()
    if alayout not in ALLOWED_ATLAS_LAYOUTS:
        raise ValueError(f"Unsupported atlas_layout {atlas_layout!r}; allowed: {sorted(ALLOWED_ATLAS_LAYOUTS)}")
    fps_val = max(4, min(60, int(fps)))

    vfx_root.mkdir(parents=True, exist_ok=True)
    if kit_id is not None and str(kit_id).strip():
        kid = validate_safe_id(kit_id, "kit_id")
        kdir = safe_vfx_dir(vfx_root, kid)
        if (kdir / "vfx_kit.json").exists():
            raise FileExistsError(f"VFX kit already exists: {kid}")
    else:
        base_slug = sanitize_slug(clean_name)
        kid = base_slug
        suffix = 2
        while (safe_vfx_dir(vfx_root, kid) / "vfx_kit.json").exists():
            kid = f"{base_slug}_{suffix}"
            suffix += 1
        kdir = safe_vfx_dir(vfx_root, kid)

    (kdir / "assets" / "frames").mkdir(parents=True, exist_ok=True)
    hero_rgba = render_procedural_vfx_hero(
        effect_type=eff,
        primary_color=primary_color,
        secondary_color=secondary_color,
        size=fsz,
        pixel_crisp=bool(pixel_crisp),
    )
    hero_rgba.save(kdir / "assets" / "hero_vfx.png", "PNG")

    synth = synthesize_vfx_flipbook(
        hero_rgba,
        kdir,
        effect_type=eff,
        frame_count=fc,
        frame_size=fsz,
        fps=fps_val,
        loop=bool(loop),
        blend_mode=blend,
        pixel_crisp=bool(pixel_crisp),
        primary_color=primary_color,
        secondary_color=secondary_color,
        atlas_layout=alayout,
    )

    now = _now_iso()
    kit_data: dict[str, Any] = {
        "schema_version": 1,
        "id": kid,
        "name": clean_name,
        "description": str(description or "").strip(),
        "project_id": str(project_id or "").strip() or None,
        "effect_type": eff,
        "blend_mode": blend,
        "generation_mode": gmode,
        "frame_source": "procedural_kinematics",
        "frame_count": fc,
        "frame_size": fsz,
        "atlas_layout": alayout,
        "cols": synth["cols"],
        "rows": synth["rows"],
        "fps": fps_val,
        "loop": bool(loop),
        "pixel_crisp": bool(pixel_crisp),
        "primary_color": str(primary_color or "#38BDF8").strip(),
        "secondary_color": str(secondary_color or "#FDE68A").strip(),
        "prompt": str(prompt or f"radiant {eff} energy VFX sprite").strip(),
        "status": "queued" if generate_gpu else "ready",
        "sheet_file": synth["sheet_rel"],
        "gif_file": synth["gif_rel"],
        "frame_files": synth["frame_rels"],
        "review_state": "pending",
        "review_note": "",
        "review_updated_by": None,
        "review_updated_at": None,
        "approval_source": None,
        "agent_recommendation": None,
        "qa_summary": None,
        "gpu_timings": None,
        "created_at": now,
        "updated_at": now,
    }
    if not generate_gpu:
        run_vfx_kit_qa(kdir, kit_data)
    _write_json_atomic(kdir / "vfx_kit.json", kit_data)
    write_vfx_manifest(kdir, kit_data)
    return _hydrate_vfx_kit(vfx_root, kit_data)


def get_vfx_kit(vfx_root: Path, kit_id: str) -> dict[str, Any] | None:
    kdir = safe_vfx_dir(vfx_root, kit_id)
    kfile = kdir / "vfx_kit.json"
    if not kfile.is_file():
        return None
    data = json.loads(kfile.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or kit_id)
    return _hydrate_vfx_kit(vfx_root, data)


def list_vfx_kits(vfx_root: Path, project_id: str = "") -> list[dict[str, Any]]:
    if not vfx_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for kdir in vfx_root.iterdir():
        if not kdir.is_dir():
            continue
        kfile = kdir / "vfx_kit.json"
        if not kfile.is_file():
            continue
        try:
            data = json.loads(kfile.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if project_id and str(data.get("project_id") or "") != project_id:
                continue
            data["id"] = str(data.get("id") or kdir.name)
            out.append(_hydrate_vfx_kit(vfx_root, data))
        except Exception:
            continue
    out.sort(key=lambda item: (str(item.get("updated_at") or ""), str(item.get("id") or "")), reverse=True)
    return out


def save_vfx_kit_raw(vfx_root: Path, kit_data: dict[str, Any]) -> dict[str, Any]:
    kdir = safe_vfx_dir(vfx_root, kit_data["id"])
    clean = {k: v for k, v in kit_data.items() if k not in ("sheet_url", "gif_url", "frame_urls")}
    clean["updated_at"] = _now_iso()
    _write_json_atomic(kdir / "vfx_kit.json", clean)
    write_vfx_manifest(kdir, clean)
    return _hydrate_vfx_kit(vfx_root, clean)


def update_vfx_kit_review(
    vfx_root: Path,
    kit_id: str,
    *,
    state: str,
    note: str = "",
    updated_by: str = "user",
) -> dict[str, Any]:
    existing = get_vfx_kit(vfx_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown VFX kit: {kit_id}")
    st = str(state or "").strip().lower()
    if st not in VALID_REVIEW_STATES:
        raise ValueError(f"Invalid review state: {state!r}")
    actor = str(updated_by or "user").strip()[:48]
    existing["review_state"] = st
    existing["review_note"] = str(note or "").strip()
    existing["review_updated_by"] = actor
    existing["review_updated_at"] = _now_iso()
    existing["approval_source"] = "human" if actor in ("user", "human") else "agent"
    return save_vfx_kit_raw(vfx_root, existing)


def update_vfx_kit_recommendation(
    vfx_root: Path,
    kit_id: str,
    *,
    state: str,
    note: str = "",
    updated_by: str = "mcp_agent",
) -> dict[str, Any]:
    existing = get_vfx_kit(vfx_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown VFX kit: {kit_id}")
    st = str(state or "").strip().lower()
    if st not in VALID_RECOMMEND_STATES:
        raise ValueError(f"Invalid recommendation state: {state!r}")
    existing["agent_recommendation"] = {
        "state": st,
        "note": str(note or "").strip(),
        "updated_by": str(updated_by or "mcp_agent").strip()[:48],
        "updated_at": _now_iso(),
    }
    return save_vfx_kit_raw(vfx_root, existing)
