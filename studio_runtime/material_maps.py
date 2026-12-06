"""Slice 15 — 2D Lighting & Material Maps (Normal, Height, Emissive, Roughness + Live Point-Light Preview)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from studio_runtime import export_formats, refinement
except ImportError:
    import export_formats  # type: ignore[no-redef]
    import refinement  # type: ignore[no-redef]

SUPPORTED_ENGINES = ("godot4", "unity", "generic")
ALLOWED_EMISSIVE_MODES = ("auto_glow", "luminance", "saturation_bright", "color_key", "off")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$")

SCHARR_X = np.array([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=np.float32) / 32.0
SCHARR_Y = np.array([[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]], dtype=np.float32) / 32.0

DEFAULT_MATERIAL_PARAMS: dict[str, Any] = {
    "normal_strength": 2.5,
    "bevel_weight": 0.55,
    "bevel_radius": 14.0,
    "detail_scale": 0.65,
    "invert_y": False,
    "inpaint_ink_lines": True,
    "pixel_bevel": False,
    "tile_mode": None,
    "emissive_mode": "auto_glow",
    "emissive_threshold": 0.72,
    "emissive_saturation_min": 0.38,
    "emissive_color_hex": "",
    "emissive_tolerance": 0.22,
    "emissive_boost": 1.35,
    "roughness_base": 0.58,
    "roughness_contrast": 0.45,
}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def _save_png_atomic(im: Image.Image, path: Path) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_save_png(im, path)


def _encode_png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_slug(text: str, fallback: str = "material_asset") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text or "").strip().lower()).strip("_-")
    return cleaned[:56] if cleaned else fallback


def _parse_hex_rgb01(hex_str: Any, fallback: tuple[float, float, float] = (1.0, 0.9, 0.7)) -> tuple[float, float, float]:
    s = str(hex_str or "").strip()
    if not HEX_COLOR_RE.match(s):
        return fallback
    return (int(s[1:3], 16) / 255.0, int(s[3:5], 16) / 255.0, int(s[5:7], 16) / 255.0)


def normalize_material_params(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    out = dict(DEFAULT_MATERIAL_PARAMS)
    if not raw or not isinstance(raw, dict):
        return out

    alias_map = {
        "normal_strength": ("normal_strength", "normalStrength"),
        "bevel_weight": ("bevel_weight", "bevelWeight"),
        "bevel_radius": ("bevel_radius", "bevelRadius"),
        "detail_scale": ("detail_scale", "detailScale"),
        "invert_y": ("invert_y", "invertY"),
        "inpaint_ink_lines": ("inpaint_ink_lines", "inpaintInkLines"),
        "pixel_bevel": ("pixel_bevel", "pixelBevel"),
        "tile_mode": ("tile_mode", "tileMode"),
        "emissive_mode": ("emissive_mode", "emissiveMode"),
        "emissive_threshold": ("emissive_threshold", "emissiveThreshold"),
        "emissive_saturation_min": ("emissive_saturation_min", "emissiveSaturationMin"),
        "emissive_color_hex": ("emissive_color_hex", "emissiveColorHex"),
        "emissive_tolerance": ("emissive_tolerance", "emissiveTolerance"),
        "emissive_boost": ("emissive_boost", "emissiveBoost"),
        "roughness_base": ("roughness_base", "roughnessBase"),
        "roughness_contrast": ("roughness_contrast", "roughnessContrast"),
    }
    parsed: dict[str, Any] = {}
    for canonical, aliases in alias_map.items():
        for a in aliases:
            if a in raw:
                parsed[canonical] = raw[a]
                break

    if "normal_strength" in parsed and parsed["normal_strength"] is not None:
        out["normal_strength"] = round(max(0.2, min(8.0, float(parsed["normal_strength"]))), 3)
    if "bevel_weight" in parsed and parsed["bevel_weight"] is not None:
        out["bevel_weight"] = round(max(0.0, min(1.0, float(parsed["bevel_weight"]))), 3)
    if "bevel_radius" in parsed and parsed["bevel_radius"] is not None:
        out["bevel_radius"] = round(max(2.0, min(48.0, float(parsed["bevel_radius"]))), 2)
    if "detail_scale" in parsed and parsed["detail_scale"] is not None:
        out["detail_scale"] = round(max(0.0, min(2.0, float(parsed["detail_scale"]))), 3)
    if "invert_y" in parsed and parsed["invert_y"] is not None:
        out["invert_y"] = bool(parsed["invert_y"])
    if "inpaint_ink_lines" in parsed and parsed["inpaint_ink_lines"] is not None:
        out["inpaint_ink_lines"] = bool(parsed["inpaint_ink_lines"])
    if "pixel_bevel" in parsed and parsed["pixel_bevel"] is not None:
        out["pixel_bevel"] = bool(parsed["pixel_bevel"])
    if "tile_mode" in parsed and parsed["tile_mode"] is not None:
        out["tile_mode"] = bool(parsed["tile_mode"])
    if "emissive_mode" in parsed and parsed["emissive_mode"] is not None:
        mode = str(parsed["emissive_mode"]).strip().lower()
        if mode not in ALLOWED_EMISSIVE_MODES:
            raise ValueError(f"Unsupported emissive_mode {mode!r}; allowed: {ALLOWED_EMISSIVE_MODES}")
        out["emissive_mode"] = mode
    if "emissive_threshold" in parsed and parsed["emissive_threshold"] is not None:
        out["emissive_threshold"] = round(max(0.2, min(0.98, float(parsed["emissive_threshold"]))), 3)
    if "emissive_saturation_min" in parsed and parsed["emissive_saturation_min"] is not None:
        out["emissive_saturation_min"] = round(max(0.0, min(1.0, float(parsed["emissive_saturation_min"]))), 3)
    if "emissive_color_hex" in parsed and parsed["emissive_color_hex"] is not None:
        hx = str(parsed["emissive_color_hex"] or "").strip()
        out["emissive_color_hex"] = hx if HEX_COLOR_RE.match(hx) else ""
    if "emissive_tolerance" in parsed and parsed["emissive_tolerance"] is not None:
        out["emissive_tolerance"] = round(max(0.05, min(0.65, float(parsed["emissive_tolerance"]))), 3)
    if "emissive_boost" in parsed and parsed["emissive_boost"] is not None:
        out["emissive_boost"] = round(max(0.2, min(3.0, float(parsed["emissive_boost"]))), 3)
    if "roughness_base" in parsed and parsed["roughness_base"] is not None:
        out["roughness_base"] = round(max(0.05, min(0.95, float(parsed["roughness_base"]))), 3)
    if "roughness_contrast" in parsed and parsed["roughness_contrast"] is not None:
        out["roughness_contrast"] = round(max(0.0, min(1.5, float(parsed["roughness_contrast"]))), 3)
    return out


def _rgb_to_hsv_vec(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized saturation S and value V in [0, 1] from HxWx3 float32 RGB."""
    cmax = np.max(rgb, axis=2)
    cmin = np.min(rgb, axis=2)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return (sat.astype(np.float32), cmax.astype(np.float32))


def _inpaint_dark_ink_lines(
    luma: np.ndarray,
    fg_mask: np.ndarray,
    *,
    bg_nn_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace interior dark ink line strokes (< 0.16 luma + black-hat peak) from nearest fill pixel without outer silhouette trench."""
    if not np.any(fg_mask):
        return luma, np.zeros_like(fg_mask, dtype=bool)
    if np.all(fg_mask):
        padded_luma = luma
    else:
        if bg_nn_idx is None:
            _, bg_nn_idx = ndimage.distance_transform_edt(~fg_mask, return_indices=True)
        padded_luma = np.where(fg_mask, luma, luma[bg_nn_idx[0], bg_nn_idx[1]])
    k = max(3, min(11, int(round(min(luma.shape[:2]) / 96.0)) | 1))
    closed = ndimage.grey_closing(padded_luma, size=(k, k), mode="nearest")
    blackhat = closed - luma
    ink_mask = fg_mask & (luma < 0.16) & (blackhat > 0.12)
    non_ink_fg = fg_mask & ~ink_mask
    if not np.any(ink_mask) or not np.any(non_ink_fg):
        return luma, np.zeros_like(fg_mask, dtype=bool)
    _, nn_idx = ndimage.distance_transform_edt(~non_ink_fg, return_indices=True)
    clean_luma = luma.copy()
    clean_luma[ink_mask] = luma[nn_idx[0], nn_idx[1]][ink_mask]
    return clean_luma, ink_mask


def flip_normal_map_horizontal(normal_im: Image.Image) -> Image.Image:
    """Flip tangent-space normal map left-to-right and invert X channel (R_new = 255 - R)."""
    flipped = normal_im.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    arr = np.asarray(flipped, dtype=np.uint8).copy()
    # Keep exact neutral transparent normal [128, 128, 255] untouched while inverting tangent X
    neutral = (arr[:, :, 0] == 128) & (arr[:, :, 1] == 128) & (arr[:, :, 2] >= 254)
    inv_r = (255 - arr[:, :, 0].astype(np.int16)).clip(0, 255).astype(np.uint8)
    arr[:, :, 0] = np.where(neutral, 128, inv_r)
    return Image.fromarray(arr, "RGB")


def _height_to_normal_map(
    height: np.ndarray,
    fg_mask: np.ndarray,
    *,
    is_tile: bool,
    cfg: dict[str, Any],
    luma_detail_src: np.ndarray | None = None,
) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    conv_mode = "wrap" if is_tile else "nearest"
    dh_dx = ndimage.correlate(height, SCHARR_X, mode=conv_mode)
    dh_dy = ndimage.correlate(height, SCHARR_Y, mode=conv_mode)
    if luma_detail_src is not None and float(cfg["detail_scale"]) > 0.0:
        luma_soft = ndimage.gaussian_filter(luma_detail_src, sigma=0.75, mode=conv_mode)
        dl_dx = ndimage.correlate(luma_soft, SCHARR_X, mode=conv_mode)
        dl_dy = ndimage.correlate(luma_soft, SCHARR_Y, mode=conv_mode)
        if not is_tile:
            dl_dx = np.where(fg_mask, dl_dx, 0.0)
            dl_dy = np.where(fg_mask, dl_dy, 0.0)
        dscale = float(cfg["detail_scale"]) * 0.45
        dh_dx = dh_dx + dscale * dl_dx
        dh_dy = dh_dy + dscale * dl_dy

    if bool(cfg.get("pixel_bevel", False)):
        # Crisp step-quantized pixel normals (discrete octant directional steps)
        mag = np.hypot(dh_dx, dh_dy)
        ang = np.round(np.arctan2(dh_dy, dh_dx) / (np.pi / 4.0)) * (np.pi / 4.0)
        quant_mag = np.where(mag > 0.035, np.clip(np.round(mag * 4.0) / 4.0, 0.15, 1.0), 0.0)
        dh_dx = np.cos(ang) * quant_mag
        dh_dy = np.sin(ang) * quant_mag

    strength = float(cfg["normal_strength"]) * 3.2
    nx = -dh_dx * strength
    ny = (-dh_dy if cfg["invert_y"] else dh_dy) * strength
    nz = np.ones_like(nx, dtype=np.float32)
    norm_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx = nx / np.maximum(norm_len, 1e-6)
    ny = ny / np.maximum(norm_len, 1e-6)
    nz = nz / np.maximum(norm_len, 1e-6)

    if not is_tile:
        nx = np.where(fg_mask, nx, 0.0)
        ny = np.where(fg_mask, ny, 0.0)
        nz = np.where(fg_mask, nz, 1.0)

    norm_rgb = np.stack([
        np.clip(np.rint((nx * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.rint((ny * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.rint((nz * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=2).astype(np.uint8)
    return Image.fromarray(norm_rgb, "RGB"), norm_rgb, nx, ny, nz, dh_dx, dh_dy


def compute_material_maps(
    image: Image.Image,
    *,
    params: dict[str, Any] | None = None,
    target_kind: str = "",
) -> tuple[dict[str, Image.Image], dict[str, Any]]:
    """Compute Normal, Height, Emissive, and Roughness 2D material maps plus QA metrics."""
    cfg = normalize_material_params(params)
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(np.float32)

    fg_mask = alpha > 0.04
    trans_ratio = float(1.0 - np.mean(fg_mask))
    is_tile = bool(cfg["tile_mode"]) if cfg["tile_mode"] is not None else (trans_ratio < 0.02)
    conv_mode = "wrap" if is_tile else "nearest"

    ink_mask = np.zeros_like(fg_mask, dtype=bool)
    luma_clean = luma
    bg_nn_idx: np.ndarray | None = None
    if np.any(fg_mask) and np.any(~fg_mask):
        _, bg_nn_idx = ndimage.distance_transform_edt(~fg_mask, return_indices=True)
    if bool(cfg.get("inpaint_ink_lines", True)):
        luma_clean, ink_mask = _inpaint_dark_ink_lines(luma, fg_mask, bg_nn_idx=bg_nn_idx)

    # 1. Height map
    bevel_r = float(cfg["bevel_radius"])
    bevel_w = float(cfg["bevel_weight"])
    filled_luma = luma_clean
    if is_tile or not np.any(~fg_mask):
        low_luma = ndimage.gaussian_filter(luma_clean, sigma=5.0, mode=conv_mode)
        mid_luma = ndimage.gaussian_filter(luma_clean, sigma=1.8, mode=conv_mode)
        height = np.clip(0.45 * luma_clean + 0.35 * mid_luma + 0.20 * low_luma, 0.0, 1.0)
    else:
        dist = ndimage.distance_transform_edt(fg_mask).astype(np.float32)
        t = np.clip(dist / max(2.0, bevel_r), 0.0, 1.0)
        dome = np.sqrt(np.clip(t * (2.0 - t), 0.0, 1.0)).astype(np.float32)
        dome = np.where(fg_mask, dome, 0.0)
        if bool(cfg.get("pixel_bevel", False)):
            dome_smooth = np.round(dome * 4.0) / 4.0
        else:
            dome_smooth = ndimage.gaussian_filter(dome, sigma=1.1, mode="nearest")
            dome_smooth = np.where(fg_mask, dome_smooth, 0.0)

        if np.any(fg_mask) and np.any(~fg_mask):
            if bg_nn_idx is None:
                _, bg_nn_idx = ndimage.distance_transform_edt(~fg_mask, return_indices=True)
            filled_luma = luma_clean[bg_nn_idx[0], bg_nn_idx[1]]
        else:
            filled_luma = luma_clean
        mid_luma = ndimage.gaussian_filter(filled_luma, sigma=2.0, mode="nearest")
        relief = np.where(fg_mask, 0.55 * mid_luma + 0.45 * filled_luma, 0.0)
        height = np.where(fg_mask, np.clip(bevel_w * dome_smooth + (1.0 - bevel_w) * relief, 0.0, 1.0), 0.0)

    # 2. Normal map (OpenGL +X right, +Y up, +Z out unless invert_y=True)
    luma_detail_src = luma_clean if is_tile else filled_luma
    normal_img, norm_rgb, nx, ny, nz, dh_dx, dh_dy = _height_to_normal_map(
        height, fg_mask, is_tile=is_tile, cfg=cfg, luma_detail_src=luma_detail_src
    )

    h_u8 = np.clip(np.rint(height * 255.0), 0, 255).astype(np.uint8)
    height_img = Image.fromarray(np.stack([h_u8, h_u8, h_u8], axis=2), "RGB")

    # 3. Emissive mask (local background prominence eliminates sunlit tile false positives!)
    sat, val = _rgb_to_hsv_vec(rgb)
    emode = str(cfg["emissive_mode"])
    ethresh = float(cfg["emissive_threshold"])
    esat = float(cfg["emissive_saturation_min"])
    eboost = float(cfg["emissive_boost"])

    if emode == "off":
        e_strength = np.zeros_like(val)
    elif emode == "luminance":
        e_strength = np.clip((luma - ethresh) / max(0.05, 1.0 - ethresh), 0.0, 1.0)
    elif emode == "saturation_bright":
        s_gate = np.clip((sat - esat) / max(0.08, 1.0 - esat), 0.0, 1.0)
        v_gate = np.clip((val - (ethresh - 0.12)) / max(0.08, 1.12 - ethresh), 0.0, 1.0)
        e_strength = s_gate * v_gate
    elif emode == "color_key" and cfg["emissive_color_hex"]:
        tr, tg, tb = _parse_hex_rgb01(cfg["emissive_color_hex"])
        cdist = np.sqrt((rgb[:, :, 0] - tr) ** 2 + (rgb[:, :, 1] - tg) ** 2 + (rgb[:, :, 2] - tb) ** 2) / 1.73205
        tol = float(cfg["emissive_tolerance"])
        e_strength = np.clip(1.0 - (cdist / max(0.03, tol)), 0.0, 1.0)
    else:  # auto_glow with multi-scale prominence + connected solid-core preservation for large orbs
        fg_f = fg_mask.astype(np.float32) if not is_tile else np.ones_like(val, dtype=np.float32)
        bg_num_s = ndimage.gaussian_filter(val * fg_f, sigma=16.0, mode=conv_mode)
        bg_den_s = ndimage.gaussian_filter(fg_f, sigma=16.0, mode=conv_mode)
        local_bg_s = np.where(fg_f > 0.5, bg_num_s / np.maximum(bg_den_s, 1e-4), val)
        big_sigma = max(36.0, min(val.shape[0], val.shape[1]) * 0.25)
        bg_num_l = ndimage.gaussian_filter(val * fg_f, sigma=big_sigma, mode=conv_mode)
        bg_den_l = ndimage.gaussian_filter(fg_f, sigma=big_sigma, mode=conv_mode)
        local_bg_l = np.where(fg_f > 0.5, bg_num_l / np.maximum(bg_den_l, 1e-4), val)
        prominence = np.maximum(val - local_bg_s, val - local_bg_l)
        vivid = (val >= ethresh) & ((sat >= esat) | (val >= 0.93)) & (prominence > 0.16)
        v_score = np.clip((val - (ethresh - 0.08)) / max(0.08, 1.08 - ethresh), 0.0, 1.0)
        s_score = np.where(val >= 0.93, 1.0, np.clip((sat - (esat - 0.08)) / max(0.1, 1.08 - esat), 0.0, 1.0))
        p_score = np.clip((prominence - 0.10) / 0.24, 0.0, 1.0)
        e_strength = np.where(vivid, v_score * (0.45 + 0.55 * s_score) * p_score, 0.0)

        if not is_tile and np.any(fg_mask):
            # Preserve solid white-hot/glowing interiors on standalone VFX/orb sprites or enclosed bright cores
            enclosed = ndimage.binary_fill_holes(vivid) & fg_mask & (val >= ethresh)
            fg_count = max(1, int(fg_mask.sum()))
            sat_glow = fg_mask & (val >= ethresh) & (sat >= esat)
            standalone_orb = (
                (float(sat_glow.sum()) / float(fg_count) >= 0.20)
                and (val >= ethresh).any()
            )
            if standalone_orb:
                orb_mask = fg_mask & (val >= ethresh) & ((sat >= esat * 0.7) | (luma >= 0.88))
            else:
                orb_mask = enclosed
            extra = orb_mask & (e_strength < v_score * 0.75)
            if np.any(extra):
                e_strength = np.where(extra, v_score * 0.85, e_strength)

        e_strength = ndimage.gaussian_filter(e_strength.astype(np.float32), sigma=0.9, mode=conv_mode)

    if not is_tile:
        e_strength = e_strength * alpha
    e_rgb = np.clip(rgb * (e_strength[:, :, None] * eboost), 0.0, 1.0)
    emissive_img = Image.fromarray(np.clip(np.rint(e_rgb * 255.0), 0, 255).astype(np.uint8), "RGB")

    # 4. Roughness map weighted predominantly by local micro-texture contrast rather than raw albedo brightness
    micro_hf = np.abs(luma_clean - ndimage.gaussian_filter(luma_clean, sigma=1.6, mode=conv_mode))
    micro_tex = ndimage.gaussian_filter(micro_hf, sigma=2.2, mode=conv_mode)
    slope_mag = np.sqrt(dh_dx * dh_dx + dh_dy * dh_dy)
    local_detail = 0.72 * micro_tex + 0.28 * ndimage.gaussian_filter(slope_mag, sigma=1.2, mode=conv_mode)
    if float(np.max(local_detail)) > 1e-6:
        local_detail = local_detail / float(np.max(local_detail))
    rough = float(cfg["roughness_base"]) + float(cfg["roughness_contrast"]) * (0.78 * (local_detail - 0.35) - 0.15 * (luma_clean - 0.5))
    rough = np.clip(rough, 0.04, 0.98)
    if not is_tile:
        rough = np.where(fg_mask, rough, 0.85)
    r_u8 = np.clip(np.rint(rough * 255.0), 0, 255).astype(np.uint8)
    roughness_img = Image.fromarray(np.stack([r_u8, r_u8, r_u8], axis=2), "RGB")

    # QA metrics
    fg_nvec = np.stack([nx, ny, nz], axis=2)
    if np.any(fg_mask):
        mags = np.linalg.norm(fg_nvec[fg_mask], axis=1)
        unit_err = float(np.max(np.abs(mags - 1.0)))
        mean_nz = float(np.mean(nz[fg_mask]))
        emissive_pct = float(100.0 * np.mean(np.max(e_rgb, axis=2)[fg_mask] > 0.08))
    else:
        unit_err = 0.0
        mean_nz = 1.0
        emissive_pct = 0.0

    seam_delta = 0.0
    if is_tile and height.shape[0] > 2 and height.shape[1] > 2:
        lr = float(np.mean(np.abs(norm_rgb[:, 0, :].astype(np.float32) - norm_rgb[:, -1, :].astype(np.float32))))
        tb = float(np.mean(np.abs(norm_rgb[0, :, :].astype(np.float32) - norm_rgb[-1, :, :].astype(np.float32))))
        seam_delta = round(max(lr, tb) / 255.0, 4)

    qa_warnings: list[str] = []
    if emissive_pct > 20.0 and str(target_kind).lower() != "vfx_kit":
        qa_warnings.append("excessive_emissive_coverage")

    metrics = {
        "width": rgba.width,
        "height": rgba.height,
        "tile_mode": is_tile,
        "y_convention": "directx_-y" if cfg["invert_y"] else "opengl_+y",
        "ink_lines_inpainted_px": int(np.sum(ink_mask)),
        "mean_normal_z": round(mean_nz, 4),
        "normal_unit_error_max": round(unit_err, 5),
        "emissive_coverage_pct": round(emissive_pct, 2),
        "tile_seam_delta": seam_delta,
        "transparent_ratio": round(trans_ratio, 4),
        "qa_warnings": qa_warnings,
        "params": cfg,
    }
    return (
        {
            "normal": normal_img,
            "height": height_img,
            "emissive": emissive_img,
            "roughness": roughness_img,
        },
        metrics,
    )


def render_lit_preview(
    albedo: Image.Image,
    normal: Image.Image,
    emissive: Image.Image,
    roughness: Image.Image | None = None,
    *,
    lights: list[dict[str, Any]] | None = None,
    ambient_color: str = "#26334D",
    ambient_intensity: float = 0.28,
    specular_strength: float = 0.48,
    emissive_strength: float = 1.25,
    invert_y: bool = False,
) -> Image.Image:
    """Render vectorized 2D Blinn-Phong point-light shading over sprite/tile material maps."""
    alb = albedo.convert("RGBA")
    w, h = alb.size
    a_arr = np.asarray(alb, dtype=np.float32) / 255.0
    alb_rgb = a_arr[:, :, :3]
    alpha = a_arr[:, :, 3]

    norm_im = normal.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    n_arr = (np.asarray(norm_im, dtype=np.float32) / 255.0) * 2.0 - 1.0
    if invert_y:
        n_arr[:, :, 1] = -n_arr[:, :, 1]
    n_len = np.sqrt(np.sum(n_arr * n_arr, axis=2, keepdims=True))
    n_vec = n_arr / np.maximum(n_len, 1e-6)

    em_im = emissive.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    em_arr = np.asarray(em_im, dtype=np.float32) / 255.0

    if roughness is not None:
        r_im = roughness.convert("L").resize((w, h), Image.Resampling.BILINEAR)
        r_arr = np.clip(np.asarray(r_im, dtype=np.float32) / 255.0, 0.05, 0.99)
    else:
        r_arr = np.full((h, w), 0.58, dtype=np.float32)

    light_list = list(lights or [{"x": 0.25, "y": 0.25, "z": 0.35, "color": "#FFD494", "intensity": 2.2, "radius": 1.35}])
    amb_rgb = np.array(_parse_hex_rgb01(ambient_color, (0.15, 0.2, 0.3)), dtype=np.float32) * max(0.0, float(ambient_intensity))
    lit = alb_rgb * amb_rgb[None, None, :]

    # Normalized pixel coordinates across image (0..1)
    xs = (np.arange(w, dtype=np.float32) + 0.5) / max(1.0, float(w))
    ys = (np.arange(h, dtype=np.float32) + 0.5) / max(1.0, float(h))
    gx, gy = np.meshgrid(xs, ys)

    shininess = np.clip(2.0 + (1.0 - r_arr) ** 2 * 96.0, 2.0, 98.0)
    spec_str = max(0.0, float(specular_strength))

    for lgt in light_list[:4]:
        if not isinstance(lgt, dict):
            continue
        lx = float(lgt.get("x") if lgt.get("x") is not None else 0.3)
        ly = float(lgt.get("y") if lgt.get("y") is not None else 0.3)
        lz = max(0.05, float(lgt.get("z") if lgt.get("z") is not None else 0.35))
        lcol = np.array(_parse_hex_rgb01(lgt.get("color"), (1.0, 0.85, 0.65)), dtype=np.float32)
        lint = max(0.0, float(lgt.get("intensity") if lgt.get("intensity") is not None else 2.0))
        lrad = max(0.15, float(lgt.get("radius") if lgt.get("radius") is not None else 1.35))

        # Vector from pixel to light in OpenGL tangent space (+X right, +Y up, +Z out)
        vx = lx - gx
        vy = -(ly - gy)
        vz = np.full_like(vx, lz)
        dist = np.sqrt(vx * vx + vy * vy + (vz - 0.0) ** 2)
        dist_2d = np.sqrt(vx * vx + vy * vy + 0.04)

        inv_d = 1.0 / np.maximum(dist, 1e-5)
        ldx, ldy, ldz = vx * inv_d, vy * inv_d, vz * inv_d

        att = np.clip(1.0 - (dist_2d / lrad) ** 2, 0.0, 1.0) ** 1.5
        ndotl = np.clip(n_vec[:, :, 0] * ldx + n_vec[:, :, 1] * ldy + n_vec[:, :, 2] * ldz, 0.0, 1.0)

        # Half-vector with view V=(0, 0, 1)
        hx = ldx
        hy = ldy
        hz = ldz + 1.0
        hlen = np.sqrt(hx * hx + hy * hy + hz * hz)
        ndoth = np.clip((n_vec[:, :, 0] * hx + n_vec[:, :, 1] * hy + n_vec[:, :, 2] * hz) / np.maximum(hlen, 1e-5), 0.0, 1.0)
        spec = np.power(ndoth, shininess) * spec_str * (1.0 - 0.75 * r_arr)

        contrib = lcol[None, None, :] * (lint * att)[:, :, None]
        lit = lit + (alb_rgb * ndotl[:, :, None] + spec[:, :, None]) * contrib

    lit = lit + em_arr * max(0.0, float(emissive_strength))
    lit_u8 = np.clip(np.rint(lit * 255.0), 0, 255).astype(np.uint8)
    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([lit_u8, alpha_u8]), "RGBA")


def _material_sidecar_dir(ctx: dict[str, Any]) -> Path:
    key = refinement._backup_key(ctx["target_type"], ctx["item_id"])
    return Path(ctx["root_dir"]) / "_materials" / key


def _resolve_live_source(ctx: dict[str, Any]) -> dict[str, Any]:
    """Load current live albedo image/frames from target without altering target files."""
    ttype = ctx["target_type"]
    if ttype in ("job_still", "world_component", "ui_component", "directional_direction"):
        ipath = Path(ctx["image_path"])
        with Image.open(ipath) as im:
            rgba = im.convert("RGBA")
        return {
            "kind": "single",
            "source_file": ipath,
            "source_sha256": _file_sha256(ipath),
            "albedo": rgba,
        }

    if ttype in ("job_animation", "directional_clip"):
        spath = Path(ctx["sheet_path"])
        aj_path = Path(ctx["anim_json_path"]) if ctx.get("anim_json_path") else None
        frames, meta = refinement._extract_job_anim_frames(spath, aj_path)
        with Image.open(spath) as sh:
            sheet_rgba = sh.convert("RGBA")
        return {
            "kind": "sheet",
            "source_file": spath,
            "source_sha256": _file_sha256(spath),
            "albedo": sheet_rgba,
            "frames": frames,
            "meta": meta,
        }

    # vfx_kit
    kit = ctx["kit"]
    kdir = Path(ctx["root_dir"])
    spath = (kdir / str(kit.get("sheet_file") or "")).resolve()
    frames = []
    for rel in kit.get("frame_files", []):
        fp = (kdir / rel).resolve()
        if fp.is_file():
            with Image.open(fp) as im:
                frames.append(im.convert("RGBA"))
    if not frames and spath.is_file():
        frames, meta = refinement._extract_job_anim_frames(spath, None)
    else:
        cw = frames[0].width if frames else 128
        ch_fr = frames[0].height if frames else 128
        cols_v = max(1, int(kit.get("cols") or (len(frames) if len(frames) <= 8 else 4)))
        rows_v = max(1, int(kit.get("rows") or math.ceil(max(1, len(frames)) / float(cols_v))))
        meta = {
            "columns": cols_v,
            "rows": rows_v,
            "cellWidth": cw,
            "cellHeight": ch_fr,
            "frames": [
                {"index": i, "x": (i % cols_v) * cw, "y": (i // cols_v) * ch_fr, "w": cw, "h": ch_fr}
                for i in range(len(frames))
            ],
        }
    if spath.is_file():
        with Image.open(spath) as sh:
            sheet_rgba = sh.convert("RGBA")
        sha = _file_sha256(spath)
    else:
        cw, ch_fr = frames[0].size
        cols_v = max(1, int(kit.get("cols") or meta.get("columns") or len(frames)))
        rows_v = max(1, int(kit.get("rows") or math.ceil(max(1, len(frames)) / float(cols_v))))
        sheet_rgba = Image.new("RGBA", (cw * cols_v, ch_fr * rows_v), (0, 0, 0, 0))
        for i, fr in enumerate(frames):
            sheet_rgba.alpha_composite(fr, ((i % cols_v) * cw, (i // cols_v) * ch_fr))
        buf = io.BytesIO()
        sheet_rgba.save(buf, "PNG")
        sha = hashlib.sha256(buf.getvalue()).hexdigest()
        spath = (kdir / kit["frame_files"][0]).resolve()
    return {
        "kind": "sheet",
        "source_file": spath,
        "source_sha256": sha,
        "albedo": sheet_rgba,
        "frames": frames,
        "meta": meta,
    }


def _compute_maps_for_source(
    src_info: dict[str, Any],
    *,
    params: dict[str, Any] | None = None,
    target_kind: str = "",
) -> tuple[dict[str, Image.Image], dict[str, Any], Image.Image]:
    """Compute material maps cleanly, computing sheet sequences per cell frame to avoid bevel bleed."""
    if src_info["kind"] == "single":
        maps, metrics = compute_material_maps(src_info["albedo"], params=params, target_kind=target_kind)
        return (maps, metrics, src_info["albedo"])

    frames: list[Image.Image] = src_info["frames"]
    meta = src_info["meta"]
    sw, sh = src_info["albedo"].size
    sheet_maps = {
        "normal": Image.new("RGB", (sw, sh), (128, 128, 255)),
        "height": Image.new("RGB", (sw, sh), (0, 0, 0)),
        "emissive": Image.new("RGB", (sw, sh), (0, 0, 0)),
        "roughness": Image.new("RGB", (sw, sh), (217, 217, 217)),
    }
    frames_meta = meta.get("frames") or []
    cell_metrics: list[dict[str, Any]] = []
    for idx, fr in enumerate(frames):
        f_maps, f_metrics = compute_material_maps(fr, params=params, target_kind=target_kind)
        cell_metrics.append(f_metrics)
        if idx < len(frames_meta):
            fx, fy = int(frames_meta[idx]["x"]), int(frames_meta[idx]["y"])
        else:
            fx, fy = idx * fr.width, 0
        for key, fim in f_maps.items():
            sheet_maps[key].paste(fim, (fx, fy))

    rep_metrics = dict(cell_metrics[0]) if cell_metrics else {}
    rep_metrics["sheet_width"] = sw
    rep_metrics["sheet_height"] = sh
    rep_metrics["frame_count"] = len(frames)
    if frames:
        rep_metrics["cell_width"] = frames[0].width
        rep_metrics["cell_height"] = frames[0].height
    return (sheet_maps, rep_metrics, src_info["albedo"])


def _target_summary(ctx: dict[str, Any]) -> dict[str, str]:
    return {
        "target_type": str(ctx["target_type"]),
        "source_id": str(ctx["source_id"]),
        "item_id": str(ctx["item_id"]),
        "label": str(ctx["label"]),
    }


def _build_map_urls(target: dict[str, str], mdir: Path) -> dict[str, str]:
    from urllib.parse import urlencode
    base_q = {
        "target_type": target["target_type"],
        "source_id": target["source_id"],
        "item_id": target["item_id"],
    }
    urls = {}
    for name in ("normal", "height", "emissive", "roughness", "lit_preview"):
        fp = mdir / f"{name}.png"
        v = int(fp.stat().st_mtime * 1000) if fp.is_file() else int(time.time() * 1000)
        urls[name] = f"/api/workbench/materials/file?{urlencode({**base_q, 'map': name, 'v': v})}"
    return urls


def generate_material_maps(
    roots: dict[str, Path],
    target: dict[str, Any],
    *,
    params: dict[str, Any] | None = None,
    lights: list[dict[str, Any]] | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Generate and optionally persist sidecar Normal, Height, Emissive, Roughness & Lit preview PNGs."""
    ctx = refinement._resolve_target_context(roots, target)
    ttype = ctx["target_type"]
    auto_params = dict(params or {})
    item_id_low = str(ctx["item_id"]).lower()
    if ttype == "world_component" and "tile_mode" not in auto_params and "tileMode" not in auto_params:
        if item_id_low.startswith("tile_") and "atlas" not in item_id_low:
            auto_params["tile_mode"] = True
        elif "atlas" in item_id_low:
            auto_params["tile_mode"] = False

    src_info = _resolve_live_source(ctx)
    maps, metrics, albedo_full = _compute_maps_for_source(src_info, params=auto_params, target_kind=ttype)
    cfg = metrics.get("params") or normalize_material_params(auto_params)

    # Preview on single sprite or first cell for crisp lighting inspection
    if src_info["kind"] == "sheet" and src_info["frames"]:
        cw, ch = src_info["frames"][0].size
        alb_prev = src_info["frames"][0]
        m_prev = {k: v.crop((0, 0, cw, ch)) for k, v in maps.items()}
    else:
        alb_prev = albedo_full
        m_prev = maps

    lit_preview = render_lit_preview(
        alb_prev,
        m_prev["normal"],
        m_prev["emissive"],
        m_prev["roughness"],
        lights=lights,
        invert_y=bool(cfg.get("invert_y", False)),
    )

    mdir = _material_sidecar_dir(ctx)
    now = _now_iso()
    record = {
        "schema_version": 1,
        "target": _target_summary(ctx),
        "source_sha256": src_info["source_sha256"],
        "is_sequence": bool(ctx.get("is_sequence")),
        "params": cfg,
        "qa": metrics,
        "files": {
            "normal": "normal.png",
            "height": "height.png",
            "emissive": "emissive.png",
            "roughness": "roughness.png",
            "lit_preview": "lit_preview.png",
        },
        "generated_at": now,
    }
    if save:
        mdir.mkdir(parents=True, exist_ok=True)
        for key in ("normal", "height", "emissive", "roughness"):
            _save_png_atomic(maps[key], mdir / f"{key}.png")
        _save_png_atomic(lit_preview, mdir / "lit_preview.png")
        _write_json_atomic(mdir / "materials.json", record)

    return {
        "ok": True,
        **record,
        "stale": False,
        "map_urls": _build_map_urls(record["target"], mdir) if save else {},
        "lit_preview_b64": _encode_png_b64(lit_preview),
    }


def get_material_maps(roots: dict[str, Path], target: dict[str, Any]) -> dict[str, Any] | None:
    """Load saved material maps metadata for a target and detect staleness if source changed."""
    ctx = refinement._resolve_target_context(roots, target)
    mdir = _material_sidecar_dir(ctx)
    mfile = mdir / "materials.json"
    if not mfile.is_file():
        return None
    data = json.loads(mfile.read_text(encoding="utf-8"))
    src_info = _resolve_live_source(ctx)
    stale = str(data.get("source_sha256") or "") != str(src_info["source_sha256"])
    return {
        "ok": True,
        **data,
        "stale": stale,
        "map_urls": _build_map_urls(data["target"], mdir),
    }


def preview_material_lighting(
    roots: dict[str, Path],
    target: dict[str, Any],
    *,
    lights: list[dict[str, Any]] | None = None,
    ambient_color: str = "#26334D",
    ambient_intensity: float = 0.28,
    specular_strength: float = 0.48,
    emissive_strength: float = 1.25,
    frame_index: int = 0,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render an updated dynamic point-light preview for existing or on-the-fly material maps."""
    ctx = refinement._resolve_target_context(roots, target)
    mdir = _material_sidecar_dir(ctx)
    src_info = _resolve_live_source(ctx)

    saved_meta: dict[str, Any] = {}
    if (mdir / "materials.json").is_file() and params is None:
        saved_meta = json.loads((mdir / "materials.json").read_text(encoding="utf-8"))
        invert_y = bool((saved_meta.get("params") or {}).get("invert_y", False))
        with Image.open(mdir / "normal.png") as im_n:
            norm_full = im_n.convert("RGB")
        with Image.open(mdir / "emissive.png") as im_e:
            em_full = im_e.convert("RGB")
        with Image.open(mdir / "roughness.png") as im_r:
            rough_full = im_r.convert("RGB")
        albedo_full = src_info["albedo"]
    else:
        maps, metrics, albedo_full = _compute_maps_for_source(src_info, params=params)
        norm_full = maps["normal"]
        em_full = maps["emissive"]
        rough_full = maps["roughness"]
        invert_y = bool((metrics.get("params") or {}).get("invert_y", False))

    if src_info["kind"] == "sheet" and src_info["frames"]:
        frames = src_info["frames"]
        idx = max(0, min(len(frames) - 1, int(frame_index)))
        fmeta = (src_info["meta"].get("frames") or [])
        if idx < len(fmeta):
            box = (
                int(fmeta[idx]["x"]),
                int(fmeta[idx]["y"]),
                int(fmeta[idx]["x"]) + int(fmeta[idx]["w"]),
                int(fmeta[idx]["y"]) + int(fmeta[idx]["h"]),
            )
        else:
            cw, ch = frames[0].size
            box = (idx * cw, 0, (idx + 1) * cw, ch)
        albedo_in = frames[idx]
        norm_in = norm_full.crop(box)
        em_in = em_full.crop(box)
        rough_in = rough_full.crop(box)
    else:
        albedo_in = albedo_full
        norm_in = norm_full
        em_in = em_full
        rough_in = rough_full

    lit = render_lit_preview(
        albedo_in,
        norm_in,
        em_in,
        rough_in,
        lights=lights,
        ambient_color=ambient_color,
        ambient_intensity=ambient_intensity,
        specular_strength=specular_strength,
        emissive_strength=emissive_strength,
        invert_y=invert_y,
    )
    return {
        "ok": True,
        "width": lit.width,
        "height": lit.height,
        "lit_preview_b64": _encode_png_b64(lit),
    }


def resolve_material_file_path(roots: dict[str, Path], target: dict[str, Any], map_name: str) -> Path:
    m = str(map_name or "").strip().lower()
    if m not in {"normal", "height", "emissive", "roughness", "lit_preview"}:
        raise ValueError(f"Unsupported material map name: {map_name!r}")
    ctx = refinement._resolve_target_context(roots, target)
    mdir = _material_sidecar_dir(ctx)
    fpath = (mdir / f"{m}.png").resolve()
    fpath.relative_to(mdir.resolve())
    return fpath


def apply_material_brush_strokes(
    roots: dict[str, Path],
    target: dict[str, Any],
    *,
    channel: str,
    strokes: list[dict[str, Any]],
    frame_index: int | None = None,
) -> dict[str, Any]:
    """Paint or erase height, emissive, or roughness strokes and automatically recompute normals."""
    ch = str(channel or "").strip().lower()
    if ch not in {"height", "emissive", "roughness"}:
        raise ValueError(f"Unsupported paintable material channel {channel!r}; allowed: height, emissive, roughness")
    if not isinstance(strokes, list) or not strokes:
        raise ValueError("Provide at least one stroke {x, y, radius, value, mode}")

    ctx = refinement._resolve_target_context(roots, target)
    mdir = _material_sidecar_dir(ctx)
    mfile = mdir / "materials.json"
    if not mfile.is_file() or not (mdir / f"{ch}.png").is_file():
        generate_material_maps(roots, target, save=True)
    record = json.loads(mfile.read_text(encoding="utf-8"))
    cfg = normalize_material_params(record.get("params"))
    src_info = _resolve_live_source(ctx)
    albedo_full = src_info["albedo"].convert("RGBA")
    alpha = np.asarray(albedo_full, dtype=np.float32)[:, :, 3] / 255.0

    with Image.open(mdir / f"{ch}.png") as im_c:
        ch_im = im_c.convert("RGB")
    w, h = ch_im.size
    arr = np.asarray(ch_im, dtype=np.float32) / 255.0

    frames_meta = (src_info.get("meta") or {}).get("frames") or [] if src_info["kind"] == "sheet" else []
    fidx = max(0, min(len(frames_meta) - 1, int(frame_index))) if (frames_meta and frame_index is not None) else 0
    if frames_meta and frame_index is not None:
        fm = frames_meta[fidx]
        fx = max(0, min(w - 1, int(fm.get("x", 0))))
        fy = max(0, min(h - 1, int(fm.get("y", 0))))
        cw = max(1, min(w - fx, int(fm.get("w", w))))
        ch_cell = max(1, min(h - fy, int(fm.get("h", h))))
    elif frames_meta:
        fm0 = frames_meta[0]
        fx, fy, cw, ch_cell = 0, 0, w, h
        prev_cw = max(1, int(fm0.get("w", w)))
        prev_ch = max(1, int(fm0.get("h", h)))
    else:
        fx, fy, cw, ch_cell = 0, 0, w, h

    is_tile = bool((record.get("qa") or {}).get("tile_mode", False))
    px_grid = np.arange(w, dtype=np.float32)[None, :] + 0.5
    py_grid = np.arange(h, dtype=np.float32)[:, None] + 0.5
    in_cell_mask = (
        (px_grid >= float(fx)) & (px_grid < float(fx + cw)) & (py_grid >= float(fy)) & (py_grid < float(fy + ch_cell))
    )

    for st in strokes:
        if not isinstance(st, dict):
            continue
        sx = float(np.clip(float(st.get("x", 0.5)), 0.0, 1.0))
        sy = float(np.clip(float(st.get("y", 0.5)), 0.0, 1.0))
        rad = float(np.clip(float(st.get("radius", 0.08)), 0.005, 0.5))
        hardness = float(np.clip(float(st.get("hardness", 0.65)), 0.05, 1.0))
        mode = str(st.get("mode") or "paint").strip().lower()
        val = float(np.clip(float(st.get("value", 0.85 if mode != "erase" else 0.0)), 0.0, 1.0))
        if mode == "erase":
            val = 0.0
        cx_px = float(fx) + sx * float(cw)
        cy_px = float(fy) + sy * float(ch_cell)
        dx = px_grid - cx_px
        dy = py_grid - cy_px
        if is_tile:
            dx = ((dx + 0.5 * float(cw)) % float(cw)) - 0.5 * float(cw)
            dy = ((dy + 0.5 * float(ch_cell)) % float(ch_cell)) - 0.5 * float(ch_cell)
        rad_px = max(1.0, rad * float(min(cw, ch_cell)))
        dist = np.hypot(dx, dy) / rad_px
        mask = np.where(in_cell_mask & (dist < 1.0), np.clip((1.0 - dist) / max(1.0 - hardness * 0.85, 0.1), 0.0, 1.0), 0.0)
        if ch == "emissive":
            if mode == "erase":
                target_rgb = np.zeros(3, dtype=np.float32)
            else:
                rgb_hex = st.get("color") or ""
                if rgb_hex:
                    target_rgb = np.array(_parse_hex_rgb01(rgb_hex), dtype=np.float32) * val
                else:
                    alb_rgb = (np.asarray(albedo_full, dtype=np.float32)[:, :, :3] / 255.0)
                    # Boost luminance cleanly so even darker painted spots glow under brush
                    target_rgb = np.maximum(alb_rgb, 0.65) * val
            arr = arr * (1.0 - mask[:, :, None]) + target_rgb * mask[:, :, None]
        else:
            val_rgb = np.full((h, w, 3), val, dtype=np.float32)
            arr = arr * (1.0 - mask[:, :, None]) + val_rgb * mask[:, :, None]

    if not is_tile and alpha.shape == (h, w):
        fg_mask = alpha > 0.04
        if ch in ("height", "emissive"):
            arr = np.where(fg_mask[:, :, None], arr, 0.0)
        elif ch == "roughness":
            arr = np.where(fg_mask[:, :, None], np.clip(arr, 0.04, 0.98), 0.85)
    else:
        fg_mask = np.ones((h, w), dtype=bool)

    updated_ch_im = Image.fromarray(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8), "RGB")
    _save_png_atomic(updated_ch_im, mdir / f"{ch}.png")

    with Image.open(mdir / "normal.png") as im_n:
        norm_im = im_n.convert("RGB")
    with Image.open(mdir / "emissive.png") as im_e:
        em_im = im_e.convert("RGB")
    with Image.open(mdir / "roughness.png") as im_r:
        rough_im = im_r.convert("RGB")

    if ch == "height":
        h_field = np.asarray(updated_ch_im, dtype=np.float32)[:, :, 0] / 255.0
        alb_rgb_u8 = np.asarray(albedo_full, dtype=np.float32) / 255.0
        luma_alb = (0.2126 * alb_rgb_u8[:, :, 0] + 0.7152 * alb_rgb_u8[:, :, 1] + 0.0722 * alb_rgb_u8[:, :, 2]).astype(np.float32)
        if frames_meta:
            norm_im = Image.new("RGB", (w, h), (128, 128, 255))
            nx_all = np.zeros((h, w), dtype=np.float32)
            ny_all = np.zeros((h, w), dtype=np.float32)
            nz_all = np.ones((h, w), dtype=np.float32)
            for fm in frames_meta:
                cfx, cfy = int(fm.get("x", 0)), int(fm.get("y", 0))
                ccw, cch = int(fm.get("w", cw)), int(fm.get("h", ch_cell))
                c_h = h_field[cfy:cfy + cch, cfx:cfx + ccw]
                c_fg = fg_mask[cfy:cfy + cch, cfx:cfx + ccw]
                c_luma = luma_alb[cfy:cfy + cch, cfx:cfx + ccw]
                if bool(cfg.get("inpaint_ink_lines", True)):
                    c_luma, _ = _inpaint_dark_ink_lines(c_luma, c_fg)
                cn_im, _, cnx, cny, cnz, _, _ = _height_to_normal_map(
                    c_h, c_fg, is_tile=is_tile, cfg=cfg, luma_detail_src=c_luma
                )
                norm_im.paste(cn_im, (cfx, cfy))
                nx_all[cfy:cfy + cch, cfx:cfx + ccw] = cnx
                ny_all[cfy:cfy + cch, cfx:cfx + ccw] = cny
                nz_all[cfy:cfy + cch, cfx:cfx + ccw] = cnz
            nx, ny, nz = nx_all, ny_all, nz_all
        else:
            luma_det = luma_alb
            if bool(cfg.get("inpaint_ink_lines", True)):
                luma_det, _ = _inpaint_dark_ink_lines(luma_alb, fg_mask)
            norm_im, _, nx, ny, nz, _, _ = _height_to_normal_map(
                h_field, fg_mask, is_tile=is_tile, cfg=cfg, luma_detail_src=luma_det
            )
        _save_png_atomic(norm_im, mdir / "normal.png")
        qa = dict(record.get("qa") or {})
        if np.any(fg_mask):
            mags = np.sqrt(nx[fg_mask] ** 2 + ny[fg_mask] ** 2 + nz[fg_mask] ** 2)
            qa["normal_unit_error_max"] = round(float(np.max(np.abs(mags - 1.0))), 5)
            qa["mean_normal_z"] = round(float(np.mean(nz[fg_mask])), 4)
        record["qa"] = qa
    elif ch == "emissive":
        em_arr = np.asarray(updated_ch_im, dtype=np.float32) / 255.0
        qa = dict(record.get("qa") or {})
        if np.any(fg_mask):
            qa["emissive_coverage_pct"] = round(float(100.0 * np.mean(np.max(em_arr, axis=2)[fg_mask] > 0.08)), 2)
        record["qa"] = qa

    painted_list = list(record.get("custom_painted_channels") or [])
    if ch not in painted_list:
        painted_list.append(ch)
    record["custom_painted_channels"] = painted_list
    record["updated_at"] = _now_iso()

    if src_info["kind"] == "sheet" and src_info.get("frames"):
        frames_list = src_info["frames"]
        p_idx = max(0, min(len(frames_list) - 1, fidx))
        if frames_meta and frame_index is not None:
            px0, py0, pcw, pch = fx, fy, cw, ch_cell
        else:
            px0, py0 = 0, 0
            pcw, pch = frames_list[0].size
        lit_prev = render_lit_preview(
            frames_list[p_idx],
            norm_im.crop((px0, py0, px0 + pcw, py0 + pch)),
            em_im.crop((px0, py0, px0 + pcw, py0 + pch)),
            rough_im.crop((px0, py0, px0 + pcw, py0 + pch)),
            invert_y=bool(cfg.get("invert_y", False)),
        )
    else:
        lit_prev = render_lit_preview(
            albedo_full, norm_im, em_im, rough_im, invert_y=bool(cfg.get("invert_y", False))
        )
    _save_png_atomic(lit_prev, mdir / "lit_preview.png")
    _write_json_atomic(mdir / "materials.json", record)
    return {
        "ok": True,
        **record,
        "stale": False,
        "map_urls": _build_map_urls(record["target"], mdir),
        "lit_preview_b64": _encode_png_b64(lit_prev),
    }


def _deterministic_guid(seed: str) -> str:
    return hashlib.md5(seed.encode("utf-8")).hexdigest()


def _unity_tex_meta(
    guid: str,
    *,
    is_normal: bool = False,
    srgb: bool = True,
    is_sprite: bool = True,
    secondary_textures: list[tuple[str, str]] | None = None,
    sheet_frames: list[dict[str, Any]] | None = None,
    sheet_height: int = 0,
) -> str:
    sec_lines = ["  secondarySpriteTextures: []"]
    if secondary_textures and is_sprite and not is_normal:
        sec_lines = ["  secondarySpriteTextures:"]
        for sname, sguid in secondary_textures:
            sec_lines.append(f"  - name: {sname}")
            sec_lines.append(f"    texture: {{fileID: 2800000, guid: {sguid}, type: 3}}")
    tex_type = 1 if is_normal else (8 if is_sprite else 0)
    alpha_trans = 0 if (is_normal or not srgb) else 1
    srgb_val = 0 if (is_normal or not srgb) else 1

    has_multi = bool(is_sprite and not is_normal and sheet_frames and sheet_height > 0)
    sprite_lines: list[str] = []
    if has_multi and sheet_frames is not None:
        sprite_lines.extend([
            "  spriteMode: 2",
            "  spritePixelsToUnits: 100",
            "  spriteSheet:",
            "    serializedVersion: 2",
            "    sprites:",
        ])
        for idx, fr in enumerate(sheet_frames):
            fx = int(fr.get("x", 0))
            fy = int(fr.get("y", 0))
            fw = max(1, int(fr.get("w", 64)))
            fh = max(1, int(fr.get("h", 64)))
            uy = max(0, int(sheet_height) - (fy + fh))
            sprite_lines.extend([
                "    - serializedVersion: 2",
                f"      name: cell_{idx}",
                f"      rect: {{x: {fx}, y: {uy}, width: {fw}, height: {fh}}}",
                "      alignment: 9",
                "      pivot: {x: 0.5, y: 0.5}",
            ])
    elif is_sprite and not is_normal:
        sprite_lines.extend(["  spriteMode: 1", "  spritePixelsToUnits: 100", "  spritePivot: {x: 0.5, y: 0.5}"])

    lines = [
        "fileFormatVersion: 2",
        f"guid: {guid}",
        "TextureImporter:",
        "  internalIDToNameTable: []",
        "  externalObjects: {}",
        "  serializedVersion: 13",
        f"  textureType: {tex_type}",
        *sprite_lines,
        f"  alphaIsTransparency: {alpha_trans}",
        f"  sRGBTexture: {srgb_val}",
        *sec_lines,
        "  platformSettings: []",
        "",
    ]
    return "\n".join(lines)


def export_material_bundle(
    roots: dict[str, Path],
    packs_root: Path,
    target: dict[str, Any],
    *,
    target_engine: str = "godot4",
    godot_res_root: str = "",
    pack_name: str = "",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export Albedo + Normal + Height + Emissive + Roughness bundle for Godot 4, Unity URP 2D, or Generic."""
    engine = str(target_engine or "godot4").strip().lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported target_engine {engine!r}; supported: {SUPPORTED_ENGINES}")

    ctx = refinement._resolve_target_context(roots, target)
    gen = generate_material_maps(roots, target, params=params, save=True)
    mdir = _material_sidecar_dir(ctx)
    src_info = _resolve_live_source(ctx)

    raw_item = re.sub(r"^(still|anim):", "", str(ctx["item_id"]))
    slug = _sanitize_slug(pack_name or raw_item)[:18].strip("_-") or "mat_asset"
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"{ts}_{slug}_{engine}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug) if engine == "godot4" else None

    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    tex_dir = pack_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    albedo_path = tex_dir / f"{slug}.png"
    src_info["albedo"].save(albedo_path, "PNG")
    for k in ("normal", "height", "emissive", "roughness"):
        shutil.copy2(mdir / f"{k}.png", tex_dir / f"{slug}_{k}.png")
    with Image.open(mdir / "roughness.png") as r_im:
        spec_arr = (255 - np.asarray(r_im.convert("L"), dtype=np.uint8)).astype(np.uint8)
        Image.fromarray(spec_arr, "L").save(tex_dir / f"{slug}_specular.png", "PNG")
    shutil.copy2(mdir / "lit_preview.png", pack_dir / "lit_preview.png")

    engine_files: list[str] = []
    if engine == "godot4":
        assert res_root is not None
        mat_dir = pack_dir / "materials"
        scenes_dir = pack_dir / "scenes"
        mat_dir.mkdir(parents=True, exist_ok=True)
        scenes_dir.mkdir(parents=True, exist_ok=True)

        ct_rel = f"materials/{slug}_canvas_texture.tres"
        (pack_dir / ct_rel).write_text(
            "\n".join([
                '[gd_resource type="CanvasTexture" load_steps=4 format=3]',
                "",
                f'[ext_resource type="Texture2D" path="{res_root}/textures/{slug}.png" id="1_diff"]',
                f'[ext_resource type="Texture2D" path="{res_root}/textures/{slug}_normal.png" id="2_norm"]',
                f'[ext_resource type="Texture2D" path="{res_root}/textures/{slug}_specular.png" id="3_spec"]',
                "",
                "[resource]",
                'diffuse_texture = ExtResource("1_diff")',
                'normal_texture = ExtResource("2_norm")',
                'specular_texture = ExtResource("3_spec")',
                "specular_color = Color(1, 1, 1, 1)",
                "specular_shininess = 0.65",
                "",
            ]),
            encoding="utf-8",
        )
        engine_files.append(ct_rel)

        sh_rel = f"materials/{slug}_emissive.gdshader"
        (pack_dir / sh_rel).write_text(
            "\n".join([
                "shader_type canvas_item;",
                "render_mode unshaded, blend_add;",
                "",
                "uniform float emissive_strength : hint_range(0.0, 4.0) = 1.35;",
                "",
                "void fragment() {",
                "\tvec4 em_col = texture(TEXTURE, UV);",
                "\tCOLOR = vec4(em_col.rgb * emissive_strength, em_col.a);",
                "}",
                "",
            ]),
            encoding="utf-8",
        )
        engine_files.append(sh_rel)

        mat_rel = f"materials/{slug}_emissive_mat.tres"
        (pack_dir / mat_rel).write_text(
            "\n".join([
                '[gd_resource type="ShaderMaterial" load_steps=2 format=3]',
                "",
                f'[ext_resource type="Shader" path="{res_root}/{sh_rel}" id="1_sh"]',
                "",
                "[resource]",
                'shader = ExtResource("1_sh")',
                "shader_parameter/emissive_strength = 1.35",
                "",
            ]),
            encoding="utf-8",
        )
        engine_files.append(mat_rel)

        gd_rel = "scenes/light_orbit.gd"
        (pack_dir / gd_rel).write_text(
            "\n".join([
                "extends PointLight2D",
                "",
                "@export var orbit_radius: float = 160.0",
                "@export var orbit_speed: float = 1.25",
                "var _t: float = 0.0",
                "",
                "func _process(delta: float) -> void:",
                "\t_t += delta * orbit_speed",
                "\tposition = Vector2(cos(_t) * orbit_radius, sin(_t) * orbit_radius * 0.7)",
                "",
            ]),
            encoding="utf-8",
        )
        engine_files.append(gd_rel)

        src_meta = src_info.get("meta") or {}
        is_sheet = src_info.get("kind") == "sheet" or bool(ctx.get("is_sequence"))
        hf = max(1, int(src_meta.get("columns") or (len(src_meta.get("frames") or []) if src_meta.get("frames") else 1)))
        vf = max(1, int(src_meta.get("rows") or 1))
        frame_props = [f"hframes = {hf}", f"vframes = {vf}", "frame = 0"] if (is_sheet and (hf > 1 or vf > 1)) else []

        pascal = export_formats.to_pascal_node_name(slug) or "LitSprite2D"
        tscn_rel = f"scenes/{slug}_lit_preview.tscn"
        (pack_dir / tscn_rel).write_text(
            "\n".join([
                "[gd_scene load_steps=7 format=3]",
                "",
                f'[ext_resource type="Texture2D" path="{res_root}/{ct_rel}" id="1_ctex"]',
                f'[ext_resource type="Material" path="{res_root}/{mat_rel}" id="2_mat"]',
                f'[ext_resource type="Script" path="{res_root}/{gd_rel}" id="3_lscr"]',
                f'[ext_resource type="Texture2D" path="{res_root}/textures/{slug}_emissive.png" id="4_em"]',
                "",
                '[sub_resource type="Gradient" id="Grad_light"]',
                "colors = PackedColorArray(1, 1, 1, 1, 1, 1, 1, 0)",
                "",
                '[sub_resource type="GradientTexture2D" id="GradTex_light"]',
                'gradient = SubResource("Grad_light")',
                "width = 256",
                "height = 256",
                "fill = 1",
                "fill_from = Vector2(0.5, 0.5)",
                "fill_to = Vector2(0.5, 0.0)",
                "",
                f'[node name="{pascal}Demo" type="Node2D"]',
                "",
                '[node name="AmbientModulate" type="CanvasModulate" parent="."]',
                "color = Color(0.24, 0.28, 0.38, 1)",
                "",
                '[node name="LitSprite" type="Sprite2D" parent="."]',
                'texture = ExtResource("1_ctex")',
                *frame_props,
                "",
                '[node name="EmissiveOverlay" type="Sprite2D" parent="LitSprite"]',
                'texture = ExtResource("4_em")',
                *frame_props,
                'material = ExtResource("2_mat")',
                "",
                '[node name="DynamicPointLight" type="PointLight2D" parent="."]',
                "position = Vector2(-120, -90)",
                "color = Color(1, 0.85, 0.62, 1)",
                "energy = 1.6",
                "height = 72.0",
                "texture_scale = 2.5",
                'texture = SubResource("GradTex_light")',
                'script = ExtResource("3_lscr")',
                "",
            ]),
            encoding="utf-8",
        )
        engine_files.append(tscn_rel)

    elif engine == "unity":
        u_dir = pack_dir / "unity" / "Assets" / "GameAssetStudio" / "Materials" / slug
        u_ed = pack_dir / "unity" / "Assets" / "Editor"
        u_dir.mkdir(parents=True, exist_ok=True)
        u_ed.mkdir(parents=True, exist_ok=True)

        # Build Unity URP 2D Mask texture: R=Height, G=Smoothness (1-Roughness), B=Emissive luma, A=Albedo alpha
        with Image.open(mdir / "height.png") as ih:
            h_l = np.asarray(ih.convert("L"), dtype=np.uint8)
        with Image.open(mdir / "roughness.png") as ir:
            smooth_l = (255 - np.asarray(ir.convert("L"), dtype=np.uint8)).astype(np.uint8)
        with Image.open(mdir / "emissive.png") as ie:
            em_l = np.asarray(ie.convert("L"), dtype=np.uint8)
        alb_a = np.asarray(src_info["albedo"].convert("RGBA"), dtype=np.uint8)[:, :, 3]
        mask_img = Image.fromarray(np.dstack([h_l, smooth_l, em_l, alb_a]), "RGBA")

        u_alb = u_dir / f"{slug}.png"
        u_norm = u_dir / f"{slug}_Normal.png"
        u_mask = u_dir / f"{slug}_Mask.png"
        u_em = u_dir / f"{slug}_Emissive.png"
        u_h = u_dir / f"{slug}_Height.png"
        u_r = u_dir / f"{slug}_Roughness.png"

        shutil.copy2(albedo_path, u_alb)
        shutil.copy2(mdir / "normal.png", u_norm)
        mask_img.save(u_mask, "PNG")
        shutil.copy2(mdir / "emissive.png", u_em)
        shutil.copy2(mdir / "height.png", u_h)
        shutil.copy2(mdir / "roughness.png", u_r)

        g_alb = _deterministic_guid(f"{slug}:albedo")
        g_norm = _deterministic_guid(f"{slug}:normal")
        g_mask = _deterministic_guid(f"{slug}:mask")
        g_em = _deterministic_guid(f"{slug}:emissive")
        g_h = _deterministic_guid(f"{slug}:height")
        g_r = _deterministic_guid(f"{slug}:roughness")
        seq_frames = (src_info.get("meta") or {}).get("frames") if (src_info["kind"] == "sheet" or bool(ctx.get("is_sequence"))) else None
        seq_h = int(src_info["albedo"].height) if seq_frames else 0

        (u_dir / f"{slug}.png.meta").write_text(
            _unity_tex_meta(
                g_alb, is_normal=False, srgb=True, is_sprite=True,
                secondary_textures=[("_NormalMap", g_norm), ("_MaskTex", g_mask)],
                sheet_frames=seq_frames, sheet_height=seq_h,
            ),
            encoding="utf-8",
        )
        (u_dir / f"{slug}_Normal.png.meta").write_text(
            _unity_tex_meta(g_norm, is_normal=True, srgb=False, is_sprite=False),
            encoding="utf-8",
        )
        (u_dir / f"{slug}_Mask.png.meta").write_text(
            _unity_tex_meta(g_mask, is_normal=False, srgb=False, is_sprite=False),
            encoding="utf-8",
        )
        (u_dir / f"{slug}_Emissive.png.meta").write_text(_unity_tex_meta(g_em, is_normal=False, srgb=True, is_sprite=False), encoding="utf-8")
        (u_dir / f"{slug}_Height.png.meta").write_text(_unity_tex_meta(g_h, is_normal=False, srgb=False, is_sprite=False), encoding="utf-8")
        (u_dir / f"{slug}_Roughness.png.meta").write_text(_unity_tex_meta(g_r, is_normal=False, srgb=False, is_sprite=False), encoding="utf-8")

        sh_dir = u_dir / "Shaders"
        sh_dir.mkdir(parents=True, exist_ok=True)
        sh_rel = f"unity/Assets/GameAssetStudio/Materials/{slug}/Shaders/URP2D_LitNormalMaskEmissive.shader"
        sh_meta_rel = f"{sh_rel}.meta"
        g_shader = _deterministic_guid(f"{slug}:urp2d_shader")
        (pack_dir / sh_meta_rel).write_text(
            "\n".join([
                "fileFormatVersion: 2",
                f"guid: {g_shader}",
                "ShaderImporter:",
                "  externalObjects: {}",
                "  defaultTextures: []",
                "  nonModifiableTextures: []",
                "  userData: ",
                "  assetBundleName: ",
                "  assetBundleVariant: ",
                "",
            ]),
            encoding="utf-8",
        )
        (pack_dir / sh_rel).write_text(
            '''Shader "GameAssetStudio/URP2D/LitNormalMaskEmissive"
{
    Properties
    {
        _MainTex ("Albedo", 2D) = "white" {}
        _NormalMap ("Normal Map", 2D) = "bump" {}
        _MaskTex ("Mask (R=Height, G=Smoothness, B=Emissive)", 2D) = "white" {}
        _EmissiveTex ("Emissive Map", 2D) = "black" {}
        _EmissiveStrength ("Emissive Boost", Range(0, 4)) = 1.35
        _Color ("Tint", Color) = (1,1,1,1)
    }
    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "RenderPipeline"="UniversalPipeline" }
        Blend SrcAlpha OneMinusSrcAlpha
        Cull Off
        ZWrite Off
        Pass
        {
            Tags { "LightMode" = "Universal2D" }
            HLSLPROGRAM
            #pragma vertex CombinedShapeLightVertex
            #pragma fragment CombinedShapeLightFragment
            #pragma multi_compile USE_SHAPE_LIGHT_TYPE_0 __
            #pragma multi_compile USE_SHAPE_LIGHT_TYPE_1 __
            #pragma multi_compile USE_SHAPE_LIGHT_TYPE_2 __
            #pragma multi_compile USE_SHAPE_LIGHT_TYPE_3 __
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/Shaders/2D/Include/LightingUtility.hlsl"
            TEXTURE2D(_MainTex); SAMPLER(sampler_MainTex);
            TEXTURE2D(_MaskTex); SAMPLER(sampler_MaskTex);
            TEXTURE2D(_EmissiveTex); SAMPLER(sampler_EmissiveTex);
            half _EmissiveStrength;
            half4 _Color;
            #if USE_SHAPE_LIGHT_TYPE_0
            SHAPE_LIGHT(0)
            #endif
            #if USE_SHAPE_LIGHT_TYPE_1
            SHAPE_LIGHT(1)
            #endif
            #if USE_SHAPE_LIGHT_TYPE_2
            SHAPE_LIGHT(2)
            #endif
            #if USE_SHAPE_LIGHT_TYPE_3
            SHAPE_LIGHT(3)
            #endif
            struct Attributes {
                float3 positionOS : POSITION;
                float4 color : COLOR;
                float2 uv : TEXCOORD0;
            };
            struct Varyings {
                float4 positionCS : SV_POSITION;
                half4 color : COLOR;
                float2 uv : TEXCOORD0;
                half2 lightingUV : TEXCOORD1;
            };
            #include "Packages/com.unity.render-pipelines.universal/Shaders/2D/Include/CombinedShapeLightShared.hlsl"
            Varyings CombinedShapeLightVertex(Attributes v) {
                Varyings o;
                o.positionCS = TransformObjectToHClip(v.positionOS);
                o.uv = v.uv;
                o.lightingUV = half2(ComputeScreenPos(o.positionCS / o.positionCS.w).xy);
                o.color = v.color * _Color;
                return o;
            }
            half4 CombinedShapeLightFragment(Varyings i) : SV_Target {
                half4 mainTex = SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, i.uv) * i.color;
                half4 maskTex = SAMPLE_TEXTURE2D(_MaskTex, sampler_MaskTex, i.uv);
                half4 emTex = SAMPLE_TEXTURE2D(_EmissiveTex, sampler_EmissiveTex, i.uv);
                SurfaceData2D surfaceData;
                InputData2D inputData;
                InitializeSurfaceData(mainTex.rgb, mainTex.a, maskTex, surfaceData);
                InitializeInputData(i.uv, i.lightingUV, inputData);
                half4 lit = CombinedShapeLightShared(surfaceData, inputData);
                lit.rgb += emTex.rgb * _EmissiveStrength * mainTex.a;
                return lit;
            }
            ENDHLSL
        }
        Pass
        {
            Tags { "LightMode" = "NormalsRendering" }
            HLSLPROGRAM
            #pragma vertex NormalsRenderingVertex
            #pragma fragment NormalsRenderingFragment
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/Shaders/2D/Include/NormalsRenderingShared.hlsl"
            TEXTURE2D(_MainTex); SAMPLER(sampler_MainTex);
            TEXTURE2D(_NormalMap); SAMPLER(sampler_NormalMap);
            half4 _Color;
            struct Attributes {
                float3 positionOS : POSITION;
                float4 color : COLOR;
                float2 uv : TEXCOORD0;
                float4 tangent : TANGENT;
            };
            struct Varyings {
                float4 positionCS : SV_POSITION;
                half4 color : COLOR;
                float2 uv : TEXCOORD0;
                half3 normalWS : TEXCOORD1;
                half3 tangentWS : TEXCOORD2;
                half3 bitangentWS : TEXCOORD3;
            };
            Varyings NormalsRenderingVertex(Attributes v) {
                Varyings o;
                o.positionCS = TransformObjectToHClip(v.positionOS);
                o.uv = v.uv;
                o.color = v.color * _Color;
                o.normalWS = -GetViewForwardDir();
                o.tangentWS = TransformObjectToWorldDir(v.tangent.xyz);
                o.bitangentWS = cross(o.normalWS, o.tangentWS) * v.tangent.w;
                return o;
            }
            half4 NormalsRenderingFragment(Varyings i) : SV_Target {
                half4 mainTex = SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, i.uv) * i.color;
                half3 normalTS = UnpackNormal(SAMPLE_TEXTURE2D(_NormalMap, sampler_NormalMap, i.uv));
                return NormalsRenderingShared(mainTex, normalTS, i.tangentWS.xyz, i.bitangentWS.xyz, i.normalWS.xyz);
            }
            ENDHLSL
        }
    }
}
''',
            encoding="utf-8",
        )
        mat_rel = f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_URP2D.mat"
        mat_meta_rel = f"{mat_rel}.meta"
        g_mat = _deterministic_guid(f"{slug}:urp2d_mat")
        (pack_dir / mat_meta_rel).write_text(
            "\n".join([
                "fileFormatVersion: 2",
                f"guid: {g_mat}",
                "NativeFormatImporter:",
                "  externalObjects: {}",
                "  mainObjectFileID: 2100000",
                "  userData: ",
                "  assetBundleName: ",
                "  assetBundleVariant: ",
                "",
            ]),
            encoding="utf-8",
        )
        (pack_dir / mat_rel).write_text(
            "\n".join([
                "%YAML 1.1",
                "%TAG !u! tag:unity3d.com,2011:",
                "--- !u!21 &2100000",
                "Material:",
                "  serializedVersion: 8",
                f"  m_Name: {slug}_URP2D",
                f"  m_Shader: {{fileID: 4800000, guid: {g_shader}, type: 3}}",
                "  m_SavedProperties:",
                "    m_TexEnvs:",
                "    - _MainTex:",
                f"        m_Texture: {{fileID: 2800000, guid: {g_alb}, type: 3}}",
                "    - _NormalMap:",
                f"        m_Texture: {{fileID: 2800000, guid: {g_norm}, type: 3}}",
                "    - _MaskTex:",
                f"        m_Texture: {{fileID: 2800000, guid: {g_mask}, type: 3}}",
                "    - _EmissiveTex:",
                f"        m_Texture: {{fileID: 2800000, guid: {g_em}, type: 3}}",
                "    m_Floats:",
                "    - _EmissiveStrength: 1.35",
                "",
            ]),
            encoding="utf-8",
        )

        pascal = export_formats.to_pascal_node_name(slug) or "SpriteMaterials"
        cs_rel = f"unity/Assets/Editor/SetupURP2DMaterial_{pascal}.cs"
        (pack_dir / cs_rel).write_text(
            f'''#if UNITY_EDITOR
using UnityEditor;
using UnityEngine;

public static class SetupURP2DMaterial_{pascal}
{{
    [MenuItem("Tools/GameAssetStudio/Materials/Reimport {pascal} URP 2D")]
    public static void ReimportMaps()
    {{
        string baseDir = "Assets/GameAssetStudio/Materials/{slug}";
        AssetDatabase.ImportAsset(baseDir + "/{slug}_Normal.png", ImportAssetOptions.ForceUpdate);
        AssetDatabase.ImportAsset(baseDir + "/{slug}_Mask.png", ImportAssetOptions.ForceUpdate);
        AssetDatabase.ImportAsset(baseDir + "/{slug}_Emissive.png", ImportAssetOptions.ForceUpdate);
        AssetDatabase.ImportAsset(baseDir + "/{slug}.png", ImportAssetOptions.ForceUpdate);
        var go = new GameObject("{slug}_Lit", typeof(SpriteRenderer));
        var sr = go.GetComponent<SpriteRenderer>();
        sr.sprite = AssetDatabase.LoadAssetAtPath<Sprite>(baseDir + "/{slug}.png");
        sr.sharedMaterial = AssetDatabase.LoadAssetAtPath<Material>(baseDir + "/{slug}_URP2D.mat");
        string prefabPath = baseDir + "/{slug}_Lit.prefab";
        PrefabUtility.SaveAsPrefabAsset(go, prefabPath);
        Object.DestroyImmediate(go);
        AssetDatabase.SaveAssets();
        Debug.Log("GameAssetStudio URP 2D normal, mask, emissive & Lit prefab created: " + prefabPath);
    }}
}}
#endif
''',
            encoding="utf-8",
        )
        engine_files.extend([
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}.png",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}.png.meta",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Normal.png",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Normal.png.meta",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Mask.png",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Mask.png.meta",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Emissive.png",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Emissive.png.meta",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Height.png",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Height.png.meta",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Roughness.png",
            f"unity/Assets/GameAssetStudio/Materials/{slug}/{slug}_Roughness.png.meta",
            sh_rel,
            sh_meta_rel,
            mat_rel,
            mat_meta_rel,
            cs_rel,
        ])

    if engine == "godot4":
        assert res_root is not None
        import_sidecars = export_formats.write_godot_import_sidecars_for_pack(
            pack_dir,
            res_root,
            pixel_crisp=bool(gen.get("params", {}).get("pixel_crisp", False)),
        )
        engine_files.extend(s for s in import_sidecars if s not in engine_files)

    manifest = {
        "schema_version": 1,
        "pack_id": pack_id,
        "target_engine": engine,
        "godot_res_root": res_root,
        "target": gen["target"],
        "params": gen["params"],
        "qa": gen["qa"],
        "textures": {
            "albedo": f"textures/{slug}.png",
            "normal": f"textures/{slug}_normal.png",
            "height": f"textures/{slug}_height.png",
            "emissive": f"textures/{slug}_emissive.png",
            "roughness": f"textures/{slug}_roughness.png",
            "specular": f"textures/{slug}_specular.png",
        },
        "engine_files": engine_files,
    }
    (pack_dir / "materials_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zip_path = packs_root / f"{pack_id}.zip"
    all_files = sorted(p for p in pack_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            arc = p.relative_to(pack_dir).as_posix()
            zf.write(p, arc, compress_type=export_formats.zip_compression_for(arc))

    return {
        "ok": True,
        "pack_id": pack_id,
        "target_engine": engine,
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "files_count": len(all_files),
        "engine_files": engine_files,
        "qa": gen["qa"],
    }
