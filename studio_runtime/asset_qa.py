#!/usr/bin/env python3
"""Deterministic RGBA sprite & animation quality analyzer (zero VRAM/VLM overhead)."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from studio_runtime import character_identity as ci
except ImportError:
    import character_identity as ci  # type: ignore[no-redef]

QA_FORMAT_VERSION = 4
POSE_KINDS = tuple(sorted(ci.CHARACTER_KIT_POSES, key=len, reverse=True))


def infer_pose_kind(asset_name: str) -> str | None:
    lower = str(asset_name or "").strip().lower()
    for suffix in POSE_KINDS:
        if lower.endswith(f"_{suffix}") or lower == suffix:
            return suffix
    if lower.endswith(("_ko_flat", "_ko_pose", "_ko")) or "knockdown" in lower:
        return "ko_knockdown"
    if lower.endswith("_hurt"):
        return "hurt_pose"
    if lower.endswith("_guard"):
        return "guard_block"
    if lower.endswith("_punch"):
        return "punch_strike"
    if lower.endswith("_kick"):
        return "kick_strike"
    return None


def _compute_palette_hist(rgba_arr: np.ndarray) -> np.ndarray | None:
    mask = rgba_arr[:, :, 3] > 24
    if int(mask.sum()) < 10:
        return None
    pts = rgba_arr[:, :, :3][mask]
    bins = (
        ((pts[:, 0].astype(np.int32) >> 5) << 6)
        | ((pts[:, 1].astype(np.int32) >> 5) << 3)
        | (pts[:, 2].astype(np.int32) >> 5)
    )
    counts = np.bincount(bins, minlength=512).astype(np.float64)
    total = counts.sum()
    return counts / total if total > 0 else counts


def _compute_edge_grad_hist(im: Image.Image) -> np.ndarray:
    rgba = im.convert("RGBA").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(rgba, dtype=np.float32)
    fg = arr[:, :, 3] > 24
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    mag = np.hypot(gx, gy) * fg.astype(np.float32)
    ang = (np.arctan2(gy, gx) + math.pi) / (2.0 * math.pi)  # [0, 1]
    bins = np.clip((ang * 8.0).astype(np.int32), 0, 7)
    hist = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=8).astype(np.float64)
    norm = float(np.linalg.norm(hist))
    return hist / norm if norm > 1e-8 else hist


_REF_QA_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _get_ref_qa_features(ref_png_path: Path) -> dict[str, Any]:
    resolved = ref_png_path.resolve()
    st = resolved.stat()
    key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    cached = _REF_QA_CACHE.get(key)
    if cached is not None:
        return cached

    sig = ci.extract_hero_color_signature(ref_png_path)
    accent_bins = sig.get("accent_bins") or []
    hero_accent_frac = float(sig.get("accent_frac") or 0.0)
    allowed: np.ndarray | None = None
    hero_exact_frac: float | None = None

    with Image.open(ref_png_path) as rim:
        rim_rgba = rim.convert("RGBA")
        arr_r = np.asarray(rim_rgba, dtype=np.uint8)
        palette_hist = _compute_palette_hist(arr_r)
        edge_hist = _compute_edge_grad_hist(rim_rgba)

        if accent_bins and hero_accent_frac >= 0.02:
            mask_r = arr_r[:, :, 3] > 24
            fg_r = int(mask_r.sum())
            if fg_r >= 16:
                allowed = _expand_bins_neighbor1(accent_bins)
                pts_r = arr_r[:, :, :3][mask_r]
                bins_r = (
                    ((pts_r[:, 0].astype(np.int32) >> 5) << 6)
                    | ((pts_r[:, 1].astype(np.int32) >> 5) << 3)
                    | (pts_r[:, 2].astype(np.int32) >> 5)
                )
                rr_f = pts_r[:, 0].astype(np.float32) / 255.0
                rg_f = pts_r[:, 1].astype(np.float32) / 255.0
                rb_f = pts_r[:, 2].astype(np.float32) / 255.0
                rmax = np.maximum(np.maximum(rr_f, rg_f), rb_f)
                rmin = np.minimum(np.minimum(rr_f, rg_f), rb_f)
                rsat = np.where(rmax > 1e-5, (rmax - rmin) / np.maximum(rmax, 1e-5), 0.0)
                exact = float((allowed[bins_r] & (rsat > 0.36) & (rmax > 0.30)).sum()) / fg_r
                if exact >= 0.015:
                    hero_exact_frac = exact

    feat = {
        "palette_hist": palette_hist,
        "edge_hist": edge_hist,
        "accent_sig": sig,
        "accent_allowed": allowed,
        "hero_exact_frac": hero_exact_frac,
    }
    if len(_REF_QA_CACHE) >= 32:
        _REF_QA_CACHE.pop(next(iter(_REF_QA_CACHE)), None)
    _REF_QA_CACHE[key] = feat
    return feat


def compute_palette_similarity(img_a: Image.Image, img_b: Image.Image) -> float:
    """Compute normalized 8x8x8 foreground RGB histogram intersection in [0.0, 1.0]."""
    arr_a = np.asarray(img_a.convert("RGBA"), dtype=np.uint8)
    arr_b = np.asarray(img_b.convert("RGBA"), dtype=np.uint8)
    ha = _compute_palette_hist(arr_a)
    hb = _compute_palette_hist(arr_b)
    if ha is None or hb is None:
        return 0.0
    return round(float(np.minimum(ha, hb).sum()), 4)


def compute_edge_structure_similarity(img_a: Image.Image, img_b: Image.Image) -> float:
    """Cosine similarity of 8-bin Sobel edge-orientation histograms inside foregrounds."""
    ha = _compute_edge_grad_hist(img_a)
    hb = _compute_edge_grad_hist(img_b)
    denom = float(np.linalg.norm(ha) * np.linalg.norm(hb))
    if denom <= 1e-8:
        return 0.0
    return round(float(np.dot(ha, hb) / denom), 4)


def _expand_bins_neighbor1(bin_ids: list[int]) -> np.ndarray:
    allowed = np.zeros(512, dtype=bool)
    for b in bin_ids:
        r = (b >> 6) & 7
        g = (b >> 3) & 7
        bl = b & 7
        for dr in (-1, 0, 1):
            for dg in (-1, 0, 1):
                for db in (-1, 0, 1):
                    nr, ng, nbl = r + dr, g + dg, bl + db
                    if 0 <= nr < 8 and 0 <= ng < 8 and 0 <= nbl < 8:
                        allowed[(nr << 6) | (ng << 3) | nbl] = True
    return allowed


def compute_accent_retention(cand_img: Image.Image, ref_png_path: Path) -> float | None:
    """Measure retention of the hero's vibrant high-saturation/value accent clusters."""
    feat = _get_ref_qa_features(ref_png_path)
    allowed = feat["accent_allowed"]
    hero_exact_frac = feat["hero_exact_frac"]
    if allowed is None or hero_exact_frac is None:
        return None

    arr_c = np.asarray(cand_img.convert("RGBA"), dtype=np.uint8)
    mask_c = arr_c[:, :, 3] > 24
    fg_c = int(mask_c.sum())
    if fg_c < 16:
        return 0.0
    pts_c = arr_c[:, :, :3][mask_c]
    bins_c = (
        ((pts_c[:, 0].astype(np.int32) >> 5) << 6)
        | ((pts_c[:, 1].astype(np.int32) >> 5) << 3)
        | (pts_c[:, 2].astype(np.int32) >> 5)
    )
    # Match hero accent tones without counting unsaturated dark browns as amber accents
    r_f = pts_c[:, 0].astype(np.float32) / 255.0
    g_f = pts_c[:, 1].astype(np.float32) / 255.0
    b_f = pts_c[:, 2].astype(np.float32) / 255.0
    cmax = np.maximum(np.maximum(r_f, g_f), b_f)
    cmin = np.minimum(np.minimum(r_f, g_f), b_f)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    cand_accent_frac = float((allowed[bins_c] & (sat > 0.36) & (cmax > 0.30)).sum()) / fg_c
    return round(min(1.0, cand_accent_frac / hero_exact_frac), 4)


def _count_stray_islands(fg_mask: np.ndarray) -> tuple[int, int, int]:
    """Return (stray_islands_count, stray_pixels_total, main_area)."""
    fg_count = int(fg_mask.sum())
    if fg_count == 0:
        return 0, 0, 0
    labeled, num_feat = ndimage.label(fg_mask)
    if num_feat <= 1:
        return 0, 0, fg_count
    sizes = np.bincount(labeled.ravel())[1:]
    main_area = int(sizes.max())
    thresh = max(80.0, 0.005 * main_area)
    stray_sizes = sizes[(sizes < thresh) & (sizes < main_area)]
    return int(len(stray_sizes)), int(stray_sizes.sum()), main_area


def _srgb_to_linear_np(vals: np.ndarray) -> np.ndarray:
    c = np.clip(vals.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _wcag_luma(r: float, g: float, b: float) -> float:
    lin = _srgb_to_linear_np(np.array([r, g, b], dtype=np.float32))
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def analyze_gameplay_scale_readability(
    img: Image.Image,
    *,
    terrain_colors: list[tuple[int, int, int]] | None = None,
) -> dict[str, Any]:
    """Evaluate 64x64 silhouette readability and terrain contrast against dark/mid/light game backdrops."""
    small = img.convert("RGBA").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)
    alpha = arr[:, :, 3]
    fg = alpha > 32
    fg_count = int(fg.sum())
    fill_pct = round(fg_count / 4096.0 * 100.0, 2)
    if fg_count < 16:
        return {
            "readable": False,
            "silhouette_fill_64px": fill_pct,
            "edge_contrast_64px": 0.0,
            "wcag_contrast_min": 0.0,
            "min_terrain_contrast": 0.0,
            "min_terrain_rgb_dist": 0.0,
            "recommended_outline": "rim_light",
            "low_contrast_flag": True,
        }

    solid = alpha > 128
    base_fg = solid if int(solid.sum()) >= 16 else fg
    eroded = ndimage.binary_erosion(base_fg, iterations=1, border_value=False)
    rim = base_fg & ~eroded
    if not rim.any():
        rim = base_fg
    rim_rgb = arr[rim][:, :3].astype(np.float32)
    fg_rgb = arr[fg][:, :3].astype(np.float32)

    default_terrains = [(46, 74, 50), (58, 64, 77), (201, 180, 138)]
    using_custom = bool(terrain_colors)
    terrains = list(terrain_colors or default_terrains)

    rim_lin = _srgb_to_linear_np(rim_rgb)
    rim_luma = 0.2126 * rim_lin[:, 0] + 0.7152 * rim_lin[:, 1] + 0.0722 * rim_lin[:, 2]
    worst_wcag = 21.0
    worst_dist = 999.0
    for tr, tg, tb in terrains:
        tl = _wcag_luma(float(tr), float(tg), float(tb))
        wcags = (np.maximum(rim_luma, tl) + 0.05) / (np.minimum(rim_luma, tl) + 0.05)
        mean_wcag = float(np.mean(wcags))
        dists = np.linalg.norm(rim_rgb - np.array([tr, tg, tb], dtype=np.float32), axis=1)
        mean_dist = float(np.mean(dists))
        worst_wcag = min(worst_wcag, mean_wcag)
        worst_dist = min(worst_dist, mean_dist)

    mean_fg_luma = float(np.mean(0.2126 * fg_rgb[:, 0] + 0.7152 * fg_rgb[:, 1] + 0.0722 * fg_rgb[:, 2]) / 255.0)
    rec_outline = "rim_light" if mean_fg_luma < 0.42 else "outer"
    if using_custom:
        low_flag = (worst_wcag < 1.85 and worst_dist < 52.0) or fill_pct < 6.0
    else:
        low_flag = (worst_wcag < 1.18 and worst_dist < 28.0) or fill_pct < 6.0

    return {
        "readable": not bool(low_flag),
        "silhouette_fill_64px": fill_pct,
        "edge_contrast_64px": round(worst_wcag, 3),
        "wcag_contrast_min": round(worst_wcag, 3),
        "min_terrain_contrast": round(worst_wcag, 3),
        "min_terrain_rgb_dist": round(worst_dist, 1),
        "recommended_outline": rec_outline,
        "low_contrast_flag": bool(low_flag),
    }


def detect_collage_multi_grid(img: Image.Image) -> dict[str, Any]:
    """Detect accidental multi-panel collage sprites separated by wide empty gutters or rigid grid seams."""
    rgba = img.convert("RGBA")
    if max(rgba.size) > 256:
        rgba = rgba.resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(rgba, dtype=np.uint8)
    h, w, _ = arr.shape
    alpha = arr[:, :, 3]
    trans_ratio = float(np.mean(alpha <= 24))

    if trans_ratio > 0.15:
        fg = alpha > 24
        # Close tiny 1px gaps inside a single hero silhouette so limbs/gear remain unified
        closed = ndimage.binary_closing(fg, structure=np.ones((5, 5), dtype=bool))
        labeled, num_feat = ndimage.label(closed)
        if num_feat <= 1:
            return {"is_collage": False, "panel_count_est": 1, "gutter_axes": [], "confidence": 0.0}
        sizes = np.bincount(labeled.ravel())[1:]
        main_area = int(sizes.max()) if len(sizes) else 0
        large_ids = [idx + 1 for idx, sz in enumerate(sizes) if sz >= max(120, int(0.22 * main_area))]
        if len(large_ids) < 2:
            return {"is_collage": False, "panel_count_est": 1, "gutter_axes": [], "confidence": 0.0}

        boxes = []
        for cid in large_ids:
            ys, xs = np.where(labeled == cid)
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))

        min_gutter = max(3, int(round(0.015 * min(w, h))))
        col_empty = fg.sum(axis=0) == 0
        row_empty = fg.sum(axis=1) == 0
        gutter_axes: list[str] = []

        # Check vertical gutter separating non-X-overlapping major panels
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ax0, ay0, ax1, ay1 = boxes[i]
                bx0, by0, bx1, by1 = boxes[j]
                gap_x0, gap_x1 = min(ax1, bx1) + 1, max(ax0, bx0)
                if gap_x1 - gap_x0 >= min_gutter and col_empty[gap_x0:gap_x1].all():
                    if "vertical" not in gutter_axes:
                        gutter_axes.append("vertical")
                gap_y0, gap_y1 = min(ay1, by1) + 1, max(ay0, by0)
                if gap_y1 - gap_y0 >= min_gutter and row_empty[gap_y0:gap_y1].all():
                    if "horizontal" not in gutter_axes:
                        gutter_axes.append("horizontal")

        is_col = bool(gutter_axes)
        return {
            "is_collage": is_col,
            "panel_count_est": len(large_ids) if is_col else 1,
            "gutter_axes": gutter_axes,
            "confidence": round(min(1.0, 0.45 * len(large_ids)), 2) if is_col else 0.0,
        }

    # Opaque frame heuristic: check if middle horizontal/vertical divider stripes exist with flat color separating sharp steps
    gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)
    gutter_axes = []
    for axis_name, band_std, global_diff in (
        ("horizontal", gray[h // 4 : (3 * h) // 4].std(axis=1), np.abs(np.diff(gray[h // 4 : (3 * h) // 4], axis=0)).max(axis=1)),
        ("vertical", gray[:, w // 4 : (3 * w) // 4].std(axis=0), np.abs(np.diff(gray[:, w // 4 : (3 * w) // 4], axis=1)).max(axis=0)),
    ):
        if len(band_std) > 4 and np.min(band_std) < 1.2 and float(np.median(band_std)) > 16.0 and float(np.max(global_diff)) > 35.0:
            gutter_axes.append(axis_name)
    is_col = len(gutter_axes) > 0 and float(gray.std()) > 12.0
    return {
        "is_collage": is_col,
        "panel_count_est": (2 ** len(gutter_axes)) if is_col else 1,
        "gutter_axes": gutter_axes,
        "confidence": 0.75 if is_col else 0.0,
    }


def detect_collage_grid(img: Image.Image) -> dict[str, Any]:
    """Public alias for shared multi-grid collage detector across stills & VFX."""
    return detect_collage_multi_grid(img)


def run_vlm_semantic_qa(
    image_path: Path,
    *,
    prompt_hint: str = "",
    perspective: str = "",
    endpoint: str | None = None,
    model: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Optionally query a local OpenAI-compatible VLM (e.g., Qwen2.5-VL-7B) for semantic defect detection."""
    ep = str(endpoint if endpoint is not None else os.environ.get("STUDIO_VLM_URL", "")).strip()
    if not ep:
        return {"available": False, "skipped": True, "reason": "STUDIO_VLM_URL not configured"}
    if not image_path.is_file():
        return {"available": False, "skipped": True, "reason": f"Missing image: {image_path}"}

    url = ep.rstrip("/")
    if not url.endswith("/chat/completions"):
        if not url.endswith("/v1"):
            url = f"{url}/v1"
        url = f"{url}/chat/completions"

    raw_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    schema_prompt = (
        "Inspect this 2D game sprite image and return ONLY strict JSON with boolean keys: "
        "single_isolated_subject, valid_anatomy, matches_perspective, zero_background_frame, zero_collage_grid, "
        "array key issues (strings), and float confidence (0..1)."
    )
    if prompt_hint:
        schema_prompt += f" Intended subject: {prompt_hint}."
    if perspective:
        schema_prompt += f" Intended perspective: {perspective}."

    payload = {
        "model": str(model or os.environ.get("STUDIO_VLM_MODEL", "Qwen2.5-VL-7B-Instruct")),
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": schema_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{raw_b64}"}},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        content = doc["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
        parsed = json.loads(str(content).strip())
        if not isinstance(parsed, dict):
            raise ValueError("VLM response is not a JSON object")
        return {
            "available": True,
            "skipped": False,
            "single_isolated_subject": bool(parsed.get("single_isolated_subject", True)),
            "valid_anatomy": bool(parsed.get("valid_anatomy", True)),
            "matches_perspective": bool(parsed.get("matches_perspective", True)),
            "zero_background_frame": bool(parsed.get("zero_background_frame", True)),
            "zero_collage_grid": bool(parsed.get("zero_collage_grid", True)),
            "issues": [str(x) for x in (parsed.get("issues") or []) if str(x).strip()],
            "confidence": float(parsed.get("confidence", 0.0)),
        }
    except Exception as exc:
        return {"available": False, "skipped": True, "reason": str(exc)}


def _build_advisory(qa_grade: str, flags: list[str]) -> str:
    if qa_grade == "pass" and not flags:
        return "Technical checks passed — human review required to verify anatomy & equipment"
    if flags:
        return "Needs human review: " + ", ".join(flags)
    return f"Needs human review ({qa_grade})"


def analyze_pixel_art_quality(
    png_path: Path | Image.Image,
    *,
    max_palette: int = 32,
) -> dict[str, Any]:
    """Audit pixel-art discipline: palette budget, mixel scale consistency, L-corner jaggies, and 1px orphan speckles."""
    src_is_img = isinstance(png_path, Image.Image)
    rgba = png_path.convert("RGBA") if src_is_img else Image.open(png_path).convert("RGBA")
    try:
        arr = np.asarray(rgba, dtype=np.uint8)
    finally:
        if not src_is_img:
            rgba.close()

    alpha = arr[:, :, 3]
    fg = alpha > 20
    fg_count = int(fg.sum())
    if fg_count == 0:
        return {
            "unique_colors": 0,
            "max_palette": int(max_palette),
            "estimated_pixel_size": 1,
            "mixel_inconsistent": False,
            "l_corner_jaggies": 0,
            "jaggy_ratio": 0.0,
            "orphan_speckles": 0,
            "flags": ["empty_foreground"],
            "score": 0,
        }

    packed_rgb = (
        (arr[:, :, 0].astype(np.uint32) << 16)
        | (arr[:, :, 1].astype(np.uint32) << 8)
        | arr[:, :, 2].astype(np.uint32)
    )
    unique_colors = int(np.unique(packed_rgb[fg]).size)

    # 1. Mixel detection via grid-phase alignment of horizontal & vertical RGBA transitions
    packed_rgba = (packed_rgb << 8) | alpha.astype(np.uint32)
    h, w = fg.shape
    h_diff = (packed_rgba[:, 1:] != packed_rgba[:, :-1]) & (fg[:, 1:] | fg[:, :-1])
    v_diff = (packed_rgba[1:, :] != packed_rgba[:-1, :]) & (fg[1:, :] | fg[:-1, :])
    x_edges = np.where(h_diff)[1] + 1
    y_edges = np.where(v_diff)[0] + 1
    estimated_pixel_size = 1
    mixel_inconsistent = False
    best_align_ratio = 0.0
    if x_edges.size >= 8 and y_edges.size >= 8:
        for d in (8, 6, 4, 3, 2):
            best_x = max(float((x_edges % d == ox).mean()) for ox in range(d))
            best_y = max(float((y_edges % d == oy).mean()) for oy in range(d))
            align_ratio = 0.5 * (best_x + best_y)
            if align_ratio >= 0.72:
                estimated_pixel_size = d
                best_align_ratio = align_ratio
                if align_ratio < 0.96:
                    mixel_inconsistent = True
                break

    # 2. L-corner jaggy density & 1px orphan speckles
    pad_fg = np.pad(fg, 1, mode="constant", constant_values=False)
    up = pad_fg[:-2, 1:-1]
    dn = pad_fg[2:, 1:-1]
    lt = pad_fg[1:-1, :-2]
    rt = pad_fg[1:-1, 2:]
    ul = pad_fg[:-2, :-2]
    ur = pad_fg[:-2, 2:]
    dl = pad_fg[2:, :-2]
    dr = pad_fg[2:, 2:]

    boundary = fg & (~up | ~dn | ~lt | ~rt)
    boundary_count = int(boundary.sum())
    l_corners = fg & (
        (up & rt & ~dn & ~lt & ~ur)
        | (up & lt & ~dn & ~rt & ~ul)
        | (dn & rt & ~up & ~lt & ~dr)
        | (dn & lt & ~up & ~rt & ~dl)
    )
    l_corner_jaggies = int(l_corners.sum())
    jaggy_ratio = round(l_corner_jaggies / max(1, boundary_count), 4)

    nb8_cnt = (
        up.astype(np.int32) + dn.astype(np.int32) + lt.astype(np.int32) + rt.astype(np.int32)
        + ul.astype(np.int32) + ur.astype(np.int32) + dl.astype(np.int32) + dr.astype(np.int32)
    )
    isolated_alpha = fg & (nb8_cnt == 0)

    # Interior 1px color speckles differing sharply (> 60 max channel) from all 4 opaque cardinal neighbors
    pad_rgb_f = np.pad(arr[:, :, :3].astype(np.int16), ((1, 1), (1, 1), (0, 0)), mode="edge")
    rgb_i16 = arr[:, :, :3].astype(np.int16)
    all4_fg = fg & up & dn & lt & rt
    d_up = np.abs(rgb_i16 - pad_rgb_f[:-2, 1:-1]).max(axis=2)
    d_dn = np.abs(rgb_i16 - pad_rgb_f[2:, 1:-1]).max(axis=2)
    d_lt = np.abs(rgb_i16 - pad_rgb_f[1:-1, :-2]).max(axis=2)
    d_rt = np.abs(rgb_i16 - pad_rgb_f[1:-1, 2:]).max(axis=2)
    # Only flag speckles where neighbors themselves are relatively cohesive (< 35 diff across opposite pair)
    opp_h = np.abs(pad_rgb_f[1:-1, :-2] - pad_rgb_f[1:-1, 2:]).max(axis=2) < 35
    opp_v = np.abs(pad_rgb_f[:-2, 1:-1] - pad_rgb_f[2:, 1:-1]).max(axis=2) < 35
    color_speckles = all4_fg & (np.minimum(np.minimum(d_up, d_dn), np.minimum(d_lt, d_rt)) > 60) & (opp_h | opp_v)
    orphan_speckles = int((isolated_alpha | color_speckles).sum())

    flags: list[str] = []
    score = 100.0
    if unique_colors > int(max_palette):
        flags.append("pixel_palette_overflow")
        score -= min(24.0, float(unique_colors - int(max_palette)) * 0.6)
    if mixel_inconsistent:
        flags.append("mixel_inconsistent_scale")
        score -= 18.0
    if jaggy_ratio > 0.35 and l_corner_jaggies >= 12:
        flags.append("pixel_l_corner_jaggies")
        score -= 12.0
    if orphan_speckles >= 8:
        flags.append("pixel_orphan_speckles")
        score -= min(15.0, float(orphan_speckles))

    return {
        "unique_colors": unique_colors,
        "max_palette": int(max_palette),
        "estimated_pixel_size": estimated_pixel_size,
        "grid_align_ratio": round(best_align_ratio, 4),
        "mixel_inconsistent": mixel_inconsistent,
        "l_corner_jaggies": l_corner_jaggies,
        "jaggy_ratio": jaggy_ratio,
        "orphan_speckles": orphan_speckles,
        "flags": flags,
        "score": max(0, min(100, int(round(score)))),
    }


def _detect_interior_alpha_holes(fg: np.ndarray) -> dict[str, Any]:
    """Detect enclosed interior alpha punch-through holes while exempting valid anatomical negative spaces (leg arches/perimeter arm loops)."""
    fg_count = int(fg.sum())
    if fg_count <= 0:
        return {
            "flagged": False,
            "hole_count": 0,
            "total_hole_px": 0,
            "largest_hole_px": 0,
            "hole_pct_of_fg": 0.0,
            "exempt_negative_space_count": 0,
        }
    filled = ndimage.binary_fill_holes(fg)
    interior = filled & (~fg)
    labeled, num_features = ndimage.label(interior)
    if num_features <= 0:
        return {
            "flagged": False,
            "hole_count": 0,
            "total_hole_px": 0,
            "largest_hole_px": 0,
            "hole_pct_of_fg": 0.0,
            "exempt_negative_space_count": 0,
        }

    ys_fg, xs_fg = np.where(fg)
    y0_fg, y1_fg = int(ys_fg.min()), int(ys_fg.max())
    x0_fg, x1_fg = int(xs_fg.min()), int(xs_fg.max())
    bh_fg = max(1, y1_fg - y0_fg + 1)
    bw_fg = max(1, x1_fg - x0_fg + 1)

    counts = np.bincount(labeled.ravel())[1:]
    valid_ids = [idx + 1 for idx, sz in enumerate(counts) if int(sz) >= 4]
    hole_sizes: list[int] = []
    exempt_count = 0

    for cid in valid_ids:
        sz = int(counts[cid - 1])
        hy, hx = np.where(labeled == cid)
        cy_norm = (float(hy.mean()) - y0_fg) / float(bh_fg)
        cx_norm = (float(hx.mean()) - x0_fg) / float(bw_fg)
        h_h = int(hy.max() - hy.min() + 1)
        h_w = int(hx.max() - hx.min() + 1)
        solidity = float(sz) / float(max(1, h_h * h_w))
        # Exempt a single/pair of smooth anatomical gaps clearly outside the central torso core:
        # e.g., gap between legs (cy >= 0.66) or outer bow/staff/handle loop (near left/right silhouette wing)
        is_lower_leg_arch = cy_norm >= 0.66 and h_h >= h_w * 0.9 and solidity >= 0.45
        is_wing_loop = (cx_norm <= 0.24 or cx_norm >= 0.76) and solidity >= 0.50
        if len(valid_ids) <= 2 and (is_lower_leg_arch or is_wing_loop):
            exempt_count += 1
            continue
        hole_sizes.append(sz)

    hole_count = len(hole_sizes)
    total_hole_px = sum(hole_sizes)
    largest_hole_px = max(hole_sizes, default=0)
    hole_pct_of_fg = round(total_hole_px / max(1, fg_count) * 100.0, 2)
    flagged = bool(
        (largest_hole_px >= 48 and hole_pct_of_fg >= 0.8)
        or (hole_count >= 3 and total_hole_px >= 24)
        or (hole_pct_of_fg >= 2.0 and total_hole_px >= 32)
    )
    return {
        "flagged": flagged,
        "hole_count": hole_count,
        "total_hole_px": total_hole_px,
        "largest_hole_px": largest_hole_px,
        "hole_pct_of_fg": hole_pct_of_fg,
        "exempt_negative_space_count": exempt_count,
    }


def analyze_backdrop_seam_qa(im_or_path: Path | Image.Image) -> dict[str, Any]:
    """Measure horizontal seamless wrap quality on scrolling stage/parallax backdrops."""
    own = not isinstance(im_or_path, Image.Image)
    im = im_or_path.convert("RGB") if not own else Image.open(im_or_path).convert("RGB")
    try:
        arr = np.asarray(im, dtype=np.float32)
    finally:
        if own:
            im.close()
    h, w = arr.shape[:2]
    if w < 16 or h < 16:
        return {"seam_delta": 0.0, "band_jump_ratio": 1.0, "flagged": False, "flags": []}

    # 1px left-right wrap RGB MAD
    lr_delta = float(np.abs(arr[:, 0, :] - arr[:, -1, :]).mean())
    # Compare wrap-seam jump vs typical horizontal neighbor gradient inside the image
    inner_dx = float(np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean())
    band_w = max(2, min(6, w // 32))
    band_delta = float(np.abs(arr[:, :band_w, :].mean(axis=1) - arr[:, -band_w:, :].mean(axis=1)).mean())
    # Horizon / row-wise worst 20% slice jump (catches misaligned ground/sky lines)
    row_diffs = np.abs(arr[:, 0, :] - arr[:, -1, :]).mean(axis=1)
    p90_row_delta = float(np.percentile(row_diffs, 90))
    jump_ratio = round(lr_delta / max(1.5, inner_dx), 2)

    flags: list[str] = []
    if lr_delta > 26.0 or (band_delta > 28.0 and jump_ratio > 3.5):
        flags.append("backdrop_horizontal_seam")
    if p90_row_delta > 48.0 and jump_ratio > 2.8:
        flags.append("backdrop_horizon_mismatch")
    return {
        "seam_delta": round(lr_delta, 2),
        "band_delta": round(band_delta, 2),
        "p90_row_delta": round(p90_row_delta, 2),
        "band_jump_ratio": jump_ratio,
        "flagged": bool(flags),
        "flags": flags,
    }


_DYNAMIC_POSE_KINDS = frozenset({
    "attack_pose",
    "hurt_pose",
    "guard_block",
    "punch_strike",
    "kick_strike",
    "special_windup",
    "monster_roar",
    "ko_knockdown",
})


def _detect_ko_multi_figure(fg: np.ndarray, bbox_aspect: float | None) -> tuple[bool, dict[str, Any]]:
    """Detect standing-over-lying multi-figure silhouettes (e.g. victorious opponent above KO body)."""
    ys, xs = np.where(fg)
    if len(ys) < 32:
        return False, {"suspected": False, "top_span_ratio": 0.0, "bot_span_ratio": 0.0, "top_mass_frac": 0.0}
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    sub = fg[y0 : y1 + 1, x0 : x1 + 1]
    th = max(1, int(round(bh * 0.40)))
    mh = max(1, int(round(bh * 0.45)))
    bh0 = max(0, bh - th)
    top_xs = np.where(sub[:th].any(axis=0))[0]
    bot_xs = np.where(sub[bh0:].any(axis=0))[0]
    top_span = round((int(top_xs.max() - top_xs.min() + 1) / bw), 3) if len(top_xs) else 0.0
    bot_span = round((int(bot_xs.max() - bot_xs.min() + 1) / bw), 3) if len(bot_xs) else 0.0
    top_mass = round(float(sub[:mh].sum()) / max(1, int(sub.sum())), 3)
    ar = bbox_aspect if bbox_aspect is not None else round(bw / bh, 3)
    suspected = bool(ar < 1.45 and bot_span >= 0.78 and top_span <= 0.62 and top_mass >= 0.22)
    return suspected, {
        "suspected": suspected,
        "top_span_ratio": top_span,
        "bot_span_ratio": bot_span,
        "top_mass_frac": top_mass,
    }


_STILL_FORCE_FAIL_FLAGS = frozenset({"empty_foreground", "identity_mannequin_drift"})


_STILL_BLOCKED_PASS_FLAGS = frozenset({
    "edge_clipped",
    "empty_foreground",
    "insufficient_pose_change",
    "ko_not_horizontal",
    "ko_multi_figure_suspected",
    "pose_duplicate_collapse",
    "severe_color_drift",
    "missing_accent_feature",
    "structure_shift_review",
    "collage_multi_grid",
    "interior_alpha_holes",
    "identity_mannequin_drift",
})

_FULL_BLEED_ASSET_CATEGORIES = frozenset({
    "world_backdrop",
    "backdrop",
    "stage_backdrop",
    "world_tile",
})


def analyze_hero_identity_drift(
    cand_im_or_path: Path | Image.Image,
    ref_png_path: Path,
) -> dict[str, Any]:
    """Detect species/mannequin replacement where hero chroma vanishes and neutral tan/gray/alien hues take over."""
    own = not isinstance(cand_im_or_path, Image.Image)
    cand_im = Image.open(cand_im_or_path).convert("RGBA") if own else cand_im_or_path.convert("RGBA")
    try:
        with Image.open(ref_png_path) as rim:
            ref_im = rim.convert("RGBA")
            c_arr = np.asarray(cand_im, dtype=np.uint8)
            r_arr = np.asarray(ref_im, dtype=np.uint8)
    finally:
        if own:
            cand_im.close()

    def _fg_pts(arr: np.ndarray) -> np.ndarray:
        fg = arr[:, :, 3] > 24
        if int(fg.sum()) < 24:
            return np.zeros((0, 3), dtype=np.float32)
        op = arr[:, :, 3] >= 200
        er = ndimage.binary_erosion(op, iterations=1)
        mask = er if int(er.sum()) >= 32 else fg
        pts = arr[:, :, :3][mask].astype(np.float32)
        if len(pts) > 2500:
            step = max(1, len(pts) // 2500)
            pts = pts[::step][:2500]
        return pts

    c_pts = _fg_pts(c_arr)
    r_pts = _fg_pts(r_arr)
    if len(c_pts) < 16 or len(r_pts) < 16:
        return {
            "mannequin_or_species_drift": False,
            "hero_chroma_retention": 1.0,
            "alien_color_frac": 0.0,
            "mannequin_neutral_surge": 0.0,
            "ref_chroma_frac": 0.0,
        }

    try:
        from studio_runtime.pixel_editor import srgb_to_oklab  # noqa: PLC0415
    except ImportError:
        from pixel_editor import srgb_to_oklab  # type: ignore[no-redef]  # noqa: PLC0415

    r_lab = srgb_to_oklab(r_pts)
    c_lab = srgb_to_oklab(c_pts)
    r_chroma = np.hypot(r_lab[:, 1], r_lab[:, 2])
    c_chroma = np.hypot(c_lab[:, 1], c_lab[:, 2])

    def _is_neutral_or_wood(rgb_pts: np.ndarray, lab_pts: np.ndarray) -> float:
        chroma = np.hypot(lab_pts[:, 1], lab_pts[:, 2])
        rf, gf, bf = rgb_pts[:, 0] / 255.0, rgb_pts[:, 1] / 255.0, rgb_pts[:, 2] / 255.0
        mx = np.maximum(np.maximum(rf, gf), bf)
        mn = np.minimum(np.minimum(rf, gf), bf)
        sat = np.where(mx > 1e-5, (mx - mn) / np.maximum(mx, 1e-5), 0.0)
        # Warm tan/wooden mannequin region (hue in orange-tan + moderate saturation) or achromatic gray dummy
        warm_tan = (rf > gf) & (gf >= bf * 0.98) & (sat >= 0.12) & (sat <= 0.56) & (mx >= 0.28) & (mx <= 0.88) & (lab_pts[:, 1] < 0.09)
        achrom = (chroma < 0.055) & (lab_pts[:, 0] >= 0.22) & (lab_pts[:, 0] <= 0.88)
        return float((warm_tan | achrom).mean())

    r_neutral_frac = _is_neutral_or_wood(r_pts, r_lab)
    c_neutral_frac = _is_neutral_or_wood(c_pts, c_lab)
    mannequin_neutral_surge = max(0.0, c_neutral_frac - r_neutral_frac)

    ref_chr_mask = r_chroma >= 0.065
    ref_chroma_frac = float(ref_chr_mask.mean())

    # Subsample ref/cand into <= 24 OKLab representatives for fast vectorized distance
    r_rep = r_lab[:: max(1, len(r_lab) // 64)][:64]
    c_rep = c_lab[:: max(1, len(c_lab) // 64)][:64]
    d_c_to_r = np.sqrt(((c_lab[:, None, :] - r_rep[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    alien_color_frac = float((d_c_to_r > 0.22).mean())

    if int(ref_chr_mask.sum()) >= 8:
        r_chr_pts = r_lab[ref_chr_mask]
        c_chr_pts = c_lab[c_chroma >= 0.055]
        if len(c_chr_pts) == 0:
            hero_chroma_retention = 0.0
        else:
            c_chr_rep = c_chr_pts[:: max(1, len(c_chr_pts) // 64)][:64]
            d_chr = np.sqrt(((r_chr_pts[:, None, :] - c_chr_rep[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
            hero_chroma_retention = float((d_chr <= 0.16).mean())
    else:
        hero_chroma_retention = 1.0 - min(1.0, alien_color_frac)

    drift = bool(
        (ref_chroma_frac >= 0.22 and hero_chroma_retention < 0.30 and (alien_color_frac >= 0.26 or mannequin_neutral_surge >= 0.22))
        or (alien_color_frac >= 0.45 and hero_chroma_retention < 0.45)
        or (mannequin_neutral_surge >= 0.38 and ref_chroma_frac >= 0.20 and hero_chroma_retention < 0.45)
    )
    return {
        "mannequin_or_species_drift": drift,
        "hero_chroma_retention": round(hero_chroma_retention, 4),
        "alien_color_frac": round(alien_color_frac, 4),
        "mannequin_neutral_surge": round(mannequin_neutral_surge, 4),
        "ref_chroma_frac": round(ref_chroma_frac, 4),
    }


def _compute_still_grade(qa_score: int, flags: list[str]) -> str:
    if any(f in _STILL_FORCE_FAIL_FLAGS for f in flags):
        return "fail"
    if qa_score >= 80 and not any(f in _STILL_BLOCKED_PASS_FLAGS for f in flags):
        return "pass"
    if qa_score >= 55 and "empty_foreground" not in flags:
        return "warn"
    return "fail"


def analyze_still_qa(
    png_path: Path | Image.Image,
    ref_png_path: Path | None = None,
    pose_kind: str | None = None,
    *,
    terrain_colors: list[tuple[int, int, int]] | None = None,
    pixel_art: bool = False,
    max_palette: int = 32,
    anchor: str = "center",
    asset_category: str = "",
) -> dict[str, Any]:
    """Analyze a transparent still sprite PNG or Image for framing, alpha, palette, pose delta, 64px readability, and collage grids."""
    src_is_img = isinstance(png_path, Image.Image)
    rgba = png_path.convert("RGBA") if src_is_img else Image.open(png_path).convert("RGBA")
    bbox_aspect: float | None = None
    try:
        arr = np.asarray(rgba, dtype=np.uint8)
        alpha = arr[:, :, 3]
        fg = alpha > 24
        fg_count = int(fg.sum())
        foreground_pct = round(fg_count / max(1, alpha.size) * 100.0, 2)
        cat_low = str(asset_category or "").strip().lower()
        is_full_bleed = cat_low in _FULL_BLEED_ASSET_CATEGORIES

        clipped_edges: list[str] = []
        if fg_count > 0 and not is_full_bleed:
            ys_fg, xs_fg = np.where(fg)
            bbox_w = int(xs_fg.max() - xs_fg.min() + 1)
            bbox_h = int(ys_fg.max() - ys_fg.min() + 1)
            bbox_aspect = round(bbox_w / max(1, bbox_h), 3)
            if int(fg[0, :].sum()) > 3:
                clipped_edges.append("top")
            if int(fg[-1, :].sum()) > 3 and str(anchor or "center").strip().lower() != "bottom-center":
                clipped_edges.append("bottom")
            if int(fg[:, 0].sum()) > 3:
                clipped_edges.append("left")
            if int(fg[:, -1].sum()) > 3:
                clipped_edges.append("right")

        stray_islands, stray_pixels, _ = (0, 0, 0) if is_full_bleed else _count_stray_islands(fg)
        semi = (alpha >= 12) & (alpha <= 220)
        fringe_pct = 0.0 if is_full_bleed else (round(int(semi.sum()) / max(1, fg_count) * 100.0, 2) if fg_count > 0 else 0.0)

        palette_sim: float | None = None
        edge_structure_sim: float | None = None
        accent_retention: float | None = None
        canvas_mask_iou: float | None = None
        canvas_rgb_mad: float | None = None
        front_bilateral_symmetry: float | None = None
        identity_drift: dict[str, Any] | None = None

        if (
            not src_is_img
            and ref_png_path is not None
            and ref_png_path.is_file()
            and ref_png_path.resolve() != png_path.resolve()
        ):
            ref_feat = _get_ref_qa_features(ref_png_path)
            ha_cand = _compute_palette_hist(arr)
            hb_ref = ref_feat["palette_hist"]
            palette_sim = round(float(np.minimum(ha_cand, hb_ref).sum()), 4) if (ha_cand is not None and hb_ref is not None) else 0.0
            ha_edge = _compute_edge_grad_hist(rgba)
            hb_edge = ref_feat["edge_hist"]
            denom_edge = float(np.linalg.norm(ha_edge) * np.linalg.norm(hb_edge))
            edge_structure_sim = round(float(np.dot(ha_edge, hb_edge) / denom_edge), 4) if denom_edge > 1e-8 else 0.0
            accent_retention = compute_accent_retention(rgba, ref_png_path)
            delta = ci.compute_pose_change_vs_ref(png_path, ref_png_path)
            canvas_mask_iou = delta["canvas_mask_iou"]
            canvas_rgb_mad = delta["canvas_rgb_mad"]
            front_bilateral_symmetry = delta.get("front_bilateral_symmetry")
            identity_drift = analyze_hero_identity_drift(rgba, ref_png_path)

        gameplay_64 = analyze_gameplay_scale_readability(rgba, terrain_colors=terrain_colors)
        collage_chk = detect_collage_multi_grid(rgba)
        interior_holes = {"flagged": False, "hole_count": 0, "total_hole_px": 0, "largest_hole_px": 0, "hole_pct_of_fg": 0.0, "exempt_negative_space_count": 0} if is_full_bleed else _detect_interior_alpha_holes(fg)
        pixel_qa = analyze_pixel_art_quality(rgba, max_palette=max_palette) if pixel_art else None
        backdrop_seam = (
            analyze_backdrop_seam_qa(rgba)
            if cat_low in ("world_backdrop", "backdrop", "stage_backdrop")
            else None
        )
    finally:
        if not src_is_img:
            rgba.close()

    stem = "sprite" if src_is_img else png_path.stem
    inferred_pose = pose_kind or infer_pose_kind(stem.split("_style_")[0].split("_variant_")[0])
    flags: list[str] = []
    score = 100.0
    ko_multi_info: dict[str, Any] | None = None
    if fg_count == 0:
        flags.append("empty_foreground")
        score = 0.0
    else:
        if not is_full_bleed:
            if clipped_edges:
                flags.append("edge_clipped")
                score -= 18.0 * len(clipped_edges)
            if stray_islands >= 4 or stray_pixels >= 60:
                flags.append("stray_alpha_islands")
                score -= min(18.0, 2.5 * stray_islands + (6.0 if stray_pixels >= 250 else 0.0))
            if fringe_pct > 25.0:
                flags.append("alpha_fringe")
                score -= min(15.0, (fringe_pct - 25.0) * 0.6)
            if foreground_pct < 8.0:
                flags.append("subject_too_small")
                score -= 20.0
            elif foreground_pct > 82.0:
                flags.append("subject_too_large")
                score -= 15.0
        if palette_sim is not None and palette_sim < 0.35:
            flags.extend(["color_drift", "severe_color_drift"])
            score -= min(34.0, (0.45 - palette_sim) * 80.0)
        elif palette_sim is not None and palette_sim < 0.45:
            flags.append("color_drift")
            score -= min(22.0, (0.45 - palette_sim) * 70.0)
        if identity_drift is not None and identity_drift.get("mannequin_or_species_drift"):
            flags.append("identity_mannequin_drift")
            score -= 52.0
        is_dynamic_dup = bool(
            inferred_pose in _DYNAMIC_POSE_KINDS
            and canvas_mask_iou is not None
            and canvas_mask_iou >= 0.80
        )
        is_legacy_dup = bool(
            inferred_pose in POSE_KINDS
            and canvas_mask_iou is not None
            and canvas_rgb_mad is not None
            and canvas_mask_iou > 0.78
            and canvas_rgb_mad < 32.0
        )
        if is_dynamic_dup or is_legacy_dup:
            flags.append("insufficient_pose_change")
            score -= 26.0
        # Pose-aware edge-orientation threshold: horizontal KO rotates Sobel bins 90deg; high kicks/strikes shift silhouette
        if inferred_pose == "ko_knockdown":
            edge_thresh = 0.68
        elif inferred_pose in {"kick_strike", "punch_strike", "special_windup", "monster_roar"}:
            edge_thresh = 0.86
        else:
            edge_thresh = 0.94
        if edge_structure_sim is not None and edge_structure_sim < edge_thresh:
            flags.append("structure_shift_review")
            score -= 12.0
        if accent_retention is not None and accent_retention < 0.30:
            flags.append("missing_accent_feature")
            score -= 18.0
            if palette_sim is not None and palette_sim < 0.42 and accent_retention < 0.20:
                if "severe_color_drift" not in flags:
                    flags.append("severe_color_drift")
                    score -= 18.0
        if inferred_pose == "ko_knockdown":
            if bbox_aspect is not None and bbox_aspect < 1.05:
                flags.append("ko_not_horizontal")
                score -= 22.0
            ko_multi_suspected, ko_multi_info = _detect_ko_multi_figure(fg, bbox_aspect)
            if ko_multi_suspected:
                flags.append("ko_multi_figure_suspected")
                score -= 28.0
        if collage_chk.get("is_collage"):
            flags.append("collage_multi_grid")
            score -= 25.0
        if interior_holes.get("flagged"):
            flags.append("interior_alpha_holes")
            score -= min(
                30.0,
                12.0 + float(interior_holes.get("hole_pct_of_fg") or 0.0) * 2.5 + float(interior_holes.get("hole_count") or 0) * 2.0,
            )
        if gameplay_64.get("low_contrast_flag") and not is_full_bleed:
            flags.append("low_64px_terrain_contrast")
            score -= 12.0
        if pixel_qa is not None:
            for pflag in pixel_qa.get("flags", []):
                if pflag not in flags:
                    flags.append(pflag)
            score -= max(0.0, 100.0 - float(pixel_qa.get("score", 100))) * 0.6
        if backdrop_seam is not None and backdrop_seam.get("flagged"):
            for bflag in backdrop_seam.get("flags", []):
                if bflag not in flags:
                    flags.append(bflag)
            score -= 22.0

    qa_score = max(0, min(100, int(round(score))))
    qa_grade = _compute_still_grade(qa_score, flags)

    return {
        "qa_score": qa_score,
        "qa_grade": qa_grade,
        "technical_grade": qa_grade,
        "human_review_required": True,
        "qa_advisory": _build_advisory(qa_grade, flags),
        "qa_flags": flags,
        "qa_metrics": {
            "foreground_pct": foreground_pct,
            "clipped_edges": clipped_edges,
            "stray_islands": stray_islands,
            "stray_pixels": stray_pixels,
            "fringe_pct": fringe_pct,
            "palette_similarity": palette_sim,
            "edge_structure_sim": edge_structure_sim,
            "edge_structure_threshold": edge_thresh if fg_count > 0 else 0.94,
            "accent_retention": accent_retention,
            "canvas_mask_iou": canvas_mask_iou,
            "canvas_rgb_mad": canvas_rgb_mad,
            "front_bilateral_symmetry": front_bilateral_symmetry,
            "gameplay_scale_64px": gameplay_64,
            "collage_check": collage_chk,
            "interior_alpha_holes": interior_holes,
            **({"identity_drift": identity_drift} if identity_drift is not None else {}),
            **({"backdrop_seam": backdrop_seam} if backdrop_seam is not None else {}),
            **({"ko_aspect_ratio": bbox_aspect} if (inferred_pose == "ko_knockdown" and bbox_aspect is not None) else {}),
            **({"ko_multi_figure": ko_multi_info} if ko_multi_info is not None else {}),
            **({"pixel_qa": pixel_qa} if pixel_qa is not None else {}),
        },
        **({"pixel_qa": pixel_qa} if pixel_qa is not None else {}),
    }


def analyze_animation_qa(sheet_path: Path, anim_json: dict[str, Any]) -> dict[str, Any]:
    """Analyze a sprite sheet PNG for loop continuity, baseline stability, flash washout, and static tails."""
    frames_meta = anim_json.get("frames") or []
    if not frames_meta:
        return {
            "qa_score": 0,
            "qa_grade": "fail",
            "technical_grade": "fail",
            "human_review_required": True,
            "qa_advisory": "Needs human review: missing_frame_metadata",
            "qa_flags": ["missing_frame_metadata"],
            "qa_metrics": {},
        }

    frame_pils: list[Image.Image] = []
    frame_arrs: list[np.ndarray] = []
    frame_fgs: list[np.ndarray] = []
    areas: list[int] = []
    y_maxs: list[int] = []
    foot_xs: list[float] = []
    centroids: list[tuple[float, float]] = []
    stray_counts: list[int] = []
    high_luma_fracs: list[float] = []
    crop_hashes: list[str] = []
    boundary_bleeds: list[int] = []
    is_imported_sheet = str(anim_json.get("sourceKind") or "").strip() == "imported_sheet"
    preserve_sparse = bool(
        anim_json.get("preserveSparseAlpha")
        or anim_json.get("preserve_sparse_alpha")
        or str((anim_json.get("alphaIslandCleanup") or {}).get("mode") or "").strip().lower() == "off"
    )

    with Image.open(sheet_path) as sim:
        sheet_rgba = sim.convert("RGBA")
        for fr in frames_meta:
            x = int(fr.get("x", 0))
            y = int(fr.get("y", 0))
            w = int(fr.get("w", anim_json.get("cellWidth", 256)))
            h = int(fr.get("h", anim_json.get("cellHeight", 256)))
            crop = sheet_rgba.crop((x, y, x + w, y + h))
            arr = np.asarray(crop, dtype=np.uint8)
            crop_hashes.append(hashlib.sha256(arr.tobytes()).hexdigest())
            if "boundaryOpaquePixels" in fr and fr.get("boundaryOpaquePixels") is not None:
                boundary_bleeds.append(int(fr["boundaryOpaquePixels"]))
            elif is_imported_sheet:
                bm = arr[:, :, 3] > 128
                boundary_bleeds.append(int(bm[:, 0].sum() + bm[:, -1].sum() + bm[0, :].sum() + bm[-1, :].sum()))
            else:
                boundary_bleeds.append(0)
            fg = arr[:, :, 3] > 24
            frame_pils.append(crop)
            frame_arrs.append(arr)
            frame_fgs.append(fg)
            area = int(fg.sum())
            areas.append(area)
            ys, xs = np.where(fg)
            if len(ys):
                y_max_val = int(ys.max())
                y_maxs.append(y_max_val)
                foot_mask = ys >= (y_max_val - 12)
                f_xs = xs[foot_mask] if foot_mask.any() else xs
                foot_xs.append(float(f_xs.mean()))
                centroids.append((float(xs.mean()), float(ys.mean())))
                luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
                high_luma_fracs.append(float((fg & (luma > 220.0)).sum()) / area)
            else:
                y_maxs.append(h - 1)
                foot_xs.append(w / 2.0)
                centroids.append((w / 2.0, h / 2.0))
                high_luma_fracs.append(0.0)
            stray_c, _, _ = _count_stray_islands(fg)
            stray_counts.append(stray_c)

    cell_w = max(1, int(anim_json.get("cellWidth") or frame_arrs[0].shape[1]))
    n_frames = len(frame_arrs)

    wide_stance_frames = 0
    for fg_im in frame_fgs:
        f_ys, f_xs = np.where(fg_im)
        if len(f_ys):
            ym = int(f_ys.max())
            fm_xs = f_xs[f_ys >= (ym - 12)]
            if len(fm_xs) and int(fm_xs.max() - fm_xs.min()) > 0.35 * cell_w:
                wide_stance_frames += 1

    if n_frames >= 2:
        union_seam = frame_fgs[0] | frame_fgs[-1]
        if union_seam.any():
            diff_seam = np.abs(
                frame_arrs[0][union_seam].astype(np.float32)
                - frame_arrs[-1][union_seam].astype(np.float32)
            )
            loop_seam_diff = round(float(diff_seam.mean()), 2)
        else:
            loop_seam_diff = 0.0
    else:
        loop_seam_diff = 0.0

    centroid_jumps: list[float] = []
    frame_deltas: list[float] = []
    palette_sims: list[float] = []
    id_sims: list[float] = []
    ref_idx = next((idx for idx, a in enumerate(areas) if a >= 16), 0)
    h0_pal = _compute_palette_hist(frame_arrs[ref_idx]) if (n_frames >= 2 and areas[ref_idx] >= 16) else None
    h0_edge = _compute_edge_grad_hist(frame_pils[ref_idx]) if (n_frames >= 2 and areas[ref_idx] >= 16) else None
    ys0_fg, xs0_fg = np.where(frame_fgs[ref_idx]) if (n_frames >= 2 and areas[ref_idx] >= 16) else (np.empty(0), np.empty(0))
    ar0 = (
        float(xs0_fg.max() - xs0_fg.min() + 1) / max(1.0, float(ys0_fg.max() - ys0_fg.min() + 1))
        if len(xs0_fg)
        else 1.0
    )
    for i in range(1, n_frames):
        dx = centroids[i][0] - centroids[i - 1][0]
        dy = centroids[i][1] - centroids[i - 1][1]
        centroid_jumps.append(math.hypot(dx, dy))
        u = frame_fgs[i] | frame_fgs[i - 1]
        if u.any():
            d = np.abs(frame_arrs[i][u].astype(np.float32) - frame_arrs[i - 1][u].astype(np.float32))
            frame_deltas.append(float(d.mean()))
        else:
            frame_deltas.append(0.0)
        if areas[i] < 16 or h0_pal is None or h0_edge is None:
            continue
        hi_pal = _compute_palette_hist(frame_arrs[i])
        pal_sim = round(float(np.minimum(h0_pal, hi_pal).sum()), 4) if hi_pal is not None else 0.0
        palette_sims.append(pal_sim)
        hi_edge = _compute_edge_grad_hist(frame_pils[i])
        denom_e = float(np.linalg.norm(h0_edge) * np.linalg.norm(hi_edge))
        edge_sim = max(0.0, float(np.dot(h0_edge, hi_edge) / denom_e)) if denom_e > 1e-8 else 0.0
        ysi_fg, xsi_fg = np.where(frame_fgs[i])
        ari = (
            float(xsi_fg.max() - xsi_fg.min() + 1) / max(1.0, float(ysi_fg.max() - ysi_fg.min() + 1))
            if len(xsi_fg)
            else ar0
        )
        ar_sim = min(ari / max(1e-4, ar0), ar0 / max(1e-4, ari))
        id_sims.append(round(0.55 * pal_sim + 0.30 * edge_sim + 0.15 * ar_sim, 4))

    baseline_jitter_px = int(max(y_maxs) - min(y_maxs)) if y_maxs else 0
    max_centroid_jump_px = round(max(centroid_jumps) if centroid_jumps else 0.0, 2)
    mean_area = sum(areas) / max(1, len(areas))
    scale_pump_pct = round(((max(areas) - min(areas)) / max(1.0, mean_area)) * 100.0, 2) if areas else 0.0
    min_palette_sim = round(min(palette_sims) if palette_sims else 1.0, 4)
    min_identity_sim = round(min(id_sims) if id_sims else 1.0, 4)
    mean_identity_sim = round(sum(id_sims) / max(1, len(id_sims)), 4)
    max_stray_islands = int(max(stray_counts) if stray_counts else 0)
    mean_frame_delta = round(sum(frame_deltas) / max(1, len(frame_deltas)), 2) if frame_deltas else 0.0
    max_luma_spike_pct = round(max((f - high_luma_fracs[0]) * 100.0 for f in high_luma_fracs), 2) if high_luma_fracs else 0.0
    static_segment_ratio = round(
        sum(1 for d in frame_deltas if d < 1.5) / max(1, len(frame_deltas)), 3
    ) if frame_deltas else 0.0

    is_loop = bool(anim_json.get("loop", True))
    is_pingpong = bool(anim_json.get("pingpong", False))
    max_foot_x_slide_px = (
        round(max(abs(foot_xs[i] - foot_xs[i - 1]) for i in range(1, len(foot_xs))), 2)
        if len(foot_xs) >= 2
        else 0.0
    )

    rev_dup_ratio = 0.0
    if n_frames >= 6 and not is_pingpong:
        split = n_frames // 2
        trailing = range(split + 1, n_frames)
        rev_matches = 0
        for i in trailing:
            min_mad = 255.0
            for j in range(0, split + 1):
                u = frame_fgs[i] | frame_fgs[j]
                if not u.any():
                    continue
                mad_ij = float(np.abs(frame_arrs[i][u].astype(np.float32) - frame_arrs[j][u].astype(np.float32)).mean())
                if mad_ij < min_mad:
                    min_mad = mad_ij
            if min_mad < 2.5:
                rev_matches += 1
        rev_dup_ratio = round(rev_matches / max(1, len(list(trailing))), 3)

    duplicate_loop_endpoint = bool(
        is_loop and not is_pingpong and n_frames >= 4 and loop_seam_diff < 0.8 and mean_frame_delta >= 3.0
    )
    unique_frame_count = len(set(crop_hashes))
    duplicate_frame_count = max(0, n_frames - unique_frame_count)
    max_boundary_opaque_pixels = max(boundary_bleeds, default=0)

    flags: list[str] = []
    score = 100.0
    if max(areas, default=0) == 0:
        flags.append("empty_foreground")
        score = 0.0
    else:
        seam_pop = (
            is_loop
            and ((loop_seam_diff > max(28.0, mean_frame_delta * 2.2)) if is_pingpong else (loop_seam_diff > 24.0))
        )
        if seam_pop:
            flags.append("loop_seam_pop")
            score -= min(22.0, (loop_seam_diff - 24.0) * 0.7)
        if rev_dup_ratio > 0.35:
            flags.append("reversed_duplicate_recovery")
            score -= 30.0
        if duplicate_loop_endpoint:
            flags.append("duplicate_loop_endpoint")
            score -= 6.0
        if is_imported_sheet and duplicate_frame_count > 0 and not is_pingpong:
            flags.append("duplicate_frames")
            score -= min(25.0, duplicate_frame_count * 6.0)
        if is_imported_sheet and max_boundary_opaque_pixels > 0:
            flags.append("frame_boundary_bleed")
            score -= min(20.0, 6.0 + max_boundary_opaque_pixels * 0.25)
        jitter_limit = 6 if is_loop else 18
        if baseline_jitter_px > jitter_limit:
            flags.append("foot_slide")
            score -= min(18.0, (baseline_jitter_px - jitter_limit) * 1.5)
        clip_name_low = str(anim_json.get("name") or anim_json.get("clip_name") or sheet_path.stem).strip().lower()
        is_locomotion_or_aerial = any(
            tok in clip_name_low
            for tok in (
                "jump", "fly", "hover", "death", "ko", "knockdown",
                "walk", "run", "dash", "charge", "stampede", "lunge", "roll", "slide", "gallop", "trot", "crawl",
            )
        )
        is_wide_stance = wide_stance_frames >= max(2, n_frames // 4)
        foot_x_limit = max(10.0, round(0.08 * cell_w, 2))
        if (not is_locomotion_or_aerial) and (not is_wide_stance) and n_frames >= 3 and max_foot_x_slide_px > foot_x_limit:
            flags.append("foot_x_slide")
            score -= min(18.0, (max_foot_x_slide_px - foot_x_limit) * 0.9)
        if max_centroid_jump_px > 0.10 * cell_w:
            flags.append("frame_jump")
            score -= min(18.0, (max_centroid_jump_px - 0.10 * cell_w) * 0.8)
        scale_limit = 45.0 if (is_imported_sheet and not is_loop) else 30.0
        if scale_pump_pct > scale_limit:
            flags.append("scale_pumping")
            score -= min(15.0, (scale_pump_pct - scale_limit) * 0.5)
        if min_palette_sim < 0.50:
            flags.append("palette_drift")
            score -= min(22.0, (0.50 - min_palette_sim) * 60.0)
        if n_frames >= 2 and min_identity_sim < 0.52:
            flags.append("identity_drift")
            score -= min(24.0, (0.52 - min_identity_sim) * 70.0)
        if max_luma_spike_pct > 20.0:
            flags.append("overexposure_flash")
            score -= min(22.0, 12.0 + (max_luma_spike_pct - 20.0) * 0.4)
        if (not preserve_sparse) and max_stray_islands >= 5:
            flags.append("stray_alpha_islands")
            score -= min(12.0, (max_stray_islands - 4) * 2.0)
        is_active_motion_clip = any(
            tok in clip_name_low
            for tok in ("attack", "strike", "punch", "kick", "slash", "walk", "run", "jump", "dodge", "dash", "death", "ko", "hurt")
        )
        if mean_frame_delta < 1.5 and n_frames > 1:
            flags.append("static_animation")
            score -= 25.0
        elif is_active_motion_clip and mean_frame_delta < 3.0 and n_frames > 1:
            flags.append("insufficient_action_motion")
            score -= 26.0
        elif n_frames >= 6 and static_segment_ratio > 0.45:
            flags.append("static_tail_or_lead")
            score -= 12.0

    qa_score = max(0, min(100, int(round(score))))
    blocked_pass = {
        "empty_foreground",
        "static_animation",
        "insufficient_action_motion",
        "overexposure_flash",
        "reversed_duplicate_recovery",
    }
    if qa_score >= 80 and not any(f in blocked_pass for f in flags):
        qa_grade = "pass"
    elif qa_score >= 55 and "empty_foreground" not in flags:
        qa_grade = "warn"
    else:
        qa_grade = "fail"

    return {
        "qa_score": qa_score,
        "qa_grade": qa_grade,
        "technical_grade": qa_grade,
        "human_review_required": True,
        "qa_advisory": _build_advisory(qa_grade, flags),
        "qa_flags": flags,
        "qa_metrics": {
            "frame_count": n_frames,
            "loop": is_loop,
            "loop_seam_diff": loop_seam_diff,
            "baseline_jitter_px": baseline_jitter_px,
            "max_foot_x_slide_px": max_foot_x_slide_px,
            "max_centroid_jump_px": max_centroid_jump_px,
            "scale_pump_pct": scale_pump_pct,
            "min_palette_sim": min_palette_sim,
            "min_identity_sim": min_identity_sim,
            "mean_identity_sim": mean_identity_sim,
            "max_luma_spike_pct": max_luma_spike_pct,
            "static_segment_ratio": static_segment_ratio,
            "rev_dup_ratio": rev_dup_ratio,
            "duplicate_loop_endpoint": duplicate_loop_endpoint,
            "max_stray_islands": max_stray_islands,
            "mean_frame_delta": mean_frame_delta,
            "unique_frame_count": unique_frame_count,
            "duplicate_frame_count": duplicate_frame_count,
            "max_boundary_opaque_pixels": max_boundary_opaque_pixels,
            "preserve_sparse_alpha": preserve_sparse,
            "source_kind": "imported_sheet" if is_imported_sheet else "native",
        },
    }


def _grid_fallback(name: str, sheet_path: Path, asset: dict[str, Any]) -> dict[str, Any]:
    with Image.open(sheet_path) as im:
        sw, sh = im.size
    cols = 4 if sw >= 512 and sw % 4 == 0 else 1
    cw = max(1, sw // cols)
    rows = max(1, sh // cw) if sh % cw == 0 else 1
    ch = max(1, sh // rows)
    return {
        "name": name,
        "cellWidth": cw,
        "cellHeight": ch,
        "loop": True,
        "frames": [{"index": r * cols + c, "x": c * cw, "y": r * ch, "w": cw, "h": ch} for r in range(rows) for c in range(cols)],
    }


def run_job_qa_sync(
    job_dir: Path,
    assets: list[dict[str, Any]],
    ref_hero_path: Path | None = None,
    force: bool = False,
    enable_vlm: bool = False,
) -> dict[str, Any]:
    """Compute and persist `qa_report.json` for all ready assets inside a studio job."""
    report_path = job_dir / "qa_report.json"
    cached_assets: dict[str, dict[str, Any]] = {}
    if report_path.is_file() and not force:
        try:
            raw = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(raw.get("assets"), dict):
                cached_assets = raw["assets"]
        except Exception:
            cached_assets = {}

    manifest_anchor = "center"
    manifest_pixel_art = False
    manifest_max_palette = 48
    manifest_asset_category = ""
    m_path = job_dir / "manifest.json"
    if m_path.is_file():
        try:
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            defaults = m_data.get("defaults") or {}
            manifest_anchor = str(defaults.get("anchor") or "center").strip().lower()
            px_grid = int(defaults.get("pixelArt") or defaults.get("pixelArtGrid") or 0)
            prof_raw = str(defaults.get("profile") or m_data.get("profile") or "").strip()
            prof_low = prof_raw.lower()
            manifest_pixel_art = px_grid > 0 or ("pixel" in prof_low)
            raw_px_colors = defaults.get("pixelColors")
            prof_cat = str(defaults.get("assetCategory") or "").strip().lower()
            if prof_raw and (raw_px_colors is None or not prof_cat):
                p_cand = Path(prof_raw)
                if not p_cand.is_file():
                    p_cand = Path(__file__).resolve().parent.parent / "profiles" / p_cand.name
                if p_cand.is_file():
                    try:
                        p_json = json.loads(p_cand.read_text(encoding="utf-8"))
                        if raw_px_colors is None and p_json.get("pixelColors") is not None:
                            raw_px_colors = p_json.get("pixelColors")
                        if not prof_cat and p_json.get("assetCategory"):
                            prof_cat = str(p_json.get("assetCategory") or "").strip().lower()
                    except Exception:
                        pass
            manifest_max_palette = max(8, min(256, int(raw_px_colors if raw_px_colors is not None else 48)))
            if not prof_cat and str(defaults.get("cutout") or "").strip().lower() == "none":
                if "backdrop" in prof_low or "stage" in prof_low:
                    prof_cat = "world_backdrop"
                elif "tile" in prof_low or "terrain" in prof_low:
                    prof_cat = "world_tile"
            manifest_asset_category = prof_cat
        except Exception:
            manifest_anchor = "center"
            manifest_pixel_art = False
            manifest_max_palette = 48
            manifest_asset_category = ""

    ref_key = str(ref_hero_path) if ref_hero_path and ref_hero_path.is_file() else ""
    results: dict[str, dict[str, Any]] = {}
    still_siblings: list[tuple[str, Path, str]] = []

    for asset in assets:
        if asset.get("status") != "ready":
            continue
        aid = str(asset["id"])
        kind = asset.get("kind")
        if kind == "still":
            target = job_dir / str(asset["file"])
            if not target.is_file():
                continue
            st = target.stat()
            mtime_ns = st.st_mtime_ns
            fsize = st.st_size
            prev = cached_assets.get(aid)
            is_pixel_still = manifest_pixel_art or ("_pixel" in target.name.lower())
            pk = infer_pose_kind(str(asset.get("name") or ""))
            eff_cat = str(asset.get("asset_category") or manifest_asset_category or "").strip().lower()
            if (
                not force
                and isinstance(prev, dict)
                and prev.get("_qa_ver") == QA_FORMAT_VERSION
                and prev.get("_mtime_ns") == mtime_ns
                and ("_size" not in prev or prev.get("_size") == fsize)
                and prev.get("_ref_hero", "") == ref_key
                and not (enable_vlm and not prev.get("vlm_semantic"))
                and not (is_pixel_still and (prev.get("qa_metrics") or {}).get("pixel_qa") is None)
            ):
                results[aid] = prev
            else:
                qa = analyze_still_qa(
                    target,
                    ref_png_path=ref_hero_path if ref_key else None,
                    pose_kind=pk,
                    pixel_art=is_pixel_still,
                    max_palette=manifest_max_palette,
                    anchor=str(asset.get("anchor") or manifest_anchor),
                    asset_category=eff_cat,
                )
                if enable_vlm:
                    vlm_res = run_vlm_semantic_qa(target, prompt_hint=str(asset.get("name") or ""))
                    qa["vlm_semantic"] = vlm_res
                    if vlm_res.get("available"):
                        sem_bad = [
                            k for k in (
                                "single_isolated_subject",
                                "valid_anatomy",
                                "matches_perspective",
                                "zero_background_frame",
                                "zero_collage_grid",
                            )
                            if not bool(vlm_res.get(k, True))
                        ]
                        for b in sem_bad:
                            flag_n = f"vlm_{b}"
                            if flag_n not in qa["qa_flags"]:
                                qa["qa_flags"].append(flag_n)
                                qa["qa_score"] = max(0, int(qa["qa_score"]) - 20)
                        qa["qa_grade"] = _compute_still_grade(int(qa["qa_score"]), list(qa["qa_flags"]))
                        qa["technical_grade"] = qa["qa_grade"]
                        qa["qa_advisory"] = _build_advisory(qa["qa_grade"], qa["qa_flags"])
                qa["_qa_ver"] = QA_FORMAT_VERSION
                qa["_mtime_ns"] = mtime_ns
                qa["_size"] = fsize
                qa["_ref_hero"] = ref_key
                results[aid] = qa
            if pk in _DYNAMIC_POSE_KINDS:
                still_siblings.append((aid, target, pk))
        elif kind == "animation":
            name = str(asset["name"])
            sheet_p = job_dir / f"{name}_sheet.png"
            if not sheet_p.is_file():
                continue
            st = sheet_p.stat()
            mtime_ns = st.st_mtime_ns
            fsize = st.st_size
            prev = cached_assets.get(aid)
            if (
                not force
                and isinstance(prev, dict)
                and prev.get("_qa_ver") == QA_FORMAT_VERSION
                and prev.get("_mtime_ns") == mtime_ns
                and ("_size" not in prev or prev.get("_size") == fsize)
            ):
                results[aid] = prev
            else:
                anim_json_p = job_dir / f"{name}_animation.json"
                if anim_json_p.is_file():
                    anim_json = json.loads(anim_json_p.read_text(encoding="utf-8"))
                else:
                    anim_json = _grid_fallback(name, sheet_p, asset)
                qa = analyze_animation_qa(sheet_p, anim_json)
                qa["_qa_ver"] = QA_FORMAT_VERSION
                qa["_mtime_ns"] = mtime_ns
                qa["_size"] = fsize
                results[aid] = qa

    if len(still_siblings) >= 2:
        sib_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def _load_128(p: Path) -> tuple[np.ndarray, np.ndarray]:
            k = str(p)
            if k not in sib_cache:
                with Image.open(p) as sim:
                    arr128 = np.asarray(
                        sim.convert("RGBA").resize((128, 128), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                sib_cache[k] = (arr128, arr128[:, :, 3] > 24)
            return sib_cache[k]

        for i in range(len(still_siblings)):
            aid_i, path_i, pk_i = still_siblings[i]
            arr_i, fg_i = _load_128(path_i)
            for j in range(i + 1, len(still_siblings)):
                aid_j, path_j, pk_j = still_siblings[j]
                if pk_i == pk_j:
                    continue
                arr_j, fg_j = _load_128(path_j)
                union = fg_i | fg_j
                if not union.any():
                    continue
                pair_iou = float((fg_i & fg_j).sum()) / float(union.sum())
                pair_mad = float(
                    np.abs(
                        arr_i[:, :, :3][union].astype(np.float32)
                        - arr_j[:, :, :3][union].astype(np.float32)
                    ).mean()
                )
                if pair_iou >= 0.86 or (pair_iou >= 0.82 and pair_mad < 24.0):
                    qa_j = results.get(aid_j)
                    if isinstance(qa_j, dict) and "pose_duplicate_collapse" not in qa_j.get("qa_flags", []):
                        qa_j.setdefault("qa_flags", []).append("pose_duplicate_collapse")
                        qa_j["qa_score"] = max(0, int(qa_j.get("qa_score", 100)) - 24)
                        qm = qa_j.setdefault("qa_metrics", {})
                        qm["duplicate_of"] = aid_i
                        qm["duplicate_iou"] = round(pair_iou, 4)
                        qa_j["qa_grade"] = _compute_still_grade(int(qa_j["qa_score"]), list(qa_j["qa_flags"]))
                        qa_j["technical_grade"] = qa_j["qa_grade"]
                        qa_j["qa_advisory"] = _build_advisory(qa_j["qa_grade"], qa_j["qa_flags"])

    counts = {"pass": 0, "warn": 0, "fail": 0}
    scores: list[int] = []
    for qa in results.values():
        g = str(qa.get("qa_grade") or "warn")
        counts[g] = counts.get(g, 0) + 1
        if qa.get("qa_score") is not None:
            scores.append(int(qa["qa_score"]))

    summary = {
        "total_checked": len(results),
        "pass": counts["pass"],
        "warn": counts["warn"],
        "fail": counts["fail"],
        "avg_score": round(sum(scores) / len(scores), 1) if scores else None,
        "human_review_required": True,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    payload = {"summary": summary, "assets": results}
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(report_path, payload)
    return payload
