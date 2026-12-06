"""Native Pixel-Art Drawing, Palette Remapping, Dithering & Tone Curve Editor."""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, UnidentifiedImageError
from scipy import ndimage

try:
    from studio_runtime import birefnet_cutout, directional_character, refinement, resource_locks, ui_kit, version_history, vfx_kit, world_kit
except ImportError:
    import birefnet_cutout  # type: ignore[no-redef]
    import directional_character  # type: ignore[no-redef]
    import refinement  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]
    import ui_kit  # type: ignore[no-redef]
    import version_history  # type: ignore[no-redef]
    import vfx_kit  # type: ignore[no-redef]
    import world_kit  # type: ignore[no-redef]

_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _save_png_atomic(im: Image.Image, path: Path) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_save_png(im, path)


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def _encode_png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_png_b64(raw: str) -> Image.Image:
    s = str(raw or "").strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    s = re.sub(r"\s+", "", s)
    if not s:
        raise ValueError("Empty base64 PNG payload in canvas_png_b64")
    try:
        raw_bytes = base64.b64decode(s, validate=True)
        with Image.open(io.BytesIO(raw_bytes)) as im:
            return im.convert("RGBA")
    except (ValueError, binascii.Error, OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Invalid base64 PNG payload in canvas_png_b64: {exc}") from exc


def parse_color(raw: Any, fallback: tuple[int, int, int, int] = (255, 255, 255, 255)) -> tuple[int, int, int, int]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        r = max(0, min(255, int(raw[0])))
        g = max(0, min(255, int(raw[1])))
        b = max(0, min(255, int(raw[2])))
        a = max(0, min(255, int(raw[3]))) if len(raw) >= 4 else 255
        return (r, g, b, a)
    s = str(raw or "").strip().lower()
    if s in ("transparent", "none", "erase"):
        return (0, 0, 0, 0)
    s_hex = s.lstrip("#")
    if len(s_hex) == 6 and re.match(r"^[0-9a-f]{6}$", s_hex):
        return (int(s_hex[0:2], 16), int(s_hex[2:4], 16), int(s_hex[4:6], 16), 255)
    if len(s_hex) == 8 and re.match(r"^[0-9a-f]{8}$", s_hex):
        return (int(s_hex[0:2], 16), int(s_hex[2:4], 16), int(s_hex[4:6], 16), int(s_hex[6:8], 16))
    return fallback


# --- Palette Extraction ---


def extract_palette(im: Image.Image, max_colors: int = 32) -> dict[str, Any]:
    """Return dominant sorted hex/RGBA palette entries across opaque foreground pixels."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    fg = arr[arr[:, :, 3] > 0]
    total_fg = int(fg.shape[0])
    if total_fg == 0:
        return {"colors": [], "unique_colors": 0, "opaque_pixels": 0}

    rgb = fg[:, :3].astype(np.uint32)
    packed = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    vals, counts = np.unique(packed, return_counts=True)
    order = np.argsort(-counts)
    vals_s = vals[order]
    counts_s = counts[order]
    unique_total = int(vals_s.size)

    cap = max(2, min(128, int(max_colors)))
    if unique_total <= cap:
        colors_out = []
        for v, c in zip(vals_s.tolist(), counts_s.tolist()):
            r, g, b = (v >> 16) & 255, (v >> 8) & 255, v & 255
            colors_out.append({
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgba": [r, g, b, 255],
                "count": int(c),
                "pct": round(100.0 * c / total_fg, 2),
            })
        return {"colors": colors_out, "unique_colors": unique_total, "opaque_pixels": total_fg}

    # Quantize down to cap swatches uniformly across entire opaque foreground sample
    step = max(1, fg.shape[0] // 4096)
    samp = fg[::step, :3][:4096]
    side = int(np.ceil(np.sqrt(samp.shape[0])))
    pad_n = side * side - samp.shape[0]
    if pad_n > 0:
        samp = np.vstack([samp, np.repeat(samp[-1:], pad_n, axis=0)])
    q_im = Image.fromarray(samp.reshape(side, side, 3), "RGB").quantize(
        colors=cap, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    pal_raw = q_im.getpalette() or []
    swatches: list[tuple[int, int, int]] = []
    seen_hex: set[str] = set()
    for i in range(0, min(len(pal_raw), cap * 3), 3):
        rgb_t = (int(pal_raw[i]), int(pal_raw[i + 1]), int(pal_raw[i + 2]))
        hx = f"#{rgb_t[0]:02X}{rgb_t[1]:02X}{rgb_t[2]:02X}"
        if hx not in seen_hex:
            seen_hex.add(hx)
            swatches.append(rgb_t)

    sw_arr = np.array(swatches, dtype=np.float32)
    fg_rgb = fg[:, :3].astype(np.float32)
    # Chunked nearest bucket tally
    bucket_counts = np.zeros(len(swatches), dtype=np.int64)
    for idx in range(0, fg_rgb.shape[0], 65536):
        chunk = fg_rgb[idx:idx + 65536]
        d2 = ((chunk[:, None, :] - sw_arr[None, :, :]) ** 2).sum(axis=2)
        nearest = np.argmin(d2, axis=1)
        np.add.at(bucket_counts, nearest, 1)

    ord_idx = np.argsort(-bucket_counts)
    colors_out = []
    for k in ord_idx.tolist():
        c = int(bucket_counts[k])
        if c <= 0:
            continue
        r, g, b = swatches[k]
        colors_out.append({
            "hex": f"#{r:02X}{g:02X}{b:02X}",
            "rgba": [r, g, b, 255],
            "count": c,
            "pct": round(100.0 * c / total_fg, 2),
        })
    return {"colors": colors_out, "unique_colors": unique_total, "opaque_pixels": total_fg}


# --- Integer Crisp Pixel-Art Drawing Primitives ---


def _sym_coords(
    x: int,
    y: int,
    w: int,
    h: int,
    sym_x: bool,
    sym_y: bool,
    sym_axis_x: int | None = None,
    sym_axis_y: int | None = None,
) -> list[tuple[int, int]]:
    mx = (2 * int(sym_axis_x) - x) if sym_axis_x is not None else (w - 1 - x)
    my = (2 * int(sym_axis_y) - y) if sym_axis_y is not None else (h - 1 - y)
    xs = [x, mx] if sym_x else [x]
    ys = [y, my] if sym_y else [y]
    pts: list[tuple[int, int]] = []
    for px in xs:
        for py in ys:
            if 0 <= px < w and 0 <= py < h and (px, py) not in pts:
                pts.append((px, py))
    return pts


def _stamp_pixel(
    arr: np.ndarray,
    x: int,
    y: int,
    rgba: tuple[int, int, int, int],
    size: int = 1,
    sym_x: bool = False,
    sym_y: bool = False,
    sym_axis_x: int | None = None,
    sym_axis_y: int | None = None,
) -> None:
    h, w = arr.shape[:2]
    rad0 = -(max(1, int(size)) // 2)
    rad1 = rad0 + max(1, int(size))
    for cx, cy in _sym_coords(x, y, w, h, sym_x, sym_y, sym_axis_x=sym_axis_x, sym_axis_y=sym_axis_y):
        x0, x1 = max(0, cx + rad0), min(w, cx + rad1)
        y0, y1 = max(0, cy + rad0), min(h, cy + rad1)
        if x1 > x0 and y1 > y0:
            arr[y0:y1, x0:x1] = rgba


def prune_l_corners(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Remove redundant cardinal L-corner staircase pixels from a 1px pixel-art stroke."""
    pts: list[tuple[int, int]] = []
    for pt in points:
        p = (int(pt[0]), int(pt[1]))
        if not pts or pts[-1] != p:
            pts.append(p)
    if len(pts) < 3:
        return pts
    out: list[tuple[int, int]] = [pts[0]]
    i = 1
    while i < len(pts) - 1:
        prev_p = out[-1]
        cur_p = pts[i]
        next_p = pts[i + 1]
        if (
            (abs(cur_p[0] - prev_p[0]) + abs(cur_p[1] - prev_p[1]) == 1)
            and (abs(next_p[0] - cur_p[0]) + abs(next_p[1] - cur_p[1]) == 1)
            and abs(next_p[0] - prev_p[0]) == 1
            and abs(next_p[1] - prev_p[1]) == 1
        ):
            i += 1
            continue
        out.append(cur_p)
        i += 1
    out.append(pts[-1])
    return out


def draw_pixel_point(
    arr: np.ndarray,
    x: int,
    y: int,
    rgba: tuple[int, int, int, int],
    *,
    size: int = 1,
    symmetry_x: bool = False,
    symmetry_y: bool = False,
    symmetry_axis_x: int | None = None,
    symmetry_axis_y: int | None = None,
) -> np.ndarray:
    _stamp_pixel(
        arr, int(x), int(y), rgba,
        size=size, sym_x=symmetry_x, sym_y=symmetry_y,
        sym_axis_x=symmetry_axis_x, sym_axis_y=symmetry_axis_y,
    )
    return arr


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Return ordered 8-connected integer grid coordinates along a Bresenham segment."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    cx, cy = x0, y0
    pts: list[tuple[int, int]] = []
    while True:
        pts.append((cx, cy))
        if cx == x1 and cy == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            cx += sx
        if e2 <= dx:
            err += dx
            cy += sy
    return pts


def draw_bresenham_line(
    arr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgba: tuple[int, int, int, int],
    *,
    size: int = 1,
    symmetry_x: bool = False,
    symmetry_y: bool = False,
    symmetry_axis_x: int | None = None,
    symmetry_axis_y: int | None = None,
) -> np.ndarray:
    for cx, cy in bresenham_line(x0, y0, x1, y1):
        _stamp_pixel(
            arr, cx, cy, rgba,
            size=size, sym_x=symmetry_x, sym_y=symmetry_y,
            sym_axis_x=symmetry_axis_x, sym_axis_y=symmetry_axis_y,
        )
    return arr


def draw_pixel_rect(
    arr: np.ndarray,
    x: int,
    y: int,
    rw: int,
    rh: int,
    rgba: tuple[int, int, int, int],
    *,
    filled: bool = True,
    symmetry_x: bool = False,
    symmetry_y: bool = False,
    symmetry_axis_x: int | None = None,
    symmetry_axis_y: int | None = None,
) -> np.ndarray:
    x, y, rw, rh = int(x), int(y), int(rw), int(rh)
    if rw < 0:
        x += rw
        rw = -rw
    if rh < 0:
        y += rh
        rh = -rh
    rw = max(1, rw)
    rh = max(1, rh)
    if filled:
        for yy in range(y, y + rh):
            for xx in range(x, x + rw):
                _stamp_pixel(
                    arr, xx, yy, rgba, size=1, sym_x=symmetry_x, sym_y=symmetry_y,
                    sym_axis_x=symmetry_axis_x, sym_axis_y=symmetry_axis_y,
                )
    else:
        draw_bresenham_line(arr, x, y, x + rw - 1, y, rgba, symmetry_x=symmetry_x, symmetry_y=symmetry_y, symmetry_axis_x=symmetry_axis_x, symmetry_axis_y=symmetry_axis_y)
        draw_bresenham_line(arr, x, y + rh - 1, x + rw - 1, y + rh - 1, rgba, symmetry_x=symmetry_x, symmetry_y=symmetry_y, symmetry_axis_x=symmetry_axis_x, symmetry_axis_y=symmetry_axis_y)
        draw_bresenham_line(arr, x, y, x, y + rh - 1, rgba, symmetry_x=symmetry_x, symmetry_y=symmetry_y, symmetry_axis_x=symmetry_axis_x, symmetry_axis_y=symmetry_axis_y)
        draw_bresenham_line(arr, x + rw - 1, y, x + rw - 1, y + rh - 1, rgba, symmetry_x=symmetry_x, symmetry_y=symmetry_y, symmetry_axis_x=symmetry_axis_x, symmetry_axis_y=symmetry_axis_y)
    return arr


def draw_pixel_ellipse(
    arr: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    rgba: tuple[int, int, int, int],
    *,
    filled: bool = True,
    symmetry_x: bool = False,
    symmetry_y: bool = False,
    symmetry_axis_x: int | None = None,
    symmetry_axis_y: int | None = None,
) -> np.ndarray:
    cx, cy = int(cx), int(cy)
    rx, ry = max(1, abs(int(rx))), max(1, abs(int(ry)))
    if filled:
        for dy in range(-ry, ry + 1):
            for dx in range(-rx, rx + 1):
                if (dx / float(rx)) ** 2 + (dy / float(ry)) ** 2 <= 1.0:
                    _stamp_pixel(
                        arr, cx + dx, cy + dy, rgba, size=1,
                        sym_x=symmetry_x, sym_y=symmetry_y,
                        sym_axis_x=symmetry_axis_x, sym_axis_y=symmetry_axis_y,
                    )
        return arr

    # Exact midpoint integer ellipse outline (1px thin, gap-free)
    rx2, ry2 = rx * rx, ry * ry
    two_rx2, two_ry2 = 2 * rx2, 2 * ry2
    x, y = 0, ry
    px, py = 0, two_rx2 * y

    def _plot4(ox: int, oy: int) -> None:
        for sx_i, sy_i in ((cx + ox, cy + oy), (cx - ox, cy + oy), (cx + ox, cy - oy), (cx - ox, cy - oy)):
            _stamp_pixel(
                arr, sx_i, sy_i, rgba, size=1,
                sym_x=symmetry_x, sym_y=symmetry_y,
                sym_axis_x=symmetry_axis_x, sym_axis_y=symmetry_axis_y,
            )

    _plot4(x, y)
    p = round(ry2 - (rx2 * ry) + (0.25 * rx2))
    while px < py:
        x += 1
        px += two_ry2
        if p < 0:
            p += ry2 + px
        else:
            y -= 1
            py -= two_rx2
            p += ry2 + px - py
        _plot4(x, y)
    p = round(ry2 * ((x + 0.5) ** 2) + rx2 * ((y - 1) ** 2) - rx2 * ry2)
    while y > 0:
        y -= 1
        py -= two_rx2
        if p > 0:
            p += rx2 - py
        else:
            x += 1
            px += two_ry2
            p += rx2 - py + px
        _plot4(x, y)
    return arr


_CONN4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def flood_fill_rgba(
    arr: np.ndarray,
    sx: int,
    sy: int,
    rgba: tuple[int, int, int, int],
    *,
    tolerance: int = 0,
    symmetry_x: bool = False,
    symmetry_y: bool = False,
    symmetry_axis_x: int | None = None,
    symmetry_axis_y: int | None = None,
) -> np.ndarray:
    h, w = arr.shape[:2]
    tol = max(0, min(64, int(tolerance)))
    seeds = _sym_coords(int(sx), int(sy), w, h, symmetry_x, symmetry_y, sym_axis_x=symmetry_axis_x, sym_axis_y=symmetry_axis_y)
    fill_px = np.array(rgba, dtype=np.uint8)
    arr_i16 = arr.astype(np.int16)
    for seed_x, seed_y in seeds:
        target = arr[seed_y, seed_x].astype(np.int16)
        if np.array_equal(arr[seed_y, seed_x], fill_px):
            continue
        match = np.abs(arr_i16 - target).max(axis=2) <= tol
        labels, _ = ndimage.label(match, structure=_CONN4)
        lbl = int(labels[seed_y, seed_x])
        if lbl > 0:
            region = labels == lbl
            arr[region] = fill_px
            arr_i16[region] = fill_px
    return arr


# --- Palette Swap, Ordered Bayer / Floyd-Steinberg Dither, & Cardinal Outlines ---


def apply_palette_remap(
    im: Image.Image,
    color_map: dict[str, str],
    tolerance: int = 0,
) -> Image.Image:
    """Remap source hex colors onto target hex/transparent colors without cascading over prior swaps."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    if not color_map:
        return rgba
    orig_rgb = arr[:, :, :3].copy()
    orig_fg = arr[:, :, 3] > 0
    tol = max(0, min(64, int(tolerance)))
    for src_hex, dst_hex in color_map.items():
        sr, sg, sb, sa = parse_color(src_hex)
        dr, dg, db, da = parse_color(dst_hex)
        if sa == 0:
            continue
        diff = np.abs(orig_rgb.astype(np.int16) - np.array([sr, sg, sb], dtype=np.int16)).max(axis=2)
        hit = orig_fg & (diff <= tol)
        if str(dst_hex).strip().lower() in ("transparent", "none", "erase"):
            arr[hit] = (0, 0, 0, 0)
        elif str(dst_hex).strip().lstrip("#").__len__() == 8:
            arr[hit] = (dr, dg, db, da)
        else:
            arr[hit, 0] = dr
            arr[hit, 1] = dg
            arr[hit, 2] = db
    arr[arr[:, :, 3] == 0, :3] = 0
    return Image.fromarray(arr, "RGBA")


def srgb_to_oklab(rgb_f: np.ndarray) -> np.ndarray:
    """Convert float sRGB (..., 3) in [0, 255] to OKLab (..., 3)."""
    c = np.clip(rgb_f.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, np.power(np.maximum(c + 0.055, 0.0) / 1.055, 2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = np.cbrt(np.maximum(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b))
    m = np.cbrt(np.maximum(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b))
    s = np.cbrt(np.maximum(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    b_ok = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return np.stack([L, a, b_ok], axis=-1).astype(np.float32)


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab (..., 3) back to float sRGB (..., 3) in [0, 255]."""
    L, a, b_ok = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b_ok
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_ok
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_ok
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.maximum(lin, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0).astype(np.float32)


def _nearest_palette_rgb(pix_rgb: np.ndarray, pal_rgb: np.ndarray) -> np.ndarray:
    """Return index of perceptually closest swatch per row in pix_rgb (N, 3) in bounded-memory chunks."""
    n = pix_rgb.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.intp)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    chunk_sz = 65536
    if n <= chunk_sz:
        d = ((pix_rgb[:, None, :] - pal_rgb[None, :, :]) ** 2) * weights[None, None, :]
        return np.argmin(d.sum(axis=2), axis=1)
    out = np.empty(n, dtype=np.intp)
    pal_b = pal_rgb[None, :, :]
    w_b = weights[None, None, :]
    for start in range(0, n, chunk_sz):
        end = min(n, start + chunk_sz)
        d = ((pix_rgb[start:end, None, :] - pal_b) ** 2) * w_b
        out[start:end] = np.argmin(d.sum(axis=2), axis=1)
    return out


def _nearest_palette_oklab(pix_rgb: np.ndarray, pal_rgb: np.ndarray) -> np.ndarray:
    """Return index of closest swatch per row in pix_rgb (N, 3) using perceptual OKLab distance."""
    n = pix_rgb.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.intp)
    pal_lab = srgb_to_oklab(pal_rgb)[None, :, :]
    chunk_sz = 65536
    out = np.empty(n, dtype=np.intp)
    for start in range(0, n, chunk_sz):
        end = min(n, start + chunk_sz)
        p_lab = srgb_to_oklab(pix_rgb[start:end])[:, None, :]
        d2 = ((p_lab - pal_lab) ** 2).sum(axis=2)
        out[start:end] = np.argmin(d2, axis=1)
    return out


def quantize_oklab_kcentroid(
    frames: Image.Image | list[Image.Image],
    n_colors: int = 32,
    *,
    max_iters: int = 12,
    alpha_cutoff: int = 128,
    lock_to_first_frame: bool = False,
) -> tuple[list[str], list[Image.Image]]:
    """Build a single shared OKLab k-means palette across one or more frames and snap pixels crisp."""
    seq = [frames] if isinstance(frames, Image.Image) else list(frames)
    if not seq:
        return [], []
    arrays = [np.asarray(fr.convert("RGBA"), dtype=np.uint8) for fr in seq]
    fg_samples: list[np.ndarray] = []
    for arr in arrays:
        fg = arr[:, :, 3] >= int(alpha_cutoff)
        if fg.any():
            fg_samples.append(arr[:, :, :3][fg])
    if not fg_samples:
        empty = [Image.fromarray(np.zeros_like(a), "RGBA") for a in arrays]
        return [], empty

    if lock_to_first_frame and len(fg_samples) >= 2 and fg_samples[0].shape[0] >= 32:
        all_rgb = fg_samples[0]
    else:
        all_rgb = np.concatenate(fg_samples, axis=0)
    k = max(2, min(int(n_colors), len(np.unique(all_rgb.view(np.dtype((np.void, 3)))))))
    if all_rgb.shape[0] > 48000:
        step = max(1, all_rgb.shape[0] // 48000)
        fit_rgb = all_rgb[::step][:48000]
    else:
        fit_rgb = all_rgb
    fit_lab = srgb_to_oklab(fit_rgb.astype(np.float32))

    # Deterministic farthest-point seeding (seeded with pixel closest to sample mean)
    mean_lab = fit_lab.mean(axis=0, keepdims=True)
    c0_idx = int(np.argmin(((fit_lab - mean_lab) ** 2).sum(axis=1)))
    centers = [fit_lab[c0_idx]]
    min_d2 = ((fit_lab - centers[0][None, :]) ** 2).sum(axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        if float(min_d2[nxt]) <= 1e-8:
            break
        centers.append(fit_lab[nxt])
        d2_new = ((fit_lab - centers[-1][None, :]) ** 2).sum(axis=1)
        min_d2 = np.minimum(min_d2, d2_new)
    centroids = np.stack(centers, axis=0).astype(np.float32)

    for _ in range(max(1, int(max_iters))):
        dists = ((fit_lab[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dists, axis=1)
        new_c = centroids.copy()
        for ci in range(len(centroids)):
            mask_c = labels == ci
            if mask_c.any():
                new_c[ci] = fit_lab[mask_c].mean(axis=0)
        shift = float(np.abs(new_c - centroids).max())
        centroids = new_c
        if shift < 1e-4:
            break

    pal_u8_raw = np.clip(np.rint(oklab_to_srgb(centroids)), 0, 255).astype(np.uint8)
    uniq_rows: list[list[int]] = []
    seen_hex: set[str] = set()
    palette_hex: list[str] = []
    for r, g, b in pal_u8_raw.tolist():
        hx = f"#{r:02X}{g:02X}{b:02X}"
        if hx not in seen_hex:
            seen_hex.add(hx)
            palette_hex.append(hx)
            uniq_rows.append([r, g, b])
    pal_u8 = np.array(uniq_rows, dtype=np.uint8)
    pal_f = pal_u8.astype(np.float32)

    out_frames: list[Image.Image] = []
    for arr in arrays:
        res = arr.copy()
        fg = res[:, :, 3] >= int(alpha_cutoff)
        res[:, :, 3] = np.where(fg, 255, 0).astype(np.uint8)
        if fg.any():
            pix = res[:, :, :3][fg].astype(np.float32)
            idx_map = _nearest_palette_oklab(pix, pal_f)
            res[fg, :3] = pal_u8[idx_map]
        res[~fg, :3] = 0
        out_frames.append(Image.fromarray(res, "RGBA"))
    return palette_hex, out_frames


def downsample_pixel_art_native(
    im: Image.Image,
    target_w: int,
    target_h: int,
    *,
    alpha_cutoff: int = 128,
    pre_filter: str = "auto",
) -> Image.Image:
    """Downsample RGBA onto an exact pixel grid using per-cell k-centroid (medoid) sampling."""
    tw = max(1, int(target_w))
    th = max(1, int(target_h))
    rgba = im.convert("RGBA")
    sw, sh = rgba.size
    if sw == tw and sh == th:
        arr = np.asarray(rgba, dtype=np.uint8).copy()
        fg = arr[:, :, 3] >= int(alpha_cutoff)
        arr[:, :, 3] = np.where(fg, 255, 0).astype(np.uint8)
        arr[~fg, :3] = 0
        return Image.fromarray(arr, "RGBA")

    k_x = max(2, min(8, int(round(sw / float(tw))) or 2))
    k_y = max(2, min(8, int(round(sh / float(th))) or 2))
    k = max(k_x, k_y)
    if sw != tw * k or sh != th * k:
        use_lanczos = (
            pre_filter == "lanczos"
            or (pre_filter == "auto" and sw > tw and (sw % tw != 0 or sh % th != 0))
        )
        if use_lanczos:
            arr0 = np.asarray(rgba, dtype=np.uint8)
            rs_rgb, rs_a = birefnet_cutout.resize_premultiplied_rgba(arr0[:, :, :3], arr0[:, :, 3], (tw * k, th * k))
            rgba = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")
        else:
            rgba = rgba.resize((tw * k, th * k), Image.Resampling.NEAREST)
    arr = np.asarray(rgba, dtype=np.uint8)
    blocks = arr.reshape(th, k, tw, k, 4).swapaxes(1, 2).reshape(th, tw, k * k, 4)
    fg_cells = blocks[:, :, :, 3] >= int(alpha_cutoff)
    fg_counts = fg_cells.sum(axis=2)
    cell_opaque = fg_counts >= ((k * k) * 0.5)

    w_f = fg_cells.astype(np.float32)[..., None]
    rgb_f = blocks[:, :, :, :3].astype(np.float32)
    denom = np.maximum(1.0, fg_counts.astype(np.float32))[:, :, None]
    centroid = (rgb_f * w_f).sum(axis=2) / denom  # (th, tw, 3)

    d2 = ((rgb_f - centroid[:, :, None, :]) ** 2).sum(axis=3)
    d2 = np.where(fg_cells, d2, 1e12)
    best_idx = np.argmin(d2, axis=2)  # (th, tw)
    yy = np.arange(th)[:, None]
    xx = np.arange(tw)[None, :]
    picked_rgb = blocks[yy, xx, best_idx, :3]

    out = np.zeros((th, tw, 4), dtype=np.uint8)
    out[cell_opaque, :3] = picked_rgb[cell_opaque]
    out[cell_opaque, 3] = 255
    return Image.fromarray(out, "RGBA")


def apply_dither_to_palette(
    im: Image.Image,
    palette_hex: list[str],
    *,
    mode: str = "bayer_4x4",
    strength: float = 1.0,
    color_space: str = "rgb",
) -> Image.Image:
    """Quantize opaque pixels to palette_hex using 'none', 'bayer_4x4', or 'floyd_steinberg', preserving alpha bit-exact."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    pal_list = [parse_color(h)[:3] for h in (palette_hex or []) if str(h).strip()]
    if not pal_list:
        return rgba
    pal_rgb = np.array(pal_list, dtype=np.float32)
    m = str(mode or "bayer_4x4").strip().lower()
    st = max(0.0, min(1.0, float(strength)))
    use_oklab = str(color_space or "rgb").strip().lower() == "oklab"

    h, w = arr.shape[:2]
    alpha = arr[:, :, 3]
    fg = alpha > 0
    if not fg.any():
        return rgba

    orig_rgb = arr[:, :, :3].astype(np.float32)
    if st <= 0.0 or m == "none":
        flat = orig_rgb.reshape(-1, 3)
        idx_map = _nearest_palette_oklab(flat, pal_rgb) if use_oklab else _nearest_palette_rgb(flat, pal_rgb)
        final_rgb = pal_rgb[idx_map].reshape(h, w, 3)
    elif m == "floyd_steinberg":
        out_rgb = orig_rgb.copy()
        br = orig_rgb[:, :, 0].ravel().tolist()
        bg = orig_rgb[:, :, 1].ravel().tolist()
        bb = orig_rgb[:, :, 2].ravel().tolist()
        fg_flat = fg.ravel().tolist()
        pal_pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pal_rgb]
        pal_lab_pts = (
            [(float(ok[0]), float(ok[1]), float(ok[2]), pr, pg, pb) for ok, (pr, pg, pb) in zip(srgb_to_oklab(pal_rgb), pal_pts)]
            if use_oklab
            else []
        )
        row_has_fg = fg.any(axis=1).tolist()
        w7_16 = (7.0 / 16.0) * 0.85 * st
        w3_16 = (3.0 / 16.0) * 0.85 * st
        w5_16 = (5.0 / 16.0) * 0.85 * st
        w1_16 = (1.0 / 16.0) * 0.85 * st

        def _srgb1_oklab(r_u8: float, g_u8: float, b_u8: float) -> tuple[float, float, float]:
            rc, gc, bc = r_u8 / 255.0, g_u8 / 255.0, b_u8 / 255.0
            rl = rc / 12.92 if rc <= 0.04045 else ((rc + 0.055) / 1.055) ** 2.4
            gl = gc / 12.92 if gc <= 0.04045 else ((gc + 0.055) / 1.055) ** 2.4
            bl = bc / 12.92 if bc <= 0.04045 else ((bc + 0.055) / 1.055) ** 2.4
            l_c = (0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl) ** (1.0 / 3.0)
            m_c = (0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl) ** (1.0 / 3.0)
            s_c = (0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl) ** (1.0 / 3.0)
            return (
                0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c,
                1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c,
                0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c,
            )

        for y in range(h):
            if not row_has_fg[y]:
                continue
            row_off = y * w
            next_off = row_off + w
            has_next_y = (y + 1) < h
            for x in range(w):
                idx_px = row_off + x
                if not fg_flat[idx_px]:
                    continue
                r0 = br[idx_px]
                g0 = bg[idx_px]
                b0 = bb[idx_px]
                if r0 < 0.0:
                    r0 = 0.0
                elif r0 > 255.0:
                    r0 = 255.0
                if g0 < 0.0:
                    g0 = 0.0
                elif g0 > 255.0:
                    g0 = 255.0
                if b0 < 0.0:
                    b0 = 0.0
                elif b0 > 255.0:
                    b0 = 255.0

                best_dist = 1e30
                best_p = pal_pts[0]
                if use_oklab:
                    L0, a0_k, b0_k = _srgb1_oklab(r0, g0, b0)
                    for pL, pa, pb_k, pr, pg, pb in pal_lab_pts:
                        dist = (pL - L0) ** 2 + (pa - a0_k) ** 2 + (pb_k - b0_k) ** 2
                        if dist < best_dist:
                            best_dist = dist
                            best_p = (pr, pg, pb)
                else:
                    for pr, pg, pb in pal_pts:
                        dr = pr - r0
                        dg = pg - g0
                        db = pb - b0
                        dist = dr * dr * 0.299 + dg * dg * 0.587 + db * db * 0.114
                        if dist < best_dist:
                            best_dist = dist
                            best_p = (pr, pg, pb)
                nr, ng, nb = best_p
                out_rgb[y, x, 0] = nr
                out_rgb[y, x, 1] = ng
                out_rgb[y, x, 2] = nb
                er = r0 - nr
                eg = g0 - ng
                eb = b0 - nb
                if x + 1 < w and fg_flat[idx_px + 1]:
                    n_i = idx_px + 1
                    br[n_i] += er * w7_16
                    bg[n_i] += eg * w7_16
                    bb[n_i] += eb * w7_16
                if has_next_y:
                    if x > 0 and fg_flat[next_off + x - 1]:
                        n_i = next_off + x - 1
                        br[n_i] += er * w3_16
                        bg[n_i] += eg * w3_16
                        bb[n_i] += eb * w3_16
                    if fg_flat[next_off + x]:
                        n_i = next_off + x
                        br[n_i] += er * w5_16
                        bg[n_i] += eg * w5_16
                        bb[n_i] += eb * w5_16
                    if x + 1 < w and fg_flat[next_off + x + 1]:
                        n_i = next_off + x + 1
                        br[n_i] += er * w1_16
                        bg[n_i] += eg * w1_16
                        bb[n_i] += eb * w1_16
        final_rgb = out_rgb
    else:
        work = orig_rgb.copy()
        if m == "bayer_4x4":
            bayer = np.tile(_BAYER_4X4, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
            work = np.clip(work + bayer[:, :, None] * (42.0 * st), 0.0, 255.0)
        flat = work.reshape(-1, 3)
        idx_map = _nearest_palette_oklab(flat, pal_rgb) if use_oklab else _nearest_palette_rgb(flat, pal_rgb)
        final_rgb = pal_rgb[idx_map].reshape(h, w, 3)

    arr[fg, :3] = np.clip(np.round(final_rgb[fg]), 0, 255).astype(np.uint8)
    arr[~fg, :3] = 0
    return Image.fromarray(arr, "RGBA")


def apply_pixel_outline(
    im: Image.Image,
    *,
    mode: str = "4neighbor",
    color_hex: str = "#141820",
    auto_dark: bool = False,
) -> Image.Image:
    """Apply crisp 1px pixel-art 4-connected cardinal or 8-connected outline."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    alpha = arr[:, :, 3]
    interior = alpha > 128
    if not interior.any():
        return rgba

    h, w = interior.shape
    m = str(mode or "4neighbor").strip().lower()
    padded = np.pad(interior, 1, mode="constant", constant_values=False)
    up = padded[:-2, 1:-1]
    dn = padded[2:, 1:-1]
    lt = padded[1:-1, :-2]
    rt = padded[1:-1, 2:]
    nb4 = up | dn | lt | rt
    if m == "selout":
        ring = nb4 & (~interior)
        rgb_f = arr[:, :, :3].astype(np.float32)
        pad_rgb = np.pad(rgb_f, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        acc = np.zeros_like(rgb_f)
        cnt = np.zeros(interior.shape, dtype=np.float32)
        for ny, nx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy = slice(1 + ny, 1 + ny + h)
            sx = slice(1 + nx, 1 + nx + w)
            m_nb = padded[sy, sx]
            acc += np.where(m_nb[:, :, None], pad_rgb[sy, sx], 0.0)
            cnt += m_nb.astype(np.float32)
        avg = acc / np.maximum(1.0, cnt[:, :, None])
        sel_col = np.clip(np.round(avg * np.array([0.36, 0.38, 0.44], dtype=np.float32)), 10.0, 140.0).astype(np.uint8)
        arr[ring, :3] = sel_col[ring]
        arr[ring, 3] = 255
        arr[arr[:, :, 3] == 0, :3] = 0
        return Image.fromarray(arr, "RGBA")

    if m == "8neighbor":
        ul = padded[:-2, :-2]
        ur = padded[:-2, 2:]
        dl = padded[2:, :-2]
        dr = padded[2:, 2:]
        ring = (nb4 | ul | ur | dl | dr) & (~interior)
    else:
        ring = nb4 & (~interior)

    if auto_dark:
        mean_rgb = arr[:, :, :3][interior].mean(axis=0)
        col = np.clip(mean_rgb * 0.24, 8, 64).astype(np.uint8)
        arr[ring, :3] = col
    else:
        r, g, b, _ = parse_color(color_hex, (20, 24, 32, 255))
        arr[ring, 0] = r
        arr[ring, 1] = g
        arr[ring, 2] = b
    arr[ring, 3] = 255
    arr[arr[:, :, 3] == 0, :3] = 0
    return Image.fromarray(arr, "RGBA")


# --- Advanced Tone Curves, Levels, Temperature & Sharpening ---


def apply_advanced_corrections(im: Image.Image, ops: dict[str, Any] | None) -> Image.Image:
    """Apply gamma, levels, shadows/midtones/highlights, temperature/tint, and sharpen preserving alpha bit-exact."""
    if not ops or not isinstance(ops, dict):
        return im.convert("RGBA")
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    fg = arr[:, :, 3] > 0
    if not fg.any():
        return rgba

    gamma = max(0.3, min(3.0, float(ops.get("gamma", 1.0))))
    black_pt = max(0, min(120, int(ops.get("black_point", 0))))
    white_pt = max(max(black_pt + 20, 135), min(255, int(ops.get("white_point", 255))))
    shadows = max(-1.0, min(1.0, float(ops.get("shadows", 0.0))))
    midtones = max(-1.0, min(1.0, float(ops.get("midtones", 0.0))))
    highlights = max(-1.0, min(1.0, float(ops.get("highlights", 0.0))))
    temp = max(-1.0, min(1.0, float(ops.get("temperature", 0.0))))
    tint = max(-1.0, min(1.0, float(ops.get("tint", 0.0))))
    sharpen = max(0.0, min(2.0, float(ops.get("sharpen", 0.0))))

    if (
        abs(gamma - 1.0) < 1e-3
        and black_pt == 0
        and white_pt == 255
        and abs(shadows) < 1e-3
        and abs(midtones) < 1e-3
        and abs(highlights) < 1e-3
        and abs(temp) < 1e-3
        and abs(tint) < 1e-3
        and sharpen < 1e-3
    ):
        return rgba

    f = arr[:, :, :3].astype(np.float32) / 255.0
    if black_pt > 0 or white_pt < 255:
        lo = black_pt / 255.0
        span = max(1e-4, (white_pt - black_pt) / 255.0)
        f = np.clip((f - lo) / span, 0.0, 1.0)

    if abs(gamma - 1.0) >= 1e-3:
        f = np.power(np.clip(f, 0.0, 1.0), 1.0 / gamma)

    if abs(shadows) >= 1e-3 or abs(midtones) >= 1e-3 or abs(highlights) >= 1e-3:
        lum = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
        w_shad = (1.0 - lum) ** 2
        w_mid = 4.0 * lum * (1.0 - lum)
        w_high = lum ** 2
        delta = (shadows * 0.25 * w_shad + midtones * 0.22 * w_mid + highlights * 0.25 * w_high)[:, :, None]
        f = np.clip(f + delta, 0.0, 1.0)

    if abs(temp) >= 1e-3 or abs(tint) >= 1e-3:
        f[:, :, 0] = np.clip(f[:, :, 0] + temp * 0.12 + tint * 0.06, 0.0, 1.0)
        f[:, :, 1] = np.clip(f[:, :, 1] - tint * 0.08, 0.0, 1.0)
        f[:, :, 2] = np.clip(f[:, :, 2] - temp * 0.12 + tint * 0.06, 0.0, 1.0)

    if sharpen >= 1e-3:
        rgb_u8 = np.clip(np.round(f * 255.0), 0, 255).astype(np.uint8)
        blurred = np.asarray(
            Image.fromarray(rgb_u8, "RGB").filter(ImageFilter.GaussianBlur(radius=1.0)),
            dtype=np.float32,
        ) / 255.0
        f = np.clip(f + sharpen * 0.75 * (f - blurred), 0.0, 1.0)

    arr[fg, :3] = np.clip(np.round(f[fg] * 255.0), 0, 255).astype(np.uint8)
    arr[~fg, :3] = 0
    return Image.fromarray(arr, "RGBA")


def apply_pixel_ops_to_image(im: Image.Image, ops: dict[str, Any]) -> tuple[Image.Image, list[str]]:
    """Apply declarative pixel drawing, remap, dithering, outline, and tone curves to an RGBA image."""
    cur = im.convert("RGBA")
    arr = np.asarray(cur, dtype=np.uint8).copy()
    sym_x = bool(ops.get("symmetry_x", False))
    sym_y = bool(ops.get("symmetry_y", False))
    sym_ax = int(ops["symmetry_axis_x"]) if ops.get("symmetry_axis_x") is not None else None
    sym_ay = int(ops["symmetry_axis_y"]) if ops.get("symmetry_axis_y") is not None else None
    labels: list[str] = []

    for pt in (ops.get("pixels") or [])[:4096]:
        if isinstance(pt, dict):
            rgba = parse_color(pt.get("color", "#FFFFFF"))
            draw_pixel_point(
                arr, int(pt.get("x", 0)), int(pt.get("y", 0)), rgba,
                size=int(pt.get("size", 1)), symmetry_x=sym_x, symmetry_y=sym_y,
                symmetry_axis_x=sym_ax, symmetry_axis_y=sym_ay,
            )
    if ops.get("pixels"):
        labels.append("draw")

    for st_obj in (ops.get("strokes") or [])[:128]:
        if isinstance(st_obj, dict) and isinstance(st_obj.get("points"), list):
            rgba = parse_color(st_obj.get("color", "#FFFFFF"))
            raw_pts = [(int(p[0]), int(p[1])) for p in st_obj["points"] if isinstance(p, (list, tuple)) and len(p) >= 2]
            pts: list[tuple[int, int]] = []
            for p_i, cur_pt in enumerate(raw_pts):
                if p_i == 0:
                    pts.append(cur_pt)
                else:
                    seg = bresenham_line(raw_pts[p_i - 1][0], raw_pts[p_i - 1][1], cur_pt[0], cur_pt[1])
                    for sp in seg:
                        if not pts or pts[-1] != sp:
                            pts.append(sp)
            if bool(st_obj.get("pixel_perfect", False)) and int(st_obj.get("size", 1)) == 1:
                pts = prune_l_corners(pts)
            for px_i, py_i in pts:
                draw_pixel_point(
                    arr, px_i, py_i, rgba, size=int(st_obj.get("size", 1)),
                    symmetry_x=sym_x, symmetry_y=sym_y, symmetry_axis_x=sym_ax, symmetry_axis_y=sym_ay,
                )
    if ops.get("strokes"):
        labels.append("stroke")

    for ln in (ops.get("lines") or [])[:512]:
        if isinstance(ln, dict):
            rgba = parse_color(ln.get("color", "#FFFFFF"))
            draw_bresenham_line(
                arr, int(ln.get("x0", 0)), int(ln.get("y0", 0)), int(ln.get("x1", 0)), int(ln.get("y1", 0)), rgba,
                size=int(ln.get("size", 1)), symmetry_x=sym_x, symmetry_y=sym_y,
                symmetry_axis_x=sym_ax, symmetry_axis_y=sym_ay,
            )
    if ops.get("lines"):
        labels.append("line")

    for rc in (ops.get("rects") or [])[:256]:
        if isinstance(rc, dict):
            rgba = parse_color(rc.get("color", "#FFFFFF"))
            draw_pixel_rect(
                arr, int(rc.get("x", 0)), int(rc.get("y", 0)), int(rc.get("w", 1)), int(rc.get("h", 1)), rgba,
                filled=bool(rc.get("filled", True)), symmetry_x=sym_x, symmetry_y=sym_y,
                symmetry_axis_x=sym_ax, symmetry_axis_y=sym_ay,
            )
    if ops.get("rects"):
        labels.append("rect")

    for el in (ops.get("ellipses") or [])[:256]:
        if isinstance(el, dict):
            rgba = parse_color(el.get("color", "#FFFFFF"))
            draw_pixel_ellipse(
                arr, int(el.get("cx", 0)), int(el.get("cy", 0)), int(el.get("rx", 1)), int(el.get("ry", 1)), rgba,
                filled=bool(el.get("filled", True)), symmetry_x=sym_x, symmetry_y=sym_y,
                symmetry_axis_x=sym_ax, symmetry_axis_y=sym_ay,
            )
    if ops.get("ellipses"):
        labels.append("ellipse")

    for ff in (ops.get("flood_fills") or [])[:64]:
        if isinstance(ff, dict):
            rgba = parse_color(ff.get("color", "#FFFFFF"))
            flood_fill_rgba(
                arr, int(ff.get("x", 0)), int(ff.get("y", 0)), rgba,
                tolerance=int(ff.get("tolerance", 0)), symmetry_x=sym_x, symmetry_y=sym_y,
                symmetry_axis_x=sym_ax, symmetry_axis_y=sym_ay,
            )
    if ops.get("flood_fills"):
        labels.append("fill")

    cur = Image.fromarray(arr, "RGBA")

    if isinstance(ops.get("palette_remap"), dict) and ops["palette_remap"]:
        cur = apply_palette_remap(cur, ops["palette_remap"], tolerance=int(ops.get("remap_tolerance", 0)))
        labels.append("palette swap")

    corr = ops.get("corrections")
    if isinstance(corr, dict) and corr:
        cur = apply_advanced_corrections(cur, corr)
        labels.append("curves")

    dpal = ops.get("dither_palette")
    if isinstance(dpal, list) and dpal:
        cur = apply_dither_to_palette(
            cur,
            [str(h) for h in dpal],
            mode=str(ops.get("dither_mode") or "bayer_4x4"),
            strength=float(ops.get("dither_strength", 1.0)),
            color_space=str(ops.get("dither_color_space") or "rgb"),
        )
        labels.append(f"dither ({ops.get('dither_mode') or 'bayer_4x4'})")

    p_outline = ops.get("pixel_outline")
    if isinstance(p_outline, dict) and p_outline.get("enabled", True):
        cur = apply_pixel_outline(
            cur,
            mode=str(p_outline.get("mode") or "4neighbor"),
            color_hex=str(p_outline.get("color") or "#141820"),
            auto_dark=bool(p_outline.get("auto_dark", False)),
        )
        labels.append("pixel outline")

    fh = ops.get("fill_interior_holes")
    if fh:
        fh_cfg = fh if isinstance(fh, dict) else {}
        if bool(fh_cfg.get("enabled", True)):
            cur = fill_interior_holes(
                cur,
                max_hole_frac=float(fh_cfg.get("max_hole_frac", 0.08)),
                fill_color=(str(fh_cfg["color"]) if fh_cfg.get("color") else None),
            )
            labels.append("fill holes")

    return cur, labels


_UNSUPPORTED_PIXEL_EDIT_KEYS = (
    "image_base64",
    "imageBase64",
    "canvas_b64",
    "canvasB64",
    "png_b64",
    "pngB64",
    "image_b64",
    "imageB64",
)


def fill_interior_holes(
    im: Image.Image,
    *,
    max_hole_frac: float = 0.08,
    max_hole_px: int | None = None,
    fill_color: str | None = None,
) -> Image.Image:
    """Restore enclosed transparent interior pockets inside an opaque pixel-art silhouette."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    fg = arr[:, :, 3] >= 128
    fg_count = int(fg.sum())
    if fg_count < 16:
        return rgba

    filled = ndimage.binary_fill_holes(fg)
    holes = filled & (~fg)
    if not holes.any():
        return rgba

    labels, cnt = ndimage.label(holes, structure=np.ones((3, 3), dtype=bool))
    if cnt <= 0:
        return rgba

    max_px = int(max_hole_px) if max_hole_px is not None else max(4, int(round(fg_count * float(max_hole_frac))))
    heal_mask = np.zeros_like(holes)
    for lbl in range(1, cnt + 1):
        comp = labels == lbl
        if int(comp.sum()) <= max_px:
            heal_mask |= comp
    if not heal_mask.any():
        return rgba

    if fill_color:
        col = parse_color(fill_color)
        arr[heal_mask] = np.array(col, dtype=np.uint8)
        return Image.fromarray(arr, "RGBA")

    h, w = fg.shape
    valid = fg.copy()
    for _ in range(max(8, int(max(h, w) // 4))):
        remaining = heal_mask & (~valid)
        if not remaining.any():
            break
        pad_arr = np.pad(arr[:, :, :3], ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0)
        pad_v = np.pad(valid, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        pending = remaining.copy()
        progressed = np.zeros((h, w), dtype=bool)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y0, y1 = 1 - dy, h + 1 - dy
            x0, x1 = 1 - dx, w + 1 - dx
            pick = pending & pad_v[y0:y1, x0:x1]
            if not pick.any():
                continue
            arr[pick, :3] = pad_arr[y0:y1, x0:x1][pick]
            arr[pick, 3] = 255
            pending[pick] = False
            progressed |= pick
        if not progressed.any():
            break
        valid |= progressed
    return Image.fromarray(arr, "RGBA")


def apply_pixel_edit_to_target(
    roots: dict[str, Path],
    target: dict[str, Any],
    payload: dict[str, Any],
    *,
    preview_only: bool = False,
    qa_runner: Any | None = None,
    include_images: bool = True,
    operation_id: str = "",
) -> dict[str, Any]:
    """Commit native canvas or declarative pixel/palette/curve edits onto any Refine target with Version History."""
    bad_keys = [k for k in _UNSUPPORTED_PIXEL_EDIT_KEYS if k in payload and payload.get(k) is not None]
    if bad_keys:
        raise ValueError(
            f"Unsupported pixel edit field(s) {', '.join(bad_keys)}; use 'canvas_png_b64', 'canvas_file_path', or 'ops'."
        )
    ctx = refinement._resolve_target_context(roots, target)
    eff_op_id = str(
        operation_id
        or payload.get("operationId")
        or payload.get("operation_id")
        or ""
    ).strip()
    frame_idx = max(0, int(payload.get("frameIndex") if "frameIndex" in payload else payload.get("frame_index", 0)))
    with resource_locks.resource_lock(f"workbench:{ctx['backup_dir']}"):
        if not preview_only and eff_op_id:
            replay = refinement._recover_or_replay_operation(
                roots,
                ctx,
                target,
                eff_op_id,
                include_images=include_images,
                frame_index=frame_idx,
                qa_runner=qa_runner,
            )
            if replay is not None:
                return replay
        raw_rbox = payload.get("regionBox") if "regionBox" in payload else payload.get("region_box")
        if raw_rbox is None and isinstance(payload.get("ops"), dict):
            raw_rbox = payload["ops"].get("regionBox") if "regionBox" in payload["ops"] else payload["ops"].get("region_box")
        region_box = refinement._normalize_region_box(raw_rbox)
        ttype = ctx["target_type"]
        apply_all_frames = bool(payload.get("applyAllFrames") if "applyAllFrames" in payload else payload.get("apply_all_frames", False))
        canvas_b64 = str(payload.get("canvasPngB64") or payload.get("canvas_png_b64") or "").strip()
        raw_ops = payload.get("ops")
        if raw_ops is not None and not isinstance(raw_ops, dict):
            raise ValueError("Field 'ops' must be a JSON object")
        ops = raw_ops if isinstance(raw_ops, dict) else {}
        if not preview_only and not canvas_b64 and not ops:
            raise ValueError("No pixel edits provided; supply 'canvas_png_b64', 'canvas_file_path', or non-empty 'ops'.")

        # Read current target image(s)
        if ttype in ("job_still", "world_component", "ui_component", "directional_direction"):
            with Image.open(ctx["image_path"]) as im:
                cur_im = im.convert("RGBA")
            frames_all = [cur_im]
            seq_meta: dict[str, Any] = {}
            fidx = 0
        else:
            if ttype in ("job_animation", "directional_clip"):
                frames_all, seq_meta = refinement._extract_job_anim_frames(ctx["sheet_path"], ctx.get("anim_json_path"))
            else:
                kit = ctx["kit"]
                frames_all = []
                for rel in kit.get("frame_files", []):
                    with Image.open(Path(ctx["root_dir"]) / rel) as fim:
                        frames_all.append(fim.convert("RGBA"))
                seq_meta = {"fps": int(kit.get("fps") or 12), "loop": bool(kit.get("loop", True))}
            fidx = max(0, min(len(frames_all) - 1, frame_idx))
            cur_im = frames_all[fidx]

        labels: list[str] = []
        if canvas_b64:
            edited_im = _decode_png_b64(canvas_b64)
            if edited_im.size != cur_im.size:
                edited_im = edited_im.resize(cur_im.size, Image.Resampling.NEAREST)
            labels.append("canvas paint")
            if ops:
                edited_im, extra_lbls = apply_pixel_ops_to_image(edited_im, ops)
                labels.extend(extra_lbls)
            updated_frames = [edited_im if i == fidx else fr for i, fr in enumerate(frames_all)]
        else:
            if apply_all_frames and len(frames_all) > 1:
                updated_frames = []
                for idx_u, fr_u in enumerate(frames_all):
                    ed_u, extra_lbls = apply_pixel_ops_to_image(fr_u, ops)
                    if idx_u == 0:
                        labels.extend(extra_lbls)
                    updated_frames.append(ed_u)
                edited_im = updated_frames[fidx]
            else:
                edited_im, labels = apply_pixel_ops_to_image(cur_im, ops)
                updated_frames = [edited_im if i == fidx else fr for i, fr in enumerate(frames_all)]

        if region_box:
            updated_frames = [
                refinement._enforce_region_box(orig_fr, ed_fr, region_box)
                for orig_fr, ed_fr in zip(frames_all, updated_frames)
            ]
            edited_im = updated_frames[fidx]

        diff_metrics = refinement._compute_pixel_diff_metrics(cur_im, edited_im, region_box)
        pal_after = extract_palette(edited_im)
        if preview_only:
            return {
                "ok": True,
                "preview_only": True,
                "width": edited_im.width,
                "height": edited_im.height,
                "frame_index": fidx,
                "original_png_b64": _encode_png_b64(cur_im),
                "preview_png_b64": _encode_png_b64(edited_im),
                "palette": pal_after,
                "labels": labels,
            }

        refinement._ensure_backup(ctx)
        hist_before = version_history.ensure_initial_version(ctx)
        pre_cursor = int(hist_before.get("cursor", 0))
        pre_rgba_sha = refinement._primary_live_rgba_sha256(ctx)
        now = _now_iso()
        bdir = ctx["backup_dir"]
        lbl = f"Pixel Edit ({', '.join(labels[:3])})" if labels else "Pixel Edit"
        base_version_details: dict[str, Any] = {
            "frame_index": fidx,
            "apply_all_frames": apply_all_frames,
            "labels": labels,
        }
        base_receipt_meta: dict[str, Any] = {
            "applied_pixel_edit": True,
            "approval_reset": True,
            "review_state": "pending",
            "palette": pal_after,
            "diff_metrics": diff_metrics,
        }

        mirrored_targets: list[str] = []
        if ttype in ("job_still", "world_component", "ui_component", "directional_direction"):
            if eff_op_id:
                refinement._begin_op_journal(
                    bdir,
                    eff_op_id,
                    action="pixel_edit",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=refinement._hash_rgba_image(edited_im),
                    frame_index=fidx,
                    version_details=base_version_details,
                    receipt_meta=base_receipt_meta,
                )
            _save_png_atomic(edited_im, bdir / f"_inpaint_base_{ctx['image_path'].name}")
            _save_png_atomic(edited_im, ctx["image_path"])
            refinement.reset_visual_refinement_ops_keep_pivot(roots, ctx, now)
            refinement._invalidate_stale_materials(ctx)
            version_history.reset_target_approval(ctx, "pixel_edit", now, updated_by="system:pixel_editor")
            if ttype == "job_still":
                if qa_runner:
                    qa_runner(ctx["root_dir"])
            elif ttype == "world_component":
                kdir, kit = ctx["root_dir"], ctx["kit"]
                if ctx["item_id"] in ("tile_primary", "tile_secondary"):
                    refinement._rebuild_world_derived_atlas(kdir, kit)
                kit["updated_at"] = now
                world_kit.run_world_kit_qa(kdir, kit)
                world_kit.save_world_kit_raw(roots["worlds_root"], kit)
                world_kit.write_world_manifest(kdir, kit)
            elif ttype == "ui_component":
                kdir, kit = ctx["root_dir"], ctx["kit"]
                kit["updated_at"] = now
                ui_kit.run_ui_kit_qa(kdir, kit)
                ui_kit.save_ui_kit_raw(roots["ui_kits_root"], kit)
                ui_kit.write_kit_manifest(kdir, kit)
            else:
                kdir, kit = ctx["root_dir"], ctx["kit"]
                mirrored_targets = directional_character.propagate_auto_mirror_direction(kdir, kit, ctx["item_id"], edited_im)
                dir_imgs: dict[str, Image.Image] = {}
                for d in kit.get("directions", []):
                    dp = kdir / d["file"]
                    if dp.is_file():
                        with Image.open(dp) as dim:
                            dir_imgs[d["direction"]] = dim.convert("RGBA")
                if dir_imgs:
                    strip = directional_character.build_turnaround_sheet(dir_imgs, kit["directions_list"], int(kit.get("cell_size") or 256))
                    _save_png_atomic(strip, kdir / str(kit.get("turnaround_sheet_file") or "assets/turnaround_sheet.png"))
                kit["updated_at"] = now
                directional_character.run_directional_character_qa(kdir, kit)
                directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit)
                directional_character.write_directional_manifest(kdir, kit)
        elif ttype in ("job_animation", "directional_clip"):
            fps_val = int(seq_meta.get("fps") or 12)
            loop_val = bool(seq_meta.get("loop", True))
            cols_limit = 4 if ttype == "directional_clip" else max(1, len(updated_frames))
            gif_bg = (27, 30, 36) if ttype == "directional_clip" else (14, 18, 24)
            sheet, gif_frames, cols, rows, fmeta = refinement._pack_sheet_and_gif(
                updated_frames, fps=fps_val, loop=loop_val, cols_limit=cols_limit, gif_bg=gif_bg
            )
            if eff_op_id:
                refinement._begin_op_journal(
                    bdir,
                    eff_op_id,
                    action="pixel_edit",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=refinement._hash_rgba_image(sheet),
                    frame_index=fidx,
                    version_details=base_version_details,
                    receipt_meta=base_receipt_meta,
                )
            if ttype == "job_animation" and ctx.get("board_path"):
                _save_png_atomic(refinement._build_frames_board(updated_frames), ctx["board_path"])
            frames_subdir = None
            anim_stem = ""
            if ttype == "job_animation" and ctx["anim_json_path"].name.endswith("_animation.json"):
                anim_stem = ctx["anim_json_path"].name[:-len("_animation.json")]
                frames_subdir = ctx["root_dir"] / f"{anim_stem}_frames"
            merged_fmeta, gif_durs = refinement._merge_preserved_frame_meta(
                fmeta,
                seq_meta.get("frames") or [],
                list(range(len(updated_frames))),
                fps_val=float(fps_val),
                tick_rate=int(seq_meta.get("tickRate") or 60),
                gif_frames=gif_frames if ttype == "job_animation" else None,
                frames_dir=frames_subdir,
                updated_frames=updated_frames,
            )
            if frames_subdir is not None and frames_subdir.is_dir():
                for idx_u, uf in enumerate(updated_frames):
                    _save_png_atomic(uf, frames_subdir / f"frame_{idx_u:03d}.png")
            if ttype == "job_animation" and anim_stem:
                refinement._invalidate_stale_anim_review_media(ctx["root_dir"], anim_stem)
            gif_frames[0].save(
                ctx["gif_path"],
                save_all=True,
                append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
                duration=gif_durs if len(gif_durs) == len(gif_frames) else max(16, int(round(1000.0 / fps_val))),
                loop=0 if loop_val else 1,
            )
            new_meta = {**seq_meta, "columns": cols, "rows": rows, "frameCount": len(updated_frames), "fps": fps_val, "loop": loop_val, "frames": merged_fmeta}
            _write_json_atomic(ctx["anim_json_path"], new_meta)
            _save_png_atomic(sheet, bdir / f"_inpaint_base_{ctx['sheet_path'].name}")
            _write_json_atomic(bdir / f"_inpaint_base_{ctx['anim_json_path'].name}", new_meta)
            # Save sheet_path last as primary commit marker after frames, board, GIF, and metadata are persisted
            _save_png_atomic(sheet, ctx["sheet_path"])
            refinement.reset_visual_refinement_ops_keep_pivot(roots, ctx, now)
            refinement._invalidate_stale_materials(ctx)
            version_history.reset_target_approval(ctx, "pixel_edit", now, updated_by="system:pixel_editor")
            if ttype == "job_animation":
                if qa_runner:
                    qa_runner(ctx["root_dir"])
            else:
                kdir, kit = ctx["root_dir"], ctx["kit"]
                mirrored_targets = directional_character.propagate_auto_mirror_clip(
                    kdir,
                    kit,
                    ctx["item_id"],
                    updated_frames,
                    fps=fps_val,
                    loop=loop_val,
                    seq_meta=seq_meta,
                    pack_fn=refinement._pack_sheet_and_gif,
                    cols_limit=cols_limit,
                    gif_bg=gif_bg,
                )
                kit["updated_at"] = now
                directional_character.run_directional_character_qa(kdir, kit)
                directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit)
                directional_character.write_directional_manifest(kdir, kit)
        else:
            # vfx_kit
            kdir, kit = ctx["root_dir"], ctx["kit"]
            fps_val = int(seq_meta.get("fps") or kit["fps"])
            loop_val = bool(seq_meta.get("loop", kit["loop"]))
            cols_target, _ = vfx_kit._vfx_grid_dims(len(updated_frames), str(kit.get("atlas_layout") or "strip"))
            sheet, gif_frames, cols, rows, _ = refinement._pack_sheet_and_gif(
                updated_frames, fps=fps_val, loop=loop_val, cols_limit=cols_target, gif_bg=(10, 13, 18)
            )
            if eff_op_id:
                refinement._begin_op_journal(
                    bdir,
                    eff_op_id,
                    action="pixel_edit",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=refinement._hash_rgba_image(sheet),
                    frame_index=fidx,
                    version_details=base_version_details,
                    receipt_meta=base_receipt_meta,
                )
            kit["cols"] = int(cols)
            kit["rows"] = int(rows)
            for idx_u, fr_u in enumerate(updated_frames):
                _save_png_atomic(fr_u, kdir / kit["frame_files"][idx_u])
                _save_png_atomic(fr_u, bdir / f"_inpaint_base_{Path(kit['frame_files'][idx_u]).name}")
            _write_json_atomic(
                bdir / "_inpaint_base_vfx_meta.json",
                {"frame_files": list(kit["frame_files"]), "frame_count": len(updated_frames), "cols": cols, "rows": rows, "fps": fps_val, "loop": loop_val},
            )
            gif_frames[0].save(
                kdir / str(kit["gif_file"]),
                save_all=True,
                append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
                duration=max(16, int(round(1000.0 / fps_val))),
                loop=0 if loop_val else 1,
            )
            _save_png_atomic(sheet, kdir / str(kit["sheet_file"]))
            refinement.reset_visual_refinement_ops_keep_pivot(roots, ctx, now)
            refinement._invalidate_stale_materials(ctx)
            version_history.reset_target_approval(ctx, "pixel_edit", now, updated_by="system:pixel_editor")
            kit["updated_at"] = now
            vfx_kit.run_vfx_kit_qa(kdir, kit)
            vfx_kit.save_vfx_kit_raw(roots["vfx_root"], kit)
            vfx_kit.write_vfx_manifest(kdir, kit)

        if ttype in ("directional_direction", "directional_clip"):
            base_receipt_meta["auto_mirrored_targets"] = mirrored_targets
        if eff_op_id:
            refinement._mark_op_journal_files_committed(bdir, eff_op_id)
            base_version_details["operation_id"] = eff_op_id
            base_version_details["receipt_meta"] = base_receipt_meta

        version_history.record_version(
            ctx,
            action="pixel_edit",
            label=lbl,
            details=base_version_details,
            operation_id=eff_op_id,
        )

        inspected = refinement.inspect_target(roots, target, frame_index=fidx, include_images=include_images)
        for mk, mv in base_receipt_meta.items():
            inspected[mk] = mv
        if eff_op_id:
            inspected["operation_id"] = eff_op_id
            inspected["idempotent_replay"] = False
            refinement._save_op_receipt(bdir, eff_op_id, inspected)
            refinement._clear_op_journal(bdir, eff_op_id)
        return inspected
