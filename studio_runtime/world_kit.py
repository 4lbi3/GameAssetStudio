"""Open-ended World Kit core (seamless tiles, 4-bit + 47-tile blob autotile, isometric tiles, props, backdrops, seam QA, brief synthesis)."""

from __future__ import annotations

import copy
import functools
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
ALLOWED_PERSPECTIVES = {"top_down", "side_scroller", "isometric"}
ALLOWED_TILE_SIZES = {32, 64, 128, 256}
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


def sanitize_slug(name: str, fallback: str = "world_kit") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return (cleaned[:56] if cleaned else fallback)


def safe_world_dir(worlds_root: Path, kit_id: str) -> Path:
    kid = validate_safe_id(kit_id, "kit_id")
    root = worlds_root.resolve()
    target = (root / kid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid world kit directory path")
    return target


def safe_world_asset_path(worlds_root: Path, kit_id: str, relpath: str) -> Path:
    kdir = safe_world_dir(worlds_root, kit_id)
    cleaned = str(relpath or "").replace("\\", "/").lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid asset path: {relpath!r}")
    target = (kdir / cleaned).resolve()
    target.relative_to(kdir)
    return target


# --- Seamless Tile Synthesis & DP Minimum-Error Seam Quilting ---

def _dp_vertical_seam_cut(err_strip: np.ndarray) -> np.ndarray:
    """Find minimum-cost vertical seam x(y) across an (H, W) overlap error strip."""
    h, w = err_strip.shape
    if w <= 2 or h <= 1:
        return np.full(h, w // 2, dtype=np.int32)
    cost = err_strip.astype(np.float32).copy()
    for y in range(1, h):
        prev = cost[y - 1]
        left = np.empty(w, dtype=np.float32)
        right = np.empty(w, dtype=np.float32)
        left[0] = prev[0]
        left[1:] = prev[:-1]
        right[-1] = prev[-1]
        right[:-1] = prev[1:]
        cost[y] += np.minimum(prev, np.minimum(left, right))
    path = np.empty(h, dtype=np.int32)
    cur = int(np.argmin(cost[-1]))
    path[-1] = cur
    for y in range(h - 2, -1, -1):
        lo = max(0, cur - 1)
        hi = min(w, cur + 2)
        cur = lo + int(np.argmin(cost[y, lo:hi]))
        path[y] = cur
    return path


def _seam_blend_axis(base: np.ndarray, shifted: np.ndarray, *, axis: int, band: int, feather: int) -> np.ndarray:
    """Blend `shifted` (border-continuous) with `base` (center-continuous) along narrow DP min-error cuts."""
    h, w = base.shape[:2]
    if axis == 0:
        # Transpose so seam logic operates uniformly along width
        t_res = _seam_blend_axis(
            np.swapaxes(base, 0, 1),
            np.swapaxes(shifted, 0, 1),
            axis=1,
            band=band,
            feather=feather,
        )
        return np.swapaxes(t_res, 0, 1)

    cx = w // 2
    b = max(3, min(cx - 2, int(band)))
    if b < 3 or cx < 6:
        return shifted

    if feather <= 0:
        # Binary hard cut on pixel-crisp tiles so seams produce zero semi-blended ghost colors
        xx = np.arange(w, dtype=np.float32)[None, :]
        l0, l1 = cx - b, cx
        err_l = np.abs(shifted[:, l0:l1, :3] - base[:, l0:l1, :3]).mean(axis=2)
        path_l = (_dp_vertical_seam_cut(err_l) + l0).astype(np.float32)[:, None]

        r0, r1 = cx, min(w, cx + b)
        err_r = np.abs(base[:, r0:r1, :3] - shifted[:, r0:r1, :3]).mean(axis=2)
        path_r = (_dp_vertical_seam_cut(err_r) + r0).astype(np.float32)[:, None]

        mask_base = ((xx >= path_l) & (xx < path_r)).astype(np.float32)
        mask_base[:, :l0] = 0.0
        mask_base[:, r1:] = 0.0
        return shifted * (1.0 - mask_base[:, :, None]) + base * mask_base[:, :, None]

    f_w = float(max(1, feather))
    xx = np.arange(w, dtype=np.float32)[None, :]

    # Left cut in [cx - b, cx]: transition shifted (0) -> base (1)
    l0, l1 = cx - b, cx
    err_l = np.abs(shifted[:, l0:l1, :3] - base[:, l0:l1, :3]).mean(axis=2)
    path_l = (_dp_vertical_seam_cut(err_l) + l0).astype(np.float32)[:, None]

    # Right cut in [cx, cx + b]: transition base (1) -> shifted (0)
    r0, r1 = cx, min(w, cx + b)
    err_r = np.abs(base[:, r0:r1, :3] - shifted[:, r0:r1, :3]).mean(axis=2)
    path_r = (_dp_vertical_seam_cut(err_r) + r0).astype(np.float32)[:, None]

    enter_w = np.clip(0.5 + (xx - path_l) / f_w, 0.0, 1.0)
    exit_w = np.clip(0.5 + (path_r - xx) / f_w, 0.0, 1.0)
    mask_base = np.minimum(enter_w, exit_w)
    mask_base[:, :l0] = 0.0
    mask_base[:, r1:] = 0.0
    return shifted * (1.0 - mask_base[:, :, None]) + base * mask_base[:, :, None]


def _despeckle_pixel_grid(arr_rgba: np.ndarray) -> np.ndarray:
    """Snap isolated 1px interior salt/pepper noise pixels to their majority cardinal neighbor."""
    out = arr_rgba.copy()
    h, w = out.shape[:2]
    if h < 3 or w < 3:
        return out
    rgb = out[:, :, :3].astype(np.int16)
    alpha = out[:, :, 3] > 127
    core = alpha[1:-1, 1:-1] & alpha[:-2, 1:-1] & alpha[2:, 1:-1] & alpha[1:-1, :-2] & alpha[1:-1, 2:]
    if not core.any():
        return out
    c = rgb[1:-1, 1:-1]
    n0 = rgb[:-2, 1:-1]
    n1 = rgb[2:, 1:-1]
    n2 = rgb[1:-1, :-2]
    n3 = rgb[1:-1, 2:]
    d0 = np.abs(c - n0).max(axis=2)
    d1 = np.abs(c - n1).max(axis=2)
    d2 = np.abs(c - n2).max(axis=2)
    d3 = np.abs(c - n3).max(axis=2)
    # Cardinal neighbors agree relatively well while center is an outlier spike
    nb_stack = np.stack([n0, n1, n2, n3], axis=2)  # (H-2, W-2, 4, 3)
    nb_med = np.median(nb_stack, axis=2).astype(np.int16)
    nb_spread = np.abs(nb_stack - nb_med[:, :, None, :]).max(axis=(2, 3))
    isolated = core & (np.minimum(np.minimum(d0, d1), np.minimum(d2, d3)) > 26) & (nb_spread < 38)
    if isolated.any():
        # Snap to the cardinal neighbor closest to the median (stays strictly inside palette!)
        dist_med = np.abs(nb_stack - nb_med[:, :, None, :]).sum(axis=3)
        best_idx = np.argmin(dist_med, axis=2)
        ys, xs = np.where(isolated)
        chosen = nb_stack[ys, xs, best_idx[ys, xs]]
        out_core = out[1:-1, 1:-1, :3]
        out_core[ys, xs] = np.clip(chosen, 0, 255).astype(np.uint8)
    return out


def make_seamless_tile(
    im: Image.Image,
    tile_size: int,
    *,
    pixel_crisp: bool = False,
    wrap_y: bool = True,
) -> Image.Image:
    """Make a tile seamlessly wrap via DP seam quilting (with clustered pixel quantization when `pixel_crisp=True`)."""
    ts = int(tile_size)
    if pixel_crisp:
        src_min = min(im.width, im.height)
        work_sz = max(16, ts // 2) if (ts >= 64 and src_min >= ts * 2) else ts
        down_im = im.convert("RGBA").resize((work_sz, work_sz), Image.Resampling.BOX)
        try:
            from studio_runtime.pixel_editor import quantize_oklab_kcentroid  # noqa: PLC0415
        except ImportError:
            try:
                from pixel_editor import quantize_oklab_kcentroid  # type: ignore[no-redef]  # noqa: PLC0415
            except ImportError:
                quantize_oklab_kcentroid = None  # type: ignore[assignment]
        if quantize_oklab_kcentroid is not None:
            _, q_list = quantize_oklab_kcentroid(down_im, n_colors=16, alpha_cutoff=128)
            q_im = q_list[0] if q_list else down_im
        else:
            q_im = down_im.quantize(colors=16, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGBA")
        q_arr = _despeckle_pixel_grid(np.asarray(q_im, dtype=np.uint8))
        base = q_arr.astype(np.float32)
        feather = 0
    else:
        src_min = min(im.width, im.height)
        work_sz = max(ts, min(512, src_min if src_min >= ts else ts))
        resample = Image.Resampling.LANCZOS
        feather = max(2, min(6, work_sz // 64))
        base = np.asarray(im.convert("RGBA").resize((work_sz, work_sz), resample), dtype=np.float32)

    band = max(4, min(work_sz // 6, int(round(work_sz * 0.14))))

    shifted_x = np.roll(base, work_sz // 2, axis=1)
    h_wrap = _seam_blend_axis(base, shifted_x, axis=1, band=band, feather=feather)

    if wrap_y:
        shifted_y = np.roll(h_wrap, work_sz // 2, axis=0)
        full_wrap = _seam_blend_axis(h_wrap, shifted_y, axis=0, band=band, feather=feather)
    else:
        full_wrap = h_wrap

    out_u8 = np.clip(np.rint(full_wrap), 0, 255).astype(np.uint8)
    out_u8[:, :, 3] = 255
    result = Image.fromarray(out_u8, "RGBA")
    if work_sz != ts:
        result = result.resize((ts, ts), Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS)
    return result


def make_horizontal_seamless_backdrop(
    im: Image.Image,
    width: int = 1024,
    height: int = 512,
    *,
    pixel_crisp: bool = False,
) -> Image.Image:
    """Create a horizontally looping parallax backdrop using a narrow DP minimum-error vertical seam."""
    resample = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS
    base = np.asarray(im.convert("RGBA").resize((width, height), resample), dtype=np.float32)
    shifted = np.roll(base, width // 2, axis=1)
    band = max(12, min(width // 6, int(round(width * 0.10))))
    feather = 2 if pixel_crisp else 6
    blended = _seam_blend_axis(base, shifted, axis=1, band=band, feather=feather)
    out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    out[:, :, 3] = 255
    return Image.fromarray(out, "RGBA")


@functools.lru_cache(maxsize=16)
def _coord_grid(ts: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:ts, 0:ts].astype(np.float32)
    yy.setflags(write=False)
    xx.setflags(write=False)
    return yy, xx


@functools.lru_cache(maxsize=64)
def _edge_periodic_wobble(ts: int, side_id: int, pixel_crisp: bool, seed: int) -> np.ndarray:
    """1D edge-keyed wobble tapering to 0 at corners so neighbor tiles meet cleanly across masks."""
    if pixel_crisp or ts < 8:
        arr = np.zeros(ts, dtype=np.float32)
        arr.setflags(write=False)
        return arr
    rng = np.random.default_rng(int(seed) * 97 + int(side_id) * 31)
    n_ctrl = max(6, ts // 16)
    low = np.clip(128.0 + rng.normal(0.0, 1.0, (1, n_ctrl)) * 32.0, 0.0, 255.0).astype(np.uint8)
    up = np.asarray(Image.fromarray(low, mode="L").resize((ts, 1), Image.Resampling.BILINEAR), dtype=np.float32).reshape(ts)
    t = np.linspace(0.0, 1.0, ts, dtype=np.float32)
    window = np.sin(np.pi * t).astype(np.float32)
    wob = ((up - 128.0) / 128.0) * max(1.0, ts * 0.025) * window
    wob.setflags(write=False)
    return wob


@functools.lru_cache(maxsize=256)
def _autotile_mask_cached(ts: int, bitmask: int, pixel_crisp: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached (primary_weight, border_rim_weight) generator for 4-bit autotiles."""
    n_on = bool(bitmask & 1)
    e_on = bool(bitmask & 2)
    s_on = bool(bitmask & 4)
    w_on = bool(bitmask & 8)

    yy, xx = _coord_grid(ts)
    edge = max(3.0, ts * 0.19)
    wob_n = _edge_periodic_wobble(ts, 0, pixel_crisp, seed)
    wob_s = _edge_periodic_wobble(ts, 1, pixel_crisp, seed)
    wob_w = _edge_periodic_wobble(ts, 2, pixel_crisp, seed)
    wob_e = _edge_periodic_wobble(ts, 3, pixel_crisp, seed)

    # Signed positive distance inside primary region on disconnected sides (edge-periodic wobble)
    dist = np.full((ts, ts), float(ts), dtype=np.float32)
    if not n_on:
        dist = np.minimum(dist, yy + wob_n[None, :] - edge)
    if not s_on:
        dist = np.minimum(dist, (ts - 1.0 - yy) + wob_s[None, :] - edge)
    if not w_on:
        dist = np.minimum(dist, xx + wob_w[:, None] - edge)
    if not e_on:
        dist = np.minimum(dist, (ts - 1.0 - xx) + wob_e[:, None] - edge)

    # Round convex corners slightly when two adjacent orthogonal sides are open
    rad = max(2.0, ts * 0.14)
    for cond, cx, cy in (
        ((not n_on and not w_on), edge + rad, edge + rad),
        ((not n_on and not e_on), ts - 1.0 - edge - rad, edge + rad),
        ((not s_on and not w_on), edge + rad, ts - 1.0 - edge - rad),
        ((not s_on and not e_on), ts - 1.0 - edge - rad, ts - 1.0 - edge - rad),
    ):
        if cond:
            corner_mask = (
                ((xx < cx) if cx < ts / 2 else (xx > cx))
                & ((yy < cy) if cy < ts / 2 else (yy > cy))
            )
            c_dist = rad - np.hypot(xx - cx, yy - cy)
            dist = np.where(corner_mask, np.minimum(dist, c_dist), dist)

    # Concave inner-corner notches when both orthogonal sides ARE connected? No, 4-bit cardinal autotile connects cleanly at full edge!
    feather = 0.7 if pixel_crisp else max(1.5, ts * 0.03)
    weight = np.clip((dist + feather * 0.5) / feather, 0.0, 1.0)
    if bitmask == 15:
        weight[:, :] = 1.0
    rim = np.exp(-((dist / max(1.2, ts * 0.025)) ** 2)) * (0.0 if bitmask == 15 else 0.34)
    weight.setflags(write=False)
    rim.setflags(write=False)
    return weight, rim


def _autotile_mask(ts: int, bitmask: int, *, pixel_crisp: bool = False, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate (primary_weight, border_rim_weight) fields for a 4-bit N=1,E=2,S=4,W=8 autotile."""
    return _autotile_mask_cached(int(ts), int(bitmask), bool(pixel_crisp), int(seed))


def build_autotile_atlas(
    primary_im: Image.Image,
    secondary_im: Image.Image,
    tile_size: int,
    *,
    pixel_crisp: bool = False,
    seed: int = 42,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Build 4x4 16-tile autotile atlas plus two shifted seamless variants."""
    ts = int(tile_size)
    p_arr = np.asarray(primary_im.convert("RGBA").resize((ts, ts), Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS), dtype=np.float32)
    s_arr = np.asarray(secondary_im.convert("RGBA").resize((ts, ts), Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS), dtype=np.float32)

    atlas = Image.new("RGBA", (ts * 4, ts * 4), (0, 0, 0, 255))
    for mask in range(16):
        w, rim = _autotile_mask(ts, mask, pixel_crisp=pixel_crisp, seed=seed)
        blended = p_arr * w[:, :, None] + s_arr * (1.0 - w[:, :, None])
        # Darken transition rim gently for crisp silhouette separation
        blended[:, :, :3] = np.clip(blended[:, :, :3] * (1.0 - rim[:, :, None]), 0, 255)
        blended[:, :, 3] = 255
        tile_im = Image.fromarray(blended.astype(np.uint8), "RGBA")
        col = mask % 4
        row = mask // 4
        atlas.paste(tile_im, (col * ts, row * ts))

    var_a = np.roll(np.roll(p_arr, ts // 3, axis=1), ts // 5, axis=0)
    var_a[:, :, :3] = np.clip(var_a[:, :, :3] * 0.96, 0, 255)
    var_b = np.roll(np.roll(s_arr, ts // 3, axis=1), ts // 2, axis=0)
    var_b[:, :, :3] = np.clip(var_b[:, :, :3] * 1.04, 0, 255)
    return (
        atlas,
        Image.fromarray(var_a.astype(np.uint8), "RGBA"),
        Image.fromarray(var_b.astype(np.uint8), "RGBA"),
    )


# --- 47-Tile Blob Autotile (with Inner/Outer Diagonal Corners & Side-Scroller Ledges) & Isometric Diamond Atlas ---

BLOB_N = 1
BLOB_NE = 2
BLOB_E = 4
BLOB_SE = 8
BLOB_S = 16
BLOB_SW = 32
BLOB_W = 64
BLOB_NW = 128


def canonical_blob_mask(raw_mask: int) -> int:
    """Reduce an 8-neighbor bitmask (N=1,NE=2,E=4,SE=8,S=16,SW=32,W=64,NW=128) to one of 47 valid blob states."""
    m = int(raw_mask) & 255
    if not ((m & BLOB_N) and (m & BLOB_E)):
        m &= ~BLOB_NE
    if not ((m & BLOB_S) and (m & BLOB_E)):
        m &= ~BLOB_SE
    if not ((m & BLOB_S) and (m & BLOB_W)):
        m &= ~BLOB_SW
    if not ((m & BLOB_N) and (m & BLOB_W)):
        m &= ~BLOB_NW
    return m


BLOB_47_MASKS: tuple[int, ...] = tuple(sorted({canonical_blob_mask(m) for m in range(256)}))
BLOB_47_COORDS: dict[int, tuple[int, int]] = {mask: (idx % 8, idx // 8) for idx, mask in enumerate(BLOB_47_MASKS)}


@functools.lru_cache(maxsize=512)
def _blob_autotile_mask_cached(ts: int, bitmask: int, pixel_crisp: bool, seed: int, edge_ratio: float = 0.19) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached (primary_weight, rim_weight, top_surface_weight) generator for 47-tile blob masks."""
    n_on = bool(bitmask & BLOB_N)
    ne_on = bool(bitmask & BLOB_NE)
    e_on = bool(bitmask & BLOB_E)
    se_on = bool(bitmask & BLOB_SE)
    s_on = bool(bitmask & BLOB_S)
    sw_on = bool(bitmask & BLOB_SW)
    w_on = bool(bitmask & BLOB_W)
    nw_on = bool(bitmask & BLOB_NW)

    yy, xx = _coord_grid(ts)
    edge = max(3.0, ts * float(edge_ratio))
    wob_n = _edge_periodic_wobble(ts, 0, pixel_crisp, seed)
    wob_s = _edge_periodic_wobble(ts, 1, pixel_crisp, seed)
    wob_w = _edge_periodic_wobble(ts, 2, pixel_crisp, seed)
    wob_e = _edge_periodic_wobble(ts, 3, pixel_crisp, seed)

    dist = np.full((ts, ts), float(ts), dtype=np.float32)
    if not n_on:
        dist = np.minimum(dist, yy + wob_n[None, :] - edge)
    if not s_on:
        dist = np.minimum(dist, (ts - 1.0 - yy) + wob_s[None, :] - edge)
    if not w_on:
        dist = np.minimum(dist, xx + wob_w[:, None] - edge)
    if not e_on:
        dist = np.minimum(dist, (ts - 1.0 - xx) + wob_e[:, None] - edge)

    # Outer convex corners when both adjacent orthogonal sides are disconnected
    rad = max(2.0, ts * min(0.14, float(edge_ratio) * 0.75))
    for cond, cx, cy in (
        ((not n_on and not w_on), edge + rad, edge + rad),
        ((not n_on and not e_on), ts - 1.0 - edge - rad, edge + rad),
        ((not s_on and not w_on), edge + rad, ts - 1.0 - edge - rad),
        ((not s_on and not e_on), ts - 1.0 - edge - rad, ts - 1.0 - edge - rad),
    ):
        if cond:
            corner_mask = (
                ((xx < cx) if cx < ts / 2 else (xx > cx))
                & ((yy < cy) if cy < ts / 2 else (yy > cy))
            )
            c_dist = rad - np.hypot(xx - cx, yy - cy)
            dist = np.where(corner_mask, np.minimum(dist, c_dist), dist)

    # Inner concave corner notches when both adjacent orthogonal sides ARE connected but their diagonal is empty
    for inner_cond, cx_i, cy_i in (
        ((n_on and w_on and not nw_on), 0.0, 0.0),
        ((n_on and e_on and not ne_on), ts - 1.0, 0.0),
        ((s_on and w_on and not sw_on), 0.0, ts - 1.0),
        ((s_on and e_on and not se_on), ts - 1.0, ts - 1.0),
    ):
        if inner_cond:
            d_corner = np.hypot(xx - cx_i, yy - cy_i) - edge
            dist = np.minimum(dist, d_corner)

    feather = 0.7 if pixel_crisp else max(1.2, ts * 0.024)
    weight = np.clip((dist + feather * 0.5) / feather, 0.0, 1.0)
    if bitmask == 255:
        weight[:, :] = 1.0
    rim = np.exp(-((dist / max(1.2, ts * 0.022)) ** 2)) * (0.0 if bitmask == 255 else 0.24)
    top_cap = np.clip((edge + max(5.0, ts * 0.16) - yy) / max(1.0, feather), 0.0, 1.0) * (0.0 if n_on else 1.0) * weight
    weight.setflags(write=False)
    rim.setflags(write=False)
    top_cap.setflags(write=False)
    return weight, rim, top_cap


def _blob_autotile_mask(
    ts: int,
    bitmask: int,
    *,
    pixel_crisp: bool = False,
    seed: int = 42,
    edge_ratio: float = 0.19,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (primary_weight, rim_weight, top_surface_weight) for one of 47 8-neighbor blob masks."""
    return _blob_autotile_mask_cached(int(ts), int(bitmask), bool(pixel_crisp), int(seed), float(edge_ratio))


def build_blob_autotile_atlas(
    primary_im: Image.Image,
    secondary_im: Image.Image,
    tile_size: int,
    *,
    perspective: str = "top_down",
    pixel_crisp: bool = False,
    seed: int = 42,
) -> Image.Image:
    """Build an 8x6 (47-mask + spare secondary) blob autotile atlas supporting height-modulated transitions & side caps."""
    ts = int(tile_size)
    resample = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS
    p_arr = np.asarray(primary_im.convert("RGBA").resize((ts, ts), resample), dtype=np.float32)
    s_arr = np.asarray(secondary_im.convert("RGBA").resize((ts, ts), resample), dtype=np.float32)
    is_side = str(perspective or "top_down").strip().lower() == "side_scroller"
    edge_ratio = 0.12 if is_side else 0.19

    # Height fields for organic terrain-interlocking borders (normalized luma in [0, 1])
    hp = (0.299 * p_arr[:, :, 0] + 0.587 * p_arr[:, :, 1] + 0.114 * p_arr[:, :, 2]) / 255.0
    hs = (0.299 * s_arr[:, :, 0] + 0.587 * s_arr[:, :, 1] + 0.114 * s_arr[:, :, 2]) / 255.0
    h_delta = hp - hs

    if is_side:
        cap_rgb = s_arr[:, :, :3]
        body_rgb = p_arr[:, :, :3]
        empty_arr = np.zeros_like(p_arr)
    else:
        cap_rgb = s_arr[:, :, :3]
        body_rgb = p_arr[:, :, :3]
        empty_arr = s_arr

    atlas = Image.new("RGBA", (ts * 8, ts * 6), (0, 0, 0, 0 if is_side else 255))
    for mask in BLOB_47_MASKS:
        col, row = BLOB_47_COORDS[mask]
        w, rim, top_cap = _blob_autotile_mask(ts, mask, pixel_crisp=pixel_crisp, seed=seed, edge_ratio=edge_ratio)
        w_eff = w if (is_side or mask == 255 or mask == 0) else np.clip(w + 0.22 * h_delta * 4.0 * w * (1.0 - w), 0.0, 1.0)
        blended = np.zeros((ts, ts, 4), dtype=np.float32)
        for ch in range(3):
            base_c = body_rgb[:, :, ch] * (1.0 - top_cap * 0.68) + cap_rgb[:, :, ch] * (top_cap * 0.68) if is_side else body_rgb[:, :, ch]
            bg_c = empty_arr[:, :, ch] if not is_side else base_c * 0.35
            val = base_c * w_eff + bg_c * (1.0 - w_eff)
            if is_side and top_cap.max() > 0.0:
                val = np.clip(val * (1.0 + top_cap * 0.14), 0, 255)
            blended[:, :, ch] = np.clip(val * (1.0 - rim), 0, 255)
        if is_side:
            a_u8 = np.clip(np.rint(w * 255.0), 0, 255)
            blended[:, :, 3] = a_u8
            blended[a_u8 == 0, :3] = 0.0
        else:
            blended[:, :, 3] = 255.0
        atlas.paste(Image.fromarray(blended.astype(np.uint8), "RGBA"), (col * ts, row * ts))

    spare = s_arr.copy()
    if is_side:
        spare[:, :, 3] = 255.0
    atlas.paste(Image.fromarray(np.clip(spare, 0, 255).astype(np.uint8), "RGBA"), (7 * ts, 5 * ts))
    return atlas


def _project_square_to_iso_diamond(
    im: Image.Image,
    iso_w: int,
    iso_h: int,
    *,
    pixel_crisp: bool = False,
) -> np.ndarray:
    """Rotate a seamless square tile 45 degrees on a 2x2 wrap canvas before 2:1 isometric compression."""
    s = max(128, int(iso_w))
    sq = im.convert("RGBA").resize((s, s), Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS)
    tiled = Image.new("RGBA", (s * 2, s * 2))
    tiled.paste(sq, (0, 0))
    tiled.paste(sq, (s, 0))
    tiled.paste(sq, (0, s))
    tiled.paste(sq, (s, s))
    rot_resample = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.BICUBIC
    rotated = tiled.rotate(45.0, resample=rot_resample, expand=False)
    half = max(8, int(round(s / math.sqrt(2.0))))
    cropped = rotated.crop((s - half, s - half, s + half, s + half))
    out_resample = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS
    return np.asarray(cropped.resize((iso_w, iso_h), out_resample), dtype=np.float32)


def build_isometric_tile_atlas(
    primary_im: Image.Image,
    secondary_im: Image.Image,
    tile_size: int,
    *,
    pixel_crisp: bool = False,
    seed: int = 42,
) -> Image.Image:
    """Build a 4x4 2:1 isometric diamond autotile atlas via true 45-deg rotation + 2:1 compression."""
    iso_w = int(tile_size)
    iso_h = max(16, iso_w // 2)
    p_arr = _project_square_to_iso_diamond(primary_im, iso_w, iso_h, pixel_crisp=pixel_crisp)
    s_arr = _project_square_to_iso_diamond(secondary_im, iso_w, iso_h, pixel_crisp=pixel_crisp)

    yy, xx = np.mgrid[0:iso_h, 0:iso_w].astype(np.float32)
    cx = (iso_w - 1) * 0.5
    cy = (iso_h - 1) * 0.5
    nx = (xx - cx) / (iso_w * 0.5)
    ny = (yy - cy) / (iso_h * 0.5)
    diamond_d = np.abs(nx) + np.abs(ny)
    alpha_mask = np.clip((1.015 - diamond_d) / (0.01 if pixel_crisp else 0.045), 0.0, 1.0)
    if pixel_crisp:
        alpha_mask = (diamond_d <= 1.02).astype(np.float32)

    # Distances inward from the 4 isometric diamond edges: N(TR)=1, E(BR)=2, S(BL)=4, W(TL)=8
    margin = 0.34
    feather = 0.03 if pixel_crisp else 0.09
    d_tr = 1.0 - (nx - ny)
    d_br = 1.0 - (nx + ny)
    d_bl = 1.0 - (ny - nx)
    d_tl = 1.0 + (nx + ny)

    atlas = Image.new("RGBA", (iso_w * 4, iso_h * 4), (0, 0, 0, 0))
    for mask in range(16):
        dist = np.full((iso_h, iso_w), 2.0, dtype=np.float32)
        if not (mask & 1):
            dist = np.minimum(dist, d_tr - margin)
        if not (mask & 2):
            dist = np.minimum(dist, d_br - margin)
        if not (mask & 4):
            dist = np.minimum(dist, d_bl - margin)
        if not (mask & 8):
            dist = np.minimum(dist, d_tl - margin)

        if mask == 15:
            w = np.ones((iso_h, iso_w), dtype=np.float32)
            rim = np.zeros((iso_h, iso_w), dtype=np.float32)
        elif mask == 0:
            w = np.zeros((iso_h, iso_w), dtype=np.float32)
            rim = np.zeros((iso_h, iso_w), dtype=np.float32)
        else:
            w = np.clip((dist + feather * 0.5) / feather, 0.0, 1.0)
            rim = np.exp(-((dist / 0.07) ** 2)) * 0.28

        # Directional isometric edge bevel shading ONLY on transition/exposed borders
        if mask in (0, 15):
            bevel = np.ones((iso_h, iso_w), dtype=np.float32)
        else:
            bevel = np.where(
                (diamond_d > 0.88) & (ny > 0.0),
                np.where(nx < 0.0, 0.82, 0.90),
                1.0,
            )
        tile = np.zeros((iso_h, iso_w, 4), dtype=np.float32)
        for ch in range(3):
            val = (p_arr[:, :, ch] * w + s_arr[:, :, ch] * (1.0 - w)) * (1.0 - rim) * bevel
            tile[:, :, ch] = np.clip(val, 0, 255)
        tile[:, :, 3] = np.clip(alpha_mask * 255.0, 0, 255)

        col = mask % 4
        row = mask // 4
        atlas.paste(Image.fromarray(tile.astype(np.uint8), "RGBA"), (col * iso_w, row * iso_h))
    return atlas


# --- Procedural Fallbacks (Offline Unit Tests / Fast Preview) ---

def _palette_from_prompt(prompt: str, *, fallback_primary: tuple[int, int, int], fallback_secondary: tuple[int, int, int]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    low = prompt.lower()
    if any(k in low for k in ("moss", "forest", "grass", "meadow", "forest", "clover")):
        return (68, 96, 62), (104, 132, 82)
    if any(k in low for k in ("lava", "volcan", "obsidian", "ember", "ash")):
        return (46, 40, 48), (196, 78, 38)
    if any(k in low for k in ("sci-fi", "scifi", "deck", "titanium", "metal", "circuit", "station")):
        return (46, 62, 84), (72, 112, 148)
    if any(k in low for k in ("sand", "desert", "dune", "beach", "ochre")):
        return (188, 152, 98), (154, 118, 72)
    if any(k in low for k in ("snow", "ice", "frost", "tundra")):
        return (188, 212, 232), (102, 136, 174)
    if any(k in low for k in ("cobble", "stone", "dungeon", "slate", "brick", "ruins")):
        return (84, 92, 102), (58, 64, 74)
    return fallback_primary, fallback_secondary


def _render_procedural_terrain(prompt: str, tile_size: int, *, seed: int = 42, pixel_crisp: bool = False, alt: bool = False) -> Image.Image:
    base_c, speck_c = _palette_from_prompt(
        prompt,
        fallback_primary=(76, 98, 72) if not alt else (112, 92, 68),
        fallback_secondary=(58, 78, 56) if not alt else (86, 68, 48),
    )
    rng = np.random.default_rng(seed + (19 if alt else 0))
    ts = int(tile_size)
    cell = max(2, ts // 16)
    coarse = rng.normal(0.0, 1.0, (ts // cell, ts // cell)).astype(np.float32)
    n_im = Image.fromarray(np.clip(128.0 + coarse * 36.0, 0, 255).astype(np.uint8), mode="L").resize(
        (ts, ts), Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.BILINEAR
    )
    t = np.clip((np.asarray(n_im, dtype=np.float32) - 80.0) / 100.0, 0.0, 1.0)
    arr = np.zeros((ts, ts, 4), dtype=np.uint8)
    for ch in range(3):
        arr[:, :, ch] = np.clip(base_c[ch] * (1.0 - t * 0.45) + speck_c[ch] * (t * 0.45), 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    raw_im = Image.fromarray(arr, "RGBA")
    return make_seamless_tile(raw_im, ts, pixel_crisp=pixel_crisp)


def _render_procedural_backdrop(prompt: str, *, pixel_crisp: bool = False, seed: int = 77) -> Image.Image:
    w, h = 1024, 512
    c_sky_top, c_sky_bot = _palette_from_prompt(prompt, fallback_primary=(32, 46, 68), fallback_secondary=(78, 108, 124))
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(h):
        ty = y / float(h - 1)
        for ch in range(3):
            arr[y, :, ch] = int(round(c_sky_top[ch] * (1.0 - ty) + c_sky_bot[ch] * ty))
    arr[:, :, 3] = 255
    im = Image.fromarray(arr, "RGBA")
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    pts = [(0, h)]
    steps = 16
    heights = [int(h * 0.56 + rng.integers(-34, 34)) for _ in range(steps)]
    for i in range(steps + 1):
        px = int((i / float(steps)) * (w - 1))
        py = heights[i % steps]
        pts.append((px, py))
    pts.append((w - 1, h))
    hill_col = (max(10, c_sky_top[0] - 8), max(12, c_sky_top[1] - 4), max(16, c_sky_top[2] - 8), 255)
    d.polygon(pts, fill=hill_col)
    return make_horizontal_seamless_backdrop(im, width=w, height=h, pixel_crisp=pixel_crisp)


def _render_procedural_prop(prop: dict[str, Any], size: int = 256, *, pixel_crisp: bool = False, seed: int = 42) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    shape = str(prop.get("shape") or prop.get("name") or "crate").lower()
    cx, cy = size // 2, size // 2
    delta = (int(seed) % 33) - 16
    def _t(rgb: tuple[int, int, int]) -> tuple[int, int, int, int]:
        return (
            max(0, min(255, rgb[0] + delta)),
            max(0, min(255, rgb[1] + (delta // 2))),
            max(0, min(255, rgb[2] - (delta // 2))),
            255,
        )
    if "tree" in shape or "pine" in shape or "bush" in shape:
        d.rectangle((cx - size // 12, cy + size // 10, cx + size // 12, size - size // 7), fill=_t((96, 64, 42)))
        d.ellipse((size // 4, size // 6, size - size // 4, cy + size // 5), fill=_t((64, 118, 62)), outline=(36, 72, 38, 255), width=3)
    elif "lantern" in shape or "lamp" in shape or "beacon" in shape:
        d.rectangle((cx - size // 10, size // 4, cx + size // 10, size - size // 6), fill=_t((76, 82, 92)), outline=(34, 38, 44, 255), width=3)
        d.rectangle((cx - size // 14, size // 3, cx + size // 14, cy), fill=_t((248, 198, 92)))
    elif "rock" in shape or "stone" in shape or "pillar" in shape:
        d.polygon([(size // 4, size - size // 5), (size // 3, size // 3), (cx + size // 6, size // 4), (size - size // 4, size - size // 5)], fill=_t((110, 116, 126)), outline=(52, 56, 64, 255))
    else:
        d.rounded_rectangle((size // 4, size // 4, size - size // 4, size - size // 5), radius=14, fill=_t((138, 94, 58)), outline=(64, 42, 24, 255), width=4)
        d.line([(size // 4, cy), (size - size // 4, cy)], fill=(64, 42, 24, 255), width=4)
    if pixel_crisp:
        small = im.resize((64, 64), Image.Resampling.NEAREST)
        im = small.resize((size, size), Image.Resampling.NEAREST)
    return im


# --- Brief-to-World Drafting ---

_WORLD_RECIPES: list[dict[str, Any]] = [
    {
        "keywords": ("moss", "ruin", "forest", "cobble", "meadow", "woodland", "temple"),
        "name": "Mossy Ancient Ruins World Kit",
        "perspective": "top_down",
        "primary_terrain_prompt": "weathered mossy cobblestone temple pavement tiles, scattered emerald moss tufts, even top-down overcast lighting",
        "secondary_terrain_prompt": "lush clover meadow forest grass turf with small wildflower specks, uniform flat top-down lighting",
        "backdrop_prompt": "misty ancient woodland canopy silhouette horizon with soft filtered sunlight, painted 2D parallax game backdrop",
        "props": [
            {"id": "prop_stone_lantern", "name": "Mossy Stone Lantern", "shape": "lantern", "prompt": "carved weathered stone garden lantern covered in green moss with warm glowing amber core inside"},
            {"id": "prop_oak_barrel", "name": "Reinforced Oak Barrel", "shape": "barrel", "prompt": "weathered medieval wooden supply barrel with forged iron hoops and mossy base"},
        ],
    },
    {
        "keywords": ("sci-fi", "scifi", "space", "station", "hull", "titanium", "deck", "metal", "colony"),
        "name": "Orbital Station Deck World Kit",
        "perspective": "top_down",
        "primary_terrain_prompt": "dark anodized gunmetal starship deck floor plating with recessed panel seams and subtle yellow caution ticks, flat top-down",
        "secondary_terrain_prompt": "industrial perforated steel grating over sub-floor conduit channels, muted blue-grey metallic surface",
        "backdrop_prompt": "deep space nebula horizon and distant orbital shipyard silhouette, painted 2D sci-fi game parallax backdrop",
        "props": [
            {"id": "prop_holo_console", "name": "Tactical Comm Terminal", "shape": "console", "prompt": "angled titanium sci-fi command terminal pedestal with glowing cyan holographic display"},
            {"id": "prop_cargo_pod", "name": "Pressurized Cargo Pod", "shape": "crate", "prompt": "industrial slate-blue hexagonal sci-fi cargo container with orange hazard stripe"},
        ],
    },
    {
        "keywords": ("sunny", "emerald", "meadow", "route", "grassland", "wild", "taming", "monster", "jrpg", "overworld", "field", "prairie", "trail"),
        "name": "Sunny Emerald Meadow Route World Kit",
        "perspective": "top_down",
        "pixel_crisp": True,
        "tile_size": 64,
        "primary_terrain_prompt": "flat uniform emerald meadow grass turf surface with gentle small grass tufts and tiny clovers edge to edge, top-down view",
        "secondary_terrain_prompt": "flat uniform warm sandy tan packed earth dirt ground surface with subtle fine pebble texture edge to edge, top-down view",
        "backdrop_prompt": "bright sunlit emerald rolling meadow hills, fluffy white cumulus clouds, clear azure sky in crisp 16-bit RPG style",
        "props": [
            {"id": "prop_oak_tree", "name": "Sunny Meadow Oak Tree", "shape": "tree", "scale_class": "large", "prompt": "16-bit SNES/GBA RPG 3/4 top-down rounded leafy emerald oak tree with warm brown trunk"},
            {"id": "prop_moss_boulder", "name": "Mossy Route Boulder", "shape": "rock", "scale_class": "medium", "prompt": "16-bit SNES/GBA RPG 3/4 top-down rounded grey meadow boulder with bright green moss patch"},
        ],
    },
    {
        "keywords": ("cavern", "cave", "underground", "dungeon", "crypt", "catacomb", "cellar"),
        "name": "16-Bit Dungeon Cavern World Kit",
        "perspective": "top_down",
        "pixel_crisp": True,
        "tile_size": 64,
        "primary_terrain_prompt": "crisp 16-bit pixel art dark slate dungeon stone floor tiles, sharp pixel bricks",
        "secondary_terrain_prompt": "crisp 16-bit pixel art deep earthen cavern dirt and pebbles, retro RPG style",
        "backdrop_prompt": "",
        "props": [
            {"id": "prop_pixel_torch", "name": "Pixel Brazier Stand", "shape": "lantern", "prompt": "crisp 16-bit pixel art iron dungeon brazier with bright orange fire"},
            {"id": "prop_pixel_crate", "name": "Dungeon Timber Crate", "shape": "crate", "prompt": "crisp 16-bit pixel art wooden supply crate with brass corners"},
        ],
    },
    {
        "keywords": ("dungeon", "cavern", "crypt", "catacomb", "stone", "fantasy", "dark", "painterly"),
        "name": "Dark Fantasy Dungeon Stone World Kit",
        "perspective": "top_down",
        "pixel_crisp": False,
        "tile_size": 128,
        "primary_terrain_prompt": "hand-painted dark fantasy weathered dungeon stone flagstone floor tiles with subtle carved seams and damp moss dust, flat top-down lighting",
        "secondary_terrain_prompt": "hand-painted dark damp cavern earth and cracked slate rubble ground, muted cool charcoal tones, flat top-down lighting",
        "backdrop_prompt": "",
        "props": [
            {"id": "prop_dungeon_brazier", "name": "Iron Dungeon Brazier", "shape": "lantern", "prompt": "hand-painted dark fantasy wrought iron dungeon brazier stand with warm amber embers"},
            {"id": "prop_dungeon_crate", "name": "Iron-Bound Dungeon Crate", "shape": "crate", "prompt": "hand-painted dark oak dungeon supply crate reinforced with weathered iron bands"},
        ],
    },
    {
        "keywords": ("cozy", "farm", "bakery", "village", "pastel", "garden"),
        "name": "Cozy Meadow Village World Kit",
        "perspective": "top_down",
        "primary_terrain_prompt": "warm hand-painted honey-beige dirt garden footpath with small rounded pebbles, cheerful daylight",
        "secondary_terrain_prompt": "soft painterly sage meadow grass with tiny daisies and clover, flat cozy top-down view",
        "backdrop_prompt": "warm golden meadow rolling hills and puffy storybook clouds, painted 2D game parallax backdrop",
        "props": [
            {"id": "prop_mailbox", "name": "Cottage Wooden Postbox", "shape": "lantern", "prompt": "cozy hand-painted cottage wooden mailbox with red flag and ivy sprig"},
            {"id": "prop_flower_barrel", "name": "Sunbeam Planter Tub", "shape": "barrel", "prompt": "cozy hand-painted oak barrel planter overflowing with marigolds and green herbs"},
        ],
    },
    {
        "keywords": ("lava", "volcan", "hell", "magma", "forge", "basalt"),
        "name": "Obsidian Forge Caverns World Kit",
        "perspective": "top_down",
        "primary_terrain_prompt": "charred cracked dark basalt volcanic rock floor with faint orange ember veins",
        "secondary_terrain_prompt": "molten glowing magma river crust and cooling slag rock surface",
        "backdrop_prompt": "smoky volcanic caldera ridge with distant magma glow, painted 2D parallax backdrop",
        "props": [
            {"id": "prop_anvil_shrine", "name": "Obsidian Smith Anvil", "shape": "rock", "prompt": "heavy forged dark obsidian smithing anvil glowing faintly warm around base"},
        ],
    },
]


def suggest_world_kit_from_brief(brief: str, *, perspective: str = "top_down") -> dict[str, Any]:
    """Deterministically turn any free-text world description into an editable World Kit draft."""
    text = str(brief or "").strip()
    low = text.lower()
    persp = str(perspective or "top_down").strip().lower()
    explicit_persp = persp != "top_down"
    if re.search(r"\b(?:side[- ]?scroll(?:er|ing)?|side view|platformer)\b", low):
        persp = "side_scroller"
        explicit_persp = True
    elif re.search(r"\b(?:iso|isometric)\b", low):
        persp = "isometric"
        explicit_persp = True
    elif re.search(r"\b(?:top[- ]?down|overhead)\b", low):
        persp = "top_down"
        explicit_persp = True
    if persp not in ALLOWED_PERSPECTIVES:
        persp = "top_down"

    px_override = any(k in low for k in ("pixel", "16-bit", "8-bit", "retro", "snes", "gba"))
    is_painted_override = any(k in low for k in ("painterly", "hand-painted", "painted", "hd2d", "hd-2d", "hi-res"))

    chosen = None
    best_score = (0, -1)
    for rec in _WORLD_RECIPES:
        hits = sum(1 for kw in rec["keywords"] if kw in low)
        if hits > 0:
            style_match = 1 if (not is_painted_override and bool(rec.get("pixel_crisp", False)) == px_override) or (is_painted_override and not bool(rec.get("pixel_crisp", False))) else 0
            score = (hits, style_match)
            if score > best_score:
                best_score = score
                chosen = rec

    if chosen is not None:
        eff_px = True if px_override else (False if is_painted_override else bool(chosen.get("pixel_crisp", False)))
        return {
            "name": chosen["name"],
            "perspective": persp if explicit_persp else chosen.get("perspective", persp),
            "tile_size": 64 if eff_px else int(chosen.get("tile_size", 128)),
            "pixel_crisp": eff_px,
            "primary_terrain_prompt": chosen["primary_terrain_prompt"],
            "secondary_terrain_prompt": chosen["secondary_terrain_prompt"],
            "backdrop_prompt": chosen["backdrop_prompt"],
            "props": copy.deepcopy(chosen.get("props", [])),
        }

    short_label = " ".join(w.capitalize() for w in re.findall(r"[A-Za-z0-9]+", text)[:4]) or "Custom World"
    is_px = "pixel" in low or "16-bit" in low or "8-bit" in low
    return {
        "name": f"{short_label} World Kit",
        "perspective": persp,
        "tile_size": 64 if is_px else 128,
        "pixel_crisp": is_px,
        "primary_terrain_prompt": f"primary walkable terrain floor matching {text}" if text else "textured stone floor tiles",
        "secondary_terrain_prompt": f"secondary transition ground surrounding {text}" if text else "soft natural earth and moss ground",
        "backdrop_prompt": f"atmospheric distant horizon parallax backdrop for {text}" if ("platform" in low or "side" in low or "sky" in low) else "",
        "props": [
            {
                "id": "prop_landmark",
                "name": f"{short_label} Landmark Prop",
                "shape": "rock",
                "prompt": f"distinctive 2D game environment prop matching {text or 'fantasy exploration'}",
            }
        ],
    }


def _infer_prop_shape(cid: str, name: str, prompt: str) -> str:
    txt = f"{cid} {name} {prompt}".lower()
    if any(k in txt for k in ("torch", "brazier", "lantern", "lamp", "beacon", "sconce", "candle")):
        return "lantern"
    if any(k in txt for k in ("tree", "bush", "flora", "pine", "fern", "shrub", "vine", "mushroom")):
        return "tree"
    if any(k in txt for k in ("pillar", "column", "statue", "monolith", "obelisk", "totem", "arch")):
        return "pillar"
    if any(k in txt for k in ("rock", "stone", "boulder", "crystal", "terminal", "console", "altar", "shrine")):
        return "rock"
    return "crate"


def _normalize_props_spec(props: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not props:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(props):
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid prop definition at index {idx}")
        raw_id = str(raw.get("id") or "").strip()
        if not raw_id:
            raw_id = f"prop_{sanitize_slug(str(raw.get('name') or f'object_{idx + 1}'), f'object_{idx + 1}')}"
        cid = validate_safe_id(raw_id, "prop.id")
        if cid in seen:
            raise ValueError(f"Duplicate prop id: {cid!r}")
        seen.add(cid)
        name_str = str(raw.get("name") or cid).strip()
        prompt_str = str(raw.get("prompt") or name_str).strip()
        raw_shape = str(raw.get("shape") or "").strip().lower()
        shape_str = raw_shape if raw_shape else _infer_prop_shape(cid, name_str, prompt_str)
        out.append({
            "id": cid,
            "name": name_str,
            "shape": shape_str,
            "prompt": prompt_str,
        })
    return out


# --- Kit QA, Manifest, & CRUD ---

def run_world_kit_qa(kit_dir: Path, kit: dict[str, Any]) -> dict[str, Any]:
    """Evaluate mathematical edge-seam continuity on tiles/backdrops and transparency/clipping on props."""
    scores: list[int] = []
    seam_deltas: list[float] = []

    for comp in kit.get("components", []):
        rel = str(comp.get("file") or "")
        fpath = (kit_dir / rel).resolve()
        if not fpath.is_file():
            comp["qa_score"] = 0
            comp["qa_grade"] = "F"
            comp["qa_flags"] = ["missing_file"]
            continue

        flags: list[str] = []
        score = 100
        try:
            with Image.open(fpath) as im:
                rgba = im.convert("RGBA")
                w, h = rgba.size
                comp["width"] = w
                comp["height"] = h
                arr = np.asarray(rgba, dtype=np.float32)
        except Exception:
            comp["qa_score"] = 0
            comp["qa_grade"] = "F"
            comp["qa_flags"] = ["unreadable_png"]
            continue

        kind = comp.get("kind")
        if kind == "tile":
            lr_diff = float(np.abs(arr[:, 0, :3] - arr[:, -1, :3]).mean())
            tb_diff = float(np.abs(arr[0, :, :3] - arr[-1, :, :3]).mean())
            seam_delta = round(max(lr_diff, tb_diff), 2)
            comp["seam_delta"] = seam_delta
            seam_deltas.append(seam_delta)
            if seam_delta > 26.0:
                flags.append("high_seam_discontinuity")
                score -= 25
            if w >= 32 and h >= 32:
                gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)
                lap = np.abs(
                    4.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
                )
                lh, lw = lap.shape
                cw0, cw1 = int(lw * 0.28), int(lw * 0.72)
                ch0, ch1 = int(lh * 0.28), int(lh * 0.72)
                center_mask = np.zeros_like(lap, dtype=bool)
                center_mask[ch0:ch1, cw0:cw1] = True
                q_h, q_w = max(2, lh // 4), max(2, lw // 4)
                corner_mask = np.zeros_like(lap, dtype=bool)
                corner_mask[:q_h, :q_w] = True
                corner_mask[:q_h, -q_w:] = True
                corner_mask[-q_h:, :q_w] = True
                corner_mask[-q_h:, -q_w:] = True
                corner_var = float(np.var(lap[corner_mask])) if corner_mask.any() else 0.0
                center_var = float(np.var(lap[center_mask])) if center_mask.any() else corner_var
                ratio = round(center_var / max(1e-3, corner_var), 3) if corner_var >= 20.0 else 1.0
                comp["center_sharpness_ratio"] = ratio
                if corner_var >= 20.0 and ratio < 0.55:
                    flags.append("tile_center_blur")
                    score -= 20
        elif kind == "atlas":
            if str(kit.get("perspective") or "").lower() == "side_scroller":
                check_alpha_arr = arr[:, :, 3]
                blob_rel = str(kit.get("blob_atlas_file") or "")
                blob_p = (kit_dir / blob_rel).resolve() if blob_rel else None
                if blob_p is not None and blob_p.is_file():
                    try:
                        with Image.open(blob_p) as bim:
                            check_alpha_arr = np.asarray(bim.convert("RGBA"), dtype=np.float32)[:, :, 3]
                    except Exception:
                        pass
                non_opaque = check_alpha_arr < 240.0
                if int(non_opaque.sum()) >= 64:
                    haze_frac = float(((check_alpha_arr > 16.0) & (check_alpha_arr < 180.0)).sum()) / float(non_opaque.sum())
                    comp["haze_fraction"] = round(haze_frac, 3)
                    if haze_frac > 0.14:
                        flags.append("atlas_edge_haze")
                        score -= 15
        elif kind == "backdrop":
            try:
                from studio_runtime import asset_qa as _aqa  # noqa: PLC0415
            except ImportError:
                import asset_qa as _aqa  # type: ignore[no-redef]  # noqa: PLC0415
            bseam = _aqa.analyze_backdrop_seam_qa(Image.fromarray(arr[:, :, :3].astype(np.uint8), "RGB"))
            seam_delta = float(bseam["seam_delta"])
            comp["seam_delta"] = seam_delta
            comp["backdrop_seam_qa"] = bseam
            seam_deltas.append(seam_delta)
            if seam_delta > 28.0 or "backdrop_horizontal_seam" in bseam.get("flags", []):
                flags.append("high_horizontal_seam")
                score -= 25
            if "backdrop_horizon_mismatch" in bseam.get("flags", []):
                flags.append("backdrop_horizon_mismatch")
                score -= 12
        elif kind == "prop":
            alpha = arr[:, :, 3]
            fg_pct = float((alpha > 20).mean()) * 100.0
            comp["foreground_pct"] = round(fg_pct, 1)
            if fg_pct < 1.5:
                flags.append("empty_prop")
                score -= 55
            elif fg_pct > 85.0:
                flags.append("prop_missing_transparency")
                score -= 30
            ys, xs = np.where(alpha > 20)
            if ys.size > 0 and xs.size > 0:
                y0, y1 = int(ys.min()), int(ys.max())
                x0, x1 = int(xs.min()), int(xs.max())
                bbox_corners = np.array([
                    arr[y0, x0, :4],
                    arr[y0, x1, :4],
                    arr[y1, x0, :4],
                    arr[y1, x1, :4],
                ], dtype=np.float32)
                if float(bbox_corners[:, 3].min()) > 180.0 and float(bbox_corners[:, :3].std(axis=0).max()) < 14.0:
                    flags.append("prop_solid_background")
                    score -= 30
            edge_fg = bool(
                (alpha[0, :] > 24).any()
                or (alpha[-1, :] > 24).any()
                or (alpha[:, 0] > 24).any()
                or (alpha[:, -1] > 24).any()
            )
            if edge_fg:
                flags.append("prop_edge_clipped")
                score -= 20

        score = max(0, min(100, score))
        grade = "A" if score >= 90 else ("B" if score >= 75 else ("C" if score >= 60 else "D"))
        comp["qa_score"] = score
        comp["qa_grade"] = grade
        comp["qa_flags"] = flags
        comp["human_review_required"] = True
        scores.append(score)

    kit["qa_summary"] = {
        "checked_at": _now_iso(),
        "avg_score": round(sum(scores) / max(1, len(scores)), 1),
        "components_checked": len(scores),
        "max_seam_delta": round(max(seam_deltas), 2) if seam_deltas else 0.0,
        "flagged_count": sum(1 for c in kit.get("components", []) if c.get("qa_flags")),
    }
    return kit


def _sync_review_counts(kit: dict[str, Any]) -> dict[str, Any]:
    counts = {"pending": 0, "approved": 0, "rejected": 0}
    for comp in kit.get("components", []):
        st = str(comp.get("review_state") or "pending")
        if st in counts:
            counts[st] += 1
    kit["review_counts"] = counts
    return kit


def write_world_manifest(kit_dir: Path, kit: dict[str, Any]) -> Path:
    manifest = {
        "schema_version": 1,
        "kit_id": kit["id"],
        "name": kit["name"],
        "project_id": kit.get("project_id"),
        "perspective": kit["perspective"],
        "tile_size": kit["tile_size"],
        "pixel_crisp": kit["pixel_crisp"],
        "autotile_mode": kit.get("autotile_mode") or ("isometric_diamond" if kit["perspective"] == "isometric" else "blob47"),
        "blob_atlas_file": kit.get("blob_atlas_file"),
        "iso_atlas_file": kit.get("iso_atlas_file"),
        "collision_enabled": bool(kit.get("collision_enabled", True)),
        "assets": [
            {
                "id": c["id"],
                "name": c["name"],
                "group": c["group"],
                "kind": c["kind"],
                "file": c["file"],
                "width": c["width"],
                "height": c["height"],
                "status": c["status"],
                "review_state": c["review_state"],
                "qa_score": c.get("qa_score"),
                "seam_delta": c.get("seam_delta"),
            }
            for c in kit.get("components", [])
        ],
        "generated_at": kit.get("updated_at"),
    }
    mpath = kit_dir / "world_manifest.json"
    _write_json_atomic(mpath, manifest)
    return mpath


def _hydrate_world_kit(worlds_root: Path, data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    kid = out["id"]
    persp = str(out.get("perspective") or "top_down").strip().lower()
    out.setdefault("autotile_mode", "isometric_diamond" if persp == "isometric" else "blob47")
    out.setdefault("collision_enabled", True)
    blob_rel = out.get("blob_atlas_file")
    iso_rel = out.get("iso_atlas_file")
    kdir = worlds_root / kid
    if not blob_rel and (kdir / "assets" / "tiles" / "atlas_blob.png").is_file():
        blob_rel = "assets/tiles/atlas_blob.png"
        out["blob_atlas_file"] = blob_rel
    if not iso_rel and (kdir / "assets" / "tiles" / "atlas_iso.png").is_file():
        iso_rel = "assets/tiles/atlas_iso.png"
        out["iso_atlas_file"] = iso_rel
    out["blob_atlas_url"] = f"/api/world_kits/{kid}/assets/{blob_rel}" if blob_rel else ""
    out["iso_atlas_url"] = f"/api/world_kits/{kid}/assets/{iso_rel}" if iso_rel else ""
    for c in out.get("components", []):
        rel = str(c.get("file") or "")
        c["preview_url"] = f"/api/world_kits/{kid}/assets/{rel}" if rel else ""
    _sync_review_counts(out)
    return out


def create_world_kit(
    worlds_root: Path,
    *,
    name: str,
    kit_id: str | None = None,
    description: str = "",
    project_id: str = "",
    perspective: str = "top_down",
    tile_size: int = 128,
    pixel_crisp: bool = False,
    collision_enabled: bool = True,
    primary_terrain_prompt: str = "",
    secondary_terrain_prompt: str = "",
    backdrop_prompt: str = "",
    props: list[dict[str, Any]] | None = None,
    generate_gpu: bool = True,
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("World kit name is required")
    persp = str(perspective or "top_down").strip().lower()
    if persp not in ALLOWED_PERSPECTIVES:
        raise ValueError(f"Unsupported perspective {persp!r}; allowed: {sorted(ALLOWED_PERSPECTIVES)}")
    ts = int(tile_size)
    if ts not in ALLOWED_TILE_SIZES:
        raise ValueError(f"Unsupported tile_size {ts!r}; allowed: {sorted(ALLOWED_TILE_SIZES)}")

    p_prompt = str(primary_terrain_prompt or "seamless natural cobblestone floor tiles").strip()
    s_prompt = str(secondary_terrain_prompt or "seamless organic forest grass and moss ground").strip()
    b_prompt = str(backdrop_prompt or "").strip()
    props_spec = _normalize_props_spec(props)

    worlds_root.mkdir(parents=True, exist_ok=True)
    if kit_id is not None and str(kit_id).strip():
        kid = validate_safe_id(kit_id, "kit_id")
        kdir = safe_world_dir(worlds_root, kid)
        if (kdir / "world_kit.json").exists():
            raise FileExistsError(f"World kit already exists: {kid}")
    else:
        base_slug = sanitize_slug(clean_name)
        kid = base_slug
        suffix = 2
        while (safe_world_dir(worlds_root, kid) / "world_kit.json").exists():
            kid = f"{base_slug}_{suffix}"
            suffix += 1
        kdir = safe_world_dir(worlds_root, kid)

    (kdir / "assets" / "tiles").mkdir(parents=True, exist_ok=True)
    if props_spec:
        (kdir / "assets" / "props").mkdir(parents=True, exist_ok=True)
    if b_prompt:
        (kdir / "assets" / "backdrop").mkdir(parents=True, exist_ok=True)

    # Always synthesize immediate procedural preview tiles/atlas so structure is valid before/without GPU
    prim_im = _render_procedural_terrain(p_prompt, ts, seed=42, pixel_crisp=bool(pixel_crisp), alt=False)
    sec_im = _render_procedural_terrain(s_prompt, ts, seed=77, pixel_crisp=bool(pixel_crisp), alt=True)
    atlas_im, var_a, var_b = build_autotile_atlas(prim_im, sec_im, ts, pixel_crisp=bool(pixel_crisp))
    blob_im = build_blob_autotile_atlas(prim_im, sec_im, ts, perspective=persp, pixel_crisp=bool(pixel_crisp))
    iso_rel: str | None = None
    if persp == "isometric":
        iso_im = build_isometric_tile_atlas(prim_im, sec_im, ts, pixel_crisp=bool(pixel_crisp))
        iso_rel = "assets/tiles/atlas_iso.png"
        iso_im.save(kdir / iso_rel, "PNG")

    prim_im.save(kdir / "assets" / "tiles" / "tile_primary.png", "PNG")
    sec_im.save(kdir / "assets" / "tiles" / "tile_secondary.png", "PNG")
    var_a.save(kdir / "assets" / "tiles" / "tile_variant_a.png", "PNG")
    var_b.save(kdir / "assets" / "tiles" / "tile_variant_b.png", "PNG")
    atlas_im.save(kdir / "assets" / "tiles" / "atlas_autotile.png", "PNG")
    blob_im.save(kdir / "assets" / "tiles" / "atlas_blob.png", "PNG")

    if b_prompt and not generate_gpu:
        _render_procedural_backdrop(b_prompt, pixel_crisp=bool(pixel_crisp)).save(
            kdir / "assets" / "backdrop" / "backdrop_parallax.png", "PNG"
        )
    if not generate_gpu:
        for pr in props_spec:
            _render_procedural_prop(pr, size=256, pixel_crisp=bool(pixel_crisp)).save(
                kdir / "assets" / "props" / f"{pr['id']}.png", "PNG"
            )

    init_status = "queued" if generate_gpu else "ready"
    components: list[dict[str, Any]] = [
        {"id": "tile_primary", "name": "Primary Terrain Tile", "group": "tiles", "kind": "tile", "file": "assets/tiles/tile_primary.png", "width": ts, "height": ts, "prompt": p_prompt, "status": init_status},
        {"id": "tile_secondary", "name": "Secondary Terrain Tile", "group": "tiles", "kind": "tile", "file": "assets/tiles/tile_secondary.png", "width": ts, "height": ts, "prompt": s_prompt, "status": init_status},
        {"id": "tile_variant_a", "name": "Primary Shifted Variant", "group": "tiles", "kind": "tile", "file": "assets/tiles/tile_variant_a.png", "width": ts, "height": ts, "prompt": p_prompt, "status": init_status},
        {"id": "tile_variant_b", "name": "Secondary Shifted Variant", "group": "tiles", "kind": "tile", "file": "assets/tiles/tile_variant_b.png", "width": ts, "height": ts, "prompt": s_prompt, "status": init_status},
        {"id": "atlas_autotile", "name": "4-Bit Auto-Tile Atlas (16 Masks)", "group": "atlas", "kind": "atlas", "file": "assets/tiles/atlas_autotile.png", "width": ts * 4, "height": ts * 4, "prompt": "", "status": init_status},
    ]
    if b_prompt:
        components.append({
            "id": "backdrop_parallax",
            "name": "Parallax Horizon Backdrop",
            "group": "backdrop",
            "kind": "backdrop",
            "file": "assets/backdrop/backdrop_parallax.png",
            "width": 1024,
            "height": 512,
            "prompt": b_prompt,
            "status": init_status,
        })
    for pr in props_spec:
        components.append({
            "id": pr["id"],
            "name": pr["name"],
            "group": "props",
            "kind": "prop",
            "shape": pr["shape"],
            "file": f"assets/props/{pr['id']}.png",
            "width": 256,
            "height": 256,
            "prompt": pr["prompt"],
            "status": init_status,
        })

    for comp in components:
        comp.update({
            "review_state": "pending",
            "review_note": "",
            "review_updated_by": None,
            "review_updated_at": None,
            "approval_source": None,
            "agent_recommendation": None,
            "qa_score": None,
            "qa_grade": None,
            "qa_flags": [],
        })

    now = _now_iso()
    kit_data: dict[str, Any] = {
        "schema_version": 1,
        "id": kid,
        "name": clean_name,
        "description": str(description or "").strip(),
        "project_id": str(project_id or "").strip() or None,
        "perspective": persp,
        "tile_size": ts,
        "pixel_crisp": bool(pixel_crisp),
        "autotile_mode": "isometric_diamond" if persp == "isometric" else "blob47",
        "blob_atlas_file": "assets/tiles/atlas_blob.png",
        "iso_atlas_file": iso_rel,
        "collision_enabled": bool(collision_enabled),
        "primary_terrain_prompt": p_prompt,
        "secondary_terrain_prompt": s_prompt,
        "backdrop_prompt": b_prompt,
        "status": init_status,
        "components": components,
        "gpu_timings": None,
        "created_at": now,
        "updated_at": now,
    }
    if not generate_gpu:
        run_world_kit_qa(kdir, kit_data)
    _sync_review_counts(kit_data)
    _write_json_atomic(kdir / "world_kit.json", kit_data)
    write_world_manifest(kdir, kit_data)
    return _hydrate_world_kit(worlds_root, kit_data)


def get_world_kit(worlds_root: Path, kit_id: str) -> dict[str, Any] | None:
    kdir = safe_world_dir(worlds_root, kit_id)
    kfile = kdir / "world_kit.json"
    if not kfile.is_file():
        return None
    data = json.loads(kfile.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or kit_id)
    return _hydrate_world_kit(worlds_root, data)


def list_world_kits(worlds_root: Path, project_id: str = "") -> list[dict[str, Any]]:
    if not worlds_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for kdir in worlds_root.iterdir():
        if not kdir.is_dir():
            continue
        kfile = kdir / "world_kit.json"
        if not kfile.is_file():
            continue
        try:
            data = json.loads(kfile.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if project_id and str(data.get("project_id") or "") != project_id:
                continue
            data["id"] = str(data.get("id") or kdir.name)
            out.append(_hydrate_world_kit(worlds_root, data))
        except Exception:
            continue
    out.sort(key=lambda item: (str(item.get("updated_at") or ""), str(item.get("id") or "")), reverse=True)
    return out


def save_world_kit_raw(worlds_root: Path, kit_data: dict[str, Any]) -> dict[str, Any]:
    kdir = safe_world_dir(worlds_root, kit_data["id"])
    clean = dict(kit_data)
    for c in clean.get("components", []):
        c.pop("preview_url", None)
    clean["updated_at"] = _now_iso()
    _sync_review_counts(clean)
    _write_json_atomic(kdir / "world_kit.json", clean)
    write_world_manifest(kdir, clean)
    return _hydrate_world_kit(worlds_root, clean)


def update_world_kit_review(
    worlds_root: Path,
    kit_id: str,
    *,
    component_ids: list[str],
    state: str,
    note: str = "",
    updated_by: str = "user",
) -> dict[str, Any]:
    existing = get_world_kit(worlds_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown world kit: {kit_id}")
    st = str(state or "").strip().lower()
    if st not in VALID_REVIEW_STATES:
        raise ValueError(f"Invalid review state: {state!r}")
    wanted = {str(x).strip() for x in component_ids if str(x).strip()}
    if not wanted:
        raise ValueError("Provide at least one componentId")
    known = {c["id"] for c in existing["components"]}
    unknown = sorted(wanted - known)
    if unknown:
        raise ValueError(f"Unknown component IDs: {unknown}")
    now = _now_iso()
    actor = str(updated_by or "user").strip()[:48]
    src = "human" if actor in ("user", "human") else "agent"
    for comp in existing["components"]:
        if comp["id"] in wanted:
            comp["review_state"] = st
            comp["review_note"] = str(note or "").strip()
            comp["review_updated_by"] = actor
            comp["review_updated_at"] = now
            comp["approval_source"] = src
    return save_world_kit_raw(worlds_root, existing)


def reroll_world_component(
    worlds_root: Path,
    kit_id: str,
    comp_id: str,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Deterministically reroll a world kit component and refresh derived autotile atlases & QA."""
    existing = get_world_kit(worlds_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown world kit: {kit_id}")
    kdir = safe_world_dir(worlds_root, kit_id)
    comp = next((c for c in existing.get("components", []) if c.get("id") == comp_id), None)
    if comp is None:
        raise ValueError(f"Unknown component ID: {comp_id!r}")

    new_seed = int(seed) if seed is not None else (int(comp.get("seed") or 42) + 97)
    comp["seed"] = new_seed
    ts = int(existing.get("tile_size") or 128)
    persp = str(existing.get("perspective") or "top_down")
    pixel_crisp = bool(existing.get("pixel_crisp", False))
    p_prompt = str(existing.get("primary_terrain_prompt") or "")
    s_prompt = str(existing.get("secondary_terrain_prompt") or "")
    b_prompt = str(existing.get("backdrop_prompt") or "")

    rebuild_atlases = False
    target_path = kdir / str(comp["file"])
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if comp_id == "tile_primary":
        im = _render_procedural_terrain(p_prompt, ts, seed=new_seed, pixel_crisp=pixel_crisp, alt=False)
        im.save(target_path, "PNG")
        comp["width"], comp["height"] = im.size
        rebuild_atlases = True
    elif comp_id == "tile_secondary":
        im = _render_procedural_terrain(s_prompt, ts, seed=new_seed, pixel_crisp=pixel_crisp, alt=True)
        im.save(target_path, "PNG")
        comp["width"], comp["height"] = im.size
        rebuild_atlases = True
    elif comp_id in ("tile_variant_a", "tile_variant_b"):
        base_prompt = p_prompt if comp_id == "tile_variant_a" else s_prompt
        im = _render_procedural_terrain(base_prompt, ts, seed=new_seed, pixel_crisp=pixel_crisp, alt=(comp_id == "tile_variant_b"))
        im.save(target_path, "PNG")
        comp["width"], comp["height"] = im.size
    elif comp.get("kind") == "backdrop":
        im = _render_procedural_backdrop(b_prompt or p_prompt, pixel_crisp=pixel_crisp, seed=new_seed)
        im.save(target_path, "PNG")
        comp["width"], comp["height"] = im.size
    elif comp.get("kind") == "prop":
        im = _render_procedural_prop(comp, size=256, pixel_crisp=pixel_crisp, seed=new_seed)
        im.save(target_path, "PNG")
        comp["width"], comp["height"] = im.size
    else:
        rebuild_atlases = True

    if rebuild_atlases:
        prim_p = kdir / "assets" / "tiles" / "tile_primary.png"
        sec_p = kdir / "assets" / "tiles" / "tile_secondary.png"
        if prim_p.is_file() and sec_p.is_file():
            with Image.open(prim_p) as pi, Image.open(sec_p) as si:
                prim_im = pi.convert("RGBA")
                sec_im = si.convert("RGBA")
            atlas_im, var_a, var_b = build_autotile_atlas(prim_im, sec_im, ts, pixel_crisp=pixel_crisp, seed=new_seed)
            blob_im = build_blob_autotile_atlas(prim_im, sec_im, ts, perspective=persp, pixel_crisp=pixel_crisp, seed=new_seed)
            atlas_im.save(kdir / "assets" / "tiles" / "atlas_autotile.png", "PNG")
            blob_im.save(kdir / "assets" / "tiles" / "atlas_blob.png", "PNG")
            existing["blob_atlas_file"] = "assets/tiles/atlas_blob.png"
            if comp_id in ("tile_primary", "tile_secondary", "atlas_autotile"):
                var_a.save(kdir / "assets" / "tiles" / "tile_variant_a.png", "PNG")
                var_b.save(kdir / "assets" / "tiles" / "tile_variant_b.png", "PNG")
            if persp == "isometric":
                iso_im = build_isometric_tile_atlas(prim_im, sec_im, ts, pixel_crisp=pixel_crisp, seed=new_seed)
                iso_im.save(kdir / "assets" / "tiles" / "atlas_iso.png", "PNG")
                existing["iso_atlas_file"] = "assets/tiles/atlas_iso.png"

    comp["review_state"] = "pending"
    comp["status"] = "ready"
    comp["approval_source"] = None
    run_world_kit_qa(kdir, existing)
    return save_world_kit_raw(worlds_root, existing)


def update_world_kit_recommendation(
    worlds_root: Path,
    kit_id: str,
    *,
    component_ids: list[str],
    state: str,
    note: str = "",
    updated_by: str = "mcp_agent",
) -> dict[str, Any]:
    existing = get_world_kit(worlds_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown world kit: {kit_id}")
    st = str(state or "").strip().lower()
    if st not in VALID_RECOMMEND_STATES:
        raise ValueError(f"Invalid recommendation state: {state!r}")
    wanted = {str(x).strip() for x in component_ids if str(x).strip()}
    if not wanted:
        raise ValueError("Provide at least one componentId")
    known = {c["id"] for c in existing["components"]}
    unknown = sorted(wanted - known)
    if unknown:
        raise ValueError(f"Unknown component IDs: {unknown}")
    now = _now_iso()
    actor = str(updated_by or "mcp_agent").strip()[:48]
    for comp in existing["components"]:
        if comp["id"] in wanted:
            comp["agent_recommendation"] = {
                "state": st,
                "note": str(note or "").strip(),
                "updated_by": actor,
                "updated_at": now,
            }
    return save_world_kit_raw(worlds_root, existing)


def update_world_kit_parallax(
    worlds_root: Path,
    kit_id: str,
    parallax_planes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate and persist 4-plane parallax bindings onto a World Kit."""
    existing = get_world_kit(worlds_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown world kit: {kit_id}")
    if not isinstance(parallax_planes, list):
        raise ValueError("parallax_planes must be a list")
    cleaned: list[dict[str, Any]] = []
    for idx, p in enumerate(parallax_planes[:8]):
        if not isinstance(p, dict):
            continue
        pid = sanitize_slug(str(p.get("id") or f"plane_{idx}"), fallback=f"plane_{idx}")
        label = str(p.get("label") or pid).strip()[:48] or pid
        try:
            mul_f = float(p.get("mul") if p.get("mul") is not None else 0.5)
        except (TypeError, ValueError):
            mul_f = 0.5
        if not math.isfinite(mul_f):
            mul_f = 0.5
        mul_f = round(max(0.0, min(2.5, mul_f)), 3)
        src_url = str(p.get("srcUrl") or p.get("src_url") or "").strip()[:300]
        comp_id = str(p.get("compId") or p.get("comp_id") or "").strip()[:80]
        cleaned.append({
            "id": pid,
            "label": label,
            "mul": mul_f,
            "visible": bool(p.get("visible", True)),
            "srcUrl": src_url,
            "compId": comp_id,
        })
    existing["parallax_planes"] = cleaned
    existing["updated_at"] = _now_iso()
    kdir = safe_world_dir(worlds_root, existing["id"])
    write_world_manifest(kdir, existing)
    return save_world_kit_raw(worlds_root, existing)

