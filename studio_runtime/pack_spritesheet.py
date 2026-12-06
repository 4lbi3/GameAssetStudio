#!/usr/bin/env python3
"""Stabilized batch BiRefNet matting + engine-agnostic sprite sheet packer.

Runs natively on Windows host Python (64 GB RAM) when onnxruntime is present,
or inside game-asset-studio container as fallback. Computes a shared union
bounding box across unique frames so sprites never pump in scale or slide, and
supports seamless ping-pong subsampling for 2D game loops.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

try:
    from studio_runtime.birefnet_cutout import (
        DEFAULT_MODEL,
        create_session,
        decontaminate_matte_rgba,
        estimate_matte_rgb,
        heal_pixel_art_interior_holes,
        predict_alpha_birefnet,
        punch_interior_matte_pockets,
        remove_tiny_islands,
        resize_premultiplied_rgba,
    )
except ImportError:
    from birefnet_cutout import (  # type: ignore[no-redef]
        DEFAULT_MODEL,
        create_session,
        decontaminate_matte_rgba,
        estimate_matte_rgb,
        heal_pixel_art_interior_holes,
        predict_alpha_birefnet,
        punch_interior_matte_pockets,
        remove_tiny_islands,
        resize_premultiplied_rgba,
    )


def _black_flood_alpha(rgb_in: Image.Image, bg_thresh: int = 22) -> np.ndarray:
    arr = np.asarray(rgb_in.convert("RGB"), dtype=np.int16)
    corners = arr[[0, 0, -1, -1], [0, -1, 0, -1]]
    bg_rgb = np.median(corners, axis=0).astype(np.int16)
    matte_diff = np.abs(arr - bg_rgb).max(axis=2)
    mask = matte_diff <= int(bg_thresh)
    seed = np.zeros(mask.shape, dtype=bool)
    seed[0, :] = mask[0, :]
    seed[-1, :] = mask[-1, :]
    seed[:, 0] = mask[:, 0]
    seed[:, -1] = mask[:, -1]
    exterior = ndimage.binary_propagation(seed, mask=mask)
    return np.where(exterior, 0, 255).astype(np.uint8)


def make_checkerboard(width: int, height: int, step: int = 16) -> Image.Image:
    ys = np.arange(height, dtype=np.int32) // step
    xs = np.arange(width, dtype=np.int32) // step
    even = ((ys[:, None] + xs[None, :]) & 1) == 0
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[even] = (34, 38, 46)
    arr[~even] = (22, 25, 31)
    return Image.fromarray(arr, "RGB")


def normalize_island_cleanup_mode(raw: str | bool | None) -> str:
    if isinstance(raw, bool):
        return "auto" if raw else "off"
    val = str(raw if raw is not None else "auto").strip().lower()
    if val in ("", "auto", "smart", "true", "1", "yes", "on"):
        return "auto"
    if val in ("off", "none", "false", "0", "no", "keep", "preserve"):
        return "off"
    if val in ("strict", "aggressive", "all"):
        return "strict"
    raise ValueError(f"Unsupported clean_stray_islands={raw!r}; expected 'auto', 'off', or 'strict'.")


def _is_intentional_detached_detail(
    comp_rgb: np.ndarray,
    comp_alpha: np.ndarray,
    bg_rgb: np.ndarray,
    *,
    main_area: int = 20000,
) -> bool:
    """Distinguish intentional sparks, embers, lightning, and crisp props from faint BiRefNet matte crumbs."""
    size = int(comp_alpha.size)
    min_emissive_px = max(1, min(6, int(round(main_area * 0.00005))))
    if size < min_emissive_px:
        return False
    max_alpha = int(comp_alpha.max())
    if max_alpha < 95:
        return False

    rf = comp_rgb[:, 0].astype(np.float32) / 255.0
    gf = comp_rgb[:, 1].astype(np.float32) / 255.0
    bf = comp_rgb[:, 2].astype(np.float32) / 255.0
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)

    p90_val = float(np.percentile(cmax, 90))
    p90_sat = float(np.percentile(sat, 90))

    # 1. Emissive / vibrant VFX details (fire sparks, embers, electricity, magic motes — at any resolution)
    if (p90_val >= 0.52 and p90_sat >= 0.30) or p90_val >= 0.80:
        return True

    # 2. Deliberate crisp opaque accessories, projectiles, or debris (scaled proportionally to sprite body size)
    min_prop_px = max(4, min(16, int(round(main_area * 0.00018))))
    min_solid_px = max(3, int(round(min_prop_px * 0.70)))
    solid_px = int((comp_alpha >= 185).sum())
    mean_alpha = float(comp_alpha.mean())
    bg_vec = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 3)
    p75_matte_dist = float(np.percentile(np.linalg.norm(comp_rgb.astype(np.float32) - bg_vec, axis=1), 75))
    if size >= min_prop_px and solid_px >= min_solid_px and mean_alpha >= 175.0 and p75_matte_dist >= 24.0:
        return True

    return False


def _clean_cell_stray_alpha_islands(
    cell_im: Image.Image,
    *,
    mode: str | bool = "auto",
    bg_rgb: np.ndarray | tuple[float, float, float] = (27.0, 30.0, 36.0),
    return_stats: bool = False,
) -> Image.Image | tuple[Image.Image, dict]:
    """Clean BiRefNet matting specks on an RGBA frame/cell while protecting sparks, lightning, and crisp props in `auto`."""
    norm_mode = normalize_island_cleanup_mode(mode)
    empty_stats = {"mode": norm_mode, "islands_removed": 0, "pixels_removed": 0, "detached_preserved": 0}
    if norm_mode == "off":
        return (cell_im, empty_stats) if return_stats else cell_im

    arr = np.asarray(cell_im.convert("RGBA"), dtype=np.uint8)
    fg = arr[:, :, 3] > 24
    if int(fg.sum()) < 32:
        return (cell_im, empty_stats) if return_stats else cell_im
    labeled, num_feat = ndimage.label(fg)
    if num_feat <= 1:
        return (cell_im, empty_stats) if return_stats else cell_im

    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    main_area = int(sizes.max())
    thresh = max(80, math.ceil(main_area * 0.0055))
    bg_arr = np.asarray(bg_rgb, dtype=np.float32).reshape(3)

    drop_ids: list[int] = []
    preserved_count = 0
    for cid in range(1, num_feat + 1):
        sz = int(sizes[cid])
        if sz <= 0 or sz >= main_area or sz >= thresh:
            continue
        if norm_mode == "auto":
            cmask = labeled == cid
            if _is_intentional_detached_detail(
                arr[:, :, :3][cmask], arr[:, :, 3][cmask], bg_arr, main_area=main_area
            ):
                preserved_count += 1
                continue
        drop_ids.append(cid)

    if not drop_ids:
        stats = {"mode": norm_mode, "islands_removed": 0, "pixels_removed": 0, "detached_preserved": preserved_count}
        return (cell_im, stats) if return_stats else cell_im

    drop_lut = np.zeros(num_feat + 1, dtype=bool)
    drop_lut[drop_ids] = True
    drop_mask = drop_lut[labeled]
    dilated_drop = ndimage.binary_dilation(drop_mask, iterations=2) & (arr[:, :, 3] > 0) & (arr[:, :, 3] <= 24)
    full_clear = drop_mask | dilated_drop
    px_removed = int(full_clear.sum())

    cleaned = arr.copy()
    cleaned[full_clear] = 0
    out_im = Image.fromarray(cleaned, mode="RGBA")
    stats = {
        "mode": norm_mode,
        "islands_removed": len(drop_ids),
        "pixels_removed": px_removed,
        "detached_preserved": preserved_count,
    }
    return (out_im, stats) if return_stats else out_im


def select_evenly(files: list[Path], count: int) -> list[Path]:
    if count >= len(files):
        return list(files)
    indices = sorted({int(round(i)) for i in np.linspace(0, len(files) - 1, count)})
    while len(indices) < count:
        for cand in range(len(files)):
            if cand not in indices:
                indices.append(cand)
                if len(indices) == count:
                    break
        indices.sort()
    return [files[i] for i in indices[:count]]


def _get_cached_rgb(path: Path, raw_cache: dict[Path, Image.Image] | None) -> Image.Image:
    if raw_cache is not None and path in raw_cache:
        return raw_cache[path]
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    if raw_cache is not None:
        raw_cache[path] = rgb
    return rgb


def _trim_static_raw_frames(
    files: list[Path],
    min_keep: int = 8,
    mad_thresh: float = 1.2,
    raw_cache: dict[Path, Image.Image] | None = None,
) -> list[Path]:
    """Trim redundant near-static interior frames right after start or before end while keeping endpoints."""
    if len(files) <= min_keep:
        return list(files)

    thumbs: list[np.ndarray] = []
    for p in files:
        im_rgb = _get_cached_rgb(p, raw_cache)
        thumbs.append(np.asarray(im_rgb.convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32))

    # Drop static warm-up frames right after frame 0 that barely changed from frame 0
    keep_mask = [True] * len(files)
    for i in range(1, len(files) - 2):
        if sum(keep_mask) <= min_keep:
            break
        if float(np.abs(thumbs[i] - thumbs[0]).mean()) < mad_thresh:
            keep_mask[i] = False
        else:
            break

    # Drop static trailing frames just before final frame that already equal final frame
    last_idx = len(files) - 1
    for i in range(last_idx - 1, 1, -1):
        if sum(keep_mask) <= min_keep:
            break
        if not keep_mask[i]:
            continue
        if float(np.abs(thumbs[i] - thumbs[last_idx]).mean()) < mad_thresh:
            keep_mask[i] = False
        else:
            break

    trimmed = [f for f, k in zip(files, keep_mask) if k]
    return trimmed if len(trimmed) >= min_keep else list(files)


def _peak_diff_vs_start(files: list[Path], raw_cache: dict[Path, Image.Image] | None = None) -> tuple[float, float]:
    """Return (last_diff, max_interior_diff) in grayscale brightness space vs frame 0."""
    if len(files) < 3:
        return 0.0, 0.0
    thumbs: list[np.ndarray] = []
    for p in files:
        im_rgb = _get_cached_rgb(p, raw_cache)
        thumbs.append(np.asarray(im_rgb.convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32))
    diffs = [float(np.abs(t - thumbs[0]).mean()) for t in thumbs[1:]]
    return diffs[-1], max(diffs)


def _alpha_composite_clipped(dest: Image.Image, src: Image.Image, ox: int, oy: int) -> None:
    """Alpha-composite `src` onto `dest` at `(ox, oy)`, clipping safely when negative or overflowing."""
    dx0 = max(0, int(ox))
    dy0 = max(0, int(oy))
    dx1 = min(dest.width, int(ox) + src.width)
    dy1 = min(dest.height, int(oy) + src.height)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx0 = dx0 - int(ox)
    sy0 = dy0 - int(oy)
    sx1 = sx0 + (dx1 - dx0)
    sy1 = sy0 + (dy1 - dy0)
    if sx0 == 0 and sy0 == 0 and sx1 == src.width and sy1 == src.height:
        dest.alpha_composite(src, (dx0, dy0))
    else:
        dest.alpha_composite(src.crop((sx0, sy0, sx1, sy1)), (dx0, dy0))


def _measure_core_body_and_foot(im: Image.Image) -> tuple[int, int, float]:
    """Measure (core_body_height, foot_y, core_center_x) ignoring thin horizontal weapons/sparks."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    fg = arr[:, :, 3] > 24
    ys, xs = np.where(fg)
    if ys.size == 0 or xs.size == 0:
        return max(1, rgba.height // 2), rgba.height - 1, rgba.width / 2.0
    ys_all_max = int(ys.max())
    col_h = fg.sum(axis=0)
    core_cols = col_h >= max(1.0, float(col_h.max()) * 0.35)
    if int(core_cols.sum()) >= 2:
        c_ys, c_xs = np.where(fg[:, core_cols])
        core_col_indices = np.where(core_cols)[0]
        core_h = max(1, int(c_ys.max() - c_ys.min() + 1)) if c_ys.size else max(1, ys_all_max - int(ys.min()) + 1)
        core_foot_y = int(c_ys.max()) if c_ys.size else ys_all_max
        foot_y = min(ys_all_max, max(core_foot_y, int(np.percentile(ys, 98.5))))
        core_cx = float(core_col_indices.mean())
        return core_h, foot_y, core_cx
    return max(1, ys_all_max - int(ys.min()) + 1), int(np.percentile(ys, 98.5)), float(xs.mean())


def _temporal_clean_rgba_frames(rgba_frames: list[Image.Image]) -> list[Image.Image]:
    """Strip dark cast-shadow puddles under ankle baseline and temporally stabilize fringe alpha."""
    if len(rgba_frames) < 3:
        return rgba_frames
    arrs = [np.asarray(im.convert("RGBA"), dtype=np.uint8).copy() for im in rgba_frames]
    fg0 = arrs[0][:, :, 3] > 24
    ys0 = np.where(fg0)[0]
    if ys0.size >= 16:
        f0_y0, f0_y1 = int(ys0.min()), int(ys0.max())
        f0_h = max(1, f0_y1 - f0_y0 + 1)
        y_ank = f0_y1 - max(4, int(round(0.08 * f0_h)))
        h = arrs[0].shape[0]
        yy = np.arange(h, dtype=np.int32)[:, None]
        fg0_dilated = ndimage.binary_dilation(fg0, iterations=2)
        struct3 = np.ones((3, 3), dtype=bool)
        for i in range(1, len(arrs)):
            a_i = arrs[i][:, :, 3]
            fg_i = a_i > 24
            rgb_i = arrs[i][:, :, :3].astype(np.float32)
            luma_i = 0.299 * rgb_i[:, :, 0] + 0.587 * rgb_i[:, :, 1] + 0.114 * rgb_i[:, :, 2]
            dark_low = (yy >= y_ank) & (a_i > 0) & (~fg0) & (luma_i < 32.0) & (arrs[i][:, :, :3].max(axis=2) < 38)
            if dark_low.any():
                upper_fg_i = (yy < y_ank) & fg_i
                fg_body_i = fg_i & (~dark_low)
                body_dil = ndimage.binary_dilation(fg_body_i, iterations=2)
                fg_conn, _ = ndimage.label(fg_i, structure=struct3)
                upper_labels = set(np.unique(fg_conn[upper_fg_i]).tolist()) - {0}
                labeled, n_comp = ndimage.label(dark_low, structure=struct3)
                for cid in range(1, n_comp + 1):
                    comp = labeled == cid
                    if (comp & fg0_dilated).any() or (comp & body_dil).any():
                        continue
                    comp_fg_labels = set(np.unique(fg_conn[comp]).tolist()) - {0}
                    if comp_fg_labels & upper_labels:
                        continue
                    arrs[i][comp] = 0

    alphas = np.stack([a[:, :, 3] for a in arrs], axis=0)
    out_ims: list[Image.Image] = []
    n = len(arrs)
    for i in range(n):
        prev_a = alphas[max(0, i - 1)]
        cur_a = alphas[i]
        next_a = alphas[min(n - 1, i + 1)]
        fringe = (cur_a > 12) & (cur_a < 230) & ((prev_a > 8) | (next_a > 8))
        if fringe.any():
            med_a = np.median(np.stack([prev_a, cur_a, next_a], axis=0), axis=0).astype(np.uint8)
            cur_a = cur_a.copy()
            cur_a[fringe] = med_a[fringe]
            arrs[i][:, :, 3] = cur_a
            arrs[i][cur_a == 0, :3] = 0
        out_ims.append(Image.fromarray(arrs[i], "RGBA"))
    return out_ims


def _close_cyclic_loop_seam(
    cell_frames: list[Image.Image],
    blend_frames: int = 2,
    *,
    pixel_art_grid: int = 0,
) -> list[Image.Image]:
    """Smoothly align/blend trailing frames toward Frame 0 without pixel-art blur or limb ghosts."""
    n = len(cell_frames)
    if n < 6:
        return cell_frames
    k = max(2, min(int(blend_frames), n // 4))
    arr0 = np.asarray(cell_frames[0].convert("RGBA"), dtype=np.float32)
    fg0 = arr0[:, :, 3] > 24.0
    if not fg0.any():
        return cell_frames
    ys0, xs0 = np.where(fg0)
    cy0, cx0 = float(ys0.mean()), float(xs0.mean())

    a0 = arr0[:, :, 3:4] / 255.0
    pm0 = arr0[:, :, :3] * a0

    out = list(cell_frames)
    start_tail = n - k
    step_px = max(1, int(round(arr0.shape[0] / float(max(1, pixel_art_grid))))) if pixel_art_grid > 0 else 1

    for step_i in range(k):
        idx = start_tail + step_i
        w = 0.20 + 0.28 * (float(step_i) / float(max(1, k - 1)))
        arr_t = np.asarray(cell_frames[idx].convert("RGBA"), dtype=np.float32)
        fgt = arr_t[:, :, 3] > 24.0
        dy, dx = 0.0, 0.0
        if fgt.any():
            yst, xst = np.where(fgt)
            dy = float(yst.mean()) - cy0
            dx = float(xst.mean()) - cx0

        if pixel_art_grid > 0:
            # Nearest integer pixel-grid centroid snap only — zero bilinear resampling or alpha cross-fade
            sy_grid = int(round((w * (-dy)) / float(step_px))) * step_px
            sx_grid = int(round((w * (-dx)) / float(step_px))) * step_px
            if sy_grid != 0 or sx_grid != 0:
                arr_u8 = np.asarray(cell_frames[idx].convert("RGBA"), dtype=np.uint8)
                shifted = np.stack([
                    ndimage.shift(arr_u8[:, :, c], (sy_grid, sx_grid), order=0, mode="constant", cval=0)
                    for c in range(4)
                ], axis=-1).astype(np.uint8)
                shifted[shifted[:, :, 3] == 0, :3] = 0
                out[idx] = Image.fromarray(shifted, "RGBA")
            continue

        shift_y = (1.0 - w) * dy
        shift_x = (1.0 - w) * dx
        pm0_w = np.stack([ndimage.shift(pm0[:, :, c], (shift_y, shift_x), order=1, mode="constant", cval=0.0) for c in range(3)], axis=-1)
        a0_w = ndimage.shift(a0[:, :, 0], (shift_y, shift_x), order=1, mode="constant", cval=0.0)[:, :, None]

        # Measure shape agreement at aligned centroids so walk shifts don't fail the ghosting gate
        a0_cent = ndimage.shift(a0[:, :, 0], (dy, dx), order=1, mode="constant", cval=0.0)
        fg0_cent = a0_cent > 0.12
        inter = int(np.logical_and(fgt, fg0_cent).sum())
        union = int(np.logical_or(fgt, fg0_cent).sum())
        iou = float(inter) / float(max(1, union))
        if iou < 0.78:
            continue

        at = arr_t[:, :, 3:4] / 255.0
        pmt = arr_t[:, :, :3] * at
        shared_fg = (at > 0.12) & (a0_w[:, :, 0] > 0.12)[:, :, None]
        w_map = np.where(shared_fg, w, w * 0.25).astype(np.float32)
        pm_mix = (1.0 - w_map) * pmt + w_map * pm0_w
        a_mix = np.clip((1.0 - w_map) * at + w_map * a0_w, 0.0, 1.0)

        rgb_out = np.zeros_like(arr_t[:, :, :3])
        nz = a_mix[:, :, 0] > 1e-4
        rgb_out[nz] = np.clip(pm_mix[nz] / a_mix[nz], 0.0, 255.0)
        res = np.zeros_like(arr_t, dtype=np.uint8)
        res[:, :, :3] = np.clip(np.rint(rgb_out), 0, 255).astype(np.uint8)
        res[:, :, 3] = np.clip(np.rint(a_mix[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
        res[res[:, :, 3] == 0, :3] = 0
        out[idx] = Image.fromarray(res, "RGBA")
    return out


def pack_animation(
    frames_dir: Path,
    out_dir: Path,
    name: str,
    cell_size: int = 256,
    cols: int = 4,
    fps: int = 12,
    loop: bool = True,
    pingpong: bool = False,
    target_frames: int = 16,
    anchor: str = "bottom-center",
    cutout: str = "birefnet",
    pad_margin: int = 12,
    pixel_art_grid: int = 0,
    pixel_colors: int = 48,
    model_path: Path = DEFAULT_MODEL,
    session=None,
    trim_static: bool = False,
    return_to_start: bool = False,
    canonical_scale: bool = False,
    fixed_scale: float | None = None,
    fixed_foot_y: int | None = None,
    reference_frame_path: Path | None = None,
    close_cyclic_loop: bool = False,
    frame_durations: list[float] | None = None,
    lock_palette_to_frame0: bool = True,
    temporal_matting: str = "auto",
    trim_pack: bool = False,
    atlas_padding: int = 2,
    power_of_two: bool = False,
    clean_stray_islands: str | bool = "auto",
) -> dict:
    clean_mode = normalize_island_cleanup_mode(clean_stray_islands)
    raw_files = sorted([p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if not raw_files:
        raise FileNotFoundError(f"No frame images found in {frames_dir}")
    raw_index_by_path = {p: idx for idx, p in enumerate(raw_files)}

    raw_cache: dict[Path, Image.Image] = {}
    try:
        work_files = _trim_static_raw_frames(
            raw_files,
            min_keep=max(6, min(len(raw_files), target_frames // 2 + 2)),
            raw_cache=raw_cache,
        ) if (trim_static and not pingpong) else list(raw_files)

        fold_recovery = False
        if pingpong:
            # Select k unique forward frames spanning 0..peak so forward + reverse == target_frames
            k_forward = max(2, (target_frames // 2) + 1)
            unique_files = select_evenly(work_files, k_forward)
        elif return_to_start and len(work_files) >= 5:
            last_diff, max_diff = _peak_diff_vs_start(work_files, raw_cache=raw_cache)
            if max_diff > 0.5 and last_diff >= 0.70 * max_diff:
                fold_recovery = True
                n_fwd = max(4, min(len(work_files), int(round(target_frames * 0.625))))
                unique_files = select_evenly(work_files, n_fwd)
            else:
                unique_files = select_evenly(work_files, target_frames) if len(work_files) > target_frames else work_files
        else:
            kept = work_files[:-1] if (loop and len(work_files) >= 3) else work_files
            unique_files = select_evenly(kept, target_frames) if len(kept) > target_frames else kept

        session = session if session is not None else (create_session(model_path) if cutout == "birefnet" else None)
        rgba_unique: list[Image.Image] = []
        bboxes: list[tuple[int, int, int, int]] = []
        temporal_matting_stats: dict | None = None
        bg_est_shared = np.array([27.0, 30.0, 36.0], dtype=np.float32)

        if cutout == "birefnet":
            raw_rgbs: list[np.ndarray] = []
            raw_probs: list[np.ndarray] = []
            for fpath in unique_files:
                rgb_in = _get_cached_rgb(fpath, raw_cache)
                raw_rgbs.append(np.asarray(rgb_in, dtype=np.uint8).copy())
                alpha_im = predict_alpha_birefnet(rgb_in, model_path=model_path, session=session)
                raw_probs.append(np.asarray(alpha_im, dtype=np.float32) / 255.0)

            bg_est = estimate_matte_rgb(raw_rgbs[0], (raw_probs[0] * 255.0).astype(np.uint8)) if raw_rgbs else bg_est_shared
            bg_est_shared = bg_est.copy()
            tm_mode = str(temporal_matting or "auto").strip().lower()
            if tm_mode not in ("none", "off", "disabled") and len(raw_rgbs) >= 3:
                try:
                    from studio_runtime import temporal_matting as _tm  # noqa: PLC0415
                except ImportError:
                    import temporal_matting as _tm  # type: ignore[no-redef]  # noqa: PLC0415
                raw_rgbs, refined_alphas, temporal_matting_stats = _tm.refine_sequence_temporal_matting(
                    raw_rgbs,
                    raw_probs,
                    bg_rgb=bg_est,
                    pixel_art_grid=pixel_art_grid,
                    stabilize_exposure=(pixel_art_grid <= 0),
                )
            else:
                refined_alphas = [np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8) for p in raw_probs]

            for fpath, rgb_arr, alpha_arr in zip(unique_files, raw_rgbs, refined_alphas):
                alpha_arr[alpha_arr < 12] = 0
                bg_rgb = estimate_matte_rgb(rgb_arr, alpha_arr)
                alpha_arr = punch_interior_matte_pockets(rgb_arr, alpha_arr, bg_rgb, tol=22, min_area_frac=0.0025)
                if pixel_art_grid > 0 and float(bg_rgb.mean()) < 72.0:
                    alpha_arr = heal_pixel_art_interior_holes(rgb_arr, alpha_arr, bg_rgb)
                rgb_arr, alpha_arr = decontaminate_matte_rgba(rgb_arr, alpha_arr, bg_rgb)

                ys, xs = np.where(alpha_arr > 24)
                if not len(xs):
                    raise ValueError(f"Empty foreground detected in frame {fpath.name}")
                bboxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

                rgb_arr[alpha_arr == 0] = 0
                rgba_unique.append(Image.fromarray(np.dstack([rgb_arr, alpha_arr]), mode="RGBA"))
        else:
            for idx_f, fpath in enumerate(unique_files):
                rgb_in = _get_cached_rgb(fpath, raw_cache)
                rgb_arr = np.asarray(rgb_in, dtype=np.uint8).copy()
                if idx_f == 0:
                    bg_est_shared = estimate_matte_rgb(rgb_arr, None)
                if cutout == "black":
                    alpha_arr = _black_flood_alpha(rgb_in)
                else:
                    alpha_arr = np.full((rgb_in.height, rgb_in.width), 255, dtype=np.uint8)

                ys, xs = np.where(alpha_arr > 24)
                if not len(xs):
                    raise ValueError(f"Empty foreground detected in frame {fpath.name}")
                bboxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

                rgb_arr[alpha_arr == 0] = 0
                rgba_unique.append(Image.fromarray(np.dstack([rgb_arr, alpha_arr]), mode="RGBA"))
    finally:
        for cached_im in raw_cache.values():
            try:
                cached_im.close()
            except Exception:
                pass
        raw_cache.clear()

    if cutout == "birefnet" and len(rgba_unique) >= 3:
        rgba_unique = _temporal_clean_rgba_frames(rgba_unique)

    # Snapshot pre-island-removal RGBA frames BEFORE any island removal pass runs!
    rgba_uncleaned_base: list[Image.Image] = [im.copy() for im in rgba_unique]
    raw_bboxes: list[tuple[int, int, int, int]] = []
    for rim_raw in rgba_uncleaned_base:
        arr_raw = np.asarray(rim_raw, dtype=np.uint8)
        ys_r, xs_r = np.where(arr_raw[:, :, 3] > 24)
        if len(xs_r):
            raw_bboxes.append((int(xs_r.min()), int(ys_r.min()), int(xs_r.max()) + 1, int(ys_r.max()) + 1))
        else:
            raw_bboxes.append((0, 0, rim_raw.width, rim_raw.height))

    raw_pass_islands_removed = 0
    raw_pass_pixels_removed = 0
    if cutout in ("birefnet", "black") and clean_mode != "off":
        cleaned_raw_list: list[Image.Image] = []
        for rim_u in rgba_unique:
            c_im, r_st = _clean_cell_stray_alpha_islands(
                rim_u, mode=clean_mode, bg_rgb=bg_est_shared, return_stats=True
            )  # type: ignore[misc]
            raw_pass_islands_removed += int(r_st["islands_removed"])
            raw_pass_pixels_removed += int(r_st["pixels_removed"])
            cleaned_raw_list.append(c_im)
        rgba_unique = cleaned_raw_list

    bboxes = []
    for rim_u in rgba_unique:
        arr_u = np.asarray(rim_u, dtype=np.uint8)
        ys_u, xs_u = np.where(arr_u[:, :, 3] > 24)
        if len(xs_u):
            bboxes.append((int(xs_u.min()), int(ys_u.min()), int(xs_u.max()) + 1, int(ys_u.max()) + 1))
        else:
            bboxes.append((0, 0, rim_u.width, rim_u.height))

    # Shared union bounding box stabilizes sprite scale and baseline across all frames
    u_x0 = max(0, min(b[0] for b in bboxes) - 4)
    u_y0 = max(0, min(b[1] for b in bboxes) - 4)
    u_x1 = min(rgba_unique[0].width, max(b[2] for b in bboxes) + 4)
    u_y1 = min(rgba_unique[0].height, max(b[3] for b in bboxes) + 4)
    union_w = max(1, u_x1 - u_x0)
    union_h = max(1, u_y1 - u_y0)

    ru_x0 = max(0, min(b[0] for b in raw_bboxes) - 4)
    ru_y0 = max(0, min(b[1] for b in raw_bboxes) - 4)
    ru_x1 = min(rgba_uncleaned_base[0].width, max(b[2] for b in raw_bboxes) + 4)
    ru_y1 = min(rgba_uncleaned_base[0].height, max(b[3] for b in raw_bboxes) + 4)
    raw_union_w = max(1, ru_x1 - ru_x0)
    raw_union_h = max(1, ru_y1 - ru_y0)

    # Objective motion metric between start frame and peak frame inside foreground bbox
    peak_idx = (len(rgba_unique) - 1) if (pingpong or fold_recovery) else (len(rgba_unique) // 2)
    f0_crop = np.asarray(rgba_unique[0].crop((u_x0, u_y0, u_x1, u_y1)), dtype=np.float32)[:, :, :3]
    fp_crop = np.asarray(rgba_unique[peak_idx].crop((u_x0, u_y0, u_x1, u_y1)), dtype=np.float32)[:, :, :3]
    rgb_diff = np.abs(fp_crop - f0_crop)
    mean_peak_diff = float(rgb_diff.mean())
    pct_moved_gt15 = float((rgb_diff.max(axis=2) > 15.0).mean() * 100.0)

    use_canonical = bool(canonical_scale or fixed_scale is not None or reference_frame_path is not None)
    canonical_scale_used: float | None = None
    canonical_foot_y_used: int | None = None

    unique_cells: list[Image.Image] = []
    uncleaned_unique_cells: list[Image.Image] = []
    total_islands_removed = raw_pass_islands_removed
    total_pixels_removed = raw_pass_pixels_removed
    total_detached_preserved = 0
    if pixel_art_grid > 0:
        try:
            from studio_runtime import pixel_editor as _pe  # noqa: PLC0415
        except ImportError:
            import pixel_editor as _pe  # type: ignore[no-redef]

        grid_margin = max(1, round(pixel_art_grid * (pad_margin / max(1, cell_size))))
        work_span = max(8, pixel_art_grid - grid_margin * 2)
        if use_canonical:
            ref_core_h, ref_foot_y, ref_cx = _measure_core_body_and_foot(rgba_unique[0])
            scale_src = float(fixed_scale * (pixel_art_grid / float(cell_size))) if fixed_scale is not None else ((work_span * 0.66) / float(max(1, ref_core_h)))
            tw = max(1, int(round(union_w * scale_src)))
            th = max(1, int(round(union_h * scale_src)))
            dest_foot = int(round(fixed_foot_y * (pixel_art_grid / float(cell_size)))) if fixed_foot_y is not None else (pixel_art_grid - grid_margin)
            ox_g = int(round(pixel_art_grid * 0.5 - (ref_cx - u_x0) * scale_src))
            oy_g = int(round(dest_foot - (ref_foot_y - u_y0) * scale_src))
            canonical_scale_used = float(scale_src * (cell_size / float(pixel_art_grid)))
            canonical_foot_y_used = int(round(dest_foot * (cell_size / float(pixel_art_grid))))
        else:
            scale_src = work_span / float(max(union_w, union_h))
            tw = max(1, int(round(union_w * scale_src)))
            th = max(1, int(round(union_h * scale_src)))
            ox_g = (pixel_art_grid - tw) // 2
            oy_g = (pixel_art_grid - grid_margin - th) if anchor == "bottom-center" else ((pixel_art_grid - th) // 2)
        down_crops = [
            _pe.downsample_pixel_art_native(frame.crop((u_x0, u_y0, u_x1, u_y1)), tw, th, alpha_cutoff=128)
            for frame in rgba_unique
        ]
        _, q_crops = _pe.quantize_oklab_kcentroid(
            down_crops,
            n_colors=max(4, pixel_colors),
            alpha_cutoff=128,
            lock_to_first_frame=bool(lock_palette_to_frame0 and len(down_crops) > 1),
        )
        if raw_pass_pixels_removed > 0:
            r_scale_g = work_span / float(max(raw_union_w, raw_union_h))
            rtw_g = max(1, int(round(raw_union_w * r_scale_g)))
            rth_g = max(1, int(round(raw_union_h * r_scale_g)))
            rox_g = (pixel_art_grid - rtw_g) // 2
            roy_g = (pixel_art_grid - grid_margin - rth_g) if anchor == "bottom-center" else ((pixel_art_grid - rth_g) // 2)
            raw_down_crops = [
                _pe.downsample_pixel_art_native(rframe.crop((ru_x0, ru_y0, ru_x1, ru_y1)), rtw_g, rth_g, alpha_cutoff=128)
                for rframe in rgba_uncleaned_base
            ]
            _, raw_q_crops = _pe.quantize_oklab_kcentroid(
                raw_down_crops,
                n_colors=max(4, pixel_colors),
                alpha_cutoff=128,
                lock_to_first_frame=bool(lock_palette_to_frame0 and len(raw_down_crops) > 1),
            )
        else:
            raw_q_crops = []
            rox_g, roy_g = ox_g, oy_g

        for idx_c, crop_px in enumerate(q_crops):
            if cutout == "birefnet":
                crop_px = _pe.fill_interior_holes(crop_px, max_hole_frac=0.04)
            cell_g = Image.new("RGBA", (pixel_art_grid, pixel_art_grid), (0, 0, 0, 0))
            _alpha_composite_clipped(cell_g, crop_px, ox_g, oy_g)
            cell_pre_p2 = cell_g.resize((cell_size, cell_size), Image.Resampling.NEAREST) if cell_size != pixel_art_grid else cell_g
            if raw_pass_pixels_removed > 0 and idx_c < len(raw_q_crops):
                rc_px = _pe.fill_interior_holes(raw_q_crops[idx_c], max_hole_frac=0.04) if cutout == "birefnet" else raw_q_crops[idx_c]
                rc_g = Image.new("RGBA", (pixel_art_grid, pixel_art_grid), (0, 0, 0, 0))
                _alpha_composite_clipped(rc_g, rc_px, rox_g, roy_g)
                uncleaned_unique_cells.append(rc_g.resize((cell_size, cell_size), Image.Resampling.NEAREST) if cell_size != pixel_art_grid else rc_g)
            else:
                uncleaned_unique_cells.append(cell_pre_p2)

            if cutout in ("birefnet", "black") and clean_mode != "off":
                cell, c_st = _clean_cell_stray_alpha_islands(cell_pre_p2, mode=clean_mode, bg_rgb=bg_est_shared, return_stats=True)  # type: ignore[misc]
                total_islands_removed += int(c_st["islands_removed"])
                total_pixels_removed += int(c_st["pixels_removed"])
                total_detached_preserved += int(c_st["detached_preserved"])
            else:
                cell = cell_pre_p2
            unique_cells.append(cell)
    else:
        max_span = max(16, cell_size - pad_margin * 2)
        if use_canonical:
            ref_core_h, ref_foot_y, ref_cx = _measure_core_body_and_foot(rgba_unique[0])
            target_body_h = 0.66 * float(max_span)
            if reference_frame_path is not None and Path(reference_frame_path).is_file():
                try:
                    with Image.open(reference_frame_path) as rf_im:
                        rc_h, _, _ = _measure_core_body_and_foot(rf_im)
                        if rf_im.height == cell_size and rc_h > 0:
                            target_body_h = min(float(max_span), float(rc_h))
                except Exception:
                    pass
            scale = float(fixed_scale) if fixed_scale is not None else (target_body_h / float(max(1, ref_core_h)))
            tw = max(1, int(round(union_w * scale)))
            th = max(1, int(round(union_h * scale)))
            dest_foot = int(fixed_foot_y) if fixed_foot_y is not None else (cell_size - pad_margin)
            ox = int(round(cell_size * 0.5 - (ref_cx - u_x0) * scale))
            oy = int(round(dest_foot - (ref_foot_y - u_y0) * scale))
            canonical_scale_used = float(scale)
            canonical_foot_y_used = int(dest_foot)
        else:
            scale = max_span / float(max(union_w, union_h))
            tw = max(1, int(round(union_w * scale)))
            th = max(1, int(round(union_h * scale)))
            ox = (cell_size - tw) // 2
            oy = (cell_size - pad_margin - th) if anchor == "bottom-center" else ((cell_size - th) // 2)

        r_scale = max_span / float(max(raw_union_w, raw_union_h))
        rtw = max(1, int(round(raw_union_w * r_scale)))
        rth = max(1, int(round(raw_union_h * r_scale)))
        rox = (cell_size - rtw) // 2
        roy = (cell_size - pad_margin - rth) if anchor == "bottom-center" else ((cell_size - rth) // 2)

        for idx_c, frame in enumerate(rgba_unique):
            crop_arr = np.asarray(frame.crop((u_x0, u_y0, u_x1, u_y1)), dtype=np.uint8)
            rs_rgb, rs_a = resize_premultiplied_rgba(crop_arr[:, :, :3], crop_arr[:, :, 3], (tw, th))
            crop = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")
            cell_pre_p2 = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
            _alpha_composite_clipped(cell_pre_p2, crop, ox, oy)

            if raw_pass_pixels_removed > 0:
                rcrop_arr = np.asarray(rgba_uncleaned_base[idx_c].crop((ru_x0, ru_y0, ru_x1, ru_y1)), dtype=np.uint8)
                rrs_rgb, rrs_a = resize_premultiplied_rgba(rcrop_arr[:, :, :3], rcrop_arr[:, :, 3], (rtw, rth))
                rcrop = Image.fromarray(np.dstack([rrs_rgb, rrs_a]), mode="RGBA")
                raw_cell = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
                _alpha_composite_clipped(raw_cell, rcrop, rox, roy)
                uncleaned_unique_cells.append(raw_cell)
            else:
                uncleaned_unique_cells.append(cell_pre_p2)

            if cutout in ("birefnet", "black") and clean_mode != "off":
                cell, c_st = _clean_cell_stray_alpha_islands(cell_pre_p2, mode=clean_mode, bg_rgb=bg_est_shared, return_stats=True)  # type: ignore[misc]
                total_islands_removed += int(c_st["islands_removed"])
                total_pixels_removed += int(c_st["pixels_removed"])
                total_detached_preserved += int(c_st["detached_preserved"])
            else:
                cell = cell_pre_p2
            unique_cells.append(cell)

    unique_raw_indices = [raw_index_by_path[fp] for fp in unique_files]
    if pingpong and len(unique_cells) >= 3:
        cell_frames = (unique_cells + list(reversed(unique_cells[1:-1])))[:target_frames]
        raw_cell_frames = (uncleaned_unique_cells + list(reversed(uncleaned_unique_cells[1:-1])))[:target_frames]
        cell_source_indices = (unique_raw_indices + list(reversed(unique_raw_indices[1:-1])))[:target_frames]
    elif fold_recovery and len(unique_cells) >= 3:
        rec_needed = max(0, target_frames - len(unique_cells))
        if rec_needed > 0:
            rev_indices = [int(round(x)) for x in np.linspace(len(unique_cells) - 2, 0, rec_needed)]
            cell_frames = unique_cells + [unique_cells[idx] for idx in rev_indices]
            raw_cell_frames = uncleaned_unique_cells + [uncleaned_unique_cells[idx] for idx in rev_indices]
            cell_source_indices = unique_raw_indices + [unique_raw_indices[idx] for idx in rev_indices]
        else:
            cell_frames = unique_cells[:target_frames]
            raw_cell_frames = uncleaned_unique_cells[:target_frames]
            cell_source_indices = unique_raw_indices[:target_frames]
    else:
        cell_frames = unique_cells
        raw_cell_frames = uncleaned_unique_cells
        cell_source_indices = unique_raw_indices

    if loop and not pingpong and close_cyclic_loop and len(cell_frames) >= 6:
        cell_frames = _close_cyclic_loop_seam(cell_frames, blend_frames=2, pixel_art_grid=pixel_art_grid)
        if total_pixels_removed > 0:
            raw_cell_frames = _close_cyclic_loop_seam(raw_cell_frames, blend_frames=2, pixel_art_grid=pixel_art_grid)

    n_frames = len(cell_frames)
    cols = max(1, min(cols, n_frames))
    rows = math.ceil(n_frames / cols)

    duration_ms = max(20, int(round(1000.0 / max(1, fps))))
    frame_entries: list[dict] = []
    durations_per_frame: list[int] = []
    atlas_pack_info: dict | None = None

    if trim_pack:
        try:
            from studio_runtime import atlas_packer as _ap  # noqa: PLC0415
        except ImportError:
            import atlas_packer as _ap  # type: ignore[no-redef]
        sheet, pack_info = _ap.pack_trimmed_atlas(
            cell_frames,
            padding=max(0, int(atlas_padding)),
            power_of_two=bool(power_of_two),
        )
        atlas_pack_info = {
            "algorithm": pack_info["packingAlgorithm"],
            "padding": pack_info["padding"],
            "extrude": pack_info["extrude"],
            "powerOfTwo": pack_info["powerOfTwo"],
            "rawGridWidth": pack_info["rawGridWidth"],
            "rawGridHeight": pack_info["rawGridHeight"],
            "vramSavingsPct": pack_info["vramSavingsPct"],
            "areaRatio": pack_info["areaRatio"],
        }
        for idx, packed_fr in enumerate(pack_info["frames"]):
            mult = float(frame_durations[idx]) if (frame_durations and idx < len(frame_durations)) else 1.0
            mult = max(0.25, min(4.0, mult))
            fr_ms = max(20, int(round(duration_ms * mult)))
            durations_per_frame.append(fr_ms)
            entry = dict(packed_fr)
            if frame_durations is not None:
                entry["duration"] = round(mult, 3)
                entry["duration_ms"] = fr_ms
            frame_entries.append(entry)
    else:
        sheet = Image.new("RGBA", (cols * cell_size, rows * cell_size), (0, 0, 0, 0))
        for idx, cell in enumerate(cell_frames):
            r, c = divmod(idx, cols)
            x = c * cell_size
            y = r * cell_size
            sheet.alpha_composite(cell, (x, y))
            mult = float(frame_durations[idx]) if (frame_durations and idx < len(frame_durations)) else 1.0
            mult = max(0.25, min(4.0, mult))
            fr_ms = max(20, int(round(duration_ms * mult)))
            durations_per_frame.append(fr_ms)
            entry = {"index": idx, "x": x, "y": y, "w": cell_size, "h": cell_size}
            if frame_durations is not None:
                entry["duration"] = round(mult, 3)
                entry["duration_ms"] = fr_ms
            frame_entries.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / f"{name}_sheet.png"
    uncleaned_sheet_path = out_dir / f"{name}_sheet_uncleaned.png"
    gif_path = out_dir / f"{name}_preview.gif"
    board_path = out_dir / f"{name}_frames_board.png"
    chk_bg = make_checkerboard(cell_size, cell_size, step=max(12, cell_size // 16)).convert("RGBA")

    def _write_sheet() -> None:
        sheet.save(sheet_path, "PNG")
        if total_pixels_removed > 0:
            if trim_pack:
                try:
                    from studio_runtime import atlas_packer as _ap_u  # noqa: PLC0415
                except ImportError:
                    import atlas_packer as _ap_u  # type: ignore[no-redef]
                raw_sheet, _ = _ap_u.pack_trimmed_atlas(
                    raw_cell_frames,
                    padding=max(0, int(atlas_padding)),
                    power_of_two=bool(power_of_two),
                )
            else:
                raw_sheet = Image.new("RGBA", (cols * cell_size, rows * cell_size), (0, 0, 0, 0))
                for r_idx, r_cell in enumerate(raw_cell_frames):
                    rr, rc = divmod(r_idx, cols)
                    raw_sheet.alpha_composite(r_cell, (rc * cell_size, rr * cell_size))
            raw_sheet.save(uncleaned_sheet_path, "PNG")

    def _write_gif() -> None:
        gif_frames: list[Image.Image] = []
        for cell in cell_frames:
            comp = chk_bg.copy()
            comp.alpha_composite(cell)
            gif_frames.append(comp.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
        gif_dur: int | list[int] = durations_per_frame if frame_durations is not None else duration_ms
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=gif_dur,
            loop=0 if (loop or pingpong) else 1,
            disposal=2,
        )

    def _write_board() -> None:
        b_pad = 8
        lbl_h = 20
        board_w = cols * cell_size + (cols + 1) * b_pad
        board_h = rows * (cell_size + lbl_h) + (rows + 1) * b_pad
        board = Image.new("RGB", (board_w, board_h), (8, 10, 14))
        draw = ImageDraw.Draw(board)
        for idx, cell in enumerate(cell_frames):
            r, c = divmod(idx, cols)
            bx = b_pad + c * (cell_size + b_pad)
            by = b_pad + r * (cell_size + lbl_h + b_pad)
            tile = chk_bg.copy()
            tile.alpha_composite(cell)
            board.paste(tile.convert("RGB"), (bx, by))
            draw.rectangle([bx, by, bx + cell_size - 1, by + cell_size - 1], outline=(68, 76, 90))
            draw.text((bx + 6, by + cell_size + 4), f"F{idx:02d}", fill=(225, 232, 240))
        board.save(board_path, "PNG")

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_write_sheet), pool.submit(_write_gif), pool.submit(_write_board)]
        for fut in futs:
            fut.result()

    meta = {
        "formatVersion": 1,
        "name": name,
        "spriteSheet": sheet_path.name,
        "previewGif": gif_path.name,
        "framesBoard": board_path.name,
        "cellWidth": cell_size,
        "cellHeight": cell_size,
        "columns": cols,
        "rows": rows,
        "frameCount": n_frames,
        "uniqueFramesProcessed": len(unique_cells),
        "rawFramesAvailable": len(raw_files),
        "sourceFrameIndices": cell_source_indices,
        "pingpong": pingpong,
        "returnToStart": fold_recovery,
        "trimStatic": trim_static,
        "meanPeakMotionDiff": round(mean_peak_diff, 2),
        "pctMovedPixelsGt15": round(pct_moved_gt15, 2),
        "fps": fps,
        "loop": bool(loop or pingpong),
        "anchor": anchor,
        "unionBbox": [u_x0, u_y0, u_x1, u_y1],
        **({"uncleanedSpriteSheet": uncleaned_sheet_path.name} if total_pixels_removed > 0 else {}),
        "alphaIslandCleanup": {
            "mode": clean_mode,
            "islandsRemoved": total_islands_removed,
            "pixelsRemoved": total_pixels_removed,
            "detachedDetailsPreserved": total_detached_preserved,
            "uncleanedSheet": uncleaned_sheet_path.name if total_pixels_removed > 0 else None,
        },
        **({"canonicalScale": round(canonical_scale_used, 5), "canonicalFootY": canonical_foot_y_used} if canonical_scale_used is not None else {}),
        **({"temporalMatting": temporal_matting_stats} if temporal_matting_stats is not None else {}),
        **({"trimmedAtlas": True, "atlasWidth": sheet.width, "atlasHeight": sheet.height, "atlasPacking": atlas_pack_info} if atlas_pack_info is not None else {}),
        "frames": frame_entries,
    }
    meta_path = out_dir / f"{name}_animation.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Packer] {sheet_path.name}: {n_frames} frames ({len(unique_cells)} unique, "
        f"pingpong={pingpong}, mean_peak_diff={mean_peak_diff:.2f}, moved>15={pct_moved_gt15:.1f}%)"
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Stabilized batch BiRefNet matting + sprite sheet packer.")
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--name", default="anim")
    parser.add_argument("--cell-size", type=int, default=256)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pingpong", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--target-frames", type=int, default=16)
    parser.add_argument("--anchor", choices=["bottom-center", "center"], default="bottom-center")
    parser.add_argument("--cutout", choices=["birefnet", "black", "none"], default="birefnet")
    parser.add_argument("--pad-margin", type=int, default=12)
    parser.add_argument("--pixel-art", type=int, default=0)
    parser.add_argument("--pixel-colors", type=int, default=48)
    parser.add_argument("--trim-pack", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--atlas-padding", type=int, default=2)
    parser.add_argument("--power-of-two", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--clean-stray-islands",
        choices=["auto", "off", "strict"],
        default="auto",
        help="Cell alpha island cleanup: auto (keeps sparks/lightning/props, strips matte ghosts), off (raw), or strict",
    )
    args = parser.parse_args()

    pack_animation(
        args.frames_dir,
        args.out_dir,
        args.name,
        cell_size=args.cell_size,
        cols=args.cols,
        fps=args.fps,
        loop=args.loop,
        pingpong=args.pingpong,
        target_frames=args.target_frames,
        anchor=args.anchor,
        cutout=args.cutout,
        pad_margin=args.pad_margin,
        pixel_art_grid=args.pixel_art,
        pixel_colors=args.pixel_colors,
        model_path=args.model,
        trim_pack=args.trim_pack,
        atlas_padding=args.atlas_padding,
        power_of_two=args.power_of_two,
        clean_stray_islands=args.clean_stray_islands,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
