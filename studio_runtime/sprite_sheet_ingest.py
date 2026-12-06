"""External sprite-sheet ingest, adaptive slicing, layered review rendering & batch frame upscaling (Slice 69)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

try:
    from studio_runtime import (
        ai_outpaint_upscale,
        animation_timeline,
        birefnet_cutout,
        refinement,
        resource_locks,
        version_history,
    )
except ImportError:
    import ai_outpaint_upscale  # type: ignore[no-redef]
    import animation_timeline  # type: ignore[no-redef]
    import birefnet_cutout  # type: ignore[no-redef]
    import refinement  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]
    import version_history  # type: ignore[no-redef]

ALLOWED_CLEANUP_PRESETS = ("auto", "preserve_authored_alpha", "birefnet", "none")
ALLOWED_ANCHOR_MODES = ("bottom-center", "rear-foot", "center", "raw")
ALLOWED_FRAME_UPSCALE_MODES = ("crisp_lanczos", "pixel_epx", "pixel_nearest", "ai_detail", "esrgan")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _safe_slug(raw: Any, fallback: str = "animation") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "").strip().lower()).strip("_-")
    return cleaned[:64] if cleaned else fallback


def _validate_id(raw: Any, field: str) -> str:
    return refinement._validate_id(raw, field)


def _strip_floor_shadow_frame(arr: np.ndarray) -> np.ndarray:
    """Remove soft dark drop shadows near the bottom floor zone without eroding solid feet."""
    out = arr.copy()
    h, w = out.shape[:2]
    alpha = out[:, :, 3]
    solid = alpha > 160
    if not solid.any():
        return out
    ys, _ = np.where(solid)
    fg_ymin = int(ys.min())
    fg_ymax = int(ys.max())
    fg_h = max(1, fg_ymax - fg_ymin + 1)
    band_h = max(8, int(round(fg_h * 0.14)))
    y0 = max(0, fg_ymax - band_h)
    y1 = h
    sub_rgb = out[y0:y1, :, :3].astype(np.float32)
    sub_a = alpha[y0:y1, :]
    luma = 0.299 * sub_rgb[:, :, 0] + 0.587 * sub_rgb[:, :, 1] + 0.114 * sub_rgb[:, :, 2]
    shadow_mask = (sub_a > 0) & (sub_a < 175) & (luma < 72.0)
    if shadow_mask.any():
        out[y0:y1, :, 3] = np.where(shadow_mask, 0, sub_a)
        out[out[:, :, 3] == 0, :3] = 0
    return out


def clean_rgba_array(
    arr: np.ndarray,
    *,
    alpha_cutoff: int = 8,
    defringe_strength: float = 0.15,
    strip_floor_shadow: bool = False,
) -> np.ndarray:
    """Conservative alpha cleanup: threshold faint haze, mildly defringe edges, keep holes & dust intact."""
    out = np.asarray(arr, dtype=np.uint8).copy()
    cutoff = max(0, min(240, int(alpha_cutoff)))
    if cutoff > 0:
        a = out[:, :, 3]
        out[:, :, 3] = np.where(a <= cutoff, 0, a).astype(np.uint8)
    defr = max(0.0, min(1.0, float(defringe_strength)))
    if defr > 0.0:
        out = refinement._defringe_rgba(out, defr)
    if strip_floor_shadow:
        out = _strip_floor_shadow_frame(out)
    out[out[:, :, 3] == 0, :3] = 0
    return out


def _corner_matte_cutout(rgba: Image.Image, *, tol: float = 24.0) -> Image.Image:
    """Fallback border flood-fill matte removal with soft rim ramp & color decontamination."""
    arr = np.asarray(rgba.convert("RGBA"), dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    b = max(2, min(8, h // 16, w // 16))
    samples = np.concatenate([
        arr[:b, :b, :3].reshape(-1, 3),
        arr[:b, -b:, :3].reshape(-1, 3),
        arr[-b:, :b, :3].reshape(-1, 3),
        arr[-b:, -b:, :3].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(samples.astype(np.float32), axis=0)
    rgb_f = arr[:, :, :3].astype(np.float32)
    dist = np.sqrt(((rgb_f - bg_rgb[None, None, :]) ** 2).sum(axis=2))
    bg_cand = dist <= float(tol)
    seed = np.zeros_like(bg_cand)
    seed[0, :] = bg_cand[0, :]
    seed[-1, :] = bg_cand[-1, :]
    seed[:, 0] = bg_cand[:, 0]
    seed[:, -1] = bg_cand[:, -1]
    ext_bg = ndimage.binary_propagation(seed, mask=bg_cand)
    arr[ext_bg, 3] = 0
    arr[ext_bg, :3] = 0
    # Soften 1-2px anti-aliased boundary rim touching ext_bg and unmix matte color bleed
    rim_zone = ndimage.binary_dilation(ext_bg, iterations=2) & (~ext_bg)
    soft_band = rim_zone & (dist <= float(tol) * 1.6)
    if soft_band.any():
        ramp = np.clip((dist[soft_band] - float(tol)) / max(1.0, float(tol) * 0.6), 0.15, 1.0)
        arr[soft_band, 3] = np.minimum(arr[soft_band, 3], np.round(ramp * 255.0).astype(np.uint8))
        dec_rgb, dec_a = birefnet_cutout.decontaminate_matte_rgba(arr[:, :, :3], arr[:, :, 3], bg_rgb=bg_rgb)
        arr = np.dstack([dec_rgb, dec_a]).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def clean_sheet_image(
    im: Image.Image,
    *,
    cleanup_preset: str = "auto",
    alpha_cutoff: int = 8,
    defringe_strength: float = 0.15,
    strip_floor_shadow: bool = False,
    birefnet_model: Path | None = None,
) -> tuple[Image.Image, str]:
    """Apply conservative alpha cleanup or optional BiRefNet cutout while preserving native sheet size."""
    preset = str(cleanup_preset or "auto").strip().lower()
    if preset not in ALLOWED_CLEANUP_PRESETS:
        raise ValueError(f"Unsupported cleanup_preset {cleanup_preset!r}; allowed: {ALLOWED_CLEANUP_PRESETS}")

    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    has_meaningful_alpha = bool((arr[:, :, 3] < 250).mean() >= 0.02)

    if preset == "none":
        if strip_floor_shadow:
            arr = _strip_floor_shadow_frame(arr)
            return Image.fromarray(arr, "RGBA"), "none+strip_floor_shadow"
        return rgba, "none"

    if preset == "auto":
        if has_meaningful_alpha:
            eff_mode = "preserve_authored_alpha"
        elif birefnet_model is not None and Path(birefnet_model).is_file():
            eff_mode = "birefnet"
        else:
            eff_mode = "corner_matte"
    else:
        eff_mode = preset

    if eff_mode == "birefnet":
        model_p = Path(birefnet_model) if birefnet_model is not None else birefnet_cutout.DEFAULT_MODEL
        if not model_p.is_file():
            raise FileNotFoundError(f"BiRefNet ONNX model not found at {model_p}")
        sess = birefnet_cutout.get_cached_session(model_p)
        alpha_im = birefnet_cutout.predict_alpha_birefnet(rgba, model_p, session=sess)
        a_np = np.asarray(alpha_im, dtype=np.uint8)
        dec_rgb, dec_a = birefnet_cutout.decontaminate_matte_rgba(arr[:, :, :3], a_np)
        arr = np.dstack([dec_rgb, dec_a]).astype(np.uint8)
    elif eff_mode == "corner_matte":
        rgba = _corner_matte_cutout(rgba)
        arr = np.asarray(rgba, dtype=np.uint8)

    cleaned = clean_rgba_array(
        arr,
        alpha_cutoff=alpha_cutoff,
        defringe_strength=defringe_strength,
        strip_floor_shadow=strip_floor_shadow,
    )
    return Image.fromarray(cleaned, "RGBA"), eff_mode


def _valley_cut(proj: np.ndarray, nominal: float, radius: float) -> int:
    """Find minimum-opacity gutter cut using a 3-pixel window closest to the nominal grid boundary."""
    n = len(proj)
    if n <= 4 or radius < 1.0:
        return max(1, min(n - 1, int(round(nominal))))
    lo = max(1, int(round(nominal - radius)))
    hi = min(n - 2, int(round(nominal + radius)))
    if hi < lo:
        return max(1, min(n - 1, int(round(nominal))))
    ii = np.arange(lo, hi + 1)
    cost = proj[ii - 1] + proj[ii] + proj[ii + 1]
    best = ii[cost == cost.min()]
    return int(best[np.argmin(np.abs(best - nominal))])


def slice_sprite_sheet(
    sheet_im: Image.Image,
    *,
    cols: int,
    rows: int,
    frame_count: int | None = None,
    adaptive_gutters: bool = True,
    explicit_rects: list[Any] | None = None,
    source_order: list[int] | None = None,
    gutter_search_x: float = 0.10,
    gutter_search_y: float = 0.15,
) -> list[dict[str, Any]]:
    """Slice a grid sprite sheet into ordered frames using adaptive alpha-valley gutters or explicit rects."""
    c_int = int(cols)
    r_int = int(rows)
    if c_int < 1 or c_int > 16 or r_int < 1 or r_int > 16:
        raise ValueError(f"cols and rows must be in 1..16, got {c_int}x{r_int}")
    eff_count = int(frame_count) if frame_count is not None else (c_int * r_int)
    if eff_count < 1 or eff_count > c_int * r_int:
        raise ValueError(f"frame_count ({eff_count}) must be in 1..{c_int * r_int}")

    rgba = sheet_im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    sh, sw = arr.shape[:2]
    mask = arr[:, :, 3] > 128

    rects: list[list[int]] = []
    if explicit_rects is not None:
        if not isinstance(explicit_rects, list) or len(explicit_rects) != eff_count:
            raise ValueError(f"explicit_rects must contain exactly {eff_count} items")
        for idx, rr in enumerate(explicit_rects):
            if isinstance(rr, dict):
                rx, ry, rw, rh = int(rr["x"]), int(rr["y"]), int(rr["w"]), int(rr["h"])
            elif isinstance(rr, (list, tuple)) and len(rr) == 4:
                rx, ry, rw, rh = int(rr[0]), int(rr[1]), int(rr[2]), int(rr[3])
            else:
                raise ValueError(f"explicit_rects[{idx}] must be [x, y, w, h]")
            if rx < 0 or ry < 0 or rw <= 0 or rh <= 0 or (rx + rw) > sw or (ry + rh) > sh:
                raise ValueError(f"explicit_rects[{idx}]={rr!r} out of sheet bounds {sw}x{sh}")
            rects.append([rx, ry, rw, rh])
    else:
        cell_w_nom = sw / float(c_int)
        cell_h_nom = sh / float(r_int)
        for row in range(r_int):
            ny0 = row * cell_h_nom
            ny1 = (row + 1) * cell_h_nom
            rough_y0 = max(0, int(round(ny0)))
            rough_y1 = min(sh, int(round(ny1)))
            for col in range(c_int):
                if len(rects) >= eff_count:
                    break
                nx0 = col * cell_w_nom
                nx1 = (col + 1) * cell_w_nom
                x0 = max(0, int(round(nx0)))
                x1 = min(sw, int(round(nx1)))
                if adaptive_gutters:
                    col_proj = mask[rough_y0:rough_y1].sum(axis=0)
                    if col > 0:
                        x0 = _valley_cut(col_proj, nx0, cell_w_nom * float(gutter_search_x))
                    if col < (c_int - 1):
                        x1 = _valley_cut(col_proj, nx1, cell_w_nom * float(gutter_search_x))
                    x1 = max(x0 + 1, x1)
                    row_proj = mask[:, x0:x1].sum(axis=1)
                    y0 = max(0, int(round(ny0))) if row == 0 else _valley_cut(row_proj, ny0, cell_h_nom * float(gutter_search_y))
                    y1 = min(sh, int(round(ny1))) if row == (r_int - 1) else _valley_cut(row_proj, ny1, cell_h_nom * float(gutter_search_y))
                    y1 = max(y0 + 1, y1)
                else:
                    y0 = max(0, int(round(ny0)))
                    y1 = min(sh, int(round(ny1)))
                rects.append([x0, y0, max(1, x1 - x0), max(1, y1 - y0)])

    order = list(range(eff_count))
    if source_order is not None:
        if not isinstance(source_order, list) or len(source_order) != eff_count:
            raise ValueError(f"source_order must have length {eff_count}")
        order = [int(i) for i in source_order]
        if sorted(order) != list(range(eff_count)):
            raise ValueError(f"source_order must be a permutation of 0..{eff_count - 1}")

    sliced: list[dict[str, Any]] = []
    for out_idx, src_idx in enumerate(order):
        x0, y0, cw, ch = rects[src_idx]
        x1, y1 = x0 + cw, y0 + ch
        crop_im = rgba.crop((x0, y0, x1, y1))
        cell_arr = arr[y0:y1, x0:x1]
        yy, xx = np.where(cell_arr[:, :, 3] > 24)
        empty = len(xx) == 0
        bbox = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)] if not empty else [0, 0, 0, 0]
        b_mask = cell_arr[:, :, 3] > 128
        edge_px = int(
            b_mask[:, 0].sum()
            + b_mask[:, -1].sum()
            + b_mask[0, :].sum()
            + b_mask[-1, :].sum()
        )
        sliced.append({
            "index": out_idx,
            "source_index": src_idx,
            "rect": [x0, y0, cw, ch],
            "crop_im": crop_im,
            "alpha_bbox": bbox,
            "boundary_opaque_pixels": edge_px,
            "empty": empty,
            "pixel_hash": hashlib.sha256(np.asarray(crop_im, dtype=np.uint8).tobytes()).hexdigest(),
        })
    return sliced


def _compute_frame_anchor(
    arr: np.ndarray,
    anchor_mode: str,
    custom_anchor: list[Any] | None = None,
    *,
    facing: str = "right",
) -> tuple[float, float]:
    h, w = arr.shape[:2]
    if custom_anchor is not None and len(custom_anchor) >= 2:
        ax = float(custom_anchor[0])
        ay = float(custom_anchor[1])
        if 0.0 <= ax <= 1.0 and 0.0 <= ay <= 1.0:
            return ax * w, ay * h
        return ax, ay

    if anchor_mode == "raw":
        return 0.0, 0.0
    if anchor_mode == "center":
        return w / 2.0, h / 2.0

    yy, xx = np.where(arr[:, :, 3] > 32)
    if len(xx) == 0:
        return w / 2.0, h / 2.0 if anchor_mode == "center" else float(h)

    sy, sx = np.where(arr[:, :, 3] > 128)
    if len(sx) == 0:
        sy, sx = yy, xx
    floor_y = float(int(sy.max()) + 1)

    if anchor_mode == "rear-foot":
        fg_h = max(16, int(sy.max()) - int(sy.min()) + 1)
        band_h = max(8, int(round(fg_h * 0.04)))
        gap_thr = max(5, int(round(fg_h * 0.025)))
        foot_xs = sx[sy >= (int(sy.max()) - band_h)]
        occ = np.unique(foot_xs)
        if len(occ):
            groups = np.split(occ, np.where(np.diff(occ) > gap_thr)[0] + 1)
            real_groups = [g for g in groups if len(g) >= 3]
            if real_groups:
                rear = real_groups[-1] if str(facing or "right").strip().lower() == "left" else real_groups[0]
            else:
                rear = occ
            return float(rear.min() + rear.max()) / 2.0, floor_y

    # bottom-center
    cx = float(int(xx.min()) + int(xx.max()) + 1) / 2.0
    return cx, floor_y


def _write_variable_preview_gif(
    frames: list[Image.Image],
    durations_ms: list[int],
    dst_path: Path,
    *,
    loop: bool = True,
) -> None:
    """Write an RGBA-clean looping animated GIF honoring per-frame millisecond durations."""
    if not frames:
        return
    gif_frames = [
        f.convert("RGBA").quantize(colors=255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for f in frames
    ]
    durs = [max(16, int(d)) for d in durations_ms]
    tmp = resource_locks.unique_tmp_path(dst_path, ".gif.tmp")
    gif_frames[0].save(
        tmp,
        format="GIF",
        save_all=True,
        append_images=gif_frames[1:],
        duration=durs,
        loop=0 if loop else 1,
        disposal=2,
        optimize=False,
    )
    tmp.replace(dst_path)


def _render_labeled_frames_board(
    frames: list[Image.Image],
    board_path: Path,
    *,
    duration_ticks: list[int],
    phases: list[str],
    boundary_counts: list[int],
) -> None:
    count = len(frames)
    cw, ch = frames[0].size
    cols = max(1, min(count, 6 if count > 16 else 4))
    rows = max(1, math.ceil(count / cols))
    pad = 10
    header_h = 28
    tile_w = min(280, cw)
    sc = tile_w / float(max(1, cw))
    tile_h = max(32, int(round(ch * sc)))
    board_w = cols * (tile_w + pad) + pad
    board_h = rows * (tile_h + header_h + pad) + pad
    board = Image.new("RGBA", (board_w, board_h), (24, 22, 32, 255))
    draw = ImageDraw.Draw(board)
    for i, fr in enumerate(frames):
        r_idx, c_idx = divmod(i, cols)
        tx = pad + c_idx * (tile_w + pad)
        ty = pad + r_idx * (tile_h + header_h + pad)
        draw.rectangle((tx, ty, tx + tile_w - 1, ty + tile_h - 1), fill=(36, 33, 46, 255), outline=(72, 66, 92, 255))
        draw.line((tx, ty + tile_h - 4, tx + tile_w - 1, ty + tile_h - 4), fill=(95, 86, 118, 255), width=1)
        thumb = fr.resize((tile_w, tile_h), Image.Resampling.BILINEAR) if (tile_w, tile_h) != (cw, ch) else fr
        board.alpha_composite(thumb, (tx, ty))
        ph = phases[i] if i < len(phases) else ""
        tk = duration_ticks[i] if i < len(duration_ticks) else 1
        bleed = boundary_counts[i] if i < len(boundary_counts) else 0
        lbl = f"#{i + 1} · {tk}t" + (f" · {ph}" if ph else "") + (f" · B:{bleed}" if bleed else "")
        draw.text((tx + 4, ty + tile_h + 6), lbl[:34], fill=(235, 228, 220, 255))
    resource_locks.atomic_save_png(board, board_path)


def _pack_uniform_sheet_and_board(
    frames: list[Image.Image],
    sheet_path: Path,
    board_path: Path,
    gif_path: Path,
    *,
    durations_ms: list[int],
    duration_ticks: list[int],
    phases: list[str],
    boundary_counts: list[int],
    loop: bool = True,
) -> tuple[int, int, int, int]:
    """Pack uniform frames into sheet PNG, preview GIF, and labeled diagnostic frames board."""
    count = len(frames)
    cw, ch = frames[0].size
    cols = min(count, 6 if count > 16 else 4)
    cols = max(1, cols)
    rows = max(1, math.ceil(count / cols))

    sheet = Image.new("RGBA", (cols * cw, rows * ch), (0, 0, 0, 0))
    for i, fr in enumerate(frames):
        r_idx, c_idx = divmod(i, cols)
        sheet.alpha_composite(fr, (c_idx * cw, r_idx * ch))
    resource_locks.atomic_save_png(sheet, sheet_path)

    _write_variable_preview_gif(frames, durations_ms, gif_path, loop=loop)
    _render_labeled_frames_board(
        frames,
        board_path,
        duration_ticks=duration_ticks,
        phases=phases,
        boundary_counts=boundary_counts,
    )
    return cols, rows, cw, ch


def ingest_sprite_sheet_animation(
    job_dir: Path,
    raw_image: Image.Image | None = None,
    *,
    anim_name: str,
    cols: int = 4,
    rows: int = 1,
    frame_count: int | None = None,
    extra_sheets: list[dict[str, Any]] | None = None,
    pre_sliced_frames: list[Image.Image] | None = None,
    cleanup_preset: str = "auto",
    alpha_cutoff: int = 8,
    defringe_strength: float = 0.15,
    strip_floor_shadow: bool = False,
    preserve_sparse_alpha: bool = False,
    adaptive_gutters: bool = True,
    explicit_rects: list[Any] | None = None,
    source_order: list[int] | None = None,
    anchor_mode: str = "bottom-center",
    custom_anchors: dict[str, list[Any]] | None = None,
    facing: str = "right",
    pixel_crisp: bool = False,
    target_cell_size: int = 0,
    pad_margin: int = 4,
    fps: float = 12.0,
    tick_rate: int = 60,
    frame_durations_ticks: list[int] | None = None,
    phases: list[str] | None = None,
    loop: bool = True,
    boxes: list[dict[str, Any]] | None = None,
    birefnet_model: Path | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Slice, clean, constant-scale register, and save 1+ external sheets or frame list as a native job_animation."""
    clean_name = _validate_id(_safe_slug(anim_name, "animation"), "anim_name")
    amode = str(anchor_mode or "bottom-center").strip().lower()
    if amode not in ALLOWED_ANCHOR_MODES:
        raise ValueError(f"Invalid anchor_mode {anchor_mode!r}; allowed: {ALLOWED_ANCHOR_MODES}")
    margin = max(0, min(64, int(pad_margin)))
    eff_fps = round(max(1.0, min(60.0, float(fps))), 2)
    eff_tick_rate = max(12, min(120, int(tick_rate)))
    t_cell = int(target_cell_size or 0)
    if t_cell != 0 and (t_cell < 64 or t_cell > 1024):
        raise ValueError("target_cell_size must be 0 (native) or in 64..1024")

    job_dir.mkdir(parents=True, exist_ok=True)
    src_sheet_path = job_dir / f"{clean_name}_source_sheet.png"
    clean_src_path = job_dir / f"{clean_name}_clean_source.png"

    sliced_raw: list[dict[str, Any]] = []
    used_cleanup = cleanup_preset
    native_cell_size_pair: list[float] = [0.0, 0.0]
    input_mode = "single_sheet"
    input_sheet_count = 0

    if pre_sliced_frames is not None:
        if not pre_sliced_frames:
            raise ValueError("pre_sliced_frames must contain at least one frame")
        if len(pre_sliced_frames) > 128:
            raise ValueError("pre_sliced_frames exceeds 128-frame limit")
        input_mode = "frame_list"
        raw_list = [f.convert("RGBA") for f in pre_sliced_frames]
        cleaned_list: list[Image.Image] = []
        for idx, rf in enumerate(raw_list):
            cf, mode_used = clean_sheet_image(
                rf,
                cleanup_preset=cleanup_preset,
                alpha_cutoff=alpha_cutoff,
                defringe_strength=defringe_strength,
                strip_floor_shadow=False,
                birefnet_model=birefnet_model,
            )
            used_cleanup = mode_used
            cleaned_list.append(cf)
            c_arr = np.asarray(cf, dtype=np.uint8)
            yy, xx = np.where(c_arr[:, :, 3] > 24)
            empty = len(xx) == 0
            bbox = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)] if not empty else [0, 0, 0, 0]
            b_mask = c_arr[:, :, 3] > 128
            edge_px = int(b_mask[:, 0].sum() + b_mask[:, -1].sum() + b_mask[0, :].sum() + b_mask[-1, :].sum())
            sliced_raw.append({
                "index": idx,
                "source_index": idx,
                "rect": [0, 0, cf.width, cf.height],
                "crop_im": cf,
                "alpha_bbox": bbox,
                "boundary_opaque_pixels": edge_px,
                "empty": empty,
                "pixel_hash": hashlib.sha256(c_arr.tobytes()).hexdigest(),
            })
        native_cell_size_pair = [float(cleaned_list[0].width), float(cleaned_list[0].height)]
        # Save compact raw/clean source contact references
        pcols = min(len(raw_list), 6 if len(raw_list) > 16 else 4)
        prows = max(1, math.ceil(len(raw_list) / max(1, pcols)))
        pw = max(im.width for im in raw_list)
        ph = max(im.height for im in raw_list)
        src_pack = Image.new("RGBA", (pcols * pw, prows * ph), (0, 0, 0, 0))
        cln_pack = Image.new("RGBA", (pcols * pw, prows * ph), (0, 0, 0, 0))
        for i, (ri, ci) in enumerate(zip(raw_list, cleaned_list)):
            rr, cc = divmod(i, pcols)
            src_pack.alpha_composite(ri, (cc * pw, rr * ph))
            cln_pack.alpha_composite(ci, (cc * pw, rr * ph))
        resource_locks.atomic_save_png(src_pack, src_sheet_path)
        resource_locks.atomic_save_png(cln_pack, clean_src_path)
    else:
        sheet_specs: list[dict[str, Any]] = []
        if raw_image is not None:
            sheet_specs.append({
                "image": raw_image,
                "cols": cols,
                "rows": rows,
                "frame_count": frame_count,
                "explicit_rects": explicit_rects,
            })
        if extra_sheets:
            for sp in extra_sheets:
                if isinstance(sp, dict) and sp.get("image") is not None:
                    sheet_specs.append(sp)
        if not sheet_specs:
            raise ValueError("Provide raw_image, extra_sheets, or pre_sliced_frames")
        input_sheet_count = len(sheet_specs)
        input_mode = "multi_sheet" if input_sheet_count > 1 else "single_sheet"
        for s_idx, sp in enumerate(sheet_specs):
            s_raw = sp["image"].convert("RGBA")
            s_cols = int(sp.get("cols", cols))
            s_rows = int(sp.get("rows", rows))
            s_fc = sp.get("frame_count")
            s_er = sp.get("explicit_rects")
            cleaned_sheet, used_cleanup = clean_sheet_image(
                s_raw,
                cleanup_preset=cleanup_preset,
                alpha_cutoff=alpha_cutoff,
                defringe_strength=defringe_strength,
                strip_floor_shadow=False,
                birefnet_model=birefnet_model,
            )
            if s_idx == 0:
                resource_locks.atomic_save_png(s_raw, src_sheet_path)
                resource_locks.atomic_save_png(cleaned_sheet, clean_src_path)
                native_cell_size_pair = [
                    round(cleaned_sheet.width / float(s_cols), 1),
                    round(cleaned_sheet.height / float(s_rows), 1),
                ]
            part_sliced = slice_sprite_sheet(
                cleaned_sheet,
                cols=s_cols,
                rows=s_rows,
                frame_count=s_fc,
                adaptive_gutters=adaptive_gutters,
                explicit_rects=s_er,
                source_order=None,
            )
            for item in part_sliced:
                item["sheet_index"] = s_idx
                sliced_raw.append(item)

    total_sliced = len(sliced_raw)
    if total_sliced > 256:
        raise ValueError(f"Combined frame count ({total_sliced}) exceeds 256-frame limit")
    if source_order is not None:
        if not isinstance(source_order, list) or len(source_order) != total_sliced:
            raise ValueError(f"source_order must have length {total_sliced}")
        order_idx = [int(i) for i in source_order]
        if sorted(order_idx) != list(range(total_sliced)):
            raise ValueError(f"source_order must be a permutation of 0..{total_sliced - 1}")
        sliced = []
        for out_i, src_i in enumerate(order_idx):
            ent = dict(sliced_raw[src_i])
            ent["index"] = out_i
            ent["source_index"] = src_i
            sliced.append(ent)
    else:
        sliced = []
        for out_i, item in enumerate(sliced_raw):
            ent = dict(item)
            ent["index"] = out_i
            ent["source_index"] = out_i
            sliced.append(ent)
    n_frames = len(sliced)

    # Apply per-frame floor-shadow cleanup if requested & recompute per-frame hashes/anchors
    processed_crops: list[Image.Image] = []
    source_anchors: list[tuple[float, float]] = []
    raw_hashes: list[str] = []
    native_widths: list[int] = []
    native_heights: list[int] = []
    for idx, item in enumerate(sliced):
        crop_im = item["crop_im"]
        crop_arr = np.asarray(crop_im, dtype=np.uint8)
        if strip_floor_shadow:
            crop_arr = _strip_floor_shadow_frame(crop_arr)
            crop_im = Image.fromarray(crop_arr, "RGBA")
        processed_crops.append(crop_im)
        raw_hashes.append(hashlib.sha256(crop_arr.tobytes()).hexdigest())
        native_widths.append(crop_im.width)
        native_heights.append(crop_im.height)
        cust = (custom_anchors or {}).get(str(idx)) if isinstance(custom_anchors, dict) else None
        source_anchors.append(_compute_frame_anchor(crop_arr, amode, cust, facing=facing))

    # Constant-scale calculation across ALL frames using anchor-aligned union span
    raw_min_dx = min(-ax for (ax, _ay) in source_anchors)
    raw_max_dx = max(im.width - ax for im, (ax, _ay) in zip(processed_crops, source_anchors))
    raw_min_dy = min(-ay for (_ax, ay) in source_anchors)
    raw_max_dy = max(im.height - ay for im, (_ax, ay) in zip(processed_crops, source_anchors))
    union_src_w = max(max(native_widths), int(math.ceil(raw_max_dx - raw_min_dx)))
    union_src_h = max(max(native_heights), int(math.ceil(raw_max_dy - raw_min_dy)))
    max_src_span = max(union_src_w, union_src_h)
    if t_cell > 0:
        avail = max(16, t_cell - margin * 2)
        const_scale = float(avail) / float(max(1, max_src_span))
    elif max_src_span + margin * 2 > 1024:
        avail = max(16, 1024 - margin * 2)
        const_scale = float(avail) / float(max(1, max_src_span))
    else:
        const_scale = 1.0

    scaled_imgs: list[Image.Image] = []
    scaled_anchors: list[tuple[float, float]] = []
    for crop_im, (ax, ay) in zip(processed_crops, source_anchors):
        if abs(const_scale - 1.0) > 1e-4:
            sw_f = max(1, int(round(crop_im.width * const_scale)))
            sh_f = max(1, int(round(crop_im.height * const_scale)))
            if pixel_crisp:
                sc_im = crop_im.resize((sw_f, sh_f), Image.Resampling.NEAREST)
            else:
                c_arr = np.asarray(crop_im, dtype=np.uint8)
                rs_rgb, rs_a = birefnet_cutout.resize_premultiplied_rgba(c_arr[:, :, :3], c_arr[:, :, 3], (sw_f, sh_f))
                sc_im = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")
            scaled_imgs.append(sc_im)
            scaled_anchors.append((ax * (sw_f / float(crop_im.width)), ay * (sh_f / float(crop_im.height))))
        else:
            scaled_imgs.append(crop_im)
            scaled_anchors.append((ax, ay))

    # Determine uniform cell bounds preserving zero border clipping across aligned anchors
    if t_cell > 0:
        cell_w = t_cell
        cell_h = t_cell
    else:
        min_dx = min(-ax for (ax, _ay) in scaled_anchors)
        max_dx = max(im.width - ax for im, (ax, _ay) in zip(scaled_imgs, scaled_anchors))
        min_dy = min(-ay for (_ax, ay) in scaled_anchors)
        max_dy = max(im.height - ay for im, (_ax, ay) in zip(scaled_imgs, scaled_anchors))
        req_w = int(math.ceil(max_dx - min_dx)) + margin * 2
        req_h = int(math.ceil(max_dy - min_dy)) + margin * 2
        max_single_w = max(im.width for im in scaled_imgs) + margin * 2
        max_single_h = max(im.height for im in scaled_imgs) + margin * 2
        cell_w = min(1024, max(max_single_w, req_w))
        cell_h = min(1024, max(max_single_h, req_h))

    if amode == "raw":
        anchor_target_x = float(margin)
        anchor_target_y = float(margin)
    elif amode == "center":
        anchor_target_x = cell_w / 2.0
        anchor_target_y = cell_h / 2.0
    else:
        min_dx = min(-ax for (ax, _ay) in scaled_anchors)
        max_dx = max(im.width - ax for im, (ax, _ay) in zip(scaled_imgs, scaled_anchors))
        span_x = max_dx - min_dx
        if span_x + margin * 2 <= cell_w:
            anchor_target_x = (cell_w - span_x) / 2.0 - min_dx
        else:
            anchor_target_x = cell_w / 2.0
        anchor_target_y = float(max(margin, cell_h - margin - 1))

    # Durations & phases
    base_ticks = max(1, int(round(eff_tick_rate / eff_fps)))
    if frame_durations_ticks is not None:
        if len(frame_durations_ticks) != n_frames:
            raise ValueError(f"frame_durations_ticks length ({len(frame_durations_ticks)}) must equal frame_count ({n_frames})")
        for ti, tv in enumerate(frame_durations_ticks):
            if int(tv) < 1 or int(tv) > 216000:
                raise ValueError(f"Unsupported frame_durations_ticks[{ti}]={tv}; must be >= 1")
        dur_ticks = [int(t) for t in frame_durations_ticks]
    else:
        dur_ticks = [base_ticks] * n_frames
    durations_ms = [max(1, int(round(tk * 1000.0 / eff_tick_rate))) for tk in dur_ticks]

    if phases is not None:
        eff_phases = [str(phases[i] if i < len(phases) else "") for i in range(n_frames)]
    else:
        eff_phases = [""] * n_frames

    frames_dir = job_dir / f"{clean_name}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    registered_frames: list[Image.Image] = []
    registered_offsets: list[list[int]] = []
    boundary_counts: list[int] = []
    frame_files: list[str] = []

    for i, (sc_im, (ax, ay)) in enumerate(zip(scaled_imgs, scaled_anchors)):
        canvas = Image.new("RGBA", (cell_w, cell_h), (0, 0, 0, 0))
        ox = int(round(anchor_target_x - ax))
        oy = int(round(anchor_target_y - ay))
        ox = max(0, min(max(0, cell_w - sc_im.width), ox))
        oy = max(0, min(max(0, cell_h - sc_im.height), oy))
        if sc_im.width > cell_w or sc_im.height > cell_h:
            fit_sc = min(float(cell_w) / float(sc_im.width), float(cell_h) / float(sc_im.height))
            fw = max(1, int(round(sc_im.width * fit_sc)))
            fh = max(1, int(round(sc_im.height * fit_sc)))
            if pixel_crisp:
                sc_im = sc_im.resize((fw, fh), Image.Resampling.NEAREST)
            else:
                sc_arr = np.asarray(sc_im, dtype=np.uint8)
                frgb, fa = birefnet_cutout.resize_premultiplied_rgba(sc_arr[:, :, :3], sc_arr[:, :, 3], (fw, fh))
                sc_im = Image.fromarray(np.dstack([frgb, fa]), mode="RGBA")
            ox = max(0, (cell_w - fw) // 2)
            oy = max(0, cell_h - fh - margin) if amode in ("bottom-center", "rear-foot") else max(0, (cell_h - fh) // 2)
        canvas.alpha_composite(sc_im, (ox, oy))
        c_arr = np.asarray(canvas, dtype=np.uint8)
        b_mask = c_arr[:, :, 3] > 128
        edge_px = int(
            b_mask[:, 0].sum()
            + b_mask[:, -1].sum()
            + b_mask[0, :].sum()
            + b_mask[-1, :].sum()
        )
        boundary_counts.append(edge_px)
        registered_frames.append(canvas)
        registered_offsets.append([int(ox), int(oy)])
        f_rel = f"{clean_name}_frames/frame_{i:03d}.png"
        resource_locks.atomic_save_png(canvas, job_dir / f_rel)
        frame_files.append(f_rel)

    sheet_path = job_dir / f"{clean_name}_sheet.png"
    board_path = job_dir / f"{clean_name}_frames_board.png"
    gif_path = job_dir / f"{clean_name}_preview.gif"
    anim_json_path = job_dir / f"{clean_name}_animation.json"
    anim_meta_path = job_dir / f"{clean_name}_anim_meta.json"

    pack_cols, pack_rows, cw, ch = _pack_uniform_sheet_and_board(
        registered_frames,
        sheet_path,
        board_path,
        gif_path,
        durations_ms=durations_ms,
        duration_ticks=dur_ticks,
        phases=eff_phases,
        boundary_counts=boundary_counts,
        loop=bool(loop),
    )

    seen_hashes: dict[str, int] = {}
    dup_indices: list[int] = []
    for i, hval in enumerate(raw_hashes):
        if hval in seen_hashes:
            dup_indices.append(i)
        else:
            seen_hashes[hval] = i

    frames_meta: list[dict[str, Any]] = []
    elapsed_ticks = 0
    for i in range(n_frames):
        r_idx, c_idx = divmod(i, pack_cols)
        rel_dur = round(max(0.05, float(dur_ticks[i]) * float(eff_fps) / float(eff_tick_rate)), 6)
        frames_meta.append({
            "index": i,
            "sourceIndex": sliced[i]["source_index"],
            "x": c_idx * cw,
            "y": r_idx * ch,
            "w": cw,
            "h": ch,
            "sourceRect": sliced[i]["rect"],
            "sourceAlphaBbox": sliced[i]["alpha_bbox"],
            "alphaBbox": refinement._compute_alpha_bbox(registered_frames[i]),
            "sha256": refinement._hash_rgba_image(registered_frames[i]),
            "transform": {
                "cellOffset": registered_offsets[i],
                "cellSize": [cw, ch],
            },
            "anchor": [round(anchor_target_x, 2), round(anchor_target_y, 2)],
            "durationTicks": dur_ticks[i],
            "durationMs": durations_ms[i],
            "duration_ms": durations_ms[i],
            "duration": rel_dur,
            "tickStart": elapsed_ticks,
            "tickEnd": elapsed_ticks + dur_ticks[i],
            "phase": eff_phases[i],
            "pixelHash": raw_hashes[i],
            "boundaryOpaquePixels": boundary_counts[i],
            "sourceBoundaryOpaquePixels": sliced[i]["boundary_opaque_pixels"],
            "frameFile": frame_files[i],
        })
        elapsed_ticks += dur_ticks[i]

    sheet_sha = hashlib.sha256(sheet_path.read_bytes()).hexdigest()
    pivot_x = round(anchor_target_x / float(max(1, cw)), 4)
    pivot_y = round(anchor_target_y / float(max(1, ch)), 4)
    anim_json: dict[str, Any] = {
        "name": clean_name,
        "sourceKind": "imported_sheet",
        "inputMode": input_mode,
        "inputSheetCount": input_sheet_count,
        "spriteSheet": sheet_path.name,
        "columns": pack_cols,
        "rows": pack_rows,
        "cellWidth": cw,
        "cellHeight": ch,
        "frameCount": n_frames,
        "fps": eff_fps,
        "tickRate": eff_tick_rate,
        "totalTicks": elapsed_ticks,
        "loop": bool(loop),
        "pingpong": False,
        "anchor": amode,
        "anchorMode": amode,
        "facing": str(facing or "right").strip().lower(),
        "pixel_crisp": bool(pixel_crisp),
        "pivot_x": pivot_x,
        "pivot_y": pivot_y,
        "pivotX": pivot_x,
        "pivotY": pivot_y,
        "constantScale": round(const_scale, 4),
        "nativeCellSize": native_cell_size_pair,
        "cleanupPreset": used_cleanup,
        "alphaCutoff": int(alpha_cutoff),
        "defringeStrength": round(float(defringe_strength), 3),
        "stripFloorShadow": bool(strip_floor_shadow),
        "preserveSparseAlpha": bool(preserve_sparse_alpha),
        "uniqueFrameCount": len(seen_hashes),
        "duplicateFrameIndices": dup_indices,
        "maxBoundaryOpaquePixels": max([f["boundaryOpaquePixels"] for f in frames_meta], default=0),
        "sheetSha256": sheet_sha,
        "notes": str(notes or "").strip(),
        "frames": frames_meta,
    }
    resource_locks.atomic_write_json(anim_json_path, anim_json)

    anim_meta = {
        "name": clean_name,
        "status": "ready",
        "source_kind": "imported_sheet",
        "frame_count": n_frames,
        "unique_frame_count": len(seen_hashes),
        "fps": eff_fps,
        "tick_rate": eff_tick_rate,
        "total_ticks": elapsed_ticks,
        "cleanup_preset": used_cleanup,
        "preserve_sparse_alpha": bool(preserve_sparse_alpha),
        "anim_mode": "imported_sheet",
        "seed": 0,
    }
    resource_locks.atomic_write_json(anim_meta_path, anim_meta)

    timeline_seeded = False
    if frame_durations_ticks is not None or boxes:
        raw_durs = {
            str(i): round(max(0.01, float(tk) * float(eff_fps) / float(eff_tick_rate)), 6)
            for i, tk in enumerate(dur_ticks)
            if abs((float(tk) * float(eff_fps) / float(eff_tick_rate)) - 1.0) > 1e-6
        }
        tl_seed_payload: dict[str, Any] = {
            "fps": eff_fps,
            "loop": bool(loop),
            "frame_durations": raw_durs,
            "tick_rate": int(eff_tick_rate),
            "boxes": list(boxes or []),
            "audio_cues": [],
        }
        if frame_durations_ticks is not None:
            tl_seed_payload["frame_durations_ticks"] = list(dur_ticks)
        norm_tl = animation_timeline.normalize_timeline(
            tl_seed_payload,
            frame_count=n_frames,
        )
        tl_path = (job_dir / f"{clean_name}_timeline.json").resolve()
        tl_path.relative_to(job_dir.resolve())
        norm_tl["target"] = {"target_type": "job_animation", "source_id": job_dir.name, "item_id": clean_name}
        norm_tl["updated_at"] = _now_iso()
        resource_locks.atomic_write_json(tl_path, norm_tl)
        timeline_seeded = True

    return {
        "anim_name": clean_name,
        "asset_id": f"anim:{clean_name}",
        "sheet_file": sheet_path.name,
        "preview_file": gif_path.name,
        "board_file": board_path.name,
        "animation_json_file": anim_json_path.name,
        "source_sheet_file": src_sheet_path.name,
        "clean_source_file": clean_src_path.name,
        "frames_dir": f"{clean_name}_frames",
        "frame_files": frame_files,
        "frame_count": n_frames,
        "unique_frame_count": len(seen_hashes),
        "duplicate_frame_indices": dup_indices,
        "columns": pack_cols,
        "rows": pack_rows,
        "cell_width": cw,
        "cell_height": ch,
        "native_cell_size": anim_json["nativeCellSize"],
        "max_boundary_opaque_pixels": anim_json["maxBoundaryOpaquePixels"],
        "total_ticks": elapsed_ticks,
        "fps": eff_fps,
        "tick_rate": eff_tick_rate,
        "cleanup_preset": used_cleanup,
        "preserve_sparse_alpha": bool(preserve_sparse_alpha),
        "timeline_seeded": timeline_seeded,
        "sheet_sha256": sheet_sha,
    }


def _load_clip_frames(jobs_root: Path, job_id: str, anim_name: str) -> tuple[Path, dict[str, Any], list[Image.Image]]:
    safe_jid = _validate_id(job_id, "job_id")
    raw_nm = str(anim_name or "").strip()
    if raw_nm.startswith("anim:"):
        raw_nm = raw_nm[len("anim:"):]
    safe_nm = _validate_id(raw_nm, "anim_name")
    base = jobs_root.resolve()
    jdir = (base / safe_jid).resolve()
    jdir.relative_to(base)
    if not jdir.is_dir():
        raise FileNotFoundError(f"Job not found: {safe_jid}")

    sheet_path = (jdir / f"{safe_nm}_sheet.png").resolve()
    sheet_path.relative_to(jdir)
    if not sheet_path.is_file():
        raise FileNotFoundError(f"Animation sheet not found for '{safe_nm}' in {safe_jid}")

    aj_path = (jdir / f"{safe_nm}_animation.json").resolve()
    aj_path.relative_to(jdir)
    if aj_path.is_file():
        anim_json = json.loads(aj_path.read_text(encoding="utf-8"))
    else:
        anim_json = {}

    frames, parsed_meta = refinement._extract_job_anim_frames(sheet_path, aj_path if aj_path.is_file() else None)
    if not anim_json:
        anim_json = parsed_meta
    if not frames:
        raise ValueError(f"No frames could be extracted for {safe_jid}/{safe_nm}")
    return jdir, anim_json, frames


def _resolve_face_crop_box(
    arr: np.ndarray,
    *,
    face_focus: Any = "auto",
    facing: str = "right",
) -> tuple[int, int, int, int]:
    """Locate the character's head region robustly even during forward leans or mounted charges."""
    h, w = arr.shape[:2]
    if isinstance(face_focus, (list, tuple)) and len(face_focus) >= 2:
        try:
            fx = float(face_focus[0])
            fy = float(face_focus[1])
            fsize = float(face_focus[2]) if len(face_focus) >= 3 else 0.30
            cx = fx * w if fx <= 1.0 else fx
            cy = fy * h if fy <= 1.0 else fy
            span = max(24, int(round((fsize * min(w, h)) if fsize <= 1.0 else fsize)))
            cx0 = max(0, min(max(0, w - span), int(round(cx - span / 2.0))))
            cy0 = max(0, min(max(0, h - span), int(round(cy - span / 2.0))))
            return (cx0, cy0, min(w, cx0 + span), min(h, cy0 + span))
        except (TypeError, ValueError):
            pass

    mode = str(face_focus or "auto").strip().lower()
    if mode not in {"auto", "front", "center"}:
        mode = "auto"
    face_right = str(facing or "right").strip().lower() != "left"

    yy, xx = np.where(arr[:, :, 3] > 32)
    if not len(xx):
        return (0, 0, w, h)

    x0, x1 = int(xx.min()), int(xx.max() + 1)
    y0, y1 = int(yy.min()), int(yy.max() + 1)
    fg_h = max(16, y1 - y0)
    fg_w = max(16, x1 - x0)
    head_h = max(24, int(round(fg_h * 0.30)))
    span = max(head_h, int(round(head_h * 1.45)), 48)
    cy0 = max(0, min(max(0, h - span), y0 - 4))

    if mode == "center":
        hcx = (x0 + x1) / 2.0
    else:
        band_h = max(18, int(round(fg_h * 0.24)))
        by0 = max(0, y0)
        by1 = min(h, by0 + band_h)
        band = arr[by0:by1, x0:x1, 3] > 32
        hcx = (x0 + x1) / 2.0
        if band.any():
            labeled, n_comp = ndimage.label(band)
            areas = np.bincount(labeled.ravel())
            max_area = int(areas[1:].max()) if len(areas) > 1 else 0
            min_area = max(12, int(round(0.05 * max_area)))
            candidates: list[dict[str, float]] = []
            for cid in range(1, n_comp + 1):
                area = int(areas[cid])
                if area < min_area:
                    continue
                cys, cxs = np.where(labeled == cid)
                c_w = int(cxs.max() - cxs.min() + 1)
                if c_w < 4:
                    continue
                candidates.append({
                    "top": float(cys.min()),
                    "min_x": float(x0 + cxs.min()),
                    "max_x": float(x0 + cxs.max()),
                    "mean_x": float(x0 + cxs.mean()),
                    "p_lead": float(x0 + np.percentile(cxs, 72 if face_right else 28)),
                    "w": float(c_w),
                    "area": float(area),
                })
            if candidates:
                if mode == "front":
                    chosen = max(candidates, key=lambda c: c["max_x"]) if face_right else min(candidates, key=lambda c: c["min_x"])
                else:
                    # Prefer highest upper-band blob near crown; break ties toward facing side
                    min_top = min(c["top"] for c in candidates)
                    top_cands = [c for c in candidates if c["top"] <= min_top + 6.0]
                    chosen = (
                        max(top_cands, key=lambda c: c["max_x"])
                        if face_right
                        else min(top_cands, key=lambda c: c["min_x"])
                    )
                if chosen["w"] > 0.45 * fg_w:
                    # Wide attached cape/mane: anchor directly from leading edge so billowing cloth never clips the face
                    hcx = (chosen["max_x"] - span * 0.38) if face_right else (chosen["min_x"] + span * 0.38)
                else:
                    hcx = chosen["mean_x"]

    cx0 = max(0, min(max(0, w - span), int(round(hcx - span / 2.0))))
    cx1 = min(w, cx0 + span)
    cy1 = min(h, cy0 + (cx1 - cx0))
    return (cx0, cy0, max(cx0 + 4, cx1), max(cy0 + 4, cy1))


def _render_face_crop_strip(
    frames: list[Image.Image],
    anim_json: dict[str, Any],
    *,
    face_focus: Any = "auto",
    facing: str = "right",
) -> Image.Image:
    """Create a zoomed face/head strip across all frames to expose subtle face drift."""
    n = len(frames)
    cols = min(n, 6 if n > 16 else 4)
    cols = max(1, cols)
    rows = max(1, math.ceil(n / cols))
    tile = 160
    hdr = 22
    pad = 8
    out_w = cols * (tile + pad) + pad
    out_h = rows * (tile + hdr + pad) + pad
    canvas = Image.new("RGBA", (out_w, out_h), (24, 22, 32, 255))
    draw = ImageDraw.Draw(canvas)
    frames_meta = anim_json.get("frames") or []

    for i, fr in enumerate(frames):
        rgba = fr.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)
        crop = rgba.crop(_resolve_face_crop_box(arr, face_focus=face_focus, facing=facing))
        zoomed = crop.resize((tile, tile), Image.Resampling.BILINEAR)
        r_idx, c_idx = divmod(i, cols)
        tx = pad + c_idx * (tile + pad)
        ty = pad + r_idx * (tile + hdr + pad)
        draw.rectangle((tx, ty, tx + tile - 1, ty + tile - 1), fill=(38, 35, 50, 255), outline=(74, 68, 96, 255))
        canvas.alpha_composite(zoomed, (tx, ty))
        ph = str((frames_meta[i] if i < len(frames_meta) else {}).get("phase") or "")
        draw.text((tx + 4, ty + tile + 4), f"F{i + 1}" + (f" · {ph}" if ph else ""), fill=(235, 228, 220, 255))
    return canvas


def _composite_tick_stage(
    width: int,
    height: int,
    floor_y: int,
    resolved_layers: list[dict[str, Any]],
    tick_idx: int,
    label: str = "",
) -> Image.Image:
    """Render one layered 2D stage frame at a given 60 Hz tick index."""
    stage = Image.new("RGBA", (width, height), (28, 25, 36, 255))
    draw = ImageDraw.Draw(stage)
    draw.rectangle((0, floor_y, width, height), fill=(42, 37, 52, 255))
    draw.line((0, floor_y, width, floor_y), fill=(116, 102, 138, 255), width=2)

    for layer in sorted(resolved_layers, key=lambda l: int(l.get("z_index", 0))):
        start_t = int(layer.get("start_tick", 0))
        local_t = tick_idx - start_t
        if local_t < 0:
            continue
        tot = max(1, int(layer["total_ticks"]))
        if local_t >= tot:
            if not layer.get("hold_last", False):
                continue
            local_t = tot - 1
        # Map local_t to frame index
        f_idx = layer["tick_to_frame"][local_t]
        fr_im: Image.Image = layer["frames"][f_idx]
        anchor_x, anchor_y = layer["frame_anchors"][f_idx]
        sc = float(layer.get("scale", 1.0))
        if abs(sc - 1.0) > 1e-4:
            fw = max(1, int(round(fr_im.width * sc)))
            fh = max(1, int(round(fr_im.height * sc)))
            fr_arr = np.asarray(fr_im, dtype=np.uint8)
            rgb_s, a_s = birefnet_cutout.resize_premultiplied_rgba(fr_arr[:, :, :3], fr_arr[:, :, 3], (fw, fh))
            fr_im = Image.fromarray(np.dstack([rgb_s, a_s]), mode="RGBA")
            anchor_x *= fw / float(max(1, layer["frames"][f_idx].width))
            anchor_y *= fh / float(max(1, layer["frames"][f_idx].height))
        vx = float(layer.get("velocity_x_per_tick", 0.0))
        off_x = float(layer.get("offset_x", 0.0)) + vx * local_t
        off_y = float(layer.get("offset_y", 0.0))
        px = int(round(layer["base_x"] + off_x - anchor_x))
        py = int(round(floor_y + off_y - anchor_y))
        stage.alpha_composite(fr_im, (px, py))

    if label:
        draw.text((16, 14), label, fill=(235, 228, 220, 255))
    return stage


def render_animation_review(
    jobs_root: Path,
    job_id: str,
    anim_name: str,
    *,
    layers: list[dict[str, Any]] | None = None,
    include_face_strip: bool = True,
    face_focus: Any = "auto",
    facing: str = "right",
    include_video: bool = True,
    normal_loops: int = 2,
    slow_loops: int = 1,
    slow_factor: int = 4,
    canvas_width: int = 896,
    canvas_height: int = 640,
    review_slug: str = "",
) -> dict[str, Any]:
    """Render contact sheet, face zoom strip, and normal/quarter-speed MP4 (or GIF fallback) for single or layered clips."""
    primary_jdir, primary_aj, primary_frames = _load_clip_frames(jobs_root, job_id, anim_name)
    safe_anim = _validate_id(str(primary_aj.get("name") or anim_name), "anim_name")
    prefix = re.sub(r"_review$", "", _safe_slug(review_slug, safe_anim)) or safe_anim

    cw_stage = max(320, min(1920, int(canvas_width))) & ~1
    ch_stage = max(240, min(1080, int(canvas_height))) & ~1
    floor_y = int(round(ch_stage * 0.84))

    def _build_layer_entry(
        l_jid: str,
        l_anim: str,
        l_aj: dict[str, Any],
        l_frames: list[Image.Image],
        opts: dict[str, Any],
        *,
        is_primary: bool,
    ) -> dict[str, Any]:
        tick_rate = max(12, int(l_aj.get("tickRate") or 60))
        fps_val = max(1.0, float(l_aj.get("fps") or 12.0))
        def_tk = max(1, int(round(tick_rate / fps_val)))
        metas = l_aj.get("frames") or []
        t2f: list[int] = []
        anchors: list[tuple[float, float]] = []
        for idx, fr in enumerate(l_frames):
            fm = metas[idx] if idx < len(metas) else {}
            tk = max(1, int(fm.get("durationTicks") or round((fm.get("durationMs") or (1000.0 / fps_val)) * tick_rate / 1000.0)))
            t2f.extend([idx] * tk)
            anc = fm.get("anchor")
            if isinstance(anc, (list, tuple)) and len(anc) >= 2:
                anchors.append((float(anc[0]), float(anc[1])))
            else:
                anchors.append((fr.width / 2.0, float(fr.height - 4)))
        sc_default = min(1.8, max(0.5, (ch_stage * 0.65) / float(max(1, l_frames[0].height)))) if is_primary else 1.0
        return {
            "job_id": l_jid,
            "anim_name": l_anim,
            "frames": l_frames,
            "frame_anchors": anchors,
            "tick_to_frame": t2f,
            "total_ticks": max(1, len(t2f)),
            "start_tick": max(0, min(1800, int(opts.get("start_tick") if "start_tick" in opts else opts.get("startTick", 0)))),
            "offset_x": float(opts.get("offset_x") if "offset_x" in opts else opts.get("offsetX", 0.0)),
            "offset_y": float(opts.get("offset_y") if "offset_y" in opts else opts.get("offsetY", 0.0)),
            "scale": float(opts.get("scale") if opts.get("scale") is not None else sc_default),
            "velocity_x_per_tick": float(opts.get("velocity_x_per_tick") if "velocity_x_per_tick" in opts else opts.get("velocityXPerTick", 0.0)),
            "z_index": int(opts.get("z_index") if "z_index" in opts else opts.get("zIndex", 0 if is_primary else 1)),
            "hold_last": bool(opts.get("hold_last") if "hold_last" in opts else opts.get("holdLast", False)),
            "base_x": int(round(cw_stage * (0.34 if layers else 0.5))),
        }

    resolved_layers: list[dict[str, Any]] = [
        _build_layer_entry(job_id, safe_anim, primary_aj, primary_frames, {}, is_primary=True)
    ]
    if layers:
        for lspec in layers:
            if not isinstance(lspec, dict):
                continue
            ljid = str(lspec.get("job_id") or lspec.get("jobId") or job_id).strip()
            lanim = str(lspec.get("anim_name") or lspec.get("animName") or "").strip()
            if not lanim:
                raise ValueError("Each layer entry requires anim_name")
            _, laj, lframes = _load_clip_frames(jobs_root, ljid, lanim)
            resolved_layers.append(_build_layer_entry(ljid, lanim, laj, lframes, lspec, is_primary=False))

    total_ticks = max(int(l["start_tick"]) + int(l["total_ticks"]) for l in resolved_layers)
    if total_ticks > 1800:
        raise ValueError(f"Review duration {total_ticks} ticks exceeds 1800-tick (30s @ 60Hz) limit")

    # 1. Contact sheet (always rendered freshly from current primary_frames so frame edits are never masked by stale boards)
    contact_file = f"{prefix}_review_contact.png"
    contact_path = primary_jdir / contact_file
    if len(resolved_layers) == 1:
        p_metas = primary_aj.get("frames") or []
        durs_tk = [max(1, int((p_metas[i] if i < len(p_metas) else {}).get("durationTicks") or 5)) for i in range(len(primary_frames))]
        ph_list = [str((p_metas[i] if i < len(p_metas) else {}).get("phase") or "") for i in range(len(primary_frames))]
        bd_list = [int((p_metas[i] if i < len(p_metas) else {}).get("boundaryOpaquePixels") or 0) for i in range(len(primary_frames))]
        _render_labeled_frames_board(
            primary_frames,
            contact_path,
            duration_ticks=durs_tk,
            phases=ph_list,
            boundary_counts=bd_list,
        )
    else:
        n_tiles = min(12, max(6, len(primary_frames)))
        sample_ticks = sorted({min(total_ticks - 1, int(round(i * (total_ticks - 1) / max(1, n_tiles - 1)))) for i in range(n_tiles)})
        tcols = 4
        trows = max(1, math.ceil(len(sample_ticks) / tcols))
        tw, th = 280, max(160, int(round(280 * ch_stage / cw_stage)))
        pad = 8
        c_board = Image.new("RGBA", (tcols * (tw + pad) + pad, trows * (th + 22 + pad) + pad), (24, 22, 32, 255))
        cdraw = ImageDraw.Draw(c_board)
        for idx, tk in enumerate(sample_ticks):
            comp = _composite_tick_stage(cw_stage, ch_stage, floor_y, resolved_layers, tk, label=f"t={tk}/{total_ticks}")
            thumb = comp.resize((tw, th), Image.Resampling.BILINEAR)
            rc, cc = divmod(idx, tcols)
            px = pad + cc * (tw + pad)
            py = pad + rc * (th + 22 + pad)
            c_board.alpha_composite(thumb, (px, py))
            cdraw.text((px + 4, py + th + 4), f"Tick {tk}", fill=(235, 228, 220, 255))
        resource_locks.atomic_save_png(c_board, contact_path)

    # 2. Face zoom strip
    face_file: str | None = None
    if include_face_strip:
        face_file = f"{prefix}_review_faces.png"
        face_im = _render_face_crop_strip(primary_frames, primary_aj, face_focus=face_focus, facing=facing)
        resource_locks.atomic_save_png(face_im, primary_jdir / face_file)

    # 3. Video (MP4 via ffmpeg, or GIF fallback if ffmpeg unavailable)
    video_file: str | None = None
    video_format: str | None = None
    video_sha256: str | None = None
    video_frames_total = 0
    if include_video:
        tick_rate = max(12, int(primary_aj.get("tickRate") or 60))
        n_norm = max(0, min(6, int(normal_loops)))
        n_slow = max(0, min(4, int(slow_loops)))
        sfac = max(2, min(8, int(slow_factor)))
        if n_norm == 0 and n_slow == 0:
            n_norm = 1

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            video_file = f"{prefix}_review.mp4"
            video_format = "mp4"
            out_mp4 = primary_jdir / video_file
            tmp_mp4 = primary_jdir / f".{prefix}_review.tmp.mp4"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-s", f"{cw_stage}x{ch_stage}",
                "-pix_fmt", "rgb24",
                "-r", str(tick_rate),
                "-i", "-",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "veryfast",
                "-crf", "20",
                "-movflags", "+faststart",
                str(tmp_mp4),
            ]
            def _stage_rgb_for(t_val: int) -> bytes:
                return _composite_tick_stage(
                    cw_stage,
                    ch_stage,
                    floor_y,
                    resolved_layers,
                    t_val,
                    label=f"{safe_anim} · tick {t_val + 1}/{total_ticks} @ {tick_rate}Hz",
                ).convert("RGB").tobytes()

            cached_rgb = [_stage_rgb_for(t) for t in range(total_ticks)] if total_ticks <= 120 else None
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            write_exc: Exception | None = None
            try:
                assert proc.stdin is not None
                try:
                    for _ in range(n_norm):
                        for t in range(total_ticks):
                            raw_rgb = cached_rgb[t] if cached_rgb is not None else _stage_rgb_for(t)
                            proc.stdin.write(raw_rgb)
                            video_frames_total += 1
                    for _ in range(n_slow):
                        for t in range(total_ticks):
                            raw_rgb = cached_rgb[t] if cached_rgb is not None else _stage_rgb_for(t)
                            for _r in range(sfac):
                                proc.stdin.write(raw_rgb)
                                video_frames_total += 1
                except (BrokenPipeError, OSError) as exc:
                    write_exc = exc
                finally:
                    if proc.stdin is not None:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                        proc.stdin = None
            finally:
                try:
                    _, stderr_b = proc.communicate(timeout=120)
                except Exception:
                    proc.kill()
                    _, stderr_b = proc.communicate(timeout=10)
            if write_exc is not None or proc.returncode != 0 or not tmp_mp4.is_file():
                tmp_mp4.unlink(missing_ok=True)
                err_tail = stderr_b.decode("utf-8", errors="replace")[-400:]
                raise RuntimeError(f"ffmpeg encode failed: {err_tail or write_exc}")
            tmp_mp4.replace(out_mp4)
            video_sha256 = hashlib.sha256(out_mp4.read_bytes()).hexdigest()
        else:
            video_file = f"{prefix}_review.gif"
            video_format = "gif"
            out_gif = primary_jdir / video_file
            base_stages = [
                _composite_tick_stage(
                    cw_stage,
                    ch_stage,
                    floor_y,
                    resolved_layers,
                    t,
                    label=f"{safe_anim} · tick {t + 1}/{total_ticks} @ {tick_rate}Hz",
                )
                for t in range(total_ticks)
            ]
            tick_ms = max(16, int(round(1000.0 / tick_rate)))
            gif_frames: list[Image.Image] = []
            gif_durs: list[int] = []
            for _ in range(n_norm):
                for st_im in base_stages:
                    gif_frames.append(st_im)
                    gif_durs.append(tick_ms)
            for _ in range(n_slow):
                for st_im in base_stages:
                    gif_frames.append(st_im)
                    gif_durs.append(min(2000, tick_ms * sfac))
            _write_variable_preview_gif(gif_frames, gif_durs, out_gif, loop=True)
            video_frames_total = len(gif_frames)
            video_sha256 = hashlib.sha256(out_gif.read_bytes()).hexdigest()

    contact_sha = hashlib.sha256(contact_path.read_bytes()).hexdigest()
    sheet_src_p = primary_jdir / f"{safe_anim}_sheet.png"
    source_sheet_sha = hashlib.sha256(sheet_src_p.read_bytes()).hexdigest() if sheet_src_p.is_file() else None
    frame_shas = [refinement._hash_rgba_image(fr) for fr in primary_frames]
    manifest = {
        "job_id": job_id,
        "anim_name": safe_anim,
        "prefix": prefix,
        "total_ticks": total_ticks,
        "layer_count": len(resolved_layers),
        "source_sheet_sha256": source_sheet_sha,
        "frame_sha256s": frame_shas,
        "contact_file": contact_file,
        "contact_sha256": contact_sha,
        "face_strip_file": face_file,
        "video_file": video_file,
        "video_format": video_format,
        "video_sha256": video_sha256,
        "video_frames_total": video_frames_total,
        "canvas_size": [cw_stage, ch_stage],
        "created_at": _now_iso(),
    }
    manifest_file = f"{prefix}_review_manifest.json"
    resource_locks.atomic_write_json(primary_jdir / manifest_file, manifest)
    manifest["manifest_file"] = manifest_file
    return manifest


def upscale_animation_frames(
    jobs_root: Path,
    job_id: str,
    anim_name: str,
    *,
    scale_factor: int = 2,
    target_cell_size: int = 0,
    mode: str = "crisp_lanczos",
    sharpen: float = 0.25,
    denoise: float = 0.28,
    tier: str = "fast8",
    prompt: str = "",
    seed: int = 43101,
    comfy_url: str = "",
    models_dir: Path | None = None,
    simulate_offline: bool = False,
) -> dict[str, Any]:
    """Batch-upscale all frames of a job_animation uniformly (preserving non-destructive backups)."""
    sf = int(scale_factor)
    if sf not in (2, 4):
        raise ValueError(f"Unsupported scale_factor {scale_factor!r}; allowed: (2, 4)")
    umode = str(mode or "crisp_lanczos").strip().lower()
    if umode not in ALLOWED_FRAME_UPSCALE_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; allowed: {ALLOWED_FRAME_UPSCALE_MODES}")
    t_cell = int(target_cell_size or 0)
    if t_cell != 0 and (t_cell < 64 or t_cell > 1024):
        raise ValueError("target_cell_size must be 0 or in 64..1024")
    if umode == "esrgan" and (not simulate_offline) and models_dir is not None:
        caps = ai_outpaint_upscale.inspect_upscale_capabilities(models_dir)
        if not caps.get("esrgan_models"):
            raise ValueError("No ESRGAN upscale models found in models/upscale_models")

    jdir, anim_json, frames = _load_clip_frames(jobs_root, job_id, anim_name)
    safe_anim = _validate_id(str(anim_json.get("name") or anim_name), "anim_name")
    lock_key = f"workbench:job_animation:{job_id}:anim:{safe_anim}"

    with resource_locks.resource_lock(lock_key):
        orig_w, orig_h = frames[0].size
        if (orig_w * sf > 1024 or orig_h * sf > 1024) and t_cell == 0:
            raise ValueError(f"Upscaled cell size {orig_w * sf}x{orig_h * sf} exceeds 1024px frame limit; pass target_cell_size <= 1024")

        roots_wb = {"jobs_root": jobs_root}
        try:
            ctx = refinement._resolve_target_context(
                roots_wb,
                {"target_type": "job_animation", "source_id": job_id, "item_id": f"anim:{safe_anim}"},
            )
            refinement._ensure_backup(ctx)
            version_history.ensure_initial_version(ctx)
        except Exception:
            backup_dir = jdir / "_originals" / f"job_animation__anim_{safe_anim}"
            backup_dir.mkdir(parents=True, exist_ok=True)
            for fn in (f"{safe_anim}_sheet.png", f"{safe_anim}_animation.json", f"{safe_anim}_preview.gif"):
                src_p = jdir / fn
                dst_b = backup_dir / fn
                if src_p.is_file() and not dst_b.is_file():
                    shutil.copy2(src_p, dst_b)
            ctx = None

        upscaled_frames: list[Image.Image] = []
        used_simulated = bool(simulate_offline and umode in ("ai_detail", "esrgan"))
        sharp_gain = max(0.0, min(1.5, float(sharpen)))

        for idx, fr in enumerate(frames):
            if umode == "crisp_lanczos" and abs(sharp_gain - 0.25) > 1e-3:
                fr_arr = np.asarray(fr.convert("RGBA"), dtype=np.uint8)
                pm_rgb, pm_a = birefnet_cutout.resize_premultiplied_rgba(
                    fr_arr[:, :, :3],
                    fr_arr[:, :, 3],
                    (fr.width * sf, fr.height * sf),
                )
                base_im = Image.fromarray(np.dstack([pm_rgb, pm_a]), mode="RGBA")
                if sharp_gain > 0:
                    rgb_f = np.asarray(base_im.convert("RGB"), dtype=np.float32)
                    blur_f = np.asarray(base_im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32)
                    out_arr = np.asarray(base_im, dtype=np.uint8).copy()
                    out_arr[:, :, :3] = np.clip(rgb_f + sharp_gain * (rgb_f - blur_f), 0, 255).astype(np.uint8)
                    out_arr[out_arr[:, :, 3] == 0, :3] = 0
                    up_im = Image.fromarray(out_arr, "RGBA")
                else:
                    up_im = base_im
            else:
                up_im, _meta = ai_outpaint_upscale._upscale_single_frame(
                    fr,
                    scale_factor=sf,
                    mode=umode,
                    prompt=prompt,
                    denoise=denoise,
                    tier=tier,
                    seed=int(seed) + idx,
                    comfy_url=comfy_url or None,
                    simulate_offline=simulate_offline,
                )
            upscaled_frames.append(up_im)

        cur_w, cur_h = upscaled_frames[0].size
        letterbox_ox = 0.0
        letterbox_oy = 0.0
        letterbox_nw = float(cur_w)
        letterbox_nh = float(cur_h)
        eff_scale_x = float(cur_w) / float(max(1, orig_w))
        eff_scale_y = float(cur_h) / float(max(1, orig_h))

        anchor_mode_str = str(anim_json.get("anchor") or anim_json.get("anchorMode") or "bottom-center").strip().lower()
        if t_cell > 0 and (cur_w != t_cell or cur_h != t_cell):
            fit_sc = float(t_cell) / float(max(cur_w, cur_h))
            nw = max(1, int(round(cur_w * fit_sc)))
            nh = max(1, int(round(cur_h * fit_sc)))
            ox = (t_cell - nw) // 2
            oy = max(0, t_cell - nh) if anchor_mode_str in ("bottom-center", "rear-foot") else (t_cell - nh) // 2
            letterbox_ox = float(ox)
            letterbox_oy = float(oy)
            letterbox_nw = float(nw)
            letterbox_nh = float(nh)
            fitted: list[Image.Image] = []
            for uim in upscaled_frames:
                uarr = np.asarray(uim, dtype=np.uint8)
                frgb, fa = birefnet_cutout.resize_premultiplied_rgba(uarr[:, :, :3], uarr[:, :, 3], (nw, nh))
                sub = Image.fromarray(np.dstack([frgb, fa]), mode="RGBA")
                can = Image.new("RGBA", (t_cell, t_cell), (0, 0, 0, 0))
                can.alpha_composite(sub, (ox, oy))
                fitted.append(can)
            upscaled_frames = fitted
            eff_scale_x = float(nw) / float(max(1, orig_w))
            eff_scale_y = float(nh) / float(max(1, orig_h))

        frames_dir = jdir / f"{safe_anim}_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        metas = anim_json.get("frames") or []
        fps_val = max(1.0, float(anim_json.get("fps") or 12.0))
        tick_rate = max(12, int(anim_json.get("tickRate") or 60))
        durations_ms: list[int] = []
        duration_ticks: list[int] = []
        phases: list[str] = []
        boundary_counts: list[int] = []
        frame_files: list[str] = []

        for i, uim in enumerate(upscaled_frames):
            fm = metas[i] if i < len(metas) else {}
            durations_ms.append(max(16, int(fm.get("durationMs") or round(1000.0 / fps_val))))
            duration_ticks.append(max(1, int(fm.get("durationTicks") or round(tick_rate / fps_val))))
            phases.append(str(fm.get("phase") or ""))
            uarr = np.asarray(uim, dtype=np.uint8)
            bm = uarr[:, :, 3] > 128
            boundary_counts.append(int(bm[:, 0].sum() + bm[:, -1].sum() + bm[0, :].sum() + bm[-1, :].sum()))
            f_rel = f"{safe_anim}_frames/frame_{i:03d}.png"
            resource_locks.atomic_save_png(uim, jdir / f_rel)
            frame_files.append(f_rel)

        sheet_path = jdir / f"{safe_anim}_sheet.png"
        board_path = jdir / f"{safe_anim}_frames_board.png"
        gif_path = jdir / f"{safe_anim}_preview.gif"
        pack_cols, pack_rows, new_cw, new_ch = _pack_uniform_sheet_and_board(
            upscaled_frames,
            sheet_path,
            board_path,
            gif_path,
            durations_ms=durations_ms,
            duration_ticks=duration_ticks,
            phases=phases,
            boundary_counts=boundary_counts,
            loop=bool(anim_json.get("loop", True)),
        )

        updated_frames: list[dict[str, Any]] = []
        for i in range(len(upscaled_frames)):
            r_idx, c_idx = divmod(i, pack_cols)
            fm = dict(metas[i]) if i < len(metas) else {"index": i}
            fm["index"] = i
            fm["x"] = c_idx * new_cw
            fm["y"] = r_idx * new_ch
            fm["w"] = new_cw
            fm["h"] = new_ch
            fm["frameFile"] = frame_files[i]
            fm["boundaryOpaquePixels"] = boundary_counts[i]
            fm["alphaBbox"] = refinement._compute_alpha_bbox(upscaled_frames[i])
            fm["sha256"] = refinement._hash_rgba_image(upscaled_frames[i])
            if isinstance(fm.get("anchor"), (list, tuple)) and len(fm["anchor"]) >= 2:
                fm["anchor"] = [
                    round(letterbox_ox + float(fm["anchor"][0]) * eff_scale_x, 2),
                    round(letterbox_oy + float(fm["anchor"][1]) * eff_scale_y, 2),
                ]
            updated_frames.append(fm)

        sheet_sha = hashlib.sha256(sheet_path.read_bytes()).hexdigest()
        new_aj = {
            **anim_json,
            "name": safe_anim,
            "spriteSheet": sheet_path.name,
            "columns": pack_cols,
            "rows": pack_rows,
            "cellWidth": new_cw,
            "cellHeight": new_ch,
            "frameCount": len(upscaled_frames),
            "upscaledFrom": [orig_w, orig_h],
            "upscaleMode": umode,
            "upscaleScaleFactor": sf,
            "sheetSha256": sheet_sha,
            "frames": updated_frames,
        }
        if t_cell > 0 and (cur_w != t_cell or cur_h != t_cell):
            old_px = anim_json.get("pivot_x") if anim_json.get("pivot_x") is not None else anim_json.get("pivotX")
            old_py = anim_json.get("pivot_y") if anim_json.get("pivot_y") is not None else anim_json.get("pivotY")
            if old_px is not None and old_py is not None:
                npx = round((letterbox_ox + float(old_px) * letterbox_nw) / float(t_cell), 4)
                npy = round((letterbox_oy + float(old_py) * letterbox_nh) / float(t_cell), 4)
                new_aj["pivot_x"] = npx
                new_aj["pivot_y"] = npy
                new_aj["pivotX"] = npx
                new_aj["pivotY"] = npy

        anim_json_path = jdir / f"{safe_anim}_animation.json"
        resource_locks.atomic_write_json(anim_json_path, new_aj)
        refinement._invalidate_stale_anim_review_media(jdir, safe_anim)

        # Remap _anim_meta.json cell dimensions and _timeline.json boxes if present
        anim_meta_p = jdir / f"{safe_anim}_anim_meta.json"
        if anim_meta_p.is_file():
            try:
                am_old = json.loads(anim_meta_p.read_text(encoding="utf-8"))
                if isinstance(am_old, dict):
                    am_old["cellWidth"] = new_cw
                    am_old["cellHeight"] = new_ch
                    resource_locks.atomic_write_json(anim_meta_p, am_old)
            except Exception:
                pass
        if t_cell > 0 and (cur_w != t_cell or cur_h != t_cell):
            tl_p = jdir / f"{safe_anim}_timeline.json"
            if tl_p.is_file():
                try:
                    tl_old = json.loads(tl_p.read_text(encoding="utf-8"))
                    if isinstance(tl_old, dict) and isinstance(tl_old.get("boxes"), list):
                        for b in tl_old["boxes"]:
                            if isinstance(b, dict):
                                bx = float(b.get("x") or 0.0)
                                by = float(b.get("y") or 0.0)
                                bw = float(b.get("w") or 0.0)
                                bh = float(b.get("h") or 0.0)
                                b["x"] = round((letterbox_ox + bx * letterbox_nw) / float(t_cell), 4)
                                b["y"] = round((letterbox_oy + by * letterbox_nh) / float(t_cell), 4)
                                b["w"] = round((bw * letterbox_nw) / float(t_cell), 4)
                                b["h"] = round((bh * letterbox_nh) / float(t_cell), 4)
                        resource_locks.atomic_write_json(tl_p, tl_old)
                except Exception:
                    pass

        # Update Workbench canonical _originals/_inpaint_base & Version History
        bdir_wb = ctx["backup_dir"] if ctx is not None else (jdir / "_originals" / f"job_animation__anim_{safe_anim}")
        bdir_wb.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sheet_path, bdir_wb / f"_inpaint_base_{sheet_path.name}")
        shutil.copy2(anim_json_path, bdir_wb / f"_inpaint_base_{anim_json_path.name}")
        if ctx is not None:
            try:
                refinement.reset_visual_refinement_ops_keep_pivot(roots_wb, ctx)
                if umode in ("ai_detail", "esrgan"):
                    version_history.reset_target_approval(
                        ctx,
                        f"upscale_{umode}",
                        _now_iso(),
                        updated_by=f"system:upscale_{umode}",
                    )
                version_history.record_version(
                    ctx,
                    action="upscale_frames",
                    label=f"Upscale {sf}x ({umode})",
                    details={"mode": umode, "scale_factor": sf, "old_cell_size": [orig_w, orig_h], "new_cell_size": [new_cw, new_ch]},
                )
            except Exception:
                pass

    return {
        "ok": True,
        "job_id": job_id,
        "anim_name": safe_anim,
        "mode": umode,
        "simulated": used_simulated,
        "scale_factor": sf,
        "old_cell_size": [orig_w, orig_h],
        "new_cell_size": [new_cw, new_ch],
        "frame_count": len(upscaled_frames),
        "sheet_file": sheet_path.name,
        "preview_file": gif_path.name,
        "board_file": board_path.name,
        "sheet_sha256": sheet_sha,
    }
