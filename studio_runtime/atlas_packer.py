#!/usr/bin/env python3
"""Slice 49 — Trimmed 2D Bin-Packed Sprite Atlas Generator (MaxRects-BSSF + Godot 4 AtlasTexture margins)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image


def _next_power_of_two(val: int) -> int:
    v = max(1, int(val))
    return 1 << (v - 1).bit_length()


def trim_rgba_frame(
    im: Image.Image,
    *,
    alpha_threshold: int = 1,
) -> tuple[Image.Image, dict[str, Any]]:
    """Crop transparent margins around an RGBA frame and record exact trim & Godot 4 margin geometry."""
    rgba = im.convert("RGBA")
    src_w, src_h = rgba.size
    thr = max(1, min(255, int(alpha_threshold)))
    alpha = rgba.getchannel("A")
    if thr > 1:
        mask = alpha.point(lambda a: 255 if a >= thr else 0)
        bbox = mask.getbbox()
    else:
        bbox = alpha.getbbox()

    if bbox is None:
        crop = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        return crop, {
            "trimX": 0,
            "trimY": 0,
            "trimW": 1,
            "trimH": 1,
            "sourceWidth": src_w,
            "sourceHeight": src_h,
            "marginLeft": 0,
            "marginTop": 0,
            "marginRight": max(0, src_w - 1),
            "marginBottom": max(0, src_h - 1),
            "godotMargin": [0, 0, max(0, src_w - 1), max(0, src_h - 1)],
            "trimmed": (src_w > 1 or src_h > 1),
            "empty": True,
        }

    x0, y0, x1, y1 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    tw = max(1, x1 - x0)
    th = max(1, y1 - y0)
    crop = rgba.crop((x0, y0, x1, y1))
    m_left = x0
    m_top = y0
    m_right = max(0, src_w - x1)
    m_bottom = max(0, src_h - y1)
    extra_w = max(0, src_w - tw)
    extra_h = max(0, src_h - th)
    is_trimmed = bool(m_left > 0 or m_top > 0 or extra_w > 0 or extra_h > 0)
    return crop, {
        "trimX": m_left,
        "trimY": m_top,
        "trimW": tw,
        "trimH": th,
        "sourceWidth": src_w,
        "sourceHeight": src_h,
        "marginLeft": m_left,
        "marginTop": m_top,
        "marginRight": m_right,
        "marginBottom": m_bottom,
        # Godot 4 AtlasTexture.margin = Rect2(left, top, total_extra_w, total_extra_h)
        "godotMargin": [m_left, m_top, extra_w, extra_h],
        "trimmed": is_trimmed,
        "empty": False,
    }


def _rect_intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax >= bx + bw or ax + aw <= bx or ay >= by + bh or ay + ah <= by)


def _rect_contained_in(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax >= bx and ay >= by and (ax + aw) <= (bx + bw) and (ay + ah) <= (by + bh)


def _try_pack_maxrects_fixed_width(
    sorted_rects: list[tuple[int, int, int]],
    bin_w: int,
    bin_h_limit: int,
    padding: int,
) -> tuple[int, int, dict[int, tuple[int, int]]] | None:
    """Pack `(idx, w, h)` items into a bin of width `bin_w` using MaxRects Best-Short-Side-Fit."""
    pad = max(0, int(padding))
    inner_w = bin_w - pad
    inner_h = bin_h_limit - pad
    if inner_w <= 0 or inner_h <= 0:
        return None

    free_rects: list[tuple[int, int, int, int]] = [(pad, pad, inner_w, inner_h)]
    placements: dict[int, tuple[int, int]] = {}
    used_w = pad
    used_h = pad

    for idx, rw, rh in sorted_rects:
        need_w = rw + pad
        need_h = rh + pad
        best_score: tuple[int, int, int, int] | None = None
        best_pos: tuple[int, int] | None = None

        for fx, fy, fw, fh in free_rects:
            if need_w <= fw and need_h <= fh:
                leftover_h = abs(fw - need_w)
                leftover_v = abs(fh - need_h)
                short_side = min(leftover_h, leftover_v)
                long_side = max(leftover_h, leftover_v)
                # Prefer tighter fit, then lower y, then lower x for compact vertical height
                score = (short_side, long_side, fy, fx)
                if best_score is None or score < best_score:
                    best_score = score
                    best_pos = (fx, fy)

        if best_pos is None:
            return None

        px, py = best_pos
        placements[idx] = (px, py)
        used_w = max(used_w, px + rw + pad)
        used_h = max(used_h, py + rh + pad)

        placed = (px, py, need_w, need_h)
        new_free: list[tuple[int, int, int, int]] = []
        for fr in free_rects:
            if not _rect_intersects(fr, placed):
                new_free.append(fr)
                continue
            fx, fy, fw, fh = fr
            # Split horizontally / vertically around placed box
            if px > fx and px < fx + fw:
                new_free.append((fx, fy, px - fx, fh))
            if px + need_w < fx + fw:
                new_free.append((px + need_w, fy, (fx + fw) - (px + need_w), fh))
            if py > fy and py < fy + fh:
                new_free.append((fx, fy, fw, py - fy))
            if py + need_h < fy + fh:
                new_free.append((fx, py + need_h, fw, (fy + fh) - (py + need_h)))

        # Prune redundant free rectangles fully contained inside another free rectangle
        pruned: list[tuple[int, int, int, int]] = []
        for i, ra in enumerate(new_free):
            if ra[2] <= 0 or ra[3] <= 0:
                continue
            contained = False
            for j, rb in enumerate(new_free):
                if i != j and _rect_contained_in(ra, rb):
                    if ra == rb and i < j:
                        continue
                    contained = True
                    break
            if not contained:
                pruned.append(ra)
        free_rects = pruned

    return used_w, used_h, placements


def pack_rects_maxrects(
    rects: list[tuple[int, int, int]],
    *,
    padding: int = 2,
    max_width: int = 4096,
    max_height: int = 4096,
    power_of_two: bool = False,
) -> tuple[int, int, dict[int, tuple[int, int]]]:
    """Deterministically bin-pack `(idx, w, h)` rects with MaxRects-BSSF to minimize atlas area."""
    if not rects:
        return (1, 1, {})

    pad = max(0, int(padding))
    sorted_rects = sorted(rects, key=lambda r: (-max(r[1], r[2]), -(r[1] * r[2]), r[0]))
    max_item_w = max(r[1] for r in sorted_rects)
    max_item_h = max(r[2] for r in sorted_rects)
    sum_w = sum(r[1] + pad for r in sorted_rects) + pad
    total_area = sum((r[1] + pad) * (r[2] + pad) for r in sorted_rects)
    min_w = max_item_w + 2 * pad
    cap_w = max(min_w, int(max_width))
    cap_h = max(max_item_h + 2 * pad, int(max_height))
    h_limit = max(cap_h, max_item_h + 2 * pad, sum(r[2] + pad for r in sorted_rects) + pad, cap_w)

    candidates: set[int] = set()
    if power_of_two:
        w = _next_power_of_two(min_w)
        while w <= cap_w:
            candidates.add(w)
            w *= 2
        if not candidates:
            candidates.add(_next_power_of_two(min_w))
    else:
        ideal = max(min_w, int(math.ceil(math.sqrt(max(1, total_area) * 1.12))))
        for scale in (0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0):
            cand = min(cap_w, max(min_w, int(math.ceil(ideal * scale))))
            # Align to 4px boundary for GPU texture friendliness
            cand = ((cand + 3) // 4) * 4
            if cand >= min_w:
                candidates.add(cand)
        candidates.add(cap_w)
        candidates.add(min(cap_w, max(min_w, sum_w)))
        if len(sorted_rects) <= 3:
            candidates.add(min_w)

    best_result: tuple[int, int, dict[int, tuple[int, int]]] | None = None
    best_rank: tuple[int, int, float, int] | None = None

    for cand_w in sorted(candidates):
        res = _try_pack_maxrects_fixed_width(sorted_rects, cand_w, h_limit, pad)
        if res is None:
            continue
        used_w, used_h, placements = res
        if power_of_two:
            out_w = _next_power_of_two(used_w)
            out_h = _next_power_of_two(used_h)
        else:
            out_w = max(1, used_w)
            out_h = max(1, used_h)
        area = out_w * out_h
        aspect = max(out_w, out_h) / max(1.0, float(min(out_w, out_h)))
        height_tier = 0 if out_h <= cap_h else (1 if out_h <= 8192 else 2)
        eff_area = int(round(area * (1.0 + 0.08 * max(0.0, aspect - 2.0))))
        rank = (height_tier, eff_area, round(aspect, 3), out_h)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_result = (out_w, out_h, placements)

    if best_result is None:
        # Unconditional fallback: single row or column strip
        fallback_w = sum_w if not power_of_two else _next_power_of_two(sum_w)
        fallback_h = max_item_h + 2 * pad
        if power_of_two:
            fallback_h = _next_power_of_two(fallback_h)
        placements = {}
        cx = pad
        for idx, rw, _rh in sorted_rects:
            placements[idx] = (cx, pad)
            cx += rw + pad
        return fallback_w, fallback_h, placements

    return best_result


def pack_trimmed_atlas(
    frames: list[Image.Image],
    *,
    padding: int = 2,
    power_of_two: bool = False,
    alpha_threshold: int = 1,
    extrude: int = 0,
    max_width: int = 4096,
) -> tuple[Image.Image, dict[str, Any]]:
    """Trim transparent margins from every frame and bin-pack into a minimal-area RGBA atlas."""
    if not frames:
        raise ValueError("At least one frame is required to pack a trimmed atlas")

    ext = max(0, min(4, int(extrude)))
    pad = max(0, int(padding))
    eff_pad = pad + 2 * ext

    crops: list[Image.Image] = []
    trim_metas: list[dict[str, Any]] = []
    rects: list[tuple[int, int, int]] = []
    raw_pixel_area = 0

    for idx, fr in enumerate(frames):
        crop, tmeta = trim_rgba_frame(fr, alpha_threshold=alpha_threshold)
        crops.append(crop)
        trim_metas.append(tmeta)
        rects.append((idx, crop.width, crop.height))
        raw_pixel_area += int(tmeta["sourceWidth"]) * int(tmeta["sourceHeight"])

    # Compute naive uniform-grid baseline area for realistic VRAM savings comparison
    n_frames = len(frames)
    ref_w = max(int(m["sourceWidth"]) for m in trim_metas)
    ref_h = max(int(m["sourceHeight"]) for m in trim_metas)
    grid_cols = max(1, min(n_frames, int(math.ceil(math.sqrt(n_frames)))))
    grid_rows = max(1, math.ceil(n_frames / grid_cols))
    raw_grid_w = grid_cols * ref_w
    raw_grid_h = grid_rows * ref_h
    raw_grid_area = max(1, raw_grid_w * raw_grid_h)

    atlas_w, atlas_h, placements = pack_rects_maxrects(
        rects,
        padding=eff_pad,
        max_width=max_width,
        power_of_two=power_of_two,
    )

    atlas = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    frame_entries: list[dict[str, Any]] = []
    for idx, crop in enumerate(crops):
        px, py = placements[idx]
        if ext > 0:
            # Extrude 1..ext edge pixels around the crop for seamless bilinear edge protection
            top_row = crop.crop((0, 0, crop.width, 1))
            bot_row = crop.crop((0, crop.height - 1, crop.width, crop.height))
            for e in range(1, ext + 1):
                atlas.paste(top_row, (px, max(0, py - e)))
                atlas.paste(bot_row, (px, min(atlas_h - 1, py + crop.height - 1 + e)))
            left_col = crop.crop((0, 0, 1, crop.height))
            right_col = crop.crop((crop.width - 1, 0, crop.width, crop.height))
            for e in range(1, ext + 1):
                atlas.paste(left_col, (max(0, px - e), py))
                atlas.paste(right_col, (min(atlas_w - 1, px + crop.width - 1 + e), py))
        atlas.paste(crop, (px, py))

        tm = trim_metas[idx]
        frame_entries.append({
            "index": idx,
            "x": int(px),
            "y": int(py),
            "w": int(crop.width),
            "h": int(crop.height),
            "trimmed": bool(tm["trimmed"]),
            "trimX": int(tm["trimX"]),
            "trimY": int(tm["trimY"]),
            "trimW": int(tm["trimW"]),
            "trimH": int(tm["trimH"]),
            "sourceWidth": int(tm["sourceWidth"]),
            "sourceHeight": int(tm["sourceHeight"]),
            "marginLeft": int(tm["marginLeft"]),
            "marginTop": int(tm["marginTop"]),
            "marginRight": int(tm["marginRight"]),
            "marginBottom": int(tm["marginBottom"]),
            "godotMargin": list(tm["godotMargin"]),
            "empty": bool(tm["empty"]),
        })

    packed_area = max(1, atlas_w * atlas_h)
    savings_pct = round((1.0 - (packed_area / float(raw_grid_area))) * 100.0, 1)
    info = {
        "atlasWidth": int(atlas_w),
        "atlasHeight": int(atlas_h),
        "trimmed": True,
        "packingAlgorithm": "maxrects_bssf",
        "padding": pad,
        "extrude": ext,
        "powerOfTwo": bool(power_of_two),
        "rawGridWidth": int(raw_grid_w),
        "rawGridHeight": int(raw_grid_h),
        "rawPixelArea": int(raw_pixel_area),
        "rawGridArea": int(raw_grid_area),
        "packedPixelArea": int(packed_area),
        "vramSavingsPct": savings_pct,
        "areaRatio": round(packed_area / float(raw_grid_area), 4),
        "frames": frame_entries,
    }
    return atlas, info


def reconstruct_trimmed_frame(
    atlas: Image.Image,
    frame_meta: dict[str, Any],
) -> Image.Image:
    """Reconstruct a full original-size frame from a trimmed atlas using Godot 4 AtlasTexture margin semantics."""
    rx = int(frame_meta.get("x", 0))
    ry = int(frame_meta.get("y", 0))
    rw = int(frame_meta.get("w", 1))
    rh = int(frame_meta.get("h", 1))
    gm = frame_meta.get("godotMargin")
    if isinstance(gm, (list, tuple)) and len(gm) == 4:
        mx, my, mw, mh = int(gm[0]), int(gm[1]), int(gm[2]), int(gm[3])
    else:
        mx = int(frame_meta.get("trimX", 0))
        my = int(frame_meta.get("trimY", 0))
        src_w = int(frame_meta.get("sourceWidth", rw))
        src_h = int(frame_meta.get("sourceHeight", rh))
        mw = max(0, src_w - rw)
        mh = max(0, src_h - rh)
    out_w = rw + mw
    out_h = rh + mh
    canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    crop = atlas.convert("RGBA").crop((rx, ry, rx + rw, ry + rh))
    canvas.paste(crop, (mx, my))
    return canvas


def repack_spritesheet_to_trimmed_atlas(
    sheet_path: Path,
    anim_json: dict[str, Any],
    out_sheet_path: Path,
    *,
    padding: int = 2,
    power_of_two: bool = False,
    alpha_threshold: int = 1,
    extrude: int = 0,
) -> tuple[dict[str, Any], tuple[int, int]]:
    """Convert an existing uniform-grid or pre-packed spritesheet into a trimmed bin-packed RGBA atlas."""
    with Image.open(sheet_path) as raw_im:
        sheet_rgba = raw_im.convert("RGBA")

    frames_in = anim_json.get("frames") or []
    if not frames_in:
        raise ValueError(f"Animation metadata has no frames to repack: {sheet_path}")

    cw_fallback = int(anim_json.get("cellWidth") or 256)
    ch_fallback = int(anim_json.get("cellHeight") or 256)
    extracted: list[Image.Image] = []
    for fr in frames_in:
        if fr.get("trimmed") and (fr.get("godotMargin") or fr.get("sourceWidth")):
            extracted.append(reconstruct_trimmed_frame(sheet_rgba, fr))
        else:
            x = int(fr.get("x", 0))
            y = int(fr.get("y", 0))
            w = int(fr.get("w", cw_fallback))
            h = int(fr.get("h", ch_fallback))
            extracted.append(sheet_rgba.crop((x, y, x + w, y + h)))

    atlas_im, pack_info = pack_trimmed_atlas(
        extracted,
        padding=padding,
        power_of_two=power_of_two,
        alpha_threshold=alpha_threshold,
        extrude=extrude,
    )
    out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    atlas_im.save(out_sheet_path, "PNG")

    # Preserve per-frame duration / custom fields from source metadata
    merged_frames: list[dict[str, Any]] = []
    for src_fr, new_fr in zip(frames_in, pack_info["frames"]):
        merged = dict(new_fr)
        for key in (
            "duration",
            "duration_ms",
            "durationMs",
            "durationTicks",
            "duration_ticks",
            "tickStart",
            "tickEnd",
            "phase",
            "anchor",
            "sourceFrame",
            "sourceIndex",
            "frameFile",
            "boundaryOpaquePixels",
            "pixelHash",
        ):
            if src_fr.get(key) is not None:
                merged[key] = src_fr[key]
        merged_frames.append(merged)

    updated = {
        **anim_json,
        "spriteSheet": out_sheet_path.name,
        "trimmedAtlas": True,
        "atlasWidth": pack_info["atlasWidth"],
        "atlasHeight": pack_info["atlasHeight"],
        "atlasPacking": {
            "algorithm": pack_info["packingAlgorithm"],
            "padding": pack_info["padding"],
            "extrude": pack_info["extrude"],
            "powerOfTwo": pack_info["powerOfTwo"],
            "rawGridWidth": pack_info["rawGridWidth"],
            "rawGridHeight": pack_info["rawGridHeight"],
            "vramSavingsPct": pack_info["vramSavingsPct"],
            "areaRatio": pack_info["areaRatio"],
        },
        "frames": merged_frames,
    }
    return updated, (pack_info["atlasWidth"], pack_info["atlasHeight"])
