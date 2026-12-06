"""Open-ended 2/4/8-Direction Character Turnaround & Multi-Action Animation Studio core."""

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

try:
    from studio_runtime import character_identity, export_formats, pixel_editor
except ImportError:
    import character_identity  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]
    import pixel_editor  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
ALLOWED_DIRECTION_MODES = {"2dir", "4dir", "8dir"}
DIRECTION_SETS: dict[str, tuple[str, ...]] = {
    "2dir": ("e", "w"),
    "4dir": ("s", "e", "n", "w"),
    "8dir": ("s", "se", "e", "ne", "n", "nw", "w", "sw"),
}
MIRROR_SOURCE: dict[str, str] = {"w": "e", "nw": "ne", "sw": "se"}
ALLOWED_ACTIONS = ("idle", "walk", "run", "attack", "hurt", "jump")
TRANSITION_ACTIONS = ("walk_to_idle", "run_to_idle", "attack_to_idle", "hurt_to_idle", "jump_to_idle")
ALLOWED_ANIM_MODES = {"gpu_wan", "fast_procedural"}
VALID_REVIEW_STATES = {"pending", "approved", "rejected"}
VALID_RECOMMEND_STATES = {"approve", "reject", "needs_review"}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def _save_png_atomic(im: Image.Image, path: Path) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_save_png(im, path)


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


def sanitize_slug(name: str, fallback: str = "dir_character") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return cleaned[:56] if cleaned else fallback


def safe_dir_kit_dir(dir_root: Path, kit_id: str) -> Path:
    kid = validate_safe_id(kit_id, "kit_id")
    root = dir_root.resolve()
    target = (root / kid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid directional character kit directory path")
    return target


def safe_dir_kit_asset_path(dir_root: Path, kit_id: str, relpath: str) -> Path:
    kdir = safe_dir_kit_dir(dir_root, kit_id)
    cleaned = str(relpath or "").replace("\\", "/").lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid asset path: {relpath!r}")
    target = (kdir / cleaned).resolve()
    target.relative_to(kdir)
    return target


# --- Turnaround Prompts & Mirroring ---

_DIR_DESCRIPTIONS: dict[str, str] = {
    "s": "orthographic 2D game sprite camera at 0 degrees strictly straight front-on view facing directly forward toward viewer (south), symmetrical square shoulders and chest facing camera, head and torso centered looking straight ahead, strictly facing straight at camera, NOT three-quarter view, NOT turned sideways, both boots pointing straight forward",
    "se": "orthographic 2D game sprite camera at 45 degrees front-right three-quarter view facing diagonally down-right (south-east), clearly rotated midway between front and side showing chest and right flank",
    "e": "orthographic 2D game sprite camera at 90 degrees strict lateral right-facing side profile (east), body and head turned completely sideways facing strictly right, near limb stepping ahead of far limb, back/cape/tail toward left edge",
    "ne": "orthographic 2D game sprite camera at 135 degrees rear three-quarter view facing diagonally away toward upper-right (north-east), showing three-quarter back, dorsal armor/cape/wings and right side",
    "n": "orthographic 2D game sprite camera at 180 degrees strict full rear view facing directly away from viewer (north), showing symmetrical full back, dorsal cloak/hood/cape/wings/spine strictly matching image1 garment and metal colors cleanly with face hidden, NEVER inventing new armor colors, mismatched shoulder pads, or extra weapons",
    "nw": "orthographic 2D game sprite camera at 135 degrees rear three-quarter view facing diagonally away toward upper-left (north-west), showing back and left side cleanly",
    "w": "orthographic 2D game sprite camera at 90 degrees strict lateral left-facing side profile (west), body and head turned completely sideways facing strictly left",
    "sw": "orthographic 2D game sprite camera at 45 degrees front-left three-quarter view facing diagonally down-left (south-west), showing front and left flank cleanly",
}


_FLYING_KEYWORDS = ("wing", "wings", "winged", "flying", "avian", "owl", "bird", "hawk", "bat", "griffin", "hover")
_QUADRUPED_KEYWORDS = ("quadruped", "four-legged", "four hooves", "hooves", "boar", "wolf", "hound", "horse", "deer", "bear", "feline", "canine")


def infer_body_archetype(identity: dict[str, Any] | None) -> str:
    """Infer 'flying', 'quadruped', or 'humanoid' from character identity metadata."""
    if not isinstance(identity, dict):
        return "humanoid"
    parts = [
        str(identity.get("species_archetype") or ""),
        str(identity.get("display_name") or ""),
        " ".join(str(x) for x in (identity.get("anatomy_traits") or [])),
    ]
    blob = " ".join(parts).lower()
    if any(re.search(rf"\b{re.escape(kw)}\b", blob) for kw in _FLYING_KEYWORDS):
        return "flying"
    if any(re.search(rf"\b{re.escape(kw)}\b", blob) for kw in _QUADRUPED_KEYWORDS):
        return "quadruped"
    return "humanoid"


def build_directional_turnaround_prompts(
    identity: dict[str, Any] | None,
    directions: list[str] | tuple[str, ...],
) -> tuple[dict[str, str], str]:
    """Build genre-agnostic turnaround prompts locking identity across requested compass directions."""
    if identity:
        lock_text, neg_text = character_identity._identity_lock_clauses(identity)
    else:
        lock_text = "strictly preserve exact anatomy, proportions, gear, markings, colors, and silhouette from image1"
        neg_text = character_identity.DEFAULT_MATTE_NEGATIVES

    asym_gear = character_identity.detect_asymmetric_equipment(identity)
    prompts: dict[str, str] = {}
    for d in directions:
        desc = _DIR_DESCRIPTIONS.get(d)
        if not desc:
            continue
        hand_lock = (
            ", preserve exact left/right handedness without mirroring held weapon or shield across hands"
            if (asym_gear and d in ("w", "nw", "sw"))
            else ""
        )
        prompts[d] = (
            f"{desc}, {lock_text}{hand_lock}, "
            "full body centered with generous margin on uniform solid #1B1E24 dark neutral matte background, "
            "zero ground plane, zero cast shadow, zero text"
        )
    return prompts, neg_text


def compute_unique_directions(
    directions: tuple[str, ...],
    *,
    auto_mirror: bool = True,
    reuse_hero_for_dir: bool = True,
    hero_facing: str = "e",
) -> tuple[list[str], dict[str, str]]:
    """Return (directions_needing_gpu_generation, mirror_map) avoiding redundant opposite-side synthesis."""
    hf = str(hero_facing or "e").strip().lower()
    dir_set = set(directions)
    mirror_map: dict[str, str] = {}
    if auto_mirror:
        for d in directions:
            src = MIRROR_SOURCE.get(d)
            if src and src in dir_set:
                mirror_map[d] = src
            elif d in MIRROR_SOURCE.values():
                # Support reverse mirror if hero faces left ("w", etc.)
                inv = next((k for k, v in MIRROR_SOURCE.items() if v == d), None)
                if inv and inv == hf and inv in dir_set:
                    mirror_map[d] = inv

    # Never mirror hero_facing onto itself; prefer keeping hero_facing as source if present
    to_generate: list[str] = []
    for d in directions:
        if d in mirror_map:
            continue
        if reuse_hero_for_dir and d == hf:
            continue
        to_generate.append(d)
    return to_generate, mirror_map


def auto_mirror_targets_for(kit: dict[str, Any], direction: str) -> list[str]:
    """Return all kit directions that auto-mirror from `direction` when auto_mirror is enabled."""
    if not isinstance(kit, dict) or not bool(kit.get("auto_mirror", False)):
        return []
    dirs = tuple(kit.get("directions_list") or ())
    if not dirs:
        dirs = tuple(d.get("direction", "") for d in (kit.get("directions") or []) if d.get("direction"))
    _, mirror_map = compute_unique_directions(
        dirs,
        auto_mirror=True,
        reuse_hero_for_dir=bool(kit.get("reuse_hero_for_dir", True)),
        hero_facing=str(kit.get("hero_facing") or "e"),
    )
    src = str(direction or "").strip().lower()
    return [d for d in dirs if mirror_map.get(d) == src]


def propagate_auto_mirror_direction(
    kdir: Path,
    kit: dict[str, Any],
    src_dir: str,
    edited_im: Image.Image,
) -> list[str]:
    """Flip an edited directional pose horizontally onto any auto-mirrored twin directions."""
    targets = auto_mirror_targets_for(kit, src_dir)
    if not targets:
        return []
    mirrored: list[str] = []
    flipped = mirror_sprite_horizontal(edited_im)
    for dst_dir in targets:
        drec = next((d for d in (kit.get("directions") or []) if d.get("direction") == dst_dir), None)
        if not drec or not drec.get("file"):
            continue
        _save_png_atomic(flipped, kdir / str(drec["file"]))
        drec["width"] = flipped.width
        drec["height"] = flipped.height
        drec["source_kind"] = f"mirrored_{src_dir}"
        mirrored.append(dst_dir)
    return mirrored


def propagate_auto_mirror_clip(
    kdir: Path,
    kit: dict[str, Any],
    src_clip_name: str,
    frames: list[Image.Image],
    *,
    fps: int,
    loop: bool,
    seq_meta: dict[str, Any],
    pack_fn: Any,
    cols_limit: int = 4,
    gif_bg: tuple[int, int, int] = (27, 30, 36),
) -> list[str]:
    """Flip an edited directional clip's frames horizontally onto any auto-mirrored twin clips."""
    src_rec = next((c for c in (kit.get("clips") or []) if c.get("clip_name") == src_clip_name), None)
    if not src_rec:
        return []
    src_action = str(src_rec.get("action") or "")
    src_dir = str(src_rec.get("direction") or "")
    targets = auto_mirror_targets_for(kit, src_dir)
    if not targets or not frames:
        return []

    mirrored_frames = [mirror_sprite_horizontal(fr) for fr in frames]
    mirrored_clips: list[str] = []
    for dst_dir in targets:
        dst_rec = next(
            (c for c in (kit.get("clips") or []) if c.get("action") == src_action and c.get("direction") == dst_dir),
            None,
        )
        if not dst_rec or not dst_rec.get("sheet_file"):
            continue
        sheet, gif_frames, cols, rows, fmeta = pack_fn(
            mirrored_frames,
            fps=int(fps),
            loop=bool(loop),
            cols_limit=cols_limit,
            gif_bg=gif_bg,
        )
        sheet_rel = str(dst_rec["sheet_file"])
        _save_png_atomic(sheet, kdir / sheet_rel)
        gif_rel = str(dst_rec.get("gif_file") or f"assets/animations/{dst_rec['clip_name']}_preview.gif")
        gif_frames[0].save(
            kdir / gif_rel,
            save_all=True,
            append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
            duration=max(30, int(round(1000.0 / max(1, int(fps))))),
            loop=0 if loop else 1,
        )
        json_rel = str(dst_rec.get("anim_json_file") or f"assets/animations/{dst_rec['clip_name']}_animation.json")
        new_meta = {
            **seq_meta,
            "name": str(dst_rec["clip_name"]),
            "spriteSheet": Path(sheet_rel).name,
            "previewGif": Path(gif_rel).name,
            "columns": cols,
            "rows": rows,
            "frameCount": len(mirrored_frames),
            "fps": int(fps),
            "loop": bool(loop),
            "frames": fmeta,
        }
        _write_json_atomic(kdir / json_rel, new_meta)
        dst_rec["frame_count"] = len(mirrored_frames)
        dst_rec["fps"] = int(fps)
        dst_rec["loop"] = bool(loop)
        dst_rec["source_kind"] = f"mirrored_{src_dir}"
        mirrored_clips.append(str(dst_rec["clip_name"]))
    return mirrored_clips


def measure_core_body_box(im: Image.Image) -> dict[str, int]:
    """Measure tight crop dimensions and core torso height/width (excluding thin protruding weapons/tails)."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    ys, xs = np.where(arr[:, :, 3] > 20)
    if ys.size == 0 or xs.size == 0:
        return {"crop_w": 0, "crop_h": 0, "core_h": 0, "core_w": 0, "y0": 0, "y1": 0}
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    fg = arr[y0:y1, x0:x1, 3] > 20
    crop_w = int(x1 - x0)
    crop_h = int(y1 - y0)
    core_h = crop_h
    core_w = crop_w
    if fg.any():
        col_h = fg.sum(axis=0)
        core_cols = col_h >= max(1.0, float(col_h.max()) * 0.35)
        if int(core_cols.sum()) >= 2:
            c_ys = np.where(fg[:, core_cols])[0]
            core_idx = np.where(core_cols)[0]
            if c_ys.size > 0:
                core_h = max(1, int(c_ys.max() - c_ys.min() + 1))
                core_w = max(1, int(core_idx.max() - core_idx.min() + 1))
    return {"crop_w": crop_w, "crop_h": crop_h, "core_h": core_h, "core_w": core_w, "y0": y0, "y1": y1}


def normalize_direction_sprite(
    src_im: Image.Image,
    target_size: int = 256,
    *,
    target_height_ratio: float = 0.78,
    bottom_margin_ratio: float = 0.08,
    pixel_crisp: bool = False,
    normalize_core_scale: bool = True,
    target_core_height_px: float | None = None,
    max_width_ratio: float | None = None,
) -> Image.Image:
    """Crop RGBA to foreground bbox and normalize all directions to a uniform bottom-anchored core torso scale."""
    rgba = src_im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    ys, xs = np.where(arr[:, :, 3] > 20)
    if ys.size == 0 or xs.size == 0:
        return Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop = rgba.crop((x0, y0, x1, y1))
    c_arr = arr[y0:y1, x0:x1]

    core_h = crop.height
    foot_in_crop = crop.height - 1
    fg = c_arr[:, :, 3] > 20
    if fg.any():
        col_h = fg.sum(axis=0)
        core_cols = col_h >= max(1.0, float(col_h.max()) * 0.35)
        if int(core_cols.sum()) >= 2:
            c_ys = np.where(fg[:, core_cols])[0]
            if c_ys.size > 0:
                if normalize_core_scale or target_core_height_px is not None:
                    core_h = max(1, int(c_ys.max() - c_ys.min() + 1))
                foot_in_crop = min(int(c_ys.max()), int(np.percentile(c_ys, 98.5)))
        else:
            ys_f = np.where(fg)[0]
            if ys_f.size > 0:
                foot_in_crop = int(np.percentile(ys_f, 98.5))

    if target_core_height_px is not None:
        max_h = max(16.0, float(target_core_height_px))
        eff_w_ratio = float(max_width_ratio) if max_width_ratio is not None else 0.94
    else:
        max_h = float(max(16, int(round(target_size * target_height_ratio))))
        if max_width_ratio is not None:
            eff_w_ratio = float(max_width_ratio)
        else:
            eff_w_ratio = 0.94 if crop.width > crop.height * 1.25 else 0.86

    max_h_hard = max(max_h, float(round(target_size * 0.90)))
    max_w = max(16.0, float(target_size) * eff_w_ratio)
    scale = min(
        max_h / float(max(1, core_h)),
        max_w / float(max(1, crop.width)),
        max_h_hard / float(max(1, crop.height)),
    )
    nw = max(1, int(round(crop.width * scale)))
    nh = max(1, int(round(crop.height * scale)))
    if pixel_crisp:
        resized = crop.resize((nw, nh), Image.Resampling.NEAREST)
    else:
        try:
            from studio_runtime.birefnet_cutout import resize_premultiplied_rgba  # noqa: PLC0415
        except ImportError:
            from birefnet_cutout import resize_premultiplied_rgba  # type: ignore[no-redef]
        rs_rgb, rs_a = resize_premultiplied_rgba(c_arr[:, :, :3], c_arr[:, :, 3], (nw, nh))
        resized = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    ox = (target_size - nw) // 2
    bottom_margin = int(round(target_size * bottom_margin_ratio))
    foot_px = int(round((foot_in_crop + 1) * scale))
    oy = max(0, min(target_size - nh, target_size - bottom_margin - foot_px))
    canvas.alpha_composite(resized, (ox, oy))
    return canvas


def normalize_direction_set(
    dir_images: dict[str, Image.Image],
    target_size: int = 256,
    *,
    target_height_ratio: float = 0.78,
    bottom_margin_ratio: float = 0.08,
    pixel_crisp: bool = False,
) -> tuple[dict[str, Image.Image], dict[str, Any]]:
    """Normalize a dictionary of directional sprites to one uniform world-space core torso height."""
    max_w = float(target_size) * 0.94
    max_h_hard = float(target_size) * 0.90
    baseline = float(target_size) * float(target_height_ratio)
    non_outlier_cands: list[float] = []
    all_cands: list[float] = []
    for im in dir_images.values():
        m = measure_core_body_box(im)
        if m["crop_w"] > 0 and m["crop_h"] > 0 and m["core_h"] > 0:
            cand = min(
                max_w * float(m["core_h"]) / float(m["crop_w"]),
                max_h_hard * float(m["core_h"]) / float(m["crop_h"]),
            )
            all_cands.append(cand)
            is_thin_horizontal_weapon = (
                m["crop_w"] > m["crop_h"] * 1.35
                and m.get("core_w", m["crop_w"]) < m["crop_w"] * 0.65
            )
            if not is_thin_horizontal_weapon:
                non_outlier_cands.append(cand)
    pool = non_outlier_cands if non_outlier_cands else all_cands
    common_core_h = max(16.0, min([baseline, *pool]))
    normalized = {
        d: normalize_direction_sprite(
            im,
            target_size,
            bottom_margin_ratio=bottom_margin_ratio,
            pixel_crisp=pixel_crisp,
            target_core_height_px=common_core_h,
            max_width_ratio=0.94,
        )
        for d, im in dir_images.items()
    }
    foot_y = int(target_size - round(target_size * bottom_margin_ratio))
    return normalized, {"common_core_h": round(common_core_h, 2), "foot_y": foot_y}


def mirror_sprite_horizontal(im: Image.Image) -> Image.Image:
    """Return horizontally flipped RGBA sprite preserving exact dimensions and bottom anchor."""
    return im.convert("RGBA").transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def mirror_sprite_with_normal(
    im: Image.Image,
    normal_im: Image.Image | None = None,
) -> tuple[Image.Image, Image.Image | None]:
    """Horizontally flip an RGBA sprite and compensate tangent X (R=255-R) on any paired normal map."""
    flipped_rgb = mirror_sprite_horizontal(im)
    if normal_im is None:
        return flipped_rgb, None
    try:
        from studio_runtime import material_maps as _mm
    except ImportError:
        import material_maps as _mm  # type: ignore[no-redef]
    return flipped_rgb, _mm.flip_normal_map_horizontal(normal_im)


def mirror_spritesheet_horizontal(sheet_im: Image.Image, anim_json: dict[str, Any]) -> Image.Image:
    """Flip each animation frame cell horizontally in-place so frame sequence order is preserved."""
    src = sheet_im.convert("RGBA")
    out = Image.new("RGBA", src.size, (0, 0, 0, 0))
    for fr in anim_json.get("frames") or []:
        x = int(fr["x"])
        y = int(fr["y"])
        w = int(fr["w"])
        h = int(fr["h"])
        cell = src.crop((x, y, x + w, y + h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        out.paste(cell, (x, y))
    return out


def build_turnaround_sheet(
    dir_images: dict[str, Image.Image],
    directions: tuple[str, ...],
    cell_size: int = 256,
) -> Image.Image:
    """Pack all normalized directional sprites into one aligned horizontal turnaround contact strip."""
    strip = Image.new("RGBA", (max(1, len(directions)) * cell_size, cell_size), (0, 0, 0, 0))
    for idx, d in enumerate(directions):
        im = dir_images.get(d)
        if im is None:
            continue
        cell = im.convert("RGBA").resize((cell_size, cell_size), Image.Resampling.LANCZOS)
        strip.alpha_composite(cell, (idx * cell_size, 0))
    return strip


def _action_motion_transform(action: str, direction: str, t: float, cell_size: int) -> tuple[float, float, float, float, float]:
    """Return (dx, dy, scale_x, scale_y, angle_deg) using multi-phase kinematic directional curves."""
    facing_x = -1.0 if direction in ("w", "nw", "sw") else (1.0 if direction in ("e", "se", "ne") else 0.0)
    facing_y = 0.35 if direction in ("s", "se", "sw") else (-0.35 if direction in ("n", "ne", "nw") else 0.0)
    lean_sign = facing_x if abs(facing_x) > 0.1 else 0.35
    if action == "walk":
        ph = 2.0 * math.pi * t
        # Double-bounce vertical pelvis arc: lowest on down/passing, highest at push-off
        bob = -abs(math.sin(ph)) * cell_size * 0.055 + math.sin(2.0 * ph) * cell_size * 0.012
        sway = math.sin(ph) * facing_x * cell_size * 0.048
        tilt = math.sin(ph) * (6.0 if facing_x >= 0 else -6.0) + 2.5 * lean_sign
        sx = 1.0 + 0.03 * math.cos(2.0 * ph)
        sy = 1.0 - 0.04 * math.sin(2.0 * ph)
        return sway, bob + math.sin(ph) * facing_y * 4.0, sx, sy, tilt
    if action == "run":
        ph = 2.0 * math.pi * t
        bob = -abs(math.sin(ph)) * cell_size * 0.082
        sway = math.sin(ph) * facing_x * cell_size * 0.068
        tilt = 10.0 * lean_sign + math.sin(ph) * (7.5 if facing_x >= 0 else -7.5)
        sx = 1.0 + 0.045 * math.cos(2.0 * ph)
        sy = 1.0 - 0.05 * math.sin(2.0 * ph)
        return sway, bob + math.sin(ph) * facing_y * 5.0, sx, sy, tilt
    if action == "attack":
        # Anticipation -> Explosive Snap Strike -> Follow-Through Overshoot -> Recovery
        if t < 0.24:
            p = t / 0.24
            ease = p * p
            return -lean_sign * cell_size * 0.075 * ease, cell_size * 0.028 * ease, 1.05 * ease + (1.0 - ease), 0.93 * ease + (1.0 - ease), -lean_sign * 10.5 * ease
        if t < 0.48:
            p = (t - 0.24) / 0.24
            snap = min(1.0, p ** 0.52)
            return lean_sign * cell_size * 0.16 * snap, -cell_size * 0.045 * math.sin(p * math.pi) + facing_y * 10.0 * snap, 1.08, 0.94, lean_sign * 14.5 * snap
        if t < 0.72:
            p = (t - 0.48) / 0.24
            return lean_sign * cell_size * (0.16 + 0.02 * math.sin(p * math.pi)), facing_y * 8.0 * (1.0 - 0.3 * p), 1.04, 0.97, lean_sign * (14.5 + 3.0 * math.sin(p * math.pi))
        p = (t - 0.72) / 0.28
        sm = p * p * (3.0 - 2.0 * p)
        return lean_sign * cell_size * 0.16 * (1.0 - sm), 0.0, 1.0, 1.0, lean_sign * 14.5 * (1.0 - sm)
    if action == "hurt":
        if t < 0.28:
            s = (t / 0.28) ** 0.6
        else:
            p = (t - 0.28) / 0.72
            s = max(0.0, 1.0 - (p * p * (3.0 - 2.0 * p)))
        return -lean_sign * cell_size * 0.09 * s, -cell_size * 0.03 * s, 1.0 - 0.06 * s, 1.0 + 0.05 * s, -lean_sign * 15.0 * s
    if action == "jump":
        if t < 0.18:
            p = t / 0.18
            return 0.0, cell_size * 0.045 * p, 1.0 + 0.08 * p, 1.0 - 0.09 * p, lean_sign * 5.0 * p
        if t < 0.84:
            p = (t - 0.18) / 0.66
            arc = math.sin(math.pi * p)
            return facing_x * cell_size * 0.05 * arc, -cell_size * 0.16 * arc, 1.0 - 0.05 * arc, 1.0 + 0.07 * arc, -lean_sign * 3.0 * arc
        p = (t - 0.84) / 0.16
        sq = math.sin(math.pi * p)
        return 0.0, cell_size * 0.03 * sq, 1.0 + 0.06 * sq, 1.0 - 0.06 * sq, 0.0
    if "_to_" in action:
        src = action.split("_to_", 1)[0]
        src_dx, src_dy, src_sx, src_sy, src_ang = _action_motion_transform(src, direction, 1.0, cell_size)
        dst_dx, dst_dy, dst_sx, dst_sy, dst_ang = _action_motion_transform("idle", direction, 0.0, cell_size)
        w = t * t * (3.0 - 2.0 * t)
        return (
            src_dx + (dst_dx - src_dx) * w,
            src_dy + (dst_dy - src_dy) * w,
            src_sx + (dst_sx - src_sx) * w,
            src_sy + (dst_sy - src_sy) * w,
            src_ang + (dst_ang - src_ang) * w,
        )
    # idle breathing
    ph = 2.0 * math.pi * t
    return 0.0, -math.sin(ph) * cell_size * 0.02, 1.0 + 0.025 * math.sin(ph), 1.0 - 0.025 * math.sin(ph), 0.0


def synthesize_procedural_directional_clip(
    dir_im: Image.Image,
    anim_dir: Path,
    *,
    clip_name: str,
    action: str,
    direction: str,
    frame_count: int = 8,
    cell_size: int = 256,
    fps: int = 12,
    pixel_crisp: bool = False,
) -> dict[str, Any]:
    """Synthesize bottom-anchored kinematic frames, spritesheet PNG, GIF preview & animation.json for one clip."""
    anim_dir.mkdir(parents=True, exist_ok=True)
    loop = action in ("idle", "walk", "run")
    cols = 4 if frame_count >= 4 else frame_count
    rows = int(math.ceil(frame_count / float(cols)))
    resample = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.BICUBIC
    base = dir_im.convert("RGBA").resize((cell_size, cell_size), resample)

    sheet = Image.new("RGBA", (cols * cell_size, rows * cell_size), (0, 0, 0, 0))
    frames_meta: list[dict[str, Any]] = []
    gif_frames: list[Image.Image] = []

    for i in range(frame_count):
        t = i / float(frame_count) if loop else (i / max(1.0, float(frame_count - 1)))
        dx, dy, sx, sy, ang = _action_motion_transform(action, direction, t, cell_size)
        nw = max(16, int(round(cell_size * sx)))
        nh = max(16, int(round(cell_size * sy)))
        scaled = base.resize((nw, nh), resample)
        if abs(ang) > 0.05:
            rotated = scaled.rotate(-ang, resample=resample, expand=False)
        else:
            rotated = scaled
        frame_im = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
        px = int(round((cell_size - nw) * 0.5 + dx))
        py = int(round((cell_size - nh) + dy))
        frame_im.alpha_composite(rotated, (px, py))

        c = i % cols
        r = i // cols
        sheet.alpha_composite(frame_im, (c * cell_size, r * cell_size))
        frames_meta.append({"index": i, "x": c * cell_size, "y": r * cell_size, "w": cell_size, "h": cell_size})

        bg = Image.new("RGBA", (cell_size, cell_size), (27, 30, 36, 255))
        bg.alpha_composite(frame_im)
        gif_frames.append(bg.convert("P", palette=Image.Palette.ADAPTIVE))

    sheet_name = f"{clip_name}_sheet.png"
    gif_name = f"{clip_name}_preview.gif"
    json_name = f"{clip_name}_animation.json"
    sheet.save(anim_dir / sheet_name, "PNG")
    gif_frames[0].save(
        anim_dir / gif_name,
        save_all=True,
        append_images=gif_frames[1:],
        duration=max(30, int(round(1000.0 / max(1, int(fps))))),
        loop=0 if loop else 1,
    )
    anim_meta = {
        "formatVersion": 1,
        "name": clip_name,
        "spriteSheet": sheet_name,
        "previewGif": gif_name,
        "cellWidth": cell_size,
        "cellHeight": cell_size,
        "columns": cols,
        "rows": rows,
        "frameCount": frame_count,
        "fps": int(fps),
        "loop": loop,
        "anchor": "bottom-center",
        "frames": frames_meta,
    }
    _write_json_atomic(anim_dir / json_name, anim_meta)
    return {
        "clip_name": clip_name,
        "action": action,
        "direction": direction,
        "sheet_file": f"assets/animations/{sheet_name}",
        "gif_file": f"assets/animations/{gif_name}",
        "anim_json_file": f"assets/animations/{json_name}",
        "frame_count": frame_count,
        "fps": int(fps),
        "loop": loop,
        "cell_width": cell_size,
        "cell_height": cell_size,
    }


def _render_procedural_hero(prompt_hint: str, size: int = 256, *, pixel_crisp: bool = False) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = size // 2
    # Torso + pauldrons + crest + right-facing visor/weapon cue so direction mirroring is visually distinct
    d.rounded_rectangle((cx - size // 6, size // 3, cx + size // 6, size - size // 6), radius=14, fill=(76, 132, 92, 255), outline=(28, 46, 36, 255), width=3)
    d.ellipse((cx - size // 7, size // 6, cx + size // 7, size // 6 + size // 4), fill=(112, 168, 120, 255), outline=(28, 46, 36, 255), width=3)
    d.polygon([(cx + size // 10, size // 4), (cx + size // 3, size // 2), (cx + size // 8, size - size // 4)], fill=(214, 176, 86, 255), outline=(64, 48, 22, 255))
    if pixel_crisp:
        im = im.resize((64, 64), Image.Resampling.NEAREST).resize((size, size), Image.Resampling.NEAREST)
    return im


# --- Cross-Direction Consistency QA ---

def measure_direction_pair_similarity(path_a: Path, path_b: Path, *, flip_b: bool = False) -> dict[str, float]:
    """Compute aligned foreground mask IoU and RGB MAD (0..255) between two direction sprites."""
    with Image.open(path_a) as ia, Image.open(path_b) as ib:
        im_b = ib.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip_b else ib
        arr_a = np.asarray(ia.convert("RGBA").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32)
        arr_b = np.asarray(im_b.convert("RGBA").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32)
    fg_a = arr_a[:, :, 3] > 24.0
    fg_b = arr_b[:, :, 3] > 24.0
    union = fg_a | fg_b
    u_sum = int(union.sum())
    if u_sum == 0:
        return {"mask_iou": 0.0, "rgb_mad": 255.0}
    inter = int((fg_a & fg_b).sum())
    mask_iou = round(float(inter) / float(u_sum), 4)
    rgb_mad = round(float(np.abs(arr_a[:, :, :3] - arr_b[:, :, :3])[union].mean()), 2)
    return {"mask_iou": mask_iou, "rgb_mad": rgb_mad}


def measure_head_region_similarity(path_a: Path, path_b: Path, *, top_frac: float = 0.35) -> dict[str, float]:
    """Measure foreground mask IoU and RGB MAD in the upper head band to detect front/back face duplication."""
    with Image.open(path_a) as ia, Image.open(path_b) as ib:
        arr_a = np.asarray(ia.convert("RGBA").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32)
        arr_b = np.asarray(ib.convert("RGBA").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32)
    fg_u = (arr_a[:, :, 3] > 24.0) | (arr_b[:, :, 3] > 24.0)
    ys = np.where(fg_u)[0]
    if ys.size == 0:
        return {"mask_iou": 0.0, "rgb_mad": 255.0}
    y0 = int(ys.min())
    y1 = int(ys.max())
    band_end = min(128, y0 + max(8, int(round((y1 - y0 + 1) * float(top_frac)))))
    sub_a = arr_a[y0:band_end]
    sub_b = arr_b[y0:band_end]
    fg_a = sub_a[:, :, 3] > 24.0
    fg_b = sub_b[:, :, 3] > 24.0
    union = fg_a | fg_b
    u_sum = int(union.sum())
    if u_sum == 0:
        return {"mask_iou": 0.0, "rgb_mad": 255.0}
    inter = int((fg_a & fg_b).sum())
    return {
        "mask_iou": round(float(inter) / float(u_sum), 4),
        "rgb_mad": round(float(np.abs(sub_a[:, :, :3] - sub_b[:, :, :3])[union].mean()), 2),
    }


def run_directional_character_qa(kit_dir: Path, kit: dict[str, Any]) -> dict[str, Any]:
    """Evaluate scale spread, RGB drift, angle collapse, edge clipping, and action motion across directions."""
    flags: list[str] = []
    score = 100
    heights: list[int] = []
    mean_rgbs: list[np.ndarray] = []
    dir_metrics: dict[str, Any] = {}
    dir_records_by_id: dict[str, dict[str, Any]] = {}
    dir_paths_by_id: dict[str, Path] = {}
    clipped_dirs = 0
    body_archetype = infer_body_archetype(kit.get("identity"))

    for d_rec in kit.get("directions", []):
        did = str(d_rec.get("direction"))
        fpath = (kit_dir / str(d_rec.get("file") or "")).resolve()
        if not fpath.is_file():
            flags.append(f"missing_direction_{did}")
            score -= 20
            continue
        dir_records_by_id[did] = d_rec
        dir_paths_by_id[did] = fpath
        with Image.open(fpath) as im:
            arr = np.asarray(im.convert("RGBA"), dtype=np.float32)
        alpha = arr[:, :, 3]
        fg = alpha > 24.0
        ys, xs = np.where(fg)
        if ys.size < 16:
            flags.append(f"empty_direction_{did}")
            score -= 25
            dir_metrics[did] = {"fg_pct": 0.0, "bbox_h": 0}
            continue
        bbox_h = int(ys.max() - ys.min() + 1)
        heights.append(bbox_h)
        m_rgb = arr[:, :, :3][fg].mean(axis=0)
        mean_rgbs.append(m_rgb)
        clipped = bool((alpha[0, :] > 24).any() or (alpha[-1, :] > 24).any() or (alpha[:, 0] > 24).any() or (alpha[:, -1] > 24).any())
        if clipped:
            clipped_dirs += 1
        dir_metrics[did] = {
            "fg_pct": round(float(fg.mean()) * 100.0, 2),
            "bbox_h": bbox_h,
            "clipped": clipped,
        }

    height_spread = round(max(heights) / max(1, min(heights)), 3) if heights else 1.0
    if heights and height_spread > 1.18:
        flags.append("direction_scale_mismatch")
        score -= 35

    max_color_drift = 0.0
    if len(mean_rgbs) >= 2:
        med_rgb = np.median(np.stack(mean_rgbs, axis=0), axis=0)
        drifts = [float(np.abs(m - med_rgb).mean()) for m in mean_rgbs]
        max_color_drift = round(max(drifts), 2)
        if max_color_drift > 58.0:
            flags.append("direction_color_drift")
            score -= 20

    if clipped_dirs > 0:
        flags.append("direction_edge_clipped")
        score -= 15

    # Pairwise adjacent camera-angle distinctness check (including wrap-around seam on >=4-dir turnarounds)
    dirs_order = [str(d) for d in (kit.get("directions_list") or [])]
    adj_pairs = list(zip(dirs_order, dirs_order[1:]))
    if len(dirs_order) >= 4:
        adj_pairs.append((dirs_order[-1], dirs_order[0]))
    is_procedural_turnaround_kit = any(
        str(rec.get("source_kind") or "") == "procedural_turnaround"
        for rec in dir_records_by_id.values()
    )
    pair_sims: dict[str, dict[str, float]] = {}
    collapsed_pairs: list[str] = []
    for da, db in adj_pairs:
        pa, pb = dir_paths_by_id.get(da), dir_paths_by_id.get(db)
        if not pa or not pb:
            continue
        ska = str(dir_records_by_id.get(da, {}).get("source_kind") or "")
        skb = str(dir_records_by_id.get(db, {}).get("source_kind") or "")
        if ska == "procedural_turnaround" or skb == "procedural_turnaround":
            continue
        if is_procedural_turnaround_kit and (ska.startswith("mirrored_") or skb.startswith("mirrored_")):
            continue
        sim = measure_direction_pair_similarity(pa, pb)
        pkey = f"{da}-{db}"
        pair_sims[pkey] = sim
        if sim["mask_iou"] > 0.84 and sim["rgb_mad"] < 24.0:
            collapsed_pairs.append(pkey)

    if collapsed_pairs:
        flags.append("adjacent_angle_collapse")
        score -= 35

    opposite_pair_metrics: dict[str, Any] = {}
    if not is_procedural_turnaround_kit:
        pe, pw = dir_paths_by_id.get("e"), dir_paths_by_id.get("w")
        ske = str(dir_records_by_id.get("e", {}).get("source_kind") or "")
        skw = str(dir_records_by_id.get("w", {}).get("source_kind") or "")
        if pe and pw and not (ske.startswith("mirrored_") or skw.startswith("mirrored_")):
            ew_direct = measure_direction_pair_similarity(pe, pw, flip_b=False)
            ew_flipped = measure_direction_pair_similarity(pe, pw, flip_b=True)
            opposite_pair_metrics["e-w"] = {"direct": ew_direct, "flipped": ew_flipped}
            if (
                ew_direct["mask_iou"] >= 0.78
                and ew_direct["rgb_mad"] <= 26.0
                and (ew_direct["rgb_mad"] + 4.0 < ew_flipped["rgb_mad"])
            ):
                flags.append("same_facing_e_w")
                score -= 20

        pn, ps = dir_paths_by_id.get("n"), dir_paths_by_id.get("s")
        if pn and ps:
            ns_full = measure_direction_pair_similarity(pn, ps)
            ns_head = measure_head_region_similarity(pn, ps)
            opposite_pair_metrics["n-s"] = {"full": ns_full, "head": ns_head}
            if (
                (ns_full["mask_iou"] > 0.84 and ns_full["rgb_mad"] < 22.0)
                or (ns_head["mask_iou"] > 0.82 and ns_head["rgb_mad"] < 20.0)
            ):
                flags.append("north_south_face_collapse")
                score -= 20

    angle_separation = {
        "pairs_checked": len(pair_sims),
        "min_adjacent_rgb_mad": round(min((v["rgb_mad"] for v in pair_sims.values()), default=0.0), 2) if pair_sims else None,
        "max_adjacent_iou": round(max((v["mask_iou"] for v in pair_sims.values()), default=0.0), 4) if pair_sims else None,
        "collapsed_angle_pairs": collapsed_pairs,
        "pair_metrics": pair_sims,
        "opposite_pair_metrics": opposite_pair_metrics,
    }

    frozen_clips: list[str] = []
    weak_motion_clips: list[str] = []
    baseline_jitter_clips: list[str] = []
    clip_metrics: dict[str, Any] = {}
    clips_checked = 0
    cell_sz = int(kit.get("cell_size") or 256)
    jitter_limit = max(16, int(round(cell_sz * 0.11)))

    for clip in kit.get("clips", []):
        cname = str(clip.get("clip_name") or "")
        action = str(clip.get("action") or "").lower()
        sp = (kit_dir / str(clip.get("sheet_file") or "")).resolve()
        jp = (kit_dir / str(clip.get("anim_json_file") or "")).resolve()
        if not sp.is_file() or not jp.is_file():
            flags.append("missing_clip_file")
            score -= 10
            continue
        aj = json.loads(jp.read_text(encoding="utf-8"))
        fr_list = aj.get("frames") or []
        if len(fr_list) < 2:
            clips_checked += 1
            continue
        with Image.open(sp) as sim:
            s_arr = np.asarray(sim.convert("RGBA"), dtype=np.float32)
        sub_frames = [
            s_arr[int(f["y"]):int(f["y"]) + int(f["h"]), int(f["x"]):int(f["x"]) + int(f["w"])]
            for f in fr_list
            if int(f["y"]) + int(f["h"]) <= s_arr.shape[0] and int(f["x"]) + int(f["w"]) <= s_arr.shape[1]
        ]
        if len(sub_frames) >= 2:
            alpha_deltas: list[float] = []
            fg_rgb_deltas: list[float] = []
            sil_changes: list[float] = []
            lower_deltas: list[float] = []
            y_maxs: list[int] = []
            for fr_a in sub_frames:
                ys = np.where(fr_a[:, :, 3] > 24.0)[0]
                if ys.size > 0:
                    y_maxs.append(int(ys.max()))
            for i in range(1, len(sub_frames)):
                a_cur, a_prev = sub_frames[i], sub_frames[i - 1]
                if a_cur.shape != a_prev.shape:
                    continue
                alpha_deltas.append(float(np.abs(a_cur[:, :, 3] - a_prev[:, :, 3]).mean()))
                fg_c = a_cur[:, :, 3] > 24.0
                fg_p = a_prev[:, :, 3] > 24.0
                union = fg_c | fg_p
                if union.any():
                    fg_rgb_deltas.append(float(np.abs(a_cur[union] - a_prev[union]).mean()))
                    sil_changes.append(1.0 - float((fg_c & fg_p).sum()) / float(union.sum()))
                    ys_u = np.where(union)[0]
                    y0, y1 = int(ys_u.min()), int(ys_u.max())
                    bot_y = y0 + int(0.65 * max(1, y1 - y0))
                    lower_deltas.append(float(np.abs(a_cur[bot_y:, :, 3] - a_prev[bot_y:, :, 3]).mean()))
            mean_alpha_delta = round(sum(alpha_deltas) / max(1, len(alpha_deltas)), 2)
            mean_fg_rgb_delta = round(sum(fg_rgb_deltas) / max(1, len(fg_rgb_deltas)), 2) if fg_rgb_deltas else 0.0
            sil_change = round(sum(sil_changes) / max(1, len(sil_changes)), 4) if sil_changes else 0.0
            lower_body_delta = round(sum(lower_deltas) / max(1, len(lower_deltas)), 2) if lower_deltas else 0.0
            baseline_jitter_px = (max(y_maxs) - min(y_maxs)) if len(y_maxs) >= 2 else 0

            clip_metrics[cname] = {
                "mean_alpha_delta": mean_alpha_delta,
                "mean_fg_rgb_delta": mean_fg_rgb_delta,
                "silhouette_change": sil_change,
                "lower_body_delta": lower_body_delta,
                "baseline_jitter_px": baseline_jitter_px,
            }

            csrc = str(clip.get("source_kind") or "")
            is_proc_clip = csrc == "fast_procedural" or str(kit.get("anim_mode") or "").lower() == "fast_procedural"
            if not is_proc_clip:
                try:
                    from studio_runtime import asset_qa as _aq  # noqa: PLC0415
                except ImportError:
                    import asset_qa as _aq  # type: ignore[no-redef]
                aqa = _aq.analyze_animation_qa(sp, aj)
                clip_metrics[cname]["animation_qa"] = aqa
                for crit_flag in ("reversed_duplicate_recovery", "overexposure_flash"):
                    if crit_flag in (aqa.get("qa_flags") or []):
                        if crit_flag not in flags:
                            flags.append(crit_flag)
                            score -= 20

            if alpha_deltas and mean_alpha_delta < 0.4:
                frozen_clips.append(cname)
            elif action in ("walk", "run", "attack", "hurt", "jump") and mean_fg_rgb_delta < 8.0 and sil_change < 0.04:
                weak_motion_clips.append(cname)
            if body_archetype != "flying" and action in ("idle", "walk", "run") and baseline_jitter_px > jitter_limit:
                baseline_jitter_clips.append(cname)
        clips_checked += 1

    if frozen_clips:
        flags.append("frozen_directional_clip")
        score -= 15
    if weak_motion_clips:
        flags.append("weak_action_motion")
        score -= 15
    if baseline_jitter_clips:
        flags.append("excessive_baseline_jitter")
        score -= 10

    score = max(0, min(100, score))
    grade = "A" if score >= 90 else ("B" if score >= 75 else ("C" if score >= 60 else "D"))
    kit["qa_summary"] = {
        "checked_at": _now_iso(),
        "avg_score": score,
        "grade": grade,
        "body_archetype": body_archetype,
        "directions_checked": len(dir_metrics),
        "clips_checked": clips_checked,
        "height_ratio_spread": height_spread,
        "max_color_drift": max_color_drift,
        "clipped_directions": clipped_dirs,
        "frozen_clips": frozen_clips,
        "weak_motion_clips": weak_motion_clips,
        "baseline_jitter_clips": baseline_jitter_clips,
        "angle_separation": angle_separation,
        "clip_metrics": clip_metrics,
        "flagged_count": len(flags),
        "flags": flags,
        "direction_metrics": dir_metrics,
        "human_review_required": True,
    }
    return kit


def write_directional_manifest(kit_dir: Path, kit: dict[str, Any]) -> Path:
    manifest = {
        "schema_version": 1,
        "kit_id": kit["id"],
        "name": kit["name"],
        "project_id": kit.get("project_id"),
        "character_id": kit.get("character_id"),
        "direction_mode": kit["direction_mode"],
        "actions": kit["actions"],
        "auto_mirror": bool(kit.get("auto_mirror", True)),
        "anim_mode": kit.get("anim_mode"),
        "cell_size": int(kit.get("cell_size", 256)),
        "fps": int(kit.get("fps", 12)),
        "turnaround_sheet_file": kit.get("turnaround_sheet_file"),
        "directions": kit.get("directions", []),
        "clips": kit.get("clips", []),
        "review_state": kit.get("review_state", "pending"),
        "qa_summary": kit.get("qa_summary"),
        "generated_at": kit.get("updated_at"),
    }
    mpath = kit_dir / "directional_manifest.json"
    _write_json_atomic(mpath, manifest)
    return mpath


def _hydrate_directional_kit(dir_root: Path, data: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(data)
    kid = out["id"]
    ts_rel = out.get("turnaround_sheet_file")
    out["turnaround_sheet_url"] = f"/api/directional_characters/{kid}/assets/{ts_rel}" if ts_rel else ""
    for d in out.get("directions", []):
        rel = str(d.get("file") or "")
        d["preview_url"] = f"/api/directional_characters/{kid}/assets/{rel}" if rel else ""
    for c in out.get("clips", []):
        c["sheet_url"] = f"/api/directional_characters/{kid}/assets/{c['sheet_file']}" if c.get("sheet_file") else ""
        c["gif_url"] = f"/api/directional_characters/{kid}/assets/{c['gif_file']}" if c.get("gif_file") else ""
    return out


def _resolve_hero_image(
    jobs_root: Path,
    chars_root: Path,
    *,
    character_id: str,
    source_job_id: str,
    source_file: str,
    cell_size: int,
    pixel_crisp: bool,
    allow_synthetic_fallback: bool,
) -> tuple[Image.Image, dict[str, Any] | None, str, str]:
    identity: dict[str, Any] | None = None
    jid = str(source_job_id or "").strip()
    fn = str(source_file or "").strip()
    clean_cid = str(character_id or "").strip()
    if clean_cid:
        try:
            identity = character_identity.load_character_identity(chars_root, clean_cid)
        except FileNotFoundError:
            if not (jid and fn):
                raise FileNotFoundError(
                    f"Unknown character identity: {clean_cid!r}. "
                    "Save it first via save_character_identity, or pass source_job_id + source_file."
                )
            identity = None
        if isinstance(identity, dict):
            if not jid:
                jid = str(identity.get("hero_job_id") or "")
            if not fn:
                fn = str(identity.get("hero_file") or "")

    if jid and fn:
        validate_safe_id(jid, "source_job_id")
        if ".." in fn or "/" in fn or "\\" in fn:
            raise ValueError(f"Invalid source_file: {fn!r}")
        hp = (jobs_root / jid / fn).resolve()
        hp.relative_to(jobs_root.resolve())
        if hp.is_file():
            with Image.open(hp) as im:
                return normalize_direction_sprite(im, cell_size, pixel_crisp=pixel_crisp), identity, jid, fn
        elif not allow_synthetic_fallback:
            raise FileNotFoundError(f"Source hero sprite not found: {jid}/{fn}")

    if not allow_synthetic_fallback:
        raise ValueError("Provide an existing character_id or source_job_id + source_file for GPU generation")

    return _render_procedural_hero("hero", cell_size, pixel_crisp=pixel_crisp), identity, jid, fn


def _detect_kit_asymmetric_equipment(
    identity: dict[str, Any] | None,
    description: str = "",
    *,
    source_job_dir: Path | None = None,
) -> bool:
    """Detect asymmetric/handed gear on an identity, kit description, or source job manifest prompts."""
    if character_identity.detect_asymmetric_equipment(identity):
        return True
    parts = [str(description or "")]
    if isinstance(identity, dict):
        for fld in ("name", "display_name", "prompt", "canonical_prompt", "notes"):
            if identity.get(fld):
                parts.append(str(identity[fld]))
    if source_job_dir is not None:
        mpath = Path(source_job_dir) / "manifest.json"
        if mpath.is_file():
            try:
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                for grp in ("stills", "fusions"):
                    for item in mdata.get(grp) or []:
                        if isinstance(item, dict) and item.get("prompt"):
                            parts.append(str(item["prompt"]))
            except Exception:
                pass
    blob = " ".join(parts).lower()
    return any(tok in blob for tok in character_identity._ASYMMETRIC_GEAR_TOKENS)


def create_directional_kit(
    dir_root: Path,
    jobs_root: Path,
    chars_root: Path,
    *,
    name: str,
    kit_id: str | None = None,
    description: str = "",
    project_id: str = "",
    character_id: str = "",
    source_job_id: str = "",
    source_file: str = "",
    direction_mode: str = "4dir",
    actions: list[str] | None = None,
    auto_mirror: bool | None = None,
    reuse_hero_for_dir: bool = True,
    hero_facing: str = "e",
    anim_mode: str = "fast_procedural",
    cell_size: int = 256,
    fps: int = 12,
    pixel_crisp: bool = False,
    generate_gpu: bool = True,
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Directional character name is required")
    dmode = str(direction_mode or "4dir").strip().lower()
    if dmode not in ALLOWED_DIRECTION_MODES:
        raise ValueError(f"Unsupported direction_mode {dmode!r}; allowed: {sorted(ALLOWED_DIRECTION_MODES)}")
    directions = DIRECTION_SETS[dmode]

    act_in = [str(a).strip().lower() for a in (actions if actions is not None else ["idle", "walk"]) if str(a).strip()]
    bad_acts = [a for a in act_in if a not in ALLOWED_ACTIONS and a not in TRANSITION_ACTIONS]
    if bad_acts:
        raise ValueError(f"Unsupported actions {bad_acts!r}; allowed: {ALLOWED_ACTIONS}")
    acts = list(dict.fromkeys(act_in))

    amode = str(anim_mode or "fast_procedural").strip().lower()
    if amode not in ALLOWED_ANIM_MODES:
        raise ValueError(f"Unsupported anim_mode {amode!r}; allowed: {sorted(ALLOWED_ANIM_MODES)}")

    csz = max(64, min(384, int(cell_size)))
    fps_val = max(4, min(30, int(fps)))
    hf = str(hero_facing or "e").strip().lower()
    if hf not in DIRECTION_SETS["8dir"]:
        hf = "e"

    clean_char_id = str(character_id or "").strip()
    hero_im, identity, eff_jid, eff_fn = _resolve_hero_image(
        jobs_root,
        chars_root,
        character_id=clean_char_id,
        source_job_id=source_job_id,
        source_file=source_file,
        cell_size=csz,
        pixel_crisp=bool(pixel_crisp),
        allow_synthetic_fallback=(not generate_gpu),
    )
    eff_char_id = str(identity.get("character_id") or clean_char_id).strip() if isinstance(identity, dict) else ""
    identity_fallback = bool(clean_char_id and identity is None)

    dir_root.mkdir(parents=True, exist_ok=True)
    if kit_id is not None and str(kit_id).strip():
        kid = validate_safe_id(kit_id, "kit_id")
        kdir = safe_dir_kit_dir(dir_root, kid)
        if (kdir / "directional_kit.json").exists():
            raise FileExistsError(f"Directional character kit already exists: {kid}")
    else:
        base_slug = sanitize_slug(clean_name)
        kid = base_slug
        suffix = 2
        while (safe_dir_kit_dir(dir_root, kid) / "directional_kit.json").exists():
            kid = f"{base_slug}_{suffix}"
            suffix += 1
        kdir = safe_dir_kit_dir(dir_root, kid)

    (kdir / "assets" / "directions").mkdir(parents=True, exist_ok=True)
    (kdir / "assets" / "animations").mkdir(parents=True, exist_ok=True)
    hero_im.save(kdir / "assets" / "hero_ref.png", "PNG")

    asym_detected = _detect_kit_asymmetric_equipment(
        identity,
        description=description,
        source_job_dir=(jobs_root / eff_jid) if eff_jid else None,
    )
    eff_auto_mirror = (not asym_detected) if auto_mirror is None else bool(auto_mirror)

    _, mirror_map = compute_unique_directions(
        directions, auto_mirror=eff_auto_mirror, reuse_hero_for_dir=bool(reuse_hero_for_dir), hero_facing=hf
    )

    dir_imgs: dict[str, Image.Image] = {}
    dir_records: list[dict[str, Any]] = []
    for d in directions:
        rel = f"assets/directions/dir_{d}.png"
        if not generate_gpu:
            if d in mirror_map:
                src_d = mirror_map[d]
                im = mirror_sprite_horizontal(dir_imgs.get(src_d, hero_im))
                src_kind = f"mirrored_{src_d}"
            elif d == hf and reuse_hero_for_dir:
                im = hero_im.copy()
                src_kind = "hero"
            else:
                # Subtle procedural angle indicator shift for offline verification
                im = hero_im.copy()
                src_kind = "procedural_turnaround"
            im.save(kdir / rel, "PNG")
            dir_imgs[d] = im
        else:
            src_kind = f"mirrored_{mirror_map[d]}" if d in mirror_map else ("hero" if (d == hf and reuse_hero_for_dir) else "gpu_edit")
        dir_records.append({
            "direction": d,
            "file": rel,
            "source_kind": src_kind,
            "width": csz,
            "height": csz,
            "status": "queued" if generate_gpu else "ready",
        })

    clips_records: list[dict[str, Any]] = []
    if not generate_gpu:
        turn_strip = build_turnaround_sheet(dir_imgs, directions, csz)
        turn_strip.save(kdir / "assets" / "turnaround_sheet.png", "PNG")
        for act in acts:
            for d in directions:
                cname = f"{act}_{d}"
                crec = synthesize_procedural_directional_clip(
                    dir_imgs[d],
                    kdir / "assets" / "animations",
                    clip_name=cname,
                    action=act,
                    direction=d,
                    frame_count=8,
                    cell_size=csz,
                    fps=fps_val,
                    pixel_crisp=bool(pixel_crisp),
                )
                crec["source_kind"] = f"mirrored_{mirror_map[d]}" if d in mirror_map else "fast_procedural"
                clips_records.append(crec)

    now = _now_iso()
    kit_data: dict[str, Any] = {
        "schema_version": 1,
        "id": kid,
        "name": clean_name,
        "description": str(description or "").strip(),
        "project_id": str(project_id or "").strip() or None,
        "character_id": eff_char_id or None,
        "requested_character_id": clean_char_id or None,
        "character_identity_fallback": identity_fallback,
        "source_job_id": eff_jid or None,
        "source_file": eff_fn or None,
        "identity": identity,
        "direction_mode": dmode,
        "directions_list": list(directions),
        "actions": acts,
        "auto_mirror": eff_auto_mirror,
        "asymmetric_equipment_detected": asym_detected,
        "reuse_hero_for_dir": bool(reuse_hero_for_dir),
        "hero_facing": hf,
        "anim_mode": amode,
        "cell_size": csz,
        "fps": fps_val,
        "pixel_crisp": bool(pixel_crisp),
        "status": "queued" if generate_gpu else "ready",
        "turnaround_sheet_file": "assets/turnaround_sheet.png" if not generate_gpu else None,
        "directions": dir_records,
        "clips": clips_records,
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
        run_directional_character_qa(kdir, kit_data)
    _write_json_atomic(kdir / "directional_kit.json", kit_data)
    write_directional_manifest(kdir, kit_data)
    return _hydrate_directional_kit(dir_root, kit_data)


def get_directional_kit(dir_root: Path, kit_id: str) -> dict[str, Any] | None:
    kdir = safe_dir_kit_dir(dir_root, kit_id)
    kfile = kdir / "directional_kit.json"
    if not kfile.is_file():
        return None
    data = json.loads(kfile.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or kit_id)
    return _hydrate_directional_kit(dir_root, data)


def list_directional_kits(dir_root: Path, project_id: str = "") -> list[dict[str, Any]]:
    if not dir_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for kdir in dir_root.iterdir():
        if not kdir.is_dir():
            continue
        kfile = kdir / "directional_kit.json"
        if not kfile.is_file():
            continue
        try:
            data = json.loads(kfile.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if project_id and str(data.get("project_id") or "") != project_id:
                continue
            data["id"] = str(data.get("id") or kdir.name)
            out.append(_hydrate_directional_kit(dir_root, data))
        except Exception:
            continue
    out.sort(key=lambda r: (str(r.get("updated_at") or ""), str(r.get("id") or "")), reverse=True)
    return out


def save_directional_kit_raw(dir_root: Path, kit_data: dict[str, Any]) -> dict[str, Any]:
    kdir = safe_dir_kit_dir(dir_root, kit_data["id"])
    clean = copy.deepcopy(kit_data)
    clean.pop("turnaround_sheet_url", None)
    for d in clean.get("directions", []):
        d.pop("preview_url", None)
    for c in clean.get("clips", []):
        c.pop("sheet_url", None)
        c.pop("gif_url", None)
    clean["updated_at"] = _now_iso()
    _write_json_atomic(kdir / "directional_kit.json", clean)
    write_directional_manifest(kdir, clean)
    return _hydrate_directional_kit(dir_root, clean)


def update_directional_review(
    dir_root: Path,
    kit_id: str,
    *,
    state: str,
    note: str = "",
    updated_by: str = "user",
) -> dict[str, Any]:
    existing = get_directional_kit(dir_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown directional character kit: {kit_id}")
    st = str(state or "").strip().lower()
    if st not in VALID_REVIEW_STATES:
        raise ValueError(f"Invalid review state: {state!r}")
    actor = str(updated_by or "user").strip()[:48]
    existing["review_state"] = st
    existing["review_note"] = str(note or "").strip()
    existing["review_updated_by"] = actor
    existing["review_updated_at"] = _now_iso()
    existing["approval_source"] = "human" if actor in ("user", "human") else "agent"
    return save_directional_kit_raw(dir_root, existing)


def update_directional_recommendation(
    dir_root: Path,
    kit_id: str,
    *,
    state: str,
    note: str = "",
    updated_by: str = "mcp_agent",
) -> dict[str, Any]:
    existing = get_directional_kit(dir_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown directional character kit: {kit_id}")
    st = str(state or "").strip().lower()
    aliases = {"approved": "approve", "rejected": "reject", "needs_work": "needs_review", "pending": "needs_review"}
    st = aliases.get(st, st)
    if st not in VALID_RECOMMEND_STATES:
        raise ValueError(f"Invalid recommendation state: {state!r}")
    existing["agent_recommendation"] = {
        "state": st,
        "note": str(note or "").strip(),
        "updated_by": str(updated_by or "mcp_agent").strip()[:48],
        "updated_at": _now_iso(),
    }
    return save_directional_kit_raw(dir_root, existing)


def _save_clip_preview_gif(sheet_path: Path, anim_json: dict[str, Any], dest_gif: Path) -> None:
    frames_in = anim_json.get("frames") or []
    fps = max(1, int(anim_json.get("fps") or 12))
    loop = bool(anim_json.get("loop", True))
    gif_frames: list[Image.Image] = []
    with Image.open(sheet_path) as sim:
        rgba = sim.convert("RGBA")
        for fr in frames_in:
            x, y, w, h = int(fr["x"]), int(fr["y"]), int(fr["w"]), int(fr["h"])
            bg = Image.new("RGBA", (w, h), (27, 30, 36, 255))
            bg.alpha_composite(rgba.crop((x, y, x + w, y + h)))
            gif_frames.append(bg.convert("P", palette=Image.Palette.ADAPTIVE))
    if gif_frames:
        gif_frames[0].save(
            dest_gif,
            save_all=True,
            append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
            duration=max(30, int(round(1000.0 / fps))),
            loop=0 if loop else 1,
        )


def _oklab_to_srgb_gamut(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab (N, 3) to sRGB [0, 255] via proportional chroma compression into linear [0, 1] gamut."""
    L = lab[:, 0]
    a_ok = lab[:, 1]
    b_ok = lab[:, 2]

    def _to_lin(sc: np.ndarray) -> np.ndarray:
        aa = a_ok * sc
        bb = b_ok * sc
        l_ = L + 0.3963377774 * aa + 0.2158037573 * bb
        m_ = L - 0.1055613458 * aa - 0.0638541728 * bb
        s_ = L - 0.0894841775 * aa - 1.2914855480 * bb
        l = l_ * l_ * l_
        m = m_ * m_ * m_
        s = s_ * s_ * s_
        return np.stack([
            4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        ], axis=-1)

    lin = _to_lin(np.ones_like(L))
    out_of_gamut = (lin.min(axis=-1) < -1e-5) | (lin.max(axis=-1) > 1.0 + 1e-5)
    if out_of_gamut.any():
        lo = np.zeros_like(L[out_of_gamut])
        hi = np.ones_like(L[out_of_gamut])
        L_sub = L[out_of_gamut]
        a_sub = a_ok[out_of_gamut]
        b_sub = b_ok[out_of_gamut]
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            l_ = L_sub + 0.3963377774 * (a_sub * mid) + 0.2158037573 * (b_sub * mid)
            m_ = L_sub - 0.1055613458 * (a_sub * mid) - 0.0638541728 * (b_sub * mid)
            s_ = L_sub - 0.0894841775 * (a_sub * mid) - 1.2914855480 * (b_sub * mid)
            l, m, s = l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_
            r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
            g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
            bk = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
            ok = (np.minimum(np.minimum(r, g), bk) >= 0.0) & (np.maximum(np.maximum(r, g), bk) <= 1.0)
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        sc_full = np.ones_like(L)
        sc_full[out_of_gamut] = lo
        lin = _to_lin(sc_full)

    lin_c = np.clip(lin, 0.0, 1.0)
    srgb = np.where(lin_c <= 0.0031308, 12.92 * lin_c, 1.055 * np.power(np.maximum(lin_c, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0).astype(np.float32)


def _recolor_sprite_image(
    im: Image.Image,
    *,
    hue_shift_deg: float = 0.0,
    saturation_scale: float = 1.0,
    lightness_delta: float = 0.0,
    color_map: dict[str, str] | None = None,
    tolerance: int = 12,
    preserve_dark_outlines: bool = True,
    outline_luma_max: int = 48,
) -> Image.Image:
    """Recolor a sprite or sheet via palette remap and/or gamut-compressed OKLab shift with smooth outline protection."""
    rgba = im.convert("RGBA")
    if color_map:
        rgba = pixel_editor.apply_palette_remap(rgba, color_map, tolerance=tolerance)
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    alpha = arr[:, :, 3]
    hue_deg = float(hue_shift_deg or 0.0)
    sat_sc = float(saturation_scale if saturation_scale is not None else 1.0)
    l_delta = float(lightness_delta or 0.0)
    if abs(hue_deg) > 1e-3 or abs(sat_sc - 1.0) > 1e-3 or abs(l_delta) > 1e-4:
        fg = alpha > 0
        if preserve_dark_outlines:
            luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            w_full = np.clip((luma - float(outline_luma_max)) / 24.0, 0.0, 1.0).astype(np.float32)
            target = fg & (w_full > 0.0)
        else:
            w_full = np.ones_like(alpha, dtype=np.float32)
            target = fg
        if target.any():
            orig_pts = arr[:, :, :3][target].astype(np.float32)
            lab = pixel_editor.srgb_to_oklab(orig_pts)
            rad = math.radians(hue_deg)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            a_new = (lab[:, 1] * cos_r - lab[:, 2] * sin_r) * sat_sc
            b_new = (lab[:, 1] * sin_r + lab[:, 2] * cos_r) * sat_sc
            L_new = np.clip(lab[:, 0] + l_delta, 0.0, 1.0)
            recolored = _oklab_to_srgb_gamut(np.stack([L_new, a_new, b_new], axis=-1))
            w_t = w_full[target][:, None]
            blended = orig_pts * (1.0 - w_t) + recolored * w_t
            arr[:, :, :3][target] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    arr[alpha == 0, :3] = 0
    return Image.fromarray(arr, "RGBA")


def clone_directional_kit(
    dir_root: Path,
    source_kit_id: str,
    *,
    name: str,
    kit_id: str | None = None,
    project_id: str | None = None,
    description: str = "",
    hue_shift_deg: float = 0.0,
    saturation_scale: float = 1.0,
    lightness_delta: float = 0.0,
    color_map: dict[str, str] | None = None,
    tolerance: int = 12,
    preserve_dark_outlines: bool = True,
    outline_luma_max: int = 48,
) -> dict[str, Any]:
    """Clone an existing directional character kit across all directions & animations via fast palette/OKLab recoloring."""
    src = get_directional_kit(dir_root, source_kit_id)
    if src is None:
        raise FileNotFoundError(f"Unknown directional character kit: {source_kit_id}")
    src_dir = safe_dir_kit_dir(dir_root, src["id"])
    clean_name = str(name or f"{src['name']} Variant").strip()
    if not clean_name:
        raise ValueError("Clone name cannot be empty")

    if kit_id is not None and str(kit_id).strip():
        new_kid = validate_safe_id(kit_id, "kit_id")
        dst_dir = safe_dir_kit_dir(dir_root, new_kid)
        if (dst_dir / "directional_kit.json").exists():
            raise FileExistsError(f"Directional character kit already exists: {new_kid}")
    else:
        base_slug = sanitize_slug(clean_name)
        new_kid = base_slug
        suffix = 2
        while (safe_dir_kit_dir(dir_root, new_kid) / "directional_kit.json").exists():
            new_kid = f"{base_slug}_{suffix}"
            suffix += 1
        dst_dir = safe_dir_kit_dir(dir_root, new_kid)

    (dst_dir / "assets" / "directions").mkdir(parents=True, exist_ok=True)
    (dst_dir / "assets" / "animations").mkdir(parents=True, exist_ok=True)

    recolor_kw: dict[str, Any] = {
        "hue_shift_deg": float(hue_shift_deg or 0.0),
        "saturation_scale": float(saturation_scale if saturation_scale is not None else 1.0),
        "lightness_delta": float(lightness_delta or 0.0),
        "color_map": dict(color_map) if color_map else None,
        "tolerance": int(tolerance),
        "preserve_dark_outlines": bool(preserve_dark_outlines),
        "outline_luma_max": int(outline_luma_max),
    }

    csz = int(src.get("cell_size") or 256)
    directions = tuple(src.get("directions_list") or DIRECTION_SETS.get(str(src.get("direction_mode") or "4dir"), ("s", "e", "n", "w")))
    dir_imgs: dict[str, Image.Image] = {}
    new_dirs: list[dict[str, Any]] = []
    for d_rec in src.get("directions", []):
        d = str(d_rec.get("direction") or "")
        rel = str(d_rec.get("file") or f"assets/directions/dir_{d}.png")
        src_p = (src_dir / rel).resolve()
        if src_p.is_file():
            with Image.open(src_p) as sim:
                rec_im = _recolor_sprite_image(sim, **recolor_kw)
            _save_png_atomic(rec_im, dst_dir / rel)
            dir_imgs[d] = rec_im
        new_dirs.append({
            **copy.deepcopy(d_rec),
            "status": "ready" if d in dir_imgs else str(d_rec.get("status") or "ready"),
        })

    src_hero = src_dir / "assets" / "hero_ref.png"
    if src_hero.is_file():
        with Image.open(src_hero) as him:
            _save_png_atomic(_recolor_sprite_image(him, **recolor_kw), dst_dir / "assets" / "hero_ref.png")
    elif dir_imgs:
        first_d = next((d for d in directions if d in dir_imgs), next(iter(dir_imgs)))
        _save_png_atomic(dir_imgs[first_d], dst_dir / "assets" / "hero_ref.png")

    turn_rel = "assets/turnaround_sheet.png"
    if dir_imgs:
        turn_strip = build_turnaround_sheet(dir_imgs, tuple(d for d in directions if d in dir_imgs), csz)
        _save_png_atomic(turn_strip, dst_dir / turn_rel)
    else:
        turn_rel = ""

    new_clips: list[dict[str, Any]] = []
    for crec in src.get("clips", []):
        cname = str(crec.get("clip_name") or "")
        sheet_rel = str(crec.get("sheet_file") or f"assets/animations/{cname}_sheet.png")
        aj_rel = str(crec.get("anim_json_file") or f"assets/animations/{cname}_animation.json")
        gif_rel = str(crec.get("gif_file") or f"assets/animations/{cname}_preview.gif")
        src_sheet_p = (src_dir / sheet_rel).resolve()
        src_aj_p = (src_dir / aj_rel).resolve()
        if not src_sheet_p.is_file():
            continue
        with Image.open(src_sheet_p) as shim:
            rec_sheet = _recolor_sprite_image(shim, **recolor_kw)
        _save_png_atomic(rec_sheet, dst_dir / sheet_rel)
        if src_aj_p.is_file():
            aj_data = json.loads(src_aj_p.read_text(encoding="utf-8"))
            aj_data["name"] = cname
            aj_data["spriteSheet"] = Path(sheet_rel).name
            aj_data["previewGif"] = Path(gif_rel).name
            _write_json_atomic(dst_dir / aj_rel, aj_data)
            _save_clip_preview_gif(dst_dir / sheet_rel, aj_data, dst_dir / gif_rel)
        new_clips.append({
            **copy.deepcopy(crec),
            "sheet_file": sheet_rel,
            "anim_json_file": aj_rel,
            "gif_file": gif_rel,
        })

    now = _now_iso()
    eff_proj = str(project_id).strip() if project_id is not None else src.get("project_id")
    ident_copy = copy.deepcopy(src.get("identity"))
    if isinstance(ident_copy, dict):
        ident_copy["name"] = clean_name
    cloned_data: dict[str, Any] = {
        "schema_version": int(src.get("schema_version") or 1),
        "id": new_kid,
        "name": clean_name,
        "description": str(description or src.get("description") or "").strip(),
        "project_id": eff_proj or None,
        "character_id": src.get("character_id"),
        "source_job_id": src.get("source_job_id"),
        "source_file": src.get("source_file"),
        "cloned_from": src["id"],
        "clone_params": {
            "hue_shift_deg": recolor_kw["hue_shift_deg"],
            "saturation_scale": recolor_kw["saturation_scale"],
            "lightness_delta": recolor_kw["lightness_delta"],
            "color_map": recolor_kw["color_map"],
            "tolerance": recolor_kw["tolerance"],
            "preserve_dark_outlines": recolor_kw["preserve_dark_outlines"],
            "outline_luma_max": recolor_kw["outline_luma_max"],
        },
        "identity": ident_copy,
        "direction_mode": src.get("direction_mode", "4dir"),
        "directions_list": list(directions),
        "actions": list(src.get("actions") or ["idle", "walk"]),
        "auto_mirror": bool(src.get("auto_mirror", True)),
        "asymmetric_equipment_detected": bool(src.get("asymmetric_equipment_detected", False)),
        "reuse_hero_for_dir": bool(src.get("reuse_hero_for_dir", True)),
        "hero_facing": src.get("hero_facing", "e"),
        "anim_mode": src.get("anim_mode", "fast_procedural"),
        "cell_size": csz,
        "fps": int(src.get("fps") or 12),
        "pixel_crisp": bool(src.get("pixel_crisp", False)),
        "status": "ready",
        "turnaround_sheet_file": turn_rel or None,
        "directions": new_dirs,
        "clips": new_clips,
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
    if new_dirs:
        run_directional_character_qa(dst_dir, cloned_data)
    return save_directional_kit_raw(dir_root, cloned_data)
