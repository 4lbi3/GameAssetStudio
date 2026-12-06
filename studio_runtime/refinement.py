"""Universal non-destructive Visual Refinement Workbench across stills, animations, UI, World, and VFX assets."""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    from studio_runtime import birefnet_cutout, directional_character, resource_locks, ui_kit, version_history, vfx_kit, world_kit
except ImportError:
    import birefnet_cutout  # type: ignore[no-redef]
    import directional_character  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]
    import ui_kit  # type: ignore[no-redef]
    import version_history  # type: ignore[no-redef]
    import vfx_kit  # type: ignore[no-redef]
    import world_kit  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
VALID_TARGET_TYPES = {
    "job_still",
    "job_animation",
    "world_component",
    "vfx_kit",
    "ui_component",
    "directional_direction",
    "directional_clip",
}
ALLOWED_PIXEL_GRIDS = (0, 32, 48, 64, 96, 128)
ALLOWED_OUTLINE_MODES = ("outer", "inner", "both", "rim_light", "auto_dark")
ALPHA_BBOX_THRESHOLD = 8
STILL_CUTOUT_RE = re.compile(r"^(.+?)_(concept|style|variant|fast|import)_(nvfp4|q4|q6|src|auto)_s(-?\d+)_(rgba|pixel\d+)_(\d+)\.png$")
STILL_RAW_RE = re.compile(r"^(.+?)_(concept|style|variant|fast|import)_(nvfp4|q4|q6|src|auto)_s(-?\d+)\.png$")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def _save_png_atomic(im: Image.Image, path: Path) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_save_png(im, path)


def _compute_alpha_bbox(im: Image.Image, threshold: int = ALPHA_BBOX_THRESHOLD) -> list[int]:
    """Compute tight [x0, y0, x1, y1] foreground bounds at `alpha > threshold` matching the saved PNG."""
    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    ys, xs = np.where(arr[:, :, 3] > int(threshold))
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _hash_rgba_image(im: Image.Image) -> str:
    rgba = im.convert("RGBA")
    h = hashlib.sha256()
    h.update(f"{rgba.width}x{rgba.height}:".encode("ascii"))
    h.update(rgba.tobytes())
    return h.hexdigest()


def _normalize_region_box(raw_box: Any) -> list[int] | None:
    if raw_box is None:
        return None
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise ValueError("region_box must be a 4-integer [x0, y0, x1, y1] pixel rectangle")
    x0, y0, x1, y1 = (int(v) for v in raw_box)
    if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0:
        raise ValueError(f"Invalid region_box {raw_box!r}; require 0 <= x0 < x1 and 0 <= y0 < y1")
    return [x0, y0, x1, y1]


def _enforce_region_box(orig_im: Image.Image, edited_im: Image.Image, region_box: list[int] | None) -> Image.Image:
    if not region_box:
        return edited_im
    orig_rgba = orig_im.convert("RGBA")
    ed_rgba = edited_im.convert("RGBA")
    if orig_rgba.size != ed_rgba.size:
        return ed_rgba
    w, h = orig_rgba.size
    x0 = max(0, min(w, int(region_box[0])))
    y0 = max(0, min(h, int(region_box[1])))
    x1 = max(x0, min(w, int(region_box[2])))
    y1 = max(y0, min(h, int(region_box[3])))
    base = np.asarray(orig_rgba, dtype=np.uint8).copy()
    patch = np.asarray(ed_rgba, dtype=np.uint8)
    base[y0:y1, x0:x1] = patch[y0:y1, x0:x1]
    return Image.fromarray(base, "RGBA")


def _compute_pixel_diff_metrics(
    orig_im: Image.Image,
    edited_im: Image.Image,
    region_box: list[int] | None = None,
) -> dict[str, Any]:
    o_arr = np.asarray(orig_im.convert("RGBA"), dtype=np.uint8)
    e_arr = np.asarray(edited_im.convert("RGBA"), dtype=np.uint8)
    if o_arr.shape != e_arr.shape:
        return {
            "changed_pixels": int(e_arr.shape[0] * e_arr.shape[1]),
            "alpha_loss_pixels": 0,
            "alpha_gain_pixels": 0,
            "unselected_pixels_modified": 0,
            "current_sha256": _hash_rgba_image(edited_im),
        }
    diff_mask = np.any(o_arr != e_arr, axis=2)
    o_fg = o_arr[:, :, 3] > ALPHA_BBOX_THRESHOLD
    e_fg = e_arr[:, :, 3] > ALPHA_BBOX_THRESHOLD
    unselected_mod = 0
    if region_box and len(region_box) == 4:
        h, w = diff_mask.shape
        x0, y0 = max(0, min(w, int(region_box[0]))), max(0, min(h, int(region_box[1])))
        x1, y1 = max(x0, min(w, int(region_box[2]))), max(y0, min(h, int(region_box[3])))
        outside = np.ones_like(diff_mask, dtype=bool)
        outside[y0:y1, x0:x1] = False
        unselected_mod = int((diff_mask & outside).sum())
    return {
        "changed_pixels": int(diff_mask.sum()),
        "alpha_loss_pixels": int((o_fg & (~e_fg)).sum()),
        "alpha_gain_pixels": int(((~o_fg) & e_fg).sum()),
        "unselected_pixels_modified": unselected_mod,
        "current_sha256": _hash_rgba_image(edited_im),
    }


def _invalidate_stale_anim_review_media(jdir: Path, anim_stem: str) -> list[str]:
    """Delete derived review contact sheets, face strips, and review videos/GIFs when frames mutate."""
    removed: list[str] = []
    if not jdir.is_dir() or not anim_stem:
        return removed
    patterns = (
        f"{anim_stem}_review_contact.png",
        f"{anim_stem}*_review_contact.png",
        f"{anim_stem}_review_faces.png",
        f"{anim_stem}*_review_faces.png",
        f"{anim_stem}_review.mp4",
        f"{anim_stem}*_review.mp4",
        f"{anim_stem}_review.gif",
        f"{anim_stem}*_review.gif",
    )
    seen: set[Path] = set()
    for pat in patterns:
        for p in jdir.glob(pat):
            if p in seen or not p.is_file():
                continue
            seen.add(p)
            try:
                p.unlink()
                removed.append(p.name)
            except OSError:
                pass
    return sorted(removed)


def _check_op_receipt(backup_dir: Path, op_id: str) -> dict[str, Any] | None:
    clean_id = str(op_id or "").strip()
    if not clean_id:
        return None
    p = backup_dir / "_op_receipts.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        rec = (doc.get("receipts") or {}).get(clean_id)
        if isinstance(rec, dict):
            replay = copy.deepcopy(rec)
            replay["idempotent_replay"] = True
            replay["operation_id"] = clean_id
            return replay
    except Exception:
        pass
    return None


def _remove_op_receipts(backup_dir: Path, op_ids: list[str]) -> None:
    targets = {str(x or "").strip() for x in op_ids if str(x or "").strip()}
    if not targets:
        return
    p = backup_dir / "_op_receipts.json"
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                order = [x for x in (loaded.get("order") or []) if x not in targets]
                recs = {k: v for k, v in (loaded.get("receipts") or {}).items() if k not in targets}
                _write_json_atomic(p, {"order": order, "receipts": recs})
        except Exception:
            pass
    for op_id in targets:
        _clear_op_journal(backup_dir, op_id)


def _primary_live_rgba_sha256(ctx: dict[str, Any]) -> str:
    ttype = ctx["target_type"]
    if ttype in ("job_still", "world_component", "ui_component", "directional_direction"):
        p = Path(ctx["image_path"])
    elif ttype in ("job_animation", "directional_clip"):
        p = Path(ctx["sheet_path"])
    else:
        p = Path(ctx["root_dir"]) / str(ctx["kit"].get("sheet_file") or "")
    if not p.is_file():
        return ""
    try:
        with Image.open(p) as im:
            return _hash_rgba_image(im)
    except Exception:
        return ""


def _begin_op_journal(
    backup_dir: Path,
    op_id: str,
    *,
    action: str,
    label: str,
    pre_cursor: int,
    pre_rgba_sha256: str,
    expected_rgba_sha256: str,
    frame_index: int = 0,
    version_details: dict[str, Any] | None = None,
    receipt_meta: dict[str, Any] | None = None,
) -> None:
    clean_id = str(op_id or "").strip()
    if not clean_id:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    jp = backup_dir / "_op_journal.json"
    doc: dict[str, Any] = {"pending": {}}
    if jp.is_file():
        try:
            loaded = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("pending"), dict):
                doc["pending"] = dict(loaded["pending"])
        except Exception:
            pass
    doc["pending"][clean_id] = {
        "operation_id": clean_id,
        "stage": "writing_files",
        "action": str(action),
        "label": str(label),
        "pre_cursor": int(pre_cursor),
        "pre_rgba_sha256": str(pre_rgba_sha256),
        "expected_rgba_sha256": str(expected_rgba_sha256),
        "frame_index": int(frame_index),
        "version_details": dict(version_details or {}),
        "receipt_meta": dict(receipt_meta or {}),
        "started_at": _now_iso(),
    }
    _write_json_atomic(jp, doc)


def _mark_op_journal_files_committed(backup_dir: Path, op_id: str) -> None:
    clean_id = str(op_id or "").strip()
    if not clean_id:
        return
    jp = backup_dir / "_op_journal.json"
    if not jp.is_file():
        return
    try:
        loaded = json.loads(jp.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("pending"), dict) and clean_id in loaded["pending"]:
            loaded["pending"][clean_id]["stage"] = "files_committed"
            _write_json_atomic(jp, loaded)
    except Exception:
        pass


def _clear_op_journal(backup_dir: Path, op_id: str) -> None:
    clean_id = str(op_id or "").strip()
    if not clean_id:
        return
    jp = backup_dir / "_op_journal.json"
    if not jp.is_file():
        return
    try:
        loaded = json.loads(jp.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("pending"), dict) and clean_id in loaded["pending"]:
            loaded["pending"].pop(clean_id, None)
            if loaded["pending"]:
                _write_json_atomic(jp, loaded)
            else:
                jp.unlink(missing_ok=True)
    except Exception:
        pass


_RECEIPT_META_KEYS = (
    "applied",
    "applied_pixel_edit",
    "approval_reset",
    "review_state",
    "effective_ops",
    "diff_metrics",
    "palette",
    "auto_mirrored_targets",
)


def _recover_or_replay_operation(
    roots: dict[str, Path],
    ctx: dict[str, Any],
    target: dict[str, Any],
    op_id: str,
    *,
    include_images: bool = True,
    frame_index: int = 0,
    qa_runner: Any | None = None,
) -> dict[str, Any] | None:
    """Replay or crash-recover an operation_id across _op_receipts.json, version_history, and _op_journal.json."""
    clean_id = str(op_id or "").strip()
    if not clean_id:
        return None
    bdir = Path(ctx["backup_dir"])

    # If the user explicitly ran Undo past this operation, do not replay a stale receipt.
    if version_history.is_operation_undone(ctx, clean_id):
        return None

    # 1. Fast path: receipt already committed in _op_receipts.json
    saved_rec = _check_op_receipt(bdir, clean_id)
    if saved_rec is not None:
        info = inspect_target(roots, target, frame_index=frame_index, include_images=include_images)
        for mk in _RECEIPT_META_KEYS:
            if mk in saved_rec:
                info[mk] = copy.deepcopy(saved_rec[mk])
        info["operation_id"] = clean_id
        info["idempotent_replay"] = True
        _clear_op_journal(bdir, clean_id)
        return info

    # 2. Recovery from committed version_history (e.g. failure while writing _op_receipts.json after image+version saved)
    ver_entry = version_history.find_active_operation_version(ctx, clean_id)
    if ver_entry is not None:
        info = inspect_target(roots, target, frame_index=frame_index, include_images=include_images)
        rmeta = (ver_entry.get("details") or {}).get("receipt_meta")
        if isinstance(rmeta, dict):
            for mk, mv in rmeta.items():
                info[mk] = copy.deepcopy(mv)
        info["operation_id"] = clean_id
        try:
            _save_op_receipt(bdir, clean_id, info)
            _clear_op_journal(bdir, clean_id)
        except Exception:
            pass
        info["idempotent_replay"] = True
        info["recovered_from"] = "version_history"
        return info

    # 3. Recovery from pre-write _op_journal.json (crash after live file writes before version_history, or partial write)
    jp = bdir / "_op_journal.json"
    if jp.is_file():
        try:
            jdoc = json.loads(jp.read_text(encoding="utf-8"))
            jrec = (jdoc.get("pending") or {}).get(clean_id) if isinstance(jdoc, dict) else None
        except Exception:
            jrec = None
        if isinstance(jrec, dict):
            live_sha = _primary_live_rgba_sha256(ctx)
            exp_sha = str(jrec.get("expected_rgba_sha256") or "")
            pre_sha = str(jrec.get("pre_rgba_sha256") or "")
            files_done = (jrec.get("stage") == "files_committed") or (
                bool(exp_sha) and exp_sha != pre_sha and live_sha == exp_sha
            )
            if files_done:
                rmeta = jrec.get("receipt_meta") if isinstance(jrec.get("receipt_meta"), dict) else {}
                vdet = dict(jrec.get("version_details") or {})
                vdet["operation_id"] = clean_id
                vdet["receipt_meta"] = rmeta
                version_history.record_version(
                    ctx,
                    action=str(jrec.get("action") or "edit"),
                    label=str(jrec.get("label") or "Recovered Edit"),
                    details=vdet,
                    operation_id=clean_id,
                )
                f_idx_rec = int(jrec.get("frame_index") if jrec.get("frame_index") is not None else frame_index)
                info = inspect_target(roots, target, frame_index=f_idx_rec, include_images=include_images)
                for mk, mv in rmeta.items():
                    info[mk] = copy.deepcopy(mv)
                info["operation_id"] = clean_id
                try:
                    _save_op_receipt(bdir, clean_id, info)
                    _clear_op_journal(bdir, clean_id)
                except Exception:
                    pass
                info["idempotent_replay"] = True
                info["recovered_from"] = "op_journal"
                return info

            # Partial write interrupted before primary commit marker -> roll back cleanly to pre_cursor before retrying
            pre_cursor = max(0, int(jrec.get("pre_cursor") or 0))
            try:
                version_history.restore_version_index(
                    roots, ctx, pre_cursor, qa_runner=qa_runner, include_images=False
                )
            except Exception:
                pass
            _clear_op_journal(bdir, clean_id)
    return None


def _save_op_receipt(backup_dir: Path, op_id: str, receipt: dict[str, Any]) -> None:
    clean_id = str(op_id or "").strip()
    if not clean_id:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    p = backup_dir / "_op_receipts.json"
    doc: dict[str, Any] = {"order": [], "receipts": {}}
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                doc["order"] = list(loaded.get("order") or [])
                doc["receipts"] = dict(loaded.get("receipts") or {})
        except Exception:
            pass
    compact = {
        k: v
        for k, v in receipt.items()
        if k not in ("original_png_b64", "current_png_b64", "frame_thumbs_b64", "preview_png_b64")
    }
    compact["operation_id"] = clean_id
    compact["idempotent_replay"] = False
    order = [x for x in doc["order"] if x != clean_id]
    order.append(clean_id)
    while len(order) > 64:
        ev = order.pop(0)
        doc["receipts"].pop(ev, None)
    doc["order"] = order
    doc["receipts"][clean_id] = compact
    _write_json_atomic(p, doc)


def _validate_id(raw: Any, field: str) -> str:
    val = str(raw or "").strip()
    if (
        not val
        or val in (".", "..")
        or ".." in val
        or "/" in val
        or "\\" in val
        or not SAFE_ID_RE.match(val)
    ):
        raise ValueError(f"Invalid {field}: {raw!r}")
    return val


def _safe_child_dir(root: Path, child_id: str, field: str) -> Path:
    cid = _validate_id(child_id, field)
    base = root.resolve()
    target = (base / cid).resolve()
    target.relative_to(base)
    if target == base:
        raise ValueError(f"Invalid {field} path")
    return target


def _encode_png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def default_ops() -> dict[str, Any]:
    return {
        "alpha_erode_px": 0,
        "alpha_threshold": 0,
        "defringe_strength": 0.0,
        "auto_center_trim": False,
        "pad_margin": 8,
        "hue_shift": 0.0,
        "saturation": 1.0,
        "brightness": 1.0,
        "contrast": 1.0,
        "gamma": 1.0,
        "black_point": 0,
        "white_point": 255,
        "shadows": 0.0,
        "midtones": 0.0,
        "highlights": 0.0,
        "temperature": 0.0,
        "tint": 0.0,
        "sharpen": 0.0,
        "pixel_snap_grid": 0,
        "palette_colors": 0,
        "outline_px": 0,
        "outline_mode": "outer",
        "outline_color": "#141820",
        "erase_strokes": [],
        "pivot_x": None,
        "pivot_y": None,
        "trim_start": 0,
        "trim_end": 0,
        "drop_frames": [],
        "fps": None,
        "loop": None,
        "protect_interior_ink": False,
        "region_box": None,
    }


def normalize_refinement_ops(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and clamp all visual refinement, pivot, and frame-trimming parameters."""
    d = default_ops()
    if not raw:
        return d
    if not isinstance(raw, dict):
        raise ValueError("Refinement ops must be a JSON object")

    def _f(camel: str, snake: str, lo: float, hi: float, default: float) -> float:
        val = raw.get(camel) if camel in raw else raw.get(snake, default)
        if val is None or val == "":
            return default
        return float(max(lo, min(hi, float(val))))

    def _i(camel: str, snake: str, lo: int, hi: int, default: int) -> int:
        val = raw.get(camel) if camel in raw else raw.get(snake, default)
        if val is None or val == "":
            return default
        return int(max(lo, min(hi, int(val))))

    def _opt_f(camel: str, snake: str, lo: float, hi: float) -> float | None:
        val = raw.get(camel) if camel in raw else raw.get(snake)
        if val is None or val == "":
            return None
        return round(float(max(lo, min(hi, float(val)))), 4)

    d["alpha_erode_px"] = _i(
        "alphaErodePx" if "alphaErodePx" in raw else "alphaErode",
        "alpha_erode_px" if "alpha_erode_px" in raw else "alpha_erode",
        0,
        4,
        0,
    )
    d["alpha_threshold"] = _i(
        "alphaThreshold" if "alphaThreshold" in raw else "alphaCutoff",
        "alpha_threshold" if "alpha_threshold" in raw else "alpha_cutoff",
        0,
        240,
        0,
    )
    d["defringe_strength"] = round(_f("defringeStrength", "defringe_strength", 0.0, 1.0, 0.0), 3)
    ac = raw.get("autoCenterTrim") if "autoCenterTrim" in raw else raw.get("auto_center_trim", False)
    d["auto_center_trim"] = bool(ac)
    d["pad_margin"] = _i("padMargin", "pad_margin", 0, 64, 8)
    d["hue_shift"] = round(_f("hueShift", "hue_shift", -180.0, 180.0, 0.0), 2)
    d["saturation"] = round(_f("saturation", "saturation", 0.0, 2.5, 1.0), 3)
    d["brightness"] = round(_f("brightness", "brightness", 0.2, 2.0, 1.0), 3)
    d["contrast"] = round(_f("contrast", "contrast", 0.2, 2.0, 1.0), 3)
    d["gamma"] = round(_f("gamma", "gamma", 0.3, 3.0, 1.0), 3)
    bp = _i("blackPoint", "black_point", 0, 120, 0)
    wp = _i("whitePoint", "white_point", 135, 255, 255)
    d["black_point"] = bp
    d["white_point"] = max(bp + 20, wp)
    d["shadows"] = round(_f("shadows", "shadows", -1.0, 1.0, 0.0), 3)
    d["midtones"] = round(_f("midtones", "midtones", -1.0, 1.0, 0.0), 3)
    d["highlights"] = round(_f("highlights", "highlights", -1.0, 1.0, 0.0), 3)
    d["temperature"] = round(_f("temperature", "temperature", -1.0, 1.0, 0.0), 3)
    d["tint"] = round(_f("tint", "tint", -1.0, 1.0, 0.0), 3)
    d["sharpen"] = round(_f("sharpen", "sharpen", 0.0, 2.0, 0.0), 3)

    grid = _i(
        "pixelSnapGrid" if "pixelSnapGrid" in raw else "pixelGrid",
        "pixel_snap_grid" if "pixel_snap_grid" in raw else "pixel_grid",
        0,
        128,
        0,
    )
    d["pixel_snap_grid"] = grid if grid in ALLOWED_PIXEL_GRIDS else min(ALLOWED_PIXEL_GRIDS, key=lambda g: abs(g - grid))
    pcols = _i("paletteColors", "palette_colors", 0, 64, 0)
    d["palette_colors"] = 0 if pcols <= 0 else max(4, min(64, pcols))

    d["outline_px"] = _i("outlinePx", "outline_px", 0, 4, 0)
    has_omode = "outlineMode" in raw or "outline_mode" in raw
    raw_omode = raw.get("outlineMode") if "outlineMode" in raw else raw.get("outline_mode")
    if has_omode and raw_omode is not None and str(raw_omode).strip() != "":
        omode = str(raw_omode).strip().lower()
        if omode not in ALLOWED_OUTLINE_MODES:
            raise ValueError(
                f"Unsupported outline_mode {raw_omode!r}; allowed: {', '.join(ALLOWED_OUTLINE_MODES)}"
            )
        d["outline_mode"] = omode
    else:
        d["outline_mode"] = "outer"
    d["protect_interior_ink"] = bool(
        raw.get("protectInteriorInk")
        if "protectInteriorInk" in raw
        else raw.get("protect_interior_ink", False)
    )
    raw_rbox = raw.get("regionBox") if "regionBox" in raw else raw.get("region_box")
    d["region_box"] = _normalize_region_box(raw_rbox)
    ocol = str(raw.get("outlineColor") if "outlineColor" in raw else raw.get("outline_color", "#141820") or "#141820").strip()
    if re.match(r"^#[0-9A-Fa-f]{6}$", ocol):
        d["outline_color"] = ocol.upper()
    else:
        d["outline_color"] = "#141820"

    strokes_in = raw.get("eraseStrokes") if "eraseStrokes" in raw else raw.get("erase_strokes", [])
    clean_strokes: list[dict[str, float]] = []
    if isinstance(strokes_in, list):
        for s in strokes_in[:4000]:
            if not isinstance(s, dict):
                continue
            sx = max(0.0, min(1.0, float(s.get("x", 0.5))))
            sy = max(0.0, min(1.0, float(s.get("y", 0.5))))
            sr = max(0.004, min(0.25, float(s.get("r", 0.04))))
            clean_strokes.append({"x": round(sx, 4), "y": round(sy, 4), "r": round(sr, 4)})
    d["erase_strokes"] = clean_strokes

    d["pivot_x"] = _opt_f("pivotX", "pivot_x", 0.0, 1.0)
    d["pivot_y"] = _opt_f("pivotY", "pivot_y", 0.0, 1.0)
    d["trim_start"] = _i("trimStart", "trim_start", 0, 64, 0)
    d["trim_end"] = _i("trimEnd", "trim_end", 0, 64, 0)

    drops_in = raw.get("dropFrames") if "dropFrames" in raw else raw.get("drop_frames", [])
    if isinstance(drops_in, list):
        d["drop_frames"] = sorted({int(x) for x in drops_in if int(x) >= 0})

    fps_raw = raw.get("fps")
    if fps_raw is not None and fps_raw != "":
        d["fps"] = max(4, min(60, int(fps_raw)))
    if "loop" in raw and raw["loop"] is not None:
        d["loop"] = bool(raw["loop"])
    return d


# --- Image Processing Pipeline ---

def _apply_erase_strokes(arr: np.ndarray, strokes: list[dict[str, float]], hard_edge: bool = False) -> np.ndarray:
    if not strokes:
        return arr
    h, w = arr.shape[:2]
    min_dim = float(max(1, min(w, h)))
    alpha = arr[:, :, 3].astype(np.float32)
    for st in strokes:
        cx = st["x"] * (w - 1)
        cy = st["y"] * (h - 1)
        rad = max(1.0, st["r"] * min_dim)
        x0 = max(0, int(np.floor(cx - rad)))
        x1 = min(w, int(np.ceil(cx + rad)) + 1)
        y0 = max(0, int(np.floor(cy - rad)))
        y1 = min(h, int(np.ceil(cy + rad)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy = np.arange(y0, y1, dtype=np.float32)[:, None]
        xx = np.arange(x0, x1, dtype=np.float32)[None, :]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        sub = alpha[y0:y1, x0:x1]
        if hard_edge:
            alpha[y0:y1, x0:x1] = np.where(dist <= rad, 0.0, sub)
        else:
            fade = np.clip((dist - rad * 0.78) / max(1.0, rad * 0.22), 0.0, 1.0)
            alpha[y0:y1, x0:x1] = sub * np.where(dist <= rad, fade, 1.0)
    out = arr.copy()
    out[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    return out


def _defringe_rgba(arr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return arr
    out = arr.astype(np.float32).copy()
    alpha = out[:, :, 3]
    interior = alpha >= 210.0
    if not interior.any():
        return arr

    # Propagate pure interior colors outward into semi-transparent edge halo pixels (zero-padded; no canvas wrap)
    h, w = alpha.shape
    filled = out[:, :, :3].copy()
    valid = interior.copy()
    for _ in range(3):
        pad_f = np.pad(filled, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        pad_v = np.pad(valid, ((1, 1), (1, 1)), mode="constant", constant_values=False).astype(np.float32)
        acc = np.zeros_like(filled)
        wt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y0, y1 = 1 - dy, h + 1 - dy
            x0, x1 = 1 - dx, w + 1 - dx
            sh_c = pad_f[y0:y1, x0:x1]
            sh_v = pad_v[y0:y1, x0:x1]
            acc += sh_c * sh_v[:, :, None]
            wt += sh_v
        update = (~valid) & (wt > 0)
        filled[update] = acc[update] / wt[update, None]
        valid = valid | update

    rim = (alpha > 0) & (alpha < 225.0)
    # Preserve saturated luminous glow / emissive pixels along the rim
    rgb_f = out[:, :, :3]
    cmax = rgb_f.max(axis=2)
    cmin = rgb_f.min(axis=2)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    glow_keep = (sat > 0.45) & (cmax > 160.0)
    eff_rim = rim & (~glow_keep)
    out[eff_rim, :3] = out[eff_rim, :3] * (1.0 - strength) + filled[eff_rim] * strength
    out[alpha == 0, :3] = 0.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_color_grade(rgb: np.ndarray, hue_shift: float, sat: float, bright: float, contrast: float) -> np.ndarray:
    if abs(hue_shift) < 1e-3 and abs(sat - 1.0) < 1e-3 and abs(bright - 1.0) < 1e-3 and abs(contrast - 1.0) < 1e-3:
        return rgb
    f = rgb.astype(np.float32) / 255.0

    if abs(hue_shift) >= 1e-3 or abs(sat - 1.0) >= 1e-3:
        r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin

        h = np.zeros_like(cmax)
        mask_r = (delta > 1e-6) & (cmax == r)
        mask_g = (delta > 1e-6) & (cmax == g)
        mask_b = (delta > 1e-6) & (cmax == b)
        h[mask_r] = ((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0
        h[mask_g] = ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0
        h[mask_b] = ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0
        h = (h / 6.0 + (hue_shift / 360.0)) % 1.0

        s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
        s = np.clip(s * sat, 0.0, 1.0)
        v = cmax

        h6 = h * 6.0
        sector = np.floor(h6).astype(np.int32) % 6
        rem = h6 - np.floor(h6)
        p = v * (1.0 - s)
        q = v * (1.0 - s * rem)
        t = v * (1.0 - s * (1.0 - rem))

        ro = np.select([sector == i for i in range(6)], [v, q, p, p, t, v], default=v)
        go = np.select([sector == i for i in range(6)], [t, v, v, q, p, p], default=v)
        bo = np.select([sector == i for i in range(6)], [p, p, t, v, v, q], default=v)
        f = np.stack([ro, go, bo], axis=2)

    if abs(bright - 1.0) >= 1e-3:
        f = f * bright
    if abs(contrast - 1.0) >= 1e-3:
        f = (f - 0.5) * contrast + 0.5
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


def _apply_pixel_quantize(arr: np.ndarray, grid: int, palette_colors: int) -> np.ndarray:
    im = Image.fromarray(arr, "RGBA")
    orig_w, orig_h = im.size
    if grid > 0:
        # Preserve original aspect ratio instead of squashing wide/tall sprites into a square grid
        scale = float(grid) / float(max(1, orig_w, orig_h))
        gw = max(4, int(round(orig_w * scale)))
        gh = max(4, int(round(orig_h * scale)))
        rs_rgb, rs_a = birefnet_cutout.resize_premultiplied_rgba(arr[:, :, :3], arr[:, :, 3], (gw, gh))
        s_arr = np.dstack([rs_rgb, np.where(rs_a >= 120, 255, 0).astype(np.uint8)])
        s_arr[s_arr[:, :, 3] == 0, :3] = 0
        im = Image.fromarray(s_arr, "RGBA").resize((orig_w, orig_h), Image.Resampling.NEAREST)

    if palette_colors > 0:
        cur = np.asarray(im, dtype=np.uint8).copy()
        rgb_im = Image.fromarray(cur[:, :, :3], "RGB").quantize(
            colors=palette_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        ).convert("RGB")
        q_rgb = np.asarray(rgb_im, dtype=np.uint8)
        cur[:, :, :3] = np.where(cur[:, :, 3:4] > 0, q_rgb, 0)
        return cur
    return np.asarray(im, dtype=np.uint8)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = str(hex_color or "#141820").strip().lstrip("#")
    if len(cleaned) != 6:
        return (20, 24, 32)
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return (20, 24, 32)


def _apply_outline_rgba(arr: np.ndarray, outline_px: int, mode: str, hex_color: str) -> np.ndarray:
    """Apply crisp 1..4px outer ink, auto-dark, or upper-rim contrast outline around opaque foreground."""
    px = int(outline_px or 0)
    if px <= 0:
        return arr
    alpha = arr[:, :, 3]
    interior = alpha > 128
    if not interior.any():
        return arr

    # Dilate binary interior mask cleanly using morphological MaxFilter
    a_bin = Image.fromarray(np.where(interior, 255, 0).astype(np.uint8), "L")
    ksize = max(3, px * 2 + 1)
    dilated_im = a_bin.filter(ImageFilter.MaxFilter(ksize))
    ring = (np.asarray(dilated_im, dtype=np.uint8) > 128) & (~interior)

    out = arr.copy()
    if mode == "auto_dark":
        mean_rgb = arr[:, :, :3][interior].mean(axis=0)
        col = np.clip(mean_rgb * 0.24, 8, 64).astype(np.uint8)
        out[ring, :3] = col
        out[ring, 3] = 255
        return out

    if mode == "rim_light":
        # Thin dark 1px outer ring for terrain separation + cool rim highlight along upper-exposed interior edge
        base_dil = a_bin.filter(ImageFilter.MaxFilter(max(3, min(ksize, 5))))
        thin_ring = (np.asarray(base_dil, dtype=np.uint8) > 128) & (~interior)
        r_col, g_col, b_col = _hex_to_rgb(hex_color)
        out[thin_ring, 0] = r_col
        out[thin_ring, 1] = g_col
        out[thin_ring, 2] = b_col
        out[thin_ring, 3] = 255
        # Upper edge: interior pixels whose pixel directly above (or 2px above) is transparent
        up1 = np.roll(interior, 1, axis=0)
        up1[0, :] = False
        up_edge = interior & (~up1)
        if px >= 2:
            up2 = np.roll(interior, 2, axis=0)
            up2[:2, :] = False
            up_edge = up_edge | (interior & (~up2))
        rim_target = np.array([232.0, 244.0, 255.0], dtype=np.float32)
        blend = out[up_edge, :3].astype(np.float32) * 0.48 + rim_target * 0.52
        out[up_edge, :3] = np.clip(blend, 0, 255).astype(np.uint8)
        return out

    # "outer", "inner", or "both"
    r_col, g_col, b_col = _hex_to_rgb(hex_color)
    if mode in ("inner", "both"):
        fg = alpha > ALPHA_BBOX_THRESHOLD
        eroded_im = a_bin.filter(ImageFilter.MinFilter(ksize))
        eroded = np.asarray(eroded_im, dtype=np.uint8) > 128
        inner_ring = fg & (~eroded)
        out[inner_ring, 0] = r_col
        out[inner_ring, 1] = g_col
        out[inner_ring, 2] = b_col
        if mode == "inner":
            return out

    out[ring, 0] = r_col
    out[ring, 1] = g_col
    out[ring, 2] = b_col
    out[ring, 3] = 255
    return out


def _auto_center(im: Image.Image, pad_margin: int, preserve_size: tuple[int, int] | None) -> Image.Image:
    w, h = preserve_size if preserve_size else im.size
    rgba = im.convert("RGBA")
    alpha = rgba.getchannel("A")
    bbox = alpha.point(lambda a: 255 if a > 12 else 0).getbbox()
    if not bbox:
        return rgba.resize((w, h), Image.Resampling.LANCZOS)
    cropped = rgba.crop(bbox)
    cw, ch = cropped.size
    box_w = max(8, w - pad_margin * 2)
    box_h = max(8, h - pad_margin * 2)
    if cw > box_w or ch > box_h:
        scale = min(box_w / cw, box_h / ch)
        cropped = cropped.resize((max(1, round(cw * scale)), max(1, round(ch * scale))), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.alpha_composite(cropped, ((w - cropped.width) // 2, (h - cropped.height) // 2))
    return out


def apply_image_refinements(
    im: Image.Image,
    ops: dict[str, Any],
    *,
    preserve_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Apply deterministic non-destructive RGBA cleanup, color grading, and pixel snapping."""
    rgba = im.convert("RGBA")
    orig_arr = np.asarray(rgba, dtype=np.uint8)
    arr = orig_arr.copy()
    ink_guard_mask: np.ndarray | None = None
    if ops.get("protect_interior_ink"):
        a_orig = Image.fromarray(np.where(orig_arr[:, :, 3] > 160, 255, 0).astype(np.uint8), "L")
        inner_core = np.asarray(a_orig.filter(ImageFilter.MinFilter(5)), dtype=np.uint8) > 128
        luma = (
            0.299 * orig_arr[:, :, 0].astype(np.float32)
            + 0.587 * orig_arr[:, :, 1].astype(np.float32)
            + 0.114 * orig_arr[:, :, 2].astype(np.float32)
        )
        ink_guard_mask = inner_core & (luma < 56.0)

    # 1. Freehand erase strokes
    arr = _apply_erase_strokes(arr, ops.get("erase_strokes") or [], hard_edge=bool(ops.get("pixel_snap_grid")))

    # 2. Alpha erosion (trim edge halos)
    erode_px = int(ops.get("alpha_erode_px") or 0)
    if erode_px > 0:
        a_im = Image.fromarray(arr[:, :, 3], "L").filter(ImageFilter.MinFilter(2 * erode_px + 1))
        arr[:, :, 3] = np.asarray(a_im, dtype=np.uint8)

    # 3. Color defringe into semi-transparent boundary
    arr = _defringe_rgba(arr, float(ops.get("defringe_strength") or 0.0))

    # 4. Alpha cutoff threshold
    thresh = int(ops.get("alpha_threshold") or 0)
    if thresh > 0:
        arr[:, :, 3] = np.where(arr[:, :, 3] < thresh, 0, arr[:, :, 3]).astype(np.uint8)

    # 5. Color grading (Hue / Sat / Brightness / Contrast)
    arr[:, :, :3] = _apply_color_grade(
        arr[:, :, :3],
        float(ops.get("hue_shift") or 0.0),
        float(ops.get("saturation") or 1.0),
        float(ops.get("brightness") or 1.0),
        float(ops.get("contrast") or 1.0),
    )
    arr[arr[:, :, 3] == 0, :3] = 0

    # 5b. Advanced tone curves, temperature & sharpen (lazy import to prevent circular import)
    if (
        abs(float(ops.get("gamma", 1.0)) - 1.0) >= 1e-3
        or int(ops.get("black_point", 0)) > 0
        or int(ops.get("white_point", 255)) < 255
        or abs(float(ops.get("shadows", 0.0))) >= 1e-3
        or abs(float(ops.get("midtones", 0.0))) >= 1e-3
        or abs(float(ops.get("highlights", 0.0))) >= 1e-3
        or abs(float(ops.get("temperature", 0.0))) >= 1e-3
        or abs(float(ops.get("tint", 0.0))) >= 1e-3
        or float(ops.get("sharpen", 0.0)) >= 1e-3
    ):
        try:
            from studio_runtime import pixel_editor as _pe  # noqa: PLC0415
        except ImportError:
            import pixel_editor as _pe  # type: ignore[no-redef]
        curved = _pe.apply_advanced_corrections(Image.fromarray(arr, "RGBA"), ops)
        arr = np.asarray(curved, dtype=np.uint8).copy()

    # 6. Optional pixel-grid snap + palette quantization
    grid = int(ops.get("pixel_snap_grid") or 0)
    pcols = int(ops.get("palette_colors") or 0)
    if grid > 0 or pcols > 0:
        arr = _apply_pixel_quantize(arr, grid, pcols)

    # 7. Optional sprite outline / contrast rim
    o_px = int(ops.get("outline_px") or 0)
    if o_px > 0:
        arr = _apply_outline_rgba(
            arr,
            o_px,
            str(ops.get("outline_mode") or "outer"),
            str(ops.get("outline_color") or "#141820"),
        )

    if ink_guard_mask is not None and ink_guard_mask.any() and arr.shape == orig_arr.shape:
        arr[ink_guard_mask] = orig_arr[ink_guard_mask]

    out = Image.fromarray(arr, "RGBA")
    if ops.get("auto_center_trim"):
        out = _auto_center(out, int(ops.get("pad_margin") or 8), preserve_size=preserve_size or im.size)
    elif preserve_size and out.size != preserve_size:
        out = out.resize(preserve_size, Image.Resampling.NEAREST if grid > 0 else Image.Resampling.LANCZOS)
    if ops.get("region_box"):
        out = _enforce_region_box(rgba, out, ops.get("region_box"))
    return out


# --- Sheet & Frame Helpers ---

def _extract_job_anim_frames(sheet_path: Path, anim_json_path: Path | None) -> tuple[list[Image.Image], dict[str, Any]]:
    with Image.open(sheet_path) as sh:
        sheet = sh.convert("RGBA")
    meta: dict[str, Any] = {}
    if anim_json_path and anim_json_path.is_file():
        try:
            meta = json.loads(anim_json_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    frames_meta = meta.get("frames") if isinstance(meta.get("frames"), list) else []
    if not frames_meta:
        cw = max(1, min(sheet.width, sheet.height))
        cols = max(1, sheet.width // cw)
        rows = max(1, sheet.height // cw)
        frames_meta = [
            {"index": r * cols + c, "x": c * cw, "y": r * cw, "w": cw, "h": cw}
            for r in range(rows)
            for c in range(cols)
        ]
        meta = {
            "formatVersion": 1,
            "name": sheet_path.stem[:-len("_sheet")] if sheet_path.stem.endswith("_sheet") else sheet_path.stem,
            "spriteSheet": sheet_path.name,
            "cellWidth": cw,
            "cellHeight": cw,
            "columns": cols,
            "rows": rows,
            "frameCount": len(frames_meta),
            "fps": int(meta.get("fps") or 12),
            "loop": bool(meta.get("loop", True)),
            "anchor": str(meta.get("anchor") or "bottom-center"),
            "frames": frames_meta,
        }
    frames = [sheet.crop((int(f["x"]), int(f["y"]), int(f["x"]) + int(f["w"]), int(f["y"]) + int(f["h"]))) for f in frames_meta]
    return frames, meta


def _filter_frames_with_indices(
    frames: list[Image.Image], ops: dict[str, Any]
) -> tuple[list[Image.Image], list[int]]:
    n = len(frames)
    if n == 0:
        return frames, []
    ts = int(ops.get("trim_start") or 0)
    te = int(ops.get("trim_end") or 0)
    drops = set(ops.get("drop_frames") or [])
    if ts + te >= n:
        raise ValueError(f"Trim range ({ts} + {te}) removes all {n} frames")
    end_idx = n - te
    kept_indices = [i for i in range(ts, end_idx) if i not in drops]
    if not kept_indices:
        raise ValueError("Frame drops leave 0 frames remaining")
    return [frames[i] for i in kept_indices], kept_indices


def _filter_frames(frames: list[Image.Image], ops: dict[str, Any]) -> list[Image.Image]:
    kept, _ = _filter_frames_with_indices(frames, ops)
    return kept


def _merge_preserved_frame_meta(
    packed_frames: list[dict[str, Any]],
    src_frames: list[dict[str, Any]] | None,
    kept_indices: list[int],
    *,
    fps_val: float,
    tick_rate: int = 60,
    gif_frames: list[Image.Image] | None = None,
    frames_dir: Path | None = None,
    updated_frames: list[Image.Image] | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Preserve timing/phase/anchor metadata across Workbench edits and refresh GIF delays & per-frame PNGs."""
    src_list = list(src_frames or [])
    eff_fps = max(1.0, float(fps_val or 12.0))
    eff_tr = max(12, int(tick_rate or 60))
    default_ms = max(16, int(round(1000.0 / eff_fps)))
    merged_out: list[dict[str, Any]] = []
    gif_durs_ms: list[int] = []
    elapsed_ticks = 0

    for out_idx, pf in enumerate(packed_frames):
        merged = dict(pf)
        src_idx = kept_indices[out_idx] if out_idx < len(kept_indices) else out_idx
        src_fr = src_list[src_idx] if 0 <= src_idx < len(src_list) and isinstance(src_list[src_idx], dict) else {}
        for key in (
            "duration",
            "duration_ms",
            "durationMs",
            "durationTicks",
            "duration_ticks",
            "phase",
            "anchor",
            "sourceFrame",
            "sourceIndex",
            "boundaryOpaquePixels",
            "frameFile",
        ):
            if src_fr.get(key) is not None:
                merged[key] = src_fr[key]
        raw_tk = merged.get("durationTicks") if merged.get("durationTicks") is not None else merged.get("duration_ticks")
        if raw_tk is not None:
            tk_int = max(1, int(raw_tk))
            merged["tickStart"] = elapsed_ticks
            merged["tickEnd"] = elapsed_ticks + tk_int
            elapsed_ticks += tk_int
            ms_val = max(16, int(round(tk_int * 1000.0 / float(eff_tr))))
        elif merged.get("durationMs") is not None or merged.get("duration_ms") is not None:
            raw_m = merged.get("durationMs") if merged.get("durationMs") is not None else merged.get("duration_ms")
            ms_val = max(16, int(round(float(raw_m))))
        elif merged.get("duration") is not None:
            ms_val = max(16, int(round(float(merged["duration"]) * (1000.0 / eff_fps))))
        else:
            ms_val = default_ms
        gif_durs_ms.append(ms_val)
        if frames_dir is not None and frames_dir.is_dir():
            rel_name = f"frame_{out_idx:03d}.png"
            merged["frameFile"] = f"{frames_dir.name}/{rel_name}"
        if updated_frames is not None and out_idx < len(updated_frames):
            uf_im = updated_frames[out_idx]
            merged["alphaBbox"] = _compute_alpha_bbox(uf_im)
            merged["sha256"] = _hash_rgba_image(uf_im)
        merged_out.append(merged)

    if frames_dir is not None and frames_dir.is_dir() and gif_frames is not None:
        # Clean up stale trailing frames when frames were trimmed
        for stale in frames_dir.glob("frame_*.png"):
            try:
                stale.unlink()
            except OSError:
                pass
    return merged_out, gif_durs_ms


def _pack_sheet_and_gif(
    frames: list[Image.Image],
    *,
    fps: int,
    loop: bool,
    cols_limit: int = 8,
    gif_bg: tuple[int, int, int] = (14, 18, 24),
) -> tuple[Image.Image, list[Image.Image], int, int, list[dict[str, int]]]:
    n = len(frames)
    cw, ch = frames[0].size
    cols = max(1, min(cols_limit, n))
    rows = max(1, math.ceil(n / cols))
    sheet = Image.new("RGBA", (cw * cols, ch * rows), (0, 0, 0, 0))
    fmeta: list[dict[str, int]] = []
    gif_frames: list[Image.Image] = []
    for i, fr in enumerate(frames):
        c = i % cols
        r = i // cols
        x, y = c * cw, r * ch
        sheet.alpha_composite(fr, (x, y))
        fmeta.append({"index": i, "x": x, "y": y, "w": cw, "h": ch})
        bg = Image.new("RGBA", (cw, ch), (*gif_bg, 255))
        bg.alpha_composite(fr)
        gif_frames.append(bg.convert("RGB"))
    return sheet, gif_frames, cols, rows, fmeta


def _build_frames_board(frames: list[Image.Image], *, cols_limit: int = 4, pad: int = 8) -> Image.Image:
    """Build a dark-matte diagnostic storyboard contact sheet mirroring the refined animation frames."""
    if not frames:
        return Image.new("RGBA", (64, 64), (20, 24, 32, 255))
    n = len(frames)
    cw, ch = frames[0].size
    cols = max(1, min(cols_limit, n))
    rows = max(1, math.ceil(n / cols))
    bw = cols * cw + (cols + 1) * pad
    bh = rows * ch + (rows + 1) * pad
    board = Image.new("RGBA", (bw, bh), (20, 24, 32, 255))
    for i, fr in enumerate(frames):
        c = i % cols
        r = i // cols
        board.alpha_composite(fr.convert("RGBA"), (pad + c * (cw + pad), pad + r * (ch + pad)))
    return board


# --- Job Refinements Store & Still Resolution ---

def _load_job_refinements(job_dir: Path) -> dict[str, Any]:
    rp = job_dir / "refinements.json"
    if rp.is_file():
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"schema_version": 1, "items": {}}


def get_job_item_pivot(job_dir: Path, item_id: str) -> tuple[float | None, float | None]:
    data = _load_job_refinements(job_dir)
    rec = (data.get("items") or {}).get(item_id) or {}
    ops = rec.get("ops") or {}
    px = ops.get("pivot_x")
    py = ops.get("pivot_y")
    return (float(px) if px is not None else None, float(py) if py is not None else None)


def _find_job_still_file(job_dir: Path, item_id: str) -> tuple[str, Path]:
    raw_ref = str(item_id or "").strip()
    name = raw_ref[len("still:"):] if raw_ref.startswith("still:") else raw_ref
    if name.lower().endswith(".png"):
        cand_name = Path(name).name
        direct = (job_dir / cand_name).resolve()
        try:
            direct.relative_to(job_dir.resolve())
        except ValueError as exc:
            raise ValueError(f"Invalid item_id filename: {item_id!r}") from exc
        if direct.is_file():
            m_cut = STILL_CUTOUT_RE.match(cand_name)
            m_raw = STILL_RAW_RE.match(cand_name)
            stem_name = m_cut.group(1) if m_cut else (m_raw.group(1) if m_raw else direct.stem)
            return f"still:{stem_name}", direct
        m_cut = STILL_CUTOUT_RE.match(cand_name)
        m_raw = STILL_RAW_RE.match(cand_name)
        if m_cut:
            name = m_cut.group(1)
        elif m_raw:
            name = m_raw.group(1)
        else:
            name = Path(cand_name).stem

    asset_id = f"still:{name}"
    cutout_cand: Path | None = None
    raw_cand: Path | None = None
    stem_cand: Path | None = None
    for p in sorted(job_dir.glob("*.png"), key=lambda x: x.stat().st_mtime):
        if p.name.startswith("_") or p.name.endswith(("_sheet.png", "_frames_board.png", "_facing_left.png")) or "_rr" in p.stem:
            continue
        if p.stem == name:
            stem_cand = p
        m_cut = STILL_CUTOUT_RE.match(p.name)
        if m_cut and m_cut.group(1) == name:
            cutout_cand = p
            continue
        m_raw = STILL_RAW_RE.match(p.name)
        if m_raw and m_raw.group(1) == name:
            raw_cand = p
    chosen = cutout_cand or raw_cand or stem_cand
    if chosen is None or not chosen.is_file():
        raise FileNotFoundError(f"Still '{name}' not found in job {job_dir.name}")
    return asset_id, chosen


def _backup_key(target_type: str, item_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{target_type}__{item_id}").strip("_")
    return safe[:96] or "target"


# --- Target Inspection, Preview, Apply, & Revert ---

def _resolve_target_context(roots: dict[str, Path], target: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(target, dict):
        raise ValueError("Target must be a JSON object")
    ttype = str(target.get("target_type") or target.get("targetType") or "").strip()
    if ttype not in VALID_TARGET_TYPES:
        raise ValueError(f"Unsupported target_type {ttype!r}; allowed: {sorted(VALID_TARGET_TYPES)}")
    source_id = _validate_id(target.get("source_id") or target.get("sourceId"), "source_id")
    raw_item = str(target.get("item_id") or target.get("itemId") or "").strip()

    if ttype == "job_still":
        if not raw_item:
            raise ValueError("item_id is required for job_still")
        jdir = _safe_child_dir(roots["jobs_root"], source_id, "source_id")
        if not jdir.is_dir():
            raise FileNotFoundError(f"Job not found: {source_id}")
        asset_id, img_path = _find_job_still_file(jdir, raw_item)
        bdir = jdir / "_originals" / _backup_key(ttype, asset_id)
        stored = ((_load_job_refinements(jdir).get("items") or {}).get(asset_id)) or {}
        return {
            "target_type": ttype,
            "source_id": source_id,
            "item_id": asset_id,
            "label": f"{source_id} / {asset_id}",
            "root_dir": jdir,
            "backup_dir": bdir,
            "image_path": img_path,
            "saved_ops": stored.get("ops") or default_ops(),
            "can_revert": (bdir / img_path.name).is_file() and not (bdir / "_reverted.flag").is_file(),
            "is_sequence": False,
        }

    if ttype == "job_animation":
        if not raw_item:
            raise ValueError("item_id is required for job_animation")
        jdir = _safe_child_dir(roots["jobs_root"], source_id, "source_id")
        if not jdir.is_dir():
            raise FileNotFoundError(f"Job not found: {source_id}")
        name = raw_item[len("anim:"):] if raw_item.startswith("anim:") else raw_item
        name = _validate_id(name, "item_id")
        asset_id = f"anim:{name}"
        sheet_path = (jdir / f"{name}_sheet.png").resolve()
        try:
            sheet_path.relative_to(jdir.resolve())
        except ValueError as exc:
            raise ValueError(f"Unsafe animation path for {name!r}") from exc
        if not sheet_path.is_file():
            raise FileNotFoundError(f"Animation sheet not found for '{name}' in {source_id}")
        anim_json = jdir / f"{name}_animation.json"
        bdir = jdir / "_originals" / _backup_key(ttype, asset_id)
        stored = ((_load_job_refinements(jdir).get("items") or {}).get(asset_id)) or {}
        return {
            "target_type": ttype,
            "source_id": source_id,
            "item_id": asset_id,
            "anim_name": name,
            "label": f"{source_id} / {asset_id}",
            "root_dir": jdir,
            "backup_dir": bdir,
            "sheet_path": sheet_path,
            "anim_json_path": anim_json,
            "gif_path": jdir / f"{name}_preview.gif",
            "board_path": jdir / f"{name}_frames_board.png",
            "saved_ops": stored.get("ops") or default_ops(),
            "can_revert": (bdir / sheet_path.name).is_file() and not (bdir / "_reverted.flag").is_file(),
            "is_sequence": True,
        }

    if ttype == "world_component":
        if not raw_item:
            raise ValueError("item_id is required for world_component")
        worlds_root = roots["worlds_root"]
        kit = world_kit.get_world_kit(worlds_root, source_id)
        if kit is None:
            raise FileNotFoundError(f"World kit not found: {source_id}")
        kdir = world_kit.safe_world_dir(worlds_root, source_id)
        comp = next((c for c in kit.get("components", []) if c["id"] == raw_item), None)
        if comp is None:
            raise FileNotFoundError(f"World component {raw_item!r} not found in {source_id}")
        img_path = (kdir / comp["file"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"World component image missing: {comp['file']}")
        bdir = kdir / "_originals" / _backup_key(ttype, raw_item)
        return {
            "target_type": ttype,
            "source_id": source_id,
            "item_id": raw_item,
            "label": f"{kit['name']} / {comp['name']}",
            "root_dir": kdir,
            "backup_dir": bdir,
            "image_path": img_path,
            "kit": kit,
            "comp": comp,
            "saved_ops": comp.get("refinement_ops") or default_ops(),
            "can_revert": (bdir / img_path.name).is_file() and not (bdir / "_reverted.flag").is_file(),
            "is_sequence": False,
        }

    if ttype == "ui_component":
        if not raw_item:
            raise ValueError("item_id is required for ui_component")
        ui_root = roots["ui_kits_root"]
        kit = ui_kit.get_ui_kit(ui_root, source_id)
        if kit is None:
            raise FileNotFoundError(f"UI kit not found: {source_id}")
        kdir = ui_kit.safe_kit_dir(ui_root, source_id)
        comp = next((c for c in kit.get("components", []) if c["id"] == raw_item), None)
        if comp is None:
            raise FileNotFoundError(f"UI component {raw_item!r} not found in {source_id}")
        img_path = (kdir / comp["file"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"UI component image missing: {comp['file']}")
        bdir = kdir / "_originals" / _backup_key(ttype, raw_item)
        return {
            "target_type": ttype,
            "source_id": source_id,
            "item_id": raw_item,
            "label": f"{kit['name']} / {comp['name']}",
            "root_dir": kdir,
            "backup_dir": bdir,
            "image_path": img_path,
            "kit": kit,
            "comp": comp,
            "saved_ops": comp.get("refinement_ops") or default_ops(),
            "can_revert": (bdir / img_path.name).is_file() and not (bdir / "_reverted.flag").is_file(),
            "is_sequence": False,
        }

    if ttype == "directional_direction":
        if not raw_item:
            raise ValueError("item_id (direction id) is required for directional_direction")
        dir_root = roots.get("dir_kits_root")
        if dir_root is None:
            raise ValueError("dir_kits_root is required for directional_direction")
        kit = directional_character.get_directional_kit(dir_root, source_id)
        if kit is None:
            raise FileNotFoundError(f"Directional character kit not found: {source_id}")
        kdir = directional_character.safe_dir_kit_dir(dir_root, source_id)
        drec = next((d for d in kit.get("directions", []) if d["direction"] == raw_item), None)
        if drec is None:
            raise FileNotFoundError(f"Direction {raw_item!r} not found in {source_id}")
        img_path = (kdir / drec["file"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"Direction sprite missing: {drec['file']}")
        bdir = kdir / "_originals" / _backup_key(ttype, raw_item)
        return {
            "target_type": ttype,
            "source_id": source_id,
            "item_id": raw_item,
            "label": f"{kit['name']} / {raw_item.upper()}",
            "root_dir": kdir,
            "backup_dir": bdir,
            "image_path": img_path,
            "kit": kit,
            "comp": drec,
            "saved_ops": drec.get("refinement_ops") or default_ops(),
            "can_revert": (bdir / img_path.name).is_file() and not (bdir / "_reverted.flag").is_file(),
            "is_sequence": False,
        }

    if ttype == "directional_clip":
        if not raw_item:
            raise ValueError("item_id (clip name) is required for directional_clip")
        dir_root = roots.get("dir_kits_root")
        if dir_root is None:
            raise ValueError("dir_kits_root is required for directional_clip")
        kit = directional_character.get_directional_kit(dir_root, source_id)
        if kit is None:
            raise FileNotFoundError(f"Directional character kit not found: {source_id}")
        kdir = directional_character.safe_dir_kit_dir(dir_root, source_id)
        crec = next((c for c in kit.get("clips", []) if c["clip_name"] == raw_item), None)
        if crec is None:
            raise FileNotFoundError(f"Directional clip {raw_item!r} not found in {source_id}")
        sheet_path = (kdir / crec["sheet_file"]).resolve()
        anim_json = (kdir / crec["anim_json_file"]).resolve()
        if not sheet_path.is_file():
            raise FileNotFoundError(f"Clip sheet missing: {crec['sheet_file']}")
        bdir = kdir / "_originals" / _backup_key(ttype, raw_item)
        return {
            "target_type": ttype,
            "source_id": source_id,
            "item_id": raw_item,
            "label": f"{kit['name']} / {raw_item}",
            "root_dir": kdir,
            "backup_dir": bdir,
            "sheet_path": sheet_path,
            "anim_json_path": anim_json,
            "gif_path": (kdir / crec["gif_file"]).resolve() if crec.get("gif_file") else (sheet_path.with_name(f"{raw_item}_preview.gif")),
            "kit": kit,
            "clip": crec,
            "saved_ops": crec.get("refinement_ops") or default_ops(),
            "can_revert": (bdir / sheet_path.name).is_file() and not (bdir / "_reverted.flag").is_file(),
            "is_sequence": True,
        }

    # vfx_kit
    vfx_root = roots["vfx_root"]
    kit = vfx_kit.get_vfx_kit(vfx_root, source_id)
    if kit is None:
        raise FileNotFoundError(f"VFX kit not found: {source_id}")
    kdir = vfx_kit.safe_vfx_dir(vfx_root, source_id)
    bdir = kdir / "_originals" / _backup_key("vfx_kit", source_id)
    return {
        "target_type": ttype,
        "source_id": source_id,
        "item_id": source_id,
        "label": f"{kit['name']} (VFX)",
        "root_dir": kdir,
        "backup_dir": bdir,
        "kit": kit,
        "saved_ops": kit.get("refinement_ops") or default_ops(),
        "can_revert": (bdir / "vfx_orig_meta.json").is_file() and not (bdir / "_reverted.flag").is_file(),
        "is_sequence": True,
    }


def _load_working_source_frames(ctx: dict[str, Any]) -> tuple[list[Image.Image], dict[str, Any]]:
    """Load working source (post-inpaint base if present, else backup original, else current file)."""
    bdir = ctx["backup_dir"]
    ttype = ctx["target_type"]
    if ttype in ("job_still", "world_component", "ui_component", "directional_direction"):
        ip_base = bdir / f"_inpaint_base_{ctx['image_path'].name}"
        if ip_base.is_file():
            src = ip_base
        elif ctx["can_revert"]:
            src = bdir / ctx["image_path"].name
        else:
            src = ctx["image_path"]
        with Image.open(src) as im:
            return [im.convert("RGBA")], {}
    if ttype in ("job_animation", "directional_clip"):
        ip_sh = bdir / f"_inpaint_base_{ctx['sheet_path'].name}"
        ip_aj = bdir / f"_inpaint_base_{ctx['anim_json_path'].name}"
        if ip_sh.is_file():
            sh = ip_sh
            aj = ip_aj if ip_aj.is_file() else (
                (bdir / ctx["anim_json_path"].name) if (ctx["can_revert"] and (bdir / ctx["anim_json_path"].name).is_file()) else ctx["anim_json_path"]
            )
        else:
            sh = (bdir / ctx["sheet_path"].name) if ctx["can_revert"] else ctx["sheet_path"]
            aj = (bdir / ctx["anim_json_path"].name) if (ctx["can_revert"] and (bdir / ctx["anim_json_path"].name).is_file()) else ctx["anim_json_path"]
        return _extract_job_anim_frames(sh, aj if aj.is_file() else None)

    # vfx_kit
    ip_meta = bdir / "_inpaint_base_vfx_meta.json"
    if ip_meta.is_file():
        meta = json.loads(ip_meta.read_text(encoding="utf-8"))
        frames = []
        for rel in meta["frame_files"]:
            fp = bdir / f"_inpaint_base_{Path(rel).name}"
            if not fp.is_file():
                fp = bdir / Path(rel).name
            with Image.open(fp) as im:
                frames.append(im.convert("RGBA"))
        return frames, meta
    if ctx["can_revert"]:
        meta = json.loads((bdir / "vfx_orig_meta.json").read_text(encoding="utf-8"))
        rels = meta["frame_files"]
        frames = []
        for rel in rels:
            with Image.open(bdir / Path(rel).name) as im:
                frames.append(im.convert("RGBA"))
        return frames, meta
    kit = ctx["kit"]
    kdir = ctx["root_dir"]
    frames = []
    for rel in kit.get("frame_files", []):
        with Image.open(kdir / rel) as im:
            frames.append(im.convert("RGBA"))
    return frames, {
        "frame_count": kit["frame_count"],
        "cols": kit["cols"],
        "rows": kit["rows"],
        "fps": kit["fps"],
        "loop": kit["loop"],
        "frame_files": list(kit.get("frame_files", [])),
    }


def _current_pivot_for_ctx(ctx: dict[str, Any]) -> tuple[float, float]:
    saved = ctx.get("saved_ops") or {}
    if saved.get("pivot_x") is not None and saved.get("pivot_y") is not None:
        return float(saved["pivot_x"]), float(saved["pivot_y"])
    ttype = ctx["target_type"]
    if ttype == "world_component" and ctx.get("comp"):
        c = ctx["comp"]
        if c.get("pivot_x") is not None and c.get("pivot_y") is not None:
            return float(c["pivot_x"]), float(c["pivot_y"])
    if ttype == "vfx_kit" and ctx.get("kit"):
        k = ctx["kit"]
        if k.get("pivot_x") is not None and k.get("pivot_y") is not None:
            return float(k["pivot_x"]), float(k["pivot_y"])
    if ttype in ("job_still", "job_animation"):
        return 0.5, 1.0  # Existing Godot default offset corresponds to bottom-center
    return 0.5, 0.5


def inspect_target(
    roots: dict[str, Path],
    target: dict[str, Any],
    *,
    frame_index: int = 0,
    include_images: bool = True,
) -> dict[str, Any]:
    ctx = _resolve_target_context(roots, target)
    orig_frames, seq_meta = _load_working_source_frames(ctx)
    cur_frames = orig_frames
    if ctx["target_type"] in ("job_still", "world_component", "ui_component", "directional_direction"):
        with Image.open(ctx["image_path"]) as im:
            disp = im.convert("RGBA")
        orig_im = orig_frames[0]
    elif ctx["target_type"] in ("job_animation", "directional_clip"):
        c_frames, c_meta = _extract_job_anim_frames(ctx["sheet_path"], ctx["anim_json_path"] if ctx["anim_json_path"].is_file() else None)
        cur_frames = c_frames
        seq_meta = c_meta
        idx = max(0, min(len(cur_frames) - 1, int(frame_index)))
        disp = cur_frames[idx]
        orig_im = orig_frames[min(idx, len(orig_frames) - 1)]
    else:
        kit = ctx["kit"]
        cur_frames = []
        for rel in kit.get("frame_files", []):
            with Image.open(ctx["root_dir"] / rel) as im:
                cur_frames.append(im.convert("RGBA"))
        idx = max(0, min(len(cur_frames) - 1, int(frame_index)))
        disp = cur_frames[idx]
        orig_im = orig_frames[min(idx, len(orig_frames) - 1)]
        seq_meta = {
            "fps": kit["fps"],
            "loop": kit["loop"],
            "frameCount": kit["frame_count"],
        }

    px, py = _current_pivot_for_ctx(ctx)
    qa_info = None
    if ctx["target_type"] == "world_component":
        comp = ctx["comp"]
        qa_info = {"score": comp.get("qa_score"), "grade": comp.get("qa_grade"), "flags": comp.get("qa_flags", []), "seam_delta": comp.get("seam_delta")}
    elif ctx["target_type"] == "vfx_kit":
        qa_info = ctx["kit"].get("qa_summary")
    elif ctx["target_type"] == "ui_component":
        qa_info = ctx["kit"].get("qa_summary")
    elif ctx["target_type"] in ("directional_direction", "directional_clip"):
        qa_info = ctx["kit"].get("qa_summary")

    hist_summary = version_history.get_history_summary(ctx)
    res_info: dict[str, Any] = {
        "ok": True,
        "target_type": ctx["target_type"],
        "source_id": ctx["source_id"],
        "item_id": ctx["item_id"],
        "label": ctx["label"],
        "width": disp.width,
        "height": disp.height,
        "alpha_bbox": _compute_alpha_bbox(disp),
        "current_sha256": _hash_rgba_image(disp),
        "is_sequence": ctx["is_sequence"],
        "orig_frame_count": len(orig_frames),
        "frame_count": len(cur_frames),
        "fps": int(seq_meta.get("fps") or 12) if ctx["is_sequence"] else None,
        "loop": bool(seq_meta.get("loop", True)) if ctx["is_sequence"] else None,
        "pivot_x": px,
        "pivot_y": py,
        "can_revert": ctx["can_revert"],
        "saved_ops": normalize_refinement_ops(ctx["saved_ops"]),
        "qa": qa_info,
        **hist_summary,
    }
    if include_images:
        res_info["original_png_b64"] = _encode_png_b64(orig_im)
        res_info["current_png_b64"] = _encode_png_b64(disp)
        res_info["frame_thumbs_b64"] = [_encode_png_b64(fr) for fr in cur_frames[:48]] if ctx["is_sequence"] else []
    return res_info


def preview_target(
    roots: dict[str, Path],
    target: dict[str, Any],
    ops_raw: dict[str, Any] | None,
    *,
    frame_index: int = 0,
) -> dict[str, Any]:
    ctx = _resolve_target_context(roots, target)
    ops = normalize_refinement_ops(ops_raw)
    orig_frames, _ = _load_working_source_frames(ctx)
    if ctx["is_sequence"]:
        kept = _filter_frames(orig_frames, ops)
        idx = max(0, min(len(kept) - 1, int(frame_index)))
        orig_im = kept[idx]
        refined = apply_image_refinements(orig_im, ops, preserve_size=orig_im.size)
        kept_count = len(kept)
    else:
        orig_im = orig_frames[0]
        refined = apply_image_refinements(orig_im, ops)
        kept_count = 1

    r_arr = np.asarray(refined, dtype=np.uint8)
    fg_pct = round(float((r_arr[:, :, 3] > 20).mean()) * 100.0, 2)
    return {
        "ok": True,
        "target_type": ctx["target_type"],
        "source_id": ctx["source_id"],
        "item_id": ctx["item_id"],
        "width": refined.width,
        "height": refined.height,
        "frame_count": kept_count,
        "foreground_pct": fg_pct,
        "original_png_b64": _encode_png_b64(orig_im),
        "preview_png_b64": _encode_png_b64(refined),
    }


def _ensure_backup(ctx: dict[str, Any]) -> None:
    bdir = ctx["backup_dir"]
    flag_p = bdir / "_reverted.flag"
    if flag_p.is_file():
        flag_p.unlink(missing_ok=True)
    ttype = ctx["target_type"]
    if ttype in ("job_still", "ui_component", "world_component", "directional_direction"):
        if (bdir / ctx["image_path"].name).is_file():
            return
    elif ttype in ("job_animation", "directional_clip"):
        if (bdir / ctx["sheet_path"].name).is_file():
            return
    elif (bdir / "vfx_orig_meta.json").is_file():
        return
    if ctx["can_revert"]:
        return
    bdir.mkdir(parents=True, exist_ok=True)
    ttype = ctx["target_type"]
    if ttype in ("job_still", "ui_component"):
        shutil.copy2(ctx["image_path"], bdir / ctx["image_path"].name)
    elif ttype == "directional_direction":
        shutil.copy2(ctx["image_path"], bdir / ctx["image_path"].name)
        ts = ctx["root_dir"] / str(ctx["kit"].get("turnaround_sheet_file") or "assets/turnaround_sheet.png")
        if ts.is_file():
            shutil.copy2(ts, bdir / ts.name)
    elif ttype == "directional_clip":
        shutil.copy2(ctx["sheet_path"], bdir / ctx["sheet_path"].name)
        for p in (ctx["anim_json_path"], ctx["gif_path"]):
            if p.is_file():
                shutil.copy2(p, bdir / p.name)
        crec = ctx["clip"]
        _write_json_atomic(bdir / "clip_orig_meta.json", {
            "frame_count": crec.get("frame_count"),
            "fps": crec.get("fps"),
            "loop": crec.get("loop"),
        })
    elif ttype == "world_component":
        shutil.copy2(ctx["image_path"], bdir / ctx["image_path"].name)
        kdir = ctx["root_dir"]
        if ctx["item_id"] in ("tile_primary", "tile_secondary"):
            for extra in (
                "assets/tiles/atlas_autotile.png",
                "assets/tiles/atlas_blob.png",
                "assets/tiles/atlas_iso.png",
                "assets/tiles/tile_variant_a.png",
                "assets/tiles/tile_variant_b.png",
            ):
                ep = kdir / extra
                if ep.is_file():
                    shutil.copy2(ep, bdir / ep.name)
    elif ttype == "job_animation":
        shutil.copy2(ctx["sheet_path"], bdir / ctx["sheet_path"].name)
        for p in (ctx["anim_json_path"], ctx["gif_path"], ctx["board_path"]):
            if p.is_file():
                shutil.copy2(p, bdir / p.name)
    else:
        kdir = ctx["root_dir"]
        kit = ctx["kit"]
        for rel in kit.get("frame_files", []):
            src = kdir / rel
            if src.is_file():
                shutil.copy2(src, bdir / src.name)
        for extra_rel in (kit.get("sheet_file"), kit.get("gif_file")):
            if extra_rel and (kdir / extra_rel).is_file():
                shutil.copy2(kdir / extra_rel, bdir / Path(extra_rel).name)
        _write_json_atomic(bdir / "vfx_orig_meta.json", {
            "frame_count": kit["frame_count"],
            "cols": kit["cols"],
            "rows": kit["rows"],
            "fps": kit["fps"],
            "loop": kit["loop"],
            "frame_files": list(kit.get("frame_files", [])),
            "pivot_x": kit.get("pivot_x"),
            "pivot_y": kit.get("pivot_y"),
        })


def _rebuild_world_derived_atlas(kdir: Path, kit: dict[str, Any]) -> None:
    p_path = kdir / "assets" / "tiles" / "tile_primary.png"
    s_path = kdir / "assets" / "tiles" / "tile_secondary.png"
    if p_path.is_file() and s_path.is_file():
        persp_mode = str(kit.get("perspective") or "top_down").strip().lower()
        is_px = bool(kit.get("pixel_crisp", False))
        ts = int(kit["tile_size"])
        with Image.open(p_path) as pim, Image.open(s_path) as sim:
            atlas, var_a, var_b = world_kit.build_autotile_atlas(pim, sim, ts, pixel_crisp=is_px)
            blob_atlas = world_kit.build_blob_autotile_atlas(pim, sim, ts, perspective=persp_mode, pixel_crisp=is_px)
            iso_atlas = world_kit.build_isometric_tile_atlas(pim, sim, ts, pixel_crisp=is_px) if persp_mode == "isometric" else None
        _save_png_atomic(atlas, kdir / "assets" / "tiles" / "atlas_autotile.png")
        _save_png_atomic(blob_atlas, kdir / "assets" / "tiles" / "atlas_blob.png")
        if iso_atlas is not None:
            _save_png_atomic(iso_atlas, kdir / "assets" / "tiles" / "atlas_iso.png")
        _save_png_atomic(var_a, kdir / "assets" / "tiles" / "tile_variant_a.png")
        _save_png_atomic(var_b, kdir / "assets" / "tiles" / "tile_variant_b.png")


def _summarize_refine_label(ops: dict[str, Any]) -> str:
    tags: list[str] = []
    if int(ops.get("alpha_erode_px") or 0) > 0 or float(ops.get("defringe_strength") or 0) > 0:
        tags.append("alpha")
    if abs(float(ops.get("hue_shift") or 0)) > 0.1 or abs(float(ops.get("saturation") or 1.0) - 1.0) > 0.01:
        tags.append("color")
    if abs(float(ops.get("gamma", 1.0)) - 1.0) > 0.01 or abs(float(ops.get("shadows", 0.0))) > 0.01 or abs(float(ops.get("highlights", 0.0))) > 0.01 or float(ops.get("sharpen", 0.0)) > 0.01:
        tags.append("curves")
    if int(ops.get("outline_px") or 0) > 0:
        tags.append(f"outline {int(ops['outline_px'])}px")
    if int(ops.get("pixel_snap_grid") or 0) > 0 or int(ops.get("palette_colors") or 0) > 0:
        tags.append("pixel/palette")
    if ops.get("erase_strokes"):
        tags.append("erase")
    if int(ops.get("trim_start") or 0) > 0 or int(ops.get("trim_end") or 0) > 0 or ops.get("drop_frames"):
        tags.append("trim")
    return f"Refine ({', '.join(tags[:3])})" if tags else "Refine Settings"


def _invalidate_stale_materials(ctx: dict[str, Any]) -> None:
    """Remove stale derived material maps/previews when the underlying target sprite/sheet changes."""
    mdir = Path(ctx["root_dir"]) / "_materials" / _backup_key(ctx["target_type"], ctx["item_id"])
    if mdir.is_dir():
        shutil.rmtree(mdir, ignore_errors=True)


def reset_visual_refinement_ops_keep_pivot(
    roots: dict[str, Path],
    ctx: dict[str, Any],
    now: str | None = None,
) -> dict[str, Any]:
    """Reset visual slider/pixel/erase refinement_ops after baking a new base image while preserving pivots."""
    ttype = ctx["target_type"]
    old_ops = dict(ctx.get("saved_ops") or {})
    clean_ops = default_ops()
    if old_ops.get("pivot_x") is not None:
        clean_ops["pivot_x"] = old_ops["pivot_x"]
    if old_ops.get("pivot_y") is not None:
        clean_ops["pivot_y"] = old_ops["pivot_y"]
    if old_ops.get("fps") is not None:
        clean_ops["fps"] = old_ops["fps"]
    if old_ops.get("loop") is not None:
        clean_ops["loop"] = old_ops["loop"]

    ts = now or _now_iso()
    if ttype in ("job_still", "job_animation"):
        jdir = ctx["root_dir"]
        refs = _load_job_refinements(jdir)
        items = refs.setdefault("items", {})
        prev_rec = items.get(ctx["item_id"]) or {}
        prev_ops = prev_rec.get("ops") or {}
        if prev_ops.get("pivot_x") is not None:
            clean_ops["pivot_x"] = prev_ops["pivot_x"]
        if prev_ops.get("pivot_y") is not None:
            clean_ops["pivot_y"] = prev_ops["pivot_y"]
        items[ctx["item_id"]] = {"ops": clean_ops, "updated_at": ts}
        _write_json_atomic(jdir / "refinements.json", refs)
    elif ttype in ("world_component", "ui_component"):
        comp = next((c for c in ctx["kit"].get("components", []) if c.get("id") == ctx["item_id"]), None)
        if comp is not None:
            comp["refinement_ops"] = clean_ops
    elif ttype == "directional_direction":
        drec = next((d for d in ctx["kit"].get("directions", []) if d.get("direction") == ctx["item_id"]), None)
        if drec is not None:
            drec["refinement_ops"] = clean_ops
    elif ttype == "directional_clip":
        crec = next((c for c in ctx["kit"].get("clips", []) if c.get("clip_name") == ctx["item_id"]), None)
        if crec is not None:
            crec["refinement_ops"] = clean_ops
    else:
        ctx["kit"]["refinement_ops"] = clean_ops
    ctx["saved_ops"] = clean_ops
    return clean_ops


_REFINEMENT_ROUTING_KEYS = frozenset({"target_type", "source_id", "item_id", "target", "ops"})
_VALID_REFINEMENT_OP_KEYS = frozenset({
    *default_ops().keys(),
    "alphaErodePx", "alphaErode", "alpha_erode",
    "alphaThreshold", "alphaCutoff", "alpha_cutoff",
    "defringeStrength",
    "autoCenterTrim",
    "padMargin",
    "hueShift",
    "blackPoint", "whitePoint",
    "pixelSnapGrid", "pixelGrid", "pixel_grid",
    "paletteColors",
    "outlinePx", "outlineMode", "outlineColor",
    "eraseStrokes",
    "pivotX", "pivotY",
    "trimStart", "trimEnd",
    "dropFrames",
    "protectInteriorInk", "protect_interior_ink",
    "regionBox", "region_box",
})


def apply_target(
    roots: dict[str, Path],
    target: dict[str, Any],
    ops_raw: dict[str, Any] | None,
    *,
    qa_runner: Any | None = None,
    include_images: bool = True,
    operation_id: str = "",
) -> dict[str, Any]:
    ctx = _resolve_target_context(roots, target)
    clean_op = str(operation_id or "").strip()
    with resource_locks.resource_lock(f"workbench:{ctx['backup_dir']}"):
        replay = _recover_or_replay_operation(
            roots, ctx, target, clean_op, include_images=include_images, qa_runner=qa_runner
        )
        if replay is not None:
            return replay
        if isinstance(ops_raw, dict):
            unknown = sorted(str(k) for k in ops_raw.keys() if k not in _REFINEMENT_ROUTING_KEYS and k not in _VALID_REFINEMENT_OP_KEYS)
            if unknown:
                raise ValueError(
                    f"Unknown refine_asset op(s): {', '.join(unknown)}. Nest valid ops inside 'ops' or use valid refinement op keys."
                )
        ops = normalize_refinement_ops(ops_raw)
        _ensure_backup(ctx)
        ctx["can_revert"] = True
        hist_before = version_history.ensure_initial_version(ctx)
        pre_cursor = int(hist_before.get("cursor", 0))
        pre_rgba_sha = _primary_live_rgba_sha256(ctx)
        orig_frames, seq_meta = _load_working_source_frames(ctx)
        ttype = ctx["target_type"]
        now = _now_iso()
        mirrored_targets: list[str] = []
        lbl = _summarize_refine_label(ops)
        refined_frames: list[Image.Image] = []
        diff_metrics: dict[str, Any] | None = None

        if ttype == "job_still":
            refined = apply_image_refinements(orig_frames[0], ops)
            diff_metrics = _compute_pixel_diff_metrics(orig_frames[0], refined, ops.get("region_box"))
            if clean_op:
                _begin_op_journal(
                    ctx["backup_dir"],
                    clean_op,
                    action="refine",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=_hash_rgba_image(refined),
                    version_details={"ops": ops},
                    receipt_meta={"applied": True, "approval_reset": True, "effective_ops": ops, "diff_metrics": diff_metrics},
                )
            _save_png_atomic(refined, ctx["image_path"])
            jdir = ctx["root_dir"]
            refs = _load_job_refinements(jdir)
            refs.setdefault("items", {})[ctx["item_id"]] = {"ops": ops, "updated_at": now}
            _write_json_atomic(jdir / "refinements.json", refs)
            version_history.reset_target_approval(ctx, "refine", now)
            if int(ops.get("trim_start") or 0) > 0 or int(ops.get("trim_end") or 0) > 0 or ops.get("drop_frames"):
                try:
                    from studio_runtime import animation_timeline  # noqa: PLC0415
                except ImportError:
                    import animation_timeline  # type: ignore[no-redef]
                try:
                    animation_timeline.remap_timeline_after_filter(roots, target, len(orig_frames), ops)
                except Exception:
                    pass
            if qa_runner:
                qa_runner(jdir)
        elif ttype == "job_animation":
            kept, kept_indices = _filter_frames_with_indices(orig_frames, ops)
            cell_size = orig_frames[0].size
            refined_frames = [apply_image_refinements(fr, ops, preserve_size=cell_size) for fr in kept]
            fps_val = int(ops["fps"]) if ops.get("fps") is not None else int(seq_meta.get("fps") or 12)
            loop_val = bool(ops["loop"]) if ops.get("loop") is not None else bool(seq_meta.get("loop", True))
            sheet, gif_frames, cols, rows, fmeta = _pack_sheet_and_gif(refined_frames, fps=fps_val, loop=loop_val, cols_limit=max(1, len(refined_frames)))
            diff_metrics = _compute_pixel_diff_metrics(orig_frames[0], refined_frames[0], ops.get("region_box")) if refined_frames else None
            if clean_op:
                _begin_op_journal(
                    ctx["backup_dir"],
                    clean_op,
                    action="refine",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=_hash_rgba_image(sheet),
                    version_details={"ops": ops},
                    receipt_meta={
                        "applied": True,
                        "approval_reset": True,
                        "effective_ops": ops,
                        **({"diff_metrics": diff_metrics} if diff_metrics is not None else {}),
                    },
                )
            if ctx.get("board_path"):
                _save_png_atomic(_build_frames_board(refined_frames), ctx["board_path"])
            anim_stem = ctx["anim_json_path"].name[:-len("_animation.json")] if ctx["anim_json_path"].name.endswith("_animation.json") else ctx["anim_json_path"].stem
            frames_subdir = ctx["root_dir"] / f"{anim_stem}_frames"
            merged_fmeta, gif_durs = _merge_preserved_frame_meta(
                fmeta,
                seq_meta.get("frames") or [],
                kept_indices,
                fps_val=float(fps_val),
                tick_rate=int(seq_meta.get("tickRate") or 60),
                gif_frames=gif_frames,
                frames_dir=frames_subdir,
                updated_frames=refined_frames,
            )
            if frames_subdir.is_dir():
                for idx_r, rf in enumerate(refined_frames):
                    _save_png_atomic(rf, frames_subdir / f"frame_{idx_r:03d}.png")
            _invalidate_stale_anim_review_media(ctx["root_dir"], anim_stem)
            gif_frames[0].save(
                ctx["gif_path"],
                save_all=True,
                append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
                duration=gif_durs if len(gif_durs) == len(gif_frames) else max(16, int(round(1000.0 / fps_val))),
                loop=0 if loop_val else 1,
            )
            new_meta = {
                **seq_meta,
                "columns": cols,
                "rows": rows,
                "frameCount": len(refined_frames),
                "fps": fps_val,
                "loop": loop_val,
                "frames": merged_fmeta,
            }
            if any(f.get("durationTicks") is not None for f in merged_fmeta):
                new_meta["totalTicks"] = sum(int(f.get("durationTicks") or 1) for f in merged_fmeta)
            if ops.get("pivot_x") is not None and ops.get("pivot_y") is not None:
                new_meta["pivotX"] = ops["pivot_x"]
                new_meta["pivotY"] = ops["pivot_y"]
                new_meta["pivot_x"] = ops["pivot_x"]
                new_meta["pivot_y"] = ops["pivot_y"]
            _write_json_atomic(ctx["anim_json_path"], new_meta)
            _save_png_atomic(sheet, ctx["sheet_path"])
            jdir = ctx["root_dir"]
            refs = _load_job_refinements(jdir)
            refs.setdefault("items", {})[ctx["item_id"]] = {"ops": ops, "updated_at": now}
            _write_json_atomic(jdir / "refinements.json", refs)
            version_history.reset_target_approval(ctx, "refine", now)
            if int(ops.get("trim_start") or 0) > 0 or int(ops.get("trim_end") or 0) > 0 or ops.get("drop_frames"):
                try:
                    from studio_runtime import animation_timeline  # noqa: PLC0415
                except ImportError:
                    import animation_timeline  # type: ignore[no-redef]
                try:
                    animation_timeline.remap_timeline_after_filter(roots, target, len(orig_frames), ops)
                except Exception:
                    pass
            if qa_runner:
                qa_runner(jdir)
        elif ttype == "world_component":
            kdir = ctx["root_dir"]
            kit = ctx["kit"]
            comp = next(c for c in kit["components"] if c["id"] == ctx["item_id"])
            preserve = orig_frames[0].size if comp["kind"] in ("tile", "backdrop", "atlas") else None
            refined = apply_image_refinements(orig_frames[0], ops, preserve_size=preserve)
            diff_metrics = _compute_pixel_diff_metrics(orig_frames[0], refined, ops.get("region_box"))
            if clean_op:
                _begin_op_journal(
                    ctx["backup_dir"],
                    clean_op,
                    action="refine",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=_hash_rgba_image(refined),
                    version_details={"ops": ops},
                    receipt_meta={"applied": True, "approval_reset": True, "effective_ops": ops, "diff_metrics": diff_metrics},
                )
            _save_png_atomic(refined, ctx["image_path"])
            comp["width"] = refined.width
            comp["height"] = refined.height
            comp["refinement_ops"] = ops
            comp["pivot_x"] = ops.get("pivot_x")
            comp["pivot_y"] = ops.get("pivot_y")
            if ctx["item_id"] in ("tile_primary", "tile_secondary"):
                _rebuild_world_derived_atlas(kdir, kit)
            kit["updated_at"] = now
            version_history.reset_target_approval(ctx, "refine", now)
            world_kit.run_world_kit_qa(kdir, kit)
            world_kit.save_world_kit_raw(roots["worlds_root"], kit)
            world_kit.write_world_manifest(kdir, kit)
        elif ttype == "ui_component":
            kdir = ctx["root_dir"]
            kit = ctx["kit"]
            comp = next(c for c in kit["components"] if c["id"] == ctx["item_id"])
            refined = apply_image_refinements(orig_frames[0], ops)
            diff_metrics = _compute_pixel_diff_metrics(orig_frames[0], refined, ops.get("region_box"))
            if clean_op:
                _begin_op_journal(
                    ctx["backup_dir"],
                    clean_op,
                    action="refine",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=_hash_rgba_image(refined),
                    version_details={"ops": ops},
                    receipt_meta={"applied": True, "approval_reset": True, "effective_ops": ops, "diff_metrics": diff_metrics},
                )
            _save_png_atomic(refined, ctx["image_path"])
            comp["width"] = refined.width
            comp["height"] = refined.height
            comp["refinement_ops"] = ops
            comp["pivot_x"] = ops.get("pivot_x")
            comp["pivot_y"] = ops.get("pivot_y")
            kit["updated_at"] = now
            version_history.reset_target_approval(ctx, "refine", now)
            ui_kit.run_ui_kit_qa(kdir, kit)
            ui_kit.save_ui_kit_raw(roots["ui_kits_root"], kit)
            ui_kit.write_kit_manifest(kdir, kit)
        elif ttype == "directional_direction":
            kdir = ctx["root_dir"]
            kit = ctx["kit"]
            drec = next(d for d in kit["directions"] if d["direction"] == ctx["item_id"])
            refined = apply_image_refinements(orig_frames[0], ops, preserve_size=orig_frames[0].size)
            diff_metrics = _compute_pixel_diff_metrics(orig_frames[0], refined, ops.get("region_box"))
            if clean_op:
                _begin_op_journal(
                    ctx["backup_dir"],
                    clean_op,
                    action="refine",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=_hash_rgba_image(refined),
                    version_details={"ops": ops},
                    receipt_meta={"applied": True, "approval_reset": True, "effective_ops": ops, "diff_metrics": diff_metrics},
                )
            drec["width"] = refined.width
            drec["height"] = refined.height
            drec["refinement_ops"] = ops
            mirrored_targets = directional_character.propagate_auto_mirror_direction(kdir, kit, ctx["item_id"], refined)
            _save_png_atomic(refined, ctx["image_path"])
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
            version_history.reset_target_approval(ctx, "refine", now)
            directional_character.run_directional_character_qa(kdir, kit)
            directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit)
            directional_character.write_directional_manifest(kdir, kit)
        elif ttype == "directional_clip":
            kdir = ctx["root_dir"]
            kit = ctx["kit"]
            crec = next(c for c in kit["clips"] if c["clip_name"] == ctx["item_id"])
            kept = _filter_frames(orig_frames, ops)
            cell_size = orig_frames[0].size
            refined_frames = [apply_image_refinements(fr, ops, preserve_size=cell_size) for fr in kept]
            fps_val = int(ops["fps"]) if ops.get("fps") is not None else int(seq_meta.get("fps") or crec.get("fps") or 12)
            loop_val = bool(ops["loop"]) if ops.get("loop") is not None else bool(seq_meta.get("loop", crec.get("loop", True)))
            sheet, gif_frames, cols, rows, fmeta = _pack_sheet_and_gif(refined_frames, fps=fps_val, loop=loop_val, cols_limit=4, gif_bg=(27, 30, 36))
            diff_metrics = _compute_pixel_diff_metrics(orig_frames[0], refined_frames[0], ops.get("region_box")) if refined_frames else None
            if clean_op:
                _begin_op_journal(
                    ctx["backup_dir"],
                    clean_op,
                    action="refine",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=_hash_rgba_image(sheet),
                    version_details={"ops": ops},
                    receipt_meta={
                        "applied": True,
                        "approval_reset": True,
                        "effective_ops": ops,
                        **({"diff_metrics": diff_metrics} if diff_metrics is not None else {}),
                    },
                )
            gif_frames[0].save(
                ctx["gif_path"],
                save_all=True,
                append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
                duration=max(30, int(round(1000.0 / fps_val))),
                loop=0 if loop_val else 1,
            )
            new_meta = {**seq_meta, "columns": cols, "rows": rows, "frameCount": len(refined_frames), "fps": fps_val, "loop": loop_val, "frames": fmeta}
            _write_json_atomic(ctx["anim_json_path"], new_meta)
            _save_png_atomic(sheet, ctx["sheet_path"])
            crec["frame_count"] = len(refined_frames)
            crec["fps"] = fps_val
            crec["loop"] = loop_val
            crec["refinement_ops"] = ops
            mirrored_targets = directional_character.propagate_auto_mirror_clip(
                kdir,
                kit,
                ctx["item_id"],
                refined_frames,
                fps=fps_val,
                loop=loop_val,
                seq_meta=seq_meta,
                pack_fn=_pack_sheet_and_gif,
                cols_limit=4,
                gif_bg=(27, 30, 36),
            )
            try:
                from studio_runtime import animation_timeline  # noqa: PLC0415
            except ImportError:
                import animation_timeline  # type: ignore[no-redef]
            if int(ops.get("trim_start") or 0) > 0 or int(ops.get("trim_end") or 0) > 0 or ops.get("drop_frames"):
                try:
                    animation_timeline.remap_timeline_after_filter(roots, target, len(orig_frames), ops)
                except Exception:
                    pass
            for mclip in mirrored_targets:
                try:
                    animation_timeline.mirror_timeline_to_clip(
                        roots,
                        {"target_type": "directional_clip", "source_id": ctx["source_id"], "item_id": ctx["item_id"]},
                        {"target_type": "directional_clip", "source_id": ctx["source_id"], "item_id": mclip},
                    )
                except Exception:
                    pass
            kit["updated_at"] = now
            version_history.reset_target_approval(ctx, "refine", now)
            directional_character.run_directional_character_qa(kdir, kit)
            directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit)
            directional_character.write_directional_manifest(kdir, kit)
        else:
            # vfx_kit
            kdir = ctx["root_dir"]
            kit = ctx["kit"]
            kept = _filter_frames(orig_frames, ops)
            fsz = int(kit["frame_size"])
            refined_frames = [apply_image_refinements(fr, ops, preserve_size=(fsz, fsz)) for fr in kept]
            fps_val = int(ops["fps"]) if ops.get("fps") is not None else int(seq_meta.get("fps") or kit["fps"])
            loop_val = bool(ops["loop"]) if ops.get("loop") is not None else bool(seq_meta.get("loop", kit["loop"]))
            sheet, gif_frames, cols, rows, _ = _pack_sheet_and_gif(refined_frames, fps=fps_val, loop=loop_val, cols_limit=8, gif_bg=(10, 13, 18))
            diff_metrics = _compute_pixel_diff_metrics(orig_frames[0], refined_frames[0], ops.get("region_box")) if refined_frames else None
            if clean_op:
                _begin_op_journal(
                    ctx["backup_dir"],
                    clean_op,
                    action="refine",
                    label=lbl,
                    pre_cursor=pre_cursor,
                    pre_rgba_sha256=pre_rgba_sha,
                    expected_rgba_sha256=_hash_rgba_image(sheet),
                    version_details={"ops": ops},
                    receipt_meta={
                        "applied": True,
                        "approval_reset": True,
                        "effective_ops": ops,
                        **({"diff_metrics": diff_metrics} if diff_metrics is not None else {}),
                    },
                )

            frames_dir = kdir / "assets" / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            for stale in frames_dir.glob("frame_*.png"):
                stale.unlink(missing_ok=True)
            frame_rels: list[str] = []
            for idx, fr in enumerate(refined_frames):
                rel = f"assets/frames/frame_{idx:02d}.png"
                _save_png_atomic(fr, kdir / rel)
                frame_rels.append(rel)

            gif_frames[0].save(
                kdir / str(kit["gif_file"]),
                save_all=True,
                append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
                duration=max(16, int(round(1000.0 / fps_val))),
                loop=0 if loop_val else 1,
            )
            _save_png_atomic(sheet, kdir / str(kit["sheet_file"]))
            kit["frame_count"] = len(refined_frames)
            kit["cols"] = cols
            kit["rows"] = rows
            kit["fps"] = fps_val
            kit["loop"] = loop_val
            kit["frame_files"] = frame_rels
            kit["refinement_ops"] = ops
            kit["pivot_x"] = ops.get("pivot_x")
            kit["pivot_y"] = ops.get("pivot_y")
            kit["updated_at"] = now
            version_history.reset_target_approval(ctx, "refine", now)
            if int(ops.get("trim_start") or 0) > 0 or int(ops.get("trim_end") or 0) > 0 or ops.get("drop_frames"):
                try:
                    from studio_runtime import animation_timeline  # noqa: PLC0415
                except ImportError:
                    import animation_timeline  # type: ignore[no-redef]
                try:
                    animation_timeline.remap_timeline_after_filter(roots, target, len(orig_frames), ops)
                except Exception:
                    pass
            vfx_kit.run_vfx_kit_qa(kdir, kit)
            vfx_kit.save_vfx_kit_raw(roots["vfx_root"], kit)
            vfx_kit.write_vfx_manifest(kdir, kit)

        _invalidate_stale_materials(ctx)
        if clean_op:
            _mark_op_journal_files_committed(ctx["backup_dir"], clean_op)

        receipt_meta: dict[str, Any] = {
            "applied": True,
            "approval_reset": True,
            "effective_ops": ops,
        }
        if diff_metrics is not None:
            receipt_meta["diff_metrics"] = diff_metrics
        if ttype in ("directional_direction", "directional_clip"):
            receipt_meta["auto_mirrored_targets"] = mirrored_targets

        v_details: dict[str, Any] = {"ops": ops}
        if clean_op:
            v_details["operation_id"] = clean_op
            v_details["receipt_meta"] = receipt_meta

        version_history.record_version(ctx, action="refine", label=lbl, details=v_details, operation_id=clean_op)
        info = inspect_target(roots, target, include_images=include_images)
        for mk, mv in receipt_meta.items():
            info[mk] = mv
        if clean_op:
            info["operation_id"] = clean_op
            info["idempotent_replay"] = False
            _save_op_receipt(ctx["backup_dir"], clean_op, info)
            _clear_op_journal(ctx["backup_dir"], clean_op)
        return info


def revert_target(
    roots: dict[str, Path],
    target: dict[str, Any],
    *,
    qa_runner: Any | None = None,
) -> dict[str, Any]:
    ctx = _resolve_target_context(roots, target)
    if not ctx["can_revert"]:
        info = inspect_target(roots, target)
        info["reverted"] = False
        return info

    bdir = ctx["backup_dir"]
    ttype = ctx["target_type"]
    now = _now_iso()

    if ttype in ("job_still", "ui_component"):
        shutil.copy2(bdir / ctx["image_path"].name, ctx["image_path"])
        if ttype == "job_still":
            jdir = ctx["root_dir"]
            refs = _load_job_refinements(jdir)
            (refs.get("items") or {}).pop(ctx["item_id"], None)
            _write_json_atomic(jdir / "refinements.json", refs)
            if qa_runner:
                qa_runner(jdir)
        else:
            kit = ctx["kit"]
            comp = next(c for c in kit["components"] if c["id"] == ctx["item_id"])
            with Image.open(ctx["image_path"]) as im:
                comp["width"], comp["height"] = im.size
            comp.pop("refinement_ops", None)
            comp.pop("pivot_x", None)
            comp.pop("pivot_y", None)
            kit["updated_at"] = now
            ui_kit.run_ui_kit_qa(ctx["root_dir"], kit)
            ui_kit.save_ui_kit_raw(roots["ui_kits_root"], kit)
            ui_kit.write_kit_manifest(ctx["root_dir"], kit)
    elif ttype == "world_component":
        shutil.copy2(bdir / ctx["image_path"].name, ctx["image_path"])
        kdir = ctx["root_dir"]
        if ctx["item_id"] in ("tile_primary", "tile_secondary"):
            for extra in (
                "assets/tiles/atlas_autotile.png",
                "assets/tiles/atlas_blob.png",
                "assets/tiles/atlas_iso.png",
                "assets/tiles/tile_variant_a.png",
                "assets/tiles/tile_variant_b.png",
            ):
                ep = bdir / Path(extra).name
                if ep.is_file():
                    shutil.copy2(ep, kdir / extra)
        kit = ctx["kit"]
        comp = next(c for c in kit["components"] if c["id"] == ctx["item_id"])
        with Image.open(ctx["image_path"]) as im:
            comp["width"], comp["height"] = im.size
        comp.pop("refinement_ops", None)
        comp.pop("pivot_x", None)
        comp.pop("pivot_y", None)
        kit["updated_at"] = now
        world_kit.run_world_kit_qa(kdir, kit)
        world_kit.save_world_kit_raw(roots["worlds_root"], kit)
        world_kit.write_world_manifest(kdir, kit)
    elif ttype == "job_animation":
        shutil.copy2(bdir / ctx["sheet_path"].name, ctx["sheet_path"])
        for p in (ctx["anim_json_path"], ctx["gif_path"], ctx["board_path"]):
            bp = bdir / p.name
            if bp.is_file():
                shutil.copy2(bp, p)
        jdir = ctx["root_dir"]
        anim_stem = ctx["anim_json_path"].name[:-len("_animation.json")] if ctx["anim_json_path"].name.endswith("_animation.json") else ctx["anim_json_path"].stem
        frames_subdir = jdir / f"{anim_stem}_frames"
        if frames_subdir.is_dir():
            rev_frames, _ = _extract_job_anim_frames(ctx["sheet_path"], ctx["anim_json_path"] if ctx["anim_json_path"].is_file() else None)
            for stale in frames_subdir.glob("frame_*.png"):
                stale.unlink(missing_ok=True)
            for idx_rv, rvf in enumerate(rev_frames):
                _save_png_atomic(rvf, frames_subdir / f"frame_{idx_rv:03d}.png")
        _invalidate_stale_anim_review_media(jdir, anim_stem)
        refs = _load_job_refinements(jdir)
        (refs.get("items") or {}).pop(ctx["item_id"], None)
        _write_json_atomic(jdir / "refinements.json", refs)
        if qa_runner:
            qa_runner(jdir)
    elif ttype == "directional_direction":
        kdir = ctx["root_dir"]
        kit = ctx["kit"]
        shutil.copy2(bdir / ctx["image_path"].name, ctx["image_path"])
        ts_rel = str(kit.get("turnaround_sheet_file") or "assets/turnaround_sheet.png")
        bp_ts = bdir / Path(ts_rel).name
        if bp_ts.is_file():
            shutil.copy2(bp_ts, kdir / ts_rel)
        drec = next(d for d in kit["directions"] if d["direction"] == ctx["item_id"])
        with Image.open(ctx["image_path"]) as im:
            drec["width"], drec["height"] = im.size
        drec.pop("refinement_ops", None)
        kit["updated_at"] = now
        directional_character.run_directional_character_qa(kdir, kit)
        directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit)
        directional_character.write_directional_manifest(kdir, kit)
    elif ttype == "directional_clip":
        kdir = ctx["root_dir"]
        kit = ctx["kit"]
        shutil.copy2(bdir / ctx["sheet_path"].name, ctx["sheet_path"])
        for p in (ctx["anim_json_path"], ctx["gif_path"]):
            bp = bdir / p.name
            if bp.is_file():
                shutil.copy2(bp, p)
        crec = next(c for c in kit["clips"] if c["clip_name"] == ctx["item_id"])
        ometa_p = bdir / "clip_orig_meta.json"
        if ometa_p.is_file():
            om = json.loads(ometa_p.read_text(encoding="utf-8"))
            crec["frame_count"] = om.get("frame_count", crec.get("frame_count"))
            crec["fps"] = om.get("fps", crec.get("fps"))
            crec["loop"] = om.get("loop", crec.get("loop"))
        crec.pop("refinement_ops", None)
        kit["updated_at"] = now
        directional_character.run_directional_character_qa(kdir, kit)
        directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit)
        directional_character.write_directional_manifest(kdir, kit)
    else:
        # vfx_kit
        kdir = ctx["root_dir"]
        kit = ctx["kit"]
        orig_meta = json.loads((bdir / "vfx_orig_meta.json").read_text(encoding="utf-8"))
        frames_dir = kdir / "assets" / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for stale in frames_dir.glob("frame_*.png"):
            stale.unlink(missing_ok=True)
        for rel in orig_meta["frame_files"]:
            src = bdir / Path(rel).name
            if src.is_file():
                shutil.copy2(src, kdir / rel)
        for extra_rel in (kit.get("sheet_file"), kit.get("gif_file")):
            if extra_rel and (bdir / Path(extra_rel).name).is_file():
                shutil.copy2(bdir / Path(extra_rel).name, kdir / extra_rel)
        kit["frame_count"] = orig_meta["frame_count"]
        kit["cols"] = orig_meta["cols"]
        kit["rows"] = orig_meta["rows"]
        kit["fps"] = orig_meta["fps"]
        kit["loop"] = orig_meta["loop"]
        kit["frame_files"] = orig_meta["frame_files"]
        kit["pivot_x"] = orig_meta.get("pivot_x")
        kit["pivot_y"] = orig_meta.get("pivot_y")
        kit.pop("refinement_ops", None)
        kit["updated_at"] = now
        vfx_kit.run_vfx_kit_qa(kdir, kit)
        vfx_kit.save_vfx_kit_raw(roots["vfx_root"], kit)
        vfx_kit.write_vfx_manifest(kdir, kit)

    _invalidate_stale_materials(ctx)
    if bdir.is_dir():
        for child in list(bdir.iterdir()):
            if child.is_file() and child.name.startswith("_inpaint_base_"):
                try:
                    child.unlink()
                except OSError:
                    pass
        (bdir / "_reverted.flag").write_text("1", encoding="utf-8")
    if (bdir / "h").is_dir():
        version_history.record_version(ctx, action="revert", label="Revert to Original")
    info = inspect_target(roots, target)
    info["reverted"] = True
    return info
