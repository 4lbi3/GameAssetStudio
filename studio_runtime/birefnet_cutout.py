#!/usr/bin/env python3
"""MIT-licensed BiRefNet ONNX cutout and supersampled game-sprite exporter.

Runs inside game-asset-studio container using onnxruntime on CPU so ComfyUI's
GPU VRAM cache stays untouched. Supports smooth LANCZOS game sprites or
crisp nearest-neighbor quantized pixel art.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
import site
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy import ndimage

DEFAULT_MODEL = Path("/workspace/ComfyUI/models/birefnet/BiRefNet-general-epoch_244.onnx")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INV_255_STD = (1.0 / (255.0 * IMAGENET_STD)).astype(np.float32)
_MEAN_DIV_STD = (IMAGENET_MEAN / IMAGENET_STD).astype(np.float32)
_NVIDIA_DLLS_REGISTERED = False
_DLL_HANDLES: list = []
_SESSION_LOCK = threading.RLock()
_CACHED_SESSIONS: dict[str, ort.InferenceSession] = {}
_CPU_FALLBACK_SESSIONS: dict[str, ort.InferenceSession] = {}


def _register_nvidia_dlls() -> None:
    """Register pip-installed NVIDIA CUDA/cuDNN wheel DLLs on Windows before ORT init."""
    global _NVIDIA_DLLS_REGISTERED
    if _NVIDIA_DLLS_REGISTERED:
        return
    _NVIDIA_DLLS_REGISTERED = True

    extra_paths: list[str] = []
    if sys.platform == "win32":
        roots: list[Path] = [Path(ort.__file__).resolve().parent.parent]
        for sp in site.getsitepackages():
            roots.append(Path(sp))
        user_sp = site.getusersitepackages()
        if user_sp:
            roots.append(Path(user_sp))
        seen_dirs: set[Path] = set()
        for root in roots:
            nv_root = root / "nvidia"
            if not nv_root.is_dir():
                continue
            for bin_dir in sorted(nv_root.glob("*/bin")):
                resolved = bin_dir.resolve()
                if resolved in seen_dirs or not resolved.is_dir():
                    continue
                seen_dirs.add(resolved)
                extra_paths.append(str(resolved))
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(str(resolved)))
                except OSError:
                    pass
        if extra_paths:
            cur_path = os.environ.get("PATH", "")
            os.environ["PATH"] = os.pathsep.join(extra_paths) + (os.pathsep + cur_path if cur_path else "")

    if not extra_paths:
        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            try:
                preload(cuda=True, cudnn=True)
            except Exception:
                pass


def remove_tiny_islands(alpha: np.ndarray, cutoff: int = 24) -> np.ndarray:
    labels, count = ndimage.label(alpha > cutoff, structure=np.ones((3, 3), dtype=bool))
    if not count:
        raise ValueError("BiRefNet produced an empty foreground mask")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    threshold = max(16, math.ceil(areas.max() * 0.001))
    tiny = (areas > 0) & (areas < threshold)
    tiny[0] = False
    out = alpha.copy()
    out[tiny[labels]] = 0
    return out


def estimate_matte_rgb(rgb_arr: np.ndarray, alpha_arr: np.ndarray | None = None) -> np.ndarray:
    """Estimate background matte RGB from 4px border pixels (preferring transparent rim if present)."""
    h, w = rgb_arr.shape[:2]
    b = max(1, min(4, h // 4, w // 4)) if (h >= 4 and w >= 4) else 1
    bmask = np.zeros((h, w), dtype=bool)
    bmask[:b, :] = True
    bmask[-b:, :] = True
    bmask[:, :b] = True
    bmask[:, -b:] = True
    if alpha_arr is not None:
        t_border = bmask & (alpha_arr < 32)
        if int(t_border.sum()) >= 16:
            return np.median(rgb_arr[t_border].astype(np.float32), axis=0).astype(np.float32)
    return np.median(rgb_arr[bmask].astype(np.float32), axis=0).astype(np.float32)


def decontaminate_matte_rgba(
    rgb_arr: np.ndarray,
    alpha_arr: np.ndarray,
    bg_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Unmix matte color bleed from semi-transparent edge pixels and zero transparent RGB."""
    rgb_out = rgb_arr.astype(np.float32).copy()
    alpha = alpha_arr.astype(np.uint8)
    bg = estimate_matte_rgb(rgb_arr, alpha) if bg_rgb is None else np.asarray(bg_rgb, dtype=np.float32).reshape(3)

    h, w = alpha.shape
    interior = alpha >= 235
    filled = rgb_out.copy()
    valid = interior.copy()
    if interior.any():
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
            upd = (~valid) & (wt > 0)
            filled[upd] = acc[upd] / wt[upd, None]
            valid = valid | upd

    rim = (alpha >= 10) & (alpha < 245)
    if rim.any():
        a_rim = (alpha[rim].astype(np.float32) / 255.0)[:, None]
        unmixed = np.clip((rgb_out[rim] - (1.0 - a_rim) * bg[None, :]) / np.maximum(a_rim, 0.15), 0.0, 255.0)
        w_unmix = np.clip((a_rim - 0.12) / 0.38, 0.0, 1.0)
        prop_rim = filled[rim]
        has_prop = valid[rim][:, None]
        blended = np.where(has_prop, w_unmix * unmixed + (1.0 - w_unmix) * prop_rim, unmixed)
        rgb_out[rim] = blended

    rgb_out[alpha == 0] = 0.0
    return np.clip(np.rint(rgb_out), 0.0, 255.0).astype(np.uint8), alpha.copy()


def punch_interior_matte_pockets(
    rgb_arr: np.ndarray,
    alpha_arr: np.ndarray,
    bg_rgb: np.ndarray | None = None,
    *,
    tol: float = 12.0,
    min_area_frac: float = 0.002,
    raw_prob: np.ndarray | None = None,
    raw_prob_max: float = 215.0,
    max_interior_std: float = 3.5,
    min_edge_grad: float = 10.0,
) -> np.ndarray:
    """Clear closed interior background pockets (between legs, handles, underarms) matching the matte color."""
    alpha_out = alpha_arr.copy()
    fg = alpha_out > 24
    fg_count = int(fg.sum())
    if fg_count < 32:
        return alpha_out

    bg = estimate_matte_rgb(rgb_arr, alpha_out) if bg_rgb is None else np.asarray(bg_rgb, dtype=np.float32).reshape(3)
    rgb_f = rgb_arr.astype(np.float32)
    matte_match = np.abs(rgb_f - bg[None, None, :]).max(axis=2) <= float(tol)
    bg_or_open = matte_match | (~fg)
    seed = np.zeros_like(bg_or_open)
    seed[0, :] = bg_or_open[0, :]
    seed[-1, :] = bg_or_open[-1, :]
    seed[:, 0] = bg_or_open[:, 0]
    seed[:, -1] = bg_or_open[:, -1]
    exterior = ndimage.binary_propagation(seed, mask=bg_or_open)

    pockets = matte_match & fg & (~exterior)
    if not pockets.any():
        return alpha_out

    labels, cnt = ndimage.label(pockets, structure=np.ones((3, 3), dtype=bool))
    if cnt <= 0:
        return alpha_out
    areas = np.bincount(labels.ravel())
    min_px = max(16, int(round(fg_count * float(min_area_frac))))
    max_px = max(min_px, int(round(fg_count * 0.45)))
    struct_3x3 = np.ones((3, 3), dtype=bool)
    raw_p = np.asarray(raw_prob, dtype=np.float32) if raw_prob is not None else None

    for cid in range(1, cnt + 1):
        area = int(areas[cid])
        if area < min_px or area >= max_px:
            continue
        comp = labels == cid
        if float(rgb_f[comp].std(axis=0).max()) >= float(max_interior_std):
            continue
        if raw_p is not None and float(np.percentile(raw_p[comp], 75)) > float(raw_prob_max):
            continue
        ring = ndimage.binary_dilation(comp, structure=struct_3x3) & (~comp) & fg
        if ring.any():
            ring_diff = np.abs(rgb_f[ring] - bg[None, :]).max(axis=1)
            if float(np.percentile(ring_diff, 75)) < float(min_edge_grad):
                continue
        alpha_out[comp] = 0
    return alpha_out


def heal_pixel_art_interior_holes(
    rgb_arr: np.ndarray,
    alpha_arr: np.ndarray,
    bg_rgb: np.ndarray | None = None,
    *,
    max_hole_frac: float = 0.08,
    flat_matte_tol: float = 8.0,
    flat_matte_std: float = 6.0,
) -> np.ndarray:
    """Restore dark-interior pixel-art shadows/details dropped out by BiRefNet while keeping large uniform matte gaps."""
    alpha_out = alpha_arr.copy()
    fg = alpha_out > 127
    fg_count = int(fg.sum())
    if fg_count < 32:
        return alpha_out

    filled = ndimage.binary_fill_holes(fg)
    holes = filled & (~fg)
    if not holes.any():
        return alpha_out

    bg = estimate_matte_rgb(rgb_arr, alpha_out) if bg_rgb is None else np.asarray(bg_rgb, dtype=np.float32).reshape(3)
    labels, cnt = ndimage.label(holes, structure=np.ones((3, 3), dtype=bool))
    if cnt <= 0:
        return alpha_out

    max_px = max(4, int(round(fg_count * float(max_hole_frac))))
    genuine_min_px = max(4, int(round(fg_count * 0.008)))
    for lbl in range(1, cnt + 1):
        comp = labels == lbl
        area = int(comp.sum())
        if area > max_px:
            continue
        px = rgb_arr[comp].astype(np.float32)
        median_diff = float(np.median(np.abs(px - bg[None, :]).max(axis=1)))
        px_std = float(px.std())
        if area > genuine_min_px and median_diff <= float(flat_matte_tol) and px_std <= float(flat_matte_std):
            continue
        alpha_out[comp] = 255
    return alpha_out


def resize_premultiplied_rgba(
    rgb_arr: np.ndarray,
    alpha_arr: np.ndarray,
    size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Resize RGBA via premultiplied float32 Lanczos so transparent borders never bleed dark halos."""
    tw = max(1, int(size[0]))
    th = max(1, int(size[1]))
    if rgb_arr.shape[1] == tw and rgb_arr.shape[0] == th:
        out_a = alpha_arr.astype(np.uint8).copy()
        out_rgb = rgb_arr.astype(np.uint8).copy()
        out_rgb[out_a == 0] = 0
        return out_rgb, out_a

    rgb_f = rgb_arr.astype(np.float32)
    a_f = alpha_arr.astype(np.float32)
    a_norm = a_f / 255.0
    pm_resized: list[np.ndarray] = []
    for ch in range(3):
        pm_im = Image.fromarray(rgb_f[:, :, ch] * a_norm, mode="F")
        pm_resized.append(np.asarray(pm_im.resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32))
    a_rs = np.asarray(Image.fromarray(a_f, mode="F").resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32)
    a_rs = np.clip(a_rs, 0.0, 255.0)
    a_u8 = np.rint(a_rs).astype(np.uint8)
    denom = np.maximum(a_rs / 255.0, 1e-4)
    rgb_rs = np.stack([pm_resized[c] / denom for c in range(3)], axis=2)
    rgb_u8 = np.clip(np.rint(rgb_rs), 0.0, 255.0).astype(np.uint8)
    rgb_u8[a_u8 == 0] = 0
    return rgb_u8, a_u8


def create_session(model_path: Path = DEFAULT_MODEL) -> ort.InferenceSession:
    if not model_path.is_file():
        raise FileNotFoundError(f"BiRefNet ONNX model missing: {model_path}")
    if os.environ.get("STUDIO_GPU_PROFILE") == "laptop-6gb":
        try:
            from studio_runtime.laptop_models import FILES
        except ModuleNotFoundError as exc:
            if exc.name != "studio_runtime":
                raise
            from laptop_models import FILES

        approved = FILES["birefnet_lite"]
        if model_path.name != Path(approved["rel_dest"]).name or model_path.stat().st_size != approved["expected_bytes"]:
            raise ValueError("laptop-6gb requires the catalog BiRefNet Lite checkpoint")
        with model_path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != approved["sha256"]:
                raise ValueError("BiRefNet Lite SHA-256 mismatch. Verify it in the Studio Model Library.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    _register_nvidia_dlls()
    avail = set(ort.get_available_providers())
    preferred: list[Any] = []
    if "CUDAExecutionProvider" in avail:
        preferred.append(
            (
                "CUDAExecutionProvider",
                {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": True,
                    "arena_extend_strategy": "kSameAsRequested",
                },
            )
        )
    if "DmlExecutionProvider" in avail:
        preferred.append("DmlExecutionProvider")
    if "CPUExecutionProvider" in avail or not preferred:
        preferred.append("CPUExecutionProvider")

    try:
        sess = ort.InferenceSession(str(model_path), providers=preferred)
    except Exception:
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    print(f"[BiRefNet] ORT provider: {active}")
    return sess


def get_cached_session(model_path: Path = DEFAULT_MODEL) -> ort.InferenceSession:
    """Return thread-safe process-cached BiRefNet session; call release_cached_session() before heavy ComfyUI VRAM phases."""
    key = str(Path(model_path).resolve())
    with _SESSION_LOCK:
        sess = _CACHED_SESSIONS.get(key)
        if sess is None:
            sess = create_session(model_path)
            _CACHED_SESSIONS[key] = sess
        return sess


def release_cached_session(model_path: Path | None = None) -> None:
    """Release cached BiRefNet GPU session(s) so ComfyUI diffusion has uncontested VRAM."""
    with _SESSION_LOCK:
        if model_path is None:
            _CACHED_SESSIONS.clear()
        else:
            _CACHED_SESSIONS.pop(str(Path(model_path).resolve()), None)
    gc.collect()


def predict_alpha_birefnet(
    image: Image.Image,
    model_path: Path = DEFAULT_MODEL,
    infer_size: int = 1024,
    session: ort.InferenceSession | None = None,
) -> Image.Image:
    sess = session or create_session(model_path)

    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    out_name = sess.get_outputs()[-1].name
    in_shape = getattr(in_meta, "shape", None)
    eff_h = int(infer_size)
    eff_w = int(infer_size)
    if isinstance(in_shape, (list, tuple)) and len(in_shape) >= 4:
        sh_h, sh_w = in_shape[2], in_shape[3]
        if isinstance(sh_h, int) and sh_h > 0:
            eff_h = sh_h
        if isinstance(sh_w, int) and sh_w > 0:
            eff_w = sh_w

    rgb = image.convert("RGB")
    resized = rgb.resize((eff_w, eff_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32).copy()
    arr *= _INV_255_STD
    arr -= _MEAN_DIV_STD
    nchw = np.transpose(arr, (2, 0, 1))[None, ...]

    try:
        raw_pred = sess.run([out_name], {in_name: nchw})[0]
    except Exception:
        active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
        if active == "CPUExecutionProvider":
            raise
        print(f"[BiRefNet] {active} failed at runtime; falling back to CPUExecutionProvider")
        fallback_key = str(Path(model_path).resolve())
        cpu_sess = _CPU_FALLBACK_SESSIONS.get(fallback_key)
        if cpu_sess is None:
            cpu_sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            _CPU_FALLBACK_SESSIONS[fallback_key] = cpu_sess
        raw_pred = cpu_sess.run([out_name], {in_name: nchw})[0]
    mask = np.squeeze(raw_pred).astype(np.float32)
    if mask.ndim != 2:
        mask = np.squeeze(mask[0])

    if float(mask.min()) < 0.0 or float(mask.max()) > 1.0:
        mask = 1.0 / (1.0 + np.exp(-np.clip(mask, -60.0, 60.0)))

    mask_u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    alpha_im = Image.fromarray(mask_u8, mode="L").resize(image.size, Image.Resampling.BILINEAR)
    return alpha_im


def export_clean_sprite(
    src_path: Path,
    dst_path: Path,
    model_path: Path,
    export_size: int = 512,
    pad_margin: int = 16,
    pixel_art_grid: int = 0,
    pixel_colors: int = 48,
    session: ort.InferenceSession | None = None,
    anchor: str = "center",
    max_upscale: float = 1.0,
) -> dict:
    with Image.open(src_path) as im:
        rgb_in = im.convert("RGB")
        sess = session or create_session(model_path)
        alpha_im = predict_alpha_birefnet(rgb_in, model_path, session=sess)

    raw_alpha_u8 = np.asarray(alpha_im, dtype=np.uint8)
    alpha_arr = remove_tiny_islands(raw_alpha_u8, cutoff=24)
    # Detect silhouettes that touch any outer raw edge before tight-cropping
    border_band = 2
    clipped_edges: list[str] = []
    if alpha_arr.shape[0] > border_band * 2 and alpha_arr.shape[1] > border_band * 2:
        edge_checks = [
            ("top", alpha_arr[:border_band, :] > 24, alpha_arr.shape[1]),
            ("bottom", alpha_arr[-border_band:, :] > 24, alpha_arr.shape[1]),
            ("left", alpha_arr[:, :border_band] > 24, alpha_arr.shape[0]),
            ("right", alpha_arr[:, -border_band:] > 24, alpha_arr.shape[0]),
        ]
        for edge_name, mask_slice, edge_len in edge_checks:
            if edge_name == "bottom" and anchor == "bottom-center":
                continue
            if int(mask_slice.sum()) >= max(4, int(edge_len * 0.015)):
                clipped_edges.append(edge_name)
    # Trim faint alpha halos, punch enclosed matte pockets first (even on dark pixel art), then heal non-matte pinholes
    alpha_arr[alpha_arr < 10] = 0
    rgb_full = np.asarray(rgb_in, dtype=np.uint8)
    bg_rgb = estimate_matte_rgb(rgb_full, alpha_arr)
    alpha_arr = punch_interior_matte_pockets(
        rgb_full,
        alpha_arr,
        bg_rgb,
        tol=12.0,
        min_area_frac=0.0025,
        raw_prob=raw_alpha_u8,
        raw_prob_max=215.0,
    )
    if pixel_art_grid > 0 and float(bg_rgb.mean()) < 72.0:
        alpha_arr = heal_pixel_art_interior_holes(rgb_full, alpha_arr, bg_rgb)
    rgb_clean, alpha_arr = decontaminate_matte_rgba(rgb_full, alpha_arr, bg_rgb)

    ys, xs = np.where(alpha_arr > 24)
    if not len(xs):
        raise ValueError(f"No foreground pixels above threshold in {src_path}")

    x0 = max(0, int(xs.min()) - 6)
    y0 = max(0, int(ys.min()) - 6)
    x1 = min(rgb_in.width, int(xs.max()) + 7)
    y1 = min(rgb_in.height, int(ys.max()) + 7)
    crop_rgb = rgb_clean[y0:y1, x0:x1]
    crop_a = alpha_arr[y0:y1, x0:x1]
    cw, ch = x1 - x0, y1 - y0

    if pixel_art_grid > 0:
        try:
            from studio_runtime import pixel_editor as _pe  # noqa: PLC0415
        except ImportError:
            import pixel_editor as _pe  # type: ignore[no-redef]

        grid_margin = max(2, round(pixel_art_grid * (pad_margin / max(1, export_size))))
        work_span = max(8, pixel_art_grid - grid_margin * 2)
        sc = work_span / float(max(1, cw, ch))
        tw = max(1, int(round(cw * sc)))
        th = max(1, int(round(ch * sc)))
        crop_rgba_im = Image.fromarray(np.dstack([crop_rgb, crop_a]), mode="RGBA")
        px_down = _pe.downsample_pixel_art_native(crop_rgba_im, tw, th, alpha_cutoff=128)
        _, q_list = _pe.quantize_oklab_kcentroid(px_down, n_colors=max(4, int(pixel_colors)), alpha_cutoff=128)
        q_arr = np.asarray(q_list[0], dtype=np.uint8)

        grid_rgb = np.zeros((pixel_art_grid, pixel_art_grid, 3), dtype=np.uint8)
        grid_a = np.zeros((pixel_art_grid, pixel_art_grid), dtype=np.uint8)
        ox = (pixel_art_grid - tw) // 2
        oy = (pixel_art_grid - grid_margin - th) if anchor == "bottom-center" else ((pixel_art_grid - th) // 2)
        oy = max(0, min(pixel_art_grid - th, oy))
        grid_rgb[oy:oy + th, ox:ox + tw] = q_arr[:, :, :3]
        grid_a[oy:oy + th, ox:ox + tw] = q_arr[:, :, 3]
        if (grid_a > 127).any():
            grid_a = remove_tiny_islands(grid_a, cutoff=127)
        grid_rgb[grid_a == 0] = 0
        native_im = _pe.fill_interior_holes(
            Image.fromarray(np.dstack([grid_rgb, grid_a]), mode="RGBA"),
            max_hole_px=max(2, int(round(pixel_art_grid * 0.04))),
        )
        out_im = native_im.resize((export_size, export_size), Image.Resampling.NEAREST) if export_size != pixel_art_grid else native_im
    else:
        max_span = max(16, export_size - pad_margin * 2)
        raw_sc = max_span / float(max(1, cw, ch))
        sc = min(float(max_upscale), raw_sc) if (max_upscale is not None and float(max_upscale) > 0.0) else raw_sc
        tw = max(1, int(round(cw * sc)))
        th = max(1, int(round(ch * sc)))
        rs_rgb, rs_a = resize_premultiplied_rgba(crop_rgb, crop_a, (tw, th))

        canvas_rgb = np.zeros((export_size, export_size, 3), dtype=np.uint8)
        canvas_a = np.zeros((export_size, export_size), dtype=np.uint8)
        ox = (export_size - tw) // 2
        oy = (export_size - pad_margin - th) if anchor == "bottom-center" else ((export_size - th) // 2)
        oy = max(0, min(export_size - th, oy))
        canvas_rgb[oy:oy + th, ox:ox + tw] = rs_rgb
        canvas_a[oy:oy + th, ox:ox + tw] = rs_a
        canvas_a[canvas_a < 10] = 0
        canvas_a = remove_tiny_islands(canvas_a, cutoff=16)
        canvas_rgb[canvas_a == 0] = 0
        out_im = Image.fromarray(np.dstack([canvas_rgb, canvas_a]), mode="RGBA")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out_im.save(dst_path, "PNG")
    fg_pct = float((np.asarray(out_im)[:, :, 3] > 24).mean() * 100.0)
    return {
        "input": str(src_path),
        "output": str(dst_path),
        "export_size": export_size,
        "pixel_art_grid": pixel_art_grid,
        "foreground_pct": round(fg_pct, 2),
        "clipped_edges": clipped_edges,
        "edge_clipped": bool(clipped_edges),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cut out transparent game sprite using MIT BiRefNet ONNX.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--export-size", type=int, default=512)
    parser.add_argument("--pad-margin", type=int, default=16)
    parser.add_argument("--pixel-art", type=int, default=0, help="If >0, downsample to NxN pixel grid before nearest scaling")
    parser.add_argument("--pixel-colors", type=int, default=48)
    parser.add_argument("--anchor", choices=["center", "bottom-center"], default="center")
    args = parser.parse_args()

    info = export_clean_sprite(
        args.input,
        args.output,
        args.model,
        export_size=args.export_size,
        pad_margin=args.pad_margin,
        pixel_art_grid=args.pixel_art,
        pixel_colors=args.pixel_colors,
        anchor=args.anchor,
    )
    clip_tag = f" CLIPPED={info['clipped_edges']}" if info.get("edge_clipped") else ""
    print(f"[BiRefNet] {args.output.name} ({info['export_size']}px, fg={info['foreground_pct']}%){clip_tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
