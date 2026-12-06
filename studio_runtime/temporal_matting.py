"""Temporal video matting (MatAnyone/SAM2/SAM3 backend discovery + motion-compensated bidirectional alpha propagation)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage


def resolve_temporal_matting_backend(
    models_dir: Path | None = None,
    comfy_nodes: set[str] | list[str] | None = None,
    requested: str = "auto",
) -> dict[str, Any]:
    """Detect the strongest installed temporal video-matting backend without failing when optional models are absent."""
    req = str(requested or "auto").strip().lower()
    if req in {"none", "off", "disabled"}:
        return {"backend": "none", "model_path": None, "reason": "Explicitly disabled"}

    nodes = set(comfy_nodes or ())
    mroot = Path(models_dir) if models_dir else None

    matanyone_candidates: list[Path] = []
    sam_candidates: list[Path] = []
    if mroot and mroot.is_dir():
        for sub in ("matting", "matanyone", "birefnet", "onnx"):
            d = mroot / sub
            if d.is_dir():
                matanyone_candidates.extend(
                    sorted(p for p in d.glob("*") if p.is_file() and "matanyone" in p.name.lower())
                )
        for sub in ("sams", "sam2", "sam3"):
            d = mroot / sub
            if d.is_dir():
                sam_candidates.extend(
                    sorted(p for p in d.glob("*") if p.is_file() and p.suffix.lower() in {".safetensors", ".pt", ".pth", ".onnx"})
                )

    if req in ("auto", "matanyone") and matanyone_candidates:
        return {"backend": "matanyone", "model_path": str(matanyone_candidates[0]), "reason": "Installed MatAnyone weights detected"}

    if req in ("auto", "sam2", "sam3") and sam_candidates and (not nodes or "SAM3_VideoTrack" in nodes):
        return {"backend": "sam_video", "model_path": str(sam_candidates[0]), "reason": "Installed SAM video-tracking weights detected"}

    return {
        "backend": "temporal_flow",
        "model_path": None,
        "reason": "Built-in motion-compensated bidirectional temporal alpha propagation (zero extra weights required)",
    }


def estimate_frame_translation(
    prev_luma: np.ndarray,
    cur_luma: np.ndarray,
    *,
    max_shift: int = 24,
) -> tuple[float, float]:
    """Estimate subpixel (dy, dx) translation from prev_luma -> cur_luma via FFT phase correlation."""
    if prev_luma.shape != cur_luma.shape or prev_luma.size < 64:
        return (0.0, 0.0)
    h, w = prev_luma.shape
    a = prev_luma.astype(np.float32) - float(prev_luma.mean())
    b = cur_luma.astype(np.float32) - float(cur_luma.mean())
    if float(a.std()) < 1e-3 or float(b.std()) < 1e-3:
        return (0.0, 0.0)

    win_y = np.hanning(h).astype(np.float32)
    win_x = np.hanning(w).astype(np.float32)
    win = np.outer(win_y, win_x)
    fa = np.fft.rfft2(a * win)
    fb = np.fft.rfft2(b * win)
    cross = fb * np.conj(fa)
    denom = np.abs(cross) + 1e-6
    corr = np.fft.irfft2(cross / denom, s=(h, w))

    # Restrict search window to +/- max_shift around origin
    ms = max(2, min(int(max_shift), h // 4, w // 4))
    best_val = -1.0
    best_dy, best_dx = 0, 0
    for sy in range(-ms, ms + 1):
        ry = sy % h
        row = corr[ry]
        for sx in range(-ms, ms + 1):
            v = float(row[sx % w])
            if v > best_val:
                best_val = v
                best_dy, best_dx = sy, sx

    if best_val < 0.04:
        return (0.0, 0.0)
    return (float(best_dy), float(best_dx))


def refine_sequence_temporal_matting(
    rgb_frames: list[np.ndarray],
    alpha_probs: list[np.ndarray],
    *,
    bg_rgb: np.ndarray | tuple[float, float, float] = (27.0, 30.0, 36.0),
    pixel_art_grid: int = 0,
    stabilize_exposure: bool = True,
    recover_low: float = 0.16,
    neighbor_high: float = 0.68,
    spike_neighbor_max: float = 0.14,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """
    Eliminate per-frame BiRefNet cutout flicker (thin swords/capes/hair) and HD exposure pulsing
    via motion-compensated bidirectional alpha probability fusion.

    Args:
        rgb_frames: list of HxWx3 uint8 arrays (pre-cutout raw video frames).
        alpha_probs: list of HxW float32 arrays in [0.0, 1.0] (raw BiRefNet probabilities).
        bg_rgb: estimated backdrop RGB matte color.
        pixel_art_grid: >0 preserves hard binary pixel edges and skips HD exposure scaling.

    Returns:
        (stabilized_rgb_frames, refined_alpha_u8_list, telemetry_metrics)
    """
    n = len(rgb_frames)
    if n == 0 or len(alpha_probs) != n:
        return list(rgb_frames), [np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8) for a in alpha_probs], {
            "backend": "temporal_flow",
            "recovered_flicker_px": 0,
            "suppressed_spike_px": 0,
            "exposure_adjusted_frames": 0,
        }

    bg_vec = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    lumas = [
        (0.299 * f[:, :, 0].astype(np.float32) + 0.587 * f[:, :, 1].astype(np.float32) + 0.114 * f[:, :, 2].astype(np.float32))
        for f in rgb_frames
    ]
    probs = [np.clip(p.astype(np.float32), 0.0, 1.0) for p in alpha_probs]

    # Estimate pairwise translation vectors between consecutive frames
    fwd_shifts: list[tuple[float, float]] = [(0.0, 0.0)] * n  # shift from t-1 -> t
    for i in range(1, n):
        fwd_shifts[i] = estimate_frame_translation(lumas[i - 1], lumas[i])

    out_alphas: list[np.ndarray] = []
    recovered_total = 0
    suppressed_total = 0

    for i in range(n):
        p_cur = probs[i].copy()
        rgb_f = rgb_frames[i].astype(np.float32)
        bg_dist = np.linalg.norm(rgb_f - bg_vec, axis=2)

        if n >= 3:
            if i == 0:
                dy_n, dx_n = fwd_shifts[1]
                p_prev = p_cur
                p_next = ndimage.shift(probs[1], (-dy_n, -dx_n), order=1, mode="constant", cval=0.0)
            elif i == n - 1:
                dy_p, dx_p = fwd_shifts[i]
                p_prev = ndimage.shift(probs[i - 1], (dy_p, dx_p), order=1, mode="constant", cval=0.0)
                p_next = p_cur
            else:
                dy_p, dx_p = fwd_shifts[i]
                dy_n, dx_n = fwd_shifts[i + 1]
                p_prev = ndimage.shift(probs[i - 1], (dy_p, dx_p), order=1, mode="constant", cval=0.0)
                p_next = ndimage.shift(probs[i + 1], (-dy_n, -dx_n), order=1, mode="constant", cval=0.0)

            # 1. Recover 1-frame dropout flicker on thin weapons/capes/hair supported by BOTH neighbors + foreground color
            #    Also recover soft-dip pixels when strong neighbors agree and pixel clearly diverges from matte
            both_strong = (p_prev >= neighbor_high) & (p_next >= neighbor_high)
            recover_mask = (p_cur < 0.55) & both_strong & (
                (p_cur >= recover_low) | (bg_dist >= 24.0)
            )
            if recover_mask.any():
                recovered_total += int(recover_mask.sum())
                consensus = 0.5 * (p_prev + p_next)
                p_cur = np.where(recover_mask, np.maximum(p_cur, consensus * 0.92), p_cur)

            # 2. Suppress 1-frame isolated background matte spikes absent in BOTH aligned neighbors
            both_bg = (p_prev <= spike_neighbor_max) & (p_next <= spike_neighbor_max)
            spike_mask = (p_cur > 0.20) & (p_cur < 0.88) & both_bg & (bg_dist < 30.0)
            if spike_mask.any():
                suppressed_total += int(spike_mask.sum())
                p_cur = np.where(spike_mask, np.minimum(p_cur, 0.5 * (p_prev + p_next)), p_cur)

            # 3. Smooth fringe temporal jitter (semi-transparent boundary band)
            fringe = (p_cur > 0.06) & (p_cur < 0.90) & (~recover_mask) & (~spike_mask)
            if fringe.any():
                tri_med = np.median(np.stack([p_prev, p_cur, p_next], axis=0), axis=0)
                p_cur = np.where(fringe, 0.55 * p_cur + 0.45 * tri_med, p_cur)

        a_u8 = np.clip(np.rint(p_cur * 255.0), 0, 255).astype(np.uint8)
        a_u8[a_u8 < 12] = 0
        out_alphas.append(a_u8)

    # 4. Gentle HD foreground exposure/luminance stabilization toward Frame 0 (prevents Wan 2.2 brightness pulsing)
    out_rgbs: list[np.ndarray] = [f.copy() for f in rgb_frames]
    exp_adjusted = 0
    if stabilize_exposure and pixel_art_grid <= 0 and n >= 2:
        fg0 = out_alphas[0] > 180
        if int(fg0.sum()) >= 32:
            ref_med_luma = float(np.median(lumas[0][fg0]))
            if ref_med_luma >= 18.0:
                for i in range(1, n):
                    fgi = out_alphas[i] > 180
                    if int(fgi.sum()) < 32:
                        continue
                    cur_med_luma = float(np.median(lumas[i][fgi]))
                    if cur_med_luma < 12.0:
                        continue
                    ratio = ref_med_luma / cur_med_luma
                    if abs(ratio - 1.0) > 0.03:
                        # Blend 65% toward reference exposure, clamped cleanly to avoid muting spell flashes
                        gain = float(np.clip(1.0 + 0.65 * (ratio - 1.0), 0.88, 1.14))
                        scaled = np.clip(np.rint(out_rgbs[i].astype(np.float32) * gain), 0, 255).astype(np.uint8)
                        out_rgbs[i] = scaled
                        exp_adjusted += 1

    return out_rgbs, out_alphas, {
        "backend": "temporal_flow",
        "recovered_flicker_px": recovered_total,
        "suppressed_spike_px": suppressed_total,
        "exposure_adjusted_frames": exp_adjusted,
    }
