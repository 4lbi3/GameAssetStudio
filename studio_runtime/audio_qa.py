"""Deterministic Audio QA checks (silence, onset snap, clipping, loudness, seamless loop)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from studio_runtime import audio_post
except ImportError:
    import audio_post  # type: ignore[no-redef]


def analyze_audio_file(
    wav_path: str | Path,
    *,
    category: str = "sfx",
    loop: bool = False,
    target_lufs: float | None = None,
) -> dict[str, Any]:
    """Evaluate WAV technical health and return deterministic score + pass/fail breakdown."""
    cat = str(category or "sfx").strip().lower()
    expected_lufs = (
        float(target_lufs)
        if target_lufs is not None
        else float(audio_post.TARGET_LUFS_BY_CATEGORY.get(cat, -12.0))
    )
    arr, sr = audio_post.read_wav(wav_path)
    n = int(arr.shape[0])
    ch = int(arr.shape[1]) if arr.ndim == 2 else 1
    duration_s = round(n / max(1, sr), 4)

    if n == 0:
        return {
            "ok": False,
            "score": 0,
            "recommendation": "reject",
            "checks": {
                "non_silent": False,
                "no_clipping": True,
                "snappy_onset": False,
                "loudness_ok": False,
                "loop_seamless": not loop,
            },
            "metrics": {
                "duration_s": 0.0,
                "sample_rate": sr,
                "channels": ch,
                "rms_db": -100.0,
                "lufs_est": -100.0,
                "peak_linear": 0.0,
                "peak_dbtp": -100.0,
                "leading_silence_ms": 0.0,
                "loop_seam_delta": 0.0,
            },
            "issues": ["Audio file has zero frames"],
        }

    peak_lin = float(np.max(np.abs(arr)))
    peak_dbtp = round(audio_post.linear_to_db(peak_lin), 2)
    rms_val = float(math.sqrt(float(np.mean(arr.astype(np.float64) ** 2))))
    rms_db = round(audio_post.linear_to_db(rms_val), 2)
    lufs_est = float(audio_post.estimate_lufs(arr, sr))

    # Leading silence: time until amplitude exceeds -45 dBFS
    env = np.max(np.abs(arr), axis=1)
    onset_thresh = audio_post.db_to_linear(-45.0)
    idx = np.flatnonzero(env >= onset_thresh)
    if idx.size == 0:
        leading_silence_ms = round(duration_s * 1000.0, 2)
    else:
        leading_silence_ms = round((int(idx[0]) / max(1, sr)) * 1000.0, 2)

    loop_seam_delta = 0.0
    if loop and n >= 16:
        sample_jump = float(np.max(np.abs(arr[-1] - arr[0])))
        win = min(8, n // 8)
        rms_edge = float(math.sqrt(float(np.mean((arr[-win:].astype(np.float64) - arr[:win].astype(np.float64)) ** 2))))
        loop_seam_delta = round(min(sample_jump, rms_edge) if sample_jump > 0.025 and rms_edge <= 0.025 else sample_jump, 5)

    non_silent = (rms_db > -55.0) and (duration_s >= 0.05) and (peak_lin > 0.003)
    no_clipping = peak_dbtp <= -0.92
    snappy_onset = True if (cat != "sfx" or loop) else (leading_silence_ms <= 15.0)
    loudness_ok = bool(non_silent and abs(lufs_est - expected_lufs) <= 4.5)
    loop_seamless = True if not loop else (loop_seam_delta <= 0.025)

    issues: list[str] = []
    score = 100
    if not non_silent:
        issues.append(f"Near-silent or empty audio (RMS {rms_db} dB, duration {duration_s}s)")
        score -= 55
    if not no_clipping:
        issues.append(f"Peak exceeds -1.0 dBTP limiter ceiling ({peak_dbtp} dBTP)")
        score -= 30
    if not snappy_onset:
        issues.append(f"Delayed SFX onset ({leading_silence_ms} ms > 15 ms leading dead air)")
        score -= 20
    if not loudness_ok and non_silent:
        issues.append(f"Loudness {lufs_est} LUFS outside target {expected_lufs} +/- 4.5 LUFS")
        score -= 15
    if not loop_seamless:
        issues.append(f"Loop boundary discontinuity ({loop_seam_delta:.4f} > 0.025)")
        score -= 25

    score = max(0, min(100, int(score)))
    ok = non_silent and no_clipping and snappy_onset and loop_seamless and (loudness_ok or cat == "sfx")
    if ok and score >= 80:
        rec = "approve"
    elif score >= 50:
        rec = "needs_review"
    else:
        rec = "reject"

    return {
        "ok": bool(ok),
        "score": score,
        "recommendation": rec,
        "checks": {
            "non_silent": bool(non_silent),
            "no_clipping": bool(no_clipping),
            "snappy_onset": bool(snappy_onset),
            "loudness_ok": bool(loudness_ok),
            "loop_seamless": bool(loop_seamless),
        },
        "metrics": {
            "duration_s": duration_s,
            "sample_rate": sr,
            "channels": ch,
            "rms_db": rms_db,
            "lufs_est": lufs_est,
            "peak_linear": round(peak_lin, 5),
            "peak_dbtp": peak_dbtp,
            "leading_silence_ms": leading_silence_ms,
            "loop_seam_delta": loop_seam_delta,
            "target_lufs": expected_lufs,
        },
        "issues": issues,
    }
