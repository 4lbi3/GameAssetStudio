"""Pure-NumPy / stdlib-wave Audio Post-Processing, DSP Presets, Loudness Normalization, and Procedural SFX."""

from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any
import wave

import numpy as np

DSP_PRESETS: tuple[str, ...] = (
    "none",
    "retro_16bit",
    "heavy_sub_punch",
    "reverb_hall",
    "monster_growl",
    "spectral_echo",
    "radio_comms",
    "arcade_announcer",
)

TARGET_LUFS_BY_CATEGORY: dict[str, float] = {
    "sfx": -12.0,
    "vo": -16.0,
    "music": -14.0,
    "ambient": -18.0,
}


def db_to_linear(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def linear_to_db(val: float, floor_db: float = -100.0) -> float:
    v = abs(float(val))
    if v <= 10.0 ** (floor_db / 20.0):
        return floor_db
    return float(20.0 * math.log10(v))


def ensure_2d_audio(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
        # Handle channel-first tensors like (2, N) -> (N, 2)
        arr = arr.T
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return arr.astype(np.float32, copy=False)


def _read_ieee_float_wav(path: Path) -> tuple[np.ndarray, int] | None:
    """Minimal stdlib RIFF/WAVE IEEE-float32 reader for environments without soundfile."""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) < 44 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        return None
    pos = 12
    fmt_tag = None
    ch = 1
    sr = 44100
    bits = 32
    data_bytes = b""
    while pos + 8 <= len(raw_bytes):
        cid = raw_bytes[pos : pos + 4]
        csz = int.from_bytes(raw_bytes[pos + 4 : pos + 8], "little")
        body = raw_bytes[pos + 8 : pos + 8 + csz]
        pos += 8 + csz + (csz & 1)
        if cid == b"fmt " and len(body) >= 16:
            fmt_tag = int.from_bytes(body[0:2], "little")
            ch = max(1, int.from_bytes(body[2:4], "little"))
            sr = int.from_bytes(body[4:8], "little")
            bits = int.from_bytes(body[14:16], "little")
            if fmt_tag == 0xFFFE and len(body) >= 26:
                fmt_tag = int.from_bytes(body[24:26], "little")
        elif cid == b"data":
            data_bytes = body
    if fmt_tag != 3 or bits not in (32, 64) or not data_bytes:
        return None
    dt = "<f4" if bits == 32 else "<f8"
    arr = np.frombuffer(data_bytes, dtype=dt).astype(np.float32)
    frames = arr.size // ch
    if frames <= 0:
        return np.zeros((0, ch), dtype=np.float32), sr
    return arr[: frames * ch].reshape(frames, ch), sr


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read PCM 8/16/24/32-bit or IEEE float32 WAV cleanly into float32 (samples, channels) in [-1.0, 1.0]."""
    p = Path(path)
    try:
        with wave.open(str(p), "rb") as wf:
            sr = int(wf.getframerate())
            ch = int(wf.getnchannels())
            sw = int(wf.getsampwidth())
            nframes = int(wf.getnframes())
            raw = wf.readframes(nframes)
    except wave.Error:
        try:
            import soundfile as sf  # type: ignore  # noqa: PLC0415

            data_sf, sr_sf = sf.read(str(p), dtype="float32", always_2d=True)
            return np.asarray(data_sf, dtype=np.float32), int(sr_sf)
        except Exception as exc:
            parsed_f32 = _read_ieee_float_wav(p)
            if parsed_f32 is not None:
                return parsed_f32
            raise ValueError(f"Unsupported WAV encoding in {p.name}: {exc}") from exc

    if nframes == 0:
        return np.zeros((0, max(1, ch)), dtype=np.float32), sr

    if sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")

    return data.reshape(-1, ch).astype(np.float32, copy=False), sr


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 44100) -> Path:
    """Atomically write 16-bit PCM WAV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = ensure_2d_audio(audio)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = np.clip(np.rint(clipped * 32767.0), -32768, 32767).astype("<i2")

    with tempfile.NamedTemporaryFile(dir=str(p.parent), prefix=".tmp_", suffix=".wav", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(int(pcm.shape[1]))
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())
        tmp_path.replace(p)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return p


def encode_ogg(wav_path: str | Path, ogg_path: str | Path, quality: int = 5) -> dict[str, Any]:
    """Encode WAV to OGG Vorbis using ffmpeg if available, else soundfile."""
    wpath = Path(wav_path)
    opath = Path(ogg_path)
    opath.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wpath),
            "-c:a",
            "libvorbis",
            "-q:a",
            str(int(quality)),
            str(opath),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and opath.is_file() and opath.stat().st_size > 0:
            return {
                "ok": True,
                "method": "ffmpeg_libvorbis",
                "path": str(opath),
                "size_bytes": opath.stat().st_size,
            }

    try:
        import soundfile as sf  # type: ignore  # noqa: PLC0415

        audio, sr = read_wav(wpath)
        sf.write(str(opath), audio, sr, format="OGG", subtype="VORBIS")
        if opath.is_file() and opath.stat().st_size > 0:
            return {
                "ok": True,
                "method": "soundfile_vorbis",
                "path": str(opath),
                "size_bytes": opath.stat().st_size,
            }
    except Exception as exc:
        return {"ok": False, "method": "none", "path": None, "ogg_skipped_reason": str(exc)}

    return {
        "ok": False,
        "method": "none",
        "path": None,
        "ogg_skipped_reason": "Neither ffmpeg(libvorbis) nor soundfile Vorbis encoder is available",
    }


def trim_leading_silence(
    audio: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -45.0,
    pre_roll_ms: float = 2.0,
) -> tuple[np.ndarray, float]:
    """Trim frame-0 dead air for crisp SFX onset timing."""
    arr = ensure_2d_audio(audio)
    if arr.shape[0] == 0:
        return arr, 0.0
    env = np.max(np.abs(arr), axis=1)
    thresh = db_to_linear(threshold_db)
    idx = np.flatnonzero(env >= thresh)
    if idx.size == 0:
        return arr, 0.0
    first = int(idx[0])
    pre_samples = max(0, int(round(sr * (pre_roll_ms / 1000.0))))
    start = max(0, first - pre_samples)
    trimmed_ms = (start / max(1, sr)) * 1000.0
    return arr[start:], float(round(trimmed_ms, 2))


def trim_trailing_silence(
    audio: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -52.0,
    hold_ms: float = 40.0,
    min_samples: int = 2048,
) -> np.ndarray:
    arr = ensure_2d_audio(audio)
    if arr.shape[0] <= min_samples:
        return arr
    env = np.max(np.abs(arr), axis=1)
    thresh = db_to_linear(threshold_db)
    idx = np.flatnonzero(env >= thresh)
    if idx.size == 0:
        return arr
    last = int(idx[-1])
    hold_samples = max(0, int(round(sr * (hold_ms / 1000.0))))
    end = min(arr.shape[0], max(min_samples, last + hold_samples))
    return arr[:end]


def apply_fade_in(audio: np.ndarray, sr: int, fade_ms: float = 2.0) -> np.ndarray:
    arr = ensure_2d_audio(audio).copy()
    n = min(arr.shape[0], max(0, int(round(sr * (fade_ms / 1000.0)))))
    if n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        arr[:n] *= ramp
    return arr


def apply_fade_out(audio: np.ndarray, sr: int, fade_ms: float = 18.0) -> np.ndarray:
    arr = ensure_2d_audio(audio).copy()
    n = min(arr.shape[0], max(0, int(round(sr * (fade_ms / 1000.0)))))
    if n > 1:
        ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None]
        arr[-n:] *= ramp
    return arr


def make_seamless_loop(audio: np.ndarray, sr: int, crossfade_s: float = 0.5) -> np.ndarray:
    """Create equal-power seamless loop by folding tail onto head across crossfade_s seconds."""
    arr = ensure_2d_audio(audio)
    total = arr.shape[0]
    xf = min(max(32, int(round(sr * float(crossfade_s)))), max(32, total // 3))
    if total < xf * 2 + 16:
        # Short clip fallback: fade both boundaries cleanly toward zero
        out = apply_fade_in(arr, sr, fade_ms=10.0)
        return apply_fade_out(out, sr, fade_ms=10.0)

    body = arr[:-xf].copy()
    tail = arr[-xf:]
    theta = np.linspace(0.0, math.pi * 0.5, xf, dtype=np.float32)[:, None]
    fade_in = np.sin(theta)
    fade_out = np.cos(theta)
    body[:xf] = body[:xf] * fade_in + tail * fade_out

    # Smooth micro-edge at exact wrap sample so last sample == first sample neighborhood
    edge = min(8, xf // 4)
    if edge >= 2:
        blend_val = 0.5 * (body[0] + body[-1])
        t_edge = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
        body[-edge:] = body[-edge:] * (1.0 - t_edge) + blend_val * t_edge
        body[:edge] = blend_val * (1.0 - t_edge) + body[:edge] * t_edge
    return body.astype(np.float32, copy=False)


def estimate_lufs(audio: np.ndarray, sr: int = 44100) -> float:
    """Estimate integrated loudness (LUFS) with stereo channel sum and 400 ms block gating."""
    arr = ensure_2d_audio(audio).astype(np.float64)
    if arr.size == 0:
        return -100.0
    ch_sum_sq = np.sum(arr ** 2, axis=1)
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-6:
        return -100.0

    n = arr.shape[0]
    win_len = max(1, int(round(max(8000, sr) * 0.4)))
    if n >= win_len:
        hop = max(1, win_len // 4)
        blocks = []
        for start in range(0, n - win_len + 1, hop):
            blocks.append(float(np.mean(ch_sum_sq[start : start + win_len])))
        blk_arr = np.asarray(blocks, dtype=np.float64)
        abs_thresh = 10.0 ** ((-70.0 + 0.691) / 10.0)
        above_abs = blk_arr[blk_arr > abs_thresh]
        if above_abs.size > 0:
            rel_thresh = float(np.mean(above_abs)) * (10.0 ** (-10.0 / 10.0))
            gated = above_abs[above_abs > rel_thresh]
            mean_sq = float(np.mean(gated)) if gated.size > 0 else float(np.mean(above_abs))
        else:
            mean_sq = float(np.mean(ch_sum_sq))
    else:
        # Short <400ms SFX: active tail-trimmed energy
        gate_thresh = max(1e-8, (peak * 0.04) ** 2)
        active = ch_sum_sq[ch_sum_sq >= gate_thresh]
        mean_sq = float(np.mean(active)) if active.size > 0 else float(np.mean(ch_sum_sq))

    if mean_sq <= 1e-12:
        return -100.0
    return float(round(10.0 * math.log10(mean_sq) - 0.691, 2))


def apply_true_peak_limiter(audio: np.ndarray, ceiling_dbtp: float = -1.0) -> np.ndarray:
    """Soft-saturation + strict brickwall ceiling at ceiling_dbtp (default -1.0 dBTP)."""
    arr = ensure_2d_audio(audio)
    ceiling = db_to_linear(ceiling_dbtp)
    if ceiling <= 0.0:
        return np.zeros_like(arr)
    knee = ceiling * 0.85
    mag = np.abs(arr)
    sign = np.sign(arr)
    over = mag > knee
    if np.any(over):
        headroom = max(1e-5, ceiling - knee)
        excess = (mag[over] - knee) / headroom
        compressed = knee + headroom * np.tanh(excess)
        out = arr.copy()
        out[over] = sign[over] * compressed
    else:
        out = arr.copy()
    return np.clip(out, -ceiling, ceiling).astype(np.float32, copy=False)


def normalize_loudness(
    audio: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -12.0,
    ceiling_dbtp: float = -1.0,
) -> np.ndarray:
    arr = ensure_2d_audio(audio)
    cur = estimate_lufs(arr, sr)
    if cur <= -85.0:
        return apply_true_peak_limiter(arr, ceiling_dbtp=ceiling_dbtp)
    gain_db = max(-24.0, min(24.0, float(target_lufs) - cur))
    gained = arr * db_to_linear(gain_db)
    # Run 2nd pass limiter + gentle iterative re-gain if heavy peaks got compressed downward
    limited = apply_true_peak_limiter(gained, ceiling_dbtp=ceiling_dbtp)
    cur2 = estimate_lufs(limited, sr)
    if cur2 > -85.0 and (target_lufs - cur2) > 1.5:
        boost = min(8.0, float(target_lufs) - cur2)
        limited = apply_true_peak_limiter(limited * db_to_linear(boost), ceiling_dbtp=ceiling_dbtp)
    return limited


def _one_pole_lowpass(arr: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(arr)
    if arr.shape[0] == 0:
        return out
    y = arr[0].copy()
    out[0] = y
    one_m = 1.0 - alpha
    for i in range(1, arr.shape[0]):
        y = y + alpha * (arr[i] - y) if alpha < 0.5 else alpha * arr[i] + one_m * y
        out[i] = y
    return out


def _box_lowpass(arr: np.ndarray, width: int) -> np.ndarray:
    w = max(1, int(width))
    if w == 1 or arr.shape[0] < w:
        return arr
    kernel = np.ones(w, dtype=np.float32) / float(w)
    out = np.empty_like(arr)
    for c in range(arr.shape[1]):
        out[:, c] = np.convolve(arr[:, c], kernel, mode="same")
    return out


def apply_dsp_preset(audio: np.ndarray, sr: int, preset: str = "none") -> np.ndarray:
    """Apply clean game-audio DSP preset purely in NumPy."""
    arr = ensure_2d_audio(audio)
    p = str(preset or "none").strip().lower()
    if p not in DSP_PRESETS:
        raise ValueError(f"Unsupported DSP preset: {preset!r}. Expected one of {DSP_PRESETS}")
    if p == "none" or arr.shape[0] == 0:
        return arr

    n, ch = arr.shape
    t = np.arange(n, dtype=np.float32) / float(max(1, sr))

    if p == "retro_16bit":
        step = max(2, int(round(sr / 22050.0)) * 2)
        down = arr[::step]
        idx = np.minimum(down.shape[0] - 1, np.arange(n) // step)
        held = down[idx]
        # 10-bit quantization grit
        levels = 512.0
        crushed = np.rint(held * levels) / levels
        return _box_lowpass(crushed, 3)

    if p == "heavy_sub_punch":
        lp = _box_lowpass(arr, max(5, int(sr / 180)))
        sub_env = np.mean(np.abs(lp), axis=1, keepdims=True)
        punch_osc = np.sin(2.0 * math.pi * 65.0 * t)[:, None] * sub_env * 0.45
        boosted = arr + lp * 0.85 + punch_osc
        return np.tanh(boosted * 1.15).astype(np.float32)

    if p == "reverb_hall":
        out = arr.copy() * 0.82
        taps_ms = (29.0, 47.0, 73.0, 113.0, 167.0)
        gains = (0.34, 0.25, 0.19, 0.14, 0.10)
        for ms, g in zip(taps_ms, gains):
            d = int(round(sr * (ms / 1000.0)))
            if 0 < d < n:
                wet = np.zeros_like(arr)
                wet[d:] = arr[:-d] * g
                out += _box_lowpass(wet, 5)
        return out

    if p == "monster_growl":
        # Pitch-drop ~0.82x with clipped ring modulation
        src_n = max(1, int(round(n * 0.82)))
        src = arr[:src_n]
        xp = np.linspace(0.0, float(src_n - 1), src_n)
        x_new = np.linspace(0.0, float(src_n - 1), n)
        pitched = np.empty_like(arr)
        for c in range(ch):
            pitched[:, c] = np.interp(x_new, xp, src[:, c]).astype(np.float32)
        mod = (0.7 + 0.3 * np.sin(2.0 * math.pi * 38.0 * t))[:, None]
        return np.tanh(pitched * mod * 1.35).astype(np.float32)

    if p == "spectral_echo":
        out = arr.copy() * 0.85
        d1 = int(round(sr * 0.085))
        d2 = int(round(sr * 0.175))
        if 0 < d1 < n:
            out[d1:] += arr[:-d1] * 0.42
        if 0 < d2 < n:
            hp = arr[:-d2] - _box_lowpass(arr[:-d2], 7)
            out[d2:] += hp * 0.38
        return out

    if p == "radio_comms":
        # Band-limit ~350..3200 Hz + light fuzz + subtle static floor
        lp_hi = _box_lowpass(arr, max(3, int(sr / 3400)))
        lp_lo = _box_lowpass(lp_hi, max(8, int(sr / 380)))
        bp = lp_hi - lp_lo
        driven = np.tanh(bp * 2.2)
        rng = np.random.default_rng(1337)
        noise = rng.normal(0.0, 0.012, size=arr.shape).astype(np.float32)
        env = np.clip(np.max(np.abs(arr), axis=1, keepdims=True) * 4.0, 0.15, 1.0)
        return driven + noise * env

    if p == "arcade_announcer":
        # Presence lift + tight punchy compression + 32ms slapback
        body_lp = _box_lowpass(arr, max(4, int(sr / 450)))
        hi = arr - body_lp
        bright = arr + hi * 0.55
        comp = np.tanh(bright * 1.45)
        slap = int(round(sr * 0.032))
        if 0 < slap < n:
            comp[slap:] += bright[:-slap] * 0.22
        return comp.astype(np.float32)

    return arr


def postprocess_audio_file(
    raw_wav: str | Path,
    out_wav: str | Path,
    *,
    category: str = "sfx",
    dsp_preset: str = "none",
    target_lufs: float | None = None,
    ceiling_dbtp: float = -1.0,
    trim_start: bool | None = None,
    trim_end: bool = True,
    loop: bool = False,
    loop_crossfade_s: float = 0.5,
    export_ogg: bool = True,
    out_ogg: str | Path | None = None,
) -> dict[str, Any]:
    """Full Studio Audio DSP chain: onset trim -> tail trim -> FX preset -> loop -> LUFS -> -1dBTP -> WAV/OGG."""
    cat = str(category or "sfx").strip().lower()
    if target_lufs is None:
        target_lufs = TARGET_LUFS_BY_CATEGORY.get(cat, -12.0)
    if trim_start is None:
        trim_start = cat in ("sfx", "vo") and not loop

    arr, sr = read_wav(raw_wav)
    trimmed_start_ms = 0.0
    if trim_start:
        arr, trimmed_start_ms = trim_leading_silence(arr, sr)
    if trim_end and not loop:
        arr = trim_trailing_silence(arr, sr)

    arr = apply_dsp_preset(arr, sr, preset=dsp_preset)

    if loop:
        arr = make_seamless_loop(arr, sr, crossfade_s=loop_crossfade_s)
    else:
        arr = apply_fade_in(arr, sr, fade_ms=1.5 if cat == "sfx" else 5.0)
        arr = apply_fade_out(arr, sr, fade_ms=18.0)

    arr = normalize_loudness(arr, sr, target_lufs=float(target_lufs), ceiling_dbtp=float(ceiling_dbtp))
    out_wav_p = write_wav(out_wav, arr, sample_rate=sr)

    ogg_info: dict[str, Any] = {"ok": False, "path": None}
    if export_ogg:
        ogg_target = Path(out_ogg) if out_ogg is not None else out_wav_p.with_suffix(".ogg")
        ogg_info = encode_ogg(out_wav_p, ogg_target)

    peak_lin = float(np.max(np.abs(arr))) if arr.size else 0.0
    return {
        "sample_rate": int(sr),
        "channels": int(arr.shape[1]),
        "duration_s": round(arr.shape[0] / max(1, sr), 4),
        "trimmed_start_ms": float(trimmed_start_ms),
        "lufs_est": float(estimate_lufs(arr, sr)),
        "peak_linear": round(peak_lin, 5),
        "peak_dbtp": round(linear_to_db(peak_lin), 2),
        "dsp_preset": str(dsp_preset or "none"),
        "loop": bool(loop),
        "wav_path": str(out_wav_p),
        "ogg_path": ogg_info.get("path"),
        "ogg_ok": bool(ogg_info.get("ok")),
        "ogg_method": ogg_info.get("method"),
    }


def synthesize_procedural_sfx(
    prompt: str,
    *,
    duration_s: float = 1.2,
    sample_rate: int = 44100,
    seed: int = 42,
    channels: int = 2,
) -> np.ndarray:
    """Deterministic multi-layer game SFX synthesizer (offline/zero-GPU fallback & test generator)."""
    sr = max(8000, int(sample_rate))
    dur = max(0.15, min(30.0, float(duration_s)))
    n = int(round(sr * dur))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    text = str(prompt or "").lower()

    # Pitch & harmonic variation per seed
    detune = 1.0 + float(rng.uniform(-0.12, 0.14))
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)

    if re.search(r"laser|zap|beam|plasma|sci.?fi|blaster", text):
        f0, f1 = 1350.0 * detune, 140.0 * detune
        freq = f1 + (f0 - f1) * np.exp(-t * 9.0)
        phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
        core = np.sin(phase) + 0.35 * np.sin(2.0 * phase)
        env = np.exp(-t * (5.5 / max(0.4, dur)))
        sig = core * env + _box_lowpass(noise[:, None], 5)[:, 0] * np.exp(-t * 28.0) * 0.25
    elif re.search(r"coin|pickup|gem|chime|bell|ui|click|confirm|level|power.?up", text):
        f_base = (780.0 if "coin" in text or "chime" in text else 540.0) * detune
        step_idx = (t > (0.08 if dur > 0.3 else 0.04)).astype(np.float32)
        freq = f_base * (1.0 + 0.498 * step_idx)
        phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
        sig = (np.sin(phase) + 0.3 * np.sin(3.0 * phase)) * np.exp(-t * (7.0 / max(0.3, dur)))
    elif re.search(r"explos|boom|thunder|slam|quake|crash|blast", text):
        sub_f = (110.0 * np.exp(-t * 4.5) + 32.0) * detune
        phase = 2.0 * math.pi * np.cumsum(sub_f) / float(sr)
        rumble = _box_lowpass(noise[:, None], max(8, int(sr / 900)))[:, 0]
        crack = noise * np.exp(-t * 18.0)
        sig = (np.sin(phase) * 0.65 + rumble * 1.15) * np.exp(-t * (2.6 / max(0.6, dur))) + crack * 0.45
    elif re.search(r"slash|sword|blade|whoosh|swipe|swing|wind|fire", text):
        sweep = 420.0 + 980.0 * np.sin(math.pi * np.clip(t / max(0.2, dur * 0.6), 0.0, 1.0)) * detune
        phase = 2.0 * math.pi * np.cumsum(sweep) / float(sr)
        airy = _box_lowpass(noise[:, None], 4)[:, 0] - _box_lowpass(noise[:, None], 24)[:, 0]
        env = np.sin(math.pi * np.clip(t / max(0.2, dur), 0.0, 1.0)) ** 0.7
        sig = (airy * 1.4 + np.sin(phase) * 0.28) * env
    elif re.search(r"magic|spell|heal|sparkle|aura|portal|arcane", text):
        f1 = 440.0 * detune
        chords = np.sin(2 * math.pi * f1 * t) + 0.7 * np.sin(2 * math.pi * f1 * 1.25 * t) + 0.5 * np.sin(2 * math.pi * f1 * 1.5 * t)
        shimmer = np.sin(2 * math.pi * f1 * 4.0 * t + 3.0 * np.sin(2 * math.pi * 6.0 * t)) * 0.25
        env = np.sin(math.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.55
        sig = (chords * 0.4 + shimmer) * env
    else:
        # Punch / hit / impact / footstep / generic snappy SFX
        f_drop = (320.0 * np.exp(-t * 28.0) + 58.0) * detune
        phase = 2.0 * math.pi * np.cumsum(f_drop) / float(sr)
        crack = noise * np.exp(-t * 36.0) * 0.6
        body = np.sin(phase) * np.exp(-t * (8.0 / max(0.3, dur))) * 0.85
        sig = body + crack

    sig = np.tanh(sig.astype(np.float32) * 1.1) * 0.78
    if channels == 1:
        return sig[:, None].astype(np.float32)
    # Subtle stereo width via tiny 0.4ms Haas micro-offset on R channel
    shift = max(1, int(round(sr * 0.0004)))
    right = np.roll(sig, shift)
    right[:shift] *= 0.5
    return np.column_stack([sig, right]).astype(np.float32)


def synthesize_procedural_vo(
    text: str,
    *,
    emotion: str = "neutral",
    pitch_hz: float = 165.0,
    duration_s: float | None = None,
    sample_rate: int = 24000,
    seed: int = 42,
    channels: int = 2,
) -> np.ndarray:
    """Deterministic formant-shaped speech contour for offline Emotional TTS testing & previews."""
    sr = max(8000, int(sample_rate))
    words = max(1, len(re.findall(r"[A-Za-z0-9']+", str(text or "hello"))))
    dur = float(duration_s) if duration_s is not None else max(0.7, min(15.0, words * 0.34 + 0.35))
    n = int(round(sr * dur))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    emo = str(emotion or "neutral").strip().lower()
    pitch_mult = {
        "angry": 1.18,
        "excited": 1.24,
        "happy": 1.15,
        "sad": 0.86,
        "fearful": 1.22,
        "whisper": 0.98,
        "menacing": 0.78,
        "heroic": 1.05,
        "hurt": 1.12,
        "sarcastic": 1.04,
    }.get(emo, 1.0)
    f0_base = max(75.0, min(360.0, float(pitch_hz) * pitch_mult * (1.0 + float(rng.uniform(-0.06, 0.06)))))

    # Syllable cadence envelope (~3.8 syllables/sec)
    syl_rate = 4.5 if emo in ("excited", "angry", "fearful") else (2.9 if emo in ("sad", "menacing") else 3.7)
    syl_env = np.clip(0.55 + 0.45 * np.sin(2.0 * math.pi * syl_rate * t + float(rng.uniform(0, 3.14))), 0.08, 1.0)
    contour = f0_base * (1.0 + 0.08 * np.sin(2.0 * math.pi * 1.8 * t))
    phase = 2.0 * math.pi * np.cumsum(contour) / float(sr)

    # Harmonic glottal source + 2 vocal formant resonances
    f1_freq = 540.0 + 180.0 * np.sin(2.0 * math.pi * 2.3 * t)
    f2_freq = 1480.0 + 380.0 * np.cos(2.0 * math.pi * 1.7 * t)
    formant1 = np.sin(2.0 * math.pi * np.cumsum(f1_freq) / float(sr)) * 0.35
    formant2 = np.sin(2.0 * math.pi * np.cumsum(f2_freq) / float(sr)) * 0.16
    voice_core = (0.55 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + formant1 + formant2) * syl_env

    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    breath = _box_lowpass(noise[:, None], 4)[:, 0] * (0.42 if emo == "whisper" else 0.08) * syl_env
    if emo == "whisper":
        sig = voice_core * 0.28 + breath * 1.4
    else:
        sig = voice_core + breath

    env_overall = np.sin(math.pi * np.clip(t / max(0.2, dur), 0.0, 1.0)) ** 0.3
    sig = np.tanh(sig * env_overall * 1.2).astype(np.float32) * 0.72
    if channels == 1:
        return sig[:, None].astype(np.float32)
    return np.column_stack([sig, sig]).astype(np.float32)


def synthesize_procedural_music(
    prompt: str,
    *,
    bpm: int = 120,
    musical_key: str = "C minor",
    duration_s: float = 8.0,
    sample_rate: int = 44100,
    seed: int = 42,
    loop: bool = True,
    channels: int = 2,
) -> np.ndarray:
    """Deterministic BPM/key-aligned game BGM loop generator for offline testing & prototyping."""
    del prompt
    sr = max(16000, int(sample_rate))
    tempo = max(50, min(220, int(bpm or 120)))
    dur = max(2.0, min(180.0, float(duration_s or 8.0)))
    del loop
    total_dur = dur
    n = int(round(sr * total_dur))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    note_offsets = {
        "c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3,
        "e": 4, "f": 5, "f#": 6, "gb": 6, "g": 7, "g#": 8,
        "ab": 8, "a": 9, "a#": 10, "bb": 10, "b": 11,
    }
    key_tokens = str(musical_key or "C minor").strip().lower().split()
    semi = note_offsets.get(key_tokens[0], 0) if key_tokens else 0
    is_minor = any("min" in tok or tok == "m" for tok in key_tokens[1:]) if len(key_tokens) > 1 else True
    root_hz = 130.8128 * (2.0 ** (semi / 12.0))
    third_ratio = 2.0 ** ((3 if is_minor else 4) / 12.0)
    fifth_ratio = 2.0 ** (7 / 12.0)

    beat_hz = tempo / 60.0
    beat_phase = (t * beat_hz) % 1.0
    bar_idx = np.floor((t * beat_hz) / 4.0).astype(np.int32) % 4
    prog_mults = np.array([1.0, 1.12246 if not is_minor else 1.1892, 1.4983, 1.3348], dtype=np.float32)
    chord_root = root_hz * prog_mults[bar_idx]

    bass_env = np.exp(-beat_phase * 4.5)
    bass_sig = np.sin(2.0 * math.pi * np.cumsum(chord_root * 0.5) / float(sr)) * bass_env * 0.45

    pad_sig = (
        0.24 * np.sin(2.0 * math.pi * np.cumsum(chord_root) / float(sr))
        + 0.18 * np.sin(2.0 * math.pi * np.cumsum(chord_root * third_ratio) / float(sr))
        + 0.18 * np.sin(2.0 * math.pi * np.cumsum(chord_root * fifth_ratio) / float(sr))
    )

    arp_step = np.floor(t * beat_hz * 2.0).astype(np.int32) % 4
    arp_ratios = np.array([1.0, third_ratio, fifth_ratio, 2.0], dtype=np.float32)
    if seed % 2 == 1:
        arp_ratios = np.array([2.0, fifth_ratio, third_ratio, 1.0], dtype=np.float32)
    arp_hz = chord_root * 2.0 * arp_ratios[arp_step]
    arp_env = np.exp(-((t * beat_hz * 2.0) % 1.0) * 6.0)
    arp_sig = np.sin(2.0 * math.pi * np.cumsum(arp_hz) / float(sr)) * arp_env * 0.22

    # Soft rhythmic hat pulse
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    hat = (noise - _box_lowpass(noise[:, None], 5)[:, 0]) * np.exp(-((t * beat_hz * 2.0) % 1.0) * 24.0) * 0.08

    mix = np.tanh((bass_sig + pad_sig + arp_sig + hat).astype(np.float32)) * 0.65
    if channels == 1:
        return mix[:, None].astype(np.float32)
    shift = max(1, int(round(sr * 0.0025)))
    right = np.roll(mix, shift)
    return np.column_stack([mix, right]).astype(np.float32)
