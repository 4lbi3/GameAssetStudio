"""End-to-End & Codex H3-01..03 Acceptance Suite for Pluggable Video Workflows & MiniMax H3."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import sys
from typing import Any
import urllib.parse
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    animation_timeline,
    audio_kit,
    audio_post,
    pack_spritesheet,
    video_workflow_adapters,
)
from studio_ui import server as ui_server  # noqa: E402


# ---------------------------------------------------------------------------
# Version-pinned Official Native ComfyUI + MiniMax H3 `/object_info` Schema
# Mirrors `Comfy-Org/ComfyUI/comfy_extras/nodes_minimax_h3.py` (NO `MiniMaxH3FirstLastFrameToVideo`)
# ---------------------------------------------------------------------------

def _official_native_comfy_h3_schema() -> dict[str, Any]:
    return {
        "UNETLoader": {
            "input": {
                "required": {
                    "unet_name": [["minimax_h3_fl2va_pruned_int8_convrot.safetensors"]],
                    "weight_dtype": [["default", "fp8_e4m3fn", "fp8_e5m2"]],
                }
            },
            "output": ["MODEL"],
        },
        "UnetLoaderGGUF": {
            "input": {"required": {"unet_name": [["minimax_h3_fl2va_q4_k_m.gguf"]]}},
            "output": ["MODEL"],
        },
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [[
                        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    ]],
                    "type": [["stable_diffusion", "wan", "ltxv", "minimax"]],
                },
                "optional": {"device": [["default", "cpu"]]},
            },
            "output": ["CLIP"],
        },
        "VAELoader": {
            "input": {
                "required": {
                    "vae_name": [[
                        "minimax_h3_video_vae_int8_convrot.safetensors",
                        "minimax_h3_video_vae_fp16.safetensors",
                        "minimax_h3_audio_vae_fp32.safetensors",
                    ]]
                }
            },
            "output": ["VAE"],
        },
        "LoraLoaderModelOnly": {
            "input": {
                "required": {
                    "model": ["MODEL"],
                    "lora_name": [["minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"]],
                    "strength_model": ["FLOAT"],
                }
            },
            "output": ["MODEL"],
        },
        "LoadImage": {
            "input": {"required": {"image": ["STRING"]}},
            "output": ["IMAGE", "MASK"],
        },
        "CLIPTextEncode": {
            "input": {"required": {"text": ["STRING"], "clip": ["CLIP"]}},
            "output": ["CONDITIONING"],
        },
        "EmptyMiniMaxH3LatentAV": {
            "input": {"required": {"width": ["INT"], "height": ["INT"], "length": ["INT"]}},
            "output": ["LATENT"],
        },
        "MiniMaxH3ImageToVideo": {
            "input": {
                "required": {
                    "clip": ["CLIP"],
                    "vae": ["VAE"],
                    "prompt": ["STRING"],
                    "width": ["INT"],
                    "height": ["INT"],
                    "length": ["INT"],
                },
                "optional": {
                    "first_frame": ["IMAGE"],
                    "last_frame": ["IMAGE"],
                },
            },
            "output": ["CONDITIONING", "LATENT"],
        },
        "MiniMaxH3ReferenceToVideo": {
            "input": {
                "required": {
                    "clip": ["CLIP"],
                    "prompt": ["STRING"],
                    "width": ["INT"],
                    "height": ["INT"],
                    "length": ["INT"],
                    "ref_image_size": [["match", "max"]],
                },
                "optional": {
                    "vae": ["VAE"],
                    "audio_vae": ["VAE"],
                    "ref_images": ["IMAGE"],
                },
            },
            "output": ["CONDITIONING", "LATENT"],
        },
        "MiniMaxH3SigmaShift": {
            "input": {
                "required": {
                    "model": ["MODEL"],
                    "shift_video": ["FLOAT"],
                    "shift_audio": ["FLOAT"],
                }
            },
            "output": ["MODEL"],
        },
        "KSampler": {
            "input": {
                "required": {
                    "model": ["MODEL"],
                    "seed": ["INT"],
                    "steps": ["INT"],
                    "cfg": ["FLOAT"],
                    "sampler_name": [["euler", "uni_pc"]],
                    "scheduler": [["simple", "normal"]],
                    "positive": ["CONDITIONING"],
                    "negative": ["CONDITIONING"],
                    "latent_image": ["LATENT"],
                    "denoise": ["FLOAT"],
                }
            },
            "output": ["LATENT"],
        },
        "VAEDecode": {
            "input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}},
            "output": ["IMAGE"],
        },
        "VAEDecodeAudio": {
            "input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}},
            "output": ["AUDIO"],
        },
        "SaveImage": {
            "input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}},
            "output": [],
        },
        "SaveAudio": {
            "input": {"required": {"audio": ["AUDIO"], "filename_prefix": ["STRING"]}},
            "output": [],
        },
    }


def _make_sprite_rgba(
    w: int = 128,
    h: int = 128,
    shift_x: int = 0,
    color: tuple[int, int, int] = (75, 165, 240),
    flash_rgb: tuple[int, int, int] | None = None,
) -> Image.Image:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    x0 = max(8, w // 4 + shift_x)
    x1 = min(w - 8, (3 * w) // 4 + shift_x)
    dr.ellipse([x0, h // 5, x1, (4 * h) // 5], fill=(*color, 255), outline=(20, 24, 32, 255), width=3)
    if flash_rgb is not None:
        cx, cy = (x0 + x1) // 2, h // 2
        dr.rectangle([cx - 12, cy - 12, cx + 12, cy + 12], fill=(*flash_rgb, 255))
    return im


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _wav_bytes_from_array(arr: np.ndarray, sr: int = 24000) -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.wav"
        audio_post.write_wav(p, arr, sample_rate=sr)
        return p.read_bytes()


def _encode_sprite_mp4_bytes(
    frame_count: int = 39,
    w: int = 128,
    h: int = 128,
    final_color: tuple[int, int, int] = (235, 30, 215),
    fps: float = 24.0,
    flash_frames: dict[int, tuple[int, int, int]] | None = None,
) -> bytes:
    import cv2  # noqa: PLC0415
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        vp = Path(td) / "vhs_out.mp4"
        writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        assert writer.isOpened()
        try:
            for idx in range(frame_count):
                bg = np.full((h, w, 3), (27, 30, 36), dtype=np.uint8)
                spr = _make_sprite_rgba(
                    w,
                    h,
                    shift_x=int(round(np.sin(idx * 0.25) * 14)),
                    color=final_color if idx == frame_count - 1 else (80, 180, 240),
                    flash_rgb=(flash_frames or {}).get(idx),
                )
                stage = Image.fromarray(bg, "RGB").convert("RGBA")
                stage.alpha_composite(spr)
                rgb = np.asarray(stage.convert("RGB"), dtype=np.uint8)
                writer.write(rgb[:, :, ::-1])
        finally:
            writer.release()
        return vp.read_bytes()


def _detect_impulse_peaks_s(audio_1d: np.ndarray, sr: int, threshold: float = 0.2, min_gap_s: float = 0.08) -> list[float]:
    above = np.where(np.abs(audio_1d) >= threshold)[0]
    if above.size == 0:
        return []
    min_gap = max(1, int(round(min_gap_s * sr)))
    splits = np.where(np.diff(above) > min_gap)[0] + 1
    groups = np.split(above, splits)
    return [float(g[int(np.argmax(np.abs(audio_1d[g])))]) / float(sr) for g in groups if g.size > 0]


def _find_flash_frames_on_sheet(
    sheet_path: Path,
    anim_doc: dict[str, Any],
    target_rgb: tuple[int, int, int],
) -> list[int]:
    with Image.open(sheet_path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.float32)
    cw = int(anim_doc["cellWidth"])
    ch = int(anim_doc["cellHeight"])
    cols = int(anim_doc["columns"])
    hits: list[int] = []
    tgt = np.array(target_rgb, dtype=np.float32)
    for idx in range(int(anim_doc["frameCount"])):
        r, c = divmod(idx, cols)
        cell = rgba[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
        fg = cell[:, :, 3] > 200
        if not fg.any():
            continue
        dist = np.linalg.norm(cell[:, :, :3] - tgt[None, None, :], axis=2)
        if int(np.sum(fg & (dist < 35.0))) >= 20:
            hits.append(idx)
    return hits


def _packed_frame_window_s(anim_doc: dict[str, Any], frame_idx: int) -> tuple[float, float]:
    fps = float(anim_doc["fps"])
    frames_meta = anim_doc.get("frames") or []
    t = 0.0
    for i in range(int(anim_doc["frameCount"])):
        mult = float(frames_meta[i].get("duration", 1.0)) if i < len(frames_meta) else 1.0
        dt = mult / fps
        if i == frame_idx:
            return t, t + dt
        t += dt
    raise IndexError(frame_idx)


# ---------------------------------------------------------------------------
# H3-01 Acceptance Suite: Paired Visual Flashes + Audible Impulses & Pitch Lock
# ---------------------------------------------------------------------------

def test_h3_01_paired_visual_flash_audio_sync_across_packing_trim_holds_pingpong_and_pitch(
    tmp_path: Path,
) -> None:
    sr = 24000
    src_fps = 24.0
    flash_cyan = (10, 245, 245)
    flash_yellow = (250, 235, 20)
    flash_magenta = (245, 20, 230)  # late recovery marker on final frame!

    # Build 39 source frames @ 24fps (1.625s) + paired impulses at frames 10, 30, and 38 (late recovery)
    raw_39 = tmp_path / "raw_39"
    raw_39.mkdir()
    audio_39 = np.zeros((int(round(39 / src_fps * sr)), 2), dtype=np.float32)
    events_39 = [(10, flash_cyan), (30, flash_yellow), (38, flash_magenta)]
    event_map = dict(events_39)
    for idx in range(39):
        bg = Image.new("RGBA", (96, 96), (27, 30, 36, 255))
        spr = _make_sprite_rgba(96, 96, shift_x=(idx - 19) // 2, flash_rgb=event_map.get(idx))
        bg.alpha_composite(spr)
        bg.convert("RGB").save(raw_39 / f"f_{idx:04d}.png")
    for f_idx, _rgb in events_39:
        s_center = int(round(((f_idx + 0.5) / src_fps) * sr))
        audio_39[s_center - 20 : s_center + 20, :] = 0.80
    src_wav_39 = tmp_path / "src_39.wav"
    audio_post.write_wav(src_wav_39, audio_39, sample_rate=sr)

    # --- 1A. 39 -> 16 @ 12 FPS uniform packing (including late recovery frame 38!) ---
    job_1a = tmp_path / "output" / "jobs" / "case_1a"
    pack_spritesheet.pack_animation(
        raw_39, job_1a, "slash", cell_size=96, target_frames=16, fps=12,
        loop=False, pingpong=False, cutout="none", trim_static=False, return_to_start=False,
    )
    video_workflow_adapters.attach_synced_audio_to_animation(
        src_wav_path=src_wav_39,
        audio_meta={"duration_s": 39 / src_fps, "sample_rate": sr, "channels": 2},
        job_out_dir=job_1a,
        anim_name="slash",
        prompt_text="slash",
        fps=12.0,
        loop=False,
        frame_count=16,
        backend_name="minimax_h3",
        output_root=tmp_path / "output",
    )
    doc_1a = json.loads((job_1a / "slash_animation.json").read_text(encoding="utf-8"))
    out_1a, sr_1a = audio_post.read_wav(job_1a / "slash_synced_audio.wav")
    expected_dur_1a = 16.0 / 12.0
    assert abs((len(out_1a) / sr_1a) - expected_dur_1a) <= (1.0 / sr_1a)

    peaks_1a = _detect_impulse_peaks_s(out_1a[:, 0], sr_1a)
    assert len(peaks_1a) == 3, f"Expected all 3 impulses (incl. late recovery), got {peaks_1a}"
    tol_1a = 0.5 * (1.0 / 12.0)  # declared half-frame tolerance (41.7 ms at 12 FPS)
    for (_src_f, rgb_tag), aud_t in zip(events_39, peaks_1a):
        vis_hits = _find_flash_frames_on_sheet(job_1a / "slash_sheet.png", doc_1a, rgb_tag)
        assert vis_hits, f"Missing visual flash {rgb_tag} in packed sheet"
        v0, v1 = _packed_frame_window_s(doc_1a, vis_hits[0])
        assert (v0 - tol_1a) <= aud_t <= (v1 + tol_1a), f"Audio {aud_t:.4f}s outside visual frame {vis_hits[0]} [{v0:.4f}, {v1:.4f}]"
    # Confirm final recovery flash is on frame 15
    assert 15 in _find_flash_frames_on_sheet(job_1a / "slash_sheet.png", doc_1a, flash_magenta)

    # --- 1B. Variable per-frame hold durations (`frame_durations` with a 4x hold before yellow & magenta!) ---
    job_1b = tmp_path / "output" / "jobs" / "case_1b"
    hold_mults = [4.0 if i == 6 else 1.0 for i in range(16)]  # adds +3/12 = +0.25s hold at frame 6!
    pack_spritesheet.pack_animation(
        raw_39, job_1b, "slash_hold", cell_size=96, target_frames=16, fps=12,
        loop=False, pingpong=False, cutout="none", trim_static=False, return_to_start=False,
        frame_durations=hold_mults,
    )
    video_workflow_adapters.attach_synced_audio_to_animation(
        src_wav_path=src_wav_39,
        audio_meta={"duration_s": 39 / src_fps, "sample_rate": sr, "channels": 2},
        job_out_dir=job_1b,
        anim_name="slash_hold",
        prompt_text="slash hold",
        fps=12.0,
        loop=False,
        frame_count=16,
        backend_name="minimax_h3",
        output_root=tmp_path / "output",
    )
    doc_1b = json.loads((job_1b / "slash_hold_animation.json").read_text(encoding="utf-8"))
    out_1b, sr_1b = audio_post.read_wav(job_1b / "slash_hold_synced_audio.wav")
    expected_dur_1b = sum(hold_mults) / 12.0  # 19 / 12 = 1.583333s
    assert abs((len(out_1b) / sr_1b) - expected_dur_1b) <= (1.0 / sr_1b)
    peaks_1b = _detect_impulse_peaks_s(out_1b[:, 0], sr_1b)
    assert len(peaks_1b) == 3
    # Post-hold impulses (yellow & magenta) shifted later by +0.25s to stay locked to their held visual frames!
    assert peaks_1b[1] - peaks_1a[1] == pytest.approx(0.25, abs=0.02)
    for (_src_f, rgb_tag), aud_t in zip(events_39, peaks_1b):
        vis_hits = _find_flash_frames_on_sheet(job_1b / "slash_hold_sheet.png", doc_1b, rgb_tag)
        v0, v1 = _packed_frame_window_s(doc_1b, vis_hits[0])
        assert (v0 - tol_1a) <= aud_t <= (v1 + tol_1a)

    # --- 1C. Static leading & trailing frame trimming (`trim_static=True`) ---
    raw_trim = tmp_path / "raw_trim"
    raw_trim.mkdir()
    n_trim_total = 30  # 6 identical static start + 18 moving + 6 identical static end
    audio_trim = np.zeros((int(round(n_trim_total / src_fps * sr)), 2), dtype=np.float32)
    strike_raw_idx = 16
    for idx in range(n_trim_total):
        eff_move = 0 if idx < 6 else (17 if idx >= 24 else (idx - 6))
        bg = Image.new("RGBA", (96, 96), (27, 30, 36, 255))
        spr = _make_sprite_rgba(
            96, 96,
            shift_x=(eff_move - 8) * 2,
            flash_rgb=flash_yellow if abs(idx - strike_raw_idx) <= 1 else None,
        )
        bg.alpha_composite(spr)
        bg.convert("RGB").save(raw_trim / f"f_{idx:04d}.png")
    s_strike = int(round(((strike_raw_idx + 0.5) / src_fps) * sr))
    audio_trim[s_strike - 20 : s_strike + 20, :] = 0.82
    wav_trim = tmp_path / "src_trim.wav"
    audio_post.write_wav(wav_trim, audio_trim, sample_rate=sr)

    job_1c = tmp_path / "output" / "jobs" / "case_1c"
    pack_spritesheet.pack_animation(
        raw_trim, job_1c, "trimmed_hit", cell_size=96, target_frames=10, fps=10,
        loop=False, pingpong=False, cutout="none", trim_static=True, return_to_start=False,
    )
    video_workflow_adapters.attach_synced_audio_to_animation(
        src_wav_path=wav_trim,
        audio_meta={"duration_s": n_trim_total / src_fps, "sample_rate": sr, "channels": 2},
        job_out_dir=job_1c,
        anim_name="trimmed_hit",
        prompt_text="trimmed",
        fps=10.0,
        loop=False,
        frame_count=10,
        backend_name="minimax_h3",
        output_root=tmp_path / "output",
    )
    doc_1c = json.loads((job_1c / "trimmed_hit_animation.json").read_text(encoding="utf-8"))
    # `_trim_static_raw_frames` keeps endpoint 0 and drops redundant static warm-up frames 1..5
    assert doc_1c["sourceFrameIndices"][0] == 0 and doc_1c["sourceFrameIndices"][1] >= 6
    out_1c, sr_1c = audio_post.read_wav(job_1c / "trimmed_hit_synced_audio.wav")
    assert abs((len(out_1c) / sr_1c) - (doc_1c["frameCount"] / 10.0)) <= (1.0 / sr_1c)
    peaks_1c = _detect_impulse_peaks_s(out_1c[:, 0], sr_1c)
    vis_1c = _find_flash_frames_on_sheet(job_1c / "trimmed_hit_sheet.png", doc_1c, flash_yellow)
    assert len(peaks_1c) == 1 and vis_1c
    v0_c, v1_c = _packed_frame_window_s(job_doc := doc_1c, vis_1c[0])
    assert (v0_c - 0.06) <= peaks_1c[0] <= (v1_c + 0.06)

    # Also verify hard leading/trailing trim (`source_frame_indices = [6, 8, ..., 22]`) drops dead head/tail audio
    hard_trim_indices = [6 + i * 2 for i in range(9)]  # frames 6..22 only; strike_raw_idx=16 is index 5 (`[0.50s, 0.60s]`)
    tmap_ht = video_workflow_adapters.build_frame_audio_time_map(
        raw_frame_count=n_trim_total, source_fps=src_fps, source_frame_indices=hard_trim_indices, packed_fps=10.0
    )
    out_ht = video_workflow_adapters.retime_audio_to_animation_map(audio_trim, sr, tmap_ht)
    peaks_ht = _detect_impulse_peaks_s(out_ht[:, 0], sr)
    assert len(peaks_ht) == 1 and (0.50 - 0.05) <= peaks_ht[0] <= (0.60 + 0.05)

    # --- 1D. Ping-pong non-monotonic revisit ---
    job_1d = tmp_path / "output" / "jobs" / "case_1d"
    raw_pp = tmp_path / "raw_pp"
    raw_pp.mkdir()
    audio_pp = np.zeros((int(round(13 / src_fps * sr)), 2), dtype=np.float32)
    for idx in range(13):
        bg = Image.new("RGBA", (96, 96), (27, 30, 36, 255))
        spr = _make_sprite_rgba(96, 96, shift_x=(idx - 6) * 2, flash_rgb=flash_cyan if idx == 6 else None)
        bg.alpha_composite(spr)
        bg.convert("RGB").save(raw_pp / f"f_{idx:04d}.png")
    s_pp = int(round((6.5 / src_fps) * sr))
    audio_pp[s_pp - 20 : s_pp + 20, :] = 0.80
    wav_pp = tmp_path / "src_pp.wav"
    audio_post.write_wav(wav_pp, audio_pp, sample_rate=sr)
    pack_spritesheet.pack_animation(
        raw_pp, job_1d, "pp_swing", cell_size=96, target_frames=8, fps=12,
        loop=True, pingpong=True, cutout="none", trim_static=False,
    )
    video_workflow_adapters.attach_synced_audio_to_animation(
        src_wav_path=wav_pp,
        audio_meta={"duration_s": 13 / src_fps, "sample_rate": sr, "channels": 2},
        job_out_dir=job_1d,
        anim_name="pp_swing",
        prompt_text="pp",
        fps=12.0,
        loop=True,
        frame_count=8,
        backend_name="minimax_h3",
        output_root=tmp_path / "output",
    )
    doc_1d = json.loads((job_1d / "pp_swing_animation.json").read_text(encoding="utf-8"))
    out_1d, sr_1d = audio_post.read_wav(job_1d / "pp_swing_synced_audio.wav")
    vis_pp = _find_flash_frames_on_sheet(job_1d / "pp_swing_sheet.png", doc_1d, flash_cyan)
    peaks_1d = _detect_impulse_peaks_s(out_1d[:, 0], sr_1d)
    assert len(vis_pp) == 2 and len(peaks_1d) == 2  # forward pass + ping-pong return pass!
    for vf, pt in zip(vis_pp, peaks_1d):
        v0_d, v1_d = _packed_frame_window_s(doc_1d, vf)
        assert (v0_d - tol_1a) <= pt <= (v1_d + tol_1a)

    # --- 1E. Pitch preservation under WSOLA compression (1.625s -> 1.15s) and stretch (1.625s -> 2.1s) ---
    t_tone = np.arange(int(round(1.625 * sr)), dtype=np.float32) / float(sr)
    tone_440 = np.column_stack([0.5 * np.sin(2.0 * np.pi * 440.0 * t_tone)] * 2).astype(np.float32)
    for target_fps in (14.0, 8.0):  # 16/14 = 1.143s (compressed) and 16/8 = 2.000s (stretched)
        tmap_pitch = video_workflow_adapters.build_frame_audio_time_map(
            raw_frame_count=39,
            source_fps=24.0,
            source_frame_indices=[int(round(i * 38 / 15.0)) for i in range(16)],
            packed_fps=target_fps,
        )
        retimed_tone = video_workflow_adapters.retime_audio_to_animation_map(tone_440, sr, tmap_pitch)
        spec = np.abs(np.fft.rfft(retimed_tone[:, 0] * np.hanning(len(retimed_tone))))
        freqs = np.fft.rfftfreq(len(retimed_tone), d=1.0 / sr)
        dom_hz = float(freqs[int(np.argmax(spec))])
        assert abs(dom_hz - 440.0) <= 6.0, f"Pitch shifted to {dom_hz:.1f} Hz instead of preserving 440 Hz!"


# ---------------------------------------------------------------------------
# H3-02 Acceptance Suite: Preview vs Video, Ambiguity Guards & Paired Audio
# ---------------------------------------------------------------------------

def test_h3_02_output_disambiguation_preview_vs_video_multi_outputs_and_audio_pairing(
    tmp_path: Path,
) -> None:
    preview_png = _png_bytes(Image.new("RGB", (32, 32), (255, 0, 0)))
    seq_frames = [
        _png_bytes(Image.new("RGB", (64, 64), (20, 100 + i * 10, 40 if i < 9 else 250)))
        for i in range(10)
    ]
    vid_a = _encode_sprite_mp4_bytes(frame_count=22, w=64, h=64, final_color=(30, 240, 60))   # bright green ending
    vid_b = _encode_sprite_mp4_bytes(frame_count=39, w=64, h=64, final_color=(240, 30, 220))  # bright magenta ending

    sr = 24000
    t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    aud_300hz = _wav_bytes_from_array(np.column_stack([0.5 * np.sin(2 * np.pi * 300.0 * t)] * 2), sr=sr)
    aud_900hz = _wav_bytes_from_array(np.column_stack([0.5 * np.sin(2 * np.pi * 900.0 * t)] * 2), sr=sr)

    media_map: dict[str, bytes] = {
        "preview.png": preview_png,
        "clip_a.mp4": vid_a,
        "clip_b.mp4": vid_b,
        "aud_ref.wav": aud_300hz,
        "aud_main.wav": aud_900hz,
        **{f"seq_{i:02d}.png": seq_frames[i] for i in range(10)},
    }
    fetcher = lambda info: media_map[str(info["filename"])]

    # 1. Preview PNG + Video -> MUST ignore preview, decode 39-frame video, and preserve final frame!
    hist_prev_vid = {
        "outputs": {
            "preview": {"images": [{"filename": "preview.png", "type": "temp"}]},
            "movie": {"gifs": [{"filename": "clip_b.mp4", "type": "output"}]},
        }
    }
    res_pv = video_workflow_adapters.collect_comfy_video_and_audio_outputs(
        "http://fake.invalid", hist_prev_vid, tmp_path / "pv_raw", sync_audio=False, view_fetcher=fetcher
    )
    assert res_pv["frame_source"] == "video_stream"
    assert res_pv["frames_count"] == 39
    with Image.open(res_pv["raw_files"][-1]) as last_im:
        px = last_im.getpixel((32, 32))
        assert px[0] > 180 and px[2] > 170  # final frame 38 magenta sprite preserved!

    # 2. Complete SaveImage sequence + separate Video with NO explicit binding -> MUST reject ambiguity clearly!
    hist_seq_plus_vid = {
        "outputs": {
            "save_seq": {"images": [{"filename": f"seq_{i:02d}.png", "type": "output"} for i in range(10)]},
            "save_vid": {"gifs": [{"filename": "clip_b.mp4", "type": "output"}]},
        }
    }
    with pytest.raises(ValueError, match="Ambiguous ComfyUI outputs"):
        video_workflow_adapters.collect_comfy_video_and_audio_outputs(
            "http://fake.invalid", hist_seq_plus_vid, tmp_path / "amb1", sync_audio=False, view_fetcher=fetcher
        )
    # Explicit binding resolves cleanly to either chosen node
    res_bound_seq = video_workflow_adapters.collect_comfy_video_and_audio_outputs(
        "http://fake.invalid",
        hist_seq_plus_vid,
        tmp_path / "bound_seq",
        sync_audio=False,
        view_fetcher=fetcher,
        bindings={"frame_output_node": "save_seq"},
    )
    assert res_bound_seq["frames_count"] == 10 and res_bound_seq["selected_frame_node"] == "save_seq"

    # 3. Multiple videos (`clip_a.mp4` vs `clip_b.mp4`) -> rejects without binding, succeeds with binding
    hist_two_vids = {
        "outputs": {
            "vid_draft": {"gifs": [{"filename": "clip_a.mp4", "type": "output"}]},
            "vid_final": {"gifs": [{"filename": "clip_b.mp4", "type": "output"}]},
        }
    }
    with pytest.raises(ValueError, match="multiple video saver nodes"):
        video_workflow_adapters.collect_comfy_video_and_audio_outputs(
            "http://fake.invalid", hist_two_vids, tmp_path / "amb_vids", sync_audio=False, view_fetcher=fetcher
        )
    res_vid_b = video_workflow_adapters.collect_comfy_video_and_audio_outputs(
        "http://fake.invalid",
        hist_two_vids,
        tmp_path / "chosen_vid_b",
        sync_audio=False,
        view_fetcher=fetcher,
        bindings={"frame_output_node": "vid_final"},
    )
    assert res_vid_b["frames_count"] == 39 and res_vid_b["selected_frame_node"] == "vid_final"

    # 4. Multiple audio outputs -> rejects when unpairable; pairs via upstream sampler graph OR explicit binding!
    hist_two_auds = {
        "outputs": {
            "11": {"images": [{"filename": f"seq_{i:02d}.png", "type": "output"} for i in range(10)]},
            "2": {"audio": [{"filename": "aud_ref.wav", "type": "output"}]},
            "14": {"audio": [{"filename": "aud_main.wav", "type": "output"}]},
        }
    }
    aud_out_1 = tmp_path / "amb_aud.wav"
    with pytest.raises(ValueError, match="Ambiguous ComfyUI audio outputs"):
        video_workflow_adapters.collect_comfy_video_and_audio_outputs(
            "http://fake.invalid", hist_two_auds, tmp_path / "amb_aud_frames",
            sync_audio=True, audio_stage_path=aud_out_1, view_fetcher=fetcher,
        )

    # Provide `prompt_graph` proving node "11" (SaveImage) and node "14" (SaveAudio) share KSampler "9"
    pairing_graph = {
        "9": {"class_type": "KSampler", "inputs": {}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0]}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["9", 0]}},
        "14": {"class_type": "SaveAudio", "inputs": {"audio": ["13", 0]}},
        "2": {"class_type": "SaveAudio", "inputs": {"audio": ["1", 0]}},  # unrelated reference audio branch
    }
    paired_wav = tmp_path / "paired_aud.wav"
    res_paired = video_workflow_adapters.collect_comfy_video_and_audio_outputs(
        "http://fake.invalid", hist_two_auds, tmp_path / "paired_frames",
        sync_audio=True, audio_stage_path=paired_wav, view_fetcher=fetcher, prompt_graph=pairing_graph,
    )
    assert res_paired["selected_audio_node"] == "14"
    arr_p, sr_p = audio_post.read_wav(paired_wav)
    dom_freq = float(np.fft.rfftfreq(len(arr_p), 1.0 / sr_p)[int(np.argmax(np.abs(np.fft.rfft(arr_p[:, 0]))))])
    assert abs(dom_freq - 900.0) < 15.0  # matched `aud_main.wav` (900 Hz), NOT `aud_ref.wav` (300 Hz)!


# ---------------------------------------------------------------------------
# H3-03 Acceptance Suite: Native `MiniMaxH3ImageToVideo` & Strict Schema Checks
# ---------------------------------------------------------------------------

def test_h3_03_native_comfy_schema_validation_1_and_2_image_modes_and_missing_components(
    tmp_path: Path,
) -> None:
    schema = _official_native_comfy_h3_schema()
    assert "MiniMaxH3FirstLastFrameToVideo" not in schema
    assert "MiniMaxH3ImageToVideo" in schema

    caps = video_workflow_adapters.probe_comfy_video_capabilities(object_info_override=schema)
    assert caps["minimax_h3_ready"] is True
    assert caps["minimax_h3_audio_ready"] is True
    assert caps["wan2_2_ready"] is False

    # 1. Bundled `minimax_h3_fl2va_audio.json` validates cleanly in BOTH 1-image and 2-image modes!
    tpl = video_workflow_adapters.load_custom_workflow_doc("minimax_h3_fl2va_audio")
    assert tpl["prompt"]["7"]["class_type"] == "MiniMaxH3ImageToVideo"

    g_1img, _ = video_workflow_adapters.bind_custom_comfy_workflow(
        tpl["prompt"],
        start_uploaded="hero_idle.png",
        end_uploaded=None,
        prompt_text="idle breathing",
        negative_text="blurry",
        seed=101,
        width=512,
        height=512,
        frames=39,
        steps=6,
        cfg=1.0,
        output_prefix="h3_1img",
        bindings_override=tpl["bindings"],
    )
    assert video_workflow_adapters.validate_graph_against_comfy_schema(g_1img, schema) == []
    assert "first_frame" in g_1img["7"]["inputs"]
    assert "last_frame" not in g_1img["7"]["inputs"]
    assert "6" not in g_1img  # unused end_image LoadImage cleanly pruned in 1-image mode!

    g_2img, _ = video_workflow_adapters.bind_custom_comfy_workflow(
        tpl["prompt"],
        start_uploaded="hero_idle.png",
        end_uploaded="hero_slash.png",
        prompt_text="heavy cleave",
        negative_text="blurry",
        seed=102,
        width=512,
        height=512,
        frames=39,
        steps=6,
        cfg=1.0,
        output_prefix="h3_2img",
        bindings_override=tpl["bindings"],
    )
    assert video_workflow_adapters.validate_graph_against_comfy_schema(g_2img, schema) == []
    assert g_2img["7"]["inputs"]["first_frame"] == ["4", 0]
    assert g_2img["7"]["inputs"]["last_frame"] == ["6", 0]
    assert g_2img["6"]["inputs"]["image"] == "hero_slash.png"

    # 2. Built-in `build_pluggable_video_prompt("minimax_h3", ...)` validates in 1-image and 2-image modes
    for end_img in (None, "hero_end.png"):
        built_g, built_m = video_workflow_adapters.build_pluggable_video_prompt(
            "minimax_h3",
            base_url="http://127.0.0.1:59999",
            start_uploaded="hero_start.png",
            end_uploaded=end_img,
            prompt_text="step slash",
            negative_text="flicker",
            seed=55,
            width=512,
            height=512,
            frames=25,
            target_frames=16,
            fps=12.0,
            steps=6,
            cfg=1.0,
            output_prefix="built_h3",
            sync_audio=True,
            output_root=tmp_path,
            object_info_override=schema,
        )
        assert built_m["conditioning_class"] == "MiniMaxH3ImageToVideo"
        assert video_workflow_adapters.validate_graph_against_comfy_schema(built_g, schema) == []

    # 3. Negative case A: Absent conditioning node (`MiniMaxH3ImageToVideo` & `MiniMaxH3ReferenceToVideo` missing)
    no_cond_schema = copy.deepcopy(schema)
    no_cond_schema.pop("MiniMaxH3ImageToVideo")
    no_cond_schema.pop("MiniMaxH3ReferenceToVideo")
    caps_no_cond = video_workflow_adapters.probe_comfy_video_capabilities(object_info_override=no_cond_schema)
    assert caps_no_cond["minimax_h3_ready"] is False
    with pytest.raises(RuntimeError, match="MiniMaxH3ImageToVideo"):
        video_workflow_adapters.build_pluggable_video_prompt(
            "minimax_h3", base_url="http://127.0.0.1:59999", start_uploaded="a.png", end_uploaded=None,
            prompt_text="walk", negative_text="", seed=1, width=512, height=512, frames=22,
            target_frames=8, fps=12.0, steps=6, cfg=1.0, output_prefix="err1",
            output_root=tmp_path, object_info_override=no_cond_schema,
        )

    # 4. Negative case B: Absent H3 Qwen3-VL text encoder
    no_te_schema = copy.deepcopy(schema)
    no_te_schema["CLIPLoader"]["input"]["required"]["clip_name"] = [["umt5_xxl_fp8.safetensors"]]
    caps_no_te = video_workflow_adapters.probe_comfy_video_capabilities(object_info_override=no_te_schema)
    assert caps_no_te["minimax_h3_ready"] is False
    with pytest.raises(RuntimeError, match="text encoder"):
        video_workflow_adapters.build_pluggable_video_prompt(
            "minimax_h3", base_url="http://127.0.0.1:59999", start_uploaded="a.png", end_uploaded=None,
            prompt_text="walk", negative_text="", seed=1, width=512, height=512, frames=22,
            target_frames=8, fps=12.0, steps=6, cfg=1.0, output_prefix="err2",
            output_root=tmp_path, object_info_override=no_te_schema,
        )

    # 5. Negative case C: Absent Audio VAE -> visual ready=True, audio_ready=False; sync_audio=True fails, sync_audio=False works!
    no_aud_vae_schema = copy.deepcopy(schema)
    no_aud_vae_schema["VAELoader"]["input"]["required"]["vae_name"] = [["minimax_h3_video_vae_fp16.safetensors"]]
    caps_no_aud = video_workflow_adapters.probe_comfy_video_capabilities(object_info_override=no_aud_vae_schema)
    assert caps_no_aud["minimax_h3_ready"] is True
    assert caps_no_aud["minimax_h3_audio_ready"] is False
    with pytest.raises(RuntimeError, match="audio VAE"):
        video_workflow_adapters.build_pluggable_video_prompt(
            "minimax_h3", base_url="http://127.0.0.1:59999", start_uploaded="a.png", end_uploaded=None,
            prompt_text="walk", negative_text="", seed=1, width=512, height=512, frames=22,
            target_frames=8, fps=12.0, steps=6, cfg=1.0, output_prefix="err3", sync_audio=True,
            output_root=tmp_path, object_info_override=no_aud_vae_schema,
        )
    silent_g, silent_m = video_workflow_adapters.build_pluggable_video_prompt(
        "minimax_h3", base_url="http://127.0.0.1:59999", start_uploaded="a.png", end_uploaded=None,
        prompt_text="walk", negative_text="", seed=1, width=512, height=512, frames=22,
        target_frames=8, fps=12.0, steps=6, cfg=1.0, output_prefix="ok_silent", sync_audio=False,
        output_root=tmp_path, object_info_override=no_aud_vae_schema,
    )
    assert silent_m["audio_wired"] is False
    assert video_workflow_adapters.validate_graph_against_comfy_schema(silent_g, no_aud_vae_schema) == []

    # 6. Schema validator explicitly catches unregistered `MiniMaxH3FirstLastFrameToVideo` or socket mismatches
    bad_graph = copy.deepcopy(g_2img)
    bad_graph["7"]["class_type"] = "MiniMaxH3FirstLastFrameToVideo"
    errs_cls = video_workflow_adapters.validate_graph_against_comfy_schema(bad_graph, schema)
    assert any("MiniMaxH3FirstLastFrameToVideo" in e for e in errs_cls)

    bad_sock = copy.deepcopy(g_2img)
    bad_sock["10"]["inputs"]["samples"] = ["4", 0]  # IMAGE wired into LATENT socket!
    errs_sock = video_workflow_adapters.validate_graph_against_comfy_schema(bad_sock, schema)
    assert any("Socket type mismatch" in e for e in errs_sock)


# ---------------------------------------------------------------------------
# End-to-End Batch + Chained Multi-Segment Joining + Godot 4 Timeline Export
# ---------------------------------------------------------------------------

def test_end_to_end_chained_h3_segments_custom_vhs_and_godot4_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path / "output"
    jobs_root = out_root / "jobs"
    job_id = "20261206_195500_chained_h3"
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)

    start_path = job_dir / "knight_start.png"
    end_path = job_dir / "knight_peak.png"
    _make_sprite_rgba(96, 96, shift_x=-8).save(start_path, "PNG")
    _make_sprite_rgba(96, 96, shift_x=10, color=(235, 110, 70)).save(end_path, "PNG")

    sr = 24000
    src_fps = 24.0
    flash_strike = (250, 235, 20)
    flash_recover = (245, 20, 230)

    # Seg 1 (22 frames): flash+impulse centered on frame 14; Seg 2 (22 frames, frame 0 dropped on join): flash+impulse centered on frame 18!
    seg1_pngs = [
        _png_bytes(
            Image.alpha_composite(
                Image.new("RGBA", (96, 96), (27, 30, 36, 255)),
                _make_sprite_rgba(96, 96, shift_x=i - 8, flash_rgb=flash_strike if abs(i - 14) <= 1 else None),
            ).convert("RGB")
        )
        for i in range(22)
    ]
    seg2_pngs = [
        _png_bytes(
            Image.alpha_composite(
                Image.new("RGBA", (96, 96), (27, 30, 36, 255)),
                _make_sprite_rgba(96, 96, shift_x=13 - i, flash_rgb=flash_recover if abs(i - 18) <= 1 else None),
            ).convert("RGB")
        )
        for i in range(22)
    ]
    seg1_aud = np.zeros((int(round(22 / src_fps * sr)), 2), dtype=np.float32)
    seg1_aud[int(round(14.5 / src_fps * sr)) - 15 : int(round(14.5 / src_fps * sr)) + 15, :] = 0.80
    seg2_aud = np.zeros((int(round(22 / src_fps * sr)), 2), dtype=np.float32)
    seg2_aud[int(round(18.5 / src_fps * sr)) - 15 : int(round(18.5 / src_fps * sr)) + 15, :] = 0.80
    seg1_wav_b = _wav_bytes_from_array(seg1_aud, sr=sr)
    seg2_wav_b = _wav_bytes_from_array(seg2_aud, sr=sr)
    vhs_mp4_b = _encode_sprite_mp4_bytes(frame_count=39, w=96, h=96)

    native_schema = _official_native_comfy_h3_schema()
    native_schema["CheckpointLoaderSimple"] = {"input": {"required": {"ckpt_name": [["your_video_model.safetensors"]]}}, "output": ["MODEL", "CLIP", "VAE"]}
    native_schema["EmptyLatentImage"] = {"input": {"required": {"width": ["INT"], "height": ["INT"], "batch_size": ["INT"]}}, "output": ["LATENT"]}
    native_schema["VHS_VideoCombine"] = {
        "input": {"required": {"images": ["IMAGE"], "frame_rate": ["INT"], "loop_count": ["INT"], "filename_prefix": ["STRING"], "format": ["STRING"], "save_output": ["BOOLEAN"]}},
        "output": [],
    }

    submitted: list[dict[str, Any]] = []
    history_store: dict[str, dict[str, Any]] = {}
    upload_idx = 0

    def _mock_http_json(url: str, data: dict | None = None, timeout: int = 120) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(url)
        if parsed.path in ("/system_stats", "/queue", "/free"):
            return {"ok": True}
        if parsed.path == "/object_info":
            return native_schema
        if parsed.path.startswith("/object_info/"):
            cn = parsed.path.split("/object_info/", 1)[1]
            return {cn: native_schema[cn]} if cn in native_schema else {}
        if parsed.path == "/prompt" and data is not None:
            pg = data["prompt"]
            submitted.append(pg)
            pid = f"pid_{len(submitted)}"
            if any(n.get("class_type") == "VHS_VideoCombine" for n in pg.values()):
                history_store[pid] = {"outputs": {"8": {"gifs": [{"filename": "vhs.mp4", "type": "output"}]}}}
            else:
                seg_tag = "s1" if len(submitted) == 1 else "s2"
                history_store[pid] = {
                    "outputs": {
                        "11": {"images": [{"filename": f"{seg_tag}_f_{i:02d}.png", "type": "output"} for i in range(22)]},
                        "14": {"audio": [{"filename": f"{seg_tag}_aud.wav", "type": "output"}]},
                    }
                }
            return {"prompt_id": pid}
        if parsed.path.startswith("/history/"):
            pid = parsed.path.split("/history/", 1)[1]
            return {pid: history_store[pid]} if pid in history_store else {}
        return {}

    def _mock_upload(base_url: str, image_path: Path, upload_name: str) -> str:
        nonlocal upload_idx
        upload_idx += 1
        return f"up_{upload_idx}.png"

    def _mock_view(base_url: str, info: dict[str, Any]) -> bytes:
        fn = str(info["filename"])
        if fn.startswith("s1_f_"):
            return seg1_pngs[int(fn.split("_")[-1].split(".")[0])]
        if fn.startswith("s2_f_"):
            return seg2_pngs[int(fn.split("_")[-1].split(".")[0])]
        if fn == "s1_aud.wav":
            return seg1_wav_b
        if fn == "s2_aud.wav":
            return seg2_wav_b
        if fn == "vhs.mp4":
            return vhs_mp4_b
        raise FileNotFoundError(fn)

    monkeypatch.setattr(studio_cli, "http_json", _mock_http_json)
    monkeypatch.setattr(studio_cli, "upload_image", _mock_upload)
    monkeypatch.setattr(video_workflow_adapters, "_http_get_json", lambda url, timeout=6.0: _mock_http_json(url))
    monkeypatch.setattr(video_workflow_adapters, "_comfy_view_bytes", _mock_view)

    vhs_tpl = video_workflow_adapters.load_custom_workflow_doc("custom_vhs_i2v_template")["prompt"]
    manifest_path = job_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({
            "projectId": "proj_chained",
            "animDefaults": {
                "out": str(job_dir),
                "width": 384,
                "height": 384,
                "cellSize": 96,
                "cols": 4,
                "targetFrames": 16,
                "fps": 12,
                "cutout": "none",
                "bgHex": "#1B1E24",
            },
            "animations": [
                {
                    "name": "combo_cleave",
                    "start": str(start_path),
                    "end": str(end_path),
                    "chainedFlf2v": True,
                    "loop": False,
                    "pingpong": False,
                    "returnToStart": False,
                    "prompt": "two-beat strike and recovery",
                    "videoBackend": "minimax_h3",
                    "syncAudio": True,
                },
                {
                    "name": "vhs_dash",
                    "start": str(start_path),
                    "prompt": "dash",
                    "videoBackend": "custom_workflow",
                    "customWorkflow": vhs_tpl,
                },
            ],
        }),
        encoding="utf-8",
    )

    rc = studio_cli.main(["batch", str(manifest_path), "--url", "http://127.0.0.1:59988", "--no-async-cutout"])
    assert rc == 0
    assert len(submitted) == 3  # 2 chained H3 segments + 1 custom VHS workflow

    combo_doc = json.loads((job_dir / "combo_cleave_animation.json").read_text(encoding="utf-8"))
    combo_wav, combo_sr = audio_post.read_wav(job_dir / "combo_cleave_synced_audio.wav")
    assert abs((len(combo_wav) / combo_sr) - (combo_doc["frameCount"] / 12.0)) <= (1.0 / combo_sr)

    peaks_combo = _detect_impulse_peaks_s(combo_wav[:, 0], combo_sr)
    assert len(peaks_combo) == 2
    tol = 0.5 * (1.0 / 12.0)
    for rgb_tag, aud_t in zip((flash_strike, flash_recover), peaks_combo):
        vis_hits = _find_flash_frames_on_sheet(job_dir / "combo_cleave_sheet.png", combo_doc, rgb_tag)
        assert vis_hits
        v0 = _packed_frame_window_s(combo_doc, vis_hits[0])[0]
        v1 = _packed_frame_window_s(combo_doc, vis_hits[-1])[1]
        assert (v0 - tol) <= aud_t <= (v1 + tol)

    # Export Godot 4 timeline pack and confirm synced audio + .import + GDScript
    roots = {
        "jobs_root": jobs_root,
        "vfx_root": out_root / "vfx_kits",
        "dir_kits_root": out_root / "directional_characters",
        "audio_kits_root": out_root / "audio_kits",
    }
    gd_pack = animation_timeline.export_godot4_timeline_pack(
        roots,
        {"target_type": "job_animation", "source_id": job_id, "item_id": "combo_cleave"},
        out_root / "audio_kits",
        out_root / "packs",
        godot_res_root="res://characters/knight",
    )
    assert gd_pack["ok"] is True and gd_pack["cues_count"] == 1
    with zipfile.ZipFile(out_root / "packs" / f"{gd_pack['pack_id']}.zip", "r") as zf:
        names = set(zf.namelist())
        assert "animation_events.json" in names
        assert "scripts/animation_audio_sync.gd" in names
        assert any(n.startswith("audio/") and n.endswith(".import") for n in names)


@pytest.mark.asyncio
async def test_http_video_workflows_api_wav_streaming_and_mcp_126_tool_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path / "output"
    jobs_root = out_root / "jobs"
    job_id = "20261206_191500_http_test"
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True)

    _make_sprite_rgba(64, 64).save(jdir / "slash_sheet.png", "PNG")
    _make_sprite_rgba(64, 64).save(jdir / "slash_preview.gif", "GIF")
    _make_sprite_rgba(64, 64).save(jdir / "slash_frames_board.png", "PNG")
    (jdir / "slash_synced_audio.wav").write_bytes(
        _wav_bytes_from_array(np.full((4000, 2), 0.1, dtype=np.float32), sr=24000)
    )
    (jdir / "slash_animation.json").write_text(
        json.dumps({"frameCount": 8, "columns": 4, "rows": 2, "fps": 12, "syncedAudio": "slash_synced_audio.wav", "syncedAudioKitId": "kit_demo"}),
        encoding="utf-8",
    )
    (jdir / "slash_anim_meta.json").write_text(
        json.dumps({"video_backend": "minimax_h3", "gen_s": 4.2, "pack_s": 0.4, "total_s": 4.6, "seed": 77}),
        encoding="utf-8",
    )

    monkeypatch.setattr(ui_server, "OUTPUT_ROOT", out_root)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", out_root / "audio_kits")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", out_root / "projects")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", out_root / "characters")

    state = ui_server.StudioState()

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        return {"queued": True, "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/")).status == 200

        r_list = await client.get("/api/video_workflows?probe=0")
        assert r_list.status == 200
        l_json = await r_list.json()
        assert [b["backend"] for b in l_json["backends"]] == ["wan2.2", "minimax_h3", "ltx_video", "custom_workflow"]

        r_bad = await client.post("/api/video_workflows", json={"id": "bad_ui", "workflow": {"nodes": [], "links": []}})
        assert r_bad.status == 400

        tpl_doc = video_workflow_adapters.load_custom_workflow_doc("custom_vhs_i2v_template")["prompt"]
        r_save = await client.post(
            "/api/video_workflows",
            json={"id": "my_h3_wf", "workflow": tpl_doc, "source_fps": 30},
        )
        assert r_save.status == 200
        saved_wf = (await r_save.json())["workflow"]
        assert saved_wf["source_fps"] == 30.0
        assert (await client.get("/api/video_workflows/my_h3_wf")).status == 200
        assert (await client.delete("/api/video_workflows/my_h3_wf")).status == 200

        r_assets = await client.get(f"/api/job_assets/{job_id}")
        assert r_assets.status == 200
        anim_asset = next(a for a in (await r_assets.json())["assets"] if a["kind"] == "animation")
        assert anim_asset["video_backend"] == "minimax_h3"
        r_wav = await client.get(anim_asset["synced_audio_url"])
        assert r_wav.status == 200 and (await r_wav.read())[:4] == b"RIFF"

    assert len(mcp_server.TOOLS) == 126
    anim_tool = next(t for t in mcp_server.TOOLS if t["name"] == "animate_sprite")
    batch_anim_tool = next(t for t in mcp_server.TOOLS if t["name"] == "batch_animate_sprites")
    assert "source_fps" in anim_tool["inputSchema"]["properties"]
    assert "source_fps" in batch_anim_tool["inputSchema"]["properties"]


# ---------------------------------------------------------------------------
# Codex Follow-Up Regression Suite: 30 FPS Video, 30 FPS PNG Sequences & VFR PTS
# ---------------------------------------------------------------------------

def test_custom_workflow_30fps_video_png_sequence_and_vfr_timestamps_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path / "output"
    jobs_root = out_root / "jobs"
    job_dir = jobs_root / "20261206_201500_30fps_custom"
    job_dir.mkdir(parents=True)

    start_path = job_dir / "hero_start.png"
    _make_sprite_rgba(96, 96).save(start_path, "PNG")

    sr = 24000
    flash_yellow = (250, 235, 20)

    # 30-frame 30.0 FPS video (1.000s) with flash on frame 15 ([0.500s, 0.533s])
    # + 1.000s stereo WAV with sharp audible marker at EXACTLY 0.500s (sample 12000)
    mp4_30fps = _encode_sprite_mp4_bytes(
        frame_count=30,
        w=96,
        h=96,
        fps=30.0,
        flash_frames={15: flash_yellow},
    )
    pngs_30fps = [
        _png_bytes(
            Image.alpha_composite(
                Image.new("RGBA", (96, 96), (27, 30, 36, 255)),
                _make_sprite_rgba(96, 96, shift_x=i - 15, flash_rgb=flash_yellow if i == 15 else None),
            ).convert("RGB")
        )
        for i in range(30)
    ]
    aud_1s = np.zeros((sr, 2), dtype=np.float32)  # 1.000s @ 24 kHz
    marker_s0 = int(round(0.500 * sr))  # 12000 -> 0.5000s!
    aud_1s[marker_s0 : marker_s0 + 36, :] = 0.80
    wav_1s_bytes = _wav_bytes_from_array(aud_1s, sr=sr)

    schema = _official_native_comfy_h3_schema()
    # Custom opaque video saver node with NO `frame_rate` input in the graph — proving Studio reads 30.0 FPS
    # directly from the returned `.mp4` container (`probe_video_stream_timing`), not from a hardcoded 24 FPS default!
    schema["CustomVideoAudioSaver"] = {
        "input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}},
        "output": [],
    }

    vid_workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "placeholder.png"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "7": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": "strike", "width": 384, "height": 384, "length": 30, "first_frame": ["4", 0]}},
        "9": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": 1, "steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["7", 0], "negative": ["5", 0], "latent_image": ["7", 1], "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "CustomVideoAudioSaver", "inputs": {"images": ["10", 0], "filename_prefix": "out30"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["9", 0], "vae": ["12", 0]}},
        "14": {"class_type": "SaveAudio", "inputs": {"audio": ["13", 0], "filename_prefix": "aud30"}},
    }
    png_workflow = copy.deepcopy(vid_workflow)
    png_workflow["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "seq30"}}

    history_store: dict[str, dict[str, Any]] = {}
    prompt_seq = 0

    def _mock_http_json(url: str, data: dict | None = None, timeout: int = 120) -> dict[str, Any]:
        nonlocal prompt_seq
        parsed = urllib.parse.urlparse(url)
        if parsed.path in ("/system_stats", "/queue", "/free"):
            return {"ok": True}
        if parsed.path == "/object_info":
            return schema
        if parsed.path.startswith("/object_info/"):
            cn = parsed.path.split("/object_info/", 1)[1]
            return {cn: schema[cn]} if cn in schema else {}
        if parsed.path == "/prompt" and data is not None:
            pg = data["prompt"]
            prompt_seq += 1
            pid = f"p30_{prompt_seq}"
            if pg["11"]["class_type"] == "CustomVideoAudioSaver":
                history_store[pid] = {
                    "outputs": {
                        "11": {"gifs": [{"filename": "clip_30fps.mp4", "type": "output"}]},
                        "14": {"audio": [{"filename": "aud_30fps.wav", "type": "output"}]},
                    }
                }
            else:
                history_store[pid] = {
                    "outputs": {
                        "11": {"images": [{"filename": f"seq30_{i:02d}.png", "type": "output"} for i in range(30)]},
                        "14": {"audio": [{"filename": "aud_30fps.wav", "type": "output"}]},
                    }
                }
            return {"prompt_id": pid}
        if parsed.path.startswith("/history/"):
            pid = parsed.path.split("/history/", 1)[1]
            return {pid: history_store[pid]} if pid in history_store else {}
        return {}

    def _mock_view(base_url: str, info: dict[str, Any]) -> bytes:
        fn = str(info["filename"])
        if fn == "clip_30fps.mp4":
            return mp4_30fps
        if fn == "aud_30fps.wav":
            return wav_1s_bytes
        if fn.startswith("seq30_"):
            return pngs_30fps[int(fn.split("_")[-1].split(".")[0])]
        raise FileNotFoundError(fn)

    monkeypatch.setattr(studio_cli, "http_json", _mock_http_json)
    monkeypatch.setattr(studio_cli, "upload_image", lambda base_url, image_path, upload_name: "up_30.png")
    monkeypatch.setattr(video_workflow_adapters, "_http_get_json", lambda url, timeout=6.0: _mock_http_json(url))
    monkeypatch.setattr(video_workflow_adapters, "_comfy_view_bytes", _mock_view)

    # 1. Exact Codex reproduction: 30 FPS custom video workflow, NO speed change (30 frames @ 30 FPS), NO explicit sourceFps!
    #    PLUS 30 -> 15 @ 15 FPS (1.0x speed decimation) AND 30 -> 15 @ 10 FPS (1.5x slower playback: 0.500s -> 0.750s)!
    manifest_vid = job_dir / "manifest_30fps_vid.json"
    manifest_vid.write_text(
        json.dumps({
            "animDefaults": {
                "out": str(job_dir),
                "width": 384,
                "height": 384,
                "cellSize": 96,
                "cols": 6,
                "cutout": "none",
                "bgHex": "#1B1E24",
            },
            "animations": [
                {
                    "name": "vid30_1x",
                    "start": str(start_path),
                    "prompt": "strike",
                    "frames": 30,
                    "targetFrames": 30,
                    "fps": 30,
                    "loop": False,
                    "pingpong": False,
                    "videoBackend": "custom_workflow",
                    "customWorkflow": vid_workflow,
                    "syncAudio": True,
                },
                {
                    "name": "vid30_decim15",
                    "start": str(start_path),
                    "prompt": "strike",
                    "frames": 30,
                    "targetFrames": 15,
                    "fps": 15,
                    "loop": False,
                    "pingpong": False,
                    "videoBackend": "custom_workflow",
                    "customWorkflow": vid_workflow,
                    "syncAudio": True,
                },
                {
                    "name": "vid30_slow10",
                    "start": str(start_path),
                    "prompt": "strike",
                    "frames": 30,
                    "targetFrames": 15,
                    "fps": 10,
                    "loop": False,
                    "pingpong": False,
                    "videoBackend": "custom_workflow",
                    "customWorkflow": vid_workflow,
                    "syncAudio": True,
                },
            ],
        }),
        encoding="utf-8",
    )
    assert studio_cli.main(["batch", str(manifest_vid), "--url", "http://127.0.0.1:59988", "--no-async-cutout"]) == 0

    # Check 1A: 30 frames @ 30 FPS -> marker at 0.500s MUST stay at 0.500s (NOT 0.400s)!
    doc_30 = json.loads((job_dir / "vid30_1x_animation.json").read_text(encoding="utf-8"))
    assert doc_30["syncedAudioTimeMap"]["source_fps"] == pytest.approx(30.0, abs=0.05)
    wav_30, sr_30 = audio_post.read_wav(job_dir / "vid30_1x_synced_audio.wav")
    assert abs((len(wav_30) / sr_30) - 1.000) <= (1.0 / sr_30)
    onset_30 = float(np.where(np.abs(wav_30[:, 0]) > 0.2)[0][0]) / float(sr_30)
    assert onset_30 == pytest.approx(0.500, abs=0.005), f"30 FPS marker drifted to {onset_30:.4f}s (expected 0.500s)!"

    # Check 1B: 30 frames @ 30 FPS decimated to 15 frames @ 15 FPS (1.000s) -> marker still ~0.500s!
    wav_15, sr_15 = audio_post.read_wav(job_dir / "vid30_decim15_synced_audio.wav")
    assert abs((len(wav_15) / sr_15) - 1.000) <= (1.0 / sr_15)
    onset_15 = float(np.where(np.abs(wav_15[:, 0]) > 0.2)[0][0]) / float(sr_15)
    assert onset_15 == pytest.approx(0.500, abs=0.020)

    # Check 1C: 30 frames @ 30 FPS packed to 15 frames @ 10 FPS (1.500s) -> marker moves to 0.750s (NOT 0.600s)!
    wav_10, sr_10 = audio_post.read_wav(job_dir / "vid30_slow10_synced_audio.wav")
    assert abs((len(wav_10) / sr_10) - 1.500) <= (1.0 / sr_10)
    onset_10 = float(np.where(np.abs(wav_10[:, 0]) > 0.2)[0][0]) / float(sr_10)
    assert onset_10 == pytest.approx(0.750, abs=0.025)

    # 2. PNG-sequence custom workflow + synced audio:
    #    - WITHOUT explicit `sourceFps`: MUST reject cleanly instead of silently assuming 24 FPS!
    manifest_png_missing = job_dir / "manifest_png_missing_fps.json"
    manifest_png_missing.write_text(
        json.dumps({
            "animDefaults": {"out": str(job_dir), "cellSize": 96, "cutout": "none"},
            "animations": [{
                "name": "png30_missing",
                "start": str(start_path),
                "prompt": "strike",
                "frames": 30,
                "targetFrames": 30,
                "fps": 30,
                "loop": False,
                "pingpong": False,
                "videoBackend": "custom_workflow",
                "customWorkflow": png_workflow,
                "syncAudio": True,
            }],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="without an explicit source frame rate"):
        studio_cli.main(["batch", str(manifest_png_missing), "--url", "http://127.0.0.1:59988", "--no-async-cutout"])

    #    - WITH explicit `sourceFps: 30`: marker at 0.500s stays at 0.500s!
    manifest_png_ok = job_dir / "manifest_png_30fps.json"
    manifest_png_ok.write_text(
        json.dumps({
            "animDefaults": {"out": str(job_dir), "cellSize": 96, "cutout": "none"},
            "animations": [{
                "name": "png30_ok",
                "start": str(start_path),
                "prompt": "strike",
                "frames": 30,
                "targetFrames": 30,
                "fps": 30,
                "sourceFps": 30,
                "loop": False,
                "pingpong": False,
                "videoBackend": "custom_workflow",
                "customWorkflow": png_workflow,
                "syncAudio": True,
            }],
        }),
        encoding="utf-8",
    )
    assert studio_cli.main(["batch", str(manifest_png_ok), "--url", "http://127.0.0.1:59988", "--no-async-cutout"]) == 0
    wav_png30, sr_png30 = audio_post.read_wav(job_dir / "png30_ok_synced_audio.wav")
    onset_png30 = float(np.where(np.abs(wav_png30[:, 0]) > 0.2)[0][0]) / float(sr_png30)
    assert onset_png30 == pytest.approx(0.500, abs=0.005)

    # 3. Variable Frame Rate (`source_frame_timestamps_s` VFR):
    #    16 raw frames over 1.000s: frames 0..7 slow (0.100s each -> [0.00, 0.80]), frames 8..15 fast (0.025s each -> [0.80, 1.00]).
    #    Impulse at 0.805s (start of raw frame 8) MUST land on output frame 8 ([0.500s, 0.5625s]) when packed at constant 16 FPS!
    vfr_raw = tmp_path / "vfr_raw"
    vfr_raw.mkdir()
    for i in range(16):
        bg = Image.new("RGBA", (96, 96), (27, 30, 36, 255))
        bg.alpha_composite(_make_sprite_rgba(96, 96, shift_x=i - 8, flash_rgb=flash_yellow if i == 8 else None))
        bg.convert("RGB").save(vfr_raw / f"f_{i:04d}.png")
    vfr_pts = [i * 0.100 for i in range(8)] + [0.800 + (i - 8) * 0.025 for i in range(8, 16)]
    aud_vfr = np.zeros((sr, 2), dtype=np.float32)
    s_vfr = int(round(0.805 * sr))
    aud_vfr[s_vfr : s_vfr + 30, :] = 0.80
    vfr_wav_src = tmp_path / "vfr_src.wav"
    audio_post.write_wav(vfr_wav_src, aud_vfr, sample_rate=sr)

    vfr_job = jobs_root / "20261206_201500_vfr_case"
    pack_spritesheet.pack_animation(
        vfr_raw, vfr_job, "vfr_hit", cell_size=96, target_frames=16, fps=16,
        loop=False, pingpong=False, cutout="none", trim_static=False, return_to_start=False,
    )
    video_workflow_adapters.attach_synced_audio_to_animation(
        src_wav_path=vfr_wav_src,
        audio_meta={"duration_s": 1.0, "sample_rate": sr, "channels": 2},
        job_out_dir=vfr_job,
        anim_name="vfr_hit",
        prompt_text="vfr strike",
        fps=16.0,
        loop=False,
        frame_count=16,
        backend_name="custom_workflow",
        output_root=out_root,
        raw_frame_count=16,
        source_frame_timestamps_s=vfr_pts,
        source_duration_s=1.0,
    )
    wav_vfr_out, sr_vfr_out = audio_post.read_wav(vfr_job / "vfr_hit_synced_audio.wav")
    onset_vfr = float(np.where(np.abs(wav_vfr_out[:, 0]) > 0.2)[0][0]) / float(sr_vfr_out)
    # Frame 8 in constant 16 FPS occupies [0.500s, 0.5625s]; 0.805s is 20% into frame 8 ([0.800, 0.825]) -> ~0.5125s!
    assert onset_vfr == pytest.approx(0.5125, abs=0.020), f"VFR marker landed at {onset_vfr:.4f}s instead of ~0.5125s!"


@pytest.mark.asyncio
async def test_h3_single_input_auto_fl2va_loop_flag_and_cell_stray_island_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path / "output"
    jobs_root = out_root / "jobs"
    src_jid = "20261206_210000_hero_src"
    src_dir = jobs_root / src_jid
    src_dir.mkdir(parents=True)
    _make_sprite_rgba(128, 128).save(src_dir / "hero_rgba.png", "PNG")

    monkeypatch.setattr(ui_server, "OUTPUT_ROOT", out_root)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", out_root / "projects")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", out_root / "characters")

    state = ui_server.StudioState()
    captured_manifests: list[dict[str, Any]] = []

    async def _capture_enqueue(**kwargs: Any) -> dict[str, Any]:
        mp = Path(kwargs["manifest_path"])
        captured_manifests.append(json.loads(mp.read_text(encoding="utf-8")))
        return {"queued": True, "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _capture_enqueue)
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        # 1. Single-input `preset="attack"` + `loopMode="forward_loop"` on `minimax_h3` -> auto-anchors `end` (`flf2v`) + `loop=True`!
        r1 = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_jid,
                "sourceFile": "hero_rgba.png",
                "preset": "attack",
                "loopMode": "forward_loop",
                "videoBackend": "minimax_h3",
                "prompt": "slash attack",
            },
        )
        assert r1.status == 200
        anim1 = captured_manifests[-1]["animations"][0]
        assert anim1["animMode"] == "flf2v"
        assert anim1["end"] == str(src_dir / "hero_rgba.png")
        assert anim1["loop"] is True
        assert anim1["closeCyclicLoop"] is True

        # 2. Single-input `preset="attack"` with default `loopMode="auto"` on `minimax_h3` -> auto-anchors `end` (`flf2v`) + one-shot `loop=False`!
        r2 = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_jid,
                "sourceFile": "hero_rgba.png",
                "preset": "attack",
                "videoBackend": "minimax_h3",
                "prompt": "slash attack",
            },
        )
        assert r2.status == 200
        anim2 = captured_manifests[-1]["animations"][0]
        assert anim2["animMode"] == "flf2v"
        assert anim2["end"] == str(src_dir / "hero_rgba.png")
        assert anim2["loop"] is False

    # 3. Verify `auto` protects intentional 8x8 fire sparks, electric arcs, and crisp props while stripping faint matte ghosts,
    #    and verify `pack_animation` preserves `<name>_sheet_uncleaned.png` across `auto`, `off`, and `strict` modes!
    cell = _make_sprite_rgba(256, 256)
    arr = np.asarray(cell, dtype=np.uint8).copy()
    arr[20:28, 20:28] = (255, 145, 25, 255)      # Intentional 8x8 fire spark (64 px!)
    arr[20:28, 220:228] = (110, 245, 255, 150)   # Intentional 8x8 glowing cyan electric spark (64 px!)
    arr[220:228, 20:28] = (105, 112, 125, 255)   # Intentional 8x8 opaque iron kunai / prop (64 px!)
    arr[10:15, 120:125] = (31, 34, 41, 70)       # Faint 5x5 dark BiRefNet matte ghost (25 px -> noise)
    arr[242:246, 120:125] = (40, 42, 48, 60)     # Faint 4x5 dark BiRefNet matte ghost (20 px -> noise)
    mixed_cell = Image.fromarray(arr, "RGBA")

    cleaned_auto, st_auto = pack_spritesheet._clean_cell_stray_alpha_islands(mixed_cell, mode="auto", return_stats=True)
    c_arr = np.asarray(cleaned_auto, dtype=np.uint8)
    # All 64 visible pixels of the 8x8 fire spark, 8x8 electric spark, and 8x8 prop MUST stay intact!
    assert int((c_arr[20:28, 20:28, 3] > 0).sum()) == 64
    assert np.array_equal(c_arr[20:28, 20:28], arr[20:28, 20:28])
    assert int((c_arr[20:28, 220:228, 3] > 0).sum()) == 64
    assert int((c_arr[220:228, 20:28, 3] > 0).sum()) == 64
    # Meanwhile the two faint matte ghosts were stripped
    assert int(c_arr[10:15, 120:125, 3].sum()) == 0
    assert int(c_arr[242:246, 120:125, 3].sum()) == 0
    assert st_auto["detached_preserved"] == 3 and st_auto["islands_removed"] == 2

    # End-to-end `pack_animation` with `cutout="birefnet"` (mocking BiRefNet ONNX alpha) across `auto`, `off`, and `strict`
    raw_frames_dir = tmp_path / "spark_raw"
    raw_frames_dir.mkdir()
    alpha_map_256 = np.zeros((256, 256), dtype=np.uint8)
    alpha_map_256[:, :] = arr[:, :, 3]
    # Ensure raw frame has dark matte `#1B1E24` behind transparent pixels + RGB from `arr`
    bg_base = np.full((256, 256, 3), (27, 30, 36), dtype=np.uint8)
    fg_m = arr[:, :, 3] > 0
    bg_base[fg_m] = arr[fg_m, :3]
    for f_i in range(4):
        Image.fromarray(bg_base, "RGB").save(raw_frames_dir / f"f_{f_i:04d}.png")

    monkeypatch.setattr(
        pack_spritesheet,
        "predict_alpha_birefnet",
        lambda rgb_im, model_path=None, session=None: Image.fromarray(alpha_map_256, "L"),
    )

    # Mode A: `auto` -> keeps 8x8 spark in `spark_auto_sheet.png` AND writes `spark_auto_sheet_uncleaned.png` because matte ghosts were cleaned!
    out_auto = tmp_path / "packed_auto"
    meta_auto = pack_spritesheet.pack_animation(
        raw_frames_dir, out_auto, "spark_auto",
        cell_size=256, cols=2, fps=12, loop=True, pingpong=False, target_frames=4,
        anchor="center", cutout="birefnet", pad_margin=0, session="dummy_sess",
        temporal_matting="off", clean_stray_islands="auto",
    )
    assert meta_auto["uncleanedSpriteSheet"] == "spark_auto_sheet_uncleaned.png"
    assert (out_auto / "spark_auto_sheet_uncleaned.png").is_file()
    assert meta_auto["alphaIslandCleanup"]["mode"] == "auto"
    assert meta_auto["alphaIslandCleanup"]["detachedDetailsPreserved"] >= 4
    with Image.open(out_auto / "spark_auto_sheet.png") as sh_a, Image.open(out_auto / "spark_auto_sheet_uncleaned.png") as sh_u:
        cell0_clean = np.asarray(sh_a.convert("RGBA"))[:256, :256]
        cell0_unclean = np.asarray(sh_u.convert("RGBA"))[:256, :256]
        _, n_clean_comp = pack_spritesheet.ndimage.label(cell0_clean[:, :, 3] > 24)
        _, n_unclean_comp = pack_spritesheet.ndimage.label(cell0_unclean[:, :, 3] > 24)
        # Clean sheet keeps hero + 8x8 fire spark + 8x8 electric spark + 8x8 prop (4 components);
        # `_sheet_uncleaned.png` retains those 4 PLUS the 2 pre-cleanup matte ghosts (6 components)!
        assert n_clean_comp == 4
        assert n_unclean_comp == 6

    # Mode B: `off` -> zero pixels removed!
    out_off = tmp_path / "packed_off"
    meta_off = pack_spritesheet.pack_animation(
        raw_frames_dir, out_off, "spark_off",
        cell_size=256, cols=2, fps=12, loop=True, pingpong=False, target_frames=4,
        anchor="center", cutout="birefnet", pad_margin=0, session="dummy_sess",
        temporal_matting="off", clean_stray_islands="off",
    )
    assert meta_off["alphaIslandCleanup"]["mode"] == "off"
    assert meta_off["alphaIslandCleanup"]["pixelsRemoved"] == 0

    # Mode C: `strict` -> strips small islands AND preserves `spark_strict_sheet_uncleaned.png`!
    out_strict = tmp_path / "packed_strict"
    meta_strict = pack_spritesheet.pack_animation(
        raw_frames_dir, out_strict, "spark_strict",
        cell_size=256, cols=2, fps=12, loop=True, pingpong=False, target_frames=4,
        anchor="center", cutout="birefnet", pad_margin=0, session="dummy_sess",
        temporal_matting="off", clean_stray_islands="strict",
    )
    assert meta_strict["alphaIslandCleanup"]["mode"] == "strict"
    assert (out_strict / "spark_strict_sheet_uncleaned.png").is_file()
    with Image.open(out_strict / "spark_strict_sheet.png") as sh_st_c, Image.open(out_strict / "spark_strict_sheet_uncleaned.png") as sh_st_u:
        _, n_st_c = pack_spritesheet.ndimage.label(np.asarray(sh_st_c.convert("RGBA"))[:256, :256, 3] > 24)
        _, n_st_u = pack_spritesheet.ndimage.label(np.asarray(sh_st_u.convert("RGBA"))[:256, :256, 3] > 24)
        assert n_st_c == 1 and n_st_u == 6

    # 4. Codex exact 512x512 full-pipeline regression:
    #    512x512 image with a 300x300 opaque body (90,000 px, where legacy 0.001*90000=90px threshold used to erase 64px!)
    #    and a detached 8x8 bright orange spark (64 px).
    raw_512_dir = tmp_path / "codex_512_spark_only"
    raw_512_dir.mkdir()
    rgb_512 = np.full((512, 512, 3), (27, 30, 36), dtype=np.uint8)
    alpha_512 = np.zeros((512, 512), dtype=np.uint8)
    # 300x300 opaque character body at [140:440, 140:440]
    rgb_512[140:440, 140:440] = (90, 130, 195)
    alpha_512[140:440, 140:440] = 255
    # Detached 8x8 bright orange spark at [60:68, 60:68] (64 visible pixels!)
    rgb_512[60:68, 60:68] = (255, 140, 20)
    alpha_512[60:68, 60:68] = 255
    for f_i in range(4):
        Image.fromarray(rgb_512, "RGB").save(raw_512_dir / f"f_{f_i:04d}.png")

    monkeypatch.setattr(
        pack_spritesheet,
        "predict_alpha_birefnet",
        lambda rgb_im, model_path=None, session=None: Image.fromarray(alpha_512, "L"),
    )

    # 4A. `auto` MUST preserve all 64 spark pixels per frame (both at 1:1 512 cell and downscaled 256 cell) with 0 removals!
    out_512_auto = tmp_path / "codex_512_auto"
    meta_512_auto = pack_spritesheet.pack_animation(
        raw_512_dir, out_512_auto, "hero512_auto",
        cell_size=512, cols=2, fps=12, loop=False, pingpong=False, target_frames=4,
        anchor="center", cutout="birefnet", pad_margin=16, session="dummy_sess",
        temporal_matting="auto", clean_stray_islands="auto",
    )
    assert meta_512_auto["alphaIslandCleanup"]["islandsRemoved"] == 0
    assert meta_512_auto["alphaIslandCleanup"]["pixelsRemoved"] == 0
    assert meta_512_auto["alphaIslandCleanup"]["detachedDetailsPreserved"] == 4
    assert not (out_512_auto / "hero512_auto_sheet_uncleaned.png").exists()
    with Image.open(out_512_auto / "hero512_auto_sheet.png") as sh512:
        sh_arr = np.asarray(sh512.convert("RGBA"))
        for idx_cell in range(4):
            rr, rc = divmod(idx_cell, 2)
            cell_slice = sh_arr[rr * 512 : (rr + 1) * 512, rc * 512 : (rc + 1) * 512]
            labeled_c, n_c = pack_spritesheet.ndimage.label(cell_slice[:, :, 3] > 24)
            assert n_c == 2, f"Expected body + detached 8x8 spark (2 components) in frame {idx_cell}, got {n_c}"
            comp_sizes = sorted(int(x) for x in np.bincount(labeled_c.ravel())[1:])
            assert comp_sizes[0] >= 50, f"Spark shrunk/vanished in frame {idx_cell}: sizes={comp_sizes}"

    # Also verify downscaled 256x256 cell + 64x64 pixel-art grid preserve the detached spark in `auto`!
    out_256_auto = tmp_path / "codex_256_auto"
    meta_256_auto = pack_spritesheet.pack_animation(
        raw_512_dir, out_256_auto, "hero256_auto",
        cell_size=256, cols=2, fps=12, loop=False, pingpong=False, target_frames=4,
        anchor="center", cutout="birefnet", pad_margin=12, session="dummy_sess",
        temporal_matting="auto", clean_stray_islands="auto",
    )
    assert meta_256_auto["alphaIslandCleanup"]["islandsRemoved"] == 0
    assert meta_256_auto["alphaIslandCleanup"]["pixelsRemoved"] == 0
    assert meta_256_auto["alphaIslandCleanup"]["detachedDetailsPreserved"] == 4

    # 4B. Destructive `strict` on the same 512x512 (300x300 body + 8x8 spark) input MUST record the Pass-1 removal
    #     (`islandsRemoved == 4`, `pixelsRemoved == 256`) AND retain a recoverable `_sheet_uncleaned.png` with the spark intact!
    out_512_strict = tmp_path / "codex_512_strict"
    meta_512_strict = pack_spritesheet.pack_animation(
        raw_512_dir, out_512_strict, "hero512_strict",
        cell_size=512, cols=2, fps=12, loop=False, pingpong=False, target_frames=4,
        anchor="center", cutout="birefnet", pad_margin=16, session="dummy_sess",
        temporal_matting="auto", clean_stray_islands="strict",
    )
    assert meta_512_strict["alphaIslandCleanup"]["islandsRemoved"] == 4
    assert meta_512_strict["alphaIslandCleanup"]["pixelsRemoved"] == 256
    assert meta_512_strict["uncleanedSpriteSheet"] == "hero512_strict_sheet_uncleaned.png"
    assert (out_512_strict / "hero512_strict_sheet_uncleaned.png").is_file()
    with Image.open(out_512_strict / "hero512_strict_sheet.png") as sh_clean, Image.open(out_512_strict / "hero512_strict_sheet_uncleaned.png") as sh_backup:
        c0_clean = np.asarray(sh_clean.convert("RGBA"))[:512, :512]
        c0_backup = np.asarray(sh_backup.convert("RGBA"))[:512, :512]
        _, n_clean = pack_spritesheet.ndimage.label(c0_clean[:, :, 3] > 24)
        lbl_bak, n_backup = pack_spritesheet.ndimage.label(c0_backup[:, :, 3] > 24)
        assert n_clean == 1  # spark stripped in strict sheet
        assert n_backup == 2  # spark retained in recoverable uncleaned backup sheet!
        bak_sizes = sorted(int(x) for x in np.bincount(lbl_bak.ravel())[1:])
        assert bak_sizes[0] >= 50

    # HTTP validation for `cleanStrayIslands`
    async with TestClient(TestServer(app)) as client2:
        r_off = await client2.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_jid,
                "sourceFile": "hero_rgba.png",
                "preset": "attack",
                "cleanStrayIslands": "off",
                "prompt": "fire slash",
            },
        )
        assert r_off.status == 200
        assert captured_manifests[-1]["animations"][0]["cleanStrayIslands"] == "off"

        r_bad_clean = await client2.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_jid,
                "sourceFile": "hero_rgba.png",
                "cleanStrayIslands": "invalid_mode",
            },
        )
        assert r_bad_clean.status == 400



