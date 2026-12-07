"""Local AI Brush & Mask Inpainting engine using ComfyUI Qwen-Image-Edit + BiRefNet + bit-exact mask compositing."""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any
import urllib.parse
import urllib.request
import uuid

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

try:
    from studio_runtime import birefnet_cutout, directional_character, projects, refinement, style_guide, ui_kit, version_history, vfx_kit, world_kit
except ImportError:
    import birefnet_cutout  # type: ignore[no-redef]
    import directional_character  # type: ignore[no-redef]
    import projects  # type: ignore[no-redef]
    import refinement  # type: ignore[no-redef]
    import style_guide  # type: ignore[no-redef]
    import ui_kit  # type: ignore[no-redef]
    import version_history  # type: ignore[no-redef]
    import vfx_kit  # type: ignore[no-redef]
    import world_kit  # type: ignore[no-redef]

DEFAULT_COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
STUDIO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = STUDIO_ROOT / "models"
MATTE_RGB = (27, 30, 36)
_REMOVAL_WORDS = ("remove", "erase", "delete", "clean", "clear", "strip", "empty")


class StaleEditError(RuntimeError):
    """Raised when applying a staged AI edit whose underlying target image changed since staging."""


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def _save_png_atomic(im: Image.Image, path: Path) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_save_png(im, path, compress_level=1)


def _encode_png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _file_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _decode_b64_png(raw: str) -> Image.Image:
    s = str(raw or "").strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    data = base64.b64decode(s)
    return Image.open(io.BytesIO(data))


def _validate_edit_id(edit_id: str) -> str:
    return refinement._validate_id(edit_id, "edit_id")


def _safe_edit_dir(staged_root: Path, edit_id: str) -> Path:
    return refinement._safe_child_dir(staged_root, _validate_edit_id(edit_id), "edit_id")


# --- Mask Rasterization & Bit-Exact Preservation Compositing ---


def build_mask_image(
    width: int,
    height: int,
    *,
    mask_png_b64: str | None = None,
    mask_strokes: list[dict[str, Any]] | None = None,
    mask_rects: list[dict[str, Any]] | None = None,
    expand_px: int = 4,
    feather_px: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize painted strokes/rects/PNG into (hard_mask_u8, soft_mask_f32) strictly zero outside mask."""
    w = max(1, int(width))
    h = max(1, int(height))
    exp = max(0, min(16, int(expand_px)))
    fth = max(0, min(24, int(feather_px)))

    canvas = Image.new("L", (w, h), 0)
    if mask_png_b64 and str(mask_png_b64).strip():
        up = _decode_b64_png(mask_png_b64)
        if "A" in up.getbands() and np.asarray(up.convert("L")).max() == 0:
            up_l = up.getchannel("A")
        else:
            up_l = up.convert("L")
        if up_l.size != (w, h):
            up_l = up_l.resize((w, h), Image.Resampling.BILINEAR)
        cur_arr = np.maximum(np.asarray(canvas, dtype=np.uint8), np.asarray(up_l, dtype=np.uint8))
        canvas = Image.fromarray(cur_arr, "L")

    draw = ImageDraw.Draw(canvas)
    min_dim = float(max(1, min(w, h)))

    if isinstance(mask_strokes, list):
        for st in mask_strokes[:8000]:
            if not isinstance(st, dict):
                continue
            pts = st.get("points")
            if isinstance(pts, list) and pts:
                coords_flat = [
                    abs(float(v))
                    for pt in pts
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2
                    for v in (pt[0], pt[1])
                ]
                raw_r = float(st.get("radius", st.get("r", 0.05)))
                is_px = (coords_flat and max(coords_flat) > 1.0) or raw_r > 1.0
                r = max(1.5, raw_r if is_px else max(0.004, min(0.35, raw_r)) * min_dim)
                px_pts: list[tuple[float, float]] = []
                for pt in pts:
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        continue
                    px = float(pt[0]) if is_px else max(0.0, min(1.0, float(pt[0]))) * (w - 1)
                    py = float(pt[1]) if is_px else max(0.0, min(1.0, float(pt[1]))) * (h - 1)
                    px = max(0.0, min(float(w - 1), px))
                    py = max(0.0, min(float(h - 1), py))
                    px_pts.append((px, py))
                    draw.ellipse([px - r, py - r, px + r, py + r], fill=255)
                if len(px_pts) >= 2:
                    draw.line(px_pts, fill=255, width=max(2, int(round(r * 2.0))))
            else:
                raw_x = float(st.get("x", 0.5))
                raw_y = float(st.get("y", 0.5))
                raw_r = float(st.get("radius", st.get("r", 0.05)))
                is_px = max(abs(raw_x), abs(raw_y), abs(raw_r)) > 1.0
                if is_px:
                    cx = max(0.0, min(float(w - 1), raw_x))
                    cy = max(0.0, min(float(h - 1), raw_y))
                    r = max(1.5, raw_r)
                else:
                    cx = max(0.0, min(1.0, raw_x)) * (w - 1)
                    cy = max(0.0, min(1.0, raw_y)) * (h - 1)
                    r = max(1.5, max(0.004, min(0.35, raw_r)) * min_dim)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)

    if isinstance(mask_rects, list):
        for rc in mask_rects[:64]:
            if not isinstance(rc, dict):
                continue
            raw_x = float(rc.get("x", 0.0))
            raw_y = float(rc.get("y", 0.0))
            raw_w = float(rc.get("w", 0.1))
            raw_h = float(rc.get("h", 0.1))
            if max(abs(raw_x), abs(raw_y), abs(raw_w), abs(raw_h)) > 1.0:
                rx = raw_x / float(w)
                ry = raw_y / float(h)
                rw = raw_w / float(w)
                rh = raw_h / float(h)
            else:
                rx, ry, rw, rh = raw_x, raw_y, raw_w, raw_h
            rx = max(0.0, min(1.0 - 1.0 / float(w), rx))
            ry = max(0.0, min(1.0 - 1.0 / float(h), ry))
            rw = max(1.0 / float(w), min(1.0 - rx, rw))
            rh = max(1.0 / float(h), min(1.0 - ry, rh))
            x0 = max(0, min(w - 2, int(round(rx * w))))
            y0 = max(0, min(h - 2, int(round(ry * h))))
            x1 = min(w - 1, max(x0 + 1, int(round((rx + rw) * w)) - 1))
            y1 = min(h - 1, max(y0 + 1, int(round((ry + rh) * h)) - 1))
            draw.rectangle([x0, y0, x1, y1], fill=255)

    hard_arr = np.where(np.asarray(canvas, dtype=np.uint8) >= 32, 255, 0).astype(np.uint8)
    if not hard_arr.any():
        raise ValueError("Mask is empty: paint strokes or provide mask coordinates")

    if exp > 0:
        exp_im = Image.fromarray(hard_arr, "L").filter(ImageFilter.MaxFilter(exp * 2 + 1))
        hard_arr = np.where(np.asarray(exp_im, dtype=np.uint8) >= 128, 255, 0).astype(np.uint8)

    if fth > 0:
        # Feather strictly inward smoothly 0.0 -> 1.0 using Euclidean distance ramp
        dist = ndimage.distance_transform_edt(hard_arr > 0).astype(np.float32)
        t = np.clip(dist / float(max(1, fth)), 0.0, 1.0)
        soft = np.where(hard_arr > 0, t * t * (3.0 - 2.0 * t), 0.0).astype(np.float32)
    else:
        soft = (hard_arr > 0).astype(np.float32)

    return hard_arr, soft


def composite_inpainted_region(
    orig_rgba: Image.Image,
    edited_rgba: Image.Image,
    hard_mask_u8: np.ndarray,
    soft_mask_f32: np.ndarray,
) -> tuple[Image.Image, dict[str, Any]]:
    """Blend edited_rgba strictly inside hard_mask_u8 in premultiplied RGBA, preserving outside bit-for-bit."""
    orig_im = orig_rgba.convert("RGBA")
    edit_im = edited_rgba.convert("RGBA")
    if edit_im.size != orig_im.size:
        e_raw = np.asarray(edit_im, dtype=np.uint8)
        rs_rgb, rs_a = birefnet_cutout.resize_premultiplied_rgba(e_raw[:, :, :3], e_raw[:, :, 3], orig_im.size)
        edit_im = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")

    o_arr = np.asarray(orig_im, dtype=np.uint8).copy()
    e_arr = np.asarray(edit_im, dtype=np.uint8)
    inside = hard_mask_u8 > 0
    outside = ~inside

    m = np.clip(soft_mask_f32, 0.0, 1.0)[:, :, None]
    out_arr = o_arr.copy()
    a_o = o_arr[:, :, 3:4].astype(np.float32) / 255.0
    a_e = e_arr[:, :, 3:4].astype(np.float32) / 255.0
    pm_o = o_arr[:, :, :3].astype(np.float32) * a_o
    pm_e = e_arr[:, :, :3].astype(np.float32) * a_e
    pm_mix = pm_o * (1.0 - m) + pm_e * m
    a_mix = np.clip(a_o * (1.0 - m) + a_e * m, 0.0, 1.0)
    rgb_mix = np.where(a_mix > 1e-4, np.clip(pm_mix / np.maximum(a_mix, 1e-4), 0.0, 255.0), 0.0)
    blended = np.concatenate([rgb_mix, a_mix * 255.0], axis=2)
    out_arr[inside] = np.clip(np.round(blended[inside]), 0, 255).astype(np.uint8)
    out_arr[inside & (out_arr[:, :, 3] == 0), :3] = 0

    outside_total = int(outside.sum())
    outside_changed = int((np.any(out_arr != o_arr, axis=2) & outside).sum())
    inside_total = int(inside.sum())
    inside_changed = int((np.any(out_arr != o_arr, axis=2) & inside).sum())
    metrics = {
        "outside_mask_pixels_total": outside_total,
        "outside_mask_pixels_changed": outside_changed,
        "inside_mask_pixels_total": inside_total,
        "inside_mask_pixels_changed": inside_changed,
        "mask_coverage_pct": round(float(inside_total) / max(1.0, float(inside_total + outside_total)) * 100.0, 2),
    }
    return Image.fromarray(out_arr, "RGBA"), metrics


# --- ComfyUI Qwen-Image-Edit Masked Inpainting Graph ---


def _extract_style_lora(style_lora: dict[str, Any] | None) -> tuple[str, float]:
    if not isinstance(style_lora, dict):
        return "", 0.75
    lname = str(
        style_lora.get("name") or style_lora.get("filename") or style_lora.get("lora_name") or ""
    ).strip()
    raw_strength = (
        style_lora.get("strength")
        if style_lora.get("strength") is not None
        else style_lora.get("lora_strength")
    )
    strength = max(0.0, min(1.5, float(raw_strength if raw_strength is not None else 0.75)))
    return lname, strength


from studio_runtime import gpu_caps, laptop_models


def _build_edit_unet_loader(quant: str) -> dict[str, Any]:
    eff = gpu_caps.resolve_edit_quant(quant, MODELS_DIR)
    if eff == "nvfp4":
        return {"class_type": "UNETLoader", "inputs": {"unet_name": gpu_caps.EDIT_NVFP4_UNET_FILE, "weight_dtype": "default"}}
    unet_file = "qwen-image-edit-2511-Q6_K.gguf" if eff == "q6" else "qwen-image-edit-2511-Q4_K_M.gguf"
    return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet_file}}


def build_qwen_inpaint_graph(
    uploaded_matte: str,
    uploaded_mask: str,
    prompt_text: str,
    negative_text: str,
    *,
    seed: int = 31101,
    tier: str = "fast8",
    quant: str = "auto",
    denoise: float = 0.92,
    expand_px: int = 4,
    clip_device: str = "default",
    style_lora: dict[str, Any] | None = None,
    uploaded_style_ref: str | None = None,
    prefix: str = "slice10_inpaint",
) -> dict[str, dict[str, Any]]:
    """Build local Qwen-Image-Edit-2511 masked latent inpaint graph using DifferentialDiffusion + SetLatentNoiseMask."""
    is_pbr = str(tier or "fast8").strip().lower() == "pbr20"
    steps = 20 if is_pbr else 8
    cfg = 3.5 if is_pbr else 1.0
    lora_file = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"

    graph: dict[str, dict[str, Any]] = {
        "1": _build_edit_unet_loader(quant),
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "type": "qwen_image",
                "device": clip_device,
            },
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "5": {"class_type": "CFGNorm", "inputs": {"model": ["4", 0], "strength": 1.0}},
    }
    model_out: list[Any] = ["5", 0]
    if not is_pbr:
        graph["6"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["5", 0], "lora_name": lora_file, "strength_model": 1.0},
        }
        model_out = ["6", 0]
    sl_name, sl_strength = _extract_style_lora(style_lora)
    if sl_name:
        graph["7"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_out,
                "lora_name": sl_name,
                "strength_model": sl_strength,
            },
        }
        model_out = ["7", 0]

    graph["9"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": model_out}}
    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_matte}}
    graph["11"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_mask}}
    if uploaded_style_ref:
        graph["12"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_style_ref}}
    graph["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["3", 0]}}
    graph["22"] = {"class_type": "ImageToMask", "inputs": {"image": ["11", 0], "channel": "red"}}
    graph["23"] = {
        "class_type": "GrowMask",
        "inputs": {"mask": ["22", 0], "expand": max(0, int(expand_px)), "tapered_corners": True},
    }
    graph["24"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["21", 0], "mask": ["23", 0]}}
    pos_inputs: dict[str, Any] = {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt_text, "image1": ["10", 0]}
    neg_inputs: dict[str, Any] = {"clip": ["2", 0], "vae": ["3", 0], "prompt": negative_text}
    if uploaded_style_ref:
        pos_inputs["image2"] = ["12", 0]
    graph["30"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": pos_inputs,
    }
    graph["31"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": neg_inputs,
    }
    graph["32"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {"conditioning": ["30", 0], "reference_latents_method": "index_timestep_zero"},
    }
    graph["33"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {"conditioning": ["31", 0], "reference_latents_method": "index_timestep_zero"},
    }
    graph["40"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["9", 0],
            "positive": ["32", 0],
            "negative": ["33", 0],
            "latent_image": ["24", 0],
            "seed": int(seed),
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": max(0.15, min(1.0, float(denoise))),
        },
    }
    graph["41"] = {"class_type": "VAEDecode", "inputs": {"samples": ["40", 0], "vae": ["3", 0]}}
    graph["50"] = {"class_type": "SaveImage", "inputs": {"images": ["41", 0], "filename_prefix": prefix}}
    return graph


def build_qwen_inpaint_encode_graph(
    uploaded_matte: str,
    prompt_text: str,
    negative_text: str,
    pos_rel_path: str,
    neg_rel_path: str,
    *,
    clip_device: str = "default",
    uploaded_style_ref: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Two-Phase Phase A for Workbench inpaint/outpaint/upscale: encode both pos/neg to CPU .pt without loading UNET."""
    graph: dict[str, dict[str, Any]] = {
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "type": "qwen_image",
                "device": clip_device,
            },
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "10": {"class_type": "LoadImage", "inputs": {"image": uploaded_matte}},
    }
    pos_inputs: dict[str, Any] = {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt_text, "image1": ["10", 0]}
    neg_inputs: dict[str, Any] = {"clip": ["2", 0], "vae": ["3", 0], "prompt": negative_text}
    if uploaded_style_ref:
        graph["12"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_style_ref}}
        pos_inputs["image2"] = ["12", 0]
    graph.update({
        "30": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos_inputs},
        "31": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg_inputs},
        "32": {
            "class_type": "FluxKontextMultiReferenceLatentMethod",
            "inputs": {"conditioning": ["30", 0], "reference_latents_method": "index_timestep_zero"},
        },
        "33": {
            "class_type": "FluxKontextMultiReferenceLatentMethod",
            "inputs": {"conditioning": ["31", 0], "reference_latents_method": "index_timestep_zero"},
        },
        "34": {"class_type": "StudioSaveConditioning", "inputs": {"conditioning": ["32", 0], "rel_path": pos_rel_path}},
        "35": {"class_type": "StudioSaveConditioning", "inputs": {"conditioning": ["33", 0], "rel_path": neg_rel_path}},
    })
    return graph


def build_qwen_inpaint_from_cond_graph(
    uploaded_matte: str,
    uploaded_mask: str,
    pos_rel_path: str,
    neg_rel_path: str,
    *,
    seed: int = 31101,
    tier: str = "fast8",
    quant: str = "auto",
    denoise: float = 0.92,
    expand_px: int = 4,
    style_lora: dict[str, Any] | None = None,
    prefix: str = "slice10_inpaint",
) -> dict[str, dict[str, Any]]:
    """Two-Phase Phase B masked inpaint graph using cached CPU conditioning (no CLIPLoader swap)."""
    is_pbr = str(tier or "fast8").strip().lower() == "pbr20"
    steps = 20 if is_pbr else 8
    cfg = 3.5 if is_pbr else 1.0
    lora_file = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"

    graph: dict[str, dict[str, Any]] = {
        "1": _build_edit_unet_loader(quant),
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "5": {"class_type": "CFGNorm", "inputs": {"model": ["4", 0], "strength": 1.0}},
    }
    model_out: list[Any] = ["5", 0]
    if not is_pbr:
        graph["6"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["5", 0], "lora_name": lora_file, "strength_model": 1.0},
        }
        model_out = ["6", 0]
    sl_name, sl_strength = _extract_style_lora(style_lora)
    if sl_name:
        graph["7"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_out,
                "lora_name": sl_name,
                "strength_model": sl_strength,
            },
        }
        model_out = ["7", 0]

    graph["9"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": model_out}}
    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_matte}}
    graph["11"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_mask}}
    graph["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["3", 0]}}
    graph["22"] = {"class_type": "ImageToMask", "inputs": {"image": ["11", 0], "channel": "red"}}
    graph["23"] = {
        "class_type": "GrowMask",
        "inputs": {"mask": ["22", 0], "expand": max(0, int(expand_px)), "tapered_corners": True},
    }
    graph["24"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["21", 0], "mask": ["23", 0]}}
    graph["32"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": pos_rel_path}}
    graph["33"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": neg_rel_path}}
    graph["40"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["9", 0],
            "positive": ["32", 0],
            "negative": ["33", 0],
            "latent_image": ["24", 0],
            "seed": int(seed),
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": max(0.15, min(1.0, float(denoise))),
        },
    }
    graph["41"] = {"class_type": "VAEDecode", "inputs": {"samples": ["40", 0], "vae": ["3", 0]}}
    graph["50"] = {"class_type": "SaveImage", "inputs": {"images": ["41", 0], "filename_prefix": prefix}}
    return graph


def _upload_png_bytes(base_url: str, png_bytes: bytes, upload_name: str) -> str:
    boundary = f"----InpaintBoundary{uuid.uuid4().hex}"
    parts = [
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{upload_name}"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode("utf-8"),
        png_bytes,
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    req = urllib.request.Request(f"{base_url}/upload/image", data=b"".join(parts), method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["name"]


def _http_json(url: str, data: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    laptop_models.check_comfy_request(url, data)
    body = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(url, data=body, method="POST" if data is not None else "GET")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_lite_reference_edit(refs, prompt, negative, seed, width, height, prefix):
    from scripts.studio import build_flux2_fast_prompt

    width, height = laptop_models.image_size(width, height)
    if negative:
        prompt = f"{prompt}. Avoid: {negative}."
    return build_flux2_fast_prompt([ref for ref in refs if ref], prompt, seed, 4, width, height, prefix)


def _free_comfy_memory(base_url: str, unload_models: bool = False) -> None:
    try:
        _http_json(f"{base_url}/free", data={"unload_models": unload_models, "free_memory": True}, timeout=10)
    except Exception:
        pass


def _has_studio_batch_nodes(base_url: str) -> bool:
    try:
        r1 = _http_json(f"{base_url}/object_info/StudioSaveConditioning", timeout=5)
        r2 = _http_json(f"{base_url}/object_info/StudioLoadConditioningBatch", timeout=5)
        return "StudioSaveConditioning" in r1 and "StudioLoadConditioningBatch" in r2
    except Exception:
        return False


def _birefnet_module():
    try:
        from studio_runtime import birefnet_cutout  # type: ignore
        return birefnet_cutout
    except ImportError:
        import birefnet_cutout  # type: ignore
        return birefnet_cutout


def _release_cached_birefnet() -> None:
    try:
        _birefnet_module().release_cached_session()
    except Exception:
        pass


def _wait_prompt_done(base_url: str, prompt_id: str, timeout_s: int = 240) -> dict[str, Any]:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        hist = _http_json(f"{base_url}/history/{prompt_id}", timeout=15)
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI inpaint error: {json.dumps(status)}")
            outputs = entry.get("outputs")
            if outputs is not None:
                return entry
        elapsed = time.monotonic() - t0
        interval = 0.08 if elapsed < 2.0 else (0.15 if elapsed < 15.0 else 0.35)
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(interval, remaining))
    raise TimeoutError(f"Timed out waiting {timeout_s}s for ComfyUI inpaint prompt {prompt_id}")


def _wait_comfy_image(base_url: str, prompt_id: str, timeout_s: int = 240) -> Image.Image:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        hist = _http_json(f"{base_url}/history/{prompt_id}", timeout=15)
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI inpaint error: {json.dumps(status)}")
            for out_node in (entry.get("outputs") or {}).values():
                imgs = out_node.get("images") or []
                if imgs:
                    info = imgs[0]
                    if str(info.get("type", "output")) == "output":
                        out_root = (STUDIO_ROOT / "output").resolve()
                        sub = str(info.get("subfolder", "")).strip().replace("\\", "/").strip("/")
                        fname = str(info.get("filename", ""))
                        rel_parts = [p for p in sub.split("/") if p] + [fname] if fname else []
                        if rel_parts:
                            try:
                                local_path = (out_root.joinpath(*rel_parts)).resolve()
                                local_path.relative_to(out_root)
                                if local_path.is_file():
                                    with Image.open(local_path) as im:
                                        return im.convert("RGBA")
                            except ValueError:
                                pass
                    qs = urllib.parse.urlencode({
                        "filename": info["filename"],
                        "subfolder": info.get("subfolder", ""),
                        "type": info.get("type", "output"),
                    })
                    with urllib.request.urlopen(f"{base_url}/view?{qs}", timeout=30) as r:
                        return Image.open(io.BytesIO(r.read())).convert("RGBA")
        elapsed = time.monotonic() - t0
        interval = 0.08 if elapsed < 2.0 else (0.15 if elapsed < 15.0 else 0.35)
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(interval, remaining))
    raise TimeoutError(f"Timed out waiting {timeout_s}s for ComfyUI inpaint prompt {prompt_id}")


def _prune_workbench_cond_cache(cache_dir: Path, keep_max: int = 64) -> None:
    if not cache_dir.is_dir():
        return
    pts = sorted(cache_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in pts[keep_max:]:
        stale.unlink(missing_ok=True)


def _ensure_edit_cond_cached(
    base_url: str,
    matte_png_bytes: bytes,
    uploaded_matte: str,
    prompt_text: str,
    negative_text: str,
    *,
    clip_device: str = "default",
    uploaded_style_ref: str | None = None,
    style_ref_key: str = "",
    timeout_s: int = 600,
) -> tuple[str, str]:
    """Return cached (pos_rel, neg_rel) .pt conditioning keyed by SHA-256 of matte+prompts+style_ref."""
    digest = hashlib.sha256(
        b"|".join([
            matte_png_bytes,
            str(prompt_text).encode("utf-8"),
            str(negative_text).encode("utf-8"),
            str(clip_device).encode("utf-8"),
            str(style_ref_key).encode("utf-8"),
        ])
    ).hexdigest()[:24]
    rel_dir = "_cond_cache/workbench"
    pos_rel = f"{rel_dir}/{digest}_pos.pt"
    neg_rel = f"{rel_dir}/{digest}_neg.pt"
    pos_host = STUDIO_ROOT / "output" / pos_rel
    neg_host = STUDIO_ROOT / "output" / neg_rel
    if pos_host.is_file() and neg_host.is_file():
        now = time.time()
        try:
            os.utime(pos_host, (now, now))
            os.utime(neg_host, (now, now))
        except OSError:
            pass
        return pos_rel, neg_rel

    graph = build_qwen_inpaint_encode_graph(
        uploaded_matte,
        prompt_text,
        negative_text,
        pos_rel,
        neg_rel,
        clip_device=clip_device,
        uploaded_style_ref=uploaded_style_ref,
    )
    res = _http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=30)
    _wait_prompt_done(base_url, res["prompt_id"], timeout_s=timeout_s)
    _free_comfy_memory(base_url, unload_models=True)
    if not (pos_host.is_file() and neg_host.is_file()):
        raise FileNotFoundError(f"Encoded workbench conditioning missing on disk: {pos_host}")
    _prune_workbench_cond_cache(STUDIO_ROOT / "output" / rel_dir)
    return pos_rel, neg_rel


def _extract_inpaint_alpha(
    full_im: Image.Image,
    prompt_lower: str,
    *,
    skip_birefnet: bool = False,
) -> Image.Image:
    """Use cached BiRefNet when installed + #1B1E24 matte cleanup for crisp transparent background removal."""
    rgb = full_im.convert("RGB")
    arr_rgb = np.asarray(rgb, dtype=np.float32)
    if skip_birefnet:
        alpha_opaque = np.full(arr_rgb.shape[:2], 255, dtype=np.uint8)
        return Image.fromarray(np.dstack([arr_rgb.astype(np.uint8), alpha_opaque]), "RGBA")

    matte_ref = np.array(MATTE_RGB, dtype=np.float32)
    dist = np.abs(arr_rgb - matte_ref).mean(axis=2)

    biref_path = laptop_models.birefnet_path(MODELS_DIR)
    alpha_arr: np.ndarray | None = None
    if biref_path.is_file():
        try:
            bc = _birefnet_module()
            sess = bc.get_cached_session(biref_path)
            a_im = bc.predict_alpha_birefnet(rgb, biref_path, session=sess)
            alpha_arr = np.asarray(a_im, dtype=np.uint8).copy()
        except Exception:
            alpha_arr = None

    if alpha_arr is None:
        # Clean matte chroma fallback if onnxruntime isn't initialized
        alpha_arr = np.where(dist <= 14.0, 0, np.clip((dist - 14.0) * 18.0, 0, 255)).astype(np.uint8)
    else:
        alpha_arr[alpha_arr < 14] = 0
        is_remove = any(w in prompt_lower for w in _REMOVAL_WORDS)
        if is_remove:
            matte_cand = dist < 18.0
            labeled, n_comp = ndimage.label(matte_cand)
            if n_comp > 0:
                border_seed = np.zeros_like(matte_cand, dtype=bool)
                border_seed[0, :] = True
                border_seed[-1, :] = True
                border_seed[:, 0] = True
                border_seed[:, -1] = True
                seed_mask = border_seed | (alpha_arr < 14)
                seed_labels = np.unique(labeled[seed_mask & matte_cand])
                seed_labels = seed_labels[seed_labels > 0]
                if seed_labels.size > 0:
                    alpha_arr[np.isin(labeled, seed_labels)] = 0

    out_arr = np.dstack([arr_rgb.astype(np.uint8), alpha_arr])
    out_arr[alpha_arr == 0, :3] = 0
    return Image.fromarray(out_arr, "RGBA")


def _compute_mask_crop_box(hard_mask_u8: np.ndarray, w: int, h: int) -> tuple[int, int, int, int]:
    """Compute padded high-detail context crop box around hard_mask_u8."""
    ys, xs = np.where(hard_mask_u8 > 0)
    if ys.size == 0 or xs.size == 0:
        return (0, 0, int(w), int(h))
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    pad = max(96, int(round(1.5 * max(bw, bh))))
    return (max(0, x0 - pad), max(0, y0 - pad), min(int(w), x1 + 1 + pad), min(int(h), y1 + 1 + pad))


def _simulate_local_inpaint(
    orig_rgba: Image.Image,
    hard_mask_u8: np.ndarray,
    soft_mask_f32: np.ndarray,
    prompt: str,
) -> tuple[Image.Image, dict[str, Any]]:
    """Deterministic CPU-only masked edit used by fast unit/integration tests."""
    p_low = str(prompt or "").lower()
    arr = np.asarray(orig_rgba.convert("RGBA"), dtype=np.uint8).copy()
    if any(w in p_low for w in _REMOVAL_WORDS):
        edited = arr.copy()
        edited[:, :, 3] = 0
        edited[:, :, :3] = 0
        # For simulated removal, clear completely inside hard_mask_u8 without soft alpha remnant
        edited_im = Image.fromarray(edited, "RGBA")
        return composite_inpainted_region(orig_rgba, edited_im, hard_mask_u8, (hard_mask_u8 > 0).astype(np.float32))

    # Stylistic local recolor shift (ice blue/crystal tint inside mask)
    edited = arr.astype(np.float32).copy()
    edited[:, :, 0] = np.clip(edited[:, :, 0] * 0.65 + 45.0, 0, 255)
    edited[:, :, 1] = np.clip(edited[:, :, 1] * 0.90 + 60.0, 0, 255)
    edited[:, :, 2] = np.clip(edited[:, :, 2] * 1.15 + 95.0, 0, 255)
    edited[:, :, 3] = np.where(arr[:, :, 3] > 20, 255, 220)
    edited_im = Image.fromarray(edited.astype(np.uint8), "RGBA")
    return composite_inpainted_region(orig_rgba, edited_im, hard_mask_u8, soft_mask_f32)


def run_qwen_masked_inpaint(
    orig_rgba: Image.Image,
    hard_mask_u8: np.ndarray,
    soft_mask_f32: np.ndarray,
    *,
    prompt: str,
    negative_prompt: str = "",
    seed: int = 31101,
    tier: str = "fast8",
    denoise: float = 0.92,
    expand_px: int = 4,
    style_lora: dict[str, Any] | None = None,
    style_ref_path: Path | None = None,
    is_opaque_target: bool | None = None,
    comfy_url: str | None = None,
    simulate_offline: bool = False,
) -> tuple[Image.Image, dict[str, Any]]:
    """Run masked Qwen-Image-Edit-2511 inpainting with local mask crop-and-stitch and bit-exact compositing."""
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Edit prompt is required")
    orig_rgba = orig_rgba.convert("RGBA")
    w, h = orig_rgba.size
    orig_arr = np.asarray(orig_rgba, dtype=np.uint8)
    is_remove = any(w_tok in clean_prompt.lower() for w_tok in _REMOVAL_WORDS)
    opaque_src = bool(is_opaque_target) if is_opaque_target is not None else bool((orig_arr[:, :, 3] >= 245).all())
    mask_on = hard_mask_u8 > 0
    interior_only_mask = bool(mask_on.any() and (orig_arr[mask_on, 3] >= 245).all() and not is_remove)
    skip_biref = bool(opaque_src or interior_only_mask)

    cx0, cy0, cx1, cy1 = _compute_mask_crop_box(hard_mask_u8, w, h)
    if (cx1 - cx0) * (cy1 - cy0) >= int(0.85 * w * h):
        cx0, cy0, cx1, cy1 = 0, 0, w, h

    if simulate_offline:
        out_im, metrics = _simulate_local_inpaint(orig_rgba, hard_mask_u8, soft_mask_f32, clean_prompt)
        metrics["crop_box"] = [cx0, cy0, cx1, cy1]
        metrics["skipped_birefnet"] = skip_biref
        return out_im, metrics

    base_url = (comfy_url or DEFAULT_COMFY_URL).rstrip("/")
    crop_spr = orig_rgba.crop((cx0, cy0, cx1, cy1))
    crop_mask = hard_mask_u8[cy0:cy1, cx0:cx1]
    cw, ch = crop_spr.size
    lite = laptop_models.active()
    canvas_sz = 512 if lite else 768
    pad_box = round(canvas_sz * (704 if skip_biref else 576) / 768)
    scale = min(pad_box / max(1, cw), pad_box / max(1, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    ox = (canvas_sz - nw) // 2
    oy = (canvas_sz - nh) // 2

    # 1. Stage 768x768 #1B1E24 matte crop canvas + 768x768 mask canvas
    matte_im = Image.new("RGBA", (canvas_sz, canvas_sz), (*MATTE_RGB, 255))
    scaled_spr = crop_spr.resize((nw, nh), Image.Resampling.LANCZOS)
    matte_im.alpha_composite(scaled_spr, (ox, oy))
    matte_rgb = matte_im.convert("RGB")

    mask_im = Image.new("L", (canvas_sz, canvas_sz), 0)
    scaled_mask = Image.fromarray(crop_mask, "L").resize((nw, nh), Image.Resampling.NEAREST)
    mask_im.paste(scaled_mask, (ox, oy))
    mask_rgb = mask_im.convert("RGB")

    matte_buf, mask_buf = io.BytesIO(), io.BytesIO()
    matte_rgb.save(matte_buf, "PNG", compress_level=1)
    mask_rgb.save(mask_buf, "PNG", compress_level=1)
    matte_bytes = matte_buf.getvalue()

    tok = uuid.uuid4().hex[:8]
    up_matte = _upload_png_bytes(base_url, matte_bytes, f"inpaint_src_{tok}.png")
    up_mask = _upload_png_bytes(base_url, mask_buf.getvalue(), f"inpaint_msk_{tok}.png")
    up_style_ref: str | None = None
    style_ref_key = ""
    if style_ref_path is not None and Path(style_ref_path).is_file():
        s_bytes = Path(style_ref_path).read_bytes()
        up_style_ref = _upload_png_bytes(base_url, s_bytes, f"inpaint_style_{tok}.png")
        style_ref_key = hashlib.sha256(s_bytes).hexdigest()[:16]

    if is_remove:
        full_prompt = (
            f"Edit ONLY inside the masked region of image1: {clean_prompt}, revealing uniform flat solid #1B1E24 dark matte empty space where removed, "
            "strictly preserve all geometry, lighting, colors, and details of the unmasked subject"
        )
    else:
        full_prompt = (
            f"Edit ONLY inside the masked region of image1: {clean_prompt}, "
            "matching exact 2D game art style, lighting direction, crisp edges, and color harmony of image1 outside mask on solid #1B1E24 matte background"
        )
    full_neg = ", ".join(filter(None, [
        str(negative_prompt or "").strip(),
        "blurred seams, halo fringe, textured background, drop shadow, cropped frame, unintended changes outside mask",
    ]))

    _release_cached_birefnet()
    if lite:
        graph = build_lite_reference_edit([up_matte, up_mask, up_style_ref], full_prompt, full_neg,
                                          seed, canvas_sz, canvas_sz, f"lite_inpaint_{tok}")
    elif _has_studio_batch_nodes(base_url):
        pos_rel, neg_rel = _ensure_edit_cond_cached(
            base_url,
            matte_bytes,
            up_matte,
            full_prompt,
            full_neg,
            uploaded_style_ref=up_style_ref,
            style_ref_key=style_ref_key,
        )
        graph = build_qwen_inpaint_from_cond_graph(
            up_matte,
            up_mask,
            pos_rel,
            neg_rel,
            seed=seed,
            tier=tier,
            denoise=denoise,
            expand_px=0,
            style_lora=style_lora,
            prefix=f"slice10_inpaint_{tok}",
        )
    else:
        graph = build_qwen_inpaint_graph(
            up_matte,
            up_mask,
            full_prompt,
            full_neg,
            seed=seed,
            tier=tier,
            denoise=denoise,
            expand_px=0,
            style_lora=style_lora,
            uploaded_style_ref=up_style_ref,
            prefix=f"slice10_inpaint_{tok}",
        )
    res = _http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=30)
    raw_out_768 = _wait_comfy_image(base_url, res["prompt_id"], timeout_s=240)
    if (not skip_biref) and not lite and laptop_models.birefnet_path(MODELS_DIR).is_file():
        _free_comfy_memory(base_url, unload_models=True)
    rgba_768 = _extract_inpaint_alpha(raw_out_768, clean_prompt.lower(), skip_birefnet=skip_biref)
    cropped_back = rgba_768.crop((ox, oy, ox + nw, oy + nh)).resize((cw, ch), Image.Resampling.LANCZOS)
    stitched_im = orig_rgba.copy()
    stitched_im.paste(cropped_back, (cx0, cy0))

    eff_soft = (hard_mask_u8 > 0).astype(np.float32) if is_remove else soft_mask_f32
    out_im, metrics = composite_inpainted_region(orig_rgba, stitched_im, hard_mask_u8, eff_soft)
    metrics["crop_box"] = [cx0, cy0, cx1, cy1]
    metrics["skipped_birefnet"] = skip_biref
    return out_im, metrics


def _render_diff_visual(before: Image.Image, after: Image.Image, hard_mask_u8: np.ndarray) -> Image.Image:
    """Render an informative side-contrast heatmap highlighting edited mask pixels."""
    b = np.asarray(before.convert("RGBA"), dtype=np.float32)
    a = np.asarray(after.convert("RGBA"), dtype=np.float32)
    delta = np.abs(a - b).mean(axis=2)
    bg = np.full((before.height, before.width, 4), [18, 22, 30, 255], dtype=np.uint8)
    mask_on = hard_mask_u8 > 0
    bg[mask_on, 0] = np.clip(delta[mask_on] * 2.2 + 30.0, 0, 255).astype(np.uint8)
    bg[mask_on, 1] = np.clip(180.0 - delta[mask_on] * 0.5, 40, 255).astype(np.uint8)
    bg[mask_on, 2] = 255
    return Image.fromarray(bg, "RGBA")


# --- Staging, Preview, Apply & Discard Lifecycle ---


def _load_current_frame(ctx: dict[str, Any], frame_index: int) -> tuple[Image.Image, list[Image.Image], dict[str, Any]]:
    ttype = ctx["target_type"]
    if not ctx["is_sequence"]:
        with Image.open(ctx["image_path"]) as im:
            cur = im.convert("RGBA")
        return cur, [cur], {}
    if ttype in ("job_animation", "directional_clip"):
        frames, seq_meta = refinement._extract_job_anim_frames(
            ctx["sheet_path"], ctx["anim_json_path"] if ctx["anim_json_path"].is_file() else None
        )
        idx = max(0, min(len(frames) - 1, int(frame_index)))
        return frames[idx], frames, seq_meta
    # vfx_kit
    kit = ctx["kit"]
    kdir = ctx["root_dir"]
    frames = []
    for rel in kit.get("frame_files", []):
        with Image.open(kdir / rel) as im:
            frames.append(im.convert("RGBA"))
    idx = max(0, min(len(frames) - 1, int(frame_index)))
    return frames[idx], frames, {"fps": kit["fps"], "loop": kit["loop"], "frameCount": kit["frame_count"]}


def _compute_target_source_sha256(ctx: dict[str, Any], frame_index: int = 0) -> str:
    """Compute a content digest of the current on-disk target asset so stale staged previews cannot overwrite newer edits."""
    ttype = ctx["target_type"]
    if not ctx["is_sequence"]:
        return hashlib.sha256(ctx["image_path"].read_bytes()).hexdigest()
    if ttype in ("job_animation", "directional_clip"):
        return hashlib.sha256(ctx["sheet_path"].read_bytes()).hexdigest()
    # vfx_kit
    kit = ctx["kit"]
    kdir = ctx["root_dir"]
    frame_files = list(kit.get("frame_files", []))
    h = hashlib.sha256()
    h.update(f"count={len(frame_files)};".encode("utf-8"))
    if frame_files:
        idx = max(0, min(len(frame_files) - 1, int(frame_index)))
        fpath = kdir / frame_files[idx]
        if fpath.is_file():
            h.update(fpath.read_bytes())
    sheet_rel = str(kit.get("sheet_file") or "")
    if sheet_rel and (kdir / sheet_rel).is_file():
        h.update((kdir / sheet_rel).read_bytes())
    return h.hexdigest()


def _reset_target_approval(ctx: dict[str, Any], edit_id: str, now: str) -> None:
    """Return a modified asset (or its derived components) to Pending Review after AI inpainting."""
    version_history.reset_target_approval(ctx, f"AI inpaint {edit_id}", now, updated_by="system:ai_inpaint")


def stage_ai_edit(
    roots: dict[str, Path],
    staged_root: Path,
    target: dict[str, Any],
    *,
    prompt: str,
    negative_prompt: str = "",
    mask_png_b64: str | None = None,
    mask_strokes: list[dict[str, Any]] | None = None,
    mask_rects: list[dict[str, Any]] | None = None,
    frame_index: int = 0,
    seed: int = 31101,
    tier: str = "fast8",
    denoise: float = 0.92,
    expand_px: int = 4,
    feather_px: int = 6,
    comfy_url: str | None = None,
    simulate_offline: bool = False,
) -> dict[str, Any]:
    """Generate a masked AI inpaint result and stage before/after/mask previews before human approval."""
    t0 = time.perf_counter()
    ctx = refinement._resolve_target_context(roots, target)
    before_im, frames_all, _ = _load_current_frame(ctx, frame_index)
    idx = max(0, min(len(frames_all) - 1, int(frame_index))) if ctx["is_sequence"] else 0
    source_sha256 = _compute_target_source_sha256(ctx, idx)

    eff_prompt = str(prompt or "").strip()
    eff_neg = str(negative_prompt or "").strip()
    style_lora: dict[str, Any] | None = None
    style_ref_path: Path | None = None
    projects_root = roots.get("projects_root")
    if projects_root is not None:
        proj_id = ""
        if isinstance(ctx.get("kit"), dict):
            proj_id = str(ctx["kit"].get("project_id") or "").strip()
        elif ctx["target_type"] in ("job_still", "job_animation"):
            mpath = ctx["root_dir"] / "manifest.json"
            if mpath.is_file():
                try:
                    mraw = json.loads(mpath.read_text(encoding="utf-8"))
                    proj_id = str(mraw.get("projectId") or mraw.get("project_id") or "").strip()
                except Exception:
                    proj_id = ""
        if proj_id:
            try:
                proj = projects.get_project(projects_root, proj_id)
                if proj:
                    directives = style_guide.compile_style_directives(proj, asset_category="inpaint", roots=roots)
                    ref_paths = [Path(p) for p in (directives.get("reference_paths") or []) if Path(p).is_file()]
                    style_lora = directives.get("style_lora") if isinstance(directives.get("style_lora"), dict) else None
                    style_ref_path = ref_paths[0] if ref_paths else None
                    eff_prompt, eff_neg = style_guide.inject_style_into_prompt(
                        eff_prompt, eff_neg, directives, using_style_refs=bool(ref_paths)
                    )
            except Exception:
                pass

    hard_mask_u8, soft_mask_f32 = build_mask_image(
        before_im.width,
        before_im.height,
        mask_png_b64=mask_png_b64,
        mask_strokes=mask_strokes,
        mask_rects=mask_rects,
        expand_px=expand_px,
        feather_px=feather_px,
    )
    is_opaque_target = ctx["target_type"] == "world_component" and ctx["item_id"] in (
        "tile_primary", "tile_secondary", "backdrop", "backdrop_parallax", "atlas_autotile"
    )

    after_im, metrics = run_qwen_masked_inpaint(
        before_im,
        hard_mask_u8,
        soft_mask_f32,
        prompt=eff_prompt,
        negative_prompt=eff_neg,
        seed=seed,
        tier=tier,
        denoise=denoise,
        expand_px=expand_px,
        style_lora=style_lora,
        style_ref_path=style_ref_path,
        is_opaque_target=is_opaque_target,
        comfy_url=comfy_url,
        simulate_offline=simulate_offline,
    )

    edit_id = f"edit_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"
    edir = _safe_edit_dir(staged_root, edit_id)
    edir.mkdir(parents=True, exist_ok=True)
    mask_rgb_im = Image.fromarray(hard_mask_u8, "L")
    diff_im = _render_diff_visual(before_im, after_im, hard_mask_u8)

    _save_png_atomic(before_im, edir / "before.png")
    _save_png_atomic(mask_rgb_im, edir / "mask.png")
    _save_png_atomic(after_im, edir / "after.png")
    _save_png_atomic(diff_im, edir / "diff.png")

    wall_s = round(time.perf_counter() - t0, 2)
    meta = {
        "edit_id": edit_id,
        "status": "staged",
        "target": {
            "target_type": ctx["target_type"],
            "source_id": ctx["source_id"],
            "item_id": ctx["item_id"],
        },
        "label": ctx["label"],
        "frame_index": idx,
        "width": before_im.width,
        "height": before_im.height,
        "prompt": str(prompt).strip(),
        "negative_prompt": str(negative_prompt or "").strip(),
        "seed": int(seed),
        "tier": str(tier),
        "denoise": float(denoise),
        "expand_px": int(expand_px),
        "feather_px": int(feather_px),
        "simulate_offline": bool(simulate_offline),
        "source_sha256": source_sha256,
        "wall_s": wall_s,
        "preservation_metrics": metrics,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    _write_json_atomic(edir / "meta.json", meta)
    return _hydrate_staged_edit_from_dir(meta, edir)


def _hydrate_staged_edit_from_dir(meta: dict[str, Any], edir: Path) -> dict[str, Any]:
    out = copy.deepcopy(meta)
    out["ok"] = True
    out["before_png_b64"] = _file_to_b64(edir / "before.png")
    out["mask_png_b64"] = _file_to_b64(edir / "mask.png")
    out["after_png_b64"] = _file_to_b64(edir / "after.png")
    out["diff_png_b64"] = _file_to_b64(edir / "diff.png")
    return out


def _hydrate_staged_edit(
    meta: dict[str, Any],
    before_im: Image.Image,
    mask_im: Image.Image,
    after_im: Image.Image,
    diff_im: Image.Image,
) -> dict[str, Any]:
    out = copy.deepcopy(meta)
    out["ok"] = True
    out["before_png_b64"] = _encode_png_b64(before_im)
    out["mask_png_b64"] = _encode_png_b64(mask_im)
    out["after_png_b64"] = _encode_png_b64(after_im)
    out["diff_png_b64"] = _encode_png_b64(diff_im)
    return out


def get_staged_edit(staged_root: Path, edit_id: str) -> dict[str, Any] | None:
    edir = _safe_edit_dir(staged_root, edit_id)
    mpath = edir / "meta.json"
    if not mpath.is_file():
        return None
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    return _hydrate_staged_edit_from_dir(meta, edir)


def discard_staged_edit(staged_root: Path, edit_id: str) -> dict[str, Any]:
    edir = _safe_edit_dir(staged_root, edit_id)
    mpath = edir / "meta.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Unknown staged edit: {edit_id}")
    shutil.rmtree(edir, ignore_errors=True)
    return {"ok": True, "discarded": True, "edit_id": edit_id}


def _pad_or_resize_to(im: Image.Image, target_size: tuple[int, int], *, expand: dict[str, Any] | None = None, scale_factor: int | None = None, mode: str = "crisp_lanczos", simulate_offline: bool = False) -> Image.Image:
    if im.size == target_size:
        return im
    if expand:
        l_px = int(expand.get("left") or 0)
        t_px = int(expand.get("top") or 0)
        canvas = Image.new("RGBA", target_size, (0, 0, 0, 0))
        canvas.paste(im.convert("RGBA"), (l_px, t_px))
        return canvas
    if scale_factor and mode in ("pixel_nearest", "pixel_epx", "crisp_lanczos", "esrgan"):
        try:
            from studio_runtime import ai_outpaint_upscale  # noqa: PLC0415
        except ImportError:
            import ai_outpaint_upscale  # type: ignore[no-redef]
        up, _ = ai_outpaint_upscale._upscale_single_frame(im, scale_factor=int(scale_factor), mode=mode, simulate_offline=simulate_offline)
        if up.size == target_size:
            return up
    if mode == "pixel_nearest":
        return im.convert("RGBA").resize(target_size, Image.Resampling.NEAREST)
    raw = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    rs_rgb, rs_a = birefnet_cutout.resize_premultiplied_rgba(raw[:, :, :3], raw[:, :, 3], target_size)
    return Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")


def apply_staged_edit(
    roots: dict[str, Path],
    staged_root: Path,
    edit_id: str,
    *,
    qa_runner: Any | None = None,
) -> dict[str, Any]:
    """Commit staged AI inpaint, outpaint, or upscale onto target asset (backing up original first)."""
    edir = _safe_edit_dir(staged_root, edit_id)
    mpath = edir / "meta.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Unknown staged edit: {edit_id}")
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    if meta.get("status") == "applied":
        return {"ok": True, "already_applied": True, "edit_id": edit_id, "target": meta["target"]}

    target = meta["target"]
    ctx = refinement._resolve_target_context(roots, target)
    fidx_meta = int(meta.get("frame_index") or 0)
    expected_sha = str(meta.get("source_sha256") or "").strip()
    if expected_sha:
        current_sha = _compute_target_source_sha256(ctx, fidx_meta)
        if current_sha != expected_sha:
            raise StaleEditError(
                f"Staged edit {edit_id} is stale: target asset changed on disk since preview was generated. "
                "Regenerate preview before applying."
            )
    refinement._ensure_backup(ctx)
    version_history.ensure_initial_version(ctx)

    with Image.open(edir / "after.png") as aim:
        after_im = aim.convert("RGBA")

    edit_kind = str(meta.get("edit_kind") or "ai_inpaint").strip().lower()
    if edit_kind == "ai_outpaint":
        exp = meta.get("expand") or {}
        action_label = f"AI Outpaint (+L{exp.get('left',0)} +R{exp.get('right',0)} +T{exp.get('top',0)} +B{exp.get('bottom',0)})"
    elif edit_kind == "ai_upscale":
        action_label = f"AI Upscale {meta.get('scale_factor', 2)}x ({meta.get('upscale_mode', 'ai_detail')})"
    else:
        prompt_snip = str(meta.get("prompt") or "").strip()[:48]
        action_label = f"AI Inpaint: {prompt_snip}" if prompt_snip else f"AI Inpaint ({edit_id})"

    ttype = ctx["target_type"]
    now = _now_iso()
    bdir = ctx["backup_dir"]

    def _rescale_pivot(px: Any, py: Any) -> tuple[float | None, float | None]:
        if px is None or py is None or edit_kind != "ai_outpaint" or not isinstance(meta.get("expand"), dict):
            return (float(px) if px is not None else None, float(py) if py is not None else None)
        ow = max(1, int(meta.get("orig_width") or after_im.width))
        oh = max(1, int(meta.get("orig_height") or after_im.height))
        nw, nh = max(1, after_im.width), max(1, after_im.height)
        l_exp = int(meta["expand"].get("left") or 0)
        t_exp = int(meta["expand"].get("top") or 0)
        return (
            round((float(px) * ow + l_exp) / nw, 4),
            round((float(py) * oh + t_exp) / nh, 4),
        )

    if ttype in ("job_still", "world_component", "ui_component", "directional_direction"):
        _save_png_atomic(after_im, ctx["image_path"])
        _save_png_atomic(after_im, bdir / f"_inpaint_base_{ctx['image_path'].name}")
        refinement.reset_visual_refinement_ops_keep_pivot(roots, ctx, now)
        refinement._invalidate_stale_materials(ctx)
        if ttype == "job_still" and edit_kind == "ai_outpaint":
            jdir = ctx["root_dir"]
            refs = refinement._load_job_refinements(jdir)
            rec = (refs.get("items") or {}).get(ctx["item_id"])
            if isinstance(rec, dict) and isinstance(rec.get("ops"), dict):
                rpx, rpy = _rescale_pivot(rec["ops"].get("pivot_x"), rec["ops"].get("pivot_y"))
                if rpx is not None and rpy is not None:
                    rec["ops"]["pivot_x"], rec["ops"]["pivot_y"] = rpx, rpy
                    rec["updated_at"] = now
                    _write_json_atomic(jdir / "refinements.json", refs)
        version_history.reset_target_approval(ctx, action_label, now, updated_by=f"system:{edit_kind}")
        if ttype == "job_still":
            if qa_runner:
                qa_runner(ctx["root_dir"])
        elif ttype == "world_component":
            kdir, kit = ctx["root_dir"], ctx["kit"]
            comp = next((c for c in kit.get("components", []) if c.get("id") == ctx["item_id"]), None)
            if comp is not None:
                comp["width"], comp["height"] = after_im.size
                rpx, rpy = _rescale_pivot(comp.get("pivot_x"), comp.get("pivot_y"))
                if rpx is not None and rpy is not None:
                    comp["pivot_x"], comp["pivot_y"] = rpx, rpy
            if ctx["item_id"] in ("tile_primary", "tile_secondary"):
                refinement._rebuild_world_derived_atlas(kdir, kit)
            kit["updated_at"] = now
            world_kit.run_world_kit_qa(kdir, kit)
            world_kit.save_world_kit_raw(roots["worlds_root"], kit)
            world_kit.write_world_manifest(kdir, kit)
        elif ttype == "ui_component":
            kdir, kit = ctx["root_dir"], ctx["kit"]
            comp = next((c for c in kit.get("components", []) if c.get("id") == ctx["item_id"]), None)
            if comp is not None:
                comp["width"], comp["height"] = after_im.size
                rpx, rpy = _rescale_pivot(comp.get("pivot_x"), comp.get("pivot_y"))
                if rpx is not None and rpy is not None:
                    comp["pivot_x"], comp["pivot_y"] = rpx, rpy
            kit["updated_at"] = now
            ui_kit.run_ui_kit_qa(kdir, kit)
            ui_kit.save_ui_kit_raw(roots["ui_kits_root"], kit)
            ui_kit.write_kit_manifest(kdir, kit)
        elif ttype == "directional_direction":
            kdir, kit = ctx["root_dir"], ctx["kit"]
            drec = next((d for d in kit.get("directions", []) if d.get("direction") == ctx["item_id"]), None)
            if drec is not None:
                drec["width"], drec["height"] = after_im.size
                rpx, rpy = _rescale_pivot(drec.get("pivot_x"), drec.get("pivot_y"))
                if rpx is not None and rpy is not None:
                    drec["pivot_x"], drec["pivot_y"] = rpx, rpy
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
            directional_character.run_directional_character_qa(kdir, kit)
            directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit)
            directional_character.write_directional_manifest(kdir, kit)
    else:
        _, frames_all, seq_meta = _load_current_frame(ctx, fidx_meta)
        fidx = max(0, min(len(frames_all) - 1, fidx_meta))
        old_size = frames_all[0].size
        new_size = after_im.size if edit_kind in ("ai_outpaint", "ai_upscale") else old_size
        if edit_kind == "ai_inpaint" and after_im.size != old_size:
            after_im = after_im.resize(old_size, Image.Resampling.LANCZOS)

        exp_arg = meta.get("expand") if edit_kind == "ai_outpaint" else None
        sf_arg = int(meta.get("scale_factor") or 2) if edit_kind == "ai_upscale" else None
        umode_arg = str(meta.get("upscale_mode") or "crisp_lanczos")
        if umode_arg == "ai_detail" and bool(meta.get("apply_all_frames", True)):
            # Use crisp_lanczos on sibling frames if multi-frame resize needed without regenerating every frame
            sibling_mode = "crisp_lanczos"
        else:
            sibling_mode = umode_arg

        updated_frames = [
            after_im
            if i == fidx
            else (
                fr
                if new_size == fr.size
                else _pad_or_resize_to(
                    fr,
                    new_size,
                    expand=exp_arg,
                    scale_factor=sf_arg,
                    mode=sibling_mode,
                    simulate_offline=bool(meta.get("simulate_offline", False)),
                )
            )
            for i, fr in enumerate(frames_all)
        ]
        fps_val = int(seq_meta.get("fps") or 12)
        loop_val = bool(seq_meta.get("loop", True))

        if ttype in ("job_animation", "directional_clip"):
            cols_limit = 4 if ttype == "directional_clip" else max(1, len(updated_frames))
            gif_bg = (27, 30, 36) if ttype == "directional_clip" else (14, 18, 24)
            sheet, gif_frames, cols, rows, fmeta = refinement._pack_sheet_and_gif(
                updated_frames, fps=fps_val, loop=loop_val, cols_limit=cols_limit, gif_bg=gif_bg
            )
            _save_png_atomic(sheet, ctx["sheet_path"])
            if ttype == "job_animation" and ctx.get("board_path"):
                _save_png_atomic(refinement._build_frames_board(updated_frames), ctx["board_path"])
            frames_subdir = None
            anim_stem = ""
            if ttype == "job_animation" and ctx["anim_json_path"].name.endswith("_animation.json"):
                anim_stem = ctx["anim_json_path"].name[:-len("_animation.json")]
                frames_subdir = ctx["root_dir"] / f"{anim_stem}_frames"
            merged_fmeta, gif_durs = refinement._merge_preserved_frame_meta(
                fmeta,
                seq_meta.get("frames") or [],
                list(range(len(updated_frames))),
                fps_val=float(fps_val),
                tick_rate=int(seq_meta.get("tickRate") or 60),
                gif_frames=gif_frames if ttype == "job_animation" else None,
                frames_dir=frames_subdir,
                updated_frames=updated_frames,
            )
            if frames_subdir is not None and frames_subdir.is_dir():
                for idx_u, uf in enumerate(updated_frames):
                    _save_png_atomic(uf, frames_subdir / f"frame_{idx_u:03d}.png")
            if ttype == "job_animation" and anim_stem:
                refinement._invalidate_stale_anim_review_media(ctx["root_dir"], anim_stem)
            gif_frames[0].save(
                ctx["gif_path"],
                save_all=True,
                append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
                duration=gif_durs if len(gif_durs) == len(gif_frames) else max(16, int(round(1000.0 / fps_val))),
                loop=0 if loop_val else 1,
            )
            new_meta = {
                **seq_meta,
                "cellWidth": new_size[0],
                "cellHeight": new_size[1],
                "columns": cols,
                "rows": rows,
                "frameCount": len(updated_frames),
                "fps": fps_val,
                "loop": loop_val,
                "frames": merged_fmeta,
            }
            if edit_kind == "ai_outpaint" and seq_meta.get("pivotX") is not None and seq_meta.get("pivotY") is not None:
                rpx, rpy = _rescale_pivot(seq_meta["pivotX"], seq_meta["pivotY"])
                if rpx is not None and rpy is not None:
                    new_meta["pivotX"], new_meta["pivotY"] = rpx, rpy
            _write_json_atomic(ctx["anim_json_path"], new_meta)
            if ttype == "job_animation" and edit_kind == "ai_outpaint":
                jdir = ctx["root_dir"]
                refs = refinement._load_job_refinements(jdir)
                rec = (refs.get("items") or {}).get(ctx["item_id"])
                if isinstance(rec, dict) and isinstance(rec.get("ops"), dict):
                    rpx, rpy = _rescale_pivot(rec["ops"].get("pivot_x"), rec["ops"].get("pivot_y"))
                    if rpx is not None and rpy is not None:
                        rec["ops"]["pivot_x"], rec["ops"]["pivot_y"] = rpx, rpy
                        rec["updated_at"] = now
                        _write_json_atomic(jdir / "refinements.json", refs)
            _save_png_atomic(sheet, bdir / f"_inpaint_base_{ctx['sheet_path'].name}")
            _write_json_atomic(bdir / f"_inpaint_base_{ctx['anim_json_path'].name}", new_meta)
            refinement.reset_visual_refinement_ops_keep_pivot(roots, ctx, now)
            refinement._invalidate_stale_materials(ctx)
            version_history.reset_target_approval(ctx, action_label, now, updated_by=f"system:{edit_kind}")
            if ttype == "job_animation":
                if qa_runner:
                    qa_runner(ctx["root_dir"])
            elif ttype == "directional_clip":
                kdir, kit = ctx["root_dir"], ctx["kit"]
                crec = next((c for c in kit.get("clips", []) if c.get("clip_name") == ctx["item_id"]), None)
                if crec is not None:
                    crec["cell_width"], crec["cell_height"] = new_size
                kit["updated_at"] = now
                directional_character.run_directional_character_qa(kdir, kit)
                directional_character.save_directional_kit_raw(roots["dir_kits_root"], kit)
                directional_character.write_directional_manifest(kdir, kit)
        else:
            # vfx_kit
            kdir, kit = ctx["root_dir"], ctx["kit"]
            sheet, gif_frames, cols, rows, _ = refinement._pack_sheet_and_gif(
                updated_frames, fps=fps_val, loop=loop_val, cols_limit=8, gif_bg=(10, 13, 18)
            )
            for idx_u, fr_u in enumerate(updated_frames):
                _save_png_atomic(fr_u, kdir / kit["frame_files"][idx_u])
                _save_png_atomic(fr_u, bdir / f"_inpaint_base_{Path(kit['frame_files'][idx_u]).name}")
            _save_png_atomic(sheet, kdir / str(kit["sheet_file"]))
            _write_json_atomic(
                bdir / "_inpaint_base_vfx_meta.json",
                {
                    "frame_files": list(kit["frame_files"]),
                    "frame_count": len(updated_frames),
                    "frame_size": new_size[0],
                    "cols": cols,
                    "rows": rows,
                    "fps": fps_val,
                    "loop": loop_val,
                },
            )
            gif_frames[0].save(
                kdir / str(kit["gif_file"]),
                save_all=True,
                append_images=gif_frames[1:] if len(gif_frames) > 1 else [],
                duration=max(16, int(round(1000.0 / fps_val))),
                loop=0 if loop_val else 1,
            )
            kit["frame_size"] = new_size[0]
            refinement.reset_visual_refinement_ops_keep_pivot(roots, ctx, now)
            refinement._invalidate_stale_materials(ctx)
            version_history.reset_target_approval(ctx, action_label, now, updated_by=f"system:{edit_kind}")
            kit["updated_at"] = now
            vfx_kit.run_vfx_kit_qa(kdir, kit)
            vfx_kit.save_vfx_kit_raw(roots["vfx_root"], kit)
            vfx_kit.write_vfx_manifest(kdir, kit)

    meta["status"] = "applied"
    meta["updated_at"] = now
    _write_json_atomic(mpath, meta)

    version_history.record_version(
        ctx,
        action=edit_kind,
        label=action_label,
        details={"edit_id": edit_id, "edit_kind": edit_kind, "prompt": meta.get("prompt"), "frame_index": fidx_meta},
    )

    inspected = refinement.inspect_target(roots, target, frame_index=fidx_meta)
    inspected["applied_inpaint"] = True
    inspected["edit_kind"] = edit_kind
    inspected["approval_reset"] = True
    inspected["review_state"] = "pending"
    inspected["edit_id"] = edit_id
    inspected["source_sha256_after"] = _compute_target_source_sha256(ctx, fidx_meta)
    inspected["preservation_metrics"] = meta.get("preservation_metrics")
    return inspected
