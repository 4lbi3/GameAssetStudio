#!/usr/bin/env python3
"""General-purpose local Game Asset Studio CLI (ComfyUI + Docker + BiRefNet).

Apache 2.0 / MIT stack designed to work with any 2D game project via pluggable
profiles and game-agnostic modes:
- concept : Pure text-to-sprite via Qwen-Image-2512 Q6_K + 8-step Lightning
- style   : Original silhouette matching reference style(s) via Qwen-Image-Edit-2511
            with EmptySD3LatentImage (no layout tracing)
- variant : Layout-locked reskin/variant preserving ref1 structure + ref2 style
- fast    : Rapid multi-seed scouting via FLUX.2 [klein] 4B (4 steps)

Cutouts run via MIT-licensed BiRefNet ONNX inside the Docker container with
zero VRAM contention.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import html
import json
import math
import mimetypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_runtime import laptop_models, gpu_caps, video_workflow_adapters  # noqa: E402

DEFAULT_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")
CONTAINER_NAME = "game-asset-studio"
INTERIOR_BLACK_MAX = 8
MIN_INTERIOR_HOLE_FRACTION = 0.015


def _normalize_cutout_mode(raw: object) -> str:
    val = str(raw or "birefnet").strip().lower()
    if val == "rembg":
        return "birefnet"
    if val in {"colorkey", "black"}:
        return "black_flood"
    return val or "birefnet"


def prepare_reference_image(
    src_path: Path,
    target_size: int = 1024,
    fill_rgb: tuple[int, int, int] = (27, 30, 36),
    margin_ratio: float = 0.08,
) -> Image.Image:
    """Convert RGBA/RGB reference into a clean square RGB image on solid #1B1E24 matte."""
    with Image.open(src_path) as im:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (*fill_rgb, 255))
        bg.alpha_composite(rgba)
        rgb = bg.convert("RGB")

    canvas = Image.new("RGB", (target_size, target_size), fill_rgb)
    max_span = int(target_size * (1.0 - 2.0 * margin_ratio))
    w, h = rgb.size
    if w != target_size or h != target_size:
        scale = max_span / float(max(w, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (target_size - rgb.width) // 2
    oy = (target_size - rgb.height) // 2
    canvas.paste(rgb, (ox, oy))
    return canvas


def http_json(url: str, data: dict | None = None, timeout: int = 120) -> dict:
    laptop_models.check_comfy_request(url, data)
    req = urllib.request.Request(url)
    body = None
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=body, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_image(base_url: str, image_path: Path, upload_name: str) -> str:
    boundary = f"----StudioBoundary{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
    raw = image_path.read_bytes()
    parts = [
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{upload_name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8"),
        raw,
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    req = urllib.request.Request(f"{base_url}/upload/image", data=b"".join(parts), method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))["name"]


CONCEPT_NVFP4_UNET_FILE = gpu_caps.CONCEPT_NVFP4_UNET_FILE
EDIT_NVFP4_UNET_FILE = gpu_caps.EDIT_NVFP4_UNET_FILE


def gpu_supports_nvfp4() -> bool:
    return gpu_caps.gpu_supports_nvfp4()


def concept_nvfp4_available() -> bool:
    return gpu_caps.concept_nvfp4_available(STUDIO_ROOT / "models", nvfp4_ok=gpu_supports_nvfp4())


def edit_nvfp4_available() -> bool:
    return gpu_caps.edit_nvfp4_available(STUDIO_ROOT / "models", nvfp4_ok=gpu_supports_nvfp4())


def resolve_concept_quant(quant: str = "auto", *, prefer_q6: bool = False) -> str:
    return gpu_caps.resolve_concept_quant(
        quant,
        STUDIO_ROOT / "models",
        prefer_q6=prefer_q6,
        nvfp4_ok=gpu_supports_nvfp4(),
    )


def resolve_edit_quant_default() -> str:
    return "nvfp4" if edit_nvfp4_available() else "q4"


def _build_edit_unet_loader_node(quant: str) -> dict:
    eff = gpu_caps.resolve_edit_quant(
        quant,
        STUDIO_ROOT / "models",
        nvfp4_ok=gpu_supports_nvfp4(),
    )
    if eff == "nvfp4":
        return {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": EDIT_NVFP4_UNET_FILE, "weight_dtype": "default"},
        }
    unet_file = "qwen-image-edit-2511-Q6_K.gguf" if eff == "q6" else "qwen-image-edit-2511-Q4_K_M.gguf"
    return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet_file}}


def _build_concept_unet_pipeline(
    graph: dict[str, dict],
    quant: str,
    no_lightning: bool,
    easycache: float,
    compile_backend: str,
    style_lora: dict | None = None,
) -> list:
    """Populate UNET + VAE + optional Lightning LoRA + AuraFlow + EasyCache for Qwen-Image-2512."""
    eff_quant = resolve_concept_quant(quant, prefer_q6=bool(no_lightning))
    if eff_quant == "nvfp4":
        model_loader_node = {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": CONCEPT_NVFP4_UNET_FILE,
                "weight_dtype": "default",
            },
        }
    else:
        unet_file = "qwen-image-2512-Q4_K_M.gguf" if eff_quant == "q4" else "qwen-image-2512-Q6_K.gguf"
        model_loader_node = {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": unet_file},
        }

    graph["1"] = model_loader_node
    graph["3"] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": "qwen_image_vae.safetensors"},
    }
    aura_source = ["1", 0]
    if not no_lightning:
        graph["4"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors",
                "strength_model": 1.0,
            },
        }
        aura_source = ["4", 0]

    if isinstance(style_lora, dict) and style_lora.get("name") and float(style_lora.get("strength", 0.0)) > 0.0:
        graph["4b"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": aura_source,
                "lora_name": str(style_lora["name"]),
                "strength_model": float(style_lora["strength"]),
            },
        }
        aura_source = ["4b", 0]

    graph["5"] = {
        "class_type": "ModelSamplingAuraFlow",
        "inputs": {"model": aura_source, "shift": 3.1},
    }
    sampler_model: list = ["5", 0]
    if compile_backend != "none":
        graph["7"] = {
            "class_type": "TorchCompileModel",
            "inputs": {"model": sampler_model, "backend": compile_backend},
        }
        sampler_model = ["7", 0]
    if easycache > 0.0:
        graph["6"] = {
            "class_type": "EasyCache",
            "inputs": {
                "model": sampler_model,
                "reuse_threshold": float(easycache),
                "start_percent": 0.15,
                "end_percent": 0.95,
                "verbose": False,
            },
        }
        sampler_model = ["6", 0]
    return sampler_model


def build_encode_conditioning_prompt(
    clip_name: str,
    clip_type: str,
    text: str,
    rel_path: str,
    clip_device: str = "default",
) -> dict:
    """Two-Phase Phase A graph: encode text cleanly on GPU and save CPU conditioning cache."""
    return {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": clip_type, "device": clip_device},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["1", 0], "text": text},
        },
        "3": {
            "class_type": "StudioSaveConditioning",
            "inputs": {"conditioning": ["2", 0], "rel_path": rel_path},
        },
    }


def build_concept_from_cond_prompt(
    pos_rel_paths: list[str],
    neg_rel_paths: list[str],
    seed: int,
    steps: int,
    width: int,
    height: int,
    prefix: str,
    cfg: float = 1.0,
    no_lightning: bool = False,
    quant: str = "nvfp4",
    easycache: float = 0.0,
    compile_backend: str = "none",
    batch_size: int = 1,
    style_lora: dict | None = None,
    batch_slot: int = 0,
) -> dict:
    """Two-Phase Phase B Qwen-Image-2512 sampler using pre-encoded CPU conditioning (zero TE swap)."""
    graph: dict[str, dict] = {}
    sampler_model = _build_concept_unet_pipeline(
        graph, quant, no_lightning, easycache, compile_backend, style_lora=style_lora
    )
    graph["10"] = {
        "class_type": "StudioLoadConditioningBatch",
        "inputs": {"rel_paths": "\n".join(pos_rel_paths)},
    }
    graph["11"] = {
        "class_type": "StudioLoadConditioningBatch",
        "inputs": {"rel_paths": "\n".join(neg_rel_paths)},
    }
    eff_bsz = max(1, int(batch_size))
    eff_slot = max(0, int(batch_slot))
    if eff_bsz == 1 and eff_slot > 0:
        graph["12"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": eff_slot + 1},
        }
        graph["12b"] = {
            "class_type": "LatentFromBatch",
            "inputs": {"samples": ["12", 0], "batch_index": eff_slot, "length": 1},
        }
        latent_ref = ["12b", 0]
    else:
        graph["12"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": eff_bsz},
        }
        latent_ref = ["12", 0]
    graph["20"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": sampler_model,
            "positive": ["10", 0],
            "negative": ["11", 0],
            "latent_image": latent_ref,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    graph["21"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["20", 0], "vae": ["3", 0]},
    }
    graph["22"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["21", 0], "filename_prefix": prefix},
    }
    return graph


def build_concept_prompt(
    prompt_text: str,
    negative_text: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    prefix: str,
    cfg: float = 1.0,
    no_lightning: bool = False,
    quant: str = "q6",
    easycache: float = 0.0,
    compile_backend: str = "none",
    clip_device: str = "default",
    style_lora: dict | None = None,
    batch_slot: int = 0,
) -> dict:
    """From-scratch generation via Qwen-Image-2512 (Q6_K, Q4_K_M, or Blackwell NVFP4)."""
    graph: dict[str, dict] = {}
    sampler_model = _build_concept_unet_pipeline(
        graph, quant, no_lightning, easycache, compile_backend, style_lora=style_lora
    )
    graph["2"] = {
        "class_type": "CLIPLoader",
        "inputs": {
            "clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "type": "qwen_image",
            "device": clip_device,
        },
    }
    graph["10"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"clip": ["2", 0], "text": prompt_text},
    }
    graph["11"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"clip": ["2", 0], "text": negative_text},
    }
    eff_slot = max(0, int(batch_slot))
    if eff_slot > 0:
        graph["12"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": eff_slot + 1},
        }
        graph["12b"] = {
            "class_type": "LatentFromBatch",
            "inputs": {"samples": ["12", 0], "batch_index": eff_slot, "length": 1},
        }
        latent_ref = ["12b", 0]
    else:
        graph["12"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }
        latent_ref = ["12", 0]
    graph["20"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": sampler_model,
            "positive": ["10", 0],
            "negative": ["11", 0],
            "latent_image": latent_ref,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    graph["21"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["20", 0], "vae": ["3", 0]},
    }
    graph["22"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["21", 0], "filename_prefix": prefix},
    }
    return graph


def _apply_qwen_diffsynth_controlnet(
    graph: dict[str, dict],
    model_out: list,
    controlnet_patch: str | None,
    control_image_name: str | None,
    *,
    strength: float = 0.85,
    end_percent: float = 0.85,
) -> list:
    """Attach native ComfyUI QwenImageDiffsynthControlnet spatial pose conditioning when patch + image are supplied."""
    if not controlnet_patch or not control_image_name:
        return model_out
    graph["6c"] = {
        "class_type": "ModelPatchLoader",
        "inputs": {"name": str(controlnet_patch)},
    }
    graph["6d"] = {
        "class_type": "LoadImage",
        "inputs": {"image": str(control_image_name)},
    }
    graph["6e"] = {
        "class_type": "QwenImageDiffsynthControlnet",
        "inputs": {
            "model": model_out,
            "model_patch": ["6c", 0],
            "vae": ["3", 0],
            "image": ["6d", 0],
            "strength": max(0.0, min(2.0, float(strength))),
            "start_percent": 0.0,
            "end_percent": max(0.1, min(1.0, float(end_percent))),
        },
    }
    return ["6e", 0]


def build_edit_2511_prompt(
    uploaded_refs: list[str],
    prompt_text: str,
    negative_text: str,
    seed: int,
    quant: str,
    steps: int,
    lock_layout: bool,
    width: int,
    height: int,
    prefix: str,
    cfg: float = 1.0,
    no_lightning: bool = False,
    easycache: float = 0.0,
    compile_backend: str = "none",
    clip_device: str = "default",
    style_lora: dict | None = None,
    denoise: float | None = None,
    controlnet_patch: str | None = None,
    control_image_name: str | None = None,
    control_strength: float = 0.85,
    control_end_percent: float = 0.85,
) -> dict:
    """Style-transfer (empty latent) or layout-locked variant via Qwen-Image-Edit-2511 (+ optional DiffSynth ControlNet)."""
    lora_file = (
        "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
        if steps <= 4
        else "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
    )

    graph: dict[str, dict] = {
        "1": _build_edit_unet_loader_node(quant),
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
    model_out = ["5", 0]
    if not no_lightning:
        graph["6"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["5", 0], "lora_name": lora_file, "strength_model": 1.0},
        }
        model_out = ["6", 0]

    if isinstance(style_lora, dict) and style_lora.get("name") and float(style_lora.get("strength", 0.0)) > 0.0:
        graph["6b"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_out,
                "lora_name": str(style_lora["name"]),
                "strength_model": float(style_lora["strength"]),
            },
        }
        model_out = ["6b", 0]

    model_out = _apply_qwen_diffsynth_controlnet(
        graph,
        model_out,
        controlnet_patch,
        control_image_name,
        strength=control_strength,
        end_percent=control_end_percent,
    )

    ref_nodes: list[str] = []
    scale_nodes: list[str] = []
    for idx, ref_name in enumerate(uploaded_refs[:3]):
        nid = str(10 + idx)
        graph[nid] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
        ref_nodes.append(nid)
        sid = "20" if idx == 0 else f"20_{idx}"
        graph[sid] = {"class_type": "FluxKontextImageScale", "inputs": {"image": [nid, 0]}}
        scale_nodes.append(sid)

    if lock_layout and scale_nodes:
        graph["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": [scale_nodes[0], 0], "vae": ["3", 0]}}
    else:
        graph["21"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }

    def encode_inputs(text: str, *, include_refs: bool = True) -> dict:
        inp: dict = {"clip": ["2", 0], "vae": ["3", 0], "prompt": text}
        if include_refs:
            if len(scale_nodes) >= 1:
                inp["image1"] = [scale_nodes[0], 0]
            if len(scale_nodes) >= 2:
                inp["image2"] = [scale_nodes[1], 0]
            if len(scale_nodes) >= 3:
                inp["image3"] = [scale_nodes[2], 0]
        return inp

    graph["30"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": encode_inputs(prompt_text, include_refs=True)}
    graph["31"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": encode_inputs(negative_text, include_refs=False)}
    graph["32"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {"conditioning": ["30", 0], "reference_latents_method": "index_timestep_zero"},
    }
    graph["33"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {"conditioning": ["31", 0], "reference_latents_method": "index_timestep_zero"},
    }
    sampler_model = model_out
    if compile_backend != "none":
        graph["8"] = {
            "class_type": "TorchCompileModel",
            "inputs": {"model": sampler_model, "backend": compile_backend},
        }
        sampler_model = ["8", 0]
    if easycache > 0.0:
        graph["7"] = {
            "class_type": "EasyCache",
            "inputs": {
                "model": sampler_model,
                "reuse_threshold": float(easycache),
                "start_percent": 0.15,
                "end_percent": 0.95,
                "verbose": False,
            },
        }
        sampler_model = ["7", 0]

    eff_denoise = float(denoise) if denoise is not None else (0.62 if lock_layout else 1.0)
    graph["40"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": sampler_model,
            "positive": ["32", 0],
            "negative": ["33", 0],
            "latent_image": ["21", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": eff_denoise,
        },
    }
    graph["41"] = {"class_type": "VAEDecode", "inputs": {"samples": ["40", 0], "vae": ["3", 0]}}
    graph["42"] = {"class_type": "SaveImage", "inputs": {"images": ["41", 0], "filename_prefix": prefix}}
    return graph


def build_encode_edit_2511_prompt(
    uploaded_refs: list[str],
    prompt_text: str,
    rel_path: str,
    clip_device: str = "default",
) -> dict:
    """Two-Phase Phase A for Qwen-Image-Edit-2511: encode prompt + reference images to CPU .pt without loading UNet."""
    graph: dict[str, dict] = {
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "type": "qwen_image",
                "device": clip_device,
            },
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
    }
    scale_nodes: list[str] = []
    for idx, ref_name in enumerate(uploaded_refs[:3]):
        nid = str(10 + idx)
        sid = "20" if idx == 0 else f"20_{idx}"
        graph[nid] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
        graph[sid] = {"class_type": "FluxKontextImageScale", "inputs": {"image": [nid, 0]}}
        scale_nodes.append(sid)

    inp: dict = {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt_text}
    if len(scale_nodes) >= 1:
        inp["image1"] = [scale_nodes[0], 0]
    if len(scale_nodes) >= 2:
        inp["image2"] = [scale_nodes[1], 0]
    if len(scale_nodes) >= 3:
        inp["image3"] = [scale_nodes[2], 0]

    graph["30"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": inp}
    graph["32"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {"conditioning": ["30", 0], "reference_latents_method": "index_timestep_zero"},
    }
    graph["34"] = {
        "class_type": "StudioSaveConditioning",
        "inputs": {"conditioning": ["32", 0], "rel_path": rel_path},
    }
    return graph


def build_edit_2511_from_cond_prompt(
    pos_cond_path: str,
    neg_cond_path: str,
    uploaded_refs: list[str],
    seed: int,
    quant: str,
    steps: int,
    lock_layout: bool,
    width: int,
    height: int,
    prefix: str,
    cfg: float = 1.0,
    no_lightning: bool = False,
    easycache: float = 0.0,
    compile_backend: str = "none",
    style_lora: dict | None = None,
    denoise: float | None = None,
    controlnet_patch: str | None = None,
    control_image_name: str | None = None,
    control_strength: float = 0.85,
    control_end_percent: float = 0.85,
) -> dict:
    """Two-Phase Phase B for Qwen-Image-Edit-2511: sample cached CPU conditioning (+ optional DiffSynth ControlNet)."""
    lora_file = (
        "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
        if steps <= 4
        else "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
    )
    graph: dict[str, dict] = {
        "1": _build_edit_unet_loader_node(quant),
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "5": {"class_type": "CFGNorm", "inputs": {"model": ["4", 0], "strength": 1.0}},
    }
    model_out = ["5", 0]
    if not no_lightning:
        graph["6"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["5", 0], "lora_name": lora_file, "strength_model": 1.0},
        }
        model_out = ["6", 0]
    if isinstance(style_lora, dict) and style_lora.get("name") and float(style_lora.get("strength", 0.0)) > 0.0:
        graph["6b"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_out,
                "lora_name": str(style_lora["name"]),
                "strength_model": float(style_lora["strength"]),
            },
        }
        model_out = ["6b", 0]

    model_out = _apply_qwen_diffsynth_controlnet(
        graph,
        model_out,
        controlnet_patch,
        control_image_name,
        strength=control_strength,
        end_percent=control_end_percent,
    )

    if lock_layout and uploaded_refs:
        graph["10"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_refs[0]}}
        graph["20"] = {"class_type": "FluxKontextImageScale", "inputs": {"image": ["10", 0]}}
        graph["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["3", 0]}}
    else:
        graph["21"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }

    graph["32"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": pos_cond_path}}
    graph["33"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": neg_cond_path}}

    sampler_model = model_out
    if compile_backend != "none":
        graph["8"] = {
            "class_type": "TorchCompileModel",
            "inputs": {"model": sampler_model, "backend": compile_backend},
        }
        sampler_model = ["8", 0]
    if easycache > 0.0:
        graph["7"] = {
            "class_type": "EasyCache",
            "inputs": {
                "model": sampler_model,
                "reuse_threshold": float(easycache),
                "start_percent": 0.15,
                "end_percent": 0.95,
                "verbose": False,
            },
        }
        sampler_model = ["7", 0]

    eff_denoise = float(denoise) if denoise is not None else (0.62 if lock_layout else 1.0)
    graph["40"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": sampler_model,
            "positive": ["32", 0],
            "negative": ["33", 0],
            "latent_image": ["21", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": eff_denoise,
        },
    }
    graph["41"] = {"class_type": "VAEDecode", "inputs": {"samples": ["40", 0], "vae": ["3", 0]}}
    graph["42"] = {"class_type": "SaveImage", "inputs": {"images": ["41", 0], "filename_prefix": prefix}}
    return graph


def build_flux2_fast_prompt(
    uploaded_refs: list[str],
    prompt_text: str,
    seed: int,
    steps: int,
    width: int,
    height: int,
    prefix: str,
) -> dict:
    """Fast multi-reference generation via FLUX.2 [klein] 4B distilled."""
    graph: dict[str, dict] = {
        **laptop_models.klein_loaders(),
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt_text}},
        "11": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["10", 0]}},
    }

    pos_ref = ["10", 0]
    neg_ref = ["11", 0]
    next_id = 20
    for ref_name in uploaded_refs[:3]:
        load_id = str(next_id)
        scale_id = str(next_id + 1)
        enc_id = str(next_id + 2)
        pos_lat_id = str(next_id + 3)
        neg_lat_id = str(next_id + 4)
        next_id += 5

        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
        graph[scale_id] = {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {
                "image": [load_id, 0],
                "upscale_method": "bicubic",
                "megapixels": 0.25 if laptop_models.active() else 1.0,
                "resolution_steps": 1,
            },
        }
        graph[enc_id] = {"class_type": "VAEEncode", "inputs": {"pixels": [scale_id, 0], "vae": ["3", 0]}}
        graph[pos_lat_id] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos_ref, "latent": [enc_id, 0]}}
        graph[neg_lat_id] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg_ref, "latent": [enc_id, 0]}}
        pos_ref = [pos_lat_id, 0]
        neg_ref = [neg_lat_id, 0]

    graph["50"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}
    graph["51"] = {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": width, "height": height}}
    graph["52"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    graph["53"] = {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": pos_ref, "negative": neg_ref, "cfg": 1.0}}
    graph["54"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    graph["55"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {"noise": ["54", 0], "guider": ["53", 0], "sampler": ["52", 0], "sigmas": ["51", 0], "latent_image": ["50", 0]},
    }
    graph["56"] = {"class_type": "VAEDecode", "inputs": {"samples": ["55", 0], "vae": ["3", 0]}}
    graph["57"] = {"class_type": "SaveImage", "inputs": {"images": ["56", 0], "filename_prefix": prefix}}
    return graph


def parse_hex_rgb(hex_str: str) -> tuple[int, int, int]:
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Expected 6-digit hex color (e.g. #1B1E24), got: {hex_str}")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _import_runtime_module(mod_name: str):
    """Import a studio_runtime sibling module cleanly regardless of cwd/PYTHONPATH."""
    rt_dir = str((STUDIO_ROOT / "studio_runtime").resolve())
    root_dir = str(STUDIO_ROOT.resolve())
    for p in (root_dir, rt_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    return __import__(f"studio_runtime.{mod_name}", fromlist=[mod_name])


def prepare_anim_frame(
    src_path: Path,
    width: int,
    height: int,
    fill_rgb: tuple[int, int, int],
    anchor: str = "bottom-center",
    margin_ratio: float = 0.10,
    pixel_crisp: bool = False,
) -> Image.Image:
    """Composite sprite cleanly onto matte background for Wan 2.2 FLF2V conditioning."""
    with Image.open(src_path) as im:
        rgba = im.convert("RGBA")
    bbox = rgba.getchannel("A").getbbox()
    if bbox:
        rgba = rgba.crop(bbox)

    max_w = max(16, int(width * (1.0 - 2.0 * margin_ratio)))
    max_h = max(16, int(height * (1.0 - 2.0 * margin_ratio)))
    scale = min(max_w / float(max(1, rgba.width)), max_h / float(max(1, rgba.height)))
    nw = max(1, int(round(rgba.width * scale)))
    nh = max(1, int(round(rgba.height * scale)))
    if pixel_crisp:
        sprite = rgba.resize((nw, nh), Image.Resampling.NEAREST)
    else:
        bcut = _import_runtime_module("birefnet_cutout")
        c_arr = np.asarray(rgba, dtype=np.uint8)
        rs_rgb, rs_a = bcut.resize_premultiplied_rgba(c_arr[:, :, :3], c_arr[:, :, 3], (nw, nh))
        sprite = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")

    canvas = Image.new("RGBA", (width, height), (*fill_rgb, 255))
    ox = (width - nw) // 2
    oy = (height - int(height * margin_ratio) - nh) if anchor == "bottom-center" else ((height - nh) // 2)
    canvas.alpha_composite(sprite, (ox, max(0, oy)))
    return canvas.convert("RGB")


def _discover_wan_clip_vision_model() -> str | None:
    """Return available local CLIPVision checkpoint filename for Wan 2.2 (preferring clip_vision_h), or None."""
    cv_dir = STUDIO_ROOT / "models" / "clip_vision"
    if not cv_dir.is_dir():
        return None
    files = sorted(p.name for p in cv_dir.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors")
    if not files:
        return None
    pref = next((f for f in files if "clip_vision_h" in f.lower()), None)
    return pref or files[0]


def _build_wan22_conditioning_and_latent(
    graph: dict[str, dict],
    start_name: str,
    end_name: str | None,
    prompt_text: str,
    negative_text: str,
    width: int,
    height: int,
    frames: int,
    clip_device: str = "default",
    pos_cond_path: str | None = None,
    neg_cond_path: str | None = None,
    clip_vision_name: str | None = None,
) -> None:
    """Populate Wan 2.2 CLIP (or pre-encoded cache), VAE, Start/End LoadImage, optional CLIPVision, and latent."""
    graph["39"] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": "wan_2.1_vae.safetensors"},
    }
    if pos_cond_path and neg_cond_path:
        graph["6"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": pos_cond_path}}
        graph["7"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": neg_cond_path}}
    else:
        graph["38"] = {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": clip_device},
        }
        graph["6"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["38", 0], "text": prompt_text}}
        graph["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["38", 0], "text": negative_text}}
    graph["62"] = {"class_type": "LoadImage", "inputs": {"image": start_name}}

    cv_model = str(clip_vision_name or "").strip() or None
    if cv_model:
        graph["39_cv"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": cv_model}}
        graph["62_cv"] = {
            "class_type": "CLIPVisionEncode",
            "inputs": {"clip_vision": ["39_cv", 0], "image": ["62", 0], "crop": "none"},
        }

    if end_name is not None:
        graph["68"] = {"class_type": "LoadImage", "inputs": {"image": end_name}}
        flf_inputs: dict[str, Any] = {
            "positive": ["6", 0],
            "negative": ["7", 0],
            "vae": ["39", 0],
            "width": width,
            "height": height,
            "length": frames,
            "batch_size": 1,
            "start_image": ["62", 0],
            "end_image": ["68", 0],
        }
        if cv_model:
            graph["68_cv"] = {
                "class_type": "CLIPVisionEncode",
                "inputs": {"clip_vision": ["39_cv", 0], "image": ["68", 0], "crop": "none"},
            }
            flf_inputs["clip_vision_start_image"] = ["62_cv", 0]
            flf_inputs["clip_vision_end_image"] = ["68_cv", 0]
        graph["67"] = {
            "class_type": "WanFirstLastFrameToVideo",
            "inputs": flf_inputs,
        }
    else:
        i2v_inputs: dict[str, Any] = {
            "positive": ["6", 0],
            "negative": ["7", 0],
            "vae": ["39", 0],
            "width": width,
            "height": height,
            "length": frames,
            "batch_size": 1,
            "start_image": ["62", 0],
        }
        if cv_model:
            i2v_inputs["clip_vision_output"] = ["62_cv", 0]
        graph["67"] = {
            "class_type": "WanImageToVideo",
            "inputs": i2v_inputs,
        }


def _build_wan22_unet_stage(
    graph: dict[str, dict],
    unet_id: str,
    unet_name: str,
    lora_id: str,
    lora_name: str,
    sd3_id: str,
    easy_id: str,
    shift: float,
    no_lightning: bool,
    easycache: float,
    *,
    compile_backend: str = "none",
    sage_attention: str = "none",
) -> list:
    """Wire a single Wan 2.2 UNET stage (LoRA -> ModelSamplingSD3 -> optional Compile/Sage2/EasyCache)."""
    graph[unet_id] = {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}}
    ref: list = [unet_id, 0]
    if not no_lightning and str(lora_name or "").strip():
        graph[lora_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ref, "lora_name": lora_name, "strength_model": 1.0},
        }
        ref = [lora_id, 0]
    graph[sd3_id] = {"class_type": "ModelSamplingSD3", "inputs": {"model": ref, "shift": shift}}
    out_ref: list = [sd3_id, 0]
    sage_req = str(sage_attention or "none").strip().lower()
    if sage_req in ("auto", "on", "true", "cuda_fp16", "triton"):
        sage_id = f"{sd3_id}_sage"
        sage_backend = sage_req if sage_req in ("cuda_fp16", "triton") else "auto"
        graph[sage_id] = {
            "class_type": "StudioPatchSageAttention",
            "inputs": {"model": out_ref, "enabled": True, "backend": sage_backend},
        }
        out_ref = [sage_id, 0]
    c_backend = str(compile_backend or "none").strip().lower()
    if c_backend != "none":
        comp_id = f"{sd3_id}_compile"
        graph[comp_id] = {
            "class_type": "TorchCompileModel",
            "inputs": {"model": out_ref, "backend": c_backend},
        }
        out_ref = [comp_id, 0]
    if easycache > 0.0:
        graph[easy_id] = {
            "class_type": "EasyCache",
            "inputs": {"model": out_ref, "reuse_threshold": float(easycache), "start_percent": 0.15, "end_percent": 0.95, "verbose": False},
        }
        out_ref = [easy_id, 0]
    return out_ref


def build_wan22_video_prompt(
    start_name: str,
    end_name: str | None,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    shift: float,
    no_lightning: bool,
    prefix: str,
    easycache: float = 0.0,
    clip_device: str = "default",
    pos_cond_path: str | None = None,
    neg_cond_path: str | None = None,
    clip_vision_name: str | None = None,
    *,
    high_model_name: str | None = None,
    low_model_name: str | None = None,
    wan_quant: str = "auto",
    compile_backend: str = "none",
    sage_attention: str = "none",
) -> dict:
    """Single-pass Wan 2.2 14B Video graph: WanImageToVideo or WanFirstLastFrameToVideo."""
    split_step = max(1, steps // 2)
    hi_name, lo_name, _q_used = resolve_wan_unet_files(wan_quant)
    hi_name = high_model_name or hi_name
    lo_name = low_model_name or lo_name
    graph: dict[str, dict] = {}
    _build_wan22_conditioning_and_latent(
        graph, start_name, end_name, prompt_text, negative_text, width, height, frames,
        clip_device=clip_device, pos_cond_path=pos_cond_path, neg_cond_path=neg_cond_path,
        clip_vision_name=clip_vision_name,
    )
    high_sampler_model = _build_wan22_unet_stage(
        graph, "37", hi_name,
        "91", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "54", "93", shift, no_lightning, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    low_sampler_model = _build_wan22_unet_stage(
        graph, "56", lo_name,
        "92", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "55", "94", shift, no_lightning, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    graph["57"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": high_sampler_model,
            "add_noise": "enable",
            "noise_seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["67", 0],
            "negative": ["67", 1],
            "latent_image": ["67", 2],
            "start_at_step": 0,
            "end_at_step": split_step,
            "return_with_leftover_noise": "enable",
        },
    }
    graph["58"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": low_sampler_model,
            "add_noise": "disable",
            "noise_seed": 0,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["67", 0],
            "negative": ["67", 1],
            "latent_image": ["57", 0],
            "start_at_step": split_step,
            "end_at_step": 10000,
            "return_with_leftover_noise": "disable",
        },
    }
    graph["8"] = {
        "class_type": "VAEDecodeTiled",
        "inputs": {
            "samples": ["58", 0],
            "vae": ["39", 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 16,
            "temporal_overlap": 4,
        },
    }
    graph["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
    return graph


def build_wan22_phase_high_prompt(
    start_name: str,
    end_name: str | None,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    shift: float,
    no_lightning: bool,
    latent_prefix: str,
    easycache: float = 0.0,
    clip_device: str = "default",
    pos_cond_path: str | None = None,
    neg_cond_path: str | None = None,
    save_pos_cond_rel: str | None = None,
    save_neg_cond_rel: str | None = None,
    clip_vision_name: str | None = None,
    *,
    high_model_name: str | None = None,
    wan_quant: str = "auto",
    compile_backend: str = "none",
    sage_attention: str = "none",
) -> dict:
    """Two-Phase Wan 2.2 Phase A: High-Noise steps 0..split_step -> SaveLatent (no Low UNET loaded)."""
    split_step = max(1, steps // 2)
    hi_name, _lo_name, _q_used = resolve_wan_unet_files(wan_quant)
    hi_name = high_model_name or hi_name
    graph: dict[str, dict] = {}
    _build_wan22_conditioning_and_latent(
        graph, start_name, end_name, prompt_text, negative_text, width, height, frames,
        clip_device=clip_device, pos_cond_path=pos_cond_path, neg_cond_path=neg_cond_path,
        clip_vision_name=clip_vision_name,
    )
    if save_pos_cond_rel and save_neg_cond_rel:
        graph["71"] = {"class_type": "StudioSaveConditioning", "inputs": {"conditioning": ["67", 0], "rel_path": save_pos_cond_rel}}
        graph["72"] = {"class_type": "StudioSaveConditioning", "inputs": {"conditioning": ["67", 1], "rel_path": save_neg_cond_rel}}
    high_sampler_model = _build_wan22_unet_stage(
        graph, "37", hi_name,
        "91", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "54", "93", shift, no_lightning, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    graph["57"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": high_sampler_model,
            "add_noise": "enable",
            "noise_seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["67", 0],
            "negative": ["67", 1],
            "latent_image": ["67", 2],
            "start_at_step": 0,
            "end_at_step": split_step,
            "return_with_leftover_noise": "enable",
        },
    }
    graph["70"] = {
        "class_type": "SaveLatent",
        "inputs": {"samples": ["57", 0], "filename_prefix": latent_prefix},
    }
    return graph


def build_wan22_phase_low_prompt(
    start_name: str,
    end_name: str | None,
    prompt_text: str,
    negative_text: str,
    latent_input_name: str,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    shift: float,
    no_lightning: bool,
    prefix: str,
    easycache: float = 0.0,
    clip_device: str = "default",
    pos_cond_path: str | None = None,
    neg_cond_path: str | None = None,
    precomputed_pos_rel: str | None = None,
    precomputed_neg_rel: str | None = None,
    clip_vision_name: str | None = None,
    *,
    low_model_name: str | None = None,
    wan_quant: str = "auto",
    compile_backend: str = "none",
    sage_attention: str = "none",
) -> dict:
    """Two-Phase Wan 2.2 Phase B: LoadLatent + Low-Noise steps split_step..end -> VAEDecode -> SaveImage."""
    split_step = max(1, steps // 2)
    _hi_name, lo_name, _q_used = resolve_wan_unet_files(wan_quant)
    lo_name = low_model_name or lo_name
    graph: dict[str, dict] = {}
    if precomputed_pos_rel and precomputed_neg_rel:
        graph["39"] = {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}}
        graph["67_pos"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": precomputed_pos_rel}}
        graph["67_neg"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": precomputed_neg_rel}}
        pos_ref: list = ["67_pos", 0]
        neg_ref: list = ["67_neg", 0]
    else:
        _build_wan22_conditioning_and_latent(
            graph, start_name, end_name, prompt_text, negative_text, width, height, frames,
            clip_device=clip_device, pos_cond_path=pos_cond_path, neg_cond_path=neg_cond_path,
            clip_vision_name=clip_vision_name,
        )
        pos_ref = ["67", 0]
        neg_ref = ["67", 1]
    low_sampler_model = _build_wan22_unet_stage(
        graph, "56", lo_name,
        "92", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "55", "94", shift, no_lightning, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    graph["70"] = {"class_type": "LoadLatent", "inputs": {"latent": latent_input_name}}
    graph["58"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": low_sampler_model,
            "add_noise": "disable",
            "noise_seed": 0,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["70", 0],
            "start_at_step": split_step,
            "end_at_step": 10000,
            "return_with_leftover_noise": "disable",
        },
    }
    graph["8"] = {
        "class_type": "VAEDecodeTiled",
        "inputs": {
            "samples": ["58", 0],
            "vae": ["39", 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 16,
            "temporal_overlap": 4,
        },
    }
    graph["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
    return graph


def _wire_control_video_frames(graph: dict[str, dict], control_frame_names: list[str], prefix_id: str = "cv") -> list:
    """Load and concatenate uploaded OpenPose/depth control frames into a single IMAGE batch tensor."""
    if not control_frame_names:
        raise ValueError("control_frame_names must contain at least one frame")
    first_id = f"{prefix_id}_0"
    graph[first_id] = {"class_type": "LoadImage", "inputs": {"image": control_frame_names[0]}}
    cur_ref: list = [first_id, 0]
    for idx, fname in enumerate(control_frame_names[1:], start=1):
        lid = f"{prefix_id}_{idx}"
        bid = f"{prefix_id}_cat_{idx}"
        graph[lid] = {"class_type": "LoadImage", "inputs": {"image": fname}}
        graph[bid] = {"class_type": "ImageBatch", "inputs": {"image1": cur_ref, "image2": [lid, 0]}}
        cur_ref = [bid, 0]
    return cur_ref


def build_wan22_fun_control_prompt(
    ref_image_name: str,
    control_frame_names: list[str],
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    shift: float,
    no_lightning: bool,
    prefix: str,
    *,
    high_model_name: str = "wan2.2_fun_control_high_noise_14B_fp8_scaled.safetensors",
    low_model_name: str = "wan2.2_fun_control_low_noise_14B_fp8_scaled.safetensors",
    easycache: float = 0.0,
    clip_device: str = "default",
    compile_backend: str = "none",
    sage_attention: str = "none",
) -> dict:
    """Pose/motion-guided Wan 2.2 Fun Control 14B graph using native ComfyUI Wan22FunControlToVideo."""
    split_step = max(1, steps // 2)
    graph: dict[str, dict] = {
        "38": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": clip_device},
        },
        "39": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["38", 0], "text": prompt_text}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["38", 0], "text": negative_text}},
        "62": {"class_type": "LoadImage", "inputs": {"image": ref_image_name}},
    }
    ctrl_vid_ref = _wire_control_video_frames(graph, control_frame_names, prefix_id="cv")
    graph["67"] = {
        "class_type": "Wan22FunControlToVideo",
        "inputs": {
            "positive": ["6", 0],
            "negative": ["7", 0],
            "vae": ["39", 0],
            "width": width,
            "height": height,
            "length": frames,
            "batch_size": 1,
            "ref_image": ["62", 0],
            "control_video": ctrl_vid_ref,
        },
    }
    high_sampler_model = _build_wan22_unet_stage(
        graph, "37", high_model_name,
        "91", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "54", "93", shift, no_lightning, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    low_sampler_model = _build_wan22_unet_stage(
        graph, "56", low_model_name,
        "92", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "55", "94", shift, no_lightning, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    graph["57"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": high_sampler_model,
            "add_noise": "enable",
            "noise_seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["67", 0],
            "negative": ["67", 1],
            "latent_image": ["67", 2],
            "start_at_step": 0,
            "end_at_step": split_step,
            "return_with_leftover_noise": "enable",
        },
    }
    graph["58"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": low_sampler_model,
            "add_noise": "disable",
            "noise_seed": 0,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["67", 0],
            "negative": ["67", 1],
            "latent_image": ["57", 0],
            "start_at_step": split_step,
            "end_at_step": 10000,
            "return_with_leftover_noise": "disable",
        },
    }
    graph["8"] = {
        "class_type": "VAEDecodeTiled",
        "inputs": {
            "samples": ["58", 0],
            "vae": ["39", 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 16,
            "temporal_overlap": 4,
        },
    }
    graph["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
    return graph


def build_wan22_fun_control_phase_high_prompt(
    ref_image_name: str,
    control_frame_names: list[str],
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    shift: float,
    no_lightning: bool,
    latent_prefix: str,
    *,
    high_model_name: str = "wan2.2_fun_control_high_noise_14B_fp8_scaled.safetensors",
    save_pos_cond_rel: str | None = None,
    save_neg_cond_rel: str | None = None,
    easycache: float = 0.0,
    clip_device: str = "default",
    compile_backend: str = "none",
    sage_attention: str = "none",
) -> dict:
    """Two-Phase Wan 2.2 Fun-Control Phase A: High-Noise UNET ONLY -> SaveLatent (halves peak RAM)."""
    split_step = max(1, steps // 2)
    graph: dict[str, dict] = {
        "38": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": clip_device},
        },
        "39": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["38", 0], "text": prompt_text}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["38", 0], "text": negative_text}},
        "62": {"class_type": "LoadImage", "inputs": {"image": ref_image_name}},
    }
    ctrl_vid_ref = _wire_control_video_frames(graph, control_frame_names, prefix_id="cv")
    graph["67"] = {
        "class_type": "Wan22FunControlToVideo",
        "inputs": {
            "positive": ["6", 0],
            "negative": ["7", 0],
            "vae": ["39", 0],
            "width": width,
            "height": height,
            "length": frames,
            "batch_size": 1,
            "ref_image": ["62", 0],
            "control_video": ctrl_vid_ref,
        },
    }
    if save_pos_cond_rel and save_neg_cond_rel:
        graph["71"] = {"class_type": "StudioSaveConditioning", "inputs": {"conditioning": ["67", 0], "rel_path": save_pos_cond_rel}}
        graph["72"] = {"class_type": "StudioSaveConditioning", "inputs": {"conditioning": ["67", 1], "rel_path": save_neg_cond_rel}}
    high_sampler_model = _build_wan22_unet_stage(
        graph, "37", high_model_name,
        "91", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "54", "93", shift, no_lightning, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    graph["57"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": high_sampler_model,
            "add_noise": "enable",
            "noise_seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["67", 0],
            "negative": ["67", 1],
            "latent_image": ["67", 2],
            "start_at_step": 0,
            "end_at_step": split_step,
            "return_with_leftover_noise": "enable",
        },
    }
    graph["70"] = {
        "class_type": "SaveLatent",
        "inputs": {"samples": ["57", 0], "filename_prefix": latent_prefix},
    }
    return graph


def build_wan22_fun_control_phase_low_prompt(
    latent_input_name: str,
    precomputed_pos_rel: str,
    precomputed_neg_rel: str,
    steps: int,
    cfg: float,
    shift: float,
    no_lightning: bool,
    prefix: str,
    *,
    low_model_name: str = "wan2.2_fun_control_low_noise_14B_fp8_scaled.safetensors",
    easycache: float = 0.0,
    compile_backend: str = "none",
    sage_attention: str = "none",
) -> dict:
    """Two-Phase Wan 2.2 Fun-Control Phase B: Low-Noise UNET ONLY + cached conditioning + LoadLatent."""
    split_step = max(1, steps // 2)
    graph: dict[str, dict] = {
        "39": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "67_pos": {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": precomputed_pos_rel}},
        "67_neg": {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": precomputed_neg_rel}},
        "70": {"class_type": "LoadLatent", "inputs": {"latent": latent_input_name}},
    }
    low_sampler_model = _build_wan22_unet_stage(
        graph, "56", low_model_name,
        "92", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "55", "94", shift, no_lightning, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    graph["58"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": low_sampler_model,
            "add_noise": "disable",
            "noise_seed": 0,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["67_pos", 0],
            "negative": ["67_neg", 0],
            "latent_image": ["70", 0],
            "start_at_step": split_step,
            "end_at_step": 10000,
            "return_with_leftover_noise": "disable",
        },
    }
    graph["8"] = {
        "class_type": "VAEDecodeTiled",
        "inputs": {
            "samples": ["58", 0],
            "vae": ["39", 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 16,
            "temporal_overlap": 4,
        },
    }
    graph["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
    return graph


def build_wan_vace_prompt(
    ref_image_name: str,
    control_frame_names: list[str],
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    shift: float,
    prefix: str,
    *,
    vace_model_name: str = "wan2.1_vace_14B_fp8_e4m3fn_scaled.safetensors",
    strength: float = 0.9,
    easycache: float = 0.0,
    clip_device: str = "default",
    compile_backend: str = "none",
    sage_attention: str = "none",
) -> dict:
    """Pose/motion-guided Wan VACE graph using native ComfyUI WanVaceToVideo."""
    graph: dict[str, dict] = {
        "38": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": clip_device},
        },
        "39": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["38", 0], "text": prompt_text}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["38", 0], "text": negative_text}},
        "62": {"class_type": "LoadImage", "inputs": {"image": ref_image_name}},
    }
    ctrl_vid_ref = _wire_control_video_frames(graph, control_frame_names, prefix_id="vcv")
    graph["67"] = {
        "class_type": "WanVaceToVideo",
        "inputs": {
            "positive": ["6", 0],
            "negative": ["7", 0],
            "vae": ["39", 0],
            "width": width,
            "height": height,
            "length": frames,
            "batch_size": 1,
            "strength": max(0.0, min(2.0, float(strength))),
            "control_video": ctrl_vid_ref,
            "reference_image": ["62", 0],
        },
    }
    vace_model = _build_wan22_unet_stage(
        graph, "37", vace_model_name,
        "91", "",
        "54", "93", shift, True, easycache,
        compile_backend=compile_backend, sage_attention=sage_attention,
    )
    graph["57"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": vace_model,
            "positive": ["67", 0],
            "negative": ["67", 1],
            "latent_image": ["67", 2],
            "seed": seed,
            "steps": max(20, int(steps)),
            "cfg": max(3.5, float(cfg)),
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    graph["8"] = {
        "class_type": "VAEDecodeTiled",
        "inputs": {
            "samples": ["57", 0],
            "vae": ["39", 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 16,
            "temporal_overlap": 4,
        },
    }
    graph["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
    return graph


def wait_for_prompt(base_url: str, prompt_id: str, timeout_s: int = 900) -> dict:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    last_warn_t = -30.0
    while time.monotonic() < deadline:
        try:
            hist = http_json(f"{base_url}/history/{prompt_id}", timeout=60)
        except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
            now_m = time.monotonic()
            if (now_m - last_warn_t) >= 30.0:
                print(f"[ComfyUI] transient history poll wait for {prompt_id}: {exc}")
                last_warn_t = now_m
            remaining = deadline - now_m
            if remaining > 0:
                time.sleep(min(2.0, remaining))
            continue
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(status, indent=2)}")
            if entry.get("outputs"):
                return entry
        elapsed = time.monotonic() - t0
        interval = 0.08 if elapsed < 2.0 else (0.15 if elapsed < 15.0 else 0.35)
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(interval, remaining))
    raise TimeoutError(f"Timed out waiting {timeout_s}s for ComfyUI prompt {prompt_id}")


def _wait_for_comfy_ready(base_url: str, *, max_wait_s: float = 90.0, req_timeout: int = 15) -> None:
    deadline = time.monotonic() + max(0.0, float(max_wait_s))
    last_exc: Exception | None = None
    while True:
        try:
            http_json(f"{base_url}/system_stats", timeout=req_timeout)
            return
        except Exception as exc:
            last_exc = exc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise last_exc
            time.sleep(min(2.0, remaining))


def download_output_image(base_url: str, file_info: dict, dest_path: Path) -> None:
    if str(file_info.get("type", "output")) == "output":
        out_root = (STUDIO_ROOT / "output").resolve()
        sub = str(file_info.get("subfolder", "")).strip().replace("\\", "/").strip("/")
        fname = str(file_info.get("filename", "")).strip()
        if fname and "/" not in fname and "\\" not in fname and ".." not in fname and ".." not in sub.split("/"):
            cand = (out_root / sub / fname).resolve() if sub else (out_root / fname).resolve()
            try:
                cand.relative_to(out_root)
                if cand.is_file():
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cand, dest_path)
                    return
            except ValueError:
                pass
    params = urllib.parse.urlencode({
        "filename": file_info["filename"],
        "subfolder": file_info.get("subfolder", ""),
        "type": file_info.get("type", "output"),
    })
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base_url}/view?{params}", timeout=120) as resp:
        dest_path.write_bytes(resp.read())


# --- Black-background fallback cutout (pure host Python) ---
def _border_region(mask: np.ndarray) -> np.ndarray:
    seed = np.zeros(mask.shape, bool)
    seed[0, :] = mask[0, :]
    seed[-1, :] = mask[-1, :]
    seed[:, 0] = mask[:, 0]
    seed[:, -1] = mask[:, -1]
    return ndimage.binary_propagation(seed, mask=mask)


def _remove_tiny_islands(alpha: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(alpha > 0, structure=np.ones((3, 3), bool))
    if not count:
        raise ValueError("Empty sprite after background cutout")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    threshold = max(16, math.ceil(areas.max() * 0.001))
    tiny = (areas > 0) & (areas < threshold)
    tiny[0] = False
    out = alpha.copy()
    out[tiny[labels]] = 0
    return out


def cutout_black_flood(raw_path: Path, out_path: Path, export_size: int = 256, pad_margin: int = 10) -> Path:
    with Image.open(raw_path) as im:
        rgba_in = im.convert("RGBA")
    arr_orig = np.array(rgba_in)
    corners = arr_orig[[2, 2, -3, -3], [2, -3, 2, -3], :3]
    white = bool(corners.min() > 190)
    bg_rgb = np.median(corners, axis=0).astype(np.int16)
    fill_px = (255, 255, 255, 255) if (arr_orig[:, :, 3].min() == 255 and white) else (int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]), 255)
    pad = 36
    padded = Image.new("RGBA", (rgba_in.width + pad * 2, rgba_in.height + pad * 2), fill_px)
    padded.paste(rgba_in, (pad, pad))

    arr = np.array(padded)
    rgb = arr[:, :, :3]
    maximum = rgb.max(2)
    minimum = rgb.min(2)
    matte_diff = np.abs(rgb.astype(np.int16) - bg_rgb).max(axis=2)
    background = ((minimum > 218) & ((maximum.astype(int) - minimum) < 32)) if white else (matte_diff <= 22)
    exterior = _border_region(background)
    hull_pixels = int((~exterior).sum())
    near_black = ((matte_diff <= 22) | (maximum <= INTERIOR_BLACK_MAX)) & ~exterior
    labels, _ = ndimage.label(near_black)
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    allowed = areas >= max(1, math.ceil(hull_pixels * MIN_INTERIOR_HOLE_FRACTION))
    allowed[0] = False
    holes = allowed[labels]
    alpha = _remove_tiny_islands(np.where(exterior | holes, 0, 255).astype(np.uint8))

    ys, xs = np.where(alpha > 32)
    if not len(xs):
        raise ValueError("Empty sprite after cutout")
    box = (max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6), min(padded.width, int(xs.max()) + 7), min(padded.height, int(ys.max()) + 7))
    rgb_crop = Image.fromarray(rgb).crop(box)
    alpha_crop = Image.fromarray(alpha).crop(box)
    holes_crop = Image.fromarray(holes.astype(np.uint8) * 255).crop(box)

    rgb_crop.thumbnail((export_size - pad_margin * 2, export_size - pad_margin * 2), Image.Resampling.LANCZOS)
    fit = rgb_crop.size
    ox = (export_size - fit[0]) // 2
    oy = (export_size - fit[1]) // 2

    canvas_rgb = np.zeros((export_size, export_size, 3), dtype=np.uint8)
    canvas_a = np.zeros((export_size, export_size), dtype=np.uint8)
    canvas_h = np.zeros((export_size, export_size), dtype=bool)
    canvas_rgb[oy:oy + fit[1], ox:ox + fit[0]] = np.array(rgb_crop)
    canvas_a[oy:oy + fit[1], ox:ox + fit[0]] = np.array(alpha_crop.resize(fit, Image.Resampling.LANCZOS))
    canvas_h[oy:oy + fit[1], ox:ox + fit[0]] = np.array(holes_crop.resize(fit, Image.Resampling.NEAREST)) > 127

    permitted = ndimage.binary_dilation(canvas_h, iterations=2)
    repaired = ndimage.binary_fill_holes(canvas_a >= 128) & ~permitted
    a = canvas_a.copy()
    a[(ndimage.binary_erosion(repaired) & ~permitted)] = 255
    a[(a < 255) & ~_border_region(a < 255) & ~permitted] = 255
    a = _remove_tiny_islands(a)
    a[a < 8] = 0
    a = _remove_tiny_islands(a)
    out = np.dstack([canvas_rgb, a]).astype(np.uint8)
    out[a == 0] = 0
    Image.fromarray(out, mode="RGBA").save(out_path, "PNG")
    return out_path


def free_comfy_memory(base_url: str, unload_models: bool = False, force_gc: bool = False) -> None:
    try:
        http_json(
            f"{base_url}/free",
            data={"unload_models": unload_models, "free_memory": bool(force_gc or unload_models)},
            timeout=10,
        )
        if unload_models:
            # ComfyUI processes `/free` flags asynchronously on its worker loop; wait briefly so CUDA cache
            # actually releases before host/container BiRefNet (`onnxruntime-gpu`) allocates VRAM.
            free_mb = get_comfy_free_vram_mb(base_url)
            if free_mb is not None and free_mb < 9000.0:
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline:
                    time.sleep(0.15)
                    cur_free = get_comfy_free_vram_mb(base_url)
                    if cur_free is None or cur_free >= 9000.0:
                        break
    except Exception:
        pass


def get_comfy_free_vram_mb(base_url: str) -> float | None:
    """Query ComfyUI /system_stats for free VRAM in MiB, or None if unavailable."""
    try:
        stats = http_json(f"{base_url.rstrip('/')}/system_stats", timeout=2)
        for dev in stats.get("devices") or ():
            total = int(dev.get("vram_total") or 0)
            free = int(dev.get("vram_free") or 0)
            if total > 0 and 0 <= free <= total:
                return round(free / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return None


def _should_unload_for_birefnet(base_url: str, min_free_mb: int = 9600) -> bool:
    """Return True only when ComfyUI lacks enough headroom (~9.4 GiB peak) to co-run BiRefNet safely."""
    if laptop_models.active():
        return False
    free_mb = get_comfy_free_vram_mb(base_url)
    if free_mb is None:
        return True
    if _host_has_onnxruntime():
        try:
            bc, _ = _load_runtime_modules()
            if bc is not None and bool(getattr(bc, "_CACHED_SESSIONS", None)):
                return free_mb < 2000.0
        except Exception:
            pass
    return free_mb < float(min_free_mb)


def _host_has_onnxruntime() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _host_birefnet_model() -> Path:
    return laptop_models.birefnet_path(STUDIO_ROOT / "models")


def _load_runtime_modules():
    """Import in-process host BiRefNet cutout & packer modules canonically via studio_runtime."""
    root_str = str(STUDIO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from studio_runtime import birefnet_cutout, pack_spritesheet  # noqa: PLC0415

    return birefnet_cutout, pack_spritesheet


def create_persistent_birefnet_session():
    """Return process-cached host BiRefNet ONNX session (GPU CUDA preferred) if available."""
    model = _host_birefnet_model()
    if not (_host_has_onnxruntime() and model.is_file()):
        return None
    bc, _ = _load_runtime_modules()
    getter = getattr(bc, "get_cached_session", None) or bc.create_session
    return getter(model)


def release_persistent_birefnet_session() -> None:
    """Release any cached host BiRefNet CUDA session before heavy 14B/GGUF diffusion phases."""
    if not _host_has_onnxruntime():
        return
    try:
        bc, _ = _load_runtime_modules()
        rel = getattr(bc, "release_cached_session", None)
        if callable(rel):
            rel()
    except Exception:
        pass


def _session_provider_name(session) -> str:
    if session is None:
        return "subprocess"
    providers = session.get_providers()
    return providers[0] if providers else "CPUExecutionProvider"


_STUDIO_SAGE_PATCH_CACHE: dict[str, bool] = {}

WAN_HIGH_FP8_FILE = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
WAN_LOW_FP8_FILE = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
WAN_HIGH_NVFP4_CANDIDATES = (
    "wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors",
    "wan2.2_i2v_a14b_high_noise_nvfp4.safetensors",
)
WAN_LOW_NVFP4_CANDIDATES = (
    "wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors",
    "wan2.2_i2v_a14b_low_noise_nvfp4.safetensors",
)


def resolve_wan_unet_files(
    quant: str = "auto",
    models_dir: Path | None = None,
    available_unets: set[str] | None = None,
) -> tuple[str, str, str]:
    """Resolve (high_noise_unet, low_noise_unet, resolved_quant), preferring Blackwell NVFP4 when both halves exist."""
    req = str(quant or "auto").strip().lower()
    if req in ("fp8", "fp8_scaled", "default"):
        return WAN_HIGH_FP8_FILE, WAN_LOW_FP8_FILE, "fp8"
    diff_dir = Path(models_dir) if models_dir is not None else (STUDIO_ROOT / "models" / "diffusion_models")
    if req in ("auto", "nvfp4") and gpu_supports_nvfp4():
        for hi, lo in zip(WAN_HIGH_NVFP4_CANDIDATES, WAN_LOW_NVFP4_CANDIDATES):
            has_hi = (diff_dir / hi).is_file() or (available_unets is not None and hi in available_unets)
            has_lo = (diff_dir / lo).is_file() or (available_unets is not None and lo in available_unets)
            if has_hi and has_lo:
                return hi, lo, "nvfp4"
    return WAN_HIGH_FP8_FILE, WAN_LOW_FP8_FILE, "fp8"


def _has_studio_batch_nodes(base_url: str) -> bool:
    """Return True if ComfyUI exposes StudioSaveConditioning & StudioLoadConditioningBatch."""
    try:
        r1 = http_json(f"{base_url}/object_info/StudioSaveConditioning", timeout=5)
        r2 = http_json(f"{base_url}/object_info/StudioLoadConditioningBatch", timeout=5)
        return "StudioSaveConditioning" in r1 and "StudioLoadConditioningBatch" in r2
    except Exception:
        return False


def _has_studio_sage_patch_node(base_url: str) -> bool:
    """Return True if ComfyUI exposes StudioPatchSageAttention (cached per base_url)."""
    key = str(base_url or "").rstrip("/")
    if key in _STUDIO_SAGE_PATCH_CACHE:
        return _STUDIO_SAGE_PATCH_CACHE[key]
    try:
        r = http_json(f"{key}/object_info/StudioPatchSageAttention", timeout=4)
        ok = "StudioPatchSageAttention" in r
    except Exception:
        ok = False
    _STUDIO_SAGE_PATCH_CACHE[key] = ok
    return ok


_NON_HUMANOID_TOKENS = (
    "quadruped",
    "four-legged",
    "four legged",
    "bobcat",
    "lynx",
    "tortoise",
    "turtle",
    "drake",
    "dragon",
    "serpent",
    "snake",
    "slime",
    "spider",
    "wolf",
    "fox",
    "hound",
    "cat",
    "dog",
    "horse",
    "stag",
    "crab",
    "beetle",
)


def _is_non_humanoid_creature(prompt: str, negative: str = "") -> bool:
    """Detect quadruped/non-biped creature sprites so auto motion_control skips human OpenPose skeletons."""
    p_low = str(prompt or "").lower()
    n_low = str(negative or "").lower()
    if "humanoid" in n_low or "biped" in n_low:
        return True
    for tok in _NON_HUMANOID_TOKENS:
        if re.search(rf"\b{re.escape(tok)}(?:s|es)?\b", p_low):
            return True
    return False


def _discover_qwen_controlnet_patch(base_url: str) -> str | None:
    """Auto-discover an installed Qwen-Image DiffSynth ControlNet patch via ComfyUI ModelPatchLoader."""
    override = os.environ.get("STUDIO_QWEN_CONTROLNET_PATCH", "").strip()
    if override:
        return override
    try:
        info = http_json(f"{base_url}/object_info/ModelPatchLoader", timeout=4)
        names = info.get("ModelPatchLoader", {}).get("input", {}).get("required", {}).get("name", [[]])[0]
        if not isinstance(names, list):
            return None
        for cand in names:
            low = str(cand).lower()
            if "qwen" in low and any(tok in low for tok in ("controlnet", "diffsynth", "union", "pose")):
                return str(cand)
        for cand in names:
            low = str(cand).lower()
            if any(tok in low for tok in ("diffsynth", "controlnet")):
                return str(cand)
    except Exception:
        pass
    return None


_ACTIVE_MOTION_CONTROL_ACTIONS = ("attack", "punch", "kick", "walk", "run", "jump", "hurt", "death")


def _infer_motion_control_action(name: str, explicit_action: str = "", motion_control: str = "auto") -> str | None:
    """Resolve an active pose-guided action for Wan Fun-Control / VACE, returning None for idle/FLF2V/disabled."""
    mc = str(motion_control or "auto").strip().lower()
    if mc in ("none", "off", "disabled"):
        return None
    exp = str(explicit_action or "").strip().lower()
    if exp == "walk_cycle":
        exp = "walk"
    if exp in _ACTIVE_MOTION_CONTROL_ACTIONS:
        return exp
    if exp == "idle" and mc in ("fun_control", "vace"):
        return "idle"
    if exp:
        return None
    low = str(name or "").strip().lower()
    if "walk_around" in low or "turn180" in low or "transition" in low:
        return None
    if "walk_cycle" in low or low.endswith("_walk") or "_walk_" in low:
        return "walk"
    for act in _ACTIVE_MOTION_CONTROL_ACTIONS:
        if low == act or low.endswith(f"_{act}") or f"_{act}_" in low:
            return act
    return None


def _discover_wan_control_model(base_url: str) -> dict[str, Any]:
    """Auto-discover installed Wan 2.2 Fun Control or Wan VACE diffusion models in ComfyUI."""
    fun_override = os.environ.get("STUDIO_WAN_CONTROL_MODEL", "").strip()
    vace_override = os.environ.get("STUDIO_WAN_VACE_MODEL", "").strip()
    if fun_override:
        return {"backend": "fun_control", "high_model": fun_override, "low_model": fun_override.replace("high_noise", "low_noise")}
    if vace_override:
        return {"backend": "vace", "vace_model": vace_override}
    try:
        info = http_json(f"{base_url}/object_info/UNETLoader", timeout=4)
        names = info.get("UNETLoader", {}).get("input", {}).get("required", {}).get("unet_name", [[]])[0]
        if not isinstance(names, list):
            return {"backend": None}
        fun_high = next((str(n) for n in names if "fun_control" in str(n).lower() and "high" in str(n).lower()), None)
        fun_low = next((str(n) for n in names if "fun_control" in str(n).lower() and "low" in str(n).lower()), None)
        if fun_high and fun_low:
            return {"backend": "fun_control", "high_model": fun_high, "low_model": fun_low}
        vace = next((str(n) for n in names if "vace" in str(n).lower() and "wan" in str(n).lower()), None)
        if vace:
            return {"backend": "vace", "vace_model": vace}
    except Exception:
        pass
    return {"backend": None}


def _pre_encode_unique_prompts(
    base_url: str,
    clip_name: str,
    clip_type: str,
    requests: list[tuple[str, str]],
    cond_rel_dir: str,
    prefix_tag: str,
) -> tuple[dict[tuple[str, str], str], float]:
    """Phase A burst: encode all unique (clip_device, text) strings per device in one combined graph."""
    t0 = time.perf_counter()
    unique_by_dev: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    for clip_device, text in requests:
        key = (clip_device, text)
        if key not in seen:
            seen.add(key)
            unique_by_dev.setdefault(clip_device, []).append(text)

    mapping: dict[tuple[str, str], str] = {}
    seq = 0
    for clip_device, texts in unique_by_dev.items():
        graph: dict[str, dict] = {
            "1": {
                "class_type": "CLIPLoader",
                "inputs": {"clip_name": clip_name, "type": clip_type, "device": clip_device},
            }
        }
        batch_rels: list[tuple[str, str]] = []
        for idx_dev, text in enumerate(texts):
            seq += 1
            rel_path = f"{cond_rel_dir}/{prefix_tag}_{seq:04d}.pt"
            enc_id = f"enc_{idx_dev}"
            save_id = f"save_{idx_dev}"
            graph[enc_id] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": text}}
            graph[save_id] = {"class_type": "StudioSaveConditioning", "inputs": {"conditioning": [enc_id, 0], "rel_path": rel_path}}
            batch_rels.append((text, rel_path))
        resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
        wait_for_prompt(base_url, resp["prompt_id"], timeout_s=600)
        for text, rel_path in batch_rels:
            host_pt = STUDIO_ROOT / "output" / rel_path
            if not host_pt.is_file():
                raise FileNotFoundError(f"Encoded conditioning cache missing on disk: {host_pt}")
            mapping[(clip_device, text)] = rel_path
    return mapping, time.perf_counter() - t0


def _pre_encode_unique_edit_prompts(
    base_url: str,
    requests: list[tuple[str, tuple[str, ...], str]],
    cond_rel_dir: str,
    prefix_tag: str,
) -> tuple[dict[tuple[str, tuple[str, ...], str], str], float]:
    """Phase A burst for Qwen-Image-Edit-2511: combine all unique prompts per clip_device into one graph."""
    t0 = time.perf_counter()
    unique_by_dev: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    seen: set[tuple[str, tuple[str, ...], str]] = set()
    for clip_device, uploaded_refs, text in requests:
        key = (clip_device, uploaded_refs, text)
        if key not in seen:
            seen.add(key)
            unique_by_dev.setdefault(clip_device, []).append((uploaded_refs, text))

    mapping: dict[tuple[str, tuple[str, ...], str], str] = {}
    seq = 0
    for clip_device, items_for_dev in unique_by_dev.items():
        graph: dict[str, dict] = {
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                    "type": "qwen_image",
                    "device": clip_device,
                },
            },
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        }
        load_nodes: dict[str, str] = {}
        scale_nodes: dict[str, str] = {}
        batch_rels: list[tuple[tuple[str, ...], str, str]] = []
        for idx_dev, (uploaded_refs, text) in enumerate(items_for_dev):
            seq += 1
            rel_path = f"{cond_rel_dir}/{prefix_tag}_{seq:04d}.pt"
            refs_trim = list(uploaded_refs[:3])
            for rname in refs_trim:
                if rname not in load_nodes:
                    lid = f"img_{len(load_nodes)}"
                    graph[lid] = {"class_type": "LoadImage", "inputs": {"image": rname}}
                    load_nodes[rname] = lid
                if rname not in scale_nodes:
                    sid = f"scale_{len(scale_nodes)}"
                    graph[sid] = {"class_type": "FluxKontextImageScale", "inputs": {"image": [load_nodes[rname], 0]}}
                    scale_nodes[rname] = sid

            inp: dict = {"clip": ["2", 0], "vae": ["3", 0], "prompt": text}
            if len(refs_trim) >= 1:
                inp["image1"] = [scale_nodes[refs_trim[0]], 0]
            if len(refs_trim) >= 2:
                inp["image2"] = [scale_nodes[refs_trim[1]], 0]
            if len(refs_trim) >= 3:
                inp["image3"] = [scale_nodes[refs_trim[2]], 0]

            enc_id = f"e_enc_{idx_dev}"
            lat_id = f"e_lat_{idx_dev}"
            save_id = f"e_save_{idx_dev}"
            graph[enc_id] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": inp}
            graph[lat_id] = {
                "class_type": "FluxKontextMultiReferenceLatentMethod",
                "inputs": {"conditioning": [enc_id, 0], "reference_latents_method": "index_timestep_zero"},
            }
            graph[save_id] = {"class_type": "StudioSaveConditioning", "inputs": {"conditioning": [lat_id, 0], "rel_path": rel_path}}
            batch_rels.append((uploaded_refs, text, rel_path))

        resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
        wait_for_prompt(base_url, resp["prompt_id"], timeout_s=600)
        for uploaded_refs, text, rel_path in batch_rels:
            host_pt = STUDIO_ROOT / "output" / rel_path
            if not host_pt.is_file():
                raise FileNotFoundError(f"Encoded edit conditioning cache missing on disk: {host_pt}")
            mapping[(clip_device, uploaded_refs, text)] = rel_path
    return mapping, time.perf_counter() - t0


def run_wan_motion_controlled_clip(
    base_url: str,
    start_uploaded: str,
    action: str,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    shift: float,
    no_lightning: bool,
    prefix: str,
    *,
    facing: str = "e",
    end_uploaded: str | None = None,
    motion_control: str = "auto",
    custom_pose_keyframes: list[dict[str, Any]] | None = None,
    return_to_start: bool = True,
    easycache: float = 0.0,
    clip_device: str = "default",
    wan_quant: str = "auto",
    compile_backend: str = "none",
    sage_attention: str = "auto",
    timeout_s: int = 1800,
) -> tuple[list[dict], float, str]:
    """Run pose-guided Wan 2.2 Fun Control or Wan VACE when weights are installed, else standard Wan 2.2 two-phase I2V/FLF2V."""
    mc_req = str(motion_control or "auto").strip().lower()
    eff_sage = str(sage_attention or "none").strip().lower()
    if eff_sage in ("auto", "on", "true", "cuda_fp16", "triton") and not _has_studio_sage_patch_node(base_url):
        eff_sage = "none"
    if mc_req == "auto" and _is_non_humanoid_creature(prompt_text, negative_text):
        ctrl_info = {"backend": None}
    else:
        ctrl_info = _discover_wan_control_model(base_url) if mc_req not in ("none", "off", "disabled") else {"backend": None}
    backend = ctrl_info.get("backend")
    if mc_req in ("fun_control", "vace") and backend != mc_req:
        backend = None

    if backend in ("fun_control", "vace"):
        pc_mod = _import_runtime_module("pose_control")
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="gas_wan_pose_") as td:
            # Thick 10px COCO-18 OpenPose skeleton drives joint motion without overwriting bulky character silhouettes
            # (unlike depth silhouettes which force thick golems/knights to shrink to mannequin body width).
            pose_paths = pc_mod.render_action_pose_sequence(
                action,
                Path(td),
                frame_count=frames,
                width=width,
                height=height,
                facing=facing,
                style="openpose",
                custom_pose_keyframes=custom_pose_keyframes,
                return_to_start=return_to_start,
            )
            uploaded_ctrl = [
                upload_image(base_url, fp, f"wan_pose_{uuid.uuid4().hex[:6]}_{fp.name}")
                for fp in pose_paths
            ]
        release_persistent_birefnet_session()
        free_comfy_memory(base_url, unload_models=True)
        if backend == "fun_control":
            # Disable aggressive EasyCache on Fun-Control so motion conditioning isn't skipped away
            eff_ec = min(float(easycache or 0.0), 0.05) if easycache else 0.0
            if _has_studio_batch_nodes(base_url):
                # Two-Phase Fun-Control: run High-Noise 14B -> unload -> Low-Noise 14B so peak RAM stays ~16GB
                fc_tok = uuid.uuid4().hex[:10]
                latent_pref = f"_batch_latents/fc_{fc_tok}/hi"
                pos_rel = f"_cond_cache/fc_{fc_tok}/pos.pt"
                neg_rel = f"_cond_cache/fc_{fc_tok}/neg.pt"
                in_lat_copy: Path | None = None
                try:
                    g_hi = build_wan22_fun_control_phase_high_prompt(
                        start_uploaded,
                        uploaded_ctrl,
                        prompt_text,
                        negative_text,
                        seed,
                        width,
                        height,
                        frames,
                        steps,
                        cfg,
                        shift,
                        no_lightning,
                        latent_pref,
                        high_model_name=str(ctrl_info["high_model"]),
                        save_pos_cond_rel=pos_rel,
                        save_neg_cond_rel=neg_rel,
                        easycache=eff_ec,
                        clip_device=clip_device,
                        compile_backend=compile_backend,
                        sage_attention=eff_sage,
                    )
                    r_hi = http_json(f"{base_url}/prompt", data={"prompt": g_hi, "client_id": uuid.uuid4().hex}, timeout=300)
                    e_hi = wait_for_prompt(base_url, r_hi["prompt_id"], timeout_s=timeout_s)
                    lat_infos = []
                    for node_out in e_hi.get("outputs", {}).values():
                        lat_infos.extend(node_out.get("latents", []))
                    if not lat_infos:
                        raise RuntimeError(f"No intermediate latent returned in Fun-Control Phase A for {prefix}")
                    linfo = lat_infos[0]
                    sub_parts = [p for p in str(linfo.get("subfolder", "")).replace("\\", "/").split("/") if p]
                    src_lat = STUDIO_ROOT / "output" / Path(*sub_parts) / linfo["filename"]
                    in_name = f"_fc_{fc_tok}_{src_lat.name}"
                    in_lat_copy = STUDIO_ROOT / "input" / in_name
                    in_lat_copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_lat, in_lat_copy)

                    # Unload High-Noise 14B before staging Low-Noise 14B!
                    free_comfy_memory(base_url, unload_models=True)

                    g_lo = build_wan22_fun_control_phase_low_prompt(
                        in_name,
                        pos_rel,
                        neg_rel,
                        steps,
                        cfg,
                        shift,
                        no_lightning,
                        prefix,
                        low_model_name=str(ctrl_info["low_model"]),
                        easycache=eff_ec,
                        compile_backend=compile_backend,
                        sage_attention=eff_sage,
                    )
                    r_lo = http_json(f"{base_url}/prompt", data={"prompt": g_lo, "client_id": uuid.uuid4().hex}, timeout=300)
                    e_lo = wait_for_prompt(base_url, r_lo["prompt_id"], timeout_s=timeout_s)
                    out_files: list[dict] = []
                    for node_out in e_lo.get("outputs", {}).values():
                        out_files.extend(node_out.get("images", []))
                    return out_files, round(time.perf_counter() - t0, 2), str(backend)
                finally:
                    if in_lat_copy is not None:
                        in_lat_copy.unlink(missing_ok=True)
                    shutil.rmtree(STUDIO_ROOT / "output" / "_batch_latents" / f"fc_{fc_tok}", ignore_errors=True)
                    shutil.rmtree(STUDIO_ROOT / "output" / "_cond_cache" / f"fc_{fc_tok}", ignore_errors=True)
                    free_comfy_memory(base_url, unload_models=True)

            graph = build_wan22_fun_control_prompt(
                start_uploaded,
                uploaded_ctrl,
                prompt_text,
                negative_text,
                seed,
                width,
                height,
                frames,
                steps,
                cfg,
                shift,
                no_lightning,
                prefix,
                high_model_name=str(ctrl_info["high_model"]),
                low_model_name=str(ctrl_info["low_model"]),
                easycache=eff_ec,
                clip_device=clip_device,
                compile_backend=compile_backend,
                sage_attention=eff_sage,
            )
        else:
            graph = build_wan_vace_prompt(
                start_uploaded,
                uploaded_ctrl,
                prompt_text,
                negative_text,
                seed,
                width,
                height,
                frames,
                steps,
                cfg,
                shift,
                prefix,
                vace_model_name=str(ctrl_info["vace_model"]),
                easycache=easycache,
                clip_device=clip_device,
                compile_backend=compile_backend,
                sage_attention=eff_sage,
            )
        resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
        entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=timeout_s)
        out_files: list[dict] = []
        for node_out in entry.get("outputs", {}).values():
            out_files.extend(node_out.get("images", []))
        return out_files, round(time.perf_counter() - t0, 2), str(backend)

    out_files, elapsed = run_wan22_two_phase_clip(
        base_url,
        start_uploaded,
        end_uploaded,
        prompt_text,
        negative_text,
        seed,
        width,
        height,
        frames,
        steps,
        cfg,
        shift,
        no_lightning,
        prefix,
        easycache=easycache,
        clip_device=clip_device,
        wan_quant=wan_quant,
        compile_backend=compile_backend,
        sage_attention=eff_sage,
        timeout_s=timeout_s,
    )
    return out_files, elapsed, "i2v_two_phase"


def run_wan22_two_phase_clip(
    base_url: str,
    start_uploaded: str,
    end_uploaded: str | None,
    prompt_text: str,
    negative_text: str,
    seed: int,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    shift: float,
    no_lightning: bool,
    prefix: str,
    *,
    easycache: float = 0.0,
    clip_device: str = "default",
    wan_quant: str = "auto",
    compile_backend: str = "none",
    sage_attention: str = "auto",
    timeout_s: int = 1800,
) -> tuple[list[dict], float]:
    """Execute a single Wan 2.2 clip via UMT5 -> High+CondSave -> Low (zero double VAE encode)."""
    token = uuid.uuid4().hex[:10]
    cond_rel_dir = f"_cond_cache/wan_{token}"
    cond_host_dir = STUDIO_ROOT / "output" / cond_rel_dir
    latent_rel_prefix = f"_batch_latents/wan_{token}/{prefix}"
    latent_host_dir = STUDIO_ROOT / "output" / "_batch_latents" / f"wan_{token}"
    copied_latent: Path | None = None
    t0 = time.perf_counter()
    eff_sage = str(sage_attention or "none").strip().lower()
    if eff_sage in ("auto", "on", "true", "cuda_fp16", "triton") and not _has_studio_sage_patch_node(base_url):
        eff_sage = "none"

    try:
        cond_map, _ = _pre_encode_unique_prompts(
            base_url,
            "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "wan",
            [(clip_device, prompt_text), (clip_device, negative_text)],
            cond_rel_dir,
            "w",
        )
        pos_rel = cond_map[(clip_device, prompt_text)]
        neg_rel = cond_map[(clip_device, negative_text)]
        release_persistent_birefnet_session()
        free_comfy_memory(base_url, unload_models=True)

        vid_pos_rel = f"{cond_rel_dir}/v_pos.pt"
        vid_neg_rel = f"{cond_rel_dir}/v_neg.pt"
        clip_vision_name = _discover_wan_clip_vision_model()
        graph_hi = build_wan22_phase_high_prompt(
            start_uploaded, end_uploaded, prompt_text, negative_text,
            seed, width, height, frames, steps, cfg, shift, no_lightning,
            latent_rel_prefix, easycache=easycache, clip_device=clip_device,
            pos_cond_path=pos_rel, neg_cond_path=neg_rel,
            save_pos_cond_rel=vid_pos_rel, save_neg_cond_rel=vid_neg_rel,
            clip_vision_name=clip_vision_name,
            wan_quant=wan_quant, compile_backend=compile_backend, sage_attention=eff_sage,
        )
        resp_hi = http_json(f"{base_url}/prompt", data={"prompt": graph_hi, "client_id": uuid.uuid4().hex}, timeout=300)
        entry_hi = wait_for_prompt(base_url, resp_hi["prompt_id"], timeout_s=timeout_s)

        latent_infos = []
        for node_out in entry_hi.get("outputs", {}).values():
            latent_infos.extend(node_out.get("latents", []))
        if not latent_infos:
            raise RuntimeError(f"No intermediate latent returned in single-clip Wan Phase High for {prefix}")
        linfo = latent_infos[0]
        sub_parts = [p for p in str(linfo.get("subfolder", "")).replace("\\", "/").split("/") if p]
        src_latent = STUDIO_ROOT / "output" / Path(*sub_parts) / linfo["filename"]
        if not src_latent.is_file():
            raise FileNotFoundError(f"Saved Wan Phase High latent missing on disk: {src_latent}")
        in_name = f"_single_{token}_{src_latent.name}"
        copied_latent = STUDIO_ROOT / "input" / in_name
        copied_latent.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_latent, copied_latent)

        use_vid_cond = (STUDIO_ROOT / "output" / vid_pos_rel).is_file() and (STUDIO_ROOT / "output" / vid_neg_rel).is_file()
        free_comfy_memory(base_url, unload_models=True)

        graph_lo = build_wan22_phase_low_prompt(
            start_uploaded, end_uploaded, prompt_text, negative_text,
            in_name, width, height, frames, steps, cfg, shift, no_lightning,
            prefix, easycache=easycache, clip_device=clip_device,
            pos_cond_path=pos_rel, neg_cond_path=neg_rel,
            precomputed_pos_rel=vid_pos_rel if use_vid_cond else None,
            precomputed_neg_rel=vid_neg_rel if use_vid_cond else None,
            clip_vision_name=clip_vision_name,
            wan_quant=wan_quant, compile_backend=compile_backend, sage_attention=eff_sage,
        )
        resp_lo = http_json(f"{base_url}/prompt", data={"prompt": graph_lo, "client_id": uuid.uuid4().hex}, timeout=300)
        entry_lo = wait_for_prompt(base_url, resp_lo["prompt_id"], timeout_s=timeout_s)
        out_files = []
        for node_out in entry_lo.get("outputs", {}).values():
            out_files.extend(node_out.get("images", []))
        return out_files, time.perf_counter() - t0
    finally:
        shutil.rmtree(cond_host_dir, ignore_errors=True)
        shutil.rmtree(latent_host_dir, ignore_errors=True)
        if copied_latent is not None:
            copied_latent.unlink(missing_ok=True)


def _infer_cutout_anchor(prof: dict | None = None, merged: dict | None = None, profile_ref: Any = "") -> str:
    """Resolve cutout anchor ('bottom-center' for characters/creatures/sprites, 'center' for props/icons/VFX)."""
    for src in (merged, prof):
        if isinstance(src, dict):
            raw_a = str(src.get("anchor") or "").strip().lower()
            if raw_a in ("center", "bottom-center"):
                return raw_a
    hints: list[str] = []
    if profile_ref:
        hints.append(Path(str(profile_ref)).stem.lower())
    if isinstance(prof, dict):
        for k in ("name", "id", "category", "stylePrefix"):
            if prof.get(k):
                hints.append(str(prof[k]).lower())
    if isinstance(merged, dict) and merged.get("category"):
        hints.append(str(merged["category"]).lower())
    blob = " ".join(hints)
    non_char_tokens = ("ui", "icon", "vfx", "tile", "prop", "item", "backdrop")
    char_tokens = ("character", "monster", "sprite", "hero", "boss", "enemy", "npc")
    if any(t in blob for t in char_tokens) and not any(t in blob for t in non_char_tokens):
        return "bottom-center"
    return "center"


def run_birefnet_cutout(
    raw_path: Path,
    out_path: Path,
    export_size: int = 512,
    pad_margin: int = 16,
    pixel_art_grid: int = 0,
    pixel_colors: int = 48,
    base_url: str = DEFAULT_URL,
    session=None,
    meta_out: dict | None = None,
    anchor: str = "center",
) -> Path:
    """Run BiRefNet using an in-process persistent session when available, else CLI fallback."""
    eff_anchor = anchor if anchor in ("center", "bottom-center") else "center"
    host_model = _host_birefnet_model()
    if session is not None and host_model.is_file():
        bc, _ = _load_runtime_modules()
        info = bc.export_clean_sprite(
            raw_path,
            out_path,
            host_model,
            export_size=export_size,
            pad_margin=pad_margin,
            pixel_art_grid=pixel_art_grid,
            pixel_colors=pixel_colors,
            session=session,
            anchor=eff_anchor,
        )
        if meta_out is not None:
            meta_out.update(info)
        clip_tag = f" CLIPPED={info['clipped_edges']}" if info.get("edge_clipped") else ""
        print(f"[BiRefNet] {out_path.name} ({info['export_size']}px, fg={info['foreground_pct']}%, anchor={eff_anchor}){clip_tag}")
        return out_path
    return cutout_birefnet_docker(
        raw_path, out_path, export_size, pad_margin, pixel_art_grid, pixel_colors, base_url=base_url, anchor=eff_anchor
    )


def cutout_birefnet_docker(
    raw_path: Path,
    out_path: Path,
    export_size: int = 512,
    pad_margin: int = 16,
    pixel_art_grid: int = 0,
    pixel_colors: int = 48,
    base_url: str = DEFAULT_URL,
    anchor: str = "center",
) -> Path:
    """Run MIT BiRefNet ONNX natively on host RAM (preferred) or inside Docker container."""
    eff_anchor = anchor if anchor in ("center", "bottom-center") else "center"
    host_model = _host_birefnet_model()
    if _host_has_onnxruntime() and host_model.is_file():
        cmd = [
            sys.executable,
            str(STUDIO_ROOT / "studio_runtime" / "birefnet_cutout.py"),
            str(raw_path),
            str(out_path),
            "--model", str(host_model),
            "--export-size", str(export_size),
            "--pad-margin", str(pad_margin),
            "--pixel-art", str(pixel_art_grid),
            "--pixel-colors", str(pixel_colors),
            "--anchor", eff_anchor,
        ]
        subprocess.run(cmd, check=True)
        return out_path

    if os.environ.get("STUDIO_NATIVE", "1") != "0":
        raise RuntimeError(f"Native cutout requires onnxruntime and the BiRefNet model at {host_model}")

    free_comfy_memory(base_url.rstrip("/"), unload_models=True)
    stage_dir = STUDIO_ROOT / "output" / "_cutout_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    host_in = stage_dir / f"in_{token}.png"
    host_out = stage_dir / f"out_{token}.png"
    c_in = f"/workspace/ComfyUI/output/_cutout_stage/{host_in.name}"
    c_out = f"/workspace/ComfyUI/output/_cutout_stage/{host_out.name}"
    try:
        shutil.copy2(raw_path, host_in)
        cmd = [
            "docker", "exec", CONTAINER_NAME,
            "python3", "/workspace/studio_runtime/birefnet_cutout.py",
            c_in, c_out,
            "--export-size", str(export_size),
            "--pad-margin", str(pad_margin),
            "--pixel-art", str(pixel_art_grid),
            "--pixel-colors", str(pixel_colors),
            "--anchor", eff_anchor,
        ]
        subprocess.run(cmd, check=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(host_out, out_path)
    finally:
        for p in (host_in, host_out):
            if p.exists():
                p.unlink(missing_ok=True)
    return out_path


def query_gpu_mem_used_mb(base_url: str | None = None) -> int | None:
    url = (base_url or os.environ.get("COMFYUI_URL") or DEFAULT_URL).rstrip("/")
    try:
        stats = http_json(f"{url}/system_stats", timeout=2)
        for dev in stats.get("devices") or ():
            total = int(dev.get("vram_total") or 0)
            free = int(dev.get("vram_free") or 0)
            if total > 0 and 0 <= free <= total:
                val = int(round((total - free) / (1024 * 1024)))
                if 0 <= val < 1_000_000:
                    return val
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        val = int(out.strip().splitlines()[0])
        return val if 0 <= val < 1_000_000 else None
    except Exception:
        return None


def make_contact_sheet(paths: list[Path], seeds: list[int], dest_path: Path, checker: bool = False) -> None:
    if len(paths) <= 1:
        return
    cols = min(2, len(paths))
    rows = math.ceil(len(paths) / cols)
    tile = 512
    pad = 12
    label_h = 28
    sheet = Image.new("RGB", (cols * tile + (cols + 1) * pad, rows * (tile + label_h) + (rows + 1) * pad), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for idx, (p, s) in enumerate(zip(paths, seeds)):
        r, c = divmod(idx, cols)
        x = pad + c * (tile + pad)
        y = pad + r * (tile + label_h + pad)
        bg = Image.new("RGB", (tile, tile), (12, 14, 18))
        if checker:
            cd = ImageDraw.Draw(bg)
            for cy in range(0, tile, 24):
                for cx in range(0, tile, 24):
                    col = (30, 34, 40) if ((cx // 24 + cy // 24) % 2 == 0) else (20, 23, 28)
                    cd.rectangle([cx, cy, cx + 23, cy + 23], fill=col)
        with Image.open(p) as im:
            rgba = im.convert("RGBA")
            rgba.thumbnail((tile - 16, tile - 16), Image.Resampling.LANCZOS)
            bg_a = bg.convert("RGBA")
            bg_a.alpha_composite(rgba, ((tile - rgba.width) // 2, (tile - rgba.height) // 2))
            bg = bg_a.convert("RGB")
        sheet.paste(bg, (x, y))
        draw.text((x + 6, y + tile + 6), f"seed={s}  ({p.name})", fill=(230, 220, 190))
    sheet.save(dest_path, "PNG")


def cmd_generate(args: argparse.Namespace) -> int:
    profile: dict = {}
    if args.profile:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))

    mode = args.mode or profile.get("mode") or "concept"
    quant = args.quant or profile.get("quant") or "q6"
    clip_device = args.clip_device or profile.get("clipDevice") or "default"
    no_lightning = args.no_lightning if args.no_lightning is not None else bool(profile.get("noLightning", False))
    easycache = float(args.easycache) if args.easycache is not None else float(profile.get("easyCache", 0.0))
    compile_backend = args.compile or profile.get("torchCompile") or "none"
    default_steps = 4 if mode == "fast" else int(profile.get("steps", 24 if no_lightning else 8))
    steps = args.steps if args.steps is not None else default_steps
    cfg = args.cfg if args.cfg is not None else float(profile.get("cfg", 3.5 if no_lightning else 1.0))
    width = args.width if args.width is not None else int(profile.get("width", 1024))
    height = args.height if args.height is not None else int(profile.get("height", 1024))
    cutout = _normalize_cutout_mode(args.cutout or profile.get("cutout") or "birefnet")
    if laptop_models.active():
        mode, quant, steps, cfg = "fast", laptop_models.klein_variant(), 4, 1.0
        width, height = laptop_models.image_size(args.width or int(profile.get("width", 512)),
                                               args.height or int(profile.get("height", 512)))
        if cutout == "birefnet" and not _host_birefnet_model().is_file():
            cutout = "black_flood"
    export_size = args.export_size if args.export_size is not None else int(profile.get("exportSize", 512))
    pad_margin = args.pad_margin if args.pad_margin is not None else int(profile.get("padMargin", 16))
    pixel_art = args.pixel_art if args.pixel_art is not None else int(profile.get("pixelArtGrid", 0))
    pixel_colors = args.pixel_colors if args.pixel_colors is not None else int(profile.get("pixelColors", 48))

    style_prefix = profile.get("stylePrefix", "")
    full_prompt = f"{style_prefix} {args.prompt}".strip() if style_prefix and not args.raw_prompt else args.prompt
    if laptop_models.active() and cutout == "black_flood":
        full_prompt += ". Keep the complete silhouette against a uniform pure black background."
    negative_prompt = args.negative if args.negative is not None else profile.get("negativePrompt", "")

    base_url = args.url.rstrip("/")
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        http_json(f"{base_url}/system_stats", timeout=5)
    except Exception as exc:
        print(f"ERROR: Could not reach ComfyUI at {base_url}. Run Start-Studio.cmd first. ({exc})", file=sys.stderr)
        return 1

    refs_raw = [p for p in [args.ref1, args.ref2, args.ref3] if p is not None]
    if mode == "concept" and refs_raw:
        print("WARNING: --mode concept is text-only (Qwen-Image-2512). Pass --mode style or --mode variant to use --ref images.", file=sys.stderr)
    if mode in ("style", "variant") and not refs_raw:
        raise ValueError(f"--mode {mode} requires at least --ref1")

    uploaded_names: list[str] = []
    if refs_raw and mode != "concept":
        release_persistent_birefnet_session()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for idx, ref_path in enumerate(refs_raw, start=1):
                if not ref_path.is_file():
                    raise FileNotFoundError(f"Reference image not found: {ref_path}")
                prep = prepare_reference_image(ref_path, target_size=max(width, height))
                stage_path = tmp_root / f"ref_{idx}_{uuid.uuid4().hex[:8]}.png"
                prep.save(stage_path, "PNG")
                uploaded_names.append(upload_image(base_url, stage_path, stage_path.name))

    base_seed = random.randint(1, 2**31 - 1) if args.seed < 0 else args.seed
    raw_paths: list[Path] = []
    rgba_paths: list[Path] = []
    used_seeds: list[int] = []
    runs: list[dict] = []
    pending_cuts: list[tuple[dict, Path, Path]] = []

    for i in range(args.count):
        seed = base_seed + i * 1009
        used_seeds.append(seed)
        prefix = f"{args.name}_{mode}_{quant}_s{seed}"
        if mode == "concept":
            graph = build_concept_prompt(full_prompt, negative_prompt, seed, steps, width, height, prefix, cfg=cfg, no_lightning=no_lightning, quant=quant, easycache=easycache, compile_backend=compile_backend, clip_device=clip_device)
        elif mode == "style":
            graph = build_edit_2511_prompt(uploaded_names, full_prompt, negative_prompt, seed, quant, steps, False, width, height, prefix, cfg=cfg, no_lightning=no_lightning, easycache=easycache, compile_backend=compile_backend, clip_device=clip_device)
        elif mode == "variant":
            graph = build_edit_2511_prompt(uploaded_names, full_prompt, negative_prompt, seed, quant, steps, True, width, height, prefix, cfg=cfg, no_lightning=no_lightning, easycache=easycache, compile_backend=compile_backend, clip_device=clip_device)
        else:
            graph = build_flux2_fast_prompt(uploaded_names, full_prompt, seed, steps, width, height, prefix)

        client_id = uuid.uuid4().hex
        vram_before = query_gpu_mem_used_mb()
        t0 = time.perf_counter()
        resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": client_id}, timeout=300)
        entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=900)
        gen_s = time.perf_counter() - t0
        vram_after = query_gpu_mem_used_mb()

        out_files = []
        for node_out in entry.get("outputs", {}).values():
            out_files.extend(node_out.get("images", []))
        if not out_files:
            raise RuntimeError(f"No images returned for prompt {resp['prompt_id']}")

        raw_name = f"{prefix}.png"
        raw_path = args.out / raw_name
        download_output_image(base_url, out_files[0], raw_path)
        raw_paths.append(raw_path)

        cutout_path: Path | None = None
        if cutout != "none":
            suffix = f"rgba_{export_size}" if pixel_art <= 0 else f"pixel{pixel_art}_{export_size}"
            cutout_path = args.out / f"{prefix}_{suffix}.png"

        run_rec = {
            "seed": seed,
            "gen_s": round(gen_s, 2),
            "cutout_s": 0.0,
            "total_s": round(gen_s, 2),
            "vram_before_mb": vram_before,
            "vram_after_mb": vram_after,
            "raw_png": str(raw_path),
            "cutout_png": str(cutout_path) if cutout_path else None,
        }
        runs.append(run_rec)
        print(f"[{i+1}/{args.count}] {raw_name} | gen={gen_s:.2f}s | GPU mem: {vram_after} MiB")
        if cutout != "none" and cutout_path is not None:
            pending_cuts.append((run_rec, raw_path, cutout_path))

    if pending_cuts:
        cutout_anchor = _infer_cutout_anchor(profile, profile_ref=args.profile)
        free_comfy_memory(base_url, unload_models=False)
        persistent_sess = create_persistent_birefnet_session() if cutout == "birefnet" else None
        try:
            for run_rec, rp, cp in pending_cuts:
                tc0 = time.perf_counter()
                if cutout == "birefnet":
                    run_birefnet_cutout(
                        rp, cp, export_size, pad_margin, pixel_art, pixel_colors,
                        base_url=base_url, session=persistent_sess, anchor=cutout_anchor,
                    )
                else:
                    cutout_black_flood(rp, cp, export_size, pad_margin)
                cut_s = time.perf_counter() - tc0
                run_rec["cutout_s"] = round(cut_s, 2)
                run_rec["total_s"] = round(run_rec["gen_s"] + cut_s, 2)
                rgba_paths.append(cp)
                print(f"[Cutout] {cp.name} | cut={cut_s:.2f}s tot={run_rec['total_s']:.2f}s")
        finally:
            if persistent_sess is not None:
                del persistent_sess
                gc.collect()

    if len(raw_paths) > 1:
        make_contact_sheet(raw_paths, used_seeds, args.out / f"{args.name}_{mode}_raw_sheet.png", checker=False)
        if rgba_paths:
            make_contact_sheet(rgba_paths, used_seeds, args.out / f"{args.name}_{mode}_rgba_sheet.png", checker=True)

    meta_path = args.out / f"{args.name}_{mode}_{quant}_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "mode": mode,
                "quant": quant,
                "clip_device": clip_device,
                "steps": steps,
                "cfg": cfg,
                "no_lightning": no_lightning,
                "easycache": easycache,
                "torch_compile": compile_backend,
                "cutout": cutout,
                "export_size": export_size,
                "pixel_art_grid": pixel_art,
                "profile": str(args.profile) if args.profile else None,
                "refs": [str(p) for p in refs_raw],
                "prompt": full_prompt,
                "negative": negative_prompt,
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Metadata written: {meta_path}")
    return 0


def cmd_animate(args: argparse.Namespace) -> int:
    if (args.frames - 1) % 4 != 0 or args.frames < 5:
        raise ValueError(f"Wan 2.2 requires --frames = 4k + 1 >= 5 (e.g. 9, 13, 17, 21, 25), got {args.frames}")
    if not args.start.is_file():
        raise FileNotFoundError(f"Start frame not found: {args.start}")
    if args.end is not None and not args.end.is_file():
        raise FileNotFoundError(f"End frame not found: {args.end}")

    anim_mode = args.anim_mode
    if anim_mode == "auto":
        anim_mode = "flf2v" if args.end is not None else "i2v"
    vid_backend = video_workflow_adapters.normalize_video_backend(getattr(args, "video_backend", "wan2.2"))
    wf_arg = str(getattr(args, "video_workflow", "") or "").strip()
    if wf_arg and vid_backend == "wan2.2":
        vid_backend = "custom_workflow"
    vid_backend = laptop_models.video_backend(vid_backend, has_overrides=bool(wf_arg),
                                              has_end_frames=bool(args.end or anim_mode == "flf2v"))
    default_width, default_height = laptop_models.WAN_DEFAULT_SIZE if vid_backend == laptop_models.WAN_BACKEND else (512, 512)
    args.width = default_width if args.width is None else args.width
    args.height = default_height if args.height is None else args.height
    if args.width % 16 != 0 or args.height % 16 != 0:
        raise ValueError(f"--width and --height must be divisible by 16, got {args.width}x{args.height}")
    if vid_backend == laptop_models.WAN_BACKEND:
        args.width, args.height = laptop_models.wan_image_size(args.width, args.height)
        if args.cutout == "birefnet" and not _host_birefnet_model().is_file():
            args.cutout = "black"

    loop = args.loop if args.loop is not None else (args.end is None)
    pingpong = args.pingpong if args.pingpong is not None else (anim_mode == "i2v" and loop)
    end_src = args.end if args.end is not None else args.start
    no_lightning = bool(args.no_lightning)
    steps = args.steps if args.steps is not None else (20 if no_lightning else 4)
    cfg = args.cfg if args.cfg is not None else (3.5 if no_lightning else 1.0)
    shift = args.shift if args.shift is not None else (8.0 if no_lightning else 5.0)
    clip_device = args.clip_device or "default"
    default_bg_hex = "#000000" if vid_backend == laptop_models.WAN_BACKEND and args.cutout == "black" else "#1B1E24"
    bg_rgb = parse_hex_rgb(args.bg_hex or default_bg_hex)

    base_url = args.url.rstrip("/")
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        http_json(f"{base_url}/system_stats", timeout=5)
    except Exception as exc:
        print(f"ERROR: Could not reach ComfyUI at {base_url}. Run Start-Studio.cmd first. ({exc})", file=sys.stderr)
        return 1

    free_comfy_memory(base_url, unload_models=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        start_im = prepare_anim_frame(args.start, args.width, args.height, bg_rgb, anchor=args.anchor)
        start_stage = tmp_root / f"anim_start_{uuid.uuid4().hex[:8]}.png"
        start_im.save(start_stage, "PNG", compress_level=1)
        start_uploaded = upload_image(base_url, start_stage, start_stage.name)

        end_uploaded: str | None = None
        if anim_mode == "flf2v":
            if end_src.resolve() == args.start.resolve():
                end_uploaded = start_uploaded
            else:
                end_im = prepare_anim_frame(end_src, args.width, args.height, bg_rgb, anchor=args.anchor)
                end_stage = tmp_root / f"anim_end_{uuid.uuid4().hex[:8]}.png"
                end_im.save(end_stage, "PNG", compress_level=1)
                end_uploaded = upload_image(base_url, end_stage, end_stage.name)

    seed = random.randint(1, 2**31 - 1) if args.seed < 0 else args.seed
    sync_audio = vid_backend != laptop_models.WAN_BACKEND and bool(getattr(args, "sync_audio", True))
    explicit_src_fps = getattr(args, "source_fps", None)

    token = uuid.uuid4().hex[:10]
    stage_root = STUDIO_ROOT / "output" / "_anim_stage" / token
    raw_dir = stage_root / "raw"
    packed_dir = stage_root / "packed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    packed_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{args.name}_{vid_backend.replace('.', '')}_{anim_mode}_s{seed}"
    vram_before = query_gpu_mem_used_mb()
    out_files: list[dict] = []
    synced_audio_stage: Path | None = None
    synced_audio_meta: dict | None = None
    adapter_meta: dict | None = None
    collected_src_fps: float | None = None
    collected_pts: list[float] | None = None
    collected_src_dur: float | None = None

    try:
        if vid_backend != "wan2.2":
            inline_wf = None
            wf_id = wf_arg
            if wf_arg and Path(wf_arg).is_file():
                inline_wf = json.loads(Path(wf_arg).read_text(encoding="utf-8"))
                wf_id = ""
            inferred_out_root = args.out.parent.parent if args.out.parent.name == "jobs" else (STUDIO_ROOT / "output")
            graph, adapter_meta = video_workflow_adapters.build_pluggable_video_prompt(
                vid_backend,
                base_url=base_url,
                start_uploaded=start_uploaded,
                end_uploaded=end_uploaded,
                prompt_text=args.prompt,
                negative_text=args.negative,
                seed=seed,
                width=args.width,
                height=args.height,
                frames=args.frames,
                target_frames=args.target_frames,
                fps=float(args.fps),
                steps=steps,
                cfg=cfg,
                output_prefix=prefix,
                sync_audio=sync_audio,
                source_fps=explicit_src_fps,
                workflow_id=wf_id,
                custom_workflow=inline_wf,
                output_root=inferred_out_root,
            )
            t0 = time.perf_counter()
            resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
            entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=1800)
            gen_s = time.perf_counter() - t0
            vram_after = query_gpu_mem_used_mb()
            cand_wav = stage_root / "synced_audio.wav"
            collected = video_workflow_adapters.collect_comfy_video_and_audio_outputs(
                base_url,
                entry,
                raw_dir,
                sync_audio=sync_audio,
                audio_stage_path=cand_wav,
                prompt_graph=graph,
                bindings=(adapter_meta or {}).get("binding"),
                source_fps=explicit_src_fps,
                backend_name=vid_backend,
            )
            frames_generated_count = int(collected["frames_count"])
            collected_src_fps = collected.get("source_fps")
            collected_pts = collected.get("source_frame_timestamps_s")
            collected_src_dur = collected.get("source_duration_s")
            if collected.get("audio") and cand_wav.is_file():
                synced_audio_stage = cand_wav
                synced_audio_meta = collected["audio"]
        elif _has_studio_batch_nodes(base_url):
            out_files, gen_s = run_wan22_two_phase_clip(
                base_url,
                start_uploaded,
                end_uploaded,
                args.prompt,
                args.negative,
                seed,
                args.width,
                args.height,
                args.frames,
                steps,
                cfg,
                shift,
                no_lightning,
                prefix,
                easycache=float(args.easycache),
                clip_device=clip_device,
            )
            vram_after = query_gpu_mem_used_mb()
            if not out_files:
                raise RuntimeError(f"No video frames returned for two-phase Wan clip {prefix}")
            for idx, finfo in enumerate(out_files):
                download_output_image(base_url, finfo, raw_dir / f"f_{idx:04d}.png")
            frames_generated_count = len(out_files)
        else:
            graph = build_wan22_video_prompt(
                start_uploaded,
                end_uploaded,
                args.prompt,
                args.negative,
                seed,
                args.width,
                args.height,
                args.frames,
                steps,
                cfg,
                shift,
                no_lightning,
                prefix,
                easycache=float(args.easycache),
                clip_device=clip_device,
            )

            t0 = time.perf_counter()
            resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
            entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=1800)
            gen_s = time.perf_counter() - t0
            vram_after = query_gpu_mem_used_mb()

            for node_out in entry.get("outputs", {}).values():
                out_files.extend(node_out.get("images", []))
            if not out_files:
                raise RuntimeError(f"No video frames returned for prompt {resp['prompt_id']}")
            for idx, finfo in enumerate(out_files):
                download_output_image(base_url, finfo, raw_dir / f"f_{idx:04d}.png")
            frames_generated_count = len(out_files)

        tp0 = time.perf_counter()
        host_model = _host_birefnet_model()
        common_args = [
            "--name", args.name,
            "--cell-size", str(args.cell_size),
            "--cols", str(args.cols),
            "--fps", str(args.fps),
            "--loop" if loop else "--no-loop",
            "--pingpong" if pingpong else "--no-pingpong",
            "--target-frames", str(args.target_frames),
            "--anchor", args.anchor,
            "--cutout", args.cutout,
            "--pad-margin", str(args.pad_margin),
            "--pixel-art", str(args.pixel_art),
            "--pixel-colors", str(args.pixel_colors),
            "--clean-stray-islands", str(getattr(args, "clean_stray_islands", "auto")),
        ]
        if _host_has_onnxruntime() and (host_model.is_file() or args.cutout != "birefnet"):
            cmd = [
                sys.executable,
                str(STUDIO_ROOT / "studio_runtime" / "pack_spritesheet.py"),
                str(raw_dir), str(packed_dir),
                "--model", str(host_model),
                *common_args,
            ]
        elif os.environ.get("STUDIO_NATIVE", "1") != "0":
            raise RuntimeError(f"Native animation packing requires onnxruntime and, for BiRefNet, {host_model}")
        else:
            free_comfy_memory(base_url, unload_models=True)
            c_raw = f"/workspace/ComfyUI/output/_anim_stage/{token}/raw"
            c_packed = f"/workspace/ComfyUI/output/_anim_stage/{token}/packed"
            cmd = [
                "docker", "exec", CONTAINER_NAME,
                "python3", "/workspace/studio_runtime/pack_spritesheet.py",
                c_raw, c_packed,
                *common_args,
            ]
        subprocess.run(cmd, check=True)
        pack_s = time.perf_counter() - tp0

        exported = {}
        for suffix in ("_sheet.png", "_preview.gif", "_frames_board.png", "_animation.json"):
            src_f = packed_dir / f"{args.name}{suffix}"
            dst_f = args.out / f"{args.name}{suffix}"
            shutil.copy2(src_f, dst_f)
            exported[suffix.lstrip("_")] = str(dst_f)
        uncleaned_src = packed_dir / f"{args.name}_sheet_uncleaned.png"
        if uncleaned_src.is_file():
            uncleaned_dst = args.out / f"{args.name}_sheet_uncleaned.png"
            shutil.copy2(uncleaned_src, uncleaned_dst)
            exported["sheet_uncleaned.png"] = str(uncleaned_dst)

        synced_summary: dict | None = None
        if synced_audio_stage is not None and synced_audio_meta is not None:
            inferred_out_root = args.out.parent.parent if args.out.parent.name == "jobs" else (STUDIO_ROOT / "output")
            eff_src_fps = (
                collected_src_fps
                if collected_src_fps is not None
                else (explicit_src_fps if explicit_src_fps is not None else (adapter_meta or {}).get("source_fps"))
            )
            synced_summary = video_workflow_adapters.attach_synced_audio_to_animation(
                src_wav_path=synced_audio_stage,
                audio_meta=synced_audio_meta,
                job_out_dir=args.out,
                anim_name=args.name,
                prompt_text=args.prompt,
                fps=float(args.fps),
                loop=loop,
                frame_count=args.target_frames,
                backend_name=vid_backend,
                output_root=inferred_out_root,
                source_fps=eff_src_fps,
                raw_frame_count=frames_generated_count,
                source_frame_timestamps_s=collected_pts,
                source_duration_s=collected_src_dur,
            )
            exported["synced_audio"] = synced_summary["synced_audio_file"]
            exported["timeline"] = synced_summary["timeline_path"]

        if args.keep_raw_frames:
            raw_out = args.out / f"{args.name}_raw_frames"
            if raw_out.exists():
                shutil.rmtree(raw_out)
            shutil.copytree(raw_dir, raw_out)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)

    engine_name = f"wan2.2_14b_{anim_mode}" if vid_backend == "wan2.2" else f"{vid_backend}_{anim_mode}"
    meta = {
        "engine": engine_name,
        "video_backend": vid_backend,
        "anim_mode": anim_mode,
        "seed": seed,
        "frames_generated": frames_generated_count,
        "target_frames": args.target_frames,
        "loop": loop,
        "pingpong": pingpong,
        "anchor": args.anchor,
        "width": args.width,
        "height": args.height,
        "steps": steps,
        "cfg": cfg,
        "shift": shift,
        "no_lightning": no_lightning,
        "easycache": float(args.easycache),
        "clip_device": clip_device,
        "gen_s": round(gen_s, 2),
        "pack_s": round(pack_s, 2),
        "total_s": round(gen_s + pack_s, 2),
        "vram_before_mb": vram_before,
        "vram_after_mb": vram_after,
        "prompt": args.prompt,
        "negative": args.negative,
        "adapter_meta": adapter_meta,
        "synced_audio": synced_summary,
        "outputs": exported,
    }
    meta_path = args.out / f"{args.name}_anim_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Animate] {args.name} ({engine_name}): {frames_generated_count} raw -> {args.target_frames} packed | gen={gen_s:.2f}s pack={pack_s:.2f}s | GPU mem: {vram_after} MiB")
    return 0


def _resolve_manifest_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p)


def _upload_refs_for_item(base_url: str, refs_raw: list[Path], target_span: int) -> list[str]:
    uploaded: list[str] = []
    if not refs_raw:
        return uploaded
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, ref_path in enumerate(refs_raw, start=1):
            if not ref_path.is_file():
                raise FileNotFoundError(f"Reference image not found: {ref_path}")
            prep = prepare_reference_image(ref_path, target_size=target_span)
            stage_path = tmp_root / f"ref_{idx}_{uuid.uuid4().hex[:8]}.png"
            prep.save(stage_path, "PNG", compress_level=1)
            uploaded.append(upload_image(base_url, stage_path, stage_path.name))
    return uploaded


_IMAGE1_STYLE_CLAUSE_RE = re.compile(
    r"(?:Completely replace Image 1 with a brand-new subject\s*\(do NOT copy Image 1's subject[^)]*\);\s*"
    r"transfer ONLY the rendering medium, shading steps, lighting, brushwork, and color palette of Image 1"
    r"|Match the exact rendering medium, color palette, shading, lighting, and brushwork style of Image 1\s*"
    r"\(do NOT copy Image 1's subject[^)]*\))",
    flags=re.IGNORECASE,
)


def _strip_image1_style_clause(prompt: str) -> str:
    """Remove Image 1 style-transfer clauses before running concept-mode clone recovery."""
    cleaned = _IMAGE1_STYLE_CLAUSE_RE.sub("", str(prompt or ""))
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    return cleaned.strip(" ,")


def _compute_style_clone_metrics(
    cutout_path: Path,
    ref_path: Path,
    *,
    iou_threshold: float = 0.78,
    rgb_threshold: float = 0.80,
) -> dict[str, Any]:
    """Compare alpha mask IoU and RGB similarity to detect copied reference silhouettes."""
    with Image.open(cutout_path) as im_a, Image.open(ref_path) as im_b:
        a = np.asarray(im_a.convert("RGBA").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32)
        b = np.asarray(im_b.convert("RGBA").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32)
    ma = a[..., 3] > 128
    mb = b[..., 3] > 128
    union_mask = np.logical_or(ma, mb)
    inter = int(np.logical_and(ma, mb).sum())
    union = int(union_mask.sum())
    if union <= 0:
        return {"mask_iou": 0.0, "union_rgb_sim": 0.0, "cloned": False}
    iou = float(inter) / float(union)
    rgb_sim = float(1.0 - np.abs(a[union_mask, :3] - b[union_mask, :3]).mean() / 255.0)
    return {
        "mask_iou": round(iou, 4),
        "union_rgb_sim": round(rgb_sim, 4),
        "cloned": bool((iou >= 0.75) or (iou >= iou_threshold and rgb_sim >= rgb_threshold)),
    }


def _apply_cutout_palette_lock(cp: Path, palette_lock_ops: dict | None) -> None:
    if not isinstance(palette_lock_ops, dict) or not cp.is_file():
        return
    pal = palette_lock_ops.get("palette") or []
    strength = float(palette_lock_ops.get("strength") or 0.0)
    if strength <= 0.0 or len(pal) < 2:
        return
    rt_dir = str(STUDIO_ROOT / "studio_runtime")
    if rt_dir not in sys.path:
        sys.path.insert(0, rt_dir)
    import style_guide as _style_guide  # noqa: PLC0415

    with Image.open(cp) as im:
        locked = _style_guide.apply_palette_lock(
            im,
            list(pal),
            strength,
            dither=bool(palette_lock_ops.get("dither", False)),
        )
    locked.save(cp, "PNG")


def _apply_cutout_outline(cp: Path, outline_ops: dict | None) -> None:
    if not isinstance(outline_ops, dict) or not cp.is_file():
        return
    opx = int(outline_ops.get("outline_px") or 0)
    if opx <= 0:
        return
    rt_dir = str(STUDIO_ROOT / "studio_runtime")
    if rt_dir not in sys.path:
        sys.path.insert(0, rt_dir)
    import refinement as _refinement  # noqa: PLC0415

    with Image.open(cp) as im:
        arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    out_arr = _refinement._apply_outline_rgba(
        arr,
        opx,
        str(outline_ops.get("outline_mode") or "outer"),
        str(outline_ops.get("outline_color") or "#141820"),
    )
    Image.fromarray(out_arr, "RGBA").save(cp, "PNG")


def pixelize_full_bleed_image(
    raw_path: Path,
    out_path: Path,
    *,
    pixel_art_grid: int,
    pixel_colors: int = 32,
    palette_lock_ops: dict | None = None,
) -> dict:
    """Quantize a full-bleed cutout='none' image onto an aspect-preserving native pixel grid."""
    grid_max = max(16, min(640, int(pixel_art_grid)))
    n_colors = max(4, min(256, int(pixel_colors or 32)))
    from studio_runtime import pixel_editor as _pe  # noqa: PLC0415

    with Image.open(raw_path) as im:
        rgba = im.convert("RGBA")
        orig_w, orig_h = rgba.size
    if orig_w >= orig_h:
        gw = grid_max
        gh = max(16, int(round(grid_max * (orig_h / float(max(1, orig_w))))))
    else:
        gh = grid_max
        gw = max(16, int(round(grid_max * (orig_w / float(max(1, orig_h))))))

    down = _pe.downsample_pixel_art_native(rgba, gw, gh, alpha_cutoff=0)
    _, q_list = _pe.quantize_oklab_kcentroid(down, n_colors=n_colors, alpha_cutoff=0)
    quant_im = q_list[0].convert("RGBA")
    if (
        isinstance(palette_lock_ops, dict)
        and float(palette_lock_ops.get("strength") or 0.0) > 0.0
        and len(palette_lock_ops.get("palette") or []) >= 2
    ):
        from studio_runtime import style_guide as _sg  # noqa: PLC0415

        quant_im = _sg.apply_palette_lock_to_image(
            quant_im,
            list(palette_lock_ops.get("palette") or []),
            strength=float(palette_lock_ops.get("strength") or 0.0),
            dither=False,
        )
    if quant_im.size != (orig_w, orig_h):
        quant_im = quant_im.resize((orig_w, orig_h), Image.Resampling.NEAREST)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quant_im.convert("RGB").save(out_path, "PNG")
    return {"grid_w": gw, "grid_h": gh, "colors": n_colors}


def _run_cutout_entry(
    cutout: str,
    rp: Path,
    cp: Path,
    es: int,
    pm: int,
    pa: int,
    pc: int,
    base_url: str,
    session,
    outline_ops: dict | None = None,
    palette_lock_ops: dict | None = None,
    anchor: str = "center",
) -> dict:
    has_outline = isinstance(outline_ops, dict) and int(outline_ops.get("outline_px") or 0) > 0
    has_plock = (
        isinstance(palette_lock_ops, dict)
        and float(palette_lock_ops.get("strength") or 0.0) > 0.0
        and len(palette_lock_ops.get("palette") or []) >= 2
    )
    effective_pc = max(4, int(pc) - (1 if has_outline else 0)) if int(pa or 0) > 0 else int(pc)

    def _apply_post_ops() -> None:
        if int(pa or 0) > 0 and (has_plock or has_outline) and cp.is_file():
            with Image.open(cp) as _cim:
                native_im = _cim.convert("RGBA")
                if native_im.size != (pa, pa):
                    native_im = native_im.resize((pa, pa), Image.Resampling.NEAREST)
            native_im.save(cp, "PNG")
            if has_plock and palette_lock_ops is not None:
                pl_native = {**palette_lock_ops, "dither": False}
                _apply_cutout_palette_lock(cp, pl_native)
                rt_dir = str(STUDIO_ROOT / "studio_runtime")
                if rt_dir not in sys.path:
                    sys.path.insert(0, rt_dir)
                import pixel_editor as _pe  # noqa: PLC0415

                with Image.open(cp) as _pim:
                    p_rgba = _pim.convert("RGBA")
                    p_arr = np.asarray(p_rgba, dtype=np.uint8)
                fg_m = p_arr[:, :, 3] > 20
                if fg_m.any():
                    packed = (
                        (p_arr[:, :, 0].astype(np.uint32) << 16)
                        | (p_arr[:, :, 1].astype(np.uint32) << 8)
                        | p_arr[:, :, 2].astype(np.uint32)
                    )
                    if int(np.unique(packed[fg_m]).size) > effective_pc:
                        _, q_list = _pe.quantize_oklab_kcentroid(p_rgba, n_colors=effective_pc, alpha_cutoff=128)
                        q_list[0].save(cp, "PNG")
            if has_outline and outline_ops is not None:
                native_opx = max(1, int(round(int(outline_ops.get("outline_px") or 1) * pa / max(1, es))))
                _apply_cutout_outline(cp, {**outline_ops, "outline_px": native_opx})
            if es != pa:
                with Image.open(cp) as _upim:
                    _upim.convert("RGBA").resize((es, es), Image.Resampling.NEAREST).save(cp, "PNG")
        else:
            _apply_cutout_palette_lock(cp, palette_lock_ops)
            _apply_cutout_outline(cp, outline_ops)

    if cutout == "birefnet":
        import inspect  # noqa: PLC0415

        info: dict = {}
        try:
            sig_params = inspect.signature(run_birefnet_cutout).parameters
            accepts_anchor = "anchor" in sig_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            )
        except Exception:
            accepts_anchor = False
        if accepts_anchor:
            run_birefnet_cutout(rp, cp, es, pm, pa, effective_pc, base_url=base_url, session=session, meta_out=info, anchor=anchor)
        else:
            run_birefnet_cutout(rp, cp, es, pm, pa, effective_pc, base_url=base_url, session=session, meta_out=info)
        _apply_post_ops()
        return info
    cutout_black_flood(rp, cp, es, pm)
    _apply_post_ops()
    return {}


_TURNAROUND_SYMMETRY_ROLES = frozenset({
    "front",
    "back",
    "dir_n",
    "dir_s",
    "dir_ne",
    "dir_nw",
    "dir_se",
    "dir_sw",
})


def _is_near_duplicate_pose(delta: dict | None, role: str | None) -> bool:
    """Detect zero-pose-change edit clones; allow symmetric turnarounds only when RGB MAD is high."""
    if delta is None:
        return False
    r = str(role or "").strip().lower()
    if r in {"idle", "hero"}:
        return False
    iou = float(delta.get("canvas_mask_iou") or 0.0)
    mad = float(delta.get("canvas_rgb_mad") or 0.0)
    if r in _TURNAROUND_SYMMETRY_ROLES and mad >= 32.0:
        return False
    if r and r not in _TURNAROUND_SYMMETRY_ROLES and iou >= 0.80:
        return True
    return iou >= 0.85 or (iou > 0.75 and mad < 32.0)


def _pal_hist512(png_path: Path):
    """Compute 8x8x8 quantized RGB histogram over foreground alpha > 24."""
    import numpy as _np  # noqa: PLC0415
    from PIL import Image as _PilImg  # noqa: PLC0415

    with _PilImg.open(png_path) as pim:
        pa = _np.asarray(pim.convert("RGBA"), dtype=_np.uint8)
    pm = pa[:, :, 3] > 24
    if int(pm.sum()) < 16:
        return None
    pts_p = pa[:, :, :3][pm]
    pb = (
        ((pts_p[:, 0].astype(_np.int32) >> 5) << 6)
        | ((pts_p[:, 1].astype(_np.int32) >> 5) << 3)
        | (pts_p[:, 2].astype(_np.int32) >> 5)
    )
    hc = _np.bincount(pb, minlength=512).astype(_np.float64)
    s_hc = float(hc.sum())
    return hc / s_hc if s_hc > 0 else None


def _palette_similarity_pair(cand_path: Path, ref_path: Path) -> float | None:
    import numpy as _np  # noqa: PLC0415

    try:
        ha = _pal_hist512(cand_path)
        hb = _pal_hist512(ref_path)
        if ha is None or hb is None:
            return None
        return round(float(_np.minimum(ha, hb).sum()), 4)
    except Exception:
        return None


def _accent_retention_pair(cand_path: Path, ref_path: Path) -> float | None:
    try:
        qa_mod = _import_runtime_module("asset_qa")
        with Image.open(cand_path) as pim:
            return qa_mod.compute_accent_retention(pim.convert("RGBA"), ref_path)
    except Exception:
        return None


def _bbox_aspect_from_cutout(png_path: Path) -> float | None:
    import numpy as _np  # noqa: PLC0415
    from PIL import Image as _PilImg  # noqa: PLC0415

    try:
        with _PilImg.open(png_path) as pim:
            arr = _np.asarray(pim.convert("RGBA"), dtype=_np.uint8)
        fg = arr[:, :, 3] > 24
        ys, xs = _np.where(fg)
        if not len(ys):
            return None
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        return round(bw / max(1, bh), 3)
    except Exception:
        return None


def _prepare_batch_image_item(
    raw_item: dict,
    defaults: dict,
    manifest_dir: Path,
    idx: int,
    profile_cache: dict[Path, dict],
    group_name: str,
    *,
    controlnet_patch: str | None = None,
) -> tuple[dict, dict, bool]:
    """Resolve effective settings, prompts, pose guide refs, and output paths for one still/fusion item."""
    merged = {**defaults, **raw_item}
    prof: dict = {}
    prof_val = merged.get("profile")
    if prof_val:
        prof_path = _resolve_manifest_path(prof_val, manifest_dir)
        if prof_path not in profile_cache:
            profile_cache[prof_path] = json.loads(prof_path.read_text(encoding="utf-8"))
        prof = profile_cache[prof_path]

    mode = merged.get("mode") or prof.get("mode") or ("style" if group_name == "fusions" else "concept")
    quant = merged.get("quant") or prof.get("quant") or "q6"
    clip_device = str(merged.get("clipDevice") or prof.get("clipDevice") or "default")
    no_lightning = bool(merged["noLightning"]) if "noLightning" in merged and merged["noLightning"] is not None else bool(prof.get("noLightning", False))
    easycache = float(merged["easyCache"]) if "easyCache" in merged and merged["easyCache"] is not None else float(prof.get("easyCache", 0.0))
    compile_backend = str(merged.get("compile") or prof.get("torchCompile") or "none")
    default_steps = 4 if mode == "fast" else int(prof.get("steps", 24 if no_lightning else 8))
    steps = int(merged["steps"]) if merged.get("steps") is not None else default_steps
    cfg = float(merged["cfg"]) if merged.get("cfg") is not None else float(prof.get("cfg", 3.5 if no_lightning else 1.0))
    width = int(merged.get("width") or prof.get("width", 1024))
    height = int(merged.get("height") or prof.get("height", 1024))
    cutout = _normalize_cutout_mode(merged.get("cutout") or prof.get("cutout") or "birefnet")
    if laptop_models.active():
        mode, quant, steps, cfg = "fast", laptop_models.klein_variant(), 4, 1.0
        width, height = laptop_models.image_size(int(merged.get("width") or prof.get("width", 512)),
                                               int(merged.get("height") or prof.get("height", 512)))
        if cutout == "birefnet" and not _host_birefnet_model().is_file():
            cutout = "black_flood"
        controlnet_patch = None
    export_size = int(merged["exportSize"]) if merged.get("exportSize") is not None else int(prof.get("exportSize", 512))
    pad_margin = int(merged["padMargin"]) if merged.get("padMargin") is not None else int(prof.get("padMargin", 16))
    if merged.get("pixelArt") is not None:
        pixel_art = int(merged["pixelArt"])
    elif merged.get("pixelArtGrid") is not None:
        pixel_art = int(merged["pixelArtGrid"])
    else:
        pixel_art = int(prof.get("pixelArtGrid", 0))
    pixel_colors = int(merged["pixelColors"]) if merged.get("pixelColors") is not None else int(prof.get("pixelColors", 48))
    item_anchor = _infer_cutout_anchor(prof, merged, prof_val or "")

    name = str(merged["name"])
    seed = int(merged.get("seed", 42))
    out_dir = _resolve_manifest_path(merged["out"], manifest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}_{mode}_{quant}_s{seed}"
    raw_path = out_dir / f"{prefix}.png"
    suffix = f"rgba_{export_size}" if pixel_art <= 0 else f"pixel{pixel_art}_{export_size}"
    cutout_path = (out_dir / f"{prefix}_{suffix}.png") if cutout != "none" else None
    target_done = cutout_path if cutout_path is not None else raw_path
    already_exists = bool(target_done.is_file() and raw_path.is_file())

    style_prefix = prof.get("stylePrefix", "")
    raw_prompt_flag = bool(merged.get("rawPrompt", False))
    prompt_body = str(merged["prompt"])
    full_prompt = f"{style_prefix} {prompt_body}".strip() if style_prefix and not raw_prompt_flag else prompt_body
    if laptop_models.active() and cutout == "black_flood":
        full_prompt += ". Keep the complete silhouette against a uniform pure black background."
    negative_prompt = str(merged["negative"]) if merged.get("negative") is not None else str(prof.get("negativePrompt", ""))
    refs_raw = [_resolve_manifest_path(merged[k], manifest_dir) for k in ("ref1", "ref2", "ref3") if merged.get(k)]
    hero_ref = _resolve_manifest_path(merged["heroRef"], manifest_dir) if merged.get("heroRef") else (refs_raw[0] if refs_raw else None)
    pose_role = str(merged.get("poseRole") or "").strip()

    pose_guide_path = _resolve_manifest_path(merged["poseGuide"], manifest_dir) if merged.get("poseGuide") else None
    control_image_path: Path | None = None
    active_controlnet_patch: str | None = None
    if pose_guide_path is not None and pose_guide_path.is_file():
        pc_mod = _import_runtime_module("pose_control")
        # Base Qwen-Image-2512 DiffSynth ControlNet patches do not match Qwen-Image-Edit-2511's edit latent
        # space (causing color desaturation and pose lock to image1). Only attach to Edit-2511 if an
        # Edit-specific patch is installed or STUDIO_QWEN_EDIT_CONTROLNET=1 is explicitly opted in.
        patch_is_edit_compat = bool(
            controlnet_patch
            and (
                "edit" in controlnet_patch.lower()
                or os.environ.get("STUDIO_QWEN_EDIT_CONTROLNET", "").strip().lower() in ("1", "true", "yes")
            )
        )
        if patch_is_edit_compat:
            active_controlnet_patch = controlnet_patch
            custom_joints_raw = merged.get("customPoseJoints") or merged.get("custom_pose_joints")
            custom_joints_512 = pc_mod.normalize_custom_pose_joints(custom_joints_raw) if isinstance(custom_joints_raw, dict) and custom_joints_raw else None
            if custom_joints_512 is not None or (pose_role and pose_role.lower() in pc_mod.SUPPORTED_POSE_TEMPLATES):
                role_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(pose_role or "custom_pose").lower()).strip("_-") or "custom_pose"
                if "depth" in controlnet_patch.lower():
                    ctrl_path = out_dir / f"_depth_pose_{role_tag}.png"
                    if custom_joints_512 is not None or not ctrl_path.is_file():
                        pc_mod.render_monochrome_depth_mannequin(
                            pose_role or "idle_stance",
                            ctrl_path,
                            width=width,
                            height=height,
                            bg_rgb=(0, 0, 0),
                            joints_512=custom_joints_512,
                        )
                else:
                    ctrl_path = out_dir / f"_openpose_{role_tag}.png"
                    if custom_joints_512 is not None or not ctrl_path.is_file():
                        pc_mod.render_openpose_skeleton(
                            pose_role or "idle_stance",
                            ctrl_path,
                            width=width,
                            height=height,
                            joints_512=custom_joints_512,
                        )
                control_image_path = ctrl_path
            else:
                control_image_path = pose_guide_path
        elif pose_guide_path not in refs_raw and len(refs_raw) < 3:
            # Soft-reference image2 mode on Qwen-Image-Edit-2511: auto-generated mannequins are ONLY injected
            # for horizontal rotation poses (ko_knockdown) on HUMANOID characters or explicit user-uploaded guides.
            # Auto-generated upright mannequins AND any humanoid mannequin on quadrupeds/beasts cause Qwen-Edit
            # to replace the subject with the wooden dummy silhouette instead of keeping the creature/hero intact.
            is_non_human_pose = bool(merged.get("nonHumanoid")) or _is_non_humanoid_creature(full_prompt, negative_prompt)
            is_auto_upright_guide = bool(
                pose_guide_path.name.startswith("_pose_guide_")
                and (pose_role.lower() != "ko_knockdown" or is_non_human_pose)
            )
            if not is_auto_upright_guide:
                refs_raw.append(pose_guide_path)
                guide_tag = f"image{len(refs_raw)}"
                full_prompt = (
                    f"{full_prompt}, match ONLY the body posture and limb placement of {guide_tag}; "
                    f"NEVER paint the gray mannequin, blank dummy, or smooth round head from {guide_tag} — "
                    "preserve 100% of the hero character's helmet, bulk, armor, clothing, palette, and glowing details from image1, "
                    "zero stick-figure lines, grid lines, or guide artifacts"
                )
            pg_neg = pc_mod.ANTI_STICK_GUIDE_NEGATIVE
            if pg_neg not in negative_prompt.lower():
                negative_prompt = f"{negative_prompt}, {pg_neg}".strip(", ") if negative_prompt else pg_neg

    item_rec = {
        "name": name,
        "status": "generated",
        "mode": mode,
        "quant": quant,
        "clip_device": clip_device,
        "seed": seed,
        "gen_s": 0.0,
        "cutout_s": 0.0,
        "total_s": 0.0,
        "vram_before_mb": None,
        "vram_after_mb": None,
        "raw_png": str(raw_path),
        "cutout_png": str(cutout_path) if cutout_path else None,
    }
    prep_entry = {
        "idx": idx,
        "rec": item_rec,
        "name": name,
        "mode": mode,
        "quant": quant,
        "clip_device": clip_device,
        "no_lightning": no_lightning,
        "easycache": easycache,
        "compile_backend": compile_backend,
        "steps": steps,
        "cfg": cfg,
        "width": width,
        "height": height,
        "cutout": cutout,
        "export_size": export_size,
        "pad_margin": pad_margin,
        "pixel_art": pixel_art,
        "pixel_colors": pixel_colors,
        "anchor": item_anchor,
        "seed": seed,
        "batch_slot": max(0, int(merged.get("batchSlot") if merged.get("batchSlot") is not None else (merged.get("batch_slot") or 0))),
        "prefix": prefix,
        "raw_path": raw_path,
        "cutout_path": cutout_path,
        "full_prompt": full_prompt,
        "negative_prompt": negative_prompt,
        "refs_raw": refs_raw,
        "hero_ref": hero_ref,
        "pose_role": pose_role,
        "pose_guide": pose_guide_path,
        "controlnet_patch": active_controlnet_patch,
        "control_image_path": control_image_path,
        "control_strength": float(merged.get("controlStrength", 0.85)),
        "canonical_pose_scale": bool(merged.get("canonicalPoseScale", False)),
        "outline_ops": merged.get("outlineOps") if isinstance(merged.get("outlineOps"), dict) else None,
        "palette_lock_ops": merged.get("paletteLockOps") if isinstance(merged.get("paletteLockOps"), dict) else None,
        "style_lora": merged.get("styleLora") if isinstance(merged.get("styleLora"), dict) else None,
        "denoise": float(merged["denoise"]) if merged.get("denoise") is not None else None,
    }
    return item_rec, prep_entry, already_exists


def _normalize_pose_kit_scale(
    pose_paths: dict[str, Path],
    *,
    ref_path: Path | None = None,
    export_size: int = 512,
    pad_margin: int = 16,
    anchor: str = "bottom-center",
    pixel_crisp: bool = False,
) -> dict[str, float]:
    """Normalize pose-kit cutouts onto one consistent character torso height without clipping wide strikes."""
    if not pose_paths:
        return {}
    dir_mod = _import_runtime_module("directional_character")
    bcut = _import_runtime_module("birefnet_cutout")
    csz = max(64, int(export_size))
    pm = max(2, int(pad_margin))
    max_span = float(max(16, csz - pm * 2))

    loaded: dict[str, tuple[Image.Image, dict]] = {}
    for role, ppath in pose_paths.items():
        if not Path(ppath).is_file():
            continue
        with Image.open(ppath) as im:
            rgba = im.convert("RGBA")
        box = dir_mod.measure_core_body_box(rgba)
        if box["crop_w"] > 0 and box["crop_h"] > 0 and box["core_h"] > 0:
            loaded[role] = (rgba, box)
    if not loaded:
        return {}

    ref_box: dict | None = None
    if ref_path is not None and Path(ref_path).is_file():
        with Image.open(ref_path) as rf:
            r_rgba = rf.convert("RGBA")
        cand = dir_mod.measure_core_body_box(r_rgba)
        if cand["core_h"] > 0:
            ref_box = cand
    if ref_box is None:
        pref_role = next((r for r in ("idle_stance", "front", "guard_block", "punch_strike") if r in loaded), next(iter(loaded)))
        ref_box = loaded[pref_role][1]

    ref_core_h = float(ref_box["core_h"])
    achievable: list[float] = [ref_core_h]
    for role, (_, m) in loaded.items():
        is_ko = ("ko" in role.lower()) or (m["crop_w"] > m["crop_h"] * 1.45)
        if is_ko:
            continue
        cap = min(
            max_span * float(m["core_h"]) / float(max(1, m["crop_w"])),
            max_span * float(m["core_h"]) / float(max(1, m["crop_h"])),
        )
        achievable.append(cap)
    target_core_h = max(24.0, min(max_span * 0.96, min(achievable)))

    applied_scales: dict[str, float] = {}
    for role, (im, m) in loaded.items():
        bbox = im.getchannel("A").getbbox()
        if not bbox:
            continue
        crop = im.crop(bbox)
        cw, ch = crop.size
        c_arr = np.asarray(crop, dtype=np.uint8)
        is_ko_pose = ("ko" in role.lower()) or (
            str(role or "").strip().lower()
            not in {
                "idle",
                "idle_stance",
                "guard_block",
                "punch_strike",
                "kick_strike",
                "hurt_pose",
                "attack_pose",
                "special_windup",
                "monster_roar",
                "front",
                "back",
            }
            and cw > ch * 1.45
        )
        if is_ko_pose:
            target_ko_w = min(max_span * 0.94, target_core_h * 1.18)
            want_sc = target_ko_w / float(max(1, cw))
        else:
            want_sc = target_core_h / float(max(1, m["core_h"]))
        max_fit = min(max_span / float(max(1, cw)), max_span / float(max(1, ch)))
        sc = min(want_sc, max_fit)
        nw = max(1, int(round(cw * sc)))
        nh = max(1, int(round(ch * sc)))
        if pixel_crisp:
            resized = crop.resize((nw, nh), Image.Resampling.NEAREST)
        else:
            rs_rgb, rs_a = bcut.resize_premultiplied_rgba(c_arr[:, :, :3], c_arr[:, :, 3], (nw, nh))
            resized = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")
        canvas = Image.new("RGBA", (csz, csz), (0, 0, 0, 0))
        ox = (csz - nw) // 2
        oy = (csz - pm - nh) if anchor == "bottom-center" else ((csz - nh) // 2)
        oy = max(0, min(csz - nh, oy))
        canvas.alpha_composite(resized, (ox, oy))
        canvas.save(pose_paths[role], "PNG")
        applied_scales[role] = round(sc, 4)
    return applied_scales


def _should_accept_fusion_reroll(
    *,
    role_low: str,
    old_clipped: bool,
    old_edges_n: int,
    new_clipped: bool,
    new_edges_n: int,
    old_delta: dict | None,
    new_delta: dict | None,
    old_pal_sim: float | None,
    new_pal_sim: float | None,
    old_ko_ar: float | None,
    new_ko_ar: float | None,
    old_accent_ret: float | None = None,
    new_accent_ret: float | None = None,
) -> bool:
    """Decide whether a fusion reroll genuinely improves pose/KO/clipping/identity without collapsing dynamic poses toward idle."""
    old_near_dup = _is_near_duplicate_pose(old_delta, role_low)
    new_near_dup = _is_near_duplicate_pose(new_delta, role_low)
    dynamic_role = role_low not in {"", "idle", "hero", "idle_stance"}
    old_iou = float((old_delta or {}).get("canvas_mask_iou") or 0.0)
    new_iou = float((new_delta or {}).get("canvas_mask_iou") or 0.0)
    old_mad = float((old_delta or {}).get("canvas_rgb_mad") or 0.0)
    new_mad = float((new_delta or {}).get("canvas_rgb_mad") or 0.0)

    old_bad_identity = bool(
        (old_pal_sim is not None and old_pal_sim < 0.45)
        or (old_accent_ret is not None and old_accent_ret < 0.25)
    )
    pose_regressed = bool(not old_near_dup and new_near_dup)
    # Note: skinny mannequin-copy outputs have artificially low IoU vs bulky heroes; allow IoU rise when
    # recovering hero identity/accent as long as the new pose is genuinely distinct (not near-duplicate).
    iou_regressed = bool(
        dynamic_role
        and not old_bad_identity
        and old_delta is not None
        and new_delta is not None
        and new_iou > old_iou + 0.05
    )
    ko_regressed = bool(
        role_low == "ko_knockdown"
        and old_ko_ar is not None
        and new_ko_ar is not None
        and old_ko_ar >= 1.05
        and new_ko_ar < 1.05
    )
    clip_regressed = bool(not old_clipped and new_clipped)
    if clip_regressed or pose_regressed or ko_regressed:
        return False

    pal_ok = (new_pal_sim is None) or (new_pal_sim >= 0.42)
    better_clip = bool(old_clipped and (not new_clipped or new_edges_n < old_edges_n) and not iou_regressed)
    better_pal = bool(
        not new_clipped
        and not iou_regressed
        and old_pal_sim is not None
        and old_pal_sim < 0.45
        and new_pal_sim is not None
        and new_pal_sim > old_pal_sim + 0.08
    )
    better_accent = bool(
        not new_clipped
        and not iou_regressed
        and old_accent_ret is not None
        and old_accent_ret < 0.25
        and new_accent_ret is not None
        and (new_accent_ret >= 0.30 or new_accent_ret > old_accent_ret + 0.15)
        and (new_pal_sim is None or old_pal_sim is None or new_pal_sim >= old_pal_sim - 0.03)
    )
    better_ko = bool(
        not new_clipped
        and pal_ok
        and old_ko_ar is not None
        and old_ko_ar < 1.05
        and new_ko_ar is not None
        and (new_ko_ar >= 1.05 or new_ko_ar > old_ko_ar + 0.15)
    )
    better_pose = bool(
        not new_clipped
        and pal_ok
        and old_delta is not None
        and new_delta is not None
        and new_iou <= old_iou + 0.02
        and (new_iou < old_iou - 0.04 or (not new_near_dup and new_mad > old_mad + 1.5))
    )
    return bool(better_clip or better_pose or better_pal or better_accent or better_ko)


def _batch_run_image_group(
    group_name: str,
    items: list[dict],
    defaults: dict,
    manifest_dir: Path,
    base_url: str,
    skip_existing: bool,
    async_cutout: bool,
    profile_cache: dict[Path, dict],
    two_phase_cond: bool = True,
    batch_size: int = 2,
    auto_reroll: int = 1,
    can_batch_cond: bool = False,
) -> dict:
    """Run Phase A (TE cache) -> Phase B (micro-batched UNET) -> Phase C (CUDA BiRefNet) -> Phase D (auto-reroll)."""
    t_group0 = time.perf_counter()
    results: list[dict] = []
    if not items:
        return {"items": results, "wall_s": 0.0, "phase_encode_s": 0.0, "provider": None, "reroll_count": 0}

    use_two_phase = bool(two_phase_cond and can_batch_cond)
    eff_batch = max(1, int(batch_size))
    qwen_cn_patch = _discover_qwen_controlnet_patch(base_url) if not laptop_models.active() and any(
        raw_item.get("poseGuide") or defaults.get("poseGuide") for raw_item in items
    ) else None
    prepared: list[dict] = []

    for idx, raw_item in enumerate(items, start=1):
        item_rec, prep_entry, already_exists = _prepare_batch_image_item(
            raw_item, defaults, manifest_dir, idx, profile_cache, group_name, controlnet_patch=qwen_cn_patch
        )
        if skip_existing and already_exists:
            print(f"[Batch:{group_name} {idx}/{len(items)}] SKIP {item_rec['name']} (exists)")
            results.append({"name": item_rec["name"], "status": "skipped", "seed": item_rec["seed"], "gen_s": 0.0, "cutout_s": 0.0, "total_s": 0.0})
            continue
        results.append(item_rec)
        prepared.append(prep_entry)

    if not prepared:
        return {"items": results, "wall_s": round(time.perf_counter() - t_group0, 2), "phase_encode_s": 0.0, "provider": None, "reroll_count": 0}

    concept_items = [p for p in prepared if p["mode"] == "concept" and use_two_phase]
    edit_items = [p for p in prepared if p["mode"] in ("style", "variant") and use_two_phase]
    direct_items = [p for p in prepared if not (use_two_phase and p["mode"] in ("concept", "style", "variant"))]
    pending_cutouts: list[dict] = []
    async_cutout_futures: list[tuple[dict, Future]] = []
    async_pool: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cutout") if async_cutout else None
    async_sess_holder: list[Any] = [None]
    can_overlap_biref = False
    if async_cutout:
        try:
            can_overlap_biref = bool(_host_has_onnxruntime() and _host_birefnet_model().is_file() and not _should_unload_for_birefnet(base_url))
        except Exception:
            can_overlap_biref = False
    phase_encode_s = 0.0
    provider_used: str | None = None
    reroll_count = 0

    def _enqueue_or_defer_cutout(it: dict) -> None:
        if it["cutout"] == "none" or it["cutout_path"] is None:
            pa = int(it.get("pixel_art") or 0)
            if pa > 0 and it.get("raw_path") is not None and Path(it["raw_path"]).is_file():
                pinfo = pixelize_full_bleed_image(
                    Path(it["raw_path"]),
                    Path(it["raw_path"]),
                    pixel_art_grid=pa,
                    pixel_colors=int(it.get("pixel_colors") or 32),
                    palette_lock_ops=it.get("palette_lock_ops"),
                )
                print(
                    f"[PixelGrid:fullbleed] {Path(it['raw_path']).name} -> "
                    f"{pinfo['grid_w']}x{pinfo['grid_h']} ({pinfo['colors']} colors)"
                )
            return
        if async_pool is None:
            pending_cutouts.append(it)
            return
        is_biref = it["cutout"] == "birefnet"
        if is_biref and not can_overlap_biref:
            pending_cutouts.append(it)
            return

        def _bg_cut(item: dict = it) -> tuple[dict, float, str | None]:
            tc0 = time.perf_counter()
            sess_local = None
            prov_local = None
            if item["cutout"] == "birefnet":
                if async_sess_holder[0] is None:
                    async_sess_holder[0] = create_persistent_birefnet_session()
                sess_local = async_sess_holder[0]
                prov_local = _session_provider_name(sess_local)
            info = _run_cutout_entry(
                item["cutout"],
                item["raw_path"],
                item["cutout_path"],
                item["export_size"],
                item["pad_margin"],
                item["pixel_art"],
                item["pixel_colors"],
                base_url,
                sess_local,
                outline_ops=item.get("outline_ops"),
                palette_lock_ops=item.get("palette_lock_ops"),
                anchor=item.get("anchor", "center"),
            )
            return info, round(time.perf_counter() - tc0, 2), prov_local

        async_cutout_futures.append((it, async_pool.submit(_bg_cut)))

    cond_token = uuid.uuid4().hex[:10]
    cond_rel_dir = f"_cond_cache/{cond_token}"
    cond_host_dir = STUDIO_ROOT / "output" / "_cond_cache" / cond_token
    cond_map: dict[tuple[str, str], str] = {}
    edit_cond_map: dict[tuple[str, tuple[str, ...], str], str] = {}
    ref_upload_cache: dict[tuple[tuple[str, ...], int], list[str]] = {}

    try:
        if concept_items:
            prompt_reqs: list[tuple[str, str]] = []
            for it in concept_items:
                prompt_reqs.append((it["clip_device"], it["full_prompt"]))
                prompt_reqs.append((it["clip_device"], it["negative_prompt"]))
            cond_map, enc_s = _pre_encode_unique_prompts(
                base_url,
                "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "qwen_image",
                prompt_reqs,
                cond_rel_dir,
                "q",
            )
            phase_encode_s += enc_s
            print(f"[Batch:{group_name}:Encode] {len(cond_map)} unique prompts cached in {enc_s:.2f}s")

        if edit_items:
            edit_reqs: list[tuple[str, tuple[str, ...], str]] = []
            for it in edit_items:
                if it["refs_raw"]:
                    ref_key = (tuple(str(r) for r in it["refs_raw"]), max(it["width"], it["height"]))
                    if ref_key not in ref_upload_cache:
                        ref_upload_cache[ref_key] = _upload_refs_for_item(base_url, it["refs_raw"], ref_key[1])
                    uploaded_refs = ref_upload_cache[ref_key]
                else:
                    uploaded_refs = []
                it["uploaded_refs"] = uploaded_refs
                ref_sig = tuple(uploaded_refs)
                edit_reqs.append((it["clip_device"], ref_sig, it["full_prompt"]))
                edit_reqs.append((it["clip_device"], (), it["negative_prompt"]))
            edit_cond_map, edit_enc_s = _pre_encode_unique_edit_prompts(
                base_url,
                edit_reqs,
                cond_rel_dir,
                "e",
            )
            phase_encode_s += edit_enc_s
            print(f"[Batch:{group_name}:EncodeEdit] {len(edit_cond_map)} unique edit prompts cached in {edit_enc_s:.2f}s")

        if concept_items or edit_items:
            free_comfy_memory(base_url, unload_models=True)

        if concept_items:
            # Group concept items by identical sampler configuration before micro-batching
            buckets: dict[tuple, list[dict]] = {}
            for it in concept_items:
                sl = it.get("style_lora")
                sl_sig = (str(sl.get("name")), round(float(sl.get("strength", 0.75)), 3)) if (isinstance(sl, dict) and sl.get("name")) else None
                sig = (
                    it["quant"],
                    it["no_lightning"],
                    it["steps"],
                    it["cfg"],
                    it["width"],
                    it["height"],
                    it["easycache"],
                    it["compile_backend"],
                    sl_sig,
                )
                buckets.setdefault(sig, []).append(it)

            for sig, bucket in buckets.items():
                quant, no_lightning, steps, cfg, width, height, easycache, compile_backend, _sl_sig = sig
                # Preserve exact per-slot latent noise reproduction for items requesting a specific batch_slot
                chunks: list[list[dict]] = []
                cur_chunk: list[dict] = []
                for it in bucket:
                    if int(it.get("batch_slot") or 0) > 0:
                        if cur_chunk:
                            chunks.append(cur_chunk)
                            cur_chunk = []
                        chunks.append([it])
                    else:
                        cur_chunk.append(it)
                        if len(cur_chunk) >= eff_batch:
                            chunks.append(cur_chunk)
                            cur_chunk = []
                if cur_chunk:
                    chunks.append(cur_chunk)

                for chunk in chunks:
                    bsz = len(chunk)
                    req_slot = int(chunk[0].get("batch_slot") or 0) if bsz == 1 else 0
                    batch_seed = int(chunk[0]["seed"])
                    pos_rels = [cond_map[(it["clip_device"], it["full_prompt"])] for it in chunk]
                    neg_rels = [cond_map[(it["clip_device"], it["negative_prompt"])] for it in chunk]
                    chunk_prefix = chunk[0]["prefix"] if bsz == 1 else f"{chunk[0]['prefix']}_b{bsz}"
                    graph = build_concept_from_cond_prompt(
                        pos_rels, neg_rels, batch_seed, steps, width, height, chunk_prefix,
                        cfg=cfg, no_lightning=no_lightning, quant=quant,
                        easycache=easycache, compile_backend=compile_backend, batch_size=bsz,
                        style_lora=chunk[0].get("style_lora"),
                        batch_slot=req_slot,
                    )
                    vram_before = query_gpu_mem_used_mb()
                    t0 = time.perf_counter()
                    resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
                    entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=900)
                    chunk_s = time.perf_counter() - t0
                    vram_after = query_gpu_mem_used_mb()

                    out_files = []
                    for node_out in entry.get("outputs", {}).values():
                        out_files.extend(node_out.get("images", []))
                    if len(out_files) < bsz:
                        raise RuntimeError(f"Expected {bsz} images for micro-batch {chunk_prefix}, got {len(out_files)}")

                    per_s = round(chunk_s / bsz, 2)
                    for slot, it in enumerate(chunk):
                        download_output_image(base_url, out_files[slot], it["raw_path"])
                        eff_slot = req_slot if bsz == 1 else slot
                        rec = it["rec"]
                        rec["gen_s"] = per_s
                        rec["chunk_gen_s"] = round(chunk_s, 2)
                        rec["batch_seed"] = batch_seed
                        rec["batch_size"] = bsz
                        rec["batch_slot"] = eff_slot
                        rec["total_s"] = per_s
                        rec["vram_before_mb"] = vram_before
                        rec["vram_after_mb"] = vram_after
                        _enqueue_or_defer_cutout(it)
                    names_str = ", ".join(it["name"] for it in chunk)
                    print(f"[Batch:{group_name} b={bsz}] {names_str} | chunk={chunk_s:.2f}s ({per_s:.2f}s/ea) | GPU mem: {vram_after} MiB")

        def _upload_control_image(it: dict) -> str | None:
            cpath = it.get("control_image_path")
            if not cpath or not Path(cpath).is_file():
                return None
            return upload_image(base_url, Path(cpath), f"ctrl_{uuid.uuid4().hex[:8]}_{Path(cpath).name}")

        def _build_direct_graph(it: dict, seed_val: int, prefix_val: str, uploaded_refs: list[str]) -> dict:
            mode = it["mode"]
            if mode == "concept":
                return build_concept_prompt(
                    it["full_prompt"], it["negative_prompt"], seed_val, it["steps"], it["width"], it["height"], prefix_val,
                    cfg=it["cfg"], no_lightning=it["no_lightning"], quant=it["quant"], easycache=it["easycache"],
                    compile_backend=it["compile_backend"], clip_device=it["clip_device"],
                    style_lora=it.get("style_lora"),
                    batch_slot=int(it.get("batch_slot") or 0),
                )
            ctrl_img = _upload_control_image(it) if it.get("controlnet_patch") else None
            if mode == "style":
                return build_edit_2511_prompt(
                    uploaded_refs, it["full_prompt"], it["negative_prompt"], seed_val, it["quant"], it["steps"], False,
                    it["width"], it["height"], prefix_val, cfg=it["cfg"], no_lightning=it["no_lightning"],
                    easycache=it["easycache"], compile_backend=it["compile_backend"], clip_device=it["clip_device"],
                    style_lora=it.get("style_lora"), denoise=it.get("denoise"),
                    controlnet_patch=it.get("controlnet_patch"), control_image_name=ctrl_img,
                    control_strength=float(it.get("control_strength", 0.85)),
                )
            if mode == "variant":
                return build_edit_2511_prompt(
                    uploaded_refs, it["full_prompt"], it["negative_prompt"], seed_val, it["quant"], it["steps"], True,
                    it["width"], it["height"], prefix_val, cfg=it["cfg"], no_lightning=it["no_lightning"],
                    easycache=it["easycache"], compile_backend=it["compile_backend"], clip_device=it["clip_device"],
                    style_lora=it.get("style_lora"), denoise=it.get("denoise"),
                    controlnet_patch=it.get("controlnet_patch"), control_image_name=ctrl_img,
                    control_strength=float(it.get("control_strength", 0.85)),
                )
            return build_flux2_fast_prompt(uploaded_refs, it["full_prompt"], seed_val, it["steps"], it["width"], it["height"], prefix_val)

        def _execute_single_image_item(it: dict, graph: dict) -> None:
            vram_before = query_gpu_mem_used_mb()
            t0 = time.perf_counter()
            resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
            entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=900)
            gen_s = time.perf_counter() - t0
            vram_after = query_gpu_mem_used_mb()

            out_files = []
            for node_out in entry.get("outputs", {}).values():
                out_files.extend(node_out.get("images", []))
            if not out_files:
                raise RuntimeError(f"No images returned for batch {group_name} item {it['name']}")
            download_output_image(base_url, out_files[0], it["raw_path"])

            rec = it["rec"]
            rec["gen_s"] = round(gen_s, 2)
            rec["batch_size"] = 1
            rec["total_s"] = round(gen_s, 2)
            rec["vram_before_mb"] = vram_before
            rec["vram_after_mb"] = vram_after
            print(f"[Batch:{group_name} {it['idx']}/{len(items)}] {it['name']} | gen={gen_s:.2f}s | GPU mem: {vram_after} MiB")
            _enqueue_or_defer_cutout(it)

        if edit_items:
            release_persistent_birefnet_session()
            if concept_items:
                free_comfy_memory(base_url, unload_models=True)
            for it in edit_items:
                uploaded_refs = it["uploaded_refs"]
                ref_sig = tuple(uploaded_refs)
                pos_rel = edit_cond_map[(it["clip_device"], ref_sig, it["full_prompt"])]
                neg_rel = edit_cond_map.get((it["clip_device"], (), it["negative_prompt"])) or edit_cond_map[(it["clip_device"], ref_sig, it["negative_prompt"])]
                ctrl_img = _upload_control_image(it) if it.get("controlnet_patch") else None
                graph = build_edit_2511_from_cond_prompt(
                    pos_rel,
                    neg_rel,
                    uploaded_refs,
                    it["seed"],
                    it["quant"],
                    it["steps"],
                    it["mode"] == "variant",
                    it["width"],
                    it["height"],
                    it["prefix"],
                    cfg=it["cfg"],
                    no_lightning=it["no_lightning"],
                    easycache=it["easycache"],
                    compile_backend=it["compile_backend"],
                    style_lora=it.get("style_lora"),
                    denoise=it.get("denoise"),
                    controlnet_patch=it.get("controlnet_patch"),
                    control_image_name=ctrl_img,
                    control_strength=float(it.get("control_strength", 0.85)),
                )
                _execute_single_image_item(it, graph)

        if direct_items:
            release_persistent_birefnet_session()
        for it in direct_items:
            mode = it["mode"]
            ref_key = (tuple(str(r) for r in it["refs_raw"]), max(it["width"], it["height"]))
            if it["refs_raw"] and mode != "concept":
                if ref_key not in ref_upload_cache:
                    ref_upload_cache[ref_key] = _upload_refs_for_item(base_url, it["refs_raw"], ref_key[1])
                uploaded_refs = ref_upload_cache[ref_key]
            else:
                uploaded_refs = []
            graph = _build_direct_graph(it, it["seed"], it["prefix"], uploaded_refs)
            _execute_single_image_item(it, graph)

        pose_cut_items: list[dict] = list(pending_cutouts)
        if async_cutout_futures:
            try:
                for it, fut in async_cutout_futures:
                    info, cut_s, prov_local = fut.result()
                    if prov_local and not provider_used:
                        provider_used = prov_local
                    rec = it["rec"]
                    rec["cutout_s"] = cut_s
                    rec["total_s"] = round(rec["gen_s"] + cut_s, 2)
                    if info:
                        rec["foreground_pct"] = info.get("foreground_pct")
                        rec["clipped_edges"] = info.get("clipped_edges", [])
                        rec["edge_clipped"] = bool(info.get("edge_clipped", False))
                    pose_cut_items.append(it)
                    print(f"[Batch:{group_name} async-cut] {it['name']} | cut={cut_s:.2f}s tot={rec['total_s']:.2f}s")
            finally:
                if async_sess_holder and async_sess_holder[0] is not None:
                    sess_ref = async_sess_holder[0]
                    async_sess_holder[0] = None
                    del sess_ref
                    gc.collect()

        if pending_cutouts:
            needs_birefnet = any(it["cutout"] == "birefnet" for it in pending_cutouts)
            free_comfy_memory(base_url, unload_models=bool(needs_birefnet and _should_unload_for_birefnet(base_url)))
            sess = create_persistent_birefnet_session() if needs_birefnet else None
            provider_used = _session_provider_name(sess) if needs_birefnet else provider_used
            try:
                for it in pending_cutouts:
                    tc0 = time.perf_counter()
                    info = _run_cutout_entry(
                        it["cutout"], it["raw_path"], it["cutout_path"],
                        it["export_size"], it["pad_margin"], it["pixel_art"], it["pixel_colors"],
                        base_url, sess, outline_ops=it.get("outline_ops"), palette_lock_ops=it.get("palette_lock_ops"),
                        anchor=it.get("anchor", "center"),
                    )
                    cut_s = round(time.perf_counter() - tc0, 2)
                    rec = it["rec"]
                    rec["cutout_s"] = cut_s
                    rec["total_s"] = round(rec["gen_s"] + cut_s, 2)
                    if info:
                        rec["foreground_pct"] = info.get("foreground_pct")
                        rec["clipped_edges"] = info.get("clipped_edges", [])
                        rec["edge_clipped"] = bool(info.get("edge_clipped", False))
                    print(f"[Batch:{group_name} cut] {it['name']} | cut={cut_s:.2f}s tot={rec['total_s']:.2f}s")
            finally:
                if sess is not None:
                    del sess
                    gc.collect()

        if pose_cut_items:
            pose_scale_items = [
                it for it in pose_cut_items
                if it.get("canonical_pose_scale") and it.get("cutout_path") is not None and Path(it["cutout_path"]).is_file()
            ]
            if len(pose_scale_items) >= 2:
                pose_map = {str(it.get("pose_role") or it["name"]): Path(it["cutout_path"]) for it in pose_scale_items}
                ref_it = pose_scale_items[0]
                ref_cand = pose_map.get("idle_stance") or pose_map.get("front") or ref_it.get("hero_ref")
                _normalize_pose_kit_scale(
                    pose_map,
                    ref_path=Path(ref_cand) if ref_cand else None,
                    export_size=int(ref_it["export_size"]),
                    pad_margin=int(ref_it["pad_margin"]),
                    anchor=str(ref_it.get("anchor") or "bottom-center"),
                    pixel_crisp=bool(int(ref_it.get("pixel_art") or 0) > 0),
                )

        # Phase C.5: Style-Reference Clone Guard — detect copied ref1 silhouettes and recover via concept fallback
        clone_recovery_items: list[dict[str, Any]] = []
        for it in (*edit_items, *direct_items):
            if (
                it["mode"] == "style"
                and it["refs_raw"]
                and it.get("cutout_path") is not None
                and it["cutout_path"].is_file()
                and it["refs_raw"][0].is_file()
            ):
                clone_info = _compute_style_clone_metrics(it["cutout_path"], it["refs_raw"][0])
                rec = it["rec"]
                rec["style_ref_mask_iou"] = clone_info["mask_iou"]
                rec["style_ref_rgb_sim"] = clone_info["union_rgb_sim"]
                rec["style_clone_detected"] = clone_info["cloned"]
                if clone_info["cloned"]:
                    print(
                        f"[Batch:{group_name} clone-guard] {it['name']} cloned ref1 "
                        f"(iou={clone_info['mask_iou']}, rgb_sim={clone_info['union_rgb_sim']}) -> recovering via concept fallback"
                    )
                    release_persistent_birefnet_session()
                    fallback_prompt = _strip_image1_style_clause(it["full_prompt"])
                    fallback_seed = int(it["seed"]) + 777
                    graph = build_concept_prompt(
                        fallback_prompt,
                        it["negative_prompt"],
                        fallback_seed,
                        it["steps"],
                        it["width"],
                        it["height"],
                        f"{it['prefix']}_cgfb",
                        cfg=it["cfg"],
                        no_lightning=it["no_lightning"],
                        quant="nvfp4",
                        easycache=it["easycache"],
                        compile_backend=it["compile_backend"],
                        clip_device=it["clip_device"],
                        style_lora=it.get("style_lora"),
                    )
                    tcg0 = time.perf_counter()
                    resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
                    entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=900)
                    cg_gen_s = time.perf_counter() - tcg0
                    out_files = []
                    for node_out in entry.get("outputs", {}).values():
                        out_files.extend(node_out.get("images", []))
                    if out_files:
                        download_output_image(base_url, out_files[0], it["raw_path"])
                        clone_recovery_items.append((it, cg_gen_s, fallback_seed))

        if clone_recovery_items:
            needs_cg_biref = any(it["cutout"] == "birefnet" for it, _, _ in clone_recovery_items)
            free_comfy_memory(base_url, unload_models=bool(needs_cg_biref and _should_unload_for_birefnet(base_url)))
            sess_cg = create_persistent_birefnet_session() if needs_cg_biref else None
            try:
                for it, cg_gen_s, fallback_seed in clone_recovery_items:
                    tc0 = time.perf_counter()
                    info = _run_cutout_entry(
                        it["cutout"],
                        it["raw_path"],
                        it["cutout_path"],
                        it["export_size"],
                        it["pad_margin"],
                        it["pixel_art"],
                        it["pixel_colors"],
                        base_url,
                        sess_cg,
                        outline_ops=it.get("outline_ops"),
                        palette_lock_ops=it.get("palette_lock_ops"),
                        anchor=it.get("anchor", "center"),
                    )
                    cg_cut_s = time.perf_counter() - tc0
                    after_info = _compute_style_clone_metrics(it["cutout_path"], it["refs_raw"][0])
                    rec = it["rec"]
                    rec["style_ref_mask_iou_after"] = after_info["mask_iou"]
                    rec["style_ref_rgb_sim_after"] = after_info["union_rgb_sim"]
                    rec["style_clone_recovered"] = True
                    rec["effective_mode"] = "concept_fallback"
                    rec["seed"] = fallback_seed
                    rec["gen_s"] = round(float(rec.get("gen_s", 0.0)) + cg_gen_s, 2)
                    rec["cutout_s"] = round(float(rec.get("cutout_s", 0.0)) + cg_cut_s, 2)
                    rec["total_s"] = round(rec["gen_s"] + rec["cutout_s"], 2)
                    if info:
                        rec["foreground_pct"] = info.get("foreground_pct")
                        rec["clipped_edges"] = info.get("clipped_edges", [])
                        rec["edge_clipped"] = bool(info.get("edge_clipped", False))
                    print(
                        f"[Batch:{group_name} clone-guard] {it['name']} recovered "
                        f"(after iou={after_info['mask_iou']}, rgb_sim={after_info['union_rgb_sim']})"
                    )
            finally:
                if sess_cg is not None:
                    del sess_cg
                    gc.collect()

        def _needs_cut_reroll(rec: dict) -> bool:
            fg = rec.get("foreground_pct")
            return bool(rec.get("edge_clipped") or (fg is not None and float(fg) < 4.0))

        def _rename_path_for_seed(path: Path | None, old_seed: int, new_seed: int) -> Path | None:
            if path is None:
                return None
            old_tok = f"_s{old_seed}_"
            new_tok = f"_s{new_seed}_"
            if old_tok in path.name:
                return path.with_name(path.name.replace(old_tok, new_tok, 1))
            old_end = f"_s{old_seed}{path.suffix}"
            new_end = f"_s{new_seed}{path.suffix}"
            if path.name.endswith(old_end):
                return path.with_name(path.name[:-len(old_end)] + new_end)
            return path

        def _apply_reroll_files(it: dict, rec: dict, tmp_raw: Path, tmp_cut: Path, new_seed: int) -> None:
            prev_seed = int(rec.get("seed", it["seed"]))
            old_raw = it["raw_path"]
            old_cut = it["cutout_path"]
            dst_raw = _rename_path_for_seed(old_raw, prev_seed, new_seed) or old_raw
            dst_cut = _rename_path_for_seed(old_cut, prev_seed, new_seed) or old_cut
            shutil.move(str(tmp_raw), str(dst_raw))
            shutil.move(str(tmp_cut), str(dst_cut))
            if old_raw != dst_raw:
                old_raw.unlink(missing_ok=True)
            if old_cut and old_cut != dst_cut:
                old_cut.unlink(missing_ok=True)
            it["raw_path"] = dst_raw
            it["cutout_path"] = dst_cut
            rec["raw_png"] = str(dst_raw)
            rec["cutout_png"] = str(dst_cut) if dst_cut else None

        # Phase D: Automatic edge-clip & tiny-subject recovery for concept and non-fusion edit items
        if auto_reroll > 0 and concept_items and cond_map:
            candidates = [it for it in concept_items if _needs_cut_reroll(it["rec"]) and it["cutout"] == "birefnet"]
            for attempt in range(1, auto_reroll + 1):
                if not candidates:
                    break
                release_persistent_birefnet_session()
                staged_rerolls: list[tuple[dict, int, Path, Path, float]] = []
                for it in candidates:
                    new_seed = int(it["seed"]) + attempt * 1009
                    pos_rel = cond_map[(it["clip_device"], it["full_prompt"])]
                    neg_rel = cond_map[(it["clip_device"], it["negative_prompt"])]
                    rr_prefix = f"{it['prefix']}_reroll{attempt}"
                    graph = build_concept_from_cond_prompt(
                        [pos_rel], [neg_rel], new_seed, it["steps"], it["width"], it["height"], rr_prefix,
                        cfg=it["cfg"], no_lightning=it["no_lightning"], quant=it["quant"],
                        easycache=it["easycache"], compile_backend=it["compile_backend"], batch_size=1,
                        style_lora=it.get("style_lora"),
                    )
                    t0 = time.perf_counter()
                    resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
                    entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=900)
                    rr_gen_s = time.perf_counter() - t0

                    out_files = []
                    for node_out in entry.get("outputs", {}).values():
                        out_files.extend(node_out.get("images", []))
                    if not out_files:
                        continue
                    tmp_raw = it["raw_path"].with_name(f"{it['raw_path'].stem}_rr{attempt}.png")
                    tmp_cut = it["cutout_path"].with_name(f"{it['cutout_path'].stem}_rr{attempt}.png")
                    download_output_image(base_url, out_files[0], tmp_raw)
                    staged_rerolls.append((it, new_seed, tmp_raw, tmp_cut, rr_gen_s))

                if not staged_rerolls:
                    break
                free_comfy_memory(base_url, unload_models=_should_unload_for_birefnet(base_url))
                sess_rr = create_persistent_birefnet_session()
                next_candidates: list[dict] = []
                try:
                    for it, new_seed, tmp_raw, tmp_cut, rr_gen_s in staged_rerolls:
                        tc0 = time.perf_counter()
                        cand_info = _run_cutout_entry(
                            it["cutout"], tmp_raw, tmp_cut,
                            it["export_size"], it["pad_margin"], it["pixel_art"], it["pixel_colors"],
                            base_url, sess_rr, outline_ops=it.get("outline_ops"), palette_lock_ops=it.get("palette_lock_ops"),
                            anchor=it.get("anchor", "center"),
                        )
                        rr_cut_s = time.perf_counter() - tc0
                        rec = it["rec"]
                        old_edges = rec.get("clipped_edges", [])
                        new_edges = cand_info.get("clipped_edges", []) if cand_info else []
                        old_fg = float(rec.get("foreground_pct") or 0.0)
                        new_fg = float(cand_info.get("foreground_pct") or 0.0) if cand_info else 0.0
                        improved_fg = old_fg < 4.0 and new_fg >= 4.0 and not cand_info.get("edge_clipped", False)
                        improved_clip = rec.get("edge_clipped") and (not cand_info.get("edge_clipped", False) or len(new_edges) < len(old_edges)) and new_fg >= 4.0
                        if improved_clip or improved_fg:
                            _apply_reroll_files(it, rec, tmp_raw, tmp_cut, new_seed)
                            if "orig_seed" not in rec:
                                rec["orig_seed"] = rec["seed"]
                            rec["seed"] = new_seed
                            rec["rerolled"] = True
                            rec["reroll_attempts"] = attempt
                            rec["reroll_extra_s"] = round(rec.get("reroll_extra_s", 0.0) + rr_gen_s + rr_cut_s, 2)
                            rec["foreground_pct"] = cand_info.get("foreground_pct")
                            rec["clipped_edges"] = new_edges
                            rec["edge_clipped"] = bool(cand_info.get("edge_clipped", False))
                            reroll_count += 1
                            print(f"[AutoReroll {attempt}/{auto_reroll}] {it['name']} seed {rec['orig_seed']} -> {new_seed} | clipped={new_edges}")
                        else:
                            tmp_raw.unlink(missing_ok=True)
                            tmp_cut.unlink(missing_ok=True)
                        if _needs_cut_reroll(rec):
                            next_candidates.append(it)
                finally:
                    if sess_rr is not None:
                        del sess_rr
                        gc.collect()
                candidates = next_candidates

        if auto_reroll > 0 and group_name != "fusions" and edit_items and edit_cond_map:
            edit_candidates = [it for it in edit_items if _needs_cut_reroll(it["rec"]) and it["cutout"] == "birefnet"]
            for attempt in range(1, auto_reroll + 1):
                if not edit_candidates:
                    break
                release_persistent_birefnet_session()
                staged_er: list[tuple[dict, int, Path, Path, float]] = []
                for it in edit_candidates:
                    new_seed = int(it["seed"]) + attempt * 1009
                    uploaded_refs = it.get("uploaded_refs") or []
                    ref_sig = tuple(uploaded_refs)
                    pos_rel = edit_cond_map.get((it["clip_device"], ref_sig, it["full_prompt"]))
                    neg_rel = edit_cond_map.get((it["clip_device"], (), it["negative_prompt"])) or edit_cond_map.get((it["clip_device"], ref_sig, it["negative_prompt"]))
                    if not (pos_rel and neg_rel):
                        continue
                    rr_prefix = f"{it['prefix']}_reroll{attempt}"
                    graph = build_edit_2511_from_cond_prompt(
                        pos_rel, neg_rel, uploaded_refs, new_seed, it["quant"], it["steps"],
                        it["mode"] == "variant", it["width"], it["height"], rr_prefix,
                        cfg=it["cfg"], no_lightning=it["no_lightning"], easycache=it["easycache"],
                        compile_backend=it["compile_backend"], style_lora=it.get("style_lora"), denoise=it.get("denoise"),
                    )
                    t0 = time.perf_counter()
                    resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
                    entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=900)
                    rr_gen_s = time.perf_counter() - t0
                    out_files = []
                    for node_out in entry.get("outputs", {}).values():
                        out_files.extend(node_out.get("images", []))
                    if not out_files:
                        continue
                    tmp_raw = it["raw_path"].with_name(f"{it['raw_path'].stem}_rr{attempt}.png")
                    tmp_cut = it["cutout_path"].with_name(f"{it['cutout_path'].stem}_rr{attempt}.png")
                    download_output_image(base_url, out_files[0], tmp_raw)
                    staged_er.append((it, new_seed, tmp_raw, tmp_cut, rr_gen_s))

                if not staged_er:
                    break
                free_comfy_memory(base_url, unload_models=_should_unload_for_birefnet(base_url))
                sess_er = create_persistent_birefnet_session()
                next_edit_cands: list[dict] = []
                try:
                    for it, new_seed, tmp_raw, tmp_cut, rr_gen_s in staged_er:
                        tc0 = time.perf_counter()
                        cand_info = _run_cutout_entry(
                            it["cutout"], tmp_raw, tmp_cut,
                            it["export_size"], it["pad_margin"], it["pixel_art"], it["pixel_colors"],
                            base_url, sess_er, outline_ops=it.get("outline_ops"), palette_lock_ops=it.get("palette_lock_ops"),
                            anchor=it.get("anchor", "center"),
                        )
                        rr_cut_s = time.perf_counter() - tc0
                        rec = it["rec"]
                        old_edges = rec.get("clipped_edges", [])
                        new_edges = cand_info.get("clipped_edges", []) if cand_info else []
                        old_fg = float(rec.get("foreground_pct") or 0.0)
                        new_fg = float(cand_info.get("foreground_pct") or 0.0) if cand_info else 0.0
                        improved_fg = old_fg < 4.0 and new_fg >= 4.0 and not cand_info.get("edge_clipped", False)
                        improved_clip = rec.get("edge_clipped") and (not cand_info.get("edge_clipped", False) or len(new_edges) < len(old_edges)) and new_fg >= 4.0
                        if improved_clip or improved_fg:
                            _apply_reroll_files(it, rec, tmp_raw, tmp_cut, new_seed)
                            if "orig_seed" not in rec:
                                rec["orig_seed"] = rec["seed"]
                            rec["seed"] = new_seed
                            rec["rerolled"] = True
                            rec["reroll_attempts"] = attempt
                            rec["reroll_extra_s"] = round(rec.get("reroll_extra_s", 0.0) + rr_gen_s + rr_cut_s, 2)
                            rec["foreground_pct"] = cand_info.get("foreground_pct")
                            rec["clipped_edges"] = new_edges
                            rec["edge_clipped"] = bool(cand_info.get("edge_clipped", False))
                            reroll_count += 1
                            print(f"[AutoReroll:Edit {attempt}/{auto_reroll}] {it['name']} seed {rec['orig_seed']} -> {new_seed} | clipped={new_edges}")
                        else:
                            tmp_raw.unlink(missing_ok=True)
                            tmp_cut.unlink(missing_ok=True)
                        if _needs_cut_reroll(rec):
                            next_edit_cands.append(it)
                finally:
                    if sess_er is not None:
                        del sess_er
                        gc.collect()
                edit_candidates = next_edit_cands

        # Phase D2: Automatic edge-clip & insufficient-pose-change recovery for fusion / character-kit items
        fusion_pool = [*edit_items, *direct_items]
        edit_item_ids = {id(x) for x in edit_items}
        if auto_reroll > 0 and group_name == "fusions" and fusion_pool:
            rt_dir = str(STUDIO_ROOT / "studio_runtime")
            if rt_dir not in sys.path:
                sys.path.insert(0, rt_dir)
            import character_identity as ci_mod  # noqa: PLC0415

            def _fusion_needs_reroll(it: dict) -> tuple[bool, dict | None]:
                rec = it["rec"]
                cpath = it.get("cutout_path")
                if it["cutout"] != "birefnet" or not cpath or not cpath.is_file():
                    return False, None
                delta = None
                h_ref = it.get("hero_ref")
                pal_sim = None
                accent_ret = None
                if h_ref and Path(h_ref).is_file():
                    delta = ci_mod.compute_pose_change_vs_ref(cpath, Path(h_ref))
                    rec["pose_delta"] = delta
                    pal_sim = _palette_similarity_pair(cpath, Path(h_ref))
                    if pal_sim is not None:
                        rec["palette_similarity"] = pal_sim
                    accent_ret = _accent_retention_pair(cpath, Path(h_ref))
                    if accent_ret is not None:
                        rec["accent_retention"] = accent_ret
                role_low = str(it.get("pose_role") or "").strip().lower()
                ko_ar = _bbox_aspect_from_cutout(cpath) if role_low == "ko_knockdown" else None
                if ko_ar is not None:
                    rec["ko_aspect_ratio"] = ko_ar
                near_dup = _is_near_duplicate_pose(delta, it.get("pose_role"))
                bad_ko = ko_ar is not None and ko_ar < 1.05
                bad_pal = pal_sim is not None and pal_sim < 0.45
                bad_accent = accent_ret is not None and accent_ret < 0.25
                id_drift = None
                if h_ref and Path(h_ref).is_file():
                    qa_mod = _import_runtime_module("asset_qa")
                    id_drift = qa_mod.analyze_hero_identity_drift(cpath, Path(h_ref))
                    rec["identity_drift"] = id_drift
                bad_identity = bool(id_drift and id_drift.get("mannequin_or_species_drift"))
                rec["_mannequin_identity_drop"] = bool(
                    (bad_pal or bad_accent or bad_identity) and len(it.get("refs_raw") or []) >= 2
                )
                return bool(_needs_cut_reroll(rec) or near_dup or bad_ko or bad_pal or bad_accent or bad_identity), delta

            fus_candidates = []
            for it in fusion_pool:
                needs, _ = _fusion_needs_reroll(it)
                if needs:
                    fus_candidates.append(it)

            for attempt in range(1, auto_reroll + 1):
                if not fus_candidates:
                    break
                release_persistent_birefnet_session()
                staged_f: list[tuple[dict, int, Path, Path, float]] = []
                for it in fus_candidates:
                    new_seed = int(it["seed"]) + attempt * 1009
                    ref_key = (tuple(str(r) for r in it["refs_raw"]), max(it["width"], it["height"]))
                    uploaded_refs = it.get("uploaded_refs") if id(it) in edit_item_ids else ref_upload_cache.get(ref_key)
                    if uploaded_refs is None:
                        uploaded_refs = (
                            _upload_refs_for_item(base_url, it["refs_raw"], ref_key[1])
                            if it["refs_raw"] and it["mode"] != "concept"
                            else []
                        )
                    rr_prefix = f"{it['prefix']}_reroll{attempt}"
                    # If an upright pose dropped hero palette/accent due to copying the image2 mannequin,
                    # reroll directly with hero-only image1 (zero mannequin in image2) so identity locks 100%.
                    drop_guide = bool(it["rec"].get("_mannequin_identity_drop") and len(uploaded_refs) >= 2)
                    if drop_guide:
                        clean_it = dict(it)
                        clean_it["full_prompt"] = re.sub(
                            r",\s*match\s+(?:ONLY|exact)\s+the?\s*body posture.*?guide artifacts",
                            "",
                            str(it["full_prompt"]),
                            flags=re.IGNORECASE,
                        )
                        graph = _build_direct_graph(clean_it, new_seed, rr_prefix, uploaded_refs[:1])
                    else:
                        ref_sig = tuple(uploaded_refs)
                        pos_rel = edit_cond_map.get((it["clip_device"], ref_sig, it["full_prompt"])) if (id(it) in edit_item_ids and edit_cond_map) else None
                        neg_rel = (
                            edit_cond_map.get((it["clip_device"], (), it["negative_prompt"]))
                            or edit_cond_map.get((it["clip_device"], ref_sig, it["negative_prompt"]))
                        ) if (id(it) in edit_item_ids and edit_cond_map) else None
                        if pos_rel and neg_rel:
                            graph = build_edit_2511_from_cond_prompt(
                                pos_rel,
                                neg_rel,
                                uploaded_refs,
                                new_seed,
                                it["quant"],
                                it["steps"],
                                it["mode"] == "variant",
                                it["width"],
                                it["height"],
                                rr_prefix,
                                cfg=it["cfg"],
                                no_lightning=it["no_lightning"],
                                easycache=it["easycache"],
                                compile_backend=it["compile_backend"],
                                style_lora=it.get("style_lora"),
                                denoise=it.get("denoise"),
                            )
                        else:
                            graph = _build_direct_graph(it, new_seed, rr_prefix, uploaded_refs)
                    t0 = time.perf_counter()
                    resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
                    entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=900)
                    rr_gen_s = time.perf_counter() - t0
                    out_files = []
                    for node_out in entry.get("outputs", {}).values():
                        out_files.extend(node_out.get("images", []))
                    if not out_files:
                        continue
                    tmp_raw = it["raw_path"].with_name(f"{it['raw_path'].stem}_rr{attempt}.png")
                    tmp_cut = it["cutout_path"].with_name(f"{it['cutout_path'].stem}_rr{attempt}.png")
                    download_output_image(base_url, out_files[0], tmp_raw)
                    staged_f.append((it, new_seed, tmp_raw, tmp_cut, rr_gen_s))

                if not staged_f:
                    break
                free_comfy_memory(base_url, unload_models=_should_unload_for_birefnet(base_url))
                sess_fr = create_persistent_birefnet_session()
                next_fc: list[dict] = []
                try:
                    for it, new_seed, tmp_raw, tmp_cut, rr_gen_s in staged_f:
                        tc0 = time.perf_counter()
                        cand_info = _run_cutout_entry(
                            it["cutout"], tmp_raw, tmp_cut,
                            it["export_size"], it["pad_margin"], it["pixel_art"], it["pixel_colors"],
                            base_url, sess_fr, outline_ops=it.get("outline_ops"), palette_lock_ops=it.get("palette_lock_ops"),
                            anchor=it.get("anchor", "center"),
                        )
                        rr_cut_s = time.perf_counter() - tc0
                        rec = it["rec"]
                        old_edges = rec.get("clipped_edges", [])
                        new_edges = cand_info.get("clipped_edges", []) if cand_info else []
                        old_delta = rec.get("pose_delta")
                        new_delta = (
                            ci_mod.compute_pose_change_vs_ref(tmp_cut, Path(it["hero_ref"]))
                            if it.get("hero_ref") and Path(it["hero_ref"]).is_file()
                            else None
                        )
                        new_pal_sim = (
                            _palette_similarity_pair(tmp_cut, Path(it["hero_ref"]))
                            if it.get("hero_ref") and Path(it["hero_ref"]).is_file() and tmp_cut.is_file()
                            else None
                        )
                        new_accent_ret = (
                            _accent_retention_pair(tmp_cut, Path(it["hero_ref"]))
                            if it.get("hero_ref") and Path(it["hero_ref"]).is_file() and tmp_cut.is_file()
                            else None
                        )
                        old_pal_sim = rec.get("palette_similarity")
                        old_accent_ret = rec.get("accent_retention")
                        role_low = str(it.get("pose_role") or "").strip().lower()
                        new_ko_ar = _bbox_aspect_from_cutout(tmp_cut) if (role_low == "ko_knockdown" and tmp_cut.is_file()) else None
                        old_ko_ar = rec.get("ko_aspect_ratio")
                        if _should_accept_fusion_reroll(
                            role_low=role_low,
                            old_clipped=bool(rec.get("edge_clipped")),
                            old_edges_n=len(old_edges),
                            new_clipped=bool(cand_info.get("edge_clipped", False)),
                            new_edges_n=len(new_edges),
                            old_delta=old_delta,
                            new_delta=new_delta,
                            old_pal_sim=old_pal_sim,
                            new_pal_sim=new_pal_sim,
                            old_ko_ar=old_ko_ar,
                            new_ko_ar=new_ko_ar,
                            old_accent_ret=old_accent_ret,
                            new_accent_ret=new_accent_ret,
                        ):
                            _apply_reroll_files(it, rec, tmp_raw, tmp_cut, new_seed)
                            if "orig_seed" not in rec:
                                rec["orig_seed"] = rec["seed"]
                            rec["seed"] = new_seed
                            rec["rerolled"] = True
                            rec["reroll_attempts"] = attempt
                            rec["reroll_extra_s"] = round(rec.get("reroll_extra_s", 0.0) + rr_gen_s + rr_cut_s, 2)
                            rec["foreground_pct"] = cand_info.get("foreground_pct")
                            rec["clipped_edges"] = new_edges
                            rec["edge_clipped"] = bool(cand_info.get("edge_clipped", False))
                            if new_delta is not None:
                                rec["pose_delta"] = new_delta
                            if new_pal_sim is not None:
                                rec["palette_similarity"] = new_pal_sim
                            if new_accent_ret is not None:
                                rec["accent_retention"] = new_accent_ret
                            if new_ko_ar is not None:
                                rec["ko_aspect_ratio"] = new_ko_ar
                            reroll_count += 1
                            print(f"[AutoReroll {attempt}/{auto_reroll}] {it['name']} seed {rec['orig_seed']} -> {new_seed} | clipped={new_edges} | delta={new_delta}")
                        else:
                            tmp_raw.unlink(missing_ok=True)
                            tmp_cut.unlink(missing_ok=True)
                        still_needs, _ = _fusion_needs_reroll(it)
                        if still_needs:
                            next_fc.append(it)
                finally:
                    if sess_fr is not None:
                        del sess_fr
                        gc.collect()
                fus_candidates = next_fc
    finally:
        if async_pool is not None:
            async_pool.shutdown(wait=True)
        shutil.rmtree(cond_host_dir, ignore_errors=True)

    return {
        "items": results,
        "wall_s": round(time.perf_counter() - t_group0, 2),
        "phase_encode_s": round(phase_encode_s, 2),
        "provider": provider_used,
        "reroll_count": reroll_count,
    }


def build_chained_flf2v_segments(job: dict) -> list[dict]:
    """Expand a keyframe job into 2+ sequential forward FLF2V segments (`Start->K1->...->End`)."""
    raw_chain = list(job.get("keyframe_chain") or [])
    base_prompt = str(job.get("prompt") or "").strip()
    if raw_chain:
        stops: list[dict] = [{"path": Path(job["start_path"]), "prompt": ""}]
        for kf in raw_chain:
            stops.append({"path": Path(kf["path"]), "prompt": str(kf.get("prompt") or "").strip()})
        if bool(job.get("chain_return_to_start", False)) and stops[-1]["path"] != Path(job["start_path"]):
            stops.append({
                "path": Path(job["start_path"]),
                "prompt": "physical follow-through recoil settling smoothly back to resting combat stance",
            })
        n_segs = len(stops) - 1
        if n_segs < 1:
            raise ValueError("build_chained_flf2v_segments requires at least 1 segment")
        if job.get("segment_frames") is not None:
            raw_seg = int(job["segment_frames"])
        else:
            raw_seg = max(9, int(math.ceil(int(job.get("frames", 21)) / n_segs)) + 1)
        seg_frames = max(9, min(33, ((raw_seg - 1 + 2) // 4) * 4 + 1))
        segs: list[dict] = []
        base_seed = int(job.get("seed", 9101))
        for seg_idx in range(n_segs):
            beat_prompt = stops[seg_idx + 1]["prompt"]
            if base_prompt and beat_prompt:
                seg_prompt = f"{base_prompt}, {beat_prompt}"
            elif beat_prompt:
                seg_prompt = beat_prompt
            else:
                seg_prompt = f"{base_prompt}, smooth continuous keyframe transition segment {seg_idx + 1} of {n_segs}"
            segs.append({
                **job,
                "name": f"{job['name']}__seg{seg_idx + 1}",
                "phase": f"seg{seg_idx + 1}",
                "anim_mode": "flf2v",
                "start_path": stops[seg_idx]["path"],
                "end_path": stops[seg_idx + 1]["path"],
                "frames": seg_frames,
                "seed": base_seed + seg_idx * 7919,
                "prompt": seg_prompt,
            })
        return segs

    if job.get("end_path") is None:
        raise ValueError("build_chained_flf2v_segments requires end_path")
    if job.get("segment_frames") is not None:
        raw_seg = int(job["segment_frames"])
    else:
        raw_seg = max(13, int(job.get("frames", 21)) // 2 + 1)
    # Wan 4k+1 latent alignment helper (rounds up/nearest to 4n+1 >= 13)
    seg_frames = max(13, min(33, ((raw_seg - 1 + 2) // 4) * 4 + 1))
    seg1 = {
        **job,
        "name": f"{job['name']}__seg1",
        "phase": "strike",
        "anim_mode": "flf2v",
        "start_path": job["start_path"],
        "end_path": job["end_path"],
        "frames": seg_frames,
        "prompt": f"{base_prompt}, smooth anticipation into decisive peak strike impact pose",
    }
    seg2 = {
        **job,
        "name": f"{job['name']}__seg2",
        "phase": "recover",
        "anim_mode": "flf2v",
        "start_path": job["end_path"],
        "end_path": job["start_path"],
        "frames": seg_frames,
        "seed": int(job.get("seed", 9101)) + 7919,
        "prompt": f"{base_prompt}, physical follow-through recoil settling smoothly back to resting combat stance",
    }
    return [seg1, seg2]


def _batch_run_animations(
    items: list[dict],
    anim_defaults: dict,
    manifest_dir: Path,
    base_url: str,
    skip_existing: bool,
    two_phase_wan: bool,
    two_phase_cond: bool = True,
    can_batch_cond: bool = False,
    async_cutout: bool = False,
    project_id: str = "",
) -> dict:
    """Execute Wan 2.2 or pluggable ComfyUI video workflows (MiniMax H3 / LTX / Custom) -> CUDA/Flood Pack."""
    if not items:
        return {"items": [], "phase_encode_s": 0.0, "phase_high_s": 0.0, "phase_low_s": 0.0, "pack_s": 0.0, "wall_s": 0.0}

    t_wall0 = time.perf_counter()
    host_model = _host_birefnet_model()
    _, ps_mod = _load_runtime_modules()

    jobs: list[dict] = []
    results: list[dict] = []
    default_neg = "camera pan, camera zoom, camera rotation, camera shake, morphing anatomy, melting armor, background texture change, flicker, motion blur, distortion, extra limbs, cropped frame"

    try:
        unets_info = http_json(f"{base_url}/object_info/UNETLoader", timeout=3)
        avail_unets_raw = unets_info.get("UNETLoader", {}).get("input", {}).get("required", {}).get("unet_name", [[]])[0]
        avail_unets: set[str] | None = {str(n) for n in avail_unets_raw} if isinstance(avail_unets_raw, list) else None
    except Exception:
        avail_unets = None

    has_sage_node = _has_studio_sage_patch_node(base_url)

    for raw_item in items:
        merged = {**anim_defaults, **raw_item}
        name = str(merged["name"])
        out_dir = _resolve_manifest_path(merged["out"], manifest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if skip_existing and (out_dir / f"{name}_sheet.png").is_file() and (out_dir / f"{name}_animation.json").is_file():
            print(f"[Batch:animations] SKIP {name} (exists)")
            results.append({"name": name, "status": "skipped", "gen_s": 0.0, "pack_s": 0.0, "total_s": 0.0})
            continue

        start_path = _resolve_manifest_path(merged["start"], manifest_dir)
        end_path = _resolve_manifest_path(merged["end"], manifest_dir) if merged.get("end") else None
        if not start_path.is_file():
            raise FileNotFoundError(f"Animation start sprite missing: {start_path}")
        if end_path is not None and not end_path.is_file():
            raise FileNotFoundError(f"Animation end sprite missing: {end_path}")

        keyframe_chain: list[dict] = []
        for kf_entry in (merged.get("keyframeChain") or []):
            if not isinstance(kf_entry, dict) or not kf_entry.get("path"):
                continue
            kf_p = _resolve_manifest_path(str(kf_entry["path"]), manifest_dir)
            if not kf_p.is_file():
                raise FileNotFoundError(f"Animation chain keyframe missing: {kf_p}")
            keyframe_chain.append({"path": kf_p, "prompt": str(kf_entry.get("prompt") or "").strip()})

        anim_mode = str(merged.get("animMode", "auto"))
        if anim_mode == "auto":
            anim_mode = "flf2v" if (end_path is not None or keyframe_chain) else "i2v"
        overrides = any(merged.get(key) for key in ("customWorkflow", "custom_workflow", "videoWorkflowId",
                                                     "video_workflow_id", "workflowBindings", "workflow_bindings",
                                                     "videoModelOverrides", "video_model_overrides"))
        backend = video_workflow_adapters.normalize_video_backend(
            merged.get("videoBackend") or merged.get("video_backend") or ("custom_workflow" if overrides else "wan2.2"))
        motion = str(merged.get("motionControl") or merged.get("motion_control") or "auto").strip().lower()
        explicit_pose = merged.get("customPoseKeyframes") or merged.get("custom_pose_keyframes")
        backend = laptop_models.video_backend(backend,
                                              has_overrides=bool(overrides or explicit_pose or motion not in {"", "auto", "none", "off", "disabled"}),
                                              has_end_frames=bool(end_path or keyframe_chain or anim_mode == "flf2v"))
        loop = bool(merged["loop"]) if merged.get("loop") is not None else (end_path is None)
        pingpong = bool(merged["pingpong"]) if merged.get("pingpong") is not None else (anim_mode == "i2v" and loop)
        frames = int(merged.get("frames", merged.get("animFrames", 25)))
        target_frames = int(merged.get("targetFrames", 16))
        default_width, default_height = laptop_models.WAN_DEFAULT_SIZE if backend == laptop_models.WAN_BACKEND else (512, 512)
        width = int(merged.get("width", merged.get("animWidth", default_width)))
        height = int(merged.get("height", merged.get("animHeight", default_height)))
        if backend == laptop_models.WAN_BACKEND:
            width, height = laptop_models.wan_image_size(width, height)
        cutout = str(merged.get("cutout", "birefnet"))
        if backend == laptop_models.WAN_BACKEND and cutout == "birefnet" and not host_model.is_file():
            cutout = "black"
        default_bg_hex = "#000000" if backend == laptop_models.WAN_BACKEND and cutout == "black" else "#1B1E24"
        no_lightning = bool(merged["noLightning"]) if merged.get("noLightning") is not None else bool(merged.get("animNoLightning", False))
        steps = int(merged["steps"]) if merged.get("steps") is not None else (int(merged["animSteps"]) if merged.get("animSteps") is not None else (20 if no_lightning else 4))
        cfg = float(merged["cfg"]) if merged.get("cfg") is not None else (float(merged["animCfg"]) if merged.get("animCfg") is not None else (3.5 if no_lightning else 1.0))
        shift = float(merged["shift"]) if merged.get("shift") is not None else (float(merged["animShift"]) if merged.get("animShift") is not None else (8.0 if no_lightning else 5.0))
        easycache = float(merged["easyCache"]) if merged.get("easyCache") is not None else float(merged.get("animEasycache", 0.0))
        clip_device = str(merged.get("clipDevice") or merged.get("animClipDevice") or "default")
        wan_quant_req = str(merged.get("wanQuant") or merged.get("wan_quant") or os.environ.get("STUDIO_WAN_QUANT", "auto")).strip().lower()
        wan_hi_unet, wan_lo_unet, wan_quant_used = resolve_wan_unet_files(wan_quant_req, available_unets=avail_unets)
        compile_backend = str(merged.get("compileBackend") or merged.get("compile_backend") or os.environ.get("STUDIO_COMPILE_BACKEND", "none")).strip().lower()
        sage_req = str(merged.get("sageAttention") or merged.get("sage_attention") or os.environ.get("STUDIO_WAN_SAGE_ATTENTION", "auto")).strip().lower()
        sage_effective = sage_req if (has_sage_node and sage_req in ("auto", "on", "true", "cuda_fp16", "triton")) else "none"

        ref_frame_raw = merged.get("referenceFrame")
        ref_frame_path = _resolve_manifest_path(ref_frame_raw, manifest_dir) if ref_frame_raw else None
        raw_durs = merged.get("frameDurations")
        frame_durations = [float(x) for x in raw_durs] if isinstance(raw_durs, list) else None
        clip_vision_name = str(merged.get("clipVision") or "").strip() or _discover_wan_clip_vision_model()
        chained_flf2v = bool(merged.get("chainedFlf2v", False) and (end_path is not None or bool(keyframe_chain)))

        jobs.append({
            "name": name,
            "out_dir": out_dir,
            "start_path": start_path,
            "end_path": end_path,
            "keyframe_chain": keyframe_chain,
            "chain_return_to_start": bool(merged.get("chainReturnToStart", False)),
            "segment_frames": int(merged["segmentFrames"]) if merged.get("segmentFrames") is not None else None,
            "anim_mode": "flf2v" if chained_flf2v else anim_mode,
            "loop": loop,
            "pingpong": pingpong,
            "frames": frames,
            "target_frames": target_frames,
            "width": width,
            "height": height,
            "fps": int(merged.get("fps", 12)),
            "cell_size": int(merged.get("cellSize", 256)),
            "cols": int(merged.get("cols", 4)),
            "anchor": str(merged.get("anchor", "bottom-center")),
            "cutout": cutout,
            "pad_margin": int(merged.get("padMargin", 12)),
            "pixel_art": int(merged.get("pixelArt", 0)),
            "pixel_colors": int(merged.get("pixelColors", 48)),
            "bg_rgb": parse_hex_rgb(str(merged.get("bgHex", default_bg_hex))),
            "seed": int(merged.get("seed", 9101)),
            "prompt": str(merged["prompt"]),
            "negative": str(merged.get("negative") or default_neg),
            "no_lightning": no_lightning,
            "steps": steps,
            "cfg": cfg,
            "shift": shift,
            "easycache": easycache,
            "clip_device": clip_device,
            "wan_quant": wan_quant_used,
            "wan_hi_unet": wan_hi_unet,
            "wan_lo_unet": wan_lo_unet,
            "compile_backend": compile_backend,
            "sage_attention": sage_effective,
            "clip_vision_name": clip_vision_name,
            "keep_raw_frames": bool(merged.get("keepRawFrames", False)),
            "trim_static": bool(merged.get("trimStatic", False)),
            "return_to_start": False if chained_flf2v else bool(merged.get("returnToStart", False)),
            "chained_flf2v": chained_flf2v,
            "canonical_scale": bool(merged.get("canonicalScale", False)),
            "fixed_scale": float(merged["fixedScale"]) if merged.get("fixedScale") is not None else None,
            "fixed_foot_y": int(merged["fixedFootY"]) if merged.get("fixedFootY") is not None else None,
            "reference_frame_path": ref_frame_path,
            "close_cyclic_loop": bool(merged.get("closeCyclicLoop", False)),
            "frame_durations": frame_durations,
            "clean_stray_islands": ps_mod.normalize_island_cleanup_mode(
                merged.get("cleanStrayIslands")
                if merged.get("cleanStrayIslands") is not None
                else merged.get("clean_stray_islands", "auto")
            ) if ps_mod is not None else "auto",
            "motion_control": str(merged.get("motionControl") or merged.get("motion_control") or "auto").strip().lower(),
            "custom_pose_keyframes": (
                merged.get("customPoseKeyframes")
                if isinstance(merged.get("customPoseKeyframes"), list)
                else (merged.get("custom_pose_keyframes") if isinstance(merged.get("custom_pose_keyframes"), list) else None)
            ),
            "motion_action": _infer_motion_control_action(
                name,
                str(merged.get("action") or ""),
                str(merged.get("motionControl") or merged.get("motion_control") or "auto"),
            ),
            "facing": str(merged.get("facing") or "e").strip().lower(),
            "video_backend": backend,
            "video_workflow_id": str(merged.get("videoWorkflowId") or merged.get("video_workflow_id") or "").strip(),
            "custom_workflow": merged.get("customWorkflow") if isinstance(merged.get("customWorkflow"), dict) else (merged.get("custom_workflow") if isinstance(merged.get("custom_workflow"), dict) else None),
            "workflow_bindings": merged.get("workflowBindings") if isinstance(merged.get("workflowBindings"), dict) else (merged.get("workflow_bindings") if isinstance(merged.get("workflow_bindings"), dict) else None),
            "video_model_overrides": merged.get("videoModelOverrides") if isinstance(merged.get("videoModelOverrides"), dict) else (merged.get("video_model_overrides") if isinstance(merged.get("video_model_overrides"), dict) else None),
            "source_fps": (
                float(merged["sourceFps"])
                if merged.get("sourceFps") is not None
                else (float(merged["source_fps"]) if merged.get("source_fps") is not None else None)
            ),
            "sync_audio": backend != laptop_models.WAN_BACKEND and (
                bool(merged["syncAudio"])
                if "syncAudio" in merged
                else (bool(merged["sync_audio"]) if "sync_audio" in merged else True)
            ),
        })

    if not jobs:
        return {"items": results, "phase_encode_s": 0.0, "phase_high_s": 0.0, "phase_low_s": 0.0, "pack_s": 0.0, "wall_s": round(time.perf_counter() - t_wall0, 2)}

    wan_runs: list[dict] = []
    for job in jobs:
        if job["chained_flf2v"] and (job["end_path"] is not None or job.get("keyframe_chain")):
            segs = build_chained_flf2v_segments(job)
            job["segments"] = segs
            wan_runs.extend(segs)
        else:
            job["segments"] = [job]
            wan_runs.append(job)

    batch_token = uuid.uuid4().hex[:10]
    stage_root = STUDIO_ROOT / "output" / "_batch_anim_stage" / batch_token
    latent_out_dir = STUDIO_ROOT / "output" / "_batch_latents" / batch_token
    cond_rel_dir = f"_cond_cache/{batch_token}"
    cond_host_dir = STUDIO_ROOT / "output" / "_cond_cache" / batch_token
    copied_input_latents: list[Path] = []
    stage_root.mkdir(parents=True, exist_ok=True)
    free_comfy_memory(base_url, unload_models=False)

    phase_encode_s = 0.0
    phase_high_s = 0.0
    phase_low_s = 0.0
    pack_total_s = 0.0
    any_wan_runs = any(r.get("video_backend", "wan2.2") == "wan2.2" for r in wan_runs)
    wan_ctrl_info = _discover_wan_control_model(base_url) if any_wan_runs else {}
    avail_ctrl_backend = wan_ctrl_info.get("backend")
    pluggable_runs: list[tuple[int, dict]] = []
    controlled_runs: list[tuple[int, dict]] = []
    standard_runs: list[tuple[int, dict]] = []
    for idx, run in enumerate(wan_runs, start=1):
        if run.get("video_backend", "wan2.2") != "wan2.2":
            pluggable_runs.append((idx, run))
            continue
        mc = str(run.get("motion_control") or "auto").lower()
        has_custom_pose = bool(run.get("custom_pose_keyframes"))
        act = run.get("motion_action") or ("custom_pose" if has_custom_pose else None)
        if has_custom_pose:
            run["motion_action"] = act
        if mc == "auto" and not has_custom_pose and _is_non_humanoid_creature(run["prompt"], run["negative"]):
            act = None
            run["motion_action"] = None
        use_ctrl = (
            run["anim_mode"] == "i2v"
            and act is not None
            and mc not in ("none", "off", "disabled")
            and avail_ctrl_backend is not None
            and (mc == "auto" or mc == avail_ctrl_backend)
        )
        if use_ctrl:
            controlled_runs.append((idx, run))
        else:
            standard_runs.append((idx, run))

    use_wan_cond_cache = bool(two_phase_cond and can_batch_cond and two_phase_wan and len(standard_runs) >= 1)

    try:
        if use_wan_cond_cache:
            wan_reqs: list[tuple[str, str]] = []
            for _idx, run in standard_runs:
                wan_reqs.append((run["clip_device"], run["prompt"]))
                wan_reqs.append((run["clip_device"], run["negative"]))
            wan_cond_map, phase_encode_s = _pre_encode_unique_prompts(
                base_url,
                "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "wan",
                wan_reqs,
                cond_rel_dir,
                "w",
            )
            for _idx, run in standard_runs:
                run["pos_cond_rel"] = wan_cond_map[(run["clip_device"], run["prompt"])]
                run["neg_cond_rel"] = wan_cond_map[(run["clip_device"], run["negative"])]
            print(f"[Batch:WanEncode] {len(wan_cond_map)} unique UMT5 strings cached in {phase_encode_s:.2f}s")
            free_comfy_memory(base_url, unload_models=True)
        else:
            for _idx, run in standard_runs:
                run["pos_cond_rel"] = None
                run["neg_cond_rel"] = None
        for _idx, run in controlled_runs:
            run["pos_cond_rel"] = None
            run["neg_cond_rel"] = None

        release_persistent_birefnet_session()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            anim_upload_cache: dict[tuple[Path, int, int, tuple[int, int, int], str, bool], str] = {}

            def _get_anim_uploaded(src_path: Path, w: int, h: int, bg: tuple[int, int, int], anchor: str, role: str, idx_num: int, *, pixel_crisp: bool = False) -> str:
                key = (src_path.resolve(), w, h, bg, anchor, bool(pixel_crisp))
                if key not in anim_upload_cache:
                    im = prepare_anim_frame(src_path, w, h, bg, anchor=anchor, pixel_crisp=bool(pixel_crisp))
                    stage_file = tmp_root / f"{role}_{idx_num}_{uuid.uuid4().hex[:6]}.png"
                    im.save(stage_file, "PNG", compress_level=1)
                    anim_upload_cache[key] = upload_image(base_url, stage_file, stage_file.name)
                return anim_upload_cache[key]

            for idx, run in enumerate(wan_runs):
                px_crisp = bool(int(run.get("pixel_art") or 0) > 0)
                run["start_uploaded"] = _get_anim_uploaded(
                    run["start_path"], run["width"], run["height"], run["bg_rgb"], run["anchor"], "start", idx,
                    pixel_crisp=px_crisp,
                )
                if run["anim_mode"] == "flf2v":
                    end_src = run["end_path"] if run["end_path"] is not None else run["start_path"]
                    run["end_uploaded"] = _get_anim_uploaded(
                        end_src, run["width"], run["height"], run["bg_rgb"], run["anchor"], "end", idx,
                        pixel_crisp=px_crisp,
                    )
                else:
                    run["end_uploaded"] = None

        for idx, run in pluggable_runs:
            vbackend = str(run["video_backend"])
            prefix = f"{run['name']}_{vbackend.replace('.', '')}_{run['anim_mode']}_s{run['seed']}"
            inferred_out_root = run["out_dir"].parent.parent if run["out_dir"].parent.name == "jobs" else (STUDIO_ROOT / "output")
            graph_plug, adapter_meta = video_workflow_adapters.build_pluggable_video_prompt(
                vbackend,
                base_url=base_url,
                start_uploaded=run["start_uploaded"],
                end_uploaded=run["end_uploaded"],
                prompt_text=run["prompt"],
                negative_text=run["negative"],
                seed=run["seed"],
                width=run["width"],
                height=run["height"],
                frames=run["frames"],
                target_frames=run["target_frames"],
                fps=float(run["fps"]),
                steps=run["steps"],
                cfg=run["cfg"],
                output_prefix=prefix,
                sync_audio=bool(run.get("sync_audio", True)),
                source_fps=run.get("source_fps"),
                workflow_id=str(run.get("video_workflow_id") or ""),
                custom_workflow=run.get("custom_workflow"),
                workflow_bindings=run.get("workflow_bindings"),
                model_overrides=run.get("video_model_overrides"),
                output_root=inferred_out_root,
            )
            tj0 = time.perf_counter()
            resp = http_json(f"{base_url}/prompt", data={"prompt": graph_plug, "client_id": uuid.uuid4().hex}, timeout=300)
            entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=1800)
            gen_s = time.perf_counter() - tj0
            raw_dir = stage_root / f"run_{idx}" / "raw"
            cand_wav = stage_root / f"run_{idx}" / "synced_audio.wav"
            collected = video_workflow_adapters.collect_comfy_video_and_audio_outputs(
                base_url,
                entry,
                raw_dir,
                sync_audio=bool(run.get("sync_audio", True)),
                audio_stage_path=cand_wav,
                prompt_graph=graph_plug,
                bindings=(adapter_meta or {}).get("binding"),
                source_fps=run.get("source_fps"),
                backend_name=vbackend,
            )
            run["raw_dir"] = raw_dir
            run["raw_files"] = list(collected["raw_files"])
            run["frames_generated"] = int(collected["frames_count"])
            run["phase_high_s"] = round(gen_s, 2)
            run["phase_low_s"] = 0.0
            run["vram_after_mb"] = query_gpu_mem_used_mb()
            run["adapter_meta"] = adapter_meta
            run["resolved_source_fps"] = (
                collected.get("source_fps")
                if collected.get("source_fps") is not None
                else (run.get("source_fps") if run.get("source_fps") is not None else (adapter_meta or {}).get("source_fps"))
            )
            run["source_frame_timestamps_s"] = collected.get("source_frame_timestamps_s")
            run["source_duration_s"] = collected.get("source_duration_s")
            if collected.get("audio") and cand_wav.is_file():
                run["synced_audio_stage"] = cand_wav
                run["synced_audio_meta"] = collected["audio"]
            phase_high_s += gen_s
            print(
                f"[Batch:VideoAdapter {idx}/{len(wan_runs)}] {run['name']} | backend={vbackend} "
                f"| frames={run['frames_generated']} | audio={'yes' if run.get('synced_audio_stage') else 'no'} "
                f"| gen={gen_s:.2f}s | GPU mem: {run['vram_after_mb']} MiB"
            )

        for idx, run in controlled_runs:
            prefix = f"{run['name']}_wan_ctrl_{run['motion_action']}_s{run['seed']}"
            out_files, gen_s, used_backend = run_wan_motion_controlled_clip(
                base_url,
                run["start_uploaded"],
                str(run["motion_action"]),
                run["prompt"],
                run["negative"],
                run["seed"],
                run["width"],
                run["height"],
                run["frames"],
                run["steps"],
                run["cfg"],
                run["shift"],
                run["no_lightning"],
                prefix,
                facing=str(run.get("facing") or "e"),
                motion_control=str(run.get("motion_control") or "auto"),
                custom_pose_keyframes=run.get("custom_pose_keyframes"),
                return_to_start=bool(run.get("return_to_start", True)),
                easycache=run["easycache"],
                clip_device=run["clip_device"],
                wan_quant=run["wan_quant"],
                compile_backend=run["compile_backend"],
                sage_attention=run["sage_attention"],
            )
            run["phase_high_s"] = round(gen_s, 2)
            run["phase_low_s"] = 0.0
            run["motion_backend"] = used_backend
            run["vram_after_mb"] = query_gpu_mem_used_mb()
            raw_dir = stage_root / f"run_{idx}" / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            downloaded = []
            for f_idx, finfo in enumerate(out_files):
                fp = raw_dir / f"f_{f_idx:04d}.png"
                download_output_image(base_url, finfo, fp)
                downloaded.append(fp)
            run["raw_dir"] = raw_dir
            run["raw_files"] = downloaded
            run["frames_generated"] = len(out_files)
            phase_high_s += gen_s
            print(
                f"[Batch:WanControl {idx}/{len(wan_runs)}] {run['name']} | backend={used_backend} "
                f"| action={run['motion_action']} | gen={gen_s:.2f}s | GPU mem: {run['vram_after_mb']} MiB"
            )

        if two_phase_wan and len(standard_runs) >= 1:
            t_hi0 = time.perf_counter()
            for idx, run in standard_runs:
                lp = f"_batch_latents/{batch_token}/{idx:03d}_{run['name']}"
                vid_pos_rel = f"{cond_rel_dir}/v_{idx:03d}_pos.pt" if can_batch_cond else None
                vid_neg_rel = f"{cond_rel_dir}/v_{idx:03d}_neg.pt" if can_batch_cond else None
                graph_hi = build_wan22_phase_high_prompt(
                    run["start_uploaded"], run["end_uploaded"], run["prompt"], run["negative"],
                    run["seed"], run["width"], run["height"], run["frames"],
                    run["steps"], run["cfg"], run["shift"], run["no_lightning"],
                    lp, easycache=run["easycache"], clip_device=run["clip_device"],
                    pos_cond_path=run["pos_cond_rel"], neg_cond_path=run["neg_cond_rel"],
                    save_pos_cond_rel=vid_pos_rel, save_neg_cond_rel=vid_neg_rel,
                    clip_vision_name=run.get("clip_vision_name"),
                    high_model_name=run.get("wan_hi_unet"),
                    wan_quant=run["wan_quant"],
                    compile_backend=run["compile_backend"],
                    sage_attention=run["sage_attention"],
                )
                tj0 = time.perf_counter()
                resp = http_json(f"{base_url}/prompt", data={"prompt": graph_hi, "client_id": uuid.uuid4().hex}, timeout=300)
                entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=1800)
                hi_s = time.perf_counter() - tj0

                latent_infos = []
                for node_out in entry.get("outputs", {}).values():
                    latent_infos.extend(node_out.get("latents", []))
                if not latent_infos:
                    raise RuntimeError(f"No intermediate latent returned in Phase A for {run['name']}")
                linfo = latent_infos[0]
                sub_parts = [p for p in str(linfo.get("subfolder", "")).replace("\\", "/").split("/") if p]
                src_latent = STUDIO_ROOT / "output" / Path(*sub_parts) / linfo["filename"]
                if not src_latent.is_file():
                    raise FileNotFoundError(f"Saved Phase A latent missing on disk: {src_latent}")
                in_name = f"_batch_{batch_token}_{idx:03d}_{src_latent.name}"
                dst_latent = STUDIO_ROOT / "input" / in_name
                dst_latent.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_latent, dst_latent)
                copied_input_latents.append(dst_latent)
                run["latent_input_name"] = in_name
                run["phase_high_s"] = round(hi_s, 2)
                if vid_pos_rel and vid_neg_rel and (STUDIO_ROOT / "output" / vid_pos_rel).is_file() and (STUDIO_ROOT / "output" / vid_neg_rel).is_file():
                    run["vid_pos_cond_rel"] = vid_pos_rel
                    run["vid_neg_cond_rel"] = vid_neg_rel
                else:
                    run["vid_pos_cond_rel"] = None
                    run["vid_neg_cond_rel"] = None
                print(f"[Batch:WanHigh {idx}/{len(wan_runs)}] {run['name']} | high={hi_s:.2f}s | GPU mem: {query_gpu_mem_used_mb()} MiB")
            phase_high_s += time.perf_counter() - t_hi0
            free_comfy_memory(base_url, unload_models=True)

            t_lo0 = time.perf_counter()
            for idx, run in standard_runs:
                prefix = f"{run['name']}_wan22_{run['anim_mode']}_s{run['seed']}"
                graph_lo = build_wan22_phase_low_prompt(
                    run["start_uploaded"], run["end_uploaded"], run["prompt"], run["negative"],
                    run["latent_input_name"], run["width"], run["height"], run["frames"],
                    run["steps"], run["cfg"], run["shift"], run["no_lightning"],
                    prefix, easycache=run["easycache"], clip_device=run["clip_device"],
                    pos_cond_path=run["pos_cond_rel"], neg_cond_path=run["neg_cond_rel"],
                    precomputed_pos_rel=run.get("vid_pos_cond_rel"),
                    precomputed_neg_rel=run.get("vid_neg_cond_rel"),
                    clip_vision_name=run.get("clip_vision_name"),
                    low_model_name=run.get("wan_lo_unet"),
                    wan_quant=run["wan_quant"],
                    compile_backend=run["compile_backend"],
                    sage_attention=run["sage_attention"],
                )
                tj0 = time.perf_counter()
                resp = http_json(f"{base_url}/prompt", data={"prompt": graph_lo, "client_id": uuid.uuid4().hex}, timeout=300)
                entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=1800)
                lo_s = time.perf_counter() - tj0
                run["phase_low_s"] = round(lo_s, 2)
                run["vram_after_mb"] = query_gpu_mem_used_mb()

                out_files = []
                for node_out in entry.get("outputs", {}).values():
                    out_files.extend(node_out.get("images", []))
                if not out_files:
                    raise RuntimeError(f"No decoded frames returned in Phase B for {run['name']}")
                raw_dir = stage_root / f"run_{idx}" / "raw"
                raw_dir.mkdir(parents=True, exist_ok=True)
                downloaded: list[Path] = []
                for f_idx, finfo in enumerate(out_files):
                    fp = raw_dir / f"f_{f_idx:04d}.png"
                    download_output_image(base_url, finfo, fp)
                    downloaded.append(fp)
                run["raw_dir"] = raw_dir
                run["raw_files"] = downloaded
                run["frames_generated"] = len(out_files)
                print(f"[Batch:WanLow {idx}/{len(wan_runs)}] {run['name']} | low+decode={lo_s:.2f}s | GPU mem: {run['vram_after_mb']} MiB")
            phase_low_s = time.perf_counter() - t_lo0
        elif standard_runs:
            t_single0 = time.perf_counter()
            for idx, run in standard_runs:
                prefix = f"{run['name']}_wan22_{run['anim_mode']}_s{run['seed']}"
                graph = build_wan22_video_prompt(
                    run["start_uploaded"], run["end_uploaded"], run["prompt"], run["negative"],
                    run["seed"], run["width"], run["height"], run["frames"],
                    run["steps"], run["cfg"], run["shift"], run["no_lightning"],
                    prefix, easycache=run["easycache"], clip_device=run["clip_device"],
                    clip_vision_name=run.get("clip_vision_name"),
                    high_model_name=run.get("wan_hi_unet"),
                    low_model_name=run.get("wan_lo_unet"),
                    wan_quant=run["wan_quant"],
                    compile_backend=run["compile_backend"],
                    sage_attention=run["sage_attention"],
                )
                tj0 = time.perf_counter()
                resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=300)
                entry = wait_for_prompt(base_url, resp["prompt_id"], timeout_s=1800)
                g_s = time.perf_counter() - tj0
                run["phase_high_s"] = round(g_s, 2)
                run["phase_low_s"] = 0.0
                run["vram_after_mb"] = query_gpu_mem_used_mb()
                out_files = []
                for node_out in entry.get("outputs", {}).values():
                    out_files.extend(node_out.get("images", []))
                raw_dir = stage_root / f"run_{idx}" / "raw"
                raw_dir.mkdir(parents=True, exist_ok=True)
                downloaded = []
                for f_idx, finfo in enumerate(out_files):
                    fp = raw_dir / f"f_{f_idx:04d}.png"
                    download_output_image(base_url, finfo, fp)
                    downloaded.append(fp)
                run["raw_dir"] = raw_dir
                run["raw_files"] = downloaded
                run["frames_generated"] = len(out_files)
            phase_high_s = time.perf_counter() - t_single0

        for idx, job in enumerate(jobs, start=1):
            segs = job["segments"]
            if len(segs) > 1:
                merged_raw_dir = stage_root / f"job_{idx}" / "raw"
                merged_raw_dir.mkdir(parents=True, exist_ok=True)
                seq_files: list[Path] = []
                for seg_i, seg in enumerate(segs):
                    seg_files = list(seg.get("raw_files") or [])
                    seq_files.extend(seg_files if seg_i == 0 else seg_files[1:])
                for out_i, src_fp in enumerate(seq_files):
                    shutil.copy2(src_fp, merged_raw_dir / f"f_{out_i:04d}.png")
                job["raw_dir"] = merged_raw_dir
                job["frames_generated"] = len(seq_files)
                job["phase_high_s"] = round(sum(float(s.get("phase_high_s", 0.0)) for s in segs), 2)
                job["phase_low_s"] = round(sum(float(s.get("phase_low_s", 0.0)) for s in segs), 2)
                job["vram_after_mb"] = max(int(s.get("vram_after_mb", 0) or 0) for s in segs)
                job["adapter_meta"] = next((s.get("adapter_meta") for s in segs if s.get("adapter_meta")), None)
                merged_wav = stage_root / f"job_{idx}" / "synced_audio.wav"
                merged_aud_meta = video_workflow_adapters.join_chained_segment_audios(segs, merged_wav)
                if merged_aud_meta is not None:
                    job["synced_audio_stage"] = merged_wav
                    job["synced_audio_meta"] = merged_aud_meta
                    job["resolved_source_fps"] = merged_aud_meta.get("source_fps")
                    job["source_frame_timestamps_s"] = None
                    job["source_duration_s"] = merged_aud_meta.get("duration_s")

        needs_birefnet = any(j["cutout"] == "birefnet" for j in jobs)
        free_comfy_memory(base_url, unload_models=bool(needs_birefnet and _should_unload_for_birefnet(base_url)))
        t_pack0 = time.perf_counter()
        birefnet_sess = create_persistent_birefnet_session() if needs_birefnet else None
        provider_used = _session_provider_name(birefnet_sess) if needs_birefnet else None
        try:
                async_copy_pool: ThreadPoolExecutor | None = (
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="anim_copy")
                    if (async_cutout and len(jobs) >= 2)
                    else None
                )
                copy_futures: list[Future] = []
                try:
                    for idx, job in enumerate(jobs, start=1):
                        packed_dir = stage_root / f"anim_{idx}" / "packed"
                        packed_dir.mkdir(parents=True, exist_ok=True)
                        tp0 = time.perf_counter()
                        if ps_mod is not None and (birefnet_sess is not None or job["cutout"] != "birefnet"):
                            anim_info = ps_mod.pack_animation(
                                job["raw_dir"], packed_dir, job["name"],
                                cell_size=job["cell_size"], cols=job["cols"], fps=job["fps"],
                                loop=job["loop"], pingpong=job["pingpong"], target_frames=job["target_frames"],
                                anchor=job["anchor"], cutout=job["cutout"], pad_margin=job["pad_margin"],
                                pixel_art_grid=job["pixel_art"], pixel_colors=job["pixel_colors"],
                                model_path=host_model, session=birefnet_sess,
                                trim_static=job["trim_static"], return_to_start=job["return_to_start"],
                                canonical_scale=job["canonical_scale"],
                                fixed_scale=job["fixed_scale"],
                                fixed_foot_y=job["fixed_foot_y"],
                                reference_frame_path=job["reference_frame_path"],
                                close_cyclic_loop=job["close_cyclic_loop"],
                                frame_durations=job["frame_durations"],
                                clean_stray_islands=job.get("clean_stray_islands", "auto"),
                            )
                        else:
                            raise RuntimeError("Batch animation packing requires host pack_spritesheet module")
                        p_s = time.perf_counter() - tp0

                        exported = {
                            suffix.lstrip("_"): str(job["out_dir"] / f"{job['name']}{suffix}")
                            for suffix in ("_sheet.png", "_preview.gif", "_frames_board.png", "_animation.json")
                        }
                        if (packed_dir / f"{job['name']}_sheet_uncleaned.png").is_file():
                            exported["sheet_uncleaned.png"] = str(job["out_dir"] / f"{job['name']}_sheet_uncleaned.png")

                        def _copy_anim_outputs(j: dict = job, pdir: Path = packed_dir) -> None:
                            for suffix in ("_sheet.png", "_preview.gif", "_frames_board.png", "_animation.json"):
                                shutil.copy2(pdir / f"{j['name']}{suffix}", j["out_dir"] / f"{j['name']}{suffix}")
                            unc_p = pdir / f"{j['name']}_sheet_uncleaned.png"
                            if unc_p.is_file():
                                shutil.copy2(unc_p, j["out_dir"] / f"{j['name']}_sheet_uncleaned.png")
                            if j["keep_raw_frames"]:
                                raw_out = j["out_dir"] / f"{j['name']}_raw_frames"
                                if raw_out.exists():
                                    shutil.rmtree(raw_out)
                                shutil.copytree(j["raw_dir"], raw_out)

                        synced_summary: dict | None = None
                        if async_copy_pool is not None and not job.get("synced_audio_stage"):
                            copy_futures.append(async_copy_pool.submit(_copy_anim_outputs))
                        else:
                            _copy_anim_outputs()
                            if job.get("synced_audio_stage") and job.get("synced_audio_meta"):
                                inferred_out_root = (
                                    job["out_dir"].parent.parent
                                    if job["out_dir"].parent.name == "jobs"
                                    else (STUDIO_ROOT / "output")
                                )
                                job_src_fps = (
                                    job.get("resolved_source_fps")
                                    if job.get("resolved_source_fps") is not None
                                    else (
                                        job.get("source_fps")
                                        if job.get("source_fps") is not None
                                        else (job.get("adapter_meta") or {}).get("source_fps")
                                    )
                                )
                                synced_summary = video_workflow_adapters.attach_synced_audio_to_animation(
                                    src_wav_path=Path(job["synced_audio_stage"]),
                                    audio_meta=dict(job["synced_audio_meta"]),
                                    job_out_dir=job["out_dir"],
                                    anim_name=job["name"],
                                    prompt_text=job["prompt"],
                                    fps=float(job["fps"]),
                                    loop=bool(job["loop"]),
                                    frame_count=int(anim_info.get("frameCount") or job["target_frames"]),
                                    backend_name=str(job.get("video_backend") or "custom_workflow"),
                                    project_id=project_id,
                                    output_root=inferred_out_root,
                                    source_fps=job_src_fps,
                                    raw_frame_count=int(job["frames_generated"]),
                                    source_frame_indices=anim_info.get("sourceFrameIndices"),
                                    frame_multipliers=job.get("frame_durations"),
                                    source_frame_timestamps_s=job.get("source_frame_timestamps_s"),
                                    source_duration_s=job.get("source_duration_s"),
                                )
                                exported["synced_audio"] = synced_summary["synced_audio_file"]
                                exported["timeline"] = synced_summary["timeline_path"]

                        gen_s = round(job["phase_high_s"] + job["phase_low_s"], 2)
                        v_backend = str(job.get("video_backend") or "wan2.2")
                        engine_label = (
                            f"wan2.2_14b_{job['anim_mode']}"
                            if v_backend == "wan2.2"
                            else f"{v_backend}_{job['anim_mode']}"
                        )
                        meta = {
                            "engine": engine_label,
                            "video_backend": v_backend,
                            "anim_mode": job["anim_mode"],
                            "two_phase": bool(v_backend == "wan2.2" and two_phase_wan and len(jobs) >= 1),
                            "wan_quant": job["wan_quant"],
                            "sage_attention": job["sage_attention"],
                            "compile_backend": job["compile_backend"],
                            "seed": job["seed"],
                            "frames_generated": job["frames_generated"],
                            "target_frames": job["target_frames"],
                            "loop": job["loop"],
                            "pingpong": job["pingpong"],
                            "trim_static": job["trim_static"],
                            "return_to_start": bool(anim_info.get("returnToStart", job["return_to_start"])),
                            "anchor": job["anchor"],
                            "width": job["width"],
                            "height": job["height"],
                            "steps": job["steps"],
                            "cfg": job["cfg"],
                            "shift": job["shift"],
                            "no_lightning": job["no_lightning"],
                            "easycache": job["easycache"],
                            "clip_device": job["clip_device"],
                            "phase_high_s": job["phase_high_s"],
                            "phase_low_s": job["phase_low_s"],
                            "gen_s": gen_s,
                            "pack_s": round(p_s, 2),
                            "total_s": round(gen_s + p_s, 2),
                            "vram_after_mb": job["vram_after_mb"],
                            "meanPeakMotionDiff": anim_info.get("meanPeakMotionDiff"),
                            "pctMovedPixelsGt15": anim_info.get("pctMovedPixelsGt15"),
                            "adapter_meta": job.get("adapter_meta"),
                            "synced_audio": synced_summary,
                            "outputs": exported,
                        }
                        (job["out_dir"] / f"{job['name']}_anim_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                        results.append({"name": job["name"], "status": "generated", **meta})
                        print(f"[Batch:Pack {idx}/{len(jobs)}] {job['name']} | gen={gen_s:.2f}s (hi={job['phase_high_s']:.2f} lo={job['phase_low_s']:.2f}) pack={p_s:.2f}s tot={gen_s+p_s:.2f}s")
                    for cf in copy_futures:
                        cf.result()
                finally:
                    if async_copy_pool is not None:
                        async_copy_pool.shutdown(wait=True)
        finally:
            if birefnet_sess is not None:
                del birefnet_sess
                gc.collect()
        pack_total_s = time.perf_counter() - t_pack0
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
        shutil.rmtree(latent_out_dir, ignore_errors=True)
        shutil.rmtree(cond_host_dir, ignore_errors=True)
        for p in copied_input_latents:
            p.unlink(missing_ok=True)

    return {
        "items": results,
        "provider": provider_used,
        "phase_encode_s": round(phase_encode_s, 2),
        "phase_high_s": round(phase_high_s, 2),
        "phase_low_s": round(phase_low_s, 2),
        "pack_s": round(pack_total_s, 2),
        "wall_s": round(time.perf_counter() - t_wall0, 2),
    }


def _rel_gallery_src(target: str | Path | None, gallery_dir: Path) -> str:
    if not target:
        return ""
    p = Path(target).resolve()
    try:
        return os.path.relpath(p, gallery_dir.resolve()).replace("\\", "/")
    except Exception:
        return p.as_uri()


def write_review_gallery_html(summary: dict, summary_path: Path) -> Path:
    """Write a self-contained HTML visual QA gallery alongside batch_summary.json."""
    gallery_path = summary_path.parent / "review_gallery.html"
    gallery_dir = gallery_path.parent
    cards: list[dict] = []

    for kind, key in (("still", "stills"), ("fusion", "fusions")):
        for item in summary.get(key, []):
            img_path = item.get("cutout_png") or item.get("raw_png")
            cards.append({
                "name": str(item.get("name", "sprite")),
                "kind": kind,
                "status": str(item.get("status", "unknown")),
                "seed": item.get("seed"),
                "orig_seed": item.get("orig_seed"),
                "quant": str(item.get("quant", "")),
                "batch_size": item.get("batch_size", 1),
                "gen_s": item.get("gen_s", 0.0),
                "cut_s": item.get("cutout_s", 0.0),
                "fg_pct": item.get("foreground_pct"),
                "clipped": bool(item.get("edge_clipped", False)),
                "clipped_edges": item.get("clipped_edges", []),
                "rerolled": bool(item.get("rerolled", False)),
                "src": _rel_gallery_src(img_path, gallery_dir),
            })

    for item in summary.get("animations", []):
        outs = item.get("outputs", {}) if isinstance(item.get("outputs"), dict) else {}
        preview = outs.get("preview.gif") or outs.get("sheet.png")
        cards.append({
            "name": str(item.get("name", "anim")),
            "kind": "animation",
            "status": str(item.get("status", "unknown")),
            "seed": item.get("seed"),
            "orig_seed": None,
            "quant": "wan2.2",
            "batch_size": 1,
            "gen_s": item.get("gen_s", 0.0),
            "cut_s": item.get("pack_s", 0.0),
            "fg_pct": None,
            "clipped": False,
            "clipped_edges": [],
            "rerolled": False,
            "src": _rel_gallery_src(preview, gallery_dir),
            "motion": item.get("meanPeakMotionDiff"),
        })

    card_html: list[str] = []
    for c in cards:
        badges = [f'<span class="b b-kind">{html.escape(c["kind"])}</span>']
        if c["quant"]:
            badges.append(f'<span class="b b-q">{html.escape(c["quant"])}</span>')
        if c.get("batch_size", 1) > 1:
            badges.append(f'<span class="b b-bs">b={c["batch_size"]}</span>')
        if c["clipped"]:
            edges = ",".join(c["clipped_edges"])
            badges.append(f'<span class="b b-clip">CLIPPED ({html.escape(edges)})</span>')
        if c["rerolled"]:
            badges.append(f'<span class="b b-rr">REROLLED ({c["orig_seed"]}→{c["seed"]})</span>')
        meta_parts = [f"gen {c['gen_s']}s", f"cut {c['cut_s']}s"]
        if c["fg_pct"] is not None:
            meta_parts.append(f"fg {c['fg_pct']}%")
        if c.get("motion") is not None:
            meta_parts.append(f"motion {c['motion']}")
        if c["seed"] is not None:
            meta_parts.append(f"s{c['seed']}")
        img_tag = (
            f'<img loading="lazy" src="{html.escape(c["src"])}" alt="{html.escape(c["name"])}">'
            if c["src"] else '<div class="empty">skipped / no preview</div>'
        )
        card_html.append(
            f'<div class="card" data-name="{html.escape(c["name"])}" data-kind="{html.escape(c["kind"])}" '
            f'data-clipped="{1 if c["clipped"] else 0}" data-rerolled="{1 if c["rerolled"] else 0}">'
            f'<div class="thumb">{img_tag}</div>'
            f'<div class="info">'
            f'<div class="title-row"><strong>{html.escape(c["name"])}</strong>'
            f'<label class="flag-lbl"><input type="checkbox" class="flag-cb"> Flag</label></div>'
            f'<div class="badges">{"".join(badges)}</div>'
            f'<div class="meta">{" · ".join(meta_parts)}</div>'
            f'</div></div>'
        )

    stills_avg = summary.get("stills_avg_s", 0.0)
    anims_avg = summary.get("anims_avg_s", 0.0)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GameAssetStudio Batch QA Gallery</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; font-family: system-ui, Segoe UI, sans-serif; background: #0f1218; color: #e6ebf2; }}
  header {{ position: sticky; top: 0; z-index: 10; background: #161b24; border-bottom: 1px solid #2a3242; padding: 14px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
  h1 {{ font-size: 16px; margin: 0; color: #f4d58d; }}
  .stats {{ font-size: 13px; color: #aeb8c9; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  button, input {{ background: #222938; color: #e6ebf2; border: 1px solid #39445b; border-radius: 6px; padding: 6px 10px; font-size: 13px; }}
  button {{ cursor: pointer; }}
  button.active {{ background: #335c4d; border-color: #53a987; }}
  button.copy-btn {{ background: #2f4368; border-color: #567bbf; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; padding: 18px 20px; }}
  .card {{ background: #171c26; border: 1px solid #2b3344; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .card.flagged {{ border-color: #e26d5a; box-shadow: 0 0 0 1px #e26d5a; }}
  .thumb {{ height: 230px; display: flex; align-items: center; justify-content: center; background-color: #1b2029; background-image: linear-gradient(45deg, #232936 25%, transparent 25%), linear-gradient(-45deg, #232936 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #232936 75%), linear-gradient(-45deg, transparent 75%, #232936 75%); background-size: 24px 24px; background-position: 0 0, 0 12px, 12px -12px, -12px 0; padding: 8px; }}
  .thumb img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .info {{ padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; }}
  .title-row {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 14px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .b {{ font-size: 11px; padding: 2px 6px; border-radius: 4px; background: #262e3e; color: #c7d1e0; }}
  .b-clip {{ background: #5a2222; color: #ffb3b3; }}
  .b-rr {{ background: #224a38; color: #9cf0c5; }}
  .b-bs {{ background: #2a3e5e; color: #9dc8ff; }}
  .meta {{ font-size: 12px; color: #97a3b7; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>GameAssetStudio Batch QA Gallery</h1>
    <div class="stats">wall={summary.get("wall_total_s")}s · stills={summary.get("stills_count")} (avg {stills_avg}s, encode {summary.get("stills_encode_s", 0)}s) · anims={summary.get("anims_count")} (avg {anims_avg}s) · rerolls={summary.get("reroll_count", 0)} · <span id="flagCount">0</span> flagged</div>
  </div>
  <div class="controls">
    <button class="f-btn active" data-filter="all">All ({len(cards)})</button>
    <button class="f-btn" data-filter="clipped">Clipped</button>
    <button class="f-btn" data-filter="rerolled">Rerolled</button>
    <button class="f-btn" data-filter="flagged">Flagged</button>
    <input id="searchBox" type="search" placeholder="Search name...">
    <button class="copy-btn" id="copyBtn">Copy Flagged Names</button>
  </div>
</header>
<main class="grid" id="grid">
{"".join(card_html)}
</main>
<script>
const cards = [...document.querySelectorAll('.card')];
const flagCount = document.getElementById('flagCount');
let activeFilter = 'all';
function applyFilter() {{
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  let flagged = 0;
  for (const el of cards) {{
    const isFlag = el.querySelector('.flag-cb').checked;
    el.classList.toggle('flagged', isFlag);
    if (isFlag) flagged++;
    let show = !q || el.dataset.name.toLowerCase().includes(q);
    if (activeFilter === 'clipped') show = show && el.dataset.clipped === '1';
    else if (activeFilter === 'rerolled') show = show && el.dataset.rerolled === '1';
    else if (activeFilter === 'flagged') show = show && isFlag;
    el.style.display = show ? '' : 'none';
  }}
  flagCount.textContent = String(flagged);
}}
document.querySelectorAll('.f-btn').forEach(btn => btn.addEventListener('click', () => {{
  document.querySelectorAll('.f-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  activeFilter = btn.dataset.filter;
  applyFilter();
}}));
document.getElementById('searchBox').addEventListener('input', applyFilter);
document.querySelectorAll('.flag-cb').forEach(cb => cb.addEventListener('change', applyFilter));
document.getElementById('copyBtn').addEventListener('click', async () => {{
  const names = cards.filter(c => c.querySelector('.flag-cb').checked).map(c => c.dataset.name);
  const payload = JSON.stringify(names);
  await navigator.clipboard.writeText(payload);
  document.getElementById('copyBtn').textContent = `Copied (${{names.length}})`;
  setTimeout(() => document.getElementById('copyBtn').textContent = 'Copy Flagged Names', 1500);
}});
</script>
</body>
</html>
"""
    gallery_path.write_text(page, encoding="utf-8")
    return gallery_path


def cmd_batch(args: argparse.Namespace) -> int:
    manifest_path: Path = args.manifest.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Batch manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    defaults: dict = manifest.get("defaults", {})
    anim_defaults: dict = manifest.get("animDefaults", {})
    if not anim_defaults:
        # Backwards-compat: pass only explicit anim* keys from shared defaults so still settings never bleed into Wan 2.2
        anim_defaults = {k: v for k, v in defaults.items() if k.startswith("anim") or k in ("targetFrames", "pingpong", "loop", "anchor", "cellSize", "cols", "fps", "bgHex")}
    stills = list(manifest.get("stills", []))
    fusions = list(manifest.get("fusions", []))
    animations = list(manifest.get("animations", []))

    base_url = args.url.rstrip("/")
    try:
        _wait_for_comfy_ready(base_url, max_wait_s=90.0, req_timeout=15)
    except Exception as exc:
        print(f"ERROR: Could not reach ComfyUI at {base_url}. Run Start-Studio.cmd first. ({exc})", file=sys.stderr)
        return 1

    can_batch_cond = _has_studio_batch_nodes(base_url) if args.two_phase_cond else False
    if args.two_phase_cond and not can_batch_cond:
        print("[Batch] WARNING: StudioSaveConditioning / StudioLoadConditioningBatch not found; falling back to single-pass encoding.")

    t_all0 = time.perf_counter()
    profile_cache: dict[Path, dict] = {}

    stills_info = _batch_run_image_group(
        "stills", stills, defaults, manifest_path.parent, base_url,
        args.skip_existing, args.async_cutout, profile_cache,
        two_phase_cond=args.two_phase_cond, batch_size=args.batch_size,
        auto_reroll=args.auto_reroll, can_batch_cond=can_batch_cond,
    )
    fusions_info = _batch_run_image_group(
        "fusions", fusions, defaults, manifest_path.parent, base_url,
        args.skip_existing, args.async_cutout, profile_cache,
        two_phase_cond=args.two_phase_cond, batch_size=1,
        auto_reroll=args.auto_reroll, can_batch_cond=can_batch_cond,
    )
    anims_info = _batch_run_animations(
        animations, anim_defaults, manifest_path.parent, base_url,
        args.skip_existing, args.two_phase_wan,
        two_phase_cond=args.two_phase_cond, can_batch_cond=can_batch_cond,
        async_cutout=args.async_cutout,
        project_id=str(manifest.get("projectId") or ""),
    )

    stills_res = stills_info["items"]
    stills_wall = stills_info["wall_s"]
    fusions_res = fusions_info["items"]
    fusions_wall = fusions_info["wall_s"]
    provider = stills_info.get("provider") or fusions_info.get("provider") or anims_info.get("provider") or "none"

    wall_total_s = round(time.perf_counter() - t_all0, 2)
    gen_stills = [r for r in stills_res if r.get("status") == "generated"]
    gen_anims = [r for r in anims_info["items"] if r.get("status") == "generated"]
    stills_avg = round(stills_wall / len(gen_stills), 2) if gen_stills else 0.0
    anims_avg = round(anims_info["wall_s"] / len(gen_anims), 2) if gen_anims else 0.0
    reroll_total = int(stills_info.get("reroll_count", 0)) + int(fusions_info.get("reroll_count", 0))

    summary_path = args.summary_out if args.summary_out else (manifest_path.parent / "batch_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    gallery_path = summary_path.parent / "review_gallery.html"

    summary = {
        "manifest": str(manifest_path),
        "birefnet_provider": provider,
        "two_phase_cond": bool(args.two_phase_cond and can_batch_cond),
        "batch_size": max(1, int(args.batch_size)),
        "auto_reroll": max(0, int(args.auto_reroll)),
        "reroll_count": reroll_total,
        "two_phase_wan": bool(args.two_phase_wan),
        "async_cutout": bool(args.async_cutout),
        "wall_total_s": wall_total_s,
        "stills_count": len(gen_stills),
        "stills_encode_s": stills_info["phase_encode_s"],
        "stills_wall_s": stills_wall,
        "stills_avg_s": stills_avg,
        "fusions_count": len([r for r in fusions_res if r.get("status") == "generated"]),
        "fusions_wall_s": fusions_wall,
        "anims_count": len(gen_anims),
        "anims_encode_s": anims_info["phase_encode_s"],
        "anims_phase_high_s": anims_info["phase_high_s"],
        "anims_phase_low_s": anims_info["phase_low_s"],
        "anims_pack_s": anims_info["pack_s"],
        "anims_wall_s": anims_info["wall_s"],
        "anims_avg_s": anims_avg,
        "projected_1000_stills_hours": round((stills_avg * 1000.0) / 3600.0, 2) if stills_avg > 0 else None,
        "projected_1000_anims_hours": round((anims_avg * 1000.0) / 3600.0, 2) if anims_avg > 0 else None,
        "review_gallery": str(gallery_path),
        "stills": stills_res,
        "fusions": fusions_res,
        "animations": anims_info["items"],
    }
    write_review_gallery_html(summary, summary_path)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Release idle ComfyUI VRAM/RAM and host BiRefNet session cleanly when batch finishes
    try:
        free_comfy_memory(base_url, unload_models=True)
        release_persistent_birefnet_session()
    except Exception:
        pass
    print(f"[Batch Complete] total={wall_total_s:.2f}s | stills_avg={stills_avg:.2f}s ({len(gen_stills)}) | anims_avg={anims_avg:.2f}s ({len(gen_anims)}) | rerolls={reroll_total} | gallery={gallery_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="General-purpose local Game Asset Studio CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="Generate AA 2D game sprites / concepts / variants")
    g.add_argument("--mode", choices=["concept", "style", "variant", "fast"], default=None)
    g.add_argument("--quant", choices=["auto", "q6", "q4", "nvfp4"], default=None)
    g.add_argument("--clip-device", choices=["default", "cpu"], default=None, help="CLIP text-encoder device (cpu avoids VRAM eviction of UNET between unique prompts)")
    g.add_argument("--steps", type=int, default=None)
    g.add_argument("--cfg", type=float, default=None)
    g.add_argument("--no-lightning", dest="no_lightning", action="store_true", default=None, help="Bypass Lightning LoRA for un-distilled PBR micro-detail (pair with --steps 20-24 --cfg 3.5)")
    g.add_argument("--lightning", dest="no_lightning", action="store_false", help="Enable Lightning LoRA (overrides profile noLightning=true)")
    g.add_argument("--easycache", type=float, default=None, help="Optional EasyCache reuse_threshold (e.g. 0.15; 0 disables)")
    g.add_argument("--compile", choices=["none", "inductor", "cudagraphs"], default=None, help="Optional TorchCompileModel backend")
    g.add_argument("--profile", type=Path, default=None, help="Optional JSON profile under profiles/")
    g.add_argument("--ref1", type=Path, default=None)
    g.add_argument("--ref2", type=Path, default=None)
    g.add_argument("--ref3", type=Path, default=None)
    g.add_argument("--prompt", required=True)
    g.add_argument("--raw-prompt", action="store_true", help="Do not prepend profile stylePrefix")
    g.add_argument("--negative", default=None)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--count", type=int, default=1)
    g.add_argument("--width", type=int, default=None)
    g.add_argument("--height", type=int, default=None)
    g.add_argument("--cutout", choices=["birefnet", "black", "none"], default=None)
    g.add_argument("--export-size", type=int, default=None)
    g.add_argument("--pad-margin", type=int, default=None)
    g.add_argument("--pixel-art", type=int, default=None, help="Enable pixel-art downsampling to NxN grid")
    g.add_argument("--pixel-colors", type=int, default=None)
    g.add_argument("--out", type=Path, default=STUDIO_ROOT / "output")
    g.add_argument("--name", default="sprite")
    g.add_argument("--url", default=DEFAULT_URL)
    g.set_defaults(func=cmd_generate)

    a = sub.add_parser("animate", help="Animate a 2D sprite into a transparent PNG sprite sheet + GIF via Wan 2.2")
    a.add_argument("--start", type=Path, required=True, help="Starting sprite PNG")
    a.add_argument("--end", type=Path, default=None, help="Optional ending sprite PNG (selects FLF2V; omit for I2V forward motion)")
    a.add_argument("--anim-mode", choices=["auto", "i2v", "flf2v"], default="auto")
    a.add_argument("--loop", action=argparse.BooleanOptionalAction, default=None)
    a.add_argument("--pingpong", action=argparse.BooleanOptionalAction, default=None, help="Mirror forward frames into a mathematically seamless loop")
    a.add_argument("--target-frames", type=int, default=16, help="Output frame count in final sprite sheet")
    a.add_argument("--prompt", required=True)
    a.add_argument(
        "--negative",
        default="camera pan, camera zoom, camera rotation, camera shake, morphing anatomy, melting armor, background texture change, flicker, motion blur, distortion, extra limbs, cropped frame",
    )
    a.add_argument("--width", type=int, help="Working width (1280 on Lite, 512 on upstream by default)")
    a.add_argument("--height", type=int, help="Working height (704 on Lite, 512 on upstream by default)")
    a.add_argument("--frames", type=int, default=17, help="Must be 4k + 1 (e.g. 17 -> 16 loop frames)")
    a.add_argument("--steps", type=int, default=None)
    a.add_argument("--cfg", type=float, default=None)
    a.add_argument("--shift", type=float, default=None)
    a.add_argument("--no-lightning", action="store_true", help="Disable 4-step Lightning (uses 20 steps CFG 3.5)")
    a.add_argument("--easycache", type=float, default=0.0, help="Optional EasyCache reuse_threshold for Wan 2.2 steps (0 disables)")
    a.add_argument("--clip-device", choices=["default", "cpu"], default=None, help="CLIP text-encoder device (default GPU or cpu RAM)")
    a.add_argument("--seed", type=int, default=701)
    a.add_argument("--fps", type=int, default=12)
    a.add_argument("--cell-size", type=int, default=256)
    a.add_argument("--cols", type=int, default=4)
    a.add_argument("--anchor", choices=["bottom-center", "center"], default="bottom-center")
    a.add_argument("--cutout", choices=["birefnet", "black", "none"], default="birefnet")
    a.add_argument("--bg-hex", help="Uniform matte backdrop color used during video synthesis")
    a.add_argument("--pad-margin", type=int, default=12)
    a.add_argument("--pixel-art", type=int, default=0)
    a.add_argument("--pixel-colors", type=int, default=48)
    a.add_argument(
        "--clean-stray-islands",
        choices=["auto", "off", "strict"],
        default="auto",
        help="Cell alpha island cleanup: auto (keeps sparks/lightning/props, strips matte ghosts & saves _sheet_uncleaned.png), off, or strict",
    )
    a.add_argument("--keep-raw-frames", action="store_true")
    a.add_argument(
        "--video-backend",
        default="wan2.2",
        help="Local video backend: wan2.2-5b (Lite default), wan2.2 (upstream default), minimax_h3, ltx_video, or custom_workflow",
    )
    a.add_argument(
        "--video-workflow",
        default="",
        help="Optional saved workflow template ID or path to a ComfyUI Export (API) JSON file",
    )
    a.add_argument(
        "--sync-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically attach synchronized audio generated by MiniMax H3 / custom workflows onto the animation timeline",
    )
    a.add_argument(
        "--source-fps",
        type=float,
        default=None,
        help="Explicit source frame rate for custom PNG-sequence workflows with synced audio (video containers auto-detect FPS/timestamps)",
    )
    a.add_argument("--out", type=Path, default=STUDIO_ROOT / "output")
    a.add_argument("--name", default="anim")
    a.add_argument("--url", default=DEFAULT_URL)
    a.set_defaults(func=cmd_animate)

    b = sub.add_parser("batch", help="Run a manifest batch grouped by model with persistent BiRefNet & Two-Phase Wan 2.2")
    b.add_argument("manifest", type=Path, help="Path to JSON batch manifest")
    b.add_argument("--skip-existing", action="store_true", help="Skip items whose target outputs already exist")
    b.add_argument("--two-phase-cond", action=argparse.BooleanOptionalAction, default=True, help="Pre-encode unique prompts once in Phase A so sampling runs with zero TE VRAM swaps")
    b.add_argument("--batch-size", type=int, default=4, help="Micro-batch size for concept stills sharing sampler settings (default 4)")
    b.add_argument("--auto-reroll", type=int, default=1, help="Automatic reroll attempts for edge-clipped silhouettes using cached conditioning (0 disables)")
    b.add_argument("--two-phase-wan", action=argparse.BooleanOptionalAction, default=True, help="Batch Wan 2.2 High-Noise then Low-Noise separately to avoid per-item UNET swaps")
    b.add_argument("--async-cutout", action=argparse.BooleanOptionalAction, default=False, help="Overlap BiRefNet cutouts asynchronously behind ComfyUI generation (disabled by default to avoid GPU/RAM contention)")
    b.add_argument("--summary-out", type=Path, default=None, help="Optional summary JSON output path")
    b.add_argument("--url", default=DEFAULT_URL)
    b.set_defaults(func=cmd_batch)
    return parser


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(line_buffering=True)
            except Exception:
                pass
        if hasattr(sys.stderr, "reconfigure"):
            try:
                sys.stderr.reconfigure(line_buffering=True)
            except Exception:
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
