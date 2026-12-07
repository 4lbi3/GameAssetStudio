#!/usr/bin/env python3
"""Cross-platform model & workflow downloader for GameAssetStudio (Windows / Linux / macOS).

The laptop preset uses the native Studio installer with SHA-256 verification.
The upstream presets use the standard library with HTTP Range resume and size checks.

Presets:
  laptop    (~6.20 GiB): Klein 4 stills, reference edits and optional Real-ESRGAN upscaling.
  starter   (~37 GB) : RTX 30/40/50 12 GB+ VRAM starter pack (Qwen-2512 Q4_K_M + Qwen-Edit Q4_K_M +
                       8-step/4-step Lightning LoRAs + Qwen TE/VAE + BiRefNet RGBA cutout).
  blackwell (~35 GB) : RTX 50-series native FP4 pack (Qwen-2512 NVFP4 + Qwen-Edit NVFP4 +
                       8-step/4-step Lightning LoRAs + Qwen TE/VAE + BiRefNet RGBA cutout).
  anim       (+35 GB) : Wan 2.2 14B FP8 sprite & VFX flipbook animation models (Apache 2.0).
  minimax_h3 (+39 GB) : Official Comfy-Org MiniMax H3 FL2VA + 32 kHz Stereo Audio + 8-step Turbo LoRA
                        (MiniMax H3 community license — verify commercial/regional terms).
  full      (~145 GB) : Starter + AA Q6_K + Blackwell NVFP4 + FLUX.2 Klein + Wan 2.2 animations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent

DOWNLOADS: list[dict[str, Any]] = [
    # --- Core Qwen-Image-Edit-2511 & shared Qwen TE/VAE (Apache 2.0) ---
    {
        "id": "edit_q4",
        "group": "core",
        "presets": {"starter", "full"},
        "name": "Qwen-Image-Edit-2511 Q4_K_M GGUF (Apache 2.0)",
        "url": "https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/resolve/main/qwen-image-edit-2511-Q4_K_M.gguf",
        "rel_dest": "unet/qwen-image-edit-2511-Q4_K_M.gguf",
        "expected_bytes": 12842830432,
    },
    {
        "id": "qwen_te",
        "group": "core",
        "presets": {"starter", "blackwell", "full"},
        "name": "Qwen 2.5 VL 7B FP8 Scaled Text Encoder (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "rel_dest": "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "expected_bytes": 9384670680,
    },
    {
        "id": "qwen_vae",
        "group": "core",
        "presets": {"starter", "blackwell", "full"},
        "name": "Qwen Image VAE (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors",
        "rel_dest": "vae/qwen_image_vae.safetensors",
        "expected_bytes": 253806246,
    },
    {
        "id": "edit_lora4",
        "group": "core",
        "presets": {"starter", "blackwell", "full"},
        "name": "Qwen-Image-Edit-2511 Lightning 4-Steps LoRA (Apache 2.0)",
        "url": "https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        "rel_dest": "loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        "expected_bytes": 849608296,
    },
    # --- AA Q6_K + 8-Step Lightning LoRAs (Apache 2.0) ---
    {
        "id": "edit_q6",
        "group": "aa",
        "presets": {"full"},
        "name": "Qwen-Image-Edit-2511 Q6_K GGUF (Apache 2.0)",
        "url": "https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/resolve/main/qwen-image-edit-2511-Q6_K.gguf",
        "rel_dest": "unet/qwen-image-edit-2511-Q6_K.gguf",
        "expected_bytes": 17947757152,
    },
    {
        "id": "edit_lora8",
        "group": "aa",
        "presets": {"starter", "blackwell", "full"},
        "name": "Qwen-Image-Edit-2511 Lightning 8-Steps LoRA (Apache 2.0)",
        "url": "https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
        "rel_dest": "loras/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
        "expected_bytes": 849608296,
    },
    {
        "id": "concept_q6",
        "group": "aa",
        "presets": {"full"},
        "name": "Qwen-Image-2512 Q6_K GGUF Text-to-Image (Apache 2.0)",
        "url": "https://huggingface.co/unsloth/Qwen-Image-2512-GGUF/resolve/main/qwen-image-2512-Q6_K.gguf",
        "rel_dest": "unet/qwen-image-2512-Q6_K.gguf",
        "expected_bytes": 17948936736,
    },
    {
        "id": "concept_lora8",
        "group": "aa",
        "presets": {"starter", "blackwell", "full"},
        "name": "Qwen-Image-2512 Lightning 8-Steps LoRA (Apache 2.0)",
        "url": "https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning/resolve/main/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors",
        "rel_dest": "loras/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors",
        "expected_bytes": 849608296,
    },
    # --- Portable Q4_K_M Concept (RTX 30/40/50 12GB+ VRAM) ---
    {
        "id": "concept_q4",
        "group": "fast_q4",
        "presets": {"starter", "full"},
        "name": "Qwen-Image-2512 Q4_K_M GGUF Text-to-Image (Apache 2.0)",
        "url": "https://huggingface.co/unsloth/Qwen-Image-2512-GGUF/resolve/main/qwen-image-2512-Q4_K_M.gguf",
        "rel_dest": "unet/qwen-image-2512-Q4_K_M.gguf",
        "expected_bytes": 13299575328,
    },
    # --- Blackwell Native NVFP4 (RTX 50-series) ---
    {
        "id": "concept_nvfp4",
        "group": "fast_nvfp4",
        "presets": {"blackwell", "full"},
        "name": "Qwen-Image-2512 NVFP4 Blackwell Native (Apache 2.0)",
        "url": "https://huggingface.co/Hippotes/Qwen-Image-2512-quants/resolve/main/qwen-image-2512-nvfp4.safetensors",
        "rel_dest": "diffusion_models/qwen-image-2512-nvfp4.safetensors",
        "expected_bytes": 11640471482,
    },
    {
        "id": "edit_nvfp4",
        "group": "fast_nvfp4",
        "presets": {"blackwell", "full"},
        "name": "Qwen-Image-Edit-2511 NVFP4 Blackwell Native (Apache 2.0)",
        "url": "https://huggingface.co/naxneri/Qwen_image_edit_2511_nvfp4/resolve/main/qwen_image_edit_2511_nvfp4.safetensors",
        "rel_dest": "diffusion_models/qwen_image_edit_2511_nvfp4.safetensors",
        "expected_bytes": 11640471562,
    },
    # --- MIT BiRefNet Cutout ---
    {
        "id": "birefnet",
        "group": "birefnet",
        "presets": {"starter", "blackwell", "full"},
        "name": "BiRefNet General Epoch 244 ONNX (MIT License)",
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
        "rel_dest": "birefnet/BiRefNet-general-epoch_244.onnx",
        "expected_bytes": 972666916,
    },
    # --- Fast FLUX.2 [klein] 4B (Apache 2.0) ---
    {
        "id": "flux_klein",
        "game_asset_use": "compatible",
        "group": "flux",
        "presets": {"full"},
        "name": "FLUX.2 [klein] 4B Diffusion Model (Apache 2.0)",
        "url": "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/flux-2-klein-4b.safetensors",
        "rel_dest": "diffusion_models/flux-2-klein-4b.safetensors",
        "expected_bytes": 7751105712,
    },
    {
        "id": "flux_te",
        "group": "flux",
        "presets": {"full"},
        "name": "Qwen 3 4B Text Encoder for FLUX.2 Klein (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors",
        "rel_dest": "text_encoders/qwen_3_4b.safetensors",
        "expected_bytes": 8044982048,
    },
    {
        "id": "flux_vae",
        "group": "flux",
        "presets": {"full"},
        "name": "FLUX.2 VAE (flux2-dev repack, license unverified)",
        "url": "https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors",
        "rel_dest": "vae/flux2-vae.safetensors",
        "expected_bytes": 336213556,
    },
    # Optional compact FLUX.2 autoencoder. ComfyUI loads the pair as "taef2".
    {
        "id": "flux_tiny_encoder",
        "group": "flux_tiny_vae",
        "presets": set(),
        "name": "FLUX.2 tiny image encoder (TAEF2, MIT)",
        "reviewed_license": "MIT",
        "game_asset_use": "compatible",
        "source": "https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2",
        "url": "https://raw.githubusercontent.com/madebyollin/taesd/fdbae2df989db95761f482efb8977e1182fb68d2/taef2_encoder.pth",
        "rel_dest": "vae_approx/taef2_encoder.pth",
        "expected_bytes": 2704692,
    },
    {
        "id": "flux_tiny_decoder",
        "group": "flux_tiny_vae",
        "presets": set(),
        "name": "FLUX.2 tiny image decoder (TAEF2, MIT)",
        "reviewed_license": "MIT",
        "game_asset_use": "compatible",
        "source": "https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2",
        "url": "https://raw.githubusercontent.com/madebyollin/taesd/fdbae2df989db95761f482efb8977e1182fb68d2/taef2_decoder.pth",
        "rel_dest": "vae_approx/taef2_decoder.pth",
        "expected_bytes": 2704756,
    },
    # --- Wan 2.2 14B FP8 Animation Suite (Apache 2.0) ---
    {
        "id": "wan_hi_fp8",
        "group": "anim",
        "presets": {"anim", "full"},
        "name": "Wan 2.2 I2V/FLF2V 14B High-Noise FP8 Scaled (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "rel_dest": "diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "expected_bytes": 14294742832,
    },
    {
        "id": "wan_lo_fp8",
        "group": "anim",
        "presets": {"anim", "full"},
        "name": "Wan 2.2 I2V/FLF2V 14B Low-Noise FP8 Scaled (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "rel_dest": "diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "expected_bytes": 14294742832,
    },
    {
        "id": "wan_lora_hi",
        "group": "anim",
        "presets": {"anim", "full"},
        "name": "Wan 2.2 I2V LightX2V 4-Steps LoRA High-Noise (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "rel_dest": "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "expected_bytes": 1226977424,
    },
    {
        "id": "wan_lora_lo",
        "group": "anim",
        "presets": {"anim", "full"},
        "name": "Wan 2.2 I2V LightX2V 4-Steps LoRA Low-Noise (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "rel_dest": "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "expected_bytes": 1226977424,
    },
    {
        "id": "wan_te",
        "group": "anim",
        "presets": {"anim", "full"},
        "name": "Wan UMT5-XXL FP8 Scaled Text Encoder (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "rel_dest": "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "expected_bytes": 6735906897,
    },
    {
        "id": "wan_vae",
        "group": "anim",
        "presets": {"anim", "full"},
        "name": "Wan 2.1 Video VAE (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
        "rel_dest": "vae/wan_2.1_vae.safetensors",
        "expected_bytes": 253815318,
    },
    # --- Optional Blackwell Wan 2.2 NVFP4 ---
    {
        "id": "wan_hi_nvfp4",
        "group": "anim_nvfp4",
        "presets": set(),
        "name": "Wan 2.2 I2V 14B High-Noise NVFP4 Mixed",
        "url": "https://huggingface.co/GitMylo/Wan_2.2_nvfp4/resolve/main/wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors",
        "rel_dest": "diffusion_models/wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors",
        "expected_bytes": 10535921496,
    },
    {
        "id": "wan_lo_nvfp4",
        "group": "anim_nvfp4",
        "presets": set(),
        "name": "Wan 2.2 I2V 14B Low-Noise NVFP4 Mixed",
        "url": "https://huggingface.co/GitMylo/Wan_2.2_nvfp4/resolve/main/wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors",
        "rel_dest": "diffusion_models/wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors",
        "expected_bytes": 10535921496,
    },
    # --- Optional Motion/Depth Control ---
    {
        "id": "qwen_depth_control",
        "group": "control",
        "presets": set(),
        "name": "Qwen-Image Depth DiffSynth ControlNet Patch (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Qwen-Image-DiffSynth-ControlNets/resolve/main/split_files/model_patches/qwen_image_depth_diffsynth_controlnet.safetensors",
        "rel_dest": "model_patches/qwen_image_depth_diffsynth_controlnet.safetensors",
        "expected_bytes": 2266838080,
    },
    {
        "id": "wan_fun_hi",
        "group": "control",
        "presets": set(),
        "name": "Wan 2.2 Fun Control 14B High-Noise FP8 Scaled (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_fun_control_high_noise_14B_fp8_scaled.safetensors",
        "rel_dest": "diffusion_models/wan2.2_fun_control_high_noise_14B_fp8_scaled.safetensors",
        "expected_bytes": 14296064656,
    },
    {
        "id": "wan_fun_lo",
        "group": "control",
        "presets": set(),
        "name": "Wan 2.2 Fun Control 14B Low-Noise FP8 Scaled (Apache 2.0)",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_fun_control_low_noise_14B_fp8_scaled.safetensors",
        "rel_dest": "diffusion_models/wan2.2_fun_control_low_noise_14B_fp8_scaled.safetensors",
        "expected_bytes": 14296064656,
    },
    # --- Optional MiniMax H3 Video + Native 32 kHz Stereo Audio Suite (MiniMax H3 Community License) ---
    {
        "id": "h3_audio_vae",
        "group": "minimax_h3",
        "presets": {"minimax_h3"},
        "name": "MiniMax H3 Stereo Audio VAE FP32 (MiniMax H3 Community License)",
        "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors",
        "rel_dest": "vae/minimax_h3_audio_vae_fp32.safetensors",
        "expected_bytes": 605254808,
    },
    {
        "id": "h3_video_vae",
        "group": "minimax_h3",
        "presets": {"minimax_h3"},
        "name": "MiniMax H3 Video VAE INT8 ConvRot (MiniMax H3 Community License)",
        "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "rel_dest": "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "expected_bytes": 2811065184,
    },
    {
        "id": "h3_turbo_8step",
        "group": "minimax_h3",
        "presets": {"minimax_h3"},
        "name": "MiniMax H3 FL2V Turbo 8-Step LoRA BF16 (MiniMax H3 Community License)",
        "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "rel_dest": "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "expected_bytes": 1956193000,
    },
    {
        "id": "h3_qwen3vl_nvfp4",
        "group": "minimax_h3",
        "presets": {"minimax_h3"},
        "name": "MiniMax H3 Qwen3-VL 32B NVFP4 AWQ Text/Vision Encoder (MiniMax H3 Community License)",
        "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "rel_dest": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "expected_bytes": 15687142551,
    },
    {
        "id": "h3_fl2va_int8",
        "group": "minimax_h3",
        "presets": {"minimax_h3"},
        "name": "MiniMax H3 FL2VA Pruned INT8 ConvRot Diffusion Model (MiniMax H3 Community License)",
        "url": "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "rel_dest": "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "expected_bytes": 20970379616,
    },
]

WORKFLOWS: list[dict[str, str]] = [
    {
        "name": "Official ComfyUI Qwen-Image-Edit-2511 Workflow Template",
        "url": "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/templates/image_qwen_image_edit_2511.json",
        "dest": "workflows/image_qwen_image_edit_2511.json",
    },
    {
        "name": "Official ComfyUI Qwen-Image Concept Generation Workflow Template",
        "url": "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/templates/image_qwen_image.json",
        "dest": "workflows/image_qwen_image.json",
    },
    {
        "name": "Official ComfyUI FLUX.2-klein-4B Image Edit Workflow Template",
        "url": "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/templates/image_flux2_klein_image_edit_4b_distilled.json",
        "dest": "workflows/image_flux2_klein_image_edit_4b_distilled.json",
    },
    {
        "name": "Official ComfyUI Wan 2.2 14B First-Last Frame Video Workflow Template",
        "url": "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/templates/video_wan2_2_14B_flf2v.json",
        "dest": "workflows/video_wan2_2_14B_flf2v.json",
    },
]

VALID_GROUPS = ("all", "core", "aa", "flux", "flux_tiny_vae", "birefnet", "anim", "anim_nvfp4", "minimax_h3", "fast_q4", "fast_nvfp4", "control")
VALID_PRESETS = ("laptop", "starter", "blackwell", "anim", "minimax_h3", "full")


def select_items(preset: str | None, target: str | None) -> list[dict[str, Any]]:
    if preset:
        p = preset.strip().lower()
        return [it for it in DOWNLOADS if p in it["presets"]]
    t = (target or "starter").strip().lower()
    if t == "all":
        return [it for it in DOWNLOADS if it["group"] not in ("control", "minimax_h3", "flux_tiny_vae")]
    return [it for it in DOWNLOADS if it["group"] == t]


def _download_local_file(url: str, dest: Path, expected_bytes: int = 0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.is_file() else 0
    if expected_bytes > 0 and existing == expected_bytes:
        print(f"[OK] Already complete: {dest.name} ({existing:,} bytes)")
        return
    if expected_bytes > 0 and existing > expected_bytes:
        dest.unlink()
        existing = 0

    headers = {"User-Agent": "GameAssetStudio-ModelDownloader/1.0"}
    mode = "wb"
    if existing > 0:
        print(f"[RESUME] {dest.name} from {existing / (1024 ** 2):.1f} MiB...")
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
    else:
        print(f"[DOWNLOAD] {dest.name}...")

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        if existing > 0 and getattr(resp, "status", 200) == 200:
            mode = "wb"
            existing = 0
        with dest.open(mode) as fh:
            shutil.copyfileobj(resp, fh, length=4 * 1024 * 1024)

    actual = dest.stat().st_size
    if expected_bytes > 0 and actual != expected_bytes:
        raise RuntimeError(f"Size mismatch for {dest}: got {actual} bytes, expected {expected_bytes}")
    print(f"[VERIFIED] {dest.name} ({actual:,} bytes)")


def _download_in_docker(container: str, item: dict[str, Any]) -> None:
    rel = str(item["rel_dest"]).lstrip("/")
    docker_dest = f"/workspace/ComfyUI/models/{rel}"
    docker_parent = docker_dest.rsplit("/", 1)[0]
    expected = int(item["expected_bytes"])
    leaf = rel.rsplit("/", 1)[-1]

    subprocess.run(["docker", "exec", container, "mkdir", "-p", docker_parent], check=True)
    stat_res = subprocess.run(
        ["docker", "exec", container, "sh", "-c", f"stat -c %s '{docker_dest}' 2>/dev/null || echo -1"],
        capture_output=True,
        text=True,
        check=True,
    )
    existing = int(stat_res.stdout.strip() or "-1")
    if existing >= 0:
        if expected > 0 and existing == expected:
            print(f"[OK] Already complete in Docker: {leaf} ({existing:,} bytes)")
            return
        if expected > 0 and existing > expected:
            subprocess.run(["docker", "exec", container, "rm", "-f", docker_dest], check=True)
        else:
            print(f"[RESUME -> Docker] {leaf} ({existing / (1024 ** 2):.1f} MiB)...")
    else:
        print(f"[DOWNLOAD -> Docker] {item['name']}...")

    subprocess.run(
        [
            "docker", "exec", container,
            "curl", "-L", "-C", "-", "--fail", "--retry", "3", "--retry-delay", "5",
            "-o", docker_dest, str(item["url"]),
        ],
        check=True,
    )
    verify_res = subprocess.run(
        ["docker", "exec", container, "stat", "-c", "%s", docker_dest],
        capture_output=True,
        text=True,
        check=True,
    )
    actual = int(verify_res.stdout.strip())
    if expected > 0 and actual != expected:
        raise RuntimeError(f"Docker size mismatch for {docker_dest}: got {actual}, expected {expected}")
    print(f"[VERIFIED in Docker] {leaf} ({actual:,} bytes)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download GameAssetStudio models (Windows / Linux / macOS).")
    p.add_argument(
        "--preset",
        choices=VALID_PRESETS,
        default=None,
        help="Native default: laptop (Klein 4 + optional ESRGAN). Upstream bundles: starter (~37 GB), blackwell (~35 GB), anim (Wan 2.2 +35 GB), minimax_h3 (H3 + Stereo Audio +39 GB), full (combined visual models).",
    )
    p.add_argument(
        "--target",
        choices=VALID_GROUPS,
        default=None,
        help="Individual model group when --preset is not used.",
    )
    p.add_argument(
        "--in-docker",
        action="store_true",
        help="Download directly into the running game-asset-studio Docker container volume.",
    )
    p.add_argument("--container", default="game-asset-studio", help="Docker container name for --in-docker.")
    p.add_argument("--models-dir", type=Path, default=ROOT_DIR / "models", help="Local destination models directory.")
    p.add_argument("--laptop-file", action="append", metavar="ID", help="Install a specific file from the Lite catalog. Repeat to select several.")
    p.add_argument("--dry-run", action="store_true", help="Print selected files and total GB without downloading.")
    return p


def format_size(size: int) -> str:
    if size < 1024 ** 3:
        return f"{size / 1024 ** 2:.2f} MiB"
    return f"{size / 1024 ** 3:.2f} GiB"


def download_laptop(args):
    if args.in_docker:
        raise SystemExit("The laptop preset uses the native models directory.")
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    from studio_runtime.laptop_models import CORE_FILES, FILES

    keys = list(dict.fromkeys(args.laptop_file or CORE_FILES))
    if any(key not in FILES for key in keys):
        raise SystemExit("Valid laptop file IDs: " + ", ".join(FILES))
    total = sum(FILES[key].get("expected_bytes") or FILES[key]["estimated_bytes"] for key in keys)
    print(f"Selected {len(keys)} model files (about {format_size(total)}) [preset=laptop]")
    for key in keys:
        spec = FILES[key]
        size = spec.get("expected_bytes") or spec["estimated_bytes"]
        estimate = " estimated" if "estimated_bytes" in spec else ""
        print(f"  {spec['rel_dest']} ({format_size(size)}{estimate})")
    if args.dry_run:
        return 0
    import asyncio
    from studio_ui.laptop_library import LaptopLibrary

    async def install():
        library = LaptopLibrary(args.models_dir, args.models_dir / "audio")
        for key in keys:
            library.start(key)
            await library.tasks[key]
            if library.jobs[key]["phase"] != "complete":
                print(f"{key}: {library.jobs[key]['error']}", file=sys.stderr)
                return 1
            print(f"Verified {key}")
        return 0

    return asyncio.run(install())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.laptop_file and (args.target or args.in_docker or args.preset not in (None, "laptop")):
        raise SystemExit("--laptop-file requires the native laptop preset.")
    if args.preset == "laptop" or (args.preset is None and args.target is None and not args.in_docker):
        return download_laptop(args)
    preset = args.preset if (args.preset or not args.target) else None
    if preset is None and args.target is None:
        preset = "starter"
    items = select_items(preset or ("starter" if not args.target else None), args.target)
    total_bytes = sum(int(it["expected_bytes"]) for it in items)
    label = f"preset={preset or 'starter'}" if not args.target else f"target={args.target}"
    print(f"Selected {len(items)} model files ({format_size(total_bytes)}) [{label}]")

    if args.dry_run:
        for it in items:
            print(f"  - {it['rel_dest']} ({format_size(it['expected_bytes'])}) [{it['group']}]")
        return 0

    for wf in WORKFLOWS:
        wf_dest = ROOT_DIR / wf["dest"]
        _download_local_file(wf["url"], wf_dest, expected_bytes=0)

    for it in items:
        if args.in_docker:
            _download_in_docker(args.container, it)
        else:
            dest = Path(args.models_dir) / str(it["rel_dest"])
            _download_local_file(str(it["url"]), dest, int(it["expected_bytes"]))

    print("\nAll requested downloads verified successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
