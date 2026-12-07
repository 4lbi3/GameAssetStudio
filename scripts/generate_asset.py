#!/usr/bin/env python3
"""CLI client for Sovereign Reach local ComfyUI Docker asset generation.

Supports Apache 2.0 multi-reference image editing engines:
- qwen2511: Qwen-Image-Edit-2511 Q4_K_M GGUF (fast 4-step Lightning or quality 20-step)
- flux2klein: FLUX.2 [klein] 4B distilled multi-reference editor (4-step)

Preprocesses RGBA sprites onto solid #000000 1024x1024 canvases before upload,
submits ComfyUI API graphs, downloads generated PNGs, optionally renders
multi-seed contact sheets, and optionally tests transparent 256x256 cutouts.
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import random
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


DEFAULT_URL = "http://127.0.0.1:8188"
INTERIOR_BLACK_MAX = 8
MIN_INTERIOR_HOLE_FRACTION = 0.015


def prepare_reference_image(src_path: Path, target_size: int = 1024, fill_rgb: tuple[int, int, int] = (0, 0, 0), margin_ratio: float = 0.08) -> Image.Image:
    """Convert any RGBA/RGB sprite into a square RGB image on pure #000000 background."""
    with Image.open(src_path) as im:
        rgba = im.convert("RGBA")
        # Composite onto solid black so semi-transparent anti-aliased edges stay clean
        bg = Image.new("RGBA", rgba.size, (*fill_rgb, 255))
        bg.alpha_composite(rgba)
        rgb = bg.convert("RGB")

    # If small asset (e.g. 256x256 unit/shipset sprite), scale crisply onto 1024x1024 with small safe margin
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


def http_json(url: str, data: dict | None = None, timeout: int = 30) -> dict:
    req = urllib.request.Request(url)
    body = None
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=body, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_image(base_url: str, image_path: Path, upload_name: str) -> str:
    """Upload a local PNG into ComfyUI's input directory via /upload/image."""
    boundary = f"----SRBoundary{uuid.uuid4().hex}"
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
    payload = b"".join(parts)
    req = urllib.request.Request(f"{base_url}/upload/image", data=payload, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return res["name"]


def build_qwen2511_prompt(
    uploaded_refs: list[str],
    prompt_text: str,
    negative_text: str,
    seed: int,
    mode: str,
    width: int,
    height: int,
    prefix: str,
) -> dict:
    """Build ComfyUI API prompt graph matching official image_qwen_image_edit_2511 template."""
    steps = 4 if mode == "fast" else 20
    cfg = 1.0 if mode == "fast" else 4.0

    graph: dict[str, dict] = {
        "1": {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": "qwen-image-edit-2511-Q4_K_M.gguf"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "type": "qwen_image",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "qwen_image_vae.safetensors"},
        },
        "4": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": 3.1},
        },
        "5": {
            "class_type": "CFGNorm",
            "inputs": {"model": ["4", 0], "strength": 1.0},
        },
    }

    model_ref = ["5", 0]
    if mode == "fast":
        graph["6"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["5", 0],
                "lora_name": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
                "strength_model": 1.0,
            },
        }
        model_ref = ["6", 0]

    ref_nodes: list[str] = []
    for idx, ref_name in enumerate(uploaded_refs[:3]):
        nid = str(10 + idx)
        graph[nid] = {
            "class_type": "LoadImage",
            "inputs": {"image": ref_name},
        }
        ref_nodes.append(nid)

    if ref_nodes:
        graph["20"] = {
            "class_type": "FluxKontextImageScale",
            "inputs": {"image": [ref_nodes[0], 0]},
        }
        graph["21"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["20", 0], "vae": ["3", 0]},
        }
        latent_ref = ["21", 0]
    else:
        graph["21"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }
        latent_ref = ["21", 0]

    def encode_inputs(text: str) -> dict:
        inp: dict = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": text,
        }
        if len(ref_nodes) >= 1:
            inp["image1"] = ["20", 0]
        if len(ref_nodes) >= 2:
            inp["image2"] = [ref_nodes[1], 0]
        if len(ref_nodes) >= 3:
            inp["image3"] = [ref_nodes[2], 0]
        return inp

    graph["30"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": encode_inputs(prompt_text),
    }
    graph["31"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": encode_inputs(negative_text),
    }
    graph["32"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {
            "conditioning": ["30", 0],
            "reference_latents_method": "index_timestep_zero",
        },
    }
    graph["33"] = {
        "class_type": "FluxKontextMultiReferenceLatentMethod",
        "inputs": {
            "conditioning": ["31", 0],
            "reference_latents_method": "index_timestep_zero",
        },
    }
    graph["40"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["32", 0],
            "negative": ["33", 0],
            "latent_image": latent_ref,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    graph["41"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["40", 0], "vae": ["3", 0]},
    }
    graph["42"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["41", 0], "filename_prefix": prefix},
    }
    return graph


def build_flux2klein_prompt(
    uploaded_refs: list[str],
    prompt_text: str,
    negative_text: str,
    seed: int,
    mode: str,
    width: int,
    height: int,
    prefix: str,
) -> dict:
    """Build ComfyUI API prompt graph matching official image_flux2_klein_image_edit_4b_distilled template."""
    # Distilled FLUX.2-klein-4b uses 4 steps at cfg=1.0; allow slight bump in quality mode if requested.
    steps = 4 if mode == "fast" else 8

    graph: dict[str, dict] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "flux-2-klein-4b.safetensors", "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": os.environ.get("STUDIO_FLUX_VAE") or "flux2-vae.safetensors"},
        },
        "10": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": prompt_text},
        },
        "11": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["10", 0]},
        },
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
                "upscale_method": "nearest-exact",
                "megapixels": 1.0,
                "resolution_steps": 1,
            },
        }
        graph[enc_id] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": [scale_id, 0], "vae": ["3", 0]},
        }
        graph[pos_lat_id] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": pos_ref, "latent": [enc_id, 0]},
        }
        graph[neg_lat_id] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": neg_ref, "latent": [enc_id, 0]},
        }
        pos_ref = [pos_lat_id, 0]
        neg_ref = [neg_lat_id, 0]

    graph["50"] = {
        "class_type": "EmptyFlux2LatentImage",
        "inputs": {"width": width, "height": height, "batch_size": 1},
    }
    graph["51"] = {
        "class_type": "Flux2Scheduler",
        "inputs": {"steps": steps, "width": width, "height": height},
    }
    graph["52"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "euler"},
    }
    graph["53"] = {
        "class_type": "CFGGuider",
        "inputs": {"model": ["1", 0], "positive": pos_ref, "negative": neg_ref, "cfg": 1.0},
    }
    graph["54"] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": seed},
    }
    graph["55"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["54", 0],
            "guider": ["53", 0],
            "sampler": ["52", 0],
            "sigmas": ["51", 0],
            "latent_image": ["50", 0],
        },
    }
    graph["56"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["55", 0], "vae": ["3", 0]},
    }
    graph["57"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["56", 0], "filename_prefix": prefix},
    }
    return graph


def wait_for_prompt(base_url: str, prompt_id: str, timeout_s: int = 600) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        hist = http_json(f"{base_url}/history/{prompt_id}", timeout=15)
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(status, indent=2)}")
            if entry.get("outputs"):
                return entry
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting {timeout_s}s for ComfyUI prompt {prompt_id}")


def download_output_image(base_url: str, file_info: dict, dest_path: Path) -> None:
    params = urllib.parse.urlencode({
        "filename": file_info["filename"],
        "subfolder": file_info.get("subfolder", ""),
        "type": file_info.get("type", "output"),
    })
    with urllib.request.urlopen(f"{base_url}/view?{params}", timeout=30) as resp:
        dest_path.write_bytes(resp.read())


# --- Cutout preview helpers mirroring compile_generated_groundset.py ---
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


def compile_cutout_preview(raw_path: Path, out_path: Path, target_size: int = 256, bg_thresh: int = 16, pad_margin: int = 10) -> Path:
    """Extract centered RGBA sprite onto transparent 256x256 canvas using border flood cutout."""
    with Image.open(raw_path) as im:
        rgba_in = im.convert("RGBA")
    arr_orig = np.array(rgba_in)
    corners = arr_orig[[2, 2, -3, -3], [2, -3, 2, -3], :3]
    fill_px = (255, 255, 255, 255) if (arr_orig[:, :, 3].min() == 255 and corners.min() > 190) else (0, 0, 0, 255)
    pad = 36
    padded = Image.new("RGBA", (rgba_in.width + pad * 2, rgba_in.height + pad * 2), fill_px)
    padded.paste(rgba_in, (pad, pad))

    arr = np.array(padded)
    rgb = arr[:, :, :3]
    maximum = rgb.max(2)
    minimum = rgb.min(2)
    white = corners.min() > 190
    background = ((minimum > 218) & ((maximum.astype(int) - minimum) < 32)) if white else (maximum < bg_thresh)
    exterior = _border_region(background)
    hull_pixels = int((~exterior).sum())
    near_black = (maximum <= INTERIOR_BLACK_MAX) & ~exterior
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

    rgb_crop.thumbnail((target_size - pad_margin * 2, target_size - pad_margin * 2), Image.Resampling.LANCZOS)
    fit = rgb_crop.size
    ox = (target_size - fit[0]) // 2
    oy = (target_size - fit[1]) // 2

    canvas_rgb = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    canvas_a = np.zeros((target_size, target_size), dtype=np.uint8)
    canvas_h = np.zeros((target_size, target_size), dtype=bool)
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
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def make_contact_sheet(paths: list[Path], seeds: list[int], dest_path: Path) -> None:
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
        with Image.open(p) as im:
            thumb = im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y))
        draw.text((x + 6, y + tile + 6), f"seed={s}  ({p.name})", fill=(230, 220, 190))
    sheet.save(dest_path, "PNG")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate local Sovereign Reach 2D assets via ComfyUI Docker.")
    parser.add_argument("--engine", choices=["qwen2511", "flux2klein"], default="qwen2511")
    parser.add_argument("--mode", choices=["fast", "quality"], default="fast")
    parser.add_argument("--ref1", type=Path, default=None, help="Primary layout/silhouette reference image (image1)")
    parser.add_argument("--ref2", type=Path, default=None, help="Secondary faction style reference image (image2)")
    parser.add_argument("--ref3", type=Path, default=None, help="Optional tertiary reference image (image3)")
    parser.add_argument("--prompt", required=True, help="Positive edit/generation prompt")
    parser.add_argument("--negative", default="", help="Optional negative prompt (qwen2511 quality mode)")
    parser.add_argument("--seed", type=int, default=42, help="Starting random seed (-1 for random)")
    parser.add_argument("--count", type=int, default=1, help="Number of seed variations to render")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "output")
    parser.add_argument("--name", default="asset")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--compile-preview", action="store_true", help="Also write a 256x256 transparent cutout preview")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    args.out.mkdir(parents=True, exist_ok=True)

    # Verify ComfyUI server is reachable
    try:
        http_json(f"{base_url}/system_stats", timeout=5)
    except Exception as exc:
        print(f"ERROR: Could not reach ComfyUI at {base_url}. Run Start-Studio.cmd first. ({exc})", file=sys.stderr)
        return 1

    # Preprocess and upload references cleanly onto pure #000000 canvases
    refs_raw = [p for p in [args.ref1, args.ref2, args.ref3] if p is not None]
    uploaded_names: list[str] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, ref_path in enumerate(refs_raw, start=1):
            if not ref_path.is_file():
                raise FileNotFoundError(f"Reference image not found: {ref_path}")
            prep = prepare_reference_image(ref_path, target_size=max(args.width, args.height))
            stage_path = tmp_root / f"ref_{idx}_{uuid.uuid4().hex[:8]}.png"
            prep.save(stage_path, "PNG")
            uploaded = upload_image(base_url, stage_path, stage_path.name)
            uploaded_names.append(uploaded)

    base_seed = random.randint(1, 2**31 - 1) if args.seed < 0 else args.seed
    saved_paths: list[Path] = []
    used_seeds: list[int] = []
    timings: list[dict] = []

    for i in range(args.count):
        seed = base_seed + i * 1009
        used_seeds.append(seed)
        prefix = f"{args.name}_{args.engine}_{args.mode}_s{seed}"
        if args.engine == "qwen2511":
            graph = build_qwen2511_prompt(uploaded_names, args.prompt, args.negative, seed, args.mode, args.width, args.height, prefix)
        else:
            graph = build_flux2klein_prompt(uploaded_names, args.prompt, args.negative, seed, args.mode, args.width, args.height, prefix)

        client_id = uuid.uuid4().hex
        t0 = time.perf_counter()
        vram_before = query_gpu_mem_used_mb()
        resp = http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": client_id}, timeout=30)
        prompt_id = resp["prompt_id"]
        entry = wait_for_prompt(base_url, prompt_id, timeout_s=600)
        elapsed = time.perf_counter() - t0
        vram_after = query_gpu_mem_used_mb()

        out_files = []
        for node_out in entry.get("outputs", {}).values():
            out_files.extend(node_out.get("images", []))
        if not out_files:
            raise RuntimeError(f"No images produced for prompt {prompt_id}")

        dest_name = f"{args.name}_{args.engine}_{args.mode}_s{seed}.png"
        dest_path = args.out / dest_name
        download_output_image(base_url, out_files[0], dest_path)
        saved_paths.append(dest_path)

        cutout_path = None
        if args.compile_preview:
            cutout_path = args.out / f"{args.name}_{args.engine}_{args.mode}_s{seed}_cutout256.png"
            compile_cutout_preview(dest_path, cutout_path)

        rec = {
            "seed": seed,
            "elapsed_s": round(elapsed, 2),
            "vram_before_mb": vram_before,
            "vram_after_mb": vram_after,
            "output": str(dest_path),
            "cutout256": str(cutout_path) if cutout_path else None,
        }
        timings.append(rec)
        print(f"[{i+1}/{args.count}] {dest_name} | {elapsed:.2f}s | GPU mem: {vram_after} MiB")

    if len(saved_paths) > 1:
        sheet_path = args.out / f"{args.name}_{args.engine}_{args.mode}_sheet.png"
        make_contact_sheet(saved_paths, used_seeds, sheet_path)
        print(f"Contact sheet: {sheet_path}")

    meta_path = args.out / f"{args.name}_{args.engine}_{args.mode}_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "engine": args.engine,
                "mode": args.mode,
                "refs": [str(p) for p in refs_raw],
                "prompt": args.prompt,
                "runs": timings,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Metadata written: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
