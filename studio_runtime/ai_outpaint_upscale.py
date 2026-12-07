"""Local GPU AI Outpainting & Multi-Mode AI Upscaling (EPX/Nearest/Lanczos/Qwen-Edit) with Staging."""

from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

try:
    from studio_runtime import ai_inpaint, birefnet_cutout, laptop_models, projects, refinement, style_guide
except ImportError:
    import ai_inpaint  # type: ignore[no-redef]
    import birefnet_cutout  # type: ignore[no-redef]
    import laptop_models  # type: ignore[no-redef]
    import projects  # type: ignore[no-redef]
    import refinement  # type: ignore[no-redef]
    import style_guide  # type: ignore[no-redef]

ALLOWED_UPSCALE_MODES = ("pixel_nearest", "pixel_epx", "crisp_lanczos", "ai_detail", "esrgan")
ALLOWED_UPSCALE_FACTORS = (2, 4)
MAX_CANVAS_EDGE = 2048
MAX_COMFY_WORK_EDGE = 1280


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _round_mult16(val: int, lo: int = 256, hi: int = MAX_COMFY_WORK_EDGE) -> int:
    v = max(lo, min(hi, int(val)))
    return max(16, int(round(v / 16.0)) * 16)


def inspect_upscale_capabilities(models_dir: Path) -> dict[str, Any]:
    """Report supported pixel, algorithmic, and local ComfyUI Qwen/ESRGAN upscale capabilities honestly."""
    upscale_dir = models_dir / "upscale_models"
    esrgan_files: list[str] = []
    if laptop_models.active():
        selected = models_dir / laptop_models.FILES["realesr_anime"]["rel_dest"]
        if selected.is_file():
            esrgan_files.append(selected.name)
    elif upscale_dir.is_dir():
        esrgan_files = sorted(
            p.name for p in upscale_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".pth", ".safetensors", ".pt")
        )
    has_qwen_edit = (
        (models_dir / "diffusion_models" / "qwen_image_edit_2511_nvfp4.safetensors").is_file()
        or (models_dir / "unet" / "qwen-image-edit-2511-Q4_K_M.gguf").is_file()
        or (models_dir / "unet" / "qwen-image-edit-2511-Q6_K.gguf").is_file()
    )
    return {
        "ok": True,
        "modes": list(ALLOWED_UPSCALE_MODES),
        "factors": list(ALLOWED_UPSCALE_FACTORS),
        "pixel_epx_ready": True,
        "ai_detail_ready": True,
        "qwen_edit_model_present": has_qwen_edit,
        "esrgan_models_dir": str(upscale_dir),
        "esrgan_models": esrgan_files,
        "esrgan_ready": len(esrgan_files) > 0,
        "max_canvas_edge": MAX_CANVAS_EDGE,
    }


def _epx_2x(im: Image.Image) -> Image.Image:
    """Vectorized NumPy Scale2x (EPX) pixel-art scaler preserving exact palette colors and alpha edges."""
    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    packed = (
        (arr[:, :, 0].astype(np.uint32) << 24)
        | (arr[:, :, 1].astype(np.uint32) << 16)
        | (arr[:, :, 2].astype(np.uint32) << 8)
        | arr[:, :, 3].astype(np.uint32)
    )
    pad = np.pad(packed, 1, mode="edge")
    A = pad[:-2, 1:-1]
    B = pad[1:-1, 2:]
    C = pad[1:-1, :-2]
    D = pad[2:, 1:-1]
    P = packed

    cond = (C != B) & (D != A)
    E0 = np.where(cond & (C == A), A, P)
    E1 = np.where(cond & (A == B), B, P)
    E2 = np.where(cond & (C == D), C, P)
    E3 = np.where(cond & (D == B), D, P)

    out_p = np.empty((h * 2, w * 2), dtype=np.uint32)
    out_p[0::2, 0::2] = E0
    out_p[0::2, 1::2] = E1
    out_p[1::2, 0::2] = E2
    out_p[1::2, 1::2] = E3

    out = np.empty((h * 2, w * 2, 4), dtype=np.uint8)
    out[:, :, 0] = (out_p >> 24) & 255
    out[:, :, 1] = (out_p >> 16) & 255
    out[:, :, 2] = (out_p >> 8) & 255
    out[:, :, 3] = out_p & 255
    return Image.fromarray(out, "RGBA")


def upscale_pixel_epx(im: Image.Image, scale: int = 2) -> Image.Image:
    s = int(scale)
    if s not in ALLOWED_UPSCALE_FACTORS:
        raise ValueError(f"Unsupported scale {scale!r}; allowed: {ALLOWED_UPSCALE_FACTORS}")
    out = _epx_2x(im)
    if s == 4:
        out = _epx_2x(out)
    return out


def build_qwen_upscale_graph(
    uploaded_matte: str,
    prompt_text: str,
    negative_text: str,
    *,
    seed: int = 42101,
    tier: str = "fast8",
    quant: str = "auto",
    denoise: float = 0.32,
    clip_device: str = "default",
    prefix: str = "slice13_upscale",
    style_lora: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build low-denoise Qwen-Image-Edit-2511 ComfyUI detail-refinement graph."""
    is_pbr = str(tier or "fast8").strip().lower() == "pbr20"
    steps = 20 if is_pbr else 8
    cfg = 3.5 if is_pbr else 1.0
    lora_file = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"

    graph: dict[str, dict[str, Any]] = {
        "1": ai_inpaint._build_edit_unet_loader(quant),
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

    sl_name, sl_strength = ai_inpaint._extract_style_lora(style_lora)
    if sl_name:
        graph["6b"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_out,
                "lora_name": sl_name,
                "strength_model": sl_strength,
            },
        }
        model_out = ["6b", 0]

    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_matte}}
    graph["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["3", 0]}}
    graph["30"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt_text, "image1": ["10", 0]},
    }
    graph["31"] = {
        "class_type": "TextEncodeQwenImageEditPlus",
        "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": negative_text},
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
            "model": model_out,
            "positive": ["32", 0],
            "negative": ["33", 0],
            "latent_image": ["21", 0],
            "seed": int(seed),
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": max(0.15, min(0.65, float(denoise))),
        },
    }
    graph["41"] = {"class_type": "VAEDecode", "inputs": {"samples": ["40", 0], "vae": ["3", 0]}}
    graph["50"] = {"class_type": "SaveImage", "inputs": {"images": ["41", 0], "filename_prefix": prefix}}
    return graph


def build_qwen_upscale_from_cond_graph(
    uploaded_matte: str,
    pos_rel_path: str,
    neg_rel_path: str,
    *,
    seed: int = 42101,
    tier: str = "fast8",
    quant: str = "auto",
    denoise: float = 0.32,
    prefix: str = "slice13_upscale",
    style_lora: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Two-Phase Phase B upscale detail-refinement graph using cached CPU conditioning (no CLIPLoader swap)."""
    is_pbr = str(tier or "fast8").strip().lower() == "pbr20"
    steps = 20 if is_pbr else 8
    cfg = 3.5 if is_pbr else 1.0
    lora_file = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"

    graph: dict[str, dict[str, Any]] = {
        "1": ai_inpaint._build_edit_unet_loader(quant),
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

    sl_name, sl_strength = ai_inpaint._extract_style_lora(style_lora)
    if sl_name:
        graph["6b"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_out,
                "lora_name": sl_name,
                "strength_model": sl_strength,
            },
        }
        model_out = ["6b", 0]

    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_matte}}
    graph["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["3", 0]}}
    graph["32"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": pos_rel_path}}
    graph["33"] = {"class_type": "StudioLoadConditioningBatch", "inputs": {"rel_paths": neg_rel_path}}
    graph["40"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_out,
            "positive": ["32", 0],
            "negative": ["33", 0],
            "latent_image": ["21", 0],
            "seed": int(seed),
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": max(0.15, min(0.65, float(denoise))),
        },
    }
    graph["41"] = {"class_type": "VAEDecode", "inputs": {"samples": ["40", 0], "vae": ["3", 0]}}
    graph["50"] = {"class_type": "SaveImage", "inputs": {"images": ["41", 0], "filename_prefix": prefix}}
    return graph


def _resolve_project_directives(roots: dict[str, Path], ctx: dict[str, Any]) -> dict[str, Any] | None:
    projects_root = roots.get("projects_root")
    if projects_root is None:
        return None
    proj_id = ""
    if isinstance(ctx.get("kit"), dict):
        proj_id = str(ctx["kit"].get("project_id") or "").strip()
    elif ctx.get("target_type") in ("job_still", "job_animation"):
        mpath = Path(ctx["root_dir"]) / "manifest.json"
        if mpath.is_file():
            try:
                mraw = json.loads(mpath.read_text(encoding="utf-8"))
                proj_id = str(mraw.get("projectId") or mraw.get("project_id") or "").strip()
            except Exception:
                proj_id = ""
    if not proj_id:
        return None
    try:
        proj = projects.get_project(projects_root, proj_id)
        if proj:
            return style_guide.compile_style_directives(proj, asset_category="inpaint", roots=roots)
    except Exception:
        return None
    return None


def _build_edge_extended_context(orig: Image.Image, left: int, top: int, right: int, bottom: int, *, transparent_sprite: bool) -> Image.Image:
    new_w = orig.width + left + right
    new_h = orig.height + top + bottom
    if transparent_sprite:
        matte = Image.new("RGBA", (new_w, new_h), (*ai_inpaint.MATTE_RGB, 255))
        matte.alpha_composite(orig.convert("RGBA"), (left, top))
        return matte

    # Replicate outer border stripes cleanly so opaque outpainting starts without sharp seams
    arr = np.asarray(orig.convert("RGBA"), dtype=np.uint8)
    padded = np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode="edge")
    ext_im = Image.fromarray(padded, "RGBA").filter(ImageFilter.GaussianBlur(radius=6.0))
    ext_im.paste(orig.convert("RGBA"), (left, top))
    return ext_im


def stage_ai_outpaint(
    roots: dict[str, Path],
    staged_root: Path,
    target: dict[str, Any],
    *,
    expand_top: int = 0,
    expand_bottom: int = 0,
    expand_left: int = 0,
    expand_right: int = 0,
    prompt: str = "",
    negative_prompt: str = "",
    frame_index: int = 0,
    preserve_alpha_cutout: bool | None = None,
    feather_px: int = 0,
    denoise: float = 0.95,
    tier: str = "fast8",
    seed: int = 41101,
    style_lora: dict[str, Any] | None = None,
    comfy_url: str | None = None,
    simulate_offline: bool = False,
) -> dict[str, Any]:
    """Expand canvas by (top, bottom, left, right), outpaint outside borders, and preserve inner pixels bit-exact."""
    t0 = time.perf_counter()
    t_px = max(0, min(512, int(expand_top)))
    b_px = max(0, min(512, int(expand_bottom)))
    l_px = max(0, min(512, int(expand_left)))
    r_px = max(0, min(512, int(expand_right)))
    if (t_px + b_px + l_px + r_px) <= 0:
        raise ValueError("Outpaint requires at least one non-zero expansion margin")

    ctx = refinement._resolve_target_context(roots, target)
    orig_im, frames_all, _ = ai_inpaint._load_current_frame(ctx, frame_index)
    orig_im = orig_im.convert("RGBA")
    idx = max(0, min(len(frames_all) - 1, int(frame_index))) if ctx["is_sequence"] else 0
    source_sha256 = ai_inpaint._compute_target_source_sha256(ctx, idx)

    orig_w, orig_h = orig_im.size
    new_w = orig_w + l_px + r_px
    new_h = orig_h + t_px + b_px
    if new_w > MAX_CANVAS_EDGE or new_h > MAX_CANVAS_EDGE:
        raise ValueError(f"Outpainted size {new_w}x{new_h} exceeds maximum {MAX_CANVAS_EDGE}px edge limit")

    orig_arr = np.asarray(orig_im, dtype=np.uint8)
    is_sprite = bool(preserve_alpha_cutout) if preserve_alpha_cutout is not None else (float((orig_arr[:, :, 3] < 128).mean()) > 0.08)
    qa_warnings: list[str] = []
    if is_sprite:
        fg_mask = orig_arr[:, :, 3] > 20
        if fg_mask.any():
            ys_fg, xs_fg = np.where(fg_mask)
            left_gap = float(xs_fg.min()) / max(1, orig_w)
            right_gap = float(orig_w - 1 - int(xs_fg.max())) / max(1, orig_w)
            top_gap = float(ys_fg.min()) / max(1, orig_h)
            bottom_gap = float(orig_h - 1 - int(ys_fg.max())) / max(1, orig_h)
            if (
                (l_px > 0 and left_gap >= 0.20)
                or (r_px > 0 and right_gap >= 0.20)
                or (t_px > 0 and top_gap >= 0.20)
                or (b_px > 0 and bottom_gap >= 0.20)
            ):
                qa_warnings.append("excessive_empty_margin_before_outpaint")

    # Hard mask: 0 strictly inside original (l_px, t_px, l_px + orig_w, t_px + orig_h), 255 in expanded border
    hard_mask = np.full((new_h, new_w), 255, dtype=np.uint8)
    hard_mask[t_px:t_px + orig_h, l_px:l_px + orig_w] = 0

    before_padded = Image.new("RGBA", (new_w, new_h), (0, 0, 0, 0))
    before_padded.paste(orig_im, (l_px, t_px))

    eff_prompt = str(prompt or "").strip() or (
        "seamlessly extend subject edges, silhouette, cloak, shadow, or accessories cleanly matching existing art style"
        if is_sprite
        else "seamlessly extend environment scenery, lighting, atmosphere, and composition naturally"
    )
    eff_neg = str(negative_prompt or "").strip()
    directives = _resolve_project_directives(roots, ctx)
    eff_style_lora = style_lora if style_lora is not None else ((directives or {}).get("style_lora") if (directives and directives.get("active")) else None)
    if directives and directives.get("active"):
        eff_prompt, eff_neg = style_guide.inject_style_into_prompt(eff_prompt, eff_neg, directives, using_style_refs=False)

    ctx_im: Image.Image | None = None
    if simulate_offline:
        if is_sprite:
            gen_full = Image.new("RGBA", (new_w, new_h), (0, 0, 0, 0))
            # Extend subtle colored halo aura outside mask edge for unmistakable visual delta in tests
            edge_tint = np.asarray(before_padded, dtype=np.uint8)
            dil = np.asarray(before_padded.getchannel("A").filter(ImageFilter.MaxFilter(max(9, (l_px + r_px + t_px + b_px) // 8 * 2 + 1))), dtype=np.uint8)
            g_arr = edge_tint.copy()
            ring = (dil > 20) & (hard_mask > 0)
            g_arr[ring] = (72, 138, 212, 235)
            gen_full = Image.fromarray(g_arr, "RGBA")
        else:
            gen_full = _build_edge_extended_context(orig_im, l_px, t_px, r_px, b_px, transparent_sprite=False)
    else:
        base_url = (comfy_url or ai_inpaint.DEFAULT_COMFY_URL).rstrip("/")
        ctx_im = _build_edge_extended_context(orig_im, l_px, t_px, r_px, b_px, transparent_sprite=is_sprite)
        if laptop_models.active():
            work_w, work_h = laptop_models.image_size(new_w, new_h)
        else:
            scale_down = min(1.0, float(MAX_COMFY_WORK_EDGE) / float(max(new_w, new_h)))
            work_w = _round_mult16(int(round(new_w * scale_down)), lo=256)
            work_h = _round_mult16(int(round(new_h * scale_down)), lo=256)

        work_rgb = ctx_im.convert("RGB").resize((work_w, work_h), Image.Resampling.LANCZOS)
        work_mask = Image.fromarray(hard_mask, "L").resize((work_w, work_h), Image.Resampling.NEAREST).convert("RGB")
        b_rgb, b_msk = io.BytesIO(), io.BytesIO()
        work_rgb.save(b_rgb, "PNG", compress_level=1)
        work_mask.save(b_msk, "PNG", compress_level=1)
        matte_bytes = b_rgb.getvalue()

        tok = uuid.uuid4().hex[:8]
        up_rgb = ai_inpaint._upload_png_bytes(base_url, matte_bytes, f"outpaint_src_{tok}.png")
        up_msk = ai_inpaint._upload_png_bytes(base_url, b_msk.getvalue(), f"outpaint_msk_{tok}.png")

        if is_sprite:
            full_prompt = (
                f"Seamlessly outpaint and extend image1 outward into the masked border: {eff_prompt}, "
                "uniform flat solid #1B1E24 dark matte background around the extended subject, strictly preserve unmasked central artwork"
            )
        else:
            full_prompt = (
                f"Seamlessly outpaint and extend the artwork of image1 outward into the masked margins: {eff_prompt}, "
                "matching exact lighting, brushstroke style, palette, and perspective with zero visible border seam"
            )
        full_neg = ", ".join(filter(None, [eff_neg, "hard border seam, visible frame box, collage split, distorted inner artwork"]))

        ai_inpaint._release_cached_birefnet()
        if laptop_models.active():
            graph = ai_inpaint.build_lite_reference_edit([up_rgb, up_msk], full_prompt, full_neg,
                                                         seed, work_w, work_h, f"lite_outpaint_{tok}")
        elif ai_inpaint._has_studio_batch_nodes(base_url):
            pos_rel, neg_rel = ai_inpaint._ensure_edit_cond_cached(
                base_url, matte_bytes, up_rgb, full_prompt, full_neg,
            )
            graph = ai_inpaint.build_qwen_inpaint_from_cond_graph(
                up_rgb,
                up_msk,
                pos_rel,
                neg_rel,
                seed=seed,
                tier=tier,
                denoise=denoise,
                expand_px=max(2, int(feather_px) or 4),
                prefix=f"slice13_outpaint_{tok}",
                style_lora=eff_style_lora,
            )
        else:
            graph = ai_inpaint.build_qwen_inpaint_graph(
                up_rgb,
                up_msk,
                full_prompt,
                full_neg,
                seed=seed,
                tier=tier,
                denoise=denoise,
                expand_px=max(2, int(feather_px) or 4),
                prefix=f"slice13_outpaint_{tok}",
                style_lora=eff_style_lora,
            )
        res = ai_inpaint._http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=30)
        raw_out = ai_inpaint._wait_comfy_image(base_url, res["prompt_id"], timeout_s=240)
        if is_sprite:
            if not laptop_models.active() and laptop_models.birefnet_path(ai_inpaint.MODELS_DIR).is_file():
                ai_inpaint._free_comfy_memory(base_url, unload_models=True)
            raw_out = ai_inpaint._extract_inpaint_alpha(raw_out, eff_prompt.lower())
            ro_arr = np.asarray(raw_out.convert("RGBA"), dtype=np.uint8)
            ro_rgb, ro_a = birefnet_cutout.resize_premultiplied_rgba(ro_arr[:, :, :3], ro_arr[:, :, 3], (new_w, new_h))
            gen_full = Image.fromarray(np.dstack([ro_rgb, ro_a]), mode="RGBA")
        else:
            gen_full = raw_out.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Guarantee bit-exact inner pixel preservation and smooth 0->1 Euclidean distance feathering
    out_arr = np.asarray(gen_full.convert("RGBA"), dtype=np.uint8).copy()
    if int(feather_px) > 0:
        fth = min(24, int(feather_px))
        dist = ndimage.distance_transform_edt(hard_mask > 0).astype(np.float32)
        t = np.clip(dist / float(max(1, fth)), 0.0, 1.0)
        soft = np.where(hard_mask > 0, t * t * (3.0 - 2.0 * t), 0.0).astype(np.float32)
        if not is_sprite:
            ctx_blend = ctx_im if (ctx_im is not None and not is_sprite) else _build_edge_extended_context(
                orig_im, l_px, t_px, r_px, b_px, transparent_sprite=False
            )
            b_arr = np.asarray(ctx_blend.convert("RGBA"), dtype=np.float32)
            blended = b_arr * (1.0 - soft[:, :, None]) + out_arr.astype(np.float32) * soft[:, :, None]
            out_arr = np.clip(np.round(blended), 0, 255).astype(np.uint8)
        else:
            edge_rgba = np.pad(orig_arr, ((t_px, b_px), (l_px, r_px), (0, 0)), mode="edge").astype(np.float32)
            a_b = edge_rgba[:, :, 3:4] / 255.0
            a_g = out_arr[:, :, 3:4].astype(np.float32) / 255.0
            pm_b = edge_rgba[:, :, :3] * a_b
            pm_g = out_arr[:, :, :3].astype(np.float32) * a_g
            w_s = soft[:, :, None]
            pm_mix = pm_b * (1.0 - w_s) + pm_g * w_s
            a_mix = np.clip(a_b * (1.0 - w_s) + a_g * w_s, 0.0, 1.0)
            rgb_mix = np.where(a_mix > 1e-4, np.clip(pm_mix / np.maximum(a_mix, 1e-4), 0.0, 255.0), 0.0)
            out_arr[:, :, :3] = np.clip(np.round(rgb_mix), 0, 255).astype(np.uint8)
            out_arr[:, :, 3] = np.clip(np.round(a_mix[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
    out_arr[out_arr[:, :, 3] == 0, :3] = 0
    out_arr[t_px:t_px + orig_h, l_px:l_px + orig_w] = orig_arr
    after_im = Image.fromarray(out_arr, "RGBA")

    inner_changed = int(np.any(out_arr[t_px:t_px + orig_h, l_px:l_px + orig_w] != orig_arr, axis=2).sum())
    b_full_arr = np.asarray(before_padded, dtype=np.uint8)
    outer_changed = int((np.any(out_arr != b_full_arr, axis=2) & (hard_mask > 0)).sum())
    if outer_changed == 0:
        qa_warnings.append("outpaint_no_visible_change")
    metrics = {
        "inner_pixels_total": int(orig_w * orig_h),
        "inner_pixels_changed": inner_changed,
        "outer_pixels_total": int(new_w * new_h - orig_w * orig_h),
        "outer_pixels_changed": outer_changed,
        "orig_size": [orig_w, orig_h],
        "new_size": [new_w, new_h],
        "qa_warnings": qa_warnings,
    }

    edit_id = f"outpaint_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"
    edir = ai_inpaint._safe_edit_dir(staged_root, edit_id)
    edir.mkdir(parents=True, exist_ok=True)
    mask_im_out = Image.fromarray(hard_mask, "L")
    diff_im = ai_inpaint._render_diff_visual(before_padded, after_im, hard_mask)

    ai_inpaint._save_png_atomic(before_padded, edir / "before.png")
    ai_inpaint._save_png_atomic(mask_im_out, edir / "mask.png")
    ai_inpaint._save_png_atomic(after_im, edir / "after.png")
    ai_inpaint._save_png_atomic(diff_im, edir / "diff.png")

    meta = {
        "edit_id": edit_id,
        "edit_kind": "ai_outpaint",
        "status": "staged",
        "target": {
            "target_type": ctx["target_type"],
            "source_id": ctx["source_id"],
            "item_id": ctx["item_id"],
        },
        "label": ctx["label"],
        "frame_index": idx,
        "width": new_w,
        "height": new_h,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "expand": {"top": t_px, "bottom": b_px, "left": l_px, "right": r_px},
        "prompt": eff_prompt,
        "negative_prompt": eff_neg,
        "seed": int(seed),
        "tier": str(tier),
        "denoise": float(denoise),
        "preserve_alpha_cutout": is_sprite,
        "simulate_offline": bool(simulate_offline),
        "source_sha256": source_sha256,
        "wall_s": round(time.perf_counter() - t0, 2),
        "preservation_metrics": metrics,
        "qa_warnings": qa_warnings,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    ai_inpaint._write_json_atomic(edir / "meta.json", meta)
    return ai_inpaint._hydrate_staged_edit_from_dir(meta, edir)


def build_esrgan_upscale_graph(uploaded_name: str, model_name: str, *, prefix: str = "slice32_esrgan") -> dict[str, dict[str, Any]]:
    """Build native ComfyUI Real-ESRGAN upscale graph using UpscaleModelLoader + ImageUpscaleWithModel."""
    loader = "UpscaleModelLoader"
    if laptop_models.active() and os.environ.get("STUDIO_MANAGED_COMFY") == "1":
        loader = "StudioLaptopUpscaleModelLoader"
    return {
        "1": {"class_type": loader, "inputs": {"model_name": str(model_name).strip()}},
        "2": {"class_type": "LoadImage", "inputs": {"image": uploaded_name}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["1", 0], "image": ["2", 0]}},
        "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": prefix}},
    }


def _sharpen_upscaled_alpha(out_arr: np.ndarray) -> np.ndarray:
    dec_rgb, dec_a = birefnet_cutout.decontaminate_matte_rgba(
        out_arr[:, :, :3],
        out_arr[:, :, 3],
        np.array(ai_inpaint.MATTE_RGB, dtype=np.float32),
    )
    out_arr[:, :, :3] = dec_rgb
    a_f = dec_a.astype(np.float32) / 255.0
    sharp_a = np.clip((a_f - 0.14) / 0.72, 0.0, 1.0)
    out_arr[:, :, 3] = np.clip(np.round(sharp_a * 255.0), 0, 255).astype(np.uint8)
    return refinement._defringe_rgba(out_arr, 0.85)


def _upscale_single_frame(
    orig_im: Image.Image,
    *,
    scale_factor: int,
    mode: str,
    prompt: str = "",
    negative_prompt: str = "",
    denoise: float = 0.32,
    tier: str = "fast8",
    seed: int = 42101,
    style_lora: dict[str, Any] | None = None,
    comfy_url: str | None = None,
    simulate_offline: bool = False,
) -> tuple[Image.Image, dict[str, Any]]:
    orig_im = orig_im.convert("RGBA")
    ow, oh = orig_im.size
    nw, nh = ow * scale_factor, oh * scale_factor
    if mode == "pixel_nearest":
        return orig_im.resize((nw, nh), Image.Resampling.NEAREST), {"mode": mode}
    if mode == "pixel_epx":
        return upscale_pixel_epx(orig_im, scale_factor), {"mode": mode}

    o_raw = np.asarray(orig_im, dtype=np.uint8)
    pm_rgb, pm_a = birefnet_cutout.resize_premultiplied_rgba(o_raw[:, :, :3], o_raw[:, :, 3], (nw, nh))
    lanczos_im = Image.fromarray(np.dstack([pm_rgb, pm_a]), mode="RGBA")
    if mode in ("crisp_lanczos", "esrgan") and simulate_offline or mode == "crisp_lanczos":
        # Subtle crisp unsharp pass while preserving alpha channel
        rgb = np.asarray(lanczos_im.convert("RGB"), dtype=np.float32)
        blur = np.asarray(lanczos_im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32)
        gain = 0.55 if mode == "esrgan" else 0.25
        sharp = np.clip(rgb + gain * (rgb - blur), 0, 255).astype(np.uint8)
        out = np.asarray(lanczos_im, dtype=np.uint8).copy()
        out[:, :, :3] = sharp
        if mode == "esrgan" and bool((out[:, :, 3] < 245).any()):
            out = _sharpen_upscaled_alpha(out)
        out[out[:, :, 3] == 0, :3] = 0
        after = Image.fromarray(out, "RGBA")
        mad = float(np.abs(np.asarray(after, dtype=np.float32) - np.asarray(lanczos_im, dtype=np.float32)).mean())
        meta_out: dict[str, Any] = {"mode": mode, "rgb_mad_vs_lanczos": round(mad, 2)}
        if mode == "esrgan":
            meta_out["simulated"] = True
        return after, meta_out

    if mode == "esrgan":
        caps = inspect_upscale_capabilities(ai_inpaint.MODELS_DIR)
        esrgan_models = caps.get("esrgan_models") or []
        if not esrgan_models:
            raise ValueError("No ESRGAN upscale models found in models/upscale_models")
        base_url = (comfy_url or ai_inpaint.DEFAULT_COMFY_URL).rstrip("/")
        has_alpha = bool((np.asarray(orig_im, dtype=np.uint8)[:, :, 3] < 245).any())
        matte_src = Image.new("RGBA", (ow, oh), (*ai_inpaint.MATTE_RGB, 255))
        matte_src.alpha_composite(orig_im)
        buf = io.BytesIO()
        matte_src.convert("RGB").save(buf, "PNG", compress_level=1)
        tok = uuid.uuid4().hex[:8]
        up_matte = ai_inpaint._upload_png_bytes(base_url, buf.getvalue(), f"esrgan_src_{tok}.png")
        graph = build_esrgan_upscale_graph(up_matte, esrgan_models[0], prefix=f"slice32_esrgan_{tok}")
        res = ai_inpaint._http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=30)
        raw_out = ai_inpaint._wait_comfy_image(base_url, res["prompt_id"], timeout_s=240)
        scaled_rgb = raw_out.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)
        out_arr = np.asarray(lanczos_im, dtype=np.uint8).copy()
        out_arr[:, :, :3] = np.asarray(scaled_rgb, dtype=np.uint8)
        if not has_alpha:
            out_arr[:, :, 3] = 255
        else:
            out_arr = _sharpen_upscaled_alpha(out_arr)
        out_arr[out_arr[:, :, 3] == 0, :3] = 0
        after_im = Image.fromarray(out_arr, "RGBA")
        mad = float(np.abs(np.asarray(after_im, dtype=np.float32) - np.asarray(lanczos_im, dtype=np.float32)).mean())
        return after_im, {"mode": "esrgan", "model": esrgan_models[0], "rgb_mad_vs_lanczos": round(mad, 2)}

    if simulate_offline:
        rgb = np.asarray(lanczos_im.convert("RGB"), dtype=np.float32)
        blur = np.asarray(lanczos_im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32)
        sharp = np.clip(rgb + 0.45 * (rgb - blur), 0, 255).astype(np.uint8)
        out = np.asarray(lanczos_im, dtype=np.uint8).copy()
        out[:, :, :3] = sharp
        out[out[:, :, 3] == 0, :3] = 0
        after = Image.fromarray(out, "RGBA")
        mad = float(np.abs(np.asarray(after, dtype=np.float32) - np.asarray(lanczos_im, dtype=np.float32)).mean())
        return after, {"mode": mode, "rgb_mad_vs_lanczos": round(mad, 2)}

    # Live ComfyUI Qwen-Image-Edit detail refinement upscaling
    base_url = (comfy_url or ai_inpaint.DEFAULT_COMFY_URL).rstrip("/")
    orig_arr = np.asarray(orig_im, dtype=np.uint8)
    has_alpha = bool((orig_arr[:, :, 3] < 245).any())

    if laptop_models.active():
        ww, wh = laptop_models.image_size(nw, nh)
    else:
        scale_work = min(1.0, float(MAX_COMFY_WORK_EDGE) / float(max(nw, nh)))
        ww = _round_mult16(int(round(nw * scale_work)), lo=256)
        wh = _round_mult16(int(round(nh * scale_work)), lo=256)

    matte_work = Image.new("RGBA", (ww, wh), (*ai_inpaint.MATTE_RGB, 255))
    matte_work.alpha_composite(lanczos_im.resize((ww, wh), Image.Resampling.LANCZOS))
    buf = io.BytesIO()
    matte_work.convert("RGB").save(buf, "PNG", compress_level=1)
    matte_bytes = buf.getvalue()

    tok = uuid.uuid4().hex[:8]
    up_matte = ai_inpaint._upload_png_bytes(base_url, matte_bytes, f"upscale_src_{tok}.png")
    eff_prompt = (
        f"Upscale and refine fine surface detail, crisp clean linework, and rich material texture of image1{': ' + prompt if prompt else ''}, "
        "strictly preserving exact silhouette, geometry, colors, and proportions without altering pose or adding objects"
    )
    eff_neg = ", ".join(filter(None, [negative_prompt, "blurry, muddy textures, altered pose, changed silhouette, extra limbs, noise artifacts"]))
    ai_inpaint._release_cached_birefnet()
    if laptop_models.active():
        graph = ai_inpaint.build_lite_reference_edit([up_matte], eff_prompt, eff_neg, seed, ww, wh, f"lite_detail_{tok}")
    elif ai_inpaint._has_studio_batch_nodes(base_url):
        pos_rel, neg_rel = ai_inpaint._ensure_edit_cond_cached(
            base_url, matte_bytes, up_matte, eff_prompt, eff_neg,
        )
        graph = build_qwen_upscale_from_cond_graph(
            up_matte,
            pos_rel,
            neg_rel,
            seed=seed,
            tier=tier,
            denoise=denoise,
            prefix=f"slice13_upscale_{tok}",
            style_lora=style_lora,
        )
    else:
        graph = build_qwen_upscale_graph(
            up_matte,
            eff_prompt,
            eff_neg,
            seed=seed,
            tier=tier,
            denoise=denoise,
            prefix=f"slice13_upscale_{tok}",
            style_lora=style_lora,
        )
    res = ai_inpaint._http_json(f"{base_url}/prompt", data={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=30)
    raw_out = ai_inpaint._wait_comfy_image(base_url, res["prompt_id"], timeout_s=240)
    scaled_rgb = raw_out.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)

    out_arr = np.asarray(lanczos_im, dtype=np.uint8).copy()
    out_arr[:, :, :3] = np.asarray(scaled_rgb, dtype=np.uint8)
    if not has_alpha:
        out_arr[:, :, 3] = 255
    else:
        # Preserve crisp upscaled silhouette boundary while eliminating dark matte bleed at semi-transparent edges
        out_arr = _sharpen_upscaled_alpha(out_arr)
    out_arr[out_arr[:, :, 3] == 0, :3] = 0
    after_im = Image.fromarray(out_arr, "RGBA")
    mad = float(np.abs(np.asarray(after_im, dtype=np.float32) - np.asarray(lanczos_im, dtype=np.float32)).mean())
    return after_im, {"mode": mode, "rgb_mad_vs_lanczos": round(mad, 2)}


def stage_ai_upscale(
    roots: dict[str, Path],
    staged_root: Path,
    target: dict[str, Any],
    *,
    scale_factor: int = 2,
    mode: str = "ai_detail",
    prompt: str = "",
    negative_prompt: str = "",
    denoise: float = 0.32,
    tier: str = "fast8",
    seed: int = 42101,
    frame_index: int = 0,
    apply_all_frames: bool = True,
    comfy_url: str | None = None,
    simulate_offline: bool = False,
) -> dict[str, Any]:
    """Upscale target image/frames (2x/4x nearest, EPX, crisp Lanczos, or local Qwen AI Detail) & stage for approval."""
    t0 = time.perf_counter()
    sf = int(scale_factor)
    if sf not in ALLOWED_UPSCALE_FACTORS:
        raise ValueError(f"Unsupported scale_factor {scale_factor!r}; allowed: {ALLOWED_UPSCALE_FACTORS}")
    umode = str(mode or "ai_detail").strip().lower()
    if umode not in ALLOWED_UPSCALE_MODES:
        raise ValueError(f"Unsupported upscale mode {umode!r}; allowed: {ALLOWED_UPSCALE_MODES}")

    ctx = refinement._resolve_target_context(roots, target)
    orig_im, frames_all, _ = ai_inpaint._load_current_frame(ctx, frame_index)
    idx = max(0, min(len(frames_all) - 1, int(frame_index))) if ctx["is_sequence"] else 0
    source_sha256 = ai_inpaint._compute_target_source_sha256(ctx, idx)

    nw, nh = orig_im.width * sf, orig_im.height * sf
    if nw > MAX_CANVAS_EDGE or nh > MAX_CANVAS_EDGE:
        raise ValueError(f"Upscaled dimensions {nw}x{nh} exceed maximum {MAX_CANVAS_EDGE}px edge limit")

    directives = _resolve_project_directives(roots, ctx)
    style_lora = directives.get("style_lora") if directives and directives.get("active") else None

    after_im, extra_metrics = _upscale_single_frame(
        orig_im,
        scale_factor=sf,
        mode=umode,
        prompt=prompt,
        negative_prompt=negative_prompt,
        denoise=denoise,
        tier=tier,
        seed=seed,
        style_lora=style_lora,
        comfy_url=comfy_url,
        simulate_offline=simulate_offline,
    )

    before_cmp = orig_im.convert("RGBA").resize((nw, nh), Image.Resampling.NEAREST)
    mask_all = Image.new("L", (nw, nh), 255)
    diff_im = ai_inpaint._render_diff_visual(before_cmp, after_im, np.asarray(mask_all, dtype=np.uint8))

    edit_id = f"upscale_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"
    edir = ai_inpaint._safe_edit_dir(staged_root, edit_id)
    edir.mkdir(parents=True, exist_ok=True)
    ai_inpaint._save_png_atomic(before_cmp, edir / "before.png")
    ai_inpaint._save_png_atomic(mask_all, edir / "mask.png")
    ai_inpaint._save_png_atomic(after_im, edir / "after.png")
    ai_inpaint._save_png_atomic(diff_im, edir / "diff.png")

    metrics = {
        "old_size": [orig_im.width, orig_im.height],
        "new_size": [nw, nh],
        "scale_factor": sf,
        "upscale_mode": umode,
        "apply_all_frames": bool(apply_all_frames),
        **extra_metrics,
    }
    meta = {
        "edit_id": edit_id,
        "edit_kind": "ai_upscale",
        "status": "staged",
        "target": {
            "target_type": ctx["target_type"],
            "source_id": ctx["source_id"],
            "item_id": ctx["item_id"],
        },
        "label": ctx["label"],
        "frame_index": idx,
        "width": nw,
        "height": nh,
        "orig_width": orig_im.width,
        "orig_height": orig_im.height,
        "scale_factor": sf,
        "upscale_mode": umode,
        "apply_all_frames": bool(apply_all_frames),
        "prompt": str(prompt or "").strip(),
        "negative_prompt": str(negative_prompt or "").strip(),
        "seed": int(seed),
        "tier": str(tier),
        "denoise": float(denoise),
        "simulate_offline": bool(simulate_offline),
        "source_sha256": source_sha256,
        "wall_s": round(time.perf_counter() - t0, 2),
        "preservation_metrics": metrics,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    ai_inpaint._write_json_atomic(edir / "meta.json", meta)
    return ai_inpaint._hydrate_staged_edit_from_dir(meta, edir)
