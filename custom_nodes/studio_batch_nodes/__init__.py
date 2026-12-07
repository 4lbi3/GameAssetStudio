"""Lightweight ComfyUI conditioning cache & batch nodes for GameAssetStudio."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import folder_paths
import torch


if os.environ.get("STUDIO_MANAGED_LAPTOP") == "1":
    try:
        import execution
        import comfy.model_management as model_management
        from aiohttp import web
        from server import PromptServer
        from . import laptop_memory
        from .laptop_upscale import StudioLaptopUpscaleModelLoader
        from .laptop_wan import StudioLaptopWanVAELoader
        from .laptop_policy import install_prompt_policy

        install_prompt_policy(execution, folder_paths, PromptServer.instance.routes)
        report = laptop_memory.install(execution, model_management, torch)

        @PromptServer.instance.routes.get("/studio/laptop-memory/{prompt_id}")
        async def memory_report(request):
            return web.json_response(report(request.match_info["prompt_id"]))
    except Exception as exc:
        # ComfyUI normally skips a custom node that fails to import. A managed
        # laptop backend must stop if it cannot apply its memory limit.
        raise SystemExit(f"Studio laptop GPU initialization failed: {exc}") from exc


def _parse_major_minor(ver_str: str) -> tuple[int, int]:
    parts: list[int] = []
    for tok in str(ver_str or "").strip().split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    return parts[0], parts[1]


def _detect_sageattn2_callable(backend: str = "auto") -> tuple[Any | None, str]:
    """Return a SageAttention >= 2.0 callable when installed, explicitly rejecting 1.x."""
    req = str(backend or "auto").strip().lower()
    if req in ("sdpa", "off", "none", "disabled"):
        return None, f"disabled ({req})"
    try:
        sa_mod = importlib.import_module("sageattention")
    except Exception as exc:
        return None, f"not installed ({exc})"

    ver_str = str(getattr(sa_mod, "__version__", "") or "")
    has_v2_kernel = hasattr(sa_mod, "sageattn_qk_int8_pv_fp16_cuda") or hasattr(sa_mod, "sageattn_varlen")
    if ver_str:
        major, _minor = _parse_major_minor(ver_str)
        if major < 2:
            return None, f"sageattention=={ver_str} rejected (<2.0 bf16-V NaN risk)"
    elif not has_v2_kernel:
        return None, "sageattention version unknown and no v2 kernels found"

    if req == "cuda_fp16" and hasattr(sa_mod, "sageattn_qk_int8_pv_fp16_cuda"):
        return sa_mod.sageattn_qk_int8_pv_fp16_cuda, f"sageattention=={ver_str or '2.x'} (cuda_fp16)"
    if req == "triton" and hasattr(sa_mod, "sageattn_qk_int8_pv_fp16_triton"):
        return sa_mod.sageattn_qk_int8_pv_fp16_triton, f"sageattention=={ver_str or '2.x'} (triton)"

    fn = getattr(sa_mod, "sageattn", None)
    if callable(fn):
        return fn, f"sageattention=={ver_str or '2.x'} ({req})"
    return None, "sageattn callable missing"


def _move_cpu(obj: Any) -> Any:
    """Normalize ComfyUI CONDITIONING payloads into CPU tensors + safe primitives for weights_only=True."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous()
    if type(obj).__module__ == "comfy.clip_vision" and type(obj).__name__ == "Output":
        return {
            "__studio_clip_vision_output__": True,
            **{str(k): _move_cpu(v) for k, v in vars(obj).items()},
        }
    # Convert numpy arrays/scalars cleanly so weights_only=True never encounters arbitrary numpy pickle globals
    if type(obj).__module__ == "numpy":
        if hasattr(obj, "ndim") and int(obj.ndim) == 0 and hasattr(obj, "item"):
            return obj.item()
        if hasattr(obj, "copy"):
            return torch.from_numpy(obj.copy()).cpu().contiguous()
    if isinstance(obj, dict):
        return {str(k): _move_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_cpu(v) for v in obj)
    raise TypeError(
        f"Unsupported conditioning metadata type for safe weights_only serialization: {type(obj).__module__}.{type(obj).__qualname__}"
    )


def _restore_loaded(obj: Any) -> Any:
    """Reconstruct safe tagged ComfyUI wrapper objects (e.g., clip_vision.Output) after weights_only=True load."""
    if isinstance(obj, dict):
        if obj.get("__studio_clip_vision_output__") is True:
            try:
                import comfy.clip_vision as _cv  # noqa: PLC0415

                out = _cv.Output()
                for k, v in obj.items():
                    if k != "__studio_clip_vision_output__":
                        setattr(out, k, _restore_loaded(v))
                return out
            except ImportError:
                return {k: _restore_loaded(v) for k, v in obj.items() if k != "__studio_clip_vision_output__"}
        return {k: _restore_loaded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_loaded(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_restore_loaded(v) for v in obj)
    return obj


def _safe_output_file(rel_path: str) -> Path:
    out_root = Path(folder_paths.get_output_directory()).resolve()
    cleaned = rel_path.strip().replace("\\", "/").lstrip("/")
    if not cleaned:
        raise ValueError("rel_path must not be empty")
    candidate = (out_root / cleaned).resolve()
    try:
        candidate.relative_to(out_root)
    except ValueError as exc:
        raise ValueError(f"rel_path escapes output directory: {rel_path}") from exc
    return candidate


class StudioSaveConditioning:
    """Save encoded ComfyUI CONDITIONING tensors to CPU .pt cache for two-phase batching."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "rel_path": ("STRING", {"default": "_cond_cache/item.pt"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "studio/batch"

    def save(self, conditioning, rel_path: str):
        dest = _safe_output_file(rel_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = _move_cpu(conditioning)
        torch.save(payload, dest)
        return {"ui": {"cond_files": [rel_path.strip()]}}


class StudioLoadConditioningBatch:
    """Load one or more cached .pt conditioning files and pad/concatenate along batch dim."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rel_paths": ("STRING", {"default": "_cond_cache/item.pt", "multiline": True}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load_batch"
    CATEGORY = "studio/batch"

    def load_batch(self, rel_paths: str):
        lines = [ln.strip() for ln in rel_paths.splitlines() if ln.strip()]
        if not lines:
            raise ValueError("StudioLoadConditioningBatch requires at least one relative path")

        loaded = [_restore_loaded(torch.load(_safe_output_file(ln), map_location="cpu", weights_only=True)) for ln in lines]
        if len(loaded) == 1:
            return (loaded[0],)

        cond_tensors = [entry[0][0] for entry in loaded]
        cond_dicts = [dict(entry[0][1]) for entry in loaded]
        max_len = max(int(t.shape[1]) for t in cond_tensors)
        batch_parts = []
        mask_parts = []
        has_any_mask = any("attention_mask" in d and d["attention_mask"] is not None for d in cond_dicts)

        for t, d in zip(cond_tensors, cond_dicts):
            bsz, seq_len = int(t.shape[0]), int(t.shape[1])
            if seq_len < max_len:
                pad_shape = (bsz, max_len - seq_len, *t.shape[2:])
                t_padded = torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype)], dim=1)
            else:
                t_padded = t
            batch_parts.append(t_padded)

            raw_mask = d.get("attention_mask")
            if raw_mask is None:
                m = torch.ones((bsz, seq_len), dtype=torch.long)
            else:
                m = raw_mask.to(dtype=torch.long)
            if m.shape[1] < max_len:
                m = torch.cat([m, torch.zeros((bsz, max_len - int(m.shape[1])), dtype=m.dtype)], dim=1)
            elif m.shape[1] > max_len:
                m = m[:, :max_len]
            mask_parts.append(m)

        batched_tensor = torch.cat(batch_parts, dim=0)
        batched_dict: dict[str, Any] = {}
        for k, v in cond_dicts[0].items():
            if k == "attention_mask":
                continue
            if not isinstance(v, torch.Tensor):
                batched_dict[k] = v
            elif all(isinstance(d.get(k), torch.Tensor) and d[k].shape[1:] == v.shape[1:] for d in cond_dicts):
                batched_dict[k] = torch.cat([d[k] for d in cond_dicts], dim=0)

        batched_mask = torch.cat(mask_parts, dim=0)
        if has_any_mask or int(batched_mask.sum().item()) < batched_mask.numel():
            batched_dict["attention_mask"] = batched_mask

        return ([[batched_tensor, batched_dict]],)


class StudioPatchSageAttention:
    """Selectively enable SageAttention 2.x on a single MODEL (e.g. Wan 2.2) without touching Qwen-Image."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "backend": (["auto", "cuda_fp16", "triton", "sdpa"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "studio/speed"

    def patch(self, model, enabled: bool = True, backend: str = "auto"):
        if not enabled or str(backend).strip().lower() == "sdpa":
            return (model,)
        sa_fn, detail = _detect_sageattn2_callable(backend)
        if sa_fn is None:
            print(f"[StudioPatchSageAttention] Fallback to SDPA: {detail}", flush=True)
            return (model,)

        cloned = model.clone() if hasattr(model, "clone") else model
        model_opts = getattr(cloned, "model_options", None)
        if not isinstance(model_opts, dict):
            return (model,)
        tf_opts = model_opts.setdefault("transformer_options", {})

        def _sage_override(original_func, *args, **kwargs):
            mask = kwargs.get("mask")
            if mask is not None or kwargs.get("skip_output_reshape", False):
                return original_func(*args, **kwargs)
            if len(args) < 4:
                return original_func(*args, **kwargs)
            q, k, v, heads = args[0], args[1], args[2], int(args[3])
            if not (torch.is_tensor(q) and torch.is_tensor(k) and torch.is_tensor(v)):
                return original_func(*args, **kwargs)
            if not (q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)):
                return original_func(*args, **kwargs)

            skip_reshape = bool(kwargs.get("skip_reshape", False))
            try:
                if skip_reshape and q.ndim == 4:
                    head_dim = int(q.shape[-1])
                    if head_dim not in (64, 96, 128):
                        return original_func(*args, **kwargs)
                    return sa_fn(q, k, v, tensor_layout="HND", is_causal=False)
                if (not skip_reshape) and q.ndim == 3 and heads > 0:
                    b, sq, dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
                    head_dim = dim // heads
                    if dim % heads != 0 or head_dim not in (64, 96, 128):
                        return original_func(*args, **kwargs)
                    sk = int(k.shape[1])
                    q_hnd = q.view(b, sq, heads, head_dim).transpose(1, 2).contiguous()
                    k_hnd = k.view(b, sk, heads, head_dim).transpose(1, 2).contiguous()
                    v_hnd = v.view(b, sk, heads, head_dim).transpose(1, 2).contiguous()
                    out = sa_fn(q_hnd, k_hnd, v_hnd, tensor_layout="HND", is_causal=False)
                    return out.transpose(1, 2).reshape(b, sq, dim)
            except Exception:
                return original_func(*args, **kwargs)
            return original_func(*args, **kwargs)

        tf_opts["optimized_attention_override"] = _sage_override
        print(f"[StudioPatchSageAttention] Active on model: {detail}", flush=True)
        return (cloned,)


NODE_CLASS_MAPPINGS = {
    "StudioSaveConditioning": StudioSaveConditioning,
    "StudioLoadConditioningBatch": StudioLoadConditioningBatch,
    "StudioPatchSageAttention": StudioPatchSageAttention,
}

if os.environ.get("STUDIO_MANAGED_LAPTOP") == "1":
    NODE_CLASS_MAPPINGS["StudioLaptopUpscaleModelLoader"] = StudioLaptopUpscaleModelLoader
    NODE_CLASS_MAPPINGS["StudioLaptopWanVAELoader"] = StudioLaptopWanVAELoader

NODE_DISPLAY_NAME_MAPPINGS = {
    "StudioSaveConditioning": "Studio Save Conditioning",
    "StudioLoadConditioningBatch": "Studio Load Conditioning Batch",
    "StudioPatchSageAttention": "Studio Patch SageAttention 2.x",
}
