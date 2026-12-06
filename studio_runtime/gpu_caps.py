"""Runtime GPU capability detection and cross-GPU model quantization fallback.

Keeps native Blackwell (sm_100 / sm_120, RTX 50-series) NVFP4 execution untouched when
supported and installed, while automatically falling back to ComfyUI-GGUF (Q4_K_M / Q6_K)
and FP8 Wan 2.2 weights on Ampere/Ada GPUs (RTX 30/40-series), starter model installs,
or non-Blackwell hosts.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any

CONCEPT_NVFP4_UNET_FILE = "qwen-image-2512-nvfp4.safetensors"
CONCEPT_Q4_UNET_FILE = "qwen-image-2512-Q4_K_M.gguf"
CONCEPT_Q6_UNET_FILE = "qwen-image-2512-Q6_K.gguf"

EDIT_NVFP4_UNET_FILE = "qwen_image_edit_2511_nvfp4.safetensors"
EDIT_Q4_UNET_FILE = "qwen-image-edit-2511-Q4_K_M.gguf"
EDIT_Q6_UNET_FILE = "qwen-image-edit-2511-Q6_K.gguf"

_COMPUTE_CAP_CACHE: dict[str, tuple[int, int] | None] = {}


def _parse_compute_cap(raw: str) -> tuple[int, int] | None:
    txt = str(raw or "").strip()
    if not txt or txt.lower() in {"none", "unknown", "cpu", "auto"}:
        return None
    first = txt.splitlines()[0].split(",")[0].strip()
    parts = first.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        if major <= 0:
            return None
        return (major, minor)
    except (ValueError, IndexError):
        return None


def clear_gpu_caps_cache() -> None:
    """Clear cached GPU compute capability (used by unit tests)."""
    _COMPUTE_CAP_CACHE.clear()


def detect_gpu_compute_capability() -> tuple[int, int] | None:
    """Return (major, minor) CUDA compute capability of GPU 0, or None when unavailable.

    Honors ``STUDIO_CUDA_COMPUTE_CAP`` (e.g. ``8.9`` or ``12.0``) for testing and
    remote-ComfyUI overrides.
    """
    env_override = os.environ.get("STUDIO_CUDA_COMPUTE_CAP", "").strip()
    if env_override:
        return _parse_compute_cap(env_override)

    if "local" in _COMPUTE_CAP_CACHE:
        return _COMPUTE_CAP_CACHE["local"]

    cap: tuple[int, int] | None = None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            cap = _parse_compute_cap(res.stdout)
    except Exception:
        cap = None

    _COMPUTE_CAP_CACHE["local"] = cap
    return cap


def gpu_supports_nvfp4() -> bool:
    """Return True if native hardware FP4 (Blackwell sm_100+ / compute_cap >= 10.0) is usable.

    - ``STUDIO_NVFP4=1|true|on`` forces True; ``0|false|off`` forces False.
    - Pre-Blackwell NVIDIA GPUs (compute capability < 10, e.g. RTX 20/30/40-series)
      return False so profiles requesting ``nvfp4`` cleanly fall back to GGUF/FP8.
    - When no local ``nvidia-smi`` is present (e.g. remote ``COMFYUI_URL`` or headless tests),
      returns True so model file presence governs selection.
    """
    env_flag = os.environ.get("STUDIO_NVFP4", "").strip().lower()
    if env_flag in {"1", "true", "yes", "on"}:
        return True
    if env_flag in {"0", "false", "no", "off"}:
        return False

    cap = detect_gpu_compute_capability()
    if cap is None:
        return True
    return cap[0] >= 10


def concept_nvfp4_available(models_dir: Path, *, nvfp4_ok: bool | None = None) -> bool:
    ok = gpu_supports_nvfp4() if nvfp4_ok is None else bool(nvfp4_ok)
    return ok and (Path(models_dir) / "diffusion_models" / CONCEPT_NVFP4_UNET_FILE).is_file()


def edit_nvfp4_available(models_dir: Path, *, nvfp4_ok: bool | None = None) -> bool:
    ok = gpu_supports_nvfp4() if nvfp4_ok is None else bool(nvfp4_ok)
    return ok and (Path(models_dir) / "diffusion_models" / EDIT_NVFP4_UNET_FILE).is_file()


def resolve_concept_quant(
    quant: str = "auto",
    models_dir: Path | None = None,
    *,
    prefer_q6: bool = False,
    nvfp4_ok: bool | None = None,
) -> str:
    """Resolve effective Qwen-Image-2512 quantization ('nvfp4', 'q4', or 'q6')."""
    q = str(quant or "auto").strip().lower()
    hw_nvfp4 = gpu_supports_nvfp4() if nvfp4_ok is None else bool(nvfp4_ok)

    if models_dir is None:
        if q in {"auto", "nvfp4"}:
            return "nvfp4" if hw_nvfp4 else ("q6" if prefer_q6 else "q4")
        return "q6" if q == "q6" else "q4"

    mdir = Path(models_dir)
    has_nvfp4 = hw_nvfp4 and (mdir / "diffusion_models" / CONCEPT_NVFP4_UNET_FILE).is_file()
    has_q4 = (mdir / "unet" / CONCEPT_Q4_UNET_FILE).is_file()
    has_q6 = (mdir / "unet" / CONCEPT_Q6_UNET_FILE).is_file()
    any_local_weights = (
        (mdir / "diffusion_models" / CONCEPT_NVFP4_UNET_FILE).is_file()
        or has_q4
        or has_q6
    )

    if q in {"auto", "nvfp4"}:
        if has_nvfp4:
            return "nvfp4"
        # Host CLI talking to Docker volume when host ./models is empty on Blackwell:
        if not any_local_weights and hw_nvfp4 and q == "nvfp4":
            return "nvfp4"
        if prefer_q6 and has_q6:
            return "q6"
        if has_q4:
            return "q4"
        if has_q6:
            return "q6"
        return "q4"

    return "q6" if q == "q6" else "q4"


def resolve_edit_quant(
    quant: str = "auto",
    models_dir: Path | None = None,
    *,
    prefer_q6: bool = False,
    nvfp4_ok: bool | None = None,
) -> str:
    """Resolve effective Qwen-Image-Edit-2511 quantization ('nvfp4', 'q4', or 'q6')."""
    q = str(quant or "auto").strip().lower()
    hw_nvfp4 = gpu_supports_nvfp4() if nvfp4_ok is None else bool(nvfp4_ok)

    if models_dir is None:
        return "q6" if q == "q6" else ("nvfp4" if (q == "nvfp4" and hw_nvfp4) else "q4")

    mdir = Path(models_dir)
    has_nvfp4 = hw_nvfp4 and (mdir / "diffusion_models" / EDIT_NVFP4_UNET_FILE).is_file()
    has_q4 = (mdir / "unet" / EDIT_Q4_UNET_FILE).is_file()
    has_q6 = (mdir / "unet" / EDIT_Q6_UNET_FILE).is_file()

    if q in {"auto", "nvfp4"}:
        if has_nvfp4:
            return "nvfp4"
        if prefer_q6 and has_q6:
            return "q6"
        if has_q4:
            return "q4"
        if has_q6:
            return "q6"
        return "q4"

    return "q6" if q == "q6" else "q4"


def summarize_gpu_capabilities(models_dir: Path) -> dict[str, Any]:
    """Return structured capability summary for /api/status diagnostics."""
    cap = detect_gpu_compute_capability()
    nvfp4_hw = gpu_supports_nvfp4()
    return {
        "compute_capability": f"{cap[0]}.{cap[1]}" if cap else None,
        "nvfp4_hardware_supported": nvfp4_hw,
        "effective_concept_quant": resolve_concept_quant("auto", models_dir, nvfp4_ok=nvfp4_hw),
        "effective_edit_quant": resolve_edit_quant("auto", models_dir, nvfp4_ok=nvfp4_hw),
    }
