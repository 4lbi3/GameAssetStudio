"""Portability, cross-GPU auto-quantization fallback, downloader, and public-repo hygiene tests."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import download_models, studio as studio_cli  # noqa: E402
from studio_runtime import ai_inpaint, gpu_caps  # noqa: E402


def test_gpu_compute_cap_and_non_blackwell_nvfp4_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    (models_dir / "unet").mkdir(parents=True)

    # Even if NVFP4 files sit on disk alongside GGUF Q4, an RTX 40-series (8.9) or 30-series (8.6)
    # GPU must automatically fall back to ComfyUI-GGUF Q4 and FP8 Wan instead of crashing on FP4.
    (models_dir / "diffusion_models" / gpu_caps.CONCEPT_NVFP4_UNET_FILE).write_bytes(b"nv")
    (models_dir / "diffusion_models" / gpu_caps.EDIT_NVFP4_UNET_FILE).write_bytes(b"nv")
    (models_dir / "diffusion_models" / "wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors").write_bytes(b"h")
    (models_dir / "diffusion_models" / "wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors").write_bytes(b"l")
    (models_dir / "unet" / gpu_caps.CONCEPT_Q4_UNET_FILE).write_bytes(b"q4")
    (models_dir / "unet" / gpu_caps.EDIT_Q4_UNET_FILE).write_bytes(b"q4")

    monkeypatch.setattr(studio_cli, "STUDIO_ROOT", tmp_path)
    monkeypatch.setattr(ai_inpaint, "MODELS_DIR", models_dir)
    monkeypatch.delenv("STUDIO_NVFP4", raising=False)

    # 1. Ada Lovelace (RTX 4070 / 4090 -> sm_89): falls back cleanly to GGUF Q4 + Wan FP8
    monkeypatch.setenv("STUDIO_CUDA_COMPUTE_CAP", "8.9")
    assert gpu_caps.gpu_supports_nvfp4() is False
    assert gpu_caps.resolve_concept_quant("nvfp4", models_dir) == "q4"
    assert gpu_caps.resolve_edit_quant("nvfp4", models_dir) == "q4"

    g_concept_ada = studio_cli.build_concept_prompt("knight", "blur", 1, 20, 768, 768, "k", quant="nvfp4")
    assert g_concept_ada["1"]["class_type"] == "UnetLoaderGGUF"
    assert g_concept_ada["1"]["inputs"]["unet_name"] == gpu_caps.CONCEPT_Q4_UNET_FILE

    g_edit_ada = studio_cli.build_edit_2511_prompt(["h.png"], "knight", "blur", 1, "nvfp4", 8, False, 512, 512, "e")
    assert g_edit_ada["1"]["class_type"] == "UnetLoaderGGUF"
    assert g_edit_ada["1"]["inputs"]["unet_name"] == gpu_caps.EDIT_Q4_UNET_FILE

    hi_ada, lo_ada, wq_ada = studio_cli.resolve_wan_unet_files("auto", models_dir=models_dir / "diffusion_models")
    assert wq_ada == "fp8"
    assert hi_ada == studio_cli.WAN_HIGH_FP8_FILE and lo_ada == studio_cli.WAN_LOW_FP8_FILE

    # 2. Blackwell (RTX 5070 Ti / 5090 -> sm_120): keeps full-speed native NVFP4
    monkeypatch.setenv("STUDIO_CUDA_COMPUTE_CAP", "12.0")
    assert gpu_caps.gpu_supports_nvfp4() is True
    assert gpu_caps.resolve_concept_quant("nvfp4", models_dir) == "nvfp4"
    assert gpu_caps.resolve_edit_quant("nvfp4", models_dir) == "nvfp4"

    g_concept_bw = studio_cli.build_concept_prompt("knight", "blur", 1, 20, 768, 768, "k", quant="nvfp4")
    assert g_concept_bw["1"]["class_type"] == "UNETLoader"
    assert g_concept_bw["1"]["inputs"]["unet_name"] == gpu_caps.CONCEPT_NVFP4_UNET_FILE

    _, _, wq_bw = studio_cli.resolve_wan_unet_files("auto", models_dir=models_dir / "diffusion_models")
    assert wq_bw == "nvfp4"


def test_starter_install_on_blackwell_falls_back_when_nvfp4_not_downloaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "models"
    (models_dir / "unet").mkdir(parents=True)
    (models_dir / "unet" / gpu_caps.CONCEPT_Q4_UNET_FILE).write_bytes(b"q4")
    (models_dir / "unet" / gpu_caps.EDIT_Q4_UNET_FILE).write_bytes(b"q4")

    monkeypatch.setenv("STUDIO_CUDA_COMPUTE_CAP", "12.0")
    assert gpu_caps.resolve_concept_quant("nvfp4", models_dir) == "q4"
    assert gpu_caps.resolve_edit_quant("nvfp4", models_dir) == "q4"


def test_cross_platform_downloader_presets_and_public_hygiene(capsys: pytest.CaptureFixture[str]) -> None:
    starter = download_models.select_items("starter", None)
    starter_files = {it["rel_dest"].rsplit("/", 1)[-1] for it in starter}
    assert "qwen-image-2512-Q4_K_M.gguf" in starter_files
    assert "qwen-image-edit-2511-Q4_K_M.gguf" in starter_files
    assert "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors" in starter_files
    assert "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors" in starter_files
    assert "BiRefNet-general-epoch_244.onnx" in starter_files

    bw = download_models.select_items("blackwell", None)
    bw_files = {it["rel_dest"].rsplit("/", 1)[-1] for it in bw}
    assert "qwen-image-2512-nvfp4.safetensors" in bw_files
    assert "qwen_image_edit_2511_nvfp4.safetensors" in bw_files

    assert download_models.main(["--preset", "starter", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "preset=starter" in out

    # Verify LICENSE exists and docker-compose.yml auto-creates named volume instead of external:true failure
    assert (ROOT / "LICENSE").is_file()
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "external: true" not in compose
    assert "name: game_asset_studio_models" in compose
    assert (ROOT / "docker-compose.lite.yml").is_file()
    assert (ROOT / "docker-compose.remote.yml").is_file()
