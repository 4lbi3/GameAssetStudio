"""Model files selected for the native RTX 3060 Laptop profile."""
import os

PROFILE = "laptop-6gb"
KLEIN = "flux-2-klein-4b-fp8.safetensors"
QWEN = "Qwen3-4B-Q4_K_M.gguf"
TAE_REV = "fdbae2df989db95761f482efb8977e1182fb68d2"

# For Hub files, byte counts below are estimates only. The installer requires
# publisher metadata, a commit, an exact file size and a SHA-256 before transfer.
FILES = {
    "klein_fp8": dict(
        name="FLUX.2 Klein 4B FP8", rel_dest="diffusion_models/" + KLEIN,
        repo="black-forest-labs/FLUX.2-klein-4b-fp8", filename=KLEIN,
        estimated_bytes=round(3.79 * 1024**3), license="Apache-2.0",
        terms="https://github.com/black-forest-labs/flux2",
        usage="Klein 4 image generation and reference edits. FP8 weights, streamed for denoising on Ampere.",
    ),
    "qwen3_4b_q4": dict(
        name="Qwen3-4B Q4_K_M GGUF", rel_dest="text_encoders/" + QWEN,
        repo="unsloth/Qwen3-4B-GGUF", parent="Qwen/Qwen3-4B", filename=QWEN,
        estimated_bytes=round(2.4 * 1024**3), license="Apache-2.0",
        terms="https://github.com/QwenLM/Qwen3#license",
        usage="Klein 4 prompt encoding on CPU using ComfyUI-GGUF. Q4_K_M reduces disk and host memory.",
    ),
    "flux_tiny_encoder": dict(
        name="TAEF2 reference encoder", rel_dest="vae_approx/taef2_encoder.pth",
        source=f"https://github.com/madebyollin/taesd/tree/{TAE_REV}",
        url=f"https://raw.githubusercontent.com/madebyollin/taesd/{TAE_REV}/taef2_encoder.pth",
        expected_bytes=2704692, sha256="10a4e1021e89d7551eaf161352da8dbd0b1aa83872ae28b150c1df1ce2f147b6",
        license="MIT", terms=f"https://github.com/madebyollin/taesd/blob/{TAE_REV}/LICENSE",
        usage="Klein 4 reference-image encoding on CPU. Keep the published FP16 weights. Install both TAEF2 files.",
    ),
    "flux_tiny_decoder": dict(
        name="TAEF2 image decoder", rel_dest="vae_approx/taef2_decoder.pth",
        source=f"https://github.com/madebyollin/taesd/tree/{TAE_REV}",
        url=f"https://raw.githubusercontent.com/madebyollin/taesd/{TAE_REV}/taef2_decoder.pth",
        expected_bytes=2704756, sha256="0a44a31e1ae59eb9dbf9359d24942fd3ef5928162c1800d97a28c61d51be0ab5",
        license="MIT", terms=f"https://github.com/madebyollin/taesd/blob/{TAE_REV}/LICENSE",
        usage="Klein 4 image decoding on CPU. Keep the published FP16 weights. Install both TAEF2 files.",
    ),
    "realesr_anime": dict(
        name="Real-ESRGAN animevideov3 4×", rel_dest="upscale_models/realesr-animevideov3.pth",
        source="https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        expected_bytes=2504012, sha256="b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        license="BSD-3-Clause", terms="https://github.com/xinntao/Real-ESRGAN/blob/v0.2.5.0/LICENSE",
        usage="Standalone Workbench ESRGAN upscaling for illustrated sprites. Original FP32 weights, tiled inference.",
    ),
}


def active():
    return os.environ.get("STUDIO_GPU_PROFILE") == PROFILE


def klein_loaders():
    if active():
        return {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": KLEIN, "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": QWEN, "type": "flux2"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "taef2"}},
        }
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": os.environ.get("STUDIO_FLUX_VAE") or "flux2-vae.safetensors"}},
    }
