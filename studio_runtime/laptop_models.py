"""Model files selected for the native RTX 3060 Laptop profile."""
import ipaddress
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

PROFILE = "laptop-6gb"
POLICY_VERSION = 2
KLEIN = "flux-2-klein-4b-fp8.safetensors"
QWEN = "Qwen3-4B-Q4_K_M.gguf"
KLEIN_GGUF = "flux-2-klein-4b-Q4_K_M.gguf"
FULL_VAE = "flux2-klein-4b-vae.safetensors"
BIREFNET_LITE = "birefnet-lite-512.onnx"
WAN_BACKEND = "wan2.2-5b"
WAN_DENOISER = "Wan2.2-TI2V-5B-Q4_K_M.gguf"
WAN_VAE = "Wan2.2_VAE.safetensors"
WAN_ENCODER = "umt5-xxl-encoder-Q4_K_M.gguf"
WAN_FILES = ("wan_lite_gguf", "wan_lite_vae", "wan_lite_encoder")
WAN_DEFAULT_SIZE = (1280, 704)
WAN_GPU_VAE_NODE = "StudioLaptopWanVAELoader"
LITE_AUDIO_ENGINES = {
    "procedural_synth": frozenset({"procedural_synth"}),
    "procedural_vo": frozenset({"procedural_vo", "qwen3_tts_lite"}),
    "procedural_music": frozenset({"procedural_music", "ace_step_lite"}),
}
LITE_AUDIO_CATALOG = frozenset().union(*LITE_AUDIO_ENGINES.values())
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
CORE_FILES = tuple(FILES)


def _pinned_hub(name, destination, repo, revision, filename, size, digest, license_name, notice, usage):
    source = f"https://huggingface.co/{repo}"
    return dict(name=name, rel_dest=destination, source=f"{source}/tree/{revision}",
                url=f"{source}/resolve/{revision}/{filename}", expected_bytes=size, sha256=digest,
                license=license_name, terms=f"{source}/blob/{revision}/{notice}", usage=usage)


FILES.update({
    "klein_gguf": _pinned_hub(
        "FLUX.2 Klein 4B Q4_K_M", "diffusion_models/" + KLEIN_GGUF, "unsloth/FLUX.2-klein-4B-GGUF",
        "a09d5bb51ac4000ccd9643d10e9db3ed14200508", KLEIN_GGUF, 2604311104,
        "0b25d143c8469b342bc5af3bce92b783bf6b0636d285f7b2f75e38af63af9a15", "Apache-2.0", "LICENSE.md",
        "Optional Klein 4 denoiser. Select GGUF explicitly and keep the same text encoder and VAE."),
    "flux_full_vae": _pinned_hub(
        "FLUX.2 Klein original VAE", "vae/" + FULL_VAE, "black-forest-labs/FLUX.2-klein-4B",
        "e7b7dc27f91deacad38e78976d1f2b499d76a294", "vae/diffusion_pytorch_model.safetensors", 168120878,
        "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04", "Apache-2.0", "LICENSE.md",
        "Optional original Klein VAE for CPU encoding and decoding."),
    "birefnet_lite": _pinned_hub(
        "BiRefNet Lite 512 FP32", "birefnet/" + BIREFNET_LITE, "studioludens/birefnet-lite-512",
        "962e67969ec6acec9c19fab76acee4f5e22e990c", "onnx/model.onnx", 191877254,
        "1cb0fb360dadd15af77c639085d77a9df67db0c64315560c3de005f676345ac2", "MIT", "LICENSE",
        "Optional CPU foreground segmentation for transparent sprites."),
    "wan_lite_gguf": _pinned_hub(
        "Wan 2.2 TI2V 5B Q4_K_M", "unet/" + WAN_DENOISER, "QuantStack/Wan2.2-TI2V-5B-GGUF",
        "57437632ddd08bdcbd1508c866aa22e126ed51d2", WAN_DENOISER, 3433116000,
        "95b19697b7f98e65b0a543640e9ca7b4dfec32e2a6e3731e8e10708be52655e2", "Apache-2.0", "README.md",
        "Optional Wan 5B single-reference animation denoiser."),
    "wan_lite_vae": _pinned_hub(
        "Wan 2.2 5B VAE", "vae/" + WAN_VAE, "QuantStack/Wan2.2-TI2V-5B-GGUF",
        "57437632ddd08bdcbd1508c866aa22e126ed51d2", "VAE/" + WAN_VAE, 1409400960,
        "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156", "Apache-2.0", "README.md",
        "CPU video codec for Wan 5B. Install it with the Wan denoiser and text encoder."),
    "wan_lite_encoder": _pinned_hub(
        "Wan UMT5-XXL Q4_K_M", "text_encoders/" + WAN_ENCODER, "city96/umt5-xxl-encoder-gguf",
        "b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7", WAN_ENCODER, 3655145312,
        "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40", "Apache-2.0", "README.md",
        "CPU text encoder for Wan 5B video."),
})


def active():
    return os.environ.get("STUDIO_GPU_PROFILE") == PROFILE


def klein_variant():
    return os.environ.get("STUDIO_KLEIN_VARIANT", "fp8")


def klein_codec():
    return os.environ.get("STUDIO_KLEIN_CODEC", "tiny")


def klein_required():
    denoiser = "klein_gguf" if klein_variant() == "gguf" else "klein_fp8"
    codec = ("flux_full_vae",) if klein_codec() == "full" else ("flux_tiny_encoder", "flux_tiny_decoder")
    return (denoiser, "qwen3_4b_q4", *codec)


def birefnet_path(models_dir):
    return (Path(models_dir) / FILES["birefnet_lite"]["rel_dest"] if active()
            else Path(models_dir) / "birefnet/BiRefNet-general-epoch_244.onnx")


def image_size(width, height):
    scale = min(1.0, 512 / max(width, height))
    return tuple(max(16, 16 * round(side * scale / 16)) for side in (width, height))


def video_backend(name, *, has_overrides=False, has_end_frames=False):
    if not active() and name != WAN_BACKEND:
        return name
    if name not in ("wan2.2", WAN_BACKEND):
        raise ValueError(f"Video backend {name!r} is unavailable in laptop-6gb. Use Wan 2.2 5B.")
    if has_overrides:
        raise ValueError("Wan 2.2 5B uses the Lite workflow with no custom model or pose controls.")
    if has_end_frames:
        raise ValueError("Wan 2.2 5B accepts a single start image. End keyframes require an upstream workflow.")
    return WAN_BACKEND


def wan_image_size(width, height):
    if min(width, height) <= 0:
        raise ValueError("Wan 2.2 5B requires positive dimensions")
    max_width, max_height = WAN_DEFAULT_SIZE if width >= height else WAN_DEFAULT_SIZE[::-1]
    scale = min(1.0, max_width / width, max_height / height)
    return tuple(max(32, 32 * round(side * scale / 32)) for side in (width, height))


def wan_cuda_decode():
    return active() and os.environ.get("STUDIO_WAN_VAE", "cuda") == "cuda"


def klein_loaders():
    if active():
        denoiser = {"class_type": "UNETLoader", "inputs": {"unet_name": KLEIN, "weight_dtype": "default"}}
        if klein_variant() == "gguf":
            denoiser = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": KLEIN_GGUF}}
        return {
            "1": denoiser,
            "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": QWEN, "type": "flux2"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": FULL_VAE if klein_codec() == "full" else "taef2"}},
        }
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": os.environ.get("STUDIO_FLUX_VAE") or "flux2-vae.safetensors"}},
    }


_UPSCALER = Path(FILES["realesr_anime"]["rel_dest"]).name
_WEIGHTS = {
    "UNETLoader": ("unet_name", {KLEIN: ("klein_fp8",)}),
    "UnetLoaderGGUF": ("unet_name", {KLEIN_GGUF: ("klein_gguf",), WAN_DENOISER: ("wan_lite_gguf",)}),
    "CLIPLoaderGGUF": ("clip_name", {QWEN: ("qwen3_4b_q4",), WAN_ENCODER: ("wan_lite_encoder",)}),
    "VAELoader": ("vae_name", {"taef2": ("flux_tiny_encoder", "flux_tiny_decoder"), FULL_VAE: ("flux_full_vae",),
                                WAN_VAE: ("wan_lite_vae",)}),
    WAN_GPU_VAE_NODE: ("vae_name", {WAN_VAE: ("wan_lite_vae",)}),
    "UpscaleModelLoader": ("model_name", {_UPSCALER: ("realesr_anime",)}),
    "StudioLaptopUpscaleModelLoader": ("model_name", {_UPSCALER: ("realesr_anime",)}),
}
_NODES = {
    "CLIPTextEncode", "ConditioningZeroOut", "LoadImage", "ImageScaleToTotalPixels", "VAEEncode", "ReferenceLatent",
    "EmptyFlux2LatentImage", "Flux2Scheduler", "KSamplerSelect", "CFGGuider", "RandomNoise", "SamplerCustomAdvanced",
    "VAEDecode", "SaveImage", "ImageUpscaleWithModel", "Wan22ImageToVideoLatent", "ModelSamplingSD3",
    "KSampler", "VAEDecodeTiled", "CreateVideo", "SaveVideo",
}


def validate_prompt(graph):
    """Return the allowed model IDs a native Lite graph requires."""
    if not isinstance(graph, dict):
        raise ValueError("laptop-6gb requires an API-format ComfyUI prompt")
    required = set()
    for node in graph.values():
        node_type = node.get("class_type") if isinstance(node, dict) else None
        if not isinstance(node_type, str) or (node_type not in _NODES and node_type not in _WEIGHTS):
            raise ValueError(f"Node {node_type!r} is unavailable in laptop-6gb")
        if node_type in _WEIGHTS:
            field, approved = _WEIGHTS[node_type]
            inputs = node.get("inputs")
            name = inputs.get(field) if isinstance(inputs, dict) else None
            if not isinstance(name, str) or name not in approved:
                raise ValueError(f"Model {name!r} is unavailable in laptop-6gb")
            if node_type == "CLIPLoaderGGUF" and inputs.get("type") != ("wan" if name == WAN_ENCODER else "flux2"):
                raise ValueError(f"Incorrect text encoder type for {name}")
            required.update(approved[name])
    return required


def is_local_http(url):
    endpoint = urlsplit(url)
    if endpoint.scheme not in {"http", "https"}:
        return False
    if endpoint.hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(endpoint.hostname).is_loopback
    except ValueError:
        return False


def check_comfy_request(url, data):
    endpoint = urlsplit(url)
    if not active() or data is None or not endpoint.path.rstrip("/").endswith("/prompt"):
        return
    validate_prompt(data.get("prompt"))
    if not is_local_http(url):
        raise ValueError("laptop-6gb requires a local managed ComfyUI backend to verify the model files.")
    policy_path = endpoint.path.rstrip("/").removesuffix("/prompt") + "/studio/laptop-policy"
    try:
        with urlopen(endpoint._replace(path=policy_path, query="", fragment="").geturl(), timeout=5) as response:
            advertised = json.load(response)
    except (OSError, ValueError) as exc:
        raise ValueError("Start the managed ComfyUI backend to enforce the laptop-6gb model catalog.") from exc
    if advertised != {"profile": PROFILE, "version": POLICY_VERSION}:
        raise ValueError("The local ComfyUI backend has an incompatible laptop model policy.")
