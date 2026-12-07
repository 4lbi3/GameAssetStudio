"""Build the native Wan 2.2 TI2V 5B workflow for Studio Lite."""

from studio_runtime.laptop_models import WAN_DEFAULT_SIZE, WAN_DENOISER, WAN_ENCODER, WAN_GPU_VAE_NODE, WAN_VAE

WAN_LITE_OUTPUT_NODE = "10"

_MAX_COMFY_RESOLUTION = 16384


def build_lite_wan_prompt(
    prompt: str,
    seed: int,
    *,
    start_image: str | None = None,
    negative: str = "",
    width: int = WAN_DEFAULT_SIZE[0],
    height: int = WAN_DEFAULT_SIZE[1],
    frames: int = 17,
    steps: int = 20,
    fps: float = 8,
    filename_prefix: str = "wan_lite",
    save_frames: bool = False,
    cuda_decode: bool = False,
) -> dict:
    """Prepare a ComfyUI API prompt with a PNG sequence or an MP4 at node 10.

    ``start_image`` is the name returned by ComfyUI's image upload endpoint.
    Omit it for text-to-video. The defaults target a short clip at the template resolution.
    """
    for name, value in (("width", width), ("height", height)):
        if type(value) is not int or not 32 <= value <= _MAX_COMFY_RESOLUTION or value % 32:
            raise ValueError(f"Wan Lite {name} must be a multiple of 32 between 32 and {_MAX_COMFY_RESOLUTION}.")
    if type(frames) is not int or not 1 <= frames <= _MAX_COMFY_RESOLUTION or (frames - 1) % 4:
        raise ValueError("Wan Lite frames must follow 4n + 1 and fit the ComfyUI latent length range.")
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("Wan Lite steps must be an integer between 1 and 10000.")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Wan Lite seed must be an unsigned 64-bit integer.")
    if type(fps) not in (int, float) or not 1 <= fps <= 120:
        raise ValueError("Wan Lite fps must be between 1 and 120.")

    # Sampling parameters come from Comfy-Org's video_wan2_2_5B_ti2v template.
    graph = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": WAN_DENOISER}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": WAN_ENCODER, "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": WAN_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": negative}},
        "6": {
            "class_type": "Wan22ImageToVideoLatent",
            "inputs": {"vae": ["3", 0], "width": width, "height": height, "length": frames, "batch_size": 1},
        },
        "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "8": {
            "class_type": "KSampler",
            "inputs": {"model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                       "seed": seed, "steps": steps, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0},
        },
        "9": {
            "class_type": "VAEDecodeTiled",
            "inputs": {"samples": ["8", 0], "vae": ["3", 0], "tile_size": 256, "overlap": 64,
                       "temporal_size": 16, "temporal_overlap": 4},
        },
    }
    if start_image is not None:
        graph["11"] = {"class_type": "LoadImage", "inputs": {"image": start_image}}
        graph["6"]["inputs"]["start_image"] = ["11", 0]
    if cuda_decode:
        graph["13"] = {"class_type": WAN_GPU_VAE_NODE, "inputs": {"vae_name": WAN_VAE}}
        graph["9"]["inputs"]["vae"] = ["13", 0]
    if save_frames:
        graph[WAN_LITE_OUTPUT_NODE] = {
            "class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": filename_prefix},
        }
    else:
        graph["12"] = {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": fps}}
        graph[WAN_LITE_OUTPUT_NODE] = {
            "class_type": "SaveVideo",
            "inputs": {"video": ["12", 0], "filename_prefix": filename_prefix, "format": "mp4", "format.codec": "auto"},
        }
    return graph
