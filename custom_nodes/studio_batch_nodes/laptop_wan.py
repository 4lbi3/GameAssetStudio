"""Place the reviewed Wan decoder on the managed device for tiled inference."""

import folder_paths
from comfy import model_management, sd, utils

from studio_runtime.laptop_models import WAN_VAE

from .laptop_model_patcher import LaptopFullWeightPatcher


class StudioLaptopWanVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": ([WAN_VAE],)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load_vae"
    CATEGORY = "model/loaders"

    def load_vae(self, vae_name):
        if vae_name != WAN_VAE:
            raise ValueError(f"Expected the Studio Lite Wan VAE, received {vae_name!r}")
        path = folder_paths.get_full_path_or_raise("vae", vae_name)
        weights, metadata = utils.load_torch_file(path, return_metadata=True)
        device = model_management.get_torch_device()
        vae = sd.VAE(sd=weights, metadata=metadata, device=device)
        vae.throw_exception_if_invalid()
        if device.type == "cuda":
            original = vae.patcher
            vae.patcher = LaptopFullWeightPatcher(vae.first_stage_model, device, original.offload_device,
                                                  fast_disk=original.fast_disk)
            vae.first_stage_model.current_patcher = vae.patcher
        return (vae,)
