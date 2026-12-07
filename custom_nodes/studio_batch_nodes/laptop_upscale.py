"""Load the compact Workbench upscaler for the managed laptop backend."""

import folder_paths
from comfy_extras.nodes_upscale_model import UpscaleModelLoader

from .laptop_model_patcher import LaptopFullWeightPatcher


class StudioLaptopUpscaleModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_name": (folder_paths.get_filename_list("upscale_models"),)}}

    RETURN_TYPES = ("UPSCALE_MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "loaders"

    def load_model(self, model_name):
        model = UpscaleModelLoader.execute(model_name)[0]
        patcher = model.patcher
        # Spandrel convolutions need all weights on the image device.
        model.patcher = LaptopFullWeightPatcher(model.model, patcher.load_device, patcher.offload_device,
                                                fast_disk=patcher.fast_disk)
        return (model,)
