"""Load the compact Workbench upscaler for the managed laptop backend."""

import folder_paths
from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_upscale_model import UpscaleModelLoader


class LaptopUpscalePatcher(ModelPatcher):
    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        # ComfyUI's NO_VRAM path supplies nearly zero weight memory even when
        # ImageUpscaleWithModel requests a full load. Spandrel convolutions need
        # all weights on the image device. Keep ComfyUI's normal unload path.
        weight_budget = max(extra_memory, self.model_size() + 1)
        return super().partially_load(device_to, weight_budget, force_patch_weights)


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
        model.patcher = LaptopUpscalePatcher(model.model, patcher.load_device, patcher.offload_device,
                                             fast_disk=patcher.fast_disk)
        return (model,)
