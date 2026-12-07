"""Load bounded laptop stages with their full weights, then offload normally."""

from comfy.model_patcher import ModelPatcher


class LaptopFullWeightPatcher(ModelPatcher):
    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        # NO_VRAM otherwise offers almost zero persistent weight memory.
        weight_budget = max(extra_memory, self.model_size() + 1)
        return super().partially_load(device_to, weight_budget, force_patch_weights)
