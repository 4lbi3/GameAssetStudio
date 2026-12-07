"""Enforce the Lite catalog before the managed backend queues an API prompt."""

import asyncio
from functools import wraps
from pathlib import Path

from aiohttp import web

from studio_runtime import laptop_models
from studio_ui.laptop_library import LaptopLibrary


def install_prompt_policy(execution, folder_paths, routes):
    original = execution.validate_prompt
    model_root = Path(folder_paths.models_dir).resolve()
    library = LaptopLibrary(model_root, model_root / "audio")

    @routes.get("/studio/laptop-policy")
    async def policy(_request):
        return web.json_response({"profile": laptop_models.PROFILE, "version": laptop_models.POLICY_VERSION})

    @wraps(original)
    async def validate(prompt_id, prompt, partial_execution_list):
        try:
            required = laptop_models.validate_prompt(prompt)
            if required:
                missing = await asyncio.to_thread(library.unverified_for_inference, required)
                if missing:
                    raise ValueError("Verify these files in the Studio Model Library: " + ", ".join(missing))
                for key in required:
                    relative = Path(laptop_models.FILES[key]["rel_dest"])
                    resolved = folder_paths.get_full_path(relative.parent.name, relative.name)
                    if not resolved or Path(resolved).resolve() != (model_root / relative).resolve():
                        raise ValueError(f"ComfyUI resolved an unexpected location for {relative.name}")
                    if key in ("flux_tiny_encoder", "flux_tiny_decoder"):
                        prefix = relative.stem
                        if any(name.startswith(prefix) and name != relative.name
                               for name in folder_paths.get_filename_list("vae_approx")):
                            raise ValueError(f"Remove duplicate {prefix} weights from the managed model folder")
        except ValueError as exc:
            return False, {"type": "studio_laptop_policy", "message": str(exc), "details": "", "extra_info": {}}, [], {}
        return await original(prompt_id, prompt, partial_execution_list)

    execution.validate_prompt = validate
