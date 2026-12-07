"""Lifecycle for synchronous inference nodes of the pinned native ComfyUI backend."""
from collections import deque
import functools
import threading
import logging
from time import perf_counter

GIB = 1024 ** 3


def install(execution, manager, torch):
    original = execution.execute
    if hasattr(original, "studio_report"):
        return original.studio_report
    device = manager.get_torch_device()
    cuda = device.type == "cuda"
    budget = 0
    recent = deque(maxlen=256)
    lock = threading.Lock()
    if cuda:
        free, total = torch.cuda.mem_get_info(device)
        # Keep a GiB free for Windows, the display and non-PyTorch allocations.
        budget = min(5 * GIB, free + torch.cuda.memory_reserved(device) - GIB, total - GIB)
        if budget <= 0:
            raise RuntimeError("Less than 1 GiB free at startup. Close other GPU applications.")
        torch.cuda.set_per_process_memory_fraction(budget / total, device)
        logging.info("Studio laptop CUDA allocator budget %.0f MiB", budget / 2**20)

    def report(prompt_id):
        with lock:
            stages = [row for row in recent if row["prompt_id"] == prompt_id]
        return {"device": str(device), "allocator_budget_bytes": budget, "stages": stages}

    @functools.wraps(original)
    async def execute_stage(server, dynprompt, caches, current_item, extra_data, executed, prompt_id, *args, **kwargs):
        started = perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        try:
            result = await original(server, dynprompt, caches, current_item, extra_data, executed, prompt_id, *args, **kwargs)
        finally:
            # Cache entries may still hold patchers for later graph nodes. Offload
            # their weights through ComfyUI so the next consumer can reload them.
            release_started = perf_counter()
            try:
                if cuda:
                    torch.cuda.synchronize(device)
            finally:
                try:
                    manager.unload_all_models()
                finally:
                    manager.soft_empty_cache(force=True)
            gpu_weights = sum(m.model_loaded_memory() for m in manager.current_loaded_models
                              if m.device.type == "cuda")
            stage = {"prompt_id": prompt_id, "node": current_item,
                     "type": dynprompt.get_node(current_item)["class_type"], "managed_gpu_weights_after_bytes": gpu_weights,
                     "execution_s": round(release_started - started, 4),
                     "release_s": round(perf_counter() - release_started, 4),
                     "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else 0,
                     "reserved_after_bytes": torch.cuda.memory_reserved(device) if cuda else 0}
            with lock:
                recent.append(stage)
            if cuda:
                logging.info("Studio stage %s (%s): peak reserved %.0f MiB, after release %.0f MiB",
                             current_item, stage["type"], stage["peak_reserved_bytes"] / 2**20,
                             stage["reserved_after_bytes"] / 2**20)
        if cuda and gpu_weights and result[0] != execution.ExecutionResult.FAILURE:
            error = RuntimeError(f"GPU offload left {gpu_weights} managed weight bytes after {stage['type']}.")
            details = {"node_id": dynprompt.get_real_node_id(current_item), "exception_message": str(error),
                       "exception_type": "RuntimeError", "traceback": [], "current_inputs": {}}
            return execution.ExecutionResult.FAILURE, details, error
        return result

    execute_stage.studio_report = report
    execution.execute = execute_stage
    return report
