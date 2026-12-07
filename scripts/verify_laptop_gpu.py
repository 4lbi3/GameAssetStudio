"""Measure the managed Klein workflow on the actual laptop using installed weights."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import studio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--reference", type=Path, help="Also test an edit using this image")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    os.environ["STUDIO_GPU_PROFILE"] = "laptop-6gb"
    policy = studio.http_json(base + "/studio/laptop-memory/probe", timeout=10)
    if not policy["device"].startswith("cuda") or not 0 < policy["allocator_budget_bytes"] <= 5 * 1024**3:
        raise ValueError("Launch Studio with the managed laptop CUDA backend to measure VRAM.")
    print(json.dumps({"devices": studio.http_json(base + "/system_stats")["devices"]}), flush=True)
    for reference in ([None, args.reference] if args.reference else [None]):
        token = uuid.uuid4().hex
        refs = []
        if reference:
            refs.append(studio.upload_image(base, reference, f"laptop-check-{token}{reference.suffix}"))
        graph = studio.build_flux2_fast_prompt(refs, "A green pixel-art potion bottle on black", 42, 4,
                                               512, 512, f"laptop-check-{token}")
        job = studio.http_json(base + "/prompt", {"prompt": graph, "client_id": token})["prompt_id"]
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            history = studio.http_json(f"{base}/history/{job}", timeout=15)
            if job in history:
                break
            time.sleep(1)
        else:
            raise TimeoutError(f"Timed out waiting for ComfyUI prompt {job}")
        result = history[job]
        stats = studio.http_json(f"{base}/studio/laptop-memory/{job}")
        print(json.dumps({"prompt": job, "reference": bool(reference), "status": result["status"],
                          "outputs": result.get("outputs"), **stats}, indent=2), flush=True)
        stages = stats["stages"]
        expected = {"CLIPTextEncode", "SamplerCustomAdvanced", "VAEDecode", "SaveImage"}
        if reference:
            expected.add("VAEEncode")
        if (result["status"]["status_str"] != "success" or not result.get("outputs") or
                not expected.issubset({stage["type"] for stage in stages}) or
                any(stage["managed_gpu_weights_after_bytes"] for stage in stages) or
                not 0 < max(stage["peak_reserved_bytes"] for stage in stages) <= policy["allocator_budget_bytes"]):
            raise ValueError(f"Prompt {job} did not pass the laptop allocator check.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
