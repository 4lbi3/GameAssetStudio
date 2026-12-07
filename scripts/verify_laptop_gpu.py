"""Measure the managed Klein workflow on the actual laptop using installed weights."""
import argparse
import ipaddress
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import gpu_memory_telemetry, studio


def is_local_backend(url):
    hostname = urlsplit(url).hostname
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--reference", type=Path, help="Also test an edit using this image")
    parser.add_argument("--telemetry-only", type=float, metavar="SECONDS",
                        help="Sample local GPU memory for this duration without contacting ComfyUI")
    args = parser.parse_args()
    if args.telemetry_only is not None:
        if not math.isfinite(args.telemetry_only) or args.telemetry_only <= 0:
            parser.error("--telemetry-only requires a positive finite duration")
        with gpu_memory_telemetry.GPUMemorySampler() as sampler:
            time.sleep(args.telemetry_only)
        print(json.dumps({"independent_gpu_memory": sampler.summary()}, indent=2), flush=True)
        return 0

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
        with gpu_memory_telemetry.GPUMemorySampler(local_backend=is_local_backend(base)) as sampler:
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
                          "outputs": result.get("outputs"), **stats,
                          "independent_gpu_memory": sampler.summary()}, indent=2), flush=True)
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
