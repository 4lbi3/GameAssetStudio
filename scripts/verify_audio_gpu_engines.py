"""Standalone GPU smoke verifier for downloaded Studio Audio models (SFX, Emotional TTS, Looping BGM).

Run ONLY when ComfyUI / Wan / Qwen image generation is idle so the 16 GB RTX 5070 Ti VRAM is free.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request
import uuid

STUDIO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ENGINES = (
    "tangoflux",
    "qwen3_tts_voicedesign",
    "chatterbox",
    "chatterbox_turbo",
    "ace_step_1_5",
)


def _req_json(url: str, payload: dict | None = None, timeout_s: float = 240.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_local_path(container_or_local: str) -> Path:
    raw = str(container_or_local or "").strip()
    if raw.startswith("/workspace/output/"):
        rel = raw[len("/workspace/output/"):]
        local = STUDIO_ROOT / "output" / rel
        if local.exists():
            return local
    return Path(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify installed Studio Audio GPU engines one-by-one with /unload checks.")
    parser.add_argument("--audio-url", default="http://127.0.0.1:8192", help="studio-audio base URL")
    parser.add_argument("--studio-url", default="http://127.0.0.1:8190", help="studio-ui base URL (used to check Comfy idle)")
    parser.add_argument("--free-comfy-url", default=os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188"), help="ComfyUI base URL to POST /free before testing audio engines")
    parser.add_argument("--no-free-comfy", action="store_true", help="Skip calling ComfyUI /free before audio smoke tests")
    parser.add_argument("--out-dir", default="", help="Shared output dir visible to both studio-audio and caller (defaults to /workspace/output/_audio_gpu_verify/<id> in container or ./output/_audio_gpu_verify/<id> locally)")
    parser.add_argument("--engines", default=",".join(DEFAULT_ENGINES), help="Comma-separated engines to test")
    parser.add_argument("--dry-run", action="store_true", help="Inspect status and installed weights without invoking GPU inference")
    args = parser.parse_args(argv)

    audio_base = args.audio_url.rstrip("/")
    studio_base = args.studio_url.rstrip("/")

    if not args.dry_run:
        try:
            js = _req_json(f"{studio_base}/api/job_state", timeout_s=5.0)
            if (js.get("job") or {}).get("running"):
                print("ERROR: Studio queue job is actively running; wait until idle before running GPU audio smoke tests.", file=sys.stderr)
                return 2
        except Exception:
            pass
        if args.free_comfy_url.strip() and not args.no_free_comfy:
            try:
                _req_json(f"{args.free_comfy_url.rstrip('/')}/free", {"unload_models": True, "free_memory": True}, timeout_s=15.0)
            except Exception as exc:
                print(f"WARN: could not free ComfyUI memory: {exc}", file=sys.stderr)

    status = _req_json(f"{audio_base}/status", timeout_s=5.0)
    engines_map = status.get("engines") or {}
    targets = [e.strip().lower() for e in args.engines.split(",") if e.strip()]

    print(f"studio-audio cuda_available={status.get('cuda_available')} loaded_model={status.get('loaded_model')}")
    if args.dry_run:
        for eng in targets:
            spec = engines_map.get(eng)
            if not spec:
                print(f"- {eng}: UNKNOWN ENGINE")
            else:
                print(f"- {eng}: installed={spec.get('installed')} tier={spec.get('license_tier')}")
        return 0

    run_id = uuid.uuid4().hex[:8]
    if args.out_dir.strip():
        out_dir_str = args.out_dir.strip().rstrip("/\\")
        cleanup_dir: Path | None = None
    elif Path("/workspace/output").is_dir():
        shared = Path("/workspace/output/_audio_gpu_verify") / run_id
        shared.mkdir(parents=True, exist_ok=True)
        out_dir_str = shared.as_posix()
        cleanup_dir = shared
    else:
        local_shared = STUDIO_ROOT / "output" / "_audio_gpu_verify" / run_id
        local_shared.mkdir(parents=True, exist_ok=True)
        out_dir_str = f"/workspace/output/_audio_gpu_verify/{run_id}"
        cleanup_dir = local_shared

    try:
        for eng in targets:
            spec = engines_map.get(eng) or {}
            if not spec.get("installed"):
                print(f"SKIP {eng}: weights not installed on disk")
                continue
            cat = spec.get("category", "sfx")
            if cat == "vo":
                ep = "/generate/tts"
                body = {
                    "text": "Standing ready! [laugh] Let us begin!",
                    "engine": eng,
                    "voice_description": "energetic confident arcade fighter",
                    "emotion": "excited",
                    "exaggeration": 0.65,
                    "variants": 1,
                    "out_dir": out_dir_str,
                    "base_name": f"v_{eng}",
                    "auto_unload": True,
                    "allow_procedural_fallback": False,
                }
            elif cat == "music":
                ep = "/generate/music"
                body = {
                    "prompt": "upbeat 90s fighting stage rock synth instrumental loop",
                    "engine": eng,
                    "bpm": 130,
                    "musical_key": "D minor",
                    "duration_s": 8.0,
                    "instrumental": True,
                    "loop": True,
                    "variants": 1,
                    "out_dir": out_dir_str,
                    "base_name": f"v_{eng}",
                    "auto_unload": True,
                    "allow_procedural_fallback": False,
                }
            else:
                ep = "/generate/sfx"
                body = {
                    "prompt": "heavy steel sword slash impact with crisp metallic ring",
                    "engine": eng,
                    "duration_s": 1.5,
                    "steps": 20,
                    "variants": 1,
                    "out_dir": out_dir_str,
                    "base_name": f"v_{eng}",
                    "auto_unload": True,
                    "allow_procedural_fallback": False,
                }

            print(f"Running live GPU smoke test for [{eng}] via {ep}...")
            res = _req_json(f"{audio_base}{ep}", body, timeout_s=300.0)
            post_st = _req_json(f"{audio_base}/status", timeout_s=5.0)
            wav_p = _resolve_local_path(str(res["files"][0]["raw_wav_path"]))
            size_ok = wav_p.is_file() and wav_p.stat().st_size > 8192
            vram_mb = float(post_st.get("vram_allocated_mb") or 0.0)
            print(
                f"PASS {eng}: engine_used={res.get('engine')} unloaded={res.get('unloaded')} "
                f"wav_bytes={wav_p.stat().st_size if wav_p.is_file() else 0} post_vram_mb={vram_mb}"
            )
            if not size_ok or post_st.get("loaded_model") is not None or vram_mb > 150.0:
                print(f"WARN/FAIL {eng}: unexpected post-state ({post_st})", file=sys.stderr)
                return 1
        return 0
    finally:
        if cleanup_dir is not None and cleanup_dir.exists():
            shutil.rmtree(cleanup_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
