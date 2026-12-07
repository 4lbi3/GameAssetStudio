"""Self-contained model downloader for GameAssetStudio Audio Suite (SFX / TTS / Music)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "stable_audio_open_small": {
        "target": "sfx",
        "repo_id": "stabilityai/stable-audio-open-small",
        "subdir": "sfx/stable-audio-open-small",
        "gated": True,
        "license_tier": "commercial_indie",
        "game_asset_use": "conditional",
        "license_note": "Stability Community License (commercial-free < $1M/yr revenue). Requires HF_TOKEN after accepting license on HuggingFace.",
    },
    "tangoflux": {
        "target": "sfx",
        "repo_id": "declare-lab/TangoFlux",
        "subdir": "sfx/tangoflux",
        "gated": False,
        "license_tier": "non_commercial_research",
        "game_asset_use": "restricted",
        "license_note": "Non-commercial / research license — experimental foley only.",
    },
    "qwen3_tts_voicedesign": {
        "target": "tts",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "subdir": "tts/qwen3-tts-1.7b-voicedesign",
        "gated": False,
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Voice Design from natural-language character descriptions).",
    },
    "qwen3_tts_clone": {
        "target": "tts",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "subdir": "tts/qwen3-tts-1.7b-base",
        "gated": False,
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (3-second zero-shot voice cloning / anchored identity lock).",
    },
    "qwen3_tts_custom": {
        "target": "tts",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "subdir": "tts/qwen3-tts-1.7b-customvoice",
        "gated": False,
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Preset speakers with natural-language emotion control).",
    },
    "chatterbox": {
        "target": "tts",
        "repo_id": "ResembleAI/chatterbox",
        "subdir": "tts/chatterbox",
        "gated": False,
        "license_tier": "mit",
        "license_note": "MIT License (Exaggeration intensity + CFG pacing control).",
    },
    "chatterbox_turbo": {
        "target": "tts",
        "repo_id": "ResembleAI/chatterbox-turbo",
        "subdir": "tts/chatterbox-turbo",
        "gated": False,
        "license_tier": "mit",
        "license_note": "MIT License (Native [laugh] [chuckle] [gasp] [sigh] [cough] tags).",
    },
    "ace_step_1_5": {
        "target": "music",
        "repo_id": "ACE-Step/Ace-Step1.5",
        "subdir": "music/ace-step-1.5",
        "gated": False,
        "license_tier": "mit",
        "license_note": "ACE-Step publishes the project under MIT. The specific downloaded checkpoint still needs license verification.",
    },
}


def resolve_models_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_dir = os.environ.get("AUDIO_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    workspace_models = Path("/workspace/models/audio")
    if workspace_models.parent.exists():
        return workspace_models
    return (Path(__file__).resolve().parent.parent / "models" / "audio").resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download self-contained audio models for GameAssetStudio.")
    parser.add_argument("--target", choices=("sfx", "tts", "music", "all"), default="sfx")
    parser.add_argument("--engine", default="", help="Optional specific engine key to download")
    parser.add_argument("--models-dir", default="", help="Destination audio models directory")
    parser.add_argument("--dry-run", action="store_true", help="Print download plan without network calls")
    args = parser.parse_args(argv)

    models_dir = resolve_models_dir(args.models_dir or None)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    selected: list[tuple[str, dict[str, Any]]] = []
    for eid, spec in MODEL_SPECS.items():
        if args.engine and eid != args.engine.strip():
            continue
        if not args.engine and args.target != "all" and spec["target"] != args.target:
            continue
        selected.append((eid, spec))

    if not selected:
        print(f"ERROR: No matching audio models for target={args.target!r}, engine={args.engine!r}", file=sys.stderr)
        return 2

    print(f"Audio models directory: {models_dir}")
    print(f"HF_TOKEN configured: {bool(hf_token)}")
    for eid, spec in selected:
        dest = models_dir / spec["subdir"]
        print(
            f"- [{eid}] repo={spec['repo_id']} -> {dest} "
            f"(license={spec['license_tier']}, gated={spec['gated']})\n"
            f"  Note: {spec['license_note']}"
        )
        if spec["gated"] and not hf_token:
            print(
                f"  WARNING: {spec['repo_id']} is gated. Accept its license on HuggingFace and set HF_TOKEN before downloading."
            )

    if args.dry_run:
        print("Dry run complete (no downloads performed).")
        return 0

    try:
        from huggingface_hub import snapshot_download  # type: ignore  # noqa: PLC0415
    except ImportError as exc:
        print(f"ERROR: huggingface_hub is required to download weights: {exc}", file=sys.stderr)
        return 1

    for eid, spec in selected:
        if spec["gated"] and not hf_token:
            print(f"SKIP [{eid}]: HF_TOKEN not set for gated repo {spec['repo_id']}.", file=sys.stderr)
            continue
        dest = models_dir / spec["subdir"]
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {spec['repo_id']} into {dest}...")
        snapshot_download(
            repo_id=spec["repo_id"],
            local_dir=str(dest),
            token=hf_token,
        )
        print(f"Downloaded [{eid}] cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
