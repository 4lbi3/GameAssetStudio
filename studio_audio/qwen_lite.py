"""Pinned Qwen3-TTS CustomVoice snapshot for optional CPU synthesis."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

from studio_audio.snapshot import AudioSnapshot, default_models_dir

ENGINE = "qwen3_tts_lite"
REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
REVISION = "85e237c12c027371202489a0ec509ded67b5e4b5"
SUBDIR = f"tts/qwen3-tts-0.6b-customvoice/{REVISION}"
LICENSE = {
    "license_tier": "apache_2_0",
    "license_note": "Apache 2.0 (publisher's Qwen3-TTS 0.6B CustomVoice snapshot)",
}
PROVENANCE = {"repo_id": REPO, "revision": REVISION, "device": "cpu"}
MAX_TEXT_LENGTH = 240
MAX_CODEC_TOKENS = 128
SPEAKERS = ("Ryan", "Aiden", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee")
LANGUAGES = ("Auto", "Chinese", "English", "French", "German", "Italian", "Japanese", "Korean", "Portuguese", "Russian", "Spanish")
MODEL_FILES = {
    "config.json": (4908, "81aca2b6fac304944d8acf345272d8a9a727d5fc2e2e66b222ab4729340c7455"),
    "generation_config.json": (245, "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa"),
    "merges.txt": (1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    "model.safetensors": (1811626576, "bc3c7e785eb961179c25450d1acff03f839e0002f2f3a5aeb67b5735c0fa2adb"),
    "preprocessor_config.json": (127, "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119"),
    "speech_tokenizer/config.json": (2336, "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167"),
    "speech_tokenizer/configuration.json": (76, "6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd"),
    "speech_tokenizer/model.safetensors": (682293092, "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"),
    "speech_tokenizer/preprocessor_config.json": (234, "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb"),
    "tokenizer_config.json": (7344, "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670"),
    "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
}
SNAPSHOT = AudioSnapshot(REPO, REVISION, SUBDIR, MODEL_FILES)


def runtime_available() -> bool:
    try:
        return version("qwen-tts") == "0.1.1" and version("transformers") == "4.57.3"
    except PackageNotFoundError:
        return False


def preset_options(speaker: str, language: str) -> tuple[str, str]:
    supported_speaker = next((name for name in SPEAKERS if name.casefold() == speaker.casefold()), None)
    if supported_speaker is None:
        raise ValueError(f"Unsupported Qwen3-TTS Lite speaker {speaker!r}. Choose {', '.join(SPEAKERS)}.")
    supported_language = next((name for name in LANGUAGES if name.casefold() == language.casefold()), None)
    if supported_language is None:
        raise ValueError(f"Unsupported Qwen3-TTS Lite language {language!r}. Choose {', '.join(LANGUAGES)}.")
    return supported_speaker, supported_language


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or explicitly install the pinned Qwen3-TTS Lite snapshot.")
    parser.add_argument("--models-dir", type=Path, default=default_models_dir())
    parser.add_argument("--download", action="store_true", help="Download the exact publisher snapshot before verifying it")
    args = parser.parse_args(argv)
    directory = (args.models_dir / SUBDIR).resolve()
    try:
        SNAPSHOT.install(directory, download=args.download)
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Verified {REPO}@{REVISION} (Apache-2.0) at {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
