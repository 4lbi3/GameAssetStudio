"""Optional Windows ACE-Step Turbo synthesis via a pinned local CPU build."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

from studio_audio.snapshot import AudioSnapshot, atomic_write_json, default_models_dir, sha256

ENGINE = "ace_step_lite"
REPO = "Serveurperso/ACE-Step-1.5-GGUF"
REVISION = "666ac70204440867d8c01ba4b119cc79c95b370a"
RUNTIME_REVISION = "973517be024ff8b6bbd50e0adc9e308ab2ed71b3"
GGML_REVISION = "ef4555b7aede4467a5de803b103615e0a5f30dd8"
SUBDIR = f"music/ace-step-lite/{REVISION}"
RUNTIME_SUBDIR = f"music/ace-step-lite/runtime-{RUNTIME_REVISION}"
RUNTIME_FILES = ("ace-synth.exe", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll")
MAX_DURATION_SECONDS = 20
SAMPLE_RATE = 48000
LICENSE = {
    "license_tier": "mit",
    "license_note": "MIT (ACE-Step 1.5 2B Turbo and pinned Serveurperso GGUF conversion)",
}
PROVENANCE = {
    "repo_id": REPO,
    "revision": REVISION,
    "base_repo_id": "ACE-Music/Ace-Step1.5",
    "runtime_revision": RUNTIME_REVISION,
    "ggml_revision": GGML_REVISION,
    "device": "cpu",
}
SNAPSHOT = AudioSnapshot(REPO, REVISION, SUBDIR, {
    "acestep-v15-turbo-Q4_K_M.gguf": (1445710272, "55b4d8514850f3d0f82536f37e99673aaf48df802b5ae5b153eea32a2e2daa5e"),
    "Qwen3-Embedding-0.6B-Q8_0.gguf": (784144960, "972f23255e46adfe744a0eb9a0039f3c63988f65753b0968d776e8b27168c321"),
    "vae-BF16.gguf": (337420928, "0599862ac5d15cd308e1d2e368373aea6c02e25ebd1737ad4a4562a0901b0ef8"),
})


def _process_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _runtime_digests(directory: Path) -> dict[str, str]:
    files = {path.name for path in directory.iterdir()}
    if files != set(RUNTIME_FILES):
        raise FileNotFoundError(f"ACE-Step Lite runtime is incomplete or contains extra files: {directory}")
    digests = {}
    for name in RUNTIME_FILES:
        path = directory / name
        if not path.is_file() or path.resolve() != directory.resolve() / name:
            raise FileNotFoundError(f"ACE-Step Lite runtime file missing or redirected: {path}")
        digests[name] = sha256(path)
    return digests


def verify_runtime(directory: Path) -> str:
    try:
        receipt = json.loads(directory.with_suffix(".verified.json").read_text(encoding="utf-8"))
        digests = _runtime_digests(directory)
    except (OSError, ValueError) as exc:
        raise FileNotFoundError("ACE-Step Lite needs the registered Windows CPU build of ace-synth.") from exc
    if receipt != {"revision": RUNTIME_REVISION, "files": digests}:
        raise FileNotFoundError("ACE-Step Lite runtime files differ from the locally registered build.")
    return digests["ace-synth.exe"]


def installed(models_dir: Path) -> bool:
    if not SNAPSHOT.installed(models_dir / SUBDIR):
        return False
    try:
        verify_runtime(models_dir / RUNTIME_SUBDIR)
    except FileNotFoundError:
        return False
    return True


def register_runtime(source: Path, directory: Path) -> None:
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix="ace-runtime-") as stage:
        staged = Path(stage)
        for name in RUNTIME_FILES:
            shutil.copyfile(source / name, staged / name)
        result = subprocess.run(
            [str(staged / "ace-synth.exe"), "--help"], cwd=staged,
            capture_output=True, text=True, timeout=30, creationflags=_process_flags(),
        )
        version_line = f"acestep.cpp {RUNTIME_REVISION[:7]} "
        # This version prints its usage banner and returns 1 for --help.
        if result.returncode != 1 or not any(line.startswith(version_line) for line in (result.stdout + result.stderr).splitlines()):
            raise ValueError(f"ACE-Step Lite requires the ace-synth build of source revision {RUNTIME_REVISION}.")
        digests = _runtime_digests(staged)
        directory.mkdir(exist_ok=True)
        for name in RUNTIME_FILES:
            (staged / name).replace(directory / name)
        atomic_write_json(directory.with_suffix(".verified.json"), {"revision": RUNTIME_REVISION, "files": digests})


def synthesize(
    models_dir: Path,
    out_dir: Path,
    base_name: str,
    request: dict,
    seed: int,
    variants: int,
) -> tuple[list[dict], str]:
    model_dir = models_dir / SUBDIR
    runtime_dir = models_dir / RUNTIME_SUBDIR
    SNAPSHOT.verify(model_dir)
    runtime_sha256 = verify_runtime(runtime_dir)
    files = []
    with TemporaryDirectory(dir=out_dir, prefix="ace-lite-") as stage:
        staged = Path(stage)
        for index in range(variants):
            variant_seed = seed + index
            request_path = staged / f"variant_{index + 1}.json"
            request_path.write_text(json.dumps({
                **request,
                "seed": variant_seed,
                "inference_steps": 8,
                "task_type": "text2music",
                "audio_codes": "",
                "output_format": "wav16",
            }), encoding="utf-8")
            result = subprocess.run(
                [str(runtime_dir / "ace-synth.exe"), "--models", str(model_dir),
                 "--request", str(request_path), "--device", "CPU"],
                cwd=staged, capture_output=True, encoding="utf-8", errors="replace", timeout=210,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
                creationflags=_process_flags(),
            )
            wav_path = staged / f"{request_path.stem}0.wav"
            if result.returncode or not wav_path.is_file():
                raise RuntimeError(f"ACE-Step Lite synthesis failed: {result.stderr.strip()[-1000:]}")
            with wave.open(str(wav_path), "rb") as wav:
                if wav.getnchannels() != 2 or wav.getframerate() != SAMPLE_RATE or wav.getnframes() == 0:
                    raise RuntimeError("ACE-Step Lite produced an invalid stereo 48 kHz WAV.")
                duration = wav.getnframes() / SAMPLE_RATE
            files.append((wav_path, {
                "variant": index + 1,
                "seed": variant_seed,
                "raw_wav_path": str(out_dir / f"{base_name}_raw_v{index + 1}.wav"),
                "duration_s": round(duration, 3),
            }))
        for wav_path, entry in files:
            wav_path.replace(entry["raw_wav_path"])
    return [entry for _, entry in files], runtime_sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or explicitly install ACE-Step Lite models and Windows CPU runtime.")
    parser.add_argument("--models-dir", type=Path, default=default_models_dir())
    parser.add_argument("--download", action="store_true", help="Download the exact GGUF model files before verifying them")
    parser.add_argument("--runtime-dir", type=Path, help="Register the Release directory of the pinned Windows CPU build")
    args = parser.parse_args(argv)
    models_dir = args.models_dir.resolve()
    try:
        SNAPSHOT.install(models_dir / SUBDIR, download=args.download)
        if args.runtime_dir:
            register_runtime(args.runtime_dir.resolve(), models_dir / RUNTIME_SUBDIR)
        runtime_hash = verify_runtime(models_dir / RUNTIME_SUBDIR)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Verified {REPO}@{REVISION} (MIT), ace-synth SHA-256 {runtime_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
