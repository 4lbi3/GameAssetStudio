"""Self-contained Audio Studio inference server (Port 8192).

Lazy-loads at most ONE audio model at a time on GPU (SFX, Emotional TTS, or Music)
and supports explicit /unload so ComfyUI and Audio models never thrash 16 GB VRAM.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from aiohttp import web

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_audio import ace_lite, qwen_lite  # noqa: E402
from studio_runtime import laptop_models, audio_post  # noqa: E402

AUDIO_PORT = int(os.environ.get("AUDIO_PORT", "8192"))
AUDIO_MODELS_DIR = Path(os.environ.get("AUDIO_MODELS_DIR", "/workspace/models/audio")).resolve()

AUDIO_ENGINES: dict[str, dict[str, Any]] = {
    "stable_audio_open_small": {
        "id": "stable_audio_open_small",
        "display_name": "Stable Audio Open Small",
        "category": "sfx",
        "repo_id": "stabilityai/stable-audio-open-small",
        "license_tier": "commercial_indie",
        "license_note": "Stability Community License (commercial-free < $1M/yr revenue)",
        "gated": True,
        "sample_rate": 44100,
        "max_duration_s": 11.0,
        "vram_gb_est": 4.0,
        "local_subdir": "sfx/stable-audio-open-small",
    },
    "tangoflux": {
        "id": "tangoflux",
        "display_name": "TangoFlux (Research Foley)",
        "category": "sfx",
        "repo_id": "declare-lab/TangoFlux",
        "license_tier": "non_commercial_research",
        "license_note": "Non-commercial / research license — do not ship in commercial builds without clearance",
        "gated": False,
        "sample_rate": 44100,
        "max_duration_s": 30.0,
        "vram_gb_est": 7.5,
        "local_subdir": "sfx/tangoflux",
    },
    "procedural_synth": {
        "id": "procedural_synth",
        "display_name": "Procedural Synth (Built-in CC0)",
        "category": "sfx",
        "repo_id": "builtin",
        "license_tier": "cc0_procedural",
        "license_note": "Deterministic built-in procedural synthesizer (CC0 / offline fallback)",
        "gated": False,
        "sample_rate": 44100,
        "max_duration_s": 30.0,
        "vram_gb_est": 0.0,
        "local_subdir": "",
    },
    "qwen3_tts_voicedesign": {
        "id": "qwen3_tts_voicedesign",
        "display_name": "Qwen3-TTS 1.7B VoiceDesign",
        "category": "vo",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Natural-language voice design & emotion direction)",
        "gated": False,
        "sample_rate": 24000,
        "max_duration_s": 30.0,
        "vram_gb_est": 4.5,
        "local_subdir": "tts/qwen3-tts-1.7b-voicedesign",
    },
    "qwen3_tts_clone": {
        "id": "qwen3_tts_clone",
        "display_name": "Qwen3-TTS 1.7B Clone",
        "category": "vo",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Zero-shot character voice cloning)",
        "gated": False,
        "sample_rate": 24000,
        "max_duration_s": 30.0,
        "vram_gb_est": 4.5,
        "local_subdir": "tts/qwen3-tts-1.7b-base",
    },
    "qwen3_tts_custom": {
        "id": "qwen3_tts_custom",
        "display_name": "Qwen3-TTS 1.7B CustomVoice",
        "category": "vo",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Preset speakers with emotion style instruct)",
        "gated": False,
        "sample_rate": 24000,
        "max_duration_s": 30.0,
        "vram_gb_est": 4.5,
        "local_subdir": "tts/qwen3-tts-1.7b-customvoice",
    },
    qwen_lite.ENGINE: {
        "id": qwen_lite.ENGINE,
        "display_name": "Qwen3-TTS Lite (0.6B CPU)",
        "category": "vo",
        **qwen_lite.PROVENANCE,
        **qwen_lite.LICENSE,
        "gated": False,
        "sample_rate": 24000,
        "max_duration_s": 10.24,
        "max_text_length": qwen_lite.MAX_TEXT_LENGTH,
        "speakers": qwen_lite.SPEAKERS,
        "languages": qwen_lite.LANGUAGES,
        "vram_gb_est": 0.0,
        "local_subdir": qwen_lite.SUBDIR,
    },
    "chatterbox": {
        "id": "chatterbox",
        "display_name": "Chatterbox (Exaggeration)",
        "category": "vo",
        "repo_id": "ResembleAI/chatterbox",
        "license_tier": "mit",
        "license_note": "MIT License (Exaggeration intensity knob & CFG pacing)",
        "gated": False,
        "sample_rate": 24000,
        "max_duration_s": 30.0,
        "vram_gb_est": 4.0,
        "local_subdir": "tts/chatterbox",
    },
    "chatterbox_turbo": {
        "id": "chatterbox_turbo",
        "display_name": "Chatterbox Turbo ([laugh]/[gasp])",
        "category": "vo",
        "repo_id": "ResembleAI/chatterbox-turbo",
        "license_tier": "mit",
        "license_note": "MIT License (Paralinguistic [laugh] [chuckle] [gasp] [sigh] [cough])",
        "gated": False,
        "sample_rate": 24000,
        "max_duration_s": 30.0,
        "vram_gb_est": 3.5,
        "local_subdir": "tts/chatterbox-turbo",
    },
    "procedural_vo": {
        "id": "procedural_vo",
        "display_name": "Procedural VO (Built-in CC0)",
        "category": "vo",
        "repo_id": "builtin",
        "license_tier": "cc0_procedural",
        "license_note": "Deterministic built-in formant VO synthesizer (CC0 / offline fallback)",
        "gated": False,
        "sample_rate": 24000,
        "max_duration_s": 30.0,
        "vram_gb_est": 0.0,
        "local_subdir": "",
    },
    "ace_step_1_5": {
        "id": "ace_step_1_5",
        "display_name": "ACE-Step 1.5 (Music / BGM)",
        "category": "music",
        "repo_id": "ACE-Step/Ace-Step1.5",
        "license_tier": "mit",
        "license_note": "ACE-Step publishes the project under MIT. The specific downloaded checkpoint still needs license verification.",
        "gated": False,
        "sample_rate": 44100,
        "max_duration_s": 180.0,
        "vram_gb_est": 6.0,
        "local_subdir": "music/ace-step-1.5",
    },
    ace_lite.ENGINE: {
        "id": ace_lite.ENGINE,
        "display_name": "ACE-Step Lite (2B Turbo CPU)",
        "category": "music",
        **ace_lite.PROVENANCE,
        **ace_lite.LICENSE,
        "gated": False,
        "sample_rate": ace_lite.SAMPLE_RATE,
        "max_duration_s": ace_lite.MAX_DURATION_SECONDS,
        "vram_gb_est": 0.0,
        "local_subdir": ace_lite.SUBDIR,
    },
    "procedural_music": {
        "id": "procedural_music",
        "display_name": "Procedural Loop BGM (Built-in CC0)",
        "category": "music",
        "repo_id": "builtin",
        "license_tier": "cc0_procedural",
        "license_note": "Deterministic BPM/key music loop synthesizer (CC0 / offline fallback)",
        "gated": False,
        "sample_rate": 44100,
        "max_duration_s": 180.0,
        "vram_gb_est": 0.0,
        "local_subdir": "",
    },
}

_PROCEDURAL_ENGINES = {"procedural_synth", "procedural_vo", "procedural_music"}


def _safe_name(raw: str, fallback: str = "audio") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "").strip().lower()).strip("_-")
    return cleaned[:48] if cleaned else fallback


def _dir_has_weights(path: Path) -> bool:
    if not path.is_dir() or (path / ".studio-installing").exists():
        return False
    for pat in ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "model_config.json", "config.json"):
        if any(path.glob(pat)):
            return True
    return False


def _torch_cuda_stats() -> dict[str, Any]:
    cpu_status = {"cuda_available": False, "vram_allocated_mb": 0.0, "vram_reserved_mb": 0.0}
    if laptop_models.active():
        return cpu_status
    try:
        import torch  # type: ignore  # noqa: PLC0415

        cuda_ok = bool(torch.cuda.is_available())
        if not cuda_ok:
            return cpu_status
        return {
            "cuda_available": True,
            "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
            "vram_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
        }
    except Exception:
        return cpu_status


def _rewrite_tags_for_qwen(text: str) -> tuple[str, list[str]]:
    tags = re.findall(r"\[(laugh|chuckle|gasp|sigh|cough|whisper|shout)\]", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\[(laugh|chuckle|gasp|sigh|cough|whisper|shout)\]\s*", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned or text), [t.lower() for t in tags]


class AudioEngineManager:
    """Thread/async-safe single-resident audio model manager across SFX, TTS, and Music."""

    def __init__(
        self,
        models_dir: Path | None = None,
        allowed_out_roots: tuple[Path, ...] | None = None,
    ) -> None:
        self.models_dir = (models_dir or AUDIO_MODELS_DIR).resolve()
        if allowed_out_roots is not None:
            self.allowed_out_roots = tuple(Path(r).resolve() for r in allowed_out_roots)
        elif Path("/workspace/output").is_dir():
            self.allowed_out_roots = (Path("/workspace/output").resolve(),)
        else:
            self.allowed_out_roots = (
                (STUDIO_ROOT / "output").resolve(),
                Path(tempfile.gettempdir()).resolve(),
            )
        self.lock = asyncio.Lock()
        self._thread_lock = threading.RLock()
        self.active_model_name: str | None = None
        self.active_model_obj: Any = None

    def _confine_out_dir(self, raw_dir: Any) -> Path:
        raw_str = str(raw_dir or "").strip()
        if not raw_str:
            default_base = Path("/workspace/output") if Path("/workspace/output").is_dir() else (STUDIO_ROOT / "output")
            raw_str = str(default_base / "audio_tmp")
        cand = Path(raw_str)
        if ".." in cand.parts:
            raise ValueError(f"Unsafe out_dir path traversal: {raw_str!r}")
        for anc in (cand, *cand.parents):
            if anc.exists() and anc.is_symlink():
                raise ValueError(f"Symlink prohibited in out_dir path: {raw_str!r}")
        resolved = cand.resolve()
        for root in self.allowed_out_roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        raise ValueError(f"out_dir must reside under allowed output roots: {resolved}")

    def _confine_ref_wav(self, raw_path: Any) -> str:
        raw_str = str(raw_path or "").strip()
        if not raw_str:
            return ""
        cand = Path(raw_str)
        if ".." in cand.parts:
            raise ValueError(f"Unsafe reference_wav_path: {raw_str!r}")
        if cand.is_symlink():
            raise ValueError(f"Symlink prohibited in reference_wav_path: {raw_str!r}")
        resolved = cand.resolve()
        for root in self.allowed_out_roots:
            try:
                resolved.relative_to(root)
                return str(resolved)
            except ValueError:
                continue
        raise ValueError(f"reference_wav_path must reside under allowed output roots: {resolved}")

    def engine_installed(self, engine_id: str) -> bool:
        spec = AUDIO_ENGINES.get(engine_id)
        if not spec:
            return False
        if engine_id in _PROCEDURAL_ENGINES:
            return True
        if engine_id == qwen_lite.ENGINE:
            return qwen_lite.runtime_available() and qwen_lite.SNAPSHOT.installed(self.models_dir / qwen_lite.SUBDIR)
        if engine_id == ace_lite.ENGINE:
            return ace_lite.installed(self.models_dir)
        subdir = str(spec.get("local_subdir") or "").strip()
        return _dir_has_weights(self.models_dir / subdir) if subdir else False

    def status_snapshot(self) -> dict[str, Any]:
        stats = _torch_cuda_stats()
        engines_out: dict[str, Any] = {}
        for eid, spec in AUDIO_ENGINES.items():
            if laptop_models.active() and eid not in laptop_models.LITE_AUDIO_CATALOG:
                continue
            engines_out[eid] = {
                **spec,
                "installed": self.engine_installed(eid),
                "loaded": self.active_model_name == eid,
            }
        return {
            "ok": True,
            "service": "studio-audio",
            "port": AUDIO_PORT,
            "loaded_model": self.active_model_name,
            "models_dir": str(self.models_dir),
            "hf_token_set": bool(os.environ.get("HF_TOKEN", "").strip()),
            "engines": engines_out,
            **stats,
        }

    def unload_sync(self) -> dict[str, Any]:
        with self._thread_lock:
            prev = self.active_model_name
            obj = self.active_model_obj
            if isinstance(obj, tuple):
                for part in obj:
                    if callable(getattr(part, "to", None)):
                        try:
                            part.to("cpu")
                        except Exception:
                            pass
                    for attr in (
                        "model", "vae", "text_encoder", "tokenizer", "lm_model", "transformer",
                        "t3", "s3gen", "ve", "conds", "watermarker",
                    ):
                        val = getattr(part, attr, None)
                        if val is not None:
                            if callable(getattr(val, "to", None)):
                                try:
                                    val.to("cpu")
                                except Exception:
                                    pass
                            try:
                                setattr(part, attr, None)
                            except Exception:
                                pass
            obj = None
            self.active_model_obj = None
            self.active_model_name = None
            gc.collect()
            gc.collect()
            try:
                torch = sys.modules.get("torch")
                if not laptop_models.active() and torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
            stats = _torch_cuda_stats()
            return {"ok": True, "unloaded": prev, **stats}

    def _load_stable_audio_sync(self) -> Any:
        weight_dir = self.models_dir / AUDIO_ENGINES["stable_audio_open_small"]["local_subdir"]
        if not _dir_has_weights(weight_dir):
            raise FileNotFoundError(
                f"Stable Audio Open Small weights not found in {weight_dir}. "
                "Run: python3 /workspace/scripts/download_audio_models.py --target sfx"
            )
        import torch  # type: ignore  # noqa: PLC0415

        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            from diffusers import StableAudioPipeline  # type: ignore  # noqa: PLC0415

            dtype = torch.float16 if device == "cuda" else torch.float32
            pipe = StableAudioPipeline.from_pretrained(str(weight_dir), torch_dtype=dtype, local_files_only=True)
            pipe = pipe.to(device)
            return ("diffusers", pipe, device)
        except Exception:
            pass

        from stable_audio_tools import get_pretrained_model  # type: ignore  # noqa: PLC0415
        from stable_audio_tools.models.factory import create_model_from_config  # type: ignore  # noqa: PLC0415
        from stable_audio_tools.models.utils import load_ckpt_state_dict  # type: ignore  # noqa: PLC0415

        cfg_path = weight_dir / "model_config.json"
        ckpts = list(weight_dir.glob("*.safetensors")) + list(weight_dir.glob("*.ckpt"))
        if cfg_path.is_file() and ckpts:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            model = create_model_from_config(cfg)
            model.load_state_dict(load_ckpt_state_dict(str(ckpts[0])), strict=False)
            model = model.to(device).eval()
            return ("stable_audio_tools", model, cfg, device)
        model, cfg = get_pretrained_model(str(weight_dir))
        model = model.to(device).eval()
        return ("stable_audio_tools", model, cfg, device)

    def _load_tangoflux_sync(self) -> Any:
        weight_dir = self.models_dir / AUDIO_ENGINES["tangoflux"]["local_subdir"]
        if not _dir_has_weights(weight_dir):
            raise FileNotFoundError(
                f"TangoFlux weights not found in {weight_dir}. "
                "Run: python3 /workspace/scripts/download_audio_models.py --engine tangoflux"
            )
        import torch  # type: ignore  # noqa: PLC0415
        from diffusers import AutoencoderOobleck  # type: ignore  # noqa: PLC0415
        from safetensors.torch import load_file  # type: ignore  # noqa: PLC0415
        from tangoflux.model import TangoFlux  # type: ignore  # noqa: PLC0415

        device = "cuda" if torch.cuda.is_available() else "cpu"
        vae = AutoencoderOobleck()
        vae.load_state_dict(load_file(str(weight_dir / "vae.safetensors")))
        config = json.loads((weight_dir / "config.json").read_text(encoding="utf-8"))
        model = TangoFlux(config)
        model.load_state_dict(load_file(str(weight_dir / "tangoflux.safetensors")), strict=False)
        vae.to(device).eval()
        model.to(device).eval()

        class _LocalTangoFluxWrapper:
            def __init__(self, vae_m: Any, tf_m: Any) -> None:
                self.vae = vae_m
                self.model = tf_m

            def generate(self, prompt: str, steps: int = 25, duration: float = 10, guidance_scale: float = 4.5) -> Any:
                with torch.no_grad():
                    latents = self.model.inference_flow(
                        prompt,
                        duration=duration,
                        num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                    )
                    wave = self.vae.decode(latents.transpose(2, 1)).sample.cpu()[0]
                sr_vae = int(getattr(getattr(self.vae, "config", None), "sampling_rate", 44100) or 44100)
                waveform_end = int(float(duration) * sr_vae)
                return wave[:, :waveform_end]

        return ("tangoflux", _LocalTangoFluxWrapper(vae, model), device)

    def _load_tts_sync(self, engine: str) -> Any:
        if engine == qwen_lite.ENGINE:
            weight_dir = self.models_dir / qwen_lite.SUBDIR
            qwen_lite.SNAPSHOT.verify(weight_dir)
            if not qwen_lite.runtime_available():
                raise FileNotFoundError("Qwen3-TTS Lite requires qwen-tts 0.1.1 and Transformers 4.57.3 in the Audio Studio environment.")
            from qwen_tts import Qwen3TTSModel  # type: ignore  # noqa: PLC0415

            model = Qwen3TTSModel.from_pretrained(
                str(weight_dir),
                device_map="cpu",
                dtype="auto",
                attn_implementation="sdpa",
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
            )
            return ("qwen3_tts", engine, model)

        spec = AUDIO_ENGINES[engine]
        weight_dir = self.models_dir / spec["local_subdir"]
        if not _dir_has_weights(weight_dir):
            raise FileNotFoundError(
                f"TTS weights for {engine} not found in {weight_dir}. "
                f"Run: python3 /workspace/scripts/download_audio_models.py --engine {engine}"
            )
        import torch  # type: ignore  # noqa: PLC0415

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if engine.startswith("qwen3_tts"):
            from qwen_tts import Qwen3TTSModel  # type: ignore  # noqa: PLC0415

            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            model = Qwen3TTSModel.from_pretrained(str(weight_dir), device_map=device, dtype=dtype)
            return ("qwen3_tts", engine, model)
        if engine == "chatterbox":
            from chatterbox.tts import ChatterboxTTS  # type: ignore  # noqa: PLC0415

            cdev = "cuda" if torch.cuda.is_available() else "cpu"
            model = ChatterboxTTS.from_local(str(weight_dir), device=cdev) if hasattr(ChatterboxTTS, "from_local") else ChatterboxTTS.from_pretrained(device=cdev)
            return ("chatterbox", model)
        if engine == "chatterbox_turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore  # noqa: PLC0415

            cdev = "cuda" if torch.cuda.is_available() else "cpu"
            model = ChatterboxTurboTTS.from_local(str(weight_dir), device=cdev) if hasattr(ChatterboxTurboTTS, "from_local") else ChatterboxTurboTTS.from_pretrained(device=cdev)
            return ("chatterbox_turbo", model)
        raise ValueError(f"Unsupported TTS engine loader: {engine}")

    def _load_music_sync(self) -> Any:
        weight_dir = self.models_dir / AUDIO_ENGINES["ace_step_1_5"]["local_subdir"]
        if not _dir_has_weights(weight_dir):
            raise FileNotFoundError(
                f"ACE-Step 1.5 weights not found in {weight_dir}. "
                "Run: python3 /workspace/scripts/download_audio_models.py --target music"
            )
        os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(weight_dir)
        import torch  # type: ignore  # noqa: PLC0415
        from acestep.handler import AceStepHandler  # type: ignore  # noqa: PLC0415
        import acestep.inference as ac_inf  # type: ignore  # noqa: PLC0415

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dit_handler = AceStepHandler()
        status_msg, ok = dit_handler.initialize_service(
            project_root="/opt/ACE-Step-1.5",
            config_path="acestep-v15-turbo",
            device=device,
            use_flash_attention=False,
            compile_model=False,
            offload_to_cpu=False,
            use_mlx_dit=False,
        )
        if not ok:
            raise RuntimeError(f"ACE-Step 1.5 init failed: {status_msg}")
        return ("ace_step_1_5", ac_inf, dit_handler, device)

    def _generate_sfx_sync(self, params: dict[str, Any]) -> dict[str, Any]:
        engine = str(params.get("engine") or "stable_audio_open_small").strip().lower()
        if engine not in AUDIO_ENGINES or AUDIO_ENGINES[engine]["category"] != "sfx":
            raise ValueError(f"Unsupported SFX engine: {engine!r}")
        spec = AUDIO_ENGINES[engine]
        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        neg = str(params.get("negative_prompt") or "").strip()
        max_dur = float(spec["max_duration_s"])
        duration_s = max(0.25, min(max_dur, float(params.get("duration_s") or 2.0)))
        steps = max(4, min(100, int(params.get("steps") or 25)))
        cfg_scale = max(1.0, min(15.0, float(params.get("cfg_scale") or 5.0)))
        seed = int(params.get("seed") or 42)
        variants = max(1, min(8, int(params.get("variants") or 1)))
        out_dir = self._confine_out_dir(params.get("out_dir"))
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = _safe_name(str(params.get("base_name") or "sfx"), "sfx")
        auto_unload = bool(params.get("auto_unload", True))
        allow_fallback = bool(params.get("allow_procedural_fallback", False))

        sr = int(spec["sample_rate"])
        used_engine = engine
        files: list[dict[str, Any]] = []

        with self._thread_lock:
            try:
                if engine == "procedural_synth":
                    for idx in range(variants):
                        vseed = seed + idx
                        arr = audio_post.synthesize_procedural_sfx(prompt, duration_s=duration_s, sample_rate=sr, seed=vseed)
                        wav_p = audio_post.write_wav(out_dir / f"{base_name}_raw_v{idx + 1}.wav", arr, sample_rate=sr)
                        files.append({"variant": idx + 1, "seed": vseed, "raw_wav_path": str(wav_p), "duration_s": round(duration_s, 3)})
                else:
                    try:
                        if self.active_model_name != engine:
                            self.unload_sync()
                            if engine == "stable_audio_open_small":
                                self.active_model_obj = self._load_stable_audio_sync()
                            elif engine == "tangoflux":
                                self.active_model_obj = self._load_tangoflux_sync()
                            self.active_model_name = engine

                        backend = self.active_model_obj
                        import torch  # type: ignore  # noqa: PLC0415

                        for idx in range(variants):
                            vseed = seed + idx
                            gen = torch.Generator(device="cpu").manual_seed(vseed)
                            if backend[0] == "diffusers":
                                pipe = backend[1]
                                out = pipe(
                                    prompt,
                                    negative_prompt=neg or None,
                                    num_inference_steps=steps,
                                    audio_end_in_s=duration_s,
                                    guidance_scale=cfg_scale,
                                    generator=gen,
                                )
                                wav_np = out.audios[0].T
                            elif backend[0] == "stable_audio_tools":
                                from stable_audio_tools.inference.generation import generate_diffusion_cond  # type: ignore  # noqa: PLC0415

                                model, cfg, device = backend[1], backend[2], backend[3]
                                sample_size = int(cfg.get("sample_size", sr * int(math.ceil(max_dur))))
                                sr = int(cfg.get("sample_rate", sr))
                                conditioning = [{"prompt": prompt, "seconds_start": 0, "seconds_total": duration_s}]
                                with torch.no_grad():
                                    output = generate_diffusion_cond(
                                        model,
                                        steps=steps,
                                        cfg_scale=cfg_scale,
                                        conditioning=conditioning,
                                        sample_size=sample_size,
                                        seed=vseed,
                                        device=device,
                                    )
                                arr_t = output[0].detach().cpu().float().numpy()
                                max_n = min(arr_t.shape[-1], int(round(duration_s * sr)))
                                wav_np = arr_t[:, :max_n].T
                            elif backend[0] == "tangoflux":
                                tf_model = backend[1]
                                torch.manual_seed(vseed)
                                if torch.cuda.is_available():
                                    torch.cuda.manual_seed_all(vseed)
                                arr_t = tf_model.generate(prompt, steps=steps, duration=duration_s, guidance_scale=cfg_scale)
                                wav_np = arr_t.detach().cpu().float().numpy() if hasattr(arr_t, "detach") else arr_t
                            else:
                                raise RuntimeError(f"Unknown backend tuple: {backend[0]}")

                            wav_p = audio_post.write_wav(out_dir / f"{base_name}_raw_v{idx + 1}.wav", wav_np, sample_rate=sr)
                            files.append({
                                "variant": idx + 1,
                                "seed": vseed,
                                "raw_wav_path": str(wav_p),
                                "duration_s": round(duration_s, 3),
                            })
                        backend = None
                        pipe = model = tf_model = None
                    except Exception as gpu_exc:
                        if not allow_fallback:
                            raise
                        used_engine = "procedural_synth"
                        spec = AUDIO_ENGINES["procedural_synth"]
                        for idx in range(variants):
                            vseed = seed + idx
                            arr = audio_post.synthesize_procedural_sfx(prompt, duration_s=duration_s, sample_rate=sr, seed=vseed)
                            wav_p = audio_post.write_wav(out_dir / f"{base_name}_raw_v{idx + 1}.wav", arr, sample_rate=sr)
                            files.append({
                                "variant": idx + 1,
                                "seed": vseed,
                                "raw_wav_path": str(wav_p),
                                "duration_s": round(duration_s, 3),
                                "fallback_reason": str(gpu_exc),
                            })
            finally:
                if auto_unload:
                    self.unload_sync()

        return {
            "ok": True,
            "engine": used_engine,
            "requested_engine": engine,
            "license_tier": spec["license_tier"],
            "license_note": spec["license_note"],
            "sample_rate": sr,
            "files": files,
            "unloaded": self.active_model_name is None,
        }

    def _generate_tts_sync(self, params: dict[str, Any]) -> dict[str, Any]:
        engine = str(params.get("engine") or "qwen3_tts_voicedesign").strip().lower()
        if engine not in AUDIO_ENGINES or AUDIO_ENGINES[engine]["category"] != "vo":
            raise ValueError(f"Unsupported TTS engine: {engine!r}")
        text = str(params.get("text") or params.get("prompt") or "").strip()
        if not text:
            raise ValueError("text is required")
        if engine == qwen_lite.ENGINE:
            if len(text) > qwen_lite.MAX_TEXT_LENGTH:
                raise ValueError(f"Qwen3-TTS Lite accepts up to {qwen_lite.MAX_TEXT_LENGTH} characters per line.")
            if params.get("reference_wav_path") or params.get("reference_text"):
                raise ValueError("Qwen3-TTS Lite uses preset speakers and does not accept a voice reference.")
        voice_desc = str(params.get("voice_description") or "").strip()
        speaker_preset = str(params.get("speaker_preset") or "Ryan").strip()
        language = str(params.get("language") or "English").strip()
        if engine == qwen_lite.ENGINE:
            speaker_preset, language = qwen_lite.preset_options(speaker_preset, language)
        emotion = str(params.get("emotion") or "neutral").strip().lower()
        delivery = str(params.get("delivery_style") or "").strip()
        exag = max(0.2, min(2.0, float(params.get("exaggeration") or 0.5)))
        cfg_w = max(0.2, min(1.0, float(params.get("cfg_weight") or 0.5)))
        ref_wav = self._confine_ref_wav(params.get("reference_wav_path"))
        ref_text = str(params.get("reference_text") or "").strip()
        if engine == "qwen3_tts_voicedesign" and ref_wav and Path(ref_wav).is_file():
            engine = "qwen3_tts_clone"
        spec = AUDIO_ENGINES[engine]
        seed = int(params.get("seed") or 42)
        variants = max(1, min(8, int(params.get("variants") or 1)))
        out_dir = self._confine_out_dir(params.get("out_dir"))
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = _safe_name(str(params.get("base_name") or "vo"), "vo")
        auto_unload = bool(params.get("auto_unload", True))
        allow_fallback = engine != qwen_lite.ENGINE and bool(params.get("allow_procedural_fallback", False))

        sr = int(spec["sample_rate"])
        used_engine = engine
        files: list[dict[str, Any]] = []

        with self._thread_lock:
            try:
                if engine == "procedural_vo":
                    for idx in range(variants):
                        vseed = seed + idx
                        arr = audio_post.synthesize_procedural_vo(text, emotion=emotion, sample_rate=sr, seed=vseed)
                        wav_p = audio_post.write_wav(out_dir / f"{base_name}_raw_v{idx + 1}.wav", arr, sample_rate=sr)
                        files.append({
                            "variant": idx + 1,
                            "seed": vseed,
                            "raw_wav_path": str(wav_p),
                            "duration_s": round(arr.shape[0] / float(sr), 3),
                        })
                else:
                    try:
                        if self.active_model_name != engine:
                            self.unload_sync()
                            self.active_model_obj = self._load_tts_sync(engine)
                            self.active_model_name = engine

                        backend = self.active_model_obj
                        import torch  # type: ignore  # noqa: PLC0415

                        for idx in range(variants):
                            vseed = seed + idx
                            if engine == qwen_lite.ENGINE:
                                torch.random.default_generator.manual_seed(vseed)
                            else:
                                torch.manual_seed(vseed)
                            if backend[0] == "qwen3_tts":
                                q_eng, model = backend[1], backend[2]
                                clean_txt, tags = _rewrite_tags_for_qwen(text)
                                instruct_parts = [p for p in (voice_desc, f"emotion: {emotion}" if emotion else "", delivery, (", ".join(tags) + " delivery") if tags else "") if p]
                                instruct = "; ".join(instruct_parts) or "Natural clear expressive video game dialogue."
                                if q_eng == "qwen3_tts_clone" and ref_wav and Path(ref_wav).is_file():
                                    wavs, out_sr = model.generate_voice_clone(
                                        text=clean_txt,
                                        language=language,
                                        ref_audio=ref_wav,
                                        ref_text=ref_text or clean_txt,
                                    )
                                elif q_eng == qwen_lite.ENGINE:
                                    wavs, out_sr = model.generate_custom_voice(
                                        text=clean_txt,
                                        language=language,
                                        speaker=speaker_preset,
                                        max_new_tokens=qwen_lite.MAX_CODEC_TOKENS,
                                    )
                                    if wavs[0].shape[0] >= int(out_sr * (qwen_lite.MAX_CODEC_TOKENS - 1) / 12.5):
                                        raise ValueError("Qwen3-TTS Lite reached its speech budget. Split this line into shorter cues.")
                                elif q_eng == "qwen3_tts_custom":
                                    wavs, out_sr = model.generate_custom_voice(
                                        text=clean_txt,
                                        language=language,
                                        speaker=speaker_preset,
                                        instruct=instruct,
                                    )
                                else:
                                    wavs, out_sr = model.generate_voice_design(
                                        text=clean_txt,
                                        language=language,
                                        instruct=instruct,
                                    )
                                sr = int(out_sr)
                                wav_np = wavs[0]
                            elif backend[0] == "chatterbox":
                                c_model = backend[1]
                                sr = int(getattr(c_model, "sr", sr))
                                kw: dict[str, Any] = {"exaggeration": exag, "cfg_weight": cfg_w}
                                if ref_wav and Path(ref_wav).is_file():
                                    kw["audio_prompt_path"] = ref_wav
                                wav_t = c_model.generate(text, **kw)
                                wav_np = wav_t.detach().cpu().float().numpy().T if hasattr(wav_t, "detach") else wav_t
                            elif backend[0] == "chatterbox_turbo":
                                ct_model = backend[1]
                                sr = int(getattr(ct_model, "sr", sr))
                                kw_t: dict[str, Any] = {}
                                if ref_wav and Path(ref_wav).is_file():
                                    kw_t["audio_prompt_path"] = ref_wav
                                wav_t = ct_model.generate(text, **kw_t)
                                wav_np = wav_t.detach().cpu().float().numpy().T if hasattr(wav_t, "detach") else wav_t
                            else:
                                raise RuntimeError(f"Unknown TTS backend: {backend[0]}")

                            wav_p = audio_post.write_wav(out_dir / f"{base_name}_raw_v{idx + 1}.wav", wav_np, sample_rate=sr)
                            arr_chk, sr_chk = audio_post.read_wav(wav_p)
                            files.append({
                                "variant": idx + 1,
                                "seed": vseed,
                                "raw_wav_path": str(wav_p),
                                "duration_s": round(arr_chk.shape[0] / float(max(1, sr_chk)), 3),
                            })
                        backend = None
                        model = c_model = ct_model = wav_t = None
                    except Exception as gpu_exc:
                        if not allow_fallback:
                            raise
                        used_engine = "procedural_vo"
                        spec = AUDIO_ENGINES["procedural_vo"]
                        sr = int(spec["sample_rate"])
                        for idx in range(variants):
                            vseed = seed + idx
                            arr = audio_post.synthesize_procedural_vo(text, emotion=emotion, sample_rate=sr, seed=vseed)
                            wav_p = audio_post.write_wav(out_dir / f"{base_name}_raw_v{idx + 1}.wav", arr, sample_rate=sr)
                            files.append({
                                "variant": idx + 1,
                                "seed": vseed,
                                "raw_wav_path": str(wav_p),
                                "duration_s": round(arr.shape[0] / float(sr), 3),
                                "fallback_reason": str(gpu_exc),
                            })
            finally:
                if auto_unload:
                    self.unload_sync()

        return {
            "ok": True,
            "engine": used_engine,
            "requested_engine": engine,
            "license_tier": spec["license_tier"],
            "license_note": spec["license_note"],
            "sample_rate": sr,
            "files": files,
            "unloaded": self.active_model_name is None,
            **(qwen_lite.PROVENANCE if used_engine == qwen_lite.ENGINE else {}),
        }

    def _generate_music_sync(self, params: dict[str, Any]) -> dict[str, Any]:
        engine = str(params.get("engine") or "ace_step_1_5").strip().lower()
        if engine not in AUDIO_ENGINES or AUDIO_ENGINES[engine]["category"] != "music":
            raise ValueError(f"Unsupported music engine: {engine!r}")
        spec = AUDIO_ENGINES[engine]
        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        bpm = max(40, min(240, int(params.get("bpm") or 120)))
        musical_key = str(params.get("musical_key") or "C minor").strip()
        duration_s = max(2.0, min(float(spec["max_duration_s"]), float(params.get("duration_s") or 16.0)))
        instrumental = bool(params.get("instrumental", True))
        lyrics = str(params.get("lyrics") or "").strip()
        loop = bool(params.get("loop", True))
        seed = int(params.get("seed") or 42)
        variants = max(1, min(6, int(params.get("variants") or 1)))
        out_dir = self._confine_out_dir(params.get("out_dir"))
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = _safe_name(str(params.get("base_name") or "music"), "music")
        auto_unload = bool(params.get("auto_unload", True))
        allow_fallback = bool(params.get("allow_procedural_fallback", False))

        sr = int(spec["sample_rate"])
        used_engine = engine
        files: list[dict[str, Any]] = []
        model_provenance: dict[str, str] = {}

        with self._thread_lock:
            try:
                if engine == "procedural_music":
                    for idx in range(variants):
                        vseed = seed + idx
                        arr = audio_post.synthesize_procedural_music(
                            prompt,
                            bpm=bpm,
                            musical_key=musical_key,
                            duration_s=duration_s,
                            sample_rate=sr,
                            seed=vseed,
                            loop=loop,
                        )
                        wav_p = audio_post.write_wav(out_dir / f"{base_name}_raw_v{idx + 1}.wav", arr, sample_rate=sr)
                        files.append({
                            "variant": idx + 1,
                            "seed": vseed,
                            "raw_wav_path": str(wav_p),
                            "duration_s": round(arr.shape[0] / float(sr), 3),
                        })
                elif engine == ace_lite.ENGINE:
                    if not instrumental and not lyrics:
                        raise ValueError("ACE-Step Lite requires lyrics for vocal music.")
                    self.unload_sync()
                    caption = f"{prompt}, {bpm} BPM, {musical_key}"
                    if instrumental:
                        caption += ", instrumental game soundtrack"
                    files, runtime_sha256 = ace_lite.synthesize(self.models_dir, out_dir, base_name, {
                        "caption": caption,
                        "lyrics": "[Instrumental]" if instrumental else lyrics,
                        "bpm": bpm,
                        "keyscale": musical_key,
                        "duration": duration_s,
                    }, seed, variants)
                    model_provenance = {**ace_lite.PROVENANCE, "runtime_sha256": runtime_sha256}
                else:
                    try:
                        if self.active_model_name != engine:
                            self.unload_sync()
                            self.active_model_obj = self._load_music_sync()
                            self.active_model_name = engine

                        _, ac_inf, dit_handler, _device = self.active_model_obj
                        caption = f"{prompt}, {bpm} BPM, {musical_key}" + (", instrumental game soundtrack loop" if instrumental else "")
                        for idx in range(variants):
                            vseed = seed + idx
                            out_p = out_dir / f"{base_name}_raw_v{idx + 1}.wav"
                            params_obj = ac_inf.GenerationParams(
                                task_type="text2music",
                                caption=caption,
                                lyrics="[Instrumental]" if instrumental else (lyrics or "[Instrumental]"),
                                instrumental=instrumental,
                                bpm=bpm,
                                keyscale=musical_key,
                                duration=float(duration_s),
                                inference_steps=8,
                                seed=vseed,
                                thinking=False,
                                use_cot_metas=False,
                                use_cot_caption=False,
                                use_cot_language=False,
                            )
                            cfg_obj = ac_inf.GenerationConfig(
                                batch_size=1,
                                use_random_seed=False,
                                seeds=[vseed],
                                audio_format="wav",
                            )
                            gen_res = ac_inf.generate_music(
                                dit_handler,
                                None,
                                params_obj,
                                cfg_obj,
                                save_dir=str(out_dir),
                            )
                            if not getattr(gen_res, "success", False) or not getattr(gen_res, "audios", None):
                                raise RuntimeError(f"ACE-Step 1.5 generation failed: {getattr(gen_res, 'error', None) or getattr(gen_res, 'status_message', 'no audio output')}")
                            src_out = Path(str(gen_res.audios[0]["path"]))
                            arr_g, sr_g = audio_post.read_wav(src_out)
                            audio_post.write_wav(out_p, arr_g, sample_rate=sr_g)
                            if src_out.resolve() != out_p.resolve():
                                src_out.unlink(missing_ok=True)
                            arr_chk, sr_chk = audio_post.read_wav(out_p)
                            files.append({
                                "variant": idx + 1,
                                "seed": vseed,
                                "raw_wav_path": str(out_p),
                                "duration_s": round(arr_chk.shape[0] / float(max(1, sr_chk)), 3),
                            })
                        dit_handler = None
                    except Exception as gpu_exc:
                        if not allow_fallback:
                            raise
                        used_engine = "procedural_music"
                        spec = AUDIO_ENGINES["procedural_music"]
                        sr = int(spec["sample_rate"])
                        for idx in range(variants):
                            vseed = seed + idx
                            arr = audio_post.synthesize_procedural_music(
                                prompt,
                                bpm=bpm,
                                musical_key=musical_key,
                                duration_s=duration_s,
                                sample_rate=sr,
                                seed=vseed,
                                loop=loop,
                            )
                            wav_p = audio_post.write_wav(out_dir / f"{base_name}_raw_v{idx + 1}.wav", arr, sample_rate=sr)
                            files.append({
                                "variant": idx + 1,
                                "seed": vseed,
                                "raw_wav_path": str(wav_p),
                                "duration_s": round(arr.shape[0] / float(sr), 3),
                                "fallback_reason": str(gpu_exc),
                            })
            finally:
                if auto_unload:
                    self.unload_sync()

        return {
            "ok": True,
            "engine": used_engine,
            "requested_engine": engine,
            "license_tier": spec["license_tier"],
            "license_note": spec["license_note"],
            "sample_rate": sr,
            "files": files,
            "unloaded": self.active_model_name is None,
            **model_provenance,
        }


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_allowed_local_origin(origin_or_referer: str) -> bool:
    raw = str(origin_or_referer or "").strip()
    if not raw:
        return True
    try:
        parsed = urlsplit(raw)
    except Exception:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


@web.middleware
async def _origin_csrf_middleware(req: web.Request, handler: Any) -> web.StreamResponse:
    sec_fetch_site = str(req.headers.get("Sec-Fetch-Site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        raise web.HTTPForbidden(text="Cross-site request blocked by studio-audio CSRF guard")
    origin = str(req.headers.get("Origin") or "").strip()
    referer = str(req.headers.get("Referer") or "").strip()
    if origin and not _is_allowed_local_origin(origin):
        raise web.HTTPForbidden(text="Non-local Origin blocked by studio-audio CSRF guard")
    if not origin and referer and not _is_allowed_local_origin(referer):
        raise web.HTTPForbidden(text="Non-local Referer blocked by studio-audio CSRF guard")
    if req.method in {"POST", "PUT", "PATCH", "DELETE"} and (origin or req.path.startswith("/generate/")):
        ctype = str(req.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise web.HTTPForbidden(text="Content-Type must be application/json")
    return await handler(req)


def build_audio_app(manager: AudioEngineManager | None = None) -> web.Application:
    mgr = manager or AudioEngineManager()
    routes = web.RouteTableDef()

    @routes.get("/health")
    async def api_health(_req: web.Request) -> web.Response:
        stats = _torch_cuda_stats()
        return web.json_response({"ok": True, "service": "studio-audio", "port": AUDIO_PORT, **stats})

    @routes.get("/status")
    async def api_status(_req: web.Request) -> web.Response:
        snap = await asyncio.to_thread(mgr.status_snapshot)
        return web.json_response(snap)

    @routes.post("/unload")
    async def api_unload(_req: web.Request) -> web.Response:
        async with mgr.lock:
            res = await asyncio.to_thread(mgr.unload_sync)
        return web.json_response(res)

    async def _dispatch_gen(req: web.Request, fn: Any, procedural: str) -> web.Response:
        try:
            body = await req.json()
        except Exception as exc:
            raise web.HTTPBadRequest(text=f"Invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text="Request body must be a JSON object")
        if laptop_models.active():
            engine = str(body.get("engine") or procedural).strip().lower()
            if engine not in laptop_models.LITE_AUDIO_ENGINES[procedural]:
                raise web.HTTPBadRequest(text="This audio engine is outside the laptop profile.")
            body["engine"] = engine
        try:
            async with mgr.lock:
                res = await asyncio.shield(asyncio.to_thread(fn, body))
            return web.json_response(res)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPPreconditionFailed(text=str(exc)) from exc
        except Exception as exc:
            raise web.HTTPInternalServerError(text=str(exc)) from exc

    @routes.post("/generate/sfx")
    async def api_generate_sfx(req: web.Request) -> web.Response:
        return await _dispatch_gen(req, mgr._generate_sfx_sync, "procedural_synth")

    @routes.post("/generate/tts")
    async def api_generate_tts(req: web.Request) -> web.Response:
        return await _dispatch_gen(req, mgr._generate_tts_sync, "procedural_vo")

    @routes.post("/generate/music")
    async def api_generate_music(req: web.Request) -> web.Response:
        return await _dispatch_gen(req, mgr._generate_music_sync, "procedural_music")

    app = web.Application(middlewares=[_origin_csrf_middleware])
    app.add_routes(routes)
    return app


def main() -> None:
    app = build_audio_app()
    web.run_app(app, host=os.environ.get("STUDIO_BIND_HOST", "0.0.0.0"), port=AUDIO_PORT, access_log=None)


if __name__ == "__main__":
    main()
