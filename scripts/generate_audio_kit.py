"""FIFO queue worker for GameAssetStudio Audio Kits (SFX, Emotional TTS, and Looping Music)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
from typing import Any, Callable
import urllib.request

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_audio import ace_lite, qwen_lite  # noqa: E402
from studio_runtime import audio_kit, audio_post, audio_qa, laptop_models, resource_locks, voice_identity  # noqa: E402

_PROCEDURAL_ENGINES = {"procedural_synth", "procedural_vo", "procedural_music"}
_LITE_PROVENANCE = {qwen_lite.ENGINE: qwen_lite.PROVENANCE, ace_lite.ENGINE: ace_lite.PROVENANCE}


def default_http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def _stage(name: str, detail: str = "") -> None:
    msg = f"STAGE: {name}" + (f" | {detail}" if detail else "")
    print(msg, flush=True)


def run_audio_kit_generation(
    audio_kits_root: Path,
    kit_id: str,
    *,
    voice_identities_root: Path | None = None,
    audio_url: str = "http://studio-audio:8192",
    comfy_url: str = "http://comfyui:8188",
    offline: bool = False,
    allow_procedural_fallback: bool = True,
    http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] = default_http_post_json,
) -> dict[str, Any]:
    """Run one audio kit generation (SFX, VO, or Music) with GPU mutual exclusion + DSP + Audio QA."""
    kit = audio_kit.get_audio_kit(audio_kits_root, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Audio kit not found: {kit_id}")
    category = str(kit.get("category") or "sfx").strip().lower()
    engine = str(kit.get("engine") or "stable_audio_open_small").strip().lower()
    fallback_engine = {"sfx": "procedural_synth", "vo": "procedural_vo", "music": "procedural_music",
                       "ambient": "procedural_music"}.get(category, "procedural_synth")
    if laptop_models.active():
        if engine not in laptop_models.LITE_AUDIO_ENGINES[fallback_engine]:
            raise ValueError(f"Audio engine {engine} is unavailable in laptop-6gb")
        if engine in _LITE_PROVENANCE and not laptop_models.is_local_http(audio_url):
            raise ValueError("laptop-6gb neural audio requires the local Audio Studio service")

    kit_dir = audio_kit.safe_audio_dir(audio_kits_root, kit_id)
    raw_dir = kit_dir / "_raw"
    takes_dir = kit_dir / "takes"
    raw_dir.mkdir(parents=True, exist_ok=True)
    takes_dir.mkdir(parents=True, exist_ok=True)
    voices_root = Path(voice_identities_root).resolve() if voice_identities_root else (STUDIO_ROOT / "output" / "voice_identities")

    with resource_locks.resource_lock(f"audio_kit:{kit_id}"):
        kit["status"] = "running"
        kit["error"] = None
        kit = audio_kit.save_audio_kit_raw(audio_kits_root, kit)

    lite_tts = engine == qwen_lite.ENGINE
    lite_provenance = _LITE_PROVENANCE.get(engine)
    lite_audio = lite_provenance is not None
    use_gpu_http = not offline and not lite_audio and bool(kit.get("generate_gpu", True)) and engine not in _PROCEDURAL_ENGINES
    use_audio_http = use_gpu_http or (lite_audio and not offline)
    allow_fallback = allow_procedural_fallback and not lite_audio
    cues = list(kit.get("cues") or [])
    variants = max(1, min(8, int(kit.get("variants") or 1)))
    base_seed = int(kit.get("seed") or 4201)
    steps = int(kit.get("steps") or 25)
    cfg_scale = float(kit.get("cfg_scale") or 5.0)
    neg = str(kit.get("negative_prompt") or "")

    used_engines: list[str] = []
    generated_takes: list[dict[str, Any]] = []
    audio_base = audio_url.rstrip("/")
    comfy_base = comfy_url.rstrip("/")

    prev_sigterm = None
    if use_audio_http:
        def _sigterm_unload(_signum: int, _frame: Any) -> None:
            try:
                http_post_fn(f"{audio_base}/unload", {}, 5.0)
            except Exception:
                pass
            raise SystemExit(143)
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _sigterm_unload)
        except (ValueError, OSError):
            prev_sigterm = None

    try:
        if lite_provenance and offline:
            raise ValueError("Lite audio requires the local Audio Studio service. Choose a procedural engine for in-process offline generation.")
        if use_gpu_http:
            _stage("free_comfy", f"Requesting ComfyUI VRAM release at {comfy_base}/free")
            try:
                http_post_fn(f"{comfy_base}/free", {"unload_models": True, "free_memory": True}, 10.0)
            except Exception as exc:
                print(f"WARN: ComfyUI /free best-effort notice: {exc}", flush=True)

        _stage("generate_audio", f"category={category} engine={engine} cues={len(cues)} variants={variants}")
        for cue_idx, cue in enumerate(cues):
            cue_id = str(cue.get("cue_id") or f"cue_{cue_idx + 1}")
            cname = str(cue.get("name") or cue_id)
            cprompt = str(cue.get("text") or cue.get("prompt") or kit.get("prompt") or cname)
            cdur = float(cue.get("duration_s") or kit.get("duration_s") or (8.0 if category == "music" else 1.8))
            cdsp = str(cue.get("dsp_preset") or kit.get("dsp_preset") or "none")
            cloop = bool(cue.get("loop", kit.get("loop", category in ("music", "ambient"))))
            cloop_xf = float(cue.get("loop_crossfade_s") or kit.get("loop_crossfade_s") or 0.8)
            gen_dur = (cdur + cloop_xf) if (category in ("music", "ambient") and cloop) else cdur
            cue_seed = base_seed + cue_idx * 100
            is_last = (cue_idx == len(cues) - 1)
            cue_engine = fallback_engine if (offline or engine in _PROCEDURAL_ENGINES) else engine

            c_voice_id = str(cue.get("voice_id") or kit.get("voice_id") or "").strip()
            voice_obj = voice_identity.get_voice_identity(voices_root, c_voice_id) if c_voice_id else None
            c_emotion = str(cue.get("emotion") or kit.get("emotion") or (voice_obj or {}).get("default_emotion") or "neutral").strip().lower()

            raw_files: list[dict[str, Any]] = []
            model_provenance = {}
            if use_audio_http:
                if category == "vo":
                    endpoint = "/generate/tts"
                    ref_wav_abs = ""
                    if not lite_tts and voice_obj and voice_obj.get("reference_wav_rel"):
                        cand = voice_identity.safe_voice_asset_path(voices_root, c_voice_id, str(voice_obj["reference_wav_rel"]))
                        if cand.is_file():
                            ref_wav_abs = str(cand)
                    req_body = {
                        "text": cprompt,
                        "engine": engine,
                        "voice_description": str(cue.get("voice_description") or (voice_obj or {}).get("voice_description") or ""),
                        "speaker_preset": str(cue.get("speaker_preset") or (voice_obj or {}).get("speaker_preset") or "Ryan"),
                        "language": str(cue.get("language") or (voice_obj or {}).get("language") or "English"),
                        "emotion": c_emotion,
                        "delivery_style": str(cue.get("delivery_style") or (voice_obj or {}).get("default_delivery_style") or ""),
                        "exaggeration": float(cue.get("exaggeration") or (voice_obj or {}).get("default_exaggeration") or 0.5),
                        "cfg_weight": float(cue.get("cfg_weight") or (voice_obj or {}).get("default_cfg_weight") or 0.5),
                        "reference_wav_path": ref_wav_abs,
                        "reference_text": "" if lite_tts else str((voice_obj or {}).get("reference_text") or ""),
                        "seed": cue_seed,
                        "variants": variants,
                        "out_dir": str(raw_dir),
                        "base_name": cue_id,
                        "auto_unload": is_last,
                        "allow_procedural_fallback": allow_fallback,
                    }
                elif category in ("music", "ambient"):
                    endpoint = "/generate/music"
                    req_body = {
                        "prompt": cprompt,
                        "engine": engine,
                        "bpm": int(cue.get("bpm") or kit.get("bpm") or 120),
                        "musical_key": str(cue.get("musical_key") or kit.get("musical_key") or "C minor"),
                        "duration_s": gen_dur,
                        "instrumental": bool(cue.get("instrumental", True)),
                        "lyrics": str(cue.get("lyrics") or ""),
                        "loop": cloop,
                        "seed": cue_seed,
                        "variants": variants,
                        "out_dir": str(raw_dir),
                        "base_name": cue_id,
                        "auto_unload": is_last,
                        "allow_procedural_fallback": allow_fallback,
                    }
                else:
                    endpoint = "/generate/sfx"
                    req_body = {
                        "prompt": cprompt,
                        "negative_prompt": neg,
                        "engine": engine,
                        "duration_s": cdur,
                        "steps": steps,
                        "cfg_scale": cfg_scale,
                        "seed": cue_seed,
                        "variants": variants,
                        "out_dir": str(raw_dir),
                        "base_name": cue_id,
                        "auto_unload": is_last,
                        "allow_procedural_fallback": allow_fallback,
                    }
                try:
                    timeout = 120.0 + 210.0 * variants if lite_provenance else 240.0
                    resp = http_post_fn(f"{audio_base}{endpoint}", req_body, timeout)
                    raw_files = list(resp.get("files") or [])
                    if lite_provenance:
                        if resp.get("engine") != engine or not raw_files or any(
                            resp.get(key) != value for key, value in lite_provenance.items()
                        ):
                            raise RuntimeError(f"Audio Studio did not return takes from the pinned {engine} snapshot.")
                        model_provenance = dict(lite_provenance)
                        if engine == ace_lite.ENGINE:
                            runtime_sha256 = str(resp.get("runtime_sha256") or "")
                            if len(runtime_sha256) != 64:
                                raise RuntimeError("Audio Studio omitted the ACE-Step Lite runtime digest.")
                            model_provenance["runtime_sha256"] = runtime_sha256
                    if resp.get("engine"):
                        cue_engine = str(resp["engine"])
                except Exception as exc:
                    if not allow_fallback:
                        raise
                    print(f"WARN: studio-audio unavailable ({exc}); falling back to {fallback_engine}", flush=True)
                    cue_engine = fallback_engine
                    raw_files = []

            if not raw_files:
                cue_engine = fallback_engine
                for v in range(variants):
                    vseed = cue_seed + v
                    if category == "vo":
                        arr = audio_post.synthesize_procedural_vo(cprompt, emotion=c_emotion, sample_rate=24000, seed=vseed)
                        sr_raw = 24000
                    elif category in ("music", "ambient"):
                        arr = audio_post.synthesize_procedural_music(
                            cprompt,
                            bpm=int(cue.get("bpm") or kit.get("bpm") or 120),
                            musical_key=str(cue.get("musical_key") or kit.get("musical_key") or "C minor"),
                            duration_s=gen_dur,
                            sample_rate=44100,
                            seed=vseed,
                            loop=cloop,
                        )
                        sr_raw = 44100
                    else:
                        arr = audio_post.synthesize_procedural_sfx(cprompt, duration_s=cdur, sample_rate=44100, seed=vseed)
                        sr_raw = 44100
                    rp = audio_post.write_wav(raw_dir / f"{cue_id}_raw_v{v + 1}.wav", arr, sample_rate=sr_raw)
                    raw_files.append({"variant": v + 1, "seed": vseed, "raw_wav_path": str(rp), "duration_s": round(arr.shape[0] / float(sr_raw), 3)})

            used_engines.append(cue_engine)
            cue_lic = audio_kit.ENGINE_LICENSE_TIERS.get(cue_engine, audio_kit.ENGINE_LICENSE_TIERS["procedural_synth"])

            _stage("postprocess_qa", f"cue={cue_id} takes={len(raw_files)}")
            for fitem in raw_files:
                v_num = int(fitem.get("variant") or 1)
                v_seed = int(fitem.get("seed") or cue_seed)
                raw_wav = Path(fitem["raw_wav_path"])
                out_wav = takes_dir / f"{cue_id}_v{v_num}.wav"
                out_ogg = takes_dir / f"{cue_id}_v{v_num}.ogg"
                dsp_res = audio_post.postprocess_audio_file(
                    raw_wav,
                    out_wav,
                    category=category,
                    dsp_preset=cdsp,
                    loop=cloop,
                    loop_crossfade_s=cloop_xf,
                    export_ogg=True,
                    out_ogg=out_ogg,
                )
                qa_res = audio_qa.analyze_audio_file(
                    out_wav,
                    category=category,
                    loop=cloop,
                )
                take_id = f"{cue_id}_v{v_num}"
                wav_rel = out_wav.relative_to(kit_dir).as_posix()
                ogg_rel = out_ogg.relative_to(kit_dir).as_posix() if dsp_res.get("ogg_ok") and out_ogg.is_file() else None
                play_rel = ogg_rel or wav_rel
                take_entry: dict[str, Any] = {
                    "take_id": take_id,
                    "cue_id": cue_id,
                    "name": cname,
                    "prompt": cprompt,
                    "variant": v_num,
                    "seed": v_seed,
                    "engine": cue_engine,
                    "license_tier": cue_lic["license_tier"],
                    "dsp_preset": cdsp,
                    "loop": cloop,
                    "duration_s": dsp_res["duration_s"],
                    "sample_rate": dsp_res["sample_rate"],
                    "lufs_est": dsp_res["lufs_est"],
                    "peak_dbtp": dsp_res["peak_dbtp"],
                    "trimmed_start_ms": dsp_res["trimmed_start_ms"],
                    "wav_rel": wav_rel,
                    "ogg_rel": ogg_rel,
                    "play_url": f"/api/audio_kits/{kit_id}/assets/{play_rel}",
                    "wav_url": f"/api/audio_kits/{kit_id}/assets/{wav_rel}",
                    "ogg_url": f"/api/audio_kits/{kit_id}/assets/{ogg_rel}" if ogg_rel else None,
                    "review_state": "pending",
                    "qa": qa_res,
                }
                if model_provenance:
                    take_entry["model"] = model_provenance
                if category == "vo":
                    take_entry["voice_id"] = c_voice_id
                    take_entry["emotion"] = c_emotion
                    take_entry["text"] = cprompt
                elif category in ("music", "ambient"):
                    take_entry["bpm"] = int(cue.get("bpm") or kit.get("bpm") or 120)
                    take_entry["musical_key"] = str(cue.get("musical_key") or kit.get("musical_key") or "C minor")
                generated_takes.append(take_entry)

        _tier_rank = {
            "non_commercial_research": 4,
            "commercial_indie": 3,
            "apache_2_0": 2,
            "mit": 1,
            "cc0_procedural": 0,
        }
        if used_engines:
            worst_eng = max(
                used_engines,
                key=lambda e: _tier_rank.get(
                    audio_kit.ENGINE_LICENSE_TIERS.get(e, audio_kit.ENGINE_LICENSE_TIERS["procedural_synth"])["license_tier"],
                    0,
                ),
            )
        else:
            worst_eng = fallback_engine
        lic = audio_kit.ENGINE_LICENSE_TIERS.get(worst_eng, audio_kit.ENGINE_LICENSE_TIERS["procedural_synth"])
        with resource_locks.resource_lock(f"audio_kit:{kit_id}"):
            fresh = audio_kit.get_audio_kit(audio_kits_root, kit_id) or kit
            fresh["status"] = "ready"
            fresh["error"] = None
            fresh["engine"] = worst_eng
            fresh["license_tier"] = lic["license_tier"]
            fresh["license_note"] = lic["license_note"]
            fresh["takes"] = generated_takes
            fresh = audio_kit.save_audio_kit_raw(audio_kits_root, fresh)
        _stage("complete", f"ready takes={len(generated_takes)}")
        return fresh
    except Exception as exc:
        with resource_locks.resource_lock(f"audio_kit:{kit_id}"):
            fresh = audio_kit.get_audio_kit(audio_kits_root, kit_id) or kit
            fresh["status"] = "failed"
            fresh["error"] = str(exc)
            audio_kit.save_audio_kit_raw(audio_kits_root, fresh)
        raise
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        if use_audio_http:
            _stage("unload_audio", f"Releasing the Audio Studio model at {audio_base}/unload")
            try:
                http_post_fn(f"{audio_base}/unload", {}, 10.0)
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate audio takes for a Studio Audio Kit.")
    parser.add_argument("kit_id", help="Audio kit ID")
    parser.add_argument(
        "--audio-kits-root",
        default=str(STUDIO_ROOT / "output" / "audio_kits"),
        help="Root directory of audio kits",
    )
    parser.add_argument(
        "--voice-identities-root",
        default=str(STUDIO_ROOT / "output" / "voice_identities"),
        help="Root directory of persistent voice identities",
    )
    parser.add_argument(
        "--audio-url",
        default=os.environ.get("AUDIO_SERVICE_URL", "http://127.0.0.1:8192" if laptop_models.active() else "http://studio-audio:8192"),
        help="Internal studio-audio URL",
    )
    parser.add_argument(
        "--comfy-url",
        default=os.environ.get("COMFYUI_URL", "http://comfyui:8188"),
        help="ComfyUI URL for /free mutual-exclusion handshake",
    )
    parser.add_argument("--offline", action="store_true", help="Use local deterministic procedural synthesis")
    parser.add_argument(
        "--no-procedural-fallback",
        action="store_true",
        help="Fail instead of falling back to procedural synthesis when GPU service/weights are missing",
    )
    args = parser.parse_args(argv)

    run_audio_kit_generation(
        Path(args.audio_kits_root),
        args.kit_id,
        voice_identities_root=Path(args.voice_identities_root),
        audio_url=args.audio_url,
        comfy_url=args.comfy_url,
        offline=bool(args.offline),
        allow_procedural_fallback=not bool(args.no_procedural_fallback),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
