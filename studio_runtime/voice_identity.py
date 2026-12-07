"""Persistent character Voice Identity store under output/voice_identities/<voice_id>/voice_identity.json."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any

from studio_audio import qwen_lite

try:
    from studio_runtime import audio_post, resource_locks
except ImportError:
    import audio_post  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

VALID_VOICE_ENGINES: tuple[str, ...] = (
    "qwen3_tts_voicedesign",
    "qwen3_tts_clone",
    "qwen3_tts_custom",
    qwen_lite.ENGINE,
    "chatterbox",
    "chatterbox_turbo",
    "procedural_vo",
)

EMOTION_PRESETS: tuple[str, ...] = (
    "neutral",
    "angry",
    "happy",
    "sad",
    "fearful",
    "excited",
    "whisper",
    "sarcastic",
    "heroic",
    "menacing",
    "hurt",
)

VOICE_ENGINE_LICENSE_TIERS: dict[str, dict[str, str]] = {
    "qwen3_tts_voicedesign": {
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Qwen3-TTS 1.7B VoiceDesign — commercial friendly)",
    },
    "qwen3_tts_clone": {
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Qwen3-TTS 1.7B Base Zero-Shot Clone — commercial friendly)",
    },
    "qwen3_tts_custom": {
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Qwen3-TTS 1.7B CustomVoice — commercial friendly)",
    },
    qwen_lite.ENGINE: qwen_lite.LICENSE,
    "chatterbox": {
        "license_tier": "mit",
        "license_note": "MIT License (ResembleAI Chatterbox Exaggeration Control — commercial friendly)",
    },
    "chatterbox_turbo": {
        "license_tier": "mit",
        "license_note": "MIT License (ResembleAI Chatterbox Turbo Paralinguistic Tags — commercial friendly)",
    },
    "procedural_vo": {
        "license_tier": "cc0_procedural",
        "license_note": "Deterministic built-in formant VO synthesizer (CC0 / offline fallback)",
    },
}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def validate_safe_id(raw: str, field_name: str = "voice_id") -> str:
    val = str(raw or "").strip()
    if (
        not val
        or val in (".", "..")
        or ".." in val
        or "/" in val
        or "\\" in val
        or not SAFE_ID_RE.match(val)
    ):
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    return val


def sanitize_slug(name: str, fallback: str = "voice") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return cleaned[:48] if cleaned else fallback


def safe_voice_dir(voices_root: Path, voice_id: str) -> Path:
    vid = validate_safe_id(voice_id, "voice_id")
    root = Path(voices_root).resolve()
    target = (root / vid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid voice identity directory path")
    return target


def safe_voice_asset_path(voices_root: Path, voice_id: str, relpath: str) -> Path:
    vdir = safe_voice_dir(voices_root, voice_id)
    cleaned = str(relpath or "").replace("\\", "/").lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid voice asset path: {relpath!r}")
    target = (vdir / cleaned).resolve()
    target.relative_to(vdir)
    return target


def save_voice_identity(
    voices_root: Path,
    *,
    name: str,
    voice_id: str | None = None,
    character_id: str = "",
    project_id: str = "",
    engine: str = "qwen3_tts_voicedesign",
    voice_description: str = "",
    speaker_preset: str = "Ryan",
    language: str = "English",
    default_emotion: str = "neutral",
    default_delivery_style: str = "",
    default_exaggeration: float = 0.5,
    default_cfg_weight: float = 0.5,
    default_dsp_preset: str = "none",
    reference_wav_path: str | Path | None = None,
    reference_text: str = "",
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Voice identity name is required")
    eng = str(engine or "qwen3_tts_voicedesign").strip().lower()
    if eng not in VALID_VOICE_ENGINES:
        raise ValueError(f"Unsupported TTS engine: {engine!r}. Expected one of {VALID_VOICE_ENGINES}")
    lite = eng == qwen_lite.ENGINE
    speaker_preset = str(speaker_preset or "Ryan").strip()
    language = str(language or "English").strip()
    if lite:
        if reference_wav_path or str(reference_text or "").strip():
            raise ValueError("Qwen3-TTS Lite uses preset speakers and does not accept a voice anchor.")
        speaker_preset, language = qwen_lite.preset_options(speaker_preset, language)
    dsp = str(default_dsp_preset or "none").strip().lower()
    if dsp not in audio_post.DSP_PRESETS:
        raise ValueError(f"Unsupported DSP preset: {default_dsp_preset!r}")

    root = Path(voices_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    vid = validate_safe_id(voice_id, "voice_id") if voice_id else sanitize_slug(clean_name, "voice")
    vdir = safe_voice_dir(root, vid)
    vdir.mkdir(parents=True, exist_ok=True)
    existing = get_voice_identity(root, vid) or {}

    ref_rel = "" if lite else str(existing.get("reference_wav_rel") or "")
    if reference_wav_path:
        src = Path(reference_wav_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Reference WAV not found: {src}")
        dst = vdir / "reference.wav"
        if src != dst:
            shutil.copy2(src, dst)
        ref_rel = "reference.wav"

    lic = VOICE_ENGINE_LICENSE_TIERS[eng]
    char_clean = str(character_id or "").strip()
    if char_clean:
        char_clean = validate_safe_id(char_clean, "character_id")
    now = _now_iso()
    record: dict[str, Any] = {
        "id": vid,
        "name": clean_name,
        "character_id": char_clean,
        "project_id": str(project_id or "").strip(),
        "engine": eng,
        "license_tier": lic["license_tier"],
        "license_note": lic["license_note"],
        "voice_description": "" if lite else str(voice_description or "").strip(),
        "speaker_preset": speaker_preset,
        "language": language,
        "default_emotion": "neutral" if lite else str(default_emotion or "neutral").strip().lower(),
        "default_delivery_style": "" if lite else str(default_delivery_style or "").strip(),
        "default_exaggeration": 0.5 if lite else round(max(0.2, min(2.0, float(default_exaggeration))), 2),
        "default_cfg_weight": 0.5 if lite else round(max(0.2, min(1.0, float(default_cfg_weight))), 2),
        "default_dsp_preset": dsp,
        "reference_wav_rel": ref_rel,
        "reference_text": "" if lite else str(reference_text or existing.get("reference_text") or "").strip(),
        "created_at": str(existing.get("created_at") or now),
        "updated_at": now,
    }
    if lite:
        record["model"] = dict(qwen_lite.PROVENANCE)
    with resource_locks.resource_lock(f"voice_identity:{vid}"):
        resource_locks.atomic_write_json(vdir / "voice_identity.json", record)
    return copy.deepcopy(record)


def get_voice_identity(voices_root: Path, voice_id: str) -> dict[str, Any] | None:
    vdir = safe_voice_dir(voices_root, voice_id)
    meta = vdir / "voice_identity.json"
    if not meta.is_file():
        return None
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def list_voice_identities(voices_root: Path, project_id: str = "") -> list[dict[str, Any]]:
    root = Path(voices_root).resolve()
    if not root.is_dir():
        return []
    pid_filter = str(project_id or "").strip()
    out: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        meta = entry / "voice_identity.json"
        if not meta.is_file():
            continue
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
        except Exception:
            continue
        if pid_filter and str(data.get("project_id") or "") != pid_filter:
            continue
        out.append(data)
    out.sort(key=lambda d: str(d.get("updated_at") or d.get("created_at") or ""), reverse=True)
    return out


def delete_voice_identity(voices_root: Path, voice_id: str) -> bool:
    vdir = safe_voice_dir(voices_root, voice_id)
    if not vdir.is_dir():
        return False
    shutil.rmtree(vdir)
    return True


def lock_take_as_voice_anchor(
    voices_root: Path,
    voice_id: str,
    source_wav_path: str | Path,
    *,
    reference_text: str = "",
) -> dict[str, Any]:
    """Pin an approved VO WAV clip as reference.wav for subsequent zero-shot clone consistency."""
    src = Path(source_wav_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source WAV not found: {src}")
    with resource_locks.resource_lock(f"voice_identity:{voice_id}"):
        existing = get_voice_identity(voices_root, voice_id)
        if existing is None:
            raise FileNotFoundError(f"Voice identity not found: {voice_id}")
        if existing.get("engine") == qwen_lite.ENGINE:
            raise ValueError("Qwen3-TTS Lite uses preset speakers and does not accept a voice anchor.")
        vdir = safe_voice_dir(voices_root, voice_id)
        dst = (vdir / "reference.wav").resolve()
        if src != dst:
            shutil.copy2(src, dst)
        existing["reference_wav_rel"] = "reference.wav"
        if reference_text.strip():
            existing["reference_text"] = reference_text.strip()
        existing["updated_at"] = _now_iso()
        resource_locks.atomic_write_json(vdir / "voice_identity.json", existing)
        return copy.deepcopy(existing)
