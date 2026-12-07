"""Persistent Audio Kit store under output/audio_kits/<kit_id>/audio_kit.json."""

from __future__ import annotations

import copy
from pathlib import Path
import re
import time
from typing import Any

try:
    from studio_runtime import audio_post, resource_locks
except ImportError:
    import audio_post  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
VALID_AUDIO_CATEGORIES: tuple[str, ...] = ("sfx", "vo", "music", "ambient")
VALID_SFX_ENGINES: tuple[str, ...] = ("stable_audio_open_small", "tangoflux", "procedural_synth")
VALID_TTS_ENGINES: tuple[str, ...] = (
    "qwen3_tts_voicedesign",
    "qwen3_tts_clone",
    "qwen3_tts_custom",
    "chatterbox",
    "chatterbox_turbo",
    "procedural_vo",
)
VALID_MUSIC_ENGINES: tuple[str, ...] = ("ace_step_1_5", "procedural_music")
VALID_AUDIO_ENGINES: tuple[str, ...] = VALID_SFX_ENGINES + VALID_TTS_ENGINES + VALID_MUSIC_ENGINES
VALID_REVIEW_STATES = {"pending", "approved", "rejected"}

ENGINE_LICENSE_TIERS: dict[str, dict[str, str]] = {
    "stable_audio_open_small": {
        "license_tier": "commercial_indie",
        "license_note": "Stability Community License (commercial-free < $1M/yr revenue)",
    },
    "tangoflux": {
        "license_tier": "non_commercial_research",
        "license_note": "Non-commercial / research license — experimental foley only",
    },
    "procedural_synth": {
        "license_tier": "cc0_procedural",
        "license_note": "Deterministic built-in procedural synthesizer (CC0 / offline fallback)",
    },
    "qwen3_tts_voicedesign": {
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Qwen3-TTS 1.7B VoiceDesign)",
    },
    "qwen3_tts_clone": {
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Qwen3-TTS 1.7B Base Zero-Shot Clone)",
    },
    "qwen3_tts_custom": {
        "license_tier": "apache_2_0",
        "license_note": "Apache 2.0 (Qwen3-TTS 1.7B CustomVoice)",
    },
    "chatterbox": {
        "license_tier": "mit",
        "license_note": "MIT License (ResembleAI Chatterbox)",
    },
    "chatterbox_turbo": {
        "license_tier": "mit",
        "license_note": "MIT License (ResembleAI Chatterbox Turbo)",
    },
    "procedural_vo": {
        "license_tier": "cc0_procedural",
        "license_note": "Deterministic built-in formant VO synthesizer (CC0 / offline fallback)",
    },
    "ace_step_1_5": {
        "license_tier": "mit",
        "license_note": "ACE-Step publishes the project under MIT. The specific downloaded checkpoint still needs license verification.",
    },
    "procedural_music": {
        "license_tier": "cc0_procedural",
        "license_note": "Deterministic built-in BPM/key music loop synthesizer (CC0 / offline fallback)",
    },
}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def validate_safe_id(raw: str, field_name: str = "kit_id") -> str:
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


def sanitize_slug(name: str, fallback: str = "audio_kit") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return cleaned[:56] if cleaned else fallback


def safe_audio_dir(audio_root: Path, kit_id: str) -> Path:
    kid = validate_safe_id(kit_id, "kit_id")
    root = Path(audio_root).resolve()
    target = (root / kid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid audio kit directory path")
    return target


def safe_audio_asset_path(audio_root: Path, kit_id: str, relpath: str) -> Path:
    kdir = safe_audio_dir(audio_root, kit_id)
    cleaned = str(relpath or "").replace("\\", "/").lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid audio asset path: {relpath!r}")
    target = (kdir / cleaned).resolve()
    target.relative_to(kdir)
    return target


def compute_review_summary(takes: list[dict[str, Any]]) -> dict[str, int]:
    summary = {"total": len(takes), "approved": 0, "rejected": 0, "pending": 0}
    for t in takes:
        st = str(t.get("review_state") or "pending").strip().lower()
        if st == "approved":
            summary["approved"] += 1
        elif st == "rejected":
            summary["rejected"] += 1
        else:
            summary["pending"] += 1
    return summary


def _normalize_cues(
    cues: list[dict[str, Any]] | None,
    *,
    default_name: str,
    default_prompt: str,
    default_duration_s: float,
    default_dsp_preset: str,
    default_loop: bool,
    extra_defaults: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    ed = dict(extra_defaults or {})
    if not cues:
        cid = sanitize_slug(default_name, "cue_1")
        entry: dict[str, Any] = {
            "cue_id": cid,
            "name": default_name,
            "prompt": default_prompt,
            "duration_s": round(max(0.2, min(180.0, float(default_duration_s))), 3),
            "dsp_preset": str(default_dsp_preset or "none").strip().lower(),
            "loop": bool(default_loop),
        }
        for k, v in ed.items():
            if v not in (None, ""):
                entry[k] = v
        return [entry]

    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, c in enumerate(cues, start=1):
        if not isinstance(c, dict):
            raise ValueError(f"Cue #{idx} must be an object")
        cname = str(c.get("name") or f"cue_{idx}").strip()
        ctext = str(c.get("text") or "").strip()
        cprompt = str(c.get("prompt") or ctext or cname).strip()
        if not cprompt:
            raise ValueError(f"Cue #{idx} requires a prompt or text")
        cdsp = str(c.get("dsp_preset") or default_dsp_preset or "none").strip().lower()
        if cdsp not in audio_post.DSP_PRESETS:
            raise ValueError(f"Unsupported DSP preset on cue {cname!r}: {cdsp!r}")
        cdur = max(0.2, min(180.0, float(c.get("duration_s") or default_duration_s)))
        cloop = bool(c["loop"]) if "loop" in c else bool(default_loop)
        base_cid = sanitize_slug(str(c.get("cue_id") or cname), f"cue_{idx}")
        cid = base_cid
        suffix = 2
        while cid in seen_ids:
            cid = f"{base_cid}_{suffix}"
            suffix += 1
        seen_ids.add(cid)
        entry = {
            "cue_id": cid,
            "name": cname,
            "prompt": cprompt,
            "duration_s": round(cdur, 3),
            "dsp_preset": cdsp,
            "loop": cloop,
        }
        for k, v in ed.items():
            if k in c and c[k] not in (None, ""):
                entry[k] = c[k]
            elif v not in (None, ""):
                entry[k] = v
        if ctext:
            entry["text"] = ctext
        for opt_k in ("emotion", "delivery_style", "exaggeration", "cfg_weight", "voice_id", "speaker_preset", "voice_description", "language", "bpm", "musical_key", "instrumental", "lyrics", "loop_crossfade_s"):
            if opt_k in c and c[opt_k] is not None:
                entry[opt_k] = c[opt_k]
        out.append(entry)
    return out


def create_audio_kit(
    audio_kits_root: Path,
    *,
    name: str,
    prompt: str = "",
    kit_id: str | None = None,
    category: str = "sfx",
    engine: str = "stable_audio_open_small",
    duration_s: float = 1.8,
    variants: int = 3,
    dsp_preset: str = "none",
    loop: bool = False,
    seed: int = 4201,
    steps: int = 25,
    cfg_scale: float = 5.0,
    negative_prompt: str = "",
    project_id: str = "",
    cues: list[dict[str, Any]] | None = None,
    generate_gpu: bool = True,
    voice_id: str = "",
    voice_description: str = "",
    speaker_preset: str = "",
    language: str = "English",
    emotion: str = "neutral",
    delivery_style: str = "",
    exaggeration: float = 0.5,
    cfg_weight: float = 0.5,
    bpm: int = 120,
    musical_key: str = "C minor",
    instrumental: bool = True,
    lyrics: str = "",
    loop_crossfade_s: float = 0.8,
) -> dict[str, Any]:
    cat = str(category or "sfx").strip().lower()
    if cat not in VALID_AUDIO_CATEGORIES:
        raise ValueError(f"Unsupported audio category: {category!r}")
    eng = str(engine or "stable_audio_open_small").strip().lower()
    if eng not in VALID_AUDIO_ENGINES:
        raise ValueError(f"Unsupported audio engine: {engine!r}. Expected one of {VALID_AUDIO_ENGINES}")
    _cat_engines = {
        "sfx": ("stable_audio_open_small", "tangoflux", "procedural_synth"),
        "vo": ("qwen3_tts_voicedesign", "qwen3_tts_clone", "qwen3_tts_custom", "chatterbox", "chatterbox_turbo", "procedural_vo"),
        "music": ("ace_step_1_5", "procedural_music"),
        "ambient": ("ace_step_1_5", "procedural_music"),
    }
    allowed_engs = _cat_engines.get(cat, ())
    if eng not in allowed_engs:
        raise ValueError(f"Engine {eng!r} is not valid for category {cat!r}. Expected one of {allowed_engs}")
    dsp = str(dsp_preset or "none").strip().lower()
    if dsp not in audio_post.DSP_PRESETS:
        raise ValueError(f"Unsupported DSP preset: {dsp_preset!r}")

    clean_name = str(name or "").strip() or "Game Audio Kit"
    clean_prompt = str(prompt or "").strip()
    if not cues and not clean_prompt:
        clean_prompt = clean_name
    extra_defaults: dict[str, Any] = {}
    if cat == "vo":
        extra_defaults = {
            "voice_id": str(voice_id or "").strip(),
            "voice_description": str(voice_description or "").strip(),
            "speaker_preset": str(speaker_preset or "").strip(),
            "language": str(language or "English").strip(),
            "emotion": str(emotion or "neutral").strip().lower(),
            "delivery_style": str(delivery_style or "").strip(),
            "exaggeration": round(max(0.2, min(2.0, float(exaggeration))), 2),
            "cfg_weight": round(max(0.2, min(1.0, float(cfg_weight))), 2),
        }
    elif cat in ("music", "ambient"):
        extra_defaults = {
            "bpm": max(40, min(240, int(bpm or 120))),
            "musical_key": str(musical_key or "C minor").strip(),
            "instrumental": bool(instrumental),
            "lyrics": str(lyrics or "").strip(),
            "loop_crossfade_s": round(max(0.1, min(3.0, float(loop_crossfade_s))), 2),
        }

    norm_cues = _normalize_cues(
        cues,
        default_name=clean_name,
        default_prompt=clean_prompt,
        default_duration_s=duration_s,
        default_dsp_preset=dsp,
        default_loop=loop,
        extra_defaults=extra_defaults,
    )

    root = Path(audio_kits_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if kit_id:
        kid = validate_safe_id(kit_id, "kit_id")
    else:
        slug = sanitize_slug(clean_name, f"{cat}_kit")
        ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        kid = f"{ts}_{slug}"
        n = 2
        while (root / kid).exists():
            kid = f"{ts}_{slug}_{n}"
            n += 1

    kdir = safe_audio_dir(root, kid)
    if (kdir / "audio_kit.json").exists():
        raise FileExistsError(f"Audio kit already exists: {kid}")
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "takes").mkdir(exist_ok=True)

    lic = ENGINE_LICENSE_TIERS[eng]
    now = _now_iso()
    kit_obj: dict[str, Any] = {
        "id": kid,
        "name": clean_name,
        "category": cat,
        "engine": eng,
        "license_tier": lic["license_tier"],
        "license_note": lic["license_note"],
        "prompt": clean_prompt or norm_cues[0]["prompt"],
        "negative_prompt": str(negative_prompt or "").strip(),
        "duration_s": round(max(0.2, min(180.0, float(duration_s))), 3),
        "variants": max(1, min(8, int(variants))),
        "dsp_preset": dsp,
        "loop": bool(loop),
        "seed": int(seed),
        "steps": max(4, min(100, int(steps))),
        "cfg_scale": float(cfg_scale),
        "project_id": str(project_id or "").strip(),
        "generate_gpu": bool(generate_gpu),
        "voice_id": str(voice_id or "").strip(),
        "emotion": str(emotion or "neutral").strip().lower(),
        "bpm": max(40, min(240, int(bpm or 120))),
        "musical_key": str(musical_key or "C minor").strip(),
        "loop_crossfade_s": round(max(0.1, min(3.0, float(loop_crossfade_s))), 2),
        "status": "queued",
        "error": None,
        "cues": norm_cues,
        "takes": [],
        "review_summary": {"total": 0, "approved": 0, "rejected": 0, "pending": 0},
        "created_at": now,
        "updated_at": now,
    }
    resource_locks.atomic_write_json(kdir / "audio_kit.json", kit_obj)
    return copy.deepcopy(kit_obj)


def get_audio_kit(audio_kits_root: Path, kit_id: str) -> dict[str, Any] | None:
    kdir = safe_audio_dir(audio_kits_root, kit_id)
    meta = kdir / "audio_kit.json"
    if not meta.is_file():
        return None
    try:
        import json

        data = json.loads(meta.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def list_audio_kits(audio_kits_root: Path, project_id: str = "") -> list[dict[str, Any]]:
    import json

    root = Path(audio_kits_root).resolve()
    if not root.is_dir():
        return []
    pid_filter = str(project_id or "").strip()
    out: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
        if not entry.is_dir():
            continue
        meta = entry / "audio_kit.json"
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


def save_audio_kit_raw(audio_kits_root: Path, kit_obj: dict[str, Any]) -> dict[str, Any]:
    kid = validate_safe_id(str(kit_obj.get("id") or ""), "kit_id")
    kdir = safe_audio_dir(audio_kits_root, kid)
    kdir.mkdir(parents=True, exist_ok=True)
    data = copy.deepcopy(kit_obj)
    data["review_summary"] = compute_review_summary(list(data.get("takes") or []))
    data["updated_at"] = _now_iso()
    resource_locks.atomic_write_json(kdir / "audio_kit.json", data)
    return data


def set_take_review(
    audio_kits_root: Path,
    kit_id: str,
    take_id: str,
    review_state: str,
    note: str = "",
) -> dict[str, Any]:
    st = str(review_state or "").strip().lower()
    if st not in VALID_REVIEW_STATES:
        raise ValueError(f"Invalid review_state {review_state!r}; expected one of {sorted(VALID_REVIEW_STATES)}")
    tid = str(take_id or "").strip()
    if not tid:
        raise ValueError("take_id is required")

    with resource_locks.resource_lock(f"audio_kit:{kit_id}"):
        kit = get_audio_kit(audio_kits_root, kit_id)
        if kit is None:
            raise FileNotFoundError(f"Audio kit not found: {kit_id}")
        matched = False
        for t in kit.get("takes") or []:
            if str(t.get("take_id") or "") == tid:
                t["review_state"] = st
                if note:
                    t["review_note"] = str(note)
                matched = True
                break
        if not matched:
            raise FileNotFoundError(f"Take {tid!r} not found in audio kit {kit_id}")
        return save_audio_kit_raw(audio_kits_root, kit)
