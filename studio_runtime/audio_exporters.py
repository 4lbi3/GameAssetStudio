"""Godot 4 & generic audio pack exporter (.ogg / .wav + .import sidecars + audio_manifest.json + ZIP)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any
import zipfile

try:
    from studio_runtime import audio_kit, export_formats
except ImportError:
    import audio_kit  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]

SUPPORTED_AUDIO_EXPORT_ENGINES = ("godot4", "generic")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_godot_ogg_import(res_path: str, *, loop: bool = False) -> str:
    loop_str = "true" if loop else "false"
    return (
        "[remap]\n\n"
        'importer="oggvorbisstr"\n'
        'type="AudioStreamOggVorbis"\n'
        'valid=true\n\n'
        "[deps]\n\n"
        f'source_file="{res_path}"\n\n'
        "[params]\n\n"
        f"loop={loop_str}\n"
        "loop_offset=0\n"
        "bpm=0\n"
        "beat_count=0\n"
        "bar_beats=4\n"
    )


def build_godot_wav_import(res_path: str, *, loop: bool = False) -> str:
    loop_mode = 2 if loop else 0
    return (
        "[remap]\n\n"
        'importer="wav"\n'
        'type="AudioStreamWAV"\n'
        'valid=true\n\n'
        "[deps]\n\n"
        f'source_file="{res_path}"\n\n'
        "[params]\n\n"
        "force/8_bit=false\n"
        "force/mono=false\n"
        "force/max_rate=false\n"
        "force/max_rate_hz=44100\n"
        "edit/trim=false\n"
        "edit/normalize=false\n"
        f"edit/loop_mode={loop_mode}\n"
        "edit/loop_begin=0\n"
        "edit/loop_end=-1\n"
        "compress/mode=0\n"
    )


def export_audio_kit_pack(
    audio_kits_root: Path,
    packs_root: Path,
    kit_id: str,
    *,
    target_engine: str = "godot4",
    include_wav: bool = True,
    include_ogg: bool = True,
    approved_only: bool = False,
    allow_non_commercial: bool = False,
    godot_res_root: str = "",
    pack_name: str = "",
) -> dict[str, Any]:
    """Package approved/all takes of an Audio Kit into a Godot 4 or generic audio ZIP pack."""
    engine_target = str(target_engine or "godot4").strip().lower()
    if engine_target not in SUPPORTED_AUDIO_EXPORT_ENGINES:
        raise ValueError(f"Unsupported target_engine: {target_engine!r}. Expected one of {SUPPORTED_AUDIO_EXPORT_ENGINES}")
    if not include_wav and not include_ogg:
        raise ValueError("At least one of include_wav or include_ogg must be True")

    kit = audio_kit.get_audio_kit(audio_kits_root, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Audio kit not found: {kit_id}")

    kit_dir = audio_kit.safe_audio_dir(audio_kits_root, kit["id"])
    takes = list(kit.get("takes") or [])
    if approved_only:
        selected = [t for t in takes if t.get("review_state") == "approved"]
        if not selected:
            raise ValueError("No approved audio takes available to export with approved_only=True")
    else:
        selected = [t for t in takes if t.get("review_state") != "rejected"]
        if takes and not selected:
            raise ValueError("All takes are rejected; approve or reset a take before exporting")

    if not selected:
        raise ValueError("Audio kit has no generated takes yet")

    has_nc = str(kit.get("license_tier") or "") == "non_commercial_research" or any(
        str(t.get("license_tier") or "") == "non_commercial_research" for t in selected
    )
    if has_nc and not allow_non_commercial:
        raise ValueError(
            "Audio kit contains non_commercial_research audio (e.g. TangoFlux); pass allow_non_commercial=True to export."
        )

    slug = audio_kit.sanitize_slug(pack_name or kit["id"], fallback="audio_kit")
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"audio_{slug}_{engine_target}_{ts}"
    packs_root = Path(packs_root).resolve()
    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    category = str(kit.get("category") or "sfx").strip().lower()
    res_root = (
        godot_res_root.strip().rstrip("/")
        if godot_res_root.strip()
        else f"res://assets/audio/{slug}"
    )

    audio_subdir = pack_dir / "audio" / category
    audio_subdir.mkdir(parents=True, exist_ok=True)

    exported_cues: list[dict[str, Any]] = []
    engine_files: list[str] = []

    for take in selected:
        cue_slug = audio_kit.sanitize_slug(str(take.get("cue_id") or take.get("name") or "cue"), fallback="cue")
        var_idx = int(take.get("variant") or 1)
        out_stem = f"{cue_slug}_v{var_idx}"
        loop_flag = bool(take.get("loop", kit.get("loop", False)))

        rel_wav_src = str(take.get("wav_rel") or "")
        rel_ogg_src = str(take.get("ogg_rel") or "")

        out_wav_rel: str | None = None
        out_ogg_rel: str | None = None
        sha_wav: str | None = None
        sha_ogg: str | None = None

        if include_wav and rel_wav_src:
            src_wav = audio_kit.safe_audio_asset_path(audio_kits_root, kit["id"], rel_wav_src)
            if src_wav.is_file():
                dst_wav = audio_subdir / f"{out_stem}.wav"
                shutil.copy2(src_wav, dst_wav)
                out_wav_rel = dst_wav.relative_to(pack_dir).as_posix()
                sha_wav = _sha256_file(dst_wav)
                if engine_target == "godot4":
                    imp_wav = dst_wav.with_name(dst_wav.name + ".import")
                    res_wav = f"{res_root}/{out_wav_rel}"
                    imp_wav.write_text(build_godot_wav_import(res_wav, loop=loop_flag), encoding="utf-8")
                    engine_files.extend([out_wav_rel, imp_wav.relative_to(pack_dir).as_posix()])

        if include_ogg and rel_ogg_src:
            src_ogg = audio_kit.safe_audio_asset_path(audio_kits_root, kit["id"], rel_ogg_src)
            if src_ogg.is_file():
                dst_ogg = audio_subdir / f"{out_stem}.ogg"
                shutil.copy2(src_ogg, dst_ogg)
                out_ogg_rel = dst_ogg.relative_to(pack_dir).as_posix()
                sha_ogg = _sha256_file(dst_ogg)
                if engine_target == "godot4":
                    imp_ogg = dst_ogg.with_name(dst_ogg.name + ".import")
                    res_ogg = f"{res_root}/{out_ogg_rel}"
                    imp_ogg.write_text(build_godot_ogg_import(res_ogg, loop=loop_flag), encoding="utf-8")
                    engine_files.extend([out_ogg_rel, imp_ogg.relative_to(pack_dir).as_posix()])

        if out_wav_rel is None and out_ogg_rel is None:
            continue

        exported_cues.append({
            "take_id": take.get("take_id"),
            "cue_id": take.get("cue_id"),
            "name": take.get("name"),
            "variant": var_idx,
            "review_state": take.get("review_state", "pending"),
            "loop": loop_flag,
            "duration_s": take.get("duration_s"),
            "lufs_est": take.get("lufs_est"),
            "peak_dbtp": take.get("peak_dbtp"),
            "qa_score": (take.get("qa") or {}).get("score"),
            "qa_ok": (take.get("qa") or {}).get("ok"),
            "filename_wav": out_wav_rel,
            "filename_ogg": out_ogg_rel,
            "sha256_wav": sha_wav,
            "sha256_ogg": sha_ogg,
            **({"model": take["model"]} if isinstance(take.get("model"), dict) else {}),
        })

    if not exported_cues:
        raise ValueError("No valid audio files found on disk for selected takes")

    manifest = {
        "schema_version": 1,
        "pack_id": pack_id,
        "kit_id": kit["id"],
        "project_id": kit.get("project_id"),
        "name": kit["name"],
        "category": category,
        "engine": kit.get("engine"),
        "license_tier": kit.get("license_tier"),
        "license_note": kit.get("license_note"),
        "target_engine": engine_target,
        "godot_res_root": res_root if engine_target == "godot4" else None,
        "cues": exported_cues,
    }
    (pack_dir / "audio_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if engine_target == "godot4":
        (pack_dir / "GODOT_AUDIO_README.md").write_text(
            f"# {kit['name']} — Godot 4 Audio Pack\n\n"
            f"- **Expected Resource Root:** `{res_root}`\n"
            f"- **Engine / License Tier:** `{kit.get('engine')}` (`{kit.get('license_tier')}`)\n"
            f"- **Exported Cues:** {len(exported_cues)}\n\n"
            "Copy `audio/` into your Godot 4 project under the expected resource path; `.import` sidecars configure loop flags automatically.\n\n"
            "```gdscript\n"
            "var player := AudioStreamPlayer.new()\n"
            f'player.stream = load("{res_root}/{exported_cues[0].get("filename_ogg") or exported_cues[0].get("filename_wav")}")\n'
            "add_child(player)\n"
            "player.play()\n"
            "```\n",
            encoding="utf-8",
        )
    else:
        (pack_dir / "AUDIO_README.md").write_text(
            f"# {kit['name']} — Generic Audio Pack\n\n"
            f"- **Engine / License Tier:** `{kit.get('engine')}` (`{kit.get('license_tier')}`)\n"
            f"- **Exported Cues:** {len(exported_cues)}\n",
            encoding="utf-8",
        )

    zip_path = packs_root / f"{pack_id}.zip"
    all_files = sorted(p for p in pack_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            arc = p.relative_to(pack_dir).as_posix()
            zf.write(p, arc, compress_type=export_formats.zip_compression_for(arc))

    return {
        "ok": True,
        "pack_id": pack_id,
        "kit_id": kit["id"],
        "target_engine": engine_target,
        "license_tier": kit.get("license_tier"),
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root if engine_target == "godot4" else None,
        "manifest_path": f"output/packs/{pack_id}/audio_manifest.json",
        "manifest": manifest,
        "files_count": len(all_files),
        "exported_count": len(exported_cues),
        "engine_files": engine_files,
    }
