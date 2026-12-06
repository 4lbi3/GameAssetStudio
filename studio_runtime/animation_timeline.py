"""Unified Animation Event, Frame Timing, Audio Cue & Hitbox/Hurtbox Timeline (Slice 65)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any
import zipfile

try:
    from studio_runtime import audio_exporters, audio_kit, export_formats, refinement, resource_locks
except ImportError:
    import audio_exporters  # type: ignore[no-redef]
    import audio_kit  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]
    import refinement  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]

VALID_TIMELINE_TARGETS = ("job_animation", "vfx_kit", "directional_clip")
VALID_BOX_KINDS = ("hitbox", "hurtbox", "anchor")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _safe_slug(raw: str, fallback: str = "timeline") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "").strip().lower()).strip("_-")
    return cleaned[:48] if cleaned else fallback


def resolve_timeline_path(roots: dict[str, Path], target: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Resolve and confine the timeline sidecar JSON path for a sequence target."""
    if not isinstance(target, dict):
        raise ValueError("target must be an object")
    ttype = str(target.get("target_type") or target.get("targetType") or "").strip()
    if ttype not in VALID_TIMELINE_TARGETS:
        raise ValueError(f"Timeline supports {VALID_TIMELINE_TARGETS}, got {ttype!r}")
    source_id = str(target.get("source_id") or target.get("sourceId") or "").strip()
    item_id = str(target.get("item_id") or target.get("itemId") or "").strip()

    ctx = refinement._resolve_target_context(roots, {"target_type": ttype, "source_id": source_id, "item_id": item_id})
    root_dir = Path(ctx["root_dir"]).resolve()

    if ttype == "job_animation":
        anim_name = _safe_slug(ctx.get("anim_name") or item_id, "animation")
        sidecar = (root_dir / f"{anim_name}_timeline.json").resolve()
    elif ttype == "directional_clip":
        clip_name = _safe_slug(item_id, "clip")
        clips_dir = root_dir / "clips"
        base_dir = clips_dir if clips_dir.is_dir() else root_dir
        sidecar = (base_dir / f"{clip_name}_timeline.json").resolve()
    else:
        sidecar = (root_dir / "animation_timeline.json").resolve()

    sidecar.relative_to(root_dir)
    return sidecar, ctx


MAX_DURATION_MULTIPLIER = 3600.0


def normalize_timeline(
    raw: dict[str, Any] | None,
    *,
    frame_count: int | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    data = dict(raw or {})
    fps_raw = data.get("fps")
    fps = round(max(4.0, min(60.0, float(fps_raw if fps_raw is not None else 12.0))), 2)
    loop = bool(data.get("loop", True))
    max_frame = int(frame_count) if (frame_count is not None and int(frame_count) > 0) else None

    raw_durs = data.get("frame_durations") if "frame_durations" in data else data.get("frameDurations")
    frame_durations: dict[str, float] = {}
    if isinstance(raw_durs, dict):
        for k, v in raw_durs.items():
            try:
                idx = int(k)
                mult = float(v)
            except (TypeError, ValueError) as exc:
                if strict:
                    raise ValueError(f"Invalid frame_durations entry {k!r}={v!r}") from exc
                continue
            if idx < 0 or (max_frame is not None and idx >= max_frame):
                if strict and idx < 0:
                    raise ValueError(f"Negative frame index {idx} in frame_durations")
                continue
            if mult < 0.01 or mult > MAX_DURATION_MULTIPLIER or not (mult == mult):
                if strict:
                    raise ValueError(
                        f"Unsupported frame_durations[{idx}]={mult}; must be between 0.01 and {MAX_DURATION_MULTIPLIER}"
                    )
                continue
            if abs(mult - 1.0) > 1e-6:
                frame_durations[str(idx)] = round(mult, 6)

    raw_ticks = data.get("frame_durations_ticks") if "frame_durations_ticks" in data else data.get("frameDurationsTicks")
    tick_rate_raw = data.get("tick_rate") if "tick_rate" in data else data.get("tickRate")
    tick_rate = max(12, min(240, int(tick_rate_raw))) if tick_rate_raw is not None else None
    frame_durations_ticks: list[int] | None = None
    if isinstance(raw_ticks, list) and raw_ticks:
        parsed_ticks: list[int] = []
        for ti, tv in enumerate(raw_ticks):
            t_int = int(tv)
            if t_int < 1 or t_int > 216000:
                if strict:
                    raise ValueError(f"Unsupported frame_durations_ticks[{ti}]={t_int}; must be >= 1")
                t_int = max(1, min(216000, t_int))
            parsed_ticks.append(t_int)
        if max_frame is not None:
            parsed_ticks = parsed_ticks[:max_frame]
        frame_durations_ticks = parsed_ticks
        eff_tr = float(tick_rate or 60)
        for ti, t_int in enumerate(frame_durations_ticks):
            mult_t = round((float(t_int) * float(fps)) / eff_tr, 6)
            if abs(mult_t - 1.0) > 1e-6:
                frame_durations[str(ti)] = mult_t
            else:
                frame_durations.pop(str(ti), None)

    raw_cues = data.get("audio_cues") if "audio_cues" in data else data.get("audioCues")
    audio_cues: list[dict[str, Any]] = []
    if isinstance(raw_cues, list):
        for i, c in enumerate(raw_cues, start=1):
            if not isinstance(c, dict):
                continue
            try:
                fidx = int(c.get("frame_index") if "frame_index" in c else c.get("frameIndex", 0))
            except (TypeError, ValueError):
                continue
            kid = str(c.get("audio_kit_id") or c.get("audioKitId") or "").strip()
            tid = str(c.get("take_id") or c.get("takeId") or "").strip()
            if fidx < 0 or not kid:
                continue
            if max_frame is not None and fidx >= max_frame:
                continue
            kid = audio_kit.validate_safe_id(kid, "audio_kit_id")
            pmin = float(c.get("pitch_min") if "pitch_min" in c else c.get("pitchMin", 0.95))
            pmax = float(c.get("pitch_max") if "pitch_max" in c else c.get("pitchMax", 1.05))
            pmin = round(max(0.5, min(2.0, pmin)), 3)
            pmax = round(max(pmin, min(2.0, pmax)), 3)
            vdb = round(max(-24.0, min(6.0, float(c.get("volume_db") if "volume_db" in c else c.get("volumeDb", 0.0)))), 2)
            audio_cues.append({
                "cue_id": str(c.get("cue_id") or c.get("cueId") or f"cue_{i}_{fidx}"),
                "frame_index": fidx,
                "audio_kit_id": kid,
                "take_id": tid,
                "label": str(c.get("label") or tid or kid).strip(),
                "volume_db": vdb,
                "pitch_min": pmin,
                "pitch_max": pmax,
            })

    raw_boxes = data.get("boxes")
    boxes: list[dict[str, Any]] = []
    if isinstance(raw_boxes, list):
        for i, b in enumerate(raw_boxes, start=1):
            if not isinstance(b, dict):
                continue
            try:
                fidx = int(b.get("frame_index") if "frame_index" in b else b.get("frameIndex", 0))
                bx = float(b.get("x", 0.25))
                by = float(b.get("y", 0.25))
                bw = float(b.get("w", 0.3))
                bh = float(b.get("h", 0.3))
            except (TypeError, ValueError):
                continue
            kind = str(b.get("kind") or "hitbox").strip().lower()
            if fidx < 0 or kind not in VALID_BOX_KINDS:
                continue
            if max_frame is not None and fidx >= max_frame:
                continue
            bx = round(max(0.0, min(0.99, bx)), 4)
            by = round(max(0.0, min(0.99, by)), 4)
            bw = round(max(0.01, min(1.0 - bx, bw)), 4)
            bh = round(max(0.01, min(1.0 - by, bh)), 4)
            boxes.append({
                "box_id": str(b.get("box_id") or b.get("boxId") or f"box_{i}_{fidx}"),
                "frame_index": fidx,
                "kind": kind,
                "x": bx,
                "y": by,
                "w": bw,
                "h": bh,
                "label": str(b.get("label") or kind).strip(),
            })

    audio_cues.sort(key=lambda x: (x["frame_index"], x["cue_id"]))
    boxes.sort(key=lambda x: (x["frame_index"], x["kind"], x["box_id"]))
    out_doc: dict[str, Any] = {
        "schema_version": 1,
        "fps": fps,
        "loop": loop,
        "frame_durations": frame_durations,
        "audio_cues": audio_cues,
        "boxes": boxes,
        "updated_at": str(data.get("updated_at") or _now_iso()),
    }
    if frame_durations_ticks is not None:
        out_doc["frame_durations_ticks"] = frame_durations_ticks
    if tick_rate is not None:
        out_doc["tick_rate"] = tick_rate
    return out_doc


def _resolve_target_frame_count(ctx: dict[str, Any]) -> int | None:
    if ctx.get("anim_json_path") and Path(ctx["anim_json_path"]).is_file():
        try:
            meta = json.loads(Path(ctx["anim_json_path"]).read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("frameCount"):
                return int(meta["frameCount"])
        except Exception:
            pass
    if isinstance(ctx.get("kit"), dict) and ctx["kit"].get("frame_count"):
        try:
            return int(ctx["kit"]["frame_count"])
        except Exception:
            pass
    return None


def get_timeline(roots: dict[str, Path], target: dict[str, Any]) -> dict[str, Any]:
    sidecar, ctx = resolve_timeline_path(roots, target)
    fc = _resolve_target_frame_count(ctx)
    if sidecar.is_file():
        try:
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return normalize_timeline(loaded, frame_count=fc)
        except Exception:
            pass
    default_fps = 12.0
    default_loop = True
    if ctx.get("anim_json_path") and Path(ctx["anim_json_path"]).is_file():
        try:
            meta = json.loads(Path(ctx["anim_json_path"]).read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                default_fps = float(meta.get("fps") or 12.0)
                default_loop = bool(meta.get("loop", True))
        except Exception:
            pass
    elif isinstance(ctx.get("kit"), dict):
        default_fps = float(ctx["kit"].get("fps") or 12.0)
        default_loop = bool(ctx["kit"].get("loop", True))
    return normalize_timeline({"fps": default_fps, "loop": default_loop}, frame_count=fc)


def save_timeline(roots: dict[str, Path], target: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    sidecar, ctx = resolve_timeline_path(roots, target)
    fc = _resolve_target_frame_count(ctx)
    existing: dict[str, Any] = {}
    if sidecar.is_file():
        try:
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}
    else:
        existing = get_timeline(roots, target)
    incoming = dict(payload or {})
    has_explicit_durs = "frame_durations" in incoming or "frameDurations" in incoming
    has_explicit_ticks = "frame_durations_ticks" in incoming or "frameDurationsTicks" in incoming
    merged: dict[str, Any] = {
        "fps": incoming.get("fps") if "fps" in incoming else existing.get("fps", 12.0),
        "loop": incoming.get("loop") if "loop" in incoming else existing.get("loop", True),
        "frame_durations": (
            incoming.get("frame_durations")
            if "frame_durations" in incoming
            else (incoming.get("frameDurations") if "frameDurations" in incoming else existing.get("frame_durations", {}))
        ),
        "audio_cues": (
            incoming.get("audio_cues")
            if "audio_cues" in incoming
            else (incoming.get("audioCues") if "audioCues" in incoming else existing.get("audio_cues", []))
        ),
        "boxes": incoming.get("boxes") if "boxes" in incoming else existing.get("boxes", []),
    }
    if has_explicit_ticks:
        merged["frame_durations_ticks"] = (
            incoming.get("frame_durations_ticks")
            if "frame_durations_ticks" in incoming
            else incoming.get("frameDurationsTicks")
        )
    elif not has_explicit_durs and existing.get("frame_durations_ticks"):
        merged["frame_durations_ticks"] = existing.get("frame_durations_ticks")
    if "tick_rate" in incoming or "tickRate" in incoming or existing.get("tick_rate"):
        merged["tick_rate"] = (
            incoming.get("tick_rate")
            if "tick_rate" in incoming
            else (incoming.get("tickRate") if "tickRate" in incoming else existing.get("tick_rate"))
        )
    clean = normalize_timeline(merged, frame_count=fc, strict=True)
    clean["updated_at"] = _now_iso()
    clean["target"] = {
        "target_type": ctx["target_type"],
        "source_id": ctx["source_id"],
        "item_id": ctx["item_id"],
    }
    with resource_locks.resource_lock(f"timeline:{ctx['target_type']}:{ctx['source_id']}:{ctx['item_id']}"):
        resource_locks.atomic_write_json(sidecar, clean)
    return copy.deepcopy(clean)


def remap_timeline_after_filter(
    roots: dict[str, Path],
    target: dict[str, Any],
    orig_count: int,
    ops: dict[str, Any],
) -> dict[str, Any] | None:
    """Remap timeline frame indices after trim_start / trim_end / drop_frames edits."""
    sidecar, ctx = resolve_timeline_path(roots, target)
    if not sidecar.is_file():
        return None
    ts = max(0, int(ops.get("trim_start") or 0))
    te = max(0, int(ops.get("trim_end") or 0))
    drops = {int(x) for x in (ops.get("drop_frames") or [])}
    lo = min(ts, max(0, int(orig_count)))
    hi = max(lo, max(0, int(orig_count)) - te)
    kept_indices = [i for i in range(lo, hi) if i not in drops]
    idx_map = {old_i: new_i for new_i, old_i in enumerate(kept_indices)}

    tl = get_timeline(roots, target)
    new_durs: dict[str, float] = {}
    for k, mult in (tl.get("frame_durations") or {}).items():
        try:
            old_i = int(k)
        except (TypeError, ValueError):
            continue
        if old_i in idx_map:
            new_durs[str(idx_map[old_i])] = float(mult)
    new_cues: list[dict[str, Any]] = []
    for cue in (tl.get("audio_cues") or []):
        old_i = int(cue.get("frame_index", -1))
        if old_i in idx_map:
            new_cues.append({**cue, "frame_index": idx_map[old_i]})
    new_boxes: list[dict[str, Any]] = []
    for box in (tl.get("boxes") or []):
        old_i = int(box.get("frame_index", -1))
        if old_i in idx_map:
            new_boxes.append({**box, "frame_index": idx_map[old_i]})
    return save_timeline(
        roots,
        target,
        {
            "fps": tl.get("fps", 12.0),
            "loop": tl.get("loop", True),
            "frame_durations": new_durs,
            "audio_cues": new_cues,
            "boxes": new_boxes,
        },
    )


def mirror_timeline_to_clip(
    roots: dict[str, Path],
    src_target: dict[str, Any],
    dst_target: dict[str, Any],
) -> dict[str, Any] | None:
    """Copy a directional clip's timeline onto its auto-mirrored twin clip with horizontally flipped boxes."""
    src_sidecar, _ = resolve_timeline_path(roots, src_target)
    if not src_sidecar.is_file():
        return None
    tl = get_timeline(roots, src_target)
    mirrored_boxes: list[dict[str, Any]] = []
    for box in (tl.get("boxes") or []):
        bx = float(box.get("x", 0.0))
        bw = float(box.get("w", 0.1))
        mirrored_boxes.append({**box, "x": round(max(0.0, 1.0 - (bx + bw)), 4)})
    return save_timeline(
        roots,
        dst_target,
        {
            "fps": tl.get("fps", 12.0),
            "loop": tl.get("loop", True),
            "frame_durations": tl.get("frame_durations") or {},
            "audio_cues": tl.get("audio_cues") or [],
            "boxes": mirrored_boxes,
        },
    )


def build_godot_animation_audio_sync_gd(events_res_path: str) -> str:
    return (
        "extends Node\n"
        "class_name StudioAnimationAudioSync\n\n"
        "## Auto-generated by GameAssetStudio (Slice 67). Attach alongside AnimatedSprite2D + AudioStreamPlayer2D.\n"
        f'@export_file("*.json") var events_json_path: String = "{events_res_path}"\n'
        "@export var sprite_path: NodePath\n"
        "@export var audio_player_path: NodePath\n"
        '@export var animation_name: StringName = &""\n'
        "@export var max_polyphony: int = 4\n"
        "@export var mirror_boxes_on_flip_h: bool = true\n\n"
        "signal active_boxes_changed(frame_index: int, boxes: Array)\n\n"
        "var _events: Dictionary = {}\n"
        "var _streams: Dictionary = {}\n"
        "var _pool: Array = []\n"
        "var _pool_cursor: int = 0\n"
        "var _rng := RandomNumberGenerator.new()\n\n"
        "func _ready() -> void:\n"
        "\t_rng.randomize()\n"
        "\t_load_events()\n"
        "\tvar sprite := get_node_or_null(sprite_path) as AnimatedSprite2D\n"
        "\tif sprite:\n"
        "\t\t_apply_frame_durations(sprite)\n"
        "\t\tsprite.frame_changed.connect(_on_frame_changed)\n\n"
        "func _load_events() -> void:\n"
        "\tif not FileAccess.file_exists(events_json_path):\n"
        "\t\treturn\n"
        "\tvar raw := FileAccess.get_file_as_string(events_json_path)\n"
        "\tvar parsed = JSON.parse_string(raw)\n"
        "\tif typeof(parsed) == TYPE_DICTIONARY:\n"
        "\t\t_events = parsed\n\n"
        "func _apply_frame_durations(sprite: AnimatedSprite2D) -> void:\n"
        "\tif sprite.sprite_frames == null:\n"
        "\t\treturn\n"
        "\tvar anim: StringName = animation_name if animation_name != &\"\" else sprite.animation\n"
        "\tif anim == &\"\" or not sprite.sprite_frames.has_animation(anim):\n"
        "\t\treturn\n"
        "\tif _events.has(\"fps\"):\n"
        "\t\tsprite.sprite_frames.set_animation_speed(anim, max(1.0, float(_events[\"fps\"])))\n"
        "\tif _events.has(\"loop\"):\n"
        "\t\tsprite.sprite_frames.set_animation_loop(anim, bool(_events[\"loop\"]))\n"
        "\tvar durs: Dictionary = _events.get(\"frame_durations\", {})\n"
        "\tif _events.has(\"frame_durations\") or _events.has(\"fps\"):\n"
        "\t\tvar n_frames: int = sprite.sprite_frames.get_frame_count(anim)\n"
        "\t\tfor idx in range(n_frames):\n"
        "\t\t\tvar k := str(idx)\n"
        "\t\t\tvar val: float = float(durs[k]) if durs.has(k) else 1.0\n"
        "\t\t\tsprite.sprite_frames.set_frame_duration(anim, idx, val)\n\n"
        "func _acquire_player(base_player: Node) -> Node:\n"
        "\tvar limit: int = max(1, max_polyphony)\n"
        "\tif _pool.is_empty() and base_player:\n"
        "\t\t_pool.append(base_player)\n"
        "\t\tfor i in range(1, limit):\n"
        "\t\t\tvar dup = base_player.duplicate()\n"
        "\t\t\tif dup:\n"
        "\t\t\t\tbase_player.get_parent().add_child(dup)\n"
        "\t\t\t\t_pool.append(dup)\n"
        "\tif _pool.is_empty():\n"
        "\t\treturn base_player\n"
        "\tfor p in _pool:\n"
        "\t\tif p and not p.playing:\n"
        "\t\t\treturn p\n"
        "\tvar chosen = _pool[_pool_cursor % _pool.size()]\n"
        "\t_pool_cursor += 1\n"
        "\treturn chosen\n\n"
        "func _on_frame_changed() -> void:\n"
        "\tvar sprite := get_node_or_null(sprite_path) as AnimatedSprite2D\n"
        "\tif sprite == null:\n"
        "\t\treturn\n"
        "\tif animation_name != &\"\" and sprite.animation != animation_name:\n"
        "\t\treturn\n"
        "\tvar fidx := sprite.frame\n"
        "\tvar base_player := get_node_or_null(audio_player_path)\n"
        "\tfor cue in _events.get(\"audio_cues\", []):\n"
        "\t\tif int(cue.get(\"frame_index\", -1)) == fidx and base_player:\n"
        "\t\t\tvar rel: String = str(cue.get(\"godot_res_path\", \"\"))\n"
        "\t\t\tif rel != \"\":\n"
        "\t\t\t\tif not _streams.has(rel):\n"
        "\t\t\t\t\t_streams[rel] = load(rel)\n"
        "\t\t\t\tvar st = _streams.get(rel)\n"
        "\t\t\t\tif st:\n"
        "\t\t\t\t\tvar player := _acquire_player(base_player)\n"
        "\t\t\t\t\tif player:\n"
        "\t\t\t\t\t\tplayer.stream = st\n"
        "\t\t\t\t\t\tplayer.volume_db = float(cue.get(\"volume_db\", 0.0))\n"
        "\t\t\t\t\t\tplayer.pitch_scale = _rng.randf_range(float(cue.get(\"pitch_min\", 0.95)), float(cue.get(\"pitch_max\", 1.05)))\n"
        "\t\t\t\t\t\tplayer.play()\n"
        "\tvar frame_boxes: Array = []\n"
        "\tfor b in _events.get(\"boxes\", []):\n"
        "\t\tif int(b.get(\"frame_index\", -1)) == fidx:\n"
        "\t\t\tvar entry: Dictionary = b.duplicate(true)\n"
        "\t\t\tif mirror_boxes_on_flip_h and sprite.flip_h:\n"
        "\t\t\t\tentry[\"x\"] = max(0.0, 1.0 - (float(entry.get(\"x\", 0.0)) + float(entry.get(\"w\", 0.0))))\n"
        "\t\t\tframe_boxes.append(entry)\n"
        "\temit_signal(\"active_boxes_changed\", fidx, frame_boxes)\n"
    )


def export_godot4_timeline_pack(
    roots: dict[str, Path],
    target: dict[str, Any],
    audio_kits_root: Path,
    packs_root: Path,
    *,
    pack_name: str = "",
    godot_res_root: str = "",
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    """Bundle animation_events.json, Godot 4 sync script, and referenced audio cues (.ogg/.wav + .import)."""
    tl = get_timeline(roots, target)
    _, ctx = resolve_timeline_path(roots, target)
    slug = _safe_slug(pack_name or f"{ctx['source_id']}_{ctx['item_id']}", "timeline")
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"timeline_{slug}_godot4_{ts}"
    packs_root = Path(packs_root).resolve()
    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug)

    audio_out_dir = pack_dir / "audio"
    scripts_dir = pack_dir / "scripts"
    audio_out_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir.mkdir(parents=True, exist_ok=True)

    copied_audio: dict[tuple[str, str], dict[str, Any]] = {}
    exported_cues: list[dict[str, Any]] = []
    engine_files: list[str] = []

    for cue in tl.get("audio_cues") or []:
        kid = str(cue.get("audio_kit_id") or "")
        tid = str(cue.get("take_id") or "")
        key = (kid, tid)
        if key not in copied_audio:
            kit = audio_kit.get_audio_kit(audio_kits_root, kid)
            take = None
            if kit:
                takes = list(kit.get("takes") or [])
                take = next((t for t in takes if str(t.get("take_id") or "") == tid), takes[0] if takes else None)
            file_rel = None
            lic_tier = (take or {}).get("license_tier") or (kit or {}).get("license_tier")
            if lic_tier and "non_commercial" in str(lic_tier) and not allow_non_commercial:
                raise ValueError(
                    f"Timeline audio cue kit '{kid}' has license_tier='{lic_tier}' (non_commercial_research); "
                    f"pass allow_non_commercial=True to export."
                )
            if kit and take:
                src_rel = str(take.get("ogg_rel") or take.get("wav_rel") or "")
                if src_rel:
                    src_p = audio_kit.safe_audio_asset_path(audio_kits_root, kit["id"], src_rel)
                    if src_p.is_file():
                        ext = src_p.suffix.lower()
                        dst_name = f"{_safe_slug(kit['id'], 'kit')}_{_safe_slug(take.get('take_id') or tid, 'cue')}{ext}"
                        dst_p = audio_out_dir / dst_name
                        shutil.copy2(src_p, dst_p)
                        file_rel = f"audio/{dst_name}"
                        res_audio = f"{res_root}/{file_rel}"
                        imp_p = dst_p.with_name(dst_p.name + ".import")
                        if ext == ".ogg":
                            imp_p.write_text(audio_exporters.build_godot_ogg_import(res_audio, loop=False), encoding="utf-8")
                        else:
                            imp_p.write_text(audio_exporters.build_godot_wav_import(res_audio, loop=False), encoding="utf-8")
                        engine_files.extend([file_rel, imp_p.relative_to(pack_dir).as_posix()])
            copied_audio[key] = {"file_rel": file_rel, "license_tier": lic_tier}

        cmeta = copied_audio[key]
        out_cue = dict(cue)
        out_cue["audio_file"] = cmeta["file_rel"]
        out_cue["godot_res_path"] = f"{res_root}/{cmeta['file_rel']}" if cmeta["file_rel"] else ""
        out_cue["license_tier"] = cmeta["license_tier"]
        exported_cues.append(out_cue)

    events_doc = {
        "schema_version": 1,
        "target": {
            "target_type": ctx["target_type"],
            "source_id": ctx["source_id"],
            "item_id": ctx["item_id"],
        },
        "fps": tl["fps"],
        "loop": tl["loop"],
        "frame_durations": tl["frame_durations"],
        "audio_cues": exported_cues,
        "boxes": tl["boxes"],
        "godot_res_root": res_root,
    }
    (pack_dir / "animation_events.json").write_text(json.dumps(events_doc, indent=2), encoding="utf-8")
    (scripts_dir / "animation_audio_sync.gd").write_text(
        build_godot_animation_audio_sync_gd(f"{res_root}/animation_events.json"),
        encoding="utf-8",
    )
    engine_files.append("scripts/animation_audio_sync.gd")
    (pack_dir / "GODOT_TIMELINE_README.md").write_text(
        f"# {ctx['label']} — Animation Audio & Hitbox Timeline Pack\n\n"
        f"- **Godot Resource Root:** `{res_root}`\n"
        f"- **Events Manifest:** `animation_events.json` ({len(exported_cues)} audio cue(s), {len(tl['boxes'])} hitbox/hurtbox rect(s))\n"
        "- **Script:** Attach `scripts/animation_audio_sync.gd` to a Node, point `sprite_path` to your `AnimatedSprite2D` and `audio_player_path` to an `AudioStreamPlayer2D`.\n",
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
        "target": events_doc["target"],
        "target_engine": "godot4",
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "events_path": f"output/packs/{pack_id}/animation_events.json",
        "cues_count": len(exported_cues),
        "boxes_count": len(tl["boxes"]),
        "files_count": len(all_files),
        "engine_files": engine_files,
    }
