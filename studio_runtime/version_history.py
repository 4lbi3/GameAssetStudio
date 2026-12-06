"""Multi-step Undo, Redo & Version History timeline across all 7 Refine & AI Inpaint targets."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

from PIL import Image

try:
    from studio_runtime import directional_character, resource_locks, ui_kit, vfx_kit, world_kit
except ImportError:
    import directional_character  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]
    import ui_kit  # type: ignore[no-redef]
    import vfx_kit  # type: ignore[no-redef]
    import world_kit  # type: ignore[no-redef]

MAX_VERSIONS = 20
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_WORLD_DERIVED_FILES = (
    "assets/tiles/atlas_autotile.png",
    "assets/tiles/atlas_blob.png",
    "assets/tiles/atlas_iso.png",
    "assets/tiles/tile_variant_a.png",
    "assets/tiles/tile_variant_b.png",
)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    resource_locks.atomic_write_json(path, data)


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = resource_locks.unique_tmp_path(dst, ".tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _slug(raw: str, fallback: str = "edit") -> str:
    cleaned = _SAFE_SLUG_RE.sub("_", str(raw or "").strip().lower()).strip("_")
    return (cleaned[:24] or fallback)


def _history_dir(ctx: dict[str, Any]) -> Path:
    return Path(ctx["backup_dir"]) / "h"


def _history_file(ctx: dict[str, Any]) -> Path:
    return _history_dir(ctx) / "history.json"


def _anim_stem_from_ctx(ctx: dict[str, Any]) -> str:
    aj_raw = ctx.get("anim_json_path")
    if aj_raw:
        aj_p = Path(aj_raw)
        if aj_p.name.endswith("_animation.json"):
            return aj_p.name[: -len("_animation.json")]
        if aj_p.stem:
            return aj_p.stem
    raw_id = str(ctx.get("item_id") or "").strip()
    return raw_id[len("anim_") :] if raw_id.startswith("anim_") else raw_id


def compute_target_digest(ctx: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over the primary on-disk target asset files."""
    ttype = ctx["target_type"]
    h = hashlib.sha256()
    if ttype in ("job_still", "world_component", "ui_component", "directional_direction"):
        p = Path(ctx["image_path"])
        if p.is_file():
            h.update(p.read_bytes())
        return h.hexdigest()
    if ttype in ("job_animation", "directional_clip"):
        sp = Path(ctx["sheet_path"])
        aj = Path(ctx["anim_json_path"])
        if sp.is_file():
            h.update(sp.read_bytes())
        if aj.is_file():
            h.update(aj.read_bytes())
        if ttype == "job_animation":
            anim_stem = _anim_stem_from_ctx(ctx)
            frames_subdir = Path(ctx["root_dir"]) / f"{anim_stem}_frames"
            if frames_subdir.is_dir():
                for fp in sorted(frames_subdir.glob("frame_*.png")):
                    if fp.is_file():
                        h.update(fp.name.encode("utf-8"))
                        h.update(fp.read_bytes())
        return h.hexdigest()
    # vfx_kit
    kdir = Path(ctx["root_dir"])
    kit = ctx["kit"]
    for rel in kit.get("frame_files", []):
        fp = kdir / rel
        if fp.is_file():
            h.update(fp.read_bytes())
    sr = str(kit.get("sheet_file") or "")
    if sr and (kdir / sr).is_file():
        h.update((kdir / sr).read_bytes())
    return h.hexdigest()


def reset_target_approval(
    ctx: dict[str, Any],
    reason_tag: str,
    now: str,
    *,
    updated_by: str | None = None,
) -> None:
    """Return a modified asset (and derived components) to Pending Review."""
    ttype = ctx["target_type"]
    note = f"Reset to pending after {reason_tag}"
    actor = str(updated_by or f"system:{str(reason_tag).split(':')[0].split()[0].lower()}").strip()
    if ttype in ("job_still", "job_animation"):
        rpath = Path(ctx["root_dir"]) / "review.json"
        assets: dict[str, Any] = {}
        if rpath.is_file():
            try:
                raw = json.loads(rpath.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("assets"), dict):
                    assets = dict(raw["assets"])
            except Exception:
                assets = {}
        assets[ctx["item_id"]] = {
            "state": "pending",
            "note": note,
            "updated_by": actor,
            "updated_at": now,
        }
        _write_json_atomic(rpath, {"updated_at": now, "assets": assets})
        return

    if ttype == "world_component":
        kit = ctx["kit"]
        derived_ids = (
            {"atlas_autotile", "atlas_blob", "atlas_iso", "tile_variant_a", "tile_variant_b"}
            if ctx["item_id"] in ("tile_primary", "tile_secondary")
            else set()
        )
        for comp in kit.get("components", []):
            if comp.get("id") == ctx["item_id"] or comp.get("id") in derived_ids:
                comp["review_state"] = "pending"
                comp["review_note"] = note
                comp["review_updated_by"] = None
                comp["review_updated_at"] = now
                comp["approval_source"] = None
                comp["agent_recommendation"] = None
        return

    if ttype == "ui_component":
        kit = ctx["kit"]
        for comp in kit.get("components", []):
            if comp.get("id") == ctx["item_id"]:
                comp["review_state"] = "pending"
                comp["review_note"] = note
                comp["review_updated_by"] = None
                comp["review_updated_at"] = now
                comp["approval_source"] = None
                comp["agent_recommendation"] = None
        return

    kit = ctx["kit"]
    kit["review_state"] = "pending"
    kit["review_note"] = note
    kit["review_updated_by"] = None
    kit["review_updated_at"] = now
    kit["approval_source"] = None
    kit["agent_recommendation"] = None


def _review_snapshot_fields(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "review_state": obj.get("review_state", "pending"),
        "review_note": obj.get("review_note", ""),
        "review_updated_by": obj.get("review_updated_by"),
        "review_updated_at": obj.get("review_updated_at"),
        "approval_source": obj.get("approval_source"),
        "agent_recommendation": obj.get("agent_recommendation"),
    }


def _restore_review_fields(obj: dict[str, Any], snap: dict[str, Any]) -> None:
    for k in ("review_state", "review_note", "review_updated_by", "review_updated_at", "approval_source", "agent_recommendation"):
        if k in snap:
            obj[k] = snap[k]


def _capture_target_files(ctx: dict[str, Any], snap_dir: Path) -> None:
    """Copy current live files, inpaint working bases, and metadata into `snap_dir`."""
    if snap_dir.exists():
        shutil.rmtree(snap_dir, ignore_errors=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    ttype = ctx["target_type"]
    bdir = Path(ctx["backup_dir"])
    meta: dict[str, Any] = {
        "target_type": ttype,
        "source_id": ctx["source_id"],
        "item_id": ctx["item_id"],
        "sha256": compute_target_digest(ctx),
        "inpaint_bases": [],
    }

    # Capture any _inpaint_base_* files using compact short filenames to stay well under Windows MAX_PATH
    inpaint_dir = snap_dir / "ip"
    inpaint_map: dict[str, str] = {}
    if bdir.is_dir():
        for ip_idx, ip in enumerate(sorted(bdir.glob("_inpaint_base_*"))):
            if ip.is_file():
                inpaint_dir.mkdir(parents=True, exist_ok=True)
                short_ip = f"i{ip_idx}{ip.suffix or '.bin'}"
                _copy_atomic(ip, inpaint_dir / short_ip)
                inpaint_map[short_ip] = ip.name
    meta["inpaint_bases_map"] = inpaint_map

    if ttype in ("job_still", "ui_component"):
        img_p = Path(ctx["image_path"])
        short_main = f"main{img_p.suffix or '.png'}"
        _copy_atomic(img_p, snap_dir / short_main)
        meta["image_filename"] = short_main
        if ttype == "job_still":
            jdir = Path(ctx["root_dir"])
            rpath = jdir / "refinements.json"
            if rpath.is_file():
                refs = json.loads(rpath.read_text(encoding="utf-8"))
                meta["job_refinement_item"] = (refs.get("items") or {}).get(ctx["item_id"])
            revp = jdir / "review.json"
            if revp.is_file():
                revs = json.loads(revp.read_text(encoding="utf-8"))
                meta["job_review_item"] = (revs.get("assets") or {}).get(ctx["item_id"])
        else:
            kit = ui_kit.get_ui_kit(Path(ctx["root_dir"]).parent, ctx["source_id"]) or ctx["kit"]
            comp = next((c for c in kit.get("components", []) if c["id"] == ctx["item_id"]), ctx.get("comp", {}))
            meta["comp_meta"] = {
                "width": comp.get("width"),
                "height": comp.get("height"),
                "refinement_ops": comp.get("refinement_ops"),
                "pivot_x": comp.get("pivot_x"),
                "pivot_y": comp.get("pivot_y"),
                **_review_snapshot_fields(comp),
            }

    elif ttype == "world_component":
        img_p = Path(ctx["image_path"])
        kdir = Path(ctx["root_dir"])
        short_main = f"main{img_p.suffix or '.png'}"
        _copy_atomic(img_p, snap_dir / short_main)
        meta["image_filename"] = short_main
        derived_map: dict[str, str] = {}
        if ctx["item_id"] in ("tile_primary", "tile_secondary"):
            td = snap_dir / "td"
            for d_idx, rel in enumerate(_WORLD_DERIVED_FILES):
                ep = kdir / rel
                if ep.is_file():
                    td.mkdir(parents=True, exist_ok=True)
                    short_d = f"d{d_idx}{ep.suffix or '.png'}"
                    _copy_atomic(ep, td / short_d)
                    derived_map[short_d] = rel
        meta["world_derived_map"] = derived_map
        kit = world_kit.get_world_kit(kdir.parent, ctx["source_id"]) or ctx["kit"]
        comp = next((c for c in kit.get("components", []) if c["id"] == ctx["item_id"]), ctx.get("comp", {}))
        meta["comp_meta"] = {
            "width": comp.get("width"),
            "height": comp.get("height"),
            "refinement_ops": comp.get("refinement_ops"),
            "pivot_x": comp.get("pivot_x"),
            "pivot_y": comp.get("pivot_y"),
            **_review_snapshot_fields(comp),
        }

    elif ttype == "directional_direction":
        img_p = Path(ctx["image_path"])
        kdir = Path(ctx["root_dir"])
        short_main = f"main{img_p.suffix or '.png'}"
        _copy_atomic(img_p, snap_dir / short_main)
        meta["image_filename"] = short_main
        kit = directional_character.get_directional_kit(kdir.parent, ctx["source_id"]) or ctx["kit"]
        ts_rel = str(kit.get("turnaround_sheet_file") or "assets/turnaround_sheet.png")
        ts_p = kdir / ts_rel
        if ts_p.is_file():
            _copy_atomic(ts_p, snap_dir / "ts.png")
            meta["turnaround_filename"] = "ts.png"
        drec = next((d for d in kit.get("directions", []) if d["direction"] == ctx["item_id"]), ctx.get("comp", {}))
        meta["dir_meta"] = {
            "width": drec.get("width"),
            "height": drec.get("height"),
            "refinement_ops": drec.get("refinement_ops"),
        }
        meta["kit_review"] = _review_snapshot_fields(kit)

    elif ttype == "job_animation":
        short_keys = {
            "sheet_path": "sh.png",
            "anim_json_path": "aj.json",
            "gif_path": "pv.gif",
            "board_path": "bd.png",
        }
        for key, short_nm in short_keys.items():
            p = Path(ctx[key])
            if p.is_file():
                _copy_atomic(p, snap_dir / short_nm)
                meta[f"{key}_name"] = short_nm
        jdir = Path(ctx["root_dir"])
        anim_stem = _anim_stem_from_ctx(ctx)
        frames_subdir = jdir / f"{anim_stem}_frames"
        job_frames_map: dict[str, str] = {}
        if frames_subdir.is_dir():
            fdir = snap_dir / "fr"
            fdir.mkdir(parents=True, exist_ok=True)
            for f_idx, fp in enumerate(sorted(frames_subdir.glob("frame_*.png"))):
                if fp.is_file():
                    short_f = f"f{f_idx}.png"
                    _copy_atomic(fp, fdir / short_f)
                    job_frames_map[short_f] = f"{frames_subdir.name}/{fp.name}"
        meta["job_frames_map"] = job_frames_map
        meta["has_frames_dir"] = frames_subdir.is_dir()
        rpath = jdir / "refinements.json"
        if rpath.is_file():
            refs = json.loads(rpath.read_text(encoding="utf-8"))
            meta["job_refinement_item"] = (refs.get("items") or {}).get(ctx["item_id"])
        revp = jdir / "review.json"
        if revp.is_file():
            revs = json.loads(revp.read_text(encoding="utf-8"))
            meta["job_review_item"] = (revs.get("assets") or {}).get(ctx["item_id"])

    elif ttype == "directional_clip":
        kdir = Path(ctx["root_dir"])
        for key, short_nm in (("sheet_path", "sh.png"), ("anim_json_path", "aj.json"), ("gif_path", "pv.gif")):
            p = Path(ctx[key])
            if p.is_file():
                _copy_atomic(p, snap_dir / short_nm)
                meta[f"{key}_name"] = short_nm
        kit = directional_character.get_directional_kit(kdir.parent, ctx["source_id"]) or ctx["kit"]
        crec = next((c for c in kit.get("clips", []) if c["clip_name"] == ctx["item_id"]), ctx.get("clip", {}))
        meta["clip_meta"] = {
            "frame_count": crec.get("frame_count"),
            "cell_width": crec.get("cell_width"),
            "cell_height": crec.get("cell_height"),
            "fps": crec.get("fps"),
            "loop": crec.get("loop"),
            "refinement_ops": crec.get("refinement_ops"),
        }
        meta["kit_review"] = _review_snapshot_fields(kit)

    else:
        # vfx_kit
        kdir = Path(ctx["root_dir"])
        kit = vfx_kit.get_vfx_kit(kdir.parent, ctx["source_id"]) or ctx["kit"]
        fdir = snap_dir / "fr"
        fdir.mkdir(parents=True, exist_ok=True)
        vfx_frames_map: dict[str, str] = {}
        for f_idx, rel in enumerate(kit.get("frame_files", [])):
            fp = kdir / rel
            if fp.is_file():
                short_f = f"f{f_idx}{fp.suffix or '.png'}"
                _copy_atomic(fp, fdir / short_f)
                vfx_frames_map[short_f] = rel
        vfx_extras_map: dict[str, str] = {}
        for key, short_ex in (("sheet_file", "sh.png"), ("gif_file", "pv.gif")):
            rel = kit.get(key)
            if rel and (kdir / rel).is_file():
                _copy_atomic(kdir / rel, snap_dir / short_ex)
                vfx_extras_map[short_ex] = str(rel)
        meta["vfx_frames_map"] = vfx_frames_map
        meta["vfx_extras_map"] = vfx_extras_map
        meta["vfx_meta"] = {
            "frame_count": kit.get("frame_count"),
            "frame_size": kit.get("frame_size"),
            "cols": kit.get("cols"),
            "rows": kit.get("rows"),
            "fps": kit.get("fps"),
            "loop": kit.get("loop"),
            "frame_files": list(kit.get("frame_files", [])),
            "refinement_ops": kit.get("refinement_ops"),
            "pivot_x": kit.get("pivot_x"),
            "pivot_y": kit.get("pivot_y"),
            **_review_snapshot_fields(kit),
        }

    _write_json_atomic(snap_dir / "meta.json", meta)


def _load_history(ctx: dict[str, Any]) -> dict[str, Any]:
    hf = _history_file(ctx)
    if hf.is_file():
        try:
            data = json.loads(hf.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("versions"), list):
                return data
        except Exception:
            pass
    return {"schema_version": 1, "cursor": -1, "next_seq": 0, "versions": []}


def ensure_initial_version(ctx: dict[str, Any]) -> dict[str, Any]:
    """Capture `v000_original` snapshot if no version timeline exists yet."""
    data = _load_history(ctx)
    if data["versions"]:
        return data
    hdir = _history_dir(ctx)
    hdir.mkdir(parents=True, exist_ok=True)
    snap_rel = "v0"
    _capture_target_files(ctx, hdir / snap_rel)
    entry = {
        "version_id": "v000_original",
        "seq": 0,
        "action": "original",
        "label": "Original Asset",
        "created_at": _now_iso(),
        "sha256": compute_target_digest(ctx),
        "details": {},
        "dir": snap_rel,
    }
    data = {"schema_version": 1, "cursor": 0, "next_seq": 1, "versions": [entry]}
    _write_json_atomic(_history_file(ctx), data)
    return data


def record_version(
    ctx: dict[str, Any],
    *,
    action: str,
    label: str,
    details: dict[str, Any] | None = None,
    operation_id: str = "",
) -> dict[str, Any]:
    """Record a new post-edit snapshot at cursor+1, discarding any stale redo branch."""
    data = ensure_initial_version(ctx)
    hdir = _history_dir(ctx)
    versions: list[dict[str, Any]] = list(data["versions"])
    cursor = int(data.get("cursor", len(versions) - 1))
    evicted_op_ids: list[str] = []

    # Truncate any redo branch ahead of current cursor
    if 0 <= cursor < len(versions) - 1:
        for stale in versions[cursor + 1:]:
            sop = str(stale.get("operation_id") or (stale.get("details") or {}).get("operation_id") or "").strip()
            if sop:
                evicted_op_ids.append(sop)
            sdir = hdir / str(stale.get("dir") or "")
            if sdir.is_dir():
                shutil.rmtree(sdir, ignore_errors=True)
        versions = versions[: cursor + 1]

    seq = int(data.get("next_seq", len(versions)))
    ver_id = f"v{seq:03d}_{_slug(action)}"
    snap_rel = f"v{seq}"
    _capture_target_files(ctx, hdir / snap_rel)

    det_copy = dict(details or {})
    clean_op = str(operation_id or det_copy.get("operation_id") or "").strip()
    if clean_op:
        det_copy["operation_id"] = clean_op

    entry: dict[str, Any] = {
        "version_id": ver_id,
        "seq": seq,
        "action": str(action),
        "label": str(label or action)[:80],
        "created_at": _now_iso(),
        "sha256": compute_target_digest(ctx),
        "details": det_copy,
        "dir": snap_rel,
    }
    if clean_op:
        entry["operation_id"] = clean_op
    versions.append(entry)

    # Prune oldest non-original snapshots if over MAX_VERSIONS
    while len(versions) > MAX_VERSIONS and len(versions) > 1:
        evicted = versions.pop(1)
        edir = hdir / str(evicted.get("dir") or "")
        if edir.is_dir():
            shutil.rmtree(edir, ignore_errors=True)

    new_data = {
        "schema_version": 1,
        "cursor": len(versions) - 1,
        "next_seq": seq + 1,
        "versions": versions,
    }
    _write_json_atomic(_history_file(ctx), new_data)

    if evicted_op_ids:
        try:
            from studio_runtime import refinement as _ref_mod  # noqa: PLC0415
        except ImportError:
            import refinement as _ref_mod  # type: ignore[no-redef]
        _ref_mod._remove_op_receipts(Path(ctx["backup_dir"]), evicted_op_ids)
    return entry


def find_active_operation_version(ctx: dict[str, Any], op_id: str) -> dict[str, Any] | None:
    """Return the active (non-undone) version entry matching `op_id`, if committed."""
    clean_op = str(op_id or "").strip()
    if not clean_op:
        return None
    data = _load_history(ctx)
    versions: list[dict[str, Any]] = data.get("versions") or []
    if not versions:
        return None
    cursor = max(0, min(len(versions) - 1, int(data.get("cursor", len(versions) - 1))))
    for idx in range(cursor, -1, -1):
        v = versions[idx]
        v_op = str(v.get("operation_id") or (v.get("details") or {}).get("operation_id") or "").strip()
        if v_op == clean_op:
            return v
    return None


def is_operation_undone(ctx: dict[str, Any], op_id: str) -> bool:
    """Return True if `op_id` exists only on the undone redo tail (`idx > cursor`)."""
    clean_op = str(op_id or "").strip()
    if not clean_op:
        return False
    data = _load_history(ctx)
    versions: list[dict[str, Any]] = data.get("versions") or []
    if not versions:
        return False
    cursor = max(0, min(len(versions) - 1, int(data.get("cursor", len(versions) - 1))))
    if find_active_operation_version(ctx, clean_op) is not None:
        return False
    for idx in range(cursor + 1, len(versions)):
        v = versions[idx]
        v_op = str(v.get("operation_id") or (v.get("details") or {}).get("operation_id") or "").strip()
        if v_op == clean_op:
            return True
    return False


def get_history_summary(ctx: dict[str, Any]) -> dict[str, Any]:
    """Return UI/API-friendly Undo/Redo flags and version list without copying images."""
    data = _load_history(ctx)
    versions: list[dict[str, Any]] = data.get("versions") or []
    cursor = int(data.get("cursor", -1))
    if versions:
        cursor = max(0, min(len(versions) - 1, cursor))
        cur_id = versions[cursor]["version_id"]
        last_op_id = versions[cursor].get("operation_id") or (versions[cursor].get("details") or {}).get("operation_id")
    else:
        cursor = -1
        cur_id = None
        last_op_id = None
    return {
        "can_undo": bool(versions and cursor > 0),
        "can_redo": bool(versions and cursor < len(versions) - 1),
        "version_cursor": cursor,
        "current_version_id": cur_id,
        "last_operation_id": last_op_id,
        "total_versions": len(versions),
        "versions": [
            {
                "version_id": v.get("version_id"),
                "seq": v.get("seq"),
                "action": v.get("action"),
                "label": v.get("label"),
                "created_at": v.get("created_at"),
                "sha256": v.get("sha256"),
                "operation_id": v.get("operation_id") or (v.get("details") or {}).get("operation_id"),
                "is_current": idx == cursor,
            }
            for idx, v in enumerate(versions)
        ],
    }


def _sync_inpaint_bases(ctx: dict[str, Any], snap_dir: Path, meta: dict[str, Any]) -> None:
    bdir = Path(ctx["backup_dir"])
    bdir.mkdir(parents=True, exist_ok=True)
    for existing in bdir.glob("_inpaint_base_*"):
        if existing.is_file():
            existing.unlink(missing_ok=True)
    ip_map = meta.get("inpaint_bases_map")
    ip_dir = snap_dir / "ip"
    if isinstance(ip_map, dict) and ip_dir.is_dir():
        for short_nm, orig_nm in ip_map.items():
            sf = ip_dir / short_nm
            if sf.is_file():
                _copy_atomic(sf, bdir / orig_nm)
    legacy_dir = snap_dir / "inpaint_bases"
    if legacy_dir.is_dir():
        for sf in legacy_dir.iterdir():
            if sf.is_file():
                _copy_atomic(sf, bdir / sf.name)


def restore_version_index(
    roots: dict[str, Path],
    ctx: dict[str, Any],
    target_index: int,
    *,
    qa_runner: Any | None = None,
    include_images: bool = True,
) -> dict[str, Any]:
    """Restore files and metadata to `versions[target_index]` cleanly."""
    data = _load_history(ctx)
    versions: list[dict[str, Any]] = data.get("versions") or []
    if not versions:
        raise FileNotFoundError("No version history recorded for this target yet")
    if target_index < 0 or target_index >= len(versions):
        raise ValueError(f"Version index {target_index} out of range (0..{len(versions) - 1})")

    entry = versions[target_index]
    snap_dir = _history_dir(ctx) / str(entry.get("dir") or "")
    mpath = snap_dir / "meta.json"
    if not mpath.is_file():
        mpath = snap_dir / "meta_snapshot.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Snapshot missing for version {entry.get('version_id')}")

    meta = json.loads(mpath.read_text(encoding="utf-8"))
    before_digest = compute_target_digest(ctx)
    ttype = ctx["target_type"]
    now = _now_iso()

    _sync_inpaint_bases(ctx, snap_dir, meta)

    if ttype in ("job_still", "ui_component"):
        img_p = Path(ctx["image_path"])
        _copy_atomic(snap_dir / meta["image_filename"], img_p)
        if ttype == "job_still":
            jdir = Path(ctx["root_dir"])
            rpath = jdir / "refinements.json"
            refs = json.loads(rpath.read_text(encoding="utf-8")) if rpath.is_file() else {"schema_version": 1, "items": {}}
            if meta.get("job_refinement_item") is not None:
                refs.setdefault("items", {})[ctx["item_id"]] = meta["job_refinement_item"]
            else:
                (refs.get("items") or {}).pop(ctx["item_id"], None)
            _write_json_atomic(rpath, refs)
            revp = jdir / "review.json"
            revs = json.loads(revp.read_text(encoding="utf-8")) if revp.is_file() else {"assets": {}}
            if meta.get("job_review_item") is not None:
                revs.setdefault("assets", {})[ctx["item_id"]] = meta["job_review_item"]
            else:
                (revs.get("assets") or {}).pop(ctx["item_id"], None)
            _write_json_atomic(revp, revs)
        else:
            kit = ctx["kit"]
            comp = next(c for c in kit["components"] if c["id"] == ctx["item_id"])
            cm = meta.get("comp_meta") or {}
            with Image.open(img_p) as im:
                comp["width"], comp["height"] = im.size
            for opt_k in ("refinement_ops", "pivot_x", "pivot_y"):
                if cm.get(opt_k) is not None:
                    comp[opt_k] = cm[opt_k]
                else:
                    comp.pop(opt_k, None)
            _restore_review_fields(comp, cm)

    elif ttype == "world_component":
        img_p = Path(ctx["image_path"])
        kdir = Path(ctx["root_dir"])
        _copy_atomic(snap_dir / meta["image_filename"], img_p)
        td_map = meta.get("world_derived_map")
        td = snap_dir / "td"
        if isinstance(td_map, dict) and td.is_dir():
            for short_d, rel in td_map.items():
                src = td / short_d
                if src.is_file():
                    _copy_atomic(src, kdir / rel)
        else:
            td_old = snap_dir / "tiles_derived"
            if td_old.is_dir():
                for rel in meta.get("world_derived_files", []):
                    src = td_old / Path(rel).name
                    if src.is_file():
                        _copy_atomic(src, kdir / rel)
        kit = ctx["kit"]
        comp = next(c for c in kit["components"] if c["id"] == ctx["item_id"])
        cm = meta.get("comp_meta") or {}
        with Image.open(img_p) as im:
            comp["width"], comp["height"] = im.size
        for opt_k in ("refinement_ops", "pivot_x", "pivot_y"):
            if cm.get(opt_k) is not None:
                comp[opt_k] = cm[opt_k]
            else:
                comp.pop(opt_k, None)
        _restore_review_fields(comp, cm)

    elif ttype == "directional_direction":
        img_p = Path(ctx["image_path"])
        kdir = Path(ctx["root_dir"])
        kit = ctx["kit"]
        _copy_atomic(snap_dir / meta["image_filename"], img_p)
        ts_rel = str(kit.get("turnaround_sheet_file") or "assets/turnaround_sheet.png")
        if meta.get("turnaround_filename") and (snap_dir / meta["turnaround_filename"]).is_file():
            _copy_atomic(snap_dir / meta["turnaround_filename"], kdir / ts_rel)
        drec = next(d for d in kit["directions"] if d["direction"] == ctx["item_id"])
        dm = meta.get("dir_meta") or {}
        with Image.open(img_p) as im:
            drec["width"], drec["height"] = im.size
        if dm.get("refinement_ops") is not None:
            drec["refinement_ops"] = dm["refinement_ops"]
        else:
            drec.pop("refinement_ops", None)
        _restore_review_fields(kit, meta.get("kit_review") or {})

    elif ttype == "job_animation":
        try:
            from studio_runtime import refinement as _ref_mod  # noqa: PLC0415
        except ImportError:
            import refinement as _ref_mod  # type: ignore[no-redef]

        for key in ("sheet_path", "anim_json_path", "gif_path", "board_path"):
            nm = meta.get(f"{key}_name")
            if nm and (snap_dir / nm).is_file():
                _copy_atomic(snap_dir / nm, Path(ctx[key]))
        jdir = Path(ctx["root_dir"])
        anim_stem = _anim_stem_from_ctx(ctx)
        frames_subdir = jdir / f"{anim_stem}_frames"
        jf_map = meta.get("job_frames_map")
        aj_p = Path(ctx["anim_json_path"])
        if isinstance(jf_map, dict) and (snap_dir / "fr").is_dir() and (jf_map or meta.get("has_frames_dir")):
            frames_subdir.mkdir(parents=True, exist_ok=True)
            for stale in frames_subdir.glob("frame_*.png"):
                stale.unlink(missing_ok=True)
            for short_f, rel in jf_map.items():
                src_f = snap_dir / "fr" / short_f
                if src_f.is_file():
                    _copy_atomic(src_f, jdir / rel)
        elif frames_subdir.is_dir() and Path(ctx["sheet_path"]).is_file():
            restored_frames, _ = _ref_mod._extract_job_anim_frames(
                Path(ctx["sheet_path"]),
                aj_p if aj_p.is_file() else None,
            )
            for stale in frames_subdir.glob("frame_*.png"):
                stale.unlink(missing_ok=True)
            for idx_rf, rf_im in enumerate(restored_frames):
                _ref_mod._save_png_atomic(rf_im, frames_subdir / f"frame_{idx_rf:03d}.png")

        bd_nm = meta.get("board_path_name")
        if ctx.get("board_path") and not (bd_nm and (snap_dir / bd_nm).is_file()) and Path(ctx["sheet_path"]).is_file():
            restored_frames_bd, _ = _ref_mod._extract_job_anim_frames(
                Path(ctx["sheet_path"]),
                aj_p if aj_p.is_file() else None,
            )
            if restored_frames_bd:
                _ref_mod._save_png_atomic(_ref_mod._build_frames_board(restored_frames_bd), Path(ctx["board_path"]))

        _ref_mod._invalidate_stale_anim_review_media(jdir, anim_stem)

        rpath = jdir / "refinements.json"
        refs = json.loads(rpath.read_text(encoding="utf-8")) if rpath.is_file() else {"schema_version": 1, "items": {}}
        if meta.get("job_refinement_item") is not None:
            refs.setdefault("items", {})[ctx["item_id"]] = meta["job_refinement_item"]
        else:
            (refs.get("items") or {}).pop(ctx["item_id"], None)
        _write_json_atomic(rpath, refs)
        revp = jdir / "review.json"
        revs = json.loads(revp.read_text(encoding="utf-8")) if revp.is_file() else {"assets": {}}
        if meta.get("job_review_item") is not None:
            revs.setdefault("assets", {})[ctx["item_id"]] = meta["job_review_item"]
        else:
            (revs.get("assets") or {}).pop(ctx["item_id"], None)
        _write_json_atomic(revp, revs)

    elif ttype == "directional_clip":
        kit = ctx["kit"]
        for key in ("sheet_path", "anim_json_path", "gif_path"):
            nm = meta.get(f"{key}_name")
            if nm and (snap_dir / nm).is_file():
                _copy_atomic(snap_dir / nm, Path(ctx[key]))
        crec = next(c for c in kit["clips"] if c["clip_name"] == ctx["item_id"])
        cm = meta.get("clip_meta") or {}
        for k in ("frame_count", "cell_width", "cell_height", "fps", "loop"):
            if cm.get(k) is not None:
                crec[k] = cm[k]
        if cm.get("refinement_ops") is not None:
            crec["refinement_ops"] = cm["refinement_ops"]
        else:
            crec.pop("refinement_ops", None)
        _restore_review_fields(kit, meta.get("kit_review") or {})

    else:
        # vfx_kit
        kdir = Path(ctx["root_dir"])
        kit = ctx["kit"]
        vm = meta.get("vfx_meta") or {}
        frames_dir = kdir / "assets" / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for stale in frames_dir.glob("frame_*.png"):
            stale.unlink(missing_ok=True)
        vf_map = meta.get("vfx_frames_map")
        if isinstance(vf_map, dict) and (snap_dir / "fr").is_dir():
            for short_f, rel in vf_map.items():
                src = snap_dir / "fr" / short_f
                if src.is_file():
                    _copy_atomic(src, kdir / rel)
        else:
            for rel in vm.get("frame_files", []):
                src = snap_dir / "frames" / Path(rel).name
                if src.is_file():
                    _copy_atomic(src, kdir / rel)
        ve_map = meta.get("vfx_extras_map")
        if isinstance(ve_map, dict):
            for short_ex, rel in ve_map.items():
                src = snap_dir / short_ex
                if src.is_file():
                    _copy_atomic(src, kdir / rel)
        else:
            for key in ("sheet_file", "gif_file"):
                rel = kit.get(key)
                if rel and (snap_dir / Path(rel).name).is_file():
                    _copy_atomic(snap_dir / Path(rel).name, kdir / rel)
        for k in ("frame_count", "frame_size", "cols", "rows", "fps", "loop", "frame_files"):
            if vm.get(k) is not None:
                kit[k] = vm[k]
        for opt_k in ("refinement_ops", "pivot_x", "pivot_y"):
            if vm.get(opt_k) is not None:
                kit[opt_k] = vm[opt_k]
            else:
                kit.pop(opt_k, None)
        _restore_review_fields(kit, vm)

    restored_approved = False
    if ttype in ("job_still", "job_animation"):
        restored_approved = str((meta.get("job_review_item") or {}).get("state") or "").lower() == "approved"
    elif ttype in ("ui_component", "world_component"):
        restored_approved = str((meta.get("comp_meta") or {}).get("review_state") or "").lower() == "approved"
    elif ttype in ("directional_direction", "directional_clip"):
        restored_approved = str((meta.get("kit_review") or {}).get("review_state") or "").lower() == "approved"
    elif ttype == "vfx_kit":
        restored_approved = str((meta.get("vfx_meta") or {}).get("review_state") or "").lower() == "approved"

    after_digest = compute_target_digest(ctx)
    approval_reset = False
    if after_digest != before_digest and not restored_approved:
        reset_target_approval(ctx, f"version_restore:{entry.get('version_id')}", now)
        approval_reset = True

    # Persist kit manifests & re-run QA after approval status finalization
    if ttype in ("job_still", "job_animation"):
        if qa_runner:
            qa_runner(ctx["root_dir"])
    elif ttype == "world_component":
        kdir = Path(ctx["root_dir"])
        ctx["kit"]["updated_at"] = now
        world_kit.run_world_kit_qa(kdir, ctx["kit"])
        world_kit.save_world_kit_raw(roots["worlds_root"], ctx["kit"])
        world_kit.write_world_manifest(kdir, ctx["kit"])
    elif ttype == "ui_component":
        kdir = Path(ctx["root_dir"])
        ctx["kit"]["updated_at"] = now
        ui_kit.run_ui_kit_qa(kdir, ctx["kit"])
        ui_kit.save_ui_kit_raw(roots["ui_kits_root"], ctx["kit"])
        ui_kit.write_kit_manifest(kdir, ctx["kit"])
    elif ttype in ("directional_direction", "directional_clip"):
        kdir = Path(ctx["root_dir"])
        ctx["kit"]["updated_at"] = now
        directional_character.run_directional_character_qa(kdir, ctx["kit"])
        directional_character.save_directional_kit_raw(roots["dir_kits_root"], ctx["kit"])
        directional_character.write_directional_manifest(kdir, ctx["kit"])
    else:
        kdir = Path(ctx["root_dir"])
        ctx["kit"]["updated_at"] = now
        vfx_kit.run_vfx_kit_qa(kdir, ctx["kit"])
        vfx_kit.save_vfx_kit_raw(roots["vfx_root"], ctx["kit"])
        vfx_kit.write_vfx_manifest(kdir, ctx["kit"])

    data["cursor"] = target_index
    _write_json_atomic(_history_file(ctx), data)

    try:
        from studio_runtime import refinement  # noqa: PLC0415
    except ImportError:
        import refinement  # type: ignore[no-redef]

    bdir = Path(ctx["backup_dir"])
    flag_p = bdir / "_reverted.flag"
    if str(entry.get("action") or "").lower() == "revert":
        bdir.mkdir(parents=True, exist_ok=True)
        flag_p.write_text("1", encoding="utf-8")
    else:
        flag_p.unlink(missing_ok=True)
    refinement._invalidate_stale_materials(ctx)

    info = refinement.inspect_target(
        roots,
        {
            "target_type": ctx["target_type"],
            "source_id": ctx["source_id"],
            "item_id": ctx["item_id"],
        },
        include_images=include_images,
    )
    info["restored_version_id"] = entry.get("version_id")
    info["approval_reset"] = approval_reset
    return info


def list_versions(roots: dict[str, Path], target: dict[str, Any]) -> dict[str, Any]:
    try:
        from studio_runtime import refinement  # noqa: PLC0415
    except ImportError:
        import refinement  # type: ignore[no-redef]

    ctx = refinement._resolve_target_context(roots, target)
    summary = get_history_summary(ctx)
    return {
        "ok": True,
        "target_type": ctx["target_type"],
        "source_id": ctx["source_id"],
        "item_id": ctx["item_id"],
        **summary,
    }


def undo_target(
    roots: dict[str, Path],
    target: dict[str, Any],
    *,
    qa_runner: Any | None = None,
    include_images: bool = True,
) -> dict[str, Any]:
    try:
        from studio_runtime import refinement  # noqa: PLC0415
    except ImportError:
        import refinement  # type: ignore[no-redef]

    ctx = refinement._resolve_target_context(roots, target)
    data = _load_history(ctx)
    versions = data.get("versions") or []
    cursor = int(data.get("cursor", -1))
    if not versions or cursor <= 0:
        info = refinement.inspect_target(roots, target, include_images=include_images)
        info["undone"] = False
        return info
    info = restore_version_index(roots, ctx, cursor - 1, qa_runner=qa_runner, include_images=include_images)
    info["undone"] = True
    return info


def redo_target(
    roots: dict[str, Path],
    target: dict[str, Any],
    *,
    qa_runner: Any | None = None,
    include_images: bool = True,
) -> dict[str, Any]:
    try:
        from studio_runtime import refinement  # noqa: PLC0415
    except ImportError:
        import refinement  # type: ignore[no-redef]

    ctx = refinement._resolve_target_context(roots, target)
    data = _load_history(ctx)
    versions = data.get("versions") or []
    cursor = int(data.get("cursor", -1))
    if not versions or cursor >= len(versions) - 1:
        info = refinement.inspect_target(roots, target, include_images=include_images)
        info["redone"] = False
        return info
    info = restore_version_index(roots, ctx, cursor + 1, qa_runner=qa_runner, include_images=include_images)
    info["redone"] = True
    return info


def restore_version(
    roots: dict[str, Path],
    target: dict[str, Any],
    version_id: str,
    *,
    qa_runner: Any | None = None,
    include_images: bool = True,
) -> dict[str, Any]:
    try:
        from studio_runtime import refinement  # noqa: PLC0415
    except ImportError:
        import refinement  # type: ignore[no-redef]

    ctx = refinement._resolve_target_context(roots, target)
    data = _load_history(ctx)
    versions = data.get("versions") or []
    vid = str(version_id or "").strip()
    idx = next((i for i, v in enumerate(versions) if v.get("version_id") == vid), None)
    if idx is None:
        raise FileNotFoundError(f"Unknown version_id {vid!r} for target")
    info = restore_version_index(roots, ctx, idx, qa_runner=qa_runner, include_images=include_images)
    info["restored"] = True
    return info
