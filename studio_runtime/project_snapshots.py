"""Slice 17 — Project-wide Snapshot Backup, Checksum Verification & Version Recovery."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any
import zipfile

try:
    from studio_runtime import export_formats, projects, resource_locks
except ImportError:
    import export_formats  # type: ignore[no-redef]
    import projects  # type: ignore[no-redef]
    import resource_locks  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_STREAM_CHUNK_BYTES = 64 * 1024
MAX_SNAPSHOT_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB zip-bomb guard


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    resource_locks.atomic_write_json(path, data)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file_stream(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _sha256_zip_entry_stream(zf: zipfile.ZipFile, arc_rel: str, *, remaining_budget: int) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with zf.open(arc_rel, "r") as fh:
        while True:
            chunk = fh.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > remaining_budget:
                raise ValueError(f"Snapshot exceeds maximum uncompressed safety limit while reading {arc_rel}")
            h.update(chunk)
    return h.hexdigest(), total


def _safe_snapshot_dir(snapshots_root: Path, project_id: str, snapshot_id: str) -> Path:
    pid = projects.validate_safe_id(project_id, "project_id")
    sid = projects.validate_safe_id(snapshot_id, "snapshot_id")
    pbase = (snapshots_root.resolve() / pid).resolve()
    pbase.relative_to(snapshots_root.resolve())
    target = (pbase / sid).resolve()
    target.relative_to(pbase)
    if target == pbase:
        raise ValueError("Invalid snapshot path")
    return target


def _collect_project_files(roots: dict[str, Path], proj: dict[str, Any], *, include_assets: bool = False) -> list[tuple[str, Path]]:
    """Collect relative archive paths -> physical paths belonging to a project workspace safely."""
    pid = str(proj["id"])
    collected: list[tuple[str, Path]] = []
    seen_arc: set[str] = set()

    def _add_file(arc_rel: str, src: Path) -> None:
        clean = arc_rel.replace("\\", "/").lstrip("/")
        if not clean or ".." in clean.split("/") or clean in seen_arc or not src.is_file():
            return
        seen_arc.add(clean)
        collected.append((clean, src))

    p_root = roots.get("projects_root")
    if p_root:
        pdir = projects.safe_project_dir(p_root, pid)
        _add_file(f"projects/{pid}/project.json", pdir / "project.json")
        for ref_dir_name in ("style_refs", "style_references"):
            ref_dir = pdir / ref_dir_name
            if ref_dir.is_dir():
                for fp in sorted(ref_dir.glob("*")):
                    if fp.is_file():
                        _add_file(f"projects/{pid}/{ref_dir_name}/{fp.name}", fp)

    link_specs = (
        ("chars_root", "linked_characters", "characters", "identity.json"),
        ("ui_layouts_root", "linked_ui_layouts", "ui_layouts", "layout.json"),
        ("ui_kits_root", "linked_ui_kits", "ui_kits", "ui_kit.json"),
        ("worlds_root", "linked_world_kits", "world_kits", "world_kit.json"),
        ("vfx_root", "linked_vfx_kits", "vfx_kits", "vfx_kit.json"),
        ("dir_kits_root", "linked_directional_kits", "directional_characters", "directional_kit.json"),
        ("mod_chars_root", "linked_modular_characters", "modular_characters", "modular_character.json"),
        ("scenes_root", "linked_scenes", "scenes", "scene.json"),
        ("jobs_root", "linked_jobs", "studio_jobs", "manifest.json"),
    )
    for root_key, list_key, arc_top, manifest_name in link_specs:
        base = roots.get(root_key)
        if not base or not base.is_dir():
            continue
        for item_id in proj.get(list_key) or []:
            try:
                safe_item = projects.validate_safe_id(item_id, list_key)
            except ValueError:
                continue
            idir = (base / safe_item).resolve()
            try:
                idir.relative_to(base.resolve())
            except ValueError:
                continue
            if not idir.is_dir():
                continue
            _add_file(f"{arc_top}/{safe_item}/{manifest_name}", idir / manifest_name)
            for extra in ("refinements.json", "qa_report.json", "review.json", "preview.png", "hero.png"):
                if (idir / extra).is_file():
                    _add_file(f"{arc_top}/{safe_item}/{extra}", idir / extra)
            if include_assets:
                for fp in sorted(idir.rglob("*")):
                    if fp.is_file():
                        rel_inside = fp.relative_to(idir).as_posix()
                        _add_file(f"{arc_top}/{safe_item}/{rel_inside}", fp)

    for root_key, arc_top, manifest_name, extra_cfg in (
        ("audio_kits_root", "audio_kits", "audio_kit.json", None),
        ("voice_identities_root", "voice_identities", "voice_identity.json", "reference.wav"),
    ):
        base = roots.get(root_key)
        if not base or not base.is_dir():
            continue
        for idir in sorted(base.iterdir(), key=lambda p: p.name):
            if not idir.is_dir():
                continue
            mf = idir / manifest_name
            if not mf.is_file():
                continue
            try:
                meta = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(meta, dict) or str(meta.get("project_id") or "") != pid:
                continue
            item_slug = idir.name
            _add_file(f"{arc_top}/{item_slug}/{manifest_name}", mf)
            if extra_cfg and (idir / extra_cfg).is_file():
                _add_file(f"{arc_top}/{item_slug}/{extra_cfg}", idir / extra_cfg)
            if include_assets:
                for fp in sorted(idir.rglob("*")):
                    if fp.is_file():
                        rel_inside = fp.relative_to(idir).as_posix()
                        _add_file(f"{arc_top}/{item_slug}/{rel_inside}", fp)

    return collected


def create_project_snapshot(
    roots: dict[str, Path],
    snapshots_root: Path,
    project_id: str,
    *,
    label: str = "",
    include_assets: bool = False,
) -> dict[str, Any]:
    """Create a cryptographic SHA-256 verified ZIP snapshot of a project workspace and linked configs."""
    p_root = roots.get("projects_root")
    if p_root is None:
        raise ValueError("projects_root is required")
    proj = projects.get_project(p_root, project_id)
    if proj is None:
        raise FileNotFoundError(f"Unknown project: {project_id}")

    pid = str(proj["id"])
    with resource_locks.resource_lock(f"project:{pid}"):
        ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        slug = projects.sanitize_project_slug(label or "snapshot", "snapshot")[:24]
        base_sid = f"{ts}_{slug}"
        sid = base_sid
        n = 2
        while (snapshots_root / pid / sid).exists():
            sid = f"{base_sid}_{n}"
            n += 1

        sdir = _safe_snapshot_dir(snapshots_root, pid, sid)
        sdir.mkdir(parents=True, exist_ok=True)
        zip_path = sdir / "backup.zip"
        tmp_zip = resource_locks.unique_tmp_path(zip_path, ".tmp.zip")

        files = _collect_project_files(roots, proj, include_assets=bool(include_assets))
        checksums: dict[str, str] = {}
        total_bytes = 0
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for arc_rel, src_p in files:
                    digest, fsize = _sha256_file_stream(src_p)
                    checksums[arc_rel] = digest
                    total_bytes += fsize
                    zf.write(src_p, arcname=arc_rel, compress_type=export_formats.zip_compression_for(arc_rel))
            os.replace(tmp_zip, zip_path)
        except Exception:
            tmp_zip.unlink(missing_ok=True)
            raise

        manifest = {
            "schema_version": 1,
            "snapshot_id": sid,
            "project_id": pid,
            "project_name": proj["name"],
            "label": str(label or f"Snapshot {ts}").strip(),
            "include_assets": bool(include_assets),
            "file_count": len(checksums),
            "uncompressed_bytes": total_bytes,
            "zip_size_bytes": zip_path.stat().st_size,
            "checksums": checksums,
            "created_at": _now_iso(),
        }
        _write_json_atomic(sdir / "snapshot_manifest.json", manifest)
        return {"ok": True, "snapshot": manifest}


def list_project_snapshots(snapshots_root: Path, project_id: str) -> list[dict[str, Any]]:
    pid = projects.validate_safe_id(project_id, "project_id")
    pdir = (snapshots_root.resolve() / pid).resolve()
    pdir.relative_to(snapshots_root.resolve())
    if not pdir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sdir in pdir.iterdir():
        mf = sdir / "snapshot_manifest.json"
        if not sdir.is_dir() or not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out.append(data)
        except Exception:
            continue
    out.sort(key=lambda x: (str(x.get("created_at") or ""), str(x.get("snapshot_id") or "")), reverse=True)
    return out


def _resolve_restore_dest(roots: dict[str, Path], arc_rel: str) -> Path | None:
    clean = arc_rel.replace("\\", "/").lstrip("/")
    if not clean or ".." in clean.split("/"):
        raise ValueError(f"Unsafe archive entry path: {arc_rel!r}")
    parts = clean.split("/", 1)
    if len(parts) != 2:
        raise ValueError(f"Malformed archive entry: {arc_rel!r}")
    top, tail = parts
    top_to_root = {
        "projects": "projects_root",
        "characters": "chars_root",
        "ui_layouts": "ui_layouts_root",
        "ui_kits": "ui_kits_root",
        "world_kits": "worlds_root",
        "vfx_kits": "vfx_root",
        "directional_characters": "dir_kits_root",
        "modular_characters": "mod_chars_root",
        "scenes": "scenes_root",
        "studio_jobs": "jobs_root",
        "audio_kits": "audio_kits_root",
        "voice_identities": "voice_identities_root",
    }
    rkey = top_to_root.get(top)
    if not rkey or rkey not in roots or roots[rkey] is None:
        return None
    base = roots[rkey].resolve()
    target = (base / tail).resolve()
    target.relative_to(base)
    return target


def restore_project_snapshot(
    roots: dict[str, Path],
    snapshots_root: Path,
    project_id: str,
    snapshot_id: str,
    *,
    create_pre_restore_backup: bool = True,
) -> dict[str, Any]:
    """Verify every SHA-256 entry in a snapshot backup, take a safety snapshot, and restore atomically."""
    safe_pid = projects.validate_safe_id(project_id, "project_id")
    with resource_locks.resource_lock(f"project:{safe_pid}"):
        sdir = _safe_snapshot_dir(snapshots_root, safe_pid, snapshot_id)
        mf = sdir / "snapshot_manifest.json"
        zp = sdir / "backup.zip"
        if not mf.is_file() or not zp.is_file():
            raise FileNotFoundError(f"Snapshot not found: {project_id}/{snapshot_id}")

        manifest = json.loads(mf.read_text(encoding="utf-8"))
        checksums: dict[str, str] = dict(manifest.get("checksums") or {})
        if not checksums:
            raise ValueError("Snapshot contains no checksum entries")

        # 1. Stream-verify full ZIP + every recorded SHA-256 BEFORE altering anything on disk (zero full-ZIP RAM buffering)
        restore_plan: list[tuple[str, Path]] = []
        total_verified_bytes = 0
        with zipfile.ZipFile(zp, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"Corrupted snapshot ZIP entry: {bad}")
            names = set(zf.namelist())
            for arc_rel, expected_sha in checksums.items():
                if arc_rel not in names:
                    raise ValueError(f"Missing archived file in snapshot: {arc_rel}")
                remaining = MAX_SNAPSHOT_UNCOMPRESSED_BYTES - total_verified_bytes
                got_sha, entry_bytes = _sha256_zip_entry_stream(zf, arc_rel, remaining_budget=remaining)
                total_verified_bytes += entry_bytes
                if got_sha != expected_sha:
                    raise ValueError(f"Checksum mismatch for {arc_rel}")
                dest = _resolve_restore_dest(roots, arc_rel)
                if dest is not None:
                    restore_plan.append((arc_rel, dest))

        # 2. Automatic safety snapshot preserving binary assets when restoring an asset-bearing snapshot
        pre_backup_id: str | None = None
        p_root = roots.get("projects_root")
        snapshot_has_assets = bool(manifest.get("include_assets", False))
        if create_pre_restore_backup and p_root and projects.get_project(p_root, safe_pid) is not None:
            pre_res = create_project_snapshot(
                roots,
                snapshots_root,
                safe_pid,
                label=f"pre_restore_{snapshot_id[:16]}",
                include_assets=snapshot_has_assets,
            )
            pre_backup_id = pre_res["snapshot"]["snapshot_id"]

        # 3. Stream-extract each verified entry to a unique sibling temp file with fsync + atomic replace
        restored_count = 0
        with zipfile.ZipFile(zp, "r") as zf:
            for arc_rel, dest in restore_plan:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = resource_locks.unique_tmp_path(dest, ".restore.tmp")
                try:
                    with zf.open(arc_rel, "r") as src_fh, open(tmp, "wb") as out_fh:
                        shutil.copyfileobj(src_fh, out_fh, length=_STREAM_CHUNK_BYTES)
                        out_fh.flush()
                        os.fsync(out_fh.fileno())
                    os.replace(tmp, dest)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
                restored_count += 1

        # 4. Prune orphan files in the restored project workspace created after the snapshot
        if p_root is not None:
            pdir = projects.safe_project_dir(p_root, safe_pid)
            expected_proj_files = {
                k for k in checksums
                if k.startswith(f"projects/{safe_pid}/")
            }
            if pdir.is_dir():
                for fp in list(pdir.rglob("*")):
                    if not fp.is_file():
                        continue
                    rel_p = fp.relative_to(pdir).as_posix()
                    if rel_p == "snapshots" or rel_p.startswith("snapshots/"):
                        continue
                    arc_key = f"projects/{safe_pid}/{rel_p}"
                    if arc_key not in expected_proj_files:
                        fp.unlink(missing_ok=True)

        return {
            "ok": True,
            "project_id": safe_pid,
            "restored_snapshot_id": snapshot_id,
            "pre_restore_snapshot_id": pre_backup_id,
            "pre_restore_include_assets": snapshot_has_assets if pre_backup_id else False,
            "files_restored": restored_count,
            "verified_checksums": len(checksums),
        }


def delete_project_snapshot(snapshots_root: Path, project_id: str, snapshot_id: str) -> bool:
    sdir = _safe_snapshot_dir(snapshots_root, project_id, snapshot_id)
    if not sdir.exists():
        return False
    shutil.rmtree(sdir)
    return True
