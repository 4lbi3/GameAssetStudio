"""Persistent workspace project management for GameAssetStudio."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

try:
    from studio_runtime import resource_locks as _resource_locks
    from studio_runtime import style_guide as _style_guide
except ImportError:
    import resource_locks as _resource_locks  # type: ignore[no-redef]
    import style_guide as _style_guide  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
ALLOWED_REF_ROLES = ("style", "character", "environment", "ui")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$")

ALLOWED_ENGINES = ("godot4", "unity", "generic")
ALLOWED_PERSPECTIVES = ("2d_side", "top_down", "isometric", "ui_hud")
MIN_RESOLUTION = 64
MAX_RESOLUTION = 1024


def _get_project_lock(project_id: str) -> threading.RLock:
    key = str(project_id or "").strip()
    return _resource_locks.get_resource_lock(f"project:{key}")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def validate_safe_id(raw: str, field_name: str = "project_id") -> str:
    """Validate an identifier strictly against path traversal and separators."""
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


def sanitize_project_slug(name: str, fallback: str = "project") -> str:
    """Derive a clean lowercase filesystem-safe project slug from a display name."""
    cleaned = SAFE_NAME_RE.sub("_", str(name or "").strip().lower()).strip("_-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:64]


def safe_project_dir(projects_root: Path, project_id: str) -> Path:
    """Resolve and containment-check a project directory under projects_root."""
    pid = validate_safe_id(project_id, "project_id")
    root = projects_root.resolve()
    target = (root / pid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid project directory path")
    return target


def safe_project_file(projects_root: Path, project_id: str) -> Path:
    """Resolve project.json inside a validated project directory."""
    return safe_project_dir(projects_root, project_id) / "project.json"


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    _resource_locks.atomic_write_json(path, data)


def normalize_engine(val: Any) -> str:
    raw = str(val or "godot4").strip().lower()
    if raw not in ALLOWED_ENGINES:
        raise ValueError(f"Unsupported target_engine {val!r}; allowed: {ALLOWED_ENGINES}")
    return raw


def normalize_perspective(val: Any) -> str:
    raw = str(val or "2d_side").strip().lower()
    if raw not in ALLOWED_PERSPECTIVES:
        raise ValueError(f"Unsupported perspective {val!r}; allowed: {ALLOWED_PERSPECTIVES}")
    return raw


def normalize_resolution(val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError("default_resolution must be an integer between 64 and 1024")
    if val is None or val == "":
        return 512
    try:
        res = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid default_resolution {val!r}") from exc
    if res < MIN_RESOLUTION or res > MAX_RESOLUTION:
        raise ValueError(
            f"default_resolution {res} out of bounds ({MIN_RESOLUTION}..{MAX_RESOLUTION})"
        )
    return res


def normalize_palette(val: Any) -> list[str]:
    if val is None or val == "":
        return []
    if isinstance(val, str):
        items = [part.strip() for part in val.split(",") if part.strip()]
    elif isinstance(val, (list, tuple)):
        items = [str(part).strip() for part in val if str(part).strip()]
    else:
        raise ValueError("palette must be a list of hex color strings or comma-separated string")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not HEX_COLOR_RE.match(item):
            raise ValueError(f"Invalid hex palette color: {item!r}")
        up = item.upper()
        if up not in seen:
            seen.add(up)
            out.append(up)
    return out


def _normalize_id_list(val: Any, field_name: str) -> list[str]:
    if val is None:
        return []
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of identifiers")
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        cleaned = validate_safe_id(str(item), field_name)
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _normalize_tags(val: Any) -> list[str]:
    if val is None or val == "":
        return []
    if isinstance(val, str):
        items = [part.strip() for part in val.split(",") if part.strip()]
    elif isinstance(val, (list, tuple)):
        items = [str(part).strip() for part in val if str(part).strip()]
    else:
        raise ValueError("tags must be a list of strings")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _ref_key(entry: dict[str, Any]) -> tuple[str, ...]:
    return (
        str(entry.get("job_id") or ""),
        str(entry.get("filename") or ""),
        str(entry.get("character_id") or ""),
        str(entry.get("custom_file") or ""),
        str(entry.get("world_kit_id") or ""),
        str(entry.get("component_id") or ""),
        str(entry.get("directional_kit_id") or ""),
        str(entry.get("direction") or ""),
        str(entry.get("ui_kit_id") or ""),
        str(entry.get("vfx_kit_id") or ""),
    )


def _normalize_reference_entry(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError("Each reference must be an object")
    job_id = str(entry.get("job_id") or entry.get("jobId") or "").strip()
    filename = str(entry.get("filename") or "").strip()
    character_id = str(entry.get("character_id") or entry.get("characterId") or "").strip()
    custom_file = str(entry.get("custom_file") or entry.get("customFile") or "").strip()
    world_kit_id = str(entry.get("world_kit_id") or entry.get("worldKitId") or "").strip()
    component_id = str(entry.get("component_id") or entry.get("componentId") or "").strip()
    directional_kit_id = str(entry.get("directional_kit_id") or entry.get("directionalKitId") or "").strip()
    direction = str(entry.get("direction") or "").strip().lower()
    ui_kit_id = str(entry.get("ui_kit_id") or entry.get("uiKitId") or "").strip()
    vfx_kit_id = str(entry.get("vfx_kit_id") or entry.get("vfxKitId") or "").strip()
    label = str(entry.get("label") or "").strip()
    role = str(entry.get("role") or "style").strip().lower()
    if role not in ALLOWED_REF_ROLES:
        role = "style"

    if job_id:
        job_id = validate_safe_id(job_id, "reference.job_id")
    if filename:
        filename = validate_safe_id(filename, "reference.filename")
    if character_id:
        character_id = validate_safe_id(character_id, "reference.character_id")
    if custom_file:
        custom_file = validate_safe_id(custom_file, "reference.custom_file")
    if world_kit_id:
        world_kit_id = validate_safe_id(world_kit_id, "reference.world_kit_id")
    if component_id:
        component_id = validate_safe_id(component_id, "reference.component_id")
    if directional_kit_id:
        directional_kit_id = validate_safe_id(directional_kit_id, "reference.directional_kit_id")
    if ui_kit_id:
        ui_kit_id = validate_safe_id(ui_kit_id, "reference.ui_kit_id")
    if vfx_kit_id:
        vfx_kit_id = validate_safe_id(vfx_kit_id, "reference.vfx_kit_id")

    if (job_id and not filename) or (filename and not job_id):
        raise ValueError("Reference asset requires both job_id and filename")
    if not any([
        (job_id and filename),
        character_id,
        custom_file,
        world_kit_id,
        directional_kit_id,
        ui_kit_id,
        vfx_kit_id,
    ]):
        raise ValueError(
            "Reference requires (job_id and filename), character_id, custom_file, world_kit_id, directional_kit_id, ui_kit_id, or vfx_kit_id"
        )

    out: dict[str, Any] = {
        "job_id": job_id,
        "filename": filename,
        "character_id": character_id,
        "role": role,
        "label": label or filename or character_id or custom_file or world_kit_id or directional_kit_id or ui_kit_id or vfx_kit_id,
        "added_at": str(entry.get("added_at") or _now_iso()),
    }
    if custom_file:
        out["custom_file"] = custom_file
    if world_kit_id:
        out["world_kit_id"] = world_kit_id
    if component_id:
        out["component_id"] = component_id
    if directional_kit_id:
        out["directional_kit_id"] = directional_kit_id
    if direction:
        out["direction"] = direction
    if ui_kit_id:
        out["ui_kit_id"] = ui_kit_id
    if vfx_kit_id:
        out["vfx_kit_id"] = vfx_kit_id
    return out


def _normalize_references(val: Any) -> list[dict[str, Any]]:
    if val is None:
        return []
    if not isinstance(val, (list, tuple)):
        raise ValueError("references must be a list")
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for item in val:
        norm = _normalize_reference_entry(item)
        key = _ref_key(norm)
        if key not in seen:
            seen.add(key)
            out.append(norm)
    return out


def _hydrate_project(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    out.setdefault("schema_version", 1)
    out.setdefault("description", "")
    out.setdefault("default_profile", "")
    out.setdefault("target_engine", "godot4")
    out.setdefault("perspective", "2d_side")
    out.setdefault("default_resolution", 512)
    out.setdefault("palette", [])
    out.setdefault("tags", [])
    out.setdefault("references", [])
    out.setdefault("linked_jobs", [])
    out.setdefault("linked_characters", [])
    out.setdefault("linked_ui_kits", [])
    out.setdefault("linked_world_kits", [])
    out.setdefault("linked_vfx_kits", [])
    out.setdefault("linked_scenes", [])
    out.setdefault("linked_directional_kits", [])
    out.setdefault("linked_modular_characters", [])
    out.setdefault("linked_ui_layouts", [])
    out.setdefault("ui_design_system", None)
    try:
        out["style_guide"] = _style_guide.normalize_style_guide(out.get("style_guide"))
    except Exception:
        out["style_guide"] = _style_guide.default_style_guide()
    out.setdefault("notes", "")
    out["job_count"] = len(out["linked_jobs"])
    out["character_count"] = len(out["linked_characters"])
    out["reference_count"] = len(out["references"])
    out["ui_kit_count"] = len(out["linked_ui_kits"])
    out["world_kit_count"] = len(out["linked_world_kits"])
    out["vfx_kit_count"] = len(out["linked_vfx_kits"])
    out["scene_count"] = len(out["linked_scenes"])
    out["directional_kit_count"] = len(out["linked_directional_kits"])
    out["modular_character_count"] = len(out["linked_modular_characters"])
    out["ui_layout_count"] = len(out["linked_ui_layouts"])
    return out


def _normalize_ui_design_system(val: Any) -> dict[str, Any] | None:
    if val is None:
        return None
    if not isinstance(val, dict):
        raise ValueError("ui_design_system must be an object or null")
    return dict(val)


def create_project(
    projects_root: Path,
    *,
    name: str,
    project_id: str | None = None,
    description: str = "",
    default_profile: str = "",
    target_engine: str = "godot4",
    perspective: str = "2d_side",
    default_resolution: int = 512,
    palette: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    references: list[dict[str, Any]] | None = None,
    linked_jobs: list[str] | None = None,
    linked_characters: list[str] | None = None,
    linked_ui_kits: list[str] | None = None,
    linked_world_kits: list[str] | None = None,
    linked_vfx_kits: list[str] | None = None,
    linked_scenes: list[str] | None = None,
    linked_directional_kits: list[str] | None = None,
    linked_modular_characters: list[str] | None = None,
    linked_ui_layouts: list[str] | None = None,
    ui_design_system: dict[str, Any] | None = None,
    style_guide: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Create and persist a new project workspace."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Project name is required")

    projects_root.mkdir(parents=True, exist_ok=True)
    with _resource_locks.resource_lock("project:__create__"):
        if project_id is not None:
            pid = validate_safe_id(project_id, "project_id")
            target_file = safe_project_file(projects_root, pid)
            if target_file.exists():
                raise FileExistsError(f"Project already exists: {pid}")
        else:
            base_slug = sanitize_project_slug(clean_name)
            pid = base_slug
            suffix = 2
            while safe_project_file(projects_root, pid).exists():
                pid = f"{base_slug}_{suffix}"
                suffix += 1
            target_file = safe_project_file(projects_root, pid)

        now = _now_iso()
        record = {
            "schema_version": 1,
            "id": pid,
            "name": clean_name,
            "description": str(description or "").strip(),
            "default_profile": str(default_profile or "").strip(),
            "target_engine": normalize_engine(target_engine),
            "perspective": normalize_perspective(perspective),
            "default_resolution": normalize_resolution(default_resolution),
            "palette": normalize_palette(palette),
            "tags": _normalize_tags(tags),
            "references": _normalize_references(references),
            "linked_jobs": _normalize_id_list(linked_jobs, "linked_jobs"),
            "linked_characters": _normalize_id_list(linked_characters, "linked_characters"),
            "linked_ui_kits": _normalize_id_list(linked_ui_kits, "linked_ui_kits"),
            "linked_world_kits": _normalize_id_list(linked_world_kits, "linked_world_kits"),
            "linked_vfx_kits": _normalize_id_list(linked_vfx_kits, "linked_vfx_kits"),
            "linked_scenes": _normalize_id_list(linked_scenes, "linked_scenes"),
            "linked_directional_kits": _normalize_id_list(
                linked_directional_kits, "linked_directional_kits"
            ),
            "linked_modular_characters": _normalize_id_list(
                linked_modular_characters, "linked_modular_characters"
            ),
            "linked_ui_layouts": _normalize_id_list(
                linked_ui_layouts, "linked_ui_layouts"
            ),
            "ui_design_system": _normalize_ui_design_system(ui_design_system),
            "style_guide": _style_guide.normalize_style_guide(style_guide),
            "notes": str(notes or "").strip(),
            "created_at": now,
            "updated_at": now,
        }
        with _get_project_lock(pid):
            _write_json_atomic(target_file, record)
        return _hydrate_project(record)


def get_project(projects_root: Path, project_id: str) -> dict[str, Any] | None:
    """Load one project record by ID, or return None if absent."""
    target_file = safe_project_file(projects_root, project_id)
    if not target_file.exists():
        return None
    data = json.loads(target_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or project_id)
    return _hydrate_project(data)


def list_projects(projects_root: Path) -> list[dict[str, Any]]:
    """Return all saved projects sorted newest-updated first."""
    if not projects_root.exists():
        return []
    out: list[dict[str, Any]] = []
    for pdir in projects_root.iterdir():
        if not pdir.is_dir():
            continue
        pfile = pdir / "project.json"
        if not pfile.exists():
            continue
        try:
            data = json.loads(pfile.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["id"] = str(data.get("id") or pdir.name)
                out.append(_hydrate_project(data))
        except Exception:
            continue
    out.sort(key=lambda item: (str(item.get("updated_at") or ""), str(item.get("id") or "")), reverse=True)
    return out


def update_project(projects_root: Path, project_id: str, **updates: Any) -> dict[str, Any]:
    """Partially update an existing project workspace atomically under a per-project lock."""
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")

        record = {
            k: v
            for k, v in existing.items()
            if k
            not in (
                "job_count",
                "character_count",
                "reference_count",
                "ui_kit_count",
                "world_kit_count",
                "vfx_kit_count",
                "scene_count",
                "directional_kit_count",
                "modular_character_count",
                "ui_layout_count",
            )
        }
        if "name" in updates and updates["name"] is not None:
            clean_name = str(updates["name"]).strip()
            if not clean_name:
                raise ValueError("Project name cannot be empty")
            record["name"] = clean_name
        if "description" in updates and updates["description"] is not None:
            record["description"] = str(updates["description"]).strip()
        if "default_profile" in updates and updates["default_profile"] is not None:
            record["default_profile"] = str(updates["default_profile"]).strip()
        if "target_engine" in updates and updates["target_engine"] is not None:
            record["target_engine"] = normalize_engine(updates["target_engine"])
        if "perspective" in updates and updates["perspective"] is not None:
            record["perspective"] = normalize_perspective(updates["perspective"])
        if "default_resolution" in updates and updates["default_resolution"] is not None:
            record["default_resolution"] = normalize_resolution(updates["default_resolution"])
        if "palette" in updates and updates["palette"] is not None:
            record["palette"] = normalize_palette(updates["palette"])
        if "tags" in updates and updates["tags"] is not None:
            record["tags"] = _normalize_tags(updates["tags"])
        if "references" in updates and updates["references"] is not None:
            record["references"] = _normalize_references(updates["references"])
        if "linked_jobs" in updates and updates["linked_jobs"] is not None:
            record["linked_jobs"] = _normalize_id_list(updates["linked_jobs"], "linked_jobs")
        if "linked_characters" in updates and updates["linked_characters"] is not None:
            record["linked_characters"] = _normalize_id_list(
                updates["linked_characters"], "linked_characters"
            )
        if "linked_ui_kits" in updates and updates["linked_ui_kits"] is not None:
            record["linked_ui_kits"] = _normalize_id_list(
                updates["linked_ui_kits"], "linked_ui_kits"
            )
        if "linked_world_kits" in updates and updates["linked_world_kits"] is not None:
            record["linked_world_kits"] = _normalize_id_list(
                updates["linked_world_kits"], "linked_world_kits"
            )
        if "linked_vfx_kits" in updates and updates["linked_vfx_kits"] is not None:
            record["linked_vfx_kits"] = _normalize_id_list(
                updates["linked_vfx_kits"], "linked_vfx_kits"
            )
        if "linked_scenes" in updates and updates["linked_scenes"] is not None:
            record["linked_scenes"] = _normalize_id_list(
                updates["linked_scenes"], "linked_scenes"
            )
        if (
            "linked_directional_kits" in updates
            and updates["linked_directional_kits"] is not None
        ):
            record["linked_directional_kits"] = _normalize_id_list(
                updates["linked_directional_kits"], "linked_directional_kits"
            )
        if (
            "linked_modular_characters" in updates
            and updates["linked_modular_characters"] is not None
        ):
            record["linked_modular_characters"] = _normalize_id_list(
                updates["linked_modular_characters"], "linked_modular_characters"
            )
        if (
            "linked_ui_layouts" in updates
            and updates["linked_ui_layouts"] is not None
        ):
            record["linked_ui_layouts"] = _normalize_id_list(
                updates["linked_ui_layouts"], "linked_ui_layouts"
            )
        if "ui_design_system" in updates:
            record["ui_design_system"] = _normalize_ui_design_system(updates["ui_design_system"])
        if "style_guide" in updates:
            incoming_sg = updates["style_guide"]
            if isinstance(incoming_sg, dict) and isinstance(record.get("style_guide"), dict):
                norm_in = dict(incoming_sg)
                if "style_lora" in norm_in or "styleLora" in norm_in:
                    val_l = norm_in.pop("style_lora", None)
                    if val_l is None:
                        val_l = norm_in.pop("styleLora", None)
                    else:
                        norm_in.pop("styleLora", None)
                    if val_l is not None and "lora_name" not in norm_in and "loraName" not in norm_in:
                        norm_in["lora_name"] = val_l
                if "style_lora_strength" in norm_in or "styleLoraStrength" in norm_in:
                    val_s = norm_in.pop("style_lora_strength", None)
                    if val_s is None:
                        val_s = norm_in.pop("styleLoraStrength", None)
                    else:
                        norm_in.pop("styleLoraStrength", None)
                    if val_s is not None and "lora_strength" not in norm_in and "loraStrength" not in norm_in:
                        norm_in["lora_strength"] = val_s
                merged_sg = {**record["style_guide"], **norm_in}
                existing_sr = record["style_guide"].get("subject_rules")
                incoming_sr = norm_in.get("subject_rules")
                if isinstance(existing_sr, dict) and isinstance(incoming_sr, dict):
                    merged_sg["subject_rules"] = {**existing_sr, **incoming_sr}
                record["style_guide"] = _style_guide.normalize_style_guide(merged_sg)
            else:
                record["style_guide"] = _style_guide.normalize_style_guide(incoming_sg)
        if "notes" in updates and updates["notes"] is not None:
            record["notes"] = str(updates["notes"]).strip()

        record["updated_at"] = _now_iso()
        _write_json_atomic(safe_project_file(projects_root, record["id"]), record)
        return _hydrate_project(record)


def delete_project(projects_root: Path, project_id: str) -> bool:
    """Remove project metadata directory only; generated jobs/assets stay untouched."""
    pid = validate_safe_id(project_id, "project_id")
    with _get_project_lock(pid):
        pdir = safe_project_dir(projects_root, pid)
        if not pdir.exists():
            return False
        shutil.rmtree(pdir)
        return True


def attach_job_to_project(projects_root: Path, project_id: str, job_id: str) -> dict[str, Any]:
    """Idempotently link a job ID to a project."""
    clean_job = validate_safe_id(job_id, "job_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        jobs = list(existing.get("linked_jobs") or [])
        if clean_job not in jobs:
            jobs.append(clean_job)
            return update_project(projects_root, project_id, linked_jobs=jobs)
        return existing


def detach_job_from_project(projects_root: Path, project_id: str, job_id: str) -> dict[str, Any]:
    """Unlink a job ID from a project without deleting the job itself."""
    clean_job = validate_safe_id(job_id, "job_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        jobs = [j for j in (existing.get("linked_jobs") or []) if j != clean_job]
        if len(jobs) != len(existing.get("linked_jobs") or []):
            return update_project(projects_root, project_id, linked_jobs=jobs)
        return existing


def attach_character_to_project(
    projects_root: Path, project_id: str, character_id: str
) -> dict[str, Any]:
    """Idempotently link a saved character identity ID to a project."""
    clean_cid = validate_safe_id(character_id, "character_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        chars = list(existing.get("linked_characters") or [])
        if clean_cid not in chars:
            chars.append(clean_cid)
            return update_project(projects_root, project_id, linked_characters=chars)
        return existing


def attach_ui_kit_to_project(
    projects_root: Path, project_id: str, kit_id: str
) -> dict[str, Any]:
    """Idempotently link a UI kit ID to a project."""
    clean_kid = validate_safe_id(kit_id, "kit_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        kits = list(existing.get("linked_ui_kits") or [])
        if clean_kid not in kits:
            kits.append(clean_kid)
            return update_project(projects_root, project_id, linked_ui_kits=kits)
        return existing


def set_project_ui_design_system(
    projects_root: Path, project_id: str, design_system: dict[str, Any] | None
) -> dict[str, Any]:
    """Store reusable UI design system settings on a project."""
    return update_project(projects_root, project_id, ui_design_system=design_system)


def attach_world_kit_to_project(
    projects_root: Path, project_id: str, kit_id: str
) -> dict[str, Any]:
    """Idempotently link a world kit ID to a project."""
    clean_kid = validate_safe_id(kit_id, "world_kit_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        kits = list(existing.get("linked_world_kits") or [])
        if clean_kid not in kits:
            kits.append(clean_kid)
            return update_project(projects_root, project_id, linked_world_kits=kits)
        return existing


def attach_vfx_kit_to_project(
    projects_root: Path, project_id: str, kit_id: str
) -> dict[str, Any]:
    """Idempotently link a VFX kit ID to a project."""
    clean_kid = validate_safe_id(kit_id, "vfx_kit_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        kits = list(existing.get("linked_vfx_kits") or [])
        if clean_kid not in kits:
            kits.append(clean_kid)
            return update_project(projects_root, project_id, linked_vfx_kits=kits)
        return existing


def attach_scene_to_project(
    projects_root: Path, project_id: str, scene_id: str
) -> dict[str, Any]:
    """Idempotently link a scene ID to a project."""
    clean_sid = validate_safe_id(scene_id, "scene_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        scenes = list(existing.get("linked_scenes") or [])
        if clean_sid not in scenes:
            scenes.append(clean_sid)
            return update_project(projects_root, project_id, linked_scenes=scenes)
        return existing


def attach_directional_kit_to_project(
    projects_root: Path, project_id: str, kit_id: str
) -> dict[str, Any]:
    """Idempotently link a directional character kit ID to a project."""
    clean_kid = validate_safe_id(kit_id, "directional_kit_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        kits = list(existing.get("linked_directional_kits") or [])
        if clean_kid not in kits:
            kits.append(clean_kid)
            return update_project(projects_root, project_id, linked_directional_kits=kits)
        return existing


def attach_modular_character_to_project(
    projects_root: Path, project_id: str, char_id: str
) -> dict[str, Any]:
    """Idempotently link a modular character ID to a project."""
    clean_cid = validate_safe_id(char_id, "modular_char_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        chars = list(existing.get("linked_modular_characters") or [])
        if clean_cid not in chars:
            chars.append(clean_cid)
            return update_project(projects_root, project_id, linked_modular_characters=chars)
        return existing


def attach_ui_layout_to_project(
    projects_root: Path, project_id: str, layout_id: str
) -> dict[str, Any]:
    """Idempotently link a visual UI layout ID to a project."""
    clean_lid = validate_safe_id(layout_id, "layout_id")
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        layouts = list(existing.get("linked_ui_layouts") or [])
        if clean_lid not in layouts:
            layouts.append(clean_lid)
            return update_project(projects_root, project_id, linked_ui_layouts=layouts)
        return existing


def add_project_reference(
    projects_root: Path,
    project_id: str,
    *,
    job_id: str = "",
    filename: str = "",
    character_id: str = "",
    custom_file: str = "",
    world_kit_id: str = "",
    component_id: str = "",
    directional_kit_id: str = "",
    direction: str = "",
    ui_kit_id: str = "",
    vfx_kit_id: str = "",
    role: str = "style",
    label: str = "",
) -> dict[str, Any]:
    """Attach a reference sprite, character identity, kit component, or style image to a project."""
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        entry = _normalize_reference_entry(
            {
                "job_id": job_id,
                "filename": filename,
                "character_id": character_id,
                "custom_file": custom_file,
                "world_kit_id": world_kit_id,
                "component_id": component_id,
                "directional_kit_id": directional_kit_id,
                "direction": direction,
                "ui_kit_id": ui_kit_id,
                "vfx_kit_id": vfx_kit_id,
                "role": role,
                "label": label,
            }
        )
        refs = list(existing.get("references") or [])
        key = _ref_key(entry)
        updated = False
        for idx, item in enumerate(refs):
            if _ref_key(item) == key:
                refs[idx] = {**item, "label": entry["label"], "role": entry.get("role", "style")}
                updated = True
                break
        if not updated:
            refs.append(entry)
        return update_project(projects_root, project_id, references=refs)


def remove_project_reference(
    projects_root: Path,
    project_id: str,
    *,
    job_id: str = "",
    filename: str = "",
    character_id: str = "",
    custom_file: str = "",
    world_kit_id: str = "",
    component_id: str = "",
    directional_kit_id: str = "",
    direction: str = "",
    ui_kit_id: str = "",
    vfx_kit_id: str = "",
) -> dict[str, Any]:
    """Remove a matching reference from a project."""
    with _get_project_lock(validate_safe_id(project_id, "project_id")):
        existing = get_project(projects_root, project_id)
        if existing is None:
            raise FileNotFoundError(f"Unknown project: {project_id}")
        target_key = _ref_key({
            "job_id": str(job_id or "").strip(),
            "filename": str(filename or "").strip(),
            "character_id": str(character_id or "").strip(),
            "custom_file": str(custom_file or "").strip(),
            "world_kit_id": str(world_kit_id or "").strip(),
            "component_id": str(component_id or "").strip(),
            "directional_kit_id": str(directional_kit_id or "").strip(),
            "direction": str(direction or "").strip().lower(),
            "ui_kit_id": str(ui_kit_id or "").strip(),
            "vfx_kit_id": str(vfx_kit_id or "").strip(),
        })
        refs = [
            item
            for item in (existing.get("references") or [])
            if _ref_key(item) != target_key
        ]
        if len(refs) != len(existing.get("references") or []):
            return update_project(projects_root, project_id, references=refs)
        return existing


def save_project_style_reference_image(
    projects_root: Path,
    project_id: str,
    *,
    filename: str,
    png_bytes: bytes,
    label: str = "",
    role: str = "style",
) -> dict[str, Any]:
    """Validate and save a custom uploaded PNG style reference under project/style_refs/ and pin it."""
    pdir = safe_project_dir(projects_root, project_id)
    existing = get_project(projects_root, project_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown project: {project_id}")
    if not png_bytes:
        raise ValueError("Reference PNG payload is empty")

    stem = Path(str(filename or "style_ref.png").strip()).stem
    safe_stem = sanitize_project_slug(stem, fallback="style_ref")
    safe_name = f"{safe_stem}_{int(time.time())}.png"
    safe_name = validate_safe_id(safe_name, "custom_file")

    try:
        with Image.open(io.BytesIO(png_bytes)) as im:
            rgba = im.convert("RGBA")
            if rgba.width > 1024 or rgba.height > 1024:
                rgba.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    except Exception as exc:
        raise ValueError(f"Invalid reference image bytes: {exc}") from exc

    refs_dir = (pdir / "style_refs").resolve()
    refs_dir.mkdir(parents=True, exist_ok=True)
    dest = (refs_dir / safe_name).resolve()
    dest.relative_to(refs_dir)
    tmp = _resource_locks.unique_tmp_path(dest, ".tmp.png")
    rgba.save(tmp, "PNG")
    os.replace(tmp, dest)

    updated = add_project_reference(
        projects_root,
        project_id,
        custom_file=safe_name,
        role=role,
        label=str(label or "").strip() or safe_stem,
    )
    entry = next((r for r in (updated.get("references") or []) if r.get("custom_file") == safe_name), None)
    return {
        "project": updated,
        "reference": entry,
        "saved_path": str(dest),
    }
