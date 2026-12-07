#!/usr/bin/env python3
"""In-Docker live monitor, batch orchestrator, and QA gallery server for GameAssetStudio."""
from __future__ import annotations

import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import quote, urlsplit
import uuid
import zipfile

import aiohttp
from aiohttp import web
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))
from studio_ui.model_library import ModelLibrary
from studio_ui.laptop_library import LaptopLibrary
from studio_runtime import laptop_models
from studio_runtime import (  # noqa: E402
    ai_inpaint,
    ai_outpaint_upscale,
    animation_rig,
    animation_timeline,
    asset_qa,
    atlas_packer,
    audio_exporters,
    audio_kit,
    audio_post,
    audio_qa,
    birefnet_cutout,
    character_identity,
    directional_character,
    directional_character_exporters,
    export_formats,
    export_validator,
    gpu_caps,
    lora_trainer,
    material_maps,
    modular_character,
    modular_character_exporters,
    pack_spritesheet,
    pixel_editor,
    pose_control,
    project_snapshots,
    projects,
    refinement,
    resource_locks,
    scene_assembler,
    sprite_sheet_ingest,
    style_guide,
    ui_kit,
    ui_kit_exporters,
    ui_layout_builder,
    ui_layout_exporters,
    version_history,
    vfx_kit,
    vfx_kit_exporters,
    video_workflow_adapters,
    voice_identity,
    world_kit,
    world_kit_exporters,
)

STUDIO_VERSION = "0.69.0"
SCHEMA_VERSION = 69


def _studio_capabilities() -> dict[str, Any]:
    return {
        "laptop_profile": laptop_models.active(),
        "max_cell_size": 512,
        "max_target_frames": 48,
        "serial_cutout_default": True,
        "partial_style_guide_merge": True,
        "easy_cache_override": True,
        "vfx_batch_contact_sheets": True,
        "worn_costume_field": True,
        "grounded_pose_isolation": True,
        "audio_studio": True,
        "audio_sfx_engines": ["stable_audio_open_small", "tangoflux", "procedural_synth"],
        "audio_tts_engines": [
            "qwen3_tts_voicedesign",
            "qwen3_tts_clone",
            "qwen3_tts_custom",
            "chatterbox",
            "chatterbox_turbo",
            "procedural_vo",
        ],
        "audio_music_engines": ["ace_step_1_5", "procedural_music"],
        "voice_identities": True,
        "audio_gpu_mutual_exclusion": True,
        "animation_timeline": True,
        "animation_audio_cues": True,
        "scene_audio_and_collisions": True,
        "custom_pose_skeleton": True,
        "scene_collision_painter": True,
        "multi_agent_queue_isolation": True,
        "external_sprite_sheet_ingest": True,
        "animation_continuity_qa": True,
        "animation_review_renderer": True,
        "animation_batch_frame_upscale": True,
        "cross_gpu_auto_quant": True,
    }


UI_DIR = Path(__file__).resolve().parent
STATIC_DIR = (UI_DIR / "static").resolve()
PROFILES_DIR = (STUDIO_ROOT / "profiles").resolve()
UI_PRESETS_DIR = (PROFILES_DIR / "ui_presets").resolve()
JOBS_ROOT = (STUDIO_ROOT / "output" / "studio_jobs").resolve()
QUEUE_FILE = (JOBS_ROOT / "_queue.json").resolve()
OUTPUT_ROOT = (STUDIO_ROOT / "output").resolve()
PACKS_ROOT = (OUTPUT_ROOT / "packs").resolve()
CHARACTERS_ROOT = (OUTPUT_ROOT / "characters").resolve()
DIRECTIONAL_KITS_ROOT = (OUTPUT_ROOT / "directional_characters").resolve()
ANIMATION_RIGS_ROOT = (OUTPUT_ROOT / "animation_rigs").resolve()
MODULAR_CHARS_ROOT = (OUTPUT_ROOT / "modular_characters").resolve()
STAGED_EDITS_ROOT = (OUTPUT_ROOT / "_staged_edits").resolve()
PROJECTS_ROOT = (OUTPUT_ROOT / "projects").resolve()
PROJECT_SNAPSHOTS_ROOT = (OUTPUT_ROOT / "project_snapshots").resolve()
UI_KITS_ROOT = (OUTPUT_ROOT / "ui_kits").resolve()
UI_LAYOUTS_ROOT = (OUTPUT_ROOT / "ui_layouts").resolve()
WORLD_KITS_ROOT = (OUTPUT_ROOT / "world_kits").resolve()
VFX_KITS_ROOT = (OUTPUT_ROOT / "vfx_kits").resolve()
AUDIO_KITS_ROOT = (OUTPUT_ROOT / "audio_kits").resolve()
VOICE_IDENTITIES_ROOT = (OUTPUT_ROOT / "voice_identities").resolve()
SCENES_ROOT = (OUTPUT_ROOT / "scenes").resolve()
CUSTOM_UI_PRESETS_DIR = (OUTPUT_ROOT / "ui_presets").resolve()
LORA_DATASETS_ROOT = (OUTPUT_ROOT / "lora_datasets").resolve()
GODOT4_PLUGIN_DIR = (STUDIO_ROOT / "integrations" / "godot4" / "addons" / "game_asset_studio_sync").resolve()
ALLOWED_SYNC_FILE_EXTS = frozenset({
    ".png", ".import", ".tres", ".tscn", ".gd", ".gdshader", ".json", ".md", ".gif", ".aseprite", ".txt", ".cfg", ".ogg", ".wav",
})
MODELS_DIR = (STUDIO_ROOT / "models").resolve()
LORAS_ROOT = (MODELS_DIR / "loras").resolve()
STUDIO_PY = (STUDIO_ROOT / "scripts" / "studio.py").resolve()
STUDIO_WORKER_PY = (STUDIO_ROOT / "scripts" / "studio_worker.py").resolve()
GENERATE_UI_KIT_PY = (STUDIO_ROOT / "scripts" / "generate_ui_kit.py").resolve()
GENERATE_WORLD_KIT_PY = (STUDIO_ROOT / "scripts" / "generate_world_kit.py").resolve()
GENERATE_VFX_KIT_PY = (STUDIO_ROOT / "scripts" / "generate_vfx_kit.py").resolve()
GENERATE_AUDIO_KIT_PY = (STUDIO_ROOT / "scripts" / "generate_audio_kit.py").resolve()
GENERATE_DIRECTIONAL_PY = (STUDIO_ROOT / "scripts" / "generate_directional_character.py").resolve()
GENERATE_MODULAR_CHAR_PY = (STUDIO_ROOT / "scripts" / "generate_modular_character.py").resolve()

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://comfyui:8188").rstrip("/")
AUDIO_SERVICE_URL = os.environ.get("AUDIO_SERVICE_URL", "http://studio-audio:8192").rstrip("/")
STUDIO_PORT = int(os.environ.get("STUDIO_PORT", "8190"))
MAX_BATCH_ITEMS_AUTO = int(os.environ.get("STUDIO_MAX_BATCH_ITEMS_AUTO", "24"))
MAX_BATCH_ITEMS_HARD = 200
MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024
VALID_REVIEW_STATES = {"pending", "approved", "rejected"}
VALID_RECOMMEND_STATES = {"approve", "reject", "needs_review"}
HUMAN_SESSION_COOKIE = "gas_human_session"
SESSION_SECRET_PATH = (JOBS_ROOT / "_session_secret").resolve()


def _load_or_create_session_secret(secret_path: Path) -> str:
    """Load persistent HMAC signing secret for human browser sessions, or create one atomically."""
    try:
        if secret_path.is_file():
            existing = secret_path.read_text(encoding="utf-8").strip()
            if len(existing) >= 24:
                return existing
    except Exception:
        pass
    fresh = secrets.token_urlsafe(32)
    try:
        resource_locks.atomic_write_text(secret_path, fresh, encoding="utf-8")
        try:
            os.chmod(secret_path, 0o600)
        except OSError:
            pass
    except Exception:
        pass
    return fresh


HUMAN_SESSION_SECRET = _load_or_create_session_secret(SESSION_SECRET_PATH)

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")

BUILTIN_PROFILES = {
    "arcade_fighter_sprite.json",
    "arcade_stage_backdrop.json",
    "custom_ui_icon.json",
    "dark_fantasy_ui_icon.json",
    "generic_2d_rpg.json",
    "hd2d_monster_sprite.json",
    "isometric_rpg_sprite.json",
    "pixel_art_retro.json",
    "pixel_ortho_prop.json",
    "pixel_ui_icon.json",
    "scifi_ui_icon.json",
    "sideview_2d_sprite.json",
    "topdown_rpg_sprite.json",
    "topdown_scifi_rts.json",
    "vfx_sprite.json",
    "world_prop_sprite.json",
    "world_tile_texture.json",
}

DEFAULT_TARGET_FRAMES_BY_PRESET: dict[str, int] = {
    "hurt": 6,
    "idle": 8,
    "walk_cycle": 10,
    "attack": 12,
    "turn180": 12,
    "transition_one_way": 12,
    "death": 14,
    "walk_around": 16,
}


def _align_wan_4k1(n: int, *, lo: int = 13, hi: int = 49) -> int:
    """Round frame count up to nearest Wan 2.2 4k+1 latent boundary inside [lo, hi]."""
    clamped = max(lo, min(hi, int(n)))
    aligned = ((clamped - 1 + 3) // 4) * 4 + 1
    return min(hi, max(lo, aligned))


def _wan_raw_frames_for_target(
    target_frames: int,
    *,
    is_pixel_high: bool,
    is_flf: bool = False,
    is_walk_around: bool = False,
) -> int:
    """Choose a Wan 2.2 raw 4k+1 frame budget matching target_frames without starving longer animations."""
    tf = max(4, min(48, int(target_frames)))
    if is_walk_around:
        base = 33 if is_pixel_high else 41
        return _align_wan_4k1(max(base, tf + 1), lo=base, hi=49)
    if is_flf:
        base = 17 if is_pixel_high else 21
        if tf <= 16:
            return base
        return _align_wan_4k1(tf + 1, lo=base, hi=49)
    if is_pixel_high:
        if tf <= 10:
            return 17
        if tf <= 18:
            return 21
        return _align_wan_4k1(tf + 1, lo=25, hi=49)
    if tf <= 24:
        return 25
    return _align_wan_4k1(tf + 1, lo=29, hi=49)


def _sheet_cols_for_target_frames(target_frames: int) -> int:
    """Keep sprite sheets compact across 4..48 frames."""
    tf = max(1, int(target_frames))
    return 4 if tf <= 16 else (6 if tf <= 36 else 8)


def _ws_url(http_url: str) -> str:
    if http_url.startswith("https://"):
        return "wss://" + http_url[len("https://"):]
    if http_url.startswith("http://"):
        return "ws://" + http_url[len("http://"):]
    return f"ws://{http_url}"


def _safe_job_dir(job_id: str) -> Path:
    if not job_id or not SAFE_ID_RE.match(job_id) or job_id in (".", ".."):
        raise web.HTTPBadRequest(text=f"Invalid job id: {job_id}")
    candidate = (JOBS_ROOT / job_id).resolve()
    try:
        candidate.relative_to(JOBS_ROOT)
    except ValueError as exc:
        raise web.HTTPForbidden(text="Path escapes studio_jobs root") from exc
    return candidate


def _safe_job_file(job_id: str, filename: str) -> Path:
    job_dir = _safe_job_dir(job_id)
    cleaned = filename.replace("\\", "/").lstrip("/")
    if not cleaned:
        raise web.HTTPBadRequest(text="Empty filename")
    candidate = (job_dir / cleaned).resolve()
    try:
        candidate.relative_to(job_dir)
    except ValueError as exc:
        raise web.HTTPForbidden(text="Path escapes job directory") from exc
    return candidate


def _sanitize_slug(raw: str, fallback: str) -> str:
    slug = SAFE_NAME_RE.sub("_", raw.strip()).strip("_")
    return (slug[:48] if slug else fallback)


def _safe_profile_path(filename: str) -> Path:
    cleaned = filename.strip()
    if not cleaned or not cleaned.endswith(".json") or not SAFE_ID_RE.match(cleaned) or cleaned in (".", ".."):
        raise web.HTTPBadRequest(text=f"Invalid profile filename: {filename}")
    candidate = (PROFILES_DIR / cleaned).resolve()
    try:
        candidate.relative_to(PROFILES_DIR)
    except ValueError as exc:
        raise web.HTTPForbidden(text="Path escapes profiles directory") from exc
    return candidate


def _safe_pack_zip_path(filename: str) -> Path:
    cleaned = filename.strip()
    if not cleaned or not cleaned.endswith(".zip") or not SAFE_ID_RE.match(cleaned) or cleaned in (".", ".."):
        raise web.HTTPBadRequest(text=f"Invalid pack filename: {filename}")
    candidate = (PACKS_ROOT / cleaned).resolve()
    try:
        candidate.relative_to(PACKS_ROOT)
    except ValueError as exc:
        raise web.HTTPForbidden(text="Path escapes packs directory") from exc
    return candidate


def _safe_pack_dir(pack_id: str) -> Path:
    cleaned = str(pack_id or "").strip()
    if cleaned.endswith(".zip"):
        cleaned = cleaned[:-4]
    if not cleaned or not SAFE_ID_RE.match(cleaned) or cleaned in (".", ".."):
        raise web.HTTPBadRequest(text=f"Invalid pack id: {pack_id}")
    candidate = (PACKS_ROOT / cleaned).resolve()
    try:
        candidate.relative_to(PACKS_ROOT)
    except ValueError as exc:
        raise web.HTTPForbidden(text="Path escapes packs directory") from exc
    return candidate


def _write_json_atomic(path: Path, data: Any) -> None:
    resource_locks.atomic_write_json(path, data)


async def _read_json_dict(req: web.Request) -> dict[str, Any]:
    """Parse an HTTP request body as a JSON object, returning HTTP 400 on malformed/non-object input."""
    try:
        body = await req.json()
    except Exception as exc:
        raise web.HTTPBadRequest(text=f"Invalid JSON request body: {exc}") from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="Request body must be a JSON object")
    return body


def _unique_job_id(base_job_id: str) -> tuple[str, Path]:
    cand_id = base_job_id
    suffix = 2
    while (JOBS_ROOT / cand_id).exists():
        cand_id = f"{base_job_id}_{suffix}"
        suffix += 1
    job_dir = _safe_job_dir(cand_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    return cand_id, job_dir


def _load_qa_sync(job_dir: Path) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    rpath = job_dir / "qa_report.json"
    if not rpath.is_file():
        return None, {}
    try:
        raw = json.loads(rpath.read_text(encoding="utf-8"))
        summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else None
        assets = raw.get("assets") if isinstance(raw.get("assets"), dict) else {}
        return summary, assets
    except Exception:
        return None, {}


def _resolve_hero_ref(job_dir: Path) -> Path | None:
    mpath = job_dir / "manifest.json"
    if not mpath.is_file():
        return None
    try:
        mf = json.loads(mpath.read_text(encoding="utf-8"))
        raw = str(mf.get("sourceHeroFile") or "").strip()
        if not raw:
            return None
        cand = Path(raw).resolve()
        cand.relative_to(JOBS_ROOT)
        return cand if cand.is_file() else None
    except Exception:
        return None


def _load_review_sync(job_id: str) -> dict[str, dict[str, Any]]:
    job_dir = _safe_job_dir(job_id)
    rpath = job_dir / "review.json"
    if not rpath.is_file():
        return {}
    try:
        raw = json.loads(rpath.read_text(encoding="utf-8"))
        assets = raw.get("assets", {})
        return assets if isinstance(assets, dict) else {}
    except Exception:
        return {}


def _workbench_lock_key(target: dict[str, Any] | None) -> str:
    if not isinstance(target, dict):
        return "workbench:invalid"
    tt = str(target.get("target_type") or target.get("targetType") or "").strip().lower()
    sid = str(target.get("source_id") or target.get("sourceId") or "").strip()
    iid = str(target.get("item_id") or target.get("itemId") or "").strip()
    return f"workbench:{tt}:{sid}:{iid}"


def _reconcile_kit_obj(kit: dict[str, Any] | None, final_status: str, error_msg: str = "") -> bool:
    """Clear orphaned queued/running kit states to a terminal status cleanly."""
    if not isinstance(kit, dict):
        return False
    changed = False
    if kit.get("status") in {"queued", "running"}:
        kit["status"] = final_status
        changed = True
    for key in ("components", "directions", "clips"):
        items = kit.get(key)
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict) and entry.get("status") in {"queued", "running"}:
                    entry["status"] = final_status
                    changed = True
    if changed:
        if error_msg:
            kit["error"] = error_msg
        kit["updated_at"] = datetime.now(timezone.utc).isoformat()
    return changed


def _reconcile_kit_status_for_job_sync(
    kind: str,
    extra_args: list[str] | None,
    final_status: str,
    error_msg: str = "",
) -> str | None:
    """Sync kit metadata on disk when a queued/running kit batch is deleted, cancelled, or fails."""
    args_list = list(extra_args or [])
    if not args_list:
        return None
    kit_id = str(args_list[0] or "").strip()
    if not kit_id or kit_id.startswith("-"):
        return None
    table = {
        "ui_kit": (UI_KITS_ROOT, ui_kit.get_ui_kit, ui_kit.save_ui_kit_raw),
        "world_kit": (WORLD_KITS_ROOT, world_kit.get_world_kit, world_kit.save_world_kit_raw),
        "vfx_kit": (VFX_KITS_ROOT, vfx_kit.get_vfx_kit, vfx_kit.save_vfx_kit_raw),
        "audio_kit": (AUDIO_KITS_ROOT, audio_kit.get_audio_kit, audio_kit.save_audio_kit_raw),
        "directional_character": (
            DIRECTIONAL_KITS_ROOT,
            directional_character.get_directional_kit,
            directional_character.save_directional_kit_raw,
        ),
    }
    spec = table.get(str(kind or ""))
    if spec is None:
        return None
    root, getter, saver = spec
    try:
        with resource_locks.resource_lock(f"{kind}:{kit_id}"):
            kit = getter(root, kit_id)
            if _reconcile_kit_obj(kit, final_status, error_msg=error_msg):
                saver(root, kit)  # type: ignore[arg-type]
                return kind
    except Exception:
        return None
    return None


def _reconcile_orphan_kits_sync(queue_items: list[dict[str, Any]]) -> list[str]:
    """Ensure no kit remains stuck in queued/running on startup without an active/queued queue entry."""
    active_pairs: set[tuple[str, str]] = set()
    for it in queue_items:
        if isinstance(it, dict) and it.get("status") in {"queued", "running"}:
            kind = str(it.get("kind") or "")
            args_l = it.get("extra_args") or []
            if args_l and not str(args_l[0]).startswith("-"):
                active_pairs.add((kind, str(args_l[0]).strip()))
    table = (
        ("ui_kit", UI_KITS_ROOT, ui_kit.list_ui_kits, ui_kit.get_ui_kit, ui_kit.save_ui_kit_raw),
        ("world_kit", WORLD_KITS_ROOT, world_kit.list_world_kits, world_kit.get_world_kit, world_kit.save_world_kit_raw),
        ("vfx_kit", VFX_KITS_ROOT, vfx_kit.list_vfx_kits, vfx_kit.get_vfx_kit, vfx_kit.save_vfx_kit_raw),
        ("audio_kit", AUDIO_KITS_ROOT, audio_kit.list_audio_kits, audio_kit.get_audio_kit, audio_kit.save_audio_kit_raw),
        (
            "directional_character",
            DIRECTIONAL_KITS_ROOT,
            directional_character.list_directional_kits,
            directional_character.get_directional_kit,
            directional_character.save_directional_kit_raw,
        ),
    )
    changed_kinds: list[str] = []
    for kind, root, lister, getter, saver in table:
        try:
            items = lister(root)
        except Exception:
            continue
        for kmeta in items:
            kid = str(kmeta.get("id") or "").strip()
            if not kid or (kind, kid) in active_pairs:
                continue
            try:
                with resource_locks.resource_lock(f"{kind}:{kid}"):
                    fresh = getter(root, kid)
                    if _reconcile_kit_obj(fresh, "interrupted", error_msg="Interrupted before completion"):
                        saver(root, fresh)  # type: ignore[arg-type]
                        if kind not in changed_kinds:
                            changed_kinds.append(kind)
            except Exception:
                continue
    return changed_kinds


async def _broadcast_reconciled_kinds(state: StudioState, kinds: set[str] | list[str]) -> None:
    seen = {k for k in kinds if k}
    if "ui_kit" in seen:
        await state.broadcast("ui_kits_list", await asyncio.to_thread(ui_kit.list_ui_kits, UI_KITS_ROOT))
    if "world_kit" in seen:
        await state.broadcast("world_kits_list", await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT))
    if "vfx_kit" in seen:
        await state.broadcast("vfx_kits_list", await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT))
    if "audio_kit" in seen:
        await state.broadcast("audio_kits_list", await asyncio.to_thread(audio_kit.list_audio_kits, AUDIO_KITS_ROOT))
    if "directional_character" in seen:
        await state.broadcast(
            "directional_kits_list",
            await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT),
        )


async def _terminate_process_tree(proc: asyncio.subprocess.Process | None) -> None:
    """Terminate an active worker subprocess and its child process tree safely."""
    if proc is None or proc.returncode is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            return
    try:
        await asyncio.wait_for(proc.wait(), timeout=4.0)
        return
    except asyncio.TimeoutError:
        pass
    if os.name == "nt":
        try:
            tk = await asyncio.create_subprocess_exec(
                "taskkill", "/F", "/T", "/PID", str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(tk.wait(), timeout=5.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    else:
        try:
            proc.kill()
        except Exception:
            pass


async def _unload_audio_service_best_effort(state: "StudioState") -> None:
    """Ask studio-audio to unload resident CUDA models before ComfyUI GPU work or after cancellation."""
    if state.http is None:
        return
    try:
        async with state.http.post(
            f"{AUDIO_SERVICE_URL}/unload",
            json={},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as resp:
            await resp.read()
    except Exception:
        pass


def _save_review_sync(
    job_id: str,
    asset_ids: list[str],
    state_val: str,
    note: str,
    updated_by: str,
) -> dict[str, Any]:
    job_dir = _safe_job_dir(job_id)
    if not job_dir.is_dir():
        raise web.HTTPNotFound(text=f"Job not found: {job_id}")
    if state_val not in VALID_REVIEW_STATES:
        raise web.HTTPBadRequest(text=f"Invalid review state: {state_val}")
    cleaned_ids = [str(aid).strip() for aid in asset_ids if str(aid).strip()]
    if not cleaned_ids:
        raise web.HTTPBadRequest(text="Provide at least one assetId")

    with resource_locks.resource_lock(f"job_review:{job_id}"):
        existing = _load_review_sync(job_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        for aid in cleaned_ids:
            prev_entry = existing.get(aid) if isinstance(existing.get(aid), dict) else {}
            rec_entry: dict[str, Any] = {
                "state": state_val,
                "note": note,
                "updated_by": updated_by or "user",
                "updated_at": now_iso,
            }
            if isinstance(prev_entry.get("agent_recommendation"), dict):
                rec_entry["agent_recommendation"] = prev_entry["agent_recommendation"]
            existing[aid] = rec_entry
        _write_json_atomic(
            job_dir / "review.json",
            {"updated_at": now_iso, "assets": existing},
        )
        return _scan_job_assets_sync(job_id)


def _save_recommendation_sync(
    job_id: str,
    asset_ids: list[str],
    rec_state: str,
    note: str,
    updated_by: str,
) -> dict[str, Any]:
    """Store non-authoritative AI-agent QA recommendation without modifying human approval `state`."""
    job_dir = _safe_job_dir(job_id)
    if not job_dir.is_dir():
        raise web.HTTPNotFound(text=f"Job not found: {job_id}")
    if rec_state not in VALID_RECOMMEND_STATES:
        raise web.HTTPBadRequest(text=f"Invalid agent recommendation state: {rec_state}")
    cleaned_ids = [str(aid).strip() for aid in asset_ids if str(aid).strip()]
    if not cleaned_ids:
        raise web.HTTPBadRequest(text="Provide at least one assetId")

    with resource_locks.resource_lock(f"job_review:{job_id}"):
        existing = _load_review_sync(job_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        for aid in cleaned_ids:
            prev_entry = dict(existing.get(aid)) if isinstance(existing.get(aid), dict) else {"state": "pending", "note": ""}
            if prev_entry.get("state") not in VALID_REVIEW_STATES:
                prev_entry["state"] = "pending"
            prev_entry["agent_recommendation"] = {
                "state": rec_state,
                "note": note,
                "updated_by": updated_by or "mcp_agent",
                "updated_at": now_iso,
            }
            existing[aid] = prev_entry
        _write_json_atomic(
            job_dir / "review.json",
            {"updated_at": now_iso, "assets": existing},
        )
        return _scan_job_assets_sync(job_id)


def _check_birefnet_providers() -> list[str]:
    try:
        import onnxruntime as ort  # noqa: PLC0415
        return list(ort.get_available_providers())
    except Exception:
        return []


def _available_wan_motion_controls() -> dict[str, bool]:
    """Check whether Wan 2.2 Fun Control or Wan VACE weights are present locally."""
    fun_override = os.environ.get("STUDIO_WAN_CONTROL_MODEL", "").strip()
    vace_override = os.environ.get("STUDIO_WAN_VACE_MODEL", "").strip()
    names: list[str] = []
    for sub in ("diffusion_models", "unet"):
        d = MODELS_DIR / sub
        if d.is_dir():
            for p in d.iterdir():
                if p.is_file():
                    names.append(p.name.lower())
    has_fun = bool(fun_override) or (
        any("fun_control" in n and "high" in n for n in names)
        and any("fun_control" in n and "low" in n for n in names)
    )
    has_vace = bool(vace_override) or any("vace" in n and "wan" in n for n in names)
    return {"fun_control": has_fun, "vace": has_vace}


def _check_models_status() -> dict[str, bool]:
    wan_mc = _available_wan_motion_controls()
    return {
        "nvfp4_unet": (MODELS_DIR / "diffusion_models" / "qwen-image-2512-nvfp4.safetensors").is_file(),
        "edit_nvfp4_unet": (MODELS_DIR / "diffusion_models" / "qwen_image_edit_2511_nvfp4.safetensors").is_file(),
        "q4_unet": (MODELS_DIR / "unet" / "qwen-image-2512-Q4_K_M.gguf").is_file(),
        "q6_unet": (MODELS_DIR / "unet" / "qwen-image-2512-Q6_K.gguf").is_file(),
        "edit_q4_unet": (MODELS_DIR / "unet" / "qwen-image-edit-2511-Q4_K_M.gguf").is_file(),
        "edit_q6_unet": (MODELS_DIR / "unet" / "qwen-image-edit-2511-Q6_K.gguf").is_file(),
        "flux_klein_unet": (MODELS_DIR / (laptop_models.FILES[laptop_models.klein_required()[0]]["rel_dest"]
                                         if laptop_models.active() else "diffusion_models/flux-2-klein-4b.safetensors")).is_file(),
        "nvfp4_hw_supported": gpu_caps.gpu_supports_nvfp4(),
        "qwen_te": (MODELS_DIR / "text_encoders" / "qwen_2.5_vl_7b_fp8_scaled.safetensors").is_file(),
        "qwen_vae": (MODELS_DIR / "vae" / "qwen_image_vae.safetensors").is_file(),
        "wan_high": (MODELS_DIR / "diffusion_models" / "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors").is_file(),
        "wan_low": (MODELS_DIR / "diffusion_models" / "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors").is_file(),
        "wan_fun_control": wan_mc["fun_control"],
        "wan_vace": wan_mc["vace"],
        "birefnet": laptop_models.birefnet_path(MODELS_DIR).is_file(),
    }


def _list_profiles() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not PROFILES_DIR.is_dir():
        return out
    for p in sorted(PROFILES_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({
                "file": p.name,
                "name": d.get("profileName", p.stem),
                "description": d.get("description", ""),
                "quant": d.get("quant", "nvfp4"),
                "steps": d.get("steps", 20),
                "cfg": d.get("cfg", 3.5),
                "width": d.get("width", 768),
                "height": d.get("height", 768),
                "exportSize": d.get("exportSize", 384),
                "builtin": p.name in BUILTIN_PROFILES,
            })
        except Exception:
            continue
    return out


async def _query_nvidia_smi() -> dict[str, Any]:
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=2.5)
        if proc.returncode != 0:
            return {"available": False}
        line = stdout.decode("utf-8", errors="replace").strip().splitlines()[0]
        parts = [x.strip() for x in line.split(",")]
        return {
            "available": True,
            "gpu_name": parts[0],
            "vram_used_mb": int(float(parts[1])),
            "vram_total_mb": int(float(parts[2])),
            "gpu_util_pct": int(float(parts[3])),
            "temp_c": int(float(parts[4])),
            "power_w": round(float(parts[5]), 1),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


_JOB_SCAN_CACHE_LOCK = threading.Lock()
_JOB_SCAN_CACHE: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
_LIST_DIR_CACHE_LOCK = threading.Lock()
_LIST_DIR_CACHE: dict[str, tuple[tuple[Any, ...], Any]] = {}


def _job_dir_signature(job_dir: Path) -> tuple[Any, ...]:
    resolved = job_dir.resolve()
    try:
        dst = resolved.stat()
        entries: list[tuple[str, int, int]] = []
        with os.scandir(resolved) as it:
            for entry in it:
                try:
                    st = entry.stat(follow_symlinks=False)
                    entries.append((entry.name, int(st.st_mtime_ns), int(st.st_size)))
                except OSError:
                    continue
        entries.sort()
        return (str(resolved), int(dst.st_mtime_ns), tuple(entries))
    except OSError:
        return (str(resolved), -1, ())


def _dir_root_signature(root: Path, meta_filename: str | None) -> tuple[Any, ...]:
    resolved = root.resolve()
    if not resolved.is_dir():
        return (str(resolved), False, ())
    try:
        rst = resolved.stat()
        entries: list[tuple[Any, ...]] = []
        with os.scandir(resolved) as it:
            for entry in it:
                try:
                    st = entry.stat(follow_symlinks=False)
                    if meta_filename is None:
                        entries.append((entry.name, int(st.st_mtime_ns), int(st.st_size)))
                    else:
                        meta_mtime = -1
                        meta_size = -1
                        if entry.is_dir(follow_symlinks=False):
                            mp = Path(entry.path) / meta_filename
                            try:
                                mst = mp.stat(follow_symlinks=False)
                                meta_mtime = int(mst.st_mtime_ns)
                                meta_size = int(mst.st_size)
                            except OSError:
                                pass
                        entries.append((entry.name, int(st.st_mtime_ns), meta_mtime, meta_size))
                except OSError:
                    continue
        entries.sort()
        return (str(resolved), True, int(rst.st_mtime_ns), tuple(entries))
    except OSError:
        return (str(resolved), False, ())


def _cached_dir_list(
    cache_key: str,
    root: Path,
    meta_filename: str | None,
    loader_fn: Any,
    *args: Any,
    extra_roots: tuple[Path, ...] = (),
) -> Any:
    sig = (_dir_root_signature(root, meta_filename),) + tuple(
        _dir_root_signature(er, meta_filename) for er in extra_roots
    )
    with _LIST_DIR_CACHE_LOCK:
        entry = _LIST_DIR_CACHE.get(cache_key)
        if entry is not None and entry[0] == sig:
            return copy.deepcopy(entry[1])
    res = loader_fn(*args)
    with _LIST_DIR_CACHE_LOCK:
        if len(_LIST_DIR_CACHE) >= 32 and cache_key not in _LIST_DIR_CACHE:
            _LIST_DIR_CACHE.pop(next(iter(_LIST_DIR_CACHE)), None)
        _LIST_DIR_CACHE[cache_key] = (sig, copy.deepcopy(res))
    return res


def _asset_file_response(req: web.Request, path: Path) -> web.FileResponse:
    resp = web.FileResponse(path)
    if req.query.get("v") or req.query.get("t"):
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    else:
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def _build_job_contact_sheet_sync(
    job_id: str,
    *,
    max_items: int = 16,
    thumb_size: int = 192,
) -> dict[str, Any]:
    """Render a compact labeled checkerboard contact sheet PNG for rapid visual review."""
    job_dir = _safe_job_dir(job_id)
    if not job_dir.is_dir():
        raise web.HTTPNotFound(text=f"Job not found: {job_id}")
    scanned = _scan_job_assets_sync(job_id)
    assets = list(scanned.get("assets") or [])
    ready_first = [a for a in assets if a.get("status") == "ready"]
    pool = ready_first if ready_first else assets

    entries: list[tuple[dict[str, Any], Path]] = []
    for asset in pool:
        if len(entries) >= max_items:
            break
        kind = str(asset.get("kind") or "")
        name = str(asset.get("name") or "")
        cand: Path | None = None
        if kind == "still" and asset.get("file"):
            p = _safe_job_file(job_id, str(asset["file"]))
            if p.is_file():
                cand = p
        elif kind == "animation":
            for fn in (f"{name}_frames_board.png", f"{name}_sheet.png", str(asset.get("file") or "")):
                if not fn:
                    continue
                try:
                    p = _safe_job_file(job_id, fn)
                    if p.is_file():
                        cand = p
                        break
                except Exception:
                    continue
        if cand is not None:
            entries.append((asset, cand))

    if not entries and (job_dir / "vfx_batch_spec.json").is_file():
        try:
            spec = json.loads((job_dir / "vfx_batch_spec.json").read_text(encoding="utf-8"))
            for row in (spec.get("kits") or []):
                if len(entries) >= max_items:
                    break
                kid = str((row or {}).get("kit_id") or "").strip()
                if not kid:
                    continue
                vk = vfx_kit.get_vfx_kit(VFX_KITS_ROOT, kid)
                if not vk:
                    continue
                kdir = vfx_kit.safe_vfx_dir(VFX_KITS_ROOT, kid)
                cand = None
                rels: list[str] = []
                if vk.get("sheet_file"):
                    rels.append(str(vk["sheet_file"]))
                ff = list(vk.get("frame_files") or [])
                if ff:
                    rels.append(str(ff[len(ff) // 2]))
                for rel in rels:
                    p = (kdir / rel).resolve()
                    try:
                        p.relative_to(kdir.resolve())
                    except ValueError:
                        continue
                    if p.is_file():
                        cand = p
                        break
                if cand is not None:
                    qa_sum = vk.get("qa_summary") or {}
                    entries.append(({
                        "id": f"vfx_kit:{kid}",
                        "name": str(vk.get("name") or kid),
                        "kind": "vfx_kit",
                        "file": str(cand.relative_to(kdir.resolve())).replace("\\", "/"),
                        "qa_score": qa_sum.get("score"),
                        "qa_grade": qa_sum.get("grade"),
                        "qa_flags": list(qa_sum.get("flags") or []),
                        "review_state": str(vk.get("review_state") or "pending"),
                    }, cand))
        except Exception:
            pass

    if not entries:
        raise web.HTTPBadRequest(text=f"No previewable assets found in job {job_id}")

    t_sz = max(96, min(320, int(thumb_size)))
    label_h = 26
    pad = 8
    cell_w = t_sz + pad * 2
    cell_h = t_sz + label_h + pad * 2
    cols = min(4, len(entries))
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * cell_w, rows * cell_h), (20, 23, 29, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    # Subtle 16px dark checkerboard behind transparent sprites so cutout edges read clearly
    cb_block = 16
    yy, xx = np.mgrid[0:t_sz, 0:t_sz]
    dark = (((xx // cb_block) + (yy // cb_block)) % 2) == 0
    cb_arr = np.empty((t_sz, t_sz, 4), dtype=np.uint8)
    cb_arr[dark] = (34, 38, 46, 255)
    cb_arr[~dark] = (46, 51, 61, 255)
    checker = Image.fromarray(cb_arr, "RGBA")

    out_meta: list[dict[str, Any]] = []
    for idx, (asset, img_path) in enumerate(entries):
        col = idx % cols
        row = idx // cols
        x0 = col * cell_w + pad
        y0 = row * cell_h + pad
        draw.rectangle((x0 - 2, y0 - 2, x0 + t_sz + 1, y0 + label_h + t_sz + 1), outline=(64, 72, 86, 255), width=1)
        sheet.paste(checker, (x0, y0 + label_h))
        with Image.open(img_path) as im:
            src_rgba = im.convert("RGBA")
            scale = min(t_sz / max(1, src_rgba.width), t_sz / max(1, src_rgba.height))
            nw = max(1, int(round(src_rgba.width * scale)))
            nh = max(1, int(round(src_rgba.height * scale)))
            is_px = "_pixel" in img_path.name.lower() or max(src_rgba.size) <= 128
            resample = Image.Resampling.NEAREST if is_px else Image.Resampling.LANCZOS
            thumb = src_rgba.resize((nw, nh), resample)
            tx = x0 + (t_sz - nw) // 2
            ty = y0 + label_h + (t_sz - nh) // 2
            sheet.alpha_composite(thumb, (tx, ty))

        qa_s = asset.get("qa_score")
        qa_g = asset.get("qa_grade") or ""
        rev = str(asset.get("review_state") or "pending")[:3].upper()
        qa_txt = f"Q{qa_s}" if qa_s is not None else "Q-"
        nm_short = str(asset.get("name") or "")[:16]
        label = f"{nm_short} | {qa_txt} {rev}"
        bar_col = (28, 62, 42, 255) if rev == "APP" else ((78, 32, 36, 255) if qa_g == "fail" else (28, 32, 40, 255))
        draw.rectangle((x0, y0, x0 + t_sz - 1, y0 + label_h - 2), fill=bar_col)
        draw.text((x0 + 4, y0 + 6), label, fill=(235, 240, 248, 255), font=font)
        out_meta.append({
            "id": asset.get("id"),
            "name": asset.get("name"),
            "kind": asset.get("kind"),
            "file": asset.get("file"),
            "qa_score": qa_s,
            "qa_grade": qa_g or None,
            "qa_flags": asset.get("qa_flags", []),
            "review_state": asset.get("review_state"),
        })

    out_path = job_dir / "_contact_sheet.png"
    sheet_rgb = sheet.convert("RGB")
    sheet_rgb.save(out_path, "PNG")
    buf = io.BytesIO()
    sheet_rgb.save(buf, "PNG", optimize=True)
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "ok": True,
        "job_id": job_id,
        "sheet_file": out_path.name,
        "local_path": f"output/studio_jobs/{job_id}/{out_path.name}",
        "asset_count": len(out_meta),
        "width": sheet_rgb.width,
        "height": sheet_rgb.height,
        "assets": out_meta,
        "png_b64": png_b64,
    }


def _scan_job_assets_sync(job_id: str) -> dict[str, Any]:
    job_dir = _safe_job_dir(job_id)
    if not job_dir.is_dir():
        return {"job_id": job_id, "summary": None, "assets": []}
    sig = _job_dir_signature(job_dir)
    cache_key = str(job_dir.resolve())
    with _JOB_SCAN_CACHE_LOCK:
        cached = _JOB_SCAN_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig:
            return copy.deepcopy(cached[1])

    summary_path = job_dir / "batch_summary.json"
    summary: dict[str, Any] | None = None
    summary_by_name: dict[str, dict[str, Any]] = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for key in ("stills", "fusions", "animations"):
                for rec in summary.get(key, []):
                    nm = rec.get("name")
                    if nm:
                        summary_by_name[nm] = {**rec, "_group": key}
        except Exception:
            summary = None

    manifest_names: list[str] = []
    manifest_items_by_name: dict[str, dict[str, Any]] = {}
    manifest_meta: dict[str, Any] = {}
    default_cutout = "birefnet"
    default_asset_category = ""
    manifest_path = job_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            defaults = mf.get("defaults", {}) or {}
            prof_raw = str(defaults.get("profile") or "").strip()
            default_cutout = str(defaults.get("cutout") or "birefnet").strip().lower()
            default_asset_category = str(defaults.get("assetCategory") or "").strip().lower()
            manifest_meta = {
                "tier": "pbr20" if defaults.get("noLightning", True) else "lightning8",
                "profile": Path(prof_raw).name if prof_raw else None,
                "cutout": default_cutout,
                "source_job_id": mf.get("sourceJobId"),
                "rerun_mode": mf.get("rerunMode"),
                "kit_mode": mf.get("kitMode"),
                "source_hero_file": mf.get("sourceHeroFile"),
            }
            for key in ("stills", "fusions", "animations"):
                for item in mf.get(key, []):
                    nm = item.get("name")
                    if nm:
                        nm_str = str(nm)
                        manifest_names.append(nm_str)
                        if key in ("stills", "fusions"):
                            manifest_items_by_name[nm_str] = {
                                "prompt": str(item.get("prompt") or ""),
                                "seed": item.get("seed"),
                                "cutout": str(item.get("cutout") or "").strip().lower(),
                            }
        except Exception:
            pass

    assets_map: dict[str, dict[str, Any]] = {}
    pngs = sorted(job_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)
    gifs = sorted(job_dir.glob("*.gif"), key=lambda p: p.stat().st_mtime)

    for gp in gifs:
        if not gp.name.endswith("_preview.gif"):
            continue
        name = gp.name[:-len("_preview.gif")]
        rec = summary_by_name.get(name, {})
        sheet_p = job_dir / f"{name}_sheet.png"
        board_p = job_dir / f"{name}_frames_board.png"
        meta_p = job_dir / f"{name}_anim_meta.json"
        anim_json_p = job_dir / f"{name}_animation.json"
        anim_json_data: dict[str, Any] = {}
        if anim_json_p.is_file():
            try:
                loaded_aj = json.loads(anim_json_p.read_text(encoding="utf-8"))
                if isinstance(loaded_aj, dict):
                    anim_json_data = loaded_aj
            except Exception:
                anim_json_data = {}
        if not rec and meta_p.is_file():
            try:
                rec = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                rec = {}
        sheet_v = f"?v={int(sheet_p.stat().st_mtime_ns)}" if sheet_p.is_file() else ""
        board_v = f"?v={int(board_p.stat().st_mtime_ns)}" if board_p.is_file() else ""
        synced_wav_name = str(anim_json_data.get("syncedAudio") or f"{name}_synced_audio.wav")
        synced_wav_p = job_dir / Path(synced_wav_name).name
        synced_wav_url = (
            f"/assets/{quote(job_id)}/{quote(synced_wav_p.name)}?v={int(synced_wav_p.stat().st_mtime_ns)}"
            if synced_wav_p.is_file()
            else None
        )
        unc_sheet_name = str(anim_json_data.get("uncleanedSpriteSheet") or f"{name}_sheet_uncleaned.png")
        unc_sheet_p = job_dir / Path(unc_sheet_name).name
        unc_sheet_url = (
            f"/assets/{quote(job_id)}/{quote(unc_sheet_p.name)}?v={int(unc_sheet_p.stat().st_mtime_ns)}"
            if unc_sheet_p.is_file()
            else None
        )
        assets_map[f"anim:{name}"] = {
            "id": f"anim:{name}",
            "name": name,
            "kind": "animation",
            "status": "ready",
            "preview_url": f"/assets/{quote(job_id)}/{quote(gp.name)}?v={int(gp.stat().st_mtime_ns)}",
            "sheet_url": f"/assets/{quote(job_id)}/{quote(sheet_p.name)}{sheet_v}" if sheet_p.is_file() else None,
            "uncleaned_sheet_url": unc_sheet_url,
            "alpha_island_cleanup": anim_json_data.get("alphaIslandCleanup"),
            "board_url": f"/assets/{quote(job_id)}/{quote(board_p.name)}{board_v}" if board_p.is_file() else None,
            "synced_audio_url": synced_wav_url,
            "synced_audio_kit_id": anim_json_data.get("syncedAudioKitId"),
            "video_backend": rec.get("video_backend") or "wan2.2",
            "frames": int(anim_json_data.get("frameCount") or len(anim_json_data.get("frames") or []) or rec.get("frame_count") or 0) or None,
            "cols": int(anim_json_data.get("columns") or 0) or None,
            "rows": int(anim_json_data.get("rows") or 0) or None,
            "fps": int(anim_json_data.get("fps") or rec.get("fps") or 0) or None,
            "gen_s": rec.get("gen_s"),
            "cutout_s": rec.get("pack_s"),
            "total_s": rec.get("total_s"),
            "motion_diff": rec.get("meanPeakMotionDiff"),
            "moved_pct": rec.get("pctMovedPixelsGt15"),
            "seed": rec.get("seed"),
            "anim_mode": rec.get("anim_mode"),
            "file": gp.name,
            "mtime": gp.stat().st_mtime,
        }

    final_cutouts: dict[str, Path] = {}
    raw_candidates: dict[str, Path] = {}
    cutout_re = re.compile(r"^(.+?)_(concept|style|variant|fast|import)_(nvfp4|q4|q6|src|auto)_s(-?\d+)_(rgba|pixel\d+)_(\d+)\.png$")
    raw_re = re.compile(r"^(.+?)_(concept|style|variant|fast|import)_(nvfp4|q4|q6|src|auto)_s(-?\d+)\.png$")

    for p in pngs:
        if p.name.startswith("_") or p.name.endswith(("_sheet.png", "_sheet_uncleaned.png", "_frames_board.png", "_facing_left.png")):
            continue
        if "_rr" in p.stem:
            continue
        m_cut = cutout_re.match(p.name)
        if m_cut:
            final_cutouts[m_cut.group(1)] = p
            continue
        m_raw = raw_re.match(p.name)
        if m_raw:
            raw_candidates[m_raw.group(1)] = p

    seen_stills = sorted(set(final_cutouts) | set(raw_candidates))
    for name in seen_stills:
        cut_p = final_cutouts.get(name)
        raw_p = raw_candidates.get(name)
        rec = summary_by_name.get(name, {})
        mitem = manifest_items_by_name.get(name, {})
        disp = cut_p or raw_p
        if disp is None:
            continue
        is_cut = cut_p is not None
        item_cutout = str(mitem.get("cutout") or rec.get("cutout") or default_cutout or "birefnet").strip().lower()
        is_ready = is_cut or (item_cutout == "none" and raw_p is not None)
        assets_map[f"still:{name}"] = {
            "id": f"still:{name}",
            "name": name,
            "kind": "still",
            "cutout": item_cutout,
            **({"asset_category": default_asset_category} if default_asset_category else {}),
            "status": "ready" if is_ready else "raw_sampled",
            "file": disp.name,
            "preview_url": f"/assets/{quote(job_id)}/{quote(disp.name)}?v={int(disp.stat().st_mtime_ns)}",
            "raw_url": f"/assets/{quote(job_id)}/{quote(raw_p.name)}?v={int(raw_p.stat().st_mtime_ns)}" if raw_p else None,
            "prompt": mitem.get("prompt", ""),
            "quant": rec.get("quant", "nvfp4"),
            "seed": rec.get("seed") if rec.get("seed") is not None else mitem.get("seed"),
            "orig_seed": rec.get("orig_seed"),
            "batch_size": rec.get("batch_size", 1),
            "gen_s": rec.get("gen_s"),
            "cutout_s": rec.get("cutout_s"),
            "total_s": rec.get("total_s"),
            "foreground_pct": rec.get("foreground_pct"),
            "clipped_edges": rec.get("clipped_edges", []),
            "edge_clipped": bool(rec.get("edge_clipped", False)),
            "rerolled": bool(rec.get("rerolled", False)),
            "mtime": disp.stat().st_mtime,
        }

    order_idx = {nm: idx for idx, nm in enumerate(manifest_names)}
    assets = sorted(assets_map.values(), key=lambda a: (order_idx.get(a["name"], 999999), a["mtime"]))
    reviews = _load_review_sync(job_id)
    qa_summary, qa_assets = _load_qa_sync(job_dir)
    review_counts = {"approved": 0, "rejected": 0, "pending": 0}
    for asset in assets:
        rv = reviews.get(asset["id"], {})
        rstate = rv.get("state")
        if rstate not in VALID_REVIEW_STATES:
            rstate = "pending"
        asset["review_state"] = rstate
        asset["review_note"] = str(rv.get("note") or "")
        updated_by_raw = rv.get("updated_by")
        asset["review_updated_by"] = updated_by_raw
        asset["review_updated_at"] = rv.get("updated_at")
        asset["approval_source"] = (
            "human"
            if updated_by_raw in ("user", "human")
            else ("agent" if updated_by_raw else None)
        )
        asset["agent_recommendation"] = rv.get("agent_recommendation") if isinstance(rv.get("agent_recommendation"), dict) else None
        review_counts[rstate] += 1

        qa = qa_assets.get(asset["id"])
        if isinstance(qa, dict):
            asset["qa_score"] = qa.get("qa_score")
            asset["qa_grade"] = qa.get("qa_grade")
            asset["technical_grade"] = qa.get("technical_grade") or qa.get("qa_grade")
            asset["human_review_required"] = bool(qa.get("human_review_required", True))
            asset["qa_advisory"] = qa.get("qa_advisory")
            asset["qa_flags"] = qa.get("qa_flags", [])
            asset["qa_metrics"] = qa.get("qa_metrics", {})
        else:
            asset["qa_score"] = None
            asset["qa_grade"] = None
            asset["technical_grade"] = None
            asset["human_review_required"] = True
            asset["qa_advisory"] = None
            asset["qa_flags"] = []
            asset["qa_metrics"] = {}
    log_tail: list[str] = []
    worker_log_path = job_dir / "worker.log"
    if worker_log_path.is_file():
        try:
            log_tail = [ln for ln in worker_log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][-30:]
        except Exception:
            log_tail = []

    out = {
        "job_id": job_id,
        "summary": summary,
        "manifest_meta": manifest_meta,
        "review_counts": review_counts,
        "qa_summary": qa_summary,
        "log_tail": log_tail,
        "assets": assets,
    }
    with _JOB_SCAN_CACHE_LOCK:
        if len(_JOB_SCAN_CACHE) >= 64 and cache_key not in _JOB_SCAN_CACHE:
            _JOB_SCAN_CACHE.pop(next(iter(_JOB_SCAN_CACHE)), None)
        _JOB_SCAN_CACHE[cache_key] = (sig, copy.deepcopy(out))
    return out


def _list_jobs_sync() -> list[dict[str, Any]]:
    if not JOBS_ROOT.is_dir():
        return []
    dirs: list[tuple[float, Path]] = []
    with os.scandir(JOBS_ROOT) as it:
        for entry in it:
            try:
                if entry.name.startswith("_") or not entry.is_dir(follow_symlinks=False):
                    continue
                dirs.append((entry.stat(follow_symlinks=False).st_mtime, Path(entry.path)))
            except OSError:
                continue
    dirs.sort(key=lambda pair: pair[0], reverse=True)
    jobs: list[dict[str, Any]] = []
    for mtime, d in dirs[:40]:
        sp = d / "batch_summary.json"
        has_summary = sp.is_file()
        rec: dict[str, Any] = {
            "job_id": d.name,
            "mtime": mtime,
            "has_summary": has_summary,
            "stills_count": 0,
            "fusions_count": 0,
            "anims_count": 0,
            "wall_total_s": None,
            "reroll_count": 0,
        }
        if has_summary:
            try:
                s = json.loads(sp.read_text(encoding="utf-8"))
                rec["stills_count"] = s.get("stills_count", 0)
                rec["fusions_count"] = s.get("fusions_count", 0)
                rec["anims_count"] = s.get("anims_count", 0)
                rec["wall_total_s"] = s.get("wall_total_s")
                rec["reroll_count"] = s.get("reroll_count", 0)
            except Exception:
                pass
        jobs.append(rec)
    return jobs


def _infer_queue_model_family(item: dict[str, Any]) -> str:
    """Classify a queued job into its dominant GPU model family for cache coalescing."""
    explicit = str(item.get("model_family") or "").strip().lower()
    if explicit:
        return explicit
    kind = str(item.get("kind") or "").strip().lower()
    if kind in {"fusions", "character_kit", "directional_character"}:
        return "qwen_edit"
    if kind in {"animations", "vfx_kit"}:
        return "wan22"
    if kind == "audio_kit":
        return "audio"
    if kind == "stills":
        if str(item.get("tier") or "").strip().lower() == "fast":
            return "klein_fast"
        mpath_raw = item.get("manifest_path")
        if mpath_raw:
            try:
                mpath = Path(str(mpath_raw))
                if mpath.is_file():
                    mdata = json.loads(mpath.read_text(encoding="utf-8"))
                    stills = mdata.get("stills") or []
                    if any(str(s.get("mode") or "").lower() == "fast" for s in stills):
                        return "klein_fast"
                    if any(str(s.get("mode") or "").lower() in {"style", "variant"} for s in stills):
                        return "qwen_edit"
            except Exception:
                pass
        return "qwen_nvfp4"
    return "qwen_nvfp4"


def _pick_next_queued_item(
    queue_items: list[dict[str, Any]],
    last_family: str | None = None,
) -> dict[str, Any] | None:
    """Pick next queued job matching last_family first (FIFO within family) to avoid model reloads."""
    queued = [it for it in queue_items if it.get("status") == "queued"]
    if not queued:
        return None
    if last_family:
        for it in queued:
            if _infer_queue_model_family(it) == last_family:
                return it
    return queued[0]


def _is_coalescable_gpu_wan_dir(item: dict[str, Any]) -> bool:
    if str(item.get("kind") or "").strip().lower() != "directional_character":
        return False
    extra = [str(x) for x in (item.get("extra_args") or [])]
    if "--only-directions" in extra or "--stage-only" in extra:
        return False
    try:
        idx = extra.index("--anim-mode")
    except ValueError:
        return False
    return (idx + 1) < len(extra) and extra[idx + 1].strip().lower() == "gpu_wan"


def _collect_coalescable_dir_batch(
    queue_items: list[dict[str, Any]],
    first_item: dict[str, Any],
    max_batch: int = 8,
) -> list[dict[str, Any]]:
    """Group queued gpu_wan directional_character jobs within the same project to run all Stage A then all Stage B."""
    if not _is_coalescable_gpu_wan_dir(first_item):
        return [first_item]
    first_proj = str(first_item.get("project_id") or "").strip()
    if not first_proj:
        return [first_item]
    batch = [first_item]
    limit = max(2, int(max_batch))
    for it in queue_items:
        if it is first_item or it.get("status") != "queued":
            continue
        if str(it.get("project_id") or "").strip() != first_proj:
            continue
        if _is_coalescable_gpu_wan_dir(it):
            batch.append(it)
            if len(batch) >= limit:
                break
    return batch if len(batch) >= 2 else [first_item]


def _manifest_anim_info(item: dict[str, Any]) -> tuple[list[str], str] | None:
    if str(item.get("kind") or "").strip().lower() != "animations":
        return None
    mpath = Path(str(item.get("manifest_path") or ""))
    if not mpath.is_file():
        return None
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        anims = data.get("animations")
        if not isinstance(anims, list) or len(anims) < 1:
            return None
        names = [str(a.get("name") or "") for a in anims if isinstance(a, dict)]
        first_start = next((str(a.get("start") or "").strip() for a in anims if isinstance(a, dict) and str(a.get("start") or "").strip()), "")
        start_parent = str(Path(first_start).parent) if first_start else ""
        return names, start_parent
    except Exception:
        return None


def _is_coalescable_anim_item(item: dict[str, Any]) -> bool:
    return _manifest_anim_info(item) is not None


def _collect_coalescable_anim_batch(
    queue_items: list[dict[str, Any]],
    first_item: dict[str, Any],
    max_batch: int = 6,
) -> list[dict[str, Any]]:
    """Group queued animation jobs within the same project into one two-phase Wan batch to avoid reloading 14B UNETs per clip."""
    first_info = _manifest_anim_info(first_item)
    if first_info is None:
        return [first_item]
    first_names, first_start_parent = first_info
    first_proj = str(first_item.get("project_id") or "").strip()
    if not first_proj and not first_start_parent:
        return [first_item]
    used_names = {n for n in first_names if n}
    batch = [first_item]
    limit = max(2, int(max_batch))
    for it in queue_items:
        if it is first_item or it.get("status") != "queued":
            continue
        if str(it.get("project_id") or "").strip() != first_proj:
            continue
        it_info = _manifest_anim_info(it)
        if it_info is not None:
            it_names, it_start_parent = it_info
            if not first_proj and it_start_parent != first_start_parent:
                continue
            it_set = {n for n in it_names if n}
            if it_set & used_names:
                continue
            used_names.update(it_set)
            batch.append(it)
            if len(batch) >= limit:
                break
    return batch if len(batch) >= 2 else [first_item]


def _parse_vfx_extra_args(item: dict[str, Any]) -> dict[str, Any] | None:
    if str(item.get("kind") or "").strip().lower() != "vfx_kit":
        return None
    extra = [str(x) for x in (item.get("extra_args") or [])]
    if not extra or "--batch-spec" in extra or extra[0].startswith("-"):
        return None
    spec: dict[str, Any] = {
        "kit_id": extra[0],
        "seed": 13101,
        "tier": "pbr20",
        "generation_mode": "auto",
        "job_id": str(item.get("job_id") or ""),
        "summary_out": str(item.get("summary_path") or ""),
    }
    i = 1
    while i < len(extra):
        flag = extra[i]
        val = extra[i + 1] if (i + 1) < len(extra) else ""
        if flag == "--seed" and val:
            spec["seed"] = int(val)
            i += 2
        elif flag == "--tier" and val:
            spec["tier"] = val
            i += 2
        elif flag == "--generation-mode" and val:
            spec["generation_mode"] = val
            i += 2
        elif flag == "--job-id" and val:
            spec["job_id"] = val
            i += 2
        elif flag == "--summary-out" and val:
            spec["summary_out"] = val
            i += 2
        else:
            i += 1
    return spec


def _collect_coalescable_vfx_batch(
    queue_items: list[dict[str, Any]],
    first_item: dict[str, Any],
    max_batch: int = 4,
) -> list[dict[str, Any]]:
    """Group queued single VFX kit jobs within the same project so their hero stills run in one micro-batched Qwen call."""
    if _parse_vfx_extra_args(first_item) is None:
        return [first_item]
    first_proj = str(first_item.get("project_id") or "").strip()
    if not first_proj:
        return [first_item]
    batch = [first_item]
    limit = max(2, int(max_batch))
    for it in queue_items:
        if it is first_item or it.get("status") != "queued":
            continue
        if str(it.get("project_id") or "").strip() != first_proj:
            continue
        if _parse_vfx_extra_args(it) is not None:
            batch.append(it)
            if len(batch) >= limit:
                break
    return batch if len(batch) >= 2 else [first_item]


class StudioState:
    def __init__(self) -> None:
        self.clients: set[web.WebSocketResponse] = set()
        self.telemetry: dict[str, Any] = {
            "available": False,
            "comfy_online": False,
            "birefnet_providers": _check_birefnet_providers(),
            "models": _check_models_status(),
        }
        self.comfy: dict[str, Any] = {
            "ws_connected": False,
            "queue_remaining": 0,
            "active_prompt_id": None,
            "active_node": None,
            "active_node_label": "Idle",
            "step_value": 0,
            "step_max": 0,
            "step_it_s": None,
            "last_error": None,
        }
        self._node_map_prompt_id: str | None = None
        self._node_labels: dict[str, str] = {}
        self._progress_t0: float | None = None
        self._progress_v0: int = 0
        self._models_cache_ts: float = time.monotonic()
        self._gpu_cache: dict[str, Any] = dict(self.telemetry)
        self._has_polled_gpu: bool = False
        self.job_lock = asyncio.Lock()
        self.gpu_interactive_lock = asyncio.Lock()
        self.gpu_interactive_active: str | None = None
        self.active_proc: asyncio.subprocess.Process | None = None
        self.active_run_token: str | None = None
        self.comfy_draining: bool = False
        self.warm_worker_proc: asyncio.subprocess.Process | None = None
        self._warm_worker_lock = asyncio.Lock()
        self.job: dict[str, Any] = {
            "running": False,
            "job_id": None,
            "project_id": None,
            "kind": None,
            "stage": "idle",
            "stage_detail": "Ready",
            "started_at": None,
            "elapsed_s": 0.0,
            "items_total": 0,
            "items_done": 0,
            "reroll_count": 0,
            "exit_code": None,
            "error": None,
            "log_tail": [],
        }
        self.logs: deque[str] = deque(maxlen=250)
        self.http: aiohttp.ClientSession | None = None
        self.tasks: list[asyncio.Task] = []
        self.queue_paused: bool = False
        self.queue_items: list[dict[str, Any]] = []
        self.last_model_family: str | None = None
        self.queue_event = asyncio.Event()
        self._cancel_requested: bool = False
        self._load_queue_state()

    def _load_queue_state(self) -> None:
        if not QUEUE_FILE.is_file():
            return
        try:
            raw = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
            self.queue_paused = bool(raw.get("paused", False))
            loaded = raw.get("items", [])
            if not isinstance(loaded, list):
                loaded = []
            changed = False
            now = time.time()
            for it in loaded:
                if isinstance(it, dict):
                    if it.get("status") == "running":
                        it["status"] = "interrupted"
                        it["ended_at"] = now
                        it["error"] = "Interrupted by container restart"
                        _reconcile_kit_status_for_job_sync(
                            str(it.get("kind") or ""),
                            it.get("extra_args"),
                            "interrupted",
                            error_msg="Interrupted by container restart",
                        )
                        changed = True
                    self.queue_items.append(it)
            if changed:
                self._save_queue_state()
        except Exception:
            self.queue_items = []

    def _persist_terminal_items(self) -> None:
        for it in self.queue_items:
            if it.get("status") not in {"complete", "failed", "cancelled"} or it.get("_state_persisted"):
                continue
            jid = str(it.get("job_id") or "").strip()
            if not jid or not SAFE_ID_RE.match(jid):
                continue
            try:
                jdir = _safe_job_dir(jid)
                jdir.mkdir(parents=True, exist_ok=True)
                state_doc = {
                    "job_id": jid,
                    "project_id": it.get("project_id"),
                    "kind": it.get("kind"),
                    "status": it.get("status"),
                    "exit_code": it.get("exit_code"),
                    "error": it.get("error"),
                    "created_at": it.get("created_at"),
                    "started_at": it.get("started_at"),
                    "ended_at": it.get("ended_at"),
                }
                _write_json_atomic(jdir / "job_state.json", state_doc)
                it["_state_persisted"] = True
            except Exception:
                pass

    def _prepare_queue_payload(self) -> dict[str, Any]:
        self._persist_terminal_items()
        active_or_queued = [it for it in self.queue_items if it.get("status") in {"queued", "running"}]
        history = [it for it in self.queue_items if it.get("status") not in {"queued", "running"}]
        keep_hist = max(0, 60 - len(active_or_queued))
        keep = (history[-keep_hist:] if keep_hist > 0 else []) + active_or_queued
        keep.sort(key=lambda it: float(it.get("created_at") or 0.0))
        self.queue_items = keep
        return copy.deepcopy({"paused": self.queue_paused, "items": self.queue_items})

    def _save_queue_state(self) -> None:
        _write_json_atomic(QUEUE_FILE, self._prepare_queue_payload())

    async def _save_queue_state_async(self) -> None:
        payload = self._prepare_queue_payload()
        await asyncio.to_thread(_write_json_atomic, QUEUE_FILE, payload)

    def queue_snapshot(self, project_id: str | None = None) -> dict[str, Any]:
        active = next((it for it in self.queue_items if it.get("status") == "running"), None)
        queued = [it for it in self.queue_items if it.get("status") == "queued"]
        pos_map = {str(it.get("job_id") or ""): idx for idx, it in enumerate(queued, start=1)}
        clean_pid = str(project_id or "").strip()
        source_items = (
            [it for it in self.queue_items if str(it.get("project_id") or "").strip() == clean_pid]
            if clean_pid
            else self.queue_items
        )
        annotated_items: list[dict[str, Any]] = []
        for it in source_items[-40:]:
            cp = copy.deepcopy(it)
            jid = str(cp.get("job_id") or "")
            if cp.get("status") == "queued":
                cp["queue_position"] = pos_map.get(jid)
            elif cp.get("status") == "running":
                cp["queue_position"] = 0
            else:
                cp["queue_position"] = None
            annotated_items.append(cp)
        active_jid = active["job_id"] if active else (self.job.get("job_id") if self.job.get("running") else None)
        active_pid = active.get("project_id") if active else (self.job.get("project_id") if self.job.get("running") else None)
        snap: dict[str, Any] = {
            "paused": self.queue_paused,
            "active_job_id": active_jid,
            "active_job_project_id": active_pid,
            "gpu_interactive_active": self.gpu_interactive_active,
            "queued_count": len(queued),
            "items": annotated_items,
        }
        if clean_pid:
            snap["project_id"] = clean_pid
            snap["project_queued_count"] = sum(
                1 for it in queued if str(it.get("project_id") or "").strip() == clean_pid
            )
        return snap

    async def broadcast(self, event_type: str, payload: Any) -> None:
        if not self.clients:
            return
        msg = json.dumps({"type": event_type, "data": payload})
        dead: list[web.WebSocketResponse] = []
        for ws in list(self.clients):
            try:
                await ws.send_str(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def snapshot(self) -> dict[str, Any]:
        if self.job["running"] and self.job["started_at"]:
            self.job["elapsed_s"] = round(time.time() - self.job["started_at"], 1)
        return {
            "server_version": STUDIO_VERSION,
            "schema_version": SCHEMA_VERSION,
            "capabilities": _studio_capabilities(),
            "telemetry": self.telemetry,
            "comfy": self.comfy,
            "job": self.job,
            "queue": self.queue_snapshot(),
            "logs": list(self.logs),
            "profiles": _cached_dir_list("profiles", PROFILES_DIR, None, _list_profiles),
            "jobs": _cached_dir_list("jobs", JOBS_ROOT, "batch_summary.json", _list_jobs_sync),
            "projects": _cached_dir_list("projects", PROJECTS_ROOT, "project.json", projects.list_projects, PROJECTS_ROOT),
            "ui_kits": _cached_dir_list("ui_kits", UI_KITS_ROOT, "ui_kit.json", ui_kit.list_ui_kits, UI_KITS_ROOT),
            "ui_layouts": _cached_dir_list("ui_layouts", UI_LAYOUTS_ROOT, "layout.json", ui_layout_builder.list_ui_layouts, UI_LAYOUTS_ROOT),
            "ui_presets": _cached_dir_list(
                "ui_presets",
                UI_PRESETS_DIR,
                None,
                ui_kit.list_presets,
                UI_PRESETS_DIR,
                CUSTOM_UI_PRESETS_DIR,
                extra_roots=(CUSTOM_UI_PRESETS_DIR,),
            ),
            "world_kits": _cached_dir_list("world_kits", WORLD_KITS_ROOT, "world_kit.json", world_kit.list_world_kits, WORLD_KITS_ROOT),
            "vfx_kits": _cached_dir_list("vfx_kits", VFX_KITS_ROOT, "vfx_kit.json", vfx_kit.list_vfx_kits, VFX_KITS_ROOT),
            "audio_kits": _cached_dir_list("audio_kits", AUDIO_KITS_ROOT, "audio_kit.json", audio_kit.list_audio_kits, AUDIO_KITS_ROOT),
            "voice_identities": _cached_dir_list(
                "voice_identities",
                VOICE_IDENTITIES_ROOT,
                "voice_identity.json",
                voice_identity.list_voice_identities,
                VOICE_IDENTITIES_ROOT,
            ),
            "directional_kits": _cached_dir_list(
                "directional_kits",
                DIRECTIONAL_KITS_ROOT,
                "directional_kit.json",
                directional_character.list_directional_kits,
                DIRECTIONAL_KITS_ROOT,
            ),
            "animation_rigs": _cached_dir_list("animation_rigs", ANIMATION_RIGS_ROOT, "rig.json", animation_rig.list_rigs, ANIMATION_RIGS_ROOT),
            "video_workflows": video_workflow_adapters.list_video_workflows(output_root=OUTPUT_ROOT, probe_comfy=False),
            "modular_characters": _cached_dir_list(
                "modular_characters",
                MODULAR_CHARS_ROOT,
                "modular_character.json",
                modular_character.list_modular_characters,
                MODULAR_CHARS_ROOT,
            ),
            "scenes": _cached_dir_list("scenes", SCENES_ROOT, "scene.json", scene_assembler.list_scenes, SCENES_ROOT),
            "approval_provenance": {
                "mode": "server_cookie_enforced",
                "cookie_name": HUMAN_SESSION_COOKIE,
                "cookie_httponly": True,
                "spoof_protected": True,
            },
        }

    async def _refresh_node_labels(self, prompt_id: str) -> None:
        if not self.http or prompt_id == self._node_map_prompt_id:
            return
        try:
            async with self.http.get(f"{COMFYUI_URL}/queue", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                if resp.status == 200:
                    q = await resp.json()
                    for entry in q.get("queue_running", []):
                        if len(entry) >= 3 and entry[1] == prompt_id and isinstance(entry[2], dict):
                            self._node_labels = {
                                nid: str(spec.get("class_type", nid))
                                for nid, spec in entry[2].items()
                                if isinstance(spec, dict)
                            }
                            self._node_map_prompt_id = prompt_id
                            return
        except Exception:
            pass

    async def telemetry_loop(self) -> None:
        while True:
            active = bool(self.clients or self.job["running"])
            comfy_online = bool(self.comfy.get("ws_connected") or getattr(self, "_comfy_http_online", False))
            comfy_vram: dict[str, Any] = {}
            if self.http and (active or not self._has_polled_gpu):
                try:
                    async with self.http.get(f"{COMFYUI_URL}/system_stats", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                        comfy_online = (resp.status == 200)
                        self._comfy_http_online = comfy_online
                        if comfy_online:
                            stats = await resp.json()
                            devs = stats.get("devices") or []
                            if devs and isinstance(devs[0], dict):
                                tot = int(devs[0].get("vram_total") or 0)
                                free = int(devs[0].get("vram_free") or 0)
                                if tot > 0:
                                    comfy_vram = {
                                        "available": True,
                                        "gpu_name": str(devs[0].get("name") or "GPU"),
                                        "vram_used_mb": max(0, (tot - free) // (1024 * 1024)),
                                        "vram_total_mb": tot // (1024 * 1024),
                                    }
                except Exception:
                    comfy_online = False
                    self._comfy_http_online = False

            if active or not self._has_polled_gpu:
                gpu = await _query_nvidia_smi()
                if not gpu.get("available") and comfy_vram.get("available"):
                    gpu = comfy_vram
                self._gpu_cache = gpu
                self._has_polled_gpu = True
            else:
                gpu = self._gpu_cache

            now_m = time.monotonic()
            models_status = self.telemetry.get("models")
            if models_status is None or (now_m - self._models_cache_ts) >= 30.0:
                models_status = await asyncio.to_thread(_check_models_status)
                self._models_cache_ts = now_m

            biref_provs = self.telemetry.get("birefnet_providers")
            if not biref_provs:
                biref_provs = await asyncio.to_thread(_check_birefnet_providers)

            self.telemetry = {
                **gpu,
                "comfy_online": comfy_online,
                "birefnet_providers": biref_provs,
                "models": models_status,
            }
            if self.job["running"] and self.job["started_at"]:
                self.job["elapsed_s"] = round(time.time() - self.job["started_at"], 1)
                await self.broadcast("job", self.job)
            if self.clients:
                await self.broadcast("telemetry", self.telemetry)
            await asyncio.sleep(1.5 if active else 5.0)

    async def comfy_ws_loop(self) -> None:
        ws_endpoint = f"{_ws_url(COMFYUI_URL)}/ws?clientId=studio-ui-monitor"
        while True:
            try:
                assert self.http is not None
                async with self.http.ws_connect(ws_endpoint, heartbeat=20) as ws:
                    self.comfy["ws_connected"] = True
                    await self.broadcast("comfy", self.comfy)
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            pkt = json.loads(msg.data)
                        except Exception:
                            continue
                        mtype = pkt.get("type")
                        data = pkt.get("data", {})
                        if mtype == "status":
                            qinfo = data.get("status", {}).get("exec_info", {})
                            self.comfy["queue_remaining"] = int(qinfo.get("queue_remaining", 0))
                        elif mtype == "execution_start":
                            pid = data.get("prompt_id")
                            self.comfy["active_prompt_id"] = pid
                            self.comfy["step_value"] = 0
                            self.comfy["step_max"] = 0
                            self.comfy["step_it_s"] = None
                            self.comfy["last_error"] = None
                            self._progress_t0 = None
                            if pid:
                                await self._refresh_node_labels(pid)
                        elif mtype == "executing":
                            node = data.get("node")
                            pid = data.get("prompt_id")
                            if node is None:
                                self.comfy["active_node"] = None
                                self.comfy["active_node_label"] = "Idle"
                                self.comfy["step_value"] = 0
                                self.comfy["step_max"] = 0
                                self.comfy["step_it_s"] = None
                                self._progress_t0 = None
                            else:
                                if pid and pid != self._node_map_prompt_id:
                                    await self._refresh_node_labels(pid)
                                self.comfy["active_node"] = str(node)
                                self.comfy["active_node_label"] = self._node_labels.get(str(node), f"Node {node}")
                        elif mtype == "progress":
                            val = int(data.get("value", 0))
                            mx = int(data.get("max", 0))
                            now = time.perf_counter()
                            if val <= 1 or self._progress_t0 is None or val < self._progress_v0:
                                self._progress_t0 = now
                                self._progress_v0 = val
                                it_s = None
                            else:
                                dt = max(1e-3, now - self._progress_t0)
                                dv = val - self._progress_v0
                                it_s = round(dv / dt, 2) if dv > 0 else None
                            self.comfy["step_value"] = val
                            self.comfy["step_max"] = mx
                            if it_s is not None:
                                self.comfy["step_it_s"] = it_s
                        elif mtype == "execution_error":
                            self.comfy["last_error"] = str(data.get("exception_message") or "ComfyUI error")
                        await self.broadcast("comfy", self.comfy)
            except asyncio.CancelledError:
                raise
            except Exception:
                self.comfy["ws_connected"] = False
                await self.broadcast("comfy", self.comfy)
                await asyncio.sleep(2.0)

    def _update_stage_from_line(self, line: str) -> bool:
        """Update job stage & return True if new asset files may have landed."""
        refresh = False
        if "[Batch:stills:Encode]" in line or "[Batch:fusions:Encode]" in line or "[Batch:WanEncode]" in line:
            self.job["stage"] = "encode"
            self.job["stage_detail"] = line
        elif "[Batch:stills b=" in line or "[Batch:fusions " in line and "cut]" not in line:
            self.job["stage"] = "sample"
            self.job["stage_detail"] = line
        elif "[Batch:WanHigh" in line or "[VideoAdapter]" in line or "[MiniMaxH3]" in line or "[VideoBackend]" in line:
            self.job["stage"] = "wan_high"
            self.job["stage_detail"] = line
        elif "[Batch:WanLow" in line:
            self.job["stage"] = "wan_low"
            self.job["stage_detail"] = line
        elif "[BiRefNet]" in line or "[Batch:stills cut]" in line or "[Batch:fusions cut]" in line:
            if self.job.get("kind") in ("stills", "fusions") and self.job["stage"] != "reroll":
                self.job["stage"] = "cutout"
            elif self.job.get("kind") == "animations":
                self.job["stage"] = "pack"
            self.job["stage_detail"] = line
            if "[Batch:stills cut]" in line or "[Batch:fusions cut]" in line:
                self.job["items_done"] = min(self.job["items_total"], int(self.job["items_done"]) + 1)
                refresh = True
        elif "[Batch:Pack" in line or "[Packer]" in line or "[AudioSync]" in line or "[WSOLA]" in line:
            self.job["stage"] = "pack"
            self.job["stage_detail"] = line
            if "[Batch:Pack" in line:
                self.job["items_done"] = min(self.job["items_total"], int(self.job["items_done"]) + 1)
                refresh = True
        elif "[AutoReroll" in line:
            self.job["stage"] = "reroll"
            self.job["stage_detail"] = line
            self.job["reroll_count"] = int(self.job.get("reroll_count", 0)) + 1
            refresh = True
        elif "[Batch Complete]" in line:
            self.job["stage"] = "complete"
            self.job["stage_detail"] = line
            self.job["items_done"] = self.job["items_total"]
            refresh = True
        elif line.startswith("[") and "CLIPTextEncode" not in line:
            self.job["stage_detail"] = line
        return refresh

    async def enqueue_batch_job(
        self,
        job_id: str,
        kind: str,
        items_total: int,
        manifest_path: Path,
        summary_path: Path,
        extra_args: list[str],
        project_id: str | None = None,
    ) -> dict[str, Any]:
        clean_pid = str(project_id).strip() if project_id is not None else ""
        async with self.job_lock:
            item = {
                "job_id": job_id,
                "project_id": clean_pid or None,
                "kind": kind,
                "items_total": items_total,
                "manifest_path": str(manifest_path),
                "summary_path": str(summary_path),
                "extra_args": list(extra_args),
                "status": "queued",
                "created_at": time.time(),
                "started_at": None,
                "ended_at": None,
                "exit_code": None,
                "error": None,
            }
            self.queue_items.append(item)
            await self._save_queue_state_async()
            queued = [it for it in self.queue_items if it.get("status") == "queued"]
            q_pos = next((idx for idx, it in enumerate(queued, start=1) if it["job_id"] == job_id), len(queued))
            running_now = bool(self.job.get("running"))
            jobs_ahead = max(0, q_pos - 1) + (1 if running_now else 0)
            active_jid = self.job.get("job_id") if running_now else None
            active_pid = self.job.get("project_id") if running_now else None
            q_snap = self.queue_snapshot()
            if not self.queue_paused:
                self.queue_event.set()
        await self.broadcast("queue", q_snap)
        jobs = await asyncio.to_thread(_list_jobs_sync)
        await self.broadcast("jobs_list", jobs)
        q_status = "paused" if self.queue_paused else ("queued" if running_now or q_pos > 1 else "starting")
        return {
            "queue_status": q_status,
            "queue_position": q_pos,
            "jobs_ahead": jobs_ahead,
            "active_job_id": active_jid,
            "active_job_project_id": active_pid,
        }

    async def queue_worker_loop(self) -> None:
        while True:
            await self.queue_event.wait()
            while True:
                async with self.gpu_interactive_lock:
                    async with self.job_lock:
                        if self.queue_paused:
                            self.queue_event.clear()
                            break
                        next_item = _pick_next_queued_item(self.queue_items, self.last_model_family)
                        if next_item is None:
                            self.queue_event.clear()
                            break
                        batch = _collect_coalescable_dir_batch(self.queue_items, next_item)
                        coalesced_dir = len(batch) >= 2
                        anim_batch = _collect_coalescable_anim_batch(self.queue_items, next_item) if not coalesced_dir else [next_item]
                        coalesced_anim = len(anim_batch) >= 2
                        vfx_batch = (
                            _collect_coalescable_vfx_batch(self.queue_items, next_item)
                            if not (coalesced_dir or coalesced_anim)
                            else [next_item]
                        )
                        coalesced_vfx = len(vfx_batch) >= 2
                        active_batch = batch if coalesced_dir else (anim_batch if coalesced_anim else (vfx_batch if coalesced_vfx else [next_item]))
                        self.last_model_family = (
                            "wan22" if (coalesced_dir or coalesced_anim) else _infer_queue_model_family(next_item)
                        )
                        self._cancel_requested = False
                        self.active_run_token = uuid.uuid4().hex
                        now_ts = time.time()
                        for bit in active_batch:
                            bit["status"] = "running"
                            bit["started_at"] = now_ts
                            bit.pop("_state_persisted", None)
                        await self._save_queue_state_async()
                        self.logs.clear()
                        first_it = active_batch[0]
                        self.job = {
                            "running": True,
                            "job_id": first_it["job_id"],
                            "project_id": first_it.get("project_id"),
                            "kind": (
                                "directional_character"
                                if coalesced_dir
                                else ("animations" if coalesced_anim else ("vfx_kit" if coalesced_vfx else next_item["kind"]))
                            ),
                            "stage": "encode",
                            "stage_detail": (
                                f"[Coalesced Stage A 1/{len(batch)}] {first_it['job_id']}"
                                if coalesced_dir
                                else (
                                    f"[Coalesced Wan Batch {len(anim_batch)} clips] {first_it['job_id']}"
                                    if coalesced_anim
                                    else (
                                        f"[Coalesced VFX Batch {len(vfx_batch)} kits] {first_it['job_id']}"
                                        if coalesced_vfx
                                        else f"Starting {next_item['kind']} batch ({next_item['items_total']} items)..."
                                    )
                                )
                            ),
                            "started_at": now_ts,
                            "elapsed_s": 0.0,
                            "items_total": sum(int(it.get("items_total") or 1) for it in active_batch) if (coalesced_anim or coalesced_vfx) else first_it["items_total"],
                            "items_done": 0,
                            "reroll_count": 0,
                            "exit_code": None,
                            "error": None,
                            "log_tail": [],
                        }
                        q_snap = self.queue_snapshot()
                await self.broadcast("queue", q_snap)
                await self.broadcast("job", self.job)

                try:
                    await asyncio.to_thread(ai_inpaint._release_cached_birefnet)
                    if coalesced_dir or coalesced_anim or coalesced_vfx or next_item["kind"] != "audio_kit":
                        await _unload_audio_service_best_effort(self)
                    if coalesced_dir:
                        reconciled_kinds: set[str] = set()
                        try:
                            stage_a_passed: list[dict[str, Any]] = []
                            for b_idx, bit in enumerate(batch, start=1):
                                if self._cancel_requested:
                                    now_c = time.time()
                                    cancel_list = [*stage_a_passed, *batch[b_idx - 1 :]]
                                    async with self.job_lock:
                                        for rem in cancel_list:
                                            rem["status"] = "cancelled"
                                            rem["ended_at"] = now_c
                                        await self._save_queue_state_async()
                                    for rem in cancel_list:
                                        rk = await asyncio.to_thread(
                                            _reconcile_kit_status_for_job_sync,
                                            str(rem.get("kind") or ""),
                                            rem.get("extra_args"),
                                            "cancelled",
                                            "Cancelled by user",
                                        )
                                        if rk:
                                            reconciled_kinds.add(rk)
                                    await self.broadcast("queue", self.queue_snapshot())
                                    stage_a_passed = []
                                    break
                                async with self.job_lock:
                                    self.job = {
                                        "running": True,
                                        "job_id": bit["job_id"],
                                        "project_id": bit.get("project_id"),
                                        "kind": "directional_character",
                                        "stage": "encode",
                                        "stage_detail": f"[Coalesced Stage A {b_idx}/{len(batch)}] {bit['job_id']}",
                                        "started_at": bit["started_at"],
                                        "elapsed_s": round(time.time() - float(bit["started_at"]), 1),
                                        "items_total": bit["items_total"],
                                        "items_done": 0,
                                        "reroll_count": 0,
                                        "exit_code": None,
                                        "error": None,
                                        "log_tail": [],
                                    }
                                await self.broadcast("job", self.job)
                                cmd_a = [sys.executable, "-u", str(GENERATE_DIRECTIONAL_PY), *bit["extra_args"], "--stage-only", "a"]
                                await self._monitor_subprocess(bit["job_id"], cmd_a, keep_running=True)
                                if self.job.get("stage") == "cancelled":
                                    now_c = time.time()
                                    cancel_list = [*stage_a_passed, *batch[b_idx - 1 :]]
                                    async with self.job_lock:
                                        bit["ended_at"] = now_c
                                        bit["exit_code"] = self.job.get("exit_code")
                                        bit["status"] = "cancelled"
                                        for rem in cancel_list:
                                            if rem is not bit:
                                                rem["status"] = "cancelled"
                                                rem["ended_at"] = now_c
                                        await self._save_queue_state_async()
                                    for rem in cancel_list:
                                        rk = await asyncio.to_thread(
                                            _reconcile_kit_status_for_job_sync,
                                            str(rem.get("kind") or ""),
                                            rem.get("extra_args"),
                                            "cancelled",
                                            "Cancelled by user",
                                        )
                                        if rk:
                                            reconciled_kinds.add(rk)
                                    await self.broadcast("queue", self.queue_snapshot())
                                    stage_a_passed = []
                                    break
                                if self.job.get("exit_code") == 0:
                                    stage_a_passed.append(bit)
                                else:
                                    err_str = str(self.job.get("error") or "Stage A failed")
                                    async with self.job_lock:
                                        bit["ended_at"] = time.time()
                                        bit["exit_code"] = self.job.get("exit_code")
                                        bit["error"] = self.job.get("error")
                                        bit["status"] = "failed"
                                        await self._save_queue_state_async()
                                    rk = await asyncio.to_thread(
                                        _reconcile_kit_status_for_job_sync,
                                        str(bit.get("kind") or ""),
                                        bit.get("extra_args"),
                                        "failed",
                                        err_str,
                                    )
                                    if rk:
                                        reconciled_kinds.add(rk)
                                    await self.broadcast("queue", self.queue_snapshot())

                            for b_idx, bit in enumerate(stage_a_passed, start=1):
                                if self._cancel_requested:
                                    async with self.job_lock:
                                        for rem in stage_a_passed[b_idx - 1 :]:
                                            rem["status"] = "cancelled"
                                            rem["ended_at"] = time.time()
                                        await self._save_queue_state_async()
                                    for rem in stage_a_passed[b_idx - 1 :]:
                                        rk = await asyncio.to_thread(
                                            _reconcile_kit_status_for_job_sync,
                                            str(rem.get("kind") or ""),
                                            rem.get("extra_args"),
                                            "cancelled",
                                            "Cancelled by user",
                                        )
                                        if rk:
                                            reconciled_kinds.add(rk)
                                    await self.broadcast("queue", self.queue_snapshot())
                                    break
                                async with self.job_lock:
                                    self.job = {
                                        "running": True,
                                        "job_id": bit["job_id"],
                                        "project_id": bit.get("project_id"),
                                        "kind": "directional_character",
                                        "stage": "wan_high",
                                        "stage_detail": f"[Coalesced Stage B {b_idx}/{len(stage_a_passed)}] {bit['job_id']}",
                                        "started_at": bit["started_at"],
                                        "elapsed_s": round(time.time() - float(bit["started_at"]), 1),
                                        "items_total": bit["items_total"],
                                        "items_done": 0,
                                        "reroll_count": 0,
                                        "exit_code": None,
                                        "error": None,
                                        "log_tail": [],
                                    }
                                await self.broadcast("job", self.job)
                                cmd_b = [sys.executable, "-u", str(GENERATE_DIRECTIONAL_PY), *bit["extra_args"], "--stage-only", "b"]
                                await self._monitor_subprocess(bit["job_id"], cmd_b, keep_running=True)
                                async with self.job_lock:
                                    bit["ended_at"] = time.time()
                                    bit["exit_code"] = self.job.get("exit_code")
                                    bit["error"] = self.job.get("error")
                                    if self.job.get("stage") == "cancelled":
                                        bit["status"] = "cancelled"
                                    elif bit["exit_code"] == 0:
                                        bit["status"] = "complete"
                                    else:
                                        bit["status"] = "failed"
                                    await self._save_queue_state_async()
                                    q_snap = self.queue_snapshot()
                                if bit["status"] in ("cancelled", "failed"):
                                    rk = await asyncio.to_thread(
                                        _reconcile_kit_status_for_job_sync,
                                        str(bit.get("kind") or ""),
                                        bit.get("extra_args"),
                                        str(bit["status"]),
                                        str(bit.get("error") or ""),
                                    )
                                    if rk:
                                        reconciled_kinds.add(rk)
                                await self.broadcast("queue", q_snap)
                        finally:
                            self.job["running"] = False
                            await self.broadcast("job", self.job)
                            if reconciled_kinds:
                                await _broadcast_reconciled_kinds(self, reconciled_kinds)
                        continue

                    if coalesced_anim:
                        coalesce_dir: Path | None = None
                        try:
                            coalesce_dir = JOBS_ROOT / "_coalesced_runs" / f"anim_{uuid.uuid4().hex[:10]}"
                            coalesce_dir.mkdir(parents=True, exist_ok=True)
                            merged_anims: list[dict[str, Any]] = []
                            merged_summary_path = coalesce_dir / "batch_summary.json"
                            merged_manifest_path = coalesce_dir / "manifest.json"
                            per_item_names: dict[str, list[str]] = {}
                            for bit in anim_batch:
                                mdata = json.loads(Path(bit["manifest_path"]).read_text(encoding="utf-8"))
                                bdefs = dict(mdata.get("animDefaults") or {})
                                names_for_item: list[str] = []
                                for a in mdata.get("animations") or []:
                                    merged_entry = {**bdefs, **a}
                                    merged_anims.append(merged_entry)
                                    names_for_item.append(str(merged_entry.get("name") or ""))
                                per_item_names[bit["job_id"]] = names_for_item
                            merged_manifest_path.write_text(
                                json.dumps({"coalescedJobs": [b["job_id"] for b in anim_batch], "animDefaults": {}, "animations": merged_anims}, indent=2),
                                encoding="utf-8",
                            )
                            batch_args = [
                                str(merged_manifest_path),
                                "--two-phase-cond",
                                "--two-phase-wan",
                                "--no-async-cutout",
                                "--summary-out",
                                str(merged_summary_path),
                            ]
                            used_warm = await self._run_via_warm_worker(first_it["job_id"], batch_args, keep_running=True)
                            if not used_warm:
                                cmd = [sys.executable, "-u", str(STUDIO_PY), "batch", *batch_args]
                                await self._monitor_subprocess(first_it["job_id"], cmd, keep_running=True)

                            summary_all = (
                                json.loads(merged_summary_path.read_text(encoding="utf-8"))
                                if merged_summary_path.is_file()
                                else {}
                            )
                            rec_by_name = {str(r.get("name") or ""): r for r in (summary_all.get("animations") or [])}
                            was_cancelled = (self.job.get("stage") == "cancelled")
                            raw_exit = self.job.get("exit_code")
                            raw_err = self.job.get("error")
                            for bit in anim_batch:
                                target_status = "cancelled" if was_cancelled else ("complete" if raw_exit == 0 else "failed")
                                bit_err = raw_err
                                if target_status == "complete":
                                    expected_names = [n for n in per_item_names.get(bit["job_id"], []) if n]
                                    missing_clips = [n for n in expected_names if n not in rec_by_name]
                                    if missing_clips:
                                        target_status = "failed"
                                        bit_err = (
                                            "Missing expected animation clip(s) in coalesced summary: "
                                            + ", ".join(missing_clips)
                                        )
                                    else:
                                        bit_recs = [rec_by_name[n] for n in expected_names]
                                        per_sum = {
                                            **summary_all,
                                            "manifest": str(bit["manifest_path"]),
                                            "anims_count": len(bit_recs),
                                            "animations": bit_recs,
                                        }
                                        sum_path = Path(bit["summary_path"])
                                        sum_path.parent.mkdir(parents=True, exist_ok=True)
                                        await asyncio.to_thread(_write_json_atomic, sum_path, per_sum)
                                        try:
                                            def _qa_coalesced(jid: str = bit["job_id"]) -> None:
                                                with resource_locks.resource_lock(f"job_qa:{jid}"):
                                                    jdir = _safe_job_dir(jid)
                                                    sc = _scan_job_assets_sync(jid)
                                                    asset_qa.run_job_qa_sync(jdir, sc["assets"], ref_hero_path=_resolve_hero_ref(jdir), force=False)
                                            await asyncio.to_thread(_qa_coalesced)
                                        except Exception as qa_exc:
                                            target_status = "failed"
                                            bit_err = f"Post-generation QA failed: {type(qa_exc).__name__}: {qa_exc}"
                                            sum_path.unlink(missing_ok=True)
                                        if target_status == "complete":
                                            await self.broadcast("assets", await asyncio.to_thread(_scan_job_assets_sync, bit["job_id"]))
                                async with self.job_lock:
                                    bit["ended_at"] = time.time()
                                    bit["exit_code"] = raw_exit
                                    bit["error"] = bit_err
                                    bit["status"] = target_status
                                    await self._save_queue_state_async()
                            await self.broadcast("jobs_list", await asyncio.to_thread(_list_jobs_sync))
                            await self.broadcast("queue", self.queue_snapshot())
                        finally:
                            self.job["running"] = False
                            await self.broadcast("job", self.job)
                            if coalesce_dir is not None:
                                shutil.rmtree(coalesce_dir, ignore_errors=True)
                        continue

                    if coalesced_vfx:
                        coalesce_dir = None
                        try:
                            coalesce_dir = JOBS_ROOT / "_coalesced_runs" / f"vfx_{uuid.uuid4().hex[:10]}"
                            coalesce_dir.mkdir(parents=True, exist_ok=True)
                            spec_path = coalesce_dir / "vfx_batch_spec.json"
                            specs = [sp for bit in vfx_batch if (sp := _parse_vfx_extra_args(bit)) is not None]
                            spec_path.write_text(json.dumps({"kits": specs}, indent=2), encoding="utf-8")
                            cmd = [
                                sys.executable, "-u", str(GENERATE_VFX_KIT_PY),
                                "--batch-spec", str(spec_path),
                                "--batch-size", str(min(4, len(specs))),
                            ]
                            await self._monitor_subprocess(first_it["job_id"], cmd, keep_running=True)
                            for bit in vfx_batch:
                                async with self.job_lock:
                                    bit["ended_at"] = time.time()
                                    bit["exit_code"] = self.job.get("exit_code")
                                    bit["error"] = self.job.get("error")
                                    if self.job.get("stage") == "cancelled":
                                        bit["status"] = "cancelled"
                                    elif bit["exit_code"] == 0:
                                        bit["status"] = "complete"
                                    else:
                                        bit["status"] = "failed"
                                    await self._save_queue_state_async()
                                if bit["status"] in ("cancelled", "failed"):
                                    await asyncio.to_thread(
                                        _reconcile_kit_status_for_job_sync,
                                        str(bit.get("kind") or ""),
                                        bit.get("extra_args"),
                                        str(bit["status"]),
                                        str(bit.get("error") or ""),
                                    )
                            await self.broadcast("vfx_kits_list", await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT))
                            await self.broadcast("queue", self.queue_snapshot())
                        finally:
                            self.job["running"] = False
                            await self.broadcast("job", self.job)
                            if coalesce_dir is not None:
                                shutil.rmtree(coalesce_dir, ignore_errors=True)
                        continue

                    is_studio_batch = next_item["kind"] not in (
                        "ui_kit", "world_kit", "vfx_kit", "vfx_kit_batch", "audio_kit", "directional_character", "modular_character"
                    )
                    if next_item["kind"] == "ui_kit":
                        cmd = [sys.executable, "-u", str(GENERATE_UI_KIT_PY), *next_item["extra_args"]]
                    elif next_item["kind"] == "world_kit":
                        cmd = [sys.executable, "-u", str(GENERATE_WORLD_KIT_PY), *next_item["extra_args"]]
                    elif next_item["kind"] in ("vfx_kit", "vfx_kit_batch"):
                        cmd = [sys.executable, "-u", str(GENERATE_VFX_KIT_PY), *next_item["extra_args"]]
                    elif next_item["kind"] == "audio_kit":
                        cmd = [sys.executable, "-u", str(GENERATE_AUDIO_KIT_PY), *next_item["extra_args"]]
                    elif next_item["kind"] == "directional_character":
                        cmd = [sys.executable, "-u", str(GENERATE_DIRECTIONAL_PY), *next_item["extra_args"]]
                    elif next_item["kind"] == "modular_character":
                        cmd = [sys.executable, "-u", str(GENERATE_MODULAR_CHAR_PY), *next_item["extra_args"]]
                    else:
                        batch_args = [
                            next_item["manifest_path"],
                            "--two-phase-cond",
                            "--summary-out", next_item["summary_path"],
                            *next_item["extra_args"],
                        ]
                        cmd = [sys.executable, "-u", str(STUDIO_PY), "batch", *batch_args]

                    ran_warm = False
                    if is_studio_batch:
                        ran_warm = await self._run_via_warm_worker(next_item["job_id"], batch_args)
                    if not ran_warm:
                        await self._monitor_subprocess(next_item["job_id"], cmd)
                    if next_item["kind"] == "audio_kit":
                        await _unload_audio_service_best_effort(self)

                    async with self.job_lock:
                        next_item["ended_at"] = time.time()
                        next_item["exit_code"] = self.job.get("exit_code")
                        next_item["error"] = self.job.get("error")
                        if self.job.get("stage") == "cancelled":
                            next_item["status"] = "cancelled"
                        elif next_item["exit_code"] == 0:
                            next_item["status"] = "complete"
                        else:
                            next_item["status"] = "failed"
                        await self._save_queue_state_async()
                        q_snap = self.queue_snapshot()
                    if next_item["status"] in ("cancelled", "failed"):
                        rk = await asyncio.to_thread(
                            _reconcile_kit_status_for_job_sync,
                            str(next_item.get("kind") or ""),
                            next_item.get("extra_args"),
                            str(next_item["status"]),
                            str(next_item.get("error") or ""),
                        )
                        if rk:
                            await _broadcast_reconciled_kinds(self, [rk])
                    await self.broadcast("queue", q_snap)
                    if next_item["status"] == "failed":
                        self.comfy_draining = True
                        try:
                            await self._wait_for_comfy_queue_idle()
                        finally:
                            self.comfy_draining = False
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    now_err = time.time()
                    async with self.job_lock:
                        for bit in active_batch:
                            if bit.get("status") == "running":
                                bit["status"] = "failed"
                                bit["ended_at"] = now_err
                                bit["exit_code"] = -1
                                bit["error"] = err_msg
                        await self._save_queue_state_async()
                        q_snap_err = self.queue_snapshot()
                    self.job["running"] = False
                    self.job["stage"] = "error"
                    self.job["stage_detail"] = err_msg
                    self.job["exit_code"] = -1
                    self.job["error"] = err_msg
                    self.job["elapsed_s"] = round(now_err - float(self.job.get("started_at") or now_err), 1)
                    await self.broadcast("job", self.job)
                    await self.broadcast("queue", q_snap_err)
                    for bit in active_batch:
                        rk = await asyncio.to_thread(
                            _reconcile_kit_status_for_job_sync,
                            str(bit.get("kind") or ""),
                            bit.get("extra_args"),
                            "failed",
                            err_msg,
                        )
                        if rk:
                            await _broadcast_reconciled_kinds(self, [rk])
                finally:
                    async with self.job_lock:
                        self.active_run_token = None

    async def _wait_for_comfy_queue_idle(self, max_wait_s: float = 120.0, poll_s: float = 1.5) -> None:
        if self.http is None:
            return
        deadline = time.monotonic() + max(0.0, float(max_wait_s))
        while not self._cancel_requested:
            try:
                async with self.http.get(
                    f"{COMFYUI_URL}/queue",
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    if resp.status < 400:
                        qdata = await resp.json()
                        if not list(qdata.get("queue_running") or []):
                            return
            except Exception:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(poll_s, remaining))

    async def _terminate_warm_worker(self) -> None:
        proc = self.warm_worker_proc
        self.warm_worker_proc = None
        if proc is None or proc.returncode is not None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.write(b'{"cmd":"shutdown"}\n')
                await proc.stdin.drain()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
                return
        except Exception:
            pass
        await _terminate_process_tree(proc)

    async def _ingest_job_log_line(self, job_id: str, line: str, job_logs: list[str]) -> None:
        if not line:
            return
        self.logs.append(line)
        job_logs.append(line)
        if len(job_logs) > 200:
            del job_logs[:-200]
        await self.broadcast("log", {"line": line})
        should_refresh = self._update_stage_from_line(line)
        self.job["elapsed_s"] = round(time.time() - float(self.job["started_at"]), 1)
        await self.broadcast("job", self.job)
        if should_refresh:
            data = await asyncio.to_thread(_scan_job_assets_sync, job_id)
            await self.broadcast("assets", data)

    async def _finalize_monitored_job(
        self,
        job_id: str,
        rc: int | None,
        job_logs: list[str],
        *,
        keep_running: bool = False,
        exc: Exception | None = None,
    ) -> None:
        try:
            if exc is not None:
                self.job["stage"] = "failed"
                self.job["error"] = str(exc)
                self.job["stage_detail"] = str(exc)
                job_logs.append(f"[Monitor Error] {exc}")
                self.job["log_tail"] = job_logs[-30:]
            else:
                self.job["exit_code"] = rc
                self.job["elapsed_s"] = round(time.time() - float(self.job["started_at"]), 1)
                if self._cancel_requested:
                    self.job["stage"] = "cancelled"
                    self.job["error"] = None
                    self.job["stage_detail"] = "Cancelled by user"
                elif rc == 0:
                    def _auto_qa() -> None:
                        with resource_locks.resource_lock(f"job_qa:{job_id}"):
                            jdir = _safe_job_dir(job_id)
                            sc = _scan_job_assets_sync(job_id)
                            hero_ref = _resolve_hero_ref(jdir)
                            asset_qa.run_job_qa_sync(jdir, sc["assets"], ref_hero_path=hero_ref, force=False)
                    try:
                        await asyncio.to_thread(_auto_qa)
                    except Exception as qa_exc:
                        self.logs.append(f"[QA] warning: {qa_exc}")
                    self.job["stage"] = "complete"
                    self.job["stage_detail"] = f"Completed in {self.job['elapsed_s']}s"
                else:
                    self.job["stage"] = "failed"
                    self.job["error"] = f"Process exited with code {rc}"
                    self.job["stage_detail"] = self.job["error"]
                    self.job["log_tail"] = job_logs[-30:]
        finally:
            if job_logs:
                try:
                    jdir_log = _safe_job_dir(job_id)
                    jdir_log.mkdir(parents=True, exist_ok=True)
                    (jdir_log / "worker.log").write_text("\n".join(job_logs[-120:]) + "\n", encoding="utf-8")
                except Exception:
                    pass
            self.active_proc = None
            job_kind = self.job.get("kind")
            was_ui_kit = (job_kind == "ui_kit")
            was_world_kit = (job_kind == "world_kit")
            was_vfx_kit = job_kind in ("vfx_kit", "vfx_kit_batch")
            was_audio_kit = (job_kind == "audio_kit")
            was_dir_kit = (job_kind == "directional_character")
            was_mod_char = (job_kind == "modular_character")
            if not keep_running:
                self.job["running"] = False
                await self.broadcast("job", self.job)
            data = await asyncio.to_thread(_scan_job_assets_sync, job_id)
            await self.broadcast("assets", data)
            jobs = await asyncio.to_thread(_list_jobs_sync)
            await self.broadcast("jobs_list", jobs)
            if was_ui_kit:
                kits = await asyncio.to_thread(ui_kit.list_ui_kits, UI_KITS_ROOT)
                await self.broadcast("ui_kits_list", kits)
            if was_world_kit:
                wkits = await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT)
                await self.broadcast("world_kits_list", wkits)
            if was_vfx_kit:
                vkits = await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT)
                await self.broadcast("vfx_kits_list", vkits)
            if was_audio_kit:
                akits = await asyncio.to_thread(audio_kit.list_audio_kits, AUDIO_KITS_ROOT)
                await self.broadcast("audio_kits_list", akits)
            if was_dir_kit:
                dkits = await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT)
                await self.broadcast("directional_kits_list", dkits)
            if was_mod_char:
                mchars = await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT)
                await self.broadcast("modular_characters_list", mchars)
                await self.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))

    async def _run_via_warm_worker(self, job_id: str, batch_args: list[str], *, keep_running: bool = False) -> bool:
        """Execute a studio.py batch command on a persistent warm Python worker; return False to fall back."""
        if os.environ.get("STUDIO_WARM_WORKER", "1").strip().lower() in ("0", "false", "no"):
            return False
        if not STUDIO_WORKER_PY.is_file():
            return False
        job_logs: list[str] = []
        started = False
        async with self._warm_worker_lock:
            try:
                proc = self.warm_worker_proc
                if proc is None or proc.returncode is not None:
                    env = os.environ.copy()
                    env["COMFYUI_URL"] = COMFYUI_URL
                    env["PYTHONUNBUFFERED"] = "1"
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable, "-u", str(STUDIO_WORKER_PY),
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                        env=env,
                    )
                    assert proc.stdout is not None
                    ready_raw = await asyncio.wait_for(proc.stdout.readline(), timeout=20.0)
                    if not ready_raw:
                        await _terminate_process_tree(proc)
                        return False
                    ready_msg = json.loads(ready_raw.decode("utf-8", errors="replace"))
                    if ready_msg.get("event") != "ready":
                        await _terminate_process_tree(proc)
                        return False
                    self.warm_worker_proc = proc

                assert proc.stdin is not None and proc.stdout is not None
                self.active_proc = proc
                payload = json.dumps({"cmd": "run_batch", "job_id": job_id, "args": batch_args}, separators=(",", ":")) + "\n"
                proc.stdin.write(payload.encode("utf-8"))
                await proc.stdin.drain()
                started = True

                rc: int | None = None
                while True:
                    raw_line = await proc.stdout.readline()
                    if not raw_line:
                        if self._cancel_requested:
                            rc = await proc.wait()
                            break
                        self.warm_worker_proc = None
                        if not job_logs:
                            self.active_proc = None
                            return False
                        rc = await proc.wait()
                        break
                    text = raw_line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        msg = json.loads(text)
                    except Exception:
                        await self._ingest_job_log_line(job_id, text, job_logs)
                        continue
                    ev = str(msg.get("event") or "")
                    if ev == "log":
                        await self._ingest_job_log_line(job_id, str(msg.get("line") or ""), job_logs)
                    elif ev == "done" and str(msg.get("job_id") or "") == job_id:
                        rc = int(msg.get("exit_code") or 0)
                        break
                    elif ev == "error":
                        await self._ingest_job_log_line(job_id, f"[WarmWorker Error] {msg.get('error')}", job_logs)
                        rc = 1
                        break

                await self._finalize_monitored_job(job_id, rc, job_logs, keep_running=keep_running)
                return True
            except Exception as exc:
                await self._terminate_warm_worker()
                self.active_proc = None
                if not started:
                    return False
                await self._finalize_monitored_job(job_id, 1, job_logs, keep_running=keep_running, exc=exc)
                return True

    async def _monitor_subprocess(self, job_id: str, cmd: list[str], *, keep_running: bool = False) -> None:
        env = os.environ.copy()
        env["COMFYUI_URL"] = COMFYUI_URL
        env["PYTHONUNBUFFERED"] = "1"
        job_logs: list[str] = []
        rc: int | None = None
        exc_caught: Exception | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
            self.active_proc = proc
            assert proc.stdout is not None
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                await self._ingest_job_log_line(job_id, line, job_logs)
            rc = await proc.wait()
        except Exception as exc:
            exc_caught = exc
        await self._finalize_monitored_job(job_id, rc, job_logs, keep_running=keep_running, exc=exc_caught)


def _parse_prompt_lines(prompts_text: str) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    used: set[str] = set()
    lines = [ln.strip() for ln in prompts_text.splitlines() if ln.strip()]
    for idx, ln in enumerate(lines, start=1):
        name = f"creature_{idx:02d}"
        body = ln
        if ":" in ln:
            left, right = ln.split(":", 1)
            if 1 <= len(left.strip()) <= 40 and not any(ch in left for ch in "\"'()[]") and right.strip():
                name = _sanitize_slug(left, name)
                body = right.strip()
        cand = name
        n = 2
        while cand in used:
            cand = f"{name}_{n}"
            n += 1
        used.add(cand)
        parsed.append((cand, body))
    return parsed


def _detect_job_pixel_crisp(job_dir: Path, asset: dict[str, Any] | None = None) -> bool:
    """Detect whether a job or asset belongs to a pixel-art style so Godot exports default to nearest filtering."""
    if isinstance(asset, dict):
        if asset.get("pixel_crisp") is not None:
            return bool(asset["pixel_crisp"])
        if asset.get("pixelArt") is not None:
            return bool(asset["pixelArt"])
        prof_a = str(asset.get("profile") or asset.get("style") or "").lower()
        if "pixel" in prof_a:
            return True
    for mf_name in ("manifest.json", "job_manifest.json"):
        manifest_p = job_dir / mf_name
        if not manifest_p.is_file():
            continue
        try:
            jm = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(jm, dict):
                defaults = jm.get("defaults") if isinstance(jm.get("defaults"), dict) else {}
                for container in (jm, defaults):
                    if container.get("pixel_crisp") or container.get("pixelArt") or container.get("pixel_art_grid") or container.get("pixelArtGrid"):
                        return True
                    prof = str(container.get("profile") or container.get("style") or "").lower()
                    if "pixel" in prof:
                        return True
        except Exception:
            pass
    return False


def _populate_pack_items(
    selected_pairs: list[tuple[str, Path, dict[str, Any]]],
    pack_dir: Path,
    res_root: str,
    include_godot: bool,
    include_aseprite: bool,
    *,
    trim_atlas: bool = False,
    power_of_two: bool = False,
    pixel_crisp: bool | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str], list[dict[str, Any]]]:
    """Copy selected ready stills & animations into `pack_dir` and generate engine metadata."""
    sprites_meta: list[dict[str, Any]] = []
    animations_meta: list[dict[str, Any]] = []
    godot_files: list[str] = []
    aseprite_files: list[str] = []
    combined_clips: list[dict[str, Any]] = []
    used_still_names: set[str] = set()
    used_anim_names: set[str] = set()

    for job_id, job_dir, asset in selected_pairs:
        raw_name = str(asset["name"])
        kind = asset.get("kind")
        item_pixel_crisp = bool(pixel_crisp) if pixel_crisp is not None else _detect_job_pixel_crisp(job_dir, asset)
        if kind == "still":
            name = raw_name
            n = 2
            while name in used_still_names:
                name = f"{raw_name}_{n}"
                n += 1
            used_still_names.add(name)

            src_file = _safe_job_file(job_id, str(asset["file"]))
            if not src_file.is_file():
                continue
            sprites_dir = pack_dir / "sprites"
            sprites_dir.mkdir(parents=True, exist_ok=True)
            dst_name = f"{name}.png"
            dst_file = sprites_dir / dst_name
            shutil.copy2(src_file, dst_file)
            with Image.open(dst_file) as im:
                w, h = im.size
            still_rec: dict[str, Any] = {
                "name": name,
                "source_job_id": job_id,
                "file": f"sprites/{dst_name}",
                "width": w,
                "height": h,
                "seed": asset.get("seed"),
                "prompt": asset.get("prompt", ""),
                "review_state": asset.get("review_state", "pending"),
                "foreground_pct": asset.get("foreground_pct"),
                "clipped_edges": asset.get("clipped_edges", []),
                "source_file": asset.get("file"),
                "pixel_crisp": item_pixel_crisp,
            }
            px, py = refinement.get_job_item_pivot(job_dir, str(asset["id"]))
            if px is not None and py is not None:
                still_rec["pivot_x"] = px
                still_rec["pivot_y"] = py
            if include_godot:
                gd_scenes = pack_dir / "godot" / "scenes"
                gd_scenes.mkdir(parents=True, exist_ok=True)
                scene_rel = f"godot/scenes/{name}.tscn"
                (pack_dir / scene_rel).write_text(
                    export_formats.build_godot_still_scene_tscn(
                        name,
                        f"sprites/{dst_name}",
                        res_root,
                        h,
                        width=w,
                        pivot_x=px,
                        pivot_y=py,
                        pixel_crisp=item_pixel_crisp,
                    ),
                    encoding="utf-8",
                )
                godot_files.append(scene_rel)
                still_rec["godot_scene"] = scene_rel
            sprites_meta.append(still_rec)
        elif kind == "animation":
            out_name = raw_name
            n = 2
            while out_name in used_anim_names:
                out_name = f"{raw_name}_{n}"
                n += 1
            used_anim_names.add(out_name)

            anim_dir = pack_dir / "animations"
            copied_files: dict[str, str] = {}
            candidates = {
                "sheet": (f"{raw_name}_sheet.png", f"{out_name}_sheet.png"),
                "preview": (f"{raw_name}_preview.gif", f"{out_name}_preview.gif"),
                "animation_json": (f"{raw_name}_animation.json", f"{out_name}_animation.json"),
                "meta_json": (f"{raw_name}_anim_meta.json", f"{out_name}_anim_meta.json"),
            }
            for role, (src_fn, dst_fn) in candidates.items():
                cand_src = job_dir / src_fn
                if cand_src.is_file():
                    anim_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cand_src, anim_dir / dst_fn)
                    copied_files[role] = f"animations/{dst_fn}"

            dst_sheet = anim_dir / f"{out_name}_sheet.png"
            atlas_packing_info: dict[str, Any] | None = None
            if dst_sheet.is_file():
                anim_json, sheet_size = export_formats.ensure_anim_metadata(
                    out_name,
                    dst_sheet,
                    job_dir / f"{raw_name}_animation.json",
                    fallback_meta=asset,
                )
                anim_json = {**anim_json, "name": out_name, "spriteSheet": f"{out_name}_sheet.png"}
                tl_cand = job_dir / f"{raw_name}_timeline.json"
                if not tl_cand.is_file():
                    tl_cand = job_dir / f"{out_name}_timeline.json"
                if tl_cand.is_file():
                    try:
                        tl_raw = json.loads(tl_cand.read_text(encoding="utf-8"))
                        tl_norm = animation_timeline.normalize_timeline(
                            tl_raw,
                            frame_count=len(anim_json.get("frames") or []) or None,
                        )
                        anim_json["fps"] = tl_norm["fps"]
                        anim_json["loop"] = tl_norm["loop"]
                        tl_fd = tl_norm.get("frame_durations") or {}
                        tl_ticks_list = tl_norm.get("frame_durations_ticks")
                        eff_fps_tl = max(1.0, float(tl_norm["fps"]))
                        eff_tr_tl = max(12, int(tl_norm.get("tick_rate") or anim_json.get("tickRate") or 60))
                        anim_json["tickRate"] = eff_tr_tl
                        updated_aj_frames = []
                        for f_i, fr in enumerate(anim_json.get("frames") or []):
                            fr_copy = dict(fr)
                            if isinstance(tl_ticks_list, list) and f_i < len(tl_ticks_list):
                                tk_val = max(1, int(tl_ticks_list[f_i]))
                                fr_copy["durationTicks"] = tk_val
                                fr_copy["duration"] = round((float(tk_val) * eff_fps_tl) / float(eff_tr_tl), 6)
                                ms_tl = round(max(1.0, (float(tk_val) * 1000.0) / float(eff_tr_tl)), 3)
                                fr_copy["durationMs"] = ms_tl
                                fr_copy["duration_ms"] = ms_tl
                            else:
                                tl_d = float(tl_fd.get(str(f_i), 1.0))
                                cur_d = export_formats.resolve_godot_frame_duration(fr_copy, eff_fps_tl, eff_tr_tl)
                                if abs(tl_d - cur_d) > 1e-4:
                                    fr_copy["duration"] = round(tl_d, 6)
                                    raw_ticks_est = (tl_d * float(eff_tr_tl)) / eff_fps_tl
                                    if abs(raw_ticks_est - round(raw_ticks_est)) < 1e-3 and round(raw_ticks_est) >= 1:
                                        fr_copy["durationTicks"] = int(round(raw_ticks_est))
                                    else:
                                        fr_copy.pop("durationTicks", None)
                                    fr_copy.pop("duration_ticks", None)
                                    ms_tl = round(max(1.0, tl_d * (1000.0 / eff_fps_tl)), 3)
                                    fr_copy["durationMs"] = ms_tl
                                    fr_copy["duration_ms"] = ms_tl
                            updated_aj_frames.append(fr_copy)
                        if updated_aj_frames:
                            anim_json["frames"] = updated_aj_frames
                    except Exception:
                        pass
                px, py = refinement.get_job_item_pivot(job_dir, str(asset["id"]))
                if px is None:
                    px = anim_json.get("pivot_x") if anim_json.get("pivot_x") is not None else anim_json.get("pivotX")
                if py is None:
                    py = anim_json.get("pivot_y") if anim_json.get("pivot_y") is not None else anim_json.get("pivotY")
                if px is not None and py is not None:
                    anim_json.setdefault("pivot_x", px)
                    anim_json.setdefault("pivot_y", py)
                    anim_json.setdefault("pivotX", px)
                    anim_json.setdefault("pivotY", py)
                anim_json_dst = anim_dir / f"{out_name}_animation.json"
                anim_json_dst.write_text(json.dumps(anim_json, indent=2), encoding="utf-8")
                copied_files["animation_json"] = f"animations/{out_name}_animation.json"

                # Optional Slice 49 trimmed bin-packed atlas repacking (2x-4x VRAM reduction + Godot AtlasTexture.margin)
                if trim_atlas:
                    anim_json, sheet_size = atlas_packer.repack_spritesheet_to_trimmed_atlas(
                        dst_sheet,
                        anim_json,
                        dst_sheet,
                        padding=2,
                        power_of_two=power_of_two,
                    )
                    atlas_packing_info = anim_json.get("atlasPacking")
                    anim_json_dst = anim_dir / f"{out_name}_animation.json"
                    anim_json_dst.write_text(json.dumps(anim_json, indent=2), encoding="utf-8")
                    copied_files["animation_json"] = f"animations/{out_name}_animation.json"

                clip_name = export_formats.infer_anim_clip_name(anim_json.get("name") or out_name)
                if anim_json.get("sourceKind") == "imported_sheet" and clip_name == "default" and out_name:
                    clip_name = re.sub(r"[^A-Za-z0-9_]+", "_", str(out_name).strip().lower()).strip("_") or "default"
                combined_clips.append({
                    "clip_name": clip_name,
                    "sheet_rel_path": f"animations/{out_name}_sheet.png",
                    "anim_json": anim_json,
                })
                if include_aseprite:
                    ase_rel = f"animations/{out_name}_aseprite.json"
                    ase_data = export_formats.build_aseprite_json(anim_json, sheet_size)
                    (pack_dir / ase_rel).write_text(json.dumps(ase_data, indent=2), encoding="utf-8")
                    aseprite_files.append(ase_rel)
                    copied_files["aseprite_json"] = ase_rel
                    try:
                        if anim_json.get("trimmedAtlas"):
                            with Image.open(dst_sheet) as sh_im:
                                sh_rgba = sh_im.convert("RGBA")
                                ase_frames = [
                                    atlas_packer.reconstruct_trimmed_frame(sh_rgba, fr)
                                    for fr in (anim_json.get("frames") or [])
                                ]
                        else:
                            anim_json_p = anim_dir / f"{out_name}_animation.json"
                            ase_frames, _ = refinement._extract_job_anim_frames(
                                dst_sheet, anim_json_p if anim_json_p.is_file() else None
                            )
                        if ase_frames:
                            fps_val = max(1, int(anim_json.get("fps") or 12))
                            tick_rate_val = max(12, int(anim_json.get("tickRate") or 60))
                            aj_frames = anim_json.get("frames") or []
                            if len(aj_frames) == len(ase_frames):
                                durs_ms_bin = [
                                    max(16, int(round(export_formats.resolve_frame_duration_ms(fr, float(fps_val), tick_rate_val))))
                                    for fr in aj_frames
                                ]
                            else:
                                durs_ms_bin = [max(20, int(round(1000.0 / fps_val)))] * len(ase_frames)
                            ase_bin_rel = f"animations/{out_name}.aseprite"
                            tags_meta = [
                                {
                                    "name": clip_name,
                                    "from": 0,
                                    "to": len(ase_frames) - 1,
                                    "direction": "forward",
                                }
                            ]
                            ase_bytes = export_formats.build_aseprite_binary(
                                ase_frames,
                                durations_ms=durs_ms_bin,
                                tags=tags_meta,
                                layer_name=clip_name,
                            )
                            (pack_dir / ase_bin_rel).write_bytes(ase_bytes)
                            aseprite_files.append(ase_bin_rel)
                            copied_files["aseprite_binary"] = ase_bin_rel
                    except Exception as exc:
                        print(f"[pack] binary .aseprite skipped for {out_name}: {exc}", flush=True)
                if include_godot:
                    gd_anims = pack_dir / "godot" / "animations"
                    gd_scenes = pack_dir / "godot" / "scenes"
                    gd_anims.mkdir(parents=True, exist_ok=True)
                    gd_scenes.mkdir(parents=True, exist_ok=True)
                    tres_rel = f"godot/animations/{out_name}_frames.tres"
                    tres_text, _ = export_formats.build_godot_spriteframes_tres(
                        anim_json,
                        f"animations/{out_name}_sheet.png",
                        res_root,
                    )
                    (pack_dir / tres_rel).write_text(tres_text, encoding="utf-8")
                    godot_files.append(tres_rel)
                    copied_files["godot_frames"] = tres_rel

                    scene_rel = f"godot/scenes/{out_name}.tscn"
                    scene_text = export_formats.build_godot_animated_scene_tscn(
                        out_name,
                        f"{res_root}/{tres_rel}",
                        clip_name,
                        int(anim_json.get("cellHeight", 256)),
                        str(anim_json.get("anchor") or "bottom-center"),
                        cell_width=int(anim_json.get("cellWidth", 256)),
                        pivot_x=px,
                        pivot_y=py,
                        pixel_crisp=item_pixel_crisp,
                    )
                    (pack_dir / scene_rel).write_text(scene_text, encoding="utf-8")
                    godot_files.append(scene_rel)
                    copied_files["godot_scene"] = scene_rel

            if copied_files:
                anim_rec: dict[str, Any] = {
                    "name": out_name,
                    "source_job_id": job_id,
                    "files": copied_files,
                    "seed": asset.get("seed"),
                    "anim_mode": asset.get("anim_mode"),
                    "review_state": asset.get("review_state", "pending"),
                    "motion_diff": asset.get("motion_diff"),
                    "moved_pct": asset.get("moved_pct"),
                    "pixel_crisp": item_pixel_crisp,
                }
                if atlas_packing_info is not None:
                    anim_rec["atlas_packing"] = atlas_packing_info
                animations_meta.append(anim_rec)

    return sprites_meta, animations_meta, godot_files, aseprite_files, combined_clips


def _finalize_pack_archive(
    pack_id: str,
    pack_dir: Path,
    res_root: str,
    include_godot: bool,
    sprites_meta: list[dict[str, Any]],
    animations_meta: list[dict[str, Any]],
    godot_files: list[str],
    aseprite_files: list[str],
    manifest_extra: dict[str, Any],
    *,
    pixel_crisp: bool = False,
) -> dict[str, Any]:
    if include_godot:
        import_sidecars = export_formats.write_godot_import_sidecars_for_pack(
            pack_dir,
            res_root,
            pixel_crisp=pixel_crisp,
        )
        for sc in import_sidecars:
            if sc not in godot_files:
                godot_files.append(sc)
    if include_godot and godot_files:
        readme_rel = "godot/README_GODOT.md"
        (pack_dir / readme_rel).write_text(
            export_formats.build_godot_readme(pack_id, res_root, godot_files, aseprite_files),
            encoding="utf-8",
        )
        if readme_rel not in godot_files:
            godot_files.append(readme_rel)

    pack_manifest = {
        "pack_id": pack_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **manifest_extra,
        "godot_res_root": res_root if include_godot else None,
        "pixel_crisp": bool(pixel_crisp),
        "sprites_exported": len(sprites_meta),
        "animations_exported": len(animations_meta),
        "godot_files": godot_files,
        "aseprite_files": aseprite_files,
        "sprites": sprites_meta,
        "animations": animations_meta,
    }
    (pack_dir / "pack_manifest.json").write_text(json.dumps(pack_manifest, indent=2), encoding="utf-8")

    zip_path = (PACKS_ROOT / f"{pack_id}.zip").resolve()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pack_dir.rglob("*")):
            if p.is_file():
                arc = p.relative_to(pack_dir).as_posix()
                zf.write(p, arcname=arc, compress_type=export_formats.zip_compression_for(arc))
    return pack_manifest


def _export_pack_sync(
    job_id: str,
    asset_ids: list[str] | None,
    pack_name: str,
    approved_only: bool = False,
    include_godot: bool = True,
    include_aseprite: bool = True,
    godot_res_root: str = "",
    include_unity: bool = False,
    trim_atlas: bool = False,
    power_of_two: bool = False,
    pixel_crisp: bool | None = None,
) -> dict[str, Any]:
    job_dir = _safe_job_dir(job_id)
    if not job_dir.is_dir():
        raise web.HTTPBadRequest(text=f"Job directory not found: {job_id}")
    scanned = _scan_job_assets_sync(job_id)
    ready_assets = [a for a in scanned.get("assets", []) if a.get("status") == "ready"]
    if approved_only:
        ready_assets = [a for a in ready_assets if a.get("review_state") == "approved"]
    if asset_ids:
        wanted = {str(x) for x in asset_ids if str(x).strip()}
        selected = [a for a in ready_assets if a.get("id") in wanted]
    else:
        selected = ready_assets
    if not selected:
        msg = "No approved ready assets found to export" if approved_only else "No ready assets found to export"
        raise web.HTTPBadRequest(text=msg)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base_slug = re.sub(r"^\d{8}_\d{6}_", "", job_id)
    slug = _sanitize_slug(pack_name or base_slug, "pack")
    pack_id = f"{ts}_{slug}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug)
    PACKS_ROOT.mkdir(parents=True, exist_ok=True)
    pack_dir = (PACKS_ROOT / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    eff_pixel_crisp = (
        bool(pixel_crisp)
        if pixel_crisp is not None
        else _detect_job_pixel_crisp(job_dir, selected[0] if selected else None)
    )
    sprites_meta, animations_meta, godot_files, aseprite_files, combined_clips = _populate_pack_items(
        [(job_id, job_dir, a) for a in selected],
        pack_dir,
        res_root,
        include_godot,
        include_aseprite,
        trim_atlas=trim_atlas,
        power_of_two=power_of_two,
        pixel_crisp=eff_pixel_crisp,
    )
    if not sprites_meta and not animations_meta:
        shutil.rmtree(pack_dir, ignore_errors=True)
        raise web.HTTPBadRequest(text="No matching asset files existed on disk to export")

    unity_files = (
        export_formats.build_unity_pack_files(
            pack_dir, slug, sprites_meta, combined_clips, pixel_crisp=eff_pixel_crisp
        )
        if include_unity
        else []
    )

    _finalize_pack_archive(
        pack_id,
        pack_dir,
        res_root,
        include_godot,
        sprites_meta,
        animations_meta,
        godot_files,
        aseprite_files,
        {
            "source_job_id": job_id,
            "approved_only": approved_only,
            "trimmed_atlas": bool(trim_atlas),
            "unity_files": unity_files,
        },
        pixel_crisp=eff_pixel_crisp,
    )
    return {
        "ok": True,
        "pack_id": pack_id,
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{quote(pack_id)}.zip",
        "godot_res_root": res_root if include_godot else None,
        "pixel_crisp": eff_pixel_crisp,
        "trimmed_atlas": bool(trim_atlas),
        "sprites_exported": len(sprites_meta),
        "animations_exported": len(animations_meta),
        "godot_files": godot_files,
        "aseprite_files": aseprite_files,
        "unity_files": unity_files,
    }


def _export_character_pack_sync(
    character_name: str,
    sources: list[dict[str, Any]],
    character_id: str = "",
    approved_only: bool = True,
    include_godot: bool = True,
    include_aseprite: bool = True,
    godot_res_root: str = "",
    include_unity: bool = False,
    trim_atlas: bool = False,
    power_of_two: bool = False,
    pixel_crisp: bool | None = None,
) -> dict[str, Any]:
    """Bundle approved stills, poses, and animations across multiple jobs into one Godot 4 character pack."""
    if not sources:
        raise web.HTTPBadRequest(text="Provide non-empty sources list of {jobId, assetIds?}")

    selected_pairs: list[tuple[str, Path, dict[str, Any]]] = []
    source_job_ids: list[str] = []
    for src in sources:
        if not isinstance(src, dict):
            raise web.HTTPBadRequest(text="Each source entry must be an object with jobId")
        jid = str(src.get("jobId") or src.get("job_id") or "").strip()
        jdir = _safe_job_dir(jid)
        if not jdir.is_dir():
            raise web.HTTPBadRequest(text=f"Source job directory not found: {jid}")
        source_job_ids.append(jid)
        scanned = _scan_job_assets_sync(jid)
        ready = [a for a in scanned.get("assets", []) if a.get("status") == "ready"]
        if approved_only:
            ready = [a for a in ready if a.get("review_state") == "approved"]
        raw_ids = src.get("assetIds") if "assetIds" in src else src.get("asset_ids")
        if raw_ids:
            wanted = {str(x).strip() for x in raw_ids if str(x).strip()}
            ready = [a for a in ready if a.get("id") in wanted]
        for asset in ready:
            selected_pairs.append((jid, jdir, asset))

    if not selected_pairs:
        msg = "No approved ready assets matched across supplied character sources" if approved_only else "No ready assets matched"
        raise web.HTTPBadRequest(text=msg)

    char_slug = _sanitize_slug(character_name or character_id, "character")
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pack_id = f"{ts}_{char_slug}_character_pack"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, f"{char_slug}_pack")
    PACKS_ROOT.mkdir(parents=True, exist_ok=True)
    pack_dir = (PACKS_ROOT / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    eff_pixel_crisp = (
        bool(pixel_crisp)
        if pixel_crisp is not None
        else any(_detect_job_pixel_crisp(jdir, a) for _, jdir, a in selected_pairs)
    )
    sprites_meta, animations_meta, godot_files, aseprite_files, combined_clips = _populate_pack_items(
        selected_pairs,
        pack_dir,
        res_root,
        include_godot,
        include_aseprite,
        trim_atlas=trim_atlas,
        power_of_two=power_of_two,
        pixel_crisp=eff_pixel_crisp,
    )
    if not sprites_meta and not animations_meta:
        shutil.rmtree(pack_dir, ignore_errors=True)
        raise web.HTTPBadRequest(text="No matching asset files existed on disk to export")

    identity_obj: dict[str, Any] | None = None
    if character_id:
        try:
            identity_obj = character_identity.load_character_identity(CHARACTERS_ROOT, character_id)
            (pack_dir / "character_identity.json").write_text(json.dumps(identity_obj, indent=2), encoding="utf-8")
        except Exception:
            identity_obj = None

    combined_tres_rel: str | None = None
    combined_scene_rel: str | None = None
    clip_names: list[str] = []
    if include_godot and combined_clips:
        gd_anims = pack_dir / "godot" / "animations"
        gd_scenes = pack_dir / "godot" / "scenes"
        gd_anims.mkdir(parents=True, exist_ok=True)
        gd_scenes.mkdir(parents=True, exist_ok=True)
        combined_text, clip_names = export_formats.build_godot_combined_spriteframes_tres(combined_clips, res_root)
        combined_tres_rel = f"godot/animations/{char_slug}_frames.tres"
        (pack_dir / combined_tres_rel).write_text(combined_text, encoding="utf-8")
        if combined_tres_rel not in godot_files:
            godot_files.insert(0, combined_tres_rel)

        default_clip = "idle" if "idle" in clip_names else clip_names[0]
        first_aj = combined_clips[0]["anim_json"]
        combined_scene_rel = f"godot/scenes/{char_slug}.tscn"
        combined_scene_text = export_formats.build_godot_character_scene_tscn(
            char_slug,
            f"{res_root}/{combined_tres_rel}",
            default_clip,
            int(first_aj.get("cellHeight", 256)),
            str(first_aj.get("anchor") or "bottom-center"),
            cell_width=int(first_aj.get("cellWidth", 256)),
            pivot_x=first_aj.get("pivot_x") if first_aj.get("pivot_x") is not None else first_aj.get("pivotX"),
            pivot_y=first_aj.get("pivot_y") if first_aj.get("pivot_y") is not None else first_aj.get("pivotY"),
            pixel_crisp=eff_pixel_crisp,
        )
        (pack_dir / combined_scene_rel).write_text(combined_scene_text, encoding="utf-8")
        if combined_scene_rel not in godot_files:
            godot_files.insert(1, combined_scene_rel)

    godot_files = list(dict.fromkeys(godot_files))

    unity_files = (
        export_formats.build_unity_pack_files(
            pack_dir, char_slug, sprites_meta, combined_clips, pixel_crisp=eff_pixel_crisp
        )
        if include_unity
        else []
    )

    _finalize_pack_archive(
        pack_id,
        pack_dir,
        res_root,
        include_godot,
        sprites_meta,
        animations_meta,
        godot_files,
        aseprite_files,
        {
            "pack_type": "character_pack",
            "character_name": char_slug,
            "character_id": character_id or None,
            "source_jobs": source_job_ids,
            "approved_only": approved_only,
            "trimmed_atlas": bool(trim_atlas),
            "combined_spriteframes": combined_tres_rel,
            "combined_scene": combined_scene_rel,
            "clip_names": clip_names,
            "has_character_identity": identity_obj is not None,
            "unity_files": unity_files,
        },
        pixel_crisp=eff_pixel_crisp,
    )
    return {
        "ok": True,
        "pack_id": pack_id,
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{quote(pack_id)}.zip",
        "godot_res_root": res_root if include_godot else None,
        "pixel_crisp": eff_pixel_crisp,
        "trimmed_atlas": bool(trim_atlas),
        "combined_spriteframes": combined_tres_rel,
        "combined_scene": combined_scene_rel,
        "clip_names": clip_names,
        "sprites_exported": len(sprites_meta),
        "animations_exported": len(animations_meta),
        "godot_files": godot_files,
        "aseprite_files": aseprite_files,
        "unity_files": unity_files,
    }


def _list_packs_sync() -> list[dict[str, Any]]:
    if not PACKS_ROOT.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for zp in sorted(PACKS_ROOT.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)[:20]:
        st = zp.stat()
        out.append({
            "pack_id": zp.stem,
            "filename": zp.name,
            "size_kb": round(st.st_size / 1024.0, 1),
            "mtime": st.st_mtime,
            "download_url": f"/api/packs/{quote(zp.name)}",
            "godot_sync_manifest_url": f"/api/packs/{quote(zp.stem, safe='')}/godot_sync_manifest",
        })
    return out


_PACK_MANIFEST_CANDIDATES = (
    "pack_manifest.json",
    "directional_manifest.json",
    "modular_manifest.json",
    "world_manifest.json",
    "vfx_manifest.json",
    "ui_manifest.json",
    "layout_manifest.json",
    "scene_manifest.json",
    "materials_manifest.json",
    "animation_events.json",
    "audio_manifest.json",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_pack_manifest_meta(pack_dir: Path, zip_path: Path) -> dict[str, Any]:
    if pack_dir.is_dir():
        for mf in _PACK_MANIFEST_CANDIDATES:
            cand = pack_dir / mf
            if cand.is_file():
                try:
                    data = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except Exception:
                    continue
    if zip_path.is_file():
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                for mf in _PACK_MANIFEST_CANDIDATES:
                    if mf in names:
                        data = json.loads(zf.read(mf).decode("utf-8"))
                        if isinstance(data, dict):
                            return data
        except Exception:
            pass
    return {}


def _build_pack_sync_manifest_sync(pack_id: str) -> dict[str, Any]:
    pack_dir = _safe_pack_dir(pack_id)
    pid = pack_dir.name
    zip_path = (PACKS_ROOT / f"{pid}.zip").resolve()
    if not pack_dir.is_dir() and not zip_path.is_file():
        raise web.HTTPNotFound(text=f"Exported pack not found: {pid}")

    meta = _read_pack_manifest_meta(pack_dir, zip_path)
    raw_root = str(meta.get("godot_res_root") or "").strip()
    res_root = raw_root if raw_root.startswith("res://") else export_formats.normalize_godot_res_root("", pid)
    files_out: list[dict[str, Any]] = []

    if pack_dir.is_dir():
        for fp in sorted(pack_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(pack_dir).as_posix()
            if rel.startswith("unity/"):
                continue
            if fp.suffix.lower() not in ALLOWED_SYNC_FILE_EXTS:
                continue
            files_out.append({
                "rel_path": rel,
                "res_path": f"{res_root.rstrip('/')}/{rel}",
                "sha256": _sha256_file(fp),
                "size": int(fp.stat().st_size),
                "is_import_sidecar": rel.endswith(".import"),
                "url": f"/api/packs/{quote(pid, safe='')}/files/{quote(rel, safe='/')}",
            })
    else:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                rel = info.filename.replace("\\", "/").lstrip("/")
                if rel.startswith("unity/") or ".." in Path(rel).parts:
                    continue
                if Path(rel).suffix.lower() not in ALLOWED_SYNC_FILE_EXTS:
                    continue
                blob = zf.read(info)
                files_out.append({
                    "rel_path": rel,
                    "res_path": f"{res_root.rstrip('/')}/{rel}",
                    "sha256": hashlib.sha256(blob).hexdigest(),
                    "size": len(blob),
                    "is_import_sidecar": rel.endswith(".import"),
                    "url": f"/api/packs/{quote(pid, safe='')}/files/{quote(rel, safe='/')}",
                })

    return {
        "ok": True,
        "pack_id": pid,
        "godot_res_root": res_root,
        "target_engine": str(meta.get("target_engine") or ("godot4" if raw_root else "generic")),
        "file_count": len(files_out),
        "files": files_out,
    }


def _read_pack_sync_file_sync(pack_id: str, rel_path: str) -> tuple[bytes, str]:
    pack_dir = _safe_pack_dir(pack_id)
    pid = pack_dir.name
    zip_path = (PACKS_ROOT / f"{pid}.zip").resolve()
    cleaned = str(rel_path or "").strip().replace("\\", "/").lstrip("/")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise web.HTTPBadRequest(text=f"Invalid pack file path: {rel_path}")
    norm_rel = "/".join(parts)
    ext = Path(norm_rel).suffix.lower()
    if ext not in ALLOWED_SYNC_FILE_EXTS:
        raise web.HTTPForbidden(text=f"File type not permitted for Godot sync: {ext or '(none)'}")

    ctype_map = {
        ".png": "image/png",
        ".gif": "image/gif",
        ".json": "application/json",
        ".tres": "text/plain; charset=utf-8",
        ".tscn": "text/plain; charset=utf-8",
        ".import": "text/plain; charset=utf-8",
        ".gd": "text/plain; charset=utf-8",
        ".gdshader": "text/plain; charset=utf-8",
        ".md": "text/markdown; charset=utf-8",
        ".cfg": "text/plain; charset=utf-8",
        ".txt": "text/plain; charset=utf-8",
        ".aseprite": "application/octet-stream",
    }
    ctype = ctype_map.get(ext, "application/octet-stream")

    if pack_dir.is_dir():
        cand = (pack_dir / norm_rel).resolve()
        try:
            cand.relative_to(pack_dir)
        except ValueError as exc:
            raise web.HTTPForbidden(text="Path escapes pack directory") from exc
        if cand.is_file():
            return cand.read_bytes(), ctype

    if zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            if norm_rel in zf.namelist():
                return zf.read(norm_rel), ctype

    raise web.HTTPNotFound(text=f"Pack file not found: {pid}/{norm_rel}")


def _build_project_sync_manifest_sync(project_id: str) -> dict[str, Any]:
    proj = projects.get_project(PROJECTS_ROOT, project_id)
    if proj is None:
        raise web.HTTPNotFound(text=f"Project not found: {project_id}")

    linked_jobs = set(proj.get("linked_jobs") or [])
    linked_chars = set(proj.get("linked_characters") or [])
    linked_worlds = set(proj.get("linked_world_kits") or [])
    linked_vfx = set(proj.get("linked_vfx_kits") or [])
    linked_ui = set(proj.get("linked_ui_kits") or [])
    linked_layouts = set(proj.get("linked_ui_layouts") or [])
    linked_dir = set(proj.get("linked_directional_kits") or [])
    linked_mod = set(proj.get("linked_modular_characters") or [])
    linked_scenes = set(proj.get("linked_scenes") or [])

    def _pack_matches_project(meta: dict[str, Any]) -> bool:
        if str(meta.get("project_id") or "") == proj["id"]:
            return True
        target_src = str((meta.get("target") or {}).get("source_id") or "")
        if target_src and (
            target_src in linked_jobs
            or target_src in linked_vfx
            or target_src in linked_dir
            or target_src in linked_worlds
            or target_src in linked_ui
            or target_src in linked_mod
        ):
            return True
        if str(meta.get("source_job_id") or "") in linked_jobs:
            return True
        if any(str(j) in linked_jobs for j in (meta.get("source_jobs") or [])):
            return True
        if str(meta.get("character_id") or "") in linked_chars:
            return True
        if str(meta.get("char_id") or "") in linked_mod:
            return True
        if str(meta.get("scene_id") or "") in linked_scenes:
            return True
        if str(meta.get("layout_id") or "") in linked_layouts:
            return True
        kid = str(meta.get("kit_id") or "")
        if kid and (kid in linked_worlds or kid in linked_vfx or kid in linked_ui or kid in linked_dir):
            return True
        return False

    packs_included: list[dict[str, Any]] = []
    merged_by_res: dict[str, dict[str, Any]] = {}
    if PACKS_ROOT.is_dir():
        candidates: list[tuple[float, str]] = []
        seen_ids: set[str] = set()
        for zp in PACKS_ROOT.glob("*.zip"):
            seen_ids.add(zp.stem)
            candidates.append((zp.stat().st_mtime, zp.stem))
        for d in PACKS_ROOT.iterdir():
            if d.is_dir() and d.name not in seen_ids:
                candidates.append((d.stat().st_mtime, d.name))
        # Iterate oldest -> newest so newest export wins on res_path collisions
        candidates.sort(key=lambda item: item[0])
        for _mtime, pid in candidates:
            if not SAFE_ID_RE.match(pid):
                continue
            pdir = (PACKS_ROOT / pid).resolve()
            zpath = (PACKS_ROOT / f"{pid}.zip").resolve()
            meta = _read_pack_manifest_meta(pdir, zpath)
            if not meta or not meta.get("godot_res_root"):
                continue
            if not _pack_matches_project(meta):
                continue
            pm = _build_pack_sync_manifest_sync(pid)
            packs_included.append({
                "pack_id": pid,
                "godot_res_root": pm["godot_res_root"],
                "file_count": pm["file_count"],
            })
            for fentry in pm["files"]:
                merged_by_res[fentry["res_path"]] = {
                    **fentry,
                    "pack_id": pid,
                    "godot_res_root": pm["godot_res_root"],
                }

    files_list = [merged_by_res[k] for k in sorted(merged_by_res)]
    return {
        "ok": True,
        "project_id": proj["id"],
        "project_name": proj["name"],
        "packs_included": packs_included,
        "file_count": len(files_list),
        "files": files_list,
    }


def _build_godot4_plugin_zip_bytes() -> bytes:
    if not GODOT4_PLUGIN_DIR.is_dir():
        raise web.HTTPNotFound(text="Godot 4 sync plugin files not found on disk")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(GODOT4_PLUGIN_DIR.rglob("*")):
            if fp.is_file():
                rel = fp.relative_to(GODOT4_PLUGIN_DIR).as_posix()
                zf.write(fp, arcname=f"addons/game_asset_studio_sync/{rel}")
    return buf.getvalue()


def _validate_optional_project_sync(raw_pid: Any) -> str:
    pid = str(raw_pid or "").strip()
    if not pid:
        return ""
    try:
        proj = projects.get_project(PROJECTS_ROOT, pid)
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    if proj is None:
        raise web.HTTPBadRequest(text=f"Unknown projectId: {pid}")
    return str(proj["id"])


def _project_roots_map() -> dict[str, Path]:
    return {
        "projects_root": PROJECTS_ROOT,
        "jobs_root": JOBS_ROOT,
        "chars_root": CHARACTERS_ROOT,
        "worlds_root": WORLD_KITS_ROOT,
        "vfx_root": VFX_KITS_ROOT,
        "ui_kits_root": UI_KITS_ROOT,
        "ui_layouts_root": UI_LAYOUTS_ROOT,
        "dir_kits_root": DIRECTIONAL_KITS_ROOT,
        "mod_chars_root": MODULAR_CHARS_ROOT,
        "scenes_root": SCENES_ROOT,
        "audio_kits_root": AUDIO_KITS_ROOT,
        "voice_identities_root": VOICE_IDENTITIES_ROOT,
    }


def _extract_project_fields(body: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    aliases = {
        "name": ("name",),
        "description": ("description",),
        "default_profile": ("default_profile", "defaultProfile"),
        "target_engine": ("target_engine", "targetEngine"),
        "perspective": ("perspective",),
        "default_resolution": ("default_resolution", "defaultResolution"),
        "palette": ("palette",),
        "tags": ("tags",),
        "references": ("references",),
        "linked_jobs": ("linked_jobs", "linkedJobs"),
        "linked_characters": ("linked_characters", "linkedCharacters"),
        "linked_ui_kits": ("linked_ui_kits", "linkedUiKits"),
        "linked_ui_layouts": ("linked_ui_layouts", "linkedUiLayouts"),
        "ui_design_system": ("ui_design_system", "uiDesignSystem"),
        "style_guide": ("style_guide", "styleGuide"),
        "notes": ("notes",),
    }
    for key, cands in aliases.items():
        for cand in cands:
            if cand in body and body[cand] is not None:
                val = body[cand]
                if key in {"style_guide", "ui_design_system", "palette", "tags", "references"} and isinstance(val, str):
                    s_val = val.strip()
                    if s_val.startswith(("{", "[")):
                        try:
                            val = json.loads(s_val)
                        except json.JSONDecodeError as exc:
                            raise web.HTTPBadRequest(text=f"Invalid JSON in {cand}: {exc}") from exc
                out[key] = val
                break
    return out


def _list_project_assets_sync(
    project_id: str,
    *,
    kind: str = "",
    review_state: str = "",
    search: str = "",
) -> dict[str, Any]:
    try:
        proj = projects.get_project(PROJECTS_ROOT, project_id)
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    if proj is None:
        raise web.HTTPNotFound(text=f"Project not found: {project_id}")

    kind_filter = kind.strip().lower()
    review_filter = review_state.strip().lower()
    search_filter = search.strip().lower()

    all_assets: list[dict[str, Any]] = []
    missing_jobs: list[str] = []
    review_counts = {"pending": 0, "approved": 0, "rejected": 0}
    for jid in proj.get("linked_jobs", []):
        try:
            jdir = _safe_job_dir(jid)
        except web.HTTPException:
            missing_jobs.append(jid)
            continue
        if not jdir.is_dir():
            missing_jobs.append(jid)
            continue
        scanned = _scan_job_assets_sync(jid)
        for asset in scanned.get("assets", []):
            item = dict(asset)
            item["job_id"] = jid
            item["project_id"] = proj["id"]
            all_assets.append(item)

    all_assets.sort(key=lambda item: float(item.get("mtime") or 0.0), reverse=True)

    filtered: list[dict[str, Any]] = []
    for item in all_assets:
        if kind_filter and str(item.get("kind") or "").lower() != kind_filter:
            continue
        if review_filter and str(item.get("review_state") or "").lower() != review_filter:
            continue
        if search_filter:
            hay = " ".join(
                [
                    str(item.get("name") or ""),
                    str(item.get("id") or ""),
                    str(item.get("job_id") or ""),
                    str(item.get("file") or ""),
                ]
            ).lower()
            if search_filter not in hay:
                continue
        rstate = str(item.get("review_state") or "pending")
        if rstate in review_counts:
            review_counts[rstate] += 1
        filtered.append(item)

    linked_chars: list[dict[str, Any]] = []
    for cid in proj.get("linked_characters", []):
        try:
            linked_chars.append(character_identity.load_character_identity(CHARACTERS_ROOT, cid))
        except Exception:
            continue

    return {
        "ok": True,
        "project": proj,
        "assets": filtered,
        "total_assets": len(all_assets),
        "filtered_count": len(filtered),
        "review_counts": review_counts,
        "characters": linked_chars,
        "missing_jobs": missing_jobs,
    }


async def _attach_to_project_and_broadcast(
    state: StudioState,
    project_id: str,
    *,
    job_id: str = "",
    character_id: str = "",
) -> None:
    if not project_id:
        return
    if job_id:
        await asyncio.to_thread(projects.attach_job_to_project, PROJECTS_ROOT, project_id, job_id)
    if character_id:
        await asyncio.to_thread(projects.attach_character_to_project, PROJECTS_ROOT, project_id, character_id)
    projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
    await state.broadcast("projects_list", projs)


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
ALLOWED_JOB_ASSET_EXTS = {".png", ".gif", ".jpg", ".jpeg", ".webp", ".bmp", ".svg", ".mp4", ".webm", ".wav", ".ogg"}


def _is_allowed_local_origin(origin: str) -> bool:
    """Strictly verify Origin against loopback hosts or STUDIO_ALLOWED_ORIGINS (defeats DNS rebinding)."""
    cleaned = origin.strip().rstrip("/").lower()
    if not cleaned:
        return True
    extra_raw = os.environ.get("STUDIO_ALLOWED_ORIGINS", "")
    if extra_raw:
        extra = {o.strip().rstrip("/").lower() for o in extra_raw.split(",") if o.strip()}
        if cleaned in extra:
            return True
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


@web.middleware
async def _origin_csrf_middleware(req: web.Request, handler: Any) -> web.StreamResponse:
    """Block cross-origin/cross-site mutating requests and CSWSH WebSocket upgrades while permitting local tools."""
    method = req.method.upper()
    is_ws = req.path == "/ws"
    if method in ("POST", "PUT", "PATCH", "DELETE") or is_ws:
        sec_fetch_site = req.headers.get("Sec-Fetch-Site", "").strip().lower()
        if sec_fetch_site == "cross-site":
            raise web.HTTPForbidden(
                text="Cross-site requests are blocked by localhost CSRF/CSWSH protection"
            )
        origin = req.headers.get("Origin", "").strip()
        if origin and not _is_allowed_local_origin(origin):
            raise web.HTTPForbidden(
                text="Cross-origin requests are blocked by localhost CSRF/CSWSH protection"
            )
    resp = await handler(req)
    if not isinstance(resp, web.WebSocketResponse):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
    return resp


def build_app(state: StudioState) -> web.Application:
    routes = web.RouteTableDef()

    library_type = LaptopLibrary if laptop_models.active() else ModelLibrary
    library = library_type(MODELS_DIR, Path(os.environ.get("AUDIO_MODELS_DIR", str(MODELS_DIR / "audio"))))

    @routes.get("/models")
    async def model_page(_req: web.Request) -> web.StreamResponse:
        response = web.FileResponse(UI_DIR / "models.html", headers={"Cache-Control": "no-cache"})
        response.set_cookie(HUMAN_SESSION_COOKIE, HUMAN_SESSION_SECRET, path="/", httponly=True, samesite="Strict")
        return response

    @routes.get("/api/model-library")
    async def model_inventory(_req: web.Request) -> web.Response:
        rows = await asyncio.to_thread(library.inventory)
        return web.json_response({"models": rows, "jobs": library.jobs, "profile": "laptop-6gb" if laptop_models.active() else "upstream"}, headers={"Cache-Control": "no-store"})

    @routes.post("/api/model-library/{key}/{action}")
    async def model_action(req: web.Request) -> web.Response:
        if req.content_type != "application/json" or not hmac.compare_digest(
            req.cookies.get(HUMAN_SESSION_COOKIE, ""), HUMAN_SESSION_SECRET
        ):
            raise web.HTTPForbidden(text="Open the model library to continue.")
        key, action = req.match_info["key"], req.match_info["action"]
        if action == "download" and (key in library.visual or key in library.audio):
            library.start(key)
            return web.json_response({"ok": True}, status=202)
        if action == "size" and library.can_check_size(key):
            try:
                async with library.session() as session:
                    size = await library.fetch_size(key, session)
                return web.json_response({"bytes": size})
            except (aiohttp.ClientError, OSError, ValueError, KeyError, TypeError) as exc:
                return web.json_response({"error": library.error_message(exc)}, status=502)
        raise web.HTTPNotFound()

    def _parse_wait_for_gpu_s(body: dict[str, Any]) -> float:
        raw = body.get("waitForGpuS") if "waitForGpuS" in body else body.get("wait_for_gpu_s", 0)
        if raw is None or raw == "":
            return 0.0
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=f"Invalid wait_for_gpu_s: {exc}") from exc
        if math.isnan(val) or math.isinf(val) or val < 0.0:
            raise web.HTTPBadRequest(text=f"wait_for_gpu_s must be a non-negative finite number, got {raw!r}")
        return min(120.0, val)

    @asynccontextmanager
    async def _workbench_gpu_guard(op_name: str, *, requires_gpu: bool, wait_for_gpu_s: float = 0.0):
        if not requires_gpu:
            yield
            return
        t0 = time.monotonic()
        deadline = t0 + max(0.0, float(wait_for_gpu_s or 0.0))

        def _raise_gpu_conflict(busy_kind: str) -> None:
            busy_jid = state.job.get("job_id") if state.job.get("running") else None
            busy_pid = state.job.get("project_id") if state.job.get("running") else None
            busy_op = state.gpu_interactive_active
            if busy_kind == "batch_job":
                msg = (
                    f"GPU is busy running batch job '{busy_jid or 'active'}'"
                    f" (project '{busy_pid or 'none'}'); wait for completion or cancel before running {op_name}."
                )
            else:
                msg = f"GPU is busy running '{busy_op or 'workbench preview'}'; retry once it finishes."
            payload = {
                "ok": False,
                "error": "gpu_busy",
                "op": op_name,
                "busy_kind": busy_kind,
                "busy_job_id": busy_jid,
                "busy_project_id": busy_pid,
                "busy_op": busy_op,
                "waited_s": round(time.monotonic() - t0, 2),
                "message": msg,
            }
            raise web.HTTPConflict(text=json.dumps(payload), content_type="application/json")

        while True:
            if not state.job.get("running") and not state.comfy_draining and not state.gpu_interactive_lock.locked():
                async with state.gpu_interactive_lock:
                    if not state.job.get("running") and not state.comfy_draining:
                        await _unload_audio_service_best_effort(state)
                        state.gpu_interactive_active = op_name
                        try:
                            yield
                        finally:
                            state.gpu_interactive_active = None
                            await asyncio.to_thread(ai_inpaint._release_cached_birefnet)
                        return
            rem = deadline - time.monotonic()
            if rem <= 0:
                _raise_gpu_conflict("batch_job" if (state.job.get("running") or state.comfy_draining) else "workbench_preview")
            await asyncio.sleep(min(0.2, rem))

    def _resolve_review_actor(req: web.Request, *, is_recommendation: bool = False) -> tuple[str, str]:
        """Derive authoritative approval provenance from server cookie vs agent headers (never body updatedBy)."""
        is_mcp = req.headers.get("X-Studio-Actor", "").strip().lower() == "mcp_agent"
        if is_recommendation:
            return ("mcp_agent" if is_mcp else "agent_reviewer"), "agent"
        cookie_val = req.cookies.get(HUMAN_SESSION_COOKIE, "")
        is_human_session = bool(cookie_val) and hmac.compare_digest(cookie_val, HUMAN_SESSION_SECRET) and not is_mcp
        if is_human_session:
            return "user", "human"
        return ("mcp_agent" if is_mcp else "agent_unverified"), "agent"

    @routes.get("/")
    async def index(_req: web.Request) -> web.StreamResponse:
        resp = web.FileResponse(UI_DIR / "index.html")
        resp.headers["Cache-Control"] = "no-cache"
        resp.set_cookie(
            HUMAN_SESSION_COOKIE,
            HUMAN_SESSION_SECRET,
            path="/",
            httponly=True,
            samesite="Strict",
        )
        return resp

    @routes.get("/static/{relpath:.+}")
    async def serve_static(req: web.Request) -> web.StreamResponse:
        raw_rel = str(req.match_info.get("relpath") or "").replace("\\", "/").strip("/")
        if not raw_rel or ".." in raw_rel.split("/"):
            raise web.HTTPBadRequest(text="Invalid static path")
        target = (STATIC_DIR / raw_rel).resolve()
        try:
            target.relative_to(STATIC_DIR)
        except ValueError as exc:
            raise web.HTTPForbidden(text="Path escapes static directory") from exc
        if not target.is_file():
            raise web.HTTPNotFound(text=f"Static file not found: {raw_rel}")
        return _asset_file_response(req, target)

    @routes.get("/ws")
    async def ws_handler(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=25)
        await ws.prepare(req)
        state.clients.add(ws)
        try:
            snap = await asyncio.to_thread(state.snapshot)
            await ws.send_str(json.dumps({"type": "snapshot", "data": snap}))
            async for _msg in ws:
                pass
        finally:
            state.clients.discard(ws)
        return ws

    @routes.get("/api/state")
    async def api_state(_req: web.Request) -> web.Response:
        snap = await asyncio.to_thread(state.snapshot)
        return web.json_response(snap)

    @routes.get("/api/job_state")
    async def api_job_state(req: web.Request) -> web.Response:
        if state.job["running"] and state.job["started_at"]:
            state.job["elapsed_s"] = round(time.time() - state.job["started_at"], 1)
        q_snap = state.queue_snapshot()
        payload: dict[str, Any] = {
            "job": state.job,
            "queue": q_snap,
            "active_job_id": q_snap.get("active_job_id"),
            "active_job_project_id": q_snap.get("active_job_project_id"),
        }
        q_jid = str(req.query.get("job_id") or "").strip()
        if q_jid:
            matched = next(
                (it for it in reversed(state.queue_items) if str(it.get("job_id") or it.get("id") or "") == q_jid),
                None,
            )
            if matched is None and SAFE_ID_RE.match(q_jid):
                try:
                    js_file = (_safe_job_dir(q_jid) / "job_state.json").resolve()
                    if js_file.is_file():
                        matched = json.loads(js_file.read_text(encoding="utf-8"))
                except Exception:
                    matched = None
            queued_ids = [
                str(it.get("job_id") or it.get("id") or "")
                for it in state.queue_items
                if it.get("status") == "queued"
            ]
            if isinstance(matched, dict) and matched.get("status") == "queued" and q_jid in queued_ids:
                q_pos: int | None = queued_ids.index(q_jid) + 1
                jobs_ahead = (q_pos - 1) + (1 if state.job.get("running") else 0)
            elif (isinstance(matched, dict) and matched.get("status") == "running") or (
                state.job.get("running") and str(state.job.get("job_id") or "") == q_jid
            ):
                q_pos = 0
                jobs_ahead = 0
            else:
                q_pos = None
                jobs_ahead = 0
            payload["queried_item"] = copy.deepcopy(matched)
            payload["queue_position"] = q_pos
            payload["jobs_ahead"] = jobs_ahead
            payload["queried_project_id"] = matched.get("project_id") if isinstance(matched, dict) else None
        return web.json_response(payload)

    @routes.get("/api/jobs")
    async def api_jobs(_req: web.Request) -> web.Response:
        jobs = await asyncio.to_thread(_list_jobs_sync)
        return web.json_response({"jobs": jobs})

    @routes.get("/api/job_assets/{job_id}")
    async def api_job_assets(req: web.Request) -> web.Response:
        job_id = req.match_info["job_id"]
        data = await asyncio.to_thread(_scan_job_assets_sync, job_id)
        return web.json_response(data)

    @routes.get("/api/jobs/{job_id}/contact_sheet")
    async def api_job_contact_sheet(req: web.Request) -> web.Response:
        job_id = req.match_info["job_id"]
        try:
            max_items = max(1, min(32, int(req.query.get("max_items") or 16)))
            thumb_size = max(96, min(320, int(req.query.get("thumb_size") or 192)))
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=f"Invalid contact_sheet query param: {exc}") from exc
        data = await asyncio.to_thread(
            _build_job_contact_sheet_sync,
            job_id,
            max_items=max_items,
            thumb_size=thumb_size,
        )
        return web.json_response(data)

    @routes.get("/assets/{job_id}/{filename}")
    async def serve_asset(req: web.Request) -> web.FileResponse:
        raw_job_id = str(req.match_info["job_id"] or "")
        if raw_job_id.startswith("_"):
            raise web.HTTPForbidden(text="Internal studio directories are not directly servable")
        file_path = _safe_job_file(raw_job_id, req.match_info["filename"])
        if file_path.suffix.lower() not in ALLOWED_JOB_ASSET_EXTS:
            raise web.HTTPForbidden(text=f"Unsupported asset file type: {file_path.suffix or 'none'}")
        if not file_path.is_file():
            raise web.HTTPNotFound(text="Asset not found")
        return _asset_file_response(req, file_path)

    @routes.post("/api/run/stills")
    async def api_run_stills(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        prompts_text = str(body.get("promptsText", "")).strip()
        items = _parse_prompt_lines(prompts_text)
        if not items:
            raise web.HTTPBadRequest(text="Please enter at least one creature/asset prompt")
        if len(items) > MAX_BATCH_ITEMS_HARD:
            raise web.HTTPBadRequest(text=f"Batch exceeds hard limit of {MAX_BATCH_ITEMS_HARD} items")
        if len(items) > MAX_BATCH_ITEMS_AUTO and not bool(body.get("confirmLargeBatch")):
            raise web.HTTPBadRequest(
                text=f"Batch has {len(items)} items (auto limit {MAX_BATCH_ITEMS_AUTO}). Pass confirmLargeBatch=true to confirm."
            )

        prof_name = Path(str(body.get("profile") or ("laptop_klein.json" if laptop_models.active() else "hd2d_monster_sprite.json"))).name
        prof_path = _safe_profile_path(prof_name)
        if not prof_path.is_file():
            raise web.HTTPBadRequest(text=f"Profile not found: {prof_name}")
        try:
            prof_data = json.loads(prof_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise web.HTTPBadRequest(text=f"Failed to parse profile {prof_name}: {exc}") from exc

        tier = str(body.get("tier") or ("fast" if laptop_models.active() else "pbr20")).strip().lower()
        if laptop_models.active() and tier != "fast":
            raise web.HTTPBadRequest(text="The laptop-6gb profile uses the Klein 4 fast tier.")
        is_fast = (tier == "fast")
        if is_fast and laptop_models.active() and os.environ.get("STUDIO_MANAGED_COMFY") == "1":
            rows = await asyncio.to_thread(library.inventory)
            missing = [row["name"] for row in rows if row["id"] in laptop_models.klein_required() and row["status"] != "available"]
            if missing:
                raise web.HTTPPreconditionFailed(text="Install or verify these files in Model library: " + ", ".join(missing))
        no_lightning = (tier != "lightning8") and (not is_fast)
        steps = int(body.get("steps") or (4 if is_fast else (20 if no_lightning else 8)))
        cfg = float(body.get("cfg") if body.get("cfg") is not None else (1.0 if (is_fast or not no_lightning) else 3.5))
        raw_easycache = (
            body.get("easyCache")
            if body.get("easyCache") is not None
            else (
                body.get("easy_cache")
                if body.get("easy_cache") is not None
                else (
                    prof_data.get("easyCache")
                    if prof_data.get("easyCache") is not None
                    else prof_data.get("easy_cache")
                )
            )
        )
        easycache = max(0.0, min(0.5, float(raw_easycache if raw_easycache is not None else (0.15 if no_lightning else 0.0))))
        prof_w = int(body.get("width") or prof_data.get("width", 768))
        prof_h = int(body.get("height") or prof_data.get("height", 768))
        if laptop_models.active():
            default_bs = 1
        elif is_fast or ((not no_lightning) and max(prof_w, prof_h) <= 512):
            default_bs = 8
        else:
            default_bs = 4
        batch_size = max(1, min(8, int(body.get("batchSize") or default_bs)))
        auto_reroll = max(0, min(3, int(body.get("autoReroll") if body.get("autoReroll") is not None else 1)))
        base_seed = int(body.get("seed") if body.get("seed") is not None else 9601)

        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        use_proj_style = bool(
            body.get("useProjectStyle") if "useProjectStyle" in body else body.get("use_project_style", True)
        )
        use_proj_refs = bool(
            body.get("useProjectStyleRefs") if "useProjectStyleRefs" in body else body.get("use_project_style_refs", True)
        )
        exclude_materials = bool(
            body.get("excludeMaterials") if "excludeMaterials" in body else body.get("exclude_materials", False)
        )
        raw_cut = str(prof_data.get("cutout", "birefnet")).strip().lower()
        norm_cutout = {"rembg": "birefnet", "colorkey": "black_flood", "black": "black_flood"}.get(raw_cut, raw_cut or "birefnet")
        prof_cat = str(prof_data.get("assetCategory") or prof_data.get("category") or "").strip().lower()
        if not prof_cat:
            prof_lower = prof_name.lower()
            if norm_cutout == "none" and ("tile" in prof_lower or "terrain" in prof_lower):
                prof_cat = "world_tile"
            elif norm_cutout == "none" and ("backdrop" in prof_lower or "stage" in prof_lower):
                prof_cat = "world_backdrop"
            elif norm_cutout == "none" and "vfx" in prof_lower:
                prof_cat = "vfx"
            elif "icon" in prof_lower:
                prof_cat = "ui_icon"
            elif "portrait" in prof_lower or "headshot" in prof_lower:
                prof_cat = "portrait"
            elif "prop" in prof_lower:
                prof_cat = "world_prop"
            else:
                prof_cat = "still"
        camera_lock = str(prof_data.get("cameraLock") or "").strip()
        negative_lock = str(prof_data.get("negativeLock") or "").strip()

        req_subject_type = str(body.get("subjectType") or body.get("subject_type") or "").strip().lower()
        ref_job_id = str(body.get("refJobId") or body.get("ref_job_id") or "").strip()
        ref_file = str(body.get("refFile") or body.get("ref_file") or "").strip()
        if (ref_job_id and not ref_file) or (ref_file and not ref_job_id):
            raise web.HTTPBadRequest(text="Both refJobId and refFile must be provided together")
        ref_src_path: Path | None = None
        if ref_job_id and ref_file:
            ref_src_path = _safe_job_file(ref_job_id, ref_file)
            if not ref_src_path.is_file():
                raise web.HTTPBadRequest(text=f"Reference asset not found: {ref_job_id}/{ref_file}")
        proj_obj = (
            await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, project_id)
            if project_id
            else None
        )
        directives = (
            await asyncio.to_thread(
                style_guide.compile_style_directives,
                proj_obj,
                asset_category=prof_cat,
                roots=_project_roots_map(),
                exclude_materials=exclude_materials,
                camera_override=camera_lock,
                subject_type=req_subject_type,
                subject_prompt=items[0][1] if len(items) == 1 else "",
            )
            if (proj_obj and use_proj_style)
            else None
        )

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        label = _sanitize_slug(str(body.get("jobName", "")), "stills")
        job_id, job_dir = _unique_job_id(f"{ts}_{label}")

        ref_matte_path: Path | None = None
        if ref_src_path is not None:
            def _make_edit_matte() -> Path:
                m_out = job_dir / "_ref_source_matte.png"
                canvas = Image.new("RGBA", (768, 768), (27, 30, 36, 255))
                with Image.open(ref_src_path) as im:
                    spr = im.convert("RGBA")
                    max_box = 560
                    scale = min(max_box / max(1, spr.width), max_box / max(1, spr.height))
                    nw = max(1, int(round(spr.width * scale)))
                    nh = max(1, int(round(spr.height * scale)))
                    resized = spr.resize((nw, nh), Image.Resampling.LANCZOS)
                    canvas.alpha_composite(resized, ((768 - nw) // 2, (768 - nh) // 2))
                canvas.convert("RGB").save(m_out, "PNG")
                return m_out

            ref_matte_path = await asyncio.to_thread(_make_edit_matte)

        req_quant = str(body.get("quant") or "").strip().lower()
        raw_eff_quant = req_quant if req_quant in {"auto", "q4", "q6", "nvfp4"} else str(prof_data.get("quant", "auto"))
        eff_quant = gpu_caps.resolve_concept_quant(raw_eff_quant, MODELS_DIR, prefer_q6=bool(no_lightning))
        raw_px_grid = (
            body.get("pixelArtGrid")
            if "pixelArtGrid" in body
            else (body.get("pixel_art_grid") if "pixel_art_grid" in body else body.get("pixelArt"))
        )
        px_grid = int(raw_px_grid) if raw_px_grid is not None else int(prof_data.get("pixelArtGrid", 0))
        if px_grid != 0:
            px_grid = max(16, min(640, px_grid))
        raw_px_colors = body.get("pixelColors") if "pixelColors" in body else body.get("pixel_colors")
        eff_px_colors = max(8, min(256, int(raw_px_colors if raw_px_colors is not None else (prof_data.get("pixelColors") or 48))))
        manifest_defaults: dict[str, Any] = {
            "profile": str(prof_path),
            "assetCategory": prof_cat,
            "quant": eff_quant,
            "clipDevice": "default",
            "noLightning": no_lightning,
            "steps": steps,
            "cfg": cfg,
            "easyCache": easycache,
            "width": prof_w,
            "height": prof_h,
            "cutout": norm_cutout,
            "exportSize": int(prof_data.get("exportSize", 384)),
            "padMargin": int(prof_data.get("padMargin", 16)),
            "pixelArt": px_grid,
            "pixelArtGrid": px_grid,
            "pixelColors": eff_px_colors,
        }
        stills_list: list[dict[str, Any]] = []
        active_dir = bool(directives and directives.get("active"))
        sg_raw = (proj_obj or {}).get("style_guide") or {}
        override_prof = bool(
            active_dir and (
                sg_raw.get("art_direction")
                or str(sg_raw.get("shading_style") or "auto") != "auto"
                or str(sg_raw.get("line_style") or "none") != "none"
            )
        )
        eff_refs = list(directives.get("reference_paths") or []) if (active_dir and use_proj_refs) else []
        if active_dir and int((directives.get("outline_ops") or {}).get("outline_px") or 0) > 0:
            manifest_defaults["outlineOps"] = directives["outline_ops"]
        if active_dir and directives.get("palette_lock_ops"):
            manifest_defaults["paletteLockOps"] = directives["palette_lock_ops"]
        if active_dir and directives.get("style_lora"):
            manifest_defaults["styleLora"] = directives["style_lora"]

        for idx, (nm, pr) in enumerate(items):
            item_entry: dict[str, Any] = {
                "name": nm,
                "out": str(job_dir),
                "seed": base_seed + idx * 101,
                "prompt": pr,
            }
            if active_dir and directives is not None:
                using_refs = bool(eff_refs)
                if prof_cat == "world_tile":
                    base_p = (
                        f"{pr}, seamless tileable full-bleed flat 2D ground surface texture edge to edge, uniform flat overhead lighting, zero border, zero frame, zero isolated object"
                        if (override_prof or using_refs)
                        else pr
                    )
                    base_n = (
                        str(prof_data.get("negativePrompt") or "").strip()
                        or "border, frame, UI, vignette, drop shadow, cast shadow, perspective horizon, isometric cube, floating tile, isolated object, text, watermark, blurry"
                    )
                elif prof_cat == "world_backdrop":
                    base_p = (
                        f"{pr}, full-bleed wide 2D stage backdrop environment filling the entire frame edge to edge, zero foreground character, zero UI border, zero text"
                        if (override_prof or using_refs)
                        else pr
                    )
                    if camera_lock and (override_prof or using_refs):
                        base_p = f"{camera_lock}, {base_p}"
                    base_n = (
                        str(prof_data.get("negativePrompt") or "").strip()
                        or "foreground character, UI health bar, HUD, arcade bezel, border, frame, split screen, text, letters, watermark, isometric angle"
                    )
                elif prof_cat == "vfx":
                    base_p = (
                        f"{pr}, single centered luminous 2D game visual effect isolated on pure solid black #000000 background"
                        if (override_prof or using_refs)
                        else pr
                    )
                    base_n = (
                        str(prof_data.get("negativePrompt") or "").strip()
                        or "sprite sheet, grid, collage, characters, scenery, border, frame, text, watermark"
                    )
                else:
                    base_p = (
                        f"{pr}, complete centered single 2D game object floating cleanly in empty open air against a uniform solid #1B1E24 neutral matte background with wide empty margin all around"
                        if (override_prof or using_refs)
                        else pr
                    )
                    if camera_lock and (override_prof or using_refs):
                        base_p = f"{camera_lock}, {base_p}"
                    base_n = (
                        "blurry, text, watermark, signature, split screen, collage, pedestal, plinth, stone slab, stone base, platform, diorama, ruins, stairs, pillars, ground plane, sunbeam, light rays, busy scenery background, cropped subject, floor cast shadow"
                        if (override_prof or using_refs)
                        else str(prof_data.get("negativePrompt", ""))
                    )
                if negative_lock and negative_lock.lower() not in base_n.lower():
                    base_n = f"{base_n}, {negative_lock}" if base_n else negative_lock
                item_dir = (
                    style_guide.compile_style_directives(
                        proj_obj,
                        asset_category=prof_cat,
                        roots=_project_roots_map(),
                        exclude_materials=exclude_materials,
                        camera_override=camera_lock,
                        subject_type=req_subject_type,
                        subject_prompt=pr,
                    )
                    if len(items) > 1
                    else directives
                )
                inj_p, inj_n = style_guide.inject_style_into_prompt(
                    base_p,
                    base_n,
                    item_dir,
                    using_style_refs=using_refs,
                )
                item_entry["prompt"] = inj_p
                if inj_n:
                    item_entry["negative"] = inj_n
                if override_prof or using_refs:
                    item_entry["rawPrompt"] = True
                if using_refs:
                    item_entry["mode"] = "style"
                    req_quant = str(body.get("quant") or "").strip().lower()
                    item_entry["quant"] = gpu_caps.resolve_edit_quant(
                        req_quant if req_quant in {"auto", "q4", "q6", "nvfp4"} else "auto",
                        MODELS_DIR,
                        prefer_q6=bool(no_lightning),
                    )
                    item_entry["steps"] = steps
                    item_entry["cfg"] = cfg
                    item_entry["noLightning"] = no_lightning
                    item_entry["easyCache"] = easycache
                    for r_idx, ref_path in enumerate(eff_refs[:3], start=1):
                        item_entry[f"ref{r_idx}"] = str(ref_path)
            if ref_matte_path is not None and ref_src_path is not None:
                item_entry["mode"] = "style"
                item_entry["heroRef"] = str(ref_src_path)
                item_entry["rawPrompt"] = True
                req_quant_ref = str(body.get("quant") or "").strip().lower()
                item_entry["quant"] = gpu_caps.resolve_edit_quant(
                    req_quant_ref if req_quant_ref in {"auto", "q4", "q6", "nvfp4"} else "auto",
                    MODELS_DIR,
                    prefer_q6=bool(no_lightning),
                )
                item_entry["steps"] = steps
                item_entry["cfg"] = cfg
                item_entry["noLightning"] = no_lightning
                item_entry["easyCache"] = easycache
                combined_refs = [ref_matte_path] + [r for r in eff_refs if Path(r).resolve() != ref_src_path.resolve()][:2]
                for r_idx, r_path in enumerate(combined_refs[:3], start=1):
                    item_entry[f"ref{r_idx}"] = str(r_path)
            if is_fast and (laptop_models.active() or (not (active_dir and eff_refs) and ref_matte_path is None)):
                item_entry["mode"] = "fast"
            stills_list.append(item_entry)

        manifest: dict[str, Any] = {
            "projectId": project_id or None,
            **({"sourceJobId": ref_job_id, "sourceHeroFile": ref_file} if (ref_job_id and ref_file) else {}),
            "defaults": manifest_defaults,
            "stills": stills_list,
        }
        if active_dir and directives is not None:
            manifest["projectStyleGuide"] = directives
        manifest_path = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        qinfo = await state.enqueue_batch_job(
            job_id=job_id,
            kind="stills",
            items_total=len(items),
            manifest_path=manifest_path,
            summary_path=summary_path,
            extra_args=["--batch-size", str(batch_size), "--auto-reroll", str(auto_reroll), "--no-async-cutout"],
            project_id=project_id,
        )
        await _attach_to_project_and_broadcast(state, project_id, job_id=job_id)
        warnings: list[str] = []
        if cfg <= 1.0 and any(str(it.get("negative") or "").strip() for it in stills_list):
            warnings.append(
                "Running with cfg <= 1.0 (lightning8/fast) disables negative prompt & style guardrail enforcement; use tier='pbr20' when you need strict negative locks."
            )
        return web.json_response({"ok": True, "job_id": job_id, "project_id": project_id or None, "items": len(items), **({"warnings": warnings} if warnings else {}), **qinfo})

    def _decode_validated_image_bytes(
        raw_val: Any,
        label: str,
        *,
        max_bytes: int = 20 * 1024 * 1024,
        max_dim: int = 8192,
        max_pixels: int = 33_554_432,
    ) -> tuple[Image.Image, int]:
        s = str(raw_val or "").strip()
        if not s:
            raise ValueError(f"{label} image payload is required")
        if s.startswith("data:") and "," in s:
            s = s.split(",", 1)[1].strip()
        try:
            raw_bytes = base64.b64decode(s, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 in {label}: {exc}") from exc
        if not raw_bytes:
            raise ValueError(f"Decoded image is empty in {label}")
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"Decoded image in {label} exceeds {max_bytes // (1024 * 1024)} MB limit")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe_im:
                pw, ph = probe_im.size
                if pw <= 0 or ph <= 0 or pw > max_dim or ph > max_dim or (pw * ph) > max_pixels:
                    raise ValueError(
                        f"Decoded image dimensions {pw}x{ph} in {label} exceed {max_dim}px / {max_pixels // 1_000_000}MP limit"
                    )
                probe_im.verify()
            with Image.open(io.BytesIO(raw_bytes)) as src_im:
                rgba = ImageOps.exif_transpose(src_im).convert("RGBA")
                return rgba, len(raw_bytes)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Invalid or unreadable image in {label}: {exc}") from exc

    @routes.post("/api/jobs/import_image")
    async def api_import_image_asset(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_b64 = str(
            body.get("imageB64")
            or body.get("image_b64")
            or body.get("pngB64")
            or body.get("png_b64")
            or ""
        ).strip()
        if not raw_b64:
            raise web.HTTPBadRequest(text="imageB64 is required")
        try:
            rgba_im, _ = await asyncio.to_thread(_decode_validated_image_bytes, raw_b64, "imageB64")
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

        filename = str(body.get("filename") or "").strip()
        raw_asset_name = str(
            body.get("assetName")
            or body.get("asset_name")
            or (Path(filename).stem if filename else "imported_asset")
        ).strip()
        asset_name = _sanitize_slug(raw_asset_name, "imported_asset")
        job_label = _sanitize_slug(
            str(body.get("jobName") or body.get("job_name") or f"{asset_name}_import"),
            "import",
        )
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        run_cutout = bool(
            body.get("runCutout") if "runCutout" in body else body.get("run_cutout", False)
        )
        raw_es = body.get("exportSize") if "exportSize" in body else body.get("export_size")
        export_size = int(raw_es) if raw_es is not None else (512 if run_cutout else 0)
        if export_size != 0:
            export_size = max(64, min(2048, export_size))
        raw_pad = body.get("padMargin") if "padMargin" in body else body.get("pad_margin")
        pad_margin = max(0, min(128, int(raw_pad if raw_pad is not None else 16)))
        raw_grid = body.get("pixelArtGrid") if "pixelArtGrid" in body else body.get("pixel_art_grid")
        pixel_art_grid = int(raw_grid) if raw_grid is not None else 0
        if pixel_art_grid != 0:
            pixel_art_grid = max(16, min(256, pixel_art_grid))
        raw_colors = body.get("pixelColors") if "pixelColors" in body else body.get("pixel_colors")
        pixel_colors = max(8, min(256, int(raw_colors if raw_colors is not None else 48)))
        anchor = str(body.get("anchor") or "bottom-center").strip().lower()
        if anchor not in {"center", "bottom-center"}:
            raise web.HTTPBadRequest(text=f"Invalid anchor: {anchor}")
        notes = str(body.get("notes") or body.get("prompt") or "").strip()
        cleanup_preset = str(
            body.get("cleanupPreset") if "cleanupPreset" in body else body.get("cleanup_preset", "none")
        ).strip().lower()
        if cleanup_preset not in sprite_sheet_ingest.ALLOWED_CLEANUP_PRESETS:
            raise web.HTTPBadRequest(text=f"Invalid cleanup_preset: {cleanup_preset}")
        alpha_cutoff = max(0, min(240, _parse_int_arg(
            body.get("alphaCutoff") if "alphaCutoff" in body else body.get("alpha_cutoff"), 8, "alpha_cutoff"
        )))
        raw_defr = body.get("defringeStrength") if "defringeStrength" in body else body.get("defringe_strength")
        defringe_strength = max(0.0, min(1.0, float(raw_defr if raw_defr is not None else 0.15)))
        strip_floor_shadow = bool(
            body.get("stripFloorShadow") if "stripFloorShadow" in body else body.get("strip_floor_shadow", False)
        )

        raw_crop = body.get("cropBox") if "cropBox" in body else body.get("crop_box")
        if raw_crop is not None:
            if not isinstance(raw_crop, (list, tuple)) or len(raw_crop) != 4:
                raise web.HTTPBadRequest(text="cropBox must be a 4-element [x1, y1, x2, y2] list")
            try:
                vals = [float(v) for v in raw_crop]
            except (TypeError, ValueError) as exc:
                raise web.HTTPBadRequest(text="cropBox values must be numeric") from exc
            if min(vals) < 0.0:
                raise web.HTTPBadRequest(text="cropBox coordinates must be non-negative")
            if max(vals) <= 1.0:
                cx1 = int(round(vals[0] * rgba_im.width))
                cy1 = int(round(vals[1] * rgba_im.height))
                cx2 = int(round(vals[2] * rgba_im.width))
                cy2 = int(round(vals[3] * rgba_im.height))
            else:
                cx1 = int(round(vals[0]))
                cy1 = int(round(vals[1]))
                cx2 = int(round(vals[2]))
                cy2 = int(round(vals[3]))
            cx1 = max(0, min(rgba_im.width, cx1))
            cy1 = max(0, min(rgba_im.height, cy1))
            cx2 = max(0, min(rgba_im.width, cx2))
            cy2 = max(0, min(rgba_im.height, cy2))
            if cx2 <= cx1 or cy2 <= cy1:
                raise web.HTTPBadRequest(text="cropBox must satisfy x2 > x1 and y2 > y1 within image bounds")
            rgba_im = rgba_im.crop((cx1, cy1, cx2, cy2))

        birefnet_model = laptop_models.birefnet_path(MODELS_DIR).resolve()
        if run_cutout and not birefnet_model.is_file():
            raise web.HTTPServiceUnavailable(
                text=f"BiRefNet ONNX model not found at {birefnet_model}"
            )
        has_meaningful_alpha = bool((np.asarray(rgba_im, dtype=np.uint8)[:, :, 3] < 250).mean() >= 0.02)
        will_use_birefnet = bool(
            birefnet_model.is_file()
            and (run_cutout or cleanup_preset == "birefnet" or (cleanup_preset == "auto" and not has_meaningful_alpha))
        )
        wait_for_gpu_s = float(body.get("waitForGpuS") if "waitForGpuS" in body else body.get("wait_for_gpu_s", 30.0))

        t0 = time.perf_counter()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id, job_dir = _unique_job_id(f"{ts}_{job_label}")
        raw_path = job_dir / f"{asset_name}_import_src_s0.png"

        def _process_import_sync() -> tuple[Path, int, int, float, list[str], bool]:
            nonlocal rgba_im
            rgba_im.save(raw_path, "PNG")
            if (not run_cutout) and (cleanup_preset != "none" or strip_floor_shadow):
                rgba_im, _ = sprite_sheet_ingest.clean_sheet_image(
                    rgba_im,
                    cleanup_preset=cleanup_preset,
                    alpha_cutoff=alpha_cutoff,
                    defringe_strength=defringe_strength,
                    strip_floor_shadow=strip_floor_shadow,
                    birefnet_model=birefnet_model if birefnet_model.is_file() else None,
                )
            if run_cutout:
                eff_size = export_size if export_size > 0 else 512
                suffix = f"pixel{pixel_art_grid}_{eff_size}" if pixel_art_grid > 0 else f"rgba_{eff_size}"
                dst_path = job_dir / f"{asset_name}_import_src_s0_{suffix}.png"
                info = birefnet_cutout.export_clean_sprite(
                    raw_path,
                    dst_path,
                    birefnet_model,
                    export_size=eff_size,
                    pad_margin=pad_margin,
                    pixel_art_grid=pixel_art_grid,
                    pixel_colors=pixel_colors,
                    anchor=anchor,
                )
                with Image.open(dst_path) as out_chk:
                    ow, oh = out_chk.size
                clipped = list(info.get("clipped_edges") or [])
                return (
                    dst_path,
                    ow,
                    oh,
                    float(info.get("foreground_pct") or 0.0),
                    clipped,
                    bool(info.get("edge_clipped", bool(clipped))),
                )

            if pixel_art_grid > 0:
                eff_size = export_size if export_size > 0 else 512
                has_transparency = bool((np.asarray(rgba_im, dtype=np.uint8)[:, :, 3] < 250).any())
                grid_margin = max(2, round(pixel_art_grid * (pad_margin / max(1, eff_size)))) if pad_margin > 0 else 0
                work_span = max(8, pixel_art_grid - grid_margin * 2)
                sc = work_span / float(max(1, rgba_im.width, rgba_im.height))
                tw = max(1, int(round(rgba_im.width * sc)))
                th = max(1, int(round(rgba_im.height * sc)))
                px_down = pixel_editor.downsample_pixel_art_native(rgba_im, tw, th, alpha_cutoff=128)
                _, q_list = pixel_editor.quantize_oklab_kcentroid(px_down, n_colors=pixel_colors, alpha_cutoff=128)
                q_im = q_list[0]
                grid_im = Image.new("RGBA", (pixel_art_grid, pixel_art_grid), (0, 0, 0, 0))
                ox = (pixel_art_grid - tw) // 2
                oy = (pixel_art_grid - grid_margin - th) if anchor == "bottom-center" else ((pixel_art_grid - th) // 2)
                oy = max(0, min(pixel_art_grid - th, oy))
                grid_im.alpha_composite(q_im, (ox, oy))
                native_im = (
                    pixel_editor.fill_interior_holes(
                        grid_im,
                        max_hole_px=max(2, int(round(pixel_art_grid * 0.04))),
                    )
                    if has_transparency
                    else grid_im
                )
                out_im = (
                    native_im.resize((eff_size, eff_size), Image.Resampling.NEAREST)
                    if eff_size != pixel_art_grid
                    else native_im
                )
            elif export_size > 0:
                raw_arr = np.asarray(rgba_im, dtype=np.uint8)
                eff_margin = pad_margin if pad_margin > 0 else 0
                max_span = max(16, export_size - eff_margin * 2)
                sc = max_span / float(max(1, rgba_im.width, rgba_im.height))
                nw = max(1, int(round(rgba_im.width * sc)))
                nh = max(1, int(round(rgba_im.height * sc)))
                rs_rgb, rs_a = birefnet_cutout.resize_premultiplied_rgba(raw_arr[:, :, :3], raw_arr[:, :, 3], (nw, nh))
                resized = Image.fromarray(np.dstack([rs_rgb, rs_a]), mode="RGBA")
                out_im = Image.new("RGBA", (export_size, export_size), (0, 0, 0, 0))
                ox = (export_size - nw) // 2
                oy = (export_size - eff_margin - nh) if anchor == "bottom-center" else ((export_size - nh) // 2)
                oy = max(0, min(export_size - nh, oy))
                out_im.alpha_composite(resized, (ox, oy))
            else:
                out_im = rgba_im

            out_dim = max(out_im.width, out_im.height)
            suffix = f"pixel{pixel_art_grid}_{out_dim}" if pixel_art_grid > 0 else f"rgba_{out_dim}"
            dst_path = job_dir / f"{asset_name}_import_src_s0_{suffix}.png"
            out_im.save(dst_path, "PNG")
            fg_pct = round(float((np.asarray(out_im)[:, :, 3] > 24).mean() * 100.0), 2)
            return dst_path, out_im.width, out_im.height, fg_pct, [], False

        async with _workbench_gpu_guard(
            "import_image",
            wait_for_gpu_s=wait_for_gpu_s,
            requires_gpu=will_use_birefnet,
        ):
            out_path, out_w, out_h, fg_pct, clipped_edges, edge_clipped = await asyncio.to_thread(_process_import_sync)
        elapsed_s = round(time.perf_counter() - t0, 3)

        manifest = {
            "projectId": project_id or None,
            "sourceKind": "imported",
            "defaults": {
                "mode": "import",
                "quant": "src",
                "cutout": "birefnet" if run_cutout else "none",
                "exportSize": export_size,
                "padMargin": pad_margin,
                "pixelArtGrid": pixel_art_grid,
                "pixelColors": pixel_colors,
                "anchor": anchor,
            },
            "stills": [
                {
                    "name": asset_name,
                    "out": str(job_dir),
                    "seed": 0,
                    "prompt": notes,
                }
            ],
        }
        summary = {
            "source_kind": "imported",
            "wall_total_s": elapsed_s,
            "stills_count": 1,
            "stills_wall_s": elapsed_s,
            "stills_avg_s": elapsed_s,
            "fusions_count": 0,
            "anims_count": 0,
            "stills": [
                {
                    "name": asset_name,
                    "status": "imported",
                    "mode": "import",
                    "quant": "src",
                    "seed": 0,
                    "gen_s": 0.0,
                    "cutout_s": elapsed_s if run_cutout else 0.0,
                    "total_s": elapsed_s,
                    "raw_png": str(raw_path),
                    "cutout_png": str(out_path),
                    "foreground_pct": fg_pct,
                    "clipped_edges": clipped_edges,
                    "edge_clipped": edge_clipped,
                }
            ],
            "fusions": [],
            "animations": [],
        }
        (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (job_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        cache_key = str(job_dir.resolve())
        with _JOB_SCAN_CACHE_LOCK:
            _JOB_SCAN_CACHE.pop(cache_key, None)

        await _attach_to_project_and_broadcast(state, project_id, job_id=job_id)
        await state.broadcast("jobs_list", await asyncio.to_thread(_list_jobs_sync))
        return web.json_response(
            {
                "ok": True,
                "job_id": job_id,
                "project_id": project_id or None,
                "asset_name": asset_name,
                "file": out_path.name,
                "raw_file": raw_path.name,
                "width": out_w,
                "height": out_h,
                "run_cutout": run_cutout,
                "foreground_pct": fg_pct,
                "clipped_edges": clipped_edges,
                "edge_clipped": edge_clipped,
                "preview_url": f"/assets/{quote(job_id)}/{quote(out_path.name)}",
            }
        )

    @routes.post("/api/jobs/import_sprite_sheet")
    async def api_import_sprite_sheet(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_b64 = str(
            body.get("imageB64")
            or body.get("image_b64")
            or body.get("pngB64")
            or body.get("png_b64")
            or ""
        ).strip()
        raw_sheets = body.get("sheets")
        raw_frames_b64 = body.get("framesB64") if "framesB64" in body else body.get("frames_b64")

        rgba_im: Image.Image | None = None
        extra_sheets: list[dict[str, Any]] | None = None
        pre_sliced_frames: list[Image.Image] | None = None

        def _decode_sheet_inputs_sync() -> tuple[Image.Image | None, list[dict[str, Any]] | None, list[Image.Image] | None]:
            total_bytes = 0
            total_pixels = 0

            def _dec(raw_val: Any, label: str) -> Image.Image:
                nonlocal total_bytes, total_pixels
                im, nbytes = _decode_validated_image_bytes(raw_val, label)
                total_bytes += nbytes
                total_pixels += im.width * im.height
                if total_bytes > 28 * 1024 * 1024:
                    raise ValueError("Combined decoded images exceed 28 MB limit")
                if total_pixels > 67_108_864:
                    raise ValueError("Combined decoded pixels exceed 64 MP limit")
                return im

            if raw_frames_b64 is not None:
                if not isinstance(raw_frames_b64, list) or not raw_frames_b64:
                    raise ValueError("framesB64 must be a non-empty list")
                if len(raw_frames_b64) > 128:
                    raise ValueError("framesB64 exceeds 128-frame limit")
                return None, None, [_dec(fb, f"framesB64[{i}]") for i, fb in enumerate(raw_frames_b64)]
            if raw_sheets is not None:
                if not isinstance(raw_sheets, list) or not raw_sheets:
                    raise ValueError("sheets must be a non-empty list")
                if len(raw_sheets) > 16:
                    raise ValueError("sheets exceeds 16-sheet limit")
                out_sh: list[dict[str, Any]] = []
                for idx, sp in enumerate(raw_sheets):
                    if not isinstance(sp, dict):
                        raise ValueError(f"sheets[{idx}] must be an object")
                    sb64 = sp.get("imageB64") or sp.get("image_b64") or sp.get("pngB64") or sp.get("png_b64")
                    s_im = _dec(sb64, f"sheets[{idx}]")
                    s_cols = _parse_int_arg(sp.get("cols"), 4, f"sheets[{idx}].cols")
                    s_rows = _parse_int_arg(sp.get("rows"), 1, f"sheets[{idx}].rows")
                    s_rfc = sp.get("frameCount") if "frameCount" in sp else sp.get("frame_count")
                    s_fc = _parse_int_arg(s_rfc, s_cols * s_rows, f"sheets[{idx}].frame_count") if s_rfc is not None else None
                    s_er = sp.get("explicitRects") if "explicitRects" in sp else sp.get("explicit_rects")
                    out_sh.append({
                        "image": s_im,
                        "cols": s_cols,
                        "rows": s_rows,
                        "frame_count": s_fc,
                        "explicit_rects": s_er,
                    })
                return None, out_sh, None
            if raw_b64:
                return _dec(raw_b64, "imageB64"), None, None
            raise ValueError("Provide imageB64, sheets, or framesB64")

        try:
            rgba_im, extra_sheets, pre_sliced_frames = await asyncio.to_thread(_decode_sheet_inputs_sync)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

        cols = _parse_int_arg(body.get("cols"), 4, "cols")
        rows = _parse_int_arg(body.get("rows"), 1, "rows")
        raw_fc = body.get("frameCount") if "frameCount" in body else body.get("frame_count")
        frame_count = _parse_int_arg(raw_fc, cols * rows, "frame_count") if raw_fc is not None else None
        filename = str(body.get("filename") or "").strip()
        raw_anim_name = str(
            body.get("animName")
            or body.get("anim_name")
            or body.get("assetName")
            or body.get("asset_name")
            or (Path(filename).stem if filename else "imported_anim")
        ).strip()
        anim_name = _sanitize_slug(raw_anim_name, "imported_anim")
        job_label = _sanitize_slug(
            str(body.get("jobName") or body.get("job_name") or f"{anim_name}_sheet"),
            "sheet_import",
        )
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        cleanup_preset = str(
            body.get("cleanupPreset") if "cleanupPreset" in body else body.get("cleanup_preset", "auto")
        ).strip().lower()
        alpha_cutoff = _parse_int_arg(
            body.get("alphaCutoff") if "alphaCutoff" in body else body.get("alpha_cutoff"), 8, "alpha_cutoff"
        )
        raw_defr = body.get("defringeStrength") if "defringeStrength" in body else body.get("defringe_strength")
        defringe_strength = float(raw_defr if raw_defr is not None else 0.15)
        strip_floor_shadow = bool(
            body.get("stripFloorShadow") if "stripFloorShadow" in body else body.get("strip_floor_shadow", False)
        )
        preserve_sparse_alpha = bool(
            body.get("preserveSparseAlpha") if "preserveSparseAlpha" in body else body.get("preserve_sparse_alpha", False)
        )
        adaptive_gutters = bool(
            body.get("adaptiveGutters") if "adaptiveGutters" in body else body.get("adaptive_gutters", True)
        )
        explicit_rects = body.get("explicitRects") if "explicitRects" in body else body.get("explicit_rects")
        source_order = body.get("sourceOrder") if "sourceOrder" in body else body.get("source_order")
        anchor_mode = str(
            body.get("anchorMode") if "anchorMode" in body else body.get("anchor_mode", "bottom-center")
        ).strip().lower()
        facing = str(body.get("facing") or "right").strip().lower()
        if facing not in {"right", "left"}:
            facing = "right"
        pixel_crisp = bool(body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp", False))
        custom_anchors = body.get("customAnchors") if "customAnchors" in body else body.get("custom_anchors")
        target_cell_size = _parse_int_arg(
            body.get("targetCellSize") if "targetCellSize" in body else body.get("target_cell_size"),
            0,
            "target_cell_size",
        )
        pad_margin = _parse_int_arg(
            body.get("padMargin") if "padMargin" in body else body.get("pad_margin"), 4, "pad_margin"
        )
        fps = float(body.get("fps") if body.get("fps") is not None else 12.0)
        tick_rate = _parse_int_arg(
            body.get("tickRate") if "tickRate" in body else body.get("tick_rate"), 60, "tick_rate"
        )
        frame_durations_ticks = (
            body.get("frameDurationsTicks")
            if "frameDurationsTicks" in body
            else body.get("frame_durations_ticks")
        )
        phases = body.get("phases")
        loop = bool(body.get("loop", True))
        boxes = body.get("boxes")
        notes = str(body.get("notes") or body.get("prompt") or "").strip()

        birefnet_model = laptop_models.birefnet_path(MODELS_DIR).resolve()
        if cleanup_preset == "birefnet" and not birefnet_model.is_file():
            raise web.HTTPServiceUnavailable(text=f"BiRefNet ONNX model not found at {birefnet_model}")
        will_use_birefnet = False
        if birefnet_model.is_file():
            if cleanup_preset == "birefnet":
                will_use_birefnet = True
            elif cleanup_preset == "auto":
                cand_ims = list(pre_sliced_frames or []) + ([rgba_im] if rgba_im is not None else []) + [
                    sp["image"] for sp in (extra_sheets or [])
                ]
                will_use_birefnet = any(
                    bool((np.asarray(im, dtype=np.uint8)[:, :, 3] < 250).mean() < 0.02)
                    for im in cand_ims
                )
        wait_for_gpu_s = float(body.get("waitForGpuS") if "waitForGpuS" in body else body.get("wait_for_gpu_s", 30.0))

        t0 = time.perf_counter()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id, job_dir = _unique_job_id(f"{ts}_{job_label}")
        try:
            async with _workbench_gpu_guard(
                "import_sprite_sheet",
                wait_for_gpu_s=wait_for_gpu_s,
                requires_gpu=will_use_birefnet,
            ):
                res = await asyncio.to_thread(
                    sprite_sheet_ingest.ingest_sprite_sheet_animation,
                    job_dir,
                    rgba_im,
                    anim_name=anim_name,
                    cols=cols,
                    rows=rows,
                    frame_count=frame_count,
                    extra_sheets=extra_sheets,
                    pre_sliced_frames=pre_sliced_frames,
                    cleanup_preset=cleanup_preset,
                    alpha_cutoff=alpha_cutoff,
                    defringe_strength=defringe_strength,
                    strip_floor_shadow=strip_floor_shadow,
                    preserve_sparse_alpha=preserve_sparse_alpha,
                    adaptive_gutters=adaptive_gutters,
                    explicit_rects=explicit_rects,
                    source_order=source_order,
                    anchor_mode=anchor_mode,
                    custom_anchors=custom_anchors,
                    facing=facing,
                    pixel_crisp=pixel_crisp,
                    target_cell_size=target_cell_size,
                    pad_margin=pad_margin,
                    fps=fps,
                    tick_rate=tick_rate,
                    frame_durations_ticks=frame_durations_ticks,
                    phases=phases,
                    loop=loop,
                    boxes=boxes,
                    birefnet_model=birefnet_model if birefnet_model.is_file() else None,
                    notes=notes,
                )
        except ValueError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise web.HTTPServiceUnavailable(text=str(exc)) from exc

        elapsed_s = round(time.perf_counter() - t0, 3)
        manifest = {
            "projectId": project_id or None,
            "sourceKind": "imported_sheet",
            "defaults": {
                "mode": "import_sheet",
                "quant": "src",
                "cleanupPreset": res["cleanup_preset"],
                "anchor": anchor_mode,
                "pixelArtGrid": 64 if pixel_crisp else 0,
                "pixelCrisp": bool(pixel_crisp),
            },
            "stills": [],
            "animations": [
                {
                    "name": res["anim_name"],
                    "fps": res["fps"],
                    "tick_rate": res["tick_rate"],
                    "frame_count": res["frame_count"],
                    "unique_frame_count": res["unique_frame_count"],
                }
            ],
        }
        summary = {
            "source_kind": "imported_sheet",
            "wall_total_s": elapsed_s,
            "stills_count": 0,
            "fusions_count": 0,
            "anims_count": 1,
            "stills": [],
            "fusions": [],
            "animations": [
                {
                    "name": res["anim_name"],
                    "status": "ready",
                    "anim_mode": "imported_sheet",
                    "seed": 0,
                    "fps": res["fps"],
                    "frame_count": res["frame_count"],
                    "unique_frame_count": res["unique_frame_count"],
                    "gen_s": 0.0,
                    "pack_s": elapsed_s,
                    "total_s": elapsed_s,
                }
            ],
        }
        (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (job_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        cache_key = str(job_dir.resolve())
        with _JOB_SCAN_CACHE_LOCK:
            _JOB_SCAN_CACHE.pop(cache_key, None)

        scanned = await asyncio.to_thread(_scan_job_assets_sync, job_id)
        hero_ref = _resolve_hero_ref(job_dir)
        qa_payload = await asyncio.to_thread(asset_qa.run_job_qa_sync, job_dir, scanned["assets"], ref_hero_path=hero_ref, force=True)
        await _attach_to_project_and_broadcast(state, project_id, job_id=job_id)
        await state.broadcast("jobs_list", await asyncio.to_thread(_list_jobs_sync))
        return web.json_response(
            {
                "ok": True,
                "job_id": job_id,
                "project_id": project_id or None,
                **res,
                "sheet_url": f"/assets/{quote(job_id)}/{quote(res['sheet_file'])}",
                "preview_url": f"/assets/{quote(job_id)}/{quote(res['preview_file'])}",
                "board_url": f"/assets/{quote(job_id)}/{quote(res['board_file'])}",
                "qa": (qa_payload.get("assets") or {}).get(res["asset_id"]),
                "qa_summary": qa_payload.get("summary"),
            }
        )

    @routes.post("/api/jobs/{job_id}/animation_review")
    async def api_job_animation_review(req: web.Request) -> web.Response:
        job_id = req.match_info["job_id"]
        _safe_job_dir(job_id)
        body = await _read_json_dict(req)
        anim_name = str(body.get("animName") or body.get("anim_name") or body.get("itemId") or body.get("item_id") or "").strip()
        if not anim_name:
            raise web.HTTPBadRequest(text="anim_name is required")
        layers = body.get("layers")
        include_face_strip = bool(
            body.get("includeFaceStrip") if "includeFaceStrip" in body else body.get("include_face_strip", True)
        )
        face_focus = body.get("faceFocus") if "faceFocus" in body else body.get("face_focus", "auto")
        facing = str(body.get("facing") or "right").strip().lower()
        include_video = bool(
            body.get("includeVideo") if "includeVideo" in body else body.get("include_video", True)
        )
        normal_loops = _parse_int_arg(
            body.get("normalLoops") if "normalLoops" in body else body.get("normal_loops"), 2, "normal_loops"
        )
        slow_loops = _parse_int_arg(
            body.get("slowLoops") if "slowLoops" in body else body.get("slow_loops"), 1, "slow_loops"
        )
        slow_factor = _parse_int_arg(
            body.get("slowFactor") if "slowFactor" in body else body.get("slow_factor"), 4, "slow_factor"
        )
        canvas_width = _parse_int_arg(
            body.get("canvasWidth") if "canvasWidth" in body else body.get("canvas_width"), 896, "canvas_width"
        )
        canvas_height = _parse_int_arg(
            body.get("canvasHeight") if "canvasHeight" in body else body.get("canvas_height"), 640, "canvas_height"
        )
        review_slug = str(body.get("reviewSlug") or body.get("review_slug") or "").strip()
        include_image = bool(
            body.get("includeImage") if "includeImage" in body else body.get("include_image", True)
        )
        try:
            res = await asyncio.to_thread(
                sprite_sheet_ingest.render_animation_review,
                JOBS_ROOT,
                job_id,
                anim_name,
                layers=layers,
                include_face_strip=include_face_strip,
                face_focus=face_focus,
                facing=facing,
                include_video=include_video,
                normal_loops=normal_loops,
                slow_loops=slow_loops,
                slow_factor=slow_factor,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
                review_slug=review_slug,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except RuntimeError as exc:
            raise web.HTTPInternalServerError(text=str(exc)) from exc

        job_dir = _safe_job_dir(job_id)
        if include_image and res.get("contact_file"):
            cpath = job_dir / str(res["contact_file"])
            if cpath.is_file():
                res["contact_png_b64"] = base64.b64encode(cpath.read_bytes()).decode("ascii")
        res["ok"] = True
        res["contact_url"] = f"/assets/{quote(job_id)}/{quote(str(res['contact_file']))}"
        if res.get("face_strip_file"):
            res["face_strip_url"] = f"/assets/{quote(job_id)}/{quote(str(res['face_strip_file']))}"
        if res.get("video_file"):
            res["video_url"] = f"/assets/{quote(job_id)}/{quote(str(res['video_file']))}"
        return web.json_response(res)

    @routes.post("/api/jobs/{job_id}/upscale_animation_frames")
    async def api_job_upscale_animation_frames(req: web.Request) -> web.Response:
        job_id = req.match_info["job_id"]
        job_dir = _safe_job_dir(job_id)
        body = await _read_json_dict(req)
        anim_name = str(body.get("animName") or body.get("anim_name") or body.get("itemId") or body.get("item_id") or "").strip()
        if not anim_name:
            raise web.HTTPBadRequest(text="anim_name is required")
        scale_factor = _parse_int_arg(
            body.get("scaleFactor") if "scaleFactor" in body else body.get("scale_factor"), 2, "scale_factor"
        )
        target_cell_size = _parse_int_arg(
            body.get("targetCellSize") if "targetCellSize" in body else body.get("target_cell_size"),
            0,
            "target_cell_size",
        )
        mode = str(body.get("mode") or "crisp_lanczos").strip().lower()
        sharpen = float(body.get("sharpen") if body.get("sharpen") is not None else 0.25)
        denoise = float(body.get("denoise") if body.get("denoise") is not None else 0.28)
        tier = str(body.get("tier") or "fast8").strip().lower()
        prompt = str(body.get("prompt") or "").strip()
        seed = _parse_int_arg(body.get("seed"), 43101, "seed")
        simulate_offline = bool(
            body.get("simulateOffline") if "simulateOffline" in body else body.get("simulate_offline", False)
        )
        wait_for_gpu_s = _parse_wait_for_gpu_s(body)
        requires_gpu = (not simulate_offline) and (mode in {"ai_detail", "esrgan"})
        try:
            async with _workbench_gpu_guard(
                "upscale_animation_frames",
                requires_gpu=requires_gpu,
                wait_for_gpu_s=wait_for_gpu_s,
            ):
                res = await asyncio.to_thread(
                    sprite_sheet_ingest.upscale_animation_frames,
                    JOBS_ROOT,
                    job_id,
                    anim_name,
                    scale_factor=scale_factor,
                    target_cell_size=target_cell_size,
                    mode=mode,
                    sharpen=sharpen,
                    denoise=denoise,
                    tier=tier,
                    prompt=prompt,
                    seed=seed,
                    comfy_url=COMFYUI_URL,
                    models_dir=MODELS_DIR,
                    simulate_offline=simulate_offline,
                )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except RuntimeError as exc:
            raise web.HTTPInternalServerError(text=str(exc)) from exc

        with _JOB_SCAN_CACHE_LOCK:
            _JOB_SCAN_CACHE.pop(str(job_dir.resolve()), None)
        scanned = await asyncio.to_thread(_scan_job_assets_sync, job_id)
        hero_ref = _resolve_hero_ref(job_dir)
        qa_payload = await asyncio.to_thread(asset_qa.run_job_qa_sync, job_dir, scanned["assets"], ref_hero_path=hero_ref, force=True)
        await state.broadcast("assets", scanned)
        res["sheet_url"] = f"/assets/{quote(job_id)}/{quote(res['sheet_file'])}"
        res["preview_url"] = f"/assets/{quote(job_id)}/{quote(res['preview_file'])}"
        res["board_url"] = f"/assets/{quote(job_id)}/{quote(res['board_file'])}"
        res["qa"] = (qa_payload.get("assets") or {}).get(f"anim:{res['anim_name']}")
        return web.json_response(res)

    async def _build_single_animate_payload(
        body: dict[str, Any],
        job_dir: Path,
        *,
        shared_defaults: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], str, str, list[str]]:
        merged_in = {**(shared_defaults or {}), **body}
        src_job_id = str(merged_in.get("sourceJobId") or merged_in.get("source_job_id") or "").strip()
        src_file = str(merged_in.get("sourceFile") or merged_in.get("source_file") or "").strip()
        src_path = _safe_job_file(src_job_id, src_file)
        if not src_path.is_file():
            raise web.HTTPBadRequest(text=f"Source sprite not found: {src_job_id}/{src_file}")

        end_job_id = str(merged_in.get("endJobId") or merged_in.get("end_job_id") or src_job_id).strip()
        end_file = str(merged_in.get("endFile") or merged_in.get("end_file") or "").strip()
        end_path: Path | None = None
        if end_file:
            end_path = _safe_job_file(end_job_id, end_file)
            if not end_path.is_file():
                raise web.HTTPBadRequest(text=f"Target end keyframe not found: {end_job_id}/{end_file}")

        raw_keyframes = merged_in.get("keyframes")
        keyframe_chain: list[dict[str, str]] = []
        if raw_keyframes is not None:
            if not isinstance(raw_keyframes, list) or len(raw_keyframes) > 6:
                raise web.HTTPBadRequest(text="keyframes must be a list of at most 6 entries")
            for kf_idx, kf in enumerate(raw_keyframes, start=1):
                if not isinstance(kf, dict):
                    raise web.HTTPBadRequest(text=f"Keyframe {kf_idx} must be an object")
                kf_job_id = str(kf.get("jobId") or kf.get("job_id") or src_job_id).strip()
                kf_file = str(kf.get("file") or "").strip()
                if not kf_file:
                    raise web.HTTPBadRequest(text=f"Keyframe {kf_idx} is missing file")
                kf_path = _safe_job_file(kf_job_id, kf_file)
                if not kf_path.is_file():
                    raise web.HTTPBadRequest(text=f"Keyframe {kf_idx} sprite not found: {kf_job_id}/{kf_file}")
                keyframe_chain.append({
                    "path": str(kf_path),
                    "prompt": str(kf.get("prompt") or "").strip(),
                    "ref": f"{kf_job_id}/{kf_file}",
                })

        if "returnToStart" in merged_in and merged_in["returnToStart"] is not None:
            return_to_start_req: bool | None = bool(merged_in["returnToStart"])
        elif "return_to_start" in merged_in and merged_in["return_to_start"] is not None:
            return_to_start_req = bool(merged_in["return_to_start"])
        else:
            return_to_start_req = None

        character_id = str(merged_in.get("characterId") or merged_in.get("character_id") or "").strip()
        identity: dict[str, Any] | None = None
        if character_id:
            try:
                identity = character_identity.load_character_identity(CHARACTERS_ROOT, character_id)
            except (ValueError, FileNotFoundError) as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
        pos_suffix, neg_suffix = character_identity.build_identity_anim_prompt_suffix(identity)

        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            merged_in.get("projectId") or merged_in.get("project_id"),
        )
        use_proj_style = bool(
            merged_in.get("useProjectStyle") if "useProjectStyle" in merged_in else merged_in.get("use_project_style", True)
        )
        anchor = str(merged_in.get("anchor") or "bottom-center").strip().lower()
        if anchor not in {"bottom-center", "center"}:
            raise web.HTTPBadRequest(text=f"Invalid anchor: {anchor}")

        preset = str(merged_in.get("preset", "idle"))
        seed = int(merged_in.get("seed") if merged_in.get("seed") is not None else 9701)
        prompt = str(merged_in.get("prompt", "")).strip()
        fps = max(4, min(30, int(merged_in.get("fps") if merged_in.get("fps") is not None else 12)))
        raw_lm = merged_in.get("loopMode") if "loopMode" in merged_in else merged_in.get("loop_mode")
        loop_mode = str(raw_lm or "auto").strip().lower()

        chain_return = False
        if keyframe_chain:
            if return_to_start_req is not None:
                chain_return = return_to_start_req
            else:
                chain_return = (
                    preset in ("attack", "hurt")
                    and loop_mode != "pingpong"
                    and keyframe_chain[-1]["path"] != str(src_path)
                )

        raw_tf = merged_in.get("targetFrames") if "targetFrames" in merged_in else merged_in.get("target_frames")
        if raw_tf is not None:
            default_tf = int(raw_tf)
        elif keyframe_chain:
            n_chain_segs = len(keyframe_chain) + (1 if chain_return else 0)
            default_tf = min(48, max(DEFAULT_TARGET_FRAMES_BY_PRESET.get(preset, 12), n_chain_segs * 8))
        else:
            default_tf = DEFAULT_TARGET_FRAMES_BY_PRESET.get(preset, 12)
        target_frames = max(4, min(48, default_tf))

        raw_cs = merged_in.get("cellSize") if "cellSize" in merged_in else merged_in.get("cell_size")
        cell_size = max(64, min(512, int(raw_cs if raw_cs is not None else 256)))
        raw_qt = merged_in.get("qualityTier") if "qualityTier" in merged_in else merged_in.get("quality_tier")
        quality_tier = str(raw_qt or "lightning4").strip().lower()
        is_high20 = quality_tier == "high20"
        is_pixel_high = quality_tier == "pixel_high"
        is_undistilled = is_high20 or is_pixel_high
        raw_pg = (
            merged_in.get("pixelArtGrid")
            if "pixelArtGrid" in merged_in
            else (merged_in.get("pixel_art_grid") if "pixel_art_grid" in merged_in else merged_in.get("pixelArt"))
        )
        pixel_art_grid = int(raw_pg) if raw_pg is not None else 0
        if pixel_art_grid != 0:
            pixel_art_grid = max(16, min(256, pixel_art_grid))
        raw_pc = merged_in.get("pixelColors") if "pixelColors" in merged_in else merged_in.get("pixel_colors")
        pixel_colors = max(8, min(256, int(raw_pc if raw_pc is not None else 48)))
        if "canonicalScale" in merged_in:
            canonical_scale = bool(merged_in["canonicalScale"])
        elif "canonical_scale" in merged_in:
            canonical_scale = bool(merged_in["canonical_scale"])
        else:
            canonical_scale = preset in ("attack", "walk_cycle", "hurt", "jump", "death", "transition_one_way")

        base_name = _sanitize_slug(
            str(merged_in.get("jobName") or merged_in.get("job_name") or src_path.stem.split("_concept_")[0]),
            "creature",
        )

        id_guard = "strictly preserve exact facial likeness, hair color, outfit colors, and proportions from frame 1"
        default_prompts = {
            "idle": f"Locked static camera, creature standing in place on uniform solid #1B1E24 matte background: chest heaves with rhythmic breathing, subtle head alertness, gentle weight shift, smooth readable RPG battle idle animation, {id_guard}",
            "walk_cycle": f"Locked static camera on uniform solid #1B1E24 matte background, creature performing an in-place side-scrolling or three-quarter looping walk cycle with natural alternating leg strides, subtle vertical bounce, and counterbalanced arm or tail swing, {id_guard}",
            "turn180": f"Locked static camera on uniform solid #1B1E24 matte background, creature smoothly pivoting and turning its full body 180 degrees in place from facing right to facing left through a clean front view while keeping horns, limbs, armor markings, and tail intact, {id_guard}",
            "attack": f"Locked static camera on uniform solid #1B1E24 matte background, creature executing a clean physical RPG melee strike facing right: brief crouch wind-up into a crisp forward lunge swinging or thrusting weapons or forelimbs cleanly without bright flashes or glow washout, {id_guard}",
            "walk_around": f"Static wide camera on uniform solid #1B1E24 matte background, creature freely walking around in a smooth small circle: steps forward briskly with alternating limbs lifting cleanly and turns body naturally inside frame, {id_guard}",
            "death": f"Locked static camera on uniform solid #1B1E24 matte background, creature collapsing smoothly in a one-way defeat animation into resting remains without popping back upright, {id_guard}",
            "hurt": f"Locked static camera on uniform solid #1B1E24 matte background, creature flinching sharply backward from impact with brief recoil and clean return toward combat stance, {id_guard}",
            "transition_one_way": "Locked static camera on uniform solid #1B1E24 matte background, smooth continuous one-way pose transition directly into the target resting silhouette without rebounding to start",
        }
        if not prompt:
            prompt = default_prompts.get(preset, default_prompts["idle"]) + pos_suffix
        elif pos_suffix:
            prompt = f"{prompt}{pos_suffix}"

        std_frames = _wan_raw_frames_for_target(target_frames, is_pixel_high=is_pixel_high)
        flf_frames = _wan_raw_frames_for_target(target_frames, is_pixel_high=is_pixel_high, is_flf=True)
        wa_frames = _wan_raw_frames_for_target(target_frames, is_pixel_high=is_pixel_high, is_walk_around=True)
        sheet_cols = _sheet_cols_for_target_frames(target_frames)

        anim_dim = 640 if is_high20 else 512
        wan_steps = 20 if is_high20 else (16 if is_pixel_high else 4)
        wan_quant = str(merged_in.get("wanQuant") or merged_in.get("wan_quant") or "auto").strip().lower()
        sage_attn = str(merged_in.get("sageAttention") or merged_in.get("sage_attention") or "auto").strip().lower()
        compile_backend = str(merged_in.get("compileBackend") or merged_in.get("compile_backend") or "none").strip().lower()

        raw_ec = merged_in.get("easyCache") if merged_in.get("easyCache") is not None else merged_in.get("easy_cache")
        anim_easycache = max(0.0, min(0.5, float(raw_ec if raw_ec is not None else (0.15 if is_undistilled else 0.0))))
        raw_c_joints = merged_in.get("customPoseJoints") if "customPoseJoints" in merged_in else merged_in.get("custom_pose_joints")
        raw_c_kfs = merged_in.get("customPoseKeyframes") if "customPoseKeyframes" in merged_in else merged_in.get("custom_pose_keyframes")
        custom_pose_kfs_norm: list[dict[str, Any]] = []
        if isinstance(raw_c_kfs, list) and raw_c_kfs:
            for kf_idx, kf_item in enumerate(raw_c_kfs[:6]):
                if not isinstance(kf_item, dict):
                    continue
                j_in = kf_item.get("joints") if isinstance(kf_item.get("joints"), dict) else kf_item
                try:
                    j_512 = pose_control.normalize_custom_pose_joints(j_in)
                except ValueError as exc:
                    raise web.HTTPBadRequest(text=f"Invalid customPoseKeyframes[{kf_idx}]: {exc}") from exc
                t_val = float(kf_item.get("t") if "t" in kf_item else (kf_idx / float(max(1, len(raw_c_kfs[:6]) - 1))))
                custom_pose_kfs_norm.append({"t": round(max(0.0, min(1.0, t_val)), 4), "joints": {k: list(v) for k, v in j_512.items()}})
        elif isinstance(raw_c_joints, dict) and raw_c_joints:
            try:
                j_512 = pose_control.normalize_custom_pose_joints(raw_c_joints)
            except ValueError as exc:
                raise web.HTTPBadRequest(text=f"Invalid customPoseJoints: {exc}") from exc
            custom_pose_kfs_norm.append({"t": 0.5, "joints": {k: list(v) for k, v in j_512.items()}})

        anim_item: dict[str, Any] = {
            "name": f"{base_name}_{preset}",
            "action": preset,
            "motionControl": str(merged_in.get("motionControl") or merged_in.get("motion_control") or "auto").strip().lower(),
            "start": str(src_path),
            "out": str(job_dir),
            "seed": seed,
            "prompt": prompt,
            "fps": fps,
            "targetFrames": target_frames,
            "cols": sheet_cols,
            "cellSize": cell_size,
            "pixelArt": pixel_art_grid,
            "pixelColors": pixel_colors,
            "canonicalScale": canonical_scale,
            "width": anim_dim,
            "height": anim_dim,
            "noLightning": is_undistilled,
            "steps": wan_steps,
            "cfg": 3.5 if is_undistilled else 1.0,
            "shift": 8.0 if is_undistilled else 5.0,
            "easyCache": anim_easycache,
            "wanQuant": wan_quant,
            "sageAttention": sage_attn,
            "compileBackend": compile_backend,
        }
        if custom_pose_kfs_norm:
            anim_item["customPoseKeyframes"] = custom_pose_kfs_norm
        one_way_neg = (
            "rebound, standing back up, reverse playback, bright flash, whiteout, lens flare, static freeze, cropped sprite"
            + neg_suffix
        )
        hurt_neg = (
            "bright flash, whiteout, extra limbs, disappearing weapon, static freeze, cropped sprite"
            + neg_suffix
        )
        attack_neg = (
            "bright flash, whiteout, lens flare, energy explosion, overexposed lighting, "
            "disappearing weapon, missing shield, extra limbs, extra horns, static freeze, cropped sprite"
            + neg_suffix
        )
        n_chain_segs = (len(keyframe_chain) + (1 if chain_return else 0)) if keyframe_chain else 0
        if len(keyframe_chain) == 1 and not chain_return and end_path is None:
            end_path = Path(keyframe_chain[0]["path"])
            if "/" in keyframe_chain[0]["ref"]:
                end_job_id, end_file = keyframe_chain[0]["ref"].split("/", 1)
            if keyframe_chain[0]["prompt"]:
                anim_item["prompt"] = f"{anim_item['prompt']}, {keyframe_chain[0]['prompt']}"

        if keyframe_chain and n_chain_segs >= 2:
            seg_raw_need = max(13, math.ceil(target_frames / n_chain_segs) + 2)
            seg_frames = _align_wan_4k1(seg_raw_need, lo=13, hi=33)
            chain_neg = (
                attack_neg
                if preset == "attack"
                else (one_way_neg if preset in ("death", "transition_one_way") else (hurt_neg if preset == "hurt" else (f"static freeze, blur, morphing limbs, cropped sprite{neg_suffix}" if neg_suffix else "")))
            )
            chain_updates: dict[str, Any] = {
                "animMode": "flf2v",
                "end": keyframe_chain[-1]["path"],
                "keyframeChain": [{"path": k["path"], "prompt": k["prompt"]} for k in keyframe_chain],
                "chainReturnToStart": chain_return,
                "chainedFlf2v": True,
                "segmentFrames": seg_frames,
                "frames": seg_frames * n_chain_segs,
                "loop": False,
                "pingpong": False,
                "returnToStart": False,
                "trimStatic": False,
            }
            if chain_neg:
                chain_updates["negative"] = chain_neg
            anim_item.update(chain_updates)
        elif preset == "turn180" and (laptop_models.active() or
                (merged_in.get("videoBackend") or merged_in.get("video_backend")) == laptop_models.WAN_BACKEND):
            anim_item.update({"animMode": "i2v", "frames": std_frames, "loop": False, "pingpong": False})
        elif preset == "turn180":
            def _make_flip() -> Path:
                flipped = job_dir / f"{base_name}_facing_left.png"
                with Image.open(src_path) as im:
                    im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(flipped, "PNG")
                return flipped
            flipped_path = await asyncio.to_thread(_make_flip)
            anim_item.update({"animMode": "flf2v", "end": str(flipped_path), "frames": std_frames, "loop": False, "pingpong": False})
        elif preset in ("death", "transition_one_way"):
            if end_path is not None:
                anim_item.update({
                    "animMode": "flf2v",
                    "end": str(end_path),
                    "frames": flf_frames,
                    "loop": False,
                    "pingpong": False,
                    "chainedFlf2v": False,
                    "returnToStart": False,
                    "trimStatic": False,
                    "negative": one_way_neg,
                })
            else:
                anim_item.update({
                    "animMode": "i2v",
                    "frames": std_frames,
                    "loop": False,
                    "pingpong": False,
                    "returnToStart": False,
                    "negative": one_way_neg,
                })
        elif preset == "hurt":
            if end_path is not None:
                anim_item.update({
                    "animMode": "flf2v",
                    "end": str(end_path),
                    "frames": flf_frames,
                    "loop": False,
                    "pingpong": False,
                    "chainedFlf2v": False,
                    "returnToStart": False,
                    "trimStatic": True,
                    "negative": hurt_neg,
                })
            else:
                anim_item.update({
                    "animMode": "i2v",
                    "frames": flf_frames,
                    "loop": False,
                    "pingpong": False,
                    "returnToStart": False,
                    "trimStatic": True,
                    "negative": hurt_neg,
                })
        elif preset == "attack":
            if end_path is not None:
                use_chained = loop_mode != "pingpong"
                half_idx = target_frames // 2
                hit_durs = [
                    0.85 if i < max(1, half_idx - 1) else (2.0 if i in (half_idx - 1, half_idx) else 1.0)
                    for i in range(target_frames)
                ]
                anim_item.update({
                    "animMode": "flf2v",
                    "end": str(end_path),
                    "frames": flf_frames,
                    "loop": False if loop_mode != "pingpong" else True,
                    "pingpong": loop_mode == "pingpong",
                    "chainedFlf2v": use_chained,
                    "returnToStart": False if use_chained else True,
                    "trimStatic": True,
                    "frameDurations": hit_durs,
                    "negative": attack_neg,
                })
            else:
                anim_item.update({
                    "animMode": "i2v",
                    "frames": std_frames,
                    "loop": False,
                    "pingpong": False,
                    "returnToStart": False,
                    "trimStatic": True,
                    "negative": attack_neg,
                })
        elif end_path is not None:
            anim_item.update({
                "animMode": "flf2v",
                "end": str(end_path),
                "frames": flf_frames,
                "loop": False,
                "pingpong": False,
                "chainedFlf2v": False,
                "returnToStart": False,
                "trimStatic": False,
            })
        elif preset == "walk_cycle" or loop_mode == "forward_loop":
            anim_item.update({"animMode": "i2v", "frames": std_frames, "loop": True, "pingpong": False, "closeCyclicLoop": True})
            if neg_suffix:
                anim_item["negative"] = "static freeze, blur, sliding feet, morphing limbs, cropped sprite" + neg_suffix
        elif preset == "walk_around":
            anim_item.update({"animMode": "i2v", "frames": wa_frames, "loop": False, "pingpong": False})
        else:
            is_pp = (loop_mode != "forward_loop")
            anim_item.update({"animMode": "i2v", "frames": std_frames, "loop": True, "pingpong": is_pp, "closeCyclicLoop": not is_pp})
            if neg_suffix:
                anim_item["negative"] = "static freeze, blur, morphing limbs, cropped sprite" + neg_suffix

        if loop_mode == "pingpong" and preset not in ("attack", "turn180") and not keyframe_chain:
            anim_item["loop"] = True
            anim_item["pingpong"] = True
            anim_item["closeCyclicLoop"] = False

        if project_id and use_proj_style:
            proj_obj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, project_id)
            if proj_obj:
                directives = await asyncio.to_thread(
                    style_guide.compile_style_directives,
                    proj_obj,
                    asset_category="character",
                    roots=_project_roots_map(),
                )
                if directives and directives.get("active"):
                    inj_p, inj_n = style_guide.inject_style_into_prompt(
                        str(anim_item.get("prompt") or ""),
                        str(anim_item.get("negative") or ""),
                        directives,
                        using_style_refs=False,
                    )
                    anim_item["prompt"] = inj_p
                    if inj_n:
                        anim_item["negative"] = inj_n

        merged_in_vid = {**(shared_defaults or {}), **body}
        raw_vb = merged_in_vid.get("videoBackend") if "videoBackend" in merged_in_vid else merged_in_vid.get("video_backend")
        raw_wf_id = str(merged_in_vid.get("videoWorkflowId") or merged_in_vid.get("video_workflow_id") or "").strip()
        raw_cwf = merged_in_vid.get("customWorkflow") if "customWorkflow" in merged_in_vid else merged_in_vid.get("custom_workflow")
        raw_wbind = merged_in_vid.get("workflowBindings") if "workflowBindings" in merged_in_vid else merged_in_vid.get("workflow_bindings")
        raw_vov = merged_in_vid.get("videoModelOverrides") if "videoModelOverrides" in merged_in_vid else merged_in_vid.get("video_model_overrides")
        raw_src_fps = merged_in_vid.get("sourceFps") if merged_in_vid.get("sourceFps") is not None else merged_in_vid.get("source_fps")
        src_fps_val: float | None = None
        if raw_src_fps is not None and str(raw_src_fps).strip() != "":
            try:
                src_fps_val = float(raw_src_fps)
            except (TypeError, ValueError) as exc:
                raise web.HTTPBadRequest(text=f"Invalid sourceFps={raw_src_fps!r}: must be a positive number") from exc
            if src_fps_val <= 0.0 or src_fps_val > 240.0:
                raise web.HTTPBadRequest(text=f"Invalid sourceFps={src_fps_val}: must be between 0 and 240")
        raw_clean_isl = (
            merged_in_vid.get("cleanStrayIslands")
            if merged_in_vid.get("cleanStrayIslands") is not None
            else merged_in_vid.get("clean_stray_islands")
        )
        try:
            clean_islands_mode = pack_spritesheet.normalize_island_cleanup_mode(raw_clean_isl)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        sync_audio = (
            bool(merged_in_vid["syncAudio"])
            if "syncAudio" in merged_in_vid
            else (bool(merged_in_vid["sync_audio"]) if "sync_audio" in merged_in_vid else True)
        )
        if isinstance(raw_cwf, str) and raw_cwf.strip():
            try:
                raw_cwf = json.loads(raw_cwf)
            except json.JSONDecodeError as exc:
                raise web.HTTPBadRequest(text=f"Invalid customWorkflow JSON: {exc}") from exc
        try:
            eff_vb_in = raw_vb or ("custom_workflow" if (raw_cwf is not None or raw_wf_id) else "wan2.2")
            video_backend = video_workflow_adapters.normalize_video_backend(str(eff_vb_in))
            motion = str(merged_in_vid.get("motionControl") or merged_in_vid.get("motion_control") or "auto").strip().lower()
            explicit_pose = raw_c_joints or raw_c_kfs
            video_backend = laptop_models.video_backend(video_backend,
                has_overrides=bool(raw_wf_id or raw_cwf or raw_wbind or raw_vov or explicit_pose or
                                   motion not in {"", "auto", "none", "off", "disabled"}),
                has_end_frames=bool(end_path or keyframe_chain or anim_item.get("animMode") == "flf2v"))
            if raw_wf_id:
                raw_wf_id = video_workflow_adapters.validate_workflow_id(raw_wf_id)
            if raw_cwf is not None:
                raw_cwf = video_workflow_adapters.validate_comfy_api_graph(raw_cwf)
            if video_backend == "custom_workflow" and not raw_wf_id and raw_cwf is None:
                raise ValueError("custom_workflow requires videoWorkflowId or customWorkflow JSON.")
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if custom_pose_kfs_norm:
            (job_dir / "custom_pose_keyframes.json").write_text(
                json.dumps(custom_pose_kfs_norm, indent=2), encoding="utf-8"
            )
        if video_backend == laptop_models.WAN_BACKEND:
            sync_audio = False
            anim_item["width"], anim_item["height"] = laptop_models.WAN_DEFAULT_SIZE
            if laptop_models.active() and os.environ.get("STUDIO_MANAGED_COMFY") == "1":
                rows = await asyncio.to_thread(library.inventory)
                missing = [row["name"] for row in rows if row["id"] in laptop_models.WAN_FILES and row["status"] != "available"]
                if missing:
                    raise web.HTTPPreconditionFailed(text="Install or verify these files in Model Library: " + ", ".join(missing))

        anim_defaults = {
            "width": anim_item["width"],
            "height": anim_item["height"],
            "targetFrames": target_frames,
            "anchor": anchor,
            "cellSize": cell_size,
            "cols": sheet_cols,
            "fps": fps,
            "padMargin": 12,
            "bgHex": "#000000" if video_backend == laptop_models.WAN_BACKEND else "#1B1E24",
            "pixelArt": pixel_art_grid,
            "pixelColors": pixel_colors,
            "canonicalScale": canonical_scale,
            "noLightning": is_undistilled,
            "steps": wan_steps,
            "cfg": 3.5 if is_undistilled else 1.0,
            "shift": 8.0 if is_undistilled else 5.0,
            "easyCache": 0.15 if is_undistilled else 0.0,
            "wanQuant": wan_quant,
            "sageAttention": sage_attn,
            "compileBackend": compile_backend,
            "videoBackend": video_backend,
            "syncAudio": sync_audio,
        }
        anim_item["videoBackend"] = video_backend
        anim_item["syncAudio"] = sync_audio
        if raw_wf_id:
            anim_defaults["videoWorkflowId"] = raw_wf_id
            anim_item["videoWorkflowId"] = raw_wf_id
        if isinstance(raw_cwf, dict):
            anim_item["customWorkflow"] = raw_cwf
        if isinstance(raw_wbind, dict):
            anim_item["workflowBindings"] = raw_wbind
        if isinstance(raw_vov, dict):
            anim_item["videoModelOverrides"] = raw_vov
        if src_fps_val is not None:
            anim_defaults["sourceFps"] = src_fps_val
            anim_item["sourceFps"] = src_fps_val
        anim_defaults["cleanStrayIslands"] = clean_islands_mode
        anim_item["cleanStrayIslands"] = clean_islands_mode

        # Honor explicit `loopMode="forward_loop"` even when an end keyframe (e.g. start==end FL2VA loop) is supplied
        if loop_mode == "forward_loop" and preset not in ("death", "turn180") and not keyframe_chain:
            anim_item["loop"] = True
            anim_item["pingpong"] = False
            anim_item["closeCyclicLoop"] = True

        # MiniMax H3 is a 39+ frame cinematic video model: when no separate end keyframe is given on side-on combat/loop
        # presets (`idle`, `walk_cycle`, `attack`, `hurt`), automatically anchor `last_frame` to the hero stance (`flf2v`)
        # so the character stays strictly in its 2D facing plane instead of rotating toward the camera!
        if (
            video_backend == "minimax_h3"
            and end_path is None
            and not keyframe_chain
            and preset not in ("death", "transition_one_way", "turn180", "walk_around")
        ):
            want_loop_h3 = preset in ("idle", "walk_cycle") or loop_mode in ("forward_loop", "pingpong")
            is_pp_h3 = loop_mode == "pingpong"
            anim_item["animMode"] = "flf2v"
            anim_item["end"] = str(src_path)
            anim_item["chainedFlf2v"] = False
            anim_item["trimStatic"] = False
            anim_item["loop"] = want_loop_h3
            anim_item["pingpong"] = is_pp_h3
            anim_item["closeCyclicLoop"] = bool(want_loop_h3 and not is_pp_h3)

        avail_mc = _available_wan_motion_controls() if video_backend == "wan2.2" else {}
        mc_req = str(anim_item.get("motionControl") or "auto").strip().lower()
        if video_backend == "wan2.2" and mc_req in ("fun_control", "vace") and not avail_mc.get(mc_req):
            raise web.HTTPBadRequest(
                text=(
                    f"Requested motion_control='{mc_req}', but matching Wan {mc_req} weights are not installed "
                    f"under models/diffusion_models (installed: {avail_mc}). Use motion_control='auto' or install the weights."
                )
            )
        warnings: list[str] = []
        if custom_pose_kfs_norm and (video_backend != "wan2.2" or anim_item.get("animMode") == "flf2v" or not any(avail_mc.values())):
            kin_parts = [pose_control.describe_pose_kinematics(kf["joints"]) for kf in custom_pose_kfs_norm[:3]]
            kin_cue = "; ".join(p for p in kin_parts if p)
            if kin_cue:
                anim_item["prompt"] = f"{anim_item['prompt']}, {kin_cue}"
            reason = (
                f"video_backend='{video_backend}' uses text/keyframe conditioning"
                if video_backend != "wan2.2"
                else (
                    "FLF2V keyframe interpolation bypasses Fun-Control/VACE pose video"
                    if anim_item.get("animMode") == "flf2v"
                    else "no Wan 2.2 Fun-Control or Wan VACE weights are installed in models/diffusion_models"
                )
            )
            warnings.append(
                f"Custom pose skeleton/keyframes requested, but {reason}; applied kinematic text guidance ({kin_cue or 'custom pose'}) instead."
            )
        if video_backend == "wan2.2" and (not is_undistilled) and str(anim_item.get("negative") or neg_suffix or "").strip():
            warnings.append(
                "Running Wan 2.2 with quality_tier='lightning4' (cfg=1.0, 4 steps, 512px) disables negative prompts and softens pixel detail; use quality_tier='pixel_high' or 'high20' for sharp sprites and strict negative locks."
            )
        if video_backend == "wan2.2" and is_high20 and int(anim_item.get("frames", 0)) >= 33 and not anim_item.get("chainedFlf2v"):
            warnings.append(
                "Long 33+ raw-frame generation with quality_tier='high20' (640px, 20 steps) can approach 16 GB VRAM limits; consider quality_tier='pixel_high' or multi-keyframe FLF2V `keyframes` chaining."
            )
        end_ref = f"{end_job_id}/{end_file}" if end_path is not None else None
        extra_payload: dict[str, Any] = {}
        if end_ref:
            extra_payload["endKeyframe"] = end_ref
        if keyframe_chain:
            extra_payload["keyframes"] = [k["ref"] for k in keyframe_chain]
        if warnings:
            extra_payload["warnings"] = warnings
        return anim_item, anim_defaults, project_id or "", character_id or "", ([extra_payload] if extra_payload else [])

    @routes.get("/api/video_workflows")
    async def api_list_video_workflows(req: web.Request) -> web.Response:
        if laptop_models.active():
            rows = await asyncio.to_thread(library.inventory)
            ready = all(row["status"] == "available" for row in rows if row["id"] in laptop_models.WAN_FILES)
            return web.json_response({"ok": True, "backends": [{
                "backend": laptop_models.WAN_BACKEND, "label": "Wan 2.2 5B (Preview, Single Start Image)",
                "supports_flf2v": False, "supports_synced_audio": False, "ready": ready,
            }], "custom_workflows": [], "capabilities": {"wan_lite_weights_ready": ready}})
        probe = str(req.query.get("probe", "1")).strip().lower() not in ("0", "false", "no")
        data = await asyncio.to_thread(
            video_workflow_adapters.list_video_workflows,
            base_url=COMFYUI_URL,
            output_root=OUTPUT_ROOT,
            probe_comfy=probe,
        )
        return web.json_response(data)

    @routes.get("/api/video_workflows/{workflow_id}")
    async def api_get_video_workflow(req: web.Request) -> web.Response:
        try:
            doc = await asyncio.to_thread(
                video_workflow_adapters.load_custom_workflow_doc,
                req.match_info["workflow_id"],
                output_root=OUTPUT_ROOT,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response({"ok": True, "workflow": doc})

    @routes.post("/api/video_workflows")
    async def api_save_video_workflow(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_id = str(body.get("id") or body.get("workflow_id") or body.get("workflowId") or body.get("name") or "").strip()
        raw_id = _sanitize_slug(raw_id, "custom_video_workflow")
        raw_graph = body.get("prompt") or body.get("workflow") or body.get("graph")
        if isinstance(raw_graph, str) and raw_graph.strip():
            try:
                raw_graph = json.loads(raw_graph)
            except json.JSONDecodeError as exc:
                raise web.HTTPBadRequest(text=f"Invalid workflow JSON string: {exc}") from exc
        bindings = body.get("bindings") if isinstance(body.get("bindings"), dict) else None
        raw_tpl_fps = body.get("source_fps") if body.get("source_fps") is not None else body.get("sourceFps")
        tpl_src_fps: float | None = None
        if raw_tpl_fps is not None and str(raw_tpl_fps).strip() != "":
            try:
                tpl_src_fps = float(raw_tpl_fps)
            except (TypeError, ValueError) as exc:
                raise web.HTTPBadRequest(text=f"Invalid source_fps={raw_tpl_fps!r}") from exc
        try:
            saved = await asyncio.to_thread(
                video_workflow_adapters.save_custom_workflow,
                raw_id,
                raw_graph,
                name=str(body.get("name") or raw_id),
                description=str(body.get("description") or ""),
                bindings=bindings,
                source_fps=tpl_src_fps,
                output_root=OUTPUT_ROOT,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        return web.json_response({"ok": True, "workflow": saved})

    @routes.delete("/api/video_workflows/{workflow_id}")
    async def api_delete_video_workflow(req: web.Request) -> web.Response:
        try:
            deleted = await asyncio.to_thread(
                video_workflow_adapters.delete_custom_workflow,
                req.match_info["workflow_id"],
                output_root=OUTPUT_ROOT,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not deleted:
            raise web.HTTPNotFound(text="Custom workflow not found (or is a read-only bundled template)")
        return web.json_response({"ok": True, "deleted": req.match_info["workflow_id"]})

    @routes.post("/api/run/animate")
    async def api_run_animate(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        preset = str(body.get("preset", "idle"))
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        src_file = str(body.get("sourceFile", "")).strip()
        base_name = _sanitize_slug(str(body.get("jobName") or body.get("job_name") or Path(src_file).stem.split("_concept_")[0]), "creature")
        job_id, job_dir = _unique_job_id(f"{ts}_{base_name}_{preset}")

        anim_item, anim_defaults, project_id, character_id, extra_info = await _build_single_animate_payload(body, job_dir)
        end_ref = extra_info[0].get("endKeyframe") if extra_info else None
        warnings = extra_info[0].get("warnings", []) if extra_info else []
        manifest = {
            "projectId": project_id or None,
            "characterId": character_id or None,
            "endKeyframe": end_ref,
            "animDefaults": anim_defaults,
            "animations": [anim_item],
        }
        manifest_path = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        qinfo = await state.enqueue_batch_job(
            job_id=job_id,
            kind="animations",
            items_total=1,
            manifest_path=manifest_path,
            summary_path=summary_path,
            extra_args=["--two-phase-wan", "--no-async-cutout"],
            project_id=project_id,
        )
        await _attach_to_project_and_broadcast(state, project_id, job_id=job_id, character_id=character_id)
        return web.json_response({"ok": True, "job_id": job_id, "project_id": project_id or None, "items": 1, **({"warnings": warnings} if warnings else {}), **qinfo})

    @routes.post("/api/run/animate/batch")
    async def api_run_animate_batch(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_items = body.get("items") or body.get("animations")
        if not isinstance(raw_items, list) or not raw_items:
            raise web.HTTPBadRequest(text="Provide a non-empty items list of animations")
        if len(raw_items) > MAX_BATCH_ITEMS_HARD:
            raise web.HTTPBadRequest(text=f"Batch item count exceeds limit ({len(raw_items)} > {MAX_BATCH_ITEMS_HARD})")

        shared_keys = (
            "projectId", "project_id", "useProjectStyle", "use_project_style",
            "qualityTier", "quality_tier", "fps", "targetFrames", "target_frames",
            "cellSize", "cell_size", "pixelArtGrid", "pixel_art_grid", "pixelArt",
            "pixelColors", "pixel_colors", "loopMode", "loop_mode", "anchor",
            "canonicalScale", "canonical_scale", "wanQuant", "wan_quant",
            "sageAttention", "sage_attention", "compileBackend", "compile_backend",
            "motionControl", "motion_control", "easyCache", "easy_cache",
            "videoBackend", "video_backend", "videoWorkflowId", "video_workflow_id",
            "customWorkflow", "custom_workflow", "workflowBindings", "workflow_bindings",
            "videoModelOverrides", "video_model_overrides", "syncAudio", "sync_audio",
            "sourceFps", "source_fps", "cleanStrayIslands", "clean_stray_islands",
        )
        shared_defaults = {k: body[k] for k in shared_keys if k in body}
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        batch_slug = _sanitize_slug(str(body.get("jobName") or body.get("job_name") or "anim_batch"), "anim_batch")
        job_id, job_dir = _unique_job_id(f"{ts}_{batch_slug}")

        anim_items: list[dict[str, Any]] = []
        used_names: set[str] = set()
        first_defaults: dict[str, Any] = {}
        first_proj = ""
        first_char = ""
        warnings: list[str] = []
        for idx, raw_entry in enumerate(raw_items, start=1):
            if not isinstance(raw_entry, dict):
                raise web.HTTPBadRequest(text=f"Animation item {idx} must be a JSON object")
            item_obj, item_defs, proj_id, char_id, extra_info = await _build_single_animate_payload(
                raw_entry, job_dir, shared_defaults=shared_defaults
            )
            base_nm = str(item_obj["name"])
            cand_nm = base_nm
            if cand_nm in used_names:
                cand_nm = f"{base_nm}_{idx}"
            used_names.add(cand_nm)
            item_obj["name"] = cand_nm
            anim_items.append(item_obj)
            if idx == 1:
                first_defaults = item_defs
                first_proj = proj_id
                first_char = char_id
            if extra_info:
                for w in extra_info[0].get("warnings", []):
                    if w not in warnings:
                        warnings.append(w)

        manifest = {
            "projectId": first_proj or None,
            "characterId": first_char or None,
            "animDefaults": first_defaults,
            "animations": anim_items,
        }
        manifest_path = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        qinfo = await state.enqueue_batch_job(
            job_id=job_id,
            kind="animations",
            items_total=len(anim_items),
            manifest_path=manifest_path,
            summary_path=summary_path,
            extra_args=["--two-phase-wan", "--no-async-cutout"],
            project_id=first_proj,
        )
        await _attach_to_project_and_broadcast(state, first_proj, job_id=job_id, character_id=first_char)
        return web.json_response({"ok": True, "job_id": job_id, "project_id": first_proj or None, "items": len(anim_items), **({"warnings": warnings} if warnings else {}), **qinfo})

    @routes.post("/api/run/rerun")
    async def api_run_rerun(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        source_job_id = str(body.get("sourceJobId") or "").strip()
        source_dir = _safe_job_dir(source_job_id)
        manifest_path = source_dir / "manifest.json"
        if not manifest_path.is_file():
            raise web.HTTPBadRequest(text=f"Source manifest not found for job: {source_job_id}")

        mode = str(body.get("mode") or "reroll").strip()
        if mode not in {"reroll", "promote_pbr"}:
            raise web.HTTPBadRequest(text=f"Invalid rerun mode: {mode}")

        names = [str(n).strip() for n in (body.get("names") or []) if str(n).strip()]
        if not names:
            raise web.HTTPBadRequest(text="Select at least one still asset to rerun")
        wanted_names = set(names)

        seed_offset = int(body.get("seedOffset") if body.get("seedOffset") is not None else 1009)
        auto_reroll = max(0, min(3, int(body.get("autoReroll") if body.get("autoReroll") is not None else 1)))

        src_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary_by_name: dict[str, dict[str, Any]] = {}
        summary_src = source_dir / "batch_summary.json"
        if summary_src.is_file():
            try:
                sdata = json.loads(summary_src.read_text(encoding="utf-8"))
                for rec in (*sdata.get("stills", []), *sdata.get("fusions", [])):
                    nm = rec.get("name")
                    if nm:
                        summary_by_name[str(nm)] = rec
            except Exception:
                pass

        src_stills = [
            item for item in src_manifest.get("stills", [])
            if str(item.get("name") or "").strip() in wanted_names
        ]
        src_fusions = [
            item for item in src_manifest.get("fusions", [])
            if str(item.get("name") or "").strip() in wanted_names
        ]
        if not src_stills and not src_fusions:
            raise web.HTTPBadRequest(text="None of the selected names exist in source job stills or fusions")

        new_defaults = dict(src_manifest.get("defaults", {}) or {})
        if mode == "promote_pbr":
            new_defaults.update({
                "quant": gpu_caps.resolve_concept_quant("nvfp4", MODELS_DIR, prefer_q6=True),
                "noLightning": True,
                "steps": 20,
                "cfg": 3.5,
                "easyCache": 0.15,
            })

        no_lightning = bool(new_defaults.get("noLightning", True))
        req_bs = body.get("batchSize")
        total_wanted = len(src_stills) + len(src_fusions)
        raw_bs = int(req_bs) if req_bs else (4 if no_lightning else 2)
        batch_size = max(1, min(8, raw_bs, total_wanted))

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_slug = _sanitize_slug(re.sub(r"^\d{8}_\d{6}_", "", source_job_id), "rerun")
        suffix = "pbr20" if mode == "promote_pbr" else "reroll"
        raw_proj = body.get("projectId") or body.get("project_id") or src_manifest.get("projectId")
        project_id = await asyncio.to_thread(_validate_optional_project_sync, raw_proj)
        job_id, job_dir = _unique_job_id(f"{ts}_{base_slug}_{suffix}")

        def _clone_rerun_list(src_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            cloned: list[dict[str, Any]] = []
            for item in src_items:
                nm = str(item["name"])
                srec = summary_by_name.get(nm, {})
                effective_seed = srec.get("seed", item.get("seed", 9601))
                if effective_seed is None:
                    effective_seed = 9601
                new_item = dict(item)
                new_item["out"] = str(job_dir)
                if mode == "promote_pbr":
                    b_slot = int(srec.get("batch_slot") or item.get("batchSlot") or 0)
                    b_seed = srec.get("batch_seed")
                    if b_slot > 0 and b_seed is not None:
                        new_item["seed"] = int(b_seed)
                        new_item["batchSlot"] = b_slot
                    else:
                        new_item["seed"] = int(effective_seed)
                        if b_slot > 0:
                            new_item["batchSlot"] = b_slot
                        else:
                            new_item.pop("batchSlot", None)
                else:
                    new_item["seed"] = int(effective_seed) + seed_offset
                    new_item.pop("batchSlot", None)
                cloned.append(new_item)
            return cloned

        new_stills = _clone_rerun_list(src_stills)
        new_fusions = _clone_rerun_list(src_fusions)
        if mode == "promote_pbr" and any(int(it.get("batchSlot") or 0) > 0 for it in (*new_stills, *new_fusions)):
            batch_size = 1
        eff_kind = "fusions" if (new_fusions and not new_stills) else "stills"

        new_manifest: dict[str, Any] = {
            "projectId": project_id or None,
            "sourceJobId": source_job_id,
            "rerunMode": mode,
            "defaults": new_defaults,
        }
        if new_stills:
            new_manifest["stills"] = new_stills
        if new_fusions:
            new_manifest["fusions"] = new_fusions
        if src_manifest.get("kitMode"):
            new_manifest["kitMode"] = src_manifest["kitMode"]
        if src_manifest.get("sourceHeroFile"):
            new_manifest["sourceHeroFile"] = src_manifest["sourceHeroFile"]
        if src_manifest.get("characterId"):
            new_manifest["characterId"] = src_manifest["characterId"]

        out_manifest_path = job_dir / "manifest.json"
        out_summary_path = job_dir / "batch_summary.json"
        out_manifest_path.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")

        qinfo = await state.enqueue_batch_job(
            job_id=job_id,
            kind=eff_kind,
            items_total=total_wanted,
            manifest_path=out_manifest_path,
            summary_path=out_summary_path,
            extra_args=["--batch-size", str(batch_size), "--auto-reroll", str(auto_reroll)],
            project_id=project_id,
        )
        await _attach_to_project_and_broadcast(state, project_id, job_id=job_id)
        return web.json_response({"ok": True, "job_id": job_id, "project_id": project_id or None, "items": total_wanted, "mode": mode, **qinfo})

    @routes.post("/api/run/character_kit")
    async def api_run_character_kit(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        src_job_id = str(body.get("sourceJobId") or "").strip()
        src_file = str(body.get("sourceFile") or "").strip()
        src_path = _safe_job_file(src_job_id, src_file)
        if not src_path.is_file():
            raise web.HTTPBadRequest(text=f"Source hero sprite not found: {src_job_id}/{src_file}")

        raw_poses = body.get("poses")
        if raw_poses is None:
            poses = ["front", "back", "attack_pose"]
        elif isinstance(raw_poses, list):
            poses = [str(p).strip() for p in raw_poses if str(p).strip()]
        else:
            raise web.HTTPBadRequest(text="poses must be a list of pose keys")

        valid_poses = set(character_identity.CHARACTER_KIT_POSES)
        bad_poses = [p for p in poses if p not in valid_poses]
        if not poses or bad_poses:
            raise web.HTTPBadRequest(text=f"Invalid poses: {bad_poses or poses}. Valid: {sorted(valid_poses)}")

        tier = str(body.get("tier") or "pbr20").strip()
        is_pbr = (tier == "pbr20")
        raw_quant = str(body.get("quant") or "auto").strip().lower()
        if raw_quant not in {"auto", "nvfp4", "q4", "q6"}:
            raw_quant = "auto"
        quant = gpu_caps.resolve_edit_quant(raw_quant, MODELS_DIR, prefer_q6=is_pbr)
        seed = int(body.get("seed") if body.get("seed") is not None else 9801)
        auto_reroll = max(0, min(3, int(body.get("autoReroll") if body.get("autoReroll") is not None else 1)))
        attack_archetype = str(body.get("attackArchetype") or body.get("attack_archetype") or "").strip().lower()
        raw_es = body.get("exportSize") if "exportSize" in body else body.get("export_size")
        export_size = max(64, min(1024, int(raw_es if raw_es is not None else 384)))
        raw_pg = (
            body.get("pixelArtGrid")
            if "pixelArtGrid" in body
            else (body.get("pixel_art_grid") if "pixel_art_grid" in body else body.get("pixelArt"))
        )
        pixel_art_grid = int(raw_pg) if raw_pg is not None else 0
        if pixel_art_grid != 0:
            pixel_art_grid = max(16, min(256, pixel_art_grid))
        raw_pc = body.get("pixelColors") if "pixelColors" in body else body.get("pixel_colors")
        pixel_colors = max(8, min(256, int(raw_pc if raw_pc is not None else 48)))

        base_name = _sanitize_slug(
            str(body.get("jobName") or re.split(r"_(concept|style|variant|fast|import)_", src_path.stem)[0]),
            "hero",
        )
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id, job_dir = _unique_job_id(f"{ts}_{base_name}_kit")

        def _make_matte_ref() -> Path:
            ref_out = job_dir / "_ref_hero_matte.png"
            canvas = Image.new("RGBA", (768, 768), (27, 30, 36, 255))
            with Image.open(src_path) as im:
                spr = im.convert("RGBA")
                max_box = 560
                scale = min(max_box / max(1, spr.width), max_box / max(1, spr.height))
                nw = max(1, int(round(spr.width * scale)))
                nh = max(1, int(round(spr.height * scale)))
                resized = spr.resize((nw, nh), Image.Resampling.LANCZOS)
                ox = (768 - nw) // 2
                oy = (768 - nh) // 2
                canvas.alpha_composite(resized, (ox, oy))
            canvas.convert("RGB").save(ref_out, "PNG")
            return ref_out

        matte_path = await asyncio.to_thread(_make_matte_ref)

        character_id = str(body.get("characterId") or "").strip()
        identity: dict[str, Any] | None = None
        if character_id:
            try:
                identity = character_identity.load_character_identity(CHARACTERS_ROOT, character_id)
            except (ValueError, FileNotFoundError) as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
        elif isinstance(body.get("identity"), dict):
            identity = body["identity"]

        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        req_subject_type = str(body.get("subjectType") or body.get("subject_type") or "").strip().lower()
        is_non_humanoid = character_identity.is_non_humanoid_identity(
            identity,
            text_hint=f"{base_name} {req_subject_type}",
        )
        eff_subject_type = req_subject_type or ("creature" if is_non_humanoid else "human")
        use_proj_style = bool(
            body.get("useProjectStyle") if "useProjectStyle" in body else body.get("use_project_style", True)
        )
        proj_obj = (
            await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, project_id)
            if (project_id and use_proj_style)
            else None
        )
        directives = (
            await asyncio.to_thread(
                style_guide.compile_style_directives,
                proj_obj,
                asset_category="character_edit",
                roots=_project_roots_map(),
                subject_type=eff_subject_type,
            )
            if (proj_obj and use_proj_style)
            else None
        )
        active_dir = bool(directives and directives.get("active"))

        pose_guide_b64 = str(body.get("poseGuideB64") or body.get("pose_guide_b64") or "").strip()
        pose_guide_prompt = str(body.get("poseGuidePrompt") or body.get("pose_guide_prompt") or "").strip()
        raw_pose_joints = body.get("poseJoints") if "poseJoints" in body else body.get("pose_joints")
        custom_joints_512: dict[str, tuple[float, float]] | None = None
        pose_guide_path: Path | None = None
        if isinstance(raw_pose_joints, dict) and raw_pose_joints:
            try:
                custom_joints_512 = pose_control.normalize_custom_pose_joints(raw_pose_joints)
            except ValueError as exc:
                raise web.HTTPBadRequest(text=f"Invalid poseJoints: {exc}") from exc
            (job_dir / "custom_pose_joints.json").write_text(
                json.dumps({k: list(v) for k, v in custom_joints_512.items()}, indent=2),
                encoding="utf-8",
            )

        pose_guide_target = str(body.get("poseGuideTarget") or body.get("pose_guide_target") or "").strip().lower()
        action_poses = [p for p in poses if p not in {"front", "back"}]
        guide_targets: set[str] = set()
        if custom_joints_512 is not None or pose_guide_b64 or pose_guide_prompt:
            if pose_guide_target and pose_guide_target in poses:
                guide_targets = {pose_guide_target}
            elif len(poses) == 1:
                guide_targets = {poses[0]}
            elif action_poses:
                guide_targets = {action_poses[0]}
            elif poses:
                guide_targets = {poses[0]}

        if custom_joints_512 is not None:
            gw, gh = (896, 640) if ("ko_knockdown" in guide_targets and len(guide_targets) == 1) else (768, 768)
            pose_guide_path = await asyncio.to_thread(
                pose_control.render_monochrome_depth_mannequin,
                "custom_pose",
                job_dir / "_custom_pose_guide.png",
                width=gw,
                height=gh,
                joints_512=custom_joints_512,
            )
        if pose_guide_b64 and pose_guide_path is None:
            raw_pg_b64 = pose_guide_b64.split(",", 1)[1].strip() if (pose_guide_b64.startswith("data:") and "," in pose_guide_b64) else pose_guide_b64
            try:
                pg_bytes = base64.b64decode(raw_pg_b64, validate=True)
                with Image.open(io.BytesIO(pg_bytes)) as pg_im:
                    pg_rgb = pg_im.convert("RGB")
                    pose_guide_path = job_dir / "_pose_guide.png"
                    pg_rgb.save(pose_guide_path, "PNG")
            except Exception as exc:
                raise web.HTTPBadRequest(text=f"Invalid poseGuideB64 image: {exc}") from exc

        pose_prompts, neg_prompt = character_identity.build_identity_pose_prompts(
            identity,
            poses,
            attack_archetype=attack_archetype,
            hero_png_path=src_path,
        )
        if pose_guide_prompt and guide_targets:
            pose_prompts = {
                k: (f"{v}, {pose_guide_prompt}" if k in guide_targets else v)
                for k, v in pose_prompts.items()
            }
        if active_dir and directives is not None:
            injected_poses: dict[str, str] = {}
            eff_neg = neg_prompt
            for pkey, pprompt in pose_prompts.items():
                pose_directives = directives
                if str(pkey).strip().lower() == "ko_knockdown":
                    pose_directives = {
                        **directives,
                        "positive_prefix": style_guide.strip_standing_stance_clauses(str(directives.get("positive_prefix") or "")),
                        "positive_suffix": style_guide.strip_standing_stance_clauses(str(directives.get("positive_suffix") or "")),
                    }
                ip, eff_neg = style_guide.inject_style_into_prompt(
                    pprompt, neg_prompt, pose_directives, using_style_refs=False
                )
                injected_poses[pkey] = ip
            pose_prompts = injected_poses
            neg_prompt = eff_neg
        if identity is not None:
            (job_dir / "character_identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")

        if "autoPoseGuide" in body and body["autoPoseGuide"] is not None:
            auto_pose_guide = bool(body["autoPoseGuide"])
        elif "auto_pose_guide" in body and body["auto_pose_guide"] is not None:
            auto_pose_guide = bool(body["auto_pose_guide"])
        else:
            auto_pose_guide = (not is_non_humanoid) and (pixel_art_grid <= 0)
        fusions = []
        for idx, pose in enumerate(poses):
            pg_str: str | None = None
            if pose_guide_path is not None and pose in guide_targets:
                pg_str = str(pose_guide_path)
            elif (
                auto_pose_guide
                and not is_non_humanoid
                and pose in character_identity.AUTO_POSE_GUIDE_POSES
            ):
                auto_pg_path = await asyncio.to_thread(
                    character_identity.render_default_pose_guide,
                    pose,
                    job_dir / f"_pose_guide_{pose}.png",
                )
                if auto_pg_path is not None:
                    pg_str = str(auto_pg_path)
            fusion_item: dict[str, Any] = {
                "name": f"{base_name}_{pose}",
                "out": str(job_dir),
                "seed": seed + idx * 101,
                "ref1": str(matte_path),
                "heroRef": str(src_path),
                "poseRole": pose,
                "prompt": pose_prompts[pose],
                **({"nonHumanoid": True} if is_non_humanoid else {}),
                **({"poseGuide": pg_str} if pg_str else {}),
                **({"customPoseJoints": raw_pose_joints} if (custom_joints_512 is not None and pose in guide_targets) else {}),
            }
            if str(pose).strip().lower() == "ko_knockdown":
                fusion_item["width"] = 896
                fusion_item["height"] = 640
                ko_neg = (
                    "standing upright, standing on both feet, vertical standing stance, "
                    "fighting stance, close-up portrait, zoomed in, cropped legs, cropped knees"
                )
                fusion_item["negative"] = f"{neg_prompt}, {ko_neg}" if neg_prompt else ko_neg
            fusions.append(fusion_item)

        defaults_block: dict[str, Any] = {
            "mode": "style",
            "quant": quant,
            "clipDevice": "default",
            "noLightning": is_pbr,
            "steps": 20 if is_pbr else 8,
            "cfg": 3.5 if is_pbr else 1.0,
            "easyCache": 0.15 if is_pbr else 0.0,
            "width": 768,
            "height": 768,
            "cutout": "birefnet",
            "anchor": "bottom-center",
            "canonicalPoseScale": True,
            "exportSize": export_size,
            "padMargin": 16,
            "pixelArt": pixel_art_grid,
            "pixelArtGrid": pixel_art_grid,
            "pixelColors": pixel_colors,
            "negative": neg_prompt,
        }
        if active_dir and directives is not None:
            if int((directives.get("outline_ops") or {}).get("outline_px") or 0) > 0:
                defaults_block["outlineOps"] = directives["outline_ops"]
            if directives.get("palette_lock_ops"):
                defaults_block["paletteLockOps"] = directives["palette_lock_ops"]
            if directives.get("style_lora"):
                defaults_block["styleLora"] = directives["style_lora"]

        manifest: dict[str, Any] = {
            "projectId": project_id or None,
            "sourceJobId": src_job_id,
            "sourceHeroFile": str(src_path),
            "characterId": character_id or (identity.get("character_id") if isinstance(identity, dict) else None),
            "kitMode": "character_kit",
            "defaults": defaults_block,
            "fusions": fusions,
        }
        if active_dir and directives is not None:
            manifest["projectStyleGuide"] = directives
        manifest_path = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        qinfo = await state.enqueue_batch_job(
            job_id=job_id,
            kind="fusions",
            items_total=len(fusions),
            manifest_path=manifest_path,
            summary_path=summary_path,
            extra_args=["--auto-reroll", str(auto_reroll)],
            project_id=project_id,
        )
        await _attach_to_project_and_broadcast(state, project_id, job_id=job_id, character_id=character_id)
        warnings: list[str] = []
        if (not is_pbr) and str(neg_prompt or "").strip():
            warnings.append(
                "Pose kit running with tier='fast8' (cfg=1.0) ignores negative prompts and softens pose shifts; use tier='pbr20' for strict consistency."
            )
        return web.json_response({"ok": True, "job_id": job_id, "project_id": project_id or None, "items": len(fusions), "poses": poses, **({"warnings": warnings} if warnings else {}), **qinfo})

    @routes.get("/api/jobs/{job_id}/qa")
    @routes.post("/api/jobs/{job_id}/qa")
    async def api_job_qa(req: web.Request) -> web.Response:
        job_id = req.match_info["job_id"]
        job_dir = _safe_job_dir(job_id)
        if not job_dir.is_dir():
            raise web.HTTPNotFound(text=f"Job not found: {job_id}")
        force = str(req.query.get("force") or "").strip().lower() in {"1", "true", "yes"}
        enable_vlm = str(req.query.get("enable_vlm") or "").strip().lower() in {"1", "true", "yes"}
        if req.method == "POST":
            try:
                body = await req.json() if req.can_read_body else {}
            except Exception:
                body = {}
            if isinstance(body, dict):
                if "force" in body:
                    force = bool(body.get("force"))
                if "enableVlm" in body or "enable_vlm" in body:
                    enable_vlm = bool(body.get("enableVlm") if "enableVlm" in body else body.get("enable_vlm"))

        def _run() -> dict[str, Any]:
            with resource_locks.resource_lock(f"job_qa:{job_id}"):
                pre = _scan_job_assets_sync(job_id)
                hero_ref = _resolve_hero_ref(job_dir)
                qa_res = asset_qa.run_job_qa_sync(
                    job_dir, pre["assets"], ref_hero_path=hero_ref, force=force, enable_vlm=enable_vlm
                )
                post = _scan_job_assets_sync(job_id)
                return {"ok": True, "qa_assets": qa_res["assets"], **post}

        updated = await asyncio.to_thread(_run)
        await state.broadcast("assets", updated)
        return web.json_response(updated)

    @routes.get("/api/queue")
    async def api_queue(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or "").strip() or None
        return web.json_response(state.queue_snapshot(project_id=pid))

    @routes.post("/api/queue/pause")
    async def api_queue_pause(_req: web.Request) -> web.Response:
        async with state.job_lock:
            state.queue_paused = True
            await state._save_queue_state_async()
            q_snap = state.queue_snapshot()
        await state.broadcast("queue", q_snap)
        return web.json_response(q_snap)

    @routes.post("/api/queue/resume")
    async def api_queue_resume(_req: web.Request) -> web.Response:
        async with state.job_lock:
            state.queue_paused = False
            await state._save_queue_state_async()
            if any(it.get("status") == "queued" for it in state.queue_items):
                state.queue_event.set()
            q_snap = state.queue_snapshot()
        await state.broadcast("queue", q_snap)
        return web.json_response(q_snap)

    @routes.delete("/api/queue/{job_id}")
    async def api_queue_delete(req: web.Request) -> web.Response:
        target_id = req.match_info["job_id"]
        _safe_job_dir(target_id)
        expected_pid = str(req.query.get("project_id") or "").strip()
        reconciled_kind: str | None = None
        async with state.job_lock:
            idx = next((i for i, it in enumerate(state.queue_items) if it.get("job_id") == target_id), None)
            if idx is None:
                raise web.HTTPNotFound(text=f"Queued job not found: {target_id}")
            item = state.queue_items[idx]
            if expected_pid and str(item.get("project_id") or "").strip() != expected_pid:
                raise web.HTTPConflict(
                    text=json.dumps(
                        {
                            "ok": False,
                            "error": "queued_project_mismatch",
                            "message": f"Queued job '{target_id}' belongs to project '{item.get('project_id') or 'none'}', not '{expected_pid}'.",
                            "job_id": target_id,
                            "job_project_id": item.get("project_id"),
                        }
                    ),
                    content_type="application/json",
                )
            status = item.get("status")
            if status == "running":
                raise web.HTTPConflict(text="Job is currently running; use /api/cancel to stop it")
            state.queue_items.pop(idx)
            await state._save_queue_state_async()
            if status == "queued":
                jdir = _safe_job_dir(target_id)
                if jdir.is_dir() and not any(jdir.glob("*.png")) and not any(jdir.glob("*.gif")):
                    await asyncio.to_thread(shutil.rmtree, jdir, True)
            q_snap = state.queue_snapshot()
        if status == "queued":
            reconciled_kind = await asyncio.to_thread(
                _reconcile_kit_status_for_job_sync,
                str(item.get("kind") or ""),
                item.get("extra_args"),
                "cancelled",
                "Removed from queue",
            )
        await state.broadcast("queue", q_snap)
        if reconciled_kind:
            await _broadcast_reconciled_kinds(state, [reconciled_kind])
        jobs = await asyncio.to_thread(_list_jobs_sync)
        await state.broadcast("jobs_list", jobs)
        return web.json_response({"ok": True, "removed": target_id, "queue": q_snap})

    @routes.get("/api/jobs/{job_id}/review")
    async def api_get_review(req: web.Request) -> web.Response:
        job_id = req.match_info["job_id"]
        job_dir = _safe_job_dir(job_id)
        if not job_dir.is_dir():
            raise web.HTTPNotFound(text=f"Job not found: {job_id}")
        scanned = await asyncio.to_thread(_scan_job_assets_sync, job_id)
        return web.json_response({
            "job_id": job_id,
            "review_counts": scanned["review_counts"],
            "reviews": {
                a["id"]: {
                    "name": a["name"],
                    "kind": a["kind"],
                    "status": a["status"],
                    "review_state": a["review_state"],
                    "review_note": a["review_note"],
                    "review_updated_by": a["review_updated_by"],
                    "review_updated_at": a["review_updated_at"],
                }
                for a in scanned["assets"]
            },
        })

    @routes.post("/api/jobs/{job_id}/review")
    async def api_post_review(req: web.Request) -> web.Response:
        job_id = req.match_info["job_id"]
        body = await _read_json_dict(req)
        raw_ids = body.get("assetIds")
        if raw_ids is None and body.get("assetId"):
            raw_ids = [body.get("assetId")]
        if not isinstance(raw_ids, list) or not raw_ids:
            raise web.HTTPBadRequest(text="Provide assetIds list or assetId")
        state_val = str(body.get("state") or "").strip().lower()
        note = str(body.get("note") or "").strip()
        updated_by, approval_source = _resolve_review_actor(req, is_recommendation=False)
        updated = await asyncio.to_thread(_save_review_sync, job_id, raw_ids, state_val, note, updated_by)
        await state.broadcast("assets", updated)
        return web.json_response({
            "ok": True,
            "approval_source": approval_source,
            "human_session_verified": approval_source == "human",
            **updated,
        })

    @routes.post("/api/jobs/{job_id}/recommend")
    async def api_post_recommend(req: web.Request) -> web.Response:
        job_id = req.match_info["job_id"]
        body = await _read_json_dict(req)
        raw_ids = body.get("assetIds")
        if raw_ids is None and body.get("assetId"):
            raw_ids = [body.get("assetId")]
        if not isinstance(raw_ids, list) or not raw_ids:
            raise web.HTTPBadRequest(text="Provide assetIds list or assetId")
        rec_state = str(body.get("state") or "").strip().lower()
        note = str(body.get("note") or "").strip()
        updated_by, approval_source = _resolve_review_actor(req, is_recommendation=True)
        updated = await asyncio.to_thread(_save_recommendation_sync, job_id, raw_ids, rec_state, note, updated_by)
        await state.broadcast("assets", updated)
        return web.json_response({"ok": True, "approval_source": approval_source, **updated})

    @routes.get("/api/characters")
    async def api_list_characters(_req: web.Request) -> web.Response:
        chars = await asyncio.to_thread(character_identity.list_character_identities, CHARACTERS_ROOT)
        return web.json_response({"characters": chars})

    @routes.get("/api/characters/{character_id}")
    async def api_get_character(req: web.Request) -> web.Response:
        cid = req.match_info["character_id"]
        try:
            rec = await asyncio.to_thread(character_identity.load_character_identity, CHARACTERS_ROOT, cid)
            return web.json_response({"ok": True, "character": rec})
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc

    @routes.post("/api/characters")
    async def api_save_character(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        hero_job_id = str(body.get("heroJobId") or body.get("hero_job_id") or "").strip()
        hero_file = str(body.get("heroFile") or body.get("hero_file") or "").strip()
        if not hero_job_id or not hero_file:
            raise web.HTTPBadRequest(text="heroJobId and heroFile are required")
        hero_path = _safe_job_file(hero_job_id, hero_file)
        if not hero_path.is_file():
            raise web.HTTPBadRequest(text=f"Hero sprite not found: {hero_job_id}/{hero_file}")
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        rec = await asyncio.to_thread(character_identity.save_character_identity, CHARACTERS_ROOT, body, hero_path)
        await _attach_to_project_and_broadcast(state, project_id, character_id=str(rec.get("character_id") or ""))
        return web.json_response({"ok": True, "project_id": project_id or None, "character": rec})

    @routes.put("/api/characters/{character_id}")
    async def api_update_character(req: web.Request) -> web.Response:
        cid = req.match_info["character_id"]
        body = await _read_json_dict(req)
        try:
            rec = await asyncio.to_thread(character_identity.update_character_identity, CHARACTERS_ROOT, cid, body)
            return web.json_response({"ok": True, "character": rec})
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc

    @routes.delete("/api/characters/{character_id}")
    async def api_delete_character(req: web.Request) -> web.Response:
        cid = req.match_info["character_id"]
        try:
            await asyncio.to_thread(character_identity.delete_character_identity, CHARACTERS_ROOT, cid)
            return web.json_response({"ok": True, "character_id": cid})
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc

    @routes.get("/api/projects")
    async def api_list_projects(_req: web.Request) -> web.Response:
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        return web.json_response({"projects": projs})

    @routes.post("/api/projects")
    async def api_create_project(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        fields = _extract_project_fields(body)
        pid = body.get("projectId") or body.get("project_id") or body.get("id")
        try:
            proj = await asyncio.to_thread(
                projects.create_project,
                PROJECTS_ROOT,
                name=str(fields.pop("name", "") or ""),
                project_id=str(pid) if pid is not None and str(pid).strip() else None,
                **fields,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        await state.broadcast("projects_list", projs)
        return web.json_response({"ok": True, "project": proj})

    @routes.get("/api/projects/{project_id}")
    async def api_get_project(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        try:
            proj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, pid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if proj is None:
            raise web.HTTPNotFound(text=f"Project not found: {pid}")
        return web.json_response({"ok": True, "project": proj})

    @routes.patch("/api/projects/{project_id}")
    async def api_patch_project(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        body = await _read_json_dict(req)
        fields = _extract_project_fields(body)
        def _do_patch() -> dict[str, Any]:
            with resource_locks.resource_lock(f"project:{pid}"):
                return projects.update_project(PROJECTS_ROOT, pid, **fields)
        try:
            proj = await asyncio.to_thread(_do_patch)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        await state.broadcast("projects_list", projs)
        return web.json_response({"ok": True, "project": proj})

    @routes.delete("/api/projects/{project_id}")
    async def api_delete_project(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        try:
            removed = await asyncio.to_thread(projects.delete_project, PROJECTS_ROOT, pid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not removed:
            raise web.HTTPNotFound(text=f"Project not found: {pid}")
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        await state.broadcast("projects_list", projs)
        return web.json_response({"ok": True, "deleted": pid})

    @routes.post("/api/projects/{project_id}/jobs")
    async def api_project_jobs(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        body = await _read_json_dict(req)
        action = str(body.get("action") or "attach").strip().lower()
        jid = str(body.get("jobId") or body.get("job_id") or "").strip()
        if not jid:
            raise web.HTTPBadRequest(text="jobId is required")
        if action not in {"attach", "detach"}:
            raise web.HTTPBadRequest(text=f"Invalid action: {action}")
        if action == "attach":
            jdir = _safe_job_dir(jid)
            if not jdir.is_dir():
                raise web.HTTPNotFound(text=f"Job not found: {jid}")
            fn = projects.attach_job_to_project
        else:
            fn = projects.detach_job_from_project
        def _do_proj_job() -> dict[str, Any]:
            with resource_locks.resource_lock(f"project:{pid}"):
                return fn(PROJECTS_ROOT, pid, jid)
        try:
            proj = await asyncio.to_thread(_do_proj_job)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        await state.broadcast("projects_list", projs)
        return web.json_response({"ok": True, "project": proj})

    @routes.post("/api/projects/{project_id}/references")
    async def api_project_references(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        body = await _read_json_dict(req)
        action = str(body.get("action") or "add").strip().lower()
        job_id = str(body.get("jobId") or body.get("job_id") or "").strip()
        filename = str(body.get("filename") or "").strip()
        char_id = str(body.get("characterId") or body.get("character_id") or "").strip()
        custom_file = str(body.get("customFile") or body.get("custom_file") or "").strip()
        wk_id = str(body.get("worldKitId") or body.get("world_kit_id") or "").strip()
        comp_id = str(body.get("componentId") or body.get("component_id") or "").strip()
        dk_id = str(body.get("directionalKitId") or body.get("directional_kit_id") or "").strip()
        direction = str(body.get("direction") or "").strip().lower()
        uk_id = str(body.get("uiKitId") or body.get("ui_kit_id") or "").strip()
        vk_id = str(body.get("vfxKitId") or body.get("vfx_kit_id") or "").strip()
        role = str(body.get("role") or "style").strip().lower()
        label = str(body.get("label") or "").strip()
        if action not in {"add", "remove"}:
            raise web.HTTPBadRequest(text=f"Invalid action: {action}")
        if action == "add":
            if job_id or filename:
                if not (job_id and filename):
                    raise web.HTTPBadRequest(text="Both jobId and filename are required for asset reference")
                fpath = _safe_job_file(job_id, filename)
                if not fpath.is_file():
                    raise web.HTTPBadRequest(text=f"Reference asset not found: {job_id}/{filename}")
            elif char_id:
                try:
                    await asyncio.to_thread(character_identity.load_character_identity, CHARACTERS_ROOT, char_id)
                except (ValueError, FileNotFoundError) as exc:
                    raise web.HTTPBadRequest(text=str(exc)) from exc
            elif not any([custom_file, wk_id, dk_id, uk_id, vk_id]):
                raise web.HTTPBadRequest(text="Provide jobId + filename, characterId, or kit reference id")
            try:
                proj = await asyncio.to_thread(
                    projects.add_project_reference,
                    PROJECTS_ROOT,
                    pid,
                    job_id=job_id,
                    filename=filename,
                    character_id=char_id,
                    custom_file=custom_file,
                    world_kit_id=wk_id,
                    component_id=comp_id,
                    directional_kit_id=dk_id,
                    direction=direction,
                    ui_kit_id=uk_id,
                    vfx_kit_id=vk_id,
                    role=role,
                    label=label,
                )
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            except FileNotFoundError as exc:
                raise web.HTTPNotFound(text=str(exc)) from exc
        else:
            try:
                proj = await asyncio.to_thread(
                    projects.remove_project_reference,
                    PROJECTS_ROOT,
                    pid,
                    job_id=job_id,
                    filename=filename,
                    character_id=char_id,
                    custom_file=custom_file,
                    world_kit_id=wk_id,
                    component_id=comp_id,
                    directional_kit_id=dk_id,
                    direction=direction,
                    ui_kit_id=uk_id,
                    vfx_kit_id=vk_id,
                )
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            except FileNotFoundError as exc:
                raise web.HTTPNotFound(text=str(exc)) from exc
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        await state.broadcast("projects_list", projs)
        return web.json_response({"ok": True, "project": proj})

    @routes.get("/api/projects/{project_id}/assets")
    async def api_project_assets(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        kind = str(req.query.get("kind") or "")
        review_state = str(req.query.get("review_state") or req.query.get("reviewState") or "")
        search = str(req.query.get("search") or "")
        res = await asyncio.to_thread(
            _list_project_assets_sync,
            pid,
            kind=kind,
            review_state=review_state,
            search=search,
        )
        return web.json_response(res)

    @routes.get("/api/projects/{project_id}/style_guide")
    async def api_get_project_style_guide(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        try:
            proj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, pid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if proj is None:
            raise web.HTTPNotFound(text=f"Project not found: {pid}")
        cat = str(req.query.get("category") or "still").strip().lower()
        directives = await asyncio.to_thread(
            style_guide.compile_style_directives,
            proj,
            asset_category=cat,
            roots=_project_roots_map(),
        )
        return web.json_response({
            "ok": True,
            "project_id": proj["id"],
            "perspective": proj["perspective"],
            "palette": proj["palette"],
            "style_guide": proj["style_guide"],
            "directives": directives,
            "references": proj.get("references") or [],
        })

    @routes.put("/api/projects/{project_id}/style_guide")
    async def api_put_project_style_guide(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        body = await _read_json_dict(req)
        sg_raw = body.get("style_guide") if "style_guide" in body else body.get("styleGuide")
        if sg_raw is None:
            sg_raw = {k: v for k, v in body.items() if k not in {"palette", "perspective"}}
        updates: dict[str, Any] = {"style_guide": sg_raw}
        if "palette" in body and body["palette"] is not None:
            updates["palette"] = body["palette"]
        if "perspective" in body and body["perspective"] is not None:
            updates["perspective"] = body["perspective"]
        try:
            proj = await asyncio.to_thread(projects.update_project, PROJECTS_ROOT, pid, **updates)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        await state.broadcast("projects_list", projs)
        directives = await asyncio.to_thread(
            style_guide.compile_style_directives,
            proj,
            asset_category="still",
            roots=_project_roots_map(),
        )
        return web.json_response({"ok": True, "project": proj, "style_guide": proj["style_guide"], "directives": directives})

    @routes.post("/api/projects/{project_id}/style_references/upload")
    async def api_upload_project_style_reference(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        body = await _read_json_dict(req)
        b64 = str(body.get("pngB64") or body.get("png_b64") or "").strip()
        if not b64:
            raise web.HTTPBadRequest(text="pngB64 is required")
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        try:
            png_bytes = base64.b64decode(b64, validate=True)
        except Exception as exc:
            raise web.HTTPBadRequest(text=f"Invalid base64 image: {exc}") from exc
        filename = str(body.get("filename") or "style_ref.png").strip()
        label = str(body.get("label") or "").strip()
        role = str(body.get("role") or "style").strip().lower()
        try:
            res = await asyncio.to_thread(
                projects.save_project_style_reference_image,
                PROJECTS_ROOT,
                pid,
                filename=filename,
                png_bytes=png_bytes,
                label=label,
                role=role,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        await state.broadcast("projects_list", projs)
        return web.json_response({"ok": True, **res})

    @routes.get("/api/projects/{project_id}/style_refs/{filename}")
    async def api_get_project_style_ref_file(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        fn = req.match_info["filename"]
        try:
            pdir = projects.safe_project_dir(PROJECTS_ROOT, pid)
            clean_fn = projects.validate_safe_id(fn, "filename")
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        target = (pdir / "style_refs" / clean_fn).resolve()
        try:
            target.relative_to((pdir / "style_refs").resolve())
        except Exception as exc:
            raise web.HTTPBadRequest(text="Invalid style reference path") from exc
        if not target.is_file():
            raise web.HTTPNotFound(text=f"Style reference not found: {clean_fn}")
        return _asset_file_response(req, target)

    @routes.get("/api/projects/{project_id}/consistency_qa")
    async def api_project_consistency_qa(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        try:
            proj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, pid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if proj is None:
            raise web.HTTPNotFound(text=f"Project not found: {pid}")
        report = await asyncio.to_thread(style_guide.analyze_project_consistency, proj, _project_roots_map())
        return web.json_response(report)

    @routes.get("/api/projects/{project_id}/snapshots")
    async def api_list_project_snapshots(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        try:
            proj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, pid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if proj is None:
            raise web.HTTPNotFound(text=f"Project not found: {pid}")
        snaps = await asyncio.to_thread(project_snapshots.list_project_snapshots, PROJECT_SNAPSHOTS_ROOT, pid)
        return web.json_response({"ok": True, "project_id": pid, "snapshots": snaps})

    @routes.post("/api/projects/{project_id}/snapshots")
    async def api_create_project_snapshot(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        raw = (await req.text()).strip()
        if raw:
            try:
                body = json.loads(raw)
            except Exception as exc:
                raise web.HTTPBadRequest(text=f"Invalid JSON request body: {exc}") from exc
            if not isinstance(body, dict):
                raise web.HTTPBadRequest(text="Request body must be a JSON object")
        else:
            body = {}
        label = str(body.get("label") or "").strip()
        inc_assets = bool(body.get("includeAssets") if "includeAssets" in body else body.get("include_assets", False))
        try:
            res = await asyncio.to_thread(
                project_snapshots.create_project_snapshot,
                _project_roots_map(),
                PROJECT_SNAPSHOTS_ROOT,
                pid,
                label=label,
                include_assets=inc_assets,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/projects/{project_id}/snapshots/{snapshot_id}/restore")
    async def api_restore_project_snapshot(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        sid = req.match_info["snapshot_id"]
        raw = (await req.text()).strip()
        if raw:
            try:
                body = json.loads(raw)
            except Exception as exc:
                raise web.HTTPBadRequest(text=f"Invalid JSON request body: {exc}") from exc
            if not isinstance(body, dict):
                raise web.HTTPBadRequest(text="Request body must be a JSON object")
        else:
            body = {}
        pre_backup = bool(body.get("createPreRestoreBackup") if "createPreRestoreBackup" in body else body.get("create_pre_restore_backup", True))
        try:
            res = await asyncio.to_thread(
                project_snapshots.restore_project_snapshot,
                _project_roots_map(),
                PROJECT_SNAPSHOTS_ROOT,
                pid,
                sid,
                create_pre_restore_backup=pre_backup,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        projs = await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT)
        await state.broadcast("projects_list", projs)
        await state.broadcast("jobs_list", await asyncio.to_thread(_list_jobs_sync))
        await state.broadcast("ui_kits_list", await asyncio.to_thread(ui_kit.list_ui_kits, UI_KITS_ROOT))
        await state.broadcast("ui_layouts_list", await asyncio.to_thread(ui_layout_builder.list_ui_layouts, UI_LAYOUTS_ROOT))
        await state.broadcast("world_kits_list", await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT))
        await state.broadcast("vfx_kits_list", await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT))
        await state.broadcast("directional_kits_list", await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT))
        await state.broadcast("modular_characters_list", await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT))
        await state.broadcast("scenes_list", await asyncio.to_thread(scene_assembler.list_scenes, SCENES_ROOT))
        await state.broadcast("audio_kits_list", await asyncio.to_thread(audio_kit.list_audio_kits, AUDIO_KITS_ROOT))
        await state.broadcast("voice_identities_list", await asyncio.to_thread(voice_identity.list_voice_identities, VOICE_IDENTITIES_ROOT))
        return web.json_response(res)

    @routes.delete("/api/projects/{project_id}/snapshots/{snapshot_id}")
    async def api_delete_project_snapshot(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        sid = req.match_info["snapshot_id"]
        try:
            ok = await asyncio.to_thread(project_snapshots.delete_project_snapshot, PROJECT_SNAPSHOTS_ROOT, pid, sid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not ok:
            raise web.HTTPNotFound(text=f"Snapshot not found: {sid}")
        return web.json_response({"ok": True, "deleted": True, "snapshot_id": sid})

    @routes.post("/api/qa/deep_inspect")
    async def api_qa_deep_inspect(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        frame_idx = _parse_int_arg(body.get("frameIndex") if "frameIndex" in body else body.get("frame_index"), 0, "frame_index")
        raw_tc = body.get("terrainColors") if "terrainColors" in body else body.get("terrain_colors")
        terrain_colors: list[tuple[int, int, int]] | None = None
        if isinstance(raw_tc, list) and raw_tc:
            parsed_tc: list[tuple[int, int, int]] = []
            for item in raw_tc:
                if isinstance(item, str) and item.strip().startswith("#") and len(item.strip()) >= 7:
                    hx = item.strip().lstrip("#")
                    try:
                        parsed_tc.append((int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)))
                    except Exception:
                        pass
                elif isinstance(item, (list, tuple)) and len(item) >= 3:
                    try:
                        parsed_tc.append((max(0, min(255, int(item[0]))), max(0, min(255, int(item[1]))), max(0, min(255, int(item[2])))))
                    except Exception:
                        pass
            if parsed_tc:
                terrain_colors = parsed_tc
        try:
            def _run_deep() -> dict[str, Any]:
                ctx = refinement._resolve_target_context(_workbench_roots(), target)
                cur_im, _, _ = ai_inpaint._load_current_frame(ctx, frame_idx)
                qa_res = asset_qa.analyze_still_qa(cur_im, terrain_colors=terrain_colors)
                qm = qa_res.get("qa_metrics") or {}
                return {
                    "ok": True,
                    "target": {
                        "target_type": str(target.get("target_type") or target.get("targetType") or ""),
                        "source_id": str(target.get("source_id") or target.get("sourceId") or ""),
                        "item_id": str(target.get("item_id") or target.get("itemId") or ""),
                    },
                    "frame_index": frame_idx,
                    "gameplay_scale_64px": qm.get("gameplay_scale_64px") or {},
                    "collage_check": qm.get("collage_check") or {},
                    **qa_res,
                }
            res = await asyncio.to_thread(_run_deep)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/loras")
    async def api_list_loras(_req: web.Request) -> web.Response:
        loras = await asyncio.to_thread(lora_trainer.list_available_loras, LORAS_ROOT)
        return web.json_response({"ok": True, "loras": loras, "loras_dir": str(LORAS_ROOT)})

    @routes.get("/api/lora/capabilities")
    async def api_lora_capabilities(_req: web.Request) -> web.Response:
        caps = await asyncio.to_thread(lora_trainer.inspect_lora_training_capabilities, LORAS_ROOT)
        return web.json_response(caps)

    @routes.post("/api/projects/{project_id}/lora_dataset")
    async def api_export_project_lora_dataset(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        raw_body = (await req.text()).strip()
        if raw_body:
            try:
                parsed = json.loads(raw_body)
            except Exception as exc:
                raise web.HTTPBadRequest(text=f"Invalid JSON request body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise web.HTTPBadRequest(text="Request body must be a JSON object")
            body: dict[str, Any] = parsed
        else:
            body = {}
        try:
            proj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, pid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if proj is None:
            raise web.HTTPNotFound(text=f"Project not found: {pid}")
        trigger_token = str(body.get("triggerToken") or body.get("trigger_token") or "").strip() or None
        resolution = _parse_int_arg(body.get("resolution"), 1024, "resolution")
        include_unapproved = bool(body.get("includeUnapproved") if "includeUnapproved" in body else body.get("include_unapproved", False))
        base_model = str(body.get("baseModel") or body.get("base_model") or "qwen_2512").strip()
        try:
            res = await asyncio.to_thread(
                lora_trainer.prepare_project_lora_dataset,
                proj,
                _project_roots_map(),
                LORA_DATASETS_ROOT,
                trigger_token=trigger_token,
                resolution=resolution,
                include_unapproved=include_unapproved,
                base_model=base_model,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        caps = await asyncio.to_thread(lora_trainer.inspect_lora_training_capabilities, LORAS_ROOT)
        res["capabilities"] = caps
        return web.json_response(res)

    @routes.get("/api/projects/{project_id}/lora_dataset/download")
    async def api_download_project_lora_dataset(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        try:
            clean_pid = projects.validate_safe_id(pid, "project_id")
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        zip_path = (LORA_DATASETS_ROOT / clean_pid / f"{clean_pid}_lora_dataset.zip").resolve()
        try:
            zip_path.relative_to(LORA_DATASETS_ROOT)
        except Exception as exc:
            raise web.HTTPForbidden(text="Path escapes lora_datasets root") from exc
        if not zip_path.is_file():
            raise web.HTTPNotFound(text=f"LoRA dataset ZIP not generated yet for {clean_pid}")
        return web.FileResponse(
            zip_path,
            headers={"Content-Disposition": f'attachment; filename="{clean_pid}_lora_dataset.zip"'},
        )

    @routes.get("/api/ui_kits/presets")
    async def api_list_ui_presets(_req: web.Request) -> web.Response:
        presets = await asyncio.to_thread(ui_kit.list_presets, UI_PRESETS_DIR, CUSTOM_UI_PRESETS_DIR)
        return web.json_response({"presets": presets})

    @routes.post("/api/ui_kits/presets")
    async def api_save_ui_preset(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        name = str(body.get("name") or "").strip()
        raw_pid = body.get("presetId") or body.get("preset_id") or body.get("id")
        desc = str(body.get("description") or "").strip()
        ds = body.get("designSystem") or body.get("design_system")
        ui_copy = body.get("uiCopy") or body.get("ui_copy")
        icons = body.get("icons") if "icons" in body else body.get("defaultIcons") or body.get("default_icons")
        surf_prompt = str(body.get("surfaceTexturePrompt") or body.get("surface_texture_prompt") or "").strip()
        def_layout = str(body.get("defaultLayout") or body.get("default_layout") or "inventory").strip().lower()
        try:
            preset_obj = await asyncio.to_thread(
                ui_kit.save_custom_preset,
                CUSTOM_UI_PRESETS_DIR,
                name=name,
                preset_id=str(raw_pid).strip() if raw_pid else None,
                description=desc,
                design_system=ds,
                ui_copy=ui_copy,
                default_icons=icons,
                surface_texture_prompt=surf_prompt,
                default_layout=def_layout,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        all_presets = await asyncio.to_thread(ui_kit.list_presets, UI_PRESETS_DIR, CUSTOM_UI_PRESETS_DIR)
        await state.broadcast("ui_presets_list", all_presets)
        return web.json_response({"ok": True, "preset": preset_obj, "presets": all_presets})

    @routes.delete("/api/ui_kits/presets/{preset_id}")
    async def api_delete_ui_preset(req: web.Request) -> web.Response:
        pid = req.match_info["preset_id"]
        try:
            deleted = await asyncio.to_thread(ui_kit.delete_custom_preset, CUSTOM_UI_PRESETS_DIR, pid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not deleted:
            raise web.HTTPNotFound(text=f"Custom preset not found: {pid}")
        all_presets = await asyncio.to_thread(ui_kit.list_presets, UI_PRESETS_DIR, CUSTOM_UI_PRESETS_DIR)
        await state.broadcast("ui_presets_list", all_presets)
        return web.json_response({"ok": True, "deleted": pid, "presets": all_presets})

    @routes.post("/api/ui_kits/suggest_style")
    async def api_suggest_ui_style(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        brief = str(body.get("brief") or body.get("description") or "").strip()
        layout = str(body.get("defaultLayout") or body.get("default_layout") or body.get("layout") or "inventory").strip().lower()
        suggestion = await asyncio.to_thread(ui_kit.suggest_design_system_from_brief, brief, layout=layout)
        return web.json_response({"ok": True, "suggestion": suggestion})

    @routes.post("/api/ui_kits/harmonize_palette")
    async def api_harmonize_ui_palette(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_pal = body.get("palette") if isinstance(body.get("palette"), dict) else body
        try:
            palette = await asyncio.to_thread(ui_kit.harmonize_ui_palette_oklch, raw_pal)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        return web.json_response({"ok": True, "palette": palette})

    @routes.get("/api/ui_kits")
    async def api_list_ui_kits(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        kits = await asyncio.to_thread(ui_kit.list_ui_kits, UI_KITS_ROOT, pid)
        return web.json_response({"ui_kits": kits})

    @routes.post("/api/ui_kits/generate")
    async def api_generate_ui_kit(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        name = str(body.get("name") or "").strip()
        preset = str(body.get("preset") if body.get("preset") is not None else "custom").strip() or "custom"
        raw_kid = body.get("kitId") or body.get("kit_id")
        description = str(body.get("description") or "").strip()
        design_sys = body.get("designSystem") or body.get("design_system")
        ui_copy = body.get("uiCopy") or body.get("ui_copy")
        custom_icons = body.get("icons")
        surf_prompt = body.get("surfaceTexturePrompt") if "surfaceTexturePrompt" in body else body.get("surface_texture_prompt")
        def_layout = body.get("defaultLayout") if "defaultLayout" in body else body.get("default_layout")
        generate_icons = bool(body.get("generateIcons") if "generateIcons" in body else body.get("generate_icons", True))
        tier = str(body.get("tier") or "pbr20").strip()
        seed = int(body.get("seed") if body.get("seed") is not None else 9901)

        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        if project_id and preset == "custom":
            proj_obj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, project_id)
            design_sys = style_guide.apply_project_ui_defaults(proj_obj, design_sys)
        try:
            kit = await asyncio.to_thread(
                ui_kit.create_ui_kit,
                UI_KITS_ROOT,
                presets_dir=UI_PRESETS_DIR,
                custom_presets_dir=CUSTOM_UI_PRESETS_DIR,
                name=name,
                preset=preset,
                kit_id=str(raw_kid).strip() if raw_kid is not None and str(raw_kid).strip() else None,
                description=description,
                project_id=project_id,
                design_system_overrides=design_sys,
                ui_copy_overrides=ui_copy,
                custom_icons=custom_icons,
                surface_texture_prompt=str(surf_prompt) if surf_prompt is not None else None,
                default_layout=str(def_layout) if def_layout is not None else None,
                generate_icons=generate_icons,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

        if project_id:
            await asyncio.to_thread(projects.attach_ui_kit_to_project, PROJECTS_ROOT, project_id, kit["id"])
            await asyncio.to_thread(projects.set_project_ui_design_system, PROJECTS_ROOT, project_id, kit["design_system"])

        qinfo: dict[str, Any] = {"queue_status": "complete", "job_id": None}
        icon_total = sum(1 for c in kit["components"] if c["kind"] == "icon") + (1 if kit.get("surface_texture_prompt") else 0)
        if kit.get("status") == "queued" and icon_total > 0:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            job_id, job_dir = _unique_job_id(f"{ts}_uikit_{ui_kit.sanitize_kit_slug(kit['id'])}")
            placeholder_manifest = job_dir / "manifest.json"
            summary_path = job_dir / "batch_summary.json"
            placeholder_manifest.write_text(json.dumps({"uiKitId": kit["id"], "stills": []}, indent=2), encoding="utf-8")
            q_res = await state.enqueue_batch_job(
                job_id=job_id,
                kind="ui_kit",
                items_total=icon_total,
                manifest_path=placeholder_manifest,
                summary_path=summary_path,
                extra_args=[
                    kit["id"],
                    "--seed", str(seed),
                    "--tier", tier if tier in {"pbr20", "lightning8"} else "pbr20",
                    "--job-id", job_id,
                    "--summary-out", str(summary_path),
                ],
                project_id=project_id,
            )
            qinfo = {"job_id": job_id, **q_res}

        await state.broadcast("ui_kits_list", await asyncio.to_thread(ui_kit.list_ui_kits, UI_KITS_ROOT))
        if project_id:
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        return web.json_response({"ok": True, "ui_kit": kit, **qinfo})

    @routes.get("/api/ui_kits/{kit_id}")
    async def api_get_ui_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        try:
            kit = await asyncio.to_thread(ui_kit.get_ui_kit, UI_KITS_ROOT, kid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if kit is None:
            raise web.HTTPNotFound(text=f"UI kit not found: {kid}")
        return web.json_response({"ok": True, "ui_kit": kit})

    @routes.get("/api/ui_kits/{kit_id}/assets/{relpath:.+}")
    async def api_serve_ui_kit_asset(req: web.Request) -> web.FileResponse:
        kid = req.match_info["kit_id"]
        relpath = req.match_info["relpath"]
        try:
            fpath = ui_kit.safe_kit_asset_path(UI_KITS_ROOT, kid, relpath)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not fpath.is_file():
            raise web.HTTPNotFound(text="UI kit asset not found")
        return _asset_file_response(req, fpath)

    @routes.post("/api/ui_kits/{kit_id}/revise")
    async def api_revise_ui_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        ds_patch = body.get("designSystem") or body.get("design_system")
        ui_copy_patch = body.get("uiCopy") or body.get("ui_copy")
        comp_ids = body.get("componentIds") or body.get("component_ids")
        prompt_overrides = body.get("promptOverrides") or body.get("prompt_overrides")
        surf_prompt = body.get("surfaceTexturePrompt") if "surfaceTexturePrompt" in body else body.get("surface_texture_prompt")
        def_layout = body.get("defaultLayout") if "defaultLayout" in body else body.get("default_layout")
        add_icons = body.get("addIcons") if "addIcons" in body else body.get("add_icons")
        remove_icon_ids = body.get("removeIconIds") if "removeIconIds" in body else body.get("remove_icon_ids")
        regenerate_gpu = bool(body.get("regenerateGpu") if "regenerateGpu" in body else body.get("regenerate_gpu", False))
        reason = str(body.get("reason") or "Design revision").strip()
        tier = str(body.get("tier") or "pbr20").strip()
        seed = int(body.get("seed") if body.get("seed") is not None else 10101)

        try:
            kit = await asyncio.to_thread(
                ui_kit.revise_ui_kit_design,
                UI_KITS_ROOT,
                kid,
                design_system_patch=ds_patch,
                ui_copy_patch=ui_copy_patch,
                component_ids=[str(x) for x in comp_ids] if comp_ids else None,
                prompt_overrides=prompt_overrides,
                surface_texture_prompt=str(surf_prompt) if surf_prompt is not None else None,
                default_layout=str(def_layout) if def_layout is not None else None,
                add_icons=add_icons,
                remove_icon_ids=[str(x) for x in remove_icon_ids] if remove_icon_ids else None,
                regenerate_procedural=not regenerate_gpu,
                reason=reason,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc

        if kit.get("project_id") and ds_patch:
            try:
                await asyncio.to_thread(projects.set_project_ui_design_system, PROJECTS_ROOT, kit["project_id"], kit["design_system"])
            except FileNotFoundError:
                pass

        qinfo: dict[str, Any] = {"queue_status": "complete", "job_id": None}
        if regenerate_gpu:
            known_gpu_ids = {c["id"] for c in kit["components"] if c["kind"] == "icon"}
            if kit.get("surface_texture_prompt"):
                known_gpu_ids.add("tex_surface_bg")
            gpu_targets = [str(cid) for cid in (comp_ids or []) if str(cid) in known_gpu_ids]
            for c in kit["components"]:
                if c["kind"] == "icon" and c.get("status") == "queued" and c["id"] not in gpu_targets:
                    gpu_targets.append(c["id"])
            if surf_prompt is not None and kit.get("surface_texture_prompt") and "tex_surface_bg" not in gpu_targets:
                gpu_targets.append("tex_surface_bg")
            if gpu_targets:
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                job_id, job_dir = _unique_job_id(f"{ts}_uikit_rev_{ui_kit.sanitize_kit_slug(kit['id'])}")
                placeholder_manifest = job_dir / "manifest.json"
                summary_path = job_dir / "batch_summary.json"
                placeholder_manifest.write_text(json.dumps({"uiKitId": kit["id"], "only": gpu_targets}, indent=2), encoding="utf-8")
                q_res = await state.enqueue_batch_job(
                    job_id=job_id,
                    kind="ui_kit",
                    items_total=len(gpu_targets),
                    manifest_path=placeholder_manifest,
                    summary_path=summary_path,
                    extra_args=[
                        kit["id"],
                        "--only", ",".join(gpu_targets),
                        "--seed", str(seed),
                        "--tier", tier if tier in {"pbr20", "lightning8"} else "pbr20",
                        "--job-id", job_id,
                        "--summary-out", str(summary_path),
                    ],
                    project_id=kit.get("project_id"),
                )
                qinfo = {"job_id": job_id, **q_res}

        await state.broadcast("ui_kits_list", await asyncio.to_thread(ui_kit.list_ui_kits, UI_KITS_ROOT))
        if kit.get("project_id"):
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        return web.json_response({"ok": True, "ui_kit": kit, **qinfo})

    async def _apply_ui_review(req: web.Request, updater: Any, *, is_recommendation: bool) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        raw_ids = body.get("componentIds") or body.get("component_ids")
        if raw_ids is None and body.get("componentId"):
            raw_ids = [body.get("componentId")]
        if not isinstance(raw_ids, list) or not raw_ids:
            raise web.HTTPBadRequest(text="Provide componentIds list or componentId")
        st = str(body.get("state") or "").strip().lower()
        note = str(body.get("note") or "").strip()
        updated_by, approval_source = _resolve_review_actor(req, is_recommendation=is_recommendation)
        def _do_ui_rev() -> dict[str, Any]:
            with resource_locks.resource_lock(f"ui_kit:{kid}"):
                return updater(
                    UI_KITS_ROOT,
                    kid,
                    component_ids=[str(x) for x in raw_ids],
                    state=st,
                    note=note,
                    updated_by=updated_by,
                )
        try:
            kit = await asyncio.to_thread(_do_ui_rev)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("ui_kits_list", await asyncio.to_thread(ui_kit.list_ui_kits, UI_KITS_ROOT))
        return web.json_response({
            "ok": True,
            "approval_source": approval_source,
            "human_session_verified": approval_source == "human",
            "ui_kit": kit,
        })

    @routes.post("/api/ui_kits/{kit_id}/review")
    async def api_review_ui_kit(req: web.Request) -> web.Response:
        return await _apply_ui_review(req, ui_kit.update_kit_component_review, is_recommendation=False)

    @routes.post("/api/ui_kits/{kit_id}/recommend")
    async def api_recommend_ui_kit(req: web.Request) -> web.Response:
        return await _apply_ui_review(req, ui_kit.update_kit_component_recommendation, is_recommendation=True)

    @routes.post("/api/ui_kits/{kit_id}/export")
    async def api_export_ui_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower()
        approved_only = bool(body.get("approvedOnly") if "approvedOnly" in body else body.get("approved_only", False))
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        try:
            res = await asyncio.to_thread(
                ui_kit_exporters.export_ui_kit_pack,
                UI_KITS_ROOT,
                PACKS_ROOT,
                kid,
                target_engine=target_engine,
                approved_only=approved_only,
                godot_res_root=godot_res_root,
                pack_name=pack_name,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    def _parse_int_arg(raw: Any, default: int, field: str) -> int:
        if raw is None or raw == "":
            return default
        try:
            return int(raw)
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=f"Invalid integer for {field}: {raw!r}") from exc

    # --- Slice 14: Visual UI Layout Builder Routes ---

    @routes.get("/api/ui_layouts")
    async def api_list_ui_layouts(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        layouts = await asyncio.to_thread(ui_layout_builder.list_ui_layouts, UI_LAYOUTS_ROOT)
        if pid:
            layouts = [l for l in layouts if str(l.get("project_id") or "") == pid]
        return web.json_response({"ui_layouts": layouts})

    @routes.post("/api/ui_layouts")
    async def api_create_ui_layout(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        name = str(body.get("name") or "").strip()
        raw_lid = body.get("layoutId") or body.get("layout_id")
        ui_kit_id = str(body.get("uiKitId") or body.get("ui_kit_id") or "").strip()
        template = str(body.get("template") or "hud").strip().lower()
        cw = _parse_int_arg(body.get("canvasWidth") if "canvasWidth" in body else body.get("canvas_width"), 1280, "canvas_width")
        ch = _parse_int_arg(body.get("canvasHeight") if "canvasHeight" in body else body.get("canvas_height"), 720, "canvas_height")
        gs = _parse_int_arg(body.get("gridSize") if "gridSize" in body else body.get("grid_size"), 16, "grid_size")
        snap = bool(body.get("snapToGrid") if "snapToGrid" in body else body.get("snap_to_grid", True))
        bg_col = str(body.get("backgroundColor") or body.get("background_color") or "#0D131D").strip()
        desc = str(body.get("description") or "").strip()
        elements = body.get("elements")
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        try:
            layout = await asyncio.to_thread(
                ui_layout_builder.create_ui_layout,
                UI_LAYOUTS_ROOT,
                ui_kits_root=UI_KITS_ROOT,
                name=name,
                layout_id=str(raw_lid).strip() if raw_lid is not None and str(raw_lid).strip() else None,
                ui_kit_id=ui_kit_id,
                project_id=project_id,
                template=template,
                canvas_width=cw,
                canvas_height=ch,
                grid_size=gs,
                snap_to_grid=snap,
                background_color=bg_col,
                elements=elements,
                description=desc,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

        if project_id:
            await asyncio.to_thread(projects.attach_ui_layout_to_project, PROJECTS_ROOT, project_id, layout["id"])
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        await state.broadcast("ui_layouts_list", await asyncio.to_thread(ui_layout_builder.list_ui_layouts, UI_LAYOUTS_ROOT))
        return web.json_response({"ok": True, "ui_layout": layout})

    @routes.get("/api/ui_layouts/{layout_id}")
    async def api_get_ui_layout(req: web.Request) -> web.Response:
        lid = req.match_info["layout_id"]
        try:
            layout = await asyncio.to_thread(ui_layout_builder.get_ui_layout, UI_LAYOUTS_ROOT, lid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if layout is None:
            raise web.HTTPNotFound(text=f"UI layout not found: {lid}")
        return web.json_response({"ok": True, "ui_layout": layout})

    async def _update_ui_layout_handler(req: web.Request) -> web.Response:
        lid = req.match_info["layout_id"]
        body = await _read_json_dict(req)
        updates: dict[str, Any] = {}
        alias_fields = (
            ("name", ("name",)),
            ("description", ("description",)),
            ("ui_kit_id", ("uiKitId", "ui_kit_id")),
            ("canvas_width", ("canvasWidth", "canvas_width")),
            ("canvas_height", ("canvasHeight", "canvas_height")),
            ("grid_size", ("gridSize", "grid_size")),
            ("snap_to_grid", ("snapToGrid", "snap_to_grid")),
            ("background_color", ("backgroundColor", "background_color")),
            ("elements", ("elements",)),
        )
        for key, cands in alias_fields:
            for cand in cands:
                if cand in body:
                    updates[key] = body[cand]
                    break
        def _do_uil_upd() -> dict[str, Any]:
            with resource_locks.resource_lock(f"ui_layout:{lid}"):
                return ui_layout_builder.update_ui_layout(
                    UI_LAYOUTS_ROOT,
                    lid,
                    ui_kits_root=UI_KITS_ROOT,
                    **updates,
                )
        try:
            layout = await asyncio.to_thread(_do_uil_upd)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("ui_layouts_list", await asyncio.to_thread(ui_layout_builder.list_ui_layouts, UI_LAYOUTS_ROOT))
        return web.json_response({"ok": True, "ui_layout": layout})

    @routes.put("/api/ui_layouts/{layout_id}")
    async def api_put_ui_layout(req: web.Request) -> web.Response:
        return await _update_ui_layout_handler(req)

    @routes.patch("/api/ui_layouts/{layout_id}")
    async def api_patch_ui_layout(req: web.Request) -> web.Response:
        return await _update_ui_layout_handler(req)

    @routes.delete("/api/ui_layouts/{layout_id}")
    async def api_delete_ui_layout(req: web.Request) -> web.Response:
        lid = req.match_info["layout_id"]
        try:
            deleted = await asyncio.to_thread(ui_layout_builder.delete_ui_layout, UI_LAYOUTS_ROOT, lid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not deleted:
            raise web.HTTPNotFound(text=f"UI layout not found: {lid}")
        await state.broadcast("ui_layouts_list", await asyncio.to_thread(ui_layout_builder.list_ui_layouts, UI_LAYOUTS_ROOT))
        return web.json_response({"ok": True, "deleted": lid})

    @routes.get("/api/ui_layouts/{layout_id}/preview.png")
    async def api_preview_ui_layout(req: web.Request) -> web.Response:
        lid = req.match_info["layout_id"]
        w_raw = req.query.get("w")
        h_raw = req.query.get("h")
        vw = _parse_int_arg(w_raw, 0, "w") if w_raw else None
        vh = _parse_int_arg(h_raw, 0, "h") if h_raw else None
        show_grid = str(req.query.get("grid") or "").strip().lower() in {"1", "true", "yes"}
        show_anchors = str(req.query.get("anchors") or "").strip().lower() in {"1", "true", "yes"}
        if vw is None and vh is None and not show_grid and not show_anchors:
            try:
                ldir = refinement._safe_child_dir(UI_LAYOUTS_ROOT, lid, "layout_id")
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            cached_preview = ldir / "preview.png"
            if cached_preview.is_file():
                return _asset_file_response(req, cached_preview)
        try:
            im = await asyncio.to_thread(
                ui_layout_builder.render_ui_layout_preview,
                UI_LAYOUTS_ROOT,
                UI_KITS_ROOT,
                lid,
                viewport_width=vw if (vw and vw >= 320) else None,
                viewport_height=vh if (vh and vh >= 240) else None,
                show_grid=show_grid,
                show_anchors=show_anchors,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return web.Response(body=buf.getvalue(), content_type="image/png")

    @routes.post("/api/ui_layouts/{layout_id}/export")
    async def api_export_ui_layout(req: web.Request) -> web.Response:
        lid = req.match_info["layout_id"]
        body = await _read_json_dict(req)
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower()
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        try:
            res = await asyncio.to_thread(
                ui_layout_exporters.export_ui_layout_pack,
                UI_LAYOUTS_ROOT,
                UI_KITS_ROOT,
                PACKS_ROOT,
                lid,
                target_engine=target_engine,
                godot_res_root=godot_res_root,
                pack_name=pack_name,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/world_kits")
    async def api_list_world_kits(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        kits = await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT, pid)
        return web.json_response({"world_kits": kits})

    @routes.post("/api/world_kits/suggest")
    async def api_suggest_world_kit(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        brief = str(body.get("brief") or body.get("description") or "").strip()
        perspective = str(body.get("perspective") or "top_down").strip().lower()
        suggestion = await asyncio.to_thread(world_kit.suggest_world_kit_from_brief, brief, perspective=perspective)
        return web.json_response({"ok": True, "suggestion": suggestion})

    @routes.post("/api/world_kits/generate")
    async def api_generate_world_kit(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        name = str(body.get("name") or "").strip()
        raw_kid = body.get("kitId") or body.get("kit_id")
        description = str(body.get("description") or "").strip()
        perspective = str(body.get("perspective") or "top_down").strip().lower()
        tile_size = _parse_int_arg(body.get("tileSize") if "tileSize" in body else body.get("tile_size"), 128, "tile_size")
        pixel_crisp = bool(body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp", False))
        collision_enabled = bool(body.get("collisionEnabled") if "collisionEnabled" in body else body.get("collision_enabled", True))
        p_prompt = str(body.get("primaryTerrainPrompt") if "primaryTerrainPrompt" in body else body.get("primary_terrain_prompt", "")).strip()
        s_prompt = str(body.get("secondaryTerrainPrompt") if "secondaryTerrainPrompt" in body else body.get("secondary_terrain_prompt", "")).strip()
        b_prompt = str(body.get("backdropPrompt") if "backdropPrompt" in body else body.get("backdrop_prompt", "")).strip()
        props = body.get("props")
        generate_gpu = bool(body.get("generateGpu") if "generateGpu" in body else body.get("generate_gpu", True))
        tier = str(body.get("tier") or "pbr20").strip()
        seed = _parse_int_arg(body.get("seed"), 12101, "seed")
        only = body.get("only")

        only_list = [str(x).strip() for x in only if str(x).strip()] if isinstance(only, list) else []
        existing_kid = str(raw_kid).strip() if raw_kid is not None and str(raw_kid).strip() else ""
        existing_kit = None
        if existing_kid and only_list:
            try:
                existing_kit = await asyncio.to_thread(world_kit.get_world_kit, WORLD_KITS_ROOT, existing_kid)
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc

        if existing_kit is not None and only_list:
            known_ids = {str(c.get("id")) for c in existing_kit.get("components", [])}
            unknown_ids = sorted(set(only_list) - known_ids)
            if unknown_ids:
                raise web.HTTPBadRequest(text=f"Unknown world kit component IDs in `only`: {unknown_ids}")
            if not generate_gpu:
                kit = existing_kit
                for idx_only, cid in enumerate(only_list):
                    kit = await asyncio.to_thread(
                        world_kit.reroll_world_component,
                        WORLD_KITS_ROOT,
                        existing_kid,
                        cid,
                        seed=seed + idx_only * 97,
                    )
            else:
                only_set = set(only_list)
                for comp in existing_kit.get("components", []):
                    if comp.get("id") in only_set:
                        comp["status"] = "queued"
                        comp["review_state"] = "pending"
                        comp["approval_source"] = None
                existing_kit["status"] = "queued"
                kit = await asyncio.to_thread(world_kit.save_world_kit_raw, WORLD_KITS_ROOT, existing_kit)
        else:
            project_id = await asyncio.to_thread(
                _validate_optional_project_sync,
                body.get("projectId") or body.get("project_id"),
            )
            if project_id and not str(body.get("perspective") or "").strip():
                proj_obj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, project_id)
                if proj_obj:
                    directives_wt = await asyncio.to_thread(
                        style_guide.compile_style_directives,
                        proj_obj,
                        asset_category="world_tile",
                    )
                    perspective = str(directives_wt["perspective"])
            try:
                kit = await asyncio.to_thread(
                    world_kit.create_world_kit,
                    WORLD_KITS_ROOT,
                    name=name,
                    kit_id=existing_kid or None,
                    description=description,
                    project_id=project_id,
                    perspective=perspective,
                    tile_size=tile_size,
                    pixel_crisp=pixel_crisp,
                    collision_enabled=collision_enabled,
                    primary_terrain_prompt=p_prompt,
                    secondary_terrain_prompt=s_prompt,
                    backdrop_prompt=b_prompt,
                    props=props,
                    generate_gpu=generate_gpu,
                )
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            except FileExistsError as exc:
                raise web.HTTPConflict(text=str(exc)) from exc

            if project_id:
                await asyncio.to_thread(projects.attach_world_kit_to_project, PROJECTS_ROOT, project_id, kit["id"])

        qinfo: dict[str, Any] = {"queue_status": "complete", "job_id": None}
        if generate_gpu and kit.get("status") == "queued":
            if only_list:
                gpu_items_total = max(1, len(only_list))
            else:
                gpu_items_total = max(
                    1,
                    sum(1 for c in kit.get("components", []) if c.get("id") not in {"tile_variant_a", "tile_variant_b", "atlas_autotile"}),
                )
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            job_id, job_dir = _unique_job_id(f"{ts}_world_{world_kit.sanitize_slug(kit['id'])}")
            placeholder_manifest = job_dir / "manifest.json"
            summary_path = job_dir / "batch_summary.json"
            placeholder_manifest.write_text(json.dumps({"worldKitId": kit["id"], "only": only_list, "stills": []}, indent=2), encoding="utf-8")
            extra_args = [
                kit["id"],
                "--seed", str(seed),
                "--tier", tier if tier in {"pbr20", "lightning8"} else "pbr20",
                "--job-id", job_id,
                "--summary-out", str(summary_path),
            ]
            if only_list:
                extra_args.extend(["--only", ",".join(only_list)])
            q_res = await state.enqueue_batch_job(
                job_id=job_id,
                kind="world_kit",
                items_total=gpu_items_total,
                manifest_path=placeholder_manifest,
                summary_path=summary_path,
                extra_args=extra_args,
                project_id=kit.get("project_id"),
            )
            qinfo = {"job_id": job_id, **q_res}

        await state.broadcast("world_kits_list", await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT))
        if kit.get("project_id"):
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        return web.json_response({"ok": True, "world_kit": kit, **qinfo})

    @routes.get("/api/world_kits/{kit_id}")
    async def api_get_world_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        try:
            kit = await asyncio.to_thread(world_kit.get_world_kit, WORLD_KITS_ROOT, kid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if kit is None:
            raise web.HTTPNotFound(text=f"World kit not found: {kid}")
        return web.json_response({"ok": True, "world_kit": kit})

    @routes.get("/api/world_kits/{kit_id}/assets/{relpath:.+}")
    async def api_serve_world_kit_asset(req: web.Request) -> web.FileResponse:
        kid = req.match_info["kit_id"]
        relpath = req.match_info["relpath"]
        try:
            fpath = world_kit.safe_world_asset_path(WORLD_KITS_ROOT, kid, relpath)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not fpath.is_file():
            raise web.HTTPNotFound(text="World kit asset not found")
        return _asset_file_response(req, fpath)

    async def _apply_world_review(req: web.Request, updater: Any, *, is_recommendation: bool) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        raw_ids = body.get("componentIds") or body.get("component_ids")
        if raw_ids is None and body.get("componentId"):
            raw_ids = [body.get("componentId")]
        if not isinstance(raw_ids, list) or not raw_ids:
            raise web.HTTPBadRequest(text="Provide componentIds list or componentId")
        st = str(body.get("state") or "").strip().lower()
        note = str(body.get("note") or "").strip()
        updated_by, approval_source = _resolve_review_actor(req, is_recommendation=is_recommendation)
        def _do_wk_rev() -> dict[str, Any]:
            with resource_locks.resource_lock(f"world_kit:{kid}"):
                return updater(
                    WORLD_KITS_ROOT,
                    kid,
                    component_ids=[str(x) for x in raw_ids],
                    state=st,
                    note=note,
                    updated_by=updated_by,
                )
        try:
            kit = await asyncio.to_thread(_do_wk_rev)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("world_kits_list", await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT))
        return web.json_response({
            "ok": True,
            "approval_source": approval_source,
            "human_session_verified": approval_source == "human",
            "world_kit": kit,
        })

    @routes.post("/api/world_kits/{kit_id}/review")
    async def api_review_world_kit(req: web.Request) -> web.Response:
        return await _apply_world_review(req, world_kit.update_world_kit_review, is_recommendation=False)

    @routes.post("/api/world_kits/{kit_id}/recommend")
    async def api_recommend_world_kit(req: web.Request) -> web.Response:
        return await _apply_world_review(req, world_kit.update_world_kit_recommendation, is_recommendation=True)

    @routes.patch("/api/world_kits/{kit_id}/parallax")
    async def api_update_world_kit_parallax(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        planes = body.get("parallaxPlanes") if "parallaxPlanes" in body else body.get("parallax_planes")
        if planes is None:
            raise web.HTTPBadRequest(text="parallax_planes list is required")
        def _do_wk_par() -> dict[str, Any]:
            with resource_locks.resource_lock(f"world_kit:{kid}"):
                return world_kit.update_world_kit_parallax(WORLD_KITS_ROOT, kid, planes)
        try:
            kit = await asyncio.to_thread(_do_wk_par)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("world_kits_list", await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT))
        return web.json_response({"ok": True, "world_kit": kit})

    @routes.post("/api/world_kits/{kit_id}/components/{comp_id}/reroll")
    async def api_reroll_world_component(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        cid = req.match_info["comp_id"]
        body = await _read_json_dict(req)
        seed_val = body.get("seed")
        seed_arg = int(seed_val) if seed_val is not None else None
        simulate_offline = bool(
            body.get("simulateOffline") if "simulateOffline" in body else body.get("simulate_offline", False)
        )
        tier = str(body.get("tier") or "pbr20").strip()
        if simulate_offline:
            try:
                kit = await asyncio.to_thread(world_kit.reroll_world_component, WORLD_KITS_ROOT, kid, cid, seed=seed_arg)
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            except FileNotFoundError as exc:
                raise web.HTTPNotFound(text=str(exc)) from exc
            await state.broadcast("world_kits_list", await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT))
            return web.json_response({"ok": True, "world_kit": kit, "queue_status": "complete", "job_id": None})

        try:
            existing = await asyncio.to_thread(world_kit.get_world_kit, WORLD_KITS_ROOT, kid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if existing is None:
            raise web.HTTPNotFound(text=f"Unknown world kit: {kid}")
        comp = next((c for c in existing.get("components", []) if c.get("id") == cid), None)
        if comp is None:
            raise web.HTTPBadRequest(text=f"Unknown component ID: {cid!r}")

        new_seed = seed_arg if seed_arg is not None else (int(comp.get("seed") or 12101) + 97)
        comp["seed"] = new_seed
        comp["status"] = "queued"
        comp["review_state"] = "pending"
        comp["approval_source"] = None
        existing["status"] = "queued"
        kit = await asyncio.to_thread(world_kit.save_world_kit_raw, WORLD_KITS_ROOT, existing)

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id, job_dir = _unique_job_id(f"{ts}_world_reroll_{world_kit.sanitize_slug(kid)}")
        placeholder_manifest = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        placeholder_manifest.write_text(json.dumps({"worldKitId": kid, "only": [cid], "stills": []}, indent=2), encoding="utf-8")
        extra_args = [
            kid,
            "--only", cid,
            "--seed", str(new_seed),
            "--tier", tier if tier in {"pbr20", "lightning8"} else "pbr20",
            "--job-id", job_id,
            "--summary-out", str(summary_path),
        ]
        q_res = await state.enqueue_batch_job(
            job_id=job_id,
            kind="world_kit",
            items_total=1,
            manifest_path=placeholder_manifest,
            summary_path=summary_path,
            extra_args=extra_args,
            project_id=kit.get("project_id"),
        )
        await state.broadcast("world_kits_list", await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT))
        return web.json_response({"ok": True, "world_kit": kit, "job_id": job_id, **q_res})

    @routes.post("/api/world_kits/{kit_id}/export")
    async def api_export_world_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower()
        approved_only = bool(body.get("approvedOnly") if "approvedOnly" in body else body.get("approved_only", False))
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        try:
            res = await asyncio.to_thread(
                world_kit_exporters.export_world_kit_pack,
                WORLD_KITS_ROOT,
                PACKS_ROOT,
                kid,
                target_engine=target_engine,
                approved_only=approved_only,
                godot_res_root=godot_res_root,
                pack_name=pack_name,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/vfx_kits")
    async def api_list_vfx_kits(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        kits = await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT, pid)
        return web.json_response({"vfx_kits": kits})

    @routes.post("/api/vfx_kits/suggest")
    async def api_suggest_vfx_kit(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        brief = str(body.get("brief") or body.get("description") or "").strip()
        suggestion = await asyncio.to_thread(vfx_kit.suggest_vfx_from_brief, brief)
        return web.json_response({"ok": True, "suggestion": suggestion})

    @routes.post("/api/vfx_kits/generate")
    async def api_generate_vfx_kit(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        name = str(body.get("name") or "").strip()
        raw_kid = body.get("kitId") or body.get("kit_id")
        description = str(body.get("description") or "").strip()
        effect_type = str(body.get("effectType") if "effectType" in body else body.get("effect_type", "burst")).strip().lower()
        blend_mode = str(body.get("blendMode") if "blendMode" in body else body.get("blend_mode", "additive")).strip().lower()
        generation_mode = str(body.get("generationMode") if "generationMode" in body else body.get("generation_mode", "auto")).strip().lower()
        frame_count = _parse_int_arg(body.get("frameCount") if "frameCount" in body else body.get("frame_count"), 8, "frame_count")
        frame_size = _parse_int_arg(body.get("frameSize") if "frameSize" in body else body.get("frame_size"), 256, "frame_size")
        fps = _parse_int_arg(body.get("fps"), 16, "fps")
        loop = bool(body.get("loop", False))
        pixel_crisp = bool(body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp", False))
        atlas_layout = str(body.get("atlasLayout") or body.get("atlas_layout") or "strip").strip().lower()
        primary_color = str(body.get("primaryColor") if "primaryColor" in body else body.get("primary_color", "#38BDF8")).strip()
        secondary_color = str(body.get("secondaryColor") if "secondaryColor" in body else body.get("secondary_color", "#FDE68A")).strip()
        prompt = str(body.get("prompt") or "").strip()
        generate_gpu = bool(body.get("generateGpu") if "generateGpu" in body else body.get("generate_gpu", True))
        tier = str(body.get("tier") or "pbr20").strip()
        seed = _parse_int_arg(body.get("seed"), 13101, "seed")

        explicit_primary = bool(str(body.get("primaryColor") or body.get("primary_color") or "").strip())
        explicit_secondary = bool(str(body.get("secondaryColor") or body.get("secondary_color") or "").strip())
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        if project_id:
            proj_obj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, project_id)
            primary_color, secondary_color = style_guide.apply_project_vfx_defaults(
                proj_obj,
                primary_color,
                secondary_color,
                explicit_primary=explicit_primary,
                explicit_secondary=explicit_secondary,
            )
        try:
            kit = await asyncio.to_thread(
                vfx_kit.create_vfx_kit,
                VFX_KITS_ROOT,
                name=name,
                kit_id=str(raw_kid).strip() if raw_kid is not None and str(raw_kid).strip() else None,
                description=description,
                project_id=project_id,
                effect_type=effect_type,
                blend_mode=blend_mode,
                generation_mode=generation_mode,
                frame_count=frame_count,
                frame_size=frame_size,
                fps=fps,
                loop=loop,
                pixel_crisp=pixel_crisp,
                atlas_layout=atlas_layout,
                primary_color=primary_color,
                secondary_color=secondary_color,
                prompt=prompt,
                generate_gpu=generate_gpu,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

        if project_id:
            await asyncio.to_thread(projects.attach_vfx_kit_to_project, PROJECTS_ROOT, project_id, kit["id"])

        qinfo: dict[str, Any] = {"queue_status": "complete", "job_id": None}
        if generate_gpu and kit.get("status") == "queued":
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            job_id, job_dir = _unique_job_id(f"{ts}_vfx_{vfx_kit.sanitize_slug(kit['id'])}")
            placeholder_manifest = job_dir / "manifest.json"
            summary_path = job_dir / "batch_summary.json"
            placeholder_manifest.write_text(json.dumps({"vfxKitId": kit["id"], "stills": []}, indent=2), encoding="utf-8")
            q_res = await state.enqueue_batch_job(
                job_id=job_id,
                kind="vfx_kit",
                items_total=1,
                manifest_path=placeholder_manifest,
                summary_path=summary_path,
                extra_args=[
                    kit["id"],
                    "--seed", str(seed),
                    "--tier", tier if tier in {"pbr20", "lightning8"} else "pbr20",
                    "--generation-mode", str(kit.get("generation_mode") or "gpu_video"),
                    "--job-id", job_id,
                    "--summary-out", str(summary_path),
                ],
                project_id=project_id,
            )
            qinfo = {"job_id": job_id, **q_res}

        await state.broadcast("vfx_kits_list", await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT))
        if project_id:
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        return web.json_response({"ok": True, "vfx_kit": kit, **qinfo})

    @routes.post("/api/vfx_kits/generate_batch")
    async def api_generate_vfx_kit_batch(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_kits = body.get("kits") or body.get("items")
        if not isinstance(raw_kits, list) or not raw_kits:
            raise web.HTTPBadRequest(text="Provide a non-empty kits list")
        if len(raw_kits) > 16:
            raise web.HTTPBadRequest(text=f"VFX batch exceeds limit ({len(raw_kits)} > 16)")

        shared_proj_raw = body.get("projectId") or body.get("project_id")
        shared_tier = str(body.get("tier") or "pbr20").strip()
        shared_gmode = str(body.get("generationMode") if "generationMode" in body else body.get("generation_mode", "auto")).strip().lower()
        created_kits: list[dict[str, Any]] = []
        specs: list[dict[str, Any]] = []
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        batch_job_id, batch_job_dir = _unique_job_id(f"{ts}_vfx_batch")
        batch_spec_path = batch_job_dir / "vfx_batch_spec.json"
        batch_summary_path = batch_job_dir / "batch_summary.json"
        attached_projects: set[str] = set()

        for idx, kbody in enumerate(raw_kits, start=1):
            if not isinstance(kbody, dict):
                raise web.HTTPBadRequest(text=f"VFX kit spec {idx} must be a JSON object")
            kname = str(kbody.get("name") or "").strip()
            raw_kid = kbody.get("kitId") or kbody.get("kit_id")
            kdesc = str(kbody.get("description") or "").strip()
            effect_type = str(kbody.get("effectType") if "effectType" in kbody else kbody.get("effect_type", "burst")).strip().lower()
            blend_mode = str(kbody.get("blendMode") if "blendMode" in kbody else kbody.get("blend_mode", "additive")).strip().lower()
            gmode = str(kbody.get("generationMode") if "generationMode" in kbody else kbody.get("generation_mode", shared_gmode)).strip().lower()
            frame_count = _parse_int_arg(kbody.get("frameCount") if "frameCount" in kbody else kbody.get("frame_count"), 8, "frame_count")
            frame_size = _parse_int_arg(kbody.get("frameSize") if "frameSize" in kbody else kbody.get("frame_size"), 256, "frame_size")
            fps = _parse_int_arg(kbody.get("fps"), 16, "fps")
            loop = bool(kbody.get("loop", False))
            pixel_crisp = bool(kbody.get("pixelCrisp") if "pixelCrisp" in kbody else kbody.get("pixel_crisp", False))
            atlas_layout = str(kbody.get("atlasLayout") or kbody.get("atlas_layout") or "strip").strip().lower()
            primary_color = str(kbody.get("primaryColor") if "primaryColor" in kbody else kbody.get("primary_color", "#38BDF8")).strip()
            secondary_color = str(kbody.get("secondaryColor") if "secondaryColor" in kbody else kbody.get("secondary_color", "#FDE68A")).strip()
            kprompt = str(kbody.get("prompt") or "").strip()
            ktier = str(kbody.get("tier") or shared_tier).strip()
            kseed = _parse_int_arg(kbody.get("seed"), 13100 + idx, "seed")
            proj_id = await asyncio.to_thread(
                _validate_optional_project_sync,
                kbody.get("projectId") or kbody.get("project_id") or shared_proj_raw,
            )
            if proj_id:
                proj_obj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, proj_id)
                primary_color, secondary_color = style_guide.apply_project_vfx_defaults(
                    proj_obj,
                    primary_color,
                    secondary_color,
                    explicit_primary=bool(str(kbody.get("primaryColor") or kbody.get("primary_color") or "").strip()),
                    explicit_secondary=bool(str(kbody.get("secondaryColor") or kbody.get("secondary_color") or "").strip()),
                )
            try:
                kit = await asyncio.to_thread(
                    vfx_kit.create_vfx_kit,
                    VFX_KITS_ROOT,
                    name=kname,
                    kit_id=str(raw_kid).strip() if raw_kid is not None and str(raw_kid).strip() else None,
                    description=kdesc,
                    project_id=proj_id,
                    effect_type=effect_type,
                    blend_mode=blend_mode,
                    generation_mode=gmode,
                    frame_count=frame_count,
                    frame_size=frame_size,
                    fps=fps,
                    loop=loop,
                    pixel_crisp=pixel_crisp,
                    atlas_layout=atlas_layout,
                    primary_color=primary_color,
                    secondary_color=secondary_color,
                    prompt=kprompt,
                    generate_gpu=True,
                )
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            except FileExistsError as exc:
                raise web.HTTPConflict(text=str(exc)) from exc
            if proj_id:
                await asyncio.to_thread(projects.attach_vfx_kit_to_project, PROJECTS_ROOT, proj_id, kit["id"])
                attached_projects.add(proj_id)
            created_kits.append(kit)
            item_jid, item_jdir = _unique_job_id(f"{ts}_vfx_{vfx_kit.sanitize_slug(kit['id'])}")
            specs.append({
                "kit_id": kit["id"],
                "seed": kseed,
                "tier": ktier if ktier in {"pbr20", "lightning8"} else "pbr20",
                "generation_mode": str(kit.get("generation_mode") or gmode or "auto"),
                "job_id": item_jid,
                "summary_out": str(item_jdir / "batch_summary.json"),
            })

        batch_spec_path.write_text(json.dumps({"kits": specs}, indent=2), encoding="utf-8")
        q_res = await state.enqueue_batch_job(
            job_id=batch_job_id,
            kind="vfx_kit_batch",
            items_total=len(specs),
            manifest_path=batch_spec_path,
            summary_path=batch_summary_path,
            extra_args=["--batch-spec", str(batch_spec_path), "--batch-size", str(min(4, len(specs)))],
            project_id=(
                sorted(attached_projects)[0]
                if len(attached_projects) == 1
                else (str(shared_proj_raw or "").strip() or None)
            ),
        )
        await state.broadcast("vfx_kits_list", await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT))
        if attached_projects:
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        return web.json_response({"ok": True, "job_id": batch_job_id, "items": len(created_kits), "vfx_kits": created_kits, **q_res})

    @routes.get("/api/vfx_kits/{kit_id}")
    async def api_get_vfx_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        try:
            kit = await asyncio.to_thread(vfx_kit.get_vfx_kit, VFX_KITS_ROOT, kid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if kit is None:
            raise web.HTTPNotFound(text=f"VFX kit not found: {kid}")
        return web.json_response({"ok": True, "vfx_kit": kit})

    @routes.get("/api/vfx_kits/{kit_id}/assets/{relpath:.+}")
    async def api_serve_vfx_kit_asset(req: web.Request) -> web.FileResponse:
        kid = req.match_info["kit_id"]
        relpath = req.match_info["relpath"]
        try:
            fpath = vfx_kit.safe_vfx_asset_path(VFX_KITS_ROOT, kid, relpath)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not fpath.is_file():
            raise web.HTTPNotFound(text="VFX kit asset not found")
        return _asset_file_response(req, fpath)

    async def _apply_vfx_review(req: web.Request, updater: Any, *, is_recommendation: bool) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        st = str(body.get("state") or "").strip().lower()
        note = str(body.get("note") or "").strip()
        updated_by, approval_source = _resolve_review_actor(req, is_recommendation=is_recommendation)
        def _do_vfx_rev() -> dict[str, Any]:
            with resource_locks.resource_lock(f"vfx_kit:{kid}"):
                return updater(
                    VFX_KITS_ROOT,
                    kid,
                    state=st,
                    note=note,
                    updated_by=updated_by,
                )
        try:
            kit = await asyncio.to_thread(_do_vfx_rev)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("vfx_kits_list", await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT))
        return web.json_response({
            "ok": True,
            "approval_source": approval_source,
            "human_session_verified": approval_source == "human",
            "vfx_kit": kit,
        })

    @routes.post("/api/vfx_kits/{kit_id}/review")
    async def api_review_vfx_kit(req: web.Request) -> web.Response:
        return await _apply_vfx_review(req, vfx_kit.update_vfx_kit_review, is_recommendation=False)

    @routes.post("/api/vfx_kits/{kit_id}/recommend")
    async def api_recommend_vfx_kit(req: web.Request) -> web.Response:
        return await _apply_vfx_review(req, vfx_kit.update_vfx_kit_recommendation, is_recommendation=True)

    @routes.post("/api/vfx_kits/{kit_id}/export")
    async def api_export_vfx_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower()
        approved_only = bool(body.get("approvedOnly") if "approvedOnly" in body else body.get("approved_only", False))
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        try:
            res = await asyncio.to_thread(
                vfx_kit_exporters.export_vfx_kit_pack,
                VFX_KITS_ROOT,
                PACKS_ROOT,
                kid,
                target_engine=target_engine,
                approved_only=approved_only,
                godot_res_root=godot_res_root,
                pack_name=pack_name,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/audio/status")
    async def api_audio_status(_req: web.Request) -> web.Response:
        if state.http:
            try:
                async with state.http.get(
                    f"{AUDIO_SERVICE_URL}/status",
                    timeout=aiohttp.ClientTimeout(total=2.5),
                ) as resp:
                    if resp.status < 400:
                        data = await resp.json()
                        if isinstance(data, dict):
                            data["reachable"] = True
                            return web.json_response(data)
            except Exception:
                pass
        fallback = {
            "ok": True,
            "reachable": False,
            "service": "studio-audio",
            "audio_service_url": AUDIO_SERVICE_URL,
            "loaded_model": None,
            "engines": {
                "stable_audio_open_small": {"category": "sfx", "license_tier": "commercial_indie", "installed": False},
                "tangoflux": {"category": "sfx", "license_tier": "non_commercial_research", "installed": False},
                "procedural_synth": {"category": "sfx", "license_tier": "cc0_procedural", "installed": True},
                "qwen3_tts_voicedesign": {"category": "vo", "license_tier": "apache_2_0", "installed": False},
                "qwen3_tts_clone": {"category": "vo", "license_tier": "apache_2_0", "installed": False},
                "qwen3_tts_custom": {"category": "vo", "license_tier": "apache_2_0", "installed": False},
                "chatterbox": {"category": "vo", "license_tier": "mit", "installed": False},
                "chatterbox_turbo": {"category": "vo", "license_tier": "mit", "installed": False},
                "procedural_vo": {"category": "vo", "license_tier": "cc0_procedural", "installed": True},
                "ace_step_1_5": {"category": "music", "license_tier": "mit", "installed": False},
                "procedural_music": {"category": "music", "license_tier": "cc0_procedural", "installed": True},
            },
        }
        if laptop_models.active():
            fallback["engines"] = {key: value for key, value in fallback["engines"].items()
                                   if key in laptop_models.LITE_AUDIO_CATALOG}
            fallback["engines"].update({
                "qwen3_tts_lite": {"category": "vo", "license_tier": "apache_2_0", "installed": False},
                "ace_step_lite": {"category": "music", "license_tier": "mit", "installed": False},
            })
        return web.json_response(fallback)

    @routes.get("/api/audio_kits")
    async def api_list_audio_kits(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        kits = await asyncio.to_thread(audio_kit.list_audio_kits, AUDIO_KITS_ROOT, pid)
        return web.json_response({"audio_kits": kits})

    @routes.get("/api/audio_kits/{kit_id}")
    async def api_get_audio_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        try:
            kit = await asyncio.to_thread(audio_kit.get_audio_kit, AUDIO_KITS_ROOT, kid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if kit is None:
            raise web.HTTPNotFound(text=f"Audio kit not found: {kid}")
        return web.json_response({"ok": True, "audio_kit": kit})

    @routes.get("/api/audio_kits/{kit_id}/assets/{relpath:.+}")
    async def api_serve_audio_kit_asset(req: web.Request) -> web.FileResponse:
        kid = req.match_info["kit_id"]
        relpath = req.match_info["relpath"]
        try:
            fpath = audio_kit.safe_audio_asset_path(AUDIO_KITS_ROOT, kid, relpath)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        norm_rel = relpath.replace("\\", "/").lstrip("/")
        if norm_rel.startswith("_raw/") or "/_raw/" in norm_rel:
            raise web.HTTPForbidden(text="Raw audio scratch files cannot be served via asset route")
        if fpath.suffix.lower() not in {".wav", ".ogg"}:
            raise web.HTTPForbidden(text="Only .wav and .ogg audio assets may be served")
        if not fpath.is_file():
            raise web.HTTPNotFound(text="Audio kit asset not found")
        return _asset_file_response(req, fpath)

    async def _enqueue_audio_kit_generation(
        body: dict[str, Any],
        *,
        is_batch: bool,
        forced_category: str | None = None,
    ) -> web.Response:
        name = str(body.get("name") or "").strip()
        if not name:
            raise web.HTTPBadRequest(text="Provide a non-empty name")
        raw_kid = body.get("kitId") or body.get("kit_id")
        category = str(forced_category or body.get("category") or "sfx").strip().lower()
        default_eng = (
            "qwen3_tts_voicedesign"
            if category == "vo"
            else ("ace_step_1_5" if category in ("music", "ambient") else "stable_audio_open_small")
        )
        procedural = "procedural_vo" if category == "vo" else (
            "procedural_music" if category in {"music", "ambient"} else "procedural_synth")
        if laptop_models.active():
            default_eng = procedural
        engine = str(body.get("engine") or default_eng).strip().lower()
        variants = _parse_int_arg(body.get("variants"), 1 if category == "music" else 3, "variants")
        dsp_preset = str(body.get("dspPreset") or body.get("dsp_preset") or "none").strip().lower()
        loop = bool(body.get("loop", category in ("music", "ambient")))
        seed = _parse_int_arg(body.get("seed"), 4201, "seed")
        steps = _parse_int_arg(body.get("steps"), 25, "steps")
        try:
            cfg_scale = float(body.get("cfgScale") if "cfgScale" in body else body.get("cfg_scale", 5.0))
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text="cfg_scale must be numeric") from exc
        try:
            default_dur = 16.0 if category == "music" else 1.8
            duration_s = float(body.get("durationS") if "durationS" in body else body.get("duration_s", default_dur))
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text="duration_s must be numeric") from exc
        negative_prompt = str(body.get("negativePrompt") or body.get("negative_prompt") or "").strip()
        generate_gpu = bool(body.get("generateGpu") if "generateGpu" in body else body.get("generate_gpu", True))
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )

        # Optional VO parameters
        voice_id = str(body.get("voiceId") or body.get("voice_id") or "").strip()
        voice_obj = None
        if voice_id:
            voice_obj = await asyncio.to_thread(voice_identity.get_voice_identity, VOICE_IDENTITIES_ROOT, voice_id)
            if voice_obj is None:
                raise web.HTTPNotFound(text=f"Voice identity not found: {voice_id}")
            if not body.get("engine"):
                engine = str(voice_obj.get("engine") or engine)
            if not body.get("dspPreset") and not body.get("dsp_preset") and voice_obj.get("default_dsp_preset"):
                dsp_preset = str(voice_obj["default_dsp_preset"])
        if laptop_models.active():
            if engine not in laptop_models.LITE_AUDIO_ENGINES[procedural]:
                raise web.HTTPBadRequest(text=f"Audio engine {engine} is unavailable in laptop-6gb")
        native_audio = engine in {"qwen3_tts_lite", "ace_step_lite"}
        if native_audio:
            generate_gpu = False
        voice_description = str(body.get("voiceDescription") or body.get("voice_description") or (voice_obj or {}).get("voice_description") or "").strip()
        speaker_preset = str(body.get("speakerPreset") or body.get("speaker_preset") or (voice_obj or {}).get("speaker_preset") or "Ryan").strip()
        language = str(body.get("language") or (voice_obj or {}).get("language") or "English").strip()
        emotion = str(body.get("emotion") or (voice_obj or {}).get("default_emotion") or "neutral").strip().lower()
        delivery_style = str(body.get("deliveryStyle") or body.get("delivery_style") or (voice_obj or {}).get("default_delivery_style") or "").strip()
        exaggeration = float(body.get("exaggeration") if "exaggeration" in body else (voice_obj or {}).get("default_exaggeration", 0.5))
        cfg_weight = float(body.get("cfgWeight") if "cfgWeight" in body else (body.get("cfg_weight") if "cfg_weight" in body else (voice_obj or {}).get("default_cfg_weight", 0.5)))

        # Optional Music parameters
        bpm = _parse_int_arg(body.get("bpm"), 120, "bpm")
        musical_key = str(body.get("musicalKey") or body.get("musical_key") or "C minor").strip()
        instrumental = bool(body.get("instrumental", True))
        lyrics = str(body.get("lyrics") or "").strip()
        loop_crossfade_s = float(body.get("loopCrossfadeS") if "loopCrossfadeS" in body else body.get("loop_crossfade_s", 0.8))

        cues_arg: list[dict[str, Any]] | None = None
        prompt = str(body.get("text") or body.get("prompt") or "").strip()
        if is_batch:
            raw_cues = body.get("cues") or body.get("lines")
            if not isinstance(raw_cues, list) or not raw_cues:
                raise web.HTTPBadRequest(text="Provide a non-empty cues or lines array")
            if len(raw_cues) > 32:
                raise web.HTTPBadRequest(text=f"Audio batch exceeds limit ({len(raw_cues)} > 32)")
            cues_arg = []
            for idx, c in enumerate(raw_cues, start=1):
                if not isinstance(c, dict):
                    raise web.HTTPBadRequest(text=f"Cue #{idx} must be an object")
                c_text = str(c.get("text") or c.get("prompt") or "").strip()
                c_entry: dict[str, Any] = {
                    "name": str(c.get("name") or f"cue_{idx}").strip(),
                    "prompt": c_text,
                }
                if c.get("text"):
                    c_entry["text"] = str(c["text"]).strip()
                if "durationS" in c or "duration_s" in c:
                    c_entry["duration_s"] = float(c.get("durationS") if "durationS" in c else c["duration_s"])
                if c.get("dspPreset") or c.get("dsp_preset"):
                    c_entry["dsp_preset"] = str(c.get("dspPreset") or c.get("dsp_preset")).strip().lower()
                if "loop" in c:
                    c_entry["loop"] = bool(c["loop"])
                for k_in, k_out in (
                    ("voiceId", "voice_id"), ("voice_id", "voice_id"),
                    ("emotion", "emotion"),
                    ("deliveryStyle", "delivery_style"), ("delivery_style", "delivery_style"),
                    ("exaggeration", "exaggeration"),
                    ("cfgWeight", "cfg_weight"), ("cfg_weight", "cfg_weight"),
                ):
                    if k_in in c and c[k_in] is not None:
                        c_entry[k_out] = c[k_in]
                cues_arg.append(c_entry)
        elif not prompt:
            raise web.HTTPBadRequest(text="Provide a non-empty prompt or text")

        try:
            kit = await asyncio.to_thread(
                audio_kit.create_audio_kit,
                AUDIO_KITS_ROOT,
                name=name,
                prompt=prompt,
                kit_id=str(raw_kid).strip() if raw_kid is not None and str(raw_kid).strip() else None,
                category=category,
                engine=engine,
                duration_s=duration_s,
                variants=variants,
                dsp_preset=dsp_preset,
                loop=loop,
                seed=seed,
                steps=steps,
                cfg_scale=cfg_scale,
                negative_prompt=negative_prompt,
                project_id=project_id,
                cues=cues_arg,
                generate_gpu=generate_gpu,
                voice_id=voice_id,
                voice_description=voice_description,
                speaker_preset=speaker_preset,
                language=language,
                emotion=emotion,
                delivery_style=delivery_style,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                bpm=bpm,
                musical_key=musical_key,
                instrumental=instrumental,
                lyrics=lyrics,
                loop_crossfade_s=loop_crossfade_s,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

        extra_args = [
            kit["id"],
            "--audio-kits-root", str(AUDIO_KITS_ROOT),
            "--voice-identities-root", str(VOICE_IDENTITIES_ROOT),
            "--audio-url", AUDIO_SERVICE_URL,
            "--comfy-url", COMFYUI_URL,
        ]
        if not native_audio and (not generate_gpu or engine in {"procedural_synth", "procedural_vo", "procedural_music"}):
            extra_args.append("--offline")

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id, job_dir = _unique_job_id(f"{ts}_audio_{audio_kit.sanitize_slug(kit['id'])}")
        manifest_path = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        manifest_path.write_text(json.dumps({"audioKitId": kit["id"], "stills": []}, indent=2), encoding="utf-8")
        q_res = await state.enqueue_batch_job(
            job_id=job_id,
            kind="audio_kit",
            items_total=max(1, len(kit.get("cues") or [])),
            manifest_path=manifest_path,
            summary_path=summary_path,
            extra_args=extra_args,
            project_id=project_id or kit.get("project_id"),
        )
        await state.broadcast("audio_kits_list", await asyncio.to_thread(audio_kit.list_audio_kits, AUDIO_KITS_ROOT))
        return web.json_response({"ok": True, "audio_kit": kit, "job_id": job_id, **q_res})

    @routes.post("/api/audio_kits/generate_sfx")
    async def api_generate_audio_sfx(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        return await _enqueue_audio_kit_generation(body, is_batch=False, forced_category="sfx")

    @routes.post("/api/audio_kits/generate_sfx_batch")
    async def api_generate_audio_sfx_batch(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        return await _enqueue_audio_kit_generation(body, is_batch=True, forced_category="sfx")

    @routes.post("/api/audio_kits/generate_vo")
    async def api_generate_audio_vo(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        is_batch = isinstance(body.get("lines") or body.get("cues"), list)
        return await _enqueue_audio_kit_generation(body, is_batch=is_batch, forced_category="vo")

    @routes.post("/api/audio_kits/generate_music")
    async def api_generate_audio_music(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        return await _enqueue_audio_kit_generation(body, is_batch=False, forced_category="music")

    @routes.get("/api/voice_identities")
    async def api_list_voice_identities(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        voices = await asyncio.to_thread(voice_identity.list_voice_identities, VOICE_IDENTITIES_ROOT, pid)
        return web.json_response({"voice_identities": voices})

    @routes.post("/api/voice_identities")
    async def api_save_voice_identity(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        name = str(body.get("name") or "").strip()
        vid = body.get("voiceId") or body.get("voice_id")
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        try:
            voice = await asyncio.to_thread(
                voice_identity.save_voice_identity,
                VOICE_IDENTITIES_ROOT,
                name=name,
                voice_id=str(vid).strip() if vid is not None and str(vid).strip() else None,
                character_id=str(body.get("characterId") or body.get("character_id") or "").strip(),
                project_id=project_id,
                engine=str(body.get("engine") or "qwen3_tts_voicedesign").strip().lower(),
                voice_description=str(body.get("voiceDescription") or body.get("voice_description") or "").strip(),
                speaker_preset=str(body.get("speakerPreset") or body.get("speaker_preset") or "Ryan").strip(),
                language=str(body.get("language") or "English").strip(),
                default_emotion=str(body.get("defaultEmotion") or body.get("default_emotion") or "neutral").strip().lower(),
                default_delivery_style=str(body.get("defaultDeliveryStyle") or body.get("default_delivery_style") or "").strip(),
                default_exaggeration=float(body.get("defaultExaggeration") if "defaultExaggeration" in body else body.get("default_exaggeration", 0.5)),
                default_cfg_weight=float(body.get("defaultCfgWeight") if "defaultCfgWeight" in body else body.get("default_cfg_weight", 0.5)),
                default_dsp_preset=str(body.get("defaultDspPreset") or body.get("default_dsp_preset") or "none").strip().lower(),
                reference_text=str(body.get("referenceText") or body.get("reference_text") or "").strip(),
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        await state.broadcast("voice_identities_list", await asyncio.to_thread(voice_identity.list_voice_identities, VOICE_IDENTITIES_ROOT))
        return web.json_response({"ok": True, "voice_identity": voice})

    @routes.get("/api/voice_identities/{voice_id}")
    async def api_get_voice_identity(req: web.Request) -> web.Response:
        vid = req.match_info["voice_id"]
        try:
            voice = await asyncio.to_thread(voice_identity.get_voice_identity, VOICE_IDENTITIES_ROOT, vid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if voice is None:
            raise web.HTTPNotFound(text=f"Voice identity not found: {vid}")
        return web.json_response({"ok": True, "voice_identity": voice})

    @routes.delete("/api/voice_identities/{voice_id}")
    async def api_delete_voice_identity(req: web.Request) -> web.Response:
        vid = req.match_info["voice_id"]
        try:
            deleted = await asyncio.to_thread(voice_identity.delete_voice_identity, VOICE_IDENTITIES_ROOT, vid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not deleted:
            raise web.HTTPNotFound(text=f"Voice identity not found: {vid}")
        await state.broadcast("voice_identities_list", await asyncio.to_thread(voice_identity.list_voice_identities, VOICE_IDENTITIES_ROOT))
        return web.json_response({"ok": True})

    @routes.post("/api/voice_identities/{voice_id}/lock_take")
    async def api_lock_voice_anchor(req: web.Request) -> web.Response:
        vid = req.match_info["voice_id"]
        body = await _read_json_dict(req)
        kid = str(body.get("kitId") or body.get("kit_id") or "").strip()
        tid = str(body.get("takeId") or body.get("take_id") or "").strip()
        ref_text = str(body.get("referenceText") or body.get("reference_text") or "").strip()
        if not kid or not tid:
            raise web.HTTPBadRequest(text="kit_id and take_id are required")
        kit = await asyncio.to_thread(audio_kit.get_audio_kit, AUDIO_KITS_ROOT, kid)
        if kit is None:
            raise web.HTTPNotFound(text=f"Audio kit not found: {kid}")
        take = next((t for t in (kit.get("takes") or []) if str(t.get("take_id") or "") == tid), None)
        if take is None:
            raise web.HTTPNotFound(text=f"Take not found: {tid}")
        wav_rel = str(take.get("wav_rel") or "")
        wav_path = audio_kit.safe_audio_asset_path(AUDIO_KITS_ROOT, kid, wav_rel)
        if not ref_text:
            ref_text = str(take.get("text") or take.get("prompt") or "").strip()
        try:
            voice = await asyncio.to_thread(
                voice_identity.lock_take_as_voice_anchor,
                VOICE_IDENTITIES_ROOT,
                vid,
                wav_path,
                reference_text=ref_text,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("voice_identities_list", await asyncio.to_thread(voice_identity.list_voice_identities, VOICE_IDENTITIES_ROOT))
        return web.json_response({"ok": True, "voice_identity": voice})

    @routes.get("/api/timeline")
    async def api_get_timeline(req: web.Request) -> web.Response:
        target = {
            "target_type": req.query.get("target_type") or req.query.get("targetType") or "",
            "source_id": req.query.get("source_id") or req.query.get("sourceId") or "",
            "item_id": req.query.get("item_id") or req.query.get("itemId") or "",
        }
        try:
            tl = await asyncio.to_thread(animation_timeline.get_timeline, _workbench_roots(), target)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response({"ok": True, "timeline": tl})

    @routes.post("/api/timeline")
    async def api_save_timeline(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target")
        if not isinstance(target, dict):
            raise web.HTTPBadRequest(text="target object is required")
        try:
            tl = await asyncio.to_thread(animation_timeline.save_timeline, _workbench_roots(), target, body)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response({"ok": True, "timeline": tl})

    @routes.post("/api/timeline/export")
    async def api_export_timeline(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target")
        if not isinstance(target, dict):
            raise web.HTTPBadRequest(text="target object is required")
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        allow_nc = bool(body.get("allowNonCommercial") if "allowNonCommercial" in body else body.get("allow_non_commercial", False))
        try:
            res = await asyncio.to_thread(
                animation_timeline.export_godot4_timeline_pack,
                _workbench_roots(),
                target,
                AUDIO_KITS_ROOT,
                PACKS_ROOT,
                pack_name=pack_name,
                godot_res_root=godot_res_root,
                allow_non_commercial=allow_nc,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/audio_kits/{kit_id}/review")
    async def api_review_audio_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        take_id = str(body.get("takeId") or body.get("take_id") or "").strip()
        review_state = str(body.get("reviewState") or body.get("review_state") or body.get("state") or "").strip().lower()
        note = str(body.get("note") or "").strip()
        try:
            kit = await asyncio.to_thread(
                audio_kit.set_take_review,
                AUDIO_KITS_ROOT,
                kid,
                take_id,
                review_state,
                note=note,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("audio_kits_list", await asyncio.to_thread(audio_kit.list_audio_kits, AUDIO_KITS_ROOT))
        return web.json_response({"ok": True, "audio_kit": kit})

    @routes.post("/api/audio_kits/{kit_id}/export")
    async def api_export_audio_kit(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower()
        approved_only = bool(body.get("approvedOnly") if "approvedOnly" in body else body.get("approved_only", False))
        include_wav = bool(body.get("includeWav") if "includeWav" in body else body.get("include_wav", True))
        include_ogg = bool(body.get("includeOgg") if "includeOgg" in body else body.get("include_ogg", True))
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        allow_nc = bool(body.get("allowNonCommercial") if "allowNonCommercial" in body else body.get("allow_non_commercial", False))
        try:
            res = await asyncio.to_thread(
                audio_exporters.export_audio_kit_pack,
                AUDIO_KITS_ROOT,
                PACKS_ROOT,
                kid,
                target_engine=target_engine,
                include_wav=include_wav,
                include_ogg=include_ogg,
                approved_only=approved_only,
                godot_res_root=godot_res_root,
                pack_name=pack_name,
                allow_non_commercial=allow_nc,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/pose/render_preview")
    async def api_render_pose_preview(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_joints = body.get("joints") if "joints" in body else body
        if not isinstance(raw_joints, dict) or not raw_joints:
            raise web.HTTPBadRequest(text="joints object is required")
        style = str(body.get("style") or "openpose").strip().lower()
        w = max(64, min(1024, int(body.get("width") or 256)))
        h = max(64, min(1024, int(body.get("height") or 256)))
        try:
            joints_512 = pose_control.normalize_custom_pose_joints(raw_joints)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc

        def _render() -> str:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_p = Path(tf.name)
            try:
                if style in ("depth", "depth_mannequin", "mannequin"):
                    pose_control.render_monochrome_depth_mannequin(
                        "custom_pose", tmp_p, width=w, height=h, bg_rgb=(0, 0, 0), joints_512=joints_512
                    )
                else:
                    pose_control.render_openpose_skeleton(
                        "custom_pose", tmp_p, width=w, height=h, joints_512=joints_512
                    )
                return base64.b64encode(tmp_p.read_bytes()).decode("ascii")
            finally:
                tmp_p.unlink(missing_ok=True)

        png_b64 = await asyncio.to_thread(_render)
        return web.json_response({
            "ok": True,
            "style": style,
            "width": w,
            "height": h,
            "png_b64": png_b64,
            "joints_512": {k: list(v) for k, v in joints_512.items()},
        })

    def _workbench_roots() -> dict[str, Path]:
        return _project_roots_map()

    def _workbench_qa_runner(jdir: Path) -> None:
        jid = jdir.name
        sc = _scan_job_assets_sync(jid)
        hero_ref = _resolve_hero_ref(jdir)
        asset_qa.run_job_qa_sync(jdir, sc["assets"], ref_hero_path=hero_ref, force=False)

    async def _broadcast_workbench_target(target: dict[str, Any]) -> None:
        ttype = str(target.get("target_type") or target.get("targetType") or "").strip()
        sid = str(target.get("source_id") or target.get("sourceId") or "").strip()
        if ttype in ("job_still", "job_animation") and sid:
            await state.broadcast("assets", await asyncio.to_thread(_scan_job_assets_sync, sid))
        elif ttype == "world_component":
            await state.broadcast("world_kits_list", await asyncio.to_thread(world_kit.list_world_kits, WORLD_KITS_ROOT))
        elif ttype == "vfx_kit":
            await state.broadcast("vfx_kits_list", await asyncio.to_thread(vfx_kit.list_vfx_kits, VFX_KITS_ROOT))
        elif ttype == "ui_component":
            await state.broadcast("ui_kits_list", await asyncio.to_thread(ui_kit.list_ui_kits, UI_KITS_ROOT))
        elif ttype in ("directional_direction", "directional_clip"):
            await state.broadcast("directional_kits_list", await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT))

    @routes.get("/api/workbench/inspect")
    async def api_workbench_inspect(req: web.Request) -> web.Response:
        target = {
            "target_type": req.query.get("target_type") or req.query.get("targetType") or "",
            "source_id": req.query.get("source_id") or req.query.get("sourceId") or "",
            "item_id": req.query.get("item_id") or req.query.get("itemId") or "",
        }
        frame_idx = _parse_int_arg(req.query.get("frame_index") or req.query.get("frameIndex"), 0, "frame_index")
        try:
            res = await asyncio.to_thread(refinement.inspect_target, _workbench_roots(), target, frame_index=frame_idx)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    def _merge_workbench_ops(body: dict[str, Any]) -> dict[str, Any]:
        ops = dict(body.get("ops")) if isinstance(body.get("ops"), dict) else {}
        for k, v in body.items():
            if (
                k not in (
                    "target",
                    "target_type",
                    "source_id",
                    "item_id",
                    "ops",
                    "frameIndex",
                    "frame_index",
                    "includeImage",
                    "include_image",
                    "compact",
                    "operationId",
                    "operation_id",
                )
                and k not in ops
            ):
                ops[k] = v
        return ops

    @routes.post("/api/workbench/preview")
    async def api_workbench_preview(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        ops = _merge_workbench_ops(body)
        frame_idx = _parse_int_arg(body.get("frameIndex") if "frameIndex" in body else body.get("frame_index"), 0, "frame_index")
        try:
            res = await asyncio.to_thread(refinement.preview_target, _workbench_roots(), target, ops, frame_index=frame_idx)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/workbench/apply")
    async def api_workbench_apply(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        ops = _merge_workbench_ops(body)
        compact = bool(body.get("compact", False))
        inc_img = (
            bool(body.get("includeImage") if "includeImage" in body else body.get("include_image"))
            if ("includeImage" in body or "include_image" in body)
            else (not compact)
        )
        op_id = str(body.get("operationId") or body.get("operation_id") or "").strip()
        def _do_apply() -> dict[str, Any]:
            with resource_locks.resource_lock(_workbench_lock_key(target)):
                return refinement.apply_target(
                    _workbench_roots(),
                    target,
                    ops,
                    qa_runner=_workbench_qa_runner,
                    include_images=inc_img,
                    operation_id=op_id,
                )
        try:
            res = await asyncio.to_thread(_do_apply)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await _broadcast_workbench_target(target)
        return web.json_response(res)

    @routes.post("/api/workbench/history")
    async def api_workbench_history(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        try:
            res = await asyncio.to_thread(version_history.list_versions, _workbench_roots(), target)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/workbench/undo")
    async def api_workbench_undo(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        compact = bool(body.get("compact", False))
        inc_img = (
            bool(body.get("includeImage") if "includeImage" in body else body.get("include_image"))
            if ("includeImage" in body or "include_image" in body)
            else (not compact)
        )
        def _do_undo() -> dict[str, Any]:
            with resource_locks.resource_lock(_workbench_lock_key(target)):
                return version_history.undo_target(
                    _workbench_roots(),
                    target,
                    qa_runner=_workbench_qa_runner,
                    include_images=inc_img,
                )
        try:
            res = await asyncio.to_thread(_do_undo)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await _broadcast_workbench_target(target)
        return web.json_response(res)

    @routes.post("/api/workbench/redo")
    async def api_workbench_redo(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        compact = bool(body.get("compact", False))
        inc_img = (
            bool(body.get("includeImage") if "includeImage" in body else body.get("include_image"))
            if ("includeImage" in body or "include_image" in body)
            else (not compact)
        )
        def _do_redo() -> dict[str, Any]:
            with resource_locks.resource_lock(_workbench_lock_key(target)):
                return version_history.redo_target(
                    _workbench_roots(),
                    target,
                    qa_runner=_workbench_qa_runner,
                    include_images=inc_img,
                )
        try:
            res = await asyncio.to_thread(_do_redo)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await _broadcast_workbench_target(target)
        return web.json_response(res)

    @routes.post("/api/workbench/restore_version")
    async def api_workbench_restore_version(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        vid = str(body.get("versionId") or body.get("version_id") or "").strip()
        if not vid:
            raise web.HTTPBadRequest(text="version_id is required")
        compact = bool(body.get("compact", False))
        inc_img = (
            bool(body.get("includeImage") if "includeImage" in body else body.get("include_image"))
            if ("includeImage" in body or "include_image" in body)
            else (not compact)
        )
        def _do_restore_ver() -> dict[str, Any]:
            with resource_locks.resource_lock(_workbench_lock_key(target)):
                return version_history.restore_version(
                    _workbench_roots(),
                    target,
                    vid,
                    qa_runner=_workbench_qa_runner,
                    include_images=inc_img,
                )
        try:
            res = await asyncio.to_thread(_do_restore_ver)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await _broadcast_workbench_target(target)
        return web.json_response(res)

    @routes.post("/api/workbench/revert")
    async def api_workbench_revert(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        def _do_revert() -> dict[str, Any]:
            with resource_locks.resource_lock(_workbench_lock_key(target)):
                roots = _workbench_roots()
                ctx = refinement._resolve_target_context(roots, target)
                has_hist = version_history.get_history_summary(ctx).get("total_versions", 0) > 0
                if has_hist:
                    version_history.ensure_initial_version(ctx)
                out = refinement.revert_target(roots, target, qa_runner=_workbench_qa_runner)
                if has_hist:
                    ctx_after = refinement._resolve_target_context(roots, target)
                    version_history.record_version(ctx_after, action="revert", label="Reverted to original")
                    out = refinement.inspect_target(roots, target)
                    out["reverted"] = True
                return out
        try:
            res = await asyncio.to_thread(_do_revert)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await _broadcast_workbench_target(target)
        return web.json_response(res)

    @routes.get("/api/workbench/palette")
    async def api_workbench_palette(req: web.Request) -> web.Response:
        target = {
            "target_type": req.query.get("target_type") or req.query.get("targetType") or "",
            "source_id": req.query.get("source_id") or req.query.get("sourceId") or "",
            "item_id": req.query.get("item_id") or req.query.get("itemId") or "",
        }
        fidx = _parse_int_arg(req.query.get("frame_index") or req.query.get("frameIndex"), 0, "frame_index")
        max_c = _parse_int_arg(req.query.get("max_colors") or req.query.get("maxColors"), 32, "max_colors")
        try:
            def _load_pal() -> dict[str, Any]:
                ctx = refinement._resolve_target_context(_workbench_roots(), target)
                im, _, _ = ai_inpaint._load_current_frame(ctx, fidx)
                return {"ok": True, "palette": pixel_editor.extract_palette(im, max_colors=max_c)}
            res = await asyncio.to_thread(_load_pal)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/workbench/pixel_edit")
    async def api_workbench_pixel_edit(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        preview_only = bool(body.get("previewOnly") if "previewOnly" in body else body.get("preview_only", False))
        compact = bool(body.get("compact", False))
        inc_img = (
            bool(body.get("includeImage") if "includeImage" in body else body.get("include_image"))
            if ("includeImage" in body or "include_image" in body)
            else (not compact)
        )
        op_id = str(body.get("operationId") or body.get("operation_id") or "").strip()
        clean_body = {
            k: v
            for k, v in body.items()
            if k not in ("includeImage", "include_image", "compact", "operationId", "operation_id")
        }
        def _do_pixel() -> dict[str, Any]:
            with resource_locks.resource_lock(_workbench_lock_key(target)):
                return pixel_editor.apply_pixel_edit_to_target(
                    _workbench_roots(),
                    target,
                    clean_body,
                    preview_only=preview_only,
                    qa_runner=_workbench_qa_runner,
                    include_images=inc_img,
                    operation_id=op_id,
                )
        try:
            res = await asyncio.to_thread(_do_pixel)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        if not preview_only:
            await _broadcast_workbench_target(target)
        return web.json_response(res)

    @routes.post("/api/workbench/outpaint/preview")
    async def api_workbench_outpaint_preview(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        simulate_offline = bool(body.get("simulateOffline") if "simulateOffline" in body else body.get("simulate_offline", False))
        wait_for_gpu_s = _parse_wait_for_gpu_s(body)
        try:
            async with _workbench_gpu_guard(
                "ai_outpaint_preview",
                requires_gpu=not simulate_offline,
                wait_for_gpu_s=wait_for_gpu_s,
            ):
                res = await asyncio.to_thread(
                    ai_outpaint_upscale.stage_ai_outpaint,
                    _workbench_roots(),
                    STAGED_EDITS_ROOT,
                    target,
                    expand_top=_parse_int_arg(body.get("expandTop") if "expandTop" in body else body.get("expand_top"), 0, "expand_top"),
                    expand_bottom=_parse_int_arg(body.get("expandBottom") if "expandBottom" in body else body.get("expand_bottom"), 0, "expand_bottom"),
                    expand_left=_parse_int_arg(body.get("expandLeft") if "expandLeft" in body else body.get("expand_left"), 0, "expand_left"),
                    expand_right=_parse_int_arg(body.get("expandRight") if "expandRight" in body else body.get("expand_right"), 0, "expand_right"),
                    prompt=str(body.get("prompt") or "").strip(),
                    negative_prompt=str(body.get("negativePrompt") if "negativePrompt" in body else body.get("negative_prompt", "")).strip(),
                    frame_index=_parse_int_arg(body.get("frameIndex") if "frameIndex" in body else body.get("frame_index"), 0, "frame_index"),
                    preserve_alpha_cutout=(
                        bool(body.get("preserveAlphaCutout") if "preserveAlphaCutout" in body else body.get("preserve_alpha_cutout"))
                        if ("preserveAlphaCutout" in body or "preserve_alpha_cutout" in body)
                        else None
                    ),
                    feather_px=_parse_int_arg(body.get("featherPx") if "featherPx" in body else body.get("feather_px"), 0, "feather_px"),
                    denoise=float(body.get("denoise") if body.get("denoise") is not None else 0.95),
                    tier=str(body.get("tier") or "fast8").strip().lower(),
                    seed=_parse_int_arg(body.get("seed"), 41101, "seed"),
                    comfy_url=COMFYUI_URL,
                    simulate_offline=simulate_offline,
                )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except RuntimeError as exc:
            raise web.HTTPInternalServerError(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/workbench/upscale/capabilities")
    async def api_workbench_upscale_capabilities(_req: web.Request) -> web.Response:
        caps = await asyncio.to_thread(ai_outpaint_upscale.inspect_upscale_capabilities, MODELS_DIR)
        return web.json_response(caps)

    @routes.post("/api/workbench/ai_upscale/preview")
    @routes.post("/api/workbench/upscale/preview")
    async def api_workbench_upscale_preview(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        upscale_mode = str(body.get("mode") or "ai_detail").strip().lower()
        simulate_offline = bool(body.get("simulateOffline") if "simulateOffline" in body else body.get("simulate_offline", False))
        wait_for_gpu_s = _parse_wait_for_gpu_s(body)
        try:
            async with _workbench_gpu_guard(
                "ai_upscale_preview",
                requires_gpu=(not simulate_offline) and (upscale_mode not in {"pixel_epx", "pixel_nearest", "crisp_lanczos"}),
                wait_for_gpu_s=wait_for_gpu_s,
            ):
                res = await asyncio.to_thread(
                    ai_outpaint_upscale.stage_ai_upscale,
                    _workbench_roots(),
                    STAGED_EDITS_ROOT,
                    target,
                    scale_factor=_parse_int_arg(body.get("scaleFactor") if "scaleFactor" in body else body.get("scale_factor"), 2, "scale_factor"),
                    mode=upscale_mode,
                    prompt=str(body.get("prompt") or "").strip(),
                    negative_prompt=str(body.get("negativePrompt") if "negativePrompt" in body else body.get("negative_prompt", "")).strip(),
                    denoise=float(body.get("denoise") if body.get("denoise") is not None else 0.32),
                    tier=str(body.get("tier") or "fast8").strip().lower(),
                    seed=_parse_int_arg(body.get("seed"), 42101, "seed"),
                    frame_index=_parse_int_arg(body.get("frameIndex") if "frameIndex" in body else body.get("frame_index"), 0, "frame_index"),
                    apply_all_frames=bool(body.get("applyAllFrames") if "applyAllFrames" in body else body.get("apply_all_frames", True)),
                    comfy_url=COMFYUI_URL,
                    simulate_offline=simulate_offline,
                )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except RuntimeError as exc:
            raise web.HTTPInternalServerError(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/workbench/inpaint/preview")
    async def api_workbench_inpaint_preview(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        prompt = str(body.get("prompt") or "").strip()
        negative_prompt = str(body.get("negativePrompt") if "negativePrompt" in body else body.get("negative_prompt", "")).strip()
        mask_png_b64 = body.get("maskPngB64") if "maskPngB64" in body else body.get("mask_png_b64")
        mask_strokes = body.get("maskStrokes") if "maskStrokes" in body else body.get("mask_strokes")
        mask_rects = body.get("maskRects") if "maskRects" in body else body.get("mask_rects")
        frame_idx = _parse_int_arg(body.get("frameIndex") if "frameIndex" in body else body.get("frame_index"), 0, "frame_index")
        seed = _parse_int_arg(body.get("seed"), 31101, "seed")
        tier = str(body.get("tier") or "fast8").strip().lower()
        try:
            denoise = float(body.get("denoise") if body.get("denoise") is not None else 0.92)
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=f"Invalid denoise: {exc}") from exc
        expand_px = _parse_int_arg(body.get("expandPx") if "expandPx" in body else body.get("expand_px"), 4, "expand_px")
        feather_px = _parse_int_arg(body.get("featherPx") if "featherPx" in body else body.get("feather_px"), 6, "feather_px")
        simulate_offline = bool(body.get("simulateOffline") if "simulateOffline" in body else body.get("simulate_offline", False))
        wait_for_gpu_s = _parse_wait_for_gpu_s(body)
        try:
            async with _workbench_gpu_guard(
                "ai_inpaint_preview",
                requires_gpu=not simulate_offline,
                wait_for_gpu_s=wait_for_gpu_s,
            ):
                res = await asyncio.to_thread(
                    ai_inpaint.stage_ai_edit,
                    _workbench_roots(),
                    STAGED_EDITS_ROOT,
                    target,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    mask_png_b64=mask_png_b64,
                    mask_strokes=mask_strokes,
                    mask_rects=mask_rects,
                    frame_index=frame_idx,
                    seed=seed,
                    tier=tier,
                    denoise=denoise,
                    expand_px=expand_px,
                    feather_px=feather_px,
                    comfy_url=COMFYUI_URL,
                    simulate_offline=simulate_offline,
                )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except RuntimeError as exc:
            raise web.HTTPInternalServerError(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/workbench/inpaint/{edit_id}")
    async def api_workbench_inpaint_get(req: web.Request) -> web.Response:
        eid = req.match_info["edit_id"]
        try:
            res = await asyncio.to_thread(ai_inpaint.get_staged_edit, STAGED_EDITS_ROOT, eid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if res is None:
            raise web.HTTPNotFound(text=f"Unknown staged edit: {eid}")
        return web.json_response(res)

    @routes.post("/api/workbench/inpaint/apply")
    async def api_workbench_inpaint_apply(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        eid = str(body.get("editId") or body.get("edit_id") or "").strip()
        if not eid:
            raise web.HTTPBadRequest(text="edit_id is required")
        def _do_inpaint_apply() -> dict[str, Any]:
            staged_meta = ai_inpaint.get_staged_edit(STAGED_EDITS_ROOT, eid)
            lock_k = _workbench_lock_key(staged_meta.get("target")) if isinstance(staged_meta, dict) else f"staged_edit:{eid}"
            with resource_locks.resource_lock(lock_k):
                return ai_inpaint.apply_staged_edit(
                    _workbench_roots(),
                    STAGED_EDITS_ROOT,
                    eid,
                    qa_runner=_workbench_qa_runner,
                )
        try:
            res = await asyncio.to_thread(_do_inpaint_apply)
        except ai_inpaint.StaleEditError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await _broadcast_workbench_target(res.get("target") or res)
        return web.json_response(res)

    @routes.post("/api/workbench/inpaint/discard")
    async def api_workbench_inpaint_discard(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        eid = str(body.get("editId") or body.get("edit_id") or "").strip()
        if not eid:
            raise web.HTTPBadRequest(text="edit_id is required")
        try:
            res = await asyncio.to_thread(ai_inpaint.discard_staged_edit, STAGED_EDITS_ROOT, eid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    # --- Slice 15: 2D Lighting & Material Maps Routes ---

    @routes.post("/api/workbench/materials/generate")
    async def api_workbench_materials_generate(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        params = body.get("params") if isinstance(body.get("params"), dict) else None
        lights = body.get("lights") if isinstance(body.get("lights"), list) else None
        save = bool(body.get("save", True))
        try:
            res = await asyncio.to_thread(
                material_maps.generate_material_maps,
                _workbench_roots(),
                target,
                params=params,
                lights=lights,
                save=save,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/workbench/materials/get")
    async def api_workbench_materials_get(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        try:
            res = await asyncio.to_thread(material_maps.get_material_maps, _workbench_roots(), target)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        if res is None:
            return web.json_response({"ok": True, "exists": False})
        return web.json_response({"exists": True, **res})

    @routes.post("/api/workbench/materials/preview_light")
    async def api_workbench_materials_preview_light(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        lights = body.get("lights") if isinstance(body.get("lights"), list) else None
        params = body.get("params") if isinstance(body.get("params"), dict) else None
        frame_idx = _parse_int_arg(body.get("frameIndex") if "frameIndex" in body else body.get("frame_index"), 0, "frame_index")
        try:
            amb_int = float(body.get("ambientIntensity") if "ambientIntensity" in body else body.get("ambient_intensity", 0.28))
            spec_str = float(body.get("specularStrength") if "specularStrength" in body else body.get("specular_strength", 0.48))
            em_str = float(body.get("emissiveStrength") if "emissiveStrength" in body else body.get("emissive_strength", 1.25))
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=f"Invalid float parameter: {exc}") from exc
        amb_col = str(body.get("ambientColor") or body.get("ambient_color") or "#26334D").strip()
        try:
            res = await asyncio.to_thread(
                material_maps.preview_material_lighting,
                _workbench_roots(),
                target,
                lights=lights,
                ambient_color=amb_col,
                ambient_intensity=amb_int,
                specular_strength=spec_str,
                emissive_strength=em_str,
                frame_index=frame_idx,
                params=params,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/workbench/materials/paint")
    async def api_workbench_materials_paint(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        channel = str(body.get("channel") or "height").strip().lower()
        strokes = body.get("strokes") if isinstance(body.get("strokes"), list) else []
        frame_index = (
            _parse_int_arg(body.get("frameIndex") if "frameIndex" in body else body.get("frame_index"), 0, "frame_index")
            if ("frameIndex" in body or "frame_index" in body)
            else None
        )
        try:
            res = await asyncio.to_thread(
                material_maps.apply_material_brush_strokes,
                _workbench_roots(),
                target,
                channel=channel,
                strokes=strokes,
                frame_index=frame_index,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.post("/api/workbench/materials/export")
    async def api_workbench_materials_export(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        target = body.get("target") if isinstance(body.get("target"), dict) else body
        engine = str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower()
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        params = body.get("params") if isinstance(body.get("params"), dict) else None
        try:
            res = await asyncio.to_thread(
                material_maps.export_material_bundle,
                _workbench_roots(),
                PACKS_ROOT,
                target,
                target_engine=engine,
                godot_res_root=godot_res_root,
                pack_name=pack_name,
                params=params,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/workbench/materials/file")
    async def api_workbench_materials_file(req: web.Request) -> web.FileResponse:
        target = {
            "target_type": str(req.query.get("target_type") or req.query.get("targetType") or "").strip(),
            "source_id": str(req.query.get("source_id") or req.query.get("sourceId") or "").strip(),
            "item_id": str(req.query.get("item_id") or req.query.get("itemId") or "").strip(),
        }
        map_name = str(req.query.get("map") or "normal").strip().lower()
        try:
            fpath = await asyncio.to_thread(material_maps.resolve_material_file_path, _workbench_roots(), target, map_name)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        if not fpath.is_file():
            raise web.HTTPNotFound(text="Material map file not found")
        return _asset_file_response(req, fpath)

    @routes.get("/api/scenes")
    async def api_list_scenes(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        scenes = await asyncio.to_thread(scene_assembler.list_scenes, SCENES_ROOT, pid)
        return web.json_response({"scenes": scenes})

    @routes.post("/api/scenes")
    async def api_create_scene(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        name = str(body.get("name") or "").strip()
        raw_sid = body.get("sceneId") or body.get("scene_id")
        description = str(body.get("description") or "").strip()
        world_kit_id = str(body.get("worldKitId") or body.get("world_kit_id") or "").strip()
        perspective = str(body.get("perspective") or "").strip().lower()
        player = body.get("player")
        props = body.get("props")
        entities = body.get("entities")
        collisions = body.get("collisions")
        vfx_bindings = body.get("vfxBindings") if "vfxBindings" in body else body.get("vfx_bindings")
        audio_cfg = body.get("audio")
        ui_kit_id = str(body.get("uiKitId") or body.get("ui_kit_id") or "").strip()
        tile_grid = body.get("tileGrid") if "tileGrid" in body else body.get("tile_grid")
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        try:
            scene = await asyncio.to_thread(
                scene_assembler.create_scene,
                SCENES_ROOT,
                WORLD_KITS_ROOT,
                VFX_KITS_ROOT,
                UI_KITS_ROOT,
                JOBS_ROOT,
                CHARACTERS_ROOT,
                name=name,
                scene_id=str(raw_sid).strip() if raw_sid is not None and str(raw_sid).strip() else None,
                description=description,
                project_id=project_id,
                world_kit_id=world_kit_id,
                perspective=perspective,
                player=player if isinstance(player, dict) else None,
                props=props if isinstance(props, list) else None,
                entities=entities if isinstance(entities, list) else None,
                collisions=collisions if isinstance(collisions, list) else None,
                vfx_bindings=vfx_bindings if isinstance(vfx_bindings, dict) else None,
                audio=audio_cfg if isinstance(audio_cfg, dict) else None,
                ui_kit_id=ui_kit_id,
                tile_grid=tile_grid,
                dir_kits_root=DIRECTIONAL_KITS_ROOT,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

        if project_id:
            await asyncio.to_thread(projects.attach_scene_to_project, PROJECTS_ROOT, project_id, scene["id"])
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        await state.broadcast("scenes_list", await asyncio.to_thread(scene_assembler.list_scenes, SCENES_ROOT))
        return web.json_response({"ok": True, "scene": scene})

    @routes.get("/api/scenes/{scene_id}")
    async def api_get_scene(req: web.Request) -> web.Response:
        sid = req.match_info["scene_id"]
        try:
            scene = await asyncio.to_thread(scene_assembler.get_scene, SCENES_ROOT, sid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if scene is None:
            raise web.HTTPNotFound(text=f"Scene not found: {sid}")
        return web.json_response({"ok": True, "scene": scene})

    @routes.patch("/api/scenes/{scene_id}")
    async def api_update_scene(req: web.Request) -> web.Response:
        sid = req.match_info["scene_id"]
        body = await _read_json_dict(req)
        updates: dict[str, Any] = {}
        if "name" in body:
            updates["name"] = body["name"]
        if "description" in body:
            updates["description"] = body["description"]
        if "tileGrid" in body or "tile_grid" in body:
            updates["tile_grid"] = body.get("tileGrid") if "tileGrid" in body else body.get("tile_grid")
        if "mapWidth" in body or "map_width" in body:
            updates["map_width"] = _parse_int_arg(body.get("mapWidth") if "mapWidth" in body else body.get("map_width"), 14, "map_width")
        if "mapHeight" in body or "map_height" in body:
            updates["map_height"] = _parse_int_arg(body.get("mapHeight") if "mapHeight" in body else body.get("map_height"), 9, "map_height")
        if "player" in body:
            updates["player"] = body["player"]
        if "props" in body:
            updates["props"] = body["props"]
        if "entities" in body:
            updates["entities"] = body["entities"]
        if "collisions" in body:
            updates["collisions"] = body["collisions"]
        if "vfxBindings" in body or "vfx_bindings" in body:
            updates["vfx_bindings"] = body.get("vfxBindings") if "vfxBindings" in body else body.get("vfx_bindings")
        if "audio" in body:
            updates["audio"] = body["audio"]
        if "uiKitId" in body or "ui_kit_id" in body:
            updates["ui_kit_id"] = body.get("uiKitId") if "uiKitId" in body else body.get("ui_kit_id")
        def _do_sc_upd() -> dict[str, Any]:
            with resource_locks.resource_lock(f"scene:{sid}"):
                return scene_assembler.update_scene(
                    SCENES_ROOT,
                    WORLD_KITS_ROOT,
                    VFX_KITS_ROOT,
                    UI_KITS_ROOT,
                    JOBS_ROOT,
                    CHARACTERS_ROOT,
                    sid,
                    updates,
                    dir_kits_root=DIRECTIONAL_KITS_ROOT,
                )
        try:
            scene = await asyncio.to_thread(_do_sc_upd)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("scenes_list", await asyncio.to_thread(scene_assembler.list_scenes, SCENES_ROOT))
        return web.json_response({"ok": True, "scene": scene})

    @routes.get("/api/scenes/{scene_id}/qa")
    @routes.post("/api/scenes/{scene_id}/qa")
    async def api_scene_qa(req: web.Request) -> web.Response:
        sid = req.match_info["scene_id"]
        try:
            scene = await asyncio.to_thread(scene_assembler.get_scene, SCENES_ROOT, sid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if scene is None:
            raise web.HTTPNotFound(text=f"Scene not found: {sid}")
        qa = await asyncio.to_thread(scene_assembler.run_scene_qa, scene, _workbench_roots())
        if req.method == "POST":
            scene["qa_summary"] = qa
            scene_assembler._write_json_atomic(scene_assembler.safe_scene_dir(SCENES_ROOT, sid) / "scene.json", scene)
        return web.json_response({"ok": True, "scene_id": sid, "qa": qa})

    @routes.delete("/api/scenes/{scene_id}")
    async def api_delete_scene(req: web.Request) -> web.Response:
        sid = req.match_info["scene_id"]
        try:
            deleted = await asyncio.to_thread(scene_assembler.delete_scene, SCENES_ROOT, sid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not deleted:
            raise web.HTTPNotFound(text=f"Scene not found: {sid}")
        await state.broadcast("scenes_list", await asyncio.to_thread(scene_assembler.list_scenes, SCENES_ROOT))
        return web.json_response({"ok": True, "deleted": sid})

    @routes.post("/api/scenes/{scene_id}/export")
    async def api_export_scene(req: web.Request) -> web.Response:
        sid = req.match_info["scene_id"]
        body = await _read_json_dict(req)
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower()
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        allow_nc = bool(body.get("allowNonCommercial") if "allowNonCommercial" in body else body.get("allow_non_commercial", False))
        try:
            res = await asyncio.to_thread(
                scene_assembler.export_scene_pack,
                SCENES_ROOT,
                WORLD_KITS_ROOT,
                VFX_KITS_ROOT,
                UI_KITS_ROOT,
                JOBS_ROOT,
                CHARACTERS_ROOT,
                PACKS_ROOT,
                sid,
                target_engine=target_engine,
                godot_res_root=godot_res_root,
                pack_name=pack_name,
                dir_kits_root=DIRECTIONAL_KITS_ROOT,
                audio_kits_root=AUDIO_KITS_ROOT,
                allow_non_commercial=allow_nc,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/directional_characters")
    async def api_list_directional_characters(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        kits = await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT, pid)
        return web.json_response({"directional_kits": kits})

    async def _create_and_enqueue_directional_kit(
        body: dict[str, Any],
        *,
        broadcast_lists: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        name = str(body.get("name") or "").strip()
        raw_kid = body.get("kitId") or body.get("kit_id")
        description = str(body.get("description") or "").strip()
        character_id = str(body.get("characterId") or body.get("character_id") or "").strip()
        source_job_id = str(body.get("sourceJobId") or body.get("source_job_id") or "").strip()
        source_file = str(body.get("sourceFile") or body.get("source_file") or "").strip()
        direction_mode = str(body.get("directionMode") or body.get("direction_mode") or "4dir").strip().lower()
        raw_actions = body.get("actions")
        if isinstance(raw_actions, str):
            actions = [x.strip() for x in raw_actions.split(",") if x.strip()]
        elif isinstance(raw_actions, list):
            actions = [str(x).strip() for x in raw_actions if str(x).strip()]
        else:
            actions = ["idle", "walk"]
        if "autoMirror" in body:
            raw_am = body.get("autoMirror")
            auto_mirror = None if raw_am is None else bool(raw_am)
        elif "auto_mirror" in body:
            raw_am = body.get("auto_mirror")
            auto_mirror = None if raw_am is None else bool(raw_am)
        else:
            auto_mirror = None
        reuse_hero_for_dir = bool(body.get("reuseHeroForDir") if "reuseHeroForDir" in body else body.get("reuse_hero_for_dir", True))
        hero_facing = str(body.get("heroFacing") or body.get("hero_facing") or "e").strip().lower()
        anim_mode = str(body.get("animMode") or body.get("anim_mode") or "fast_procedural").strip().lower()
        cell_size = _parse_int_arg(body.get("cellSize") if "cellSize" in body else body.get("cell_size"), 256, "cell_size")
        fps = _parse_int_arg(body.get("fps"), 12, "fps")
        pixel_crisp = bool(body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp", False))
        generate_gpu = bool(body.get("generateGpu") if "generateGpu" in body else body.get("generate_gpu", True))
        tier = str(body.get("tier") or "fast8").strip().lower()
        seed = _parse_int_arg(body.get("seed"), 21101, "seed")

        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        try:
            kit = await asyncio.to_thread(
                directional_character.create_directional_kit,
                DIRECTIONAL_KITS_ROOT,
                JOBS_ROOT,
                CHARACTERS_ROOT,
                name=name,
                kit_id=str(raw_kid).strip() if raw_kid is not None and str(raw_kid).strip() else None,
                description=description,
                project_id=project_id,
                character_id=character_id,
                source_job_id=source_job_id,
                source_file=source_file,
                direction_mode=direction_mode,
                actions=actions,
                auto_mirror=auto_mirror,
                reuse_hero_for_dir=reuse_hero_for_dir,
                hero_facing=hero_facing,
                anim_mode=anim_mode,
                cell_size=cell_size,
                fps=fps,
                pixel_crisp=pixel_crisp,
                generate_gpu=generate_gpu,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

        if project_id:
            await asyncio.to_thread(projects.attach_directional_kit_to_project, PROJECTS_ROOT, project_id, kit["id"])

        qinfo: dict[str, Any] = {"queue_status": "complete", "job_id": None}
        if generate_gpu and kit.get("status") == "queued":
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            job_id, job_dir = _unique_job_id(f"{ts}_dir_{directional_character.sanitize_slug(kit['id'])}")
            placeholder_manifest = job_dir / "manifest.json"
            summary_path = job_dir / "batch_summary.json"
            placeholder_manifest.write_text(json.dumps({"directionalKitId": kit["id"], "stills": []}, indent=2), encoding="utf-8")
            q_res = await state.enqueue_batch_job(
                job_id=job_id,
                kind="directional_character",
                items_total=len(kit.get("directions_list") or []),
                manifest_path=placeholder_manifest,
                summary_path=summary_path,
                extra_args=[
                    kit["id"],
                    "--seed", str(seed),
                    "--tier", tier if tier in {"fast8", "pbr20"} else "fast8",
                    "--anim-mode", str(kit.get("anim_mode") or "fast_procedural"),
                    "--job-id", job_id,
                    "--summary-out", str(summary_path),
                ],
                project_id=project_id,
            )
            qinfo = {"job_id": job_id, **q_res}

        if broadcast_lists:
            await state.broadcast("directional_kits_list", await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT))
            if project_id:
                await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        return kit, qinfo, project_id

    @routes.post("/api/directional_characters/generate")
    async def api_generate_directional_character(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        kit, qinfo, _ = await _create_and_enqueue_directional_kit(body, broadcast_lists=True)
        return web.json_response({"ok": True, "directional_kit": kit, **qinfo})

    @routes.post("/api/directional_characters/batch_generate")
    async def api_batch_generate_directional_characters(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_chars = body.get("characters")
        if not isinstance(raw_chars, list) or not raw_chars:
            raise web.HTTPBadRequest(text="Provide non-empty `characters` array")
        if len(raw_chars) > 12:
            raise web.HTTPBadRequest(text="Batch exceeds limit of 12 characters per call")

        shared_keys = (
            "projectId", "project_id", "directionMode", "direction_mode", "actions",
            "autoMirror", "auto_mirror", "reuseHeroForDir", "reuse_hero_for_dir",
            "heroFacing", "hero_facing", "animMode", "anim_mode", "cellSize", "cell_size",
            "fps", "pixelCrisp", "pixel_crisp", "generateGpu", "generate_gpu", "tier",
        )
        base_seed = _parse_int_arg(body.get("seed"), 21101, "seed")
        created_kits: list[dict[str, Any]] = []
        queued_jobs: list[dict[str, Any]] = []
        touched_projects: set[str] = set()
        for idx, entry in enumerate(raw_chars):
            if not isinstance(entry, dict):
                raise web.HTTPBadRequest(text="Each entry in `characters` must be an object")
            merged = dict(entry)
            for sk in shared_keys:
                if sk in body and sk not in merged:
                    merged[sk] = body[sk]
            if "seed" not in merged:
                merged["seed"] = base_seed + idx * 1009
            kit, qinfo, pid = await _create_and_enqueue_directional_kit(merged, broadcast_lists=False)
            created_kits.append(kit)
            queued_jobs.append({"kit_id": kit["id"], **qinfo})
            if pid:
                touched_projects.add(pid)

        await state.broadcast("directional_kits_list", await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT))
        if touched_projects:
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        eff_mode = str(created_kits[0].get("anim_mode") or "fast_procedural") if created_kits else "fast_procedural"
        return web.json_response({
            "ok": True,
            "count": len(created_kits),
            "coalesced_stage_ab": bool(eff_mode == "gpu_wan" and len(created_kits) >= 2),
            "directional_kits": created_kits,
            "jobs": queued_jobs,
        })

    @routes.get("/api/directional_characters/{kit_id}")
    async def api_get_directional_character(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        try:
            kit = await asyncio.to_thread(directional_character.get_directional_kit, DIRECTIONAL_KITS_ROOT, kid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if kit is None:
            raise web.HTTPNotFound(text=f"Directional character kit not found: {kid}")
        return web.json_response({"ok": True, "directional_kit": kit})

    @routes.get("/api/directional_characters/{kit_id}/assets/{relpath:.+}")
    async def api_serve_directional_asset(req: web.Request) -> web.FileResponse:
        kid = req.match_info["kit_id"]
        relpath = req.match_info["relpath"]
        try:
            fpath = directional_character.safe_dir_kit_asset_path(DIRECTIONAL_KITS_ROOT, kid, relpath)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not fpath.is_file():
            raise web.HTTPNotFound(text="Directional character asset not found")
        return _asset_file_response(req, fpath)

    async def _apply_dir_review(req: web.Request, updater: Any, *, is_recommendation: bool) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        st = str(body.get("state") or "").strip().lower()
        note = str(body.get("note") or "").strip()
        updated_by, approval_source = _resolve_review_actor(req, is_recommendation=is_recommendation)
        def _do_dir_rev() -> dict[str, Any]:
            with resource_locks.resource_lock(f"directional_character:{kid}"):
                return updater(
                    DIRECTIONAL_KITS_ROOT,
                    kid,
                    state=st,
                    note=note,
                    updated_by=updated_by,
                )
        try:
            kit = await asyncio.to_thread(_do_dir_rev)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("directional_kits_list", await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT))
        return web.json_response({
            "ok": True,
            "approval_source": approval_source,
            "human_session_verified": approval_source == "human",
            "directional_kit": kit,
        })

    @routes.post("/api/directional_characters/{kit_id}/review")
    async def api_review_directional_character(req: web.Request) -> web.Response:
        return await _apply_dir_review(req, directional_character.update_directional_review, is_recommendation=False)

    @routes.post("/api/directional_characters/{kit_id}/recommend")
    async def api_recommend_directional_character(req: web.Request) -> web.Response:
        return await _apply_dir_review(req, directional_character.update_directional_recommendation, is_recommendation=True)

    @routes.post("/api/directional_characters/{kit_id}/regenerate_direction")
    async def api_regenerate_directional_wedge(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        direction = str(body.get("direction") or "").strip().lower()
        try:
            kit = await asyncio.to_thread(directional_character.get_directional_kit, DIRECTIONAL_KITS_ROOT, kid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if kit is None:
            raise web.HTTPNotFound(text=f"Directional character kit not found: {kid}")
        allowed_dirs = [str(d).lower() for d in (kit.get("directions_list") or [])]
        if not direction or direction not in allowed_dirs:
            raise web.HTTPBadRequest(text=f"Invalid direction {direction!r}; allowed: {allowed_dirs}")

        seed = _parse_int_arg(body.get("seed"), 21701, "seed")
        tier = str(body.get("tier") or "fast8").strip().lower()
        anim_mode = str(body.get("animMode") or body.get("anim_mode") or kit.get("anim_mode") or "fast_procedural").strip().lower()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id, job_dir = _unique_job_id(f"{ts}_dir_{directional_character.sanitize_slug(kid)}_{direction}")
        placeholder_manifest = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        placeholder_manifest.write_text(
            json.dumps({"directionalKitId": kid, "onlyDirections": [direction], "stills": []}, indent=2),
            encoding="utf-8",
        )
        q_res = await state.enqueue_batch_job(
            job_id=job_id,
            kind="directional_character",
            items_total=1,
            manifest_path=placeholder_manifest,
            summary_path=summary_path,
            extra_args=[
                kid,
                "--only-directions", direction,
                "--seed", str(seed),
                "--tier", tier if tier in {"fast8", "pbr20"} else "fast8",
                "--anim-mode", anim_mode if anim_mode in directional_character.ALLOWED_ANIM_MODES else "fast_procedural",
                "--job-id", job_id,
                "--summary-out", str(summary_path),
            ],
            project_id=kit.get("project_id"),
        )
        return web.json_response({"ok": True, "kit_id": kid, "direction": direction, "job_id": job_id, **q_res})

    @routes.post("/api/directional_characters/{kit_id}/clone")
    async def api_clone_directional_character(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        name = str(body.get("name") or "").strip()
        raw_new_kid = body.get("kitId") or body.get("kit_id")
        new_kid = str(raw_new_kid).strip() if raw_new_kid is not None and str(raw_new_kid).strip() else None
        description = str(body.get("description") or "").strip()
        hue_shift_deg = float(
            body.get("hueShiftDeg")
            if "hueShiftDeg" in body
            else body.get("hue_shift_deg", body.get("hueShift", 0.0))
        )
        saturation_scale = float(
            body.get("saturationScale")
            if "saturationScale" in body
            else body.get("saturation_scale", 1.0)
        )
        lightness_delta = float(
            body.get("lightnessDelta")
            if "lightnessDelta" in body
            else body.get("lightness_delta", 0.0)
        )
        raw_cmap = body.get("colorMap") if "colorMap" in body else body.get("color_map")
        color_map = dict(raw_cmap) if isinstance(raw_cmap, dict) else None
        tolerance = _parse_int_arg(body.get("tolerance"), 12, "tolerance")
        preserve_dark_outlines = bool(
            body.get("preserveDarkOutlines")
            if "preserveDarkOutlines" in body
            else body.get("preserve_dark_outlines", True)
        )
        outline_luma_max = _parse_int_arg(
            body.get("outlineLumaMax") if "outlineLumaMax" in body else body.get("outline_luma_max"),
            48,
            "outline_luma_max",
        )
        raw_pid = body.get("projectId") if "projectId" in body else body.get("project_id")
        project_id = (
            await asyncio.to_thread(_validate_optional_project_sync, raw_pid)
            if raw_pid is not None and str(raw_pid).strip()
            else None
        )
        try:
            cloned = await asyncio.to_thread(
                directional_character.clone_directional_kit,
                DIRECTIONAL_KITS_ROOT,
                kid,
                name=name,
                kit_id=new_kid,
                project_id=project_id,
                description=description,
                hue_shift_deg=hue_shift_deg,
                saturation_scale=saturation_scale,
                lightness_delta=lightness_delta,
                color_map=color_map,
                tolerance=tolerance,
                preserve_dark_outlines=preserve_dark_outlines,
                outline_luma_max=outline_luma_max,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

        eff_pid = str(cloned.get("project_id") or "").strip()
        if eff_pid:
            await asyncio.to_thread(projects.attach_directional_kit_to_project, PROJECTS_ROOT, eff_pid, cloned["id"])
        await state.broadcast(
            "directional_kits_list",
            await asyncio.to_thread(directional_character.list_directional_kits, DIRECTIONAL_KITS_ROOT),
        )
        if eff_pid:
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        return web.json_response({"ok": True, "directional_kit": cloned})

    @routes.post("/api/directional_characters/{kit_id}/export")
    async def api_export_directional_character(req: web.Request) -> web.Response:
        kid = req.match_info["kit_id"]
        body = await _read_json_dict(req)
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower()
        approved_only = bool(body.get("approvedOnly") if "approvedOnly" in body else body.get("approved_only", False))
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        pack_name = str(body.get("packName") or body.get("pack_name") or "").strip()
        try:
            res = await asyncio.to_thread(
                directional_character_exporters.export_directional_character_pack,
                DIRECTIONAL_KITS_ROOT,
                PACKS_ROOT,
                kid,
                target_engine=target_engine,
                approved_only=approved_only,
                godot_res_root=godot_res_root,
                pack_name=pack_name,
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    # --- Slice 12: Animation Rigs & Modular Layered Characters ---

    @routes.get("/api/animation_rigs")
    async def api_list_animation_rigs(_req: web.Request) -> web.Response:
        rigs = await asyncio.to_thread(animation_rig.list_rigs, ANIMATION_RIGS_ROOT)
        return web.json_response({"ok": True, "rigs": rigs})

    @routes.post("/api/animation_rigs")
    async def api_create_animation_rig(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        try:
            rig = await asyncio.to_thread(
                animation_rig.create_custom_rig,
                ANIMATION_RIGS_ROOT,
                name=str(body.get("name") or "").strip(),
                rig_id=str(body.get("rigId") or body.get("rig_id") or "").strip() or None,
                archetype=str(body.get("archetype") or "humanoid").strip().lower(),
                base_rig_id=str(body.get("baseRigId") or body.get("base_rig_id") or "humanoid_standard").strip(),
                bones=body.get("bones"),
                clips=body.get("clips"),
                description=str(body.get("description") or "").strip(),
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        await state.broadcast("animation_rigs_list", await asyncio.to_thread(animation_rig.list_rigs, ANIMATION_RIGS_ROOT))
        return web.json_response({"ok": True, "rig": rig})

    @routes.get("/api/animation_rigs/{rig_id}")
    async def api_get_animation_rig(req: web.Request) -> web.Response:
        rid = req.match_info["rig_id"]
        try:
            rig = await asyncio.to_thread(animation_rig.get_rig, ANIMATION_RIGS_ROOT, rid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if rig is None:
            raise web.HTTPNotFound(text=f"Unknown animation rig: {rid}")
        return web.json_response({"ok": True, "rig": rig})

    @routes.delete("/api/animation_rigs/{rig_id}")
    async def api_delete_animation_rig(req: web.Request) -> web.Response:
        rid = req.match_info["rig_id"]
        try:
            res = await asyncio.to_thread(animation_rig.delete_custom_rig, ANIMATION_RIGS_ROOT, rid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("animation_rigs_list", await asyncio.to_thread(animation_rig.list_rigs, ANIMATION_RIGS_ROOT))
        return web.json_response(res)

    @routes.get("/api/modular_characters")
    async def api_list_modular_characters(req: web.Request) -> web.Response:
        pid = str(req.query.get("project_id") or req.query.get("projectId") or "").strip()
        chars = await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT, pid)
        return web.json_response({"ok": True, "modular_characters": chars})

    @routes.post("/api/modular_characters")
    async def api_create_modular_character(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        palette = body.get("palette")
        if not palette and project_id:
            proj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, project_id)
            if proj and proj.get("palette"):
                palette = proj["palette"]
        src_job_id = str(body.get("sourceJobId") or body.get("source_job_id") or "").strip()
        src_file = str(body.get("sourceFile") or body.get("source_file") or "").strip()
        raw_src = str(body.get("sourceSprite") or body.get("source_sprite") or "").strip()
        if raw_src and not (src_job_id and src_file):
            sep = "||" if "||" in raw_src else ("::" if "::" in raw_src else "")
            if sep:
                src_job_id, src_file = (p.strip() for p in raw_src.split(sep, 1))
        src_sprite_path: Path | None = None
        if src_job_id and src_file:
            try:
                directional_character.validate_safe_id(src_job_id, "source_job_id")
                if ".." in src_file or "/" in src_file or "\\" in src_file:
                    raise ValueError(f"Invalid source_file: {src_file!r}")
                cand_sp = (JOBS_ROOT / src_job_id / src_file).resolve()
                cand_sp.relative_to(JOBS_ROOT.resolve())
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            if not cand_sp.is_file():
                raise web.HTTPNotFound(text=f"Source hero sprite not found: {src_job_id}/{src_file}")
            src_sprite_path = cand_sp
        try:
            char = await asyncio.to_thread(
                modular_character.create_modular_character,
                MODULAR_CHARS_ROOT,
                ANIMATION_RIGS_ROOT,
                name=str(body.get("name") or "").strip(),
                char_id=str(body.get("charId") or body.get("char_id") or "").strip() or None,
                rig_id=str(body.get("rigId") or body.get("rig_id") or "humanoid_standard").strip(),
                project_id=project_id,
                description=str(body.get("description") or "").strip(),
                cell_size=_parse_int_arg(body.get("cellSize") if "cellSize" in body else body.get("cell_size"), 256, "cell_size"),
                pixel_crisp=bool(body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp", False)),
                palette=palette if isinstance(palette, list) else None,
                source_sprite_path=src_sprite_path,
                render_default_clips=bool(body.get("renderDefaultClips") if "renderDefaultClips" in body else body.get("render_default_clips", True)),
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileExistsError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        if project_id:
            await asyncio.to_thread(projects.attach_modular_character_to_project, PROJECTS_ROOT, project_id, char["id"])
            await state.broadcast("projects_list", await asyncio.to_thread(projects.list_projects, PROJECTS_ROOT))
        await state.broadcast("modular_characters_list", await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT))
        return web.json_response({"ok": True, "modular_character": char})

    @routes.get("/api/modular_characters/{char_id}")
    async def api_get_modular_character(req: web.Request) -> web.Response:
        cid = req.match_info["char_id"]
        try:
            char = await asyncio.to_thread(modular_character.get_modular_character, MODULAR_CHARS_ROOT, cid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if char is None:
            raise web.HTTPNotFound(text=f"Unknown modular character: {cid}")
        return web.json_response({"ok": True, "modular_character": char})

    @routes.patch("/api/modular_characters/{char_id}")
    @routes.put("/api/modular_characters/{char_id}")
    async def api_update_modular_character(req: web.Request) -> web.Response:
        cid = req.match_info["char_id"]
        body = await _read_json_dict(req)
        def _do_mod_upd() -> dict[str, Any]:
            with resource_locks.resource_lock(f"mod_char:{cid}"):
                return modular_character.update_modular_character(
                    MODULAR_CHARS_ROOT,
                    char_id=cid,
                    loadout=body.get("loadout"),
                    slot_equip=body.get("slotEquip") if "slotEquip" in body else body.get("slot_equip"),
                    slot_tints=body.get("slotTints") if "slotTints" in body else body.get("slot_tints"),
                    slot_visibility=body.get("slotVisibility") if "slotVisibility" in body else body.get("slot_visibility"),
                    save_loadout_as=body.get("saveLoadoutAs") if "saveLoadoutAs" in body else body.get("save_loadout_as"),
                    rig_id=body.get("rigId") if "rigId" in body else body.get("rig_id"),
                    pixel_crisp=(
                        bool(body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp"))
                        if ("pixelCrisp" in body or "pixel_crisp" in body)
                        else None
                    ),
                    bone_overrides=body.get("boneOverrides") if "boneOverrides" in body else body.get("bone_overrides"),
                    pivot_overrides=body.get("pivotOverrides") if "pivotOverrides" in body else body.get("pivot_overrides"),
                    dopesheet_overrides=body.get("dopesheetOverrides") if "dopesheetOverrides" in body else body.get("dopesheet_overrides"),
                    rigs_root=ANIMATION_RIGS_ROOT,
                )
        try:
            char = await asyncio.to_thread(_do_mod_upd)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("modular_characters_list", await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT))
        return web.json_response({"ok": True, "modular_character": char})

    @routes.post("/api/modular_characters/generate")
    async def api_generate_modular_character_ai(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        prompt = str(body.get("prompt") or body.get("description") or "").strip()
        if not prompt:
            raise web.HTTPBadRequest(text="Prompt is required to generate modular paperdoll character")
        name = str(body.get("name") or "Modular AI Hero").strip()
        try:
            rig_id = modular_character.validate_safe_id(str(body.get("rigId") or body.get("rig_id") or "humanoid_standard").strip(), "rig_id")
            raw_cid = str(body.get("charId") or body.get("char_id") or "").strip()
            clean_cid = modular_character.validate_safe_id(raw_cid, "char_id") if raw_cid else ""
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        tier = str(body.get("tier") or "fast8").strip().lower()
        tier_val = "pbr20" if tier == "pbr20" else "fast8"
        cell_size = _parse_int_arg(body.get("cellSize") if "cellSize" in body else body.get("cell_size"), 256, "cell_size")
        seed = _parse_int_arg(body.get("seed"), 31401, "seed")
        pixel_crisp = bool(body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp", False))
        project_id = await asyncio.to_thread(
            _validate_optional_project_sync,
            body.get("projectId") or body.get("project_id"),
        )
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id, job_dir = _unique_job_id(f"{ts}_mod_paperdoll_{modular_character.sanitize_slug(name)}")
        placeholder_manifest = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        placeholder_manifest.write_text(json.dumps({"mode": "paperdoll", "name": name, "stills": []}, indent=2), encoding="utf-8")
        extra_args = [
            "--mode", "paperdoll",
            "--name", name,
            "--rig-id", rig_id,
            "--prompt", prompt,
            "--tier", tier_val,
            "--cell-size", str(cell_size),
            "--seed", str(seed),
            "--mod-root", str(MODULAR_CHARS_ROOT),
            "--rigs-root", str(ANIMATION_RIGS_ROOT),
            "--projects-root", str(PROJECTS_ROOT),
            "--jobs-root", str(JOBS_ROOT),
            "--job-id", job_id,
            "--summary-out", str(summary_path),
        ]
        if clean_cid:
            extra_args.extend(["--char-id", clean_cid])
        if project_id:
            extra_args.extend(["--project-id", project_id])
        if pixel_crisp:
            extra_args.append("--pixel-crisp")
        q_res = await state.enqueue_batch_job(
            job_id=job_id,
            kind="modular_character",
            items_total=1,
            manifest_path=placeholder_manifest,
            summary_path=summary_path,
            extra_args=extra_args,
            project_id=project_id,
        )
        return web.json_response({"ok": True, "job_id": job_id, **q_res})

    @routes.post("/api/modular_characters/{char_id}/generate_part")
    async def api_generate_modular_part_ai(req: web.Request) -> web.Response:
        cid = req.match_info["char_id"]
        body = await _read_json_dict(req)
        try:
            cid_clean = modular_character.validate_safe_id(cid, "char_id")
            char = await asyncio.to_thread(modular_character.get_modular_character, MODULAR_CHARS_ROOT, cid_clean)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if char is None:
            raise web.HTTPNotFound(text=f"Unknown modular character: {cid}")

        slot = str(body.get("slot") or "").strip()
        if not slot or not any(s.get("slot") == slot for s in (char.get("slots") or [])):
            raise web.HTTPBadRequest(text=f"Unknown or missing equipment slot: {slot!r}")
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise web.HTTPBadRequest(text="Prompt is required to generate modular equipment part")
        raw_vid = str(body.get("variantId") or body.get("variant_id") or "").strip()
        if raw_vid:
            try:
                vid = modular_character.validate_safe_id(raw_vid, "variant_id")
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
        else:
            vid = modular_character.sanitize_slug(f"ai_{slot}_{modular_character.sanitize_slug(prompt)[:16]}")
        label = str(body.get("label") or prompt[:36]).strip()
        tier = str(body.get("tier") or "fast8").strip().lower()
        tier_val = "pbr20" if tier == "pbr20" else "fast8"
        seed = _parse_int_arg(body.get("seed"), 31501, "seed")
        project_id = str(body.get("projectId") or body.get("project_id") or char.get("project_id") or "").strip()

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id, job_dir = _unique_job_id(f"{ts}_mod_part_{modular_character.sanitize_slug(cid_clean)}_{slot}")
        placeholder_manifest = job_dir / "manifest.json"
        summary_path = job_dir / "batch_summary.json"
        placeholder_manifest.write_text(
            json.dumps({"mode": "part", "charId": cid_clean, "slot": slot, "variantId": vid, "stills": []}, indent=2),
            encoding="utf-8",
        )
        extra_args = [
            "--mode", "part",
            "--char-id", cid_clean,
            "--slot", slot,
            "--variant-id", vid,
            "--label", label,
            "--prompt", prompt,
            "--tier", tier_val,
            "--seed", str(seed),
            "--mod-root", str(MODULAR_CHARS_ROOT),
            "--rigs-root", str(ANIMATION_RIGS_ROOT),
            "--projects-root", str(PROJECTS_ROOT),
            "--jobs-root", str(JOBS_ROOT),
            "--job-id", job_id,
            "--summary-out", str(summary_path),
        ]
        if project_id:
            extra_args.extend(["--project-id", project_id])
        q_res = await state.enqueue_batch_job(
            job_id=job_id,
            kind="modular_character",
            items_total=1,
            manifest_path=placeholder_manifest,
            summary_path=summary_path,
            extra_args=extra_args,
            project_id=project_id,
        )
        return web.json_response({"ok": True, "char_id": cid_clean, "slot": slot, "variant_id": vid, "job_id": job_id, **q_res})

    @routes.delete("/api/modular_characters/{char_id}")
    async def api_delete_modular_character(req: web.Request) -> web.Response:
        cid = req.match_info["char_id"]
        try:
            res = await asyncio.to_thread(modular_character.delete_modular_character, MODULAR_CHARS_ROOT, cid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("modular_characters_list", await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT))
        return web.json_response(res)

    @routes.post("/api/modular_characters/{char_id}/parts")
    async def api_add_modular_part(req: web.Request) -> web.Response:
        cid = req.match_info["char_id"]
        body = await _read_json_dict(req)
        try:
            char = await asyncio.to_thread(
                modular_character.add_slot_variant,
                MODULAR_CHARS_ROOT,
                _workbench_roots(),
                char_id=cid,
                slot=str(body.get("slot") or "").strip(),
                variant_id=str(body.get("variantId") or body.get("variant_id") or "").strip(),
                label=str(body.get("label") or "").strip(),
                png_b64=body.get("pngB64") if "pngB64" in body else body.get("png_b64"),
                source_target=body.get("sourceTarget") if "sourceTarget" in body else body.get("source_target"),
                scale=float(body.get("scale") if body.get("scale") is not None else 1.0),
                offset_x=float(body.get("offsetX") if "offsetX" in body else body.get("offset_x", 0.0)),
                offset_y=float(body.get("offsetY") if "offsetY" in body else body.get("offset_y", 0.0)),
                equip_now=bool(body.get("equipNow") if "equipNow" in body else body.get("equip_now", True)),
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("modular_characters_list", await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT))
        return web.json_response({"ok": True, "modular_character": char})

    @routes.post("/api/modular_characters/{char_id}/render")
    async def api_render_modular_clips(req: web.Request) -> web.Response:
        cid = req.match_info["char_id"]
        raw = (await req.text()).strip()
        if raw:
            try:
                body = json.loads(raw)
            except Exception as exc:
                raise web.HTTPBadRequest(text=f"Invalid JSON request body: {exc}") from exc
            if not isinstance(body, dict):
                raise web.HTTPBadRequest(text="Request body must be a JSON object")
        else:
            body = {}
        try:
            proj = None
            existing = await asyncio.to_thread(modular_character.get_modular_character, MODULAR_CHARS_ROOT, cid)
            if existing and existing.get("project_id"):
                proj = await asyncio.to_thread(projects.get_project, PROJECTS_ROOT, str(existing["project_id"]))
            pal_ops = None
            out_ops = None
            if proj:
                d = await asyncio.to_thread(
                    style_guide.compile_style_directives,
                    proj,
                    asset_category="character",
                    roots=_project_roots_map(),
                )
                if d.get("active"):
                    pal_ops = d.get("palette_lock_ops")
                    out_ops = d.get("outline_ops")
            char = await asyncio.to_thread(
                modular_character.render_modular_clips,
                MODULAR_CHARS_ROOT,
                ANIMATION_RIGS_ROOT,
                cid,
                actions=body.get("actions"),
                transitions=body.get("transitions"),
                directions=body.get("directions"),
                loadout=body.get("loadout"),
                fps=_parse_int_arg(body.get("fps"), 12, "fps"),
                frame_count=_parse_int_arg(body.get("frameCount") if "frameCount" in body else body.get("frame_count"), 8, "frame_count"),
                pixel_crisp=(
                    bool(body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp"))
                    if ("pixelCrisp" in body or "pixel_crisp" in body)
                    else None
                ),
                style_palette_ops=pal_ops,
                outline_ops=out_ops,
                show_skeleton=bool(body.get("showSkeleton") if "showSkeleton" in body else body.get("show_skeleton", False)),
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("modular_characters_list", await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT))
        return web.json_response({"ok": True, "modular_character": char})

    @routes.post("/api/modular_characters/{char_id}/review")
    async def api_review_modular_character(req: web.Request) -> web.Response:
        cid = req.match_info["char_id"]
        body = await _read_json_dict(req)
        st = str(body.get("state") or "").strip().lower()
        note = str(body.get("note") or "").strip()
        updated_by, approval_source = _resolve_review_actor(req, is_recommendation=False)
        def _do_mod_rev() -> dict[str, Any]:
            with resource_locks.resource_lock(f"mod_char:{cid}"):
                return modular_character.update_modular_review(
                    MODULAR_CHARS_ROOT,
                    cid,
                    state=st,
                    note=note,
                    updated_by=updated_by,
                )
        try:
            char = await asyncio.to_thread(_do_mod_rev)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        await state.broadcast("modular_characters_list", await asyncio.to_thread(modular_character.list_modular_characters, MODULAR_CHARS_ROOT))
        return web.json_response({"ok": True, "approval_source": approval_source, "modular_character": char})

    @routes.post("/api/modular_characters/{char_id}/export")
    async def api_export_modular_character(req: web.Request) -> web.Response:
        cid = req.match_info["char_id"]
        body = await _read_json_dict(req)
        try:
            res = await asyncio.to_thread(
                modular_character_exporters.export_modular_character_pack,
                MODULAR_CHARS_ROOT,
                ANIMATION_RIGS_ROOT,
                PACKS_ROOT,
                cid,
                target_engine=str(body.get("targetEngine") or body.get("target_engine") or "godot4").strip().lower(),
                godot_res_root=str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip(),
                pack_name=str(body.get("packName") or body.get("pack_name") or "").strip(),
            )
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/modular_characters/{char_id}/assets/{relpath:.+}")
    async def api_serve_modular_asset(req: web.Request) -> web.FileResponse:
        cid = req.match_info["char_id"]
        relpath = req.match_info["relpath"]
        try:
            fpath = modular_character.safe_mod_char_asset_path(MODULAR_CHARS_ROOT, cid, relpath)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if not fpath.is_file():
            raise web.HTTPNotFound(text="Modular character asset not found")
        return _asset_file_response(req, fpath)

    @routes.post("/api/export_character_pack")
    async def api_export_character_pack(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        char_name = str(body.get("characterName") or body.get("character_name") or "").strip()
        char_id = str(body.get("characterId") or body.get("character_id") or "").strip()
        sources = body.get("sources")
        if sources is None or not isinstance(sources, list) or not sources:
            raise web.HTTPBadRequest(text="Provide sources list of {jobId, assetIds?}")
        if not char_name and not char_id:
            raise web.HTTPBadRequest(text="characterName or characterId is required")
        approved_only = bool(body.get("approvedOnly", True))
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "").strip().lower()
        include_godot = bool(body.get("includeGodot", target_engine != "unity"))
        include_aseprite = bool(body.get("includeAseprite", True))
        include_unity = bool(body.get("includeUnity", target_engine == "unity"))
        godot_res_root = str(body.get("godotResRoot") or body.get("godot_res_root") or "").strip()
        trim_atlas = bool(body.get("trimAtlas", body.get("trim_atlas", False)))
        power_of_two = bool(body.get("powerOfTwo", body.get("power_of_two", False)))
        raw_px = body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp")
        pixel_crisp = bool(raw_px) if raw_px is not None else None
        res = await asyncio.to_thread(
            _export_character_pack_sync,
            char_name,
            sources,
            char_id,
            approved_only,
            include_godot,
            include_aseprite,
            godot_res_root,
            include_unity,
            trim_atlas,
            power_of_two,
            pixel_crisp,
        )
        return web.json_response(res)

    @routes.post("/api/export_pack")
    async def api_export_pack(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        job_id = str(body.get("jobId") or "").strip()
        if not job_id:
            raise web.HTTPBadRequest(text="jobId is required")
        asset_ids = body.get("assetIds")
        if asset_ids is not None and not isinstance(asset_ids, list):
            raise web.HTTPBadRequest(text="assetIds must be a list")
        pack_name = str(body.get("packName") or "").strip()
        approved_only = bool(body.get("approvedOnly", False))
        target_engine = str(body.get("targetEngine") or body.get("target_engine") or "").strip().lower()
        include_godot = bool(body.get("includeGodot", target_engine != "unity"))
        include_aseprite = bool(body.get("includeAseprite", True))
        include_unity = bool(body.get("includeUnity", target_engine == "unity"))
        godot_res_root = str(body.get("godotResRoot") or "").strip()
        trim_atlas = bool(body.get("trimAtlas", body.get("trim_atlas", False)))
        power_of_two = bool(body.get("powerOfTwo", body.get("power_of_two", False)))
        raw_px = body.get("pixelCrisp") if "pixelCrisp" in body else body.get("pixel_crisp")
        pixel_crisp = bool(raw_px) if raw_px is not None else None
        res = await asyncio.to_thread(
            _export_pack_sync,
            job_id,
            asset_ids,
            pack_name,
            approved_only,
            include_godot,
            include_aseprite,
            godot_res_root,
            include_unity,
            trim_atlas,
            power_of_two,
            pixel_crisp,
        )
        return web.json_response(res)

    @routes.get("/api/packs")
    async def api_packs(_req: web.Request) -> web.Response:
        packs = await asyncio.to_thread(_list_packs_sync)
        return web.json_response({"packs": packs})

    @routes.get("/api/packs/{pack_id}/godot_sync_manifest")
    async def api_pack_godot_sync_manifest(req: web.Request) -> web.Response:
        pack_id = req.match_info["pack_id"]
        res = await asyncio.to_thread(_build_pack_sync_manifest_sync, pack_id)
        return web.json_response(res)

    @routes.get("/api/packs/{pack_id}/files/{rel_path:.*}")
    async def api_pack_sync_file(req: web.Request) -> web.Response:
        pack_id = req.match_info["pack_id"]
        rel_path = req.match_info["rel_path"]
        blob, ctype = await asyncio.to_thread(_read_pack_sync_file_sync, pack_id, rel_path)
        return web.Response(body=blob, headers={"Content-Type": ctype, "Cache-Control": "no-store"})

    @routes.get("/api/projects/{project_id}/godot_sync_manifest")
    async def api_project_godot_sync_manifest(req: web.Request) -> web.Response:
        pid = req.match_info["project_id"]
        try:
            res = await asyncio.to_thread(_build_project_sync_manifest_sync, pid)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/integrations/godot4_plugin.zip")
    async def api_download_godot4_plugin(_req: web.Request) -> web.Response:
        blob = await asyncio.to_thread(_build_godot4_plugin_zip_bytes)
        return web.Response(
            body=blob,
            headers={
                "Content-Type": "application/zip",
                "Content-Disposition": 'attachment; filename="game_asset_studio_sync_godot4.zip"',
            },
        )

    @routes.post("/api/packs/validate")
    async def api_validate_pack(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        pack_id = str(body.get("packId") or body.get("pack_id") or body.get("filename") or "").strip()
        if not pack_id:
            raise web.HTTPBadRequest(text="pack_id or filename is required")
        fname = pack_id if pack_id.endswith(".zip") else f"{pack_id}.zip"
        zp = _safe_pack_zip_path(fname)
        if not zp.is_file():
            raise web.HTTPNotFound(text=f"Exported pack not found: {fname}")
        try:
            res = await asyncio.to_thread(export_validator.validate_export_pack, zp)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        return web.json_response(res)

    @routes.get("/api/packs/{filename}")
    async def download_pack(req: web.Request) -> web.FileResponse:
        zp = _safe_pack_zip_path(req.match_info["filename"])
        if not zp.is_file():
            raise web.HTTPNotFound(text="Exported pack not found")
        return web.FileResponse(
            zp,
            headers={"Content-Disposition": f'attachment; filename="{zp.name}"'},
        )

    @routes.get("/api/profiles")
    async def list_profiles_api(_req: web.Request) -> web.Response:
        profiles = await asyncio.to_thread(_list_profiles)
        return web.json_response({"profiles": profiles})

    @routes.get("/api/profiles/{filename}")
    async def get_profile(req: web.Request) -> web.Response:
        prof_path = _safe_profile_path(req.match_info["filename"])
        if not prof_path.is_file():
            raise web.HTTPNotFound(text="Profile not found")
        data = json.loads(prof_path.read_text(encoding="utf-8"))
        return web.json_response({**data, "file": prof_path.name, "builtin": prof_path.name in BUILTIN_PROFILES})

    @routes.post("/api/profiles")
    async def save_profile(req: web.Request) -> web.Response:
        body = await _read_json_dict(req)
        raw_name = str(body.get("profileName") or "").strip()
        if not raw_name:
            raise web.HTTPBadRequest(text="profileName is required")
        slug = _sanitize_slug(raw_name.lower(), "custom_profile")
        file_name = f"{slug}.json"
        prof_path = _safe_profile_path(file_name)

        quant = str(body.get("quant") or "auto").strip().lower()
        if quant not in {"auto", "nvfp4", "q4", "q6"}:
            raise web.HTTPBadRequest(text=f"Unsupported quant: {quant}")
        raw_cut = str(body.get("cutout") or "birefnet").strip().lower()
        cutout = {"rembg": "birefnet", "colorkey": "black_flood", "black": "black_flood"}.get(raw_cut, raw_cut)
        if cutout not in {"birefnet", "black_flood", "none"}:
            raise web.HTTPBadRequest(text=f"Unsupported cutout: {cutout}")

        def _clamp_int(key: str, default: int, lo: int, hi: int) -> int:
            val = int(body.get(key) if body.get(key) is not None else default)
            if val < lo or val > hi:
                raise web.HTTPBadRequest(text=f"{key} must be between {lo} and {hi}")
            return val

        def _clamp_float(key: str, default: float, lo: float, hi: float) -> float:
            val = float(body.get(key) if body.get(key) is not None else default)
            if val < lo or val > hi:
                raise web.HTTPBadRequest(text=f"{key} must be between {lo} and {hi}")
            return val

        steps = _clamp_int("steps", 20, 4, 50)
        cfg = _clamp_float("cfg", 3.5, 1.0, 10.0)
        easy_cache = _clamp_float("easyCache", 0.15, 0.0, 0.5)
        width = _clamp_int("width", 768, 256, 1536)
        height = _clamp_int("height", 768, 256, 1536)
        export_size = _clamp_int("exportSize", 384, 64, 1024)
        pad_margin = _clamp_int("padMargin", 16, 0, 128)
        pixel_grid = _clamp_int("pixelArtGrid", 0, 0, 256)

        no_lightning = bool(body.get("noLightning")) if body.get("noLightning") is not None else (steps >= 12)
        data: dict[str, Any] = {
            "profileName": slug,
            "description": str(body.get("description") or "").strip(),
            "mode": str(body.get("mode") or "concept").strip() or "concept",
            "quant": quant,
            "noLightning": no_lightning,
            "easyCache": easy_cache,
            "steps": steps,
            "cfg": cfg,
            "width": width,
            "height": height,
            "cutout": cutout,
            "exportSize": export_size,
            "padMargin": pad_margin,
            "pixelArtGrid": pixel_grid,
            "stylePrefix": str(body.get("stylePrefix") or "").strip(),
            "negativePrompt": str(body.get("negativePrompt") or "").strip(),
        }
        asset_category = str(body.get("assetCategory") or "").strip()
        if asset_category:
            data["assetCategory"] = asset_category
        camera_lock = str(body.get("cameraLock") or "").strip()
        if camera_lock:
            data["cameraLock"] = camera_lock
        negative_lock = str(body.get("negativeLock") or "").strip()
        if negative_lock:
            data["negativeLock"] = negative_lock
        raw_anchor = str(body.get("anchor") or "").strip().lower()
        if raw_anchor:
            if raw_anchor not in {"center", "bottom-center"}:
                raise web.HTTPBadRequest(text=f"Unsupported anchor: {raw_anchor}")
            data["anchor"] = raw_anchor
        if body.get("pixelColors") is not None:
            data["pixelColors"] = _clamp_int("pixelColors", 48, 8, 256)
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        prof_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        profiles = await asyncio.to_thread(_list_profiles)
        await state.broadcast("profiles_list", profiles)
        return web.json_response({"ok": True, "file": file_name, "profile": data})

    @routes.delete("/api/profiles/{filename}")
    async def delete_profile(req: web.Request) -> web.Response:
        prof_path = _safe_profile_path(req.match_info["filename"])
        if prof_path.name in BUILTIN_PROFILES:
            raise web.HTTPBadRequest(text="Built-in style profiles cannot be deleted")
        if not prof_path.is_file():
            raise web.HTTPNotFound(text="Profile not found")
        prof_path.unlink()
        profiles = await asyncio.to_thread(_list_profiles)
        await state.broadcast("profiles_list", profiles)
        return web.json_response({"ok": True})

    @routes.post("/api/cancel")
    async def api_cancel(req: web.Request) -> web.Response:
        cancel_all = False
        expected_job_id = ""
        expected_project_id = ""
        if req.can_read_body:
            raw = await req.text()
            if raw.strip():
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise web.HTTPBadRequest(text=f"Invalid JSON body: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise web.HTTPBadRequest(text="JSON body must be an object")
                cancel_all = bool(parsed.get("cancelAll") or parsed.get("cancel_all"))
                expected_job_id = str(
                    parsed.get("jobId")
                    or parsed.get("job_id")
                    or parsed.get("expectedJobId")
                    or parsed.get("expected_job_id")
                    or ""
                ).strip()
                expected_project_id = str(
                    parsed.get("projectId") or parsed.get("project_id") or ""
                ).strip()

        cancelled_items: list[tuple[str, list[str]]] = []
        cleared_stuck_job = False
        cancelled_active_now = False
        cancelled_queued_count = 0
        captured_token: str | None = None
        captured_kind = ""
        async with state.job_lock:
            running_items = [it for it in state.queue_items if it.get("status") == "running"]
            active_jid = str(
                (running_items[0].get("job_id") if running_items else None)
                or (state.job.get("job_id") if state.job.get("running") else "")
                or ""
            )
            active_pid = str(
                (running_items[0].get("project_id") if running_items else None)
                or (state.job.get("project_id") if state.job.get("running") else "")
                or ""
            )
            has_active = bool(state.job.get("running") or running_items or state.active_proc is not None)
            if not cancel_all:
                if expected_job_id:
                    if has_active and active_jid != expected_job_id:
                        raise web.HTTPConflict(
                            text=json.dumps(
                                {
                                    "ok": False,
                                    "error": "active_job_mismatch",
                                    "message": (
                                        f"Active job '{active_jid}' (project '{active_pid or 'none'}') "
                                        f"does not match expected job_id '{expected_job_id}'; refusing to cancel another job."
                                    ),
                                    "active_job_id": active_jid or None,
                                    "active_job_project_id": active_pid or None,
                                }
                            ),
                            content_type="application/json",
                        )
                    if has_active and expected_project_id and active_pid != expected_project_id:
                        raise web.HTTPConflict(
                            text=json.dumps(
                                {
                                    "ok": False,
                                    "error": "active_project_mismatch",
                                    "message": (
                                        f"Active job '{active_jid}' belongs to project '{active_pid or 'none'}', "
                                        f"not '{expected_project_id}'."
                                    ),
                                    "active_job_id": active_jid or None,
                                    "active_job_project_id": active_pid or None,
                                }
                            ),
                            content_type="application/json",
                        )
                elif expected_project_id:
                    if has_active and active_pid != expected_project_id:
                        raise web.HTTPConflict(
                            text=json.dumps(
                                {
                                    "ok": False,
                                    "error": "active_project_mismatch",
                                    "message": (
                                        f"Active job '{active_jid}' belongs to project '{active_pid or 'none'}', "
                                        f"not '{expected_project_id}'; refusing to cancel another project's active job."
                                    ),
                                    "active_job_id": active_jid or None,
                                    "active_job_project_id": active_pid or None,
                                }
                            ),
                            content_type="application/json",
                        )

            if not expected_job_id and not expected_project_id:
                cancel_active = bool(has_active)
            elif expected_job_id:
                cancel_active = bool(
                    has_active
                    and active_jid == expected_job_id
                    and (not expected_project_id or active_pid == expected_project_id)
                )
            else:
                cancel_active = bool(has_active and active_pid == expected_project_id)

            target_proc: asyncio.subprocess.Process | None = None
            now = time.time()
            if cancel_active:
                state._cancel_requested = True
                target_proc = state.active_proc
                captured_token = state.active_run_token
                captured_kind = str(state.job.get("kind") or "").strip().lower()
                cancelled_active_now = bool(has_active)
                if target_proc is None:
                    for it in state.queue_items:
                        if it.get("status") == "running":
                            it["status"] = "cancelled"
                            it["ended_at"] = now
                            it["error"] = "Cancelled by user"
                            cancelled_items.append((str(it.get("kind") or ""), list(it.get("extra_args") or [])))
                    if state.job.get("running") or cancelled_items:
                        state.job["running"] = False
                        state.job["stage"] = "cancelled"
                        state.job["stage_detail"] = "Cancelled by user"
                        state.job["exit_code"] = -1
                        state.job["error"] = None
                        cleared_stuck_job = True
            if cancel_all:
                for it in state.queue_items:
                    if it.get("status") != "queued":
                        continue
                    if expected_project_id and str(it.get("project_id") or "").strip() != expected_project_id:
                        continue
                    if expected_job_id and not expected_project_id and str(it.get("job_id") or "").strip() != expected_job_id:
                        continue
                    it["status"] = "cancelled"
                    it["ended_at"] = now
                    cancelled_queued_count += 1
                    cancelled_items.append((str(it.get("kind") or ""), list(it.get("extra_args") or [])))
            await state._save_queue_state_async()
            q_snap = state.queue_snapshot()
        await state.broadcast("queue", q_snap)
        if cleared_stuck_job:
            await state.broadcast("job", state.job)

        if cancelled_items:
            rec_kinds: set[str] = set()
            for ck, cargs in cancelled_items:
                rk = await asyncio.to_thread(
                    _reconcile_kit_status_for_job_sync, ck, cargs, "cancelled", "Cancelled by user"
                )
                if rk:
                    rec_kinds.add(rk)
            if rec_kinds:
                await _broadcast_reconciled_kinds(state, rec_kinds)

        if cancel_active:
            still_same_run = True
            async with state.job_lock:
                if captured_token is not None and state.active_run_token != captured_token:
                    still_same_run = False
            if still_same_run:
                if state.http and captured_kind != "audio_kit":
                    try:
                        async with state.http.post(f"{COMFYUI_URL}/interrupt", timeout=aiohttp.ClientTimeout(total=3)):
                            pass
                        if cancel_all and (not expected_project_id):
                            async with state.http.post(
                                f"{COMFYUI_URL}/queue",
                                json={"clear": True},
                                timeout=aiohttp.ClientTimeout(total=3),
                            ):
                                pass
                    except Exception:
                        pass
                await _terminate_process_tree(target_proc)
                if captured_kind == "audio_kit":
                    await _unload_audio_service_best_effort(state)
                if target_proc is not None and target_proc is state.warm_worker_proc:
                    state.warm_worker_proc = None
                if not state.job["running"]:
                    state.job["stage"] = "cancelled"
                    state.job["stage_detail"] = "Cancelled by user"
                    await state.broadcast("job", state.job)
        return web.json_response(
            {
                "ok": True,
                "cancelled_active": cancelled_active_now,
                "cancelled_queued_count": cancelled_queued_count,
                "queue": state.queue_snapshot(),
            }
        )

    @routes.post("/api/comfy/interrupt")
    async def api_comfy_interrupt(req: web.Request) -> web.Response:
        clear_queue = False
        try:
            if req.can_read_body:
                raw = await req.text()
                if raw.strip():
                    body = json.loads(raw)
                    if isinstance(body, dict):
                        clear_queue = bool(body.get("clearQueue") or body.get("clear_queue"))
        except Exception:
            clear_queue = False
        interrupted = False
        cleared = False
        if state.http:
            try:
                async with state.http.post(f"{COMFYUI_URL}/interrupt", timeout=aiohttp.ClientTimeout(total=3)) as resp:
                    interrupted = resp.status < 400
                if clear_queue:
                    async with state.http.post(
                        f"{COMFYUI_URL}/queue",
                        json={"clear": True},
                        timeout=aiohttp.ClientTimeout(total=3),
                    ) as qresp:
                        cleared = qresp.status < 400
            except Exception:
                pass
        return web.json_response({"ok": True, "interrupted": interrupted, "queue_cleared": cleared})

    app = web.Application(client_max_size=MAX_REQUEST_BODY_BYTES, middlewares=[_origin_csrf_middleware])
    app.add_routes(routes)

    async def on_startup(_app: web.Application) -> None:
        JOBS_ROOT.mkdir(parents=True, exist_ok=True)
        PACKS_ROOT.mkdir(parents=True, exist_ok=True)
        PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
        PROJECT_SNAPSHOTS_ROOT.mkdir(parents=True, exist_ok=True)
        UI_KITS_ROOT.mkdir(parents=True, exist_ok=True)
        UI_LAYOUTS_ROOT.mkdir(parents=True, exist_ok=True)
        AUDIO_KITS_ROOT.mkdir(parents=True, exist_ok=True)
        VOICE_IDENTITIES_ROOT.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(_reconcile_orphan_kits_sync, state.queue_items)
        state.http = aiohttp.ClientSession()
        state.tasks.append(asyncio.create_task(state.telemetry_loop()))
        state.tasks.append(asyncio.create_task(state.comfy_ws_loop()))
        state.tasks.append(asyncio.create_task(state.queue_worker_loop()))
        if not state.queue_paused and any(it.get("status") == "queued" for it in state.queue_items):
            state.queue_event.set()

    async def on_cleanup(_app: web.Application) -> None:
        await library.close()
        for t in state.tasks:
            t.cancel()
        await state._terminate_warm_worker()
        if state.http:
            await state.http.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main() -> None:
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    PACKS_ROOT.mkdir(parents=True, exist_ok=True)
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    PROJECT_SNAPSHOTS_ROOT.mkdir(parents=True, exist_ok=True)
    UI_KITS_ROOT.mkdir(parents=True, exist_ok=True)
    UI_LAYOUTS_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIO_KITS_ROOT.mkdir(parents=True, exist_ok=True)
    VOICE_IDENTITIES_ROOT.mkdir(parents=True, exist_ok=True)
    state = StudioState()
    app = build_app(state)
    def listening(message: str) -> None:
        print(message, flush=True)
        if os.environ.get("STUDIO_OPEN_MODEL_LIBRARY") == "1":
            import webbrowser
            url = f"http://127.0.0.1:{STUDIO_PORT}/models"
            threading.Thread(target=webbrowser.open_new_tab, args=(url,), daemon=True).start()

    web.run_app(app, host=os.environ.get("STUDIO_BIND_HOST", "0.0.0.0"), port=STUDIO_PORT,
                access_log=None, print=listening)


if __name__ == "__main__":
    main()
