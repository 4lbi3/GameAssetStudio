#!/usr/bin/env python3
"""Zero-dependency MCP stdio server for GameAssetStudio."""
from __future__ import annotations

import base64
import http.client
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

STUDIO_URL = os.environ.get("GAME_ASSET_STUDIO_URL", "http://127.0.0.1:8190").rstrip("/")
HTTP_TIMEOUT = float(os.environ.get("GAME_ASSET_STUDIO_TIMEOUT", "300"))
SERVER_NAME = "game-asset-studio"
SERVER_VERSION = "1.0.0"
SUPPORTED_PROTOCOL_VERSIONS = {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}
_CONN_LOCAL = threading.local()
_KEEPALIVE_MAX_IDLE_S = 25.0


def _get_keepalive_conn(base_url: str) -> tuple[http.client.HTTPConnection, str]:
    parsed = urlsplit(base_url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_prefix = parsed.path.rstrip("/")
    key = (scheme, host, port, float(HTTP_TIMEOUT))
    now = time.monotonic()
    cached = getattr(_CONN_LOCAL, "entry", None)
    if cached is not None and cached[0] == key and (now - cached[2]) <= _KEEPALIVE_MAX_IDLE_S:
        _CONN_LOCAL.entry = (key, cached[1], now)
        return cached[1], base_prefix
    if cached is not None:
        try:
            cached[1].close()
        except Exception:
            pass
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=HTTP_TIMEOUT)
    _CONN_LOCAL.entry = (key, conn, now)
    return conn, base_prefix


def _reset_keepalive_conn() -> None:
    cached = getattr(_CONN_LOCAL, "entry", None)
    if cached is not None:
        try:
            cached[1].close()
        except Exception:
            pass
        _CONN_LOCAL.entry = None


def _http_json(path: str, method: str = "GET", body: Any = None) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    idempotent_method = method.upper() in ("GET", "HEAD", "OPTIONS")
    headers = {
        "Accept": "application/json",
        "X-Studio-Actor": "mcp_agent",
        "Connection": "keep-alive" if idempotent_method else "close",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"

    last_exc: Exception | None = None
    for attempt in range(2):
        if not idempotent_method:
            _reset_keepalive_conn()
        conn, base_prefix = _get_keepalive_conn(STUDIO_URL)
        req_path = f"{base_prefix}{path}" if base_prefix else path
        try:
            conn.request(method, req_path, body=data, headers=headers)
            resp = conn.getresponse()
            raw_bytes = resp.read()
            raw = raw_bytes.decode("utf-8", errors="replace")
            if resp.status >= 400:
                detail = raw.strip()
                raise RuntimeError(f"HTTP {resp.status} from {method} {path}: {detail or resp.reason}")
            return json.loads(raw) if raw.strip() else {}
        except (http.client.HTTPException, BrokenPipeError, ConnectionResetError, TimeoutError, OSError) as exc:
            last_exc = exc
            _reset_keepalive_conn()
            if (
                attempt == 0
                and idempotent_method
                and isinstance(exc, (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError))
            ):
                continue
            reason = getattr(exc, "strerror", None) or str(exc)
            raise RuntimeError(
                f"GameAssetStudio dashboard is unreachable at {STUDIO_URL} ({reason}). "
                "Start Docker containers with Start-Studio.cmd or `docker compose up -d`."
            ) from exc
        finally:
            if not idempotent_method:
                _reset_keepalive_conn()
    raise RuntimeError(f"GameAssetStudio dashboard is unreachable at {STUDIO_URL} ({last_exc}).")


STYLE_GUIDE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Project Art Style Bible configuration controlling palette, shading, outlines, camera notes, and prompt guardrails.",
    "properties": {
        "art_direction": {"type": "string"},
        "lighting": {"type": "string"},
        "proportions": {"type": "string"},
        "materials": {"type": "string"},
        "camera_notes": {"type": "string"},
        "negative_guardrails": {"type": "string"},
        "shading_style": {
            "type": "string",
            "enum": ["auto", "painted", "cel_shaded", "flat_vector", "pixel_clustered"],
            "description": "Allowed shading modes: auto, painted, cel_shaded, flat_vector, pixel_clustered.",
        },
        "line_style": {
            "type": "string",
            "enum": ["none", "crisp_dark_ink", "colored_outline", "rim_contrast", "pixel_outline"],
            "description": "Allowed line styles: none, crisp_dark_ink, colored_outline, rim_contrast, pixel_outline.",
        },
        "outline_mode": {
            "type": "string",
            "enum": ["outer", "rim_light", "auto_dark"],
            "description": "Allowed outline modes: outer, rim_light, auto_dark.",
        },
        "style_strength": {
            "type": "string",
            "enum": ["subtle", "balanced", "strict"],
            "description": "Allowed style injection strengths: subtle, balanced, strict.",
        },
        "outline_px": {"type": "integer", "minimum": 0, "maximum": 8},
        "outline_color": {"type": "string"},
        "palette_lock_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "use_style_references": {"type": "boolean"},
        "style_lora": {"type": "string"},
        "style_lora_strength": {"type": "number", "minimum": 0.0, "maximum": 2.0},
        "subject_rules": {
            "type": "object",
            "additionalProperties": {"type": "string"},
            "description": "Optional per-subject-type directives (e.g. human, creature, environment) so monster traits do not bleed onto humans.",
        },
    },
    "additionalProperties": True,
}


TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_studio_status",
        "description": "Check GameAssetStudio telemetry, RTX GPU/VRAM status, ComfyUI readiness, active batch job, FIFO queue state, and exported packs.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "list_profiles",
        "description": "List all available still generation style profiles (built-in and custom) with resolution, export size, steps, and quant metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_profile",
        "description": "Fetch the full JSON configuration of a style profile (including stylePrefix, negativePrompt, cutout mode, and dimensions).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Profile filename, e.g. hd2d_monster_sprite.json"},
            },
            "required": ["filename"],
            "additionalProperties": False,
        },
    },
    {
        "name": "save_profile",
        "description": "Create or overwrite a reusable custom style profile JSON (resolution, cutout mode, pixel grid, pixel_colors, style_prefix, negative_prompt, anchor).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile_name": {"type": "string", "description": "Profile slug (saved as `<slug>.json`)."},
                "description": {"type": "string", "default": ""},
                "mode": {"type": "string", "enum": ["concept", "style", "variant", "fast"], "default": "concept"},
                "quant": {"type": "string", "enum": ["auto", "nvfp4", "q4", "q6"], "default": "nvfp4"},
                "no_lightning": {"type": "boolean"},
                "easy_cache": {"type": "number", "minimum": 0.0, "maximum": 0.5, "default": 0.15},
                "steps": {"type": "integer", "minimum": 4, "maximum": 50, "default": 20},
                "cfg": {"type": "number", "minimum": 1.0, "maximum": 10.0, "default": 3.5},
                "width": {"type": "integer", "minimum": 256, "maximum": 1536, "default": 768},
                "height": {"type": "integer", "minimum": 256, "maximum": 1536, "default": 768},
                "cutout": {"type": "string", "enum": ["birefnet", "black_flood", "none"], "default": "birefnet"},
                "export_size": {"type": "integer", "minimum": 64, "maximum": 1024, "default": 384},
                "pad_margin": {"type": "integer", "minimum": 0, "maximum": 128, "default": 16},
                "pixel_art_grid": {"type": "integer", "minimum": 0, "maximum": 256, "default": 0},
                "pixel_colors": {"type": "integer", "minimum": 8, "maximum": 256, "default": 48},
                "anchor": {"type": "string", "enum": ["center", "bottom-center"]},
                "asset_category": {"type": "string", "default": ""},
                "style_prefix": {"type": "string", "default": ""},
                "negative_prompt": {"type": "string", "default": ""},
                "camera_lock": {"type": "string", "default": ""},
                "negative_lock": {"type": "string", "default": ""},
            },
            "required": ["profile_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_stills",
        "description": "Queue a stills batch job (runs immediately if idle, or enqueues into the persistent FIFO queue). Enforces safety limit above 24 items unless confirm_large_batch=true.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompts": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Prompts in `asset_name: visual description` format, either newline-separated text or list of lines.",
                },
                "profile": {"type": "string", "default": "hd2d_monster_sprite.json"},
                "tier": {
                    "type": "string",
                    "enum": ["pbr20", "lightning8", "fast"],
                    "default": "pbr20",
                    "description": "Generation quality/speed tier: pbr20 (NVFP4 20-step), lightning8 (8-step), or fast (FLUX.2 klein 4-step rapid scouting/icons).",
                },
                "job_name": {"type": "string", "default": "mcp_batch"},
                "seed": {"type": "integer", "default": 9601},
                "batch_size": {"type": "integer", "minimum": 1, "maximum": 8},
                "auto_reroll": {"type": "integer", "minimum": 0, "maximum": 3, "default": 1},
                "confirm_large_batch": {"type": "boolean", "default": False},
                "project_id": {"type": "string", "description": "Optional project workspace ID to auto-link this job to."},
                "use_project_style": {"type": "boolean", "default": True, "description": "Inject project Style Bible directives automatically when linked to a project."},
                "use_project_style_refs": {"type": "boolean", "default": True, "description": "Transfer visual style from pinned project reference images when available."},
                "exclude_materials": {"type": "boolean", "default": False, "description": "Omit project Style Bible material clauses (useful for unarmored creatures or props)."},
                "subject_type": {"type": "string", "description": "Optional explicit subject scope (e.g. 'human', 'creature', 'environment') for entity-scoped Style Bible filtering."},
                "width": {"type": "integer", "minimum": 256, "maximum": 1536, "description": "Optional generation width override (defaults to profile width)."},
                "height": {"type": "integer", "minimum": 256, "maximum": 1536, "description": "Optional generation height override (defaults to profile height)."},
                "steps": {"type": "integer", "minimum": 4, "maximum": 50, "description": "Optional sampling steps override."},
                "cfg": {"type": "number", "minimum": 1.0, "maximum": 10.0, "description": "Optional CFG guidance scale override."},
                "easy_cache": {"type": "number", "minimum": 0.0, "maximum": 0.5, "description": "Optional EasyCache threshold override (0.0 disables, overrides profile default)."},
                "quant": {"type": "string", "enum": ["auto", "nvfp4", "q4", "q6"], "description": "Optional model quantization override (auto picks NVFP4 on Blackwell when installed, else GGUF Q4/Q6)."},
                "pixel_art_grid": {"type": "integer", "minimum": 0, "maximum": 640, "description": "Optional native pixel grid override (16..640; e.g. 320 or 480 for crisp pixel-native full-bleed backdrops)."},
                "pixel_colors": {"type": "integer", "minimum": 8, "maximum": 256, "description": "Optional OKLab pixel palette cap (8..256, default profile pixelColors or 48)."},
                "ref_job_id": {"type": "string", "description": "Optional source job_id for reference-locked Qwen-Edit still generation (must pair with ref_file)."},
                "ref_file": {"type": "string", "description": "Optional hero filename inside ref_job_id to lock character/object identity in generated poses or variants."},
            },
            "required": ["prompts"],
            "additionalProperties": False,
        },
    },
    {
        "name": "import_image_asset",
        "description": "Import a local photo or concept-art image (PNG/JPG/WEBP/BMP, or base64 payload) directly into a Studio job as a first-class still asset, optionally cropping a sub-region, running BiRefNet background removal, and snapping to a crisp pixel-art grid so save_character_identity, generate_character_kit, animate_sprite, and generate_directional_character can use it immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Local image path (.png/.jpg/.jpeg/.webp/.bmp, <= 20 MB) to read and base64-encode automatically."},
                "image_b64": {"type": "string", "description": "Raw or data-URI base64 image payload (used if file_path is omitted)."},
                "asset_name": {"type": "string", "default": "", "description": "Clean slug name for the imported asset (defaults to filename stem)."},
                "filename": {"type": "string", "default": ""},
                "job_name": {"type": "string", "default": ""},
                "project_id": {"type": "string", "description": "Optional project workspace ID to auto-link this imported asset job to."},
                "run_cutout": {"type": "boolean", "default": False, "description": "Run MIT BiRefNet background removal and sprite framing."},
                "export_size": {"type": "integer", "minimum": 0, "maximum": 2048, "default": 0, "description": "Target export size in pixels (0 preserves original resolution unless run_cutout is true, which defaults to 512)."},
                "pad_margin": {"type": "integer", "minimum": 0, "maximum": 128, "default": 16},
                "pixel_art_grid": {"type": "integer", "minimum": 0, "maximum": 256, "default": 0, "description": "Optional pixel-art downsampling grid (e.g. 64 or 96; 0 keeps full detail)."},
                "pixel_colors": {"type": "integer", "minimum": 8, "maximum": 256, "default": 48},
                "anchor": {"type": "string", "enum": ["center", "bottom-center"], "default": "bottom-center"},
                "crop_box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional [x1, y1, x2, y2] crop bounds (normalized 0..1 when all values <= 1.0, otherwise pixel coordinates).",
                },
                "cleanup_preset": {"type": "string", "enum": ["none", "preserve_authored_alpha", "auto", "birefnet"], "default": "none", "description": "Optional cleanup preset (`preserve_authored_alpha`, `auto`, `birefnet`, or `none`)."},
                "alpha_cutoff": {"type": "integer", "minimum": 0, "maximum": 240, "default": 8},
                "defringe_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.15},
                "strip_floor_shadow": {"type": "boolean", "default": False, "description": "Clean soft dark floor drop shadows below the feet without eroding footwear."},
                "notes": {"type": "string", "default": ""},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "import_sprite_sheet_animation",
        "description": "Import an externally generated multi-pose grid sprite sheet as a first-class native GameAssetStudio job_animation (with adaptive gutter slicing, constant-scale floor/rear-foot registration, conservative alpha cleanup, continuity QA, and optional 60Hz timeline/hitbox seeding).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Local sprite-sheet PNG/JPG/WEBP path (<= 20 MB)."},
                "image_b64": {"type": "string", "description": "Base64 sprite-sheet payload if file_path is omitted."},
                "sheets": {"type": "array", "items": {"type": "object"}, "description": "Optional multi-sheet input [{file_path?, image_b64?, cols, rows, frame_count?, explicit_rects?}] merged into one native animation."},
                "frame_paths": {"type": "array", "items": {"type": "string"}, "description": "Optional ordered list of local pre-sliced frame PNG paths merged into one native animation without extra grid slicing."},
                "frames_b64": {"type": "array", "items": {"type": "string"}, "description": "Optional ordered list of base64 pre-sliced frames."},
                "anim_name": {"type": "string", "description": "Animation clip slug (e.g. 'heavy_punch', 'idle')."},
                "cols": {"type": "integer", "minimum": 1, "maximum": 16},
                "rows": {"type": "integer", "minimum": 1, "maximum": 16},
                "frame_count": {"type": "integer", "minimum": 1, "maximum": 256},
                "job_name": {"type": "string", "default": ""},
                "project_id": {"type": "string", "description": "Optional project_id to attach this animation job to."},
                "cleanup_preset": {"type": "string", "enum": ["auto", "preserve_authored_alpha", "birefnet", "none"], "default": "auto"},
                "alpha_cutoff": {"type": "integer", "minimum": 0, "maximum": 240, "default": 8},
                "defringe_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.15},
                "strip_floor_shadow": {"type": "boolean", "default": False},
                "preserve_sparse_alpha": {"type": "boolean", "default": False, "description": "Set true for vanish/dissolve/dust clips so sparse flecks are not flagged as stray islands."},
                "adaptive_gutters": {"type": "boolean", "default": True},
                "explicit_rects": {"type": "array", "items": {}},
                "source_order": {"type": "array", "items": {"type": "integer"}},
                "anchor_mode": {"type": "string", "enum": ["bottom-center", "rear-foot", "center", "raw"], "default": "bottom-center"},
                "facing": {"type": "string", "enum": ["right", "left"], "default": "right"},
                "pixel_crisp": {"type": "boolean", "default": False},
                "custom_anchors": {"type": "object"},
                "target_cell_size": {"type": "integer", "minimum": 0, "maximum": 1024, "default": 0, "description": "0 keeps native constant-scale cell dimensions; 64..1024 normalizes cell size uniformly."},
                "pad_margin": {"type": "integer", "minimum": 0, "maximum": 64, "default": 4},
                "fps": {"type": "number", "minimum": 1, "maximum": 60, "default": 12},
                "tick_rate": {"type": "integer", "minimum": 12, "maximum": 120, "default": 60},
                "frame_durations_ticks": {"type": "array", "items": {"type": "integer"}},
                "phases": {"type": "array", "items": {"type": "string"}},
                "loop": {"type": "boolean", "default": True},
                "boxes": {"type": "array", "items": {"type": "object"}},
                "notes": {"type": "string", "default": ""},
            },
            "required": ["anim_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "render_animation_review",
        "description": "Render labeled contact sheets, 2x face-detail zoom strips, and normal + quarter-speed MP4 (or GIF fallback) review media for single or multi-layer synced animations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "anim_name": {"type": "string"},
                "layers": {"type": "array", "items": {"type": "object"}, "description": "Optional synced summon/effect layers [{job_id, anim_name, start_tick, offset_x, offset_y, scale, velocity_x_per_tick, z_index, hold_last}]."},
                "include_face_strip": {"type": "boolean", "default": True},
                "face_focus": {"description": "Head tracking mode: 'auto' (default upper-head bias), 'front' (leading head), 'center', or [cx, cy, size] normalized box."},
                "facing": {"type": "string", "enum": ["right", "left"], "default": "right"},
                "include_video": {"type": "boolean", "default": True},
                "normal_loops": {"type": "integer", "minimum": 0, "maximum": 6, "default": 2},
                "slow_loops": {"type": "integer", "minimum": 0, "maximum": 4, "default": 1},
                "slow_factor": {"type": "integer", "minimum": 2, "maximum": 8, "default": 4},
                "canvas_width": {"type": "integer", "minimum": 320, "maximum": 1920, "default": 896},
                "canvas_height": {"type": "integer", "minimum": 240, "maximum": 1080, "default": 640},
                "review_slug": {"type": "string", "default": ""},
                "include_image": {"type": "boolean", "default": True},
            },
            "required": ["job_id", "anim_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "upscale_animation_frames",
        "description": "Batch-upscale all frames of a job_animation uniformly (crisp_lanczos, pixel_epx, pixel_nearest, ai_detail, or esrgan) while keeping non-destructive backups and scaling anchors cleanly.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "anim_name": {"type": "string"},
                "scale_factor": {"type": "integer", "enum": [2, 4], "default": 2},
                "target_cell_size": {"type": "integer", "minimum": 0, "maximum": 1024, "default": 0},
                "mode": {"type": "string", "enum": ["crisp_lanczos", "pixel_epx", "pixel_nearest", "ai_detail", "esrgan"], "default": "crisp_lanczos"},
                "sharpen": {"type": "number", "minimum": 0.0, "maximum": 1.5, "default": 0.25},
                "denoise": {"type": "number", "minimum": 0.15, "maximum": 0.65, "default": 0.28},
                "tier": {"type": "string", "enum": ["fast8", "pbr20"], "default": "fast8"},
                "prompt": {"type": "string", "default": ""},
                "seed": {"type": "integer", "default": 43101},
                "simulate_offline": {"type": "boolean", "default": False},
                "wait_for_gpu_s": {"type": "number", "minimum": 0, "maximum": 120, "default": 0},
            },
            "required": ["job_id", "anim_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_jobs",
        "description": "List recent studio batch jobs and recently exported ZIP packs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 40, "default": 15},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_job_status",
        "description": "Get live execution status, FIFO queue state, and (when job_id is supplied) generated assets, edge-clip flags, review states, and local output paths.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Optional job_id to inspect full asset details, summary, and review counts."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "wait_for_job",
        "description": "Block/poll internally until a queued or active job_id finishes (or timeout_s expires before typical MCP RPC limits), then return its final status, generated file_paths, review counts, and log tail in a single turn.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "timeout_s": {"type": "number", "minimum": 5, "maximum": 600, "default": 120},
                "poll_interval_s": {"type": "number", "minimum": 0.2, "maximum": 10, "default": 3},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_job_contact_sheet",
        "description": "Render and inspect a labeled thumbnail contact sheet PNG of a job's stills and animations (with QA scores and review badges) returned directly as a native visual image + metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "max_items": {"type": "integer", "minimum": 1, "maximum": 32, "default": 16},
                "thumb_size": {"type": "integer", "minimum": 96, "maximum": 320, "default": 192},
                "include_image": {"type": "boolean", "default": True},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "set_review_status",
        "description": "Persist approval status (approved, rejected, or pending) and optional QA note in review.json for one or more assets in a job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "asset_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "Asset IDs such as `still:ember_fox` or `anim:ember_fox_idle`.",
                },
                "state": {"type": "string", "enum": ["approved", "rejected", "pending"]},
                "note": {"type": "string", "default": ""},
            },
            "required": ["job_id", "asset_ids", "state"],
            "additionalProperties": False,
        },
    },
    {
        "name": "reroll_or_promote",
        "description": "Queue a rerun of selected still names from an existing job: `reroll` shifts seeds (`+seed_offset`) keeping settings, while `promote_pbr` preserves winning seeds at 20-step PBR quality.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_job_id": {"type": "string"},
                "names": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "mode": {"type": "string", "enum": ["reroll", "promote_pbr"], "default": "reroll"},
                "seed_offset": {"type": "integer", "default": 1009},
                "batch_size": {"type": "integer", "minimum": 1, "maximum": 8},
                "auto_reroll": {"type": "integer", "minimum": 0, "maximum": 3, "default": 1},
            },
            "required": ["source_job_id", "names"],
            "additionalProperties": False,
        },
    },
    {
        "name": "animate_sprite",
        "description": "Queue a Wan 2.2 14B sprite-sheet animation job (4-48 frames with move-aware defaults) from an existing transparent cutout still. For 2-keyframe FLF2V pass end_job_id/end_file; for longer 20-48f fighting combos or multi-beat supers pass ordered keyframes (1-6 target poses chained seamlessly via FLF2V).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_job_id": {"type": "string"},
                "source_file": {"type": "string", "description": "Still PNG filename inside source_job_id, e.g. ember_fox_concept_nvfp4_s9801_rgba_384.png"},
                "end_job_id": {"type": "string", "description": "Optional job_id holding target end keyframe (defaults to source_job_id)."},
                "end_file": {"type": "string", "description": "Optional target keyframe PNG filename (e.g. attack_pose or defeated puddle) for FLF2V 2-keyframe animation."},
                "keyframes": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 6,
                    "description": "Optional ordered list of 1-6 target keyframes chained sequentially via Wan 2.2 FLF2V (ideal for 20-48f fighting combos/supers).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "job_id": {"type": "string", "description": "Optional job_id holding this keyframe (defaults to source_job_id)."},
                            "file": {"type": "string", "description": "Keyframe PNG filename inside job_id."},
                            "prompt": {"type": "string", "description": "Optional motion beat prompt for the segment ending at this keyframe."},
                        },
                        "required": ["file"],
                        "additionalProperties": False,
                    },
                },
                "return_to_start": {
                    "type": "boolean",
                    "description": "For multi-keyframe FLF2V chains, append a final recovery segment back to source_file (defaults true on attack/hurt, false on death/transition_one_way).",
                },
                "character_id": {"type": "string", "description": "Optional saved character identity ID for equipment/anatomy prompt locks."},
                "project_id": {"type": "string", "description": "Optional project workspace ID to auto-link this animation job to."},
                "preset": {"type": "string", "enum": ["idle", "walk_cycle", "turn180", "attack", "walk_around", "death", "hurt", "transition_one_way"], "default": "idle"},
                "prompt": {"type": "string", "default": ""},
                "seed": {"type": "integer", "default": 9701},
                "job_name": {"type": "string", "default": ""},
                "fps": {"type": "integer", "minimum": 4, "maximum": 30, "description": "Playback frames per second (4-30, default 12)."},
                "target_frames": {"type": "integer", "minimum": 4, "maximum": 48, "description": "Packed sprite sheet frame count (4-48; omitted uses move-aware defaults: hurt=6, idle=8, walk_cycle=10, attack=12, death=14, walk_around=16)."},
                "cell_size": {"type": "integer", "minimum": 64, "maximum": 512, "description": "Output sprite sheet cell width/height in pixels (64-512, default 256)."},
                "pixel_art_grid": {"type": "integer", "minimum": 0, "maximum": 256, "description": "Optional pixel-art downsampling grid per frame (0 disables, or e.g. 64/96/128)."},
                "pixel_colors": {"type": "integer", "minimum": 8, "maximum": 256, "description": "Palette color limit when pixel_art_grid > 0 (default 48)."},
                "loop_mode": {"type": "string", "enum": ["auto", "pingpong", "forward_loop"], "default": "auto"},
                "quality_tier": {"type": "string", "enum": ["lightning4", "pixel_high", "high20"], "default": "lightning4", "description": "lightning4 (512px 4-step fast), pixel_high (512px 16-step CFG 3.5 pixel-art tuned, ~2x faster than high20), or high20 (640px 20-step full precision)."},
                "easy_cache": {"type": "number", "minimum": 0.0, "maximum": 0.5, "description": "Optional Wan 2.2 EasyCache threshold override (0.0 disables)."},
                "motion_control": {"type": "string", "enum": ["auto", "fun_control", "vace", "none"], "default": "auto", "description": "Pose-guided Wan 2.2 Fun-Control mode (auto engages Two-Phase Fun-Control for bipedal actions and skips non-humanoid quadrupeds)."},
                "custom_pose_joints": {"type": "object", "description": "Optional single custom COCO-18/13-joint [x, y] dictionary from the interactive pose doll to drive Fun-Control/VACE motion."},
                "custom_pose_keyframes": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 6,
                    "description": "Optional list of 1-6 custom COCO-18 pose keyframes ({joints, t}) interpolated smoothly for Fun-Control/VACE.",
                    "items": {"type": "object"},
                },
                "wan_quant": {"type": "string", "enum": ["auto", "nvfp4", "fp8"], "default": "auto", "description": "Wan 2.2 UNET precision (auto uses Blackwell NVFP4 mixed weights when installed, else FP8)."},
                "sage_attention": {"type": "string", "enum": ["auto", "sdpa", "cuda_fp16", "triton"], "default": "auto", "description": "Selective Wan 2.2 SageAttention 2.x override (sdpa disables)."},
                "compile_backend": {"type": "string", "enum": ["none", "inductor", "cudagraphs"], "default": "none", "description": "Optional TorchCompileModel backend for steady-state Wan 2.2 batches."},
                "canonical_scale": {"type": "boolean", "description": "Optional canonical foot-to-head scale lock across walk/attack/jump/death presets."},
                "video_backend": {
                    "type": "string",
                    "enum": ["wan2.2", "minimax_h3", "ltx_video", "custom_workflow"],
                    "default": "wan2.2",
                    "description": "Local ComfyUI video backend: wan2.2 (default), minimax_h3 (MiniMax H3 video + synced stereo audio), ltx_video, or custom_workflow.",
                },
                "video_workflow_id": {"type": "string", "description": "Optional saved or bundled ComfyUI Export (API) workflow template ID."},
                "custom_workflow": {"type": "object", "description": "Optional inline ComfyUI Export (API) workflow JSON object."},
                "workflow_bindings": {"type": "object", "description": "Optional explicit node ID overrides ({start_image_node, end_image_node, prompt_node, negative_node})."},
                "video_model_overrides": {"type": "object", "description": "Optional checkpoint/VAE/CLIP filename overrides ({unet_name, clip_name, video_vae_name, audio_vae_name})."},
                "source_fps": {"type": "number", "minimum": 1, "maximum": 240, "description": "Optional explicit source frame rate for custom PNG-sequence workflows with synced audio (video containers auto-detect FPS and timestamps)."},
                "clean_stray_islands": {
                    "type": "string",
                    "enum": ["auto", "off", "strict"],
                    "default": "auto",
                    "description": "Detached alpha island cleanup: 'auto' keeps fire sparks, electricity, and crisp props while stripping faint matting ghosts (saving _sheet_uncleaned.png backup); 'off' keeps raw cutout; 'strict' strips all small islands.",
                },
                "sync_audio": {"type": "boolean", "default": True, "description": "Automatically attach synchronized stereo audio (e.g. MiniMax H3) onto the animation timeline at frame 0."},
            },
            "required": ["source_job_id", "source_file"],
            "additionalProperties": False,
        },
    },
    {
        "name": "batch_animate_sprites",
        "description": "Batch-enqueue multiple Wan 2.2 sprite animations (4-48 frames per item with move-aware defaults and optional multi-keyframe FLF2V chains) in a single two-phase High -> Low GPU job so 14B UNETs stay VRAM-resident across clips.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "source_job_id": {"type": "string"},
                            "source_file": {"type": "string"},
                            "end_job_id": {"type": "string"},
                            "end_file": {"type": "string"},
                            "keyframes": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 6,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "job_id": {"type": "string"},
                                        "file": {"type": "string"},
                                        "prompt": {"type": "string"},
                                    },
                                    "required": ["file"],
                                    "additionalProperties": False,
                                },
                            },
                            "return_to_start": {"type": "boolean"},
                            "character_id": {"type": "string"},
                            "preset": {"type": "string", "enum": ["idle", "walk_cycle", "turn180", "attack", "walk_around", "death", "hurt", "transition_one_way"], "default": "idle"},
                            "prompt": {"type": "string"},
                            "seed": {"type": "integer"},
                            "job_name": {"type": "string"},
                            "target_frames": {"type": "integer", "minimum": 4, "maximum": 48},
                            "fps": {"type": "integer", "minimum": 4, "maximum": 30},
                            "loop_mode": {"type": "string", "enum": ["auto", "pingpong", "forward_loop"]},
                            "motion_control": {"type": "string", "enum": ["auto", "fun_control", "vace", "none"]},
                            "custom_pose_joints": {"type": "object"},
                            "custom_pose_keyframes": {"type": "array", "minItems": 1, "maxItems": 6, "items": {"type": "object"}},
                            "easy_cache": {"type": "number", "minimum": 0.0, "maximum": 0.5},
                            "video_backend": {"type": "string", "enum": ["wan2.2", "minimax_h3", "ltx_video", "custom_workflow"]},
                            "video_workflow_id": {"type": "string"},
                            "custom_workflow": {"type": "object"},
                            "workflow_bindings": {"type": "object"},
                            "video_model_overrides": {"type": "object"},
                            "source_fps": {"type": "number", "minimum": 1, "maximum": 240},
                            "clean_stray_islands": {"type": "string", "enum": ["auto", "off", "strict"]},
                            "sync_audio": {"type": "boolean"},
                        },
                        "required": ["source_job_id", "source_file"],
                    },
                },
                "project_id": {"type": "string"},
                "job_name": {"type": "string", "default": "anim_batch"},
                "fps": {"type": "integer", "minimum": 4, "maximum": 30},
                "target_frames": {"type": "integer", "minimum": 4, "maximum": 48},
                "cell_size": {"type": "integer", "minimum": 64, "maximum": 512},
                "pixel_art_grid": {"type": "integer", "minimum": 0, "maximum": 256},
                "pixel_colors": {"type": "integer", "minimum": 8, "maximum": 256},
                "loop_mode": {"type": "string", "enum": ["auto", "pingpong", "forward_loop"]},
                "quality_tier": {"type": "string", "enum": ["lightning4", "pixel_high", "high20"], "default": "pixel_high"},
                "motion_control": {"type": "string", "enum": ["auto", "fun_control", "vace", "none"], "default": "auto"},
                "easy_cache": {"type": "number", "minimum": 0.0, "maximum": 0.5},
                "wan_quant": {"type": "string", "enum": ["auto", "nvfp4", "fp8"], "default": "auto"},
                "sage_attention": {"type": "string", "enum": ["auto", "sdpa", "cuda_fp16", "triton"], "default": "auto"},
                "compile_backend": {"type": "string", "enum": ["none", "inductor", "cudagraphs"], "default": "none"},
                "canonical_scale": {"type": "boolean"},
                "video_backend": {"type": "string", "enum": ["wan2.2", "minimax_h3", "ltx_video", "custom_workflow"]},
                "video_workflow_id": {"type": "string"},
                "custom_workflow": {"type": "object"},
                "workflow_bindings": {"type": "object"},
                "video_model_overrides": {"type": "object"},
                "source_fps": {"type": "number", "minimum": 1, "maximum": 240},
                "clean_stray_islands": {"type": "string", "enum": ["auto", "off", "strict"]},
                "sync_audio": {"type": "boolean"},
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_pack",
        "description": "Bundle ready sprites, sprite sheets, Godot 4 (.tres/.tscn) resources, Aseprite JSON, and pack_manifest.json into output/packs/<pack_id> and a downloadable ZIP archive.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "asset_ids": {"type": "array", "items": {"type": "string"}},
                "approved_only": {"type": "boolean", "default": False},
                "pack_name": {"type": "string", "default": ""},
                "target_engine": {"type": "string", "enum": ["", "godot4", "unity", "generic"], "default": ""},
                "include_godot": {"type": "boolean", "default": True},
                "include_unity": {"type": "boolean", "default": False},
                "include_aseprite": {"type": "boolean", "default": True},
                "godot_res_root": {"type": "string", "default": "", "description": "Optional Godot res:// target path, e.g. res://assets/creatures"},
                "trim_atlas": {"type": "boolean", "default": False, "description": "Trim transparent margins and bin-pack animation sheets into minimal atlases with Godot 4 AtlasTexture.margin."},
                "power_of_two": {"type": "boolean", "default": False, "description": "Round trimmed atlas dimensions up to power-of-two textures."},
                "pixel_crisp": {"type": "boolean", "description": "Override pixel-art nearest filtering & lossless Godot .import preset (auto-detected from profile if omitted)."},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_character_kit",
        "description": "Queue a reference-guided & identity-locked multi-pose Character Consistency Kit (RPG views + fighting keyframes) from a hero sprite using Qwen-Image-Edit-2511.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_job_id": {"type": "string"},
                "source_file": {"type": "string", "description": "Hero PNG filename inside source_job_id"},
                "character_id": {"type": "string", "description": "Optional saved character identity ID to lock horns, limbs, palette, and weapons across poses."},
                "poses": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "front",
                            "back",
                            "attack_pose",
                            "hurt_pose",
                            "idle_stance",
                            "guard_block",
                            "punch_strike",
                            "kick_strike",
                            "special_windup",
                            "monster_roar",
                            "ko_knockdown",
                        ],
                    },
                    "default": ["front", "back", "attack_pose"],
                },
                "tier": {"type": "string", "enum": ["fast8", "pbr20"], "default": "pbr20", "description": "Edit quality tier: pbr20 (20-step cfg=3.5, enforces negative prompts & full pose shifts) or fast8 (8-step cfg=1.0)."},
                "quant": {"type": "string", "enum": ["auto", "nvfp4", "q4", "q6"], "default": "auto", "description": "Qwen-Image-Edit quantization (auto prefers native Blackwell NVFP4 when installed)."},
                "seed": {"type": "integer", "default": 9801},
                "auto_reroll": {"type": "integer", "minimum": 0, "maximum": 3, "default": 1},
                "export_size": {"type": "integer", "minimum": 64, "maximum": 1024, "default": 384},
                "pixel_art_grid": {"type": "integer", "minimum": 0, "maximum": 256, "default": 0},
                "pixel_colors": {"type": "integer", "minimum": 8, "maximum": 256, "default": 48},
                "attack_archetype": {"type": "string", "enum": ["slash", "thrust", "cast_spell", "heavy_slam"]},
                "job_name": {"type": "string", "default": ""},
                "project_id": {"type": "string", "description": "Optional project workspace ID to auto-link this kit job to."},
                "subject_type": {"type": "string", "description": "Optional explicit subject scope (e.g. 'human', 'creature') for Style Bible & pose handling."},
                "use_project_style": {"type": "boolean", "default": True, "description": "Inject project Style Bible directives when linked to a project."},
                "auto_pose_guide": {"type": "boolean", "default": True, "description": "Render humanoid depth mannequin guides for humanoid fighting poses (automatically skipped for non-humanoid creatures)."},
                "pose_guide_prompt": {"type": "string", "default": "", "description": "Optional extra pose guidance text appended to targeted pose."},
                "pose_guide_target": {"type": "string", "default": "", "description": "Optional pose name to receive pose_guide_prompt/pose_guide_b64/pose_joints."},
                "pose_guide_b64": {"type": "string", "default": "", "description": "Optional custom base64 PNG pose guide for pose_guide_target."},
                "pose_joints": {"type": "object", "description": "Optional custom COCO-18 or 13-joint [x, y] dictionary from the interactive pose doll to render a depth/skeleton guide."},
            },
            "required": ["source_job_id", "source_file"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_asset_qa",
        "description": "Run deterministic sprite & animation QA (alpha cleanliness, pose delta, accent retention, overexposure flash, loop seam, foot slide) and persist qa_report.json. Technical QA requires human review for final approval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "force": {"type": "boolean", "default": False},
                "enable_vlm": {"type": "boolean", "default": False},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "save_character_identity",
        "description": "Create or update a persistent Character Identity Specification locking anatomy traits, held equipment, color palette, and negative locks for consistent pose kits and animations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character_id": {"type": "string"},
                "display_name": {"type": "string"},
                "hero_job_id": {"type": "string"},
                "hero_file": {"type": "string"},
                "species_archetype": {"type": "string", "default": ""},
                "anatomy_traits": {"type": "array", "items": {"type": "string"}, "default": []},
                "equipment": {"type": "array", "items": {"type": "string"}, "default": []},
                "worn_costume": {"type": "array", "items": {"type": "string"}, "default": [], "description": "Optional worn garments/costume pieces (apron, blouse, uniform, boots) kept on body, separate from held equipment."},
                "color_palette": {"type": "array", "items": {"type": "string"}, "default": []},
                "negative_locks": {"type": "array", "items": {"type": "string"}, "default": []},
                "project_id": {"type": "string", "description": "Optional project workspace ID to auto-link this character identity to."},
            },
            "required": ["character_id", "hero_job_id", "hero_file"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_character_identities",
        "description": "List all saved character identity specifications under output/characters/.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_character_identity",
        "description": "Fetch a saved character identity specification including extracted hero color signatures and anatomy/equipment locks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character_id": {"type": "string"},
            },
            "required": ["character_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "recommend_asset_review",
        "description": "Record a non-authoritative AI-agent QA recommendation (approve, reject, needs_review) without modifying human approval status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "asset_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "state": {"type": "string", "enum": ["approve", "reject", "needs_review"]},
                "note": {"type": "string", "default": ""},
            },
            "required": ["job_id", "asset_ids", "state"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_character_pack",
        "description": "Collect approved stills, Character Kit poses, and animations across multiple jobs into one ZIP pack with a combined Godot 4 SpriteFrames `.tres` resource containing all named animations (idle, attack, etc.).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "character_name": {"type": "string"},
                "character_id": {"type": "string", "default": ""},
                "sources": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "job_id": {"type": "string"},
                            "asset_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["job_id"],
                        "additionalProperties": False,
                    },
                },
                "approved_only": {"type": "boolean", "default": True},
                "target_engine": {"type": "string", "enum": ["", "godot4", "unity", "generic"], "default": ""},
                "include_godot": {"type": "boolean", "default": True},
                "include_unity": {"type": "boolean", "default": False},
                "include_aseprite": {"type": "boolean", "default": True},
                "godot_res_root": {"type": "string", "default": ""},
                "trim_atlas": {"type": "boolean", "default": False, "description": "Trim transparent margins and bin-pack animation sheets with Godot 4 AtlasTexture.margin."},
                "power_of_two": {"type": "boolean", "default": False},
                "pixel_crisp": {"type": "boolean"},
            },
            "required": ["character_name", "sources"],
            "additionalProperties": False,
        },
    },
    {
        "name": "manage_queue",
        "description": "Inspect, pause, resume, cancel active job, or remove a queued job from the persistent FIFO queue.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "pause", "resume", "cancel_active", "remove_queued"],
                },
                "job_id": {"type": "string", "description": "Required for `remove_queued`; recommended for `cancel_active` so you never cancel another agent's active job."},
                "project_id": {"type": "string", "description": "Optional project_id to filter `status`, guard `cancel_active` / `remove_queued` against touching another project's jobs, or scope `cancel_all` to this project only."},
                "cancel_all": {"type": "boolean", "default": False, "description": "Used with `cancel_active` to cancel queued items as well (scoped to `project_id` if provided)."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_project",
        "description": "Create a persistent game workspace project storing preferred art style profile, palette, target engine, perspective, resolution, and linked assets/jobs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "project_id": {"type": "string", "description": "Optional explicit safe ID slug; derived automatically from name if omitted."},
                "description": {"type": "string", "default": ""},
                "default_profile": {"type": "string", "default": ""},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "generic"], "default": "godot4"},
                "perspective": {"type": "string", "enum": ["2d_side", "top_down", "isometric", "ui_hud"], "default": "2d_side"},
                "default_resolution": {"type": "integer", "minimum": 64, "maximum": 1024, "default": 512},
                "palette": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "string"},
                    ],
                    "description": "List of hex colors (e.g. ['#E07A5F', '#3D405B']) or comma-separated string.",
                },
                "tags": {"type": "array", "items": {"type": "string"}, "default": []},
                "style_guide": STYLE_GUIDE_SCHEMA,
                "notes": {"type": "string", "default": ""},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_projects",
        "description": "List all saved GameAssetStudio workspace projects sorted by most recently updated.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_project",
        "description": "Fetch full metadata, palette, style settings, reference pointers, and linked job/character IDs for one project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_project",
        "description": "Update an existing workspace project's name, default profile, engine, perspective, resolution, palette, tags, references, or notes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "name": {"type": "string"},
                "description": {"type": "string"},
                "default_profile": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "generic"]},
                "perspective": {"type": "string", "enum": ["2d_side", "top_down", "isometric", "ui_hud"]},
                "default_resolution": {"type": "integer", "minimum": 64, "maximum": 1024},
                "palette": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "string"},
                    ],
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "style_guide": {"type": "object", "description": "Optional Project Art Style Bible settings."},
                "notes": {"type": "string"},
                "references": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "job_id": {"type": "string"},
                            "filename": {"type": "string"},
                            "character_id": {"type": "string"},
                            "label": {"type": "string"},
                        },
                        "additionalProperties": True,
                    },
                },
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "link_job_to_project",
        "description": "Attach or detach an existing generation job ID on a workspace project without deleting any underlying assets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "job_id": {"type": "string"},
                "action": {"type": "string", "enum": ["attach", "detach"], "default": "attach"},
            },
            "required": ["project_id", "job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_project_assets",
        "description": "List all generated assets across jobs linked to a workspace project with optional kind, review_state, and search filters plus approval_source provenance.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "kind": {"type": "string", "enum": ["still", "animation"]},
                "review_state": {"type": "string", "enum": ["approved", "pending", "rejected"]},
                "search": {"type": "string", "default": ""},
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_ui_kit",
        "description": "Generate an open-ended or preset-based modular UI kit (nine-slice structural PNGs + 0-N optional GPU icons + surface texture + multi-layout Godot/Generic bundle).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "preset": {"type": "string", "default": "custom"},
                "kit_id": {"type": "string"},
                "description": {"type": "string", "default": ""},
                "project_id": {"type": "string", "default": ""},
                "default_layout": {"type": "string", "enum": ["inventory", "hud", "dialogue", "main_menu"], "default": "inventory"},
                "surface_texture_prompt": {"type": "string"},
                "design_system": {"type": "object"},
                "ui_copy": {"type": "object"},
                "icons": {"type": "array", "items": {"type": "object"}},
                "generate_icons": {"type": "boolean", "default": True},
                "tier": {"type": "string", "enum": ["pbr20", "lightning8"], "default": "pbr20"},
                "seed": {"type": "integer", "default": 9901},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_ui_kits",
        "description": "List saved UI kits (optionally filtered by project_id) along with active starter and saved custom UI presets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "default": ""},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_ui_kit",
        "description": "Fetch full metadata, design system tokens, component statuses, QA results, and archived versions for a UI kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "revise_ui_kit",
        "description": "Create a version snapshot and revise design_system colors/geometry/layout/margins, add or remove icons, or regenerate targeted component_ids (with optional GPU icon regeneration via regenerate_gpu=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "design_system": {"type": "object"},
                "ui_copy": {"type": "object"},
                "default_layout": {"type": "string", "enum": ["inventory", "hud", "dialogue", "main_menu"]},
                "surface_texture_prompt": {"type": "string"},
                "add_icons": {"type": "array", "items": {"type": "object"}},
                "remove_icon_ids": {"type": "array", "items": {"type": "string"}},
                "component_ids": {"type": "array", "items": {"type": "string"}},
                "prompt_overrides": {"type": "object"},
                "regenerate_gpu": {"type": "boolean", "default": False},
                "tier": {"type": "string", "enum": ["pbr20", "lightning8"], "default": "pbr20"},
                "seed": {"type": "integer", "default": 10101},
                "reason": {"type": "string", "default": "Design revision"},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "review_ui_kit_component",
        "description": "Record an AI-agent recommendation (`mode='recommend'`, leaves human approval unchanged) or explicit review (`mode='review'`, attributed to mcp_agent) on UI-kit components.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "component_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "mode": {"type": "string", "enum": ["recommend", "review"], "default": "recommend"},
                "state": {"type": "string", "description": "`approve|reject|needs_review` for recommend; `approved|rejected|pending` for review."},
                "note": {"type": "string", "default": ""},
            },
            "required": ["kit_id", "component_ids", "state"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_ui_kit",
        "description": "Export a UI kit through an engine adapter (`godot4` for native Theme/Controls/scenes, `unity` for .png.meta + uGUI C# prefab builder, or `generic` for engine-independent PNG+JSON) as a downloadable ZIP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "generic"], "default": "godot4"},
                "approved_only": {"type": "boolean", "default": False},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "save_ui_preset",
        "description": "Save a reusable custom UI preset (design system, surface prompt, layout, ui_copy, and custom icons) so any game or project style can be reused later.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "preset_id": {"type": "string"},
                "description": {"type": "string", "default": ""},
                "default_layout": {"type": "string", "enum": ["inventory", "hud", "dialogue", "main_menu"], "default": "inventory"},
                "surface_texture_prompt": {"type": "string", "default": ""},
                "design_system": {"type": "object"},
                "ui_copy": {"type": "object"},
                "icons": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "delete_ui_preset",
        "description": "Delete a user-saved custom UI preset by preset_id (leaves built-in starters and existing generated UI kits intact).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset_id": {"type": "string"},
            },
            "required": ["preset_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "suggest_ui_style",
        "description": "Synthesize an editable UI Design System draft (geometry primitive, palette, material prompt, screen layout, copy, and sample icons) from a plain-English game brief.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "brief": {"type": "string"},
                "layout": {"type": "string", "enum": ["inventory", "hud", "dialogue", "main_menu"], "default": "inventory"},
            },
            "required": ["brief"],
            "additionalProperties": False,
        },
    },
    {
        "name": "suggest_world_kit",
        "description": "Synthesize an open-ended editable World Kit draft (perspective, tile size, primary/secondary terrain prompts, optional backdrop, and 0..N props) from any game brief.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "brief": {"type": "string"},
                "perspective": {"type": "string", "enum": ["top_down", "side_scroller", "isometric"], "default": "top_down"},
            },
            "required": ["brief"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_world_kit",
        "description": "Create and optionally queue GPU generation for a seamless World Kit (tiles, 4-bit 16-mask autotile atlas, isolated props, and parallax backdrop) with optional project link.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "kit_id": {"type": "string"},
                "project_id": {"type": "string"},
                "description": {"type": "string", "default": ""},
                "perspective": {"type": "string", "enum": ["top_down", "side_scroller", "isometric"], "default": "top_down"},
                "tile_size": {"type": "integer", "enum": [32, 64, 128, 256], "default": 128},
                "pixel_crisp": {"type": "boolean", "default": False},
                "collision_enabled": {"type": "boolean", "default": True},
                "primary_terrain_prompt": {"type": "string", "default": ""},
                "secondary_terrain_prompt": {"type": "string", "default": ""},
                "backdrop_prompt": {"type": "string", "default": ""},
                "props": {"type": "array", "items": {"type": "object"}},
                "only": {"type": "array", "items": {"type": "string"}},
                "generate_gpu": {"type": "boolean", "default": True},
                "tier": {"type": "string", "enum": ["pbr20", "lightning8"], "default": "pbr20"},
                "seed": {"type": "integer", "default": 12101},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_world_kits",
        "description": "List World Kits stored in Studio, optionally filtered by project_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_world_kit",
        "description": "Fetch full metadata, seamlessness/transparency QA scores, and review states for one World Kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "review_world_kit",
        "description": "Recommend (agent) or set user review status (approved/rejected/pending) on specific components inside a World Kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "component_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "state": {"type": "string"},
                "note": {"type": "string", "default": ""},
                "mode": {"type": "string", "enum": ["recommend", "review"], "default": "recommend"},
            },
            "required": ["kit_id", "component_ids", "state"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_world_kit",
        "description": "Export a World Kit as Godot 4 TileSet + TileMapLayer, Unity 2D Tilemap (.meta + C# importer), LDtk 1.5.3 (.ldtk), Tiled 1.10 (.tsx + .tmx), or engine-agnostic PNG + UV JSON pack.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "ldtk", "tiled", "generic"], "default": "godot4"},
                "approved_only": {"type": "boolean", "default": False},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "suggest_vfx_kit",
        "description": "Synthesize an open-ended editable VFX Flipbook draft (effect type, blend mode, frame count, FPS, loop, colors, and prompt) from any game brief.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "brief": {"type": "string"},
            },
            "required": ["brief"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_vfx_kit",
        "description": "Create and optionally queue GPU generation for a VFX Flipbook Studio effect (frames, spritesheet, GIF preview, and kinematics/loop QA).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "kit_id": {"type": "string"},
                "project_id": {"type": "string"},
                "description": {"type": "string", "default": ""},
                "effect_type": {"type": "string", "enum": ["burst", "slash", "aura_loop", "projectile", "smoke_plume"], "default": "burst"},
                "blend_mode": {"type": "string", "enum": ["additive", "alpha"], "default": "additive"},
                "generation_mode": {"type": "string", "enum": ["auto", "gpu_video", "fast_kinematics"], "default": "auto"},
                "frame_count": {"type": "integer", "enum": [6, 8, 12, 16], "default": 8},
                "frame_size": {"type": "integer", "enum": [64, 128, 256], "default": 256},
                "fps": {"type": "integer", "default": 16},
                "loop": {"type": "boolean", "default": False},
                "pixel_crisp": {"type": "boolean", "default": False},
                "atlas_layout": {"type": "string", "enum": ["strip", "compact", "pot_grid"], "default": "strip"},
                "primary_color": {"type": "string", "default": "#38BDF8"},
                "secondary_color": {"type": "string", "default": "#FDE68A"},
                "prompt": {"type": "string", "default": ""},
                "generate_gpu": {"type": "boolean", "default": True},
                "tier": {"type": "string", "enum": ["pbr20", "lightning8"], "default": "pbr20"},
                "seed": {"type": "integer", "default": 13101},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "batch_generate_vfx_kits",
        "description": "Create and micro-batch multiple VFX Flipbook Studio kits together so hero cores render in one combined Qwen batch instead of sequential 1-item jobs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kits": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 16,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "kit_id": {"type": "string"},
                            "description": {"type": "string"},
                            "effect_type": {"type": "string", "enum": ["burst", "slash", "aura_loop", "projectile", "smoke_plume"]},
                            "blend_mode": {"type": "string", "enum": ["additive", "alpha"]},
                            "generation_mode": {"type": "string", "enum": ["auto", "gpu_video", "fast_kinematics"]},
                            "frame_count": {"type": "integer", "enum": [6, 8, 12, 16]},
                            "frame_size": {"type": "integer", "enum": [64, 128, 256]},
                            "fps": {"type": "integer"},
                            "loop": {"type": "boolean"},
                            "pixel_crisp": {"type": "boolean"},
                            "atlas_layout": {"type": "string", "enum": ["strip", "compact", "pot_grid"]},
                            "primary_color": {"type": "string"},
                            "secondary_color": {"type": "string"},
                            "prompt": {"type": "string"},
                            "seed": {"type": "integer"},
                        },
                        "required": ["name"],
                    },
                },
                "project_id": {"type": "string"},
                "tier": {"type": "string", "enum": ["pbr20", "lightning8"], "default": "pbr20"},
                "generation_mode": {"type": "string", "enum": ["auto", "gpu_video", "fast_kinematics"], "default": "auto"},
            },
            "required": ["kits"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_vfx_kits",
        "description": "List VFX Flipbook kits stored in Studio, optionally filtered by project_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_vfx_kit",
        "description": "Fetch full metadata, kinematics/edge-clipping/loop QA metrics, and review state for one VFX Flipbook kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "review_vfx_kit",
        "description": "Recommend (agent) or set user review status (approved/rejected/pending) on a VFX Flipbook kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "state": {"type": "string"},
                "note": {"type": "string", "default": ""},
                "mode": {"type": "string", "enum": ["recommend", "review"], "default": "recommend"},
            },
            "required": ["kit_id", "state"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_vfx_kit",
        "description": "Export a VFX Flipbook kit as Godot 4 SpriteFrames + AnimatedSprite2D, Unity 2D (.png.meta + .anim + C# importer), or engine-agnostic spritesheet/frames + JSON pack.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "generic"], "default": "godot4"},
                "approved_only": {"type": "boolean", "default": False},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_sfx",
        "description": "Generate 1-5 takes of a self-contained game SFX using Stable Audio Open Small (commercial_indie), TangoFlux (non_commercial_research), or deterministic Procedural Synth (cc0_procedural), with frame-0 onset trim, LUFS normalization, -1dBTP limiting, and Audio QA.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "prompt": {"type": "string"},
                "engine": {"type": "string", "enum": ["stable_audio_open_small", "tangoflux", "procedural_synth"], "default": "stable_audio_open_small"},
                "duration_s": {"type": "number", "default": 1.8},
                "variants": {"type": "integer", "default": 3},
                "dsp_preset": {"type": "string", "enum": ["none", "retro_16bit", "heavy_sub_punch", "reverb_hall", "monster_growl", "spectral_echo", "radio_comms", "arcade_announcer"], "default": "none"},
                "loop": {"type": "boolean", "default": False},
                "seed": {"type": "integer", "default": 4201},
                "project_id": {"type": "string", "default": ""},
                "generate_gpu": {"type": "boolean", "default": True},
            },
            "required": ["name", "prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "batch_generate_sfx",
        "description": "Generate a themed multi-cue game SFX pack in a single FIFO audio job with ComfyUI GPU mutual exclusion and per-take Audio QA.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "cues": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 32,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "prompt": {"type": "string"},
                            "duration_s": {"type": "number"},
                            "dsp_preset": {"type": "string"},
                            "loop": {"type": "boolean"},
                        },
                        "required": ["name", "prompt"],
                    },
                },
                "engine": {"type": "string", "enum": ["stable_audio_open_small", "tangoflux", "procedural_synth"], "default": "stable_audio_open_small"},
                "variants": {"type": "integer", "default": 3},
                "project_id": {"type": "string", "default": ""},
                "generate_gpu": {"type": "boolean", "default": True},
            },
            "required": ["name", "cues"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_audio_kits",
        "description": "List Audio Studio SFX kits, optionally filtered by project_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_audio_kit",
        "description": "Fetch full metadata, takes, Audio QA metrics, and license_tier for one Audio Kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "review_audio_kit",
        "description": "Approve or reject an individual audio take inside an Audio Kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "take_id": {"type": "string"},
                "review_state": {"type": "string", "enum": ["pending", "approved", "rejected"]},
                "note": {"type": "string", "default": ""},
            },
            "required": ["kit_id", "take_id", "review_state"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_audio_pack",
        "description": "Export an Audio Kit as a Godot 4 audio pack (.ogg/.wav + .import sidecars + audio_manifest.json with license_tier + ZIP) or generic ZIP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "generic"], "default": "godot4"},
                "approved_only": {"type": "boolean", "default": False},
                "include_wav": {"type": "boolean", "default": True},
                "include_ogg": {"type": "boolean", "default": True},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
                "allow_non_commercial": {"type": "boolean", "default": False},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "lock_voice_anchor",
        "description": "Pin a generated Voice Identity audio take as its locked reference.wav anchor for zero-shot voice cloning consistency.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "voice_id": {"type": "string"},
                "kit_id": {"type": "string"},
                "take_id": {"type": "string"},
                "reference_text": {"type": "string", "default": ""},
            },
            "required": ["voice_id", "kit_id", "take_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "save_voice_identity",
        "description": "Save or update a persistent character Voice Identity (Qwen3-TTS VoiceDesign/Clone/Custom or Chatterbox/Turbo) with optional emotion defaults and reference audio.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "voice_id": {"type": "string"},
                "character_id": {"type": "string", "default": ""},
                "project_id": {"type": "string", "default": ""},
                "engine": {"type": "string", "enum": ["qwen3_tts_voicedesign", "qwen3_tts_clone", "qwen3_tts_custom", "chatterbox", "chatterbox_turbo", "procedural_vo"], "default": "qwen3_tts_voicedesign"},
                "voice_description": {"type": "string", "default": ""},
                "speaker_preset": {"type": "string", "default": "Ryan"},
                "language": {"type": "string", "default": "English"},
                "default_emotion": {"type": "string", "default": "neutral"},
                "default_delivery_style": {"type": "string", "default": ""},
                "default_exaggeration": {"type": "number", "default": 0.5},
                "default_cfg_weight": {"type": "number", "default": 0.5},
                "default_dsp_preset": {"type": "string", "default": "none"},
                "reference_text": {"type": "string", "default": ""},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_voice_identities",
        "description": "List saved character Voice Identities, optionally filtered by project_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_voice_line",
        "description": "Generate an emotional dialogue/VO line (Qwen3-TTS or Chatterbox with exaggeration and [laugh]/[gasp]/[chuckle] tags), normalized to -16 LUFS and checked by Audio QA.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "text": {"type": "string"},
                "voice_id": {"type": "string", "default": ""},
                "engine": {"type": "string", "enum": ["qwen3_tts_voicedesign", "qwen3_tts_clone", "qwen3_tts_custom", "chatterbox", "chatterbox_turbo", "procedural_vo"], "default": "qwen3_tts_voicedesign"},
                "emotion": {"type": "string", "default": "neutral"},
                "delivery_style": {"type": "string", "default": ""},
                "exaggeration": {"type": "number", "default": 0.5},
                "cfg_weight": {"type": "number", "default": 0.5},
                "voice_description": {"type": "string", "default": ""},
                "speaker_preset": {"type": "string", "default": "Ryan"},
                "language": {"type": "string", "default": "English"},
                "dsp_preset": {"type": "string", "default": "none"},
                "variants": {"type": "integer", "default": 3},
                "seed": {"type": "integer", "default": 4201},
                "project_id": {"type": "string", "default": ""},
                "generate_gpu": {"type": "boolean", "default": True},
            },
            "required": ["name", "text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "batch_generate_dialogue",
        "description": "Batch-generate a multi-line character dialogue script with per-line emotion and delivery styles in one FIFO job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "lines": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 32,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "text": {"type": "string"},
                            "voice_id": {"type": "string"},
                            "emotion": {"type": "string"},
                            "delivery_style": {"type": "string"},
                            "exaggeration": {"type": "number"},
                            "dsp_preset": {"type": "string"},
                        },
                        "required": ["name", "text"],
                    },
                },
                "voice_id": {"type": "string", "default": ""},
                "engine": {"type": "string", "enum": ["qwen3_tts_voicedesign", "qwen3_tts_clone", "qwen3_tts_custom", "chatterbox", "chatterbox_turbo", "procedural_vo"], "default": "qwen3_tts_voicedesign"},
                "variants": {"type": "integer", "default": 2},
                "project_id": {"type": "string", "default": ""},
                "generate_gpu": {"type": "boolean", "default": True},
            },
            "required": ["name", "lines"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_music_track",
        "description": "Generate seamless-looping game BGM (ACE-Step 1.5 MIT or Procedural Music fallback) with BPM, key, instrumental toggle, crossfade loop seam QA, and -14 LUFS mastering.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "prompt": {"type": "string"},
                "engine": {"type": "string", "enum": ["ace_step_1_5", "procedural_music"], "default": "ace_step_1_5"},
                "bpm": {"type": "integer", "default": 120},
                "musical_key": {"type": "string", "default": "C minor"},
                "duration_s": {"type": "number", "default": 16.0},
                "instrumental": {"type": "boolean", "default": True},
                "lyrics": {"type": "string", "default": ""},
                "loop": {"type": "boolean", "default": True},
                "loop_crossfade_s": {"type": "number", "default": 0.8},
                "variants": {"type": "integer", "default": 2},
                "dsp_preset": {"type": "string", "default": "none"},
                "seed": {"type": "integer", "default": 4201},
                "project_id": {"type": "string", "default": ""},
                "generate_gpu": {"type": "boolean", "default": True},
            },
            "required": ["name", "prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_animation_timeline",
        "description": "Read frame-level timeline metadata (FPS, loop, frame_durations hitstop multipliers, audio_cues, and normalized hitbox/hurtbox boxes) for any sequence target.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_animation", "vfx_kit", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": ""},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "set_animation_timeline",
        "description": "Save frame-accurate audio cues (volume_db, pitch_min/max), per-frame hitstop frame_durations, and normalized hitbox/hurtbox boxes for a sprite animation, VFX flipbook, or directional clip.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_animation", "vfx_kit", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": ""},
                "fps": {"type": "number"},
                "loop": {"type": "boolean"},
                "frame_durations": {"type": "object", "description": "Map of frame_index string -> duration multiplier (0.25..8.0)"},
                "audio_cues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "frame_index": {"type": "integer"},
                            "audio_kit_id": {"type": "string"},
                            "take_id": {"type": "string"},
                            "label": {"type": "string"},
                            "volume_db": {"type": "number"},
                            "pitch_min": {"type": "number"},
                            "pitch_max": {"type": "number"},
                        },
                        "required": ["frame_index", "audio_kit_id"],
                    },
                },
                "boxes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "frame_index": {"type": "integer"},
                            "kind": {"type": "string", "enum": ["hitbox", "hurtbox", "anchor"]},
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                            "w": {"type": "number"},
                            "h": {"type": "number"},
                            "label": {"type": "string"},
                        },
                        "required": ["frame_index", "kind", "x", "y", "w", "h"],
                    },
                },
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_animation_timeline_pack",
        "description": "Export animation_events.json, scripts/animation_audio_sync.gd, and all referenced audio files (.ogg/.wav + .import) into a Godot 4 timeline pack ZIP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_animation", "vfx_kit", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": ""},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
                "allow_non_commercial": {"type": "boolean", "default": False},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_asset_workbench",
        "description": "Inspect dimensions, pivot, frame count, QA metrics, and revert availability for any still, animation, directional view/clip, world component, UI component, or VFX flipbook.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "frame_index": {"type": "integer", "default": 0},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "refine_asset",
        "description": "Non-destructively apply visual refinements (alpha erode, cutoff, defringe, hue/saturation/brightness/contrast, pixel snap, palette quantization, outline/rim contrast, erase strokes, pivot, frame trims/drops, FPS/loop) without regenerating from scratch. Pass parameters inside `ops` or directly as top-level shorthands.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "ops": {"type": "object"},
                "drop_frames": {"type": "array", "items": {"type": "integer"}},
                "trim_start": {"type": "integer"},
                "trim_end": {"type": "integer"},
                "fps": {"type": "integer"},
                "loop": {"type": "boolean"},
                "hue_shift": {"type": "number"},
                "saturation": {"type": "number"},
                "brightness": {"type": "number"},
                "contrast": {"type": "number"},
                "alpha_erode": {"type": "integer"},
                "alpha_erode_px": {"type": "integer"},
                "alpha_cutoff": {"type": "integer"},
                "alpha_threshold": {"type": "integer"},
                "defringe_strength": {"type": "number"},
                "pixel_grid": {"type": "integer"},
                "pixel_snap_grid": {"type": "integer"},
                "pixel_art_grid": {"type": "integer"},
                "palette_colors": {"type": "integer"},
                "outline_px": {"type": "integer"},
                "outline_mode": {"type": "string", "enum": ["outer", "inner", "both", "rim_light", "auto_dark"]},
                "outline_color": {"type": "string"},
                "auto_center_trim": {"type": "boolean"},
                "pad_margin": {"type": "integer"},
                "black_point": {"type": "integer"},
                "white_point": {"type": "integer"},
                "erase_strokes": {"type": "array", "items": {"type": "object"}},
                "pivot_x": {"type": "number"},
                "pivot_y": {"type": "number"},
                "protect_interior_ink": {"type": "boolean", "description": "Preserve dark interior linework pixels during alpha erosion/cleanup."},
                "region_box": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4, "description": "Optional [x0, y0, x1, y1] pixel bounding box; pixels outside stay byte-identical."},
                "include_image": {"type": "boolean", "default": False, "description": "Include full base64 preview images in response (default false for compact MCP commit receipts)."},
                "operation_id": {"type": "string", "description": "Optional idempotency key so retrying a lost response does not re-apply the edit."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "revert_asset_refinement",
        "description": "Restore original pre-refinement pixels, frames, and metadata for an asset refined via the Workbench.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ai_inpaint_preview",
        "description": "Run local Qwen-Image-Edit masked inpainting inside a brush/rectangle/PNG mask, staging before/after/diff previews and leaving all outside-mask pixels bit-identical.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "prompt": {"type": "string"},
                "negative_prompt": {"type": "string", "default": ""},
                "mask_png_b64": {"type": "string", "default": ""},
                "mask_strokes": {"type": "array", "items": {"type": "object"}},
                "mask_rects": {"type": "array", "items": {"type": "object"}},
                "frame_index": {"type": "integer", "default": 0},
                "seed": {"type": "integer", "default": 31101},
                "tier": {"type": "string", "enum": ["fast8", "pbr20"], "default": "fast8"},
                "denoise": {"type": "number", "default": 0.92},
                "expand_px": {"type": "integer", "default": 4},
                "feather_px": {"type": "integer", "default": 6},
                "simulate_offline": {"type": "boolean", "default": False},
                "wait_for_gpu_s": {"type": "number", "minimum": 0, "maximum": 120, "default": 0, "description": "Optional seconds (0..120) to wait cleanly for an active batch job or another agent's preview to finish before returning HTTP 409."},
            },
            "required": ["target_type", "source_id", "prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "apply_ai_inpaint",
        "description": "Commit a staged AI inpaint, outpaint, or upscale preview onto the target sprite or animation sequence, preserving an untouched backup and Version History entry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "edit_id": {"type": "string"},
            },
            "required": ["edit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "discard_ai_inpaint",
        "description": "Discard a staged AI inpaint, outpaint, or upscale preview without touching the target asset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "edit_id": {"type": "string"},
            },
            "required": ["edit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_asset_versions",
        "description": "List the multi-step Undo/Redo version timeline recorded for a Refine or AI Inpaint target asset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "undo_asset_edit",
        "description": "Step backward one version in an asset's edit history (restoring pixels, ops, and inpaint working base cleanly).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "redo_asset_edit",
        "description": "Step forward one version in an asset's edit history after an Undo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "restore_asset_version",
        "description": "Jump directly to a specific recorded version_id in an asset's edit history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "version_id": {"type": "string"},
            },
            "required": ["target_type", "source_id", "version_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_project_style_guide",
        "description": "Fetch a project's Art Style Bible, palette, perspective, pinned style references, and compiled generator directives.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "category": {"type": "string", "default": "still"},
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_project_style_guide",
        "description": "Update a project's Art Style Bible (art_direction, lighting, proportions, materials, line_style, shading_style, outline_px, outline_mode, outline_color, negative_guardrails, use_style_references) plus optional palette and perspective.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "style_guide": STYLE_GUIDE_SCHEMA,
                "palette": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "string"},
                    ]
                },
                "perspective": {"type": "string", "enum": ["2d_side", "top_down", "isometric", "ui_hud"]},
            },
            "required": ["project_id", "style_guide"],
            "additionalProperties": False,
        },
    },
    {
        "name": "upload_project_style_reference",
        "description": "Upload and pin a custom base64 PNG style reference image to a project's reference library.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "png_b64": {"type": "string"},
                "filename": {"type": "string", "default": "style_ref.png"},
                "label": {"type": "string", "default": ""},
                "role": {"type": "string", "enum": ["style", "character", "environment", "ui"], "default": "style"},
            },
            "required": ["project_id", "png_b64"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_project_consistency_qa",
        "description": "Audit palette distance, luminance, saturation, and cross-category style cohesion across all assets linked to a project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_available_loras",
        "description": "List installed ComfyUI .safetensors LoRAs (builtin speed vs custom style LoRAs) and inspect local LoRA training capabilities.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "export_project_lora_dataset",
        "description": "Curate and export a multi-bucket captioned image + alpha-mask dataset, ai-toolkit YAML, and downloadable ZIP from a project's approved references and assets for training a custom Style LoRA.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "trigger_token": {"type": "string"},
                "resolution": {"type": "integer", "enum": [512, 768, 1024], "default": 1024},
                "include_unapproved": {"type": "boolean", "default": False},
                "base_model": {
                    "type": "string",
                    "enum": ["qwen_2512", "qwen_edit_2511", "flux_1_dev"],
                    "default": "qwen_2512",
                },
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_animation_rigs",
        "description": "List reusable 2D skeletal animation rigs (built-in humanoid/quadruped/flying and custom saved rigs) with multi-phase action curves.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "create_modular_character",
        "description": "Create a layered modular character bound to a reusable 2D bone rig with swappable equipment loadouts (armor, helmet, weapon, shield, cape).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "char_id": {"type": "string"},
                "rig_id": {"type": "string", "default": "humanoid_standard"},
                "project_id": {"type": "string"},
                "description": {"type": "string", "default": ""},
                "cell_size": {"type": "integer", "default": 256},
                "pixel_crisp": {"type": "boolean", "default": False},
                "palette": {"type": "array", "items": {"type": "string"}},
                "render_default_clips": {"type": "boolean", "default": True},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "equip_modular_character",
        "description": "Swap equipment loadouts, equip/tint/toggle specific slots, save a custom loadout preset, or attach a new slot variant image onto a modular character.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "char_id": {"type": "string"},
                "loadout": {"type": "string"},
                "slot_equip": {"type": "object"},
                "slot_tints": {"type": "object"},
                "slot_visibility": {"type": "object"},
                "save_loadout_as": {"type": "string"},
                "slot": {"type": "string"},
                "variant_id": {"type": "string"},
                "variant_label": {"type": "string"},
                "png_b64": {"type": "string"},
                "source_target": {"type": "object"},
                "scale": {"type": "number", "default": 1.0},
            },
            "required": ["char_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "render_modular_character_animations",
        "description": "Render articulated multi-action spritesheets, transitions (attack_to_idle, walk_to_idle), GIF previews, contact sheets, and rig QA for a modular character.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "char_id": {"type": "string"},
                "actions": {"type": "array", "items": {"type": "string"}},
                "transitions": {"type": "array", "items": {"type": "string"}},
                "directions": {"type": "array", "items": {"type": "string"}},
                "loadout": {"type": "string"},
                "fps": {"type": "integer", "default": 12},
                "frame_count": {"type": "integer", "default": 8},
                "pixel_crisp": {"type": "boolean"},
                "show_skeleton": {"type": "boolean", "default": False},
            },
            "required": ["char_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_modular_character",
        "description": "Export a modular rigged character to Godot 4 (baked SpriteFrames + live Node2D skeletal modular_rig.tscn/.gd/.tres), Unity 2D (.png.meta + .anim + C# rig importer), or Generic ZIP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "char_id": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "generic"], "default": "godot4"},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
            },
            "required": ["char_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "extract_asset_palette",
        "description": "Extract dominant opaque hex swatches and unique color count from any Refine target asset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "frame_index": {"type": "integer", "default": 0},
                "max_colors": {"type": "integer", "default": 32},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "apply_pixel_art_edit",
        "description": "Apply native pixel drawing (pixels, lines, rects, ellipses, flood fill, X/Y symmetry), palette swaps, Bayer/Floyd-Steinberg dithering, 4/8-neighbor outlines, tone curves, or ops.fill_interior_holes (restores dark enclosed cutouts automatically) with Version History. Accepts canvas_png_b64 or host-local canvas_file_path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "frame_index": {"type": "integer", "default": 0},
                "apply_all_frames": {"type": "boolean", "default": False},
                "canvas_png_b64": {"type": "string"},
                "canvas_file_path": {"type": "string", "description": "Optional local PNG file path on host; MCP reads and base64-encodes it safely without LLM transcription errors."},
                "ops": {"type": "object"},
                "preview_only": {"type": "boolean", "default": False},
                "region_box": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4, "description": "Optional [x0, y0, x1, y1] pixel bounding box; pixels outside stay byte-identical."},
                "include_image": {"type": "boolean", "default": False, "description": "Include full base64 preview images in response (default false for compact MCP commit receipts)."},
                "operation_id": {"type": "string", "description": "Optional idempotency key so retrying a lost response returns the committed receipt without duplicating work."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ai_outpaint_preview",
        "description": "Stage a non-destructive AI canvas expansion (outpaint top/bottom/left/right margins) via local Qwen-Image-Edit, keeping all original interior pixels bit-exact until applied.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "expand_top": {"type": "integer", "default": 0},
                "expand_bottom": {"type": "integer", "default": 0},
                "expand_left": {"type": "integer", "default": 0},
                "expand_right": {"type": "integer", "default": 0},
                "prompt": {"type": "string", "default": ""},
                "negative_prompt": {"type": "string", "default": ""},
                "frame_index": {"type": "integer", "default": 0},
                "preserve_alpha_cutout": {"type": "boolean"},
                "feather_px": {"type": "integer", "default": 6},
                "denoise": {"type": "number", "default": 0.95},
                "tier": {"type": "string", "enum": ["fast8", "pbr20"], "default": "fast8"},
                "seed": {"type": "integer", "default": 41101},
                "simulate_offline": {"type": "boolean", "default": False},
                "wait_for_gpu_s": {"type": "number", "minimum": 0, "maximum": 120, "default": 0, "description": "Optional seconds (0..120) to wait cleanly for an active batch job or another agent's preview to finish before returning HTTP 409."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ai_upscale_preview",
        "description": "Stage a 2x or 4x upscale preview using Pixel Nearest, EPX (Scale2x), Crisp Lanczos, or local GPU Qwen AI Detail refinement before committing with apply_ai_inpaint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "scale_factor": {"type": "integer", "enum": [2, 4], "default": 2},
                "mode": {"type": "string", "enum": ["pixel_nearest", "pixel_epx", "crisp_lanczos", "ai_detail", "esrgan"], "default": "ai_detail"},
                "prompt": {"type": "string", "default": ""},
                "denoise": {"type": "number", "default": 0.32},
                "tier": {"type": "string", "enum": ["fast8", "pbr20"], "default": "fast8"},
                "seed": {"type": "integer", "default": 42101},
                "frame_index": {"type": "integer", "default": 0},
                "apply_all_frames": {"type": "boolean", "default": True},
                "simulate_offline": {"type": "boolean", "default": False},
                "wait_for_gpu_s": {"type": "number", "minimum": 0, "maximum": 120, "default": 0, "description": "Optional seconds (0..120) to wait cleanly for an active batch job or another agent's preview to finish before returning HTTP 409."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_upscale_capabilities",
        "description": "Report supported local pixel, algorithmic, Qwen AI Detail, and installed ESRGAN upscaling capabilities honestly.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "list_scenes",
        "description": "List assembled 2D scenes combining worlds, characters/sprites, props, VFX, and UI HUDs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "create_scene",
        "description": "Assemble a reusable, genre-agnostic playable 2D scene manifest from a World Kit, Character/Sprite, Props, VFX Flipbooks, and optional UI HUD.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "scene_id": {"type": "string"},
                "project_id": {"type": "string"},
                "description": {"type": "string", "default": ""},
                "world_kit_id": {"type": "string"},
                "perspective": {"type": "string", "enum": ["top_down", "side_scroller", "isometric"]},
                "player": {"type": "object", "description": "Optional player config, e.g. {character_id} or {directional_kit_id}"},
                "props": {"type": "array", "items": {"type": "object"}},
                "entities": {"type": "array", "items": {"type": "object"}},
                "collisions": {"type": "array", "items": {"type": "object"}},
                "vfx_bindings": {"type": "object"},
                "audio": {"type": "object", "description": "Optional stage audio config, e.g. {bgm_kit_id, bgm_take_id, bgm_volume_db}"},
                "ui_kit_id": {"type": "string", "default": ""},
                "tile_grid": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
            },
            "required": ["name", "world_kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_scene",
        "description": "Retrieve full assembled scene manifest, tile grid, physics/collision config, player/prop pivots, and VFX bindings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene_id": {"type": "string"},
            },
            "required": ["scene_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_scene",
        "description": "Update an existing 2D scene manifest (map resize, painted tile_grid, player spawn/physics, props, entities, collisions, stage audio BGM, VFX bindings, or UI HUD).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene_id": {"type": "string"},
                "name": {"type": "string"},
                "description": {"type": "string"},
                "tile_grid": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                "map_width": {"type": "integer", "minimum": 4, "maximum": 256},
                "map_height": {"type": "integer", "minimum": 4, "maximum": 256},
                "player": {"type": "object"},
                "props": {"type": "array", "items": {"type": "object"}},
                "entities": {"type": "array", "items": {"type": "object"}},
                "collisions": {"type": "array", "items": {"type": "object"}},
                "audio": {"type": "object"},
                "vfx_bindings": {"type": "object"},
                "ui_kit_id": {"type": "string"},
            },
            "required": ["scene_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_scene_pack",
        "description": "Export an assembled scene as Godot 4 playable demo, Unity 2D (.meta + C# Scene Builder), LDtk 1.5.3 (.ldtk), Tiled 1.10 (.tmx + .tsx), or generic JSON/PNG bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene_id": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "ldtk", "tiled", "generic"], "default": "godot4"},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
                "allow_non_commercial": {"type": "boolean", "default": False},
            },
            "required": ["scene_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_directional_character",
        "description": "Create and optionally GPU-generate a 2/4/8-direction character turnaround (Qwen-Image-Edit) and directional animations (Two-Phase Wan 2.2 or fast_procedural) with automatic mirror symmetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "kit_id": {"type": "string", "default": ""},
                "description": {"type": "string", "default": ""},
                "project_id": {"type": "string", "default": ""},
                "character_id": {"type": "string", "default": ""},
                "source_job_id": {"type": "string", "default": ""},
                "source_file": {"type": "string", "default": ""},
                "direction_mode": {"type": "string", "enum": ["2dir", "4dir", "8dir"], "default": "4dir"},
                "actions": {"type": "array", "items": {"type": "string"}, "default": ["idle", "walk"]},
                "auto_mirror": {"type": "boolean", "description": "When omitted, automatically disables mirroring for asymmetric/handed gear."},
                "reuse_hero_for_dir": {"type": "boolean", "default": True},
                "hero_facing": {"type": "string", "enum": ["s", "se", "e", "ne", "n", "nw", "w", "sw"], "default": "e"},
                "anim_mode": {"type": "string", "enum": ["gpu_wan", "fast_procedural"], "default": "fast_procedural"},
                "cell_size": {"type": "integer", "minimum": 64, "maximum": 384, "default": 256},
                "fps": {"type": "integer", "minimum": 4, "maximum": 30, "default": 12},
                "pixel_crisp": {"type": "boolean", "default": False},
                "generate_gpu": {"type": "boolean", "default": True},
                "tier": {"type": "string", "enum": ["fast8", "pbr20"], "default": "fast8"},
                "seed": {"type": "integer", "default": 21101},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "batch_directional_characters",
        "description": "Batch-enqueue up to 12 directional character kits at once; when anim_mode='gpu_wan', the queue automatically coalesces all Stage A Qwen-Edit turnarounds first followed by all Stage B Wan 2.2 animations to eliminate model reloads.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "characters": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 12,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "kit_id": {"type": "string"},
                            "description": {"type": "string"},
                            "character_id": {"type": "string"},
                            "source_job_id": {"type": "string"},
                            "source_file": {"type": "string"},
                            "hero_facing": {"type": "string", "enum": ["s", "se", "e", "ne", "n", "nw", "w", "sw"]},
                            "actions": {"type": "array", "items": {"type": "string"}},
                            "auto_mirror": {"type": "boolean"},
                            "seed": {"type": "integer"},
                        },
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                },
                "project_id": {"type": "string", "default": ""},
                "direction_mode": {"type": "string", "enum": ["2dir", "4dir", "8dir"], "default": "4dir"},
                "actions": {"type": "array", "items": {"type": "string"}, "default": ["idle", "walk"]},
                "auto_mirror": {"type": "boolean"},
                "reuse_hero_for_dir": {"type": "boolean", "default": True},
                "hero_facing": {"type": "string", "enum": ["s", "se", "e", "ne", "n", "nw", "w", "sw"], "default": "e"},
                "anim_mode": {"type": "string", "enum": ["gpu_wan", "fast_procedural"], "default": "gpu_wan"},
                "cell_size": {"type": "integer", "minimum": 64, "maximum": 384, "default": 256},
                "fps": {"type": "integer", "minimum": 4, "maximum": 30, "default": 12},
                "pixel_crisp": {"type": "boolean", "default": False},
                "generate_gpu": {"type": "boolean", "default": True},
                "tier": {"type": "string", "enum": ["fast8", "pbr20"], "default": "fast8"},
                "seed": {"type": "integer", "default": 21101},
            },
            "required": ["characters"],
            "additionalProperties": False,
        },
    },
    {
        "name": "regenerate_direction",
        "description": "Regenerate a single cardinal/diagonal facing wedge (e.g. 'w', 'n', 'se') on an existing directional character kit without regenerating the whole kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "direction": {"type": "string", "enum": ["s", "se", "e", "ne", "n", "nw", "w", "sw"]},
                "seed": {"type": "integer", "default": 21701},
                "tier": {"type": "string", "enum": ["fast8", "pbr20"], "default": "fast8"},
                "anim_mode": {"type": "string", "enum": ["gpu_wan", "fast_procedural"]},
            },
            "required": ["kit_id", "direction"],
            "additionalProperties": False,
        },
    },
    {
        "name": "reroll_world_component",
        "description": "Regenerate a single tile, backdrop, or prop component inside an existing World Kit with a new seed without touching other approved tiles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "comp_id": {"type": "string", "description": "Component ID such as `tile_primary`, `tile_secondary`, `backdrop_parallax`, or a prop ID."},
                "seed": {"type": "integer"},
                "tier": {"type": "string", "enum": ["pbr20", "lightning8"], "default": "pbr20"},
                "simulate_offline": {"type": "boolean", "default": False},
            },
            "required": ["kit_id", "comp_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "pin_project_style_reference",
        "description": "Pin or unpin an existing generated Studio asset (job still, character identity, or kit component) as a project Style Bible reference without base64 re-uploading.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "action": {"type": "string", "enum": ["add", "remove"], "default": "add"},
                "job_id": {"type": "string"},
                "filename": {"type": "string"},
                "character_id": {"type": "string"},
                "world_kit_id": {"type": "string"},
                "component_id": {"type": "string"},
                "directional_kit_id": {"type": "string"},
                "direction": {"type": "string"},
                "ui_kit_id": {"type": "string"},
                "vfx_kit_id": {"type": "string"},
                "role": {"type": "string", "enum": ["style", "character", "environment", "ui"], "default": "style"},
                "label": {"type": "string", "default": ""},
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_directional_characters",
        "description": "List 2/4/8-direction character turnaround and animation kits, optionally filtered by project_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "default": ""},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_directional_character",
        "description": "Retrieve full manifest, direction sprites, animation clips, and cross-direction consistency QA metrics for a directional character kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "review_directional_character",
        "description": "Submit agent QA recommendation (default) or human-gated review decision for a directional character kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "state": {"type": "string", "enum": ["approve", "reject", "needs_review", "approved", "rejected", "pending", "needs_work"]},
                "note": {"type": "string", "default": ""},
                "mode": {"type": "string", "enum": ["recommend", "review"], "default": "recommend"},
            },
            "required": ["kit_id", "state"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_directional_character",
        "description": "Export a 2/4/8-direction character kit to Godot 4 (unified SpriteFrames + CharacterBody2D controller), Unity 2D (.png.meta + .anim + C# importer), or Generic PNG + Aseprite JSON bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kit_id": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "generic"], "default": "godot4"},
                "approved_only": {"type": "boolean", "default": False},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
            },
            "required": ["kit_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "clone_directional_character",
        "description": "Instantly clone an existing 2/4/8-direction character kit with OKLab hue/chroma/lightness shift or explicit hex palette remapping while preserving dark pixel outlines across all directions and spritesheets (zero GPU cost).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_kit_id": {"type": "string", "description": "Source directional character kit ID to clone."},
                "name": {"type": "string", "description": "Display name for the cloned character variant."},
                "kit_id": {"type": "string", "default": ""},
                "project_id": {"type": "string", "default": ""},
                "description": {"type": "string", "default": ""},
                "hue_shift_deg": {"type": "number", "default": 0.0, "description": "OKLab chroma-plane hue rotation in degrees."},
                "saturation_scale": {"type": "number", "default": 1.0, "description": "OKLab chroma multiplier (e.g. 0.85 or 1.15)."},
                "lightness_delta": {"type": "number", "default": 0.0, "description": "Additive OKLab lightness shift in [-0.5, 0.5]."},
                "color_map": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Optional explicit source-hex -> target-hex remap applied before OKLab shift."},
                "tolerance": {"type": "integer", "minimum": 0, "maximum": 64, "default": 12},
                "preserve_dark_outlines": {"type": "boolean", "default": True},
                "outline_luma_max": {"type": "integer", "minimum": 0, "maximum": 128, "default": 48},
            },
            "required": ["source_kit_id", "name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_ui_layouts",
        "description": "List saved visual UI layouts (interactive HUD, inventory, dialogue, or menu compositions), optionally filtered by project_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "default": ""},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "create_ui_layout",
        "description": "Create an interactive anchored UI layout from a template (hud, inventory, dialogue, main_menu, blank) or custom element list bound to a UI kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "layout_id": {"type": "string"},
                "ui_kit_id": {"type": "string", "default": ""},
                "project_id": {"type": "string", "default": ""},
                "template": {"type": "string", "enum": ["hud", "inventory", "dialogue", "main_menu", "blank"], "default": "hud"},
                "canvas_width": {"type": "integer", "default": 1280},
                "canvas_height": {"type": "integer", "default": 720},
                "grid_size": {"type": "integer", "default": 16},
                "snap_to_grid": {"type": "boolean", "default": True},
                "elements": {"type": "array", "items": {"type": "object"}},
                "description": {"type": "string", "default": ""},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_ui_layout",
        "description": "Fetch full element tree, anchors, snap settings, and cross-viewport QA report for a visual UI layout.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layout_id": {"type": "string"},
            },
            "required": ["layout_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_ui_layout",
        "description": "Update elements, anchors, canvas dimensions, snapping, or linked UI kit on an existing visual UI layout and re-run responsive QA.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layout_id": {"type": "string"},
                "name": {"type": "string"},
                "ui_kit_id": {"type": "string"},
                "canvas_width": {"type": "integer"},
                "canvas_height": {"type": "integer"},
                "grid_size": {"type": "integer"},
                "snap_to_grid": {"type": "boolean"},
                "elements": {"type": "array", "items": {"type": "object"}},
                "description": {"type": "string"},
            },
            "required": ["layout_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "delete_ui_layout",
        "description": "Delete a saved visual UI layout permanently without deleting its underlying UI kit textures.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layout_id": {"type": "string"},
            },
            "required": ["layout_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_ui_layout",
        "description": "Export a visual UI layout bundle to Godot 4 (.tscn + .gd + NinePatchRect/anchors), Unity uGUI (RectTransform JSON + .png.meta + C# Prefab builder), or Generic PNG+JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layout_id": {"type": "string"},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "generic"], "default": "godot4"},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
            },
            "required": ["layout_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_material_maps",
        "description": "Generate and save non-destructive sidecar 2D Normal, Height, Emissive, and Roughness maps plus a Blinn-Phong lit preview for any asset target.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "params": {"type": "object"},
                "lights": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_material_maps",
        "description": "Check saved sidecar 2D material maps metadata, QA stats, URLs, and staleness for any asset target.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "preview_material_lighting",
        "description": "Render an interactive 2D point-light Blinn-Phong preview over an asset's Normal, Roughness, and Emissive maps.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "lights": {"type": "array", "items": {"type": "object"}},
                "ambient_color": {"type": "string", "default": "#26334D"},
                "ambient_intensity": {"type": "number", "default": 0.28},
                "specular_strength": {"type": "number", "default": 0.48},
                "emissive_strength": {"type": "number", "default": 1.25},
                "frame_index": {"type": "integer", "default": 0},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_material_bundle",
        "description": "Export Albedo + Normal + Height + Emissive + Roughness maps as a downloadable Godot 4 (CanvasTexture + PointLight2D scene), Unity URP 2D (Secondary Textures + .meta + C#), or Generic ZIP bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "target_engine": {"type": "string", "enum": ["godot4", "unity", "generic"], "default": "godot4"},
                "godot_res_root": {"type": "string", "default": ""},
                "pack_name": {"type": "string", "default": ""},
                "params": {"type": "object"},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_project_snapshot",
        "description": "Create a cryptographic SHA-256 verified ZIP snapshot backup of a project workspace and linked kit configs for safe version recovery.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "label": {"type": "string", "default": ""},
                "include_assets": {"type": "boolean", "default": False},
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_project_snapshots",
        "description": "List saved SHA-256 project recovery snapshots (newest first) for a Studio project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "restore_project_snapshot",
        "description": "Verify every archive member against its SHA-256 checksum, optionally take a pre-restore safety snapshot, and restore the project state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "snapshot_id": {"type": "string"},
                "create_pre_restore_backup": {"type": "boolean", "default": True},
            },
            "required": ["project_id", "snapshot_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "delete_project_snapshot",
        "description": "Delete a saved project snapshot backup by project_id and snapshot_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "snapshot_id": {"type": "string"},
            },
            "required": ["project_id", "snapshot_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_export_pack",
        "description": "Run automated structural and cross-reference validation on an exported ZIP pack across Godot 4 (.tscn/.tres), Unity (.meta/.anim/.cs), LDtk (.ldtk), and Tiled (.tsx/.tmx).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pack_id": {"type": "string"},
            },
            "required": ["pack_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_deep_asset_qa",
        "description": "Run Slice 17 deep artistic QA on any asset target: 64x64 gameplay-scale terrain contrast readability (WCAG + RGB distance), collage/multi-grid artifact check, and sprite integrity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_type": {"type": "string", "enum": ["job_still", "job_animation", "world_component", "vfx_kit", "ui_component", "directional_direction", "directional_clip"]},
                "source_id": {"type": "string"},
                "item_id": {"type": "string", "default": "", "description": "Required for job_still, world_component, ui_component, and directional_* targets. For job_still, accepts bare asset name (e.g. 'dungeon_knight'), 'still:<name>', or exact PNG filename."},
                "frame_index": {"type": "integer", "default": 0},
                "terrain_colors": {"type": "array", "items": {}},
            },
            "required": ["target_type", "source_id"],
            "additionalProperties": False,
        },
    },
]


def _handle_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "get_studio_status":
        st = _http_json("/api/state")
        packs = _http_json("/api/packs").get("packs", [])
        return {
            "studio_url": STUDIO_URL,
            "server_version": st.get("server_version", "unknown"),
            "schema_version": st.get("schema_version"),
            "mcp_schema_version": 69,
            "capabilities": st.get("capabilities", {}),
            "telemetry": st.get("telemetry", {}),
            "comfy": st.get("comfy", {}),
            "video_workflows": st.get("video_workflows", {}),
            "active_job": st.get("job", {}),
            "queue": st.get("queue", {}),
            "profiles_count": len(st.get("profiles", [])),
            "projects_count": len(st.get("projects", [])),
            "ui_kits_count": len(st.get("ui_kits", [])),
            "world_kits_count": len(st.get("world_kits", [])),
            "vfx_kits_count": len(st.get("vfx_kits", [])),
            "audio_kits_count": len(st.get("audio_kits", [])),
            "voice_identities_count": len(st.get("voice_identities", [])),
            "directional_kits_count": len(st.get("directional_kits", [])),
            "scenes_count": len(st.get("scenes", [])),
            "approval_provenance": st.get("approval_provenance", {}),
            "recent_jobs": st.get("jobs", [])[:10],
            "recent_packs": packs[:10],
        }

    if name == "list_profiles":
        st = _http_json("/api/profiles")
        return {"profiles": st.get("profiles", [])}

    if name == "get_profile":
        fname = str(args["filename"]).strip()
        return _http_json(f"/api/profiles/{quote(fname, safe="")}")

    if name == "generate_stills":
        raw_prompts = args["prompts"]
        if isinstance(raw_prompts, list):
            prompts_text = "\n".join(str(x).strip() for x in raw_prompts if str(x).strip())
        else:
            prompts_text = str(raw_prompts).strip()
        payload: dict[str, Any] = {
            "promptsText": prompts_text,
            "profile": str(args.get("profile") or "hd2d_monster_sprite.json"),
            "tier": str(args.get("tier") or "pbr20"),
            "jobName": str(args.get("job_name") or "mcp_batch"),
            "seed": int(args.get("seed") if args.get("seed") is not None else 9601),
            "autoReroll": int(args.get("auto_reroll") if args.get("auto_reroll") is not None else 1),
            "confirmLargeBatch": bool(args.get("confirm_large_batch", False)),
        }
        if args.get("batch_size") is not None:
            payload["batchSize"] = int(args["batch_size"])
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if "use_project_style" in args:
            payload["useProjectStyle"] = bool(args["use_project_style"])
        if "use_project_style_refs" in args:
            payload["useProjectStyleRefs"] = bool(args["use_project_style_refs"])
        if "exclude_materials" in args:
            payload["excludeMaterials"] = bool(args["exclude_materials"])
        if args.get("subject_type"):
            payload["subjectType"] = str(args["subject_type"]).strip()
        if args.get("width") is not None:
            payload["width"] = int(args["width"])
        if args.get("height") is not None:
            payload["height"] = int(args["height"])
        if args.get("steps") is not None:
            payload["steps"] = int(args["steps"])
        if args.get("cfg") is not None:
            payload["cfg"] = float(args["cfg"])
        if args.get("easy_cache") is not None:
            payload["easyCache"] = float(args["easy_cache"])
        if args.get("quant"):
            payload["quant"] = str(args["quant"]).strip()
        if args.get("pixel_art_grid") is not None:
            payload["pixelArtGrid"] = int(args["pixel_art_grid"])
        if args.get("pixel_colors") is not None:
            payload["pixelColors"] = int(args["pixel_colors"])
        if args.get("ref_job_id"):
            payload["refJobId"] = str(args["ref_job_id"]).strip()
        if args.get("ref_file"):
            payload["refFile"] = str(args["ref_file"]).strip()
        return _http_json("/api/run/stills", method="POST", body=payload)

    if name == "import_image_asset":
        payload: dict[str, Any] = {}
        raw_fp = str(args.get("file_path") or "").strip()
        if raw_fp:
            fp = Path(raw_fp).expanduser()
            if not fp.is_file():
                raise ValueError(f"file_path does not exist or is not a file: {fp}")
            if fp.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                raise ValueError(
                    f"Unsupported image extension {fp.suffix!r}; allowed: .png, .jpg, .jpeg, .webp, .bmp"
                )
            raw_bytes = fp.read_bytes()
            if len(raw_bytes) > 20 * 1024 * 1024:
                raise ValueError(f"Image file exceeds 20 MB limit: {fp}")
            payload["imageB64"] = base64.b64encode(raw_bytes).decode("ascii")
            payload["filename"] = str(args.get("filename") or fp.name)
            payload["assetName"] = str(args.get("asset_name") or fp.stem)
        elif args.get("image_b64"):
            payload["imageB64"] = str(args["image_b64"])
            if args.get("filename"):
                payload["filename"] = str(args["filename"])
            if args.get("asset_name"):
                payload["assetName"] = str(args["asset_name"])
        else:
            raise ValueError("Either file_path or image_b64 is required")

        if args.get("job_name"):
            payload["jobName"] = str(args["job_name"])
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if "run_cutout" in args and args["run_cutout"] is not None:
            payload["runCutout"] = bool(args["run_cutout"])
        if args.get("export_size") is not None:
            payload["exportSize"] = int(args["export_size"])
        if args.get("pad_margin") is not None:
            payload["padMargin"] = int(args["pad_margin"])
        if args.get("pixel_art_grid") is not None:
            payload["pixelArtGrid"] = int(args["pixel_art_grid"])
        if args.get("pixel_colors") is not None:
            payload["pixelColors"] = int(args["pixel_colors"])
        if args.get("anchor"):
            payload["anchor"] = str(args["anchor"])
        if args.get("crop_box") is not None:
            payload["cropBox"] = list(args["crop_box"])
        if args.get("cleanup_preset") is not None:
            payload["cleanupPreset"] = str(args["cleanup_preset"]).strip().lower()
        if args.get("alpha_cutoff") is not None:
            payload["alphaCutoff"] = int(args["alpha_cutoff"])
        if args.get("defringe_strength") is not None:
            payload["defringeStrength"] = float(args["defringe_strength"])
        if "strip_floor_shadow" in args and args["strip_floor_shadow"] is not None:
            payload["stripFloorShadow"] = bool(args["strip_floor_shadow"])
        if args.get("notes"):
            payload["notes"] = str(args["notes"])

        res = _http_json("/api/jobs/import_image", method="POST", body=payload)
        if res.get("job_id") and res.get("file"):
            local_path = f"output/studio_jobs/{res['job_id']}/{res['file']}"
            res["local_path"] = local_path
            res["file_paths"] = [local_path]
        if res.get("preview_url"):
            res["full_preview_url"] = f"{STUDIO_URL}{res['preview_url']}"
        return res

    if name == "import_sprite_sheet_animation":
        def _read_local_img_b64(path_str: str) -> tuple[str, str]:
            fp = Path(path_str).expanduser()
            if not fp.is_file():
                raise ValueError(f"file_path does not exist or is not a file: {fp}")
            if fp.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                raise ValueError(
                    f"Unsupported image extension {fp.suffix!r}; allowed: .png, .jpg, .jpeg, .webp, .bmp"
                )
            if fp.stat().st_size > 20 * 1024 * 1024:
                raise ValueError(f"Image file exceeds 20 MB limit: {fp}")
            raw_bytes = fp.read_bytes()
            if len(raw_bytes) > 20 * 1024 * 1024:
                raise ValueError(f"Image file exceeds 20 MB limit: {fp}")
            return base64.b64encode(raw_bytes).decode("ascii"), fp.name

        payload: dict[str, Any] = {
            "animName": str(args["anim_name"]).strip(),
        }
        if args.get("cols") is not None:
            payload["cols"] = int(args["cols"])
        if args.get("rows") is not None:
            payload["rows"] = int(args["rows"])

        if args.get("frame_paths") is not None:
            fps_list = [str(p or "").strip() for p in list(args["frame_paths"]) if str(p or "").strip()]
            if not fps_list:
                raise ValueError("frame_paths must be non-empty")
            if len(fps_list) > 128:
                raise ValueError("frame_paths exceeds 128-frame limit")
            payload["framesB64"] = [_read_local_img_b64(p)[0] for p in fps_list]
        elif args.get("frames_b64") is not None:
            raw_fb = [str(x) for x in list(args["frames_b64"])]
            if len(raw_fb) > 128:
                raise ValueError("frames_b64 exceeds 128-frame limit")
            payload["framesB64"] = raw_fb
        elif args.get("sheets") is not None:
            raw_sheets = list(args["sheets"])
            if not raw_sheets:
                raise ValueError("sheets must be non-empty")
            out_sheets: list[dict[str, Any]] = []
            for idx, sp in enumerate(raw_sheets):
                if not isinstance(sp, dict):
                    raise ValueError(f"sheets[{idx}] must be an object")
                item_p: dict[str, Any] = {
                    "cols": int(sp.get("cols", 4)),
                    "rows": int(sp.get("rows", 1)),
                }
                if sp.get("file_path"):
                    b64, _ = _read_local_img_b64(str(sp["file_path"]).strip())
                    item_p["imageB64"] = b64
                elif sp.get("image_b64"):
                    item_p["imageB64"] = str(sp["image_b64"])
                else:
                    raise ValueError(f"sheets[{idx}] requires file_path or image_b64")
                if sp.get("frame_count") is not None:
                    item_p["frameCount"] = int(sp["frame_count"])
                if sp.get("explicit_rects") is not None:
                    item_p["explicitRects"] = sp["explicit_rects"]
                out_sheets.append(item_p)
            payload["sheets"] = out_sheets
        else:
            raw_fp = str(args.get("file_path") or "").strip()
            if raw_fp:
                b64, fname = _read_local_img_b64(raw_fp)
                payload["imageB64"] = b64
                payload["filename"] = fname
            elif args.get("image_b64"):
                payload["imageB64"] = str(args["image_b64"])
            else:
                raise ValueError("Provide file_path, image_b64, sheets, frame_paths, or frames_b64")

        for sk, dk in (
            ("frame_count", "frameCount"),
            ("job_name", "jobName"),
            ("project_id", "projectId"),
            ("cleanup_preset", "cleanupPreset"),
            ("alpha_cutoff", "alphaCutoff"),
            ("defringe_strength", "defringeStrength"),
            ("strip_floor_shadow", "stripFloorShadow"),
            ("preserve_sparse_alpha", "preserveSparseAlpha"),
            ("adaptive_gutters", "adaptiveGutters"),
            ("explicit_rects", "explicitRects"),
            ("source_order", "sourceOrder"),
            ("anchor_mode", "anchorMode"),
            ("facing", "facing"),
            ("pixel_crisp", "pixelCrisp"),
            ("custom_anchors", "customAnchors"),
            ("target_cell_size", "targetCellSize"),
            ("pad_margin", "padMargin"),
            ("fps", "fps"),
            ("tick_rate", "tickRate"),
            ("frame_durations_ticks", "frameDurationsTicks"),
            ("phases", "phases"),
            ("loop", "loop"),
            ("boxes", "boxes"),
            ("notes", "notes"),
        ):
            if sk in args and args[sk] is not None:
                payload[dk] = args[sk]

        res = _http_json("/api/jobs/import_sprite_sheet", method="POST", body=payload)
        jid = res.get("job_id")
        if jid and res.get("sheet_file"):
            res["local_sheet_path"] = f"output/studio_jobs/{jid}/{res['sheet_file']}"
            res["local_frames_dir"] = f"output/studio_jobs/{jid}/{res.get('frames_dir', '')}"
        for url_k, full_k in (
            ("sheet_url", "full_sheet_url"),
            ("preview_url", "full_preview_url"),
            ("board_url", "full_board_url"),
        ):
            if res.get(url_k):
                res[full_k] = f"{STUDIO_URL}{res[url_k]}"
        return res

    if name == "render_animation_review":
        jid = str(args["job_id"]).strip()
        payload: dict[str, Any] = {"animName": str(args["anim_name"]).strip()}
        for sk, dk in (
            ("layers", "layers"),
            ("include_face_strip", "includeFaceStrip"),
            ("face_focus", "faceFocus"),
            ("facing", "facing"),
            ("include_video", "includeVideo"),
            ("normal_loops", "normalLoops"),
            ("slow_loops", "slowLoops"),
            ("slow_factor", "slowFactor"),
            ("canvas_width", "canvasWidth"),
            ("canvas_height", "canvasHeight"),
            ("review_slug", "reviewSlug"),
            ("include_image", "includeImage"),
        ):
            if sk in args and args[sk] is not None:
                payload[dk] = args[sk]
        res = _http_json(f"/api/jobs/{quote(jid, safe="")}/animation_review", method="POST", body=payload)
        b64 = res.pop("contact_png_b64", None) if isinstance(res, dict) else None
        if args.get("include_image", True) and isinstance(b64, str) and b64:
            res["_mcp_image_b64"] = b64
            res["_mcp_image_mime"] = "image/png"
        for fk, lk in (
            ("contact_file", "local_contact_path"),
            ("face_strip_file", "local_face_strip_path"),
            ("video_file", "local_video_path"),
        ):
            if res.get(fk):
                res[lk] = f"output/studio_jobs/{jid}/{res[fk]}"
        for url_k, full_k in (
            ("contact_url", "full_contact_url"),
            ("face_strip_url", "full_face_strip_url"),
            ("video_url", "full_video_url"),
        ):
            if res.get(url_k):
                res[full_k] = f"{STUDIO_URL}{res[url_k]}"
        return res

    if name == "upscale_animation_frames":
        jid = str(args["job_id"]).strip()
        payload: dict[str, Any] = {"animName": str(args["anim_name"]).strip()}
        for sk, dk in (
            ("scale_factor", "scaleFactor"),
            ("target_cell_size", "targetCellSize"),
            ("mode", "mode"),
            ("sharpen", "sharpen"),
            ("denoise", "denoise"),
            ("tier", "tier"),
            ("prompt", "prompt"),
            ("seed", "seed"),
            ("simulate_offline", "simulateOffline"),
            ("wait_for_gpu_s", "waitForGpuS"),
        ):
            if sk in args and args[sk] is not None:
                payload[dk] = args[sk]
        res = _http_json(f"/api/jobs/{quote(jid, safe="")}/upscale_animation_frames", method="POST", body=payload)
        if res.get("sheet_file"):
            res["local_sheet_path"] = f"output/studio_jobs/{jid}/{res['sheet_file']}"
        for url_k, full_k in (
            ("sheet_url", "full_sheet_url"),
            ("preview_url", "full_preview_url"),
            ("board_url", "full_board_url"),
        ):
            if res.get(url_k):
                res[full_k] = f"{STUDIO_URL}{res[url_k]}"
        return res

    if name == "list_jobs":
        limit = max(1, min(40, int(args.get("limit") or 15)))
        jobs = _http_json("/api/jobs").get("jobs", [])[:limit]
        packs = _http_json("/api/packs").get("packs", [])[:10]
        return {"jobs": jobs, "recent_packs": packs}

    if name == "get_job_status":
        job_id = str(args.get("job_id") or "").strip()
        js_path = f"/api/job_state?job_id={quote(job_id, safe='')}" if job_id else "/api/job_state"
        st = _http_json(js_path)
        job_info = st.get("job", {}) or {}
        q_info = st.get("queue", {}) or {}
        queried_item = st.get("queried_item")
        queued_n = (
            int(q_info["queued_count"])
            if q_info.get("queued_count") is not None
            else sum(1 for it in (q_info.get("items") or []) if str(it.get("status") or "").lower() == "queued")
        )
        active_log_tail = list(job_info.get("log_tail") or [])
        same_active = bool(job_id and str(job_info.get("job_id") or "") == job_id)
        out: dict[str, Any] = {
            "active_job": job_info,
            "queue": q_info,
            "status_summary": f"running={bool(job_info.get('running'))}, stage={job_info.get('stage') or 'idle'}, queued={queued_n}",
            "log_tail": active_log_tail if (not job_id or same_active) else [],
            "file_paths": [],
        }
        if job_id:
            if isinstance(queried_item, dict):
                out["status"] = queried_item.get("status")
                out["error"] = queried_item.get("error")
            out["queue_position"] = st.get("queue_position")
            out["jobs_ahead"] = st.get("jobs_ahead", 0)
            ja = _http_json(f"/api/job_assets/{quote(job_id, safe="")}")
            assets = []
            file_paths: list[str] = []
            for a in ja.get("assets", []):
                entry = dict(a)
                if a.get("file"):
                    entry["local_path"] = f"output/studio_jobs/{job_id}/{a['file']}"
                    file_paths.append(entry["local_path"])
                if a.get("preview_url"):
                    entry["full_preview_url"] = f"{STUDIO_URL}{a['preview_url']}"
                assets.append(entry)
            out["file_paths"] = file_paths
            job_log_tail = list(ja.get("log_tail") or [])
            if job_log_tail:
                out["log_tail"] = job_log_tail
            elif not same_active:
                out["log_tail"] = []
            out["job_details"] = {
                "job_id": job_id,
                "status": out.get("status"),
                "queue_position": out.get("queue_position"),
                "jobs_ahead": out.get("jobs_ahead"),
                "error": out.get("error"),
                "summary": ja.get("summary"),
                "manifest_meta": ja.get("manifest_meta", {}),
                "review_counts": ja.get("review_counts", {}),
                "log_tail": out["log_tail"],
                "assets": assets,
            }
        return out

    if name == "set_review_status":
        job_id = str(args["job_id"]).strip()
        payload = {
            "assetIds": [str(x) for x in args["asset_ids"]],
            "state": str(args["state"]).strip().lower(),
            "note": str(args.get("note") or ""),
            "updatedBy": "mcp_agent",
        }
        res = _http_json(f"/api/jobs/{quote(job_id, safe="")}/review", method="POST", body=payload)
        return {
            "ok": res.get("ok", True),
            "job_id": job_id,
            "review_counts": res.get("review_counts", {}),
            "assets": [
                {
                    "id": a["id"],
                    "name": a["name"],
                    "review_state": a["review_state"],
                    "review_note": a["review_note"],
                    "approval_source": a.get("approval_source"),
                    "agent_recommendation": a.get("agent_recommendation"),
                }
                for a in res.get("assets", [])
            ],
        }

    if name == "reroll_or_promote":
        payload: dict[str, Any] = {
            "sourceJobId": str(args["source_job_id"]).strip(),
            "names": [str(n) for n in args["names"]],
            "mode": str(args.get("mode") or "reroll"),
            "seedOffset": int(args.get("seed_offset") if args.get("seed_offset") is not None else 1009),
            "autoReroll": int(args.get("auto_reroll") if args.get("auto_reroll") is not None else 1),
        }
        if args.get("batch_size") is not None:
            payload["batchSize"] = int(args["batch_size"])
        return _http_json("/api/run/rerun", method="POST", body=payload)

    def _normalize_keyframes(raw_kfs: Any, default_job_id: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for kf in list(raw_kfs or []):
            if not isinstance(kf, dict):
                continue
            row: dict[str, Any] = {
                "jobId": str(kf.get("job_id") or kf.get("jobId") or default_job_id).strip(),
                "file": str(kf["file"]).strip(),
            }
            if kf.get("prompt"):
                row["prompt"] = str(kf["prompt"]).strip()
            out.append(row)
        return out

    if name == "animate_sprite":
        src_jid = str(args["source_job_id"]).strip()
        payload = {
            "sourceJobId": src_jid,
            "sourceFile": str(args["source_file"]).strip(),
            "preset": str(args.get("preset") or "idle"),
            "prompt": str(args.get("prompt") or ""),
            "seed": int(args.get("seed") if args.get("seed") is not None else 9701),
            "jobName": str(args.get("job_name") or ""),
        }
        if args.get("end_file"):
            payload["endFile"] = str(args["end_file"]).strip()
            payload["endJobId"] = str(args.get("end_job_id") or src_jid).strip()
        if args.get("keyframes"):
            payload["keyframes"] = _normalize_keyframes(args["keyframes"], src_jid)
        if "return_to_start" in args and args["return_to_start"] is not None:
            payload["returnToStart"] = bool(args["return_to_start"])
        if args.get("character_id"):
            payload["characterId"] = str(args["character_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("fps") is not None:
            payload["fps"] = int(args["fps"])
        if args.get("target_frames") is not None:
            payload["targetFrames"] = int(args["target_frames"])
        if args.get("cell_size") is not None:
            payload["cellSize"] = int(args["cell_size"])
        if args.get("pixel_art_grid") is not None:
            payload["pixelArtGrid"] = int(args["pixel_art_grid"])
        if args.get("pixel_colors") is not None:
            payload["pixelColors"] = int(args["pixel_colors"])
        if args.get("loop_mode"):
            payload["loopMode"] = str(args["loop_mode"]).strip()
        if args.get("quality_tier"):
            payload["qualityTier"] = str(args["quality_tier"]).strip()
        if args.get("motion_control"):
            payload["motionControl"] = str(args["motion_control"]).strip()
        if isinstance(args.get("custom_pose_joints"), dict) and args["custom_pose_joints"]:
            payload["customPoseJoints"] = dict(args["custom_pose_joints"])
        if isinstance(args.get("custom_pose_keyframes"), list) and args["custom_pose_keyframes"]:
            payload["customPoseKeyframes"] = list(args["custom_pose_keyframes"])
        if args.get("wan_quant"):
            payload["wanQuant"] = str(args["wan_quant"]).strip()
        if args.get("sage_attention"):
            payload["sageAttention"] = str(args["sage_attention"]).strip()
        if args.get("compile_backend"):
            payload["compileBackend"] = str(args["compile_backend"]).strip()
        if "canonical_scale" in args and args["canonical_scale"] is not None:
            payload["canonicalScale"] = bool(args["canonical_scale"])
        if args.get("easy_cache") is not None:
            payload["easyCache"] = float(args["easy_cache"])
        if args.get("video_backend"):
            payload["videoBackend"] = str(args["video_backend"]).strip()
        if args.get("video_workflow_id"):
            payload["videoWorkflowId"] = str(args["video_workflow_id"]).strip()
        if isinstance(args.get("custom_workflow"), dict):
            payload["customWorkflow"] = dict(args["custom_workflow"])
        if isinstance(args.get("workflow_bindings"), dict):
            payload["workflowBindings"] = dict(args["workflow_bindings"])
        if isinstance(args.get("video_model_overrides"), dict):
            payload["videoModelOverrides"] = dict(args["video_model_overrides"])
        if args.get("source_fps") is not None:
            payload["sourceFps"] = float(args["source_fps"])
        if args.get("clean_stray_islands"):
            payload["cleanStrayIslands"] = str(args["clean_stray_islands"]).strip()
        if "sync_audio" in args and args["sync_audio"] is not None:
            payload["syncAudio"] = bool(args["sync_audio"])
        return _http_json("/api/run/animate", method="POST", body=payload)

    if name == "batch_animate_sprites":
        raw_items = list(args.get("items") or [])
        items_out: list[dict[str, Any]] = []
        for it in raw_items:
            it_src_jid = str(it["source_job_id"]).strip()
            entry: dict[str, Any] = {
                "sourceJobId": it_src_jid,
                "sourceFile": str(it["source_file"]).strip(),
                "preset": str(it.get("preset") or "idle"),
            }
            if it.get("end_file"):
                entry["endFile"] = str(it["end_file"]).strip()
                entry["endJobId"] = str(it.get("end_job_id") or it_src_jid).strip()
            if it.get("keyframes"):
                entry["keyframes"] = _normalize_keyframes(it["keyframes"], it_src_jid)
            if "return_to_start" in it and it["return_to_start"] is not None:
                entry["returnToStart"] = bool(it["return_to_start"])
            if it.get("character_id"):
                entry["characterId"] = str(it["character_id"]).strip()
            if it.get("prompt") is not None:
                entry["prompt"] = str(it["prompt"])
            if it.get("seed") is not None:
                entry["seed"] = int(it["seed"])
            if it.get("job_name"):
                entry["jobName"] = str(it["job_name"]).strip()
            if it.get("target_frames") is not None:
                entry["targetFrames"] = int(it["target_frames"])
            if it.get("fps") is not None:
                entry["fps"] = int(it["fps"])
            if it.get("loop_mode"):
                entry["loopMode"] = str(it["loop_mode"]).strip()
            if it.get("motion_control"):
                entry["motionControl"] = str(it["motion_control"]).strip()
            if isinstance(it.get("custom_pose_joints"), dict) and it["custom_pose_joints"]:
                entry["customPoseJoints"] = dict(it["custom_pose_joints"])
            if isinstance(it.get("custom_pose_keyframes"), list) and it["custom_pose_keyframes"]:
                entry["customPoseKeyframes"] = list(it["custom_pose_keyframes"])
            if it.get("easy_cache") is not None:
                entry["easyCache"] = float(it["easy_cache"])
            if it.get("video_backend"):
                entry["videoBackend"] = str(it["video_backend"]).strip()
            if it.get("video_workflow_id"):
                entry["videoWorkflowId"] = str(it["video_workflow_id"]).strip()
            if isinstance(it.get("custom_workflow"), dict):
                entry["customWorkflow"] = dict(it["custom_workflow"])
            if isinstance(it.get("workflow_bindings"), dict):
                entry["workflowBindings"] = dict(it["workflow_bindings"])
            if isinstance(it.get("video_model_overrides"), dict):
                entry["videoModelOverrides"] = dict(it["video_model_overrides"])
            if it.get("source_fps") is not None:
                entry["sourceFps"] = float(it["source_fps"])
            if it.get("clean_stray_islands"):
                entry["cleanStrayIslands"] = str(it["clean_stray_islands"]).strip()
            if "sync_audio" in it and it["sync_audio"] is not None:
                entry["syncAudio"] = bool(it["sync_audio"])
            items_out.append(entry)
        payload: dict[str, Any] = {"items": items_out}
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("job_name"):
            payload["jobName"] = str(args["job_name"]).strip()
        for ak, pk in (
            ("fps", "fps"),
            ("target_frames", "targetFrames"),
            ("cell_size", "cellSize"),
            ("pixel_art_grid", "pixelArtGrid"),
            ("pixel_colors", "pixelColors"),
        ):
            if args.get(ak) is not None:
                payload[pk] = int(args[ak])
        for ak, pk in (
            ("loop_mode", "loopMode"),
            ("quality_tier", "qualityTier"),
            ("motion_control", "motionControl"),
            ("wan_quant", "wanQuant"),
            ("sage_attention", "sageAttention"),
            ("compile_backend", "compileBackend"),
        ):
            if args.get(ak):
                payload[pk] = str(args[ak]).strip()
        if "canonical_scale" in args and args["canonical_scale"] is not None:
            payload["canonicalScale"] = bool(args["canonical_scale"])
        if args.get("easy_cache") is not None:
            payload["easyCache"] = float(args["easy_cache"])
        if args.get("video_backend"):
            payload["videoBackend"] = str(args["video_backend"]).strip()
        if args.get("video_workflow_id"):
            payload["videoWorkflowId"] = str(args["video_workflow_id"]).strip()
        if isinstance(args.get("custom_workflow"), dict):
            payload["customWorkflow"] = dict(args["custom_workflow"])
        if isinstance(args.get("workflow_bindings"), dict):
            payload["workflowBindings"] = dict(args["workflow_bindings"])
        if isinstance(args.get("video_model_overrides"), dict):
            payload["videoModelOverrides"] = dict(args["video_model_overrides"])
        if args.get("source_fps") is not None:
            payload["sourceFps"] = float(args["source_fps"])
        if args.get("clean_stray_islands"):
            payload["cleanStrayIslands"] = str(args["clean_stray_islands"]).strip()
        if "sync_audio" in args and args["sync_audio"] is not None:
            payload["syncAudio"] = bool(args["sync_audio"])
        return _http_json("/api/run/animate/batch", method="POST", body=payload)

    if name == "export_pack":
        t_eng = str(args.get("target_engine") or "").strip().lower()
        inc_godot = bool(args["include_godot"]) if "include_godot" in args else (t_eng != "unity")
        inc_unity = bool(args["include_unity"]) if "include_unity" in args else (t_eng == "unity")
        payload = {
            "jobId": str(args["job_id"]).strip(),
            "assetIds": args.get("asset_ids"),
            "approvedOnly": bool(args.get("approved_only", False)),
            "packName": str(args.get("pack_name") or ""),
            "includeGodot": inc_godot,
            "includeUnity": inc_unity,
            "includeAseprite": bool(args.get("include_aseprite", True)),
            "godotResRoot": str(args.get("godot_res_root") or ""),
            "trimAtlas": bool(args.get("trim_atlas", False)),
            "powerOfTwo": bool(args.get("power_of_two", False)),
        }
        if "pixel_crisp" in args and args["pixel_crisp"] is not None:
            payload["pixelCrisp"] = bool(args["pixel_crisp"])
        if t_eng:
            payload["targetEngine"] = t_eng
        res = _http_json("/api/export_pack", method="POST", body=payload)
        if res.get("download_url"):
            res["download_full_url"] = f"{STUDIO_URL}{res['download_url']}"
        paths: list[str] = []
        if res.get("zip_path"):
            paths.append(str(res["zip_path"]))
        if res.get("pack_dir"):
            paths.append(str(res["pack_dir"]))
        if res.get("files") and isinstance(res["files"], list):
            paths.extend(str(f) for f in res["files"])
        if paths:
            res["file_paths"] = paths
        return res

    if name == "generate_character_kit":
        payload = {
            "sourceJobId": str(args["source_job_id"]).strip(),
            "sourceFile": str(args["source_file"]).strip(),
            "poses": args.get("poses") or ["front", "back", "attack_pose"],
            "tier": str(args.get("tier") or "pbr20"),
            "quant": str(args.get("quant") or "auto"),
            "seed": int(args.get("seed") if args.get("seed") is not None else 9801),
            "autoReroll": int(args.get("auto_reroll") if args.get("auto_reroll") is not None else 1),
            "jobName": str(args.get("job_name") or ""),
        }
        if args.get("character_id"):
            payload["characterId"] = str(args["character_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("export_size") is not None:
            payload["exportSize"] = int(args["export_size"])
        if args.get("pixel_art_grid") is not None:
            payload["pixelArtGrid"] = int(args["pixel_art_grid"])
        if args.get("pixel_colors") is not None:
            payload["pixelColors"] = int(args["pixel_colors"])
        if args.get("attack_archetype"):
            payload["attackArchetype"] = str(args["attack_archetype"]).strip()
        if args.get("subject_type"):
            payload["subjectType"] = str(args["subject_type"]).strip()
        if "use_project_style" in args and args["use_project_style"] is not None:
            payload["useProjectStyle"] = bool(args["use_project_style"])
        if "auto_pose_guide" in args and args["auto_pose_guide"] is not None:
            payload["autoPoseGuide"] = bool(args["auto_pose_guide"])
        if args.get("pose_guide_prompt"):
            payload["poseGuidePrompt"] = str(args["pose_guide_prompt"]).strip()
        if args.get("pose_guide_target"):
            payload["poseGuideTarget"] = str(args["pose_guide_target"]).strip()
        if args.get("pose_guide_b64"):
            payload["poseGuideB64"] = str(args["pose_guide_b64"]).strip()
        if isinstance(args.get("pose_joints"), dict) and args["pose_joints"]:
            payload["poseJoints"] = dict(args["pose_joints"])
        return _http_json("/api/run/character_kit", method="POST", body=payload)

    if name == "run_asset_qa":
        job_id = str(args["job_id"]).strip()
        params: list[str] = []
        if bool(args.get("force", False)):
            params.append("force=1")
        if bool(args.get("enable_vlm", False)):
            params.append("enable_vlm=1")
        suffix = ("?" + "&".join(params)) if params else ""
        res = _http_json(f"/api/jobs/{quote(job_id, safe="")}/qa{suffix}")
        return {
            "ok": res.get("ok", True),
            "job_id": job_id,
            "qa_summary": res.get("qa_summary"),
            "qa_assets": res.get("qa_assets", {}),
        }

    if name == "save_character_identity":
        payload = {
            "characterId": str(args["character_id"]).strip(),
            "displayName": str(args.get("display_name") or args["character_id"]).strip(),
            "heroJobId": str(args["hero_job_id"]).strip(),
            "heroFile": str(args["hero_file"]).strip(),
            "speciesArchetype": str(args.get("species_archetype") or ""),
            "anatomyTraits": list(args.get("anatomy_traits") or []),
            "equipment": list(args.get("equipment") or []),
            "wornCostume": list(args.get("worn_costume") or []),
            "colorPalette": list(args.get("color_palette") or []),
            "negativeLocks": list(args.get("negative_locks") or []),
            "createdBy": "mcp_agent",
        }
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        return _http_json("/api/characters", method="POST", body=payload)

    if name == "list_character_identities":
        return _http_json("/api/characters")

    if name == "get_character_identity":
        cid = str(args["character_id"]).strip()
        return _http_json(f"/api/characters/{quote(cid, safe="")}")

    if name == "recommend_asset_review":
        job_id = str(args["job_id"]).strip()
        payload = {
            "assetIds": [str(x) for x in args["asset_ids"]],
            "state": str(args["state"]).strip().lower(),
            "note": str(args.get("note") or ""),
            "updatedBy": "mcp_agent",
        }
        res = _http_json(f"/api/jobs/{quote(job_id, safe="")}/recommend", method="POST", body=payload)
        return {
            "ok": res.get("ok", True),
            "job_id": job_id,
            "review_counts": res.get("review_counts", {}),
            "assets": [
                {
                    "id": a["id"],
                    "name": a["name"],
                    "review_state": a["review_state"],
                    "agent_recommendation": a.get("agent_recommendation"),
                }
                for a in res.get("assets", [])
            ],
        }

    if name == "export_character_pack":
        sources = [
            {"jobId": str(s["job_id"]).strip(), "assetIds": s.get("asset_ids")}
            for s in (args.get("sources") or [])
        ]
        t_eng = str(args.get("target_engine") or "").strip().lower()
        inc_godot = bool(args["include_godot"]) if "include_godot" in args else (t_eng != "unity")
        inc_unity = bool(args["include_unity"]) if "include_unity" in args else (t_eng == "unity")
        payload = {
            "characterName": str(args["character_name"]).strip(),
            "characterId": str(args.get("character_id") or "").strip(),
            "sources": sources,
            "approvedOnly": bool(args.get("approved_only", True)),
            "includeGodot": inc_godot,
            "includeUnity": inc_unity,
            "includeAseprite": bool(args.get("include_aseprite", True)),
            "godotResRoot": str(args.get("godot_res_root") or ""),
            "trimAtlas": bool(args.get("trim_atlas", False)),
            "powerOfTwo": bool(args.get("power_of_two", False)),
        }
        if "pixel_crisp" in args and args["pixel_crisp"] is not None:
            payload["pixelCrisp"] = bool(args["pixel_crisp"])
        if t_eng:
            payload["targetEngine"] = t_eng
        res = _http_json("/api/export_character_pack", method="POST", body=payload)
        if res.get("download_url"):
            res["download_full_url"] = f"{STUDIO_URL}{res['download_url']}"
        return res

    if name == "manage_queue":
        action = str(args["action"]).strip()
        pid = str(args.get("project_id") or "").strip()
        if action == "status":
            qs = f"?{urlencode({'project_id': pid})}" if pid else ""
            return _http_json(f"/api/queue{qs}")
        if action == "pause":
            return _http_json("/api/queue/pause", method="POST", body={})
        if action == "resume":
            return _http_json("/api/queue/resume", method="POST", body={})
        if action == "cancel_active":
            payload: dict[str, Any] = {"cancelAll": bool(args.get("cancel_all", False))}
            if args.get("job_id"):
                payload["jobId"] = str(args["job_id"]).strip()
            if pid:
                payload["projectId"] = pid
            return _http_json("/api/cancel", method="POST", body=payload)
        if action == "remove_queued":
            jid = str(args.get("job_id") or "").strip()
            if not jid:
                raise ValueError("job_id is required for remove_queued")
            qs = f"?{urlencode({'project_id': pid})}" if pid else ""
            return _http_json(f"/api/queue/{quote(jid, safe="")}{qs}", method="DELETE")
        raise ValueError(f"Unknown queue action: {action}")

    if name == "create_project":
        payload: dict[str, Any] = {
            "name": str(args["name"]).strip(),
            "description": str(args.get("description") or ""),
            "defaultProfile": str(args.get("default_profile") or ""),
            "targetEngine": str(args.get("target_engine") or "godot4"),
            "perspective": str(args.get("perspective") or "2d_side"),
            "defaultResolution": int(args.get("default_resolution") if args.get("default_resolution") is not None else 512),
            "tags": list(args.get("tags") or []),
            "notes": str(args.get("notes") or ""),
        }
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("palette") is not None:
            payload["palette"] = args["palette"]
        if args.get("style_guide") is not None:
            payload["styleGuide"] = args["style_guide"]
        return _http_json("/api/projects", method="POST", body=payload)

    if name == "list_projects":
        return _http_json("/api/projects")

    if name == "get_project":
        pid = str(args["project_id"]).strip()
        return _http_json(f"/api/projects/{quote(pid, safe="")}")

    if name == "update_project":
        pid = str(args["project_id"]).strip()
        payload = {}
        mapping = {
            "name": "name",
            "description": "description",
            "default_profile": "defaultProfile",
            "target_engine": "targetEngine",
            "perspective": "perspective",
            "default_resolution": "defaultResolution",
            "palette": "palette",
            "tags": "tags",
            "notes": "notes",
            "references": "references",
            "style_guide": "styleGuide",
        }
        for k_in, k_out in mapping.items():
            if k_in in args and args[k_in] is not None:
                payload[k_out] = args[k_in]
        return _http_json(f"/api/projects/{quote(pid, safe="")}", method="PATCH", body=payload)

    if name == "link_job_to_project":
        pid = str(args["project_id"]).strip()
        jid = str(args["job_id"]).strip()
        action = str(args.get("action") or "attach").strip().lower()
        return _http_json(
            f"/api/projects/{quote(pid, safe="")}/jobs",
            method="POST",
            body={"jobId": jid, "action": action},
        )

    if name == "list_project_assets":
        pid = str(args["project_id"]).strip()
        params: dict[str, str] = {}
        if args.get("kind"):
            params["kind"] = str(args["kind"]).strip()
        if args.get("review_state"):
            params["review_state"] = str(args["review_state"]).strip()
        if args.get("search"):
            params["search"] = str(args["search"]).strip()
        qs = f"?{urlencode(params)}" if params else ""
        res = _http_json(f"/api/projects/{quote(pid, safe="")}/assets{qs}")
        for a in res.get("assets", []):
            if a.get("file") and a.get("job_id"):
                a["local_path"] = f"output/studio_jobs/{a['job_id']}/{a['file']}"
            if a.get("preview_url"):
                a["full_preview_url"] = f"{STUDIO_URL}{a['preview_url']}"
        return res

    if name == "generate_ui_kit":
        payload: dict[str, Any] = {
            "name": str(args["name"]).strip(),
            "preset": str(args.get("preset") if args.get("preset") is not None else "custom").strip() or "custom",
            "description": str(args.get("description") or ""),
            "generateIcons": bool(args.get("generate_icons", True)),
            "tier": str(args.get("tier") or "pbr20"),
            "seed": int(args.get("seed") if args.get("seed") is not None else 9901),
        }
        if args.get("kit_id"):
            payload["kitId"] = str(args["kit_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("default_layout"):
            payload["defaultLayout"] = str(args["default_layout"]).strip().lower()
        if args.get("surface_texture_prompt") is not None:
            payload["surfaceTexturePrompt"] = str(args["surface_texture_prompt"])
        if args.get("design_system") is not None:
            payload["designSystem"] = args["design_system"]
        if args.get("ui_copy") is not None:
            payload["uiCopy"] = args["ui_copy"]
        if args.get("icons") is not None:
            payload["icons"] = args["icons"]
        return _http_json("/api/ui_kits/generate", method="POST", body=payload)

    if name == "list_ui_kits":
        pid = str(args.get("project_id") or "").strip()
        qs = f"?{urlencode({'project_id': pid})}" if pid else ""
        kits_res = _http_json(f"/api/ui_kits{qs}")
        presets_res = _http_json("/api/ui_kits/presets")
        return {
            "ui_kits": kits_res.get("ui_kits", []),
            "presets": presets_res.get("presets", []),
        }

    if name == "get_ui_kit":
        kid = str(args["kit_id"]).strip()
        res = _http_json(f"/api/ui_kits/{quote(kid, safe="")}")
        kit = res.get("ui_kit") or {}
        for comp in kit.get("components", []):
            if comp.get("file"):
                comp["local_path"] = f"output/ui_kits/{kid}/{comp['file']}"
            if comp.get("preview_url"):
                comp["full_preview_url"] = f"{STUDIO_URL}{comp['preview_url']}"
        return res

    if name == "revise_ui_kit":
        kid = str(args["kit_id"]).strip()
        payload = {
            "regenerateGpu": bool(args.get("regenerate_gpu", False)),
            "tier": str(args.get("tier") or "pbr20"),
            "seed": int(args.get("seed") if args.get("seed") is not None else 10101),
            "reason": str(args.get("reason") or "Design revision"),
        }
        if args.get("design_system") is not None:
            payload["designSystem"] = args["design_system"]
        if args.get("ui_copy") is not None:
            payload["uiCopy"] = args["ui_copy"]
        if args.get("default_layout"):
            payload["defaultLayout"] = str(args["default_layout"]).strip().lower()
        if args.get("surface_texture_prompt") is not None:
            payload["surfaceTexturePrompt"] = str(args["surface_texture_prompt"])
        if args.get("add_icons") is not None:
            payload["addIcons"] = args["add_icons"]
        if args.get("remove_icon_ids") is not None:
            payload["removeIconIds"] = [str(x) for x in args["remove_icon_ids"]]
        if args.get("component_ids") is not None:
            payload["componentIds"] = [str(x) for x in args["component_ids"]]
        if args.get("prompt_overrides") is not None:
            payload["promptOverrides"] = args["prompt_overrides"]
        return _http_json(f"/api/ui_kits/{quote(kid, safe="")}/revise", method="POST", body=payload)

    if name == "review_ui_kit_component":
        kid = str(args["kit_id"]).strip()
        mode = str(args.get("mode") or "recommend").strip().lower()
        payload = {
            "componentIds": [str(x) for x in args["component_ids"]],
            "state": str(args["state"]).strip().lower(),
            "note": str(args.get("note") or ""),
            "updatedBy": "mcp_agent",
        }
        endpoint = "review" if mode == "review" else "recommend"
        return _http_json(f"/api/ui_kits/{quote(kid, safe="")}/{endpoint}", method="POST", body=payload)

    if name == "export_ui_kit":
        kid = str(args["kit_id"]).strip()
        payload = {
            "targetEngine": str(args.get("target_engine") or "godot4").strip().lower(),
            "approvedOnly": bool(args.get("approved_only", False)),
            "godotResRoot": str(args.get("godot_res_root") or ""),
            "packName": str(args.get("pack_name") or ""),
        }
        res = _http_json(f"/api/ui_kits/{quote(kid, safe="")}/export", method="POST", body=payload)
        if res.get("download_url"):
            res["download_full_url"] = f"{STUDIO_URL}{res['download_url']}"
        return res

    if name == "save_ui_preset":
        payload: dict[str, Any] = {
            "name": str(args["name"]).strip(),
            "description": str(args.get("description") or ""),
            "defaultLayout": str(args.get("default_layout") or "inventory").strip().lower(),
            "surfaceTexturePrompt": str(args.get("surface_texture_prompt") or ""),
        }
        if args.get("preset_id"):
            payload["presetId"] = str(args["preset_id"]).strip()
        if args.get("design_system") is not None:
            payload["designSystem"] = args["design_system"]
        if args.get("ui_copy") is not None:
            payload["uiCopy"] = args["ui_copy"]
        if args.get("icons") is not None:
            payload["icons"] = args["icons"]
        return _http_json("/api/ui_kits/presets", method="POST", body=payload)

    if name == "delete_ui_preset":
        pid = str(args["preset_id"]).strip()
        return _http_json(f"/api/ui_kits/presets/{quote(pid, safe="")}", method="DELETE")

    if name == "suggest_ui_style":
        payload = {
            "brief": str(args["brief"]).strip(),
            "layout": str(args.get("layout") or "inventory").strip().lower(),
        }
        return _http_json("/api/ui_kits/suggest_style", method="POST", body=payload)

    def _export_kit_call(base_path: str) -> dict[str, Any]:
        kid = str(args["kit_id"]).strip()
        payload = {
            "targetEngine": str(args.get("target_engine") or "godot4").strip().lower(),
            "approvedOnly": bool(args.get("approved_only", False)),
            "godotResRoot": str(args.get("godot_res_root") or ""),
            "packName": str(args.get("pack_name") or ""),
        }
        res = _http_json(f"{base_path}/{quote(kid, safe="")}/export", method="POST", body=payload)
        if res.get("download_url"):
            res["download_full_url"] = f"{STUDIO_URL}{res['download_url']}"
        return res

    if name == "suggest_world_kit":
        payload = {
            "brief": str(args["brief"]).strip(),
            "perspective": str(args.get("perspective") or "top_down").strip().lower(),
        }
        return _http_json("/api/world_kits/suggest", method="POST", body=payload)

    if name == "generate_world_kit":
        payload: dict[str, Any] = {
            "name": str(args["name"]).strip(),
            "description": str(args.get("description") or ""),
            "tileSize": int(args.get("tile_size") if args.get("tile_size") is not None else 128),
            "pixelCrisp": bool(args.get("pixel_crisp", False)),
            "collisionEnabled": bool(args.get("collision_enabled", True)),
            "primaryTerrainPrompt": str(args.get("primary_terrain_prompt") or ""),
            "secondaryTerrainPrompt": str(args.get("secondary_terrain_prompt") or ""),
            "backdropPrompt": str(args.get("backdrop_prompt") or ""),
            "generateGpu": bool(args.get("generate_gpu", True)),
            "tier": str(args.get("tier") or "pbr20").strip(),
            "seed": int(args.get("seed") if args.get("seed") is not None else 12101),
        }
        if args.get("perspective"):
            payload["perspective"] = str(args["perspective"]).strip().lower()
        if args.get("kit_id"):
            payload["kitId"] = str(args["kit_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("props") is not None:
            payload["props"] = args["props"]
        if args.get("only") is not None:
            payload["only"] = [str(x) for x in args["only"]]
        return _http_json("/api/world_kits/generate", method="POST", body=payload)

    if name == "list_world_kits":
        pid = str(args.get("project_id") or "").strip()
        qs = f"?project_id={quote(pid, safe="")}" if pid else ""
        return _http_json(f"/api/world_kits{qs}")

    if name == "get_world_kit":
        kid = str(args["kit_id"]).strip()
        return _http_json(f"/api/world_kits/{quote(kid, safe="")}")

    if name == "review_world_kit":
        kid = str(args["kit_id"]).strip()
        mode = str(args.get("mode") or "recommend").strip().lower()
        endpoint = "review" if mode == "review" else "recommend"
        payload = {
            "componentIds": [str(x) for x in args["component_ids"]],
            "state": str(args["state"]).strip().lower(),
            "note": str(args.get("note") or ""),
            "updatedBy": "mcp_agent",
        }
        return _http_json(f"/api/world_kits/{quote(kid, safe="")}/{endpoint}", method="POST", body=payload)

    if name == "export_world_kit":
        return _export_kit_call("/api/world_kits")

    if name == "suggest_vfx_kit":
        return _http_json("/api/vfx_kits/suggest", method="POST", body={"brief": str(args["brief"]).strip()})

    if name == "generate_vfx_kit":
        payload = {
            "name": str(args["name"]).strip(),
            "description": str(args.get("description") or ""),
            "effectType": str(args.get("effect_type") or "burst").strip().lower(),
            "blendMode": str(args.get("blend_mode") or "additive").strip().lower(),
            "generationMode": str(args.get("generation_mode") or "auto").strip().lower(),
            "frameCount": int(args.get("frame_count") if args.get("frame_count") is not None else 8),
            "frameSize": int(args.get("frame_size") if args.get("frame_size") is not None else 256),
            "fps": int(args.get("fps") if args.get("fps") is not None else 16),
            "loop": bool(args.get("loop", False)),
            "pixelCrisp": bool(args.get("pixel_crisp", False)),
            "atlasLayout": str(args.get("atlas_layout") or "strip").strip().lower(),
            "prompt": str(args.get("prompt") or ""),
            "generateGpu": bool(args.get("generate_gpu", True)),
            "tier": str(args.get("tier") or "pbr20").strip(),
            "seed": int(args.get("seed") if args.get("seed") is not None else 13101),
        }
        if args.get("primary_color"):
            payload["primaryColor"] = str(args["primary_color"]).strip()
        if args.get("secondary_color"):
            payload["secondaryColor"] = str(args["secondary_color"]).strip()
        if args.get("kit_id"):
            payload["kitId"] = str(args["kit_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        return _http_json("/api/vfx_kits/generate", method="POST", body=payload)

    if name == "batch_generate_vfx_kits":
        kits_in = list(args.get("kits") or [])
        kits_out: list[dict[str, Any]] = []
        for k in kits_in:
            kentry: dict[str, Any] = {"name": str(k["name"]).strip()}
            for ak, pk in (
                ("kit_id", "kitId"),
                ("description", "description"),
                ("effect_type", "effectType"),
                ("blend_mode", "blendMode"),
                ("generation_mode", "generationMode"),
                ("atlas_layout", "atlasLayout"),
                ("primary_color", "primaryColor"),
                ("secondary_color", "secondaryColor"),
                ("prompt", "prompt"),
            ):
                if k.get(ak) is not None:
                    kentry[pk] = str(k[ak]).strip()
            for ak, pk in (
                ("frame_count", "frameCount"),
                ("frame_size", "frameSize"),
                ("fps", "fps"),
                ("seed", "seed"),
            ):
                if k.get(ak) is not None:
                    kentry[pk] = int(k[ak])
            for ak, pk in (("loop", "loop"), ("pixel_crisp", "pixelCrisp")):
                if ak in k and k[ak] is not None:
                    kentry[pk] = bool(k[ak])
            kits_out.append(kentry)
        payload: dict[str, Any] = {"kits": kits_out}
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("tier"):
            payload["tier"] = str(args["tier"]).strip()
        if args.get("generation_mode"):
            payload["generationMode"] = str(args["generation_mode"]).strip().lower()
        return _http_json("/api/vfx_kits/generate_batch", method="POST", body=payload)

    if name == "list_vfx_kits":
        pid = str(args.get("project_id") or "").strip()
        qs = f"?project_id={quote(pid, safe="")}" if pid else ""
        return _http_json(f"/api/vfx_kits{qs}")

    if name == "get_vfx_kit":
        kid = str(args["kit_id"]).strip()
        return _http_json(f"/api/vfx_kits/{quote(kid, safe="")}")

    if name == "review_vfx_kit":
        kid = str(args["kit_id"]).strip()
        mode = str(args.get("mode") or "recommend").strip().lower()
        endpoint = "review" if mode == "review" else "recommend"
        payload = {
            "state": str(args["state"]).strip().lower(),
            "note": str(args.get("note") or ""),
            "updatedBy": "mcp_agent",
        }
        return _http_json(f"/api/vfx_kits/{quote(kid, safe="")}/{endpoint}", method="POST", body=payload)

    if name == "export_vfx_kit":
        return _export_kit_call("/api/vfx_kits")

    if name == "generate_sfx":
        payload = {
            "name": str(args["name"]).strip(),
            "prompt": str(args["prompt"]).strip(),
            "engine": str(args.get("engine") or "stable_audio_open_small").strip().lower(),
            "duration_s": float(args["duration_s"]) if args.get("duration_s") is not None else 1.8,
            "variants": int(args["variants"]) if args.get("variants") is not None else 3,
            "dsp_preset": str(args.get("dsp_preset") or "none").strip().lower(),
            "loop": bool(args.get("loop", False)),
            "seed": int(args["seed"]) if args.get("seed") is not None else 4201,
            "generate_gpu": bool(args.get("generate_gpu", True)),
        }
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        return _http_json("/api/audio_kits/generate_sfx", method="POST", body=payload)

    if name == "batch_generate_sfx":
        payload = {
            "name": str(args["name"]).strip(),
            "cues": list(args.get("cues") or []),
            "engine": str(args.get("engine") or "stable_audio_open_small").strip().lower(),
            "variants": int(args["variants"]) if args.get("variants") is not None else 3,
            "generate_gpu": bool(args.get("generate_gpu", True)),
        }
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        return _http_json("/api/audio_kits/generate_sfx_batch", method="POST", body=payload)

    if name == "list_audio_kits":
        pid = str(args.get("project_id") or "").strip()
        qs = f"?project_id={quote(pid, safe='')}" if pid else ""
        return _http_json(f"/api/audio_kits{qs}")

    if name == "get_audio_kit":
        kid = str(args["kit_id"]).strip()
        return _http_json(f"/api/audio_kits/{quote(kid, safe='')}")

    if name == "review_audio_kit":
        kid = str(args["kit_id"]).strip()
        payload = {
            "take_id": str(args["take_id"]).strip(),
            "review_state": str(args["review_state"]).strip().lower(),
            "note": str(args.get("note") or ""),
        }
        return _http_json(f"/api/audio_kits/{quote(kid, safe='')}/review", method="POST", body=payload)

    if name == "export_audio_pack":
        kid = str(args["kit_id"]).strip()
        payload = {
            "target_engine": str(args.get("target_engine") or "godot4").strip().lower(),
            "approved_only": bool(args.get("approved_only", False)),
            "include_wav": bool(args.get("include_wav", True)),
            "include_ogg": bool(args.get("include_ogg", True)),
            "godot_res_root": str(args.get("godot_res_root") or "").strip(),
            "pack_name": str(args.get("pack_name") or "").strip(),
            "allow_non_commercial": bool(args.get("allow_non_commercial", False)),
        }
        return _http_json(f"/api/audio_kits/{quote(kid, safe='')}/export", method="POST", body=payload)

    if name == "lock_voice_anchor":
        vid = str(args["voice_id"]).strip()
        payload = {
            "kit_id": str(args["kit_id"]).strip(),
            "take_id": str(args["take_id"]).strip(),
            "reference_text": str(args.get("reference_text") or "").strip(),
        }
        return _http_json(f"/api/voice_identities/{quote(vid, safe='')}/lock_take", method="POST", body=payload)

    if name == "save_voice_identity":
        payload = {
            "name": str(args["name"]).strip(),
            "engine": str(args.get("engine") or "qwen3_tts_voicedesign").strip().lower(),
            "voice_description": str(args.get("voice_description") or "").strip(),
            "speaker_preset": str(args.get("speaker_preset") or "Ryan").strip(),
            "language": str(args.get("language") or "English").strip(),
            "default_emotion": str(args.get("default_emotion") or "neutral").strip().lower(),
            "default_delivery_style": str(args.get("default_delivery_style") or "").strip(),
            "default_exaggeration": float(args["default_exaggeration"]) if args.get("default_exaggeration") is not None else 0.5,
            "default_cfg_weight": float(args["default_cfg_weight"]) if args.get("default_cfg_weight") is not None else 0.5,
            "default_dsp_preset": str(args.get("default_dsp_preset") or "none").strip().lower(),
            "reference_text": str(args.get("reference_text") or "").strip(),
        }
        if args.get("voice_id"):
            payload["voice_id"] = str(args["voice_id"]).strip()
        if args.get("character_id"):
            payload["character_id"] = str(args["character_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        return _http_json("/api/voice_identities", method="POST", body=payload)

    if name == "list_voice_identities":
        pid = str(args.get("project_id") or "").strip()
        qs = f"?project_id={quote(pid, safe='')}" if pid else ""
        return _http_json(f"/api/voice_identities{qs}")

    if name == "generate_voice_line":
        has_voice_id = bool(str(args.get("voice_id") or "").strip())
        payload: dict[str, Any] = {
            "name": str(args["name"]).strip(),
            "text": str(args["text"]).strip(),
            "variants": int(args["variants"]) if args.get("variants") is not None else 3,
            "seed": int(args["seed"]) if args.get("seed") is not None else 4201,
            "generate_gpu": bool(args.get("generate_gpu", True)),
        }
        if has_voice_id:
            payload["voiceId"] = str(args["voice_id"]).strip()
            if args.get("engine"):
                payload["engine"] = str(args["engine"]).strip().lower()
            if args.get("emotion"):
                payload["emotion"] = str(args["emotion"]).strip().lower()
            if args.get("delivery_style") is not None:
                payload["delivery_style"] = str(args["delivery_style"]).strip()
            if args.get("exaggeration") is not None:
                payload["exaggeration"] = float(args["exaggeration"])
            if args.get("cfg_weight") is not None:
                payload["cfg_weight"] = float(args["cfg_weight"])
            if args.get("voice_description") is not None:
                payload["voice_description"] = str(args["voice_description"]).strip()
            if args.get("speaker_preset"):
                payload["speaker_preset"] = str(args["speaker_preset"]).strip()
            if args.get("language"):
                payload["language"] = str(args["language"]).strip()
            if args.get("dsp_preset"):
                payload["dsp_preset"] = str(args["dsp_preset"]).strip().lower()
        else:
            payload.update({
                "engine": str(args.get("engine") or "qwen3_tts_voicedesign").strip().lower(),
                "emotion": str(args.get("emotion") or "neutral").strip().lower(),
                "delivery_style": str(args.get("delivery_style") or "").strip(),
                "exaggeration": float(args["exaggeration"]) if args.get("exaggeration") is not None else 0.5,
                "cfg_weight": float(args["cfg_weight"]) if args.get("cfg_weight") is not None else 0.5,
                "voice_description": str(args.get("voice_description") or "").strip(),
                "speaker_preset": str(args.get("speaker_preset") or "Ryan").strip(),
                "language": str(args.get("language") or "English").strip(),
                "dsp_preset": str(args.get("dsp_preset") or "none").strip().lower(),
            })
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        return _http_json("/api/audio_kits/generate_vo", method="POST", body=payload)

    if name == "batch_generate_dialogue":
        has_voice_id = bool(str(args.get("voice_id") or "").strip())
        payload = {
            "name": str(args["name"]).strip(),
            "lines": list(args.get("lines") or []),
            "variants": int(args["variants"]) if args.get("variants") is not None else 2,
            "generate_gpu": bool(args.get("generate_gpu", True)),
        }
        if has_voice_id:
            payload["voiceId"] = str(args["voice_id"]).strip()
            if args.get("engine"):
                payload["engine"] = str(args["engine"]).strip().lower()
        else:
            payload["engine"] = str(args.get("engine") or "qwen3_tts_voicedesign").strip().lower()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        return _http_json("/api/audio_kits/generate_vo", method="POST", body=payload)

    if name == "generate_music_track":
        payload = {
            "name": str(args["name"]).strip(),
            "prompt": str(args["prompt"]).strip(),
            "engine": str(args.get("engine") or "ace_step_1_5").strip().lower(),
            "bpm": int(args["bpm"]) if args.get("bpm") is not None else 120,
            "musical_key": str(args.get("musical_key") or "C minor").strip(),
            "duration_s": float(args["duration_s"]) if args.get("duration_s") is not None else 16.0,
            "instrumental": bool(args.get("instrumental", True)),
            "lyrics": str(args.get("lyrics") or "").strip(),
            "loop": bool(args.get("loop", True)),
            "loop_crossfade_s": float(args["loop_crossfade_s"]) if args.get("loop_crossfade_s") is not None else 0.8,
            "variants": int(args["variants"]) if args.get("variants") is not None else 2,
            "dsp_preset": str(args.get("dsp_preset") or "none").strip().lower(),
            "seed": int(args["seed"]) if args.get("seed") is not None else 4201,
            "generate_gpu": bool(args.get("generate_gpu", True)),
        }
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        return _http_json("/api/audio_kits/generate_music", method="POST", body=payload)

    if name == "get_animation_timeline":
        qs = urlencode({
            "target_type": str(args["target_type"]).strip(),
            "source_id": str(args["source_id"]).strip(),
            "item_id": str(args.get("item_id") or "").strip(),
        })
        return _http_json(f"/api/timeline?{qs}")

    if name == "set_animation_timeline":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
        }
        for k in ("fps", "loop", "frame_durations", "audio_cues", "boxes"):
            if k in args and args[k] is not None:
                payload[k] = args[k]
        return _http_json("/api/timeline", method="POST", body=payload)

    if name == "export_animation_timeline_pack":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
            "godotResRoot": str(args.get("godot_res_root") or ""),
            "packName": str(args.get("pack_name") or ""),
            "allowNonCommercial": bool(args.get("allow_non_commercial", False)),
        }
        return _http_json("/api/timeline/export", method="POST", body=payload)

    def _wb_target() -> dict[str, str]:
        return {
            "target_type": str(args["target_type"]).strip(),
            "source_id": str(args["source_id"]).strip(),
            "item_id": str(args.get("item_id") or "").strip(),
        }

    if name == "inspect_asset_workbench":
        qs = urlencode({**_wb_target(), "frame_index": int(args.get("frame_index") or 0)})
        return _http_json(f"/api/workbench/inspect?{qs}")

    if name == "refine_asset":
        merged_ops = dict(args.get("ops")) if isinstance(args.get("ops"), dict) else {}
        for k, v in args.items():
            if k not in ("target_type", "source_id", "item_id", "ops", "include_image", "operation_id") and v is not None and k not in merged_ops:
                merged_ops[k] = v
        req_body: dict[str, Any] = {"target": _wb_target(), "ops": merged_ops, "includeImage": bool(args.get("include_image", False))}
        if args.get("operation_id"):
            req_body["operationId"] = str(args["operation_id"]).strip()
        return _http_json("/api/workbench/apply", method="POST", body=req_body)

    if name == "revert_asset_refinement":
        return _http_json("/api/workbench/revert", method="POST", body={"target": _wb_target()})

    if name == "list_scenes":
        pid = str(args.get("project_id") or "").strip()
        qs = f"?project_id={quote(pid, safe="")}" if pid else ""
        return _http_json(f"/api/scenes{qs}")

    if name == "create_scene":
        payload = {
            "name": str(args["name"]).strip(),
            "description": str(args.get("description") or ""),
            "worldKitId": str(args["world_kit_id"]).strip(),
            "uiKitId": str(args.get("ui_kit_id") or ""),
        }
        if args.get("scene_id"):
            payload["sceneId"] = str(args["scene_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("perspective"):
            payload["perspective"] = str(args["perspective"]).strip().lower()
        if args.get("player") is not None:
            payload["player"] = args["player"]
        if args.get("props") is not None:
            payload["props"] = args["props"]
        if args.get("entities") is not None:
            payload["entities"] = args["entities"]
        if args.get("collisions") is not None:
            payload["collisions"] = args["collisions"]
        if args.get("vfx_bindings") is not None:
            payload["vfxBindings"] = args["vfx_bindings"]
        if args.get("audio") is not None:
            payload["audio"] = args["audio"]
        if args.get("tile_grid") is not None:
            payload["tileGrid"] = args["tile_grid"]
        return _http_json("/api/scenes", method="POST", body=payload)

    if name == "get_scene":
        sid = str(args["scene_id"]).strip()
        return _http_json(f"/api/scenes/{quote(sid, safe="")}")

    if name == "update_scene":
        sid = str(args["scene_id"]).strip()
        payload = {}
        for ak, pk in (
            ("name", "name"),
            ("description", "description"),
            ("tile_grid", "tileGrid"),
            ("map_width", "mapWidth"),
            ("map_height", "mapHeight"),
            ("player", "player"),
            ("props", "props"),
            ("entities", "entities"),
            ("collisions", "collisions"),
            ("audio", "audio"),
            ("vfx_bindings", "vfxBindings"),
            ("ui_kit_id", "uiKitId"),
        ):
            if ak in args and args[ak] is not None:
                payload[pk] = args[ak]
        return _http_json(f"/api/scenes/{quote(sid, safe='')}", method="PATCH", body=payload)

    if name == "export_scene_pack":
        sid = str(args["scene_id"]).strip()
        payload = {
            "targetEngine": str(args.get("target_engine") or "godot4").strip().lower(),
            "godotResRoot": str(args.get("godot_res_root") or ""),
            "packName": str(args.get("pack_name") or ""),
            "allowNonCommercial": bool(args.get("allow_non_commercial", False)),
        }
        res = _http_json(f"/api/scenes/{quote(sid, safe="")}/export", method="POST", body=payload)
        if res.get("download_url"):
            res["download_full_url"] = f"{STUDIO_URL}{res['download_url']}"
        return res

    if name == "generate_directional_character":
        payload = {
            "name": str(args["name"]).strip(),
            "description": str(args.get("description") or ""),
            "directionMode": str(args.get("direction_mode") or "4dir").strip().lower(),
            "actions": list(args.get("actions") or ["idle", "walk"]),
            "reuseHeroForDir": bool(args.get("reuse_hero_for_dir", True)),
            "heroFacing": str(args.get("hero_facing") or "e").strip().lower(),
            "animMode": str(args.get("anim_mode") or "fast_procedural").strip().lower(),
            "cellSize": int(args.get("cell_size") if args.get("cell_size") is not None else 256),
            "fps": int(args.get("fps") if args.get("fps") is not None else 12),
            "pixelCrisp": bool(args.get("pixel_crisp", False)),
            "generateGpu": bool(args.get("generate_gpu", True)),
            "tier": str(args.get("tier") or "fast8").strip().lower(),
            "seed": int(args.get("seed") if args.get("seed") is not None else 21101),
        }
        if args.get("auto_mirror") is not None:
            payload["autoMirror"] = bool(args["auto_mirror"])
        if args.get("kit_id"):
            payload["kitId"] = str(args["kit_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("character_id"):
            payload["characterId"] = str(args["character_id"]).strip()
        if args.get("source_job_id"):
            payload["sourceJobId"] = str(args["source_job_id"]).strip()
        if args.get("source_file"):
            payload["sourceFile"] = str(args["source_file"]).strip()
        return _http_json("/api/directional_characters/generate", method="POST", body=payload)

    if name == "batch_directional_characters":
        raw_chars = args.get("characters") or []
        char_payloads: list[dict[str, Any]] = []
        for c in raw_chars:
            cp: dict[str, Any] = {"name": str(c["name"]).strip()}
            if c.get("kit_id"):
                cp["kitId"] = str(c["kit_id"]).strip()
            if c.get("description"):
                cp["description"] = str(c["description"])
            if c.get("character_id"):
                cp["characterId"] = str(c["character_id"]).strip()
            if c.get("source_job_id"):
                cp["sourceJobId"] = str(c["source_job_id"]).strip()
            if c.get("source_file"):
                cp["sourceFile"] = str(c["source_file"]).strip()
            if c.get("hero_facing"):
                cp["heroFacing"] = str(c["hero_facing"]).strip().lower()
            if c.get("actions") is not None:
                cp["actions"] = list(c["actions"])
            if c.get("auto_mirror") is not None:
                cp["autoMirror"] = bool(c["auto_mirror"])
            if c.get("seed") is not None:
                cp["seed"] = int(c["seed"])
            char_payloads.append(cp)
        payload: dict[str, Any] = {
            "characters": char_payloads,
            "directionMode": str(args.get("direction_mode") or "4dir").strip().lower(),
            "actions": list(args.get("actions") or ["idle", "walk"]),
            "reuseHeroForDir": bool(args.get("reuse_hero_for_dir", True)),
            "heroFacing": str(args.get("hero_facing") or "e").strip().lower(),
            "animMode": str(args.get("anim_mode") or "gpu_wan").strip().lower(),
            "cellSize": int(args.get("cell_size") if args.get("cell_size") is not None else 256),
            "fps": int(args.get("fps") if args.get("fps") is not None else 12),
            "pixelCrisp": bool(args.get("pixel_crisp", False)),
            "generateGpu": bool(args.get("generate_gpu", True)),
            "tier": str(args.get("tier") or "fast8").strip().lower(),
            "seed": int(args.get("seed") if args.get("seed") is not None else 21101),
        }
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("auto_mirror") is not None:
            payload["autoMirror"] = bool(args["auto_mirror"])
        return _http_json("/api/directional_characters/batch_generate", method="POST", body=payload)

    if name == "list_directional_characters":
        pid = str(args.get("project_id") or "").strip()
        qs = f"?project_id={quote(pid, safe="")}" if pid else ""
        return _http_json(f"/api/directional_characters{qs}")

    if name == "get_directional_character":
        kid = str(args["kit_id"]).strip()
        return _http_json(f"/api/directional_characters/{quote(kid, safe="")}")

    if name == "review_directional_character":
        kid = str(args["kit_id"]).strip()
        mode = str(args.get("mode") or "recommend").strip().lower()
        ep = "review" if mode == "review" else "recommend"
        return _http_json(
            f"/api/directional_characters/{quote(kid, safe="")}/{ep}",
            method="POST",
            body={"state": str(args["state"]).strip().lower(), "note": str(args.get("note") or "")},
        )

    if name == "export_directional_character":
        return _export_kit_call("/api/directional_characters")

    if name == "clone_directional_character":
        src_kid = str(args["source_kit_id"]).strip()
        payload = {
            "name": str(args["name"]).strip(),
            "description": str(args.get("description") or ""),
            "hueShiftDeg": float(args.get("hue_shift_deg") if args.get("hue_shift_deg") is not None else 0.0),
            "saturationScale": float(args.get("saturation_scale") if args.get("saturation_scale") is not None else 1.0),
            "lightnessDelta": float(args.get("lightness_delta") if args.get("lightness_delta") is not None else 0.0),
            "tolerance": int(args.get("tolerance") if args.get("tolerance") is not None else 12),
            "preserveDarkOutlines": bool(args.get("preserve_dark_outlines", True)),
            "outlineLumaMax": int(args.get("outline_luma_max") if args.get("outline_luma_max") is not None else 48),
        }
        if args.get("kit_id"):
            payload["kitId"] = str(args["kit_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("color_map"):
            payload["colorMap"] = dict(args["color_map"])
        return _http_json(f"/api/directional_characters/{quote(src_kid, safe="")}/clone", method="POST", body=payload)

    if name == "ai_inpaint_preview":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
            "prompt": str(args["prompt"]).strip(),
            "negativePrompt": str(args.get("negative_prompt") or ""),
            "frameIndex": int(args.get("frame_index") if args.get("frame_index") is not None else 0),
            "seed": int(args.get("seed") if args.get("seed") is not None else 31101),
            "tier": str(args.get("tier") or "fast8").strip().lower(),
            "denoise": float(args.get("denoise") if args.get("denoise") is not None else 0.92),
            "expandPx": int(args.get("expand_px") if args.get("expand_px") is not None else 4),
            "featherPx": int(args.get("feather_px") if args.get("feather_px") is not None else 6),
            "simulateOffline": bool(args.get("simulate_offline", False)),
        }
        if args.get("mask_png_b64"):
            payload["maskPngB64"] = str(args["mask_png_b64"])
        if args.get("mask_strokes") is not None:
            payload["maskStrokes"] = args["mask_strokes"]
        if args.get("mask_rects") is not None:
            payload["maskRects"] = args["mask_rects"]
        if args.get("wait_for_gpu_s") is not None:
            payload["waitForGpuS"] = float(args["wait_for_gpu_s"])
        return _http_json("/api/workbench/inpaint/preview", method="POST", body=payload)

    if name == "apply_ai_inpaint":
        return _http_json("/api/workbench/inpaint/apply", method="POST", body={"editId": str(args["edit_id"]).strip()})

    if name == "discard_ai_inpaint":
        return _http_json("/api/workbench/inpaint/discard", method="POST", body={"editId": str(args["edit_id"]).strip()})

    if name in ("list_asset_versions", "undo_asset_edit", "redo_asset_edit", "restore_asset_version"):
        target_payload: dict[str, Any] = {
            "target_type": str(args["target_type"]).strip(),
            "source_id": str(args["source_id"]).strip(),
            "item_id": str(args.get("item_id") or "").strip(),
        }
        if name == "list_asset_versions":
            return _http_json("/api/workbench/history", method="POST", body={"target": target_payload})
        if name == "undo_asset_edit":
            return _http_json("/api/workbench/undo", method="POST", body={"target": target_payload})
        if name == "redo_asset_edit":
            return _http_json("/api/workbench/redo", method="POST", body={"target": target_payload})
        return _http_json(
            "/api/workbench/restore_version",
            method="POST",
            body={"target": target_payload, "versionId": str(args["version_id"]).strip()},
        )

    if name == "get_project_style_guide":
        pid = str(args["project_id"]).strip()
        cat = str(args.get("category") or "still").strip().lower()
        return _http_json(f"/api/projects/{quote(pid, safe="")}/style_guide?category={quote(cat, safe="")}")

    if name == "update_project_style_guide":
        pid = str(args["project_id"]).strip()
        payload = {"styleGuide": args["style_guide"]}
        if args.get("palette") is not None:
            payload["palette"] = args["palette"]
        if args.get("perspective") is not None:
            payload["perspective"] = args["perspective"]
        return _http_json(f"/api/projects/{quote(pid, safe="")}/style_guide", method="PUT", body=payload)

    if name == "upload_project_style_reference":
        pid = str(args["project_id"]).strip()
        payload = {
            "pngB64": str(args["png_b64"]),
            "filename": str(args.get("filename") or "style_ref.png"),
            "label": str(args.get("label") or ""),
            "role": str(args.get("role") or "style"),
        }
        return _http_json(f"/api/projects/{quote(pid, safe="")}/style_references/upload", method="POST", body=payload)

    if name == "run_project_consistency_qa":
        pid = str(args["project_id"]).strip()
        return _http_json(f"/api/projects/{quote(pid, safe="")}/consistency_qa")

    if name == "list_available_loras":
        return _http_json("/api/lora/capabilities")

    if name == "export_project_lora_dataset":
        pid = str(args["project_id"]).strip()
        payload: dict[str, Any] = {}
        if args.get("trigger_token"):
            payload["triggerToken"] = str(args["trigger_token"]).strip()
        if args.get("resolution") is not None:
            payload["resolution"] = int(args["resolution"])
        if args.get("include_unapproved") is not None:
            payload["includeUnapproved"] = bool(args["include_unapproved"])
        if args.get("base_model"):
            payload["baseModel"] = str(args["base_model"]).strip()
        return _http_json(f"/api/projects/{quote(pid, safe="")}/lora_dataset", method="POST", body=payload)

    if name == "list_animation_rigs":
        return _http_json("/api/animation_rigs")

    if name == "create_modular_character":
        payload: dict[str, Any] = {
            "name": str(args["name"]).strip(),
            "rigId": str(args.get("rig_id") or "humanoid_standard").strip(),
            "description": str(args.get("description") or "").strip(),
            "cellSize": int(args.get("cell_size") if args.get("cell_size") is not None else 256),
            "pixelCrisp": bool(args.get("pixel_crisp", False)),
            "renderDefaultClips": bool(args.get("render_default_clips", True)),
        }
        if args.get("char_id"):
            payload["charId"] = str(args["char_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("palette") is not None:
            payload["palette"] = args["palette"]
        return _http_json("/api/modular_characters", method="POST", body=payload)

    if name == "equip_modular_character":
        cid = str(args["char_id"]).strip()
        if (args.get("png_b64") or args.get("source_target")) and args.get("slot") and args.get("variant_id"):
            part_payload: dict[str, Any] = {
                "slot": str(args["slot"]).strip(),
                "variantId": str(args["variant_id"]).strip(),
                "label": str(args.get("variant_label") or args["variant_id"]).strip(),
                "scale": float(args.get("scale") if args.get("scale") is not None else 1.0),
                "equipNow": True,
            }
            if args.get("png_b64"):
                part_payload["pngB64"] = str(args["png_b64"])
            if args.get("source_target"):
                part_payload["sourceTarget"] = args["source_target"]
            part_res = _http_json(f"/api/modular_characters/{quote(cid, safe="")}/parts", method="POST", body=part_payload)
            if not any(k in args for k in ("loadout", "slot_equip", "slot_tints", "slot_visibility", "save_loadout_as")):
                return part_res
        patch_payload: dict[str, Any] = {}
        if args.get("loadout") is not None:
            patch_payload["loadout"] = str(args["loadout"]).strip()
        if args.get("slot_equip") is not None:
            patch_payload["slotEquip"] = args["slot_equip"]
        if args.get("slot_tints") is not None:
            patch_payload["slotTints"] = args["slot_tints"]
        if args.get("slot_visibility") is not None:
            patch_payload["slotVisibility"] = args["slot_visibility"]
        if args.get("save_loadout_as") is not None:
            patch_payload["saveLoadoutAs"] = str(args["save_loadout_as"]).strip()
        return _http_json(f"/api/modular_characters/{quote(cid, safe="")}", method="PATCH", body=patch_payload)

    if name == "render_modular_character_animations":
        cid = str(args["char_id"]).strip()
        payload = {}
        for src_k, dst_k in (
            ("actions", "actions"),
            ("transitions", "transitions"),
            ("directions", "directions"),
            ("loadout", "loadout"),
            ("fps", "fps"),
            ("frame_count", "frameCount"),
            ("pixel_crisp", "pixelCrisp"),
            ("show_skeleton", "showSkeleton"),
        ):
            if src_k in args and args[src_k] is not None:
                payload[dst_k] = args[src_k]
        return _http_json(f"/api/modular_characters/{quote(cid, safe="")}/render", method="POST", body=payload)

    if name == "export_modular_character":
        cid = str(args["char_id"]).strip()
        return _http_json(
            f"/api/modular_characters/{quote(cid, safe="")}/export",
            method="POST",
            body={
                "targetEngine": str(args.get("target_engine") or "godot4").strip().lower(),
                "godotResRoot": str(args.get("godot_res_root") or "").strip(),
                "packName": str(args.get("pack_name") or "").strip(),
            },
        )

    if name == "extract_asset_palette":
        qs = urlencode({
            "target_type": str(args["target_type"]).strip(),
            "source_id": str(args["source_id"]).strip(),
            "item_id": str(args.get("item_id") or "").strip(),
            "frame_index": int(args.get("frame_index") if args.get("frame_index") is not None else 0),
            "max_colors": int(args.get("max_colors") if args.get("max_colors") is not None else 32),
        })
        return _http_json(f"/api/workbench/palette?{qs}")

    if name == "apply_pixel_art_edit":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
            "frameIndex": int(args.get("frame_index") if args.get("frame_index") is not None else 0),
            "applyAllFrames": bool(args.get("apply_all_frames", False)),
            "previewOnly": bool(args.get("preview_only", False)),
        }
        has_b64 = bool(str(args.get("canvas_png_b64") or "").strip())
        has_file = bool(str(args.get("canvas_file_path") or "").strip())
        if has_b64 and has_file:
            raise ValueError("Pass either 'canvas_png_b64' or 'canvas_file_path', not both.")
        if has_b64:
            payload["canvasPngB64"] = str(args["canvas_png_b64"])
        elif has_file:
            fpath = Path(str(args["canvas_file_path"]).strip()).expanduser()
            if not fpath.is_file():
                raise ValueError(f"canvas_file_path does not exist or is not a file: {fpath}")
            fsize = fpath.stat().st_size
            if fsize <= 0 or fsize > 16 * 1024 * 1024:
                raise ValueError(f"canvas_file_path size out of range (1..16777216 bytes): {fsize}")
            raw_bytes = fpath.read_bytes()
            if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"canvas_file_path must point to a valid PNG file: {fpath}")
            payload["canvasPngB64"] = base64.b64encode(raw_bytes).decode("ascii")
        if args.get("ops") is not None:
            payload["ops"] = args["ops"]
        if args.get("region_box") is not None:
            payload["regionBox"] = args["region_box"]
        payload["includeImage"] = bool(args.get("include_image", bool(args.get("preview_only", False))))
        if args.get("operation_id"):
            payload["operationId"] = str(args["operation_id"]).strip()
        return _http_json("/api/workbench/pixel_edit", method="POST", body=payload)

    if name == "ai_outpaint_preview":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
            "expandTop": int(args.get("expand_top") or 0),
            "expandBottom": int(args.get("expand_bottom") or 0),
            "expandLeft": int(args.get("expand_left") or 0),
            "expandRight": int(args.get("expand_right") or 0),
            "prompt": str(args.get("prompt") or ""),
            "negativePrompt": str(args.get("negative_prompt") or ""),
            "frameIndex": int(args.get("frame_index") if args.get("frame_index") is not None else 0),
            "denoise": float(args.get("denoise") if args.get("denoise") is not None else 0.95),
            "tier": str(args.get("tier") or "fast8").strip().lower(),
            "seed": int(args.get("seed") if args.get("seed") is not None else 41101),
            "simulateOffline": bool(args.get("simulate_offline", False)),
        }
        if args.get("preserve_alpha_cutout") is not None:
            payload["preserveAlphaCutout"] = bool(args["preserve_alpha_cutout"])
        if args.get("feather_px") is not None:
            payload["featherPx"] = int(args["feather_px"])
        if args.get("wait_for_gpu_s") is not None:
            payload["waitForGpuS"] = float(args["wait_for_gpu_s"])
        return _http_json("/api/workbench/outpaint/preview", method="POST", body=payload)

    if name == "ai_upscale_preview":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
            "scaleFactor": int(args.get("scale_factor") if args.get("scale_factor") is not None else 2),
            "mode": str(args.get("mode") or "ai_detail").strip().lower(),
            "prompt": str(args.get("prompt") or ""),
            "denoise": float(args.get("denoise") if args.get("denoise") is not None else 0.32),
            "tier": str(args.get("tier") or "fast8").strip().lower(),
            "seed": int(args.get("seed") if args.get("seed") is not None else 42101),
            "frameIndex": int(args.get("frame_index") if args.get("frame_index") is not None else 0),
            "applyAllFrames": bool(args.get("apply_all_frames", True)),
            "simulateOffline": bool(args.get("simulate_offline", False)),
        }
        if args.get("wait_for_gpu_s") is not None:
            payload["waitForGpuS"] = float(args["wait_for_gpu_s"])
        return _http_json("/api/workbench/upscale/preview", method="POST", body=payload)

    if name == "list_upscale_capabilities":
        return _http_json("/api/workbench/upscale/capabilities")

    if name == "list_ui_layouts":
        pid = str(args.get("project_id") or "").strip()
        qs = f"?{urlencode({'project_id': pid})}" if pid else ""
        return _http_json(f"/api/ui_layouts{qs}")

    if name == "create_ui_layout":
        payload: dict[str, Any] = {
            "name": str(args["name"]).strip(),
            "template": str(args.get("template") or "hud").strip().lower(),
            "canvasWidth": int(args.get("canvas_width") if args.get("canvas_width") is not None else 1280),
            "canvasHeight": int(args.get("canvas_height") if args.get("canvas_height") is not None else 720),
            "gridSize": int(args.get("grid_size") if args.get("grid_size") is not None else 16),
            "snapToGrid": bool(args.get("snap_to_grid", True)),
            "description": str(args.get("description") or "").strip(),
        }
        if args.get("layout_id"):
            payload["layoutId"] = str(args["layout_id"]).strip()
        if args.get("ui_kit_id"):
            payload["uiKitId"] = str(args["ui_kit_id"]).strip()
        if args.get("project_id"):
            payload["projectId"] = str(args["project_id"]).strip()
        if args.get("elements") is not None:
            payload["elements"] = args["elements"]
        return _http_json("/api/ui_layouts", method="POST", body=payload)

    if name == "get_ui_layout":
        return _http_json(f"/api/ui_layouts/{quote(str(args['layout_id']).strip(), safe="")}")

    if name == "update_ui_layout":
        lid = str(args["layout_id"]).strip()
        payload = {}
        for src_k, dst_k in (
            ("name", "name"),
            ("ui_kit_id", "uiKitId"),
            ("canvas_width", "canvasWidth"),
            ("canvas_height", "canvasHeight"),
            ("grid_size", "gridSize"),
            ("snap_to_grid", "snapToGrid"),
            ("elements", "elements"),
            ("description", "description"),
        ):
            if src_k in args and args[src_k] is not None:
                payload[dst_k] = args[src_k]
        return _http_json(f"/api/ui_layouts/{quote(lid, safe="")}", method="PATCH", body=payload)

    if name == "delete_ui_layout":
        lid = str(args["layout_id"]).strip()
        return _http_json(f"/api/ui_layouts/{quote(lid, safe="")}", method="DELETE")

    if name == "export_ui_layout":
        lid = str(args["layout_id"]).strip()
        return _http_json(
            f"/api/ui_layouts/{quote(lid, safe="")}/export",
            method="POST",
            body={
                "targetEngine": str(args.get("target_engine") or "godot4").strip().lower(),
                "godotResRoot": str(args.get("godot_res_root") or "").strip(),
                "packName": str(args.get("pack_name") or "").strip(),
            },
        )

    if name == "generate_material_maps":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
        }
        if args.get("params") is not None:
            payload["params"] = args["params"]
        if args.get("lights") is not None:
            payload["lights"] = args["lights"]
        return _http_json("/api/workbench/materials/generate", method="POST", body=payload)

    if name == "get_material_maps":
        return _http_json(
            "/api/workbench/materials/get",
            method="POST",
            body={
                "target": {
                    "target_type": str(args["target_type"]).strip(),
                    "source_id": str(args["source_id"]).strip(),
                    "item_id": str(args.get("item_id") or "").strip(),
                }
            },
        )

    if name == "preview_material_lighting":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
            "ambientColor": str(args.get("ambient_color") or "#26334D"),
            "ambientIntensity": float(args.get("ambient_intensity") if args.get("ambient_intensity") is not None else 0.28),
            "specularStrength": float(args.get("specular_strength") if args.get("specular_strength") is not None else 0.48),
            "emissiveStrength": float(args.get("emissive_strength") if args.get("emissive_strength") is not None else 1.25),
            "frameIndex": int(args.get("frame_index") if args.get("frame_index") is not None else 0),
        }
        if args.get("lights") is not None:
            payload["lights"] = args["lights"]
        return _http_json("/api/workbench/materials/preview_light", method="POST", body=payload)

    if name == "export_material_bundle":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
            "targetEngine": str(args.get("target_engine") or "godot4").strip().lower(),
            "godotResRoot": str(args.get("godot_res_root") or "").strip(),
            "packName": str(args.get("pack_name") or "").strip(),
        }
        if args.get("params") is not None:
            payload["params"] = args["params"]
        return _http_json("/api/workbench/materials/export", method="POST", body=payload)

    if name == "create_project_snapshot":
        pid = str(args["project_id"]).strip()
        return _http_json(
            f"/api/projects/{quote(pid, safe="")}/snapshots",
            method="POST",
            body={
                "label": str(args.get("label") or "").strip(),
                "includeAssets": bool(args.get("include_assets", False)),
            },
        )

    if name == "list_project_snapshots":
        pid = str(args["project_id"]).strip()
        return _http_json(f"/api/projects/{quote(pid, safe="")}/snapshots")

    if name == "restore_project_snapshot":
        pid = str(args["project_id"]).strip()
        sid = str(args["snapshot_id"]).strip()
        return _http_json(
            f"/api/projects/{quote(pid, safe="")}/snapshots/{quote(sid, safe="")}/restore",
            method="POST",
            body={"createPreRestoreBackup": bool(args.get("create_pre_restore_backup", True))},
        )

    if name == "delete_project_snapshot":
        pid = str(args["project_id"]).strip()
        sid = str(args["snapshot_id"]).strip()
        return _http_json(f"/api/projects/{quote(pid, safe="")}/snapshots/{quote(sid, safe="")}", method="DELETE")

    if name == "validate_export_pack":
        return _http_json(
            "/api/packs/validate",
            method="POST",
            body={"packId": str(args["pack_id"]).strip()},
        )

    if name == "run_deep_asset_qa":
        payload = {
            "target": {
                "target_type": str(args["target_type"]).strip(),
                "source_id": str(args["source_id"]).strip(),
                "item_id": str(args.get("item_id") or "").strip(),
            },
            "frameIndex": int(args.get("frame_index") if args.get("frame_index") is not None else 0),
        }
        if args.get("terrain_colors") is not None:
            payload["terrainColors"] = args["terrain_colors"]
        return _http_json("/api/qa/deep_inspect", method="POST", body=payload)

    if name == "save_profile":
        payload: dict[str, Any] = {
            "profileName": str(args["profile_name"]).strip(),
            "description": str(args.get("description") or "").strip(),
            "mode": str(args.get("mode") or "concept").strip(),
            "quant": str(args.get("quant") or "nvfp4").strip(),
            "easyCache": float(args.get("easy_cache") if args.get("easy_cache") is not None else 0.15),
            "steps": int(args.get("steps") if args.get("steps") is not None else 20),
            "cfg": float(args.get("cfg") if args.get("cfg") is not None else 3.5),
            "width": int(args.get("width") if args.get("width") is not None else 768),
            "height": int(args.get("height") if args.get("height") is not None else 768),
            "cutout": str(args.get("cutout") or "birefnet").strip(),
            "exportSize": int(args.get("export_size") if args.get("export_size") is not None else 384),
            "padMargin": int(args.get("pad_margin") if args.get("pad_margin") is not None else 16),
            "pixelArtGrid": int(args.get("pixel_art_grid") if args.get("pixel_art_grid") is not None else 0),
            "pixelColors": int(args.get("pixel_colors") if args.get("pixel_colors") is not None else 48),
            "stylePrefix": str(args.get("style_prefix") or "").strip(),
            "negativePrompt": str(args.get("negative_prompt") or "").strip(),
        }
        if "no_lightning" in args and args["no_lightning"] is not None:
            payload["noLightning"] = bool(args["no_lightning"])
        for ak, pk in (
            ("anchor", "anchor"),
            ("asset_category", "assetCategory"),
            ("camera_lock", "cameraLock"),
            ("negative_lock", "negativeLock"),
        ):
            if args.get(ak):
                payload[pk] = str(args[ak]).strip()
        return _http_json("/api/profiles", method="POST", body=payload)

    if name == "wait_for_job":
        job_id = str(args["job_id"]).strip()
        if not job_id:
            raise ValueError("job_id is required")
        timeout_s = max(5.0, min(600.0, float(args.get("timeout_s") if args.get("timeout_s") is not None else 120.0)))
        poll_s = max(0.2, min(10.0, float(args.get("poll_interval_s") if args.get("poll_interval_s") is not None else 3.0)))
        t_start = time.monotonic()
        timed_out = False
        q_item_status = ""
        last_job_info: dict[str, Any] = {}
        last_st: dict[str, Any] = {}
        last_q_info: dict[str, Any] = {}
        matched_item: dict[str, Any] | None = None
        while True:
            st = _http_json(f"/api/job_state?{urlencode({'job_id': job_id})}")
            last_st = st if isinstance(st, dict) else {}
            job_info = last_st.get("job", {}) or {}
            q_info = last_st.get("queue", {}) or {}
            last_job_info = job_info
            last_q_info = q_info
            active_jid = str(job_info.get("job_id") or job_info.get("id") or "")
            active_same = bool(job_info.get("running") and active_jid == job_id)
            queued_match = last_st.get("queried_item")
            if not isinstance(queued_match, dict):
                queued_match = next(
                    (it for it in (q_info.get("items") or []) if str(it.get("job_id") or it.get("id") or "") == job_id),
                    None,
                )
            matched_item = queued_match if isinstance(queued_match, dict) else None
            q_item_status = str((matched_item or {}).get("status") or "").lower()
            still_pending = active_same or q_item_status in {"queued", "running"}
            if not still_pending:
                break
            if (time.monotonic() - t_start) >= timeout_s:
                timed_out = True
                break
            time.sleep(min(poll_s, max(0.05, timeout_s - (time.monotonic() - t_start))))

        ja = _http_json(f"/api/job_assets/{quote(job_id, safe="")}")
        assets_list = []
        file_paths: list[str] = []
        for a in ja.get("assets", []):
            entry = dict(a)
            if a.get("file"):
                entry["local_path"] = f"output/studio_jobs/{job_id}/{a['file']}"
                file_paths.append(entry["local_path"])
            if a.get("preview_url"):
                entry["full_preview_url"] = f"{STUDIO_URL}{a['preview_url']}"
            assets_list.append(entry)
        has_summary = isinstance(ja.get("summary"), dict) and bool(ja.get("summary"))
        all_ready = bool(assets_list) and all(str(a.get("status") or "").lower() == "ready" for a in assets_list)
        if q_item_status:
            terminal_status = q_item_status
        elif active_same:
            terminal_status = "running"
        elif has_summary and all_ready:
            terminal_status = "complete"
        elif assets_list:
            terminal_status = "incomplete"
        else:
            terminal_status = "unknown"
        succeeded = (not timed_out) and terminal_status == "complete"
        err_msg = (matched_item or {}).get("error") or (last_job_info.get("error") if str(last_job_info.get("job_id") or "") == job_id else None)
        return {
            "ok": succeeded,
            "completed": succeeded,
            "timed_out": timed_out,
            "status": terminal_status,
            "error": err_msg,
            "waited_s": round(time.monotonic() - t_start, 2),
            "job_id": job_id,
            "project_id": last_st.get("queried_project_id") or (matched_item or {}).get("project_id"),
            "queue_position": last_st.get("queue_position"),
            "jobs_ahead": last_st.get("jobs_ahead", 0),
            "active_job_id": last_st.get("active_job_id") or last_q_info.get("active_job_id"),
            "active_job_project_id": last_st.get("active_job_project_id") or last_q_info.get("active_job_project_id"),
            "job_status": terminal_status,
            "file_paths": file_paths,
            "review_counts": ja.get("review_counts", {}),
            "log_tail": list(ja.get("log_tail") or (last_job_info.get("log_tail") if active_same else []) or []),
            "assets": assets_list,
        }

    if name == "get_job_contact_sheet":
        job_id = str(args["job_id"]).strip()
        if not job_id:
            raise ValueError("job_id is required")
        max_items = max(1, min(32, int(args.get("max_items") if args.get("max_items") is not None else 16)))
        thumb_size = max(96, min(320, int(args.get("thumb_size") if args.get("thumb_size") is not None else 192)))
        include_img = bool(args.get("include_image", True))
        qs = urlencode({"max_items": max_items, "thumb_size": thumb_size})
        res = _http_json(f"/api/jobs/{quote(job_id, safe="")}/contact_sheet?{qs}")
        b64 = res.pop("png_b64", None) if isinstance(res, dict) else None
        if include_img and isinstance(b64, str) and b64:
            res["_mcp_image_b64"] = b64
            res["_mcp_image_mime"] = "image/png"
        return res

    if name == "reroll_world_component":
        kid = str(args["kit_id"]).strip()
        cid = str(args["comp_id"]).strip()
        payload: dict[str, Any] = {
            "tier": str(args.get("tier") or "pbr20").strip(),
            "simulateOffline": bool(args.get("simulate_offline", False)),
        }
        if args.get("seed") is not None:
            payload["seed"] = int(args["seed"])
        return _http_json(
            f"/api/world_kits/{quote(kid, safe="")}/components/{quote(cid, safe="")}/reroll",
            method="POST",
            body=payload,
        )

    if name == "regenerate_direction":
        kid = str(args["kit_id"]).strip()
        payload = {
            "direction": str(args["direction"]).strip().lower(),
            "seed": int(args.get("seed") if args.get("seed") is not None else 21701),
            "tier": str(args.get("tier") or "fast8").strip().lower(),
        }
        if args.get("anim_mode"):
            payload["animMode"] = str(args["anim_mode"]).strip().lower()
        return _http_json(
            f"/api/directional_characters/{quote(kid, safe="")}/regenerate_direction",
            method="POST",
            body=payload,
        )

    if name == "pin_project_style_reference":
        pid = str(args["project_id"]).strip()
        payload = {
            "action": str(args.get("action") or "add").strip().lower(),
            "role": str(args.get("role") or "style").strip().lower(),
            "label": str(args.get("label") or "").strip(),
        }
        for ak, pk in (
            ("job_id", "jobId"),
            ("filename", "filename"),
            ("character_id", "characterId"),
            ("world_kit_id", "worldKitId"),
            ("component_id", "componentId"),
            ("directional_kit_id", "directionalKitId"),
            ("direction", "direction"),
            ("ui_kit_id", "uiKitId"),
            ("vfx_kit_id", "vfxKitId"),
        ):
            if args.get(ak):
                payload[pk] = str(args[ak]).strip()
        return _http_json(
            f"/api/projects/{quote(pid, safe="")}/references",
            method="POST",
            body=payload,
        )

    raise ValueError(f"Unknown tool: {name}")


def _strip_large_b64_for_text(obj: Any, threshold: int = 2048) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str) and (k.endswith("_b64") or k == "b64") and len(v) > threshold:
                out[k] = f"<omitted_b64 len={len(v)}>"
            else:
                out[k] = _strip_large_b64_for_text(v, threshold)
        return out
    if isinstance(obj, list):
        return [_strip_large_b64_for_text(x, threshold) for x in obj]
    return obj


def _write_response(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _handle_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    # Notifications carry no id and must not receive a response.
    if req_id is None:
        return None

    try:
        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or "2024-11-05")
            proto = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else "2024-11-05"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "instructions": (
                        "GameAssetStudio local production server. "
                        "Use generate_stills to queue sprite batches, get_job_status to monitor progress and inspect results, "
                        "set_review_status to mark approved/rejected assets, reroll_or_promote to refine or upgrade winners to 20-step PBR, "
                        "animate_sprite for Wan 2.2 sprite sheets, and export_pack to bundle ready assets."
                    ),
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                res = _handle_tool_call(tool_name, tool_args)
                img_b64 = None
                img_mime = "image/png"
                if isinstance(res, dict) and res.get("_mcp_image_b64"):
                    res = dict(res)
                    img_b64 = str(res.pop("_mcp_image_b64"))
                    img_mime = str(res.pop("_mcp_image_mime", "image/png"))
                strip_b64 = os.environ.get("MCP_STRIP_B64_TEXT", "").strip().lower() in {"1", "true", "yes"}
                text_obj = _strip_large_b64_for_text(res) if strip_b64 else res
                content_blocks: list[dict[str, Any]] = [
                    {"type": "text", "text": json.dumps(text_obj, separators=(",", ":"), ensure_ascii=False)}
                ]
                if img_b64:
                    content_blocks.append({"type": "image", "data": img_b64, "mimeType": img_mime})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": content_blocks,
                        "structuredContent": res if isinstance(res, dict) else {"result": res},
                        "isError": False,
                    },
                }
            except Exception as exc:
                err_payload = {"error": str(exc)}
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                        "structuredContent": err_payload,
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _write_response({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            })
            continue
        resp = _handle_request(msg)
        if resp is not None:
            _write_response(resp)


if __name__ == "__main__":
    main()
