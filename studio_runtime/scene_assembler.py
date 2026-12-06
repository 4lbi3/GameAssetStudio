"""Open-ended 2D Scene Assembler & Playable Godot 4 Demo Exporter (clean Game-Mechanics-ready manifest)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any
import zipfile

from PIL import Image

try:
    from studio_runtime import directional_character, engine_integrations, export_formats, ui_kit, vfx_kit, vfx_kit_exporters, world_kit, world_kit_exporters
except ImportError:
    import directional_character  # type: ignore[no-redef]
    import engine_integrations  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]
    import ui_kit  # type: ignore[no-redef]
    import vfx_kit  # type: ignore[no-redef]
    import vfx_kit_exporters  # type: ignore[no-redef]
    import world_kit  # type: ignore[no-redef]
    import world_kit_exporters  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
ALLOWED_PERSPECTIVES = {"top_down", "side_scroller", "isometric"}
ALLOWED_ENGINES = ("godot4", "unity", "ldtk", "tiled", "generic")
ALLOWED_ENTITY_TYPES = ("loot_chest", "enemy", "hazard", "portal", "npc", "prop", "trigger")
DEFAULT_MAP_W = 14
DEFAULT_MAP_H = 9


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def validate_safe_id(raw: str, field_name: str = "scene_id") -> str:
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


def sanitize_slug(name: str, fallback: str = "scene") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return cleaned[:56] if cleaned else fallback


def safe_scene_dir(scenes_root: Path, scene_id: str) -> Path:
    sid = validate_safe_id(scene_id, "scene_id")
    root = scenes_root.resolve()
    target = (root / sid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid scene directory path")
    return target


def default_tile_grid(perspective: str, width: int = DEFAULT_MAP_W, height: int = DEFAULT_MAP_H) -> list[list[int]]:
    """Build an open-ended default courtyard or platformer tile grid (0=secondary/sky, 1=ground/platform, 2=solid wall)."""
    persp = str(perspective or "top_down").strip().lower()
    grid: list[list[int]] = []
    for y in range(height):
        row: list[int] = []
        for x in range(width):
            if persp == "side_scroller":
                floor_tile = (y >= height - 2) and (x not in (6, 7))
                mid_ledge = (y == height - 4) and (4 <= x <= 8)
                top_ledge = (y == height - 6) and (9 <= x <= 12)
                row.append(1 if (floor_tile or mid_ledge or top_ledge) else 0)
            else:
                border_wall = (x == 1 or x == width - 2 or y == 1 or y == height - 2) and not (x == width // 2 and y == height - 2)
                pillar = (x == 5 and y == 4) or (x == 9 and y == 5)
                inner_court = (2 <= x <= width - 3) and (2 <= y <= height - 3)
                if border_wall or pillar:
                    row.append(2)
                elif inner_court and not (x == 3 and y == 3):
                    row.append(1)
                else:
                    row.append(0)
        grid.append(row)
    return grid


def resize_tile_grid(grid: list[list[int]], new_w: int, new_h: int, *, fill: int = 0) -> list[list[int]]:
    """Non-destructively resize an existing tile grid up to 256x256 while preserving existing cells."""
    tw = max(4, min(256, int(new_w)))
    th = max(4, min(256, int(new_h)))
    fv = int(fill) if int(fill) in (0, 1, 2) else 0
    oh = len(grid)
    ow = len(grid[0]) if oh else 0
    out: list[list[int]] = []
    for y in range(th):
        row: list[int] = []
        for x in range(tw):
            if y < oh and x < ow:
                v = int(grid[y][x])
                row.append(v if v in (0, 1, 2) else fv)
            else:
                row.append(fv)
        out.append(row)
    return out


def _normalize_tile_grid(raw_grid: Any, perspective: str) -> list[list[int]]:
    if not raw_grid:
        return default_tile_grid(perspective)
    if not isinstance(raw_grid, list) or not all(isinstance(r, list) for r in raw_grid):
        raise ValueError("tile_grid must be a 2D list of integer cell codes (0, 1, 2)")
    h = max(4, min(256, len(raw_grid)))
    w = max(4, min(256, len(raw_grid[0]) if raw_grid else DEFAULT_MAP_W))
    out: list[list[int]] = []
    for y in range(h):
        src_r = raw_grid[y]
        row: list[int] = []
        for x in range(w):
            v = int(src_r[x]) if x < len(src_r) else 0
            row.append(v if v in (0, 1, 2) else 0)
        out.append(row)
    return out


def run_scene_qa(scene: dict[str, Any], _roots: dict[str, Path] | None = None) -> dict[str, Any]:
    """Validate scene playability: spawn clearance, platformer floor support, prop grounding, and clip coverage."""
    grid = scene.get("tile_grid") or []
    h = len(grid)
    w = len(grid[0]) if h else 0
    persp = str(scene.get("perspective") or "top_down").strip().lower()
    pl = scene.get("player") or {}
    sx = max(0, min(max(0, w - 1), int(pl.get("spawn_tile_x", 0))))
    sy = max(0, min(max(0, h - 1), int(pl.get("spawn_tile_y", 0))))

    flags: list[str] = []
    warnings: list[str] = []
    score = 100

    collisions = list(scene.get("collisions") or [])
    if h > 0 and w > 0:
        spawn_cell = int(grid[sy][sx])
        if spawn_cell == 2 or (persp == "side_scroller" and spawn_cell >= 1):
            flags.append("player_spawn_in_wall")
            score -= 30
        if any(
            str(col.get("kind") or "") == "solid"
            and int(col.get("x", 0)) <= sx < int(col.get("x", 0)) + max(1, int(col.get("w", 1)))
            and int(col.get("y", 0)) <= sy < int(col.get("y", 0)) + max(1, int(col.get("h", 1)))
            for col in collisions
        ):
            flags.append("player_spawn_in_collider")
            score -= 30
        if any(
            str(col.get("kind") or "") == "hazard"
            and int(col.get("x", 0)) <= sx < int(col.get("x", 0)) + max(1, int(col.get("w", 1)))
            and int(col.get("y", 0)) <= sy < int(col.get("y", 0)) + max(1, int(col.get("h", 1)))
            for col in collisions
        ):
            flags.append("player_spawn_on_hazard")
            score -= 25
        if persp == "side_scroller":
            has_floor_below = any(int(grid[yy][sx]) >= 1 for yy in range(sy, h)) or any(
                str(col.get("kind") or "") in ("solid", "platform")
                and int(col.get("x", 0)) <= sx < int(col.get("x", 0)) + max(1, int(col.get("w", 1)))
                and int(col.get("y", 0)) >= sy
                for col in collisions
            )
            if not has_floor_below:
                flags.append("player_spawn_over_pit")
                score -= 25

        for pr in (scene.get("props") or []):
            px = max(0, min(w - 1, int(pr.get("tile_x", 0))))
            py = max(0, min(h - 1, int(pr.get("tile_y", 0))))
            if int(grid[py][px]) == 2 and "prop_in_wall" not in flags:
                flags.append("prop_in_wall")
                score -= 15
            if persp == "side_scroller" and (py + 1) < h and int(grid[py + 1][px]) == 0:
                if "floating_prop" not in flags:
                    flags.append("floating_prop")
                    score -= 15

    if persp == "side_scroller":
        clips = pl.get("clips") or []
        has_hero = bool(clips or pl.get("hero_file") or pl.get("directional_kit_id"))
        if has_hero:
            names = " ".join(str(c.get("clip_name") or c.get("name") or "").lower() for c in clips)
            if not any(tok in names for tok in ("walk", "run", "move", "jump")):
                warnings.append("missing_platformer_locomotion_clips")
                score -= 10

    score = max(0, min(100, score))
    grade = "A" if score >= 90 else ("B" if score >= 75 else ("C" if score >= 60 else "D"))
    return {
        "score": score,
        "grade": grade,
        "flags": flags,
        "warnings": warnings,
        "checked_at": _now_iso(),
    }


def _read_job_refinements(job_dir: Path) -> dict[str, Any]:
    rp = job_dir / "refinements.json"
    if rp.is_file():
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def resolve_player_sources(
    jobs_root: Path,
    chars_root: Path,
    player_spec: dict[str, Any] | None,
    *,
    perspective: str = "top_down",
    dir_kits_root: Path | None = None,
) -> dict[str, Any]:
    """Resolve optional character identity, hero still, directional kit, linked animation clips, saved pivots, and physics config."""
    spec = dict(player_spec or {})
    dir_kit_id = str(spec.get("directional_kit_id") or spec.get("directionalKitId") or "").strip()
    char_id = str(spec.get("character_id") or spec.get("characterId") or "").strip()
    job_id = str(spec.get("job_id") or spec.get("jobId") or spec.get("hero_job_id") or spec.get("heroJobId") or "").strip()
    asset_file = str(spec.get("file") or spec.get("asset_file") or spec.get("hero_file") or spec.get("heroFile") or "").strip()
    display_name = str(spec.get("name") or spec.get("display_name") or "").strip()

    hero_job_id = job_id
    hero_file = asset_file
    clips: list[dict[str, Any]] = []
    direction_mode = "none"
    pivot_x = spec.get("pivot_x") if "pivot_x" in spec else spec.get("pivotX")
    pivot_y = spec.get("pivot_y") if "pivot_y" in spec else spec.get("pivotY")

    if dir_kit_id:
        dir_kit_id = validate_safe_id(dir_kit_id, "player.directional_kit_id")
        if dir_kits_root is None:
            raise ValueError("dir_kits_root is required when resolving directional_kit_id")
        dkit = directional_character.get_directional_kit(dir_kits_root, dir_kit_id)
        if dkit is None:
            raise FileNotFoundError(f"Unknown directional character kit: {dir_kit_id}")
        direction_mode = str(dkit.get("direction_mode") or "4dir")
        if not display_name:
            display_name = str(dkit.get("name") or dir_kit_id)
        if not char_id and dkit.get("character_id"):
            char_id = str(dkit["character_id"])
        if not hero_job_id and dkit.get("source_job_id"):
            hero_job_id = str(dkit["source_job_id"])
        if not hero_file and dkit.get("source_file"):
            hero_file = str(dkit["source_file"])
        for c in dkit.get("clips", []):
            clips.append({
                "clip_name": str(c["clip_name"]),
                "directional_kit_id": dir_kit_id,
                "anim_json_file": str(c["anim_json_file"]),
                "sheet_file": str(c["sheet_file"]),
                "cell_width": int(c.get("cell_width") or dkit.get("cell_size") or 256),
                "cell_height": int(c.get("cell_height") or dkit.get("cell_size") or 256),
                "fps": int(c.get("fps") or dkit.get("fps") or 12),
                "loop": bool(c.get("loop", True)),
            })
        if pivot_x is None:
            pivot_x = 0.5
        if pivot_y is None:
            pivot_y = 0.90

    if char_id and not dir_kit_id:
        char_id = validate_safe_id(char_id, "player.character_id")
        ident_path = chars_root / char_id / "identity.json"
        if ident_path.is_file():
            ident = json.loads(ident_path.read_text(encoding="utf-8"))
            if not display_name:
                display_name = str(ident.get("display_name") or char_id)
            if not hero_job_id:
                hero_job_id = str(ident.get("hero_job_id") or "")
            if not hero_file:
                hero_file = str(ident.get("hero_file") or "")

        if jobs_root.is_dir():
            for jdir in sorted(jobs_root.iterdir(), reverse=True):
                if not jdir.is_dir():
                    continue
                mpath = jdir / "manifest.json"
                if not mpath.is_file():
                    continue
                try:
                    mdata = json.loads(mpath.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if str(mdata.get("characterId") or "") != char_id:
                    continue
                for anim_json_p in sorted(jdir.glob("*_animation.json")):
                    try:
                        aj = json.loads(anim_json_p.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    sheet_rel = str(aj.get("spriteSheet") or "")
                    sheet_p = jdir / sheet_rel
                    if not sheet_p.is_file():
                        continue
                    clip_name = export_formats.infer_anim_clip_name(str(aj.get("name") or anim_json_p.stem))
                    if clip_name == "default":
                        clip_name = "attack"
                    if any(c["clip_name"] == clip_name for c in clips):
                        continue
                    clips.append({
                        "clip_name": clip_name,
                        "job_id": jdir.name,
                        "anim_json_file": anim_json_p.name,
                        "sheet_file": sheet_p.name,
                        "cell_width": int(aj.get("cellWidth") or 256),
                        "cell_height": int(aj.get("cellHeight") or 256),
                        "fps": int(aj.get("fps") or 12),
                        "loop": bool(aj.get("loop", clip_name != "attack")),
                        "pivot_x": aj.get("pivotX"),
                        "pivot_y": aj.get("pivotY"),
                    })

    if hero_job_id and hero_file:
        hero_job_id = validate_safe_id(hero_job_id, "player.job_id")
        hero_path = (jobs_root / hero_job_id / hero_file).resolve()
        (jobs_root / hero_job_id).resolve()
        if hero_path.is_file():
            refs = _read_job_refinements(jobs_root / hero_job_id)
            item_ref = (refs.get("items") or {}).get(hero_file) or {}
            ref_ops = item_ref.get("ops") or {}
            if pivot_x is None and ref_ops.get("pivot_x") is not None:
                pivot_x = ref_ops.get("pivot_x")
            if pivot_y is None and ref_ops.get("pivot_y") is not None:
                pivot_y = ref_ops.get("pivot_y")
        else:
            hero_file = ""

    if pivot_x is None:
        pivot_x = 0.5
    if pivot_y is None:
        pivot_y = 0.88

    default_spawn_x = 2 if perspective == "side_scroller" else 4
    default_spawn_y = 5 if perspective == "side_scroller" else 4
    phys_in = spec.get("physics") if isinstance(spec.get("physics"), dict) else {}
    spawn_x = int(spec.get("spawn_tile_x") if "spawn_tile_x" in spec else spec.get("spawnTileX", default_spawn_x))
    spawn_y = int(spec.get("spawn_tile_y") if "spawn_tile_y" in spec else spec.get("spawnTileY", default_spawn_y))
    move_speed = float(
        spec.get("move_speed")
        if "move_speed" in spec
        else spec.get("moveSpeed", phys_in.get("move_speed", 340.0))
    )
    jump_velocity = float(
        spec.get("jump_velocity")
        if "jump_velocity" in spec
        else spec.get("jumpVelocity", phys_in.get("jump_velocity", -620.0))
    )
    gravity = float(spec.get("gravity", phys_in.get("gravity", 1450.0)))

    return {
        "name": display_name or char_id or (hero_file.rsplit(".", 1)[0] if hero_file else "Hero Explorer"),
        "directional_kit_id": dir_kit_id or None,
        "direction_mode": direction_mode,
        "character_id": char_id or None,
        "hero_job_id": hero_job_id or None,
        "hero_file": hero_file or None,
        "pivot_x": round(max(0.0, min(1.0, float(pivot_x))), 4),
        "pivot_y": round(max(0.0, min(1.0, float(pivot_y))), 4),
        "clips": clips,
        "spawn_tile_x": max(0, spawn_x),
        "spawn_tile_y": max(0, spawn_y),
        "physics": {
            "move_speed": round(max(60.0, min(1200.0, move_speed)), 1),
            "jump_velocity": round(min(-120.0, max(-1600.0, jump_velocity)), 1),
            "gravity": round(max(200.0, min(4000.0, gravity)), 1),
        },
    }


def _default_props_for_world(world: dict[str, Any], perspective: str, tile_grid: list[list[int]]) -> list[dict[str, Any]]:
    h = len(tile_grid)
    w = len(tile_grid[0]) if h else DEFAULT_MAP_W
    if perspective == "side_scroller":
        slots = [(4, max(0, h - 5)), (10, max(0, h - 7)), (2, max(0, h - 3))]
    else:
        slots = [(3, 5), (w - 4, 3), (w - 4, h - 3)]

    props_out: list[dict[str, Any]] = []
    world_props = [c for c in world.get("components", []) if c.get("kind") == "prop" and c.get("status") == "ready"]
    for idx, c in enumerate(world_props[:4]):
        tx, ty = slots[idx % len(slots)]
        props_out.append({
            "id": c["id"],
            "name": c["name"],
            "tile_x": max(0, min(w - 1, tx)),
            "tile_y": max(0, min(h - 1, ty)),
            "solid": True,
            "pivot_x": c.get("pivot_x") if c.get("pivot_x") is not None else 0.5,
            "pivot_y": c.get("pivot_y") if c.get("pivot_y") is not None else 0.88,
        })
    return props_out


def _normalize_props_list(props_in: Any, world: dict[str, Any], perspective: str, tile_grid: list[list[int]]) -> list[dict[str, Any]]:
    if props_in is None:
        return _default_props_for_world(world, perspective, tile_grid)
    if not isinstance(props_in, list):
        raise ValueError("props must be a list")
    by_id = {c["id"]: c for c in world.get("components", []) if c.get("kind") == "prop"}
    h = len(tile_grid)
    w = len(tile_grid[0]) if h else DEFAULT_MAP_W
    out: list[dict[str, Any]] = []
    for raw in props_in:
        if not isinstance(raw, dict):
            continue
        pid = validate_safe_id(str(raw.get("id") or ""), "prop.id")
        if pid not in by_id:
            raise ValueError(f"Unknown world prop `{pid}` for world `{world['id']}`")
        comp = by_id[pid]
        out.append({
            "id": pid,
            "name": str(raw.get("name") or comp["name"]),
            "tile_x": max(0, min(w - 1, int(raw.get("tile_x", 3)))),
            "tile_y": max(0, min(h - 1, int(raw.get("tile_y", 3)))),
            "solid": bool(raw.get("solid", True)),
            "pivot_x": raw.get("pivot_x") if raw.get("pivot_x") is not None else (comp.get("pivot_x") if comp.get("pivot_x") is not None else 0.5),
            "pivot_y": raw.get("pivot_y") if raw.get("pivot_y") is not None else (comp.get("pivot_y") if comp.get("pivot_y") is not None else 0.88),
        })
    return out


def _is_typed_entity_item(raw: dict[str, Any], prop_ids: set[str]) -> bool:
    pid = str(raw.get("id") or "").strip()
    if pid in prop_ids:
        return False
    etype = str(raw.get("entity_type") or "").strip()
    return bool(etype) or pid.startswith("ent_")


def _normalize_entities_list(entities_in: Any, tile_grid: list[list[int]]) -> list[dict[str, Any]]:
    if entities_in is None:
        return []
    if not isinstance(entities_in, list):
        raise ValueError("entities must be a list")
    h = len(tile_grid)
    w = len(tile_grid[0]) if h else DEFAULT_MAP_W
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(entities_in):
        if not isinstance(raw, dict):
            continue
        eid = validate_safe_id(str(raw.get("id") or f"ent_{idx + 1}"), "entity.id")
        if eid in seen_ids:
            eid = f"{eid}_{idx + 1}"
        seen_ids.add(eid)
        raw_etype = str(raw.get("entity_type") or "prop").strip().lower()
        if raw_etype not in ALLOWED_ENTITY_TYPES:
            raise ValueError(f"Unsupported entity_type {raw_etype!r}; allowed: {ALLOWED_ENTITY_TYPES}")
        tx = raw.get("tile_x") if raw.get("tile_x") is not None else raw.get("cell_x", 3)
        ty = raw.get("tile_y") if raw.get("tile_y") is not None else raw.get("cell_y", 3)
        px = raw.get("pivot_x")
        py = raw.get("pivot_y")
        out.append({
            "id": eid,
            "name": str(raw.get("name") or raw_etype.replace("_", " ").title()).strip()[:80] or eid,
            "entity_type": raw_etype,
            "tile_x": max(0, min(w - 1, int(tx))),
            "tile_y": max(0, min(h - 1, int(ty))),
            "solid": bool(raw.get("solid", False)),
            "hp": max(0, int(raw.get("hp") if raw.get("hp") is not None else 0)),
            "loot": str(raw.get("loot") or "").strip()[:120],
            "trigger_event": str(raw.get("trigger_event") or raw.get("trigger") or "").strip()[:120],
            "pivot_x": float(px) if px is not None else 0.5,
            "pivot_y": float(py) if py is not None else 0.88,
        })
    return out


def _split_props_and_entities(
    props_in: Any,
    entities_in: Any,
    world: dict[str, Any],
    perspective: str,
    tile_grid: list[list[int]],
    *,
    existing_entities: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {c["id"] for c in world.get("components", []) if c.get("kind") == "prop"}
    extra_entities: list[dict[str, Any]] = []
    if props_in is None:
        clean_props = _default_props_for_world(world, perspective, tile_grid)
    elif not isinstance(props_in, list):
        raise ValueError("props must be a list")
    else:
        filtered_props: list[dict[str, Any]] = []
        for raw in props_in:
            if not isinstance(raw, dict):
                continue
            if _is_typed_entity_item(raw, by_id):
                extra_entities.append(raw)
            else:
                filtered_props.append(raw)
        clean_props = _normalize_props_list(filtered_props, world, perspective, tile_grid)

    if entities_in is None:
        base_entities = list(existing_entities or [])
    else:
        if not isinstance(entities_in, list):
            raise ValueError("entities must be a list")
        base_entities = list(entities_in)

    merged_raw: list[dict[str, Any]] = []
    seen_ent_ids: set[str] = set()
    for item in [*base_entities, *extra_entities]:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("id") or "").strip()
        if eid and eid in seen_ent_ids:
            continue
        if eid:
            seen_ent_ids.add(eid)
        merged_raw.append(item)
    clean_entities = _normalize_entities_list(merged_raw, tile_grid)
    return clean_props, clean_entities


def _pick_ui_hud_component(ui_dir: Path, kit: dict[str, Any]) -> dict[str, Any] | None:
    comps = [c for c in kit.get("components", []) if c.get("status") == "ready"]
    for preferred in ("panel_tooltip", "panel_sub", "panel_window", "bar_frame"):
        for c in comps:
            if c["id"] == preferred or c.get("kind") == preferred:
                return c
    return comps[0] if comps else None


def write_scene_manifest(scene_dir: Path, scene: dict[str, Any]) -> Path:
    """Emit engine-neutral scene_manifest.json serving as a clean contract for Game Mechanics Libraries."""
    manifest = {
        "schema_version": 1,
        "scene_id": scene["id"],
        "name": scene["name"],
        "description": scene.get("description", ""),
        "project_id": scene.get("project_id"),
        "perspective": scene["perspective"],
        "tile_size": scene["tile_size"],
        "autotile_mode": scene.get("autotile_mode"),
        "collision_enabled": bool(scene.get("collision_enabled", True)),
        "world_kit_id": scene["world_kit_id"],
        "tile_grid": scene["tile_grid"],
        "layers": {
            "backdrop": {"enabled": bool(scene.get("has_backdrop")), "z_index": -10},
            "terrain": {"z_index": 0, "tile_legend": {"0": "secondary_or_open", "1": "primary_ground", "2": "solid_wall_collider"}},
            "entities": {"y_sort": scene["perspective"] != "side_scroller", "z_index": 1},
            "vfx": {"z_index": 5},
            "ui_hud": {"z_index": 100},
        },
        "player": scene["player"],
        "props": scene["props"],
        "entities": scene.get("entities", []),
        "collisions": scene.get("collisions", []),
        "vfx_bindings": scene["vfx_bindings"],
        "audio": scene.get("audio") or {},
        "ui_hud": scene.get("ui_hud"),
        "updated_at": scene.get("updated_at"),
    }
    mpath = scene_dir / "scene_manifest.json"
    _write_json_atomic(mpath, manifest)
    return mpath


def _normalize_scene_audio(audio: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(audio, dict):
        return {}
    out: dict[str, Any] = {}
    bgm_k = str(audio.get("bgm_kit_id") or audio.get("bgmKitId") or "").strip()
    bgm_t = str(audio.get("bgm_take_id") or audio.get("bgmTakeId") or "").strip()
    amb_k = str(audio.get("ambient_kit_id") or audio.get("ambientKitId") or "").strip()
    amb_t = str(audio.get("ambient_take_id") or audio.get("ambientTakeId") or "").strip()
    if bgm_k:
        out["bgm_kit_id"] = validate_safe_id(bgm_k, "audio.bgm_kit_id")
        if bgm_t:
            out["bgm_take_id"] = bgm_t
        out["bgm_volume_db"] = round(max(-24.0, min(6.0, float(audio.get("bgm_volume_db") if "bgm_volume_db" in audio else audio.get("bgmVolumeDb", -3.0)))), 2)
    if amb_k:
        out["ambient_kit_id"] = validate_safe_id(amb_k, "audio.ambient_kit_id")
        if amb_t:
            out["ambient_take_id"] = amb_t
        out["ambient_volume_db"] = round(max(-24.0, min(6.0, float(audio.get("ambient_volume_db") if "ambient_volume_db" in audio else audio.get("ambientVolumeDb", -6.0)))), 2)
    return out


def _normalize_scene_collisions(collisions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not isinstance(collisions, list):
        return []
    out: list[dict[str, Any]] = []
    for i, c in enumerate(collisions, start=1):
        if not isinstance(c, dict):
            continue
        kind = str(c.get("kind") or "solid").strip().lower()
        if kind not in ("solid", "platform", "hazard"):
            kind = "solid"
        try:
            x = round(max(0.0, float(c.get("x", 0.0))), 3)
            y = round(max(0.0, float(c.get("y", 0.0))), 3)
            w = round(max(0.1, float(c.get("w", 1.0))), 3)
            h = round(max(0.1, float(c.get("h", 1.0))), 3)
        except (TypeError, ValueError):
            continue
        out.append({
            "id": str(c.get("id") or f"col_{i}").strip(),
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "kind": kind,
        })
    return out


def _hydrate_scene(scenes_root: Path, data: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(data)
    out.setdefault("schema_version", 1)
    out.setdefault("vfx_bindings", {"action": None, "ambient": None})
    out.setdefault("props", [])
    out.setdefault("entities", [])
    out.setdefault("collisions", [])
    out.setdefault("audio", {})
    out["grid_width"] = len(out["tile_grid"][0]) if out.get("tile_grid") else 0
    out["grid_height"] = len(out.get("tile_grid") or [])
    out["manifest_url"] = f"/api/scenes/{out['id']}"
    return out


def create_scene(
    scenes_root: Path,
    worlds_root: Path,
    vfx_root: Path,
    ui_root: Path,
    jobs_root: Path,
    chars_root: Path,
    *,
    name: str,
    scene_id: str | None = None,
    description: str = "",
    project_id: str = "",
    world_kit_id: str,
    perspective: str = "",
    player: dict[str, Any] | None = None,
    props: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
    collisions: list[dict[str, Any]] | None = None,
    vfx_bindings: dict[str, Any] | None = None,
    audio: dict[str, Any] | None = None,
    ui_kit_id: str = "",
    tile_grid: list[list[int]] | None = None,
    dir_kits_root: Path | None = None,
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Scene name is required")
    wk_id = validate_safe_id(world_kit_id, "world_kit_id")
    world = world_kit.get_world_kit(worlds_root, wk_id)
    if world is None:
        raise FileNotFoundError(f"Unknown world kit: {wk_id}")

    persp = str(perspective or world.get("perspective") or "top_down").strip().lower()
    if persp not in ALLOWED_PERSPECTIVES:
        raise ValueError(f"Unsupported perspective {persp!r}; allowed: {sorted(ALLOWED_PERSPECTIVES)}")

    grid = _normalize_tile_grid(tile_grid, persp)
    player_cfg = resolve_player_sources(jobs_root, chars_root, player, perspective=persp, dir_kits_root=dir_kits_root)
    player_cfg["spawn_tile_x"] = max(0, min(len(grid[0]) - 1, int(player_cfg["spawn_tile_x"])))
    player_cfg["spawn_tile_y"] = max(0, min(len(grid) - 1, int(player_cfg["spawn_tile_y"])))

    props_cfg, entities_cfg = _split_props_and_entities(props, entities, world, persp, grid)

    vb = dict(vfx_bindings or {})
    action_vfx = str(vb.get("action") or "").strip() or None
    ambient_vfx = str(vb.get("ambient") or "").strip() or None
    for slot, vkid in (("action", action_vfx), ("ambient", ambient_vfx)):
        if vkid is not None:
            vk_safe = validate_safe_id(vkid, f"vfx_bindings.{slot}")
            if vfx_kit.get_vfx_kit(vfx_root, vk_safe) is None:
                raise FileNotFoundError(f"Unknown VFX kit for `{slot}`: {vk_safe}")

    ui_hud_cfg: dict[str, Any] | None = None
    ui_id = str(ui_kit_id or "").strip()
    if ui_id:
        ui_safe = validate_safe_id(ui_id, "ui_kit_id")
        uikit = ui_kit.get_ui_kit(ui_root, ui_safe)
        if uikit is None:
            raise FileNotFoundError(f"Unknown UI kit: {ui_safe}")
        panel = _pick_ui_hud_component(ui_kit.safe_kit_dir(ui_root, ui_safe), uikit)
        ui_hud_cfg = {
            "ui_kit_id": ui_safe,
            "name": uikit["name"],
            "panel_component_id": panel["id"] if panel else None,
            "panel_file": panel["file"] if panel else None,
        }

    scenes_root.mkdir(parents=True, exist_ok=True)
    if scene_id is not None and str(scene_id).strip():
        sid = validate_safe_id(scene_id, "scene_id")
        sdir = safe_scene_dir(scenes_root, sid)
        if (sdir / "scene.json").exists():
            raise FileExistsError(f"Scene already exists: {sid}")
    else:
        base_slug = sanitize_slug(clean_name)
        sid = base_slug
        suffix = 2
        while (safe_scene_dir(scenes_root, sid) / "scene.json").exists():
            sid = f"{base_slug}_{suffix}"
            suffix += 1
        sdir = safe_scene_dir(scenes_root, sid)

    has_backdrop = any(c["id"] == "backdrop_parallax" and c.get("status") == "ready" for c in world.get("components", []))
    now = _now_iso()
    scene_data: dict[str, Any] = {
        "schema_version": 1,
        "id": sid,
        "name": clean_name,
        "description": str(description or "").strip(),
        "project_id": str(project_id or "").strip() or None,
        "world_kit_id": wk_id,
        "perspective": persp,
        "tile_size": int(world["tile_size"]),
        "pixel_crisp": bool(world.get("pixel_crisp", False)),
        "autotile_mode": "isometric_diamond" if persp == "isometric" else "blob47",
        "collision_enabled": bool(world.get("collision_enabled", True)),
        "has_backdrop": has_backdrop,
        "tile_grid": grid,
        "player": player_cfg,
        "props": props_cfg,
        "entities": entities_cfg,
        "collisions": _normalize_scene_collisions(collisions),
        "vfx_bindings": {"action": action_vfx, "ambient": ambient_vfx},
        "audio": _normalize_scene_audio(audio),
        "ui_hud": ui_hud_cfg,
        "created_at": now,
        "updated_at": now,
    }
    scene_data["qa_summary"] = run_scene_qa(scene_data)
    _write_json_atomic(sdir / "scene.json", scene_data)
    write_scene_manifest(sdir, scene_data)
    return _hydrate_scene(scenes_root, scene_data)


def get_scene(scenes_root: Path, scene_id: str) -> dict[str, Any] | None:
    sdir = safe_scene_dir(scenes_root, scene_id)
    sfile = sdir / "scene.json"
    if not sfile.is_file():
        return None
    data = json.loads(sfile.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or scene_id)
    return _hydrate_scene(scenes_root, data)


def list_scenes(scenes_root: Path, project_id: str = "") -> list[dict[str, Any]]:
    if not scenes_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sdir in scenes_root.iterdir():
        if not sdir.is_dir():
            continue
        sfile = sdir / "scene.json"
        if not sfile.is_file():
            continue
        try:
            data = json.loads(sfile.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if project_id and str(data.get("project_id") or "") != project_id:
                continue
            data["id"] = str(data.get("id") or sdir.name)
            out.append(_hydrate_scene(scenes_root, data))
        except Exception:
            continue
    out.sort(key=lambda s: (str(s.get("updated_at") or ""), str(s.get("id") or "")), reverse=True)
    return out


def update_scene(
    scenes_root: Path,
    worlds_root: Path,
    vfx_root: Path,
    ui_root: Path,
    jobs_root: Path,
    chars_root: Path,
    scene_id: str,
    updates: dict[str, Any],
    *,
    dir_kits_root: Path | None = None,
) -> dict[str, Any]:
    existing = get_scene(scenes_root, scene_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown scene: {scene_id}")
    sdir = safe_scene_dir(scenes_root, scene_id)
    world = world_kit.get_world_kit(worlds_root, existing["world_kit_id"])
    if world is None:
        raise FileNotFoundError(f"Unknown world kit: {existing['world_kit_id']}")

    clean = {k: v for k, v in existing.items() if k not in ("grid_width", "grid_height", "manifest_url")}
    if "name" in updates and str(updates["name"] or "").strip():
        clean["name"] = str(updates["name"]).strip()
    if "description" in updates:
        clean["description"] = str(updates["description"] or "").strip()
    if "tile_grid" in updates:
        clean["tile_grid"] = _normalize_tile_grid(updates["tile_grid"], clean["perspective"])
    elif "map_width" in updates or "map_height" in updates:
        cur_g = clean.get("tile_grid") or default_tile_grid(clean["perspective"])
        cur_h = len(cur_g)
        cur_w = len(cur_g[0]) if cur_h else DEFAULT_MAP_W
        nw = int(updates.get("map_width") or cur_w)
        nh = int(updates.get("map_height") or cur_h)
        clean["tile_grid"] = resize_tile_grid(cur_g, nw, nh)
    if "player" in updates and isinstance(updates["player"], dict):
        merged_p = {**clean["player"], **updates["player"]}
        clean["player"] = resolve_player_sources(jobs_root, chars_root, merged_p, perspective=clean["perspective"], dir_kits_root=dir_kits_root)
    grid = clean["tile_grid"]
    clean["player"]["spawn_tile_x"] = max(0, min(len(grid[0]) - 1, int(clean["player"]["spawn_tile_x"])))
    clean["player"]["spawn_tile_y"] = max(0, min(len(grid) - 1, int(clean["player"]["spawn_tile_y"])))

    if "props" in updates or "entities" in updates:
        props_arg = updates["props"] if "props" in updates else list(clean.get("props") or [])
        entities_arg = updates["entities"] if "entities" in updates else list(clean.get("entities") or [])
        clean["props"], clean["entities"] = _split_props_and_entities(
            props_arg, entities_arg, world, clean["perspective"], grid, existing_entities=list(clean.get("entities") or [])
        )
    if "vfx_bindings" in updates and isinstance(updates["vfx_bindings"], dict):
        vb = dict(updates["vfx_bindings"])
        act = str(vb.get("action") or "").strip() or None
        amb = str(vb.get("ambient") or "").strip() or None
        for slot, vkid in (("action", act), ("ambient", amb)):
            if vkid is not None and vfx_kit.get_vfx_kit(vfx_root, validate_safe_id(vkid, slot)) is None:
                raise FileNotFoundError(f"Unknown VFX kit: {vkid}")
        clean["vfx_bindings"] = {"action": act, "ambient": amb}
    if "audio" in updates:
        clean["audio"] = _normalize_scene_audio(updates.get("audio"))
    if "collisions" in updates:
        clean["collisions"] = _normalize_scene_collisions(updates.get("collisions"))
    gw = len(grid[0]) if grid else DEFAULT_MAP_W
    gh = len(grid) if grid else DEFAULT_MAP_H
    clamped_cols: list[dict[str, Any]] = []
    for col in clean.get("collisions") or []:
        cx = max(0, int(col.get("x", 0)))
        cy = max(0, int(col.get("y", 0)))
        if cx >= gw or cy >= gh:
            continue
        cw = min(max(1, int(col.get("w", 1))), gw - cx)
        ch = min(max(1, int(col.get("h", 1))), gh - cy)
        if cw > 0 and ch > 0:
            clamped_cols.append({**col, "x": cx, "y": cy, "w": cw, "h": ch})
    clean["collisions"] = clamped_cols
    if "ui_kit_id" in updates:
        ui_id = str(updates.get("ui_kit_id") or "").strip()
        if not ui_id:
            clean["ui_hud"] = None
        else:
            uikit = ui_kit.get_ui_kit(ui_root, validate_safe_id(ui_id, "ui_kit_id"))
            if uikit is None:
                raise FileNotFoundError(f"Unknown UI kit: {ui_id}")
            panel = _pick_ui_hud_component(ui_kit.safe_kit_dir(ui_root, ui_id), uikit)
            clean["ui_hud"] = {
                "ui_kit_id": ui_id,
                "name": uikit["name"],
                "panel_component_id": panel["id"] if panel else None,
                "panel_file": panel["file"] if panel else None,
            }

    clean["updated_at"] = _now_iso()
    clean["qa_summary"] = run_scene_qa(clean)
    _write_json_atomic(sdir / "scene.json", clean)
    write_scene_manifest(sdir, clean)
    return _hydrate_scene(scenes_root, clean)


def delete_scene(scenes_root: Path, scene_id: str) -> bool:
    sdir = safe_scene_dir(scenes_root, scene_id)
    if not sdir.is_dir():
        return False
    shutil.rmtree(sdir)
    return True


def _build_player_frames_and_tex(
    pack_dir: Path,
    jobs_root: Path,
    chars_root: Path,
    player: dict[str, Any],
    res_root: str | None,
    *,
    dir_kits_root: Path | None = None,
    out_clips: list[dict[str, Any]] | None = None,
) -> tuple[str | None, list[str], tuple[int, int]]:
    """Copy player sprite/animation sheets (or directional character packs) and build combined SpriteFrames .tres for Godot."""
    player_dir = pack_dir / "textures" / "player"
    player_dir.mkdir(parents=True, exist_ok=True)
    clips_for_tres: list[dict[str, Any]] = []
    tex_rels: list[str] = []
    cell_size = (256, 256)

    dir_kit_id = str(player.get("directional_kit_id") or "").strip()
    if dir_kit_id and dir_kits_root is not None:
        dkit = directional_character.get_directional_kit(dir_kits_root, dir_kit_id)
        if dkit is not None:
            dk_dir = directional_character.safe_dir_kit_dir(dir_kits_root, dir_kit_id)
            cell_size = (int(dkit.get("cell_size") or 256), int(dkit.get("cell_size") or 256))
            for c in dkit.get("clips", []):
                ssrc = (dk_dir / str(c.get("sheet_file") or "")).resolve()
                jsrc = (dk_dir / str(c.get("anim_json_file") or "")).resolve()
                if not ssrc.is_file() or not jsrc.is_file():
                    continue
                cname = str(c["clip_name"])
                sdst = player_dir / f"player_{cname}_sheet.png"
                shutil.copy2(ssrc, sdst)
                rel = f"textures/player/{sdst.name}"
                tex_rels.append(rel)
                aj = json.loads(jsrc.read_text(encoding="utf-8"))
                clips_for_tres.append({
                    "clip_name": cname,
                    "sheet_rel_path": rel,
                    "anim_json": aj,
                })
            if not clips_for_tres:
                for drec in dkit.get("directions", []):
                    dsrc = (dk_dir / str(drec.get("file") or "")).resolve()
                    if not dsrc.is_file():
                        continue
                    ddst = player_dir / f"player_dir_{drec['direction']}.png"
                    shutil.copy2(dsrc, ddst)
                    rel = f"textures/player/{ddst.name}"
                    tex_rels.append(rel)
                    clips_for_tres.append({
                        "clip_name": f"idle_{drec['direction']}",
                        "sheet_rel_path": rel,
                        "anim_json": {
                            "name": f"idle_{drec['direction']}",
                            "fps": int(dkit.get("fps") or 12),
                            "loop": True,
                            "frames": [{"index": 0, "x": 0, "y": 0, "w": cell_size[0], "h": cell_size[1]}],
                        },
                    })
    else:
        hero_job = player.get("hero_job_id")
        hero_file = player.get("hero_file")
        if hero_job and hero_file:
            hsrc = jobs_root / hero_job / hero_file
            if hsrc.is_file():
                hdst = player_dir / "player_idle.png"
                shutil.copy2(hsrc, hdst)
                rel = "textures/player/player_idle.png"
                tex_rels.append(rel)
                with Image.open(hdst) as him:
                    hw, hh = int(him.width), int(him.height)
                cell_size = (hw, hh)
                clips_for_tres.append({
                    "clip_name": "idle",
                    "sheet_rel_path": rel,
                    "anim_json": {
                        "name": "player_idle",
                        "fps": 6,
                        "loop": True,
                        "frames": [{"index": 0, "x": 0, "y": 0, "w": hw, "h": hh}],
                    },
                })

        for clip in player.get("clips", []):
            if clip.get("directional_kit_id"):
                continue
            jdir = jobs_root / clip["job_id"]
            ssrc = jdir / clip["sheet_file"]
            jsrc = jdir / clip["anim_json_file"]
            if not ssrc.is_file() or not jsrc.is_file():
                continue
            cname = str(clip["clip_name"])
            sdst = player_dir / f"player_{cname}_sheet.png"
            shutil.copy2(ssrc, sdst)
            rel = f"textures/player/{sdst.name}"
            tex_rels.append(rel)
            aj = json.loads(jsrc.read_text(encoding="utf-8"))
            clips_for_tres.append({
                "clip_name": cname,
                "sheet_rel_path": rel,
                "anim_json": aj,
            })
            if not hero_job:
                cell_size = (int(aj.get("cellWidth") or 256), int(aj.get("cellHeight") or 256))

    if not clips_for_tres:
        # Procedural crisp fallback explorer token so exported Godot playable scene is always self-contained
        from PIL import ImageDraw
        tok = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        d = ImageDraw.Draw(tok)
        d.ellipse((28, 22, 100, 114), fill=(64, 172, 238, 255), outline=(228, 244, 255, 255), width=4)
        d.ellipse((46, 36, 82, 72), fill=(244, 212, 168, 255))
        tok_path = player_dir / "player_idle.png"
        tok.save(tok_path, "PNG")
        tex_rels.append("textures/player/player_idle.png")
        cell_size = (128, 128)
        clips_for_tres.append({
            "clip_name": "idle",
            "sheet_rel_path": "textures/player/player_idle.png",
            "anim_json": {
                "name": "player_idle",
                "fps": 6,
                "loop": True,
                "frames": [{"index": 0, "x": 0, "y": 0, "w": 128, "h": 128}],
            },
        })

    if out_clips is not None:
        out_clips.extend(clips_for_tres)

    if res_root:
        tres_txt, _ = export_formats.build_godot_combined_spriteframes_tres(clips_for_tres, res_root)
        res_dir = pack_dir / "resources"
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "player_frames.tres").write_text(tres_txt, encoding="utf-8")
        return "resources/player_frames.tres", tex_rels, cell_size
    return None, tex_rels, cell_size


def export_scene_pack(
    scenes_root: Path,
    worlds_root: Path,
    vfx_root: Path,
    ui_root: Path,
    jobs_root: Path,
    chars_root: Path,
    packs_root: Path,
    scene_id: str,
    *,
    target_engine: str = "godot4",
    godot_res_root: str = "",
    pack_name: str = "",
    dir_kits_root: Path | None = None,
    audio_kits_root: Path | None = None,
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    engine = str(target_engine or "godot4").strip().lower()
    if engine not in ALLOWED_ENGINES:
        raise ValueError(f"Unsupported target_engine {engine!r}; supported: {ALLOWED_ENGINES}")

    scene = get_scene(scenes_root, scene_id)
    if scene is None:
        raise FileNotFoundError(f"Unknown scene: {scene_id}")
    world = world_kit.get_world_kit(worlds_root, scene["world_kit_id"])
    if world is None:
        raise FileNotFoundError(f"Unknown world kit: {scene['world_kit_id']}")
    wdir = world_kit.safe_world_dir(worlds_root, world["id"])

    slug = sanitize_slug(pack_name or scene["id"])[:20].strip("_-") or "scene"
    ts_utc = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"{ts_utc}_{slug}_{engine}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug) if engine == "godot4" else None

    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    tex_files: list[str] = []
    exported_prop_rels: dict[str, str] = {}
    backdrop_rel: str | None = None

    # Copy world tiles, props & backdrop
    for comp in world.get("components", []):
        if comp.get("status") != "ready":
            continue
        src = (wdir / comp["file"]).resolve()
        if not src.is_file():
            continue
        subdir = "tiles" if comp["group"] in ("tiles", "atlas") else comp["group"]
        rel = f"textures/{subdir}/{src.name}"
        dst = pack_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        tex_files.append(rel)
        if comp["kind"] == "prop":
            exported_prop_rels[comp["id"]] = rel
        elif comp["kind"] == "backdrop":
            backdrop_rel = rel

    ts_px = int(world["tile_size"])
    persp = str(scene["perspective"])
    is_px = bool(world.get("pixel_crisp", False))
    p_src = wdir / "assets" / "tiles" / "tile_primary.png"
    s_src = wdir / "assets" / "tiles" / "tile_secondary.png"

    blob_src = wdir / "assets" / "tiles" / "atlas_blob.png"
    blob_dst = pack_dir / "textures" / "tiles" / "atlas_blob.png"
    has_blob = False
    if blob_src.is_file():
        blob_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(blob_src, blob_dst)
        has_blob = True
    elif p_src.is_file() and s_src.is_file():
        blob_dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(p_src) as pim, Image.open(s_src) as sim:
            world_kit.build_blob_autotile_atlas(pim, sim, ts_px, perspective=persp, pixel_crisp=is_px).save(blob_dst, "PNG")
        has_blob = True
    if has_blob:
        tex_files.append("textures/tiles/atlas_blob.png")

    has_iso = False
    if persp == "isometric":
        iso_src = wdir / "assets" / "tiles" / "atlas_iso.png"
        iso_dst = pack_dir / "textures" / "tiles" / "atlas_iso.png"
        if iso_src.is_file():
            iso_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(iso_src, iso_dst)
            has_iso = True
        elif p_src.is_file() and s_src.is_file():
            iso_dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(p_src) as pim, Image.open(s_src) as sim:
                world_kit.build_isometric_tile_atlas(pim, sim, ts_px, pixel_crisp=is_px).save(iso_dst, "PNG")
            has_iso = True
        if has_iso:
            tex_files.append("textures/tiles/atlas_iso.png")

    # Copy player assets
    resolved_player_clips: list[dict[str, Any]] = []
    player_frames_rel, player_texs, player_cell_size = _build_player_frames_and_tex(
        pack_dir,
        jobs_root,
        chars_root,
        scene["player"],
        res_root,
        dir_kits_root=dir_kits_root,
        out_clips=resolved_player_clips,
    )
    tex_files.extend(player_texs)

    # Copy VFX sheets
    vfx_info: dict[str, dict[str, Any]] = {}
    for slot in ("action", "ambient"):
        vkid = (scene.get("vfx_bindings") or {}).get(slot)
        if not vkid:
            continue
        vkit = vfx_kit.get_vfx_kit(vfx_root, vkid)
        if vkit is None or not vkit.get("sheet_file"):
            continue
        vdir = vfx_kit.safe_vfx_dir(vfx_root, vkid)
        ssrc = (vdir / vkit["sheet_file"]).resolve()
        if not ssrc.is_file():
            continue
        srel = f"textures/vfx/{slot}_sheet.png"
        sdst = pack_dir / srel
        sdst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ssrc, sdst)
        tex_files.append(srel)
        vfx_info[slot] = {"kit": vkit, "sheet_rel": srel}

    # Copy optional UI HUD panel
    hud_panel_rel: str | None = None
    hud_cfg = scene.get("ui_hud")
    if hud_cfg and hud_cfg.get("ui_kit_id") and hud_cfg.get("panel_file"):
        udir = ui_kit.safe_kit_dir(ui_root, hud_cfg["ui_kit_id"])
        usrc = (udir / hud_cfg["panel_file"]).resolve()
        if usrc.is_file():
            hud_panel_rel = f"textures/ui/{usrc.name}"
            udst = pack_dir / hud_panel_rel
            udst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(usrc, udst)
            tex_files.append(hud_panel_rel)

    # Copy optional stage BGM / ambient audio BEFORE Godot playable scene generation so .tscn wires AudioStreamPlayer nodes
    scene_audio = dict(scene.get("audio") or {})
    exported_audio_files: dict[str, str] = {}
    exported_audio_licenses: dict[str, str] = {}
    exported_audio_imports: list[tuple[Path, str, str]] = []
    if audio_kits_root is not None and scene_audio:
        try:
            from studio_runtime import audio_exporters, audio_kit  # noqa: PLC0415
        except ImportError:
            import audio_exporters  # type: ignore[no-redef]
            import audio_kit  # type: ignore[no-redef]
        for slot in ("bgm", "ambient"):
            ak_id = str(scene_audio.get(f"{slot}_kit_id") or "").strip()
            ak_tid = str(scene_audio.get(f"{slot}_take_id") or "").strip()
            if not ak_id:
                continue
            ak = audio_kit.get_audio_kit(audio_kits_root, ak_id)
            if not ak:
                continue
            takes = list(ak.get("takes") or [])
            take = next((t for t in takes if str(t.get("take_id") or "") == ak_tid), takes[0] if takes else None)
            if not take:
                continue
            lic_tier = str(take.get("license_tier") or ak.get("license_tier") or "commercial_indie")
            if "non_commercial" in lic_tier and not allow_non_commercial:
                raise ValueError(
                    f"Scene audio '{slot}' kit '{ak_id}' has license_tier='{lic_tier}' (non_commercial_research); "
                    f"pass allow_non_commercial=True to export."
                )
            src_rel = str(take.get("ogg_rel") or take.get("wav_rel") or "")
            if not src_rel:
                continue
            src_p = audio_kit.safe_audio_asset_path(audio_kits_root, ak["id"], src_rel)
            if src_p.is_file():
                dst_dir = pack_dir / "audio"
                dst_dir.mkdir(parents=True, exist_ok=True)
                ext = src_p.suffix.lower()
                dst_rel = f"audio/{slot}{ext}"
                dst_p = pack_dir / dst_rel
                shutil.copy2(src_p, dst_p)
                exported_audio_files[slot] = dst_rel
                exported_audio_licenses[slot] = lic_tier
                if engine == "godot4" and res_root is not None:
                    exported_audio_imports.append((dst_p, ext, dst_rel))

    engine_files: list[str] = []
    if engine == "godot4":
        assert res_root is not None
        engine_files = _export_godot4_playable_files(
            pack_dir,
            res_root,
            scene,
            world,
            exported_prop_rels,
            backdrop_rel,
            player_cell_size,
            vfx_info,
            hud_panel_rel,
            has_blob=has_blob,
            has_iso=has_iso,
            exported_audio_files=exported_audio_files,
        )
    elif engine in ("unity", "ldtk", "tiled"):
        engine_files = _export_scene_multi_engine(
            pack_dir,
            engine,
            slug,
            scene,
            world,
            exported_prop_rels,
            vfx_info,
            is_px=is_px,
            player_clips=resolved_player_clips,
        )

    if engine == "godot4":
        assert res_root is not None
        import_sidecars = export_formats.write_godot_import_sidecars_for_pack(
            pack_dir,
            res_root,
            pixel_crisp=bool(scene.get("pixel_crisp", False)),
        )
        engine_files.extend(s for s in import_sidecars if s not in engine_files)
        for dst_p, ext, dst_rel in exported_audio_imports:
            imp_p = dst_p.with_name(dst_p.name + ".import")
            if ext == ".ogg":
                imp_p.write_text(audio_exporters.build_godot_ogg_import(f"{res_root}/{dst_rel}", loop=True), encoding="utf-8")
            else:
                imp_p.write_text(audio_exporters.build_godot_wav_import(f"{res_root}/{dst_rel}", loop=True), encoding="utf-8")
            for rel_a in (dst_rel, imp_p.relative_to(pack_dir).as_posix()):
                if rel_a not in engine_files:
                    engine_files.append(rel_a)

    manifest_out = {
        "schema_version": 1,
        "pack_id": pack_id,
        "scene_id": scene["id"],
        "name": scene["name"],
        "perspective": persp,
        "tile_size": ts_px,
        "collision_enabled": bool(scene.get("collision_enabled", True)),
        "target_engine": engine,
        "godot_res_root": res_root,
        "playable_scene_path": f"{res_root}/scenes/playable_scene.tscn" if engine == "godot4" else None,
        "tile_grid": scene["tile_grid"],
        "player": scene["player"],
        "props": scene["props"],
        "entities": scene.get("entities", []),
        "collisions": scene.get("collisions", []),
        "vfx_bindings": scene["vfx_bindings"],
        "audio": {**scene_audio, "exported_files": exported_audio_files, "license_tiers": exported_audio_licenses},
        "ui_hud": scene.get("ui_hud"),
        "engine_files": engine_files,
        "texture_files": tex_files,
    }
    (pack_dir / "scene_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    if engine == "godot4":
        assert res_root is not None
        subpath = res_root[len("res://"):]
        (pack_dir / "GODOT_IMPORT_README.md").write_text(
            f"# {scene['name']} — Playable Godot 4 2D Scene\n\n"
            f"- **Expected Resource Path:** `{res_root}`\n"
            f"- **Main Scene:** `{res_root}/scenes/playable_scene.tscn`\n"
            f"- **Perspective:** `{persp}` (`{ts_px}px`)\n"
            f"- **Controls:** WASD / Arrow Keys to move, `Space`/`E` to trigger action VFX"
            + (", `Space`/`W`/`Up` to jump" if persp == "side_scroller" else "")
            + f"\n\nExtract under `{subpath}/` inside your Godot 4.3+ project.\n",
            encoding="utf-8",
        )
    else:
        (pack_dir / "IMPORT_README.md").write_text(
            f"# {scene['name']} — Engine-Neutral 2D Scene Bundle\n\n"
            f"- **Manifest:** `scene_manifest.json` (tile grid, collisions, pivots, VFX bindings, UI HUD)\n"
            f"- **Perspective:** `{persp}` (`{ts_px}px`)\n",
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
        "scene_id": scene["id"],
        "target_engine": engine,
        "perspective": persp,
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "manifest_path": f"output/packs/{pack_id}/scene_manifest.json",
        "playable_scene_path": manifest_out["playable_scene_path"],
        "files_count": len(all_files),
        "godot_files": engine_files if engine == "godot4" else [],
        "engine_files": engine_files,
    }


def _export_godot4_playable_files(
    pack_dir: Path,
    res_root: str,
    scene: dict[str, Any],
    world: dict[str, Any],
    exported_prop_rels: dict[str, str],
    backdrop_rel: str | None,
    player_cell_size: tuple[int, int],
    vfx_info: dict[str, dict[str, Any]],
    hud_panel_rel: str | None,
    *,
    has_blob: bool,
    has_iso: bool,
    exported_audio_files: dict[str, str] | None = None,
) -> list[str]:
    ts = int(scene["tile_size"])
    persp = str(scene["perspective"])
    is_px = bool(scene.get("pixel_crisp", False))
    collision_enabled = bool(scene.get("collision_enabled", True))

    tileset_dir = pack_dir / "tileset"
    res_dir = pack_dir / "resources"
    scenes_dir = pack_dir / "scenes"
    tileset_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir.mkdir(parents=True, exist_ok=True)

    (tileset_dir / "world_tileset.tres").write_text(
        world_kit_exporters.build_godot_tileset_tres(
            res_root,
            ts,
            perspective=persp,
            has_blob=has_blob,
            has_iso=has_iso,
            collision_enabled=collision_enabled,
        ),
        encoding="utf-8",
    )

    engine_files = [
        "tileset/world_tileset.tres",
        "resources/player_frames.tres",
    ]

    vfx_res_map: dict[str, str] = {}
    for slot, info in vfx_info.items():
        vkit = info["kit"]
        vrel = f"resources/vfx_{slot}_frames.tres"
        (pack_dir / vrel).write_text(
            vfx_kit_exporters.build_godot_spriteframes_tres(res_root, vkit, sheet_rel=info["sheet_rel"]),
            encoding="utf-8",
        )
        vfx_res_map[slot] = f"{res_root}/{vrel}"
        engine_files.append(vrel)

    # Player CharacterBody2D controller script (NO class_name)
    phys = scene["player"]["physics"]
    dmode = str(scene["player"].get("direction_mode") or "none")
    def_dir = "e" if dmode == "2dir" else "s"
    default_anim_name = f"idle_{def_dir}" if dmode != "none" else "idle"
    (scenes_dir / "player_controller.gd").write_text(
        "\n".join([
            "extends CharacterBody2D",
            "",
            "signal action_triggered(spawn_pos: Vector2, facing: Vector2)",
            "",
            f'@export var perspective: String = "{persp}"',
            f'@export var direction_mode: String = "{dmode}"',
            f'@export var move_speed: float = {phys["move_speed"]}',
            f'@export var jump_velocity: float = {phys["jump_velocity"]}',
            f'@export var gravity_accel: float = {phys["gravity"]}',
            "",
            "@onready var sprite: AnimatedSprite2D = $AnimatedSprite2D",
            "",
            "var facing_dir: Vector2 = Vector2.RIGHT",
            f'var current_dir: String = "{def_dir}"',
            "var _action_cooldown: float = 0.0",
            "var _attack_timer: float = 0.0",
            "",
            "func _ready() -> void:",
            "\tif sprite and sprite.sprite_frames:",
            f'\t\tvar init_anim: StringName = StringName("{default_anim_name}")',
            "\t\tif sprite.sprite_frames.has_animation(init_anim):",
            "\t\t\tsprite.play(init_anim)",
            "",
            "static func vec_to_dir(v: Vector2, mode: String, prev_dir: String = \"s\") -> String:",
            "\tif v.length() < 0.05:",
            "\t\treturn prev_dir",
            '\tif mode == "2dir":',
            '\t\treturn "w" if v.x < 0.0 else "e"',
            '\tif mode == "4dir":',
            "\t\tif absf(v.x) >= absf(v.y):",
            '\t\t\treturn "w" if v.x < 0.0 else "e"',
            '\t\treturn "n" if v.y < 0.0 else "s"',
            "\tvar ang: float = atan2(v.y, v.x)",
            "\tvar oct: int = posmod(int(round(ang / (PI / 4.0))), 8)",
            '\tvar oct_names: Array = ["e", "se", "s", "sw", "w", "nw", "n", "ne"]',
            "\treturn str(oct_names[oct])",
            "",
            "func _physics_process(delta: float) -> void:",
            "\t_action_cooldown = maxf(0.0, _action_cooldown - delta)",
            "\tvar input_vec := Vector2.ZERO",
            "\tif Input.is_key_pressed(KEY_A) or Input.is_key_pressed(KEY_LEFT):",
            "\t\tinput_vec.x -= 1.0",
            "\tif Input.is_key_pressed(KEY_D) or Input.is_key_pressed(KEY_RIGHT):",
            "\t\tinput_vec.x += 1.0",
            '\tif perspective != "side_scroller":',
            "\t\tif Input.is_key_pressed(KEY_W) or Input.is_key_pressed(KEY_UP):",
            "\t\t\tinput_vec.y -= 1.0",
            "\t\tif Input.is_key_pressed(KEY_S) or Input.is_key_pressed(KEY_DOWN):",
            "\t\t\tinput_vec.y += 1.0",
            '\tvar jump_pressed: bool = (Input.is_key_pressed(KEY_W) or Input.is_key_pressed(KEY_UP) or Input.is_key_pressed(KEY_SPACE)) if perspective == "side_scroller" else false',
            "\tstep_controller(input_vec, jump_pressed, delta)",
            '\tif (Input.is_key_pressed(KEY_E) or Input.is_key_pressed(KEY_J)) or (perspective != "side_scroller" and Input.is_key_pressed(KEY_SPACE)):',
            "\t\ttrigger_action()",
            "",
            "func step_controller(input_dir: Vector2, jump_pressed: bool, delta: float) -> void:",
            "\t_attack_timer = maxf(0.0, _attack_timer - delta)",
            "\tif input_dir.length() > 0.01:",
            "\t\tfacing_dir = input_dir.normalized()",
            '\t\tif direction_mode != "none":',
            "\t\t\tcurrent_dir = vec_to_dir(input_dir, direction_mode, current_dir)",
            "\t\telif sprite and absf(input_dir.x) > 0.01:",
            "\t\t\tsprite.flip_h = input_dir.x < 0.0",
            '\tif perspective == "side_scroller":',
            "\t\tif not is_on_floor():",
            "\t\t\tvelocity.y += gravity_accel * delta",
            "\t\telif jump_pressed:",
            "\t\t\tvelocity.y = jump_velocity",
            "\t\tvelocity.x = clampf(input_dir.x, -1.0, 1.0) * move_speed",
            "\telse:",
            "\t\tvar norm_dir := input_dir.normalized() if input_dir.length() > 1.0 else input_dir",
            '\t\tif perspective == "isometric":',
            "\t\t\tvelocity = Vector2(norm_dir.x * move_speed, norm_dir.y * move_speed * 0.5)",
            "\t\telse:",
            "\t\t\tvelocity = norm_dir * move_speed",
            "\tmove_and_slide()",
            "\tif _attack_timer <= 0.0 and sprite and sprite.sprite_frames:",
            '\t\tif direction_mode != "none":',
            '\t\t\tvar base_act: String = "jump" if (perspective == "side_scroller" and not is_on_floor()) else ("walk" if input_dir.length() > 0.05 else "idle")',
            '\t\t\tvar cand: StringName = StringName("%s_%s" % [base_act, current_dir])',
            '\t\t\tvar fb: StringName = StringName("idle_%s" % current_dir)',
            "\t\t\tvar chosen: StringName = cand if sprite.sprite_frames.has_animation(cand) else fb",
            "\t\t\tif sprite.sprite_frames.has_animation(chosen) and (sprite.animation != chosen or not sprite.is_playing()):",
            "\t\t\t\tsprite.play(chosen)",
            "\t\telse:",
            '\t\t\tvar chosen_nd: StringName = &"idle"',
            '\t\t\tif perspective == "side_scroller" and not is_on_floor() and sprite.sprite_frames.has_animation(&"jump"):',
            '\t\t\t\tchosen_nd = &"jump"',
            "\t\t\telif input_dir.length() > 0.05:",
            '\t\t\t\tif sprite.sprite_frames.has_animation(&"walk"):',
            '\t\t\t\t\tchosen_nd = &"walk"',
            '\t\t\t\telif sprite.sprite_frames.has_animation(&"run"):',
            '\t\t\t\t\tchosen_nd = &"run"',
            '\t\t\tif not sprite.sprite_frames.has_animation(chosen_nd):',
            "\t\t\t\tvar all_anims: PackedStringArray = sprite.sprite_frames.get_animation_names()",
            "\t\t\t\tif all_anims.size() > 0:",
            "\t\t\t\t\tchosen_nd = StringName(all_anims[0])",
            "\t\t\tif sprite.sprite_frames.has_animation(chosen_nd) and (sprite.animation != chosen_nd or not sprite.is_playing()):",
            "\t\t\t\tsprite.play(chosen_nd)",
            "",
            "func trigger_action() -> void:",
            "\tif _action_cooldown > 0.0:",
            "\t\treturn",
            "\t_action_cooldown = 0.28",
            "\t_attack_timer = 0.35",
            "\tif sprite and sprite.sprite_frames:",
            '\t\tvar cand: StringName = StringName("attack_%s" % current_dir) if direction_mode != "none" else &"attack"',
            "\t\tif sprite.sprite_frames.has_animation(cand):",
            "\t\t\tsprite.play(cand)",
            '\t\telif sprite.sprite_frames.has_animation(&"attack"):',
            '\t\t\tsprite.play(&"attack")',
            "\taction_triggered.emit(global_position + facing_dir * 42.0, facing_dir)",
            "",
        ]),
        encoding="utf-8",
    )
    engine_files.append("scenes/player_controller.gd")

    grid = scene["tile_grid"]
    map_h = len(grid)
    map_w = len(grid[0]) if map_h else DEFAULT_MAP_W
    grid_gd = "const TILE_GRID: Array = [\n" + "\n".join(f"\t{json.dumps(r)}," for r in grid) + "\n]"

    props_gd_entries: list[str] = []
    for p in scene["props"]:
        rel = exported_prop_rels.get(p["id"])
        if not rel:
            continue
        pox = round(0.5 - float(p.get("pivot_x", 0.5)), 4)
        poy = round(0.5 - float(p.get("pivot_y", 0.88)), 4)
        props_gd_entries.append(
            "\t{\n"
            f'\t\t"id": "{world_kit_exporters._gd_escape(p["id"])}",\n'
            f'\t\t"path": "{res_root}/{rel}",\n'
            f'\t\t"cell": Vector2i({int(p["tile_x"])}, {int(p["tile_y"])}),\n'
            f'\t\t"solid": {"true" if p.get("solid", True) else "false"},\n'
            f'\t\t"pivot_off": Vector2({pox}, {poy}),\n'
            "\t},"
        )
    props_gd = "const PLACED_PROPS: Array = [\n" + "\n".join(props_gd_entries) + "\n]"

    ent_gd_entries: list[str] = []
    for ent in (scene.get("entities") or []):
        etype = str(ent.get("entity_type") or "prop")
        ent_gd_entries.append(
            "\t{\n"
            f'\t\t"id": "{world_kit_exporters._gd_escape(str(ent.get("id") or "ent"))}",\n'
            f'\t\t"name": "{world_kit_exporters._gd_escape(str(ent.get("name") or etype))}",\n'
            f'\t\t"entity_type": "{world_kit_exporters._gd_escape(etype)}",\n'
            f'\t\t"cell": Vector2i({int(ent.get("tile_x", 3))}, {int(ent.get("tile_y", 3))}),\n'
            f'\t\t"solid": {"true" if ent.get("solid", False) else "false"},\n'
            f'\t\t"hp": {int(ent.get("hp", 0))},\n'
            f'\t\t"loot": "{world_kit_exporters._gd_escape(str(ent.get("loot") or ""))}",\n'
            f'\t\t"trigger_event": "{world_kit_exporters._gd_escape(str(ent.get("trigger_event") or ""))}",\n'
            "\t},"
        )
    ents_gd = "const PLACED_ENTITIES: Array = [\n" + "\n".join(ent_gd_entries) + "\n]"

    col_gd_entries: list[str] = []
    for col in (scene.get("collisions") or []):
        col_gd_entries.append(
            "\t{\n"
            f'\t\t"id": "{world_kit_exporters._gd_escape(str(col.get("id") or "col"))}",\n'
            f'\t\t"kind": "{world_kit_exporters._gd_escape(str(col.get("kind") or "solid"))}",\n'
            f'\t\t"x": {int(col.get("x", 0))},\n'
            f'\t\t"y": {int(col.get("y", 0))},\n'
            f'\t\t"w": {max(1, int(col.get("w", 1)))},\n'
            f'\t\t"h": {max(1, int(col.get("h", 1)))},\n'
            "\t},"
        )
    cols_gd = "const PLACED_COLLISIONS: Array = [\n" + "\n".join(col_gd_entries) + "\n]"

    blob_src_id = 2 if has_blob else 0
    solid_src_id = 3 if (has_blob or (persp == "isometric" and has_iso)) else 2
    action_add = bool(vfx_info.get("action") and str(vfx_info["action"]["kit"].get("blend_mode")) == "additive")
    ambient_add = bool(vfx_info.get("ambient") and str(vfx_info["ambient"]["kit"].get("blend_mode")) == "additive")

    pl = scene["player"]
    spawn_cell = f'Vector2i({int(pl["spawn_tile_x"])}, {int(pl["spawn_tile_y"])})'
    prop_col_r = round(ts * 0.26, 1)

    (scenes_dir / "playable_scene.gd").write_text(
        "\n".join([
            "extends Node2D",
            "",
            f"const TILE_SIZE: int = {ts}",
            f'const PERSPECTIVE: String = "{persp}"',
            f"const MAP_W: int = {map_w}",
            f"const MAP_H: int = {map_h}",
            f"const BLOB_SOURCE_ID: int = {blob_src_id}",
            f"const SOLID_SOURCE_ID: int = {solid_src_id}",
            f"const COLLISION_ENABLED: bool = {'true' if collision_enabled else 'false'}",
            f"const PLAYER_SPAWN_CELL: Vector2i = {spawn_cell}",
            f'const ACTION_VFX_PATH: String = "{vfx_res_map.get("action", "")}"',
            f'const AMBIENT_VFX_PATH: String = "{vfx_res_map.get("ambient", "")}"',
            f"const ACTION_VFX_ADDITIVE: bool = {'true' if action_add else 'false'}",
            f"const AMBIENT_VFX_ADDITIVE: bool = {'true' if ambient_add else 'false'}",
            grid_gd,
            props_gd,
            ents_gd,
            cols_gd,
            world_kit_exporters.build_blob_map_gd_dict(),
            "",
            "@onready var ground_layer: TileMapLayer = $GroundTiles",
            "@onready var entities_root: Node2D = $WorldEntities",
            "@onready var player: CharacterBody2D = $WorldEntities/Player",
            "@onready var vfx_layer: Node2D = $VfxLayer",
            "@onready var status_label: Label = $HUD/Panel/StatusLabel",
            "",
            "var action_vfx_spawned: int = 0",
            "",
            "func _ready() -> void:",
            '\tentities_root.y_sort_enabled = (PERSPECTIVE != "side_scroller")',
            "\t_paint_world_grid()",
            "\t_spawn_painted_collisions()",
            "\t_spawn_props()",
            "\t_spawn_entities()",
            "\t_place_player()",
            "\t_spawn_ambient_vfx()",
            "\tif player and player.has_signal(\"action_triggered\"):",
            "\t\tplayer.action_triggered.connect(_on_player_action)",
            "",
            "func _is_prim(x: int, y: int) -> bool:",
            "\tif x < 0 or x >= MAP_W or y < 0 or y >= MAP_H:",
            "\t\treturn false",
            "\treturn int(TILE_GRID[y][x]) == 1",
            "",
            "func _blob_mask_at(x: int, y: int) -> int:",
            "\tvar n: bool = _is_prim(x, y - 1)",
            "\tvar e: bool = _is_prim(x + 1, y)",
            "\tvar s: bool = _is_prim(x, y + 1)",
            "\tvar w: bool = _is_prim(x - 1, y)",
            "\tvar mask: int = 0",
            "\tif n: mask |= 1",
            "\tif n and e and _is_prim(x + 1, y - 1): mask |= 2",
            "\tif e: mask |= 4",
            "\tif s and e and _is_prim(x + 1, y + 1): mask |= 8",
            "\tif s: mask |= 16",
            "\tif s and w and _is_prim(x - 1, y + 1): mask |= 32",
            "\tif w: mask |= 64",
            "\tif n and w and _is_prim(x - 1, y - 1): mask |= 128",
            "\treturn mask",
            "",
            "func _cardinal_mask_at(x: int, y: int) -> int:",
            "\tvar mask: int = 0",
            "\tif _is_prim(x, y - 1): mask |= 1",
            "\tif _is_prim(x + 1, y): mask |= 2",
            "\tif _is_prim(x, y + 1): mask |= 4",
            "\tif _is_prim(x - 1, y): mask |= 8",
            "\treturn mask",
            "",
            "func _paint_world_grid() -> void:",
            "\tfor y in range(MAP_H):",
            "\t\tfor x in range(MAP_W):",
            "\t\t\tvar cell_val: int = int(TILE_GRID[y][x])",
            "\t\t\tif cell_val == 2:",
            "\t\t\t\tground_layer.set_cell(Vector2i(x, y), SOLID_SOURCE_ID, Vector2i(3, 3))",
            "\t\t\telif cell_val == 1:",
            '\t\t\t\tif PERSPECTIVE == "isometric":',
            "\t\t\t\t\tvar cm: int = _cardinal_mask_at(x, y)",
            "\t\t\t\t\tground_layer.set_cell(Vector2i(x, y), 2, Vector2i(cm % 4, int(cm / 4.0)))",
            "\t\t\t\telse:",
            "\t\t\t\t\tvar bm: int = _blob_mask_at(x, y)",
            "\t\t\t\t\tvar coord: Vector2i = BLOB_MAP[bm] if BLOB_MAP.has(bm) else Vector2i(0, 0)",
            "\t\t\t\t\tground_layer.set_cell(Vector2i(x, y), BLOB_SOURCE_ID, coord)",
            '\t\t\telif PERSPECTIVE != "side_scroller":',
            '\t\t\t\tground_layer.set_cell(Vector2i(x, y), 2 if PERSPECTIVE == "isometric" else 1, Vector2i(0, 0))',
            "",
            "func _spawn_painted_collisions() -> void:",
            "\tif not COLLISION_ENABLED:",
            "\t\treturn",
            "\tfor col in PLACED_COLLISIONS:",
            '\t\tvar kind: String = str(col.get("kind", "solid"))',
            '\t\tvar cx: int = int(col.get("x", 0))',
            '\t\tvar cy: int = int(col.get("y", 0))',
            '\t\tvar cw: int = max(1, int(col.get("w", 1)))',
            '\t\tvar ch: int = max(1, int(col.get("h", 1)))',
            '\t\tvar node: Node2D = Area2D.new() if kind == "hazard" else StaticBody2D.new()',
            '\t\tnode.name = "Col_%s" % str(col.get("id", "box"))',
            '\t\tif PERSPECTIVE == "isometric":',
            '\t\t\tvar p0: Vector2 = ground_layer.map_to_local(Vector2i(cx, cy))',
            '\t\t\tvar p1: Vector2 = ground_layer.map_to_local(Vector2i(cx + cw - 1, cy + ch - 1))',
            '\t\t\tnode.position = ground_layer.position + (p0 + p1) * 0.5',
            "\t\telse:",
            "\t\t\tvar tl: Vector2 = ground_layer.position + Vector2(float(cx * TILE_SIZE), float(cy * TILE_SIZE))",
            "\t\t\tnode.position = tl + Vector2(float(cw * TILE_SIZE), float(ch * TILE_SIZE)) * 0.5",
            "\t\tvar cs := CollisionShape2D.new()",
            "\t\tvar rshape := RectangleShape2D.new()",
            "\t\trshape.size = Vector2(float(cw * TILE_SIZE), float(ch * TILE_SIZE))",
            "\t\tcs.shape = rshape",
            '\t\tif kind == "platform":',
            "\t\t\tcs.one_way_collision = true",
            "\t\tnode.add_child(cs)",
            '\t\tif kind == "hazard":',
            '\t\t\tnode.add_to_group("hazard")',
            "\t\t\tif node is Area2D:",
            "\t\t\t\t(node as Area2D).body_entered.connect(_on_hazard_body_entered)",
            "\t\tentities_root.add_child(node)",
            "",
            "func _on_hazard_body_entered(body: Node2D) -> void:",
            "\tif body == player and status_label:",
            '\t\tstatus_label.text = "Hazard hit!"',
            "",
            "func _spawn_props() -> void:",
            "\tfor spec in PLACED_PROPS:",
            '\t\tvar tex: Texture2D = load(spec["path"])',
            "\t\tif not tex:",
            "\t\t\tcontinue",
            '\t\tvar body: Node2D = StaticBody2D.new() if (COLLISION_ENABLED and spec["solid"]) else Node2D.new()',
            '\t\tbody.name = spec["id"]',
            '\t\tvar base_pos: Vector2 = ground_layer.position + ground_layer.map_to_local(spec["cell"])',
            '\t\tif PERSPECTIVE == "side_scroller":',
            '\t\t\tbase_pos.y += float(TILE_SIZE) * 0.5',
            '\t\tbody.position = base_pos',
            "\t\tvar sp := Sprite2D.new()",
            '\t\tsp.name = "Sprite2D"',
            "\t\tsp.texture = tex",
            "\t\tvar sc := (float(TILE_SIZE) * 0.85) / maxf(1.0, float(tex.get_width()))",
            "\t\tsp.scale = Vector2(sc, sc)",
            '\t\tsp.offset = spec["pivot_off"] * tex.get_size()',
            "\t\tbody.add_child(sp)",
            '\t\tif COLLISION_ENABLED and spec["solid"]:',
            "\t\t\tvar cs := CollisionShape2D.new()",
            "\t\t\tvar cshape := CircleShape2D.new()",
            f"\t\t\tcshape.radius = {prop_col_r}",
            "\t\t\tcs.shape = cshape",
            "\t\t\tbody.add_child(cs)",
            "\t\tentities_root.add_child(body)",
            "",
            "func _spawn_entities() -> void:",
            "\tfor spec in PLACED_ENTITIES:",
            '\t\tvar etype: String = str(spec.get("entity_type", "prop"))',
            '\t\tvar node: Node2D = CharacterBody2D.new() if etype == "enemy" else Area2D.new()',
            '\t\tnode.name = str(spec.get("id", "Entity"))',
            '\t\tnode.position = ground_layer.position + ground_layer.map_to_local(spec["cell"])',
            '\t\tnode.set_meta("entity_type", etype)',
            '\t\tnode.set_meta("entity_name", str(spec.get("name", etype)))',
            '\t\tnode.set_meta("hp", int(spec.get("hp", 0)))',
            '\t\tnode.set_meta("loot", str(spec.get("loot", "")))',
            '\t\tnode.set_meta("trigger_event", str(spec.get("trigger_event", "")))',
            '\t\tnode.add_to_group("scene_entities")',
            "\t\tnode.add_to_group(etype)",
            "\t\tvar cs := CollisionShape2D.new()",
            "\t\tvar cshape := CircleShape2D.new()",
            f"\t\tcshape.radius = {prop_col_r}",
            "\t\tcs.shape = cshape",
            "\t\tnode.add_child(cs)",
            "\t\tentities_root.add_child(node)",
            "",
            "func _place_player() -> void:",
            "\tif player:",
            "\t\tplayer.position = ground_layer.position + ground_layer.map_to_local(PLAYER_SPAWN_CELL)",
            "",
            "func _spawn_ambient_vfx() -> void:",
            "\tif AMBIENT_VFX_PATH.is_empty():",
            "\t\treturn",
            "\tvar frames: SpriteFrames = load(AMBIENT_VFX_PATH)",
            "\tif not frames:",
            "\t\treturn",
            "\tvar amb := AnimatedSprite2D.new()",
            '\tamb.name = "AmbientVFX"',
            "\tamb.sprite_frames = frames",
            '\tamb.animation = &"effect"',
            "\tamb.position = ground_layer.position + ground_layer.map_to_local(Vector2i(max(1, MAP_W / 2), max(1, MAP_H / 2)))",
            "\tif AMBIENT_VFX_ADDITIVE:",
            "\t\tvar mat := CanvasItemMaterial.new()",
            "\t\tmat.blend_mode = CanvasItemMaterial.BLEND_MODE_ADD",
            "\t\tamb.material = mat",
            "\tvfx_layer.add_child(amb)",
            '\tamb.play(&"effect")',
            "",
            "func _on_player_action(spawn_pos: Vector2, _facing: Vector2) -> void:",
            "\tif ACTION_VFX_PATH.is_empty():",
            "\t\treturn",
            "\tvar frames: SpriteFrames = load(ACTION_VFX_PATH)",
            "\tif not frames:",
            "\t\treturn",
            "\tvar fx := AnimatedSprite2D.new()",
            '\tfx.name = "ActionVFX_%d" % action_vfx_spawned',
            "\tfx.sprite_frames = frames",
            '\tfx.animation = &"effect"',
            "\tfx.position = spawn_pos",
            "\tif ACTION_VFX_ADDITIVE:",
            "\t\tvar mat := CanvasItemMaterial.new()",
            "\t\tmat.blend_mode = CanvasItemMaterial.BLEND_MODE_ADD",
            "\t\tfx.material = mat",
            "\tvfx_layer.add_child(fx)",
            '\tfx.play(&"effect")',
            "\taction_vfx_spawned += 1",
            "\tfx.animation_finished.connect(fx.queue_free)",
            "",
        ]),
        encoding="utf-8",
    )
    engine_files.append("scenes/playable_scene.gd")

    # Compute exact player pivot offset + collision shape dimensions
    pw, ph = player_cell_size
    p_off = export_formats._resolve_pivot_offset(pw, ph, "bottom-center", pivot_x=pl["pivot_x"], pivot_y=pl["pivot_y"])
    assert p_off is not None
    p_scale = round(min(1.5, max(0.35, (ts * 0.92) / max(32.0, float(pw)))), 3)
    p_radius = round(max(12.0, ts * 0.24), 1)
    p_cap_h = round(max(26.0, ts * 0.56), 1)

    ext_resources = [
        f'[ext_resource type="TileSet" path="{res_root}/tileset/world_tileset.tres" id="1_tileset"]',
        f'[ext_resource type="Script" path="{res_root}/scenes/playable_scene.gd" id="2_scene_script"]',
        f'[ext_resource type="Script" path="{res_root}/scenes/player_controller.gd" id="3_player_script"]',
        f'[ext_resource type="SpriteFrames" path="{res_root}/resources/player_frames.tres" id="4_player_frames"]',
    ]
    backdrop_node = ""
    if backdrop_rel:
        ext_resources.append(f'[ext_resource type="Texture2D" path="{res_root}/{backdrop_rel}" id="5_backdrop"]')
        backdrop_node = (
            '\n[node name="BackdropParallax" type="Parallax2D" parent="."]\n'
            'z_index = -10\n'
            'scroll_scale = Vector2(0.25, 0.15)\n\n'
            '[node name="Backdrop" type="Sprite2D" parent="BackdropParallax"]\n'
            'position = Vector2(960, 540)\n'
            'scale = Vector2(1.88, 2.12)\n'
            'texture = ExtResource("5_backdrop")\n'
        )
    hud_panel_node = ""
    if hud_panel_rel:
        hud_id = "6_hud_panel" if backdrop_rel else "5_hud_panel"
        ext_resources.append(f'[ext_resource type="Texture2D" path="{res_root}/{hud_panel_rel}" id="{hud_id}"]')
        hud_panel_node = (
            '\n[node name="HudBackdrop" type="NinePatchRect" parent="HUD/Panel"]\n'
            'layout_mode = 0\n'
            'offset_right = 680.0\n'
            'offset_bottom = 64.0\n'
            f'texture = ExtResource("{hud_id}")\n'
            'patch_margin_left = 18\n'
            'patch_margin_top = 18\n'
            'patch_margin_right = 18\n'
            'patch_margin_bottom = 18\n'
        )

    origin_x = 960 if persp == "isometric" else max(80, (1920 - ts * map_w) // 2)
    origin_y = 240 if persp == "isometric" else max(70, (1080 - ts * map_h) // 2)
    cam_limits = (
        f"limit_left = {origin_x}\n"
        f"limit_top = {origin_y}\n"
        f"limit_right = {origin_x + map_w * ts}\n"
        f"limit_bottom = {origin_y + map_h * ts}\n"
        if persp != "isometric"
        else ""
    )
    audio_nodes = ""
    scene_audio_cfg = dict(scene.get("audio") or {})
    for slot, node_name, def_db in (("bgm", "StageBGM", -3.0), ("ambient", "AmbientAudio", -8.0)):
        aud_rel = (exported_audio_files or {}).get(slot)
        if aud_rel:
            aud_id = f"{len(ext_resources) + 1}_{slot}_audio"
            ext_resources.append(f'[ext_resource type="AudioStream" path="{res_root}/{aud_rel}" id="{aud_id}"]')
            vol_db = round(float(scene_audio_cfg.get(f"{slot}_volume_db", def_db)), 2)
            audio_nodes += (
                f'\n[node name="{node_name}" type="AudioStreamPlayer" parent="."]\n'
                f'stream = ExtResource("{aud_id}")\n'
                f'volume_db = {vol_db}\n'
                'autoplay = true\n'
            )

    load_steps = len(ext_resources) + 2  # + CapsuleShape2D_player + scene root
    px_line = "texture_filter = 1\n" if is_px else ""
    scene_cells = world_kit_exporters.compute_godot_tile_map_cells(
        grid,
        persp,
        has_blob=has_blob,
        has_iso=has_iso,
        include_walls_in_mask=False,
    )
    packed_tile_data = world_kit_exporters.pack_godot_tile_map_data(scene_cells)

    (scenes_dir / "playable_scene.tscn").write_text(
        f'''[gd_scene load_steps={load_steps} format=3]

'''
        + "\n".join(ext_resources)
        + f'''

[sub_resource type="CapsuleShape2D" id="CapsuleShape2D_player"]
radius = {p_radius}
height = {p_cap_h}

[node name="PlayableScene" type="Node2D"]
{px_line}script = ExtResource("2_scene_script")
{backdrop_node}
[node name="GroundTiles" type="TileMapLayer" parent="."]
position = Vector2({origin_x}, {origin_y})
tile_set = ExtResource("1_tileset")
tile_map_data = {packed_tile_data}

[node name="WorldEntities" type="Node2D" parent="."]
y_sort_enabled = {'false' if persp == 'side_scroller' else 'true'}

[node name="Player" type="CharacterBody2D" parent="WorldEntities"]
script = ExtResource("3_player_script")

[node name="AnimatedSprite2D" type="AnimatedSprite2D" parent="WorldEntities/Player"]
scale = Vector2({p_scale}, {p_scale})
sprite_frames = ExtResource("4_player_frames")
animation = &"{default_anim_name}"
offset = Vector2({p_off[0]}, {p_off[1]})

[node name="CollisionShape2D" type="CollisionShape2D" parent="WorldEntities/Player"]
position = Vector2(0, {-round(p_cap_h * 0.45, 1)})
shape = SubResource("CapsuleShape2D_player")

[node name="Camera2D" type="Camera2D" parent="WorldEntities/Player"]
zoom = Vector2(1, 1)
{cam_limits}
[node name="VfxLayer" type="Node2D" parent="."]
z_index = 5
{audio_nodes}
[node name="HUD" type="CanvasLayer" parent="."]

[node name="Panel" type="Control" parent="HUD"]
layout_mode = 3
anchors_preset = 0
offset_left = 20.0
offset_top = 18.0
offset_right = 700.0
offset_bottom = 86.0
{hud_panel_node}
[node name="StatusLabel" type="Label" parent="HUD/Panel"]
layout_mode = 0
offset_left = 18.0
offset_top = 14.0
offset_right = 660.0
offset_bottom = 52.0
theme_override_colors/font_color = Color(0.96, 0.97, 0.99, 1)
theme_override_colors/font_shadow_color = Color(0.04, 0.05, 0.08, 0.95)
theme_override_constants/shadow_offset_x = 1
theme_override_constants/shadow_offset_y = 1
theme_override_font_sizes/font_size = 18
text = "{world_kit_exporters._gd_escape(scene['name'])} · {persp} · WASD Move · Space Action VFX"
''',
        encoding="utf-8",
    )
    engine_files.append("scenes/playable_scene.tscn")
    return engine_files


def _scene_entities_list(scene: dict[str, Any]) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    pl = scene.get("player") or {}
    spawn_fb = pl.get("spawn") or {}
    spawn_x = pl.get("spawn_tile_x")
    if spawn_x is None:
        spawn_x = spawn_fb.get("cell_x", 3)
    spawn_y = pl.get("spawn_tile_y")
    if spawn_y is None:
        spawn_y = spawn_fb.get("cell_y", 3)
    entities.append({
        "type": "PlayerSpawn",
        "id": str(pl.get("name") or "player"),
        "cell_x": int(spawn_x),
        "cell_y": int(spawn_y),
    })
    for idx, pr in enumerate(scene.get("props") or []):
        cx = pr.get("tile_x")
        if cx is None:
            cx = pr.get("cell_x", 4)
        cy = pr.get("tile_y")
        if cy is None:
            cy = pr.get("cell_y", 4)
        entities.append({
            "type": "WorldProp",
            "id": str(pr.get("id") or pr.get("component_id") or f"prop_{idx}"),
            "cell_x": int(cx),
            "cell_y": int(cy),
            "solid": bool(pr.get("solid", True)),
            "pivot_x": float(pr.get("pivot_x", 0.5)),
            "pivot_y": float(pr.get("pivot_y", 0.88)),
        })
    for idx, ent in enumerate(scene.get("entities") or []):
        cx = ent.get("tile_x")
        if cx is None:
            cx = ent.get("cell_x", 3)
        cy = ent.get("tile_y")
        if cy is None:
            cy = ent.get("cell_y", 3)
        etype = str(ent.get("entity_type") or "prop")
        entities.append({
            "type": etype,
            "entity_type": etype,
            "id": str(ent.get("id") or f"ent_{idx}"),
            "name": str(ent.get("name") or etype),
            "cell_x": int(cx),
            "cell_y": int(cy),
            "solid": bool(ent.get("solid", False)),
            "hp": int(ent.get("hp", 0)),
            "loot": str(ent.get("loot") or ""),
            "trigger_event": str(ent.get("trigger_event") or ""),
        })
    vb = scene.get("vfx_bindings") or {}
    if vb.get("action"):
        entities.append({"type": "ActionVfx", "id": str(vb["action"]), "cell_x": 5, "cell_y": 4})
    if vb.get("ambient"):
        entities.append({"type": "AmbientVfx", "id": str(vb["ambient"]), "cell_x": 7, "cell_y": 4})
    return entities


def _export_scene_multi_engine(
    pack_dir: Path,
    engine: str,
    slug: str,
    scene: dict[str, Any],
    world: dict[str, Any],
    exported_prop_rels: dict[str, str],
    vfx_info: dict[str, dict[str, Any]],
    *,
    is_px: bool,
    player_clips: list[dict[str, Any]] | None = None,
) -> list[str]:
    ts_px = int(world["tile_size"])
    persp = str(scene["perspective"])
    col_on = bool(scene.get("collision_enabled", True))
    grid = scene["tile_grid"]
    entities = _scene_entities_list(scene)

    atlas_rel = "textures/tiles/atlas_autotile.png"
    atlas_p = pack_dir / atlas_rel
    if atlas_p.is_file():
        with Image.open(atlas_p) as aim:
            aw, ah = aim.size
    else:
        aw, ah = ts_px * 4, ts_px * 4

    created: list[str] = []
    if engine == "ldtk":
        ldir = pack_dir / "ldtk"
        ldir.mkdir(parents=True, exist_ok=True)
        doc = engine_integrations.build_ldtk_project_json(
            name=scene["name"],
            tile_size=ts_px,
            perspective=persp,
            tile_grid=grid,
            tileset_rel_path=f"../{atlas_rel}",
            tileset_px_size=(aw, ah),
            entities=entities,
            collisions=list(scene.get("collisions") or []),
            collision_enabled=col_on,
            world_id=scene["id"],
        )
        lrel = f"ldtk/{slug}.ldtk"
        (pack_dir / lrel).write_text(json.dumps(doc, indent=2), encoding="utf-8")
        created.append(lrel)
    elif engine == "tiled":
        tdir = pack_dir / "tiled"
        tdir.mkdir(parents=True, exist_ok=True)
        tsx_rel = f"tiled/{slug}.tsx"
        tmx_rel = f"tiled/{slug}.tmx"
        (pack_dir / tsx_rel).write_text(
            engine_integrations.build_tiled_tsx_xml(
                name=world["name"],
                tile_size=ts_px,
                image_rel_path=f"../{atlas_rel}",
                image_w=aw,
                image_h=ah,
                collision_enabled=col_on,
                perspective=persp,
            ),
            encoding="utf-8",
        )
        tile_h_tmx = max(16, ts_px // 2) if persp == "isometric" else ts_px
        atlas_tile_count = max(1, (aw // ts_px) * (ah // tile_h_tmx))
        (pack_dir / tmx_rel).write_text(
            engine_integrations.build_tiled_tmx_xml(
                name=scene["name"],
                tile_size=ts_px,
                perspective=persp,
                tile_grid=grid,
                tsx_rel_path=f"{slug}.tsx",
                entities=entities,
                collisions=list(scene.get("collisions") or []),
                tile_count=atlas_tile_count,
            ),
            encoding="utf-8",
        )
        created.extend([tsx_rel, tmx_rel])
    elif engine == "unity":
        u_root = pack_dir / "unity" / "Assets" / "GameAssetStudio" / "Scenes" / slug
        u_tex = u_root / "Textures"
        u_anim = u_root / "Animations"
        u_ed = pack_dir / "unity" / "Assets" / "Editor"
        u_tex.mkdir(parents=True, exist_ok=True)
        u_anim.mkdir(parents=True, exist_ok=True)
        u_ed.mkdir(parents=True, exist_ok=True)

        if atlas_p.is_file():
            shutil.copy2(atlas_p, u_tex / "atlas_autotile.png")
            cols_a = max(1, aw // ts_px)
            rows_a = max(1, ah // ts_px)
            aframes = [
                {"name": f"tile_{r * cols_a + c}", "x": c * ts_px, "y": r * ts_px, "w": ts_px, "h": ts_px}
                for r in range(rows_a) for c in range(cols_a)
            ]
            aguid = engine_integrations.deterministic_guid(f"scene:{scene['id']}:atlas")
            ameta, _ = engine_integrations.build_unity_sprite_meta(
                aguid, width=aw, height=ah, frames=aframes, ppu=ts_px, pivot_x=0.5, pivot_y=0.5, pixel_crisp=is_px
            )
            (u_tex / "atlas_autotile.png.meta").write_text(ameta, encoding="utf-8")
            arel = f"unity/Assets/GameAssetStudio/Scenes/{slug}/Textures/atlas_autotile.png"
            created.extend([arel, f"{arel}.meta"])

        clip_names: list[str] = []
        unity_clips: list[dict[str, Any]] = list(player_clips or [])
        if not unity_clips:
            for idx, clip in enumerate((scene.get("player") or {}).get("clips") or []):
                cname = str(clip.get("clip_name") or f"clip_{idx}")
                sfile = str(clip.get("sheet_file") or "")
                cands = [pack_dir / "textures" / "player" / f"player_{cname}_sheet.png"]
                if sfile:
                    cands.append(pack_dir / "textures" / "player" / sfile)
                    cands.append(pack_dir / "textures" / "player" / Path(sfile).name)
                cand = next((c for c in cands if c.is_file()), None)
                if cand is None:
                    continue
                unity_clips.append({
                    "clip_name": cname,
                    "sheet_rel_path": cand.relative_to(pack_dir).as_posix(),
                    "anim_json": {
                        "cellWidth": int(clip.get("cell_width") or 256),
                        "cellHeight": int(clip.get("cell_height") or 256),
                        "fps": int(clip.get("fps") or 12),
                        "loop": bool(clip.get("loop", True)),
                    },
                })
        for idx, clip in enumerate(unity_clips):
            cname = str(clip.get("clip_name") or f"clip_{idx}")
            rel = str(clip.get("sheet_rel_path") or "")
            cand = (pack_dir / rel).resolve() if rel else None
            if cand is None or not cand.is_file():
                continue
            dst_name = cand.name if cand.name.startswith("player_") else f"player_{cand.name}"
            dst = u_tex / dst_name
            shutil.copy2(cand, dst)
            with Image.open(dst) as cim:
                sw, sh = cim.size
            aj = clip.get("anim_json") or {}
            frames_meta = aj.get("frames") or []
            if frames_meta:
                pframes = [
                    {
                        "name": f"{cname}_{i}",
                        "x": int(fr.get("x", 0)),
                        "y": int(fr.get("y", 0)),
                        "w": int(fr.get("w", sw)),
                        "h": int(fr.get("h", sh)),
                    }
                    for i, fr in enumerate(frames_meta)
                ]
            else:
                cw = min(sw, max(1, int(aj.get("cellWidth") or 256)))
                ch = min(sh, max(1, int(aj.get("cellHeight") or 256)))
                cols_p = max(1, sw // max(1, cw))
                rows_p = max(1, sh // max(1, ch))
                pframes = [
                    {"name": f"{cname}_{r * cols_p + c}", "x": c * cw, "y": r * ch, "w": cw, "h": ch}
                    for r in range(rows_p) for c in range(cols_p)
                ]
            pguid = engine_integrations.deterministic_guid(f"scene:{scene['id']}:player:{cname}")
            pmeta, pfids = engine_integrations.build_unity_sprite_meta(
                pguid, width=sw, height=sh, frames=pframes, ppu=100, pivot_x=0.5, pivot_y=0.90, pixel_crisp=is_px
            )
            (u_tex / f"{dst.name}.meta").write_text(pmeta, encoding="utf-8")
            anim_rel = f"unity/Assets/GameAssetStudio/Scenes/{slug}/Animations/player_{cname}.anim"
            (pack_dir / anim_rel).write_text(
                engine_integrations.build_unity_anim_yaml(
                    cname, pguid, pfids, fps=int(aj.get("fps") or 12), loop=bool(aj.get("loop", True)),
                ),
                encoding="utf-8",
            )
            pt_rel = f"unity/Assets/GameAssetStudio/Scenes/{slug}/Textures/{dst.name}"
            created.extend([pt_rel, f"{pt_rel}.meta", anim_rel])
            clip_names.append(cname)

        for slot, vdata in vfx_info.items():
            vkit = vdata["kit"]
            src_v = pack_dir / vdata["sheet_rel"]
            if not src_v.is_file():
                continue
            dst_v = u_tex / f"vfx_{slot}.png"
            shutil.copy2(src_v, dst_v)
            with Image.open(dst_v) as vim:
                vw, vh = vim.size
            fsz = int(vkit["frame_size"])
            cols_v = int(vkit["cols"])
            vframes = [
                {"name": f"{slot}_{i}", "x": (i % cols_v) * fsz, "y": (i // cols_v) * fsz, "w": fsz, "h": fsz}
                for i in range(int(vkit["frame_count"]))
            ]
            vguid = engine_integrations.deterministic_guid(f"scene:{scene['id']}:vfx:{slot}")
            vmeta, vfids = engine_integrations.build_unity_sprite_meta(
                vguid, width=vw, height=vh, frames=vframes, ppu=100, pivot_x=0.5, pivot_y=0.5
            )
            (u_tex / f"{dst_v.name}.meta").write_text(vmeta, encoding="utf-8")
            vanim_rel = f"unity/Assets/GameAssetStudio/Scenes/{slug}/Animations/vfx_{slot}.anim"
            (pack_dir / vanim_rel).write_text(
                engine_integrations.build_unity_anim_yaml(
                    f"vfx_{slot}", vguid, vfids, fps=int(vkit.get("fps") or 16), loop=bool(vkit.get("loop", False)),
                ),
                encoding="utf-8",
            )
            vt_rel = f"unity/Assets/GameAssetStudio/Scenes/{slug}/Textures/{dst_v.name}"
            created.extend([vt_rel, f"{vt_rel}.meta", vanim_rel])

        u_props_dir = u_tex / "Props"
        u_props_dir.mkdir(parents=True, exist_ok=True)
        prop_tex_rel_map: dict[str, str] = {}
        for cid, rel_p in (exported_prop_rels or {}).items():
            src_pr = pack_dir / rel_p
            if not src_pr.is_file():
                continue
            dst_pr = u_props_dir / src_pr.name
            shutil.copy2(src_pr, dst_pr)
            with Image.open(dst_pr) as pim:
                pw, ph = pim.size
            pr_guid = engine_integrations.deterministic_guid(f"scene:{scene['id']}:prop:{cid}")
            pr_meta, _ = engine_integrations.build_unity_sprite_meta(
                pr_guid, width=pw, height=ph, frames=[{"x": 0, "y": 0, "w": pw, "h": ph}],
                ppu=ts_px, pivot_x=0.5, pivot_y=0.90, pixel_crisp=is_px, sprite_prefix=cid,
            )
            (u_props_dir / f"{src_pr.name}.meta").write_text(pr_meta, encoding="utf-8")
            prop_tex_rel_map[str(cid)] = f"Textures/Props/{src_pr.name}"
            u_pr_rel = f"unity/Assets/GameAssetStudio/Scenes/{slug}/Textures/Props/{src_pr.name}"
            created.extend([u_pr_rel, f"{u_pr_rel}.meta"])

        unity_props: list[dict[str, Any]] = []
        for idx, pr in enumerate(scene.get("props") or []):
            cid = str(pr.get("component_id") or pr.get("id") or f"prop_{idx}")
            cx = float(pr.get("tile_x") if pr.get("tile_x") is not None else pr.get("cell_x", 4))
            cy = float(pr.get("tile_y") if pr.get("tile_y") is not None else pr.get("cell_y", 4))
            unity_props.append({
                "id": str(pr.get("id") or cid),
                "component_id": cid,
                "texture_rel": prop_tex_rel_map.get(cid, ""),
                "x": cx,
                "y": cy,
                "solid": bool(pr.get("solid", True)),
                "scale": float(pr.get("scale", 1.0)),
            })

        unity_entities: list[dict[str, Any]] = []
        for idx, ent in enumerate(scene.get("entities") or []):
            cx = float(ent.get("tile_x") if ent.get("tile_x") is not None else ent.get("cell_x", 3))
            cy = float(ent.get("tile_y") if ent.get("tile_y") is not None else ent.get("cell_y", 3))
            unity_entities.append({
                "id": str(ent.get("id") or f"ent_{idx}"),
                "name": str(ent.get("name") or ent.get("entity_type") or f"ent_{idx}"),
                "entity_type": str(ent.get("entity_type") or "prop"),
                "x": cx,
                "y": cy,
                "solid": bool(ent.get("solid", False)),
                "hp": int(ent.get("hp", 0)),
                "loot": str(ent.get("loot") or ""),
                "trigger_event": str(ent.get("trigger_event") or ""),
            })

        spawn_ent = next((e for e in entities if e.get("type") == "PlayerSpawn"), None) or {"cell_x": 3, "cell_y": 3}
        um_rel = f"unity/Assets/GameAssetStudio/Scenes/{slug}/scene_unity_manifest.json"
        (pack_dir / um_rel).write_text(
            json.dumps({
                "scene_id": scene["id"],
                "perspective": persp,
                "tile_size": ts_px,
                "collision_enabled": col_on,
                "spawn_x": float(spawn_ent.get("cell_x", 3)),
                "spawn_y": float(spawn_ent.get("cell_y", 3)),
                "rows": [{"cols": r} for r in grid],
                "props": unity_props,
                "tile_grid": grid,
                "entities": unity_entities,
                "collisions": list(scene.get("collisions") or []),
            }, indent=2),
            encoding="utf-8",
        )
        pascal = engine_integrations.safe_cs_identifier(f"ImportScene_{slug}", "ImportScene")
        cs_rel = f"unity/Assets/Editor/{pascal}.cs"
        (pack_dir / cs_rel).write_text(
            engine_integrations.build_unity_scene_importer_cs(
                pascal,
                f"Tools/GameAssetStudio/Scenes/{pascal}",
                asset_root=f"Assets/GameAssetStudio/Scenes/{slug}",
                scene_slug=slug,
                tile_size=ts_px,
                perspective=persp,
                clip_names=clip_names,
            ),
            encoding="utf-8",
        )
        created.extend([um_rel, cs_rel])
    return created
