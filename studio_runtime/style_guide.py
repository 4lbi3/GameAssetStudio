"""Generic Project-Wide Art Style Bible, Reference Resolution, Prompt Injection & Consistency QA."""
from __future__ import annotations

import colorsys
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image

try:
    from studio_runtime import (
        character_identity,
        directional_character,
        ui_kit,
        vfx_kit,
        world_kit,
    )
except ImportError:
    import character_identity  # type: ignore[no-redef]
    import directional_character  # type: ignore[no-redef]
    import ui_kit  # type: ignore[no-redef]
    import vfx_kit  # type: ignore[no-redef]
    import world_kit  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

ALLOWED_LINE_STYLES = (
    "none",
    "crisp_dark_ink",
    "colored_outline",
    "rim_contrast",
    "pixel_outline",
)
ALLOWED_SHADING_STYLES = (
    "auto",
    "painted",
    "cel_shaded",
    "flat_vector",
    "pixel_clustered",
)
ALLOWED_STYLE_STRENGTHS = ("subtle", "balanced", "strict")
ALLOWED_OUTLINE_MODES = ("outer", "rim_light", "auto_dark")

_CUTOUT_OUTLINE_CATEGORIES = {"still", "character", "character_edit", "directional", "world_prop", "ui_icon", "portrait"}
_CUTOUT_SCENERY_SAFE_CATEGORIES = {"still", "item", "world_prop", "directional", "character", "character_edit", "vfx", "ui_icon", "portrait"}
_PROPORTION_CATEGORIES = {"still", "character", "character_edit", "directional"}
_SCENE_CAMERA_CATEGORIES = {"still", "character", "character_edit", "directional", "world_tile", "world_prop", "world_backdrop"}

_PORTRAIT_PROMPT_RE = re.compile(
    r"\b(?:portraits?|headshots?|busts?|close[- ]?up\s+faces?|head\s+and\s+shoulders?)\b",
    re.IGNORECASE,
)

_GROUNDED_POSE_RE = re.compile(
    r"\b(?:crouch(?:ing|ed)?|kneel(?:ing|ed)?|grounded|feet\s+planted|standing|stance|"
    r"pose|fighter|character|sweep|guard|walk(?:ing)?|run(?:ning)?|lunge|punch|kick|"
    r"uppercut|knockdown|ko)\b",
    re.IGNORECASE,
)

_SCENERY_CLAUSE_RE = re.compile(
    r"\b(?:ruins?|ruined|oasis|dungeons?|temples?|courtyards?|forests?|meadows?|landscapes?|"
    r"horizons?|skylines?|cit(?:y|ies)|villages?|towns?|caverns?|caves?|valleys?|"
    r"mountains?|canyons?|deserts?|biomes?|alleys?|streets?|interiors?|wastelands?|"
    r"swamps?|castles?|palaces?|cathedrals?|underground|backdrops?|scenery|environments?|"
    r"arenas?|battlefields?|islands?|coasts?|shores?|jungles?|tundras?|volcan(?:o|oes))\b",
    re.IGNORECASE,
)

_CHARACTER_CLAUSE_RE = re.compile(
    r"\b(?:characters?|fighters?|warriors?|heroes?|monsters?|creatures?|villains?|"
    r"humanoids?|human\s+bod(?:y|ies)|portraits?|character\s+sheet|anatomy|"
    r"stances?|pose\s+sheet|sprited?\s+fighters?|fighting\s+game\s+roster|full-?body)\b",
    re.IGNORECASE,
)

_CREATURE_TRAIT_CLAUSE_RE = re.compile(
    r"\b(?:scales?|scaled|fur|furry|tails?|claws?|fangs?|horns?|wings?|shell|chitin|"
    r"tentacles?|crests?|feathers?|snout|beasts?|monsters?|creatures?|quadruped)\b",
    re.IGNORECASE,
)

_HUMAN_SUBJECT_RE = re.compile(
    r"\b(?:human|boy|girl|man|woman|person|people|trainer|tamer|ranger|kid|child|youth|"
    r"knight|warrior|fighter|hero|heroine|npc|villager|merchant|mage|wizard|scholar|pilot|soldier)\b",
    re.IGNORECASE,
)

_HUMAN_OCCUPATION_PHRASE_RE = re.compile(
    r"\b(?:monster|creature|beast|dragon)[- ]+(?:trainer|tamer|hunter|slayer|keeper|rider|master|breeder|handler)s?\b",
    re.IGNORECASE,
)

_NON_HUMAN_SUBJECT_RE = re.compile(
    r"\b(?:monster|creature|beast|quadruped|bobcat|lynx|cat|wolf|fox|dragon|drake|wyvern|"
    r"lizardman|lizardfolk|tortoise|turtle|slime|serpent|goblin|orc|demon|skeleton|golem|robot|mech)\b",
    re.IGNORECASE,
)


def _infer_subject_scope(subject_prompt: str = "", subject_type: str = "") -> str:
    explicit = str(subject_type or "").strip().lower()
    if explicit:
        return explicit
    txt = str(subject_prompt or "").strip()
    if not txt:
        return ""
    cleaned_for_non_human = _HUMAN_OCCUPATION_PHRASE_RE.sub("trainer", txt)
    has_non_human = bool(_NON_HUMAN_SUBJECT_RE.search(cleaned_for_non_human))
    has_human = bool(_HUMAN_SUBJECT_RE.search(txt))
    if has_non_human:
        return "creature"
    if has_human:
        return "human"
    return ""


def _strip_creature_clauses(text: str) -> tuple[str, bool]:
    """Remove monster/creature anatomy clauses (scales, fur, tails, crests) for human subjects."""
    raw = str(text or "").strip()
    if not raw:
        return "", False
    kept: list[str] = []
    removed = False
    for clause in re.split(r"[,;]+", raw):
        c = clause.strip()
        if not c:
            continue
        if _CREATURE_TRAIT_CLAUSE_RE.search(c):
            removed = True
            continue
        kept.append(c)
    return ", ".join(kept), removed


_STANDING_STANCE_CLAUSE_RE = re.compile(
    r"\b(?:standing\s+on\s+(?:four|all\s+four|two)\s+(?:paws|legs|feet)|"
    r"standing\s+upright|standing\s+in\s+place|upright\s+stance|idle\s+stance|"
    r"ready\s+combat\s+stance|alert\s+standing)\b",
    re.IGNORECASE,
)


def strip_standing_stance_clauses(text: str) -> str:
    """Remove standing/upright stance clauses when rendering horizontal ko_knockdown poses."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    kept = [
        clause.strip()
        for clause in re.split(r"[,;]+", raw)
        if clause.strip() and not _STANDING_STANCE_CLAUSE_RE.search(clause)
    ]
    return ", ".join(kept)


def _sanitize_art_direction_for_cutout(text: str) -> str:
    """Strip location/environment clauses from art direction for isolated cutout sprites/items."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    kept = [
        clause.strip()
        for clause in raw.split(",")
        if clause.strip() and not _SCENERY_CLAUSE_RE.search(clause)
    ]
    return ", ".join(kept)


def _sanitize_art_direction_for_object(text: str) -> str:
    """Strip character/fighter proportion clauses for icons, items, props, and backdrops."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    kept = [
        clause.strip()
        for clause in raw.split(",")
        if clause.strip() and not _CHARACTER_CLAUSE_RE.search(clause)
    ]
    return ", ".join(kept)

_SHADING_PHRASES: dict[str, str] = {
    "auto": "",
    "painted": "cohesive hand-painted stylized 2D game rendering with expressive brushwork",
    "cel_shaded": "clean cel-shaded 2D game illustration with crisp planar shadow steps and bold readable shapes",
    "flat_vector": "clean flat graphic vector shapes with crisp edges and minimal gradients",
    "pixel_clustered": "disciplined pixel-art clusters with controlled hue-shifted shading ramps and crisp texels",
}

_LINE_PHRASES: dict[str, str] = {
    "none": "",
    "crisp_dark_ink": "consistent crisp dark ink linework and clean silhouette edges",
    "colored_outline": "colored harmonious ink outlines following material values",
    "rim_contrast": "clean high-contrast rim highlight separating figure from background",
    "pixel_outline": "pixel-clean 1px dark selective outline around outer silhouette",
}

_PERSP_WORLD_MAP: dict[str, str] = {
    "2d_side": "side_scroller",
    "top_down": "top_down",
    "isometric": "isometric",
    "ui_hud": "top_down",
}

_PERSP_PROMPT_MAP: dict[str, str] = {
    "2d_side": "2D side-view game perspective, readable horizontal silhouette",
    "top_down": "2D top-down RPG 3/4 overhead game camera perspective",
    "isometric": "2D 2:1 isometric game diorama perspective",
    "ui_hud": "clean orthographic 2D game asset presentation",
}


def default_style_guide() -> dict[str, Any]:
    return {
        "enabled": True,
        "art_direction": "",
        "lighting": "",
        "proportions": "",
        "materials": "",
        "line_style": "none",
        "shading_style": "auto",
        "outline_px": 0,
        "outline_mode": "outer",
        "outline_color": "#141820",
        "negative_guardrails": "",
        "style_strength": "balanced",
        "use_style_references": True,
        "palette_lock_strength": 0.0,
        "camera_notes": "",
        "lora_name": "",
        "lora_strength": 0.75,
        "subject_rules": {},
    }


def _safe_hex_color(raw: Any, fallback: str = "#141820") -> str:
    txt = str(raw or "").strip().upper()
    if HEX_COLOR_RE.match(txt):
        return txt
    if len(txt) == 9 and txt.startswith("#") and HEX_COLOR_RE.match(txt[:7]):
        return txt[:7]
    return fallback


def normalize_style_guide(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize a reusable project style guide dictionary."""
    base = default_style_guide()
    if not isinstance(raw, dict):
        return base

    def _pick(snake: str, camel: str, default: Any = None) -> Any:
        if snake in raw:
            return raw[snake]
        if camel in raw:
            return raw[camel]
        return default

    enabled_val = _pick("enabled", "enabled", True)
    base["enabled"] = bool(enabled_val) if enabled_val is not None else True

    for snake, camel, limit in (
        ("art_direction", "artDirection", 420),
        ("lighting", "lighting", 220),
        ("proportions", "proportions", 220),
        ("materials", "materials", 220),
        ("negative_guardrails", "negativeGuardrails", 600),
        ("camera_notes", "cameraNotes", 220),
    ):
        val = _pick(snake, camel, "")
        base[snake] = str(val or "").strip()[:limit]

    ls = str(_pick("line_style", "lineStyle", "none") or "none").strip().lower()
    if ls not in ALLOWED_LINE_STYLES:
        raise ValueError(f"Unsupported line_style {ls!r}; allowed: {ALLOWED_LINE_STYLES}")
    base["line_style"] = ls

    ss = str(_pick("shading_style", "shadingStyle", "auto") or "auto").strip().lower()
    if ss not in ALLOWED_SHADING_STYLES:
        raise ValueError(f"Unsupported shading_style {ss!r}; allowed: {ALLOWED_SHADING_STYLES}")
    base["shading_style"] = ss

    st = str(_pick("style_strength", "styleStrength", "balanced") or "balanced").strip().lower()
    if st not in ALLOWED_STYLE_STRENGTHS:
        raise ValueError(f"Unsupported style_strength {st!r}; allowed: {ALLOWED_STYLE_STRENGTHS}")
    base["style_strength"] = st

    om = str(_pick("outline_mode", "outlineMode", "outer") or "outer").strip().lower()
    if om not in ALLOWED_OUTLINE_MODES:
        raise ValueError(f"Unsupported outline_mode {om!r}; allowed: {ALLOWED_OUTLINE_MODES}")
    base["outline_mode"] = om

    raw_opx = _pick("outline_px", "outlinePx", 0)
    try:
        base["outline_px"] = max(0, min(4, int(raw_opx if raw_opx is not None else 0)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid outline_px: {raw_opx!r}") from exc

    base["outline_color"] = _safe_hex_color(_pick("outline_color", "outlineColor", "#141820"))
    use_refs = _pick("use_style_references", "useStyleReferences", True)
    base["use_style_references"] = bool(use_refs) if use_refs is not None else True

    raw_pl = _pick("palette_lock_strength", "paletteLockStrength", 0.0)
    try:
        base["palette_lock_strength"] = round(max(0.0, min(1.0, float(raw_pl if raw_pl is not None else 0.0))), 3)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid palette_lock_strength: {raw_pl!r}") from exc

    raw_lora = str(_pick("lora_name", "loraName", None) or _pick("style_lora", "styleLora", "") or "").strip()
    if raw_lora:
        if "/" in raw_lora or "\\" in raw_lora or ".." in raw_lora or not SAFE_ID_RE.match(raw_lora):
            raise ValueError(f"Invalid lora_name: {raw_lora!r}")
        if not raw_lora.lower().endswith(".safetensors"):
            raise ValueError(f"lora_name must end with .safetensors: {raw_lora!r}")
    base["lora_name"] = raw_lora

    raw_ls = _pick("lora_strength", "loraStrength", None)
    if raw_ls is None:
        raw_ls = _pick("style_lora_strength", "styleLoraStrength", 0.75)
    try:
        base["lora_strength"] = round(max(0.0, min(1.5, float(raw_ls if raw_ls is not None else 0.75))), 3)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid lora_strength: {raw_ls!r}") from exc

    raw_sr = _pick("subject_rules", "subjectRules", None)
    clean_sr: dict[str, str] = {}
    if isinstance(raw_sr, dict):
        for k, v in list(raw_sr.items())[:16]:
            key_s = str(k or "").strip().lower()[:32]
            val_s = str(v or "").strip()[:320]
            if key_s and val_s:
                clean_sr[key_s] = val_s
    base["subject_rules"] = clean_sr

    return base


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    clean = _safe_hex_color(hex_str, "#808080")
    return int(clean[1:3], 16), int(clean[3:5], 16), int(clean[5:7], 16)


def hex_to_color_phrase(hex_str: str) -> str:
    """Convert a hex color to an intuitive natural-language prompt descriptor."""
    r, g, b = _hex_to_rgb(hex_str)
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    deg = h * 360.0

    if s < 0.14:
        if v < 0.18:
            return "deep charcoal black"
        if v < 0.42:
            return "muted slate grey"
        if v < 0.78:
            return "cool light grey"
        return "crisp off-white ivory"

    if s < 0.28 and 18 <= deg <= 55 and v >= 0.72:
        return "warm sand cream"

    if deg < 14 or deg >= 345:
        hue_name = "crimson red"
    elif deg < 34:
        hue_name = "terracotta orange" if v >= 0.55 else "rust brown"
    elif deg < 52:
        hue_name = "warm amber gold"
    elif deg < 68:
        hue_name = "sunlit yellow"
    elif deg < 150:
        hue_name = "emerald green" if s > 0.45 else "moss olive green"
    elif deg < 185:
        hue_name = "seafoam teal"
    elif deg < 212:
        hue_name = "sky cyan"
    elif deg < 252:
        hue_name = "cobalt blue" if v > 0.38 else "deep navy blue"
    elif deg < 292:
        hue_name = "royal violet"
    else:
        hue_name = "magenta rose"

    if v < 0.25:
        return f"dark {hue_name}"
    if v > 0.85 and s > 0.55:
        return f"vibrant {hue_name}"
    return hue_name


def _validate_safe_part(val: Any) -> str:
    txt = str(val or "").strip()
    if not txt or txt in (".", "..") or ".." in txt or "/" in txt or "\\" in txt or not SAFE_ID_RE.match(txt):
        return ""
    return txt


def _safe_join(root: Path, *parts: str) -> Path | None:
    resolved_root = root.resolve()
    cand = resolved_root
    for part in parts:
        cleaned = str(part or "").replace("\\", "/").lstrip("/")
        if not cleaned or ".." in cleaned.split("/"):
            return None
        cand = cand / cleaned
    try:
        resolved = cand.resolve()
        resolved.relative_to(resolved_root)
    except Exception:
        return None
    return resolved if resolved.is_file() else None


_ENV_REF_ROLES = {"environment", "world", "world_prop", "world_tile", "backdrop"}


def resolve_project_reference_paths(
    project: dict[str, Any] | None,
    roots: dict[str, Path] | None,
    *,
    max_refs: int = 3,
    asset_category: str = "",
) -> list[Path]:
    """Resolve pinned style/asset references on a project to validated on-disk PNG paths."""
    if not isinstance(project, dict) or not isinstance(roots, dict):
        return []
    pid = _validate_safe_part(project.get("id"))
    refs = project.get("references") or []
    if not isinstance(refs, list):
        return []
    cat = str(asset_category or "").strip().lower()
    env_only = cat in ("world_prop", "world_tile", "world_backdrop")

    out: list[Path] = []
    seen: set[str] = set()

    def _add_path(p: Path | None) -> None:
        if p is None or not p.is_file():
            return
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)

    for entry in refs:
        if len(out) >= max_refs:
            break
        if not isinstance(entry, dict):
            continue
        entry_role = str(entry.get("role") or "").strip().lower()
        has_world_id = bool(_validate_safe_part(entry.get("world_kit_id") or entry.get("worldKitId")))
        if env_only and not (has_world_id or entry_role in _ENV_REF_ROLES):
            continue

        custom_file = _validate_safe_part(entry.get("custom_file") or entry.get("customFile"))
        if custom_file and pid and roots.get("projects_root"):
            _add_path(_safe_join(roots["projects_root"], pid, "style_refs", custom_file))
            continue

        job_id = _validate_safe_part(entry.get("job_id") or entry.get("jobId"))
        filename = _validate_safe_part(entry.get("filename"))
        if job_id and filename and roots.get("jobs_root"):
            _add_path(_safe_join(roots["jobs_root"], job_id, filename))
            continue

        char_id = _validate_safe_part(entry.get("character_id") or entry.get("characterId"))
        if char_id and roots.get("chars_root") and roots.get("jobs_root"):
            try:
                ident = character_identity.load_character_identity(roots["chars_root"], char_id)
                hj = _validate_safe_part(ident.get("hero_job_id"))
                hf = _validate_safe_part(ident.get("hero_file"))
                if hj and hf:
                    _add_path(_safe_join(roots["jobs_root"], hj, hf))
            except Exception:
                pass
            continue

        wk_id = _validate_safe_part(entry.get("world_kit_id") or entry.get("worldKitId"))
        if wk_id and roots.get("worlds_root"):
            try:
                wk = world_kit.get_world_kit(roots["worlds_root"], wk_id)
                if wk:
                    comp_id = str(entry.get("component_id") or entry.get("componentId") or "").strip()
                    comps = wk.get("components") or []
                    chosen = next((c for c in comps if c.get("id") == comp_id), None) or (comps[0] if comps else None)
                    if chosen and chosen.get("file"):
                        _add_path(_safe_join(roots["worlds_root"], wk_id, chosen["file"]))
            except Exception:
                pass
            continue

        dk_id = _validate_safe_part(entry.get("directional_kit_id") or entry.get("directionalKitId"))
        if dk_id and roots.get("dir_kits_root"):
            try:
                dk = directional_character.get_directional_kit(roots["dir_kits_root"], dk_id)
                if dk:
                    dir_id = str(entry.get("direction") or "e").strip().lower()
                    dirs = dk.get("directions") or []
                    chosen = next((d for d in dirs if d.get("direction") == dir_id), None) or (dirs[0] if dirs else None)
                    if chosen and chosen.get("file"):
                        _add_path(_safe_join(roots["dir_kits_root"], dk_id, chosen["file"]))
            except Exception:
                pass
            continue

        uk_id = _validate_safe_part(entry.get("ui_kit_id") or entry.get("uiKitId"))
        if uk_id and roots.get("ui_kits_root"):
            try:
                uk = ui_kit.get_ui_kit(roots["ui_kits_root"], uk_id)
                if uk:
                    comp_id = str(entry.get("component_id") or entry.get("componentId") or "").strip()
                    comps = [c for c in (uk.get("components") or []) if c.get("file")]
                    chosen = next((c for c in comps if c.get("id") == comp_id), None) or (comps[0] if comps else None)
                    if chosen and chosen.get("file"):
                        _add_path(_safe_join(roots["ui_kits_root"], uk_id, chosen["file"]))
            except Exception:
                pass
            continue

        vk_id = _validate_safe_part(entry.get("vfx_kit_id") or entry.get("vfxKitId"))
        if vk_id and roots.get("vfx_root"):
            try:
                vk = vfx_kit.get_vfx_kit(roots["vfx_root"], vk_id)
                if vk:
                    ff = vk.get("frame_files") or []
                    rel = ff[len(ff) // 2] if ff else vk.get("sheet_file")
                    if rel:
                        _add_path(_safe_join(roots["vfx_root"], vk_id, rel))
            except Exception:
                pass
            continue

    return out[:max_refs]


def compile_style_directives(
    project: dict[str, Any] | None,
    *,
    asset_category: str = "still",
    roots: dict[str, Path] | None = None,
    exclude_materials: bool = False,
    camera_override: str = "",
    perspective: str = "",
    subject_type: str = "",
    subject_prompt: str = "",
) -> dict[str, Any]:
    """Compile normalized project Style Bible + palette + references into category-safe generator directives."""
    cat = str(asset_category or "still").strip().lower()
    is_portrait = (cat == "portrait") or bool(_PORTRAIT_PROMPT_RE.search(f"{subject_prompt} {camera_override}"))
    eff_scope = _infer_subject_scope(subject_prompt, subject_type)
    is_grounded_or_char = (
        cat in ("character", "character_edit", "directional")
        or eff_scope in ("human", "creature")
        or bool(_GROUNDED_POSE_RE.search(f"{subject_prompt} {camera_override}"))
    )
    if not isinstance(project, dict):
        return {
            "active": False,
            "project_id": None,
            "asset_category": cat,
            "subject_scope": eff_scope,
            "perspective": "top_down",
            "positive_prefix": "",
            "positive_suffix": "",
            "negative_append": "",
            "palette": [],
            "palette_phrases": [],
            "outline_ops": {"outline_px": 0, "outline_mode": "outer", "outline_color": "#141820"},
            "reference_paths": [],
            "style_strength": "balanced",
            "summary_badge": "",
        }

    sg = normalize_style_guide(project.get("style_guide"))
    raw_palette = [
        _safe_hex_color(c)
        for c in (project.get("palette") or [])
        if HEX_COLOR_RE.match(str(c or "").strip()[:7])
    ]
    palette_phrases: list[str] = []
    seen_ph: set[str] = set()
    for hx in raw_palette[:6]:
        ph = hex_to_color_phrase(hx)
        if ph not in seen_ph:
            seen_ph.add(ph)
            palette_phrases.append(ph)

    ref_paths = (
        []
        if cat in ("vfx", "world_tile", "world_backdrop")
        else (
            resolve_project_reference_paths(project, roots, asset_category=cat)
            if (sg["use_style_references"] and roots)
            else []
        )
    )
    proj_persp = str(project.get("perspective") or "2d_side").strip().lower()
    raw_world_ovr = str(perspective or "").strip().lower()
    if raw_world_ovr in ("top_down", "isometric", "side_scroller"):
        world_persp = raw_world_ovr
        eff_tile_persp = raw_world_ovr
    elif raw_world_ovr in _PERSP_WORLD_MAP:
        world_persp = _PERSP_WORLD_MAP[raw_world_ovr]
        eff_tile_persp = world_persp
    else:
        world_persp = _PERSP_WORLD_MAP.get(proj_persp, "top_down")
        eff_tile_persp = "top_down"

    has_any_rule = any([
        bool(sg["art_direction"]),
        bool(sg["lighting"]),
        bool(sg["proportions"]),
        bool(sg["materials"]),
        sg["line_style"] != "none",
        sg["shading_style"] != "auto",
        sg["outline_px"] > 0,
        bool(sg["negative_guardrails"]),
        bool(sg["camera_notes"]),
        bool(raw_palette),
        bool(ref_paths),
        bool(sg["lora_name"]),
    ])
    active = bool(sg["enabled"] and has_any_rule)

    if cat in _CUTOUT_OUTLINE_CATEGORIES and active:
        outline_ops = {
            "outline_px": sg["outline_px"],
            "outline_mode": sg["outline_mode"],
            "outline_color": sg["outline_color"],
        }
    else:
        outline_ops = {
            "outline_px": 0,
            "outline_mode": sg["outline_mode"],
            "outline_color": sg["outline_color"],
        }

    palette_lock_ops: dict[str, Any] | None = None
    if (
        active
        and cat in _CUTOUT_OUTLINE_CATEGORIES
        and cat != "character_edit"
        and float(sg["palette_lock_strength"]) > 0.0
        and len(raw_palette) >= 2
    ):
        palette_lock_ops = {
            "palette": raw_palette,
            "strength": float(sg["palette_lock_strength"]),
            "dither": bool(sg["shading_style"] == "pixel_clustered" or sg["line_style"] == "pixel_outline"),
        }

    style_lora: dict[str, Any] | None = None
    if active and sg["lora_name"] and float(sg["lora_strength"]) > 0.0:
        style_lora = {
            "name": sg["lora_name"],
            "strength": float(sg["lora_strength"]),
        }

    stripped_creature = False
    prefix_parts: list[str] = []
    suffix_parts: list[str] = []
    if active:
        if sg["art_direction"] and cat not in ("vfx", "world_tile"):
            ad_text = sg["art_direction"]
            if cat in _CUTOUT_SCENERY_SAFE_CATEGORIES:
                ad_text = _sanitize_art_direction_for_cutout(ad_text)
            if cat in ("ui_icon", "item", "world_prop", "world_backdrop"):
                ad_text = _sanitize_art_direction_for_object(ad_text)
            if eff_scope == "human":
                ad_text, had_cr = _strip_creature_clauses(ad_text)
                stripped_creature = stripped_creature or had_cr
            if ad_text:
                prefix_parts.append(ad_text)
        shade_txt = _SHADING_PHRASES.get(sg["shading_style"], "")
        if shade_txt:
            prefix_parts.append(shade_txt)
        line_txt = _LINE_PHRASES.get(sg["line_style"], "")
        if line_txt and cat not in ("world_tile", "world_backdrop", "vfx"):
            suffix_parts.append(line_txt)
        if sg["lighting"] and cat not in ("vfx", "world_tile", "character_edit"):
            suffix_parts.append(f"lighting: {sg['lighting']}")
        if sg["materials"] and not exclude_materials and cat not in ("world_tile", "world_backdrop", "vfx", "character_edit"):
            mat_text = sg["materials"]
            if eff_scope == "human":
                mat_text, had_cr = _strip_creature_clauses(mat_text)
                stripped_creature = stripped_creature or had_cr
            if mat_text:
                suffix_parts.append(f"materials: {mat_text}")
        if cat in _PROPORTION_CATEGORIES and sg["proportions"] and not is_portrait:
            prop_text = sg["proportions"]
            if eff_scope == "human":
                prop_text, had_cr = _strip_creature_clauses(prop_text)
                stripped_creature = stripped_creature or had_cr
            if prop_text:
                suffix_parts.append(f"proportions: {prop_text}")
        subj_rules = sg.get("subject_rules") if isinstance(sg.get("subject_rules"), dict) else {}
        if eff_scope and eff_scope in subj_rules and str(subj_rules[eff_scope]).strip():
            suffix_parts.append(str(subj_rules[eff_scope]).strip())
        if cat == "character_edit":
            suffix_parts.append(
                "strictly preserve the exact color palette, skin tone, shading brightness, and lighting of image1 without recoloring"
            )
        if cat in ("still", "item", "world_prop") and not is_portrait:
            if is_grounded_or_char and cat == "still":
                suffix_parts.append(
                    "single isolated character on a clean uniform solid #1B1E24 matte background with generous margin around all edges, zero floor slab or cast shadow"
                )
            elif not is_grounded_or_char:
                suffix_parts.append(
                    "single isolated 2D game object floating cleanly in empty open air against a blank uniform solid #1B1E24 matte background with generous empty margin below"
                )
        if cat == "world_tile":
            if eff_tile_persp == "side_scroller":
                suffix_parts.append(
                    "straight-on 90-degree side-scroller 2D platformer seamless repeating terrain cross-section texture, flat even front lighting, continuous edge-to-edge pattern"
                )
            elif eff_tile_persp == "isometric":
                suffix_parts.append(
                    "strictly flat orthographic isometric seamless repeating ground surface texture, uniform diffuse overhead lighting, continuous edge-to-edge pattern"
                )
            else:
                suffix_parts.append(
                    "strictly flat 90-degree orthographic top-down seamless repeating ground surface texture, uniform diffuse overhead lighting, continuous edge-to-edge pattern"
                )
        if cat in _SCENE_CAMERA_CATEGORIES or is_portrait:
            cam_ovr = str(camera_override or "").strip()
            if cam_ovr:
                suffix_parts.append(cam_ovr)
            elif is_portrait:
                pass  # Portrait framing must not inherit full-body project camera notes
            elif cat == "world_tile":
                pass  # world_tile already enforces strict 90-degree flat orthographic projection above
            elif sg["camera_notes"]:
                suffix_parts.append(sg["camera_notes"])
            elif proj_persp in _PERSP_PROMPT_MAP and cat == "still":
                suffix_parts.append(_PERSP_PROMPT_MAP[proj_persp])
        if palette_phrases and cat not in ("world_tile", "vfx", "character_edit"):
            suffix_parts.append(f"unified color palette emphasizing {', '.join(palette_phrases[:4])}")

    neg_parts: list[str] = []
    if active:
        if sg["negative_guardrails"]:
            neg_parts.append(sg["negative_guardrails"])
        if cat in ("still", "item", "world_prop"):
            neg_parts.append(
                "pedestal, plinth, stone slab, stone base, platform, ground plane, floor tiles, stairs, pillars, ruins, scenery, landscape, sunbeam, light rays, background objects, diorama, cast shadow, vignette"
            )
        elif cat == "vfx":
            neg_parts.append(
                "sprite sheet, grid, collage, characters, pedestal, ground plane, scenery, landscape, border, UI frame"
            )
        elif cat == "ui_icon":
            neg_parts.append(
                "pedestal, scenery, landscape, background objects, collage, diorama, cast shadow, characters, person, human hand holding object, fighter silhouette"
            )
        if cat == "item":
            neg_parts.append(
                "characters, person, human hand holding object, fighter silhouette"
            )
        if cat == "world_tile":
            if eff_tile_persp == "side_scroller":
                neg_parts.append(
                    "top-down floor view, aerial map, horizon, sky, perspective vanishing point, characters, isolated object, vignette, border, frame"
                )
            else:
                neg_parts.append(
                    "walls, stairs, steps, pillars, columns, buildings, ruins, arches, towers, 3D objects, pedestal, horizon, sky, perspective vanishing point, isometric architecture, characters, isolated object, vignette, border, frame"
                )
        if sg["style_strength"] == "strict":
            neg_parts.append("clashing art style, off-palette neon colors, inconsistent lighting, photorealistic stock photo")
        if eff_scope == "human" and stripped_creature:
            neg_parts.append("animal tail, reptile scales, lizardman, dragon scales, monster claws, horns, creature anatomy")

    badge_bits: list[str] = []
    if sg["art_direction"]:
        short_ad = sg["art_direction"][:48] + ("..." if len(sg["art_direction"]) > 48 else "")
        badge_bits.append(short_ad)
    elif sg["shading_style"] != "auto":
        badge_bits.append(sg["shading_style"].replace("_", " "))
    if raw_palette:
        badge_bits.append(f"{len(raw_palette)} colors")
    if palette_lock_ops:
        badge_bits.append(f"lock {int(round(sg['palette_lock_strength'] * 100))}%")
    if style_lora:
        badge_bits.append(f"LoRA {sg['lora_name'][:18]}")
    if ref_paths:
        badge_bits.append(f"{len(ref_paths)} ref(s)")
    elif project.get("references") and sg["use_style_references"]:
        badge_bits.append(f"{len(project['references'])} pinned ref(s)")
    if sg["outline_px"] > 0:
        badge_bits.append(f"{sg['outline_px']}px {sg['outline_mode']} outline")

    return {
        "active": active,
        "project_id": project.get("id"),
        "project_name": project.get("name"),
        "asset_category": cat,
        "subject_scope": eff_scope,
        "perspective": world_persp,
        "project_perspective": proj_persp,
        "positive_prefix": ", ".join(p for p in prefix_parts if p),
        "positive_suffix": ", ".join(p for p in suffix_parts if p),
        "negative_append": ", ".join(p for p in neg_parts if p),
        "palette": raw_palette,
        "palette_phrases": palette_phrases,
        "outline_ops": outline_ops,
        "palette_lock_ops": palette_lock_ops,
        "style_lora": style_lora,
        "reference_paths": [str(p) for p in ref_paths],
        "style_strength": sg["style_strength"],
        "palette_lock_strength": sg["palette_lock_strength"],
        "summary_badge": " · ".join(badge_bits) if active else "",
    }


def _contains_ci(haystack: str, needle: str) -> bool:
    return bool(needle and needle.lower() in haystack.lower())


def inject_style_into_prompt(
    prompt: str,
    negative: str,
    directives: dict[str, Any] | None,
    *,
    using_style_refs: bool = False,
) -> tuple[str, str]:
    """Inject compiled project style directives idempotently into positive and negative prompts."""
    p = str(prompt or "").strip()
    n = str(negative or "").strip()
    if not isinstance(directives, dict) or not directives.get("active"):
        return p, n

    pieces: list[str] = []
    if using_style_refs:
        if p:
            pieces.append(p)
        style_xfer = (
            "Completely replace Image 1 with a brand-new subject "
            "(do NOT copy Image 1's subject, figure, or pose); "
            "transfer ONLY the rendering medium, shading steps, lighting, brushwork, and color palette of Image 1"
        )
        if not _contains_ci(p, "do NOT copy Image 1's subject"):
            pieces.append(style_xfer)
        pref = str(directives.get("positive_prefix") or "").strip()
        if pref and not _contains_ci(p, pref):
            pieces.append(pref)
    else:
        pref = str(directives.get("positive_prefix") or "").strip()
        if pref and not _contains_ci(p, pref):
            pieces.append(pref)
        if p:
            pieces.append(p)

    suff = str(directives.get("positive_suffix") or "").strip()
    if suff and not _contains_ci(p, suff):
        pieces.append(suff)

    out_p = ", ".join(x.rstrip(", ") for x in pieces if x.strip())

    neg_app = str(directives.get("negative_append") or "").strip()
    if neg_app and not _contains_ci(n, neg_app):
        out_n = f"{n}, {neg_app}" if n else neg_app
    else:
        out_n = n

    return out_p, out_n


_BAYER_4X4 = np.array(
    [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ],
    dtype=np.float32,
) / 16.0


def apply_palette_lock(
    im: Image.Image,
    palette_hex: list[str],
    strength: float,
    *,
    dither: bool = False,
) -> Image.Image:
    """Perceptually blend/snap visible pixels toward project palette while leaving alpha bit-exact."""
    rgba = im.convert("RGBA")
    s_val = round(max(0.0, min(1.0, float(strength or 0.0))), 4)
    clean_hex = [_safe_hex_color(c) for c in (palette_hex or []) if HEX_COLOR_RE.match(str(c or "").strip()[:7])]
    if s_val <= 0.0 or len(clean_hex) < 2:
        return rgba.copy()

    arr = np.asarray(rgba, dtype=np.uint8).copy()
    fg_mask = arr[:, :, 3] > 0
    if not fg_mask.any():
        return Image.fromarray(arr, "RGBA")

    pal_rgb = np.array([_hex_to_rgb(hx) for hx in clean_hex], dtype=np.float32)  # (P, 3)
    h, w, _ = arr.shape
    work_rgb = arr[:, :, :3].astype(np.float32)
    orig_fg = work_rgb[fg_mask].copy()

    if dither:
        bayer_tile = np.tile(_BAYER_4X4, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
        offset = (bayer_tile[fg_mask] - 0.5)[:, None] * 28.0
        lookup_fg = np.clip(orig_fg + offset, 0.0, 255.0)
    else:
        lookup_fg = orig_fg

    n_fg = lookup_fg.shape[0]
    chunk_sz = 65536
    if n_fg <= chunk_sz:
        diff = lookup_fg[:, None, :] - pal_rgb[None, :, :]
        dist2 = (
            2.0 * (diff[:, :, 0] ** 2)
            + 4.0 * (diff[:, :, 1] ** 2)
            + 3.0 * (diff[:, :, 2] ** 2)
        )
        nearest_idx = np.argmin(dist2, axis=1)
    else:
        nearest_idx = np.empty(n_fg, dtype=np.intp)
        pal_b = pal_rgb[None, :, :]
        for start in range(0, n_fg, chunk_sz):
            end = min(n_fg, start + chunk_sz)
            diff = lookup_fg[start:end, None, :] - pal_b
            dist2 = (
                2.0 * (diff[:, :, 0] ** 2)
                + 4.0 * (diff[:, :, 1] ** 2)
                + 3.0 * (diff[:, :, 2] ** 2)
            )
            nearest_idx[start:end] = np.argmin(dist2, axis=1)
    matched = pal_rgb[nearest_idx]
    blended = np.clip(np.rint((1.0 - s_val) * orig_fg + s_val * matched), 0.0, 255.0).astype(np.uint8)
    arr[fg_mask, :3] = blended
    return Image.fromarray(arr, "RGBA")


def _rgb_luma(rgb: tuple[int, int, int]) -> float:
    return (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0


def _rgb_sat(rgb: tuple[int, int, int]) -> float:
    _, s, _ = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
    return s


def _blend_hex(hex_a: str, hex_b: str, t: float) -> str:
    ra, ga, ba = _hex_to_rgb(hex_a)
    rb, gb, bb = _hex_to_rgb(hex_b)
    w = max(0.0, min(1.0, float(t)))
    r = int(round(ra * (1.0 - w) + rb * w))
    g = int(round(ga * (1.0 - w) + gb * w))
    b = int(round(ba * (1.0 - w) + bb * w))
    return f"#{r:02X}{g:02X}{b:02X}"


def apply_project_ui_defaults(
    project: dict[str, Any] | None,
    design_system_overrides: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Derive nested UI-kit palette/geometry tokens from a project palette while honoring explicit overrides."""
    overrides = dict(design_system_overrides) if isinstance(design_system_overrides, dict) else {}
    if not isinstance(project, dict):
        return overrides or None

    raw_pal = [_safe_hex_color(c) for c in (project.get("palette") or []) if HEX_COLOR_RE.match(str(c or "").strip()[:7])]
    sg = normalize_style_guide(project.get("style_guide"))
    if not sg.get("enabled", True) or len(raw_pal) < 2:
        return overrides or None

    by_luma = sorted(raw_pal, key=lambda hx: _rgb_luma(_hex_to_rgb(hx)))
    by_chroma = sorted(raw_pal, key=lambda hx: _rgb_sat(_hex_to_rgb(hx)), reverse=True)

    panel_bg = (
        by_luma[1]
        if (len(by_luma) >= 2 and _rgb_luma(_hex_to_rgb(by_luma[1])) <= 0.35)
        else _blend_hex(by_luma[0], "#2A3446", 0.14)
    )
    mid_border = (
        by_luma[2]
        if (len(by_luma) > 2 and _rgb_luma(_hex_to_rgb(by_luma[2])) <= 0.42)
        else _blend_hex(by_luma[0], "#3B4861", 0.24)
    )
    light_text = by_luma[-1] if _rgb_luma(_hex_to_rgb(by_luma[-1])) >= 0.72 else "#F4F6FA"
    if (
        ui_kit.wcag_contrast_ratio(light_text, panel_bg) < 4.5
        or ui_kit.wcag_contrast_ratio(light_text, mid_border) < 4.5
    ):
        best_text = max(
            ("#F8FAFC", "#0F141C"),
            key=lambda cand: min(
                ui_kit.wcag_contrast_ratio(cand, panel_bg),
                ui_kit.wcag_contrast_ratio(cand, mid_border),
            ),
        )
        if ui_kit.wcag_contrast_ratio(best_text, panel_bg) >= 4.5:
            light_text = best_text
        else:
            light_text = (
                "#F8FAFC"
                if ui_kit.wcag_contrast_ratio("#F8FAFC", panel_bg)
                >= ui_kit.wcag_contrast_ratio("#0F141C", panel_bg)
                else "#0F141C"
            )
    text_muted = "#CBD5E1" if ui_kit.wcag_contrast_ratio("#CBD5E1", panel_bg) >= 4.5 else light_text
    accent_main = by_chroma[0]
    accent_alt = by_chroma[1] if len(by_chroma) > 1 else by_luma[-1]
    accent_third = by_chroma[2] if len(by_chroma) > 2 else accent_alt

    derived_palette: dict[str, Any] = {
        "panel_bg_deep": by_luma[0],
        "panel_bg": panel_bg,
        "panel_sub_bg": mid_border,
        "border_dark": by_luma[0],
        "border_metal": mid_border,
        "accent_gold": accent_main,
        "accent_gold_bright": accent_alt,
        "text_primary": light_text,
        "text_muted": text_muted,
        "slot_selected_glow": accent_main,
        "vital_1": accent_main,
        "vital_2": accent_alt,
        "vital_3": accent_third,
    }
    derived: dict[str, Any] = {"palette": derived_palette}
    if sg.get("shading_style") == "pixel_clustered" or sg.get("line_style") == "pixel_outline":
        derived["geometry_style"] = "pixel_crisp"
    if sg.get("art_direction"):
        derived["icons"] = {"style": sg["art_direction"][:120]}

    merged = {**derived, **overrides}
    if isinstance(overrides.get("palette"), dict):
        merged["palette"] = {**derived_palette, **overrides["palette"]}
    if isinstance(overrides.get("icons"), dict) and "icons" in derived:
        merged["icons"] = {**derived["icons"], **overrides["icons"]}
    return merged


def apply_project_vfx_defaults(
    project: dict[str, Any] | None,
    primary_color: str | None,
    secondary_color: str | None,
    *,
    explicit_primary: bool = False,
    explicit_secondary: bool = False,
) -> tuple[str, str]:
    """Select cohesive VFX colors from the project's palette when not explicitly overridden."""
    p_def = str(primary_color or "#38BDF8").strip()
    s_def = str(secondary_color or "#FDE68A").strip()
    if not isinstance(project, dict):
        return p_def, s_def

    sg = normalize_style_guide(project.get("style_guide"))
    if not sg.get("enabled", True):
        return p_def, s_def

    raw_pal = [_safe_hex_color(c) for c in (project.get("palette") or []) if HEX_COLOR_RE.match(str(c or "").strip()[:7])]
    if not raw_pal:
        return p_def, s_def

    # Rank vibrant colors first for VFX energy readability
    ranked = sorted(
        raw_pal,
        key=lambda hx: (_rgb_sat(_hex_to_rgb(hx)) * 0.7 + _rgb_luma(_hex_to_rgb(hx)) * 0.3),
        reverse=True,
    )
    chosen_p = p_def if explicit_primary else ranked[0]
    if explicit_secondary:
        chosen_s = s_def
    else:
        chosen_s = ranked[1] if len(ranked) > 1 else ranked[0]
    return chosen_p, chosen_s


def _extract_dominant_palette_rgb(paths: list[Path], k: int = 5) -> list[tuple[int, int, int]]:
    samples: list[np.ndarray] = []
    for p in paths[:4]:
        try:
            with Image.open(p) as im:
                rgba = im.convert("RGBA").resize((96, 96), Image.Resampling.BILINEAR)
                arr = np.asarray(rgba, dtype=np.uint8)
                fg = arr[arr[:, :, 3] > 40][:, :3]
                if len(fg) < 24:
                    fg = arr.reshape(-1, 4)[:, :3]
                samples.append(fg)
        except Exception:
            continue
    if not samples:
        return []
    merged = np.concatenate(samples, axis=0)
    # Use PIL median-cut quantizer over a synthetic strip to extract representative clusters fast
    side = max(4, int(np.ceil(np.sqrt(len(merged)))))
    pad_n = side * side - len(merged)
    if pad_n > 0:
        merged = np.concatenate([merged, np.repeat(merged[:1], pad_n, axis=0)], axis=0)
    strip = Image.fromarray(merged[: side * side].reshape(side, side, 3), "RGB")
    q = strip.quantize(colors=max(2, min(8, k)), method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette() or []
    out: list[tuple[int, int, int]] = []
    for i in range(0, min(len(pal), k * 3), 3):
        out.append((int(pal[i]), int(pal[i + 1]), int(pal[i + 2])))
    return out


def _sample_asset_metrics(img_path: Path, target_rgbs: list[tuple[int, int, int]]) -> dict[str, Any] | None:
    try:
        with Image.open(img_path) as im:
            rgba = im.convert("RGBA").resize((96, 96), Image.Resampling.BILINEAR)
            arr = np.asarray(rgba, dtype=np.float32)
    except Exception:
        return None

    alpha = arr[:, :, 3]
    fg_mask = alpha > 32.0
    if int(fg_mask.sum()) < 24:
        rgb = arr[:, :, :3].reshape(-1, 3)
    else:
        rgb = arr[fg_mask][:, :3]

    luma = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]) / 255.0
    maxc = rgb.max(axis=1)
    minc = rgb.min(axis=1)
    sat = np.where(maxc > 1e-3, (maxc - minc) / np.maximum(1.0, maxc), 0.0)

    if target_rgbs:
        rgb_lab = ui_kit._rgb01_to_oklab_arr(np.clip(rgb / 255.0, 0.0, 1.0))  # (N, 3)
        t_arr = np.asarray(target_rgbs, dtype=np.float32)  # (K, 3)
        t_lab = ui_kit._rgb01_to_oklab_arr(np.clip(t_arr / 255.0, 0.0, 1.0))  # (K, 3)
        dists = np.linalg.norm(rgb_lab[:, None, :] - t_lab[None, :, :], axis=2) * 100.0  # (N, K) OKLab dE
        min_dists = dists.min(axis=1)
        palette_distance = float(min_dists.mean())
    else:
        palette_distance = 0.0

    return {
        "palette_distance": round(palette_distance, 2),
        "mean_luma": round(float(luma.mean()), 3),
        "mean_saturation": round(float(sat.mean()), 3),
        "outline_edge_ratio": _estimate_outline_edge_ratio(arr),
        "subject_height_ratio": _estimate_subject_height_ratio(arr),
    }


def _estimate_outline_edge_ratio(arr: np.ndarray) -> float | None:
    fg = arr[:, :, 3] > 32.0
    fg_n = int(fg.sum())
    if fg_n < 48 or int((~fg).sum()) < 48:
        return None
    # 1px outer ring inside silhouette
    inner = np.pad(fg[1:-1, 1:-1], 1, constant_values=False) & np.roll(fg, 1, axis=0) & np.roll(fg, -1, axis=0) & np.roll(fg, 1, axis=1) & np.roll(fg, -1, axis=1)
    rim = fg & ~inner
    if not rim.any():
        return None
    rgb = arr[rim][:, :3]
    rim_luma = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]) / 255.0
    return round(float(np.mean(rim_luma < 0.24)), 3)


def _estimate_subject_height_ratio(arr: np.ndarray) -> float | None:
    fg = arr[:, :, 3] > 32.0
    if int(fg.sum()) < 48 or float(np.mean(~fg)) < 0.08:
        return None
    ys = np.where(fg)[0]
    if len(ys) == 0:
        return None
    return round((int(ys.max()) - int(ys.min()) + 1) / float(arr.shape[0]), 3)


def _load_job_review_states(jdir: Path) -> dict[str, str]:
    rfile = jdir / "review.json"
    if not rfile.is_file():
        return {}
    try:
        raw = json.loads(rfile.read_text(encoding="utf-8"))
        assets = raw.get("assets") if isinstance(raw, dict) else None
        if not isinstance(assets, dict):
            return {}
        return {
            str(k): str((v or {}).get("state") or "pending").strip().lower()
            for k, v in assets.items()
            if isinstance(v, dict)
        }
    except Exception:
        return {}


_STILL_CUTOUT_STEM_RE = re.compile(r"^(.+?)_(concept|style|variant|fast|import)_(nvfp4|q4|q6|src|auto)_s(-?\d+)_(rgba|pixel\d+)_(\d+)$")


def _job_file_review_state(review_map: dict[str, str], filename: str, *, is_anim: bool = False) -> str:
    if not review_map:
        return "pending"
    if filename in review_map:
        return review_map[filename]
    stem = Path(filename).stem
    if is_anim:
        base_nm = re.sub(r"_sheet(?:_raw)?$", "", stem)
        return review_map.get(f"anim:{base_nm}", review_map.get(base_nm, "pending"))
    m = _STILL_CUTOUT_STEM_RE.match(stem)
    base_nm = m.group(1) if m else stem
    return review_map.get(f"still:{base_nm}", review_map.get(base_nm, "pending"))


def analyze_project_consistency(
    project: dict[str, Any],
    roots: dict[str, Path],
    *,
    approved_only: bool = False,
) -> dict[str, Any]:
    """Measure cross-category visual/palette alignment across all assets linked to a project."""
    if not isinstance(project, dict):
        raise ValueError("Project record is required")

    sampled_entries: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    def _add_asset(asset_id: str, category: str, label: str, p: Path, *, rev_state: str = "pending") -> None:
        rs = str(rev_state or "pending").strip().lower()
        if rs == "rejected":
            return
        if approved_only and rs != "approved":
            return
        if not p.is_file():
            return
        rp = str(p.resolve()).lower()
        if rp in seen_paths:
            return
        seen_paths.add(rp)
        sampled_entries.append({
            "asset_id": asset_id,
            "category": category,
            "label": label,
            "path": p,
        })

    # 1. Linked batch jobs (stills & animations)
    jobs_root = roots.get("jobs_root")
    if jobs_root:
        for jid in (project.get("linked_jobs") or []):
            safe_jid = _validate_safe_part(jid)
            if not safe_jid:
                continue
            jdir = (jobs_root / safe_jid).resolve()
            if not jdir.is_dir():
                continue
            rev_map = _load_job_review_states(jdir)
            cutouts = sorted(
                [p for p in jdir.glob("*_rgba_*.png") if not p.name.startswith("_")],
                key=lambda x: x.name,
            )
            if not cutouts:
                cutouts = sorted(
                    [p for p in jdir.glob("*_pixel*_*.png") if not p.name.startswith("_")],
                    key=lambda x: x.name,
                )
            for p in cutouts[:8]:
                st = _job_file_review_state(rev_map, p.name, is_anim=False)
                _add_asset(f"{safe_jid}/{p.name}", "still", f"{safe_jid} / {p.stem}", p, rev_state=st)
            anim_sheets = sorted(
                [p for p in jdir.glob("*_sheet*.png") if not p.name.startswith("_") and not p.name.endswith("_raw.png")],
                key=lambda x: x.name,
            )
            for p in anim_sheets[:4]:
                st = _job_file_review_state(rev_map, p.name, is_anim=True)
                _add_asset(f"{safe_jid}/{p.name}", "animation", f"{safe_jid} / {p.stem} (Anim)", p, rev_state=st)

    # 2. Linked directional characters
    dir_root = roots.get("dir_kits_root")
    if dir_root:
        for kid in (project.get("linked_directional_kits") or []):
            safe_kid = _validate_safe_part(kid)
            if not safe_kid:
                continue
            dk = directional_character.get_directional_kit(dir_root, safe_kid)
            if not dk:
                continue
            dk_rev = str(dk.get("review_state") or "pending")
            for d in (dk.get("directions") or [])[:4]:
                if d.get("file"):
                    d_rev = str(d.get("review_state") or dk_rev)
                    _add_asset(
                        f"dir:{safe_kid}:{d['direction']}",
                        "directional",
                        f"{dk['name']} ({d['direction']})",
                        dir_root / safe_kid / d["file"],
                        rev_state=d_rev,
                    )

    # 3. Linked world kits
    worlds_root = roots.get("worlds_root")
    if worlds_root:
        for kid in (project.get("linked_world_kits") or []):
            safe_kid = _validate_safe_part(kid)
            if not safe_kid:
                continue
            wk = world_kit.get_world_kit(worlds_root, safe_kid)
            if not wk:
                continue
            wk_rev = str(wk.get("review_state") or "pending")
            for comp in (wk.get("components") or []):
                if comp.get("id") in ("tile_primary", "tile_secondary") or comp.get("kind") == "prop":
                    if comp.get("file"):
                        c_rev = str(comp.get("review_state") or wk_rev)
                        _add_asset(
                            f"world:{safe_kid}:{comp['id']}",
                            f"world_{comp.get('kind', 'prop')}",
                            f"{wk['name']} / {comp['name']}",
                            worlds_root / safe_kid / comp["file"],
                            rev_state=c_rev,
                        )

    # 4. Linked UI kits
    ui_root = roots.get("ui_kits_root")
    if ui_root:
        for kid in (project.get("linked_ui_kits") or []):
            safe_kid = _validate_safe_part(kid)
            if not safe_kid:
                continue
            uk = ui_kit.get_ui_kit(ui_root, safe_kid)
            if not uk:
                continue
            uk_rev = str(uk.get("review_state") or "pending")
            for comp in (uk.get("components") or [])[:4]:
                if comp.get("file"):
                    c_rev = str(comp.get("review_state") or uk_rev)
                    _add_asset(
                        f"ui:{safe_kid}:{comp['id']}",
                        f"ui_{comp.get('kind', 'panel')}",
                        f"{uk['name']} / {comp['name']}",
                        ui_root / safe_kid / comp["file"],
                        rev_state=c_rev,
                    )

    # 5. Linked VFX kits
    vfx_root = roots.get("vfx_root")
    if vfx_root:
        for kid in (project.get("linked_vfx_kits") or []):
            safe_kid = _validate_safe_part(kid)
            if not safe_kid:
                continue
            vk = vfx_kit.get_vfx_kit(vfx_root, safe_kid)
            if not vk:
                continue
            vk_rev = str(vk.get("review_state") or "pending")
            ff = vk.get("frame_files") or []
            rel = ff[len(ff) // 2] if ff else vk.get("sheet_file")
            if rel:
                _add_asset(f"vfx:{safe_kid}", "vfx", f"{vk['name']} (VFX)", vfx_root / safe_kid / rel, rev_state=vk_rev)

    # 5b. Linked modular characters
    mod_root = roots.get("mod_chars_root")
    if mod_root:
        for cid in (project.get("linked_modular_characters") or []):
            safe_cid = _validate_safe_part(cid)
            if not safe_cid:
                continue
            cs_p = mod_root / safe_cid / "contact_sheet.png"
            if cs_p.is_file():
                _add_asset(f"mod:{safe_cid}", "modular_character", f"{safe_cid} (Modular Rig)", cs_p)

    raw_palette = [_safe_hex_color(c) for c in (project.get("palette") or []) if HEX_COLOR_RE.match(str(c or "").strip()[:7])]
    target_rgbs = [_hex_to_rgb(c) for c in raw_palette]
    ref_paths = resolve_project_reference_paths(project, roots)
    if not target_rgbs and ref_paths:
        target_rgbs = _extract_dominant_palette_rgb(ref_paths, k=5)
    if not target_rgbs and sampled_entries:
        target_rgbs = _extract_dominant_palette_rgb([e["path"] for e in sampled_entries[:4]], k=5)

    target_palette_hex = [f"#{r:02X}{g:02X}{b:02X}" for (r, g, b) in target_rgbs]

    raw_metrics: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for entry in sampled_entries:
        m = _sample_asset_metrics(entry["path"], target_rgbs)
        if m is not None:
            raw_metrics.append((entry, m))

    if not raw_metrics:
        return {
            "ok": True,
            "project_id": project.get("id"),
            "project_name": project.get("name"),
            "asset_count": 0,
            "categories_covered": [],
            "consistency_score": 100,
            "grade": "A",
            "target_palette": target_palette_hex,
            "outline_spread": 0.0,
            "height_spread": 0.0,
            "assets": [],
            "flagged_count": 0,
            "recommendations": ["Generate or link assets to this project, set a palette or reference image, and rerun consistency audit."],
        }

    med_luma = float(np.median([m["mean_luma"] for _, m in raw_metrics]))
    med_sat = float(np.median([m["mean_saturation"] for _, m in raw_metrics]))
    _OUTLINE_COMPARE_CATS = ("still", "animation", "directional", "world_prop", "modular_character")
    outline_vals = [
        float(m["outline_edge_ratio"])
        for e, m in raw_metrics
        if m.get("outline_edge_ratio") is not None and e["category"] in _OUTLINE_COMPARE_CATS
    ]
    outline_spread = round(max(outline_vals) - min(outline_vals), 3) if len(outline_vals) >= 2 else 0.0
    med_outline = float(np.median(outline_vals)) if outline_vals else 0.0
    height_vals = [
        float(m["subject_height_ratio"])
        for e, m in raw_metrics
        if m.get("subject_height_ratio") is not None and e["category"] in ("still", "directional", "world_prop")
    ]
    height_spread = round(max(height_vals) - min(height_vals), 3) if len(height_vals) >= 2 else 0.0
    med_height = float(np.median(height_vals)) if height_vals else 0.0

    assets_report: list[dict[str, Any]] = []
    scores: list[float] = []
    flagged = 0
    for entry, m in raw_metrics:
        flags: list[str] = []
        penalty = 0.0
        dist = float(m["palette_distance"])
        if target_rgbs and dist > 22.0:
            flags.append("palette_drift")
        if target_rgbs and dist > 12.0:
            penalty += min(55.0, (dist - 12.0) * 1.45)

        luma_delta = abs(float(m["mean_luma"]) - med_luma)
        if luma_delta > 0.28 and entry["category"] not in ("vfx",):
            flags.append("value_outlier")
            penalty += min(20.0, (luma_delta - 0.28) * 60.0)

        sat_delta = abs(float(m["mean_saturation"]) - med_sat)
        if sat_delta > 0.30 and entry["category"] not in ("vfx",):
            flags.append("saturation_outlier")
            penalty += min(20.0, (sat_delta - 0.30) * 60.0)

        if outline_spread > 0.48 and m.get("outline_edge_ratio") is not None and entry["category"] in _OUTLINE_COMPARE_CATS:
            if abs(float(m["outline_edge_ratio"]) - med_outline) > 0.26:
                flags.append("outline_style_mismatch")
                penalty += 15.0

        if height_spread > 0.38 and m.get("subject_height_ratio") is not None and entry["category"] in ("still", "directional", "world_prop"):
            if abs(float(m["subject_height_ratio"]) - med_height) > 0.22:
                flags.append("scale_proportion_mismatch")
                penalty += 15.0

        sc = max(0, min(100, int(round(100.0 - penalty))))
        scores.append(float(sc))
        if flags:
            flagged += 1
        assets_report.append({
            "asset_id": entry["asset_id"],
            "category": entry["category"],
            "label": entry["label"],
            "score": sc,
            "flags": flags,
            **m,
        })

    avg_score = int(round(sum(scores) / len(scores)))
    grade = "A" if avg_score >= 85 else ("B" if avg_score >= 70 else ("C" if avg_score >= 55 else "D"))
    cats = sorted({a["category"] for a in assets_report})
    recs: list[str] = []
    sg = normalize_style_guide(project.get("style_guide"))
    if not raw_palette:
        recs.append("Add 4-6 hex swatches to project palette for tighter multi-category color cohesion.")
    if not sg.get("art_direction"):
        recs.append("Set an Art Direction string in the project Style Bible so all generators share medium and rendering instructions.")
    drifted = [a["label"] for a in assets_report if "palette_drift" in a["flags"]]
    if drifted:
        recs.append(f"Review off-palette asset(s): {', '.join(drifted[:4])} (refine hue/palette or regenerate with Style Bible refs).")
    if outline_spread > 0.48:
        recs.append(f"Outline style spread ({outline_spread}) exceeds threshold; unify sprite outline passes via Project Style Bible.")
    if height_spread > 0.38:
        recs.append(f"Subject vertical framing spread ({height_spread}) suggests scale inconsistency across sprites/props.")
    if not recs:
        recs.append("Linked assets show cohesive palette and value alignment across inspected categories.")

    return {
        "ok": True,
        "project_id": project.get("id"),
        "project_name": project.get("name"),
        "asset_count": len(assets_report),
        "categories_covered": cats,
        "consistency_score": avg_score,
        "grade": grade,
        "target_palette": target_palette_hex,
        "median_luma": round(med_luma, 3),
        "median_saturation": round(med_sat, 3),
        "outline_spread": outline_spread,
        "height_spread": height_spread,
        "flagged_count": flagged,
        "assets": assets_report,
        "recommendations": recs,
    }
