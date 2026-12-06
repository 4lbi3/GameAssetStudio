"""General-purpose UI-kit generation core (presets, design system, 9-slice synthesis, QA, versioning)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$")
VALID_REVIEW_STATES = {"pending", "approved", "rejected"}
VALID_RECOMMEND_STATES = {"approve", "reject", "needs_review"}
ALLOWED_GEOMETRY_STYLES = {"ornate_bevel", "tactical_chamfer", "soft_rounded", "flat_minimal", "pixel_crisp"}
ALLOWED_SCREEN_LAYOUTS = {"inventory", "hud", "dialogue", "main_menu"}
RESERVED_PRESET_IDS = {"custom"}

_PALETTE_ALIASES = {
    "health": "vital_1",
    "stamina": "vital_2",
    "mana": "vital_3",
}

BASE_BLANK_DESIGN_SYSTEM: dict[str, Any] = {
    "preset": "custom",
    "geometry_style": "soft_rounded",
    "palette": {
        "panel_bg": "#181F2A",
        "panel_bg_deep": "#0F141C",
        "panel_sub_bg": "#212B3A",
        "border_dark": "#101620",
        "border_metal": "#46566E",
        "accent_gold": "#52A5E0",
        "accent_gold_bright": "#98D4FF",
        "text_primary": "#EEF3FA",
        "text_muted": "#9AA8BC",
        "vital_1": "#D94E5D",
        "vital_2": "#3EB478",
        "vital_3": "#4792EB",
        "slot_selected_glow": "#98D4FF",
    },
    "textures": {
        "surface_finish": "clean matte game UI panel surface",
        "icon_profile": "custom_ui_icon.json",
        "grain_strength": 0.10,
    },
    "buttons": {
        "height": 42,
        "states": ["normal", "hover", "pressed", "focus", "disabled"],
        "font_size": 14,
    },
    "icons": {
        "size": 128,
        "slot_padding": 10,
        "style": "clean 2D game UI item icon",
    },
    "spacing": {
        "window_pad": 18,
        "panel_pad": 12,
        "slot_gap": 10,
        "section_gap": 12,
    },
    "nine_slice_margins": {
        "panel_window": [32, 32, 32, 32],
        "panel_sub": [22, 22, 22, 22],
        "panel_tooltip": [22, 22, 22, 22],
        "frame_header": [24, 12, 24, 12],
        "separator_ornate": [28, 4, 28, 4],
        "slot_empty": [14, 14, 14, 14],
        "slot_normal": [14, 14, 14, 14],
        "slot_selected": [14, 14, 14, 14],
        "button_normal": [18, 12, 18, 12],
        "button_hover": [18, 12, 18, 12],
        "button_pressed": [18, 12, 18, 12],
        "button_focus": [18, 12, 18, 12],
        "button_disabled": [18, 12, 18, 12],
        "tab_normal": [16, 12, 16, 10],
        "tab_selected": [16, 12, 16, 10],
        "tab_hover": [16, 12, 16, 10],
        "bar_frame": [12, 10, 12, 10],
        "bar_fill_health": [8, 6, 8, 6],
        "bar_fill_stamina": [8, 6, 8, 6],
        "bar_fill_mana": [8, 6, 8, 6],
    },
    "typography": {
        "heading_font_names": ["Segoe UI", "Inter", "Noto Sans", "Liberation Sans", "DejaVu Sans"],
        "body_font_names": ["Segoe UI", "Inter", "Noto Sans", "Liberation Sans", "DejaVu Sans"],
        "title_size": 20,
        "heading_size": 16,
        "body_size": 14,
        "caption_size": 12,
    },
    "scale": 1.0,
}

BASE_BLANK_UI_COPY: dict[str, Any] = {
    "window_title": "GAME INTERFACE",
    "currency_text": "1,250 Credits",
    "vitals_heading": "Status Meters",
    "hint_text": "Select an item or control with mouse, keyboard, or controller.",
    "empty_slot_title": "Empty Slot",
    "empty_slot_subtitle": "Available",
    "empty_slot_stats": "No active modifiers.",
    "empty_slot_lore": "Assign custom icons or populate items in-engine.",
    "tabs": [
      {"title": "All Items", "categories": []},
      {"title": "Category A", "categories": ["primary", "weapons", "tools", "baked"]},
      {"title": "Category B", "categories": ["secondary", "consumables", "utility", "ingredients"]}
    ],
    "vitals": [
      {"key": "vital_1", "label": "Primary", "current": 420, "max": 500, "variation": "HealthBar"},
      {"key": "vital_2", "label": "Secondary", "current": 180, "max": 220, "variation": "StaminaBar"},
      {"key": "vital_3", "label": "Tertiary", "current": 310, "max": 360, "variation": "ManaBar"}
    ],
    "actions": ["Select", "Activate", "Inspect", "Remove", "Locked"],
    "dialogue_speaker": "Guide NPC",
    "dialogue_text": "Welcome! Everything in this dialogue box uses your custom theme, nine-slice frames, and button states.",
    "dialogue_choices": ["Continue", "Ask Details", "Open Menu", "Unavailable"],
    "menu_subtitle": "Custom Game Edition",
    "menu_items": ["New Game", "Continue", "Settings", "Credits", "Locked Mode"],
}

STRUCTURAL_SPEC: list[dict[str, Any]] = [
    {"id": "panel_window", "name": "Main Window Frame", "group": "panels", "rel": "assets/panels/panel_window.png", "size": [256, 256], "margin_key": "panel_window"},
    {"id": "panel_sub", "name": "Sub-Section Frame", "group": "panels", "rel": "assets/panels/panel_sub.png", "size": [192, 192], "margin_key": "panel_sub"},
    {"id": "panel_tooltip", "name": "Details / Tooltip Frame", "group": "panels", "rel": "assets/panels/panel_tooltip.png", "size": [192, 192], "margin_key": "panel_tooltip"},
    {"id": "frame_header", "name": "Header Banner", "group": "panels", "rel": "assets/panels/frame_header.png", "size": [256, 56], "margin_key": "frame_header"},
    {"id": "separator_ornate", "name": "Section Divider", "group": "panels", "rel": "assets/panels/separator_ornate.png", "size": [256, 20], "margin_key": "separator_ornate"},
    {"id": "slot_empty", "name": "Grid Slot (Empty)", "group": "slots", "rel": "assets/slots/slot_empty.png", "size": [96, 96], "margin_key": "slot_empty"},
    {"id": "slot_normal", "name": "Grid Slot (Normal)", "group": "slots", "rel": "assets/slots/slot_normal.png", "size": [96, 96], "margin_key": "slot_normal"},
    {"id": "slot_selected", "name": "Grid Slot (Selected)", "group": "slots", "rel": "assets/slots/slot_selected.png", "size": [96, 96], "margin_key": "slot_selected"},
    {"id": "button_normal", "name": "Button (Normal)", "group": "buttons", "rel": "assets/buttons/button_normal.png", "size": [192, 64], "margin_key": "button_normal", "state": "normal"},
    {"id": "button_hover", "name": "Button (Hover)", "group": "buttons", "rel": "assets/buttons/button_hover.png", "size": [192, 64], "margin_key": "button_hover", "state": "hover"},
    {"id": "button_pressed", "name": "Button (Pressed)", "group": "buttons", "rel": "assets/buttons/button_pressed.png", "size": [192, 64], "margin_key": "button_pressed", "state": "pressed"},
    {"id": "button_focus", "name": "Button (Focus Ring)", "group": "buttons", "rel": "assets/buttons/button_focus.png", "size": [192, 64], "margin_key": "button_focus", "state": "focus"},
    {"id": "button_disabled", "name": "Button (Disabled)", "group": "buttons", "rel": "assets/buttons/button_disabled.png", "size": [192, 64], "margin_key": "button_disabled", "state": "disabled"},
    {"id": "tab_normal", "name": "Tab (Inactive)", "group": "tabs", "rel": "assets/tabs/tab_normal.png", "size": [160, 48], "margin_key": "tab_normal"},
    {"id": "tab_selected", "name": "Tab (Selected)", "group": "tabs", "rel": "assets/tabs/tab_selected.png", "size": [160, 48], "margin_key": "tab_selected"},
    {"id": "tab_hover", "name": "Tab (Hover)", "group": "tabs", "rel": "assets/tabs/tab_hover.png", "size": [160, 48], "margin_key": "tab_hover"},
    {"id": "selection_indicator", "name": "Selection Crest / Emblem", "group": "tabs", "rel": "assets/tabs/selection_indicator.png", "size": [32, 32], "margin_key": None},
    {"id": "bar_frame", "name": "Meter Bar Frame", "group": "bars", "rel": "assets/bars/bar_frame.png", "size": [256, 36], "margin_key": "bar_frame"},
    {"id": "bar_fill_health", "name": "Primary Vital Fill", "group": "bars", "rel": "assets/bars/bar_fill_health.png", "size": [256, 36], "margin_key": "bar_fill_health"},
    {"id": "bar_fill_stamina", "name": "Secondary Vital Fill", "group": "bars", "rel": "assets/bars/bar_fill_stamina.png", "size": [256, 36], "margin_key": "bar_fill_stamina"},
    {"id": "bar_fill_mana", "name": "Tertiary Vital Fill", "group": "bars", "rel": "assets/bars/bar_fill_mana.png", "size": [256, 36], "margin_key": "bar_fill_mana"},
]


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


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


def sanitize_kit_slug(name: str, fallback: str = "ui_kit") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return (cleaned[:56] if cleaned else fallback)


def safe_kit_dir(kits_root: Path, kit_id: str) -> Path:
    kid = validate_safe_id(kit_id, "kit_id")
    root = kits_root.resolve()
    target = (root / kid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid kit directory path")
    return target


def safe_kit_asset_path(kits_root: Path, kit_id: str, relpath: str) -> Path:
    kdir = safe_kit_dir(kits_root, kit_id)
    cleaned = str(relpath or "").replace("\\", "/").lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid asset path: {relpath!r}")
    target = (kdir / cleaned).resolve()
    target.relative_to(kdir)
    return target


def hex_to_rgba(hex_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    s = str(hex_str or "").strip()
    if not HEX_COLOR_RE.match(s):
        raise ValueError(f"Invalid hex color: {hex_str!r}")
    r = int(s[1:3], 16)
    g = int(s[3:5], 16)
    b = int(s[5:7], 16)
    a = int(s[7:9], 16) if len(s) == 9 else alpha
    return (r, g, b, a)


# --- Data-Driven Preset Loading, Custom Blank Starters & Brief Synthesis ---

def blank_custom_preset() -> dict[str, Any]:
    """Return a clean zero-lock-in blank starting template for arbitrary genres."""
    return {
        "id": "custom",
        "name": "Custom (From Scratch)",
        "badge": "Blank",
        "available": True,
        "builtin": False,
        "is_custom": False,
        "default_layout": "inventory",
        "description": "Zero genre lock-in. Pick any frame primitive, palette, surface material, screen layout, and 0-N custom icons.",
        "surface_texture_prompt": "",
        "default_design_system": copy.deepcopy(BASE_BLANK_DESIGN_SYSTEM),
        "ui_copy": copy.deepcopy(BASE_BLANK_UI_COPY),
        "default_icons": [],
    }


def _scan_presets_folder(folder: Path, *, is_custom: bool) -> list[dict[str, Any]]:
    if not folder or not folder.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for pfile in sorted(folder.glob("*.json"), key=lambda p: p.name):
        try:
            raw = json.loads(pfile.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        pid = str(raw.get("id") or pfile.stem)
        if pid in RESERVED_PRESET_IDS:
            continue
        entry = copy.deepcopy(raw)
        entry["id"] = pid
        entry["file"] = pfile.name
        entry["icon_count"] = len(raw.get("default_icons") or [])
        entry["is_custom"] = is_custom
        if is_custom:
            entry["builtin"] = False
            entry["available"] = True
            entry.setdefault("badge", "Custom")
        items.append(entry)
    return items


def list_presets(presets_dir: Path, custom_presets_dir: Path | None = None) -> list[dict[str, Any]]:
    """Discover built-in starter templates plus user-saved reusable custom presets."""
    out = _scan_presets_folder(presets_dir, is_custom=False)
    seen_ids = {item["id"] for item in out}
    if custom_presets_dir is not None:
        for item in _scan_presets_folder(custom_presets_dir, is_custom=True):
            if item["id"] not in seen_ids:
                out.append(item)
                seen_ids.add(item["id"])
    out.sort(
        key=lambda item: (
            not bool(item.get("available", False)),
            bool(item.get("is_custom", False)),
            str(item.get("name") or item["id"]),
        )
    )
    return out


def load_preset(
    presets_dir: Path,
    preset_id: str,
    custom_presets_dir: Path | None = None,
) -> dict[str, Any]:
    """Load an active built-in starter, saved custom preset, or the blank 'custom' template."""
    raw_pid = str(preset_id or "").strip()
    if not raw_pid or raw_pid == "custom":
        return blank_custom_preset()

    pid = validate_safe_id(raw_pid, "preset")
    candidates: list[tuple[Path, bool]] = []
    if custom_presets_dir is not None:
        cp = (custom_presets_dir / f"{pid}.json").resolve()
        cp.relative_to(custom_presets_dir.resolve())
        candidates.append((cp, True))
    bp = (presets_dir / f"{pid}.json").resolve()
    bp.relative_to(presets_dir.resolve())
    candidates.append((bp, False))

    for pfile, is_custom in candidates:
        if not pfile.is_file():
            continue
        raw = json.loads(pfile.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Corrupt UI preset JSON: {pfile.name}")
        if not bool(raw.get("available", True if is_custom else False)):
            raise ValueError(f"Preset {raw.get('name', pid)!r} is marked {raw.get('badge', 'Coming Soon')} and is not active yet.")
        raw["id"] = str(raw.get("id") or pid)
        raw["is_custom"] = is_custom
        if is_custom:
            raw["builtin"] = False
            raw["available"] = True
            raw.setdefault("badge", "Custom")
        return raw

    raise ValueError(f"Unknown UI kit preset: {preset_id!r}")


def _normalize_icons_spec(icons: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if icons is None:
        return []
    if not isinstance(icons, list):
        raise ValueError("icons must be a list of objects")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, raw_ic in enumerate(icons):
        if not isinstance(raw_ic, dict):
            raise ValueError(f"Invalid icon entry at index {idx}")
        raw_id = str(raw_ic.get("id") or "").strip()
        if not raw_id:
            raw_id = f"icon_{sanitize_kit_slug(str(raw_ic.get('name') or f'item_{idx + 1}'), f'item_{idx + 1}')}"
        cid = validate_safe_id(raw_id, "icon.id")
        if cid in seen:
            raise ValueError(f"Duplicate icon id: {cid!r}")
        seen.add(cid)
        normalized.append({
            "id": cid,
            "name": str(raw_ic.get("name") or cid).strip(),
            "category": str(raw_ic.get("category") or "general").strip().lower(),
            "rarity": str(raw_ic.get("rarity") or "Common").strip(),
            "count": max(1, int(raw_ic.get("count") or 1)),
            "fallback_shape": str(raw_ic.get("fallback_shape") or "emblem").strip().lower(),
            "stats": str(raw_ic.get("stats") or "").strip(),
            "lore": str(raw_ic.get("lore") or "").strip(),
            "prompt": str(raw_ic.get("prompt") or raw_ic.get("name") or cid).strip(),
        })
    return normalized


def save_custom_preset(
    custom_presets_dir: Path,
    *,
    name: str,
    preset_id: str | None = None,
    description: str = "",
    design_system: dict[str, Any] | None = None,
    ui_copy: dict[str, Any] | None = None,
    default_icons: list[dict[str, Any]] | None = None,
    surface_texture_prompt: str = "",
    default_layout: str = "inventory",
) -> dict[str, Any]:
    """Save a user-created reusable preset template under custom_presets_dir."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Preset name is required")
    layout = str(default_layout or "inventory").strip().lower()
    if layout not in ALLOWED_SCREEN_LAYOUTS:
        raise ValueError(f"Unsupported default_layout: {layout!r}; allowed: {sorted(ALLOWED_SCREEN_LAYOUTS)}")

    if preset_id is not None and str(preset_id).strip():
        pid = validate_safe_id(str(preset_id).strip(), "preset_id")
    else:
        pid = sanitize_kit_slug(clean_name, "custom_preset")
    if pid in RESERVED_PRESET_IDS:
        pid = f"{pid}_template"

    custom_presets_dir.mkdir(parents=True, exist_ok=True)
    pfile = (custom_presets_dir / f"{pid}.json").resolve()
    pfile.relative_to(custom_presets_dir.resolve())

    ds = normalize_design_system(BASE_BLANK_DESIGN_SYSTEM, design_system)
    ds["preset"] = pid
    copy_cfg = _normalize_ui_copy(BASE_BLANK_UI_COPY, ui_copy)
    icons_norm = _normalize_icons_spec(default_icons)

    payload: dict[str, Any] = {
        "id": pid,
        "name": clean_name,
        "badge": "Custom",
        "available": True,
        "builtin": False,
        "is_custom": True,
        "default_layout": layout,
        "description": str(description or f"Saved custom template: {clean_name}").strip(),
        "surface_texture_prompt": str(surface_texture_prompt or "").strip(),
        "default_design_system": ds,
        "ui_copy": copy_cfg,
        "default_icons": icons_norm,
        "updated_at": _now_iso(),
    }
    _write_json_atomic(pfile, payload)
    payload["file"] = pfile.name
    payload["icon_count"] = len(icons_norm)
    return payload


def delete_custom_preset(custom_presets_dir: Path, preset_id: str) -> bool:
    """Delete a user-saved custom preset JSON file without affecting existing generated kits."""
    pid = validate_safe_id(preset_id, "preset_id")
    if pid in RESERVED_PRESET_IDS:
        raise ValueError("Cannot delete reserved built-in custom placeholder")
    pfile = (custom_presets_dir / f"{pid}.json").resolve()
    pfile.relative_to(custom_presets_dir.resolve())
    if not pfile.is_file():
        return False
    pfile.unlink()
    return True


_BRIEF_RECIPES: list[dict[str, Any]] = [
    {
        "keywords": ("cozy", "farm", "bakery", "pastry", "honey", "wood", "cottage", "harvest", "garden", "warm", "tavern", "inn"),
        "name": "Cozy Woodland & Harvest UI",
        "geometry_style": "soft_rounded",
        "surface_texture_prompt": "seamless flat warm hand-painted honeyed oak woodgrain and soft cream linen texture, gentle cozy lighting, no borders, no objects, no text",
        "icon_style": "warm painterly cozy storybook 2D game item icon, soft wooden and ceramic tones",
        "palette": {
            "panel_bg": "#2B211A",
            "panel_bg_deep": "#1B140F",
            "panel_sub_bg": "#3A2C22",
            "border_dark": "#1E1510",
            "border_metal": "#8C6849",
            "accent_gold": "#E6A23C",
            "accent_gold_bright": "#FFE1A8",
            "text_primary": "#FFF6E8",
            "text_muted": "#D0B89E",
            "vital_1": "#D95D5D",
            "vital_2": "#65B86E",
            "vital_3": "#569CD6",
            "slot_selected_glow": "#FFE1A8",
        },
        "ui_copy": {
            "window_title": "MEADOW SATCHEL & PANTRY",
            "currency_text": "640 Acorn Coins",
            "vitals_heading": "Daily Comfort",
            "tabs": [
                {"title": "All Goods", "categories": []},
                {"title": "Bakery & Harvest", "categories": ["baked", "ingredients"]},
                {"title": "Garden Tools", "categories": ["tools"]},
            ],
            "vitals": [
                {"key": "vital_1", "label": "Warmth", "current": 88, "max": 100, "variation": "HealthBar"},
                {"key": "vital_2", "label": "Energy", "current": 74, "max": 100, "variation": "StaminaBar"},
                {"key": "vital_3", "label": "Joy", "current": 95, "max": 100, "variation": "ManaBar"},
            ],
            "actions": ["Share", "Bake", "Inspect", "Store", "Locked"],
            "dialogue_speaker": "Pip the Baker",
            "dialogue_text": "Morning sunshine! The sourdough batch is fresh out of the stone oven, and the wildflower honey arrived just in time.",
            "dialogue_choices": ["Open Bakery Counter", "Check Pantry", "Chat", "Closed"],
            "menu_subtitle": "Cozy Meadow Life",
        },
        "icons": [
            {"id": "icon_honey_jar", "name": "Wildflower Honey Jar", "category": "ingredients", "rarity": "Common", "count": 4, "fallback_shape": "flask", "stats": "+35 Warmth", "lore": "Thick golden clover honey sealed with twine and cream cloth.", "prompt": "cozy hand-painted glass honey jar tied with cream linen cloth lid and golden amber honey inside"},
            {"id": "icon_sourdough_loaf", "name": "Hearth Sourdough Loaf", "category": "baked", "rarity": "Uncommon", "count": 2, "fallback_shape": "pouch", "stats": "+60 Energy", "lore": "Crisp flour-dusted artisan bread scored in a leaf pattern.", "prompt": "cozy hand-painted crusty golden baked sourdough bread loaf dusted with white flour"},
            {"id": "icon_watering_can", "name": "Copper Watering Can", "category": "tools", "rarity": "Rare", "count": 1, "fallback_shape": "amulet", "stats": "+2 Garden Reach", "lore": "Patina-brushed copper sprinkler handed down through seasons.", "prompt": "cozy hand-painted brushed copper garden watering can with curved wooden handle"},
            {"id": "icon_seed_packet", "name": "Sunflower Seed Packet", "category": "ingredients", "rarity": "Common", "count": 6, "fallback_shape": "scroll", "stats": "Plants Golden Bloom", "lore": "Stamped kraft paper pouch tied with green ribbon.", "prompt": "cozy hand-painted brown kraft seed pouch tied with green ribbon and small sunflower emblem"},
        ],
    },
    {
        "keywords": ("horror", "asylum", "survival", "blood", "clinical", "grime", "zombie", "dread", "thriller", "biohazard"),
        "name": "Survival Horror Terminal UI",
        "geometry_style": "flat_minimal",
        "surface_texture_prompt": "seamless flat scratched dark clinical slate metal texture, muted grime and subtle wear, uniform low lighting, no borders, no objects, no text",
        "icon_style": "gritty survival horror 2D inventory item icon, worn weathered realism, muted steel and rust tones",
        "palette": {
            "panel_bg": "#111315",
            "panel_bg_deep": "#08090A",
            "panel_sub_bg": "#181B1E",
            "border_dark": "#050607",
            "border_metal": "#464C49",
            "accent_gold": "#A83232",
            "accent_gold_bright": "#E05A52",
            "text_primary": "#DCDAD3",
            "text_muted": "#7C807A",
            "vital_1": "#9E2A2B",
            "vital_2": "#789262",
            "vital_3": "#B58D3D",
            "slot_selected_glow": "#E05A52",
        },
        "ui_copy": {
            "window_title": "EMERGENCY CASE LOG",
            "currency_text": "Sector 4 · 02:14",
            "vitals_heading": "Biometrics",
            "tabs": [
                {"title": "All Evidence", "categories": []},
                {"title": "Medical", "categories": ["medical"]},
                {"title": "Keys & Tools", "categories": ["tools"]},
            ],
            "vitals": [
                {"key": "vital_1", "label": "Pulse", "current": 135, "max": 200, "variation": "HealthBar"},
                {"key": "vital_2", "label": "Breath", "current": 64, "max": 100, "variation": "StaminaBar"},
                {"key": "vital_3", "label": "Battery", "current": 42, "max": 100, "variation": "ManaBar"},
            ],
            "actions": ["Inspect", "Use", "Combine", "Discard", "Jammed"],
            "dialogue_speaker": "Radio Channel 03",
            "dialogue_text": "...static crackle... The east corridor bulkhead locked itself. Do not step out without checking battery reserves first.",
            "dialogue_choices": ["Acknowledge", "Request Schematic", "Cut Transmission", "Override Sealed"],
            "menu_subtitle": "Night Shift Survival",
        },
        "icons": [
            {"id": "icon_flashlight", "name": "Tattered Brass Flashlight", "category": "tools", "rarity": "Common", "count": 1, "fallback_shape": "rifle", "stats": "42% Cell Remaining", "lore": "Scuffed pocket torch wrapped in electrical tape.", "prompt": "gritty survival horror scuffed black metal tactical flashlight wrapped in worn tape"},
            {"id": "icon_med_bandage", "name": "Field Gauze Kit", "category": "medical", "rarity": "Common", "count": 2, "fallback_shape": "scroll", "stats": "Stops Bleeding", "lore": "Faded sterile wrap stained around the outer tin.", "prompt": "gritty survival horror dented olive tin first-aid bandage kit with worn red cross"},
            {"id": "icon_ward_key", "name": "Rusted Ward Keycard", "category": "tools", "rarity": "Rare", "count": 1, "fallback_shape": "chip", "stats": "Opens Wing B", "lore": "Cracked laminated pass dangling from a steel ring.", "prompt": "gritty survival horror cracked scratched security keycard with faded magnetic stripe"},
        ],
    },
    {
        "keywords": ("cyberpunk", "neon", "synth", "arcade", "hologram", "synthwave", "vapor", "hack", "netrunner"),
        "name": "Neon Synth Interface UI",
        "geometry_style": "tactical_chamfer",
        "surface_texture_prompt": "seamless flat obsidian carbon weave micro-texture, subtle matte dark sheen, no borders, no objects, no text",
        "icon_style": "sleek cyberpunk neon game item icon, obsidian hardware with magenta and cyan glow accents",
        "palette": {
            "panel_bg": "#120F24",
            "panel_bg_deep": "#080614",
            "panel_sub_bg": "#1B1636",
            "border_dark": "#251E47",
            "border_metal": "#543B8A",
            "accent_gold": "#FF3B9A",
            "accent_gold_bright": "#5CF2FF",
            "text_primary": "#F4F1FF",
            "text_muted": "#9E95C7",
            "vital_1": "#FF3B9A",
            "vital_2": "#34F5B5",
            "vital_3": "#5CF2FF",
            "slot_selected_glow": "#5CF2FF",
        },
        "ui_copy": {
            "window_title": "DECK MEMORY & RIG",
            "currency_text": "48,900 ¥N",
            "vitals_heading": "Neural Telemetry",
            "actions": ["Jack In", "Run", "Scan", "Purge", "Encrypted"],
            "dialogue_speaker": "ZERO-K // Broker",
            "dialogue_text": "Clean ping on the grid. Drop your ICE-breaker modules into the main deck slots before breaching Sub-Level 9.",
            "menu_subtitle": "Night Grid Protocol",
        },
        "icons": [
            {"id": "icon_cyber_deck", "name": "ICE-Breaker Deck", "category": "tools", "rarity": "Epic", "count": 1, "fallback_shape": "chip", "stats": "+40 Intrusion", "lore": "Custom matte-black neural deck pulsed with cyan fiber optics.", "prompt": "sleek cyberpunk compact black neural hacking deck with glowing magenta and cyan LED rails"},
            {"id": "icon_neon_stim", "name": "Reflex Stim Injector", "category": "medical", "rarity": "Common", "count": 3, "fallback_shape": "cell", "stats": "+50% Reflex 12s", "lore": "Pressurized chrome autoinjector filled with turquoise serum.", "prompt": "cyberpunk chrome medical stim autoinjector vial glowing bright electric cyan"},
            {"id": "icon_data_shard", "name": "Encrypted Data Shard", "category": "tools", "rarity": "Rare", "count": 2, "fallback_shape": "crystal", "stats": "Tier-3 Key", "lore": "Hexagonal obsidian chip humming with magenta holo traces.", "prompt": "cyberpunk obsidian hexagonal encrypted memory crystal shard with glowing hot pink circuit lines"},
        ],
    },
    {
        "keywords": ("pixel", "retro", "8-bit", "16-bit", "arcade", "chiptune", "snes", "gba"),
        "name": "Retro Crisp Pixel UI",
        "geometry_style": "pixel_crisp",
        "surface_texture_prompt": "seamless flat 16-bit pixel art dark slate stone tile background, subtle dithered grain, no borders, no objects, no text",
        "icon_style": "crisp 16-bit pixel art game item icon",
        "palette": {
            "panel_bg": "#1B2234",
            "panel_bg_deep": "#0F131F",
            "panel_sub_bg": "#242E45",
            "border_dark": "#090B12",
            "border_metal": "#4E6288",
            "accent_gold": "#E6A832",
            "accent_gold_bright": "#FFE26A",
            "text_primary": "#F4F6FA",
            "text_muted": "#9AA8C7",
            "vital_1": "#D93848",
            "vital_2": "#38B764",
            "vital_3": "#3B82F6",
            "slot_selected_glow": "#FFE26A",
        },
        "ui_copy": {
            "window_title": "PLAYER INVENTORY",
            "currency_text": "1,400 G",
            "vitals_heading": "Status",
        },
        "icons": [
            {"id": "icon_pixel_gem", "name": "Pixel Star Shard", "category": "primary", "rarity": "Rare", "count": 1, "fallback_shape": "crystal", "stats": "+15 Power", "lore": "Sparkling 16-bit talisman.", "prompt": "crisp 16-bit pixel art golden star shard gem icon"},
            {"id": "icon_pixel_flask", "name": "Heart Potion", "category": "secondary", "rarity": "Common", "count": 3, "fallback_shape": "flask", "stats": "+120 HP", "lore": "Bright crimson bottle.", "prompt": "crisp 16-bit pixel art glowing ruby health potion flask"},
        ],
    },
    {
        "keywords": ("anime", "cartoon", "cel", "stylized", "colorful", "bright", "jrpg", "pop"),
        "name": "Vibrant Stylized UI",
        "geometry_style": "soft_rounded",
        "surface_texture_prompt": "seamless flat clean cel-shaded royal navy matte fabric texture, subtle even tone, no borders, no objects, no text",
        "icon_style": "vibrant crisp cel-shaded anime JRPG game item icon with clean ink outlines",
        "palette": {
            "panel_bg": "#1D2847",
            "panel_bg_deep": "#11182E",
            "panel_sub_bg": "#27355E",
            "border_dark": "#0E1324",
            "border_metal": "#4B67AD",
            "accent_gold": "#FFB703",
            "accent_gold_bright": "#FFE169",
            "text_primary": "#FFFFFF",
            "text_muted": "#B4C5EB",
            "vital_1": "#FF4D6D",
            "vital_2": "#38B000",
            "vital_3": "#00B4D8",
            "slot_selected_glow": "#FFE169",
        },
        "ui_copy": {
            "window_title": "PARTY GEAR & ITEMS",
            "currency_text": "9,500 Starbits",
            "vitals_heading": "Party Vitals",
            "actions": ["Equip", "Use", "Inspect", "Drop", "Locked"],
        },
        "icons": [
            {"id": "icon_star_badge", "name": "Starlight Crest", "category": "primary", "rarity": "Epic", "count": 1, "fallback_shape": "amulet", "stats": "+18% Skill Charge", "lore": "Gleaming enameled crest worn by skyfarers.", "prompt": "vibrant stylized cel-shaded golden star emblem medal with sapphire gem core"},
            {"id": "icon_berry_tonic", "name": "Skyberry Fizz", "category": "secondary", "rarity": "Common", "count": 4, "fallback_shape": "flask_blue", "stats": "+180 SP", "lore": "Sparkling cerulean soda in a corked glass bottle.", "prompt": "vibrant cel-shaded cute glowing sky-blue berry soda potion bottle with star cork"},
        ],
    },
    {
        "keywords": ("minimal", "modern", "clean", "flat", "strategy", "management", "tycoon", "sim"),
        "name": "Clean Modern Strategy UI",
        "geometry_style": "flat_minimal",
        "surface_texture_prompt": "",
        "icon_style": "clean modern flat-shaded 2D game UI emblem icon, crisp geometric silhouette",
        "palette": {
            "panel_bg": "#161B22",
            "panel_bg_deep": "#0D1117",
            "panel_sub_bg": "#21262D",
            "border_dark": "#0B0E14",
            "border_metal": "#3B4452",
            "accent_gold": "#3B82F6",
            "accent_gold_bright": "#93C5FD",
            "text_primary": "#F0F6FC",
            "text_muted": "#8B949E",
            "vital_1": "#EF4444",
            "vital_2": "#10B981",
            "vital_3": "#3B82F6",
            "slot_selected_glow": "#93C5FD",
        },
        "ui_copy": {
            "window_title": "OPERATIONS OVERVIEW",
            "currency_text": "$124,500",
            "vitals_heading": "System Metrics",
            "actions": ["Assign", "Deploy", "Inspect", "Archive", "Locked"],
        },
        "icons": [
            {"id": "icon_supply_crate", "name": "Logistics Crate", "category": "primary", "rarity": "Common", "count": 4, "fallback_shape": "chip", "stats": "+250 Supply", "lore": "Standardized field container ready for dispatch.", "prompt": "clean modern crisp matte blue-grey isometric supply crate icon"},
            {"id": "icon_comm_relay", "name": "Telemetry Relay", "category": "secondary", "rarity": "Rare", "count": 1, "fallback_shape": "core", "stats": "+15% Bandwidth", "lore": "Compact signal repeater module.", "prompt": "clean modern brushed aluminum circular telemetry relay dish icon with sky-blue LED ring"},
        ],
    },
    {
        "keywords": ("dungeon", "fantasy", "medieval", "rpg", "castle", "knight", "sword", "magic", "arcane", "gothic", "dragon", "alchemist"),
        "name": "Dark Fantasy Dungeon RPG UI",
        "geometry_style": "ornate_bevel",
        "surface_texture_prompt": "seamless flat weathered dark obsidian slate and bronze-trimmed leather background texture, subtle matte grain, no borders, no objects, no text",
        "icon_style": "hand-painted dark fantasy RPG item icon, rich metallic sheen, crisp painterly lighting",
        "palette": {
            "panel_bg": "#151924",
            "panel_bg_deep": "#0C0E15",
            "panel_sub_bg": "#1D2231",
            "border_dark": "#090B10",
            "border_metal": "#5D5242",
            "accent_gold": "#D4A34B",
            "accent_gold_bright": "#F7D37A",
            "text_primary": "#F2EDE2",
            "text_muted": "#9AA0B2",
            "vital_1": "#C93B44",
            "vital_2": "#4AA868",
            "vital_3": "#3B82D6",
            "slot_selected_glow": "#F7D37A",
        },
        "ui_copy": {
            "window_title": "ADVENTURER'S PACK",
            "currency_text": "1,250 Gold",
            "vitals_heading": "Hero Vitals",
            "tabs": [
                {"title": "All Gear", "categories": []},
                {"title": "Weapons & Armor", "categories": ["primary"]},
                {"title": "Potions & Relics", "categories": ["secondary"]},
            ],
            "vitals": [
                {"key": "vital_1", "label": "HP", "current": 180, "max": 200, "variation": "HealthBar"},
                {"key": "vital_2", "label": "Stamina", "current": 90, "max": 100, "variation": "StaminaBar"},
                {"key": "vital_3", "label": "Mana", "current": 115, "max": 120, "variation": "ManaBar"},
            ],
            "actions": ["Equip", "Drink", "Inspect", "Drop", "Locked"],
            "dialogue_speaker": "Warden Aldric",
            "dialogue_text": "Keep your torch lit and blade ready—the deeper vault seals shift whenever the braziers go cold.",
            "dialogue_choices": ["Examine Gate", "Ready Weapon", "Listen", "Leave"],
            "menu_subtitle": "Dungeon Descent",
        },
        "icons": [
            {"id": "icon_crimson_flask", "name": "Crimson Health Flask", "category": "secondary", "rarity": "Common", "count": 3, "fallback_shape": "flask", "stats": "+120 HP", "lore": "Stoppered alchemical vial pulsing with ruby vitality.", "prompt": "hand-painted dark fantasy ruby red glass healing potion flask with brass cork"},
            {"id": "icon_warden_key", "name": "Iron Vault Key", "category": "primary", "rarity": "Rare", "count": 1, "fallback_shape": "amulet", "stats": "Unlocks Sanctum", "lore": "Heavy forged iron key etched with faint gold runes.", "prompt": "hand-painted dark fantasy ornate wrought-iron dungeon skeleton key with gold inlay"},
        ],
    },
]


def suggest_design_system_from_brief(brief: str, *, layout: str = "inventory") -> dict[str, Any]:
    """Deterministically map any free-text game brief into an editable UI Design System draft."""
    text = str(brief or "").strip()
    low = text.lower()
    norm_layout = str(layout or "inventory").strip().lower()
    if "hud" in low or "health bar" in low or "hotbar" in low:
        norm_layout = "hud"
    elif "dialogue" in low or "dialog" in low or "conversation" in low or "visual novel" in low:
        norm_layout = "dialogue"
    elif "menu" in low or "title screen" in low or "pause" in low:
        norm_layout = "main_menu"
    if norm_layout not in ALLOWED_SCREEN_LAYOUTS:
        norm_layout = "inventory"

    chosen = None
    best_hits = 0
    for rec in _BRIEF_RECIPES:
        hits = sum(1 for kw in rec["keywords"] if kw in low)
        if hits > best_hits:
            best_hits = hits
            chosen = rec

    ds = copy.deepcopy(BASE_BLANK_DESIGN_SYSTEM)
    ui_copy = copy.deepcopy(BASE_BLANK_UI_COPY)

    if chosen is not None:
        ds["geometry_style"] = chosen["geometry_style"]
        ds["palette"].update(chosen["palette"])
        ds["icons"]["style"] = chosen["icon_style"]
        if chosen["geometry_style"] == "pixel_crisp":
            ds["textures"]["icon_profile"] = "pixel_ui_icon.json"
            ds["nine_slice_margins"]["panel_window"] = [24, 24, 24, 24]
            ds["nine_slice_margins"]["panel_sub"] = [16, 16, 16, 16]
        else:
            ds["textures"]["icon_profile"] = "custom_ui_icon.json"
        ds["textures"]["surface_finish"] = chosen["surface_texture_prompt"] or "clean matte UI panel surface"
        ui_copy.update(copy.deepcopy(chosen.get("ui_copy") or {}))
        name = chosen["name"]
        surf_prompt = chosen["surface_texture_prompt"]
        icons = copy.deepcopy(chosen.get("icons") or [])
    else:
        short_label = " ".join(w.capitalize() for w in re.findall(r"[A-Za-z0-9]+", text)[:4]) or "Custom Game"
        name = f"{short_label} UI Kit"
        if "sharp" in low or "flat" in low or "minimal" in low:
            ds["geometry_style"] = "flat_minimal"
        elif "sci-fi" in low or "scifi" in low or "space" in low or "mech" in low:
            ds["geometry_style"] = "tactical_chamfer"
        elif "ornate" in low or "fantasy" in low or "medieval" in low:
            ds["geometry_style"] = "ornate_bevel"
        else:
            ds["geometry_style"] = "soft_rounded"
        surf_prompt = f"seamless flat textured game UI background matching {text}, uniform matte lighting, no borders, no objects, no text" if text else ""
        ds["icons"]["style"] = f"clean 2D game UI item icon matching {text}" if text else "clean 2D game UI item icon"
        ui_copy["window_title"] = short_label.upper()
        icons = [
            {
                "id": "icon_custom_primary",
                "name": "Primary Item",
                "category": "primary",
                "rarity": "Rare",
                "count": 1,
                "fallback_shape": "emblem",
                "stats": "+10 Utility",
                "lore": f"Signature item crafted for {short_label}.",
                "prompt": f"signature emblem item for {text or 'indie game'}",
            },
            {
                "id": "icon_custom_supply",
                "name": "Field Supply",
                "category": "secondary",
                "rarity": "Common",
                "count": 3,
                "fallback_shape": "pouch",
                "stats": "+50 Restore",
                "lore": f"Everyday supply item for {short_label}.",
                "prompt": f"handheld supply consumable flask or kit for {text or 'indie game'}",
            },
        ]

    return {
        "name": name,
        "preset": "custom",
        "geometry_style": ds["geometry_style"],
        "default_layout": norm_layout,
        "surface_texture_prompt": surf_prompt,
        "design_system": ds,
        "ui_copy": ui_copy,
        "icons": _normalize_icons_spec(icons),
    }


def normalize_design_system(base_ds: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge and validate overrides onto a preset or existing design system."""
    ds = copy.deepcopy(BASE_BLANK_DESIGN_SYSTEM)
    if isinstance(base_ds, dict):
        for section in ("textures", "buttons", "icons", "spacing", "nine_slice_margins", "typography", "palette"):
            if isinstance(base_ds.get(section), dict):
                ds[section].update(copy.deepcopy(base_ds[section]))
        for key in ("preset", "geometry_style", "scale"):
            if key in base_ds and base_ds[key] is not None:
                ds[key] = copy.deepcopy(base_ds[key])

    pal = ds.setdefault("palette", {})
    for old_k, new_k in _PALETTE_ALIASES.items():
        if old_k in pal and new_k not in pal:
            pal[new_k] = pal.pop(old_k)

    if not overrides:
        return ds
    if not isinstance(overrides, dict):
        raise ValueError("design_system must be an object")

    if overrides.get("preset") is not None:
        ds["preset"] = str(overrides["preset"]).strip() or "custom"

    if overrides.get("geometry_style") is not None:
        gs = str(overrides["geometry_style"]).strip().lower()
        if gs not in ALLOWED_GEOMETRY_STYLES:
            raise ValueError(f"Unsupported geometry_style: {gs!r}; allowed: {sorted(ALLOWED_GEOMETRY_STYLES)}")
        ds["geometry_style"] = gs

    if isinstance(overrides.get("palette"), dict):
        for k, v in overrides["palette"].items():
            norm_k = _PALETTE_ALIASES.get(k, k)
            if norm_k in pal and v is not None and str(v).strip():
                hex_to_rgba(str(v))
                pal[norm_k] = str(v).strip().upper()

    if isinstance(overrides.get("textures"), dict):
        tex = ds.setdefault("textures", {})
        for k, v in overrides["textures"].items():
            if v is not None:
                tex[k] = v

    if isinstance(overrides.get("buttons"), dict):
        btns = ds.setdefault("buttons", {})
        for k, v in overrides["buttons"].items():
            if v is not None:
                btns[k] = v

    if isinstance(overrides.get("icons"), dict):
        icons = ds.setdefault("icons", {})
        for k, v in overrides["icons"].items():
            if v is not None:
                icons[k] = v

    if isinstance(overrides.get("spacing"), dict):
        sp = ds.setdefault("spacing", {})
        for k, v in overrides["spacing"].items():
            if k in sp and v is not None:
                val = int(v)
                if val < 0 or val > 64:
                    raise ValueError(f"Invalid spacing.{k}: {val}")
                sp[k] = val

    if isinstance(overrides.get("nine_slice_margins"), dict):
        ns = ds.setdefault("nine_slice_margins", {})
        for k, v in overrides["nine_slice_margins"].items():
            if k in ns and isinstance(v, (list, tuple)) and len(v) == 4:
                ns[k] = [max(0, int(x)) for x in v]

    if isinstance(overrides.get("typography"), dict):
        ty = ds.setdefault("typography", {})
        for k in ("title_size", "heading_size", "body_size", "caption_size"):
            if k in overrides["typography"] and overrides["typography"][k] is not None:
                sz = int(overrides["typography"][k])
                if sz < 8 or sz > 64:
                    raise ValueError(f"Invalid typography.{k}: {sz}")
                ty[k] = sz
        for k in ("heading_font_names", "body_font_names"):
            if isinstance(overrides["typography"].get(k), list) and overrides["typography"][k]:
                ty[k] = [str(f).strip() for f in overrides["typography"][k] if str(f).strip()]

    if overrides.get("scale") is not None:
        sc = float(overrides["scale"])
        if sc < 0.5 or sc > 2.5:
            raise ValueError(f"Invalid scale: {sc}")
        ds["scale"] = round(sc, 2)
    return ds


def _normalize_ui_copy(base_copy: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    out = copy.deepcopy(BASE_BLANK_UI_COPY)
    if isinstance(base_copy, dict):
        out.update(copy.deepcopy(base_copy))
    if isinstance(overrides, dict):
        for k, v in overrides.items():
            if v is not None:
                out[k] = copy.deepcopy(v)
    return out


# --- Perceptual OKLab / OKLCH Color, WCAG Contrast & 9-Slice Analysis ---

def _srgb_to_linear_arr(c: np.ndarray) -> np.ndarray:
    c = np.clip(c.astype(np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb_arr(c: np.ndarray) -> np.ndarray:
    c = np.clip(c.astype(np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _rgb01_to_oklab_arr(rgb: np.ndarray) -> np.ndarray:
    lin = _srgb_to_linear_arr(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = np.cbrt(np.maximum(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b))
    m = np.cbrt(np.maximum(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b))
    s = np.cbrt(np.maximum(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    bb = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return np.stack([L, a, bb], axis=-1)


def _oklab_to_rgb01_arr(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.clip(_linear_to_srgb_arr(np.stack([r, g, bl], axis=-1)), 0.0, 1.0)


def _hex_to_oklch(hex_str: str) -> tuple[float, float, float]:
    r, g, b, _ = hex_to_rgba(hex_str)
    rgb = np.array([r / 255.0, g / 255.0, b / 255.0], dtype=np.float32)
    L, a, bb = _rgb01_to_oklab_arr(rgb)
    C = float(np.hypot(a, bb))
    h = float(np.arctan2(bb, a))
    return float(L), C, h


def _oklch_to_hex(L: float, C: float, h_rad: float) -> str:
    Lc = float(np.clip(L, 0.0, 1.0))
    Cc = max(0.0, float(C))
    lab = np.array([Lc, Cc * float(np.cos(h_rad)), Cc * float(np.sin(h_rad))], dtype=np.float32)
    rgb = np.clip(np.rint(_oklab_to_rgb01_arr(lab) * 255.0), 0, 255).astype(np.uint8)
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def _relative_luminance_hex(hex_str: str) -> float:
    r, g, b, _ = hex_to_rgba(hex_str)
    lin = _srgb_to_linear_arr(np.array([r / 255.0, g / 255.0, b / 255.0], dtype=np.float32))
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def wcag_contrast_ratio(hex_a: str, hex_b: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two hex colors (1.0 .. 21.0)."""
    la = _relative_luminance_hex(hex_a)
    lb = _relative_luminance_hex(hex_b)
    hi, lo = max(la, lb), min(la, lb)
    return round((hi + 0.05) / (lo + 0.05), 3)


def harmonize_ui_palette_oklch(base_palette: dict[str, Any] | None = None) -> dict[str, str]:
    """Derive a cohesive 13-token UI palette in OKLCH space with guaranteed WCAG >= 4.5:1 text contrast."""
    raw = dict(base_palette or {})
    defaults = BASE_BLANK_DESIGN_SYSTEM["palette"]
    panel_hex = str(raw.get("panel_bg") or defaults["panel_bg"]).strip()
    accent_hex = str(raw.get("accent_gold") or defaults["accent_gold"]).strip()
    metal_hex = str(raw.get("border_metal") or "").strip()

    try:
        pL, pC, ph = _hex_to_oklch(panel_hex)
    except Exception:
        pL, pC, ph = _hex_to_oklch(defaults["panel_bg"])
    try:
        aL, aC, ah = _hex_to_oklch(accent_hex)
    except Exception:
        aL, aC, ah = _hex_to_oklch(defaults["accent_gold"])

    # Keep panels anchored on a comfortable UI surface lightness while deriving metal & depth cleanly
    pL_clamp = float(np.clip(pL, 0.16, 0.88))
    is_light_panel = pL_clamp > 0.56
    if metal_hex and HEX_COLOR_RE.match(metal_hex):
        mL, mC, mh = _hex_to_oklch(metal_hex)
    else:
        mL = pL_clamp - 0.22 if is_light_panel else min(0.68, pL_clamp + 0.20)
        mC = max(0.02, min(0.08, pC * 0.85 + 0.02))
        mh = ph

    deep_L = max(0.08, pL_clamp - 0.10)
    sub_L = min(0.92, pL_clamp + (0.04 if is_light_panel else 0.055))
    dark_L = max(0.06, min(mL - 0.22, pL_clamp - 0.12))

    acc_L = float(np.clip(aL, 0.52, 0.82))
    acc_C = float(np.clip(aC, 0.08, 0.22))
    acc_bright_hex = _oklch_to_hex(min(0.92, acc_L + 0.15), max(0.05, acc_C * 0.85), ah)

    # Select crisp light or dark text color and step OKLab lightness until >= 4.5:1 on both panel_bg & panel_sub_bg
    p_bg_hex = _oklch_to_hex(pL_clamp, min(0.09, pC), ph)
    p_sub_hex = _oklch_to_hex(sub_L, min(0.09, pC * 1.05), ph)
    txt_target_L = 0.14 if is_light_panel else 0.96
    txt_C = min(0.02, pC * 0.25)
    txt_hex = _oklch_to_hex(txt_target_L, txt_C, ph)
    for _ in range(12):
        if min(wcag_contrast_ratio(txt_hex, p_bg_hex), wcag_contrast_ratio(txt_hex, p_sub_hex)) >= 4.8:
            break
        txt_target_L = max(0.04, txt_target_L - 0.05) if is_light_panel else min(0.99, txt_target_L + 0.04)
        txt_hex = _oklch_to_hex(txt_target_L, txt_C, ph)

    muted_L = float(np.clip(pL_clamp - 0.28 if is_light_panel else pL_clamp + 0.42, 0.30, 0.78))
    muted_hex = _oklch_to_hex(muted_L, min(0.035, pC * 0.4 + 0.015), ph)

    # Derive or normalize semantic vitals in shared OKLCH perceptual lightness & chroma band
    v_chroma = float(np.clip(max(0.14, acc_C * 0.92), 0.13, 0.20))
    v_light = 0.62 if is_light_panel else 0.66
    v1_hex = str(raw.get("vital_1") or raw.get("health") or _oklch_to_hex(v_light, v_chroma, np.deg2rad(22.0))).strip().upper()
    v2_hex = str(raw.get("vital_2") or raw.get("stamina") or _oklch_to_hex(v_light + 0.04, v_chroma * 0.92, np.deg2rad(148.0))).strip().upper()
    v3_hex = str(raw.get("vital_3") or raw.get("mana") or _oklch_to_hex(v_light, v_chroma, np.deg2rad(248.0))).strip().upper()

    return {
        "panel_bg": p_bg_hex,
        "panel_bg_deep": _oklch_to_hex(deep_L, min(0.08, pC), ph),
        "panel_sub_bg": p_sub_hex,
        "border_dark": _oklch_to_hex(dark_L, min(0.05, mC), mh),
        "border_metal": _oklch_to_hex(float(np.clip(mL, 0.28, 0.72)), mC, mh),
        "accent_gold": _oklch_to_hex(acc_L, acc_C, ah),
        "accent_gold_bright": acc_bright_hex,
        "text_primary": txt_hex,
        "text_muted": muted_hex,
        "vital_1": v1_hex if HEX_COLOR_RE.match(v1_hex) else defaults["vital_1"],
        "vital_2": v2_hex if HEX_COLOR_RE.match(v2_hex) else defaults["vital_2"],
        "vital_3": v3_hex if HEX_COLOR_RE.match(v3_hex) else defaults["vital_3"],
        "slot_selected_glow": acc_bright_hex,
    }


def detect_nine_slice_margins(im: Image.Image) -> list[int]:
    """Detect uniform interior stretch zone [left, top, right, bottom] from row/column gradient profiles."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    h, w = arr.shape[:2]
    if w < 12 or h < 12:
        return [max(1, w // 4), max(1, h // 4), max(1, w // 4), max(1, h // 4)]

    rgb_a = arr[:, :, :3] * (arr[:, :, 3:4] / 255.0)
    # Central band masks to avoid corner ornaments biasing row/column diffs
    y0, y1 = max(2, h // 4), max(h // 4 + 2, (3 * h) // 4)
    x0, x1 = max(2, w // 4), max(w // 4 + 2, (3 * w) // 4)

    dx = np.abs(np.diff(rgb_a[y0:y1, :, :], axis=1)).mean(axis=(0, 2)) + np.abs(np.diff(arr[y0:y1, :, 3], axis=1)).mean(axis=0)
    dy = np.abs(np.diff(rgb_a[:, x0:x1, :], axis=0)).mean(axis=(1, 2)) + np.abs(np.diff(arr[:, x0:x1, 3], axis=0)).mean(axis=1)

    def _span_margins(diff_1d: np.ndarray, total: int) -> tuple[int, int]:
        n = int(diff_1d.shape[0])
        thr = max(1.5, float(np.percentile(diff_1d[max(2, n // 4):max(n // 4 + 2, (3 * n) // 4)], 75)) * 1.35 + 1.2)
        low_mask = diff_1d <= thr
        # Keep only opaque core pixels
        best_s, best_e = total // 4, (3 * total) // 4
        cur_s = -1
        best_len = 0
        for idx in range(len(low_mask)):
            if low_mask[idx]:
                if cur_s < 0:
                    cur_s = idx
            else:
                if cur_s >= 0 and (idx - cur_s) > best_len:
                    best_len = idx - cur_s
                    best_s, best_e = cur_s, idx
                cur_s = -1
        if cur_s >= 0 and (len(low_mask) - cur_s) > best_len:
            best_s, best_e = cur_s, len(low_mask)
        left = int(max(2, min(total // 2 - 2, best_s + 2)))
        right = int(max(2, min(total // 2 - 2, total - best_e + 2)))
        if left + right >= total - 4:
            left = max(2, total // 4)
            right = max(2, total // 4)
        return left, right

    ml, mr = _span_margins(dx, w)
    mt, mb = _span_margins(dy, h)
    return [ml, mt, mr, mb]


# --- Geometry-Driven Procedural Component Renderer (4x SSAA SDF + OKLab) ---

def _mix_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    tc = max(0.0, min(1.0, float(t)))
    return (
        int(round(c1[0] * (1.0 - tc) + c2[0] * tc)),
        int(round(c1[1] * (1.0 - tc) + c2[1] * tc)),
        int(round(c1[2] * (1.0 - tc) + c2[2] * tc)),
    )


def _mix_oklab_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    tc = float(max(0.0, min(1.0, t)))
    pair = np.array([[c1[0] / 255.0, c1[1] / 255.0, c1[2] / 255.0], [c2[0] / 255.0, c2[1] / 255.0, c2[2] / 255.0]], dtype=np.float32)
    labs = _rgb01_to_oklab_arr(pair)
    blended = labs[0] * (1.0 - tc) + labs[1] * tc
    rgb = np.clip(np.rint(_oklab_to_rgb01_arr(blended) * 255.0), 0, 255).astype(np.uint8)
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _chamfer_points(x0: int, y0: int, x1: int, y1: int, chamfer: int) -> list[tuple[int, int]]:
    c = max(1, min(chamfer, (x1 - x0) // 3, (y1 - y0) // 3))
    return [
        (x0 + c, y0),
        (x1 - c, y0),
        (x1, y0 + c),
        (x1, y1 - c),
        (x1 - c, y1),
        (x0 + c, y1),
        (x0, y1 - c),
        (x0, y0 + c),
    ]


def _pixel_step_points(x0: int, y0: int, x1: int, y1: int, notch: int) -> list[tuple[int, int]]:
    """Return stepped staircase polygon points for crisp 16-bit pixel corners."""
    n = max(2, min(notch, (x1 - x0) // 4, (y1 - y0) // 4))
    n = (n // 2) * 2 or 2
    if n < 2:
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [
        (x0 + n, y0), (x1 - n, y0),
        (x1 - n, y0 + n // 2), (x1 - n // 2, y0 + n // 2), (x1 - n // 2, y0 + n), (x1, y0 + n),
        (x1, y1 - n), (x1 - n // 2, y1 - n), (x1 - n // 2, y1 - n // 2), (x1 - n, y1 - n // 2),
        (x1 - n, y1), (x0 + n, y1),
        (x0 + n, y1 - n // 2), (x0 + n // 2, y1 - n // 2), (x0 + n // 2, y1 - n), (x0, y1 - n),
        (x0, y0 + n), (x0 + n // 2, y0 + n), (x0 + n // 2, y0 + n // 2), (x0 + n, y0 + n // 2),
    ]


def _shape_radius(geometry_style: str, base_rad: int) -> int:
    if geometry_style == "soft_rounded":
        return max(4, base_rad + 5)
    if geometry_style == "flat_minimal":
        return 2 if base_rad >= 6 else 0
    if geometry_style == "pixel_crisp":
        return max(2, (base_rad // 2) * 2)
    return base_rad


def _box_sdf(
    px: np.ndarray,
    py: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    geometry_style: str,
) -> np.ndarray:
    """Analytical signed distance field for rounded, chamfered, flat, and pixel-stepped UI boxes."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    hx = max(1.0, 0.5 * (x1 - x0))
    hy = max(1.0, 0.5 * (y1 - y0))
    r = float(max(0.0, min(radius, hx - 0.5, hy - 0.5)))
    ax = np.abs(px - cx)
    ay = np.abs(py - cy)
    if geometry_style == "tactical_chamfer" and r > 0.5:
        dx = ax - hx
        dy = ay - hy
        d_box = np.maximum(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0)
        d_oct = ((ax - (hx - r)) + (ay - (hy - r)) - r) * 0.70710678
        return np.maximum(d_box, d_oct)
    if geometry_style == "pixel_crisp" and r >= 1.5:
        n = max(2.0, float(int(round(r))))
        n_half = max(1.0, float(int(round(n * 0.5))))
        dx = ax - hx
        dy = ay - hy
        d_box = np.maximum(dx, dy)
        # True staircase pixel corner cutout inside [hx - n, hx] x [hy - n, hy] (no smooth diagonal blur)
        corner_cut = np.minimum(ax - (hx - n_half), ay - (hy - n_half))
        if n >= 4.0:
            n_q = max(1.0, float(int(round(n * 0.25))))
            cut_a = np.minimum(ax - (hx - n_q), ay - (hy - n))
            cut_b = np.minimum(ax - (hx - n), ay - (hy - n_q))
            corner_cut = np.maximum(corner_cut, np.maximum(cut_a, cut_b))
        return np.maximum(d_box, corner_cut)
    qx = np.maximum(ax - (hx - r), 0.0)
    qy = np.maximum(ay - (hy - r), 0.0)
    out_d = np.hypot(qx, qy)
    in_d = np.minimum(np.maximum(ax - (hx - r), ay - (hy - r)), 0.0)
    return out_d + in_d - r


def _composite_rgba(dst: np.ndarray, cov: np.ndarray, color_rgba: tuple[int, int, int, int]) -> None:
    """Alpha-over composite onto premultiplied float32 canvas `(H, W, 4)`."""
    src_a = cov * (color_rgba[3] / 255.0)
    if not np.any(src_a > 1e-4):
        return
    inv = 1.0 - src_a
    dst[..., 0] = (color_rgba[0] / 255.0) * src_a + dst[..., 0] * inv
    dst[..., 1] = (color_rgba[1] / 255.0) * src_a + dst[..., 1] * inv
    dst[..., 2] = (color_rgba[2] / 255.0) * src_a + dst[..., 2] * inv
    dst[..., 3] = src_a + dst[..., 3] * inv


def _downsample_premul_ss(canvas: np.ndarray, w: int, h: int, ss: int) -> Image.Image:
    if ss <= 1:
        pm = np.clip(canvas, 0.0, 1.0)
    else:
        pm = canvas.reshape(h, ss, w, ss, 4).mean(axis=(1, 3))
    a = np.clip(pm[..., 3:4], 0.0, 1.0)
    rgb = np.where(a > 1e-4, np.clip(pm[..., :3] / np.maximum(a, 1e-4), 0.0, 1.0), 0.0)
    out_u8 = np.dstack([
        np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8),
    ])
    return Image.fromarray(out_u8, "RGBA")


def _draw_shape_outline_or_fill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    geometry_style: str,
    radius_or_chamfer: int,
    fill: tuple[int, int, int, int] | None = None,
    outline: tuple[int, int, int, int] | None = None,
    width: int = 1,
) -> None:
    x0, y0, x1, y1 = box
    rad = _shape_radius(geometry_style, radius_or_chamfer)
    if geometry_style == "tactical_chamfer":
        pts = _chamfer_points(x0, y0, x1, y1, rad)
        if fill is not None:
            draw.polygon(pts, fill=fill)
        if outline is not None and width > 0:
            draw.line(pts + [pts[0]], fill=outline, width=width)
    elif geometry_style == "pixel_crisp":
        pts = _pixel_step_points(x0, y0, x1, y1, min(6, rad))
        if fill is not None:
            draw.polygon(pts, fill=fill)
        if outline is not None and width > 0:
            draw.line(pts + [pts[0]], fill=outline, width=width)
    elif geometry_style == "flat_minimal" and rad == 0:
        draw.rectangle(box, fill=fill, outline=outline, width=width)
    else:
        draw.rounded_rectangle(box, radius=rad, fill=fill, outline=outline, width=width)


def _draw_corner_emblem(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    radius: int,
    accent: tuple[int, int, int],
    hi: tuple[int, int, int],
    deep: tuple[int, int, int],
    geometry_style: str,
) -> None:
    if geometry_style == "flat_minimal":
        return
    if geometry_style == "tactical_chamfer":
        draw.rectangle((cx - radius, cy - 1, cx + radius, cy + 1), fill=hi + (245,))
        draw.rectangle((cx - 1, cy - radius, cx + 1, cy + radius), fill=accent + (245,))
    elif geometry_style == "soft_rounded":
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=accent + (235,), outline=hi + (220,))
    elif geometry_style == "pixel_crisp":
        r = max(1, radius)
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=accent + (255,), outline=deep + (255,))
        draw.rectangle((cx - max(1, r // 2), cy - max(1, r // 2), cx, cy), fill=hi + (255,))
    else:
        pts = [(cx, cy - radius), (cx + radius, cy), (cx, cy + radius), (cx - radius, cy)]
        draw.polygon(pts, fill=accent + (255,), outline=deep + (255,))
        draw.point((cx, cy - 1), fill=hi + (255,))


def _apply_surface_patina(
    arr: np.ndarray,
    bounds: tuple[int, int, int, int],
    surface_texture: Image.Image | None,
    strength: float = 0.14,
    seed: int = 42,
    geometry_style: str = "ornate_bevel",
) -> np.ndarray:
    """Apply smooth perceptual OKLab micro-grain and GPU surface patina within bounds."""
    x0, y0, x1, y1 = bounds
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(arr.shape[1], x1)
    y1 = min(arr.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return arr
    ih, iw = y1 - y0, x1 - x0
    rng = np.random.default_rng(seed)
    low = rng.normal(0.0, 1.0, (max(4, ih // 18), max(4, iw // 18))).astype(np.float32)
    resample_mode = Image.Resampling.NEAREST if geometry_style == "pixel_crisp" else Image.Resampling.BILINEAR
    grain_im = Image.fromarray(np.clip(128.0 + low * 10.0, 0, 255).astype(np.uint8), mode="L").resize(
        (iw, ih), resample_mode
    )
    dL = (np.asarray(grain_im, dtype=np.float32) - 128.0) / 255.0 * (0.015 if geometry_style == "flat_minimal" else 0.032)
    da = np.zeros_like(dL)
    db = np.zeros_like(dL)
    if surface_texture is not None:
        cropped = surface_texture.convert("RGB").resize((iw, ih), resample_mode)
        tex_lab = _rgb01_to_oklab_arr(np.asarray(cropped, dtype=np.float32) / 255.0)
        str_eff = float(np.clip(strength, 0.04, 0.45))
        dL = dL * 0.45 + (tex_lab[..., 0] - float(tex_lab[..., 0].mean())) * str_eff * 0.55
        da = (tex_lab[..., 1] - float(tex_lab[..., 1].mean())) * str_eff * 0.25
        db = (tex_lab[..., 2] - float(tex_lab[..., 2].mean())) * str_eff * 0.25

    vy = np.linspace(
        -0.012 if geometry_style in ("flat_minimal", "pixel_crisp") else -0.022,
        0.012 if geometry_style in ("flat_minimal", "pixel_crisp") else 0.022,
        ih,
        dtype=np.float32,
    )[:, None]
    out = arr.copy()
    patch_rgb = out[y0:y1, x0:x1, :3].astype(np.float32) / 255.0
    patch_lab = _rgb01_to_oklab_arr(patch_rgb)
    patch_lab[..., 0] = np.clip(patch_lab[..., 0] + dL - vy, 0.02, 0.98)
    patch_lab[..., 1] = patch_lab[..., 1] + da
    patch_lab[..., 2] = patch_lab[..., 2] + db
    mod_rgb = np.clip(np.rint(_oklab_to_rgb01_arr(patch_lab) * 255.0), 0, 255).astype(np.uint8)
    # Preserve transparent pixels untouched
    fg = out[y0:y1, x0:x1, 3] > 0
    for ch in range(3):
        sl = out[y0:y1, x0:x1, ch]
        sl[fg] = mod_rgb[fg, ch]
    return out


def _render_framed_panel(
    size: tuple[int, int],
    margins: list[int],
    ds: dict[str, Any],
    *,
    bg_hex_key: str = "panel_bg",
    border_width: int = 5,
    corner_accent: bool = True,
    glow_alpha: int = 0,
    surface_texture: Image.Image | None = None,
    seed: int = 101,
) -> Image.Image:
    w, h = int(size[0]), int(size[1])
    gstyle = str(ds.get("geometry_style") or "ornate_bevel")
    pal = ds["palette"]
    bg_rgb = hex_to_rgba(pal[bg_hex_key])[:3]
    deep_rgb = hex_to_rgba(pal["panel_bg_deep"])[:3]
    dark_rgb = hex_to_rgba(pal["border_dark"])[:3]
    metal_rgb = hex_to_rgba(pal["border_metal"])[:3]
    acc_rgb = hex_to_rgba(pal["accent_gold"])[:3]
    acc_hi = hex_to_rgba(pal["accent_gold_bright"])[:3]

    ss = 1 if gstyle == "pixel_crisp" else 4
    sw, sh = w * ss, h * ss
    xs = (np.arange(sw, dtype=np.float32) + 0.5) / ss
    ys = (np.arange(sh, dtype=np.float32) + 0.5) / ss
    px, py = np.meshgrid(xs, ys)
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)

    pad = 3.0 if glow_alpha > 0 else 1.0
    rad = float(_shape_radius(gstyle, 9 if gstyle == "ornate_bevel" else 8))
    sharp = 1.0 if gstyle == "pixel_crisp" else 0.75

    def _cov(dist: np.ndarray) -> np.ndarray:
        if gstyle == "pixel_crisp":
            return (dist <= 0.0).astype(np.float32)
        return np.clip(0.5 - dist / sharp, 0.0, 1.0)

    if glow_alpha > 0 and gstyle != "flat_minimal":
        d_glow = _box_sdf(px, py, 0.5, 0.5, w - 0.5, h - 0.5, rad + 2.0, gstyle)
        g_ring = _cov(d_glow) * (1.0 - _cov(d_glow + 2.5))
        _composite_rgba(canvas, g_ring, acc_hi + (glow_alpha,))

    if gstyle == "flat_minimal":
        rim_col = acc_rgb if glow_alpha > 0 else metal_rgb
        d_out = _box_sdf(px, py, 1.0, 1.0, w - 1.0, h - 1.0, rad, gstyle)
        _composite_rgba(canvas, _cov(d_out), rim_col + (255,))
        d_in = _box_sdf(px, py, 3.0, 3.0, w - 3.0, h - 3.0, max(0.0, rad - 2.0), gstyle)
        _composite_rgba(canvas, _cov(d_in), bg_rgb + (252,))
        inner_off = 4
        if w > 24 and h > 24 and glow_alpha > 0:
            d_ring = _box_sdf(px, py, 4.0, 4.0, w - 4.0, h - 4.0, 0.0, gstyle)
            _composite_rgba(canvas, _cov(d_ring) * (1.0 - _cov(d_ring + 1.0)), acc_hi + (120,))
    else:
        d_outer = _box_sdf(px, py, pad, pad, w - pad, h - pad, rad, gstyle)
        _composite_rgba(canvas, _cov(d_outer), dark_rgb + (255,))
        d_bevel = _box_sdf(px, py, pad + 1.5, pad + 1.5, w - 1.5 - pad, h - 1.5 - pad, max(2.0, rad - 1.5), gstyle)
        bevel_col = _mix_oklab_rgb(metal_rgb, acc_rgb, 0.25)
        _composite_rgba(canvas, _cov(d_bevel), bevel_col + (255,))
        # Directional top-left highlight & bottom-right bevel shadow inside rim
        rim_band = _cov(d_bevel) * (1.0 - _cov(d_bevel + 1.5))
        tl_mask = (py / max(1.0, float(h)) + px / max(1.0, float(w))) < 1.0
        _composite_rgba(canvas, rim_band * tl_mask, acc_hi + (150,))
        _composite_rgba(canvas, rim_band * (~tl_mask), deep_rgb + (145,))

        inner_off = int(pad) + border_width
        d_inner = _box_sdf(px, py, float(inner_off), float(inner_off), w - float(inner_off), h - float(inner_off), max(2.0, rad - 4.0), gstyle)
        _composite_rgba(canvas, _cov(d_inner), bg_rgb + (255,))
        # Recessed inner shadow rim
        in_shadow = _cov(d_inner) * (1.0 - _cov(d_inner + 2.0))
        _composite_rgba(canvas, in_shadow, deep_rgb + (210,))

    trim = inner_off + 3
    if gstyle != "flat_minimal" and w - trim * 2 > 16 and h - trim * 2 > 16:
        d_trim = _box_sdf(px, py, float(trim), float(trim), w - float(trim), h - float(trim), 3.0, gstyle)
        _composite_rgba(canvas, _cov(d_trim) * (1.0 - _cov(d_trim + 1.1)), acc_rgb + (135,))

    im = _downsample_premul_ss(canvas, w, h, ss)
    arr = np.asarray(im)
    ml, mt, mr, mb = margins
    pat_ok = min(w - trim - 2, w - mr) > max(trim + 2, ml) and min(h - trim - 2, h - mb) > max(trim + 2, mt)
    arr = _apply_surface_patina(
        arr,
        (inner_off + 2, inner_off + 2, w - inner_off - 2, h - inner_off - 2),
        surface_texture if pat_ok else None,
        strength=float(ds.get("textures", {}).get("grain_strength", 0.14)),
        seed=seed,
        geometry_style=gstyle,
    )
    im = Image.fromarray(arr, "RGBA")
    draw = ImageDraw.Draw(im)

    # Keep corner accents strictly inside [0..ml] x [0..mt] corner zones, never entering stretch band
    if corner_accent and gstyle not in ("flat_minimal", "soft_rounded"):
        b_len = min(12, max(4, ml - inner_off - 3), max(4, mt - inner_off - 3), max(4, mr - inner_off - 3), max(4, mb - inner_off - 3))
        if b_len >= 5:
            c0 = inner_off + 2
            cx1, cy1 = w - 1 - c0, h - 1 - c0
            for (x0, y0, dx, dy) in ((c0, c0, 1, 1), (cx1, c0, -1, 1), (c0, cy1, 1, -1), (cx1, cy1, -1, -1)):
                draw.line([(x0, y0), (x0 + dx * b_len, y0)], fill=acc_hi + (225,), width=2)
                draw.line([(x0, y0), (x0, y0 + dy * b_len)], fill=acc_hi + (225,), width=2)
                _draw_corner_emblem(draw, x0 + dx * 4, y0 + dy * 4, 2, acc_rgb, acc_hi, deep_rgb, gstyle)
    elif corner_accent and gstyle == "soft_rounded":
        c0 = min(inner_off + 6, max(inner_off + 3, ml - 4), max(inner_off + 3, mt - 4))
        if ml > c0 + 2 and mt > c0 + 2 and w > c0 * 2 + 12 and h > c0 * 2 + 12:
            for px_i, py_i in ((c0, c0), (w - 1 - c0, c0), (c0, h - 1 - c0), (w - 1 - c0, h - 1 - c0)):
                _draw_corner_emblem(draw, px_i, py_i, 2, acc_rgb, acc_hi, deep_rgb, gstyle)
    return im


def _render_button(
    size: tuple[int, int],
    state_name: str,
    ds: dict[str, Any],
    *,
    surface_texture: Image.Image | None = None,
) -> Image.Image:
    w, h = int(size[0]), int(size[1])
    gstyle = str(ds.get("geometry_style") or "ornate_bevel")
    pal = ds["palette"]
    base = hex_to_rgba(pal["panel_sub_bg"])[:3]
    metal = hex_to_rgba(pal["border_metal"])[:3]
    acc = hex_to_rgba(pal["accent_gold"])[:3]
    acc_hi = hex_to_rgba(pal["accent_gold_bright"])[:3]
    deep = hex_to_rgba(pal["panel_bg_deep"])[:3]
    sel_glow = hex_to_rgba(pal["slot_selected_glow"])[:3]

    if state_name == "normal":
        top_c, bot_c, rim_c, hi_c, alpha, glow = _mix_oklab_rgb(base, metal, 0.36), _mix_oklab_rgb(base, deep, 0.44), acc, acc_hi, 255, None
    elif state_name == "hover":
        top_c, bot_c, rim_c, hi_c, alpha, glow = _mix_oklab_rgb(metal, acc, 0.42), _mix_oklab_rgb(base, metal, 0.34), acc_hi, (255, 248, 232), 255, acc_hi + (135,)
    elif state_name == "pressed":
        # Physically inverted gradient + darkened top inner shadow
        top_c, bot_c, rim_c, hi_c, alpha, glow = _mix_oklab_rgb(deep, (8, 10, 14), 0.45), _mix_oklab_rgb(base, metal, 0.16), _mix_oklab_rgb(acc, deep, 0.45), metal, 255, None
    elif state_name == "focus":
        top_c, bot_c, rim_c, hi_c, alpha, glow = _mix_oklab_rgb(base, acc, 0.25), _mix_oklab_rgb(base, deep, 0.28), acc_hi, (255, 248, 228), 255, sel_glow + (215,)
    else:
        top_c, bot_c, rim_c, hi_c, alpha, glow = (52, 56, 66), (40, 44, 52), (62, 66, 76), (86, 92, 104), 210, None

    ss = 1 if gstyle == "pixel_crisp" else 4
    sw, sh = w * ss, h * ss
    xs = (np.arange(sw, dtype=np.float32) + 0.5) / ss
    ys = (np.arange(sh, dtype=np.float32) + 0.5) / ss
    px, py = np.meshgrid(xs, ys)
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)

    pad = 4.0
    y_shift = 1.0 if state_name == "pressed" else 0.0
    rad = float(_shape_radius(gstyle, 7 if gstyle == "ornate_bevel" else 8))
    sharp = 1.0 if gstyle == "pixel_crisp" else 0.75

    def _cov(dist: np.ndarray) -> np.ndarray:
        if gstyle == "pixel_crisp":
            return (dist <= 0.0).astype(np.float32)
        return np.clip(0.5 - dist / sharp, 0.0, 1.0)

    if glow is not None:
        dg = _box_sdf(px, py, 1.0, 1.0 + y_shift, w - 1.0, h - 1.0 + y_shift, rad + 2.0, gstyle)
        _composite_rgba(canvas, _cov(dg) * (1.0 - _cov(dg + 2.0)), glow)

    d_btn = _box_sdf(px, py, pad, pad + y_shift, w - pad, h - pad + y_shift, rad, gstyle)
    cov_btn = _cov(d_btn)
    _composite_rgba(canvas, cov_btn, (8, 10, 14, alpha))

    # OKLab vertical shading inside button
    d_fill = _box_sdf(px, py, pad + 1.5, pad + 1.5 + y_shift, w - 1.5 - pad, h - 1.5 - pad + y_shift, max(1.0, rad - 1.0), gstyle)
    cov_fill = _cov(d_fill)
    t_y = np.clip((py - (pad + 1.5 + y_shift)) / max(1.0, (h - 2 * pad - 3.0)), 0.0, 1.0)
    if gstyle == "pixel_crisp":
        t_y = np.where(t_y < 0.25, 0.0, np.where(t_y < 0.78, 0.5, 1.0))
    elif gstyle == "flat_minimal":
        t_y = np.full_like(t_y, 0.45 if state_name in ("normal", "disabled") else 0.15)
    t_c = np.array([top_c[0] / 255.0, top_c[1] / 255.0, top_c[2] / 255.0], dtype=np.float32)
    b_c = np.array([bot_c[0] / 255.0, bot_c[1] / 255.0, bot_c[2] / 255.0], dtype=np.float32)
    labs = _rgb01_to_oklab_arr(np.stack([t_c, b_c], axis=0))
    grad_lab = labs[0][None, None, :] * (1.0 - t_y[..., None]) + labs[1][None, None, :] * t_y[..., None]
    grad_rgb = _oklab_to_rgb01_arr(grad_lab)
    fa = cov_fill * (alpha / 255.0)
    inv_fa = 1.0 - fa
    canvas[..., 0] = grad_rgb[..., 0] * fa + canvas[..., 0] * inv_fa
    canvas[..., 1] = grad_rgb[..., 1] * fa + canvas[..., 1] * inv_fa
    canvas[..., 2] = grad_rgb[..., 2] * fa + canvas[..., 2] * inv_fa
    canvas[..., 3] = fa + canvas[..., 3] * inv_fa

    # Rim border & top specular or pressed top shadow
    rim_ring = cov_btn * (1.0 - cov_fill)
    _composite_rgba(canvas, rim_ring, rim_c + (alpha,))
    if state_name == "pressed" and gstyle != "flat_minimal":
        top_shad = _cov(d_fill) * (1.0 - _cov(_box_sdf(px, py, pad + 2.0, pad + 5.0 + y_shift, w - 2.0 - pad, h - 1.5 - pad + y_shift, max(1.0, rad - 1.5), gstyle)))
        _composite_rgba(canvas, top_shad, (4, 6, 10, 175))
        bot_rim = cov_fill * (1.0 - _cov(d_fill + 1.5)) * (py > h * 0.65)
        _composite_rgba(canvas, bot_rim, acc_hi + (135,))
    elif gstyle != "flat_minimal":
        top_spec = cov_fill * (1.0 - _cov(d_fill + 1.5)) * (py < h * 0.42)
        _composite_rgba(canvas, top_spec, hi_c + (185 if state_name != "disabled" else 70,))

    im = _downsample_premul_ss(canvas, w, h, ss)
    if surface_texture is not None:
        arr = _apply_surface_patina(
            np.asarray(im),
            (int(pad) + 3, int(pad) + 3, w - int(pad) - 3, h - int(pad) - 3),
            surface_texture,
            strength=float(ds.get("textures", {}).get("grain_strength", 0.14)) * 0.65,
            seed=70 + len(state_name),
            geometry_style=gstyle,
        )
        im = Image.fromarray(arr, "RGBA")

    draw = ImageDraw.Draw(im)
    if gstyle in ("ornate_bevel", "tactical_chamfer", "pixel_crisp"):
        ey = min(h - 6, h // 2 + int(y_shift))
        _draw_corner_emblem(draw, 9, ey, 2, rim_c, hi_c, deep, gstyle)
        _draw_corner_emblem(draw, w - 10, ey, 2, rim_c, hi_c, deep, gstyle)
    return im


def _render_slot(
    size: tuple[int, int],
    variant: str,
    ds: dict[str, Any],
    *,
    surface_texture: Image.Image | None = None,
) -> Image.Image:
    w, h = int(size[0]), int(size[1])
    gstyle = str(ds.get("geometry_style") or "ornate_bevel")
    pal = ds["palette"]
    deep = hex_to_rgba(pal["panel_bg_deep"])[:3]
    sub = hex_to_rgba(pal["panel_sub_bg"])[:3]
    metal = hex_to_rgba(pal["border_metal"])[:3]
    dark_b = hex_to_rgba(pal["border_dark"])[:3]
    acc = hex_to_rgba(pal["accent_gold"])[:3]
    acc_hi = hex_to_rgba(pal["accent_gold_bright"])[:3]
    glow_c = hex_to_rgba(pal["slot_selected_glow"])[:3]
    rad = float(_shape_radius(gstyle, 6 if gstyle == "ornate_bevel" else 7))

    ss = 1 if gstyle == "pixel_crisp" else 4
    sw, sh = w * ss, h * ss
    xs = (np.arange(sw, dtype=np.float32) + 0.5) / ss
    ys = (np.arange(sh, dtype=np.float32) + 0.5) / ss
    px, py = np.meshgrid(xs, ys)
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)
    sharp = 1.0 if gstyle == "pixel_crisp" else 0.75

    def _cov(dist: np.ndarray) -> np.ndarray:
        return (dist <= 0.0).astype(np.float32) if gstyle == "pixel_crisp" else np.clip(0.5 - dist / sharp, 0.0, 1.0)

    if variant == "empty":
        d0 = _box_sdf(px, py, 2.0, 2.0, w - 2.0, h - 2.0, rad, gstyle)
        _composite_rgba(canvas, _cov(d0), metal + (185,))
        d1 = _box_sdf(px, py, 4.0, 4.0, w - 4.0, h - 4.0, max(1.0, rad - 1.5), gstyle)
        _composite_rgba(canvas, _cov(d1), deep + (220,))
        if gstyle != "flat_minimal":
            d2 = _box_sdf(px, py, 5.5, 5.5, w - 5.5, h - 5.5, max(1.0, rad - 2.5), gstyle)
            _composite_rgba(canvas, _cov(d1) * (1.0 - _cov(d2)), dark_b + (190,))
    elif variant == "normal":
        d0 = _box_sdf(px, py, 2.0, 2.0, w - 2.0, h - 2.0, rad, gstyle)
        _composite_rgba(canvas, _cov(d0), acc + (205,))
        d1 = _box_sdf(px, py, 4.0, 4.0, w - 4.0, h - 4.0, max(1.0, rad - 1.5), gstyle)
        _composite_rgba(canvas, _cov(d1), sub + (248,))
        if gstyle != "flat_minimal":
            d2 = _box_sdf(px, py, 6.0, 6.0, w - 6.0, h - 6.0, max(1.0, rad - 2.5), gstyle)
            _composite_rgba(canvas, _cov(d2), deep + (235,))
    else:
        dg = _box_sdf(px, py, 0.5, 0.5, w - 0.5, h - 0.5, rad + 2.0, gstyle)
        _composite_rgba(canvas, _cov(dg) * (1.0 - _cov(dg + 2.0)), glow_c + (185,))
        d0 = _box_sdf(px, py, 2.0, 2.0, w - 2.0, h - 2.0, rad + 1.0, gstyle)
        _composite_rgba(canvas, _cov(d0), acc_hi + (255,))
        d1 = _box_sdf(px, py, 4.0, 4.0, w - 4.0, h - 4.0, max(1.0, rad - 1.0), gstyle)
        _composite_rgba(canvas, _cov(d1), _mix_oklab_rgb(sub, acc, 0.22) + (255,))
        if gstyle != "flat_minimal":
            d2 = _box_sdf(px, py, 6.0, 6.0, w - 6.0, h - 6.0, max(1.0, rad - 2.0), gstyle)
            _composite_rgba(canvas, _cov(d2), _mix_oklab_rgb(deep, acc, 0.08) + (245,))

    im = _downsample_premul_ss(canvas, w, h, ss)
    if surface_texture is not None:
        arr = _apply_surface_patina(
            np.asarray(im), (6, 6, w - 6, h - 6), surface_texture,
            strength=float(ds.get("textures", {}).get("grain_strength", 0.14)) * 0.5,
            seed=91, geometry_style=gstyle,
        )
        im = Image.fromarray(arr, "RGBA")
    if variant == "selected" and gstyle != "flat_minimal":
        draw = ImageDraw.Draw(im)
        for (px_i, py_i) in ((8, 8), (w - 9, 8), (8, h - 9), (w - 9, h - 9)):
            _draw_corner_emblem(draw, px_i, py_i, 2, acc, acc_hi, deep, gstyle)
    return im


def _render_tab(
    size: tuple[int, int],
    variant: str,
    ds: dict[str, Any],
    *,
    surface_texture: Image.Image | None = None,
) -> Image.Image:
    """Render tab with an OPEN bottom edge so active tabs fuse seamlessly into the panel border."""
    w, h = int(size[0]), int(size[1])
    gstyle = str(ds.get("geometry_style") or "ornate_bevel")
    pal = ds["palette"]
    bg = hex_to_rgba(pal["panel_bg"])[:3]
    sub = hex_to_rgba(pal["panel_sub_bg"])[:3]
    metal = hex_to_rgba(pal["border_metal"])[:3]
    acc = hex_to_rgba(pal["accent_gold"])[:3]
    acc_hi = hex_to_rgba(pal["accent_gold_bright"])[:3]
    if variant == "selected":
        fill_c, rim_c = _mix_oklab_rgb(sub, acc, 0.20), acc_hi
    elif variant == "hover":
        fill_c, rim_c = _mix_oklab_rgb(sub, metal, 0.35), acc
    else:
        fill_c, rim_c = bg, metal

    rad = float(_shape_radius(gstyle, 7))
    ss = 1 if gstyle == "pixel_crisp" else 4
    sw, sh = w * ss, h * ss
    xs = (np.arange(sw, dtype=np.float32) + 0.5) / ss
    ys = (np.arange(sh, dtype=np.float32) + 0.5) / ss
    px, py = np.meshgrid(xs, ys)
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)
    sharp = 1.0 if gstyle == "pixel_crisp" else 0.75

    def _cov(dist: np.ndarray) -> np.ndarray:
        return (dist <= 0.0).astype(np.float32) if gstyle == "pixel_crisp" else np.clip(0.5 - dist / sharp, 0.0, 1.0)

    # Extend bottom well past h so only left/top/right edges carry the rounded border & bottom is open
    d_out = _box_sdf(px, py, 2.0, 2.0, w - 2.0, h + rad + 4.0, rad, gstyle)
    d_in = _box_sdf(px, py, 4.0, 4.0, w - 4.0, h + rad + 4.0, max(1.0, rad - 2.0), gstyle)
    _composite_rgba(canvas, _cov(d_out), rim_c + (245,))
    _composite_rgba(canvas, _cov(d_in), fill_c + (252,))
    if variant == "selected":
        top_hl = _cov(d_in) * (1.0 - _cov(d_in + 2.0)) * (py < 8.0)
        _composite_rgba(canvas, top_hl, acc_hi + (240,))
    im = _downsample_premul_ss(canvas, w, h, ss)
    if surface_texture is not None:
        arr = _apply_surface_patina(
            np.asarray(im), (4, 4, w - 4, h), surface_texture,
            strength=float(ds.get("textures", {}).get("grain_strength", 0.14)) * 0.5,
            seed=112 + len(variant), geometry_style=gstyle,
        )
        im = Image.fromarray(arr, "RGBA")
    return im


def _render_separator(size: tuple[int, int], ds: dict[str, Any]) -> Image.Image:
    w, h = int(size[0]), int(size[1])
    gstyle = str(ds.get("geometry_style") or "ornate_bevel")
    pal = ds["palette"]
    acc = hex_to_rgba(pal["accent_gold"])[:3]
    acc_hi = hex_to_rgba(pal["accent_gold_bright"])[:3]
    metal = hex_to_rgba(pal["border_metal"])[:3]
    deep = hex_to_rgba(pal["panel_bg_deep"])[:3]
    ss = 1 if gstyle == "pixel_crisp" else 4
    sw, sh = w * ss, h * ss
    xs = (np.arange(sw, dtype=np.float32) + 0.5) / ss
    ys = (np.arange(sh, dtype=np.float32) + 0.5) / ss
    px, py = np.meshgrid(xs, ys)
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)
    mid = h / 2.0

    def _cov(dist: np.ndarray) -> np.ndarray:
        return (dist <= 0.0).astype(np.float32) if gstyle == "pixel_crisp" else np.clip(0.5 - dist / 0.75, 0.0, 1.0)

    if gstyle == "flat_minimal":
        d_line = _box_sdf(px, py, 4.0, mid - 1.0, w - 4.0, mid + 1.0, 0.5, gstyle)
        _composite_rgba(canvas, _cov(d_line), metal + (215,))
        return _downsample_premul_ss(canvas, w, h, ss)

    d_outer = _box_sdf(px, py, 8.0, mid - 2.0, w - 8.0, mid + 2.0, 1.5, gstyle)
    _composite_rgba(canvas, _cov(d_outer), metal + (230,))
    d_inner = _box_sdf(px, py, 12.0, mid - 1.0, w - 12.0, mid + 1.0, 0.5, gstyle)
    _composite_rgba(canvas, _cov(d_inner), acc + (245,))
    if gstyle != "pixel_crisp":
        d_hl = _box_sdf(px, py, 16.0, mid - 1.5, w - 16.0, mid - 0.5, 0.0, gstyle)
        _composite_rgba(canvas, _cov(d_hl), acc_hi + (185,))
    im = _downsample_premul_ss(canvas, w, h, ss)
    draw = ImageDraw.Draw(im)
    _draw_corner_emblem(draw, 14, int(mid), 5, acc, acc_hi, deep, gstyle)
    _draw_corner_emblem(draw, w - 15, int(mid), 5, acc, acc_hi, deep, gstyle)
    return im


def _render_selection_indicator(size: tuple[int, int], ds: dict[str, Any]) -> Image.Image:
    w, h = int(size[0]), int(size[1])
    gstyle = str(ds.get("geometry_style") or "ornate_bevel")
    pal = ds["palette"]
    acc = hex_to_rgba(pal["accent_gold"])[:3]
    acc_hi = hex_to_rgba(pal["accent_gold_bright"])[:3]
    deep = hex_to_rgba(pal["panel_bg_deep"])[:3]
    ss = 1 if gstyle == "pixel_crisp" else 4
    sw, sh = w * ss, h * ss
    xs = (np.arange(sw, dtype=np.float32) + 0.5) / ss
    ys = (np.arange(sh, dtype=np.float32) + 0.5) / ss
    px, py = np.meshgrid(xs, ys)
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)
    cx, cy = w / 2.0, h / 2.0
    r = max(3.0, min(w, h) / 2.0 - 3.0)

    def _cov(dist: np.ndarray) -> np.ndarray:
        return (dist <= 0.0).astype(np.float32) if gstyle == "pixel_crisp" else np.clip(0.5 - dist / 0.75, 0.0, 1.0)

    if gstyle == "soft_rounded":
        d1 = np.hypot(px - cx, py - cy) - r
        d2 = np.hypot(px - cx, py - cy) - max(2.0, r - 4.0)
    elif gstyle in ("flat_minimal", "pixel_crisp", "tactical_chamfer"):
        rad = max(2.0, r * 0.45) if gstyle == "tactical_chamfer" else 0.0
        d1 = _box_sdf(px, py, cx - r, cy - r, cx + r, cy + r, rad, gstyle)
        r2 = max(2.0, r - 4.0)
        d2 = _box_sdf(px, py, cx - r2, cy - r2, cx + r2, cy + r2, rad * 0.6, gstyle)
    else:
        # Crisp 45-degree diamond SDF
        d1 = (np.abs(px - cx) + np.abs(py - cy) - r) * 0.70710678
        d2 = (np.abs(px - cx) + np.abs(py - cy) - max(2.0, r - 4.0)) * 0.70710678

    _composite_rgba(canvas, _cov(d1), deep + (255,))
    _composite_rgba(canvas, _cov(d1 + 1.2), acc + (255,))
    _composite_rgba(canvas, _cov(d2), acc_hi + (255,))
    return _downsample_premul_ss(canvas, w, h, ss)


def _render_bar_frame(size: tuple[int, int], ds: dict[str, Any]) -> Image.Image:
    w, h = int(size[0]), int(size[1])
    gstyle = str(ds.get("geometry_style") or "ornate_bevel")
    pal = ds["palette"]
    deep = hex_to_rgba(pal["panel_bg_deep"])[:3]
    metal = hex_to_rgba(pal["border_metal"])[:3]
    acc = hex_to_rgba(pal["accent_gold"])[:3]
    acc_hi = hex_to_rgba(pal["accent_gold_bright"])[:3]
    ss = 1 if gstyle == "pixel_crisp" else 4
    sw, sh = w * ss, h * ss
    xs = (np.arange(sw, dtype=np.float32) + 0.5) / ss
    ys = (np.arange(sh, dtype=np.float32) + 0.5) / ss
    px, py = np.meshgrid(xs, ys)
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)
    rad = float(_shape_radius(gstyle, 4 if gstyle == "flat_minimal" else 6))

    def _cov(dist: np.ndarray) -> np.ndarray:
        return (dist <= 0.0).astype(np.float32) if gstyle == "pixel_crisp" else np.clip(0.5 - dist / 0.75, 0.0, 1.0)

    if gstyle == "flat_minimal":
        d0 = _box_sdf(px, py, 1.0, 2.0, w - 1.0, h - 2.0, rad, gstyle)
        d1 = _box_sdf(px, py, 3.0, 4.0, w - 3.0, h - 4.0, max(0.0, rad - 1.5), gstyle)
        _composite_rgba(canvas, _cov(d0), metal + (245,))
        _composite_rgba(canvas, _cov(d1), deep + (255,))
        return _downsample_premul_ss(canvas, w, h, ss)

    d0 = _box_sdf(px, py, 1.0, 2.0, w - 1.0, h - 2.0, rad, gstyle)
    d1 = _box_sdf(px, py, 3.0, 4.0, w - 3.0, h - 4.0, max(1.0, rad - 1.5), gstyle)
    d2 = _box_sdf(px, py, 4.0, 5.0, w - 4.0, h - 5.0, max(1.0, rad - 2.0), gstyle)
    _composite_rgba(canvas, _cov(d0), (8, 10, 14, 255))
    _composite_rgba(canvas, _cov(d0 + 1.0), metal + (255,))
    _composite_rgba(canvas, _cov(d1), acc + (225,))
    _composite_rgba(canvas, _cov(d2), deep + (255,))
    im = _downsample_premul_ss(canvas, w, h, ss)
    draw = ImageDraw.Draw(im)
    _draw_corner_emblem(draw, 8, h // 2, 3, acc, acc_hi, deep, gstyle)
    _draw_corner_emblem(draw, w - 9, h // 2, 3, acc, acc_hi, deep, gstyle)
    return im


def _render_bar_fill(size: tuple[int, int], pal_key: str, ds: dict[str, Any]) -> Image.Image:
    """Render edge-to-edge vital bar fill with ZERO outer transparent padding so TextureProgressBar fills cleanly."""
    w, h = int(size[0]), int(size[1])
    gstyle = str(ds.get("geometry_style") or "ornate_bevel")
    pal = ds["palette"]
    base = hex_to_rgba(pal.get(pal_key) or pal["accent_gold"])[:3]
    hi = _mix_oklab_rgb(base, (255, 250, 238), 0.42)
    lo = _mix_oklab_rgb(base, (12, 12, 18), 0.42)

    base_lab = _rgb01_to_oklab_arr(np.array([base[0] / 255.0, base[1] / 255.0, base[2] / 255.0], dtype=np.float32))
    hi_lab = _rgb01_to_oklab_arr(np.array([hi[0] / 255.0, hi[1] / 255.0, hi[2] / 255.0], dtype=np.float32))
    lo_lab = _rgb01_to_oklab_arr(np.array([lo[0] / 255.0, lo[1] / 255.0, lo[2] / 255.0], dtype=np.float32))

    ts = np.linspace(0.0, 1.0, max(1, h), dtype=np.float32)
    row_labs = np.zeros((h, 3), dtype=np.float32)
    if gstyle == "pixel_crisp":
        for y, t in enumerate(ts):
            row_labs[y] = hi_lab if t < 0.22 else (base_lab if t < 0.72 else lo_lab)
    elif gstyle == "flat_minimal":
        row_labs[:] = base_lab
    else:
        for y, t in enumerate(ts):
            if t < 0.35:
                u = t / 0.35
                row_labs[y] = hi_lab * (1.0 - u) + base_lab * u
            else:
                u = (t - 0.35) / 0.65
                row_labs[y] = base_lab * (1.0 - u) + lo_lab * u

    row_rgb = np.clip(np.rint(_oklab_to_rgb01_arr(row_labs) * 255.0), 0, 255).astype(np.uint8)
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[:, :, :3] = row_rgb[:, None, :]
    arr[:, :, 3] = 255
    out = Image.fromarray(arr, "RGBA")
    if gstyle not in ("flat_minimal", "pixel_crisp") and h >= 6:
        draw = ImageDraw.Draw(out)
        draw.line([(0, 1), (w - 1, 1)], fill=hi + (225,), width=1)
    return out


def render_structural_components(
    kit_dir: Path,
    design_system: dict[str, Any],
    *,
    surface_texture_path: Path | None = None,
    only_ids: set[str] | None = None,
) -> list[str]:
    """Render all (or selected) 9-slice-clean UI structural components driven by design_system."""
    ds = design_system
    margins_map = ds.get("nine_slice_margins", {})
    surface_im: Image.Image | None = None
    if surface_texture_path and surface_texture_path.is_file():
        with Image.open(surface_texture_path) as raw_tex:
            surface_im = raw_tex.convert("RGB")

    rendered: list[str] = []
    for spec in STRUCTURAL_SPEC:
        cid = spec["id"]
        if only_ids is not None and cid not in only_ids:
            continue
        out_path = kit_dir / spec["rel"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sz = (int(spec["size"][0]), int(spec["size"][1]))
        m = list(margins_map.get(spec["margin_key"] or "", [16, 16, 16, 16]))

        if cid == "panel_window":
            im = _render_framed_panel(sz, m, ds, bg_hex_key="panel_bg", border_width=6, corner_accent=True, surface_texture=surface_im, seed=11)
        elif cid == "panel_sub":
            im = _render_framed_panel(sz, m, ds, bg_hex_key="panel_sub_bg", border_width=4, corner_accent=False, surface_texture=surface_im, seed=22)
        elif cid == "panel_tooltip":
            im = _render_framed_panel(sz, m, ds, bg_hex_key="panel_bg_deep", border_width=4, corner_accent=True, glow_alpha=70, surface_texture=surface_im, seed=33)
        elif cid == "frame_header":
            im = _render_framed_panel(sz, m, ds, bg_hex_key="panel_sub_bg", border_width=4, corner_accent=True, glow_alpha=55, surface_texture=surface_im, seed=44)
        elif cid == "separator_ornate":
            im = _render_separator(sz, ds)
        elif cid.startswith("slot_"):
            im = _render_slot(sz, cid.split("_", 1)[1], ds, surface_texture=surface_im)
        elif cid.startswith("button_"):
            im = _render_button(sz, cid.split("_", 1)[1], ds, surface_texture=surface_im)
        elif cid.startswith("tab_"):
            im = _render_tab(sz, cid.split("_", 1)[1], ds, surface_texture=surface_im)
        elif cid == "selection_indicator":
            im = _render_selection_indicator(sz, ds)
        elif cid == "bar_frame":
            im = _render_bar_frame(sz, ds)
        elif cid == "bar_fill_health":
            im = _render_bar_fill(sz, "vital_1", ds)
        elif cid == "bar_fill_stamina":
            im = _render_bar_fill(sz, "vital_2", ds)
        elif cid == "bar_fill_mana":
            im = _render_bar_fill(sz, "vital_3", ds)
        else:
            continue

        im.save(out_path, "PNG")
        rendered.append(cid)
    return rendered


def render_procedural_fallback_icons(
    kit_dir: Path,
    design_system: dict[str, Any],
    icons: list[dict[str, Any]],
    *,
    only_ids: set[str] | None = None,
) -> list[str]:
    """Render shape-driven fallback icons when GPU icon generation is intentionally disabled."""
    pal = design_system["palette"]
    acc = hex_to_rgba(pal["accent_gold"])[:3]
    acc_hi = hex_to_rgba(pal["accent_gold_bright"])[:3]
    metal = hex_to_rgba(pal["border_metal"])[:3]
    deep = hex_to_rgba(pal["panel_bg_deep"])[:3]
    v1 = hex_to_rgba(pal.get("vital_1") or "#B9323B")[:3]
    v2 = hex_to_rgba(pal.get("vital_2") or "#2F8E57")[:3]
    v3 = hex_to_rgba(pal.get("vital_3") or "#2E6FB8")[:3]
    size = int(design_system.get("icons", {}).get("size", 128))
    cx, cy = size // 2, size // 2
    s = size / 128.0

    icons_dir = kit_dir / "assets" / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[str] = []

    for icon in icons:
        cid = icon["id"]
        if only_ids is not None and cid not in only_ids:
            continue
        shape = str(icon.get("fallback_shape") or "emblem").lower()
        im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)

        if shape == "blade":
            d.polygon([(int(34 * s), int(94 * s)), (int(88 * s), int(26 * s)), (int(100 * s), int(24 * s)), (int(96 * s), int(38 * s)), (int(44 * s), int(98 * s))], fill=(182, 194, 210, 255), outline=deep + (255,))
            d.line([(int(36 * s), int(76 * s)), (int(56 * s), int(96 * s))], fill=acc + (255,), width=max(4, int(7 * s)))
            d.line([(int(24 * s), int(102 * s)), (int(40 * s), int(86 * s))], fill=metal + (255,), width=max(4, int(6 * s)))
            d.ellipse((int(20 * s), int(98 * s), int(30 * s), int(108 * s)), fill=v1 + (255,), outline=acc_hi + (255,))
        elif shape == "rifle":
            d.polygon([(int(22 * s), int(62 * s)), (int(98 * s), int(46 * s)), (int(106 * s), int(56 * s)), (int(66 * s), int(74 * s)), (int(56 * s), int(94 * s)), (int(38 * s), int(94 * s)), (int(44 * s), int(74 * s)), (int(22 * s), int(76 * s))], fill=metal + (255,), outline=acc + (255,))
            d.rectangle((int(54 * s), int(54 * s), int(92 * s), int(62 * s)), fill=acc_hi + (255,))
        elif shape == "shield":
            pts = [(int(30 * s), int(26 * s)), (int(98 * s), int(26 * s)), (int(98 * s), int(70 * s)), (cx, int(106 * s)), (int(30 * s), int(70 * s))]
            d.polygon(pts, fill=metal + (255,), outline=acc + (255,))
            d.ellipse((cx - int(14 * s), cy - int(12 * s), cx + int(14 * s), cy + int(16 * s)), fill=acc + (255,), outline=acc_hi + (255,))
        elif shape == "helm":
            d.pieslice((int(28 * s), int(22 * s), int(100 * s), int(104 * s)), 180, 360, fill=(145, 155, 170, 255), outline=acc + (255,))
            d.rectangle((int(32 * s), int(58 * s), int(96 * s), int(98 * s)), fill=(120, 128, 142, 255), outline=acc + (255,))
            d.rectangle((int(44 * s), int(64 * s), int(84 * s), int(78 * s)), fill=deep + (255,))
        elif shape == "plate":
            d.polygon([(int(30 * s), int(30 * s)), (int(98 * s), int(30 * s)), (int(104 * s), int(62 * s)), (int(88 * s), int(102 * s)), (int(40 * s), int(102 * s)), (int(24 * s), int(62 * s))], fill=metal + (255,), outline=acc + (255,))
            d.line([(cx, int(34 * s)), (cx, int(98 * s))], fill=acc_hi + (255,), width=max(2, int(4 * s)))
        elif shape in ("flask", "flask_blue"):
            liq = v1 if shape == "flask" else v3
            d.ellipse((int(32 * s), int(44 * s), int(96 * s), int(106 * s)), fill=liq + (245,), outline=acc_hi + (255,), width=max(2, int(3 * s)))
            d.rectangle((int(52 * s), int(24 * s), int(76 * s), int(48 * s)), fill=(180, 195, 215, 230), outline=acc + (255,))
            d.rectangle((int(54 * s), int(18 * s), int(74 * s), int(28 * s)), fill=metal + (255,))
        elif shape == "cell":
            d.rounded_rectangle((int(40 * s), int(24 * s), int(88 * s), int(104 * s)), radius=8, fill=metal + (255,), outline=acc + (255,), width=2)
            d.rectangle((int(48 * s), int(38 * s), int(80 * s), int(90 * s)), fill=v3 + (245,), outline=acc_hi + (255,))
        elif shape == "chip":
            d.rectangle((int(32 * s), int(32 * s), int(96 * s), int(96 * s)), fill=metal + (255,), outline=acc + (255,), width=2)
            d.rectangle((int(46 * s), int(46 * s), int(82 * s), int(82 * s)), fill=v3 + (255,), outline=acc_hi + (255,))
        elif shape == "core":
            d.ellipse((int(26 * s), int(26 * s), int(102 * s), int(102 * s)), outline=acc + (255,), width=max(4, int(6 * s)))
            d.ellipse((int(42 * s), int(42 * s), int(86 * s), int(86 * s)), fill=v3 + (245,), outline=acc_hi + (255,), width=2)
        elif shape == "ring":
            d.ellipse((int(30 * s), int(34 * s), int(98 * s), int(102 * s)), outline=acc + (255,), width=max(8, int(13 * s)))
            d.polygon([(cx, int(20 * s)), (cx + int(14 * s), int(34 * s)), (cx, int(46 * s)), (cx - int(14 * s), int(34 * s))], fill=v1 + (255,), outline=acc_hi + (255,))
        elif shape == "amulet":
            d.arc((int(36 * s), int(16 * s), int(92 * s), int(64 * s)), 180, 360, fill=acc + (255,), width=max(3, int(4 * s)))
            d.ellipse((int(36 * s), int(44 * s), int(92 * s), int(102 * s)), fill=acc + (255,), outline=acc_hi + (255,))
            d.ellipse((int(48 * s), int(56 * s), int(80 * s), int(90 * s)), fill=v3 + (255,))
        elif shape == "scroll":
            d.rounded_rectangle((int(30 * s), int(30 * s), int(98 * s), int(98 * s)), radius=10, fill=(214, 194, 156, 255), outline=metal + (255,), width=3)
            d.line([(int(32 * s), cy), (int(96 * s), cy)], fill=v1 + (255,), width=max(4, int(7 * s)))
            d.ellipse((cx - int(11 * s), cy - int(11 * s), cx + int(11 * s), cy + int(11 * s)), fill=v1 + (255,), outline=acc_hi + (255,))
        elif shape == "boots":
            d.polygon([(int(34 * s), int(26 * s)), (int(66 * s), int(26 * s)), (int(68 * s), int(76 * s)), (int(98 * s), int(84 * s)), (int(98 * s), int(102 * s)), (int(34 * s), int(102 * s))], fill=metal + (255,), outline=acc + (255,))
        elif shape == "crystal":
            d.polygon([(cx, int(18 * s)), (int(96 * s), int(46 * s)), (int(84 * s), int(102 * s)), (int(44 * s), int(102 * s)), (int(32 * s), int(46 * s))], fill=v2 + (255,), outline=acc_hi + (255,))
        elif shape == "pouch":
            d.ellipse((int(30 * s), int(42 * s), int(98 * s), int(106 * s)), fill=metal + (255,), outline=deep + (255,), width=2)
            d.polygon([(int(46 * s), int(22 * s)), (int(82 * s), int(22 * s)), (int(74 * s), int(46 * s)), (int(54 * s), int(46 * s))], fill=metal + (255,))
            d.ellipse((int(70 * s), int(84 * s), int(92 * s), int(106 * s)), fill=acc_hi + (255,), outline=acc + (255,))
        else:
            d.polygon([(cx, int(20 * s)), (int(102 * s), cy), (cx, int(108 * s)), (int(26 * s), cy)], fill=metal + (255,), outline=acc_hi + (255,))
            d.ellipse((cx - int(16 * s), cy - int(16 * s), cx + int(16 * s), cy + int(16 * s)), fill=acc + (255,))

        im.save(icons_dir / f"{cid}.png", "PNG")
        rendered.append(cid)
    return rendered


# --- Kit Lifecycle, QA, Review Separation, & Versioning ---

def _build_initial_components(
    ds: dict[str, Any],
    icons_spec: list[dict[str, Any]],
    generate_icons: bool,
) -> list[dict[str, Any]]:
    margins = ds.get("nine_slice_margins", {})
    comps: list[dict[str, Any]] = []
    for spec in STRUCTURAL_SPEC:
        mk = spec.get("margin_key")
        m_val = list(margins.get(mk, [0, 0, 0, 0])) if mk else [0, 0, 0, 0]
        comps.append({
            "id": spec["id"],
            "name": spec["name"],
            "group": spec["group"],
            "kind": "structural",
            "file": spec["rel"],
            "width": int(spec["size"][0]),
            "height": int(spec["size"][1]),
            "nine_slice_margins": m_val,
            "state": spec.get("state"),
            "status": "ready",
            "review_state": "pending",
            "review_note": "",
            "review_updated_by": None,
            "review_updated_at": None,
            "approval_source": None,
            "agent_recommendation": None,
            "qa_score": None,
            "qa_grade": None,
            "qa_flags": [],
        })
    icon_sz = int(ds.get("icons", {}).get("size", 128))
    for icon in icons_spec:
        cid = validate_safe_id(str(icon.get("id") or ""), "icon.id")
        comps.append({
            "id": cid,
            "name": str(icon.get("name") or cid),
            "group": "icons",
            "kind": "icon",
            "category": str(icon.get("category") or "general"),
            "rarity": str(icon.get("rarity") or "Common"),
            "count": int(icon.get("count") or 1),
            "fallback_shape": str(icon.get("fallback_shape") or "emblem"),
            "stats": str(icon.get("stats") or ""),
            "lore": str(icon.get("lore") or ""),
            "prompt": str(icon.get("prompt") or icon.get("name") or cid),
            "file": f"assets/icons/{cid}.png",
            "width": icon_sz,
            "height": icon_sz,
            "nine_slice_margins": [0, 0, 0, 0],
            "state": None,
            "status": "queued" if generate_icons else "ready",
            "review_state": "pending",
            "review_note": "",
            "review_updated_by": None,
            "review_updated_at": None,
            "approval_source": None,
            "agent_recommendation": None,
            "qa_score": None,
            "qa_grade": None,
            "qa_flags": [],
        })
    return comps


def run_ui_kit_qa(kit_dir: Path, kit: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic QA checks on component PNGs, 9-slice bands, button states, and WCAG contrast."""
    ds = kit.get("design_system") or {}
    pal = ds.get("palette") or {}
    has_surf_tex = bool(kit.get("surface_texture"))
    text_contrast: float | None = None
    try:
        if pal.get("text_primary") and pal.get("panel_bg"):
            text_contrast = wcag_contrast_ratio(str(pal["text_primary"]), str(pal["panel_bg"]))
    except Exception:
        text_contrast = None

    loaded_rgba: dict[str, np.ndarray] = {}
    scores: list[int] = []
    for comp in kit.get("components", []):
        rel = str(comp.get("file") or "")
        fpath = (kit_dir / rel).resolve()
        if not fpath.is_file():
            comp["qa_score"] = 0
            comp["qa_grade"] = "F"
            comp["qa_flags"] = ["missing_file"]
            continue

        flags: list[str] = []
        score = 100
        try:
            with Image.open(fpath) as im:
                rgba = im.convert("RGBA")
                w, h = rgba.size
                comp["width"] = w
                comp["height"] = h
                arr = np.asarray(rgba)
        except Exception:
            comp["qa_score"] = 0
            comp["qa_grade"] = "F"
            comp["qa_flags"] = ["unreadable_png"]
            continue

        cid = str(comp.get("id") or "")
        loaded_rgba[cid] = arr
        alpha = arr[:, :, 3]
        fg_pct = float((alpha > 20).mean()) * 100.0
        if fg_pct < 2.0:
            flags.append("empty_foreground")
            score -= 60

        ml, mt, mr, mb = (int(x) for x in (comp.get("nine_slice_margins") or [0, 0, 0, 0]))
        if ml < 0 or mt < 0 or mr < 0 or mb < 0 or (ml + mr >= w) or (mt + mb >= h):
            flags.append("invalid_nine_slice_margins")
            score -= 50
        elif (
            comp.get("kind") == "structural"
            and (ml + mr + mt + mb) > 0
            and not cid.startswith("bar_fill_")
            and not has_surf_tex
            and (w - mr - ml) >= 12
            and (h - mb - mt) >= 12
        ):
            center_rgb = arr[mt + 2 : h - mb - 2, ml + 2 : w - mr - 2, :3].astype(np.float32)
            if center_rgb.shape[0] >= 4 and center_rgb.shape[1] >= 4:
                horiz_spike = float(np.percentile(np.abs(np.diff(center_rgb, axis=1)), 99))
                if horiz_spike > 20.0:
                    flags.append("stretch_band_artifact")
                    score -= 20

        if cid == "panel_window" and text_contrast is not None and text_contrast < 4.5:
            flags.append("low_text_contrast")
            score -= 20

        if comp.get("kind") == "icon":
            edge_fg = bool(
                (alpha[0, :] > 24).any()
                or (alpha[-1, :] > 24).any()
                or (alpha[:, 0] > 24).any()
                or (alpha[:, -1] > 24).any()
            )
            if edge_fg:
                flags.append("icon_edge_clipped")
                score -= 20
            if fg_pct > 82.0:
                flags.append("icon_missing_transparency")
                score -= 30

        score = max(0, min(100, score))
        comp["qa_score"] = score
        comp["qa_grade"] = "A" if score >= 90 else ("B" if score >= 75 else ("C" if score >= 60 else "D"))
        comp["qa_flags"] = flags
        comp["human_review_required"] = True

    # Cross-check interactive button states in perceptual OKLab against button_normal
    btn_norm = loaded_rgba.get("button_normal")
    min_btn_de: float | None = None
    if btn_norm is not None:
        norm_lab = _rgb01_to_oklab_arr(btn_norm[:, :, :3].astype(np.float32) / 255.0)
        norm_a = btn_norm[:, :, 3] > 24
        for comp in kit.get("components", []):
            cid = str(comp.get("id") or "")
            if cid not in ("button_hover", "button_pressed", "button_disabled"):
                continue
            st_arr = loaded_rgba.get(cid)
            if st_arr is None or st_arr.shape != btn_norm.shape:
                continue
            st_lab = _rgb01_to_oklab_arr(st_arr[:, :, :3].astype(np.float32) / 255.0)
            fg_m = norm_a | (st_arr[:, :, 3] > 24)
            if fg_m.any():
                diff_lab = (st_lab[fg_m] - norm_lab[fg_m]) * 100.0
                da = np.abs(st_arr[fg_m, 3].astype(np.float32) - btn_norm[fg_m, 3].astype(np.float32)) / 255.0 * 35.0
                de = float(np.mean(np.sqrt(np.sum(diff_lab * diff_lab, axis=1) + da * da)))
                min_btn_de = de if min_btn_de is None else min(min_btn_de, de)
                if de < 1.8 and "indistinguishable_button_states" not in comp.get("qa_flags", []):
                    comp["qa_flags"].append("indistinguishable_button_states")
                    comp["qa_score"] = max(0, int(comp["qa_score"]) - 20)
                    s_val = int(comp["qa_score"])
                    comp["qa_grade"] = "A" if s_val >= 90 else ("B" if s_val >= 75 else ("C" if s_val >= 60 else "D"))

    for comp in kit.get("components", []):
        if comp.get("qa_score") is not None:
            scores.append(int(comp["qa_score"]))

    kit["qa_summary"] = {
        "checked_at": _now_iso(),
        "avg_score": round(sum(scores) / max(1, len(scores)), 1),
        "components_checked": len(scores),
        "flagged_count": sum(1 for c in kit.get("components", []) if c.get("qa_flags")),
        "text_contrast_ratio": text_contrast,
        "min_button_state_delta_e": round(min_btn_de, 2) if min_btn_de is not None else None,
    }
    return kit


def _sync_review_counts(kit: dict[str, Any]) -> dict[str, Any]:
    counts = {"pending": 0, "approved": 0, "rejected": 0}
    for comp in kit.get("components", []):
        st = str(comp.get("review_state") or "pending")
        if st in counts:
            counts[st] += 1
    kit["review_counts"] = counts
    return kit


def write_kit_manifest(kit_dir: Path, kit: dict[str, Any]) -> Path:
    """Write engine-independent ui_manifest.json."""
    manifest = {
        "schema_version": 1,
        "kit_id": kit["id"],
        "name": kit["name"],
        "preset": kit["preset"],
        "default_layout": kit.get("default_layout") or "inventory",
        "geometry_style": kit.get("design_system", {}).get("geometry_style") or "soft_rounded",
        "project_id": kit.get("project_id"),
        "version": int(kit.get("current_version", 1)),
        "design_system": kit["design_system"],
        "ui_copy": kit.get("ui_copy", {}),
        "surface_texture": kit.get("surface_texture"),
        "assets": [
            {
                "id": c["id"],
                "name": c["name"],
                "group": c["group"],
                "kind": c["kind"],
                "category": c.get("category"),
                "rarity": c.get("rarity"),
                "count": c.get("count"),
                "stats": c.get("stats"),
                "lore": c.get("lore"),
                "file": c["file"],
                "width": c["width"],
                "height": c["height"],
                "nine_slice_margins": c["nine_slice_margins"],
                "state": c.get("state"),
                "status": c["status"],
                "review_state": c["review_state"],
                "qa_score": c.get("qa_score"),
            }
            for c in kit.get("components", [])
        ],
        "generated_at": kit.get("updated_at"),
    }
    mpath = kit_dir / "ui_manifest.json"
    _write_json_atomic(mpath, manifest)
    return mpath


def _hydrate_kit(kits_root: Path, data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    out.setdefault("default_layout", "inventory")
    kid = out["id"]
    kdir = safe_kit_dir(kits_root, kid)
    v_tag = int(out.get("current_version", 1))
    for comp in out.get("components", []):
        rel = str(comp.get("file") or "")
        comp["preview_url"] = f"/api/ui_kits/{kid}/assets/{rel}?v={v_tag}" if rel else ""
    if out.get("surface_texture"):
        out["surface_texture_url"] = f"/api/ui_kits/{kid}/assets/{out['surface_texture']}?v={v_tag}"
    versions_dir = kdir / "versions"
    ver_list: list[dict[str, Any]] = []
    if versions_dir.is_dir():
        for vdir in sorted(versions_dir.iterdir(), key=lambda p: p.name):
            meta_p = vdir / "version.json"
            if meta_p.is_file():
                try:
                    ver_list.append(json.loads(meta_p.read_text(encoding="utf-8")))
                except Exception:
                    continue
    out["versions"] = ver_list
    _sync_review_counts(out)
    return out


def create_ui_kit(
    kits_root: Path,
    *,
    presets_dir: Path,
    custom_presets_dir: Path | None = None,
    name: str,
    preset: str = "custom",
    kit_id: str | None = None,
    description: str = "",
    project_id: str = "",
    design_system_overrides: dict[str, Any] | None = None,
    ui_copy_overrides: dict[str, Any] | None = None,
    custom_icons: list[dict[str, Any]] | None = None,
    surface_texture_prompt: str | None = None,
    default_layout: str | None = None,
    generate_icons: bool = True,
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("UI kit name is required")
    preset_cfg = load_preset(presets_dir, preset, custom_presets_dir=custom_presets_dir)
    ds = normalize_design_system(preset_cfg["default_design_system"], design_system_overrides)
    if design_system_overrides and design_system_overrides.get("geometry_style") and not (
        isinstance(design_system_overrides.get("textures"), dict) and design_system_overrides["textures"].get("icon_profile")
    ):
        if ds["geometry_style"] == "pixel_crisp":
            ds.setdefault("textures", {})["icon_profile"] = "pixel_ui_icon.json"
        elif preset_cfg["id"] == "custom":
            ds.setdefault("textures", {})["icon_profile"] = "custom_ui_icon.json"

    ui_copy = _normalize_ui_copy(preset_cfg.get("ui_copy") or {}, ui_copy_overrides)
    raw_icons = custom_icons if custom_icons is not None else (preset_cfg.get("default_icons") or [])
    icons_spec = _normalize_icons_spec(list(raw_icons))

    eff_layout = str(default_layout if default_layout is not None else preset_cfg.get("default_layout") or "inventory").strip().lower()
    if eff_layout not in ALLOWED_SCREEN_LAYOUTS:
        raise ValueError(f"Unsupported default_layout: {eff_layout!r}; allowed: {sorted(ALLOWED_SCREEN_LAYOUTS)}")

    eff_surface_prompt = str(
        surface_texture_prompt if surface_texture_prompt is not None else preset_cfg.get("surface_texture_prompt") or ""
    ).strip()

    kits_root.mkdir(parents=True, exist_ok=True)
    if kit_id is not None and str(kit_id).strip():
        kid = validate_safe_id(kit_id, "kit_id")
        kdir = safe_kit_dir(kits_root, kid)
        if (kdir / "ui_kit.json").exists():
            raise FileExistsError(f"UI kit already exists: {kid}")
    else:
        base_slug = sanitize_kit_slug(clean_name)
        kid = base_slug
        suffix = 2
        while (safe_kit_dir(kits_root, kid) / "ui_kit.json").exists():
            kid = f"{base_slug}_{suffix}"
            suffix += 1
        kdir = safe_kit_dir(kits_root, kid)

    kdir.mkdir(parents=True, exist_ok=True)
    now = _now_iso()
    needs_gpu = bool(generate_icons and (len(icons_spec) > 0 or bool(eff_surface_prompt)))
    render_structural_components(kdir, ds)
    if not generate_icons and icons_spec:
        render_procedural_fallback_icons(kdir, ds, icons_spec)

    kit_data: dict[str, Any] = {
        "schema_version": 1,
        "id": kid,
        "name": clean_name,
        "preset": preset_cfg["id"],
        "default_layout": eff_layout,
        "description": str(description or preset_cfg.get("description") or "").strip(),
        "project_id": str(project_id or "").strip() or None,
        "status": "queued" if needs_gpu else "ready",
        "current_version": 1,
        "design_system": ds,
        "ui_copy": ui_copy,
        "surface_texture_prompt": eff_surface_prompt,
        "surface_texture": None,
        "components": _build_initial_components(ds, icons_spec, generate_icons=generate_icons),
        "gpu_timings": None,
        "created_at": now,
        "updated_at": now,
    }
    if not needs_gpu:
        run_ui_kit_qa(kdir, kit_data)
    _sync_review_counts(kit_data)
    _write_json_atomic(kdir / "ui_kit.json", kit_data)
    write_kit_manifest(kdir, kit_data)
    return _hydrate_kit(kits_root, kit_data)


def get_ui_kit(kits_root: Path, kit_id: str) -> dict[str, Any] | None:
    kdir = safe_kit_dir(kits_root, kit_id)
    kfile = kdir / "ui_kit.json"
    if not kfile.is_file():
        return None
    data = json.loads(kfile.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or kit_id)
    return _hydrate_kit(kits_root, data)


def list_ui_kits(kits_root: Path, project_id: str = "") -> list[dict[str, Any]]:
    if not kits_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for kdir in kits_root.iterdir():
        if not kdir.is_dir():
            continue
        kfile = kdir / "ui_kit.json"
        if not kfile.is_file():
            continue
        try:
            data = json.loads(kfile.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if project_id and str(data.get("project_id") or "") != project_id:
                continue
            data["id"] = str(data.get("id") or kdir.name)
            out.append(_hydrate_kit(kits_root, data))
        except Exception:
            continue
    out.sort(key=lambda item: (str(item.get("updated_at") or ""), str(item.get("id") or "")), reverse=True)
    return out


def save_ui_kit_raw(kits_root: Path, kit_data: dict[str, Any]) -> dict[str, Any]:
    kdir = safe_kit_dir(kits_root, kit_data["id"])
    clean = {k: v for k, v in kit_data.items() if k not in ("versions", "surface_texture_url")}
    for c in clean.get("components", []):
        c.pop("preview_url", None)
    clean["updated_at"] = _now_iso()
    _sync_review_counts(clean)
    _write_json_atomic(kdir / "ui_kit.json", clean)
    write_kit_manifest(kdir, clean)
    return _hydrate_kit(kits_root, clean)


def snapshot_kit_version(kit_dir: Path, kit_data: dict[str, Any], reason: str) -> dict[str, Any]:
    """Snapshot current kit assets & design system into versions/v<N>/ before mutating."""
    ver_num = int(kit_data.get("current_version", 1))
    v_label = f"v{ver_num}"
    vdir = kit_dir / "versions" / v_label
    if not vdir.exists():
        vdir.mkdir(parents=True, exist_ok=True)
        assets_src = kit_dir / "assets"
        if assets_src.is_dir():
            shutil.copytree(assets_src, vdir / "assets", dirs_exist_ok=True)
        first_icon = next((c["file"] for c in kit_data.get("components", []) if c["kind"] == "icon"), None)
        sample_rels = [
            "assets/panels/panel_window.png",
            "assets/buttons/button_normal.png",
            "assets/slots/slot_selected.png",
        ]
        if first_icon:
            sample_rels.append(first_icon)
        meta = {
            "version": ver_num,
            "label": v_label,
            "reason": reason,
            "created_at": _now_iso(),
            "design_system": copy.deepcopy(kit_data.get("design_system")),
            "sample_previews": [
                f"versions/{v_label}/{rel}" for rel in sample_rels if (vdir / rel).is_file()
            ],
        }
        _write_json_atomic(vdir / "version.json", meta)
    kit_data["current_version"] = ver_num + 1
    return kit_data


def revise_ui_kit_design(
    kits_root: Path,
    kit_id: str,
    *,
    design_system_patch: dict[str, Any] | None = None,
    ui_copy_patch: dict[str, Any] | None = None,
    component_ids: list[str] | None = None,
    prompt_overrides: dict[str, str] | None = None,
    surface_texture_prompt: str | None = None,
    default_layout: str | None = None,
    add_icons: list[dict[str, Any]] | None = None,
    remove_icon_ids: list[str] | None = None,
    regenerate_procedural: bool = True,
    reason: str = "User design revision",
) -> dict[str, Any]:
    existing = get_ui_kit(kits_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown UI kit: {kit_id}")
    if default_layout is not None:
        eff_layout = str(default_layout).strip().lower()
        if eff_layout not in ALLOWED_SCREEN_LAYOUTS:
            raise ValueError(f"Unsupported default_layout: {eff_layout!r}; allowed: {sorted(ALLOWED_SCREEN_LAYOUTS)}")
        existing["default_layout"] = eff_layout
    if surface_texture_prompt is not None:
        existing["surface_texture_prompt"] = str(surface_texture_prompt).strip()

    kdir = safe_kit_dir(kits_root, kit_id)
    snapshot_kit_version(kdir, existing, reason)

    merged_ds = normalize_design_system(existing["design_system"], design_system_patch)
    existing["design_system"] = merged_ds
    if ui_copy_patch:
        existing["ui_copy"] = _normalize_ui_copy(existing.get("ui_copy") or {}, ui_copy_patch)

    remove_set = {str(x).strip() for x in (remove_icon_ids or []) if str(x).strip()}
    if remove_set:
        struct_ids = {s["id"] for s in STRUCTURAL_SPEC}
        bad_rm = sorted(remove_set & struct_ids)
        if bad_rm:
            raise ValueError(f"Cannot remove required structural components: {bad_rm}")
        kept: list[dict[str, Any]] = []
        for comp in existing["components"]:
            if comp["kind"] == "icon" and comp["id"] in remove_set:
                old_p = kdir / str(comp.get("file") or "")
                if old_p.is_file():
                    old_p.unlink(missing_ok=True)
                continue
            kept.append(comp)
        existing["components"] = kept

    added_ids: set[str] = set()
    if add_icons:
        new_icons = _normalize_icons_spec(add_icons)
        existing_ids = {c["id"] for c in existing["components"]}
        for ni in new_icons:
            if ni["id"] in existing_ids:
                raise ValueError(f"Component ID already exists in kit: {ni['id']!r}")
            existing_ids.add(ni["id"])
        new_comps = _build_initial_components(merged_ds, new_icons, generate_icons=not regenerate_procedural)
        icon_only_comps = [c for c in new_comps if c["kind"] == "icon"]
        existing["components"].extend(icon_only_comps)
        added_ids.update(c["id"] for c in icon_only_comps)

    margins_map = merged_ds.get("nine_slice_margins", {})
    by_spec = {s["id"]: s for s in STRUCTURAL_SPEC}
    wanted = set(component_ids or []) | added_ids
    struct_to_render: set[str] = set()
    icon_targets: set[str] = set()
    icon_comps = []

    for comp in existing["components"]:
        cid = comp["id"]
        if cid in by_spec:
            mk = by_spec[cid].get("margin_key")
            if mk:
                comp["nine_slice_margins"] = list(margins_map.get(mk, comp["nine_slice_margins"]))
        if prompt_overrides and cid in prompt_overrides and comp["kind"] == "icon":
            comp["prompt"] = str(prompt_overrides[cid]).strip()
        if cid in wanted:
            comp["review_state"] = "pending"
            comp["review_note"] = ""
            comp["review_updated_by"] = None
            comp["review_updated_at"] = None
            comp["approval_source"] = None
            if comp["kind"] == "icon":
                icon_targets.add(cid)
            else:
                struct_to_render.add(cid)
        if comp["kind"] == "icon":
            icon_comps.append(comp)

    tex_rel = existing.get("surface_texture")
    tex_path = (kdir / tex_rel) if tex_rel else None
    if design_system_patch or struct_to_render or (regenerate_procedural and component_ids is None and not add_icons and not remove_icon_ids):
        render_structural_components(
            kdir,
            merged_ds,
            surface_texture_path=tex_path,
            only_ids=None if design_system_patch else (struct_to_render or None),
        )
    if icon_targets and not regenerate_procedural:
        for comp in existing["components"]:
            if comp["id"] in icon_targets:
                comp["status"] = "queued"
    elif icon_targets and regenerate_procedural:
        render_procedural_fallback_icons(kdir, merged_ds, icon_comps, only_ids=icon_targets)

    run_ui_kit_qa(kdir, existing)
    return save_ui_kit_raw(kits_root, existing)


def update_kit_component_review(
    kits_root: Path,
    kit_id: str,
    *,
    component_ids: list[str],
    state: str,
    note: str = "",
    updated_by: str = "user",
) -> dict[str, Any]:
    existing = get_ui_kit(kits_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown UI kit: {kit_id}")
    st = str(state or "").strip().lower()
    if st not in VALID_REVIEW_STATES:
        raise ValueError(f"Invalid review state: {state!r}")
    wanted = {str(x).strip() for x in component_ids if str(x).strip()}
    if not wanted:
        raise ValueError("Provide at least one componentId")
    known = {c["id"] for c in existing["components"]}
    unknown = sorted(wanted - known)
    if unknown:
        raise ValueError(f"Unknown component IDs: {unknown}")

    now = _now_iso()
    actor = str(updated_by or "user").strip()[:48]
    src = "human" if actor in ("user", "human") else "agent"
    for comp in existing["components"]:
        if comp["id"] in wanted:
            comp["review_state"] = st
            comp["review_note"] = str(note or "").strip()
            comp["review_updated_by"] = actor
            comp["review_updated_at"] = now
            comp["approval_source"] = src
    return save_ui_kit_raw(kits_root, existing)


def update_kit_component_recommendation(
    kits_root: Path,
    kit_id: str,
    *,
    component_ids: list[str],
    state: str,
    note: str = "",
    updated_by: str = "mcp_agent",
) -> dict[str, Any]:
    """Record non-authoritative AI-agent QA recommendation without changing human approval."""
    existing = get_ui_kit(kits_root, kit_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown UI kit: {kit_id}")
    st = str(state or "").strip().lower()
    if st not in VALID_RECOMMEND_STATES:
        raise ValueError(f"Invalid recommendation state: {state!r}")
    wanted = {str(x).strip() for x in component_ids if str(x).strip()}
    if not wanted:
        raise ValueError("Provide at least one componentId")
    known = {c["id"] for c in existing["components"]}
    unknown = sorted(wanted - known)
    if unknown:
        raise ValueError(f"Unknown component IDs: {unknown}")

    now = _now_iso()
    actor = str(updated_by or "mcp_agent").strip()[:48]
    for comp in existing["components"]:
        if comp["id"] in wanted:
            comp["agent_recommendation"] = {
                "state": st,
                "note": str(note or "").strip(),
                "updated_by": actor,
                "updated_at": now,
            }
    return save_ui_kit_raw(kits_root, existing)
