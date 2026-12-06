"""Slice 14 — Visual UI Layout Builder core (CRUD, templates, snapping, anchors, 9-slice renderer, QA)."""

from __future__ import annotations

import copy
import functools
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

from PIL import Image, ImageDraw, ImageFont

try:
    from studio_runtime import ui_kit
except ImportError:
    import ui_kit  # type: ignore[no-redef]

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$")

ALLOWED_ELEMENT_TYPES = (
    "panel",
    "vbox",
    "hbox",
    "grid_container",
    "margin_container",
    "button",
    "bar",
    "slot",
    "slot_grid",
    "label",
    "icon",
    "separator",
    "tab_bar",
)
INTERACTIVE_ELEMENT_TYPES = {"button", "slot", "slot_grid", "tab_bar"}
CONTAINER_ELEMENT_TYPES = {"panel", "vbox", "hbox", "grid_container", "margin_container"}
ALLOWED_TEMPLATES = ("hud", "inventory", "dialogue", "main_menu", "blank")
ALLOWED_ALIGN = ("left", "center", "right")
ALLOWED_LABEL_POSITIONS = ("overlay", "above", "left")

ANCHOR_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "top_left": (0.0, 0.0, 0.0, 0.0),
    "top_center": (0.5, 0.0, 0.5, 0.0),
    "top_right": (1.0, 0.0, 1.0, 0.0),
    "center_left": (0.0, 0.5, 0.0, 0.5),
    "center": (0.5, 0.5, 0.5, 0.5),
    "center_right": (1.0, 0.5, 1.0, 0.5),
    "bottom_left": (0.0, 1.0, 0.0, 1.0),
    "bottom_center": (0.5, 1.0, 0.5, 1.0),
    "bottom_right": (1.0, 1.0, 1.0, 1.0),
    "full_rect": (0.0, 0.0, 1.0, 1.0),
}

DEFAULT_VIEWPORT_CHECKS: tuple[tuple[int, int], ...] = (
    (1280, 720),
    (1920, 1080),
    (800, 600),
)
EXTENDED_VIEWPORT_CHECKS: tuple[tuple[int, int], ...] = (
    (1280, 720),
    (1920, 1080),
    (2560, 1080),
    (1280, 800),
    (800, 600),
    (390, 844),
    (844, 390),
)
MOBILE_VIEWPORT_CHECKS: tuple[tuple[int, int], ...] = (
    (390, 844),
    (844, 390),
)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, data: Any) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_write_json(path, data)


def _save_png_atomic(im: Image.Image, path: Path) -> None:
    from studio_runtime import resource_locks  # noqa: PLC0415

    resource_locks.atomic_save_png(im, path)


def validate_safe_id(raw: Any, field_name: str = "layout_id") -> str:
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


def sanitize_slug(name: str, fallback: str = "ui_layout") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip().lower()).strip("_-")
    return cleaned[:56] if cleaned else fallback


def safe_layout_dir(layouts_root: Path, layout_id: str) -> Path:
    lid = validate_safe_id(layout_id, "layout_id")
    root = layouts_root.resolve()
    target = (root / lid).resolve()
    target.relative_to(root)
    if target == root:
        raise ValueError("Invalid layout directory path")
    return target


def snap_value(value: float | int, grid_size: int) -> int:
    g = max(1, int(grid_size))
    return int(round(float(value) / g) * g)


def anchor_tuple(anchor_name: str) -> tuple[float, float, float, float]:
    key = str(anchor_name or "top_left").strip().lower()
    if key not in ANCHOR_PRESETS:
        raise ValueError(f"Unsupported anchor {anchor_name!r}; allowed: {sorted(ANCHOR_PRESETS)}")
    return ANCHOR_PRESETS[key]


def compute_responsive_rect(
    elem: dict[str, Any],
    design_w: int,
    design_h: int,
    target_w: int,
    target_h: int,
    *,
    elements_by_id: dict[str, dict[str, Any]] | None = None,
    _visited: set[str] | None = None,
) -> tuple[int, int, int, int]:
    """Compute element rect at any viewport size while supporting hierarchical parent_id containers."""
    parent_id = str(elem.get("parent_id") or "").strip()
    px0, py0 = 0, 0
    pd_w, pd_h = design_w, design_h
    pt_w, pt_h = target_w, target_h
    if parent_id and elements_by_id and parent_id in elements_by_id:
        el_id = str(elem.get("id") or "")
        seen = set(_visited or ())
        if el_id:
            seen.add(el_id)
        if parent_id not in seen:
            par = elements_by_id[parent_id]
            px0, py0, pt_w, pt_h = compute_responsive_rect(
                par, design_w, design_h, target_w, target_h, elements_by_id=elements_by_id, _visited=seen
            )
            pd_w = max(16, int(round(float(par.get("width") or pt_w))))
            pd_h = max(8, int(round(float(par.get("height") or pt_h))))

    x = int(round(float(elem.get("x") or 0)))
    y = int(round(float(elem.get("y") or 0)))
    w = max(8, int(round(float(elem.get("width") or 64))))
    h = max(8, int(round(float(elem.get("height") or 32))))
    ax0, ay0, ax1, ay1 = anchor_tuple(str(elem.get("anchor") or "top_left"))

    off_left = x - ax0 * pd_w
    off_top = y - ay0 * pd_h
    off_right = (x + w) - ax1 * pd_w
    off_bottom = (y + h) - ay1 * pd_h

    rx0 = px0 + int(round(ax0 * pt_w + off_left))
    ry0 = py0 + int(round(ay0 * pt_h + off_top))
    rx1 = px0 + int(round(ax1 * pt_w + off_right))
    ry1 = py0 + int(round(ay1 * pt_h + off_bottom))
    rw = max(8, rx1 - rx0)
    rh = max(8, ry1 - ry0)
    return (rx0, ry0, rw, rh)


def _clamp_color(raw: Any, fallback: str) -> str:
    val = str(raw or "").strip()
    return val if HEX_COLOR_RE.match(val) else fallback


def _default_component_for_type(etype: str) -> str:
    mapping = {
        "panel": "panel_window",
        "button": "button_normal",
        "bar": "bar_frame",
        "slot": "slot_normal",
        "slot_grid": "slot_normal",
        "separator": "separator_ornate",
        "tab_bar": "tab_normal",
    }
    return mapping.get(etype, "")


def normalize_element(
    raw: dict[str, Any],
    index: int = 0,
    *,
    snap_to_grid: bool = False,
    grid_size: int = 16,
    seen_ids: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Layout element must be a JSON object")
    etype = str(raw.get("type") or "panel").strip().lower()
    if etype not in ALLOWED_ELEMENT_TYPES:
        raise ValueError(f"Unsupported element type {etype!r}; allowed: {ALLOWED_ELEMENT_TYPES}")

    raw_id = str(raw.get("id") or f"{etype}_{index + 1}").strip()
    eid = sanitize_slug(raw_id, f"{etype}_{index + 1}")
    if seen_ids is not None:
        base_eid = eid
        n = 2
        while eid in seen_ids:
            eid = f"{base_eid}_{n}"
            n += 1
        seen_ids.add(eid)

    name = str(raw.get("name") or eid.replace("_", " ").title()).strip()[:80] or eid
    anchor = str(raw.get("anchor") or "top_left").strip().lower()
    anchor_tuple(anchor)

    x_val = float(raw.get("x") if raw.get("x") is not None else 32)
    y_val = float(raw.get("y") if raw.get("y") is not None else 32)
    w_val = float(raw.get("width") if raw.get("width") is not None else 180)
    h_val = float(raw.get("height") if raw.get("height") is not None else 48)
    if snap_to_grid:
        x = snap_value(x_val, grid_size)
        y = snap_value(y_val, grid_size)
        w = max(16, snap_value(w_val, grid_size))
        h = max(8, snap_value(h_val, grid_size))
    else:
        x = int(round(x_val))
        y = int(round(y_val))
        w = max(16, int(round(w_val)))
        h = max(8, int(round(h_val)))

    align = str(raw.get("align") or ("center" if etype in {"button", "slot"} else "left")).strip().lower()
    if align not in ALLOWED_ALIGN:
        align = "left"

    comp_id = str(raw.get("component_id") if "component_id" in raw else raw.get("componentId") or "").strip()
    if not comp_id and etype in {"panel", "button", "bar", "slot", "slot_grid", "separator", "tab_bar"}:
        comp_id = _default_component_for_type(etype)

    fill_comp = str(
        raw.get("fill_component_id")
        if "fill_component_id" in raw
        else raw.get("fillComponentId") or ("bar_fill_health" if etype == "bar" else "")
    ).strip()

    tabs_raw = raw.get("tabs")
    if isinstance(tabs_raw, (list, tuple)):
        tabs = [str(t).strip()[:32] for t in tabs_raw if str(t).strip()]
    elif etype == "tab_bar":
        tabs = ["Tab 1", "Tab 2", "Tab 3"]
    else:
        tabs = []

    raw_parent = str(raw.get("parent_id") if "parent_id" in raw else raw.get("parentId") or "").strip()
    parent_id = sanitize_slug(raw_parent, "") if raw_parent else ""
    lpos = str(raw.get("label_position") if "label_position" in raw else raw.get("labelPosition") or "overlay").strip().lower()
    if lpos not in ALLOWED_LABEL_POSITIONS:
        lpos = "overlay"

    return {
        "id": eid,
        "name": name,
        "type": etype,
        "parent_id": parent_id or None,
        "label_position": lpos,
        "component_id": comp_id,
        "fill_component_id": fill_comp,
        "anchor": anchor,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "z_index": int(raw.get("z_index") if "z_index" in raw else raw.get("zIndex", index)),
        "visible": bool(raw.get("visible", True)),
        "opacity": round(max(0.05, min(1.0, float(raw.get("opacity") if raw.get("opacity") is not None else 1.0))), 3),
        "text": str(raw.get("text") or "").strip()[:160],
        "font_size": max(8, min(72, int(raw.get("font_size") if "font_size" in raw else raw.get("fontSize") or 16))),
        "text_color": _clamp_color(raw.get("text_color") if "text_color" in raw else raw.get("textColor"), "#EEF3FA"),
        "align": align,
        "value": round(max(0.0, float(raw.get("value") if raw.get("value") is not None else 75.0)), 2),
        "max_value": round(max(1.0, float(raw.get("max_value") if "max_value" in raw else raw.get("maxValue") or 100.0)), 2),
        "cols": max(1, min(16, int(raw.get("cols") or 5))),
        "rows": max(1, min(12, int(raw.get("rows") or 1))),
        "gap": max(0, min(48, int(raw.get("gap") if raw.get("gap") is not None else 8))),
        "tabs": tabs,
        "action_id": sanitize_slug(str(raw.get("action_id") if "action_id" in raw else raw.get("actionId") or ""), "") if str(raw.get("action_id") if "action_id" in raw else raw.get("actionId") or "").strip() else "",
        "variation": str(raw.get("variation") or "").strip()[:48],
    }


def _kit_palette(kit: dict[str, Any] | None) -> dict[str, str]:
    pal = ((kit or {}).get("design_system") or {}).get("palette") or {}
    return {
        "panel_bg": _clamp_color(pal.get("panel_bg"), "#181F2A"),
        "text_primary": _clamp_color(pal.get("text_primary"), "#EEF3FA"),
        "accent": _clamp_color(pal.get("accent_gold_bright") or pal.get("accent_gold"), "#52A5E0"),
        "muted": _clamp_color(pal.get("text_muted"), "#9AA8BC"),
    }


def _kit_icon_ids(kit: dict[str, Any] | None) -> list[str]:
    comps = (kit or {}).get("components") or []
    return [str(c["id"]) for c in comps if c.get("kind") == "icon" and c.get("status") == "ready"]


def build_template_elements(
    template: str,
    *,
    canvas_width: int = 1280,
    canvas_height: int = 720,
    kit: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    tpl = str(template or "hud").strip().lower()
    if tpl not in ALLOWED_TEMPLATES:
        raise ValueError(f"Unsupported template {tpl!r}; allowed: {ALLOWED_TEMPLATES}")
    if tpl == "blank":
        return []

    w = max(320, int(canvas_width))
    h = max(240, int(canvas_height))
    pal = _kit_palette(kit)
    copy_cfg = (kit or {}).get("ui_copy") or {}
    vitals = list(copy_cfg.get("vitals") or [
        {"label": "Health", "current": 420, "max": 500, "variation": "HealthBar"},
        {"label": "Stamina", "current": 180, "max": 220, "variation": "StaminaBar"},
        {"label": "Mana", "current": 310, "max": 360, "variation": "ManaBar"},
    ])
    while len(vitals) < 3:
        vitals.append({"label": f"Vital {len(vitals) + 1}", "current": 75, "max": 100, "variation": "HealthBar"})
    icons = _kit_icon_ids(kit)
    raw_elems: list[dict[str, Any]] = []

    if tpl == "hud":
        raw_elems = [
            {
                "id": "vitals_panel", "name": "Vitals Panel", "type": "panel", "component_id": "panel_sub",
                "anchor": "top_left", "x": 24, "y": 24, "width": 320, "height": 144, "z_index": 1,
            },
            {
                "id": "hp_bar", "name": "Primary Vital Bar", "type": "bar", "component_id": "bar_frame",
                "fill_component_id": "bar_fill_health", "anchor": "top_left",
                "x": 40, "y": 40, "width": 288, "height": 28, "z_index": 2,
                "text": str(vitals[0].get("label") or "Health"),
                "value": float(vitals[0].get("current") or 84), "max_value": float(vitals[0].get("max") or 100),
                "variation": "HealthBar", "text_color": pal["text_primary"], "font_size": 13,
            },
            {
                "id": "stamina_bar", "name": "Secondary Vital Bar", "type": "bar", "component_id": "bar_frame",
                "fill_component_id": "bar_fill_stamina", "anchor": "top_left",
                "x": 40, "y": 80, "width": 288, "height": 26, "z_index": 3,
                "text": str(vitals[1].get("label") or "Stamina"),
                "value": float(vitals[1].get("current") or 80), "max_value": float(vitals[1].get("max") or 100),
                "variation": "StaminaBar", "text_color": pal["text_primary"], "font_size": 12,
            },
            {
                "id": "mana_bar", "name": "Tertiary Vital Bar", "type": "bar", "component_id": "bar_frame",
                "fill_component_id": "bar_fill_mana", "anchor": "top_left",
                "x": 40, "y": 118, "width": 288, "height": 26, "z_index": 4,
                "text": str(vitals[2].get("label") or "Mana"),
                "value": float(vitals[2].get("current") or 85), "max_value": float(vitals[2].get("max") or 100),
                "variation": "ManaBar", "text_color": pal["text_primary"], "font_size": 12,
            },
            {
                "id": "currency_banner", "name": "Resource Banner", "type": "panel", "component_id": "frame_header",
                "anchor": "top_right", "x": w - 252, "y": 24, "width": 228, "height": 52, "z_index": 5,
            },
            {
                "id": "currency_label", "name": "Resource Label", "type": "label",
                "anchor": "top_right", "x": w - 236, "y": 36, "width": 196, "height": 28, "z_index": 6,
                "text": str(copy_cfg.get("currency_text") or "1,250 Credits"),
                "text_color": pal["accent"], "font_size": 16, "align": "center",
            },
            {
                "id": "hotbar_panel", "name": "Hotbar Frame", "type": "panel", "component_id": "panel_sub",
                "anchor": "bottom_center", "x": (w // 2) - 192, "y": h - 112, "width": 384, "height": 88, "z_index": 7,
            },
            {
                "id": "hotbar_slots", "name": "Action Hotbar", "type": "slot_grid", "component_id": "slot_normal",
                "anchor": "bottom_center", "x": (w // 2) - 176, "y": h - 98, "width": 352, "height": 60, "z_index": 8,
                "cols": 5, "rows": 1, "gap": 8, "action_id": "use_hotbar",
            },
            {
                "id": "menu_button", "name": "Menu Button", "type": "button", "component_id": "button_normal",
                "anchor": "bottom_right", "x": w - 168, "y": h - 84, "width": 144, "height": 48, "z_index": 9,
                "text": "Menu", "text_color": pal["text_primary"], "font_size": 15, "action_id": "open_menu",
            },
        ]
        if icons:
            raw_elems.append({
                "id": "quick_icon", "name": "Featured Icon", "type": "icon", "component_id": icons[0],
                "anchor": "top_right", "x": max(356, w - 308), "y": 28, "width": 44, "height": 44, "z_index": 10,
            })

    elif tpl == "inventory":
        cx, cy = w // 2, h // 2
        wx, wy = cx - 368, cy - 260
        raw_elems = [
            {
                "id": "inv_window", "name": "Inventory Window", "type": "panel", "component_id": "panel_window",
                "anchor": "center", "x": wx, "y": wy, "width": 736, "height": 520, "z_index": 1,
            },
            {
                "id": "inv_header", "name": "Header Banner", "type": "panel", "component_id": "frame_header",
                "anchor": "center", "x": wx + 24, "y": wy + 18, "width": 688, "height": 48, "z_index": 2,
            },
            {
                "id": "inv_title", "name": "Window Title", "type": "label",
                "anchor": "center", "x": wx + 44, "y": wy + 26, "width": 420, "height": 32, "z_index": 3,
                "text": str(copy_cfg.get("window_title") or "INVENTORY"),
                "text_color": pal["accent"], "font_size": 18, "align": "left",
            },
            {
                "id": "inv_tabs", "name": "Category Tabs", "type": "tab_bar", "component_id": "tab_normal",
                "anchor": "center", "x": wx + 28, "y": wy + 76, "width": 420, "height": 40, "z_index": 4,
                "tabs": [str(t.get("title") or "Tab") for t in (copy_cfg.get("tabs") or [{"title": "All"}, {"title": "Gear"}, {"title": "Items"}])[:4]],
                "text_color": pal["text_primary"], "font_size": 14, "action_id": "switch_tab",
            },
            {
                "id": "inv_grid_bg", "name": "Slot Area Frame", "type": "panel", "component_id": "panel_sub",
                "anchor": "center", "x": wx + 24, "y": wy + 124, "width": 416, "height": 312, "z_index": 5,
            },
            {
                "id": "inv_slots", "name": "Inventory Grid", "type": "slot_grid", "component_id": "slot_normal",
                "anchor": "center", "x": wx + 44, "y": wy + 144, "width": 376, "height": 272, "z_index": 6,
                "cols": 5, "rows": 4, "gap": 10, "action_id": "select_slot",
            },
            {
                "id": "inv_details_panel", "name": "Details Tooltip Box", "type": "panel", "component_id": "panel_tooltip",
                "anchor": "center", "x": wx + 456, "y": wy + 124, "width": 256, "height": 312, "z_index": 7,
            },
            {
                "id": "inv_details_title", "name": "Selected Item Title", "type": "label",
                "anchor": "center", "x": wx + 474, "y": wy + 144, "width": 220, "height": 30, "z_index": 8,
                "text": str(copy_cfg.get("empty_slot_title") or "Selected Item"),
                "text_color": pal["accent"], "font_size": 16, "align": "left",
            },
            {
                "id": "inv_details_body", "name": "Selected Item Info", "type": "label",
                "anchor": "center", "x": wx + 474, "y": wy + 184, "width": 220, "height": 110, "z_index": 9,
                "text": str(copy_cfg.get("empty_slot_stats") or "Stats & description"),
                "text_color": pal["text_primary"], "font_size": 13, "align": "left",
            },
            {
                "id": "inv_use_btn", "name": "Activate Button", "type": "button", "component_id": "button_normal",
                "anchor": "center", "x": wx + 474, "y": wy + 372, "width": 106, "height": 44, "z_index": 10,
                "text": "Use", "text_color": pal["text_primary"], "font_size": 14, "action_id": "use_item",
            },
            {
                "id": "inv_close_btn", "name": "Close Button", "type": "button", "component_id": "button_normal",
                "anchor": "center", "x": wx + 590, "y": wy + 372, "width": 106, "height": 44, "z_index": 11,
                "text": "Close", "text_color": pal["text_primary"], "font_size": 14, "action_id": "close_inventory",
            },
            {
                "id": "inv_hint", "name": "Controls Hint", "type": "label",
                "anchor": "center", "x": wx + 28, "y": wy + 458, "width": 680, "height": 30, "z_index": 12,
                "text": str(copy_cfg.get("hint_text") or "Click or navigate slots to inspect."),
                "text_color": pal["muted"], "font_size": 13, "align": "left",
            },
        ]

    elif tpl == "dialogue":
        bx, by = (w // 2) - 360, h - 248
        choices = list(copy_cfg.get("dialogue_choices") or ["Continue", "Ask Details", "Close"])
        raw_elems = [
            {
                "id": "dlg_frame", "name": "Dialogue Frame", "type": "panel", "component_id": "panel_window",
                "anchor": "bottom_center", "x": bx, "y": by, "width": 720, "height": 224, "z_index": 1,
            },
            {
                "id": "dlg_speaker_box", "name": "Speaker Banner", "type": "panel", "component_id": "frame_header",
                "anchor": "bottom_center", "x": bx + 20, "y": by + 16, "width": 260, "height": 42, "z_index": 2,
            },
            {
                "id": "dlg_speaker_lbl", "name": "Speaker Name", "type": "label",
                "anchor": "bottom_center", "x": bx + 34, "y": by + 24, "width": 232, "height": 26, "z_index": 3,
                "text": str(copy_cfg.get("dialogue_speaker") or "Guide NPC"),
                "text_color": pal["accent"], "font_size": 16, "align": "left",
            },
            {
                "id": "dlg_body_lbl", "name": "Dialogue Text", "type": "label",
                "anchor": "bottom_center", "x": bx + 24, "y": by + 72, "width": 672, "height": 74, "z_index": 4,
                "text": str(copy_cfg.get("dialogue_text") or "Greetings! Customize every button, panel, and anchor."),
                "text_color": pal["text_primary"], "font_size": 15, "align": "left",
            },
            {
                "id": "dlg_choice_1", "name": "Choice 1", "type": "button", "component_id": "button_normal",
                "anchor": "bottom_center", "x": bx + 24, "y": by + 156, "width": 210, "height": 44, "z_index": 5,
                "text": str(choices[0]), "text_color": pal["text_primary"], "font_size": 14, "action_id": "dialogue_choice_1",
            },
            {
                "id": "dlg_choice_2", "name": "Choice 2", "type": "button", "component_id": "button_normal",
                "anchor": "bottom_center", "x": bx + 254, "y": by + 156, "width": 210, "height": 44, "z_index": 6,
                "text": str(choices[1] if len(choices) > 1 else "Ask Details"), "text_color": pal["text_primary"], "font_size": 14, "action_id": "dialogue_choice_2",
            },
            {
                "id": "dlg_choice_3", "name": "Choice 3", "type": "button", "component_id": "button_normal",
                "anchor": "bottom_center", "x": bx + 484, "y": by + 156, "width": 210, "height": 44, "z_index": 7,
                "text": str(choices[2] if len(choices) > 2 else "Leave"), "text_color": pal["text_primary"], "font_size": 14, "action_id": "dialogue_choice_3",
            },
        ]

    else:  # main_menu
        cx, cy = w // 2, h // 2
        mx, my = cx - 220, cy - 230
        m_items = list(copy_cfg.get("menu_items") or ["New Game", "Continue", "Settings", "Quit"])
        raw_elems = [
            {
                "id": "menu_panel", "name": "Menu Window", "type": "panel", "component_id": "panel_window",
                "anchor": "center", "x": mx, "y": my, "width": 440, "height": 460, "z_index": 1,
            },
            {
                "id": "menu_banner", "name": "Title Banner", "type": "panel", "component_id": "frame_header",
                "anchor": "center", "x": mx + 28, "y": my + 24, "width": 384, "height": 58, "z_index": 2,
            },
            {
                "id": "menu_title", "name": "Game Title", "type": "label",
                "anchor": "center", "x": mx + 40, "y": my + 34, "width": 360, "height": 38, "z_index": 3,
                "text": str((kit or {}).get("name") or "GAME TITLE"),
                "text_color": pal["accent"], "font_size": 22, "align": "center",
            },
            {
                "id": "menu_sep", "name": "Header Divider", "type": "separator", "component_id": "separator_ornate",
                "anchor": "center", "x": mx + 44, "y": my + 96, "width": 352, "height": 18, "z_index": 4,
            },
        ]
        for idx in range(4):
            label = str(m_items[idx] if idx < len(m_items) else f"Option {idx + 1}")
            raw_elems.append({
                "id": f"menu_btn_{idx + 1}",
                "name": f"Menu {label}",
                "type": "button",
                "component_id": "button_normal",
                "anchor": "center",
                "x": mx + 64,
                "y": my + 132 + idx * 68,
                "width": 312,
                "height": 50,
                "z_index": 5 + idx,
                "text": label,
                "text_color": pal["text_primary"],
                "font_size": 16,
                "action_id": f"menu_{sanitize_slug(label, f'opt_{idx + 1}')}",
            })

    seen: set[str] = set()
    return [normalize_element(el, idx, seen_ids=seen) for idx, el in enumerate(raw_elems)]


def _load_kit_textures(
    ui_kits_root: Path,
    ui_kit_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Image.Image], dict[str, list[int]]]:
    if not ui_kit_id:
        return (None, {}, {})
    kit = ui_kit.get_ui_kit(ui_kits_root, ui_kit_id)
    if kit is None:
        return (None, {}, {})
    kdir = ui_kit.safe_kit_dir(ui_kits_root, ui_kit_id)
    tex_map: dict[str, Image.Image] = {}
    margins_map: dict[str, list[int]] = {}
    ds_margins = ((kit.get("design_system") or {}).get("nine_slice_margins")) or {}
    for comp in kit.get("components", []):
        cid = str(comp.get("id") or "")
        fpath = (kdir / str(comp.get("file") or "")).resolve()
        if cid and fpath.is_file():
            try:
                with Image.open(fpath) as im:
                    tex_map[cid] = im.convert("RGBA")
            except Exception:
                continue
            m = comp.get("nine_slice_margins") or ds_margins.get(cid)
            if isinstance(m, (list, tuple)) and len(m) == 4:
                margins_map[cid] = [int(v) for v in m]
    return (kit, tex_map, margins_map)


def _render_nine_slice_image(
    src: Image.Image,
    size: tuple[int, int],
    margins: list[int] | tuple[int, int, int, int] | None = None,
    *,
    opacity: float = 1.0,
    pixel_crisp: bool = False,
) -> Image.Image | None:
    """Render a 9-sliced texture into an RGBA patch of exact target size (with zero corner distortion)."""
    dw, dh = size
    if dw <= 0 or dh <= 0:
        return None
    sw, sh = src.size
    if sw <= 2 or sh <= 2:
        return None

    resamp = Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.BILINEAR
    if not margins or len(margins) != 4:
        out = src.resize((dw, dh), resamp)
        if opacity < 0.999:
            r, g, b, a = out.split()
            a = a.point(lambda p: int(round(p * opacity)))
            out = Image.merge("RGBA", (r, g, b, a))
        return out

    ml, mt, mr, mb = (max(0, int(v)) for v in margins)
    # Clamp margins safely so source & target center regions stay >= 1px wide/tall
    max_x = max(0, min(sw - 2, dw))
    max_y = max(0, min(sh - 2, dh))
    if ml + mr > max_x and (ml + mr) > 0:
        scale_x = max_x / float(ml + mr)
        ml = int(ml * scale_x)
        mr = max(0, max_x - ml)
    if mt + mb > max_y and (mt + mb) > 0:
        scale_y = max_y / float(mt + mb)
        mt = int(mt * scale_y)
        mb = max(0, max_y - mt)

    scw = max(1, sw - ml - mr)
    sch = max(1, sh - mt - mb)
    dcw = max(0, dw - ml - mr)
    dch = max(0, dh - mt - mb)

    out = Image.new("RGBA", (dw, dh), (0, 0, 0, 0))
    sx_coords = [(0, ml, 0, ml), (ml, ml + scw, ml, dcw), (sw - mr, sw, dw - mr, mr)]
    sy_coords = [(0, mt, 0, mt), (mt, mt + sch, mt, dch), (sh - mb, sh, dh - mb, mb)]

    for sy0, sy1, dy0, ph in sy_coords:
        if sy1 <= sy0 or ph <= 0:
            continue
        for sx0, sx1, dx0, pw in sx_coords:
            if sx1 <= sx0 or pw <= 0:
                continue
            cell = src.crop((sx0, sy0, sx1, sy1))
            if cell.size != (pw, ph):
                cell = cell.resize((pw, ph), resamp)
            out.paste(cell, (dx0, dy0))

    if opacity < 0.999:
        r, g, b, a = out.split()
        a = a.point(lambda p: int(round(p * opacity)))
        out = Image.merge("RGBA", (r, g, b, a))
    return out


def _draw_nine_slice(
    dst: Image.Image,
    src: Image.Image,
    box: tuple[int, int, int, int],
    margins: list[int] | tuple[int, int, int, int] | None = None,
    *,
    opacity: float = 1.0,
    pixel_crisp: bool = False,
) -> None:
    """Composite a 9-sliced texture cleanly at any target size with zero corner distortion."""
    dx, dy, dw, dh = box
    out = _render_nine_slice_image(src, (dw, dh), margins, opacity=opacity, pixel_crisp=pixel_crisp)
    if out is not None:
        dst.alpha_composite(out, (dx, dy))


_BUNDLED_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"


def _resolve_kit_font_family(kit: dict[str, Any] | None, *, role: str = "body") -> str:
    typo = ((kit or {}).get("design_system") or {}).get("typography") or {}
    gstyle = str(((kit or {}).get("design_system") or {}).get("geometry_style") or "").lower()
    names_key = "heading_font_names" if role == "heading" else "body_font_names"
    joined = " ".join(str(x).lower() for x in (typo.get(names_key) or []))
    if any(k in joined for k in ("serif", "georgia", "garamond", "palatino")) or gstyle == "ornate_bevel":
        return "serif"
    if any(k in joined for k in ("mono", "consolas", "courier", "pixel")) or gstyle in ("tactical_chamfer", "pixel_crisp"):
        return "mono"
    return "sans"


@functools.lru_cache(maxsize=96)
def _load_font_cached(size: int, family: str = "sans") -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    fam = str(family or "sans").lower()
    if fam == "serif":
        bundled = ("DejaVuSerif-Bold.ttf", "DejaVuSerif.ttf", "DejaVuSans-Bold.ttf")
    elif fam == "mono":
        bundled = ("DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf", "DejaVuSans-Bold.ttf")
    else:
        bundled = ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf")
    cands = [str(_BUNDLED_FONTS_DIR / bf) for bf in bundled] + [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for cand in cands:
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_font(size: int, family: str = "sans") -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return _load_font_cached(max(8, int(size)), family)


def _wrap_text_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_w: int,
) -> list[str]:
    words = str(text or "").split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bb = draw.textbbox((0, 0), cand, font=font)
        if (bb[2] - bb[0]) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _hex_tuple(color_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    r, g, b, _ = ui_kit.hex_to_rgba(_clamp_color(color_str, "#EEF3FA"), alpha)
    return (r, g, b, alpha)


def render_ui_layout_image(
    layout: dict[str, Any],
    *,
    ui_kits_root: Path | None = None,
    viewport_width: int | None = None,
    viewport_height: int | None = None,
    show_grid: bool = False,
    show_anchors: bool = False,
) -> Image.Image:
    """Render any UI layout across any target viewport using linked UI kit 9-slice textures."""
    design_w = max(320, int(layout.get("canvas_width") or 1280))
    design_h = max(240, int(layout.get("canvas_height") or 720))
    vw = max(320, int(viewport_width or design_w))
    vh = max(240, int(viewport_height or design_h))

    kit: dict[str, Any] | None = None
    tex_map: dict[str, Image.Image] = {}
    margins_map: dict[str, list[int]] = {}
    if ui_kits_root is not None and layout.get("ui_kit_id"):
        kit, tex_map, margins_map = _load_kit_textures(ui_kits_root, str(layout["ui_kit_id"]))

    pixel_crisp = bool(((kit or {}).get("design_system") or {}).get("geometry_style") == "pixel_crisp")
    bg_color = _hex_tuple(str(layout.get("background_color") or "#0D131D"), 255)
    canvas = Image.new("RGBA", (vw, vh), bg_color)
    draw = ImageDraw.Draw(canvas)

    # Subtle grid
    if show_grid:
        g = max(8, int(layout.get("grid_size") or 16))
        for gx in range(0, vw, g):
            col = (56, 189, 248, 36) if (gx % (g * 4) == 0) else (148, 163, 184, 18)
            draw.line([(gx, 0), (gx, vh)], fill=col, width=1)
        for gy in range(0, vh, g):
            col = (56, 189, 248, 36) if (gy % (g * 4) == 0) else (148, 163, 184, 18)
            draw.line([(0, gy), (vw, gy)], fill=col, width=1)

    font_family = _resolve_kit_font_family(kit)
    elems = sorted(
        list(layout.get("elements") or []),
        key=lambda e: int(e.get("z_index") or 0),
    )
    elems_by_id = {str(e["id"]): e for e in elems if e.get("id")}

    for el in elems:
        if not el.get("visible", True):
            continue
        etype = str(el.get("type") or "panel")
        rx, ry, rw, rh = compute_responsive_rect(el, design_w, design_h, vw, vh, elements_by_id=elems_by_id)
        op = float(el.get("opacity") if el.get("opacity") is not None else 1.0)
        comp_id = str(el.get("component_id") or "")
        src_tex = tex_map.get(comp_id)
        margins = margins_map.get(comp_id)

        if etype in {"panel", "vbox", "hbox", "grid_container", "margin_container", "button", "slot"}:
            if src_tex is not None:
                _draw_nine_slice(canvas, src_tex, (rx, ry, rw, rh), margins, opacity=op, pixel_crisp=pixel_crisp)
            elif etype in CONTAINER_ELEMENT_TYPES:
                draw.rounded_rectangle([rx, ry, rx + rw - 1, ry + rh - 1], radius=8, fill=(24, 32, 46, int(190 * op)), outline=(71, 85, 105, int(180 * op)), width=1)
            else:
                fill = (30, 41, 59, int(230 * op))
                border = (82, 165, 224, int(210 * op))
                draw.rounded_rectangle([rx, ry, rx + rw - 1, ry + rh - 1], radius=8, fill=fill, outline=border, width=2)
            if etype == "button" and el.get("text"):
                _draw_text_aligned(draw, str(el["text"]), (rx + 8, ry + 4, rw - 16, rh - 8), el, "center", font_family=font_family)
            elif etype in CONTAINER_ELEMENT_TYPES and el.get("text"):
                _draw_text_aligned(draw, str(el["text"]), (rx + 12, ry + 8, rw - 24, rh - 16), el, str(el.get("align") or "left"), font_family=font_family)

        elif etype == "bar":
            lpos = str(el.get("label_position") or "overlay").lower()
            bar_x, bar_y, bar_w, bar_h = rx, ry, rw, rh
            lbl_box = (rx + 10, ry + 2, rw - 20, rh - 4)
            if el.get("text") and lpos == "above" and rh >= 24:
                lbl_h = min(18, max(12, int(el.get("font_size") or 13) + 2))
                lbl_box = (rx + 2, ry, rw - 4, lbl_h)
                bar_y = ry + lbl_h + 2
                bar_h = max(10, rh - lbl_h - 2)
            elif el.get("text") and lpos == "left" and rw >= 96:
                lbl_w = min(110, max(56, rw // 3))
                lbl_box = (rx, ry, lbl_w, rh)
                bar_x = rx + lbl_w + 6
                bar_w = max(24, rw - lbl_w - 6)

            if src_tex is not None:
                _draw_nine_slice(canvas, src_tex, (bar_x, bar_y, bar_w, bar_h), margins, opacity=op, pixel_crisp=pixel_crisp)
            else:
                draw.rounded_rectangle([bar_x, bar_y, bar_x + bar_w - 1, bar_y + bar_h - 1], radius=5, fill=(15, 23, 42, 220), outline=(100, 116, 139, 200), width=1)
            ratio = max(0.0, min(1.0, float(el.get("value") or 0) / max(1.0, float(el.get("max_value") or 100))))
            fill_id = str(el.get("fill_component_id") or "bar_fill_health")
            fill_tex = tex_map.get(fill_id)
            fill_w = max(8, int(round((bar_w - 4) * ratio)))
            if fill_tex is not None and ratio > 0.01:
                _draw_nine_slice(canvas, fill_tex, (bar_x + 2, bar_y + 2, fill_w, max(6, bar_h - 4)), margins_map.get(fill_id), opacity=op, pixel_crisp=pixel_crisp)
            elif ratio > 0.01:
                draw.rounded_rectangle([bar_x + 2, bar_y + 2, bar_x + 2 + fill_w, bar_y + bar_h - 3], radius=4, fill=(217, 78, 93, int(235 * op)))
            if el.get("text"):
                _draw_text_aligned(draw, str(el["text"]), lbl_box, el, "left", font_family=font_family)

        elif etype == "slot_grid":
            cols = max(1, int(el.get("cols") or 5))
            rows = max(1, int(el.get("rows") or 1))
            gap = max(0, int(el.get("gap") or 8))
            cw = max(12, int((rw - gap * (cols - 1)) // cols))
            ch = max(12, int((rh - gap * (rows - 1)) // rows))
            cell_im = (
                _render_nine_slice_image(src_tex, (cw, ch), margins, opacity=op, pixel_crisp=pixel_crisp)
                if src_tex is not None
                else None
            )
            for r in range(rows):
                for c in range(cols):
                    sx = rx + c * (cw + gap)
                    sy = ry + r * (ch + gap)
                    if cell_im is not None:
                        canvas.alpha_composite(cell_im, (sx, sy))
                    elif src_tex is None:
                        draw.rounded_rectangle([sx, sy, sx + cw - 1, sy + ch - 1], radius=6, fill=(24, 34, 48, 220), outline=(71, 85, 105, 220), width=1)

        elif etype == "tab_bar":
            tabs = list(el.get("tabs") or ["Tab 1", "Tab 2", "Tab 3"])
            n_tabs = max(1, len(tabs))
            gap = max(4, int(el.get("gap") or 6))
            tw = max(24, int((rw - gap * (n_tabs - 1)) // n_tabs))
            sel_tex = tex_map.get("tab_selected") or src_tex
            for ti, ttitle in enumerate(tabs):
                tx = rx + ti * (tw + gap)
                use_tex = sel_tex if ti == 0 else (tex_map.get("tab_normal") or src_tex)
                use_m = margins_map.get("tab_selected" if ti == 0 else "tab_normal") or margins
                if use_tex is not None:
                    _draw_nine_slice(canvas, use_tex, (tx, ry, tw, rh), use_m, opacity=op, pixel_crisp=pixel_crisp)
                else:
                    col = (44, 65, 96, 235) if ti == 0 else (24, 32, 46, 220)
                    draw.rounded_rectangle([tx, ry, tx + tw - 1, ry + rh - 1], radius=6, fill=col, outline=(82, 165, 224, 210), width=1)
                _draw_text_aligned(draw, str(ttitle), (tx + 6, ry + 2, tw - 12, rh - 4), el, "center", font_family=font_family)

        elif etype == "icon" or etype == "separator":
            if src_tex is not None:
                if etype == "separator":
                    _draw_nine_slice(canvas, src_tex, (rx, ry, rw, rh), margins, opacity=op, pixel_crisp=pixel_crisp)
                else:
                    icon_im = src_tex.resize((rw, rh), Image.Resampling.NEAREST if pixel_crisp else Image.Resampling.LANCZOS)
                    if op < 0.999:
                        r_c, g_c, b_c, a_c = icon_im.split()
                        a_c = a_c.point(lambda p: int(round(p * op)))
                        icon_im = Image.merge("RGBA", (r_c, g_c, b_c, a_c))
                    canvas.alpha_composite(icon_im, (rx, ry))
            else:
                draw.rectangle([rx, ry, rx + rw - 1, ry + rh - 1], fill=(56, 189, 248, 80), outline=(56, 189, 248, 200), width=1)

        elif etype == "label":
            _draw_text_aligned(draw, str(el.get("text") or el.get("name") or "Label"), (rx, ry, rw, rh), el, str(el.get("align") or "left"), font_family=font_family)

        if show_anchors:
            ax0, ay0, ax1, ay1 = anchor_tuple(str(el.get("anchor") or "top_left"))
            px = int(round((ax0 + ax1) * 0.5 * vw))
            py = int(round((ay0 + ay1) * 0.5 * vh))
            draw.line([(px, py), (rx + rw // 2, ry + rh // 2)], fill=(250, 204, 21, 130), width=1)
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(250, 204, 21, 220), outline=(15, 23, 42, 255))

    return canvas


def _draw_text_aligned(
    draw: ImageDraw.ImageDraw,
    text: str,
    box: tuple[int, int, int, int],
    elem: dict[str, Any],
    default_align: str,
    *,
    font_family: str = "sans",
) -> None:
    rx, ry, rw, rh = box
    if not text or rw <= 4 or rh <= 4:
        return
    font = _load_font(int(elem.get("font_size") or 16), family=font_family)
    color = _hex_tuple(str(elem.get("text_color") or "#EEF3FA"), int(round(255 * float(elem.get("opacity") or 1.0))))
    align = str(elem.get("align") or default_align).lower()

    lines = _wrap_text_lines(draw, text, font, max(12, rw))
    if not lines:
        return
    sample_bb = draw.textbbox((0, 0), "Ag", font=font)
    line_h = max(10, (sample_bb[3] - sample_bb[1]) + 4)
    max_lines = max(1, rh // line_h)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        if lines[-1]:
            lines[-1] = lines[-1][: max(1, len(lines[-1]) - 3)] + "..."

    total_h = len(lines) * line_h
    cur_y = ry + max(0, (rh - total_h) // 2)
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        tw = max(1, bb[2] - bb[0])
        if align == "center":
            tx = rx + max(0, (rw - tw) // 2)
        elif align == "right":
            tx = rx + max(0, rw - tw)
        else:
            tx = rx
        if cur_y + line_h <= ry + rh + 4:
            draw.text((tx + 1, cur_y + 1), ln, font=font, fill=(10, 14, 20, 185))
            draw.text((tx, cur_y), ln, font=font, fill=color)
        cur_y += line_h


def render_ui_layout_preview(
    layouts_root: Path,
    ui_kits_root: Path,
    layout_id: str,
    *,
    viewport_width: int | None = None,
    viewport_height: int | None = None,
    show_grid: bool = False,
    show_anchors: bool = False,
) -> Image.Image:
    layout = get_ui_layout(layouts_root, layout_id)
    if layout is None:
        raise FileNotFoundError(f"Unknown UI layout: {layout_id}")
    return render_ui_layout_image(
        layout,
        ui_kits_root=ui_kits_root,
        viewport_width=viewport_width,
        viewport_height=viewport_height,
        show_grid=show_grid,
        show_anchors=show_anchors,
    )


def _check_viewport_rects(
    elems: list[dict[str, Any]],
    elems_by_id: dict[str, dict[str, Any]],
    design_w: int,
    design_h: int,
    vw: int,
    vh: int,
) -> tuple[list[str], list[str], list[str]]:
    clipped: list[str] = []
    inter_rects: list[tuple[str, tuple[int, int, int, int]]] = []
    sibling_rects: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    for el in elems:
        rx, ry, rw, rh = compute_responsive_rect(el, design_w, design_h, vw, vh, elements_by_id=elems_by_id)
        rect = (rx, ry, rx + rw, ry + rh)
        if rx < 0 or ry < 0 or (rx + rw) > vw or (ry + rh) > vh:
            clipped.append(str(el["id"]))
        if el.get("type") in INTERACTIVE_ELEMENT_TYPES:
            inter_rects.append((str(el["id"]), rect))
        sibling_rects.append((el, rect))

    overlaps: list[str] = []
    for i in range(len(inter_rects)):
        id_a, (ax0, ay0, ax1, ay1) = inter_rects[i]
        for j in range(i + 1, len(inter_rects)):
            id_b, (bx0, by0, bx1, by1) = inter_rects[j]
            ix = max(0, min(ax1, bx1) - max(ax0, bx0))
            iy = max(0, min(ay1, by1) - max(ay0, by0))
            if ix > 2 and iy > 2:
                overlaps.append(f"{id_a}<->{id_b}")

    sibling_overlaps: list[str] = []
    for i in range(len(sibling_rects)):
        ea, (ax0, ay0, ax1, ay1) = sibling_rects[i]
        area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
        for j in range(i + 1, len(sibling_rects)):
            eb, (bx0, by0, bx1, by1) = sibling_rects[j]
            if ea.get("parent_id") == eb.get("id") or eb.get("parent_id") == ea.get("id"):
                continue
            ix = max(0, min(ax1, bx1) - max(ax0, bx0))
            iy = max(0, min(ay1, by1) - max(ay0, by0))
            if ix > 4 and iy > 4:
                area_b = max(1, (bx1 - bx0) * (by1 - by0))
                inter_area = ix * iy
                # Skip deliberate container enclosures where a panel encloses >=60% of its child widget
                is_enclosure = (
                    (inter_area / float(min(area_a, area_b))) >= 0.60
                    and (ea.get("type") in CONTAINER_ELEMENT_TYPES or eb.get("type") in CONTAINER_ELEMENT_TYPES)
                )
                if not is_enclosure:
                    pair = f"{ea['id']}<->{eb['id']}"
                    if pair not in overlaps:
                        sibling_overlaps.append(pair)
    return clipped, overlaps, sibling_overlaps


def run_ui_layout_qa(
    layout: dict[str, Any],
    kit: dict[str, Any] | None = None,
    *,
    viewports: tuple[tuple[int, int], ...] = DEFAULT_VIEWPORT_CHECKS,
    include_mobile: bool = False,
) -> dict[str, Any]:
    """Validate layout coverage, bounds across responsive viewports (including mobile), text wrap, missing kit assets, and overlaps."""
    design_w = max(320, int(layout.get("canvas_width") or 1280))
    design_h = max(240, int(layout.get("canvas_height") or 720))
    elems = [e for e in (layout.get("elements") or []) if e.get("visible", True)]
    elems_by_id = {str(e["id"]): e for e in elems if e.get("id")}
    flags: list[str] = []
    penalties = 0

    if not elems:
        return {
            "score": 40,
            "grade": "D",
            "flags": ["empty_layout"],
            "element_count": 0,
            "viewport_checks": [],
            "mobile_checks": [],
        }

    known_comps = {str(c["id"]) for c in ((kit or {}).get("components") or [])}
    missing_refs: list[str] = []
    if kit is not None:
        for el in elems:
            cid = str(el.get("component_id") or "").strip()
            if cid and cid not in known_comps:
                missing_refs.append(cid)
            fid = str(el.get("fill_component_id") or "").strip()
            if fid and fid not in known_comps:
                missing_refs.append(fid)
    if missing_refs:
        flags.append(f"missing_kit_components:{','.join(sorted(set(missing_refs))[:4])}")
        penalties += min(30, 10 * len(set(missing_refs)))

    undersized = [
        e["id"] for e in elems
        if e.get("type") in INTERACTIVE_ELEMENT_TYPES and (int(e.get("width") or 0) < 32 or int(e.get("height") or 0) < 24)
    ]
    if undersized:
        flags.append(f"undersized_interactive_controls:{','.join(undersized[:4])}")
        penalties += 12

    # Check wrapped text height/width fit
    font_family = _resolve_kit_font_family(kit)
    probe_draw = ImageDraw.Draw(Image.new("RGBA", (32, 32), (0, 0, 0, 0)))
    text_overflow_ids: list[str] = []
    for el in elems:
        txt = str(el.get("text") or "").strip()
        if not txt or el.get("type") == "bar":
            continue
        _rx, _ry, rw, rh = compute_responsive_rect(el, design_w, design_h, design_w, design_h, elements_by_id=elems_by_id)
        fnt = _load_font(int(el.get("font_size") or 16), family=font_family)
        pad_x = 24 if el.get("type") in CONTAINER_ELEMENT_TYPES else (16 if el.get("type") == "button" else 4)
        avail_w = max(12, rw - pad_x)
        wlines = _wrap_text_lines(probe_draw, txt, fnt, avail_w)
        sbb = probe_draw.textbbox((0, 0), "Ag", font=fnt)
        lh = max(10, (sbb[3] - sbb[1]) + 4)
        longest_line_w = max((probe_draw.textbbox((0, 0), ln, font=fnt)[2] - probe_draw.textbbox((0, 0), ln, font=fnt)[0]) for ln in wlines) if wlines else 0
        if longest_line_w > avail_w + 6 or (len(wlines) * lh) > rh + 8:
            text_overflow_ids.append(str(el["id"]))
    if text_overflow_ids:
        flags.append(f"text_overflow:{','.join(text_overflow_ids[:3])}")
        penalties += 10

    eff_viewports = list(viewports)
    if include_mobile:
        for mv in MOBILE_VIEWPORT_CHECKS:
            if mv not in eff_viewports:
                eff_viewports.append(mv)

    viewport_checks: list[dict[str, Any]] = []
    for vw, vh in eff_viewports:
        clipped, overlaps, sib_overlaps = _check_viewport_rects(elems, elems_by_id, design_w, design_h, vw, vh)
        if clipped:
            flags.append(f"clipped_{vw}x{vh}:{','.join(clipped[:3])}")
            penalties += 12
        if overlaps:
            flags.append(f"interactive_overlap_{vw}x{vh}:{','.join(overlaps[:3])}")
            penalties += 15
        if sib_overlaps:
            flags.append(f"sibling_overlap_{vw}x{vh}:{','.join(sib_overlaps[:3])}")
            penalties += 12
        viewport_checks.append({
            "width": vw,
            "height": vh,
            "clipped": clipped,
            "overlaps": overlaps,
            "sibling_overlaps": sib_overlaps,
            "ok": not clipped and not overlaps and not sib_overlaps,
        })

    mobile_checks: list[dict[str, Any]] = []
    for vw, vh in MOBILE_VIEWPORT_CHECKS:
        clipped, overlaps, sib_overlaps = _check_viewport_rects(elems, elems_by_id, design_w, design_h, vw, vh)
        mobile_checks.append({
            "width": vw,
            "height": vh,
            "clipped": clipped,
            "overlaps": overlaps,
            "sibling_overlaps": sib_overlaps,
            "ok": not clipped and not overlaps and not sib_overlaps,
        })

    score = max(0, min(100, 100 - penalties))
    grade = "A" if score >= 90 else ("B" if score >= 75 else ("C" if score >= 60 else "D"))
    return {
        "score": score,
        "grade": grade,
        "flags": sorted(set(flags)),
        "element_count": len(elems),
        "viewport_checks": viewport_checks,
        "mobile_checks": mobile_checks,
    }


def _hydrate_layout(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    out.setdefault("schema_version", 1)
    out.setdefault("description", "")
    out.setdefault("ui_kit_id", "")
    out.setdefault("project_id", "")
    out.setdefault("template", "custom")
    out.setdefault("canvas_width", 1280)
    out.setdefault("canvas_height", 720)
    out.setdefault("grid_size", 16)
    out.setdefault("snap_to_grid", True)
    out.setdefault("background_color", "#0D131D")
    out.setdefault("elements", [])
    out.setdefault("preview_file", "preview.png")
    return out


def create_ui_layout(
    layouts_root: Path,
    *,
    ui_kits_root: Path | None = None,
    name: str,
    layout_id: str | None = None,
    ui_kit_id: str = "",
    project_id: str = "",
    template: str = "hud",
    canvas_width: int = 1280,
    canvas_height: int = 720,
    grid_size: int = 16,
    snap_to_grid: bool = True,
    background_color: str = "#0D131D",
    elements: list[dict[str, Any]] | None = None,
    description: str = "",
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Layout name is required")

    layouts_root.mkdir(parents=True, exist_ok=True)
    if layout_id is not None:
        lid = validate_safe_id(layout_id, "layout_id")
        ldir = safe_layout_dir(layouts_root, lid)
        if (ldir / "layout.json").exists():
            raise FileExistsError(f"UI layout already exists: {lid}")
    else:
        base_slug = sanitize_slug(clean_name)
        lid = base_slug
        n = 2
        while (safe_layout_dir(layouts_root, lid) / "layout.json").exists():
            lid = f"{base_slug}_{n}"
            n += 1
        ldir = safe_layout_dir(layouts_root, lid)

    cw = max(320, min(3840, int(canvas_width)))
    ch = max(240, min(2160, int(canvas_height)))
    gs = max(4, min(64, int(grid_size)))
    snap = bool(snap_to_grid)
    kid = validate_safe_id(ui_kit_id, "ui_kit_id") if str(ui_kit_id or "").strip() else ""
    kit = ui_kit.get_ui_kit(ui_kits_root, kid) if (ui_kits_root and kid) else None
    if kid and ui_kits_root is not None and kit is None:
        raise FileNotFoundError(f"Unknown UI kit: {kid}")

    if elements is not None:
        seen: set[str] = set()
        norm_elems = [
            normalize_element(e, i, snap_to_grid=snap, grid_size=gs, seen_ids=seen)
            for i, e in enumerate(elements)
        ]
    else:
        norm_elems = build_template_elements(template, canvas_width=cw, canvas_height=ch, kit=kit)

    now = _now_iso()
    record = _hydrate_layout({
        "schema_version": 1,
        "id": lid,
        "name": clean_name,
        "description": str(description or "").strip(),
        "ui_kit_id": kid,
        "project_id": str(project_id or "").strip(),
        "template": str(template or "hud").strip().lower(),
        "canvas_width": cw,
        "canvas_height": ch,
        "grid_size": gs,
        "snap_to_grid": snap,
        "background_color": _clamp_color(background_color, "#0D131D"),
        "elements": norm_elems,
        "preview_file": "preview.png",
        "created_at": now,
        "updated_at": now,
    })
    record["qa"] = run_ui_layout_qa(record, kit)

    ldir.mkdir(parents=True, exist_ok=True)
    preview = render_ui_layout_image(record, ui_kits_root=ui_kits_root)
    _save_png_atomic(preview, ldir / "preview.png")
    _write_json_atomic(ldir / "layout.json", record)
    return record


def get_ui_layout(layouts_root: Path, layout_id: str) -> dict[str, Any] | None:
    lfile = safe_layout_dir(layouts_root, layout_id) / "layout.json"
    if not lfile.is_file():
        return None
    data = json.loads(lfile.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or layout_id)
    return _hydrate_layout(data)


def list_ui_layouts(layouts_root: Path) -> list[dict[str, Any]]:
    if not layouts_root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for d in layouts_root.iterdir():
        if not d.is_dir():
            continue
        lf = d / "layout.json"
        if not lf.is_file():
            continue
        try:
            data = json.loads(lf.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["id"] = str(data.get("id") or d.name)
                items.append(_hydrate_layout(data))
        except Exception:
            continue
    items.sort(key=lambda r: (str(r.get("updated_at") or ""), str(r.get("id") or "")), reverse=True)
    return items


def update_ui_layout(
    layouts_root: Path,
    layout_id: str,
    *,
    ui_kits_root: Path | None = None,
    **updates: Any,
) -> dict[str, Any]:
    existing = get_ui_layout(layouts_root, layout_id)
    if existing is None:
        raise FileNotFoundError(f"Unknown UI layout: {layout_id}")
    rec = copy.deepcopy(existing)
    if "name" in updates and updates["name"] is not None:
        clean_name = str(updates["name"]).strip()
        if not clean_name:
            raise ValueError("Layout name cannot be empty")
        rec["name"] = clean_name
    if "description" in updates and updates["description"] is not None:
        rec["description"] = str(updates["description"]).strip()
    if "ui_kit_id" in updates and updates["ui_kit_id"] is not None:
        kid = str(updates["ui_kit_id"]).strip()
        if kid:
            kid = validate_safe_id(kid, "ui_kit_id")
            if ui_kits_root is not None and ui_kit.get_ui_kit(ui_kits_root, kid) is None:
                raise FileNotFoundError(f"Unknown UI kit: {kid}")
        rec["ui_kit_id"] = kid
    if "project_id" in updates and updates["project_id"] is not None:
        rec["project_id"] = str(updates["project_id"]).strip()
    if "canvas_width" in updates and updates["canvas_width"] is not None:
        rec["canvas_width"] = max(320, min(3840, int(updates["canvas_width"])))
    if "canvas_height" in updates and updates["canvas_height"] is not None:
        rec["canvas_height"] = max(240, min(2160, int(updates["canvas_height"])))
    if "grid_size" in updates and updates["grid_size"] is not None:
        rec["grid_size"] = max(4, min(64, int(updates["grid_size"])))
    if "snap_to_grid" in updates and updates["snap_to_grid"] is not None:
        rec["snap_to_grid"] = bool(updates["snap_to_grid"])
    if "background_color" in updates and updates["background_color"] is not None:
        rec["background_color"] = _clamp_color(updates["background_color"], rec["background_color"])
    if "elements" in updates and updates["elements"] is not None:
        if not isinstance(updates["elements"], list):
            raise ValueError("elements must be a list")
        snap = bool(rec["snap_to_grid"])
        gs = int(rec["grid_size"])
        seen: set[str] = set()
        rec["elements"] = [
            normalize_element(el, idx, snap_to_grid=snap, grid_size=gs, seen_ids=seen)
            for idx, el in enumerate(updates["elements"])
        ]

    kit = ui_kit.get_ui_kit(ui_kits_root, rec["ui_kit_id"]) if (ui_kits_root and rec.get("ui_kit_id")) else None
    rec["updated_at"] = _now_iso()
    rec["qa"] = run_ui_layout_qa(rec, kit)
    ldir = safe_layout_dir(layouts_root, layout_id)
    preview = render_ui_layout_image(rec, ui_kits_root=ui_kits_root)
    _save_png_atomic(preview, ldir / "preview.png")
    _write_json_atomic(ldir / "layout.json", rec)
    return rec


def delete_ui_layout(layouts_root: Path, layout_id: str) -> bool:
    ldir = safe_layout_dir(layouts_root, layout_id)
    if not ldir.exists():
        return False
    shutil.rmtree(ldir)
    return True
