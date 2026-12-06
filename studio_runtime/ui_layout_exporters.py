"""Slice 14 — Visual UI Layout exporters (Godot 4 .tscn/.gd, Unity uGUI JSON/.meta/C# prefab builder, Generic ZIP)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any
import zipfile

try:
    from studio_runtime import export_formats, ui_kit, ui_kit_exporters, ui_layout_builder
except ImportError:
    import export_formats  # type: ignore[no-redef]
    import ui_kit  # type: ignore[no-redef]
    import ui_kit_exporters  # type: ignore[no-redef]
    import ui_layout_builder  # type: ignore[no-redef]

SUPPORTED_ENGINES = ("godot4", "unity", "generic")

_THEME_TEX_KEYS = [
    ("window", "panel_window"),
    ("sub", "panel_sub"),
    ("tooltip", "panel_tooltip"),
    ("header", "frame_header"),
    ("slot_empty", "slot_empty"),
    ("slot_normal", "slot_normal"),
    ("slot_selected", "slot_selected"),
    ("btn_normal", "button_normal"),
    ("btn_hover", "button_hover"),
    ("btn_pressed", "button_pressed"),
    ("btn_focus", "button_focus"),
    ("btn_disabled", "button_disabled"),
    ("tab_normal", "tab_normal"),
    ("tab_selected", "tab_selected"),
    ("tab_hover", "tab_hover"),
    ("bar_frame", "bar_frame"),
    ("bar_health", "bar_fill_health"),
    ("bar_stamina", "bar_fill_stamina"),
    ("bar_mana", "bar_fill_mana"),
]


def _gd_escape(text: Any) -> str:
    return str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _deterministic_guid(seed_key: str) -> str:
    return hashlib.md5(seed_key.encode("utf-8")).hexdigest()


def _unity_sprite_meta(guid: str, margins: list[int] | None, *, pixel_crisp: bool = False) -> str:
    ml, mt, mr, mb = (int(v) for v in (margins or [0, 0, 0, 0]))
    filter_mode = 0 if pixel_crisp else 1
    compression = 0 if pixel_crisp else 1
    return "\n".join([
        "fileFormatVersion: 2",
        f"guid: {guid}",
        "TextureImporter:",
        "  internalIDToNameTable: []",
        "  externalObjects: {}",
        "  serializedVersion: 13",
        "  mipmaps:",
        "    mipMapMode: 0",
        "    enableMipMap: 0",
        "  textureType: 8",
        "  spriteMode: 1",
        "  spritePixelsToUnits: 100",
        "  spritePivot: {x: 0.5, y: 0.5}",
        f"  spriteBorder: {{x: {ml}, y: {mb}, z: {mr}, w: {mt}}}",
        f"  filterMode: {filter_mode}",
        f"  textureCompression: {compression}",
        "  alphaIsTransparency: 1",
        "  spriteMeshType: 1",
        "  platformSettings: []",
        "",
    ])


def _topo_sort_elements(raw_elems: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order parent elements strictly before children while preserving z_index sibling order."""
    ordered_base = sorted(list(raw_elems or []), key=lambda e: int(e.get("z_index") or 0))
    elems_by_id = {str(e.get("id") or f"el_{i}"): e for i, e in enumerate(ordered_base)}
    emitted: set[str] = set()
    remaining: list[tuple[int, dict[str, Any]]] = list(enumerate(ordered_base))
    out: list[dict[str, Any]] = []
    while remaining:
        progressed = False
        nxt: list[tuple[int, dict[str, Any]]] = []
        for idx, el in remaining:
            eid = str(el.get("id") or f"el_{idx}")
            pid = str(el.get("parent_id") or "").strip()
            if not pid or pid == eid or pid not in elems_by_id or pid in emitted:
                out.append(el)
                emitted.add(eid)
                progressed = True
            else:
                nxt.append((idx, el))
        if not progressed:
            out.extend(el for _, el in nxt)
            break
        remaining = nxt
    return out


def _copy_kit_textures(
    pack_dir: Path,
    kit: dict[str, Any] | None,
    ui_kits_root: Path,
    *,
    unity_tex_dir: Path | None = None,
) -> tuple[dict[str, str], dict[str, list[int]], dict[str, str], list[str]]:
    """Copy ready UI kit textures into pack_dir and return maps of component_id -> relpath, margins, unity_guids."""
    if not kit or not kit.get("id"):
        return ({}, {}, {}, [])
    kdir = ui_kit.safe_kit_dir(ui_kits_root, str(kit["id"]))
    ds_margins = ((kit.get("design_system") or {}).get("nine_slice_margins")) or {}
    pixel_crisp = bool(((kit.get("design_system") or {}).get("geometry_style")) == "pixel_crisp")

    rel_map: dict[str, str] = {}
    margins_map: dict[str, list[int]] = {}
    guid_map: dict[str, str] = {}
    copied: list[str] = []

    for comp in kit.get("components", []):
        cid = str(comp.get("id") or "")
        src = (kdir / str(comp.get("file") or "")).resolve()
        if not cid or not src.is_file():
            continue
        group = str(comp.get("group") or "misc")
        dest_rel = f"textures/{group}/{src.name}"
        dest = pack_dir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        rel_map[cid] = dest_rel
        copied.append(dest_rel)
        m = comp.get("nine_slice_margins") or ds_margins.get(cid)
        if isinstance(m, (list, tuple)) and len(m) == 4:
            margins_map[cid] = [int(v) for v in m]

        if unity_tex_dir is not None:
            utex = unity_tex_dir / src.name
            utex.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, utex)
            guid = _deterministic_guid(f"{kit['id']}:{cid}:{src.name}")
            guid_map[cid] = guid
            (unity_tex_dir / f"{src.name}.meta").write_text(
                _unity_sprite_meta(guid, margins_map.get(cid), pixel_crisp=pixel_crisp),
                encoding="utf-8",
            )
            copied.append(utex.relative_to(pack_dir).as_posix())
            copied.append(f"{utex.relative_to(pack_dir).as_posix()}.meta")

    return (rel_map, margins_map, guid_map, copied)


def _export_godot4_layout(
    pack_dir: Path,
    res_root: str,
    slug: str,
    layout: dict[str, Any],
    kit: dict[str, Any] | None,
    rel_map: dict[str, str],
    margins_map: dict[str, list[int]],
) -> list[str]:
    created: list[str] = []
    pixel_crisp = bool(((kit or {}).get("design_system") or {}).get("geometry_style") == "pixel_crisp")
    pixel_line = "texture_filter = 1\n" if pixel_crisp else ""

    # Theme file when full structural kit is available (+ bundled fonts for FontFile ExtResources)
    has_full_theme = kit is not None and all(cid in rel_map for _, cid in _THEME_TEX_KEYS)
    if has_full_theme and kit is not None:
        hfont, bfont, font_copied = ui_kit_exporters._copy_bundled_fonts(pack_dir, kit["design_system"])
        created.extend(font_copied)
        theme_dir = pack_dir / "theme"
        theme_dir.mkdir(parents=True, exist_ok=True)
        (theme_dir / "ui_theme.tres").write_text(
            ui_kit_exporters._build_godot_theme_tres(
                res_root,
                kit,
                rel_map,
                heading_font_file=hfont,
                body_font_file=bfont,
            ),
            encoding="utf-8",
        )
        created.append("theme/ui_theme.tres")

    scenes_dir = pack_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    design_w = max(320, int(layout.get("canvas_width") or 1280))
    design_h = max(240, int(layout.get("canvas_height") or 720))

    ext_resources: list[tuple[str, str, str]] = [("Script", f"{res_root}/scenes/{slug}.gd", "1_script")]
    tex_id_by_comp: dict[str, str] = {}
    if has_full_theme:
        ext_resources.append(("Theme", f"{res_root}/theme/ui_theme.tres", "2_theme"))

    def _ensure_tex(cid: str) -> str | None:
        if cid not in rel_map:
            return None
        if cid not in tex_id_by_comp:
            eid = f"tex_{len(tex_id_by_comp) + 1}"
            tex_id_by_comp[cid] = eid
            ext_resources.append(("Texture2D", f"{res_root}/{rel_map[cid]}", eid))
        return tex_id_by_comp[cid]

    elems = _topo_sort_elements(list(layout.get("elements") or []))
    # Pre-scan texture dependencies so ext_resources & load_steps are exact
    for el in elems:
        cid = str(el.get("component_id") or "")
        if cid:
            _ensure_tex(cid)
        fid = str(el.get("fill_component_id") or "")
        if fid:
            _ensure_tex(fid)

    sub_resources: list[str] = []
    used_names: set[str] = set()
    node_blocks: list[str] = []
    action_hooks: list[tuple[str, str]] = []

    def _unique_node_name(raw_id: str, fallback: str) -> str:
        base = export_formats.to_pascal_node_name(raw_id or fallback) or fallback
        cand = base
        idx = 2
        while cand in used_names:
            cand = f"{base}{idx}"
            idx += 1
        used_names.add(cand)
        return cand

    container_types = {"vbox", "hbox", "grid_container", "margin_container"}

    def _sb_for_comp(sub_id: str, cid: str) -> str | None:
        tid = _ensure_tex(cid)
        if not tid:
            return None
        ml, mt, mr, mb = (int(v) for v in margins_map.get(cid, [12, 12, 12, 12]))
        sub_resources.append("\n".join([
            f'[sub_resource type="StyleBoxTexture" id="{sub_id}"]',
            f'texture = ExtResource("{tid}")',
            f"texture_margin_left = {float(ml)}",
            f"texture_margin_top = {float(mt)}",
            f"texture_margin_right = {float(mr)}",
            f"texture_margin_bottom = {float(mb)}",
        ]))
        return sub_id

    elems_by_id = {str(e.get("id") or f"el_{i}"): e for i, e in enumerate(elems)}
    node_name_by_el_id: dict[str, str] = {}
    for idx, el in enumerate(elems):
        node_name_by_el_id[str(el.get("id") or f"el_{idx}")] = _unique_node_name(str(el.get("id") or f"el_{idx}"), "Element")

    elem_parent_id_by_id = {str(e.get("id") or f"el_{i}"): str(e.get("parent_id") or "").strip() for i, e in enumerate(elems)}

    def _rect_props(el: dict[str, Any]) -> list[str]:
        el_id = str(el.get("id") or "")
        x = int(el.get("x") or 0)
        y = int(el.get("y") or 0)
        w = max(16, int(el.get("width") or 64))
        h = max(8, int(el.get("height") or 32))
        pid = elem_parent_id_by_id.get(el_id, "")
        par_el = elems_by_id.get(pid) if pid else None
        if par_el is not None and str(par_el.get("type") or "") in container_types:
            lines = [
                "layout_mode = 2",
                f"custom_minimum_size = Vector2({w}, {h})",
            ]
        else:
            if par_el is not None:
                pw = max(16, int(par_el.get("width") or design_w))
                ph = max(8, int(par_el.get("height") or design_h))
                rel_x, rel_y = x, y
            else:
                pw, ph = design_w, design_h
                rel_x, rel_y = x, y
            ax0, ay0, ax1, ay1 = ui_layout_builder.anchor_tuple(str(el.get("anchor") or "top_left"))
            ol = float(round(rel_x - ax0 * pw, 2))
            ot = float(round(rel_y - ay0 * ph, 2))
            or_ = float(round((rel_x + w) - ax1 * pw, 2))
            ob = float(round((rel_y + h) - ay1 * ph, 2))
            lines = [
                "layout_mode = 1",
                f"anchor_left = {ax0}",
                f"anchor_top = {ay0}",
                f"anchor_right = {ax1}",
                f"anchor_bottom = {ay1}",
                f"offset_left = {ol}",
                f"offset_top = {ot}",
                f"offset_right = {or_}",
                f"offset_bottom = {ob}",
                "grow_horizontal = 2",
                "grow_vertical = 2",
            ]
        if not el.get("visible", True):
            lines.append("visible = false")
        op = float(el.get("opacity") if el.get("opacity") is not None else 1.0)
        if op < 0.999:
            lines.append(f"modulate = Color(1, 1, 1, {op:.3f})")
        return lines

    def _gd_parent_path(el_id: str) -> str:
        chain: list[str] = []
        seen: set[str] = {el_id}
        cur = elem_parent_id_by_id.get(el_id, "")
        while cur and cur in node_name_by_el_id and cur not in seen:
            seen.add(cur)
            chain.append(node_name_by_el_id[cur])
            cur = elem_parent_id_by_id.get(cur, "")
        return "/".join(reversed(chain)) if chain else "."

    for idx, el in enumerate(elems):
        etype = str(el.get("type") or "panel")
        el_id = str(el.get("id") or f"el_{idx}")
        node_name = node_name_by_el_id[el_id]
        parent_attr = _gd_parent_path(el_id)
        child_prefix = f"{parent_attr}/{node_name}" if parent_attr != "." else node_name
        cid = str(el.get("component_id") or "")
        tid = _ensure_tex(cid) if cid else None
        rprops = _rect_props(el)

        if etype in {"vbox", "hbox", "grid_container", "margin_container"}:
            gd_cls = {
                "vbox": "VBoxContainer",
                "hbox": "HBoxContainer",
                "grid_container": "GridContainer",
                "margin_container": "MarginContainer",
            }[etype]
            lines = [f'[node name="{node_name}" type="{gd_cls}" parent="{parent_attr}"]', *rprops]
            gap = max(0, int(el.get("gap") or 8))
            if etype in {"vbox", "hbox"}:
                lines.append(f"theme_override_constants/separation = {gap}")
            elif etype == "grid_container":
                lines.append(f"columns = {max(1, int(el.get('cols') or 3))}")
                lines.append(f"theme_override_constants/h_separation = {gap}")
                lines.append(f"theme_override_constants/v_separation = {gap}")
            node_blocks.append("\n".join(lines))
        elif etype == "panel":
            if tid:
                ml, mt, mr, mb = (int(v) for v in margins_map.get(cid, [16, 16, 16, 16]))
                lines = [
                    f'[node name="{node_name}" type="NinePatchRect" parent="{parent_attr}"]',
                    *rprops,
                    f'texture = ExtResource("{tid}")',
                    f"patch_margin_left = {ml}",
                    f"patch_margin_top = {mt}",
                    f"patch_margin_right = {mr}",
                    f"patch_margin_bottom = {mb}",
                    "axis_stretch_horizontal = 0",
                    "axis_stretch_vertical = 0",
                ]
            else:
                lines = [f'[node name="{node_name}" type="PanelContainer" parent="{parent_attr}"]', *rprops]
            node_blocks.append("\n".join(lines))
            if el.get("text"):
                txt_parent = f"{parent_attr}/{node_name}" if parent_attr != "." else node_name
                node_blocks.append("\n".join([
                    f'[node name="{node_name}Text" type="Label" parent="{txt_parent}"]',
                    "anchor_right = 1.0",
                    "anchor_bottom = 1.0",
                    "offset_left = 12.0",
                    "offset_top = 8.0",
                    "offset_right = -12.0",
                    "offset_bottom = -8.0",
                    "autowrap_mode = 3",
                    "clip_text = true",
                    f'text = "{_gd_escape(el["text"])}"',
                ]))

        elif etype == "button":
            lines = [
                f'[node name="{node_name}" type="Button" parent="{parent_attr}"]',
                *rprops,
                f'text = "{_gd_escape(el.get("text") or el.get("name") or "Button")}"',
                f'theme_override_font_sizes/font_size = {int(el.get("font_size") or 16)}',
            ]
            if not has_full_theme and cid:
                sid = _sb_for_comp(f"Style_{node_name}", cid)
                if sid:
                    lines.append(f'theme_override_styles/normal = SubResource("{sid}")')
            node_blocks.append("\n".join(lines))
            if el.get("action_id"):
                action_hooks.append((child_prefix, str(el["action_id"])))

        elif etype == "bar":
            lines = [
                f'[node name="{node_name}" type="ProgressBar" parent="{parent_attr}"]',
                *rprops,
                "min_value = 0.0",
                f'max_value = {float(el.get("max_value") or 100.0)}',
                f'value = {float(el.get("value") or 75.0)}',
                "show_percentage = false",
            ]
            if el.get("variation"):
                lines.append(f'theme_type_variation = &"{_gd_escape(el["variation"])}"')
            if cid:
                bg_sid = _sb_for_comp(f"Style_{node_name}_Bg", cid)
                if bg_sid:
                    lines.append(f'theme_override_styles/background = SubResource("{bg_sid}")')
            fill_cid = str(el.get("fill_component_id") or "").strip()
            if fill_cid:
                fill_sid = _sb_for_comp(f"Style_{node_name}_Fill", fill_cid)
                if fill_sid:
                    lines.append(f'theme_override_styles/fill = SubResource("{fill_sid}")')
            node_blocks.append("\n".join(lines))
            if el.get("text"):
                lpos = str(el.get("label_position") or "overlay").strip().lower()
                if lpos == "above":
                    lbl_lines = [
                        f'[node name="{node_name}Label" type="Label" parent="{child_prefix}"]',
                        "layout_mode = 1",
                        "anchor_left = 0.0",
                        "anchor_top = 0.0",
                        "anchor_right = 1.0",
                        "anchor_bottom = 0.0",
                        "offset_left = 2.0",
                        "offset_top = -18.0",
                        "offset_right = -2.0",
                        "offset_bottom = -2.0",
                        f'text = "{_gd_escape(el["text"])}"',
                        "vertical_alignment = 2",
                        "autowrap_mode = 3",
                        "clip_text = true",
                    ]
                elif lpos == "left":
                    lbl_lines = [
                        f'[node name="{node_name}Label" type="Label" parent="{child_prefix}"]',
                        "layout_mode = 1",
                        "anchor_left = 0.0",
                        "anchor_top = 0.0",
                        "anchor_right = 0.0",
                        "anchor_bottom = 1.0",
                        "offset_left = -96.0",
                        "offset_top = 0.0",
                        "offset_right = -6.0",
                        "offset_bottom = 0.0",
                        f'text = "{_gd_escape(el["text"])}"',
                        "horizontal_alignment = 2",
                        "vertical_alignment = 1",
                        "autowrap_mode = 3",
                        "clip_text = true",
                    ]
                else:
                    lbl_lines = [
                        f'[node name="{node_name}Label" type="Label" parent="{child_prefix}"]',
                        "anchor_right = 1.0",
                        "anchor_bottom = 1.0",
                        "offset_left = 8.0",
                        f'text = "{_gd_escape(el["text"])}"',
                        "vertical_alignment = 1",
                        "autowrap_mode = 3",
                        "clip_text = true",
                    ]
                node_blocks.append("\n".join(lbl_lines))

        elif etype == "slot":
            lines = [f'[node name="{node_name}" type="Button" parent="{parent_attr}"]', *rprops]
            if has_full_theme:
                lines.append('theme_type_variation = &"SlotNormal"')
            elif cid:
                sid = _sb_for_comp(f"Style_{node_name}", cid)
                if sid:
                    lines.append(f'theme_override_styles/normal = SubResource("{sid}")')
            node_blocks.append("\n".join(lines))
            if el.get("action_id"):
                action_hooks.append((child_prefix, str(el["action_id"])))

        elif etype == "slot_grid":
            cols = max(1, int(el.get("cols") or 5))
            rows = max(1, int(el.get("rows") or 1))
            gap = max(0, int(el.get("gap") or 8))
            node_blocks.append("\n".join([
                f'[node name="{node_name}" type="GridContainer" parent="{parent_attr}"]',
                *rprops,
                f"columns = {cols}",
                f"theme_override_constants/h_separation = {gap}",
                f"theme_override_constants/v_separation = {gap}",
            ]))
            slot_sid = _sb_for_comp(f"Style_{node_name}_Slot", cid) if (not has_full_theme and cid) else None
            total_slots = cols * rows
            for s_i in range(total_slots):
                slines = [
                    f'[node name="Slot_{s_i + 1}" type="Button" parent="{child_prefix}"]',
                    "custom_minimum_size = Vector2(36, 36)",
                    "size_flags_horizontal = 3",
                    "size_flags_vertical = 3",
                ]
                if has_full_theme:
                    slines.append('theme_type_variation = &"SlotNormal"')
                elif slot_sid:
                    slines.append(f'theme_override_styles/normal = SubResource("{slot_sid}")')
                node_blocks.append("\n".join(slines))

        elif etype == "tab_bar":
            tabs = list(el.get("tabs") or ["Tab 1", "Tab 2"])
            tlines = [
                f'[node name="{node_name}" type="TabBar" parent="{parent_attr}"]',
                *rprops,
                f"tab_count = {len(tabs)}",
            ]
            for ti, ttitle in enumerate(tabs):
                tlines.append(f'tab_{ti}/title = "{_gd_escape(ttitle)}"')
            node_blocks.append("\n".join(tlines))

        elif etype in {"icon", "separator"}:
            if tid and etype == "separator":
                ml, mt, mr, mb = (int(v) for v in margins_map.get(cid, [12, 2, 12, 2]))
                lines = [
                    f'[node name="{node_name}" type="NinePatchRect" parent="{parent_attr}"]',
                    *rprops,
                    f'texture = ExtResource("{tid}")',
                    f"patch_margin_left = {ml}",
                    f"patch_margin_top = {mt}",
                    f"patch_margin_right = {mr}",
                    f"patch_margin_bottom = {mb}",
                ]
            else:
                lines = [
                    f'[node name="{node_name}" type="TextureRect" parent="{parent_attr}"]',
                    *rprops,
                    *( [f'texture = ExtResource("{tid}")'] if tid else [] ),
                    "expand_mode = 1",
                    "stretch_mode = 5",
                ]
            node_blocks.append("\n".join(lines))

        else:  # label
            align_map = {"left": 0, "center": 1, "right": 2}
            ha = align_map.get(str(el.get("align") or "left").lower(), 0)
            col = ui_kit_exporters._rgba_to_godot_color(str(el.get("text_color") or "#EEF3FA"))
            node_blocks.append("\n".join([
                f'[node name="{node_name}" type="Label" parent="{parent_attr}"]',
                *rprops,
                f'text = "{_gd_escape(el.get("text") or el.get("name") or "Label")}"',
                f"horizontal_alignment = {ha}",
                "vertical_alignment = 1",
                "autowrap_mode = 3",
                "clip_text = true",
                f'theme_override_font_sizes/font_size = {int(el.get("font_size") or 16)}',
                f"theme_override_colors/font_color = {col}",
            ]))

    load_steps = len(ext_resources) + len(sub_resources) + 1
    root_name = export_formats.to_pascal_node_name(slug) or "UILayoutRoot"
    ext_block = "\n".join(
        f'[ext_resource type="{rtype}" path="{rpath}" id="{rid}"]'
        for rtype, rpath, rid in ext_resources
    )
    root_lines = [
        f'[node name="{root_name}" type="Control"]',
        "layout_mode = 3",
        "anchors_preset = 15",
        "anchor_right = 1.0",
        "anchor_bottom = 1.0",
        "grow_horizontal = 2",
        "grow_vertical = 2",
        pixel_line.rstrip("\n") if pixel_line else "",
        'script = ExtResource("1_script")',
        'theme = ExtResource("2_theme")' if has_full_theme else "",
    ]
    root_lines = [ln for ln in root_lines if ln]

    tscn_parts = [
        f"[gd_scene load_steps={load_steps} format=3]",
        "",
        ext_block,
        "",
        *([ "\n\n".join(sub_resources), "" ] if sub_resources else []),
        "\n".join(root_lines),
        "",
        "\n\n".join(node_blocks),
        "",
    ]
    (scenes_dir / f"{slug}.tscn").write_text("\n".join(tscn_parts), encoding="utf-8")
    created.append(f"scenes/{slug}.tscn")

    hook_lines = [
        f'\tvar btn_{idx} := get_node_or_null("{nname}")\n\tif btn_{idx} is BaseButton:\n\t\tbtn_{idx}.pressed.connect(func() -> void: _on_action("{_gd_escape(aid)}"))'
        for idx, (nname, aid) in enumerate(action_hooks)
    ]
    gd_lines = [
        "extends Control",
        "",
        "signal action_triggered(action_id: String)",
        "",
        f'const DESIGN_RESOLUTION := Vector2i({design_w}, {design_h})',
        "",
        "func _ready() -> void:",
        *(hook_lines if hook_lines else ["\tpass"]),
        "",
        "func _on_action(action_id: String) -> void:",
        "\taction_triggered.emit(action_id)",
        "",
        "func set_bar_value(bar_node_name: String, new_val: float, max_val: float = -1.0) -> void:",
        "\tvar node := get_node_or_null(bar_node_name)",
        "\tif node is ProgressBar:",
        "\t\tif max_val > 0.0:",
        "\t\t\tnode.max_value = max_val",
        "\t\tnode.value = new_val",
        "",
        "func set_label_text(label_node_name: String, new_text: String) -> void:",
        "\tvar node := get_node_or_null(label_node_name)",
        "\tif node is Label:",
        "\t\tnode.text = new_text",
        "",
    ]
    (scenes_dir / f"{slug}.gd").write_text("\n".join(gd_lines), encoding="utf-8")
    created.append(f"scenes/{slug}.gd")
    return created


def _unity_element_rect(
    el: dict[str, Any],
    design_w: int,
    design_h: int,
    *,
    parent_el: dict[str, Any] | None = None,
) -> dict[str, Any]:
    x = float(el.get("x") or 0)
    y = float(el.get("y") or 0)
    w = float(max(16, int(el.get("width") or 64)))
    h = float(max(8, int(el.get("height") or 32)))
    if parent_el is not None:
        pw = float(max(16, int(parent_el.get("width") or design_w)))
        ph = float(max(8, int(parent_el.get("height") or design_h)))
        rel_x, rel_y = x, y
    else:
        pw, ph = float(design_w), float(design_h)
        rel_x, rel_y = x, y

    ax0, ay0, ax1, ay1 = ui_layout_builder.anchor_tuple(str(el.get("anchor") or "top_left"))

    u_min_x, u_max_x = ax0, ax1
    u_min_y, u_max_y = round(1.0 - ay1, 4), round(1.0 - ay0, 4)

    cx_u = rel_x + w * 0.5
    cy_u = ph - (rel_y + h * 0.5)
    ax_mid = (u_min_x + u_max_x) * 0.5 * pw
    ay_mid = (u_min_y + u_max_y) * 0.5 * ph
    anchor_w = (u_max_x - u_min_x) * pw
    anchor_h = (u_max_y - u_min_y) * ph

    return {
        "anchorMin": [round(u_min_x, 4), u_min_y],
        "anchorMax": [round(u_max_x, 4), u_max_y],
        "pivot": [0.5, 0.5],
        "anchoredPosition": [round(cx_u - ax_mid, 2), round(cy_u - ay_mid, 2)],
        "sizeDelta": [round(w - anchor_w, 2), round(h - anchor_h, 2)],
    }


def _export_unity_layout(
    pack_dir: Path,
    slug: str,
    layout: dict[str, Any],
    margins_map: dict[str, list[int]],
    guid_map: dict[str, str],
    rel_map: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    pascal = export_formats.to_pascal_node_name(slug) or "GameUILayout"
    design_w = max(320, int(layout.get("canvas_width") or 1280))
    design_h = max(240, int(layout.get("canvas_height") or 720))

    elems = _topo_sort_elements(list(layout.get("elements") or []))
    elems_by_id = {str(e.get("id") or f"el_{i}"): e for i, e in enumerate(elems)}
    unity_elems = []
    for i, el in enumerate(elems):
        cid = str(el.get("component_id") or "")
        fill_cid = str(el.get("fill_component_id") or "")
        pid = str(el.get("parent_id") or "").strip()
        par_el = elems_by_id.get(pid) if (pid and pid != str(el.get("id") or "")) else None
        ml, mt, mr, mb = (int(v) for v in margins_map.get(cid, [0, 0, 0, 0]))
        unity_elems.append({
            "id": el["id"],
            "name": el["name"],
            "type": el["type"],
            "parent_id": pid if par_el is not None else "",
            "width": int(max(16, int(el.get("width") or 64))),
            "height": int(max(8, int(el.get("height") or 32))),
            "component_id": cid,
            "fill_component_id": fill_cid,
            "texture_guid": guid_map.get(cid, ""),
            "fill_texture_guid": guid_map.get(fill_cid, ""),
            "hover_texture_guid": guid_map.get("button_hover", ""),
            "pressed_texture_guid": guid_map.get("button_pressed", ""),
            "disabled_texture_guid": guid_map.get("button_disabled", ""),
            "rectTransform": _unity_element_rect(el, design_w, design_h, parent_el=par_el),
            "nineSliceBorder": [ml, mb, mr, mt],  # Unity Vector4(left, bottom, right, top)
            "z_index": el["z_index"],
            "visible": el["visible"],
            "opacity": el["opacity"],
            "text": el["text"],
            "font_size": el["font_size"],
            "text_color": el["text_color"],
            "align": el["align"],
            "value": el["value"],
            "max_value": el["max_value"],
            "cols": el["cols"],
            "rows": el["rows"],
            "gap": el["gap"],
            "tabs": el["tabs"],
            "action_id": el["action_id"],
        })

    unity_doc = {
        "schema_version": 1,
        "layout_id": layout["id"],
        "name": layout["name"],
        "canvasScaler": {
            "uiScaleMode": "ScaleWithScreenSize",
            "referenceResolution": [design_w, design_h],
            "matchWidthOrHeight": 0.5,
        },
        "textures_folder": f"Assets/GameAssetStudio/UI/{slug}/Textures",
        "prefab_path": f"Assets/GameAssetStudio/UI/{slug}/{pascal}.prefab",
        "elements": unity_elems,
    }

    u_root = pack_dir / "unity" / "Assets" / "GameAssetStudio" / "UI" / slug
    u_ed = pack_dir / "unity" / "Assets" / "Editor"
    u_root.mkdir(parents=True, exist_ok=True)
    u_ed.mkdir(parents=True, exist_ok=True)

    json_txt = json.dumps(unity_doc, indent=2)
    (pack_dir / "unity" / "ui_layout_unity.json").write_text(json_txt, encoding="utf-8")
    (u_root / "ui_layout_unity.json").write_text(json_txt, encoding="utf-8")

    cs_rel = f"unity/Assets/Editor/ImportGameAssetStudioUILayout_{pascal}.cs"
    cs_code = f'''#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.UI;

public static class ImportGameAssetStudioUILayout_{pascal}
{{
    [Serializable] private class CanvasCfg {{ public int[] referenceResolution; }}
    [Serializable] private class RectCfg {{ public float[] anchorMin; public float[] anchorMax; public float[] pivot; public float[] anchoredPosition; public float[] sizeDelta; }}
    [Serializable] private class ElCfg {{
        public string id; public string name; public string type; public string parent_id; public int width; public int height;
        public string component_id; public string fill_component_id;
        public string texture_guid; public string fill_texture_guid; public string hover_texture_guid; public string pressed_texture_guid; public string disabled_texture_guid;
        public RectCfg rectTransform; public bool visible;
        public float opacity; public string text; public int font_size; public string text_color; public string align;
        public float value; public float max_value; public int cols; public int rows; public int gap; public string[] tabs;
    }}
    [Serializable] private class DocCfg {{ public string name; public string prefab_path; public CanvasCfg canvasScaler; public ElCfg[] elements; }}

    private static Sprite LoadSpr(string guid)
    {{
        if (string.IsNullOrEmpty(guid)) return null;
        string p = AssetDatabase.GUIDToAssetPath(guid);
        return string.IsNullOrEmpty(p) ? null : AssetDatabase.LoadAssetAtPath<Sprite>(p);
    }}

    private static TextAnchor ParseAlign(string align, TextAnchor fallback = TextAnchor.MiddleLeft)
    {{
        if (string.Equals(align, "center", StringComparison.OrdinalIgnoreCase)) return TextAnchor.MiddleCenter;
        if (string.Equals(align, "right", StringComparison.OrdinalIgnoreCase)) return TextAnchor.MiddleRight;
        if (string.Equals(align, "left", StringComparison.OrdinalIgnoreCase)) return TextAnchor.MiddleLeft;
        return fallback;
    }}

    [MenuItem("Tools/GameAssetStudio/Import UI Layout/{pascal}")]
    public static void BuildPrefab()
    {{
        string jsonPath = "Assets/GameAssetStudio/UI/{slug}/ui_layout_unity.json";
        if (!File.Exists(jsonPath)) {{ Debug.LogError("Missing " + jsonPath); return; }}
        DocCfg doc = JsonUtility.FromJson<DocCfg>(File.ReadAllText(jsonPath));
        Font defaultFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf") ?? Resources.GetBuiltinResource<Font>("Arial.ttf");

        GameObject root = new GameObject("{pascal}_Canvas", typeof(Canvas), typeof(CanvasScaler), typeof(GraphicRaycaster));
        Canvas canvas = root.GetComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        CanvasScaler scaler = root.GetComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        if (doc.canvasScaler != null && doc.canvasScaler.referenceResolution != null && doc.canvasScaler.referenceResolution.Length == 2)
            scaler.referenceResolution = new Vector2(doc.canvasScaler.referenceResolution[0], doc.canvasScaler.referenceResolution[1]);

        var byId = new Dictionary<string, GameObject>();
        foreach (ElCfg el in doc.elements)
        {{
            string goId = string.IsNullOrEmpty(el.id) ? el.type : el.id;
            GameObject go = new GameObject(goId, typeof(RectTransform));
            Transform parentTf = (!string.IsNullOrEmpty(el.parent_id) && byId.TryGetValue(el.parent_id, out GameObject parGo))
                ? parGo.transform
                : root.transform;
            go.transform.SetParent(parentTf, false);
            if (!string.IsNullOrEmpty(el.id)) byId[el.id] = go;
            go.SetActive(el.visible);
            RectTransform rt = go.GetComponent<RectTransform>();
            rt.anchorMin = new Vector2(el.rectTransform.anchorMin[0], el.rectTransform.anchorMin[1]);
            rt.anchorMax = new Vector2(el.rectTransform.anchorMax[0], el.rectTransform.anchorMax[1]);
            rt.pivot = new Vector2(0.5f, 0.5f);
            rt.anchoredPosition = new Vector2(el.rectTransform.anchoredPosition[0], el.rectTransform.anchoredPosition[1]);
            rt.sizeDelta = new Vector2(el.rectTransform.sizeDelta[0], el.rectTransform.sizeDelta[1]);
            if (el.opacity > 0f && el.opacity < 0.999f)
            {{
                CanvasGroup cg = go.AddComponent<CanvasGroup>();
                cg.alpha = Mathf.Clamp01(el.opacity);
            }}

            Sprite spr = LoadSpr(el.texture_guid);

            if (el.type == "vbox")
            {{
                VerticalLayoutGroup vlg = go.AddComponent<VerticalLayoutGroup>();
                vlg.spacing = Mathf.Max(0f, el.gap);
                vlg.childControlWidth = false; vlg.childControlHeight = false;
            }}
            else if (el.type == "hbox")
            {{
                HorizontalLayoutGroup hlg = go.AddComponent<HorizontalLayoutGroup>();
                hlg.spacing = Mathf.Max(0f, el.gap);
                hlg.childControlWidth = false; hlg.childControlHeight = false;
            }}
            else if (el.type == "grid_container")
            {{
                int cCols = Mathf.Max(1, el.cols);
                float availW = el.width > 0 ? el.width : Mathf.Max(64f, rt.sizeDelta.x);
                float cellS = Mathf.Max(24f, (availW - el.gap * (cCols - 1)) / cCols);
                GridLayoutGroup glg = go.AddComponent<GridLayoutGroup>();
                glg.spacing = new Vector2(el.gap, el.gap);
                glg.constraint = GridLayoutGroup.Constraint.FixedColumnCount;
                glg.constraintCount = cCols;
                glg.cellSize = new Vector2(cellS, cellS);
            }}
            else if (el.type == "margin_container")
            {{
                VerticalLayoutGroup mlg = go.AddComponent<VerticalLayoutGroup>();
                int pad = Mathf.Max(4, el.gap);
                mlg.padding = new RectOffset(pad, pad, pad, pad);
                mlg.childControlWidth = true; mlg.childControlHeight = true;
            }}
            else if (el.type == "label")
            {{
                Text lbl = go.AddComponent<Text>();
                lbl.font = defaultFont;
                lbl.text = el.text;
                lbl.fontSize = Mathf.Max(8, el.font_size);
                lbl.alignment = ParseAlign(el.align, TextAnchor.MiddleLeft);
                lbl.horizontalOverflow = HorizontalWrapMode.Wrap;
                lbl.verticalOverflow = VerticalWrapMode.Overflow;
                if (ColorUtility.TryParseHtmlString(el.text_color, out Color col)) lbl.color = col;
            }}
            else if (el.type == "slot_grid")
            {{
                int cols = Mathf.Max(1, el.cols);
                int rows = Mathf.Max(1, el.rows);
                float availW = el.width > 0 ? el.width : Mathf.Max(64f, rt.sizeDelta.x);
                float availH = el.height > 0 ? el.height : Mathf.Max(64f, rt.sizeDelta.y);
                GridLayoutGroup gl = go.AddComponent<GridLayoutGroup>();
                gl.spacing = new Vector2(el.gap, el.gap);
                gl.constraint = GridLayoutGroup.Constraint.FixedColumnCount;
                gl.constraintCount = cols;
                float cw = Mathf.Max(16f, (availW - el.gap * (cols - 1)) / cols);
                float ch = Mathf.Max(16f, (availH - el.gap * (rows - 1)) / rows);
                gl.cellSize = new Vector2(cw, ch);
                for (int si = 0; si < cols * rows; si++)
                {{
                    GameObject slotGo = new GameObject("Slot_" + (si + 1), typeof(RectTransform), typeof(Image), typeof(Button));
                    slotGo.transform.SetParent(go.transform, false);
                    Image sImg = slotGo.GetComponent<Image>();
                    if (spr != null) {{ sImg.sprite = spr; sImg.type = Image.Type.Sliced; }}
                    else sImg.color = new Color(0.15f, 0.21f, 0.30f, 0.92f);
                    slotGo.GetComponent<Button>().targetGraphic = sImg;
                }}
            }}
            else if (el.type == "tab_bar")
            {{
                HorizontalLayoutGroup hl = go.AddComponent<HorizontalLayoutGroup>();
                hl.spacing = Mathf.Max(2f, el.gap);
                hl.childForceExpandWidth = true;
                hl.childForceExpandHeight = true;
                string[] tabs = (el.tabs != null && el.tabs.Length > 0) ? el.tabs : new string[] {{ "Tab 1", "Tab 2" }};
                for (int ti = 0; ti < tabs.Length; ti++)
                {{
                    GameObject tabGo = new GameObject("Tab_" + (ti + 1), typeof(RectTransform), typeof(Image), typeof(Button));
                    tabGo.transform.SetParent(go.transform, false);
                    Image tImg = tabGo.GetComponent<Image>();
                    if (spr != null) {{ tImg.sprite = spr; tImg.type = Image.Type.Sliced; }}
                    else tImg.color = (ti == 0) ? new Color(0.20f, 0.30f, 0.45f, 0.95f) : new Color(0.12f, 0.17f, 0.25f, 0.90f);
                    tabGo.GetComponent<Button>().targetGraphic = tImg;
                    GameObject tLblGo = new GameObject("Text", typeof(RectTransform), typeof(Text));
                    tLblGo.transform.SetParent(tabGo.transform, false);
                    RectTransform tlRt = tLblGo.GetComponent<RectTransform>();
                    tlRt.anchorMin = Vector2.zero; tlRt.anchorMax = Vector2.one; tlRt.sizeDelta = Vector2.zero;
                    Text tt = tLblGo.GetComponent<Text>();
                    tt.font = defaultFont;
                    tt.text = tabs[ti];
                    tt.alignment = TextAnchor.MiddleCenter;
                    tt.fontSize = Mathf.Max(8, el.font_size);
                    if (ColorUtility.TryParseHtmlString(el.text_color, out Color tCol)) tt.color = tCol;
                }}
            }}
            else
            {{
                Image img = go.AddComponent<Image>();
                if (spr != null)
                {{
                    img.sprite = spr;
                    if (el.type == "icon")
                    {{
                        img.type = Image.Type.Simple;
                        img.preserveAspect = true;
                    }}
                    else
                    {{
                        img.type = Image.Type.Sliced;
                    }}
                }}
                if (el.type == "button" || el.type == "slot")
                {{
                    Button btn = go.AddComponent<Button>();
                    btn.targetGraphic = img;
                    Sprite hovSpr = LoadSpr(el.hover_texture_guid);
                    Sprite prsSpr = LoadSpr(el.pressed_texture_guid);
                    Sprite disSpr = LoadSpr(el.disabled_texture_guid);
                    if (hovSpr != null || prsSpr != null || disSpr != null)
                    {{
                        btn.transition = Selectable.Transition.SpriteSwap;
                        btn.spriteState = new SpriteState {{ highlightedSprite = hovSpr, pressedSprite = prsSpr, disabledSprite = disSpr }};
                    }}
                    if (!string.IsNullOrEmpty(el.text))
                    {{
                        GameObject tgo = new GameObject("Text", typeof(RectTransform), typeof(Text));
                        tgo.transform.SetParent(go.transform, false);
                        RectTransform trt = tgo.GetComponent<RectTransform>();
                        trt.anchorMin = Vector2.zero; trt.anchorMax = Vector2.one; trt.sizeDelta = Vector2.zero;
                        Text bt = tgo.GetComponent<Text>();
                        bt.font = defaultFont;
                        bt.text = el.text;
                        bt.alignment = ParseAlign(el.align, TextAnchor.MiddleCenter);
                        bt.fontSize = Mathf.Max(8, el.font_size);
                        bt.horizontalOverflow = HorizontalWrapMode.Wrap;
                        if (ColorUtility.TryParseHtmlString(el.text_color, out Color bCol)) bt.color = bCol;
                    }}
                }}
                else if (el.type == "bar")
                {{
                    Slider s = go.AddComponent<Slider>();
                    s.interactable = false;
                    s.minValue = 0f; s.maxValue = Mathf.Max(1f, el.max_value); s.value = el.value;
                    GameObject fillArea = new GameObject("Fill Area", typeof(RectTransform));
                    fillArea.transform.SetParent(go.transform, false);
                    RectTransform faRt = fillArea.GetComponent<RectTransform>();
                    faRt.anchorMin = Vector2.zero; faRt.anchorMax = Vector2.one;
                    faRt.offsetMin = new Vector2(4f, 4f); faRt.offsetMax = new Vector2(-4f, -4f);
                    GameObject fillGo = new GameObject("Fill", typeof(RectTransform), typeof(Image));
                    fillGo.transform.SetParent(fillArea.transform, false);
                    RectTransform fRt = fillGo.GetComponent<RectTransform>();
                    fRt.anchorMin = Vector2.zero; fRt.anchorMax = Vector2.one; fRt.sizeDelta = Vector2.zero;
                    Image fImg = fillGo.GetComponent<Image>();
                    Sprite fillSpr = LoadSpr(el.fill_texture_guid);
                    if (fillSpr != null) {{ fImg.sprite = fillSpr; fImg.type = Image.Type.Sliced; }}
                    else fImg.color = new Color(0.85f, 0.30f, 0.36f, 1f);
                    s.fillRect = fRt;
                    if (!string.IsNullOrEmpty(el.text))
                    {{
                        GameObject lgo = new GameObject("Text", typeof(RectTransform), typeof(Text));
                        lgo.transform.SetParent(go.transform, false);
                        RectTransform lrt = lgo.GetComponent<RectTransform>();
                        lrt.anchorMin = Vector2.zero; lrt.anchorMax = Vector2.one; lrt.offsetMin = new Vector2(8f, 0f); lrt.offsetMax = Vector2.zero;
                        Text lt = lgo.GetComponent<Text>();
                        lt.font = defaultFont; lt.text = el.text; lt.alignment = TextAnchor.MiddleLeft;
                        lt.fontSize = Mathf.Max(8, el.font_size);
                        if (ColorUtility.TryParseHtmlString(el.text_color, out Color lCol)) lt.color = lCol;
                    }}
                }}
            }}
        }}

        string outPrefab = string.IsNullOrEmpty(doc.prefab_path) ? "Assets/GameAssetStudio/UI/{slug}/{pascal}.prefab" : doc.prefab_path;
        PrefabUtility.SaveAsPrefabAsset(root, outPrefab);
        UnityEngine.Object.DestroyImmediate(root);
        AssetDatabase.SaveAssets();
        Debug.Log("Saved GameAssetStudio UI prefab: " + outPrefab);
    }}
}}
#endif
'''
    (pack_dir / cs_rel).write_text(cs_code, encoding="utf-8")

    # Also emit native Unity UI Toolkit (.uxml + .uss) files
    ui_rel_dir = f"unity/Assets/GameAssetStudio/UI/{slug}"
    uxml_rel = f"{ui_rel_dir}/{slug}_Layout.uxml"
    uss_rel = f"{ui_rel_dir}/{slug}_Layout.uss"
    uxml_nodes: list[str] = []
    uss_rules: list[str] = [
        f".gas-root {{ width: {design_w}px; height: {design_h}px; position: relative; }}",
    ]
    for el in elems:
        cls = f"el-{ui_layout_builder.sanitize_slug(str(el.get('id') or 'el'), 'el')}"
        etype = str(el.get("type") or "panel")
        x = int(el.get("x") or 0)
        y = int(el.get("y") or 0)
        w = max(16, int(el.get("width") or 64))
        h = max(8, int(el.get("height") or 32))
        op = float(el.get("opacity") if el.get("opacity") is not None else 1.0)
        cid = str(el.get("component_id") or "")
        ml, mt, mr, mb = (int(v) for v in margins_map.get(cid, [0, 0, 0, 0]))
        uss_lines = [
            f".{cls} {{",
            "  position: absolute;",
            f"  left: {x}px;",
            f"  top: {y}px;",
            f"  width: {w}px;",
            f"  height: {h}px;",
            f"  opacity: {op:.3f};",
            f"  font-size: {int(el.get('font_size') or 16)}px;",
            f"  color: {el.get('text_color') or '#EEF3FA'};",
        ]
        if cid and (rel_map is None or cid in rel_map):
            tex_fname = Path(rel_map[cid]).name if (rel_map and cid in rel_map) else f"{cid}.png"
            uss_lines.extend([
                f'  background-image: url("Textures/{tex_fname}");',
                f"  -unity-slice-left: {ml};",
                f"  -unity-slice-top: {mt};",
                f"  -unity-slice-right: {mr};",
                f"  -unity-slice-bottom: {mb};",
            ])
        uss_lines.append("}")
        uss_rules.append("\n".join(uss_lines))
        safe_txt = str(el.get("text") or "").replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
        tag = "ui:Button" if etype == "button" else ("ui:Label" if etype == "label" else ("ui:ProgressBar" if etype == "bar" else "ui:VisualElement"))
        txt_attr = f' text="{safe_txt}"' if (safe_txt and etype in {"button", "label"}) else ""
        uxml_nodes.append(f'    <{tag} name="{el["id"]}" class="{cls}"{txt_attr} />')

    uxml_text = "\n".join([
        '<ui:UXML xmlns:ui="UnityEngine.UIElements" xmlns:uie="UnityEditor.UIElements">',
        f'  <Style src="{slug}_Layout.uss" />',
        '  <ui:VisualElement name="LayoutRoot" class="gas-root">',
        *uxml_nodes,
        '  </ui:VisualElement>',
        '</ui:UXML>',
        '',
    ])
    (pack_dir / uss_rel).write_text("\n\n".join(uss_rules) + "\n", encoding="utf-8")
    (pack_dir / uxml_rel).write_text(uxml_text, encoding="utf-8")

    created = [
        "unity/ui_layout_unity.json",
        f"unity/Assets/GameAssetStudio/UI/{slug}/ui_layout_unity.json",
        uxml_rel,
        uss_rel,
        cs_rel,
    ]
    return (created, unity_doc)


def export_ui_layout_pack(
    layouts_root: Path,
    ui_kits_root: Path,
    packs_root: Path,
    layout_id: str,
    *,
    target_engine: str = "godot4",
    godot_res_root: str = "",
    pack_name: str = "",
) -> dict[str, Any]:
    """Export an interactive UI layout bundle for Godot 4, Unity uGUI, or Generic JSON/PNG."""
    engine = str(target_engine or "godot4").strip().lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported target_engine {engine!r}; supported: {SUPPORTED_ENGINES}")

    layout = ui_layout_builder.get_ui_layout(layouts_root, layout_id)
    if layout is None:
        raise FileNotFoundError(f"Unknown UI layout: {layout_id}")

    kit = ui_kit.get_ui_kit(ui_kits_root, str(layout["ui_kit_id"])) if layout.get("ui_kit_id") else None
    slug = ui_layout_builder.sanitize_slug(pack_name or layout["id"])[:20].strip("_-") or "ui_layout"
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"{ts}_{slug}_{engine}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug) if engine == "godot4" else None

    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    unity_tex_dir = (
        (pack_dir / "unity" / "Assets" / "GameAssetStudio" / "UI" / slug / "Textures")
        if engine == "unity"
        else None
    )
    rel_map, margins_map, guid_map, copied_tex = _copy_kit_textures(
        pack_dir, kit, ui_kits_root, unity_tex_dir=unity_tex_dir
    )

    preview = ui_layout_builder.render_ui_layout_image(layout, ui_kits_root=ui_kits_root)
    preview.save(pack_dir / "preview.png", "PNG")
    qa = ui_layout_builder.run_ui_layout_qa(layout, kit)

    engine_files: list[str] = []
    if engine == "godot4":
        assert res_root is not None
        engine_files = _export_godot4_layout(pack_dir, res_root, slug, layout, kit, rel_map, margins_map)
        import_sidecars = export_formats.write_godot_import_sidecars_for_pack(
            pack_dir,
            res_root,
            pixel_crisp=bool((kit or {}).get("pixel_crisp", False)),
        )
        engine_files.extend(s for s in import_sidecars if s not in engine_files)
    elif engine == "unity":
        engine_files, _ = _export_unity_layout(pack_dir, slug, layout, margins_map, guid_map, rel_map=rel_map)

    manifest = {
        "schema_version": 1,
        "pack_id": pack_id,
        "layout_id": layout["id"],
        "name": layout["name"],
        "ui_kit_id": layout.get("ui_kit_id") or None,
        "target_engine": engine,
        "godot_res_root": res_root,
        "canvas_width": layout["canvas_width"],
        "canvas_height": layout["canvas_height"],
        "elements": layout["elements"],
        "textures": rel_map,
        "engine_files": engine_files,
        "qa": qa,
    }
    (pack_dir / "layout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (pack_dir / "qa_report.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    zip_path = packs_root / f"{pack_id}.zip"
    all_files = sorted(p for p in pack_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            arc = p.relative_to(pack_dir).as_posix()
            zf.write(p, arc, compress_type=export_formats.zip_compression_for(arc))

    return {
        "ok": True,
        "pack_id": pack_id,
        "layout_id": layout["id"],
        "target_engine": engine,
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "scene_path": f"{res_root}/scenes/{slug}.tscn" if engine == "godot4" else None,
        "files_count": len(all_files),
        "engine_files": engine_files,
        "texture_files": copied_tex,
        "qa": qa,
    }
