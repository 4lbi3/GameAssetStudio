"""Engine-specific UI-kit export adapters decoupled from the generation core."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any
import zipfile

from PIL import Image

try:
    from studio_runtime import engine_integrations, export_formats, ui_kit
except ImportError:
    import engine_integrations  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]
    import ui_kit  # type: ignore[no-redef]

SUPPORTED_ENGINES = ("godot4", "unity", "generic")


def _gd_escape(text: Any) -> str:
    return str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _rgba_to_godot_color(hex_str: str, alpha: float = 1.0) -> str:
    r, g, b, a_i = ui_kit.hex_to_rgba(hex_str, int(round(alpha * 255)))
    a = round(a_i / 255.0, 3)
    return f"Color({r / 255.0:.3f}, {g / 255.0:.3f}, {b / 255.0:.3f}, {a:.3f})"


def _bundled_font_files_for_kit(ds: dict[str, Any]) -> tuple[str, str, list[str]]:
    """Select bundled open-source TTF fonts matching kit geometry and return filenames."""
    gstyle = str(ds.get("geometry_style") or "soft_rounded").lower()
    font_src_dir = Path(__file__).resolve().parent / "assets" / "fonts"
    has_silk = (
        (font_src_dir / "Silkscreen-Regular.ttf").is_file()
        and (font_src_dir / "Silkscreen-Bold.ttf").is_file()
    )
    all_fonts = [
        "DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSerif.ttf",
        "DejaVuSerif-Bold.ttf",
        "DejaVuSansMono.ttf",
        "DejaVuSansMono-Bold.ttf",
    ]
    if has_silk:
        all_fonts.extend(["Silkscreen-Regular.ttf", "Silkscreen-Bold.ttf"])
    if gstyle == "ornate_bevel":
        heading, body = "DejaVuSerif-Bold.ttf", "DejaVuSans.ttf"
    elif gstyle == "pixel_crisp":
        if has_silk:
            heading, body = "Silkscreen-Bold.ttf", "Silkscreen-Regular.ttf"
        else:
            heading, body = "DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"
    elif gstyle == "tactical_chamfer":
        heading, body = "DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"
    else:
        heading, body = "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"
    return heading, body, all_fonts


def _copy_bundled_fonts(pack_dir: Path, ds: dict[str, Any]) -> tuple[str, str, list[str]]:
    font_src_dir = Path(__file__).resolve().parent / "assets" / "fonts"
    fonts_out_dir = pack_dir / "fonts"
    fonts_out_dir.mkdir(parents=True, exist_ok=True)
    heading, body, all_fonts = _bundled_font_files_for_kit(ds)
    copied: list[str] = []
    for fname in all_fonts:
        src = font_src_dir / fname
        if src.is_file():
            shutil.copy2(src, fonts_out_dir / fname)
            copied.append(f"fonts/{fname}")
    for lic_name in ("LICENSE.txt", "OFL-Silkscreen.txt"):
        lic = font_src_dir / lic_name
        if lic.is_file():
            shutil.copy2(lic, fonts_out_dir / lic_name)
            copied.append(f"fonts/{lic_name}")
    return heading, body, copied


def _build_godot_theme_tres(
    res_root: str,
    kit: dict[str, Any],
    exported_rel_map: dict[str, str],
    *,
    heading_font_file: str = "DejaVuSans-Bold.ttf",
    body_font_file: str = "DejaVuSans.ttf",
) -> str:
    ds = kit["design_system"]
    pal = ds["palette"]
    typo = ds["typography"]
    margins = ds["nine_slice_margins"]

    tex_keys = [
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

    ext_lines = [
        f'[ext_resource type="Texture2D" path="{res_root}/{exported_rel_map.get(cid, f"textures/panels/{cid}.png")}" id="tex_{alias}"]'
        for alias, cid in tex_keys
    ]
    ext_lines.append(f'[ext_resource type="FontFile" path="{res_root}/fonts/{heading_font_file}" id="font_heading"]')
    ext_lines.append(f'[ext_resource type="FontFile" path="{res_root}/fonts/{body_font_file}" id="font_body"]')

    def _sb_tex(sid: str, alias: str, cid: str, pad: tuple[int, int, int, int]) -> str:
        ml, mt, mr, mb = (int(x) for x in margins.get(cid, [16, 16, 16, 16]))
        cl, ct, cr, cb = pad
        return "\n".join([
            f'[sub_resource type="StyleBoxTexture" id="{sid}"]',
            f"content_margin_left = {float(cl)}",
            f"content_margin_top = {float(ct)}",
            f"content_margin_right = {float(cr)}",
            f"content_margin_bottom = {float(cb)}",
            f'texture = ExtResource("tex_{alias}")',
            f"texture_margin_left = {float(ml)}",
            f"texture_margin_top = {float(mt)}",
            f"texture_margin_right = {float(mr)}",
            f"texture_margin_bottom = {float(mb)}",
            "axis_stretch_horizontal = 0",
            "axis_stretch_vertical = 0",
        ])

    sub_blocks = [
        _sb_tex("Style_panel_window", "window", "panel_window", (18, 16, 18, 18)),
        _sb_tex("Style_panel_sub", "sub", "panel_sub", (12, 12, 12, 12)),
        _sb_tex("Style_panel_tooltip", "tooltip", "panel_tooltip", (14, 12, 14, 12)),
        _sb_tex("Style_frame_header", "header", "frame_header", (18, 8, 18, 8)),
        _sb_tex("Style_slot_empty", "slot_empty", "slot_empty", (6, 6, 6, 6)),
        _sb_tex("Style_slot_normal", "slot_normal", "slot_normal", (6, 6, 6, 6)),
        _sb_tex("Style_slot_selected", "slot_selected", "slot_selected", (6, 6, 6, 6)),
        _sb_tex("Style_btn_normal", "btn_normal", "button_normal", (16, 10, 16, 10)),
        _sb_tex("Style_btn_hover", "btn_hover", "button_hover", (16, 10, 16, 10)),
        _sb_tex("Style_btn_pressed", "btn_pressed", "button_pressed", (16, 11, 16, 9)),
        _sb_tex("Style_btn_focus", "btn_focus", "button_focus", (16, 10, 16, 10)),
        _sb_tex("Style_btn_disabled", "btn_disabled", "button_disabled", (16, 10, 16, 10)),
        _sb_tex("Style_tab_normal", "tab_normal", "tab_normal", (14, 7, 14, 7)),
        _sb_tex("Style_tab_selected", "tab_selected", "tab_selected", (14, 7, 14, 7)),
        _sb_tex("Style_tab_hover", "tab_hover", "tab_hover", (14, 7, 14, 7)),
        _sb_tex("Style_bar_frame", "bar_frame", "bar_frame", (4, 4, 4, 4)),
        _sb_tex("Style_bar_health", "bar_health", "bar_fill_health", (0, 0, 0, 0)),
        _sb_tex("Style_bar_stamina", "bar_stamina", "bar_fill_stamina", (0, 0, 0, 0)),
        _sb_tex("Style_bar_mana", "bar_mana", "bar_fill_mana", (0, 0, 0, 0)),
    ]

    load_steps = len(ext_lines) + len(sub_blocks) + 1
    c_primary = _rgba_to_godot_color(pal["text_primary"])
    c_accent = _rgba_to_godot_color(pal["accent_gold_bright"])
    c_pressed_txt = _rgba_to_godot_color(pal.get("accent_gold_bright") or pal["text_primary"])
    c_muted = _rgba_to_godot_color(pal["text_muted"])

    res_lines = [
        f'[gd_resource type="Theme" load_steps={load_steps} format=3]',
        "",
        *ext_lines,
        "",
        "\n\n".join(sub_blocks),
        "",
        "[resource]",
        'default_font = ExtResource("font_body")',
        f"default_font_size = {int(typo['body_size'])}",
        f"Label/colors/font_color = {c_primary}",
        f"RichTextLabel/colors/default_color = {c_primary}",
        f"Button/colors/font_color = {c_primary}",
        f"Button/colors/font_hover_color = {c_accent}",
        f"Button/colors/font_pressed_color = {c_pressed_txt}",
        f"Button/colors/font_focus_color = {c_accent}",
        f"Button/colors/font_disabled_color = {c_muted}",
        f"Button/font_sizes/font_size = {int(ds['buttons']['font_size'])}",
        'Button/styles/normal = SubResource("Style_btn_normal")',
        'Button/styles/hover = SubResource("Style_btn_hover")',
        'Button/styles/pressed = SubResource("Style_btn_pressed")',
        'Button/styles/focus = SubResource("Style_btn_focus")',
        'Button/styles/disabled = SubResource("Style_btn_disabled")',
        f"LineEdit/colors/font_color = {c_primary}",
        f"LineEdit/colors/font_placeholder_color = {c_muted}",
        f"LineEdit/colors/caret_color = {c_accent}",
        'LineEdit/styles/normal = SubResource("Style_slot_empty")',
        'LineEdit/styles/focus = SubResource("Style_slot_selected")',
        'LineEdit/styles/read_only = SubResource("Style_panel_sub")',
        f"CheckBox/colors/font_color = {c_primary}",
        f"CheckBox/colors/font_hover_color = {c_accent}",
        f"CheckBox/colors/font_pressed_color = {c_pressed_txt}",
        f"CheckBox/colors/font_disabled_color = {c_muted}",
        'CheckBox/styles/normal = SubResource("Style_slot_empty")',
        'CheckBox/styles/hover = SubResource("Style_slot_normal")',
        'CheckBox/styles/pressed = SubResource("Style_slot_selected")',
        'CheckBox/styles/focus = SubResource("Style_btn_focus")',
        'HSlider/styles/slider = SubResource("Style_bar_frame")',
        'HSlider/styles/grabber_area = SubResource("Style_bar_stamina")',
        'HSlider/styles/grabber_area_highlight = SubResource("Style_bar_health")',
        f"OptionButton/colors/font_color = {c_primary}",
        f"OptionButton/colors/font_hover_color = {c_accent}",
        'OptionButton/styles/normal = SubResource("Style_btn_normal")',
        'OptionButton/styles/hover = SubResource("Style_btn_hover")',
        'OptionButton/styles/pressed = SubResource("Style_btn_pressed")',
        'OptionButton/styles/focus = SubResource("Style_btn_focus")',
        'OptionButton/styles/disabled = SubResource("Style_btn_disabled")',
        'HScrollBar/styles/scroll = SubResource("Style_bar_frame")',
        'HScrollBar/styles/grabber = SubResource("Style_btn_normal")',
        'HScrollBar/styles/grabber_highlight = SubResource("Style_btn_hover")',
        'HScrollBar/styles/grabber_pressed = SubResource("Style_btn_pressed")',
        'VScrollBar/styles/scroll = SubResource("Style_bar_frame")',
        'VScrollBar/styles/grabber = SubResource("Style_btn_normal")',
        'VScrollBar/styles/grabber_highlight = SubResource("Style_btn_hover")',
        'VScrollBar/styles/grabber_pressed = SubResource("Style_btn_pressed")',
        'PanelContainer/styles/panel = SubResource("Style_panel_window")',
        'SubPanel/base_type = "PanelContainer"',
        'SubPanel/styles/panel = SubResource("Style_panel_sub")',
        'TooltipBox/base_type = "PanelContainer"',
        'TooltipBox/styles/panel = SubResource("Style_panel_tooltip")',
        'HeaderBanner/base_type = "PanelContainer"',
        'HeaderBanner/styles/panel = SubResource("Style_frame_header")',
        'HeadingLabel/base_type = "Label"',
        f"HeadingLabel/colors/font_color = {c_accent}",
        'HeadingLabel/fonts/font = ExtResource("font_heading")',
        f"HeadingLabel/font_sizes/font_size = {int(typo['title_size'])}",
        'SubHeadingLabel/base_type = "Label"',
        f"SubHeadingLabel/colors/font_color = {c_accent}",
        'SubHeadingLabel/fonts/font = ExtResource("font_heading")',
        f"SubHeadingLabel/font_sizes/font_size = {int(typo['heading_size'])}",
        'MutedLabel/base_type = "Label"',
        f"MutedLabel/colors/font_color = {c_muted}",
        f"MutedLabel/font_sizes/font_size = {int(typo['caption_size'])}",
        'SlotNormal/base_type = "Button"',
        'SlotNormal/styles/normal = SubResource("Style_slot_normal")',
        'SlotNormal/styles/hover = SubResource("Style_slot_selected")',
        'SlotNormal/styles/pressed = SubResource("Style_slot_selected")',
        'SlotNormal/styles/focus = SubResource("Style_slot_selected")',
        'SlotEmpty/base_type = "Button"',
        'SlotEmpty/styles/normal = SubResource("Style_slot_empty")',
        'SlotEmpty/styles/hover = SubResource("Style_slot_normal")',
        'SlotEmpty/styles/pressed = SubResource("Style_slot_selected")',
        'SlotEmpty/styles/focus = SubResource("Style_slot_selected")',
        'SlotSelected/base_type = "Button"',
        'SlotSelected/styles/normal = SubResource("Style_slot_selected")',
        'SlotSelected/styles/hover = SubResource("Style_slot_selected")',
        'SlotSelected/styles/pressed = SubResource("Style_slot_selected")',
        'SlotSelected/styles/focus = SubResource("Style_slot_selected")',
        f"TabBar/colors/font_selected_color = {c_accent}",
        f"TabBar/colors/font_unselected_color = {c_muted}",
        f"TabBar/colors/font_hovered_color = {c_primary}",
        'TabBar/styles/tab_selected = SubResource("Style_tab_selected")',
        'TabBar/styles/tab_unselected = SubResource("Style_tab_normal")',
        'TabBar/styles/tab_hovered = SubResource("Style_tab_hover")',
        'TabBar/styles/tab_focus = SubResource("Style_tab_selected")',
        'HealthBar/base_type = "ProgressBar"',
        'HealthBar/styles/background = SubResource("Style_bar_frame")',
        'HealthBar/styles/fill = SubResource("Style_bar_health")',
        'StaminaBar/base_type = "ProgressBar"',
        'StaminaBar/styles/background = SubResource("Style_bar_frame")',
        'StaminaBar/styles/fill = SubResource("Style_bar_stamina")',
        'ManaBar/base_type = "ProgressBar"',
        'ManaBar/styles/background = SubResource("Style_bar_frame")',
        'ManaBar/styles/fill = SubResource("Style_bar_mana")',
        "",
    ]
    return "\n".join(res_lines)


def _export_godot4_files(
    pack_dir: Path,
    res_root: str,
    kit: dict[str, Any],
    comps: list[dict[str, Any]],
    exported_rel_map: dict[str, str],
) -> list[str]:
    ds = kit["design_system"]
    pal = ds["palette"]
    copy_cfg = kit.get("ui_copy") or {}
    pixel_filter_line = "texture_filter = 1\n" if ds.get("geometry_style") == "pixel_crisp" else ""

    window_title = _gd_escape(copy_cfg.get("window_title") or kit["name"].upper())
    currency_text = _gd_escape(copy_cfg.get("currency_text") or "0")
    vitals_heading = _gd_escape(copy_cfg.get("vitals_heading") or "Status")
    hint_text = _gd_escape(copy_cfg.get("hint_text") or "Select a slot using mouse, keyboard, or gamepad.")
    empty_title = _gd_escape(copy_cfg.get("empty_slot_title") or "Empty Slot")
    empty_sub = _gd_escape(copy_cfg.get("empty_slot_subtitle") or "Available")
    empty_stats = _gd_escape(copy_cfg.get("empty_slot_stats") or "No stats.")
    empty_lore = _gd_escape(copy_cfg.get("empty_slot_lore") or "No item selected.")

    tabs_spec = copy_cfg.get("tabs") or [{"title": "All Items", "categories": []}]
    vitals_spec = list(copy_cfg.get("vitals") or [
        {"key": "vital_1", "label": "Primary", "current": 420, "max": 500, "variation": "HealthBar"},
        {"key": "vital_2", "label": "Secondary", "current": 180, "max": 220, "variation": "StaminaBar"},
        {"key": "vital_3", "label": "Tertiary", "current": 310, "max": 360, "variation": "ManaBar"},
    ])
    while len(vitals_spec) < 3:
        idx = len(vitals_spec) + 1
        vars_map = ["HealthBar", "StaminaBar", "ManaBar"]
        vitals_spec.append({"key": f"vital_{idx}", "label": f"Vital {idx}", "current": 75, "max": 100, "variation": vars_map[idx - 1]})

    actions_spec = list(copy_cfg.get("actions") or ["Select", "Activate", "Inspect", "Remove", "Locked"])
    while len(actions_spec) < 5:
        actions_spec.append(f"Action {len(actions_spec) + 1}")

    dialogue_speaker = _gd_escape(copy_cfg.get("dialogue_speaker") or "Speaker")
    dialogue_text = _gd_escape(copy_cfg.get("dialogue_text") or f"Greetings! This dialogue frame uses {kit['name']}.")
    dialogue_choices = list(copy_cfg.get("dialogue_choices") or ["Continue", "Ask Details", "Open Bag", "Locked"])
    while len(dialogue_choices) < 4:
        dialogue_choices.append(f"Option {len(dialogue_choices) + 1}")

    menu_subtitle = _gd_escape(copy_cfg.get("menu_subtitle") or kit["name"])
    menu_items = list(copy_cfg.get("menu_items") or ["New Game", "Continue", "Settings", "Credits", "Locked Mode"])
    while len(menu_items) < 5:
        menu_items.append(f"Menu {len(menu_items) + 1}")

    theme_dir = pack_dir / "theme"
    comp_dir = pack_dir / "scenes" / "components"
    scenes_dir = pack_dir / "scenes"
    theme_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    heading_ttf, body_ttf, copied_fonts = _copy_bundled_fonts(pack_dir, ds)
    sep_comp = next((c for c in comps if c.get("id") == "separator_ornate"), None)
    sep_m = (
        sep_comp.get("nine_slice_margins")
        if sep_comp and isinstance(sep_comp.get("nine_slice_margins"), (list, tuple)) and len(sep_comp["nine_slice_margins"]) == 4
        else ds.get("nine_slice_margins", {}).get("separator_ornate", [28, 4, 28, 4])
    )
    sep_ml, sep_mt, sep_mr, sep_mb = (int(x) for x in sep_m)

    (theme_dir / "ui_theme.tres").write_text(
        _build_godot_theme_tres(
            res_root,
            kit,
            exported_rel_map,
            heading_font_file=heading_ttf,
            body_font_file=body_ttf,
        ),
        encoding="utf-8",
    )
    created = [
        *copied_fonts,
        "theme/ui_theme.tres",
        "scenes/components/inventory_slot.gd",
        "scenes/components/InventorySlot.tscn",
        "scenes/components/stat_bar.gd",
        "scenes/components/StatBar.tscn",
        "scenes/components/item_tooltip_panel.gd",
        "scenes/components/ItemTooltipPanel.tscn",
        "scenes/inventory_demo.gd",
        "scenes/inventory_demo.tscn",
        "scenes/hud_demo.gd",
        "scenes/hud_demo.tscn",
        "scenes/dialogue_demo.gd",
        "scenes/dialogue_demo.tscn",
        "scenes/main_menu_demo.gd",
        "scenes/main_menu_demo.tscn",
    ]

    (comp_dir / "inventory_slot.gd").write_text(
        '''extends Button

@onready var icon_rect: TextureRect = $Margin/IconTexture
@onready var count_label: Label = $Margin/CountLabel

var item_data: Dictionary = {}
var is_selected_slot: bool = false

func _ready() -> void:
\tfocus_mode = Control.FOCUS_ALL
\t_refresh_visual()

func set_slot_item(data: Dictionary, icon_tex: Texture2D = null) -> void:
\titem_data = data.duplicate()
\tif is_instance_valid(icon_rect):
\t\ticon_rect.texture = icon_tex
\t\ticon_rect.visible = icon_tex != null
\tif is_instance_valid(count_label):
\t\tvar qty: int = int(item_data.get("count", 0))
\t\tcount_label.text = str(qty) if qty > 1 else ""
\t\tcount_label.visible = qty > 1
\t_refresh_visual()

func set_selected_state(selected: bool) -> void:
\tis_selected_slot = selected
\t_refresh_visual()

func _refresh_visual() -> void:
\tif is_selected_slot:
\t\ttheme_type_variation = &"SlotSelected"
\telif item_data.is_empty():
\t\ttheme_type_variation = &"SlotEmpty"
\telse:
\t\ttheme_type_variation = &"SlotNormal"
''',
        encoding="utf-8",
    )

    (comp_dir / "InventorySlot.tscn").write_text(
        f'''[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="{res_root}/scenes/components/inventory_slot.gd" id="1_script"]

[node name="InventorySlot" type="Button"]
custom_minimum_size = Vector2(76, 76)
focus_mode = 2
theme_type_variation = &"SlotEmpty"
script = ExtResource("1_script")

[node name="Margin" type="MarginContainer" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
mouse_filter = 2
theme_override_constants/margin_left = 8
theme_override_constants/margin_top = 8
theme_override_constants/margin_right = 8
theme_override_constants/margin_bottom = 8

[node name="IconTexture" type="TextureRect" parent="Margin"]
layout_mode = 2
mouse_filter = 2
expand_mode = 1
stretch_mode = 5

[node name="CountLabel" type="Label" parent="Margin"]
visible = false
layout_mode = 2
size_flags_horizontal = 8
size_flags_vertical = 8
theme_override_colors/font_shadow_color = Color(0.05, 0.05, 0.08, 0.95)
theme_override_constants/shadow_offset_x = 1
theme_override_constants/shadow_offset_y = 1
theme_override_font_sizes/font_size = 13
text = "1"
horizontal_alignment = 2
vertical_alignment = 2
''',
        encoding="utf-8",
    )

    (comp_dir / "stat_bar.gd").write_text(
        '''extends VBoxContainer

@export var stat_name: String = "Vital"
@export var max_stat: float = 100.0
@export var current_stat: float = 75.0
@export var bar_variation: StringName = &"HealthBar"

@onready var name_label: Label = $HeaderRow/StatNameLabel
@onready var value_label: Label = $HeaderRow/StatValueLabel
@onready var progress: ProgressBar = $Bar

func _ready() -> void:
\tapply_stat(stat_name, current_stat, max_stat, bar_variation)

func apply_stat(label_text: String, cur_val: float, max_val: float, variation: StringName) -> void:
\tstat_name = label_text
\tcurrent_stat = cur_val
\tmax_stat = maxf(1.0, max_val)
\tbar_variation = variation
\tif is_instance_valid(name_label):
\t\tname_label.text = stat_name
\tif is_instance_valid(value_label):
\t\tvalue_label.text = "%d / %d" % [int(round(current_stat)), int(round(max_stat))]
\tif is_instance_valid(progress):
\t\tprogress.theme_type_variation = bar_variation
\t\tprogress.max_value = max_stat
\t\tprogress.value = clampf(current_stat, 0.0, max_stat)
''',
        encoding="utf-8",
    )

    (comp_dir / "StatBar.tscn").write_text(
        f'''[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="{res_root}/scenes/components/stat_bar.gd" id="1_script"]

[node name="StatBar" type="VBoxContainer"]
theme_override_constants/separation = 3
script = ExtResource("1_script")

[node name="HeaderRow" type="HBoxContainer" parent="."]
layout_mode = 2

[node name="StatNameLabel" type="Label" parent="HeaderRow"]
layout_mode = 2
size_flags_horizontal = 3
text = "{_gd_escape(vitals_spec[0].get('label', 'Primary'))}"

[node name="StatValueLabel" type="Label" parent="HeaderRow"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "100 / 100"
horizontal_alignment = 2

[node name="Bar" type="ProgressBar" parent="."]
custom_minimum_size = Vector2(0, 26)
layout_mode = 2
theme_type_variation = &"HealthBar"
value = 80.0
show_percentage = false
''',
        encoding="utf-8",
    )

    c_accent = _rgba_to_godot_color(pal["accent_gold_bright"])
    (comp_dir / "item_tooltip_panel.gd").write_text(
        f'''extends PanelContainer

@onready var preview_icon: TextureRect = $VBox/TopRow/PreviewFrame/Margin/Icon
@onready var title_label: Label = $VBox/TopRow/TitleCol/ItemTitleLabel
@onready var rarity_label: Label = $VBox/TopRow/TitleCol/ItemRarityLabel
@onready var stats_label: Label = $VBox/StatsLabel
@onready var lore_label: RichTextLabel = $VBox/LoreText

func show_item(data: Dictionary, icon_tex: Texture2D = null) -> void:
\tif data.is_empty():
\t\tpreview_icon.texture = null
\t\ttitle_label.text = "{empty_title}"
\t\trarity_label.text = "{empty_sub}"
\t\tstats_label.text = "{empty_stats}"
\t\tlore_label.text = "{empty_lore}"
\t\treturn
\tpreview_icon.texture = icon_tex
\ttitle_label.text = str(data.get("name", "Item"))
\trarity_label.text = "%s · %s" % [str(data.get("rarity", "Common")), str(data.get("category", "general")).capitalize()]
\tstats_label.text = str(data.get("stats", ""))
\tlore_label.text = str(data.get("lore", ""))
''',
        encoding="utf-8",
    )

    (comp_dir / "ItemTooltipPanel.tscn").write_text(
        f'''[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="{res_root}/scenes/components/item_tooltip_panel.gd" id="1_script"]

[node name="ItemTooltipPanel" type="PanelContainer"]
theme_type_variation = &"TooltipBox"
script = ExtResource("1_script")

[node name="VBox" type="VBoxContainer" parent="."]
layout_mode = 2
theme_override_constants/separation = 8

[node name="TopRow" type="HBoxContainer" parent="VBox"]
layout_mode = 2
theme_override_constants/separation = 12

[node name="PreviewFrame" type="PanelContainer" parent="VBox/TopRow"]
custom_minimum_size = Vector2(68, 68)
layout_mode = 2
theme_type_variation = &"SubPanel"

[node name="Margin" type="MarginContainer" parent="VBox/TopRow/PreviewFrame"]
layout_mode = 2
theme_override_constants/margin_left = 4
theme_override_constants/margin_top = 4
theme_override_constants/margin_right = 4
theme_override_constants/margin_bottom = 4

[node name="Icon" type="TextureRect" parent="VBox/TopRow/PreviewFrame/Margin"]
layout_mode = 2
expand_mode = 1
stretch_mode = 5

[node name="TitleCol" type="VBoxContainer" parent="VBox/TopRow"]
layout_mode = 2
size_flags_horizontal = 3
alignment = 1

[node name="ItemTitleLabel" type="Label" parent="VBox/TopRow/TitleCol"]
layout_mode = 2
theme_type_variation = &"SubHeadingLabel"
text = "Selected Item"
autowrap_mode = 2

[node name="ItemRarityLabel" type="Label" parent="VBox/TopRow/TitleCol"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "Rarity · Category"

[node name="StatsLabel" type="Label" parent="VBox"]
layout_mode = 2
theme_override_colors/font_color = {c_accent}
text = "Stats"
autowrap_mode = 2

[node name="LoreText" type="RichTextLabel" parent="VBox"]
custom_minimum_size = Vector2(0, 62)
layout_mode = 2
size_flags_vertical = 3
bbcode_enabled = false
text = "Item description."
fit_content = true
''',
        encoding="utf-8",
    )

    icon_comps = [c for c in comps if c["kind"] == "icon" and c["id"] in exported_rel_map]
    icon_paths_gd = [f'\t"{_gd_escape(c["id"])}": "{res_root}/{exported_rel_map[c["id"]]}"' for c in icon_comps]
    item_entries = [
        f'\t{{"id": "{_gd_escape(c["id"])}", "name": "{_gd_escape(c["name"])}", "category": "{_gd_escape(c.get("category") or "general")}", "rarity": "{_gd_escape(c.get("rarity") or "Common")}", "stats": "{_gd_escape(c.get("stats") or "")}", "lore": "{_gd_escape(c.get("lore") or "")}", "count": {int(c.get("count") or 1)}}}'
        for c in icon_comps
    ]

    tab_cats_gd = [
        "[" + ", ".join(f'"{_gd_escape(cat)}"' for cat in (t.get("categories") or [])) + "]"
        for t in tabs_spec
    ]
    vitals_gd = [
        f'\t{{"label": "{_gd_escape(v.get("label"))}", "current": {float(v.get("current", 100))}, "max": {float(v.get("max", 100))}, "variation": &"{_gd_escape(v.get("variation") or "HealthBar")}"}}'
        for v in vitals_spec[:3]
    ]

    (scenes_dir / "inventory_demo.gd").write_text(
        "\n".join([
            "extends Control",
            "",
            f'const SLOT_SCENE: PackedScene = preload("{res_root}/scenes/components/InventorySlot.tscn")',
            "",
            "const ICON_PATHS: Dictionary = {",
            ",\n".join(icon_paths_gd),
            "}",
            "",
            "const CATALOGUE_ITEMS: Array[Dictionary] = [",
            ",\n".join(item_entries),
            "]",
            "",
            "const TAB_CATEGORY_FILTERS: Array = [",
            ",\n".join(f"\t{cats}" for cats in tab_cats_gd),
            "]",
            "",
            "const VITALS_CONFIG: Array[Dictionary] = [",
            ",\n".join(vitals_gd),
            "]",
            "",
            "@onready var window_panel: PanelContainer = $Center/WindowPanel",
            "@onready var title_label: Label = $Center/WindowPanel/RootVBox/HeaderBanner/HeaderRow/TitleLabel",
            "@onready var gold_label: Label = $Center/WindowPanel/RootVBox/HeaderBanner/HeaderRow/GoldLabel",
            "@onready var category_tabs: TabBar = $Center/WindowPanel/RootVBox/BodyHBox/LeftCol/CategoryTabs",
            "@onready var slot_grid: GridContainer = $Center/WindowPanel/RootVBox/BodyHBox/LeftCol/SlotPanel/SlotGrid",
            "@onready var status_label: Label = $Center/WindowPanel/RootVBox/BodyHBox/LeftCol/StatusFeedbackLabel",
            "@onready var health_bar = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/VitalsPanel/VitalsVBox/HealthStat",
            "@onready var stamina_bar = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/VitalsPanel/VitalsVBox/StaminaStat",
            "@onready var mana_bar = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/VitalsPanel/VitalsVBox/ManaStat",
            "@onready var tooltip_panel = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/ItemTooltipPanel",
            "@onready var equip_btn: Button = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow/EquipButton",
            "@onready var use_btn: Button = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow/UseButton",
            "@onready var compare_btn: Button = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow/CompareButton",
            "@onready var drop_btn: Button = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow/DropButton",
            "@onready var sell_btn: Button = $Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow/SellButton",
            "",
            "var _slots: Array = []",
            "var _textures: Dictionary = {}",
            "var _selected_index: int = 0",
            "var _vital_bars: Array = []",
            "var _vital_vals: Array[float] = []",
            "",
            "func _ready() -> void:",
            "\tfor cid in ICON_PATHS.keys():",
            "\t\t_textures[cid] = load(ICON_PATHS[cid])",
            "\tvar grid_count: int = 16 if CATALOGUE_ITEMS.size() > 8 else 8",
            "\tfor idx in range(grid_count):",
            "\t\tvar slot = SLOT_SCENE.instantiate()",
            '\t\tslot.name = "Slot_%d" % idx',
            "\t\tslot.pressed.connect(_on_slot_selected.bind(idx))",
            "\t\tslot.focus_entered.connect(_on_slot_selected.bind(idx))",
            "\t\tslot_grid.add_child(slot)",
            "\t\t_slots.append(slot)",
            "\tcategory_tabs.tab_changed.connect(_on_tab_changed)",
            "\tequip_btn.pressed.connect(_on_action_pressed.bind(equip_btn.text, 0))",
            "\tuse_btn.pressed.connect(_on_action_pressed.bind(use_btn.text, 1))",
            "\tcompare_btn.pressed.connect(_on_action_pressed.bind(compare_btn.text, 2))",
            "\tdrop_btn.pressed.connect(_on_action_pressed.bind(drop_btn.text, 3))",
            "\tsell_btn.pressed.connect(_on_action_pressed.bind(sell_btn.text, 4))",
            "\t_vital_bars = [health_bar, stamina_bar, mana_bar]",
            "\tfor vi in range(3):",
            "\t\tvar cfg: Dictionary = VITALS_CONFIG[vi]",
            '\t\t_vital_vals.append(float(cfg["current"]))',
            '\t\t_vital_bars[vi].apply_stat(str(cfg["label"]), float(cfg["current"]), float(cfg["max"]), cfg["variation"])',
            "\t_populate_tab(0)",
            "\t_on_slot_selected(0)",
            "",
            "func _populate_tab(tab_idx: int) -> void:",
            "\tvar allowed: Array = TAB_CATEGORY_FILTERS[tab_idx] if tab_idx < TAB_CATEGORY_FILTERS.size() else []",
            "\tvar filtered: Array[Dictionary] = []",
            "\tfor item in CATALOGUE_ITEMS:",
            "\t\tif allowed.is_empty() or str(item.get(\"category\", \"\")) in allowed:",
            "\t\t\tfiltered.append(item)",
            "\tfor i in range(_slots.size()):",
            "\t\tif i < filtered.size():",
            "\t\t\tvar it: Dictionary = filtered[i]",
            '\t\t\t_slots[i].set_slot_item(it, _textures.get(it["id"], null))',
            "\t\telse:",
            "\t\t\t_slots[i].set_slot_item({}, null)",
            "\t_on_slot_selected(0)",
            "",
            "func _on_tab_changed(tab_idx: int) -> void:",
            "\t_populate_tab(tab_idx)",
            '\tstatus_label.text = "Viewing tab: %s" % category_tabs.get_tab_title(tab_idx)',
            "",
            "func _on_slot_selected(idx: int) -> void:",
            "\t_selected_index = idx",
            "\tfor i in range(_slots.size()):",
            "\t\t_slots[i].set_selected_state(i == idx)",
            "\tvar data: Dictionary = _slots[idx].item_data",
            '\tvar tex = _textures.get(data.get("id", ""), null) if not data.is_empty() else null',
            "\ttooltip_panel.show_item(data, tex)",
            "",
            "func _on_action_pressed(action_label: String, action_idx: int) -> void:",
            "\tvar data: Dictionary = _slots[_selected_index].item_data",
            "\tif action_idx == 1 and not data.is_empty():",
            "\t\tfor vi in [0, 2]:",
            "\t\t\tvar cfg: Dictionary = VITALS_CONFIG[vi]",
            '\t\t\t_vital_vals[vi] = minf(float(cfg["max"]), _vital_vals[vi] + 25.0)',
            '\t\t\t_vital_bars[vi].apply_stat(str(cfg["label"]), _vital_vals[vi], float(cfg["max"]), cfg["variation"])',
            '\tstatus_label.text = "%s: %s" % [action_label, str(data.get("name", "Empty Slot"))]',
            "",
        ]),
        encoding="utf-8",
    )

    tab_attrs = [f'tab_{idx}/title = "{_gd_escape(t.get("title") or f"Tab {idx + 1}")}"' for idx, t in enumerate(tabs_spec)]
    tab_attrs_block = "\n".join(tab_attrs)
    backdrop_c = _rgba_to_godot_color(pal["panel_bg_deep"])
    sep_rel = exported_rel_map.get("separator_ornate", "textures/panels/separator_ornate.png")
    ind_rel = exported_rel_map.get("selection_indicator", "textures/tabs/selection_indicator.png")

    (scenes_dir / "inventory_demo.tscn").write_text(
        f'''[gd_scene load_steps=7 format=3]

[ext_resource type="Theme" path="{res_root}/theme/ui_theme.tres" id="1_theme"]
[ext_resource type="Script" path="{res_root}/scenes/inventory_demo.gd" id="2_script"]
[ext_resource type="Texture2D" path="{res_root}/{sep_rel}" id="3_sep"]
[ext_resource type="Texture2D" path="{res_root}/{ind_rel}" id="4_ind"]
[ext_resource type="PackedScene" path="{res_root}/scenes/components/StatBar.tscn" id="5_stat"]
[ext_resource type="PackedScene" path="{res_root}/scenes/components/ItemTooltipPanel.tscn" id="6_tooltip"]

[node name="InventoryDemo" type="Control"]
layout_mode = 3
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
{pixel_filter_line}theme = ExtResource("1_theme")
script = ExtResource("2_script")

[node name="Backdrop" type="ColorRect" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
color = {backdrop_c}

[node name="Center" type="CenterContainer" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2

[node name="WindowPanel" type="PanelContainer" parent="Center"]
custom_minimum_size = Vector2(1040, 596)
layout_mode = 2

[node name="RootVBox" type="VBoxContainer" parent="Center/WindowPanel"]
layout_mode = 2
theme_override_constants/separation = 12

[node name="HeaderBanner" type="PanelContainer" parent="Center/WindowPanel/RootVBox"]
layout_mode = 2
theme_type_variation = &"HeaderBanner"

[node name="HeaderRow" type="HBoxContainer" parent="Center/WindowPanel/RootVBox/HeaderBanner"]
layout_mode = 2
theme_override_constants/separation = 12

[node name="CrestIcon" type="TextureRect" parent="Center/WindowPanel/RootVBox/HeaderBanner/HeaderRow"]
custom_minimum_size = Vector2(24, 24)
layout_mode = 2
texture = ExtResource("4_ind")
expand_mode = 1
stretch_mode = 5

[node name="TitleLabel" type="Label" parent="Center/WindowPanel/RootVBox/HeaderBanner/HeaderRow"]
layout_mode = 2
size_flags_horizontal = 3
theme_type_variation = &"HeadingLabel"
text = "{window_title}"

[node name="GoldLabel" type="Label" parent="Center/WindowPanel/RootVBox/HeaderBanner/HeaderRow"]
layout_mode = 2
theme_type_variation = &"SubHeadingLabel"
text = "{currency_text}"
horizontal_alignment = 2

[node name="OrnateDivider" type="NinePatchRect" parent="Center/WindowPanel/RootVBox"]
custom_minimum_size = Vector2(0, 14)
layout_mode = 2
texture = ExtResource("3_sep")
patch_margin_left = {sep_ml}
patch_margin_top = {sep_mt}
patch_margin_right = {sep_mr}
patch_margin_bottom = {sep_mb}

[node name="BodyHBox" type="HBoxContainer" parent="Center/WindowPanel/RootVBox"]
layout_mode = 2
size_flags_vertical = 3
theme_override_constants/separation = 16

[node name="LeftCol" type="VBoxContainer" parent="Center/WindowPanel/RootVBox/BodyHBox"]
layout_mode = 2
size_flags_horizontal = 3
theme_override_constants/separation = 10

[node name="CategoryTabs" type="TabBar" parent="Center/WindowPanel/RootVBox/BodyHBox/LeftCol"]
layout_mode = 2
current_tab = 0
tab_count = {len(tabs_spec)}
{tab_attrs_block}

[node name="SlotPanel" type="PanelContainer" parent="Center/WindowPanel/RootVBox/BodyHBox/LeftCol"]
layout_mode = 2
size_flags_vertical = 3
theme_type_variation = &"SubPanel"

[node name="SlotGrid" type="GridContainer" parent="Center/WindowPanel/RootVBox/BodyHBox/LeftCol/SlotPanel"]
layout_mode = 2
size_flags_horizontal = 4
size_flags_vertical = 4
theme_override_constants/h_separation = 10
theme_override_constants/v_separation = 10
columns = 4

[node name="StatusFeedbackLabel" type="Label" parent="Center/WindowPanel/RootVBox/BodyHBox/LeftCol"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "{hint_text}"

[node name="RightCol" type="VBoxContainer" parent="Center/WindowPanel/RootVBox/BodyHBox"]
custom_minimum_size = Vector2(468, 0)
layout_mode = 2
theme_override_constants/separation = 12

[node name="VitalsPanel" type="PanelContainer" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol"]
layout_mode = 2
theme_type_variation = &"SubPanel"

[node name="VitalsVBox" type="VBoxContainer" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/VitalsPanel"]
layout_mode = 2
theme_override_constants/separation = 8

[node name="VitalsTitle" type="Label" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/VitalsPanel/VitalsVBox"]
layout_mode = 2
theme_type_variation = &"SubHeadingLabel"
text = "{vitals_heading}"

[node name="HealthStat" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/VitalsPanel/VitalsVBox" instance=ExtResource("5_stat")]
layout_mode = 2

[node name="StaminaStat" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/VitalsPanel/VitalsVBox" instance=ExtResource("5_stat")]
layout_mode = 2

[node name="ManaStat" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/VitalsPanel/VitalsVBox" instance=ExtResource("5_stat")]
layout_mode = 2

[node name="ItemTooltipPanel" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol" instance=ExtResource("6_tooltip")]
layout_mode = 2
size_flags_vertical = 3

[node name="ActionsRow" type="HBoxContainer" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol"]
layout_mode = 2
theme_override_constants/separation = 8

[node name="EquipButton" type="Button" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow"]
custom_minimum_size = Vector2(0, 40)
layout_mode = 2
size_flags_horizontal = 3
theme_override_font_sizes/font_size = 13
text = "{_gd_escape(actions_spec[0])}"

[node name="UseButton" type="Button" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow"]
custom_minimum_size = Vector2(0, 40)
layout_mode = 2
size_flags_horizontal = 3
theme_override_font_sizes/font_size = 13
text = "{_gd_escape(actions_spec[1])}"

[node name="CompareButton" type="Button" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow"]
custom_minimum_size = Vector2(0, 40)
layout_mode = 2
size_flags_horizontal = 3
theme_override_font_sizes/font_size = 13
text = "{_gd_escape(actions_spec[2])}"

[node name="DropButton" type="Button" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow"]
custom_minimum_size = Vector2(0, 40)
layout_mode = 2
size_flags_horizontal = 3
theme_override_font_sizes/font_size = 13
text = "{_gd_escape(actions_spec[3])}"

[node name="SellButton" type="Button" parent="Center/WindowPanel/RootVBox/BodyHBox/RightCol/ActionsRow"]
custom_minimum_size = Vector2(0, 40)
layout_mode = 2
size_flags_horizontal = 3
theme_override_font_sizes/font_size = 13
disabled = true
text = "{_gd_escape(actions_spec[4])}"
''',
        encoding="utf-8",
    )

    # 2. HUD Demo (Top-Left Vitals + Top-Right Header + Bottom Hotbar)
    (scenes_dir / "hud_demo.gd").write_text(
        "\n".join([
            "extends Control",
            "",
            f'const SLOT_SCENE: PackedScene = preload("{res_root}/scenes/components/InventorySlot.tscn")',
            "",
            "const ICON_PATHS: Dictionary = {",
            ",\n".join(icon_paths_gd),
            "}",
            "",
            "const CATALOGUE_ITEMS: Array[Dictionary] = [",
            ",\n".join(item_entries),
            "]",
            "",
            "const VITALS_CONFIG: Array[Dictionary] = [",
            ",\n".join(vitals_gd),
            "]",
            "",
            "@onready var vital_1 = $Margin/Root/TopRow/VitalsPanel/VitalsVBox/Vital1",
            "@onready var vital_2 = $Margin/Root/TopRow/VitalsPanel/VitalsVBox/Vital2",
            "@onready var vital_3 = $Margin/Root/TopRow/VitalsPanel/VitalsVBox/Vital3",
            "@onready var hotbar_row: HBoxContainer = $Margin/Root/BottomCenter/HotbarPanel/HotbarVBox/HotbarRow",
            "@onready var hotbar_status: Label = $Margin/Root/BottomCenter/HotbarPanel/HotbarVBox/HotbarStatus",
            "",
            "var _slots: Array = []",
            "var _textures: Dictionary = {}",
            "",
            "func _ready() -> void:",
            "\tfor cid in ICON_PATHS.keys():",
            "\t\t_textures[cid] = load(ICON_PATHS[cid])",
            "\tvar bars := [vital_1, vital_2, vital_3]",
            "\tfor vi in range(3):",
            "\t\tvar cfg: Dictionary = VITALS_CONFIG[vi]",
            '\t\tbars[vi].apply_stat(str(cfg["label"]), float(cfg["current"]), float(cfg["max"]), cfg["variation"])',
            "\tfor idx in range(6):",
            "\t\tvar slot = SLOT_SCENE.instantiate()",
            '\t\tslot.name = "HotbarSlot_%d" % idx',
            "\t\tslot.pressed.connect(_on_hotbar_selected.bind(idx))",
            "\t\tslot.focus_entered.connect(_on_hotbar_selected.bind(idx))",
            "\t\thotbar_row.add_child(slot)",
            "\t\tif idx < CATALOGUE_ITEMS.size():",
            "\t\t\tvar it: Dictionary = CATALOGUE_ITEMS[idx]",
            '\t\t\tslot.set_slot_item(it, _textures.get(it["id"], null))',
            "\t\telse:",
            "\t\t\tslot.set_slot_item({}, null)",
            "\t\t_slots.append(slot)",
            "\t_on_hotbar_selected(0)",
            "",
            "func _on_hotbar_selected(idx: int) -> void:",
            "\tfor i in range(_slots.size()):",
            "\t\t_slots[i].set_selected_state(i == idx)",
            "\tvar data: Dictionary = _slots[idx].item_data",
            '\thotbar_status.text = "Slot %d: %s" % [idx + 1, str(data.get("name", "Empty"))]',
            "",
        ]),
        encoding="utf-8",
    )

    (scenes_dir / "hud_demo.tscn").write_text(
        f'''[gd_scene load_steps=5 format=3]

[ext_resource type="Theme" path="{res_root}/theme/ui_theme.tres" id="1_theme"]
[ext_resource type="Script" path="{res_root}/scenes/hud_demo.gd" id="2_script"]
[ext_resource type="Texture2D" path="{res_root}/{ind_rel}" id="3_ind"]
[ext_resource type="PackedScene" path="{res_root}/scenes/components/StatBar.tscn" id="4_stat"]

[node name="HUDDemo" type="Control"]
layout_mode = 3
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
{pixel_filter_line}theme = ExtResource("1_theme")
script = ExtResource("2_script")

[node name="MockWorld" type="ColorRect" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
color = {backdrop_c}

[node name="Margin" type="MarginContainer" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
theme_override_constants/margin_left = 24
theme_override_constants/margin_top = 24
theme_override_constants/margin_right = 24
theme_override_constants/margin_bottom = 24

[node name="Root" type="VBoxContainer" parent="Margin"]
layout_mode = 2

[node name="TopRow" type="HBoxContainer" parent="Margin/Root"]
layout_mode = 2
theme_override_constants/separation = 16

[node name="VitalsPanel" type="PanelContainer" parent="Margin/Root/TopRow"]
custom_minimum_size = Vector2(360, 0)
layout_mode = 2
theme_type_variation = &"SubPanel"

[node name="VitalsVBox" type="VBoxContainer" parent="Margin/Root/TopRow/VitalsPanel"]
layout_mode = 2
theme_override_constants/separation = 6

[node name="VitalsTitle" type="Label" parent="Margin/Root/TopRow/VitalsPanel/VitalsVBox"]
layout_mode = 2
theme_type_variation = &"SubHeadingLabel"
text = "{vitals_heading}"

[node name="Vital1" parent="Margin/Root/TopRow/VitalsPanel/VitalsVBox" instance=ExtResource("4_stat")]
layout_mode = 2

[node name="Vital2" parent="Margin/Root/TopRow/VitalsPanel/VitalsVBox" instance=ExtResource("4_stat")]
layout_mode = 2

[node name="Vital3" parent="Margin/Root/TopRow/VitalsPanel/VitalsVBox" instance=ExtResource("4_stat")]
layout_mode = 2

[node name="Spacer" type="Control" parent="Margin/Root/TopRow"]
layout_mode = 2
size_flags_horizontal = 3

[node name="HudBanner" type="PanelContainer" parent="Margin/Root/TopRow"]
layout_mode = 2
size_flags_vertical = 0
theme_type_variation = &"HeaderBanner"

[node name="BannerRow" type="HBoxContainer" parent="Margin/Root/TopRow/HudBanner"]
layout_mode = 2
theme_override_constants/separation = 12

[node name="CrestIcon" type="TextureRect" parent="Margin/Root/TopRow/HudBanner/BannerRow"]
custom_minimum_size = Vector2(22, 22)
layout_mode = 2
texture = ExtResource("3_ind")
expand_mode = 1
stretch_mode = 5

[node name="TitleCol" type="VBoxContainer" parent="Margin/Root/TopRow/HudBanner/BannerRow"]
layout_mode = 2

[node name="WindowTitleLabel" type="Label" parent="Margin/Root/TopRow/HudBanner/BannerRow/TitleCol"]
layout_mode = 2
theme_type_variation = &"HeadingLabel"
text = "{window_title}"

[node name="CurrencyLabel" type="Label" parent="Margin/Root/TopRow/HudBanner/BannerRow/TitleCol"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "{currency_text}"
horizontal_alignment = 2

[node name="CenterPlayfieldSpace" type="Control" parent="Margin/Root"]
layout_mode = 2
size_flags_vertical = 3

[node name="BottomCenter" type="CenterContainer" parent="Margin/Root"]
layout_mode = 2

[node name="HotbarPanel" type="PanelContainer" parent="Margin/Root/BottomCenter"]
layout_mode = 2
theme_type_variation = &"SubPanel"

[node name="HotbarVBox" type="VBoxContainer" parent="Margin/Root/BottomCenter/HotbarPanel"]
layout_mode = 2
theme_override_constants/separation = 6

[node name="HotbarRow" type="HBoxContainer" parent="Margin/Root/BottomCenter/HotbarPanel/HotbarVBox"]
layout_mode = 2
theme_override_constants/separation = 10

[node name="HotbarStatus" type="Label" parent="Margin/Root/BottomCenter/HotbarPanel/HotbarVBox"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "Slot 1: Ready"
horizontal_alignment = 1
''',
        encoding="utf-8",
    )

    # 3. Dialogue Demo
    portrait_rel = exported_rel_map.get(icon_comps[0]["id"], ind_rel) if icon_comps else ind_rel
    (scenes_dir / "dialogue_demo.gd").write_text(
        '''extends Control

@onready var choice_0: Button = $Margin/AnchorBottom/DialoguePanel/VBox/ChoicesRow/Choice0
@onready var choice_1: Button = $Margin/AnchorBottom/DialoguePanel/VBox/ChoicesRow/Choice1
@onready var choice_2: Button = $Margin/AnchorBottom/DialoguePanel/VBox/ChoicesRow/Choice2
@onready var choice_3: Button = $Margin/AnchorBottom/DialoguePanel/VBox/ChoicesRow/Choice3
@onready var status_label: Label = $Margin/AnchorBottom/DialoguePanel/VBox/DialogueStatus

func _ready() -> void:
\tfor btn in [choice_0, choice_1, choice_2, choice_3]:
\t\tbtn.pressed.connect(_on_choice.bind(btn.text))

func _on_choice(label: String) -> void:
\tstatus_label.text = "Selected response: %s" % label
''',
        encoding="utf-8",
    )

    (scenes_dir / "dialogue_demo.tscn").write_text(
        f'''[gd_scene load_steps=5 format=3]

[ext_resource type="Theme" path="{res_root}/theme/ui_theme.tres" id="1_theme"]
[ext_resource type="Script" path="{res_root}/scenes/dialogue_demo.gd" id="2_script"]
[ext_resource type="Texture2D" path="{res_root}/{sep_rel}" id="3_sep"]
[ext_resource type="Texture2D" path="{res_root}/{portrait_rel}" id="4_portrait"]

[node name="DialogueDemo" type="Control"]
layout_mode = 3
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
{pixel_filter_line}theme = ExtResource("1_theme")
script = ExtResource("2_script")

[node name="Backdrop" type="ColorRect" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
color = {backdrop_c}

[node name="Margin" type="MarginContainer" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
theme_override_constants/margin_left = 36
theme_override_constants/margin_top = 36
theme_override_constants/margin_right = 36
theme_override_constants/margin_bottom = 36

[node name="AnchorBottom" type="CenterContainer" parent="Margin"]
layout_mode = 2
size_flags_vertical = 8

[node name="DialoguePanel" type="PanelContainer" parent="Margin/AnchorBottom"]
custom_minimum_size = Vector2(920, 0)
layout_mode = 2

[node name="VBox" type="VBoxContainer" parent="Margin/AnchorBottom/DialoguePanel"]
layout_mode = 2
theme_override_constants/separation = 12

[node name="SpeakerBanner" type="PanelContainer" parent="Margin/AnchorBottom/DialoguePanel/VBox"]
layout_mode = 2
theme_type_variation = &"HeaderBanner"

[node name="SpeakerRow" type="HBoxContainer" parent="Margin/AnchorBottom/DialoguePanel/VBox/SpeakerBanner"]
layout_mode = 2

[node name="SpeakerLabel" type="Label" parent="Margin/AnchorBottom/DialoguePanel/VBox/SpeakerBanner/SpeakerRow"]
layout_mode = 2
size_flags_horizontal = 3
theme_type_variation = &"HeadingLabel"
text = "{dialogue_speaker}"

[node name="ContextLabel" type="Label" parent="Margin/AnchorBottom/DialoguePanel/VBox/SpeakerBanner/SpeakerRow"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "{currency_text}"

[node name="Divider" type="NinePatchRect" parent="Margin/AnchorBottom/DialoguePanel/VBox"]
custom_minimum_size = Vector2(0, 14)
layout_mode = 2
texture = ExtResource("3_sep")
patch_margin_left = {sep_ml}
patch_margin_top = {sep_mt}
patch_margin_right = {sep_mr}
patch_margin_bottom = {sep_mb}

[node name="ContentRow" type="HBoxContainer" parent="Margin/AnchorBottom/DialoguePanel/VBox"]
layout_mode = 2
theme_override_constants/separation = 14

[node name="PortraitFrame" type="PanelContainer" parent="Margin/AnchorBottom/DialoguePanel/VBox/ContentRow"]
custom_minimum_size = Vector2(108, 108)
layout_mode = 2
theme_type_variation = &"SubPanel"

[node name="PortraitTex" type="TextureRect" parent="Margin/AnchorBottom/DialoguePanel/VBox/ContentRow/PortraitFrame"]
layout_mode = 2
texture = ExtResource("4_portrait")
expand_mode = 1
stretch_mode = 5

[node name="BodyPanel" type="PanelContainer" parent="Margin/AnchorBottom/DialoguePanel/VBox/ContentRow"]
layout_mode = 2
size_flags_horizontal = 3
theme_type_variation = &"TooltipBox"

[node name="DialogueBody" type="RichTextLabel" parent="Margin/AnchorBottom/DialoguePanel/VBox/ContentRow/BodyPanel"]
custom_minimum_size = Vector2(0, 88)
layout_mode = 2
bbcode_enabled = false
text = "{dialogue_text}"
fit_content = true

[node name="ChoicesRow" type="HBoxContainer" parent="Margin/AnchorBottom/DialoguePanel/VBox"]
layout_mode = 2
theme_override_constants/separation = 10

[node name="Choice0" type="Button" parent="Margin/AnchorBottom/DialoguePanel/VBox/ChoicesRow"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
size_flags_horizontal = 3
text = "{_gd_escape(dialogue_choices[0])}"

[node name="Choice1" type="Button" parent="Margin/AnchorBottom/DialoguePanel/VBox/ChoicesRow"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
size_flags_horizontal = 3
text = "{_gd_escape(dialogue_choices[1])}"

[node name="Choice2" type="Button" parent="Margin/AnchorBottom/DialoguePanel/VBox/ChoicesRow"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
size_flags_horizontal = 3
text = "{_gd_escape(dialogue_choices[2])}"

[node name="Choice3" type="Button" parent="Margin/AnchorBottom/DialoguePanel/VBox/ChoicesRow"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
size_flags_horizontal = 3
disabled = true
text = "{_gd_escape(dialogue_choices[3])}"

[node name="DialogueStatus" type="Label" parent="Margin/AnchorBottom/DialoguePanel/VBox"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "Choose a dialogue response."
''',
        encoding="utf-8",
    )

    # 4. Main Menu Demo
    (scenes_dir / "main_menu_demo.gd").write_text(
        '''extends Control

@onready var btn_0: Button = $Center/MenuPanel/VBox/MenuBtn0
@onready var btn_1: Button = $Center/MenuPanel/VBox/MenuBtn1
@onready var btn_2: Button = $Center/MenuPanel/VBox/MenuBtn2
@onready var btn_3: Button = $Center/MenuPanel/VBox/MenuBtn3
@onready var btn_4: Button = $Center/MenuPanel/VBox/MenuBtn4
@onready var status_label: Label = $Center/MenuPanel/VBox/MenuFeedback

func _ready() -> void:
\tfor btn in [btn_0, btn_1, btn_2, btn_3, btn_4]:
\t\tbtn.pressed.connect(_on_menu_click.bind(btn.text))

func _on_menu_click(label: String) -> void:
\tstatus_label.text = "Menu action: %s" % label
''',
        encoding="utf-8",
    )

    (scenes_dir / "main_menu_demo.tscn").write_text(
        f'''[gd_scene load_steps=5 format=3]

[ext_resource type="Theme" path="{res_root}/theme/ui_theme.tres" id="1_theme"]
[ext_resource type="Script" path="{res_root}/scenes/main_menu_demo.gd" id="2_script"]
[ext_resource type="Texture2D" path="{res_root}/{sep_rel}" id="3_sep"]
[ext_resource type="Texture2D" path="{res_root}/{ind_rel}" id="4_ind"]

[node name="MainMenuDemo" type="Control"]
layout_mode = 3
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
{pixel_filter_line}theme = ExtResource("1_theme")
script = ExtResource("2_script")

[node name="Backdrop" type="ColorRect" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2
color = {backdrop_c}

[node name="Center" type="CenterContainer" parent="."]
layout_mode = 1
anchors_preset = 15
anchor_right = 1.0
anchor_bottom = 1.0
grow_horizontal = 2
grow_vertical = 2

[node name="MenuPanel" type="PanelContainer" parent="Center"]
custom_minimum_size = Vector2(460, 440)
layout_mode = 2

[node name="VBox" type="VBoxContainer" parent="Center/MenuPanel"]
layout_mode = 2
theme_override_constants/separation = 12

[node name="CrestIcon" type="TextureRect" parent="Center/MenuPanel/VBox"]
custom_minimum_size = Vector2(32, 32)
layout_mode = 2
texture = ExtResource("4_ind")
expand_mode = 1
stretch_mode = 5

[node name="TitleLabel" type="Label" parent="Center/MenuPanel/VBox"]
layout_mode = 2
theme_type_variation = &"HeadingLabel"
text = "{window_title}"
horizontal_alignment = 1

[node name="SubtitleLabel" type="Label" parent="Center/MenuPanel/VBox"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "{menu_subtitle}"
horizontal_alignment = 1

[node name="Divider" type="NinePatchRect" parent="Center/MenuPanel/VBox"]
custom_minimum_size = Vector2(0, 14)
layout_mode = 2
texture = ExtResource("3_sep")
patch_margin_left = {sep_ml}
patch_margin_top = {sep_mt}
patch_margin_right = {sep_mr}
patch_margin_bottom = {sep_mb}

[node name="MenuBtn0" type="Button" parent="Center/MenuPanel/VBox"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
text = "{_gd_escape(menu_items[0])}"

[node name="MenuBtn1" type="Button" parent="Center/MenuPanel/VBox"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
text = "{_gd_escape(menu_items[1])}"

[node name="MenuBtn2" type="Button" parent="Center/MenuPanel/VBox"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
text = "{_gd_escape(menu_items[2])}"

[node name="MenuBtn3" type="Button" parent="Center/MenuPanel/VBox"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
text = "{_gd_escape(menu_items[3])}"

[node name="MenuBtn4" type="Button" parent="Center/MenuPanel/VBox"]
custom_minimum_size = Vector2(0, 42)
layout_mode = 2
disabled = true
text = "{_gd_escape(menu_items[4])}"

[node name="MenuFeedback" type="Label" parent="Center/MenuPanel/VBox"]
layout_mode = 2
theme_type_variation = &"MutedLabel"
text = "Select an option."
horizontal_alignment = 1
''',
        encoding="utf-8",
    )
    return created


def export_ui_kit_pack(
    kits_root: Path,
    packs_root: Path,
    kit_id: str,
    *,
    target_engine: str = "godot4",
    approved_only: bool = False,
    godot_res_root: str = "",
    pack_name: str = "",
) -> dict[str, Any]:
    """Export an engine-independent UI kit through the requested engine adapter (`godot4` or `generic`)."""
    engine = str(target_engine or "godot4").strip().lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported export target_engine {engine!r}; supported: {SUPPORTED_ENGINES}")

    kit = ui_kit.get_ui_kit(kits_root, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Unknown UI kit: {kit_id}")
    kdir = ui_kit.safe_kit_dir(kits_root, kit_id)

    comps = [c for c in kit.get("components", []) if c.get("status") == "ready"]
    if approved_only:
        comps = [c for c in comps if c.get("review_state") == "approved"]
    if not comps:
        raise ValueError("No matching approved/ready components found to export")

    by_id = {c["id"]: c for c in comps}
    missing_struct = [s["id"] for s in ui_kit.STRUCTURAL_SPEC if s["id"] not in by_id]
    if missing_struct and approved_only:
        raise ValueError(
            f"Approved-only export requires all structural theme textures to be approved (missing: {missing_struct[:5]})"
        )

    slug = ui_kit.sanitize_kit_slug(pack_name or kit["id"])[:20].strip("_-") or "ui_kit"
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"{ts}_{slug}_{engine}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug) if engine == "godot4" else None

    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    exported_rel_map: dict[str, str] = {}
    tex_files: list[str] = []
    for comp in comps:
        src = (kdir / comp["file"]).resolve()
        if not src.is_file():
            continue
        group = str(comp.get("group") or "misc")
        dest_rel = f"textures/{group}/{src.name}"
        dest = pack_dir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        exported_rel_map[comp["id"]] = dest_rel
        tex_files.append(dest_rel)

    if kit.get("surface_texture"):
        tex_src = (kdir / kit["surface_texture"]).resolve()
        if tex_src.is_file():
            dest_rel = f"textures/surface/{tex_src.name}"
            (pack_dir / dest_rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tex_src, pack_dir / dest_rel)
            tex_files.append(dest_rel)

    engine_files: list[str] = []
    if engine == "godot4":
        assert res_root is not None
        engine_files = _export_godot4_files(pack_dir, res_root, kit, comps, exported_rel_map)
    elif engine == "unity":
        u_root = pack_dir / "unity" / "Assets" / "GameAssetStudio" / "UIKits" / slug
        u_tex = u_root / "Textures"
        u_ed = pack_dir / "unity" / "Assets" / "Editor"
        u_tex.mkdir(parents=True, exist_ok=True)
        u_ed.mkdir(parents=True, exist_ok=True)
        ds = kit.get("design_system") or {}
        ds_margins = ds.get("nine_slice_margins") or {}
        is_px = bool(ds.get("geometry_style") == "pixel_crisp")
        u_items: list[dict[str, Any]] = []
        for comp in comps:
            rel = exported_rel_map.get(comp["id"])
            if not rel or not (pack_dir / rel).is_file():
                continue
            src = pack_dir / rel
            dst = u_tex / src.name
            shutil.copy2(src, dst)
            with Image.open(dst) as cim:
                cw, ch = cim.size
            m = comp.get("nine_slice_margins") or ds_margins.get(comp["id"]) or [0, 0, 0, 0]
            border = (int(m[0]), int(m[1]), int(m[2]), int(m[3])) if len(m) == 4 else (0, 0, 0, 0)
            guid = engine_integrations.deterministic_guid(f"uikit:{kit['id']}:{comp['id']}")
            meta_txt, _ = engine_integrations.build_unity_sprite_meta(
                guid, width=cw, height=ch, ppu=100, pivot_x=0.5, pivot_y=0.5,
                pixel_crisp=is_px, sprite_border=border,
            )
            (u_tex / f"{src.name}.meta").write_text(meta_txt, encoding="utf-8")
            u_rel = f"unity/Assets/GameAssetStudio/UIKits/{slug}/Textures/{src.name}"
            engine_files.extend([u_rel, f"{u_rel}.meta"])
            u_items.append({"id": comp["id"], "group": comp.get("group"), "guid": guid, "border": list(border), "file": src.name})
        um_rel = f"unity/Assets/GameAssetStudio/UIKits/{slug}/ui_kit_unity_manifest.json"
        (pack_dir / um_rel).write_text(json.dumps({"kit_id": kit["id"], "palette": ds.get("palette"), "components": u_items}, indent=2), encoding="utf-8")

        # Unity UI Toolkit (.uxml + .uss with -unity-slice-* 9-slice borders)
        u_ui_dir = u_root / "UI"
        u_ui_dir.mkdir(parents=True, exist_ok=True)
        pal_u = ds.get("palette") or {}
        u_txt = str(pal_u.get("text_primary") or "#EEF3FA")
        u_muted = str(pal_u.get("text_muted") or "#9AA8BC")
        u_acc = str(pal_u.get("accent_gold_bright") or "#98D4FF")
        uxml_rel = f"unity/Assets/GameAssetStudio/UIKits/{slug}/UI/{slug}_Kit.uxml"
        uss_rel = f"unity/Assets/GameAssetStudio/UIKits/{slug}/UI/{slug}_Kit.uss"

        def _u_margins(cid: str) -> tuple[int, int, int, int]:
            m_src = next((it["border"] for it in u_items if it["id"] == cid), None) or ds_margins.get(cid) or [16, 16, 16, 16]
            return int(m_src[0]), int(m_src[1]), int(m_src[2]), int(m_src[3])

        pw_l, pw_t, pw_r, pw_b = _u_margins("panel_window")
        ps_l, ps_t, ps_r, ps_b = _u_margins("panel_sub")
        bn_l, bn_t, bn_r, bn_b = _u_margins("button_normal")
        sl_l, sl_t, sl_r, sl_b = _u_margins("slot_normal")
        bf_l, bf_t, bf_r, bf_b = _u_margins("bar_frame")
        uss_lines = [
            "/* Generated by GameAssetStudio UI Kit Exporter for Unity UI Toolkit */",
            f'.gas-window {{ background-image: url("../Textures/panel_window.png"); -unity-slice-left: {pw_l}; -unity-slice-top: {pw_t}; -unity-slice-right: {pw_r}; -unity-slice-bottom: {pw_b}; padding: 20px; color: {u_txt}; }}',
            f'.gas-sub-panel {{ background-image: url("../Textures/panel_sub.png"); -unity-slice-left: {ps_l}; -unity-slice-top: {ps_t}; -unity-slice-right: {ps_r}; -unity-slice-bottom: {ps_b}; padding: 12px; }}',
            f'.gas-header-label {{ color: {u_acc}; font-size: 18px; -unity-font-style: bold; margin-bottom: 8px; }}',
            f'.gas-muted-label {{ color: {u_muted}; font-size: 12px; }}',
            f'.gas-slot {{ width: 72px; height: 72px; background-image: url("../Textures/slot_normal.png"); -unity-slice-left: {sl_l}; -unity-slice-top: {sl_t}; -unity-slice-right: {sl_r}; -unity-slice-bottom: {sl_b}; }}',
            f'.gas-button {{ min-height: 40px; padding: 8px 16px; color: {u_txt}; background-image: url("../Textures/button_normal.png"); -unity-slice-left: {bn_l}; -unity-slice-top: {bn_t}; -unity-slice-right: {bn_r}; -unity-slice-bottom: {bn_b}; border-width: 0; }}',
            '.gas-button:hover { background-image: url("../Textures/button_hover.png"); }',
            '.gas-button:active { background-image: url("../Textures/button_pressed.png"); }',
            f'.gas-bar-frame {{ height: 22px; background-image: url("../Textures/bar_frame.png"); -unity-slice-left: {bf_l}; -unity-slice-top: {bf_t}; -unity-slice-right: {bf_r}; -unity-slice-bottom: {bf_b}; padding: 4px 6px; }}',
            '.gas-bar-fill { width: 76%; height: 100%; background-image: url("../Textures/bar_fill_health.png"); }',
            "",
        ]
        (pack_dir / uss_rel).write_text("\n".join(uss_lines), encoding="utf-8")

        copy_u = kit.get("ui_copy") or {}
        u_title = str(copy_u.get("window_title") or kit["name"]).replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")
        uxml_lines = [
            '<ui:UXML xmlns:ui="UnityEngine.UIElements" editor-extension-mode="False">',
            f'    <Style src="{slug}_Kit.uss" />',
            '    <ui:VisualElement name="WindowPanel" class="gas-window">',
            f'        <ui:Label name="TitleLabel" text="{u_title}" class="gas-header-label" />',
            '        <ui:VisualElement name="VitalsRow" class="gas-sub-panel">',
            '            <ui:VisualElement name="BarFrame" class="gas-bar-frame">',
            '                <ui:VisualElement name="BarFill" class="gas-bar-fill" />',
            '            </ui:VisualElement>',
            '        </ui:VisualElement>',
            '        <ui:VisualElement name="SlotsRow" class="gas-sub-panel">',
            '            <ui:VisualElement name="Slot0" class="gas-slot" />',
            '        </ui:VisualElement>',
            '        <ui:Button name="PrimaryActionBtn" text="Confirm" class="gas-button" />',
            '    </ui:VisualElement>',
            '</ui:UXML>',
            "",
        ]
        (pack_dir / uxml_rel).write_text("\n".join(uxml_lines), encoding="utf-8")

        pascal = engine_integrations.safe_cs_identifier(f"ImportUIKit_{slug}", "ImportUIKit")
        cs_rel = f"unity/Assets/Editor/{pascal}.cs"
        ugui_cs = f'''#if UNITY_EDITOR
using System;
using UnityEditor;
using UnityEngine;
using UnityEngine.UI;

public static class {pascal}
{{
    private const string AssetRoot = "Assets/GameAssetStudio/UIKits/{slug}";

    [MenuItem("Tools/GameAssetStudio/UI/{pascal}")]
    public static void ImportAndBuildPrefab()
    {{
        string texDir = AssetRoot + "/Textures";
        foreach (string guid in AssetDatabase.FindAssets("t:Texture2D", new[] {{ texDir }}))
        {{
            string path = AssetDatabase.GUIDToAssetPath(guid);
            var importer = AssetImporter.GetAtPath(path) as TextureImporter;
            if (importer != null)
            {{
                importer.textureType = TextureImporterType.Sprite;
                importer.spriteImportMode = SpriteImportMode.Single;
                importer.filterMode = {"FilterMode.Point" if is_px else "FilterMode.Bilinear"};
                importer.SaveAndReimport();
            }}
        }}

        var canvasGo = new GameObject("{slug}_UICanvas", typeof(RectTransform), typeof(Canvas), typeof(CanvasScaler), typeof(GraphicRaycaster));
        var canvas = canvasGo.GetComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        var scaler = canvasGo.GetComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1280f, 720f);

        var panelGo = new GameObject("WindowPanel", typeof(RectTransform), typeof(Image));
        panelGo.transform.SetParent(canvasGo.transform, false);
        var panelRt = panelGo.GetComponent<RectTransform>();
        panelRt.sizeDelta = new Vector2(480f, 320f);
        panelRt.anchoredPosition = Vector2.zero;
        var panelImg = panelGo.GetComponent<Image>();
        panelImg.sprite = AssetDatabase.LoadAssetAtPath<Sprite>(texDir + "/panel_window.png");
        panelImg.type = Image.Type.Sliced;

        var btnGo = new GameObject("ActionButton", typeof(RectTransform), typeof(Image), typeof(Button));
        btnGo.transform.SetParent(panelGo.transform, false);
        var btnRt = btnGo.GetComponent<RectTransform>();
        btnRt.sizeDelta = new Vector2(180f, 44f);
        btnRt.anchoredPosition = new Vector2(0f, -96f);
        var btnImg = btnGo.GetComponent<Image>();
        btnImg.sprite = AssetDatabase.LoadAssetAtPath<Sprite>(texDir + "/button_normal.png");
        btnImg.type = Image.Type.Sliced;
        var btn = btnGo.GetComponent<Button>();
        btn.transition = Selectable.Transition.SpriteSwap;
        var st = btn.spriteState;
        st.highlightedSprite = AssetDatabase.LoadAssetAtPath<Sprite>(texDir + "/button_hover.png");
        st.pressedSprite = AssetDatabase.LoadAssetAtPath<Sprite>(texDir + "/button_pressed.png");
        st.disabledSprite = AssetDatabase.LoadAssetAtPath<Sprite>(texDir + "/button_disabled.png");
        btn.spriteState = st;

        var barGo = new GameObject("VitalBar", typeof(RectTransform), typeof(Slider));
        barGo.transform.SetParent(panelGo.transform, false);
        var barRt = barGo.GetComponent<RectTransform>();
        barRt.sizeDelta = new Vector2(360f, 28f);
        barRt.anchoredPosition = new Vector2(0f, 72f);
        var fillGo = new GameObject("Fill", typeof(RectTransform), typeof(Image));
        fillGo.transform.SetParent(barGo.transform, false);
        var fillRt = fillGo.GetComponent<RectTransform>();
        fillRt.anchorMin = Vector2.zero;
        fillRt.anchorMax = Vector2.one;
        fillRt.sizeDelta = Vector2.zero;
        var fillImg = fillGo.GetComponent<Image>();
        fillImg.sprite = AssetDatabase.LoadAssetAtPath<Sprite>(texDir + "/bar_fill_health.png");
        fillImg.type = Image.Type.Filled;
        fillImg.fillMethod = Image.FillMethod.Horizontal;
        var slider = barGo.GetComponent<Slider>();
        slider.fillRect = fillRt;
        slider.value = 0.8f;

        string prefabPath = AssetRoot + "/{slug}_Demo.prefab";
        PrefabUtility.SaveAsPrefabAsset(canvasGo, prefabPath);
        UnityEngine.Object.DestroyImmediate(canvasGo);
        AssetDatabase.Refresh();
        Debug.Log("[GameAssetStudio] Built Unity uGUI Prefab: " + prefabPath);
    }}
}}
#endif
'''
        (pack_dir / cs_rel).write_text(ugui_cs, encoding="utf-8")
        engine_files.extend([um_rel, uss_rel, uxml_rel, cs_rel])

    eff_layout = str(kit.get("default_layout") or "inventory").strip().lower()
    if eff_layout not in ui_kit.ALLOWED_SCREEN_LAYOUTS:
        eff_layout = "inventory"
    screen_scenes = (
        {
            "inventory": f"{res_root}/scenes/inventory_demo.tscn",
            "hud": f"{res_root}/scenes/hud_demo.tscn",
            "dialogue": f"{res_root}/scenes/dialogue_demo.tscn",
            "main_menu": f"{res_root}/scenes/main_menu_demo.tscn",
        }
        if engine == "godot4"
        else {}
    )

    if engine == "godot4":
        assert res_root is not None
        import_sidecars = export_formats.write_godot_import_sidecars_for_pack(
            pack_dir,
            res_root,
            pixel_crisp=bool(kit.get("pixel_crisp", False)),
        )
        engine_files.extend(s for s in import_sidecars if s not in engine_files)

    manifest_out = {
        "schema_version": 1,
        "pack_id": pack_id,
        "kit_id": kit["id"],
        "name": kit["name"],
        "preset": kit["preset"],
        "default_layout": eff_layout,
        "geometry_style": kit.get("design_system", {}).get("geometry_style") or "soft_rounded",
        "target_engine": engine,
        "godot_res_root": res_root,
        "approved_only": approved_only,
        "design_system": kit["design_system"],
        "ui_copy": kit.get("ui_copy", {}),
        "theme_path": f"{res_root}/theme/ui_theme.tres" if engine == "godot4" else None,
        "demo_scene_path": screen_scenes.get(eff_layout) if engine == "godot4" else None,
        "screen_scenes": screen_scenes if engine == "godot4" else None,
        "components": [
            {
                "id": c["id"],
                "name": c["name"],
                "group": c["group"],
                "kind": c["kind"],
                "file": exported_rel_map[c["id"]],
                "width": c["width"],
                "height": c["height"],
                "nine_slice_margins": c["nine_slice_margins"],
                "state": c.get("state"),
                "review_state": c["review_state"],
                "qa_score": c.get("qa_score"),
            }
            for c in comps
            if c["id"] in exported_rel_map
        ],
        "engine_files": engine_files,
        "texture_files": tex_files,
    }
    manifest_json = json.dumps(manifest_out, indent=2)
    (pack_dir / "ui_manifest.json").write_text(manifest_json, encoding="utf-8")

    if engine == "godot4":
        assert res_root is not None
        subpath = res_root[len("res://"):]
        readme_lines = [
            f"# {kit['name']} — Godot 4 UI Kit",
            "",
            f"- **Preset:** `{kit['preset']}` · **Geometry:** `{manifest_out['geometry_style']}` · **Default Layout:** `{eff_layout}`",
            f"- **Expected Resource Path:** `{res_root}`",
            f"- **Approved Only:** `{approved_only}`",
            "",
            "## Import Instructions (Godot 4.3+)",
            f"1. Extract this archive into your Godot project under `{subpath}/`.",
            "2. Open Godot and let textures/resources import cleanly.",
            f"3. Set Theme to `{res_root}/theme/ui_theme.tres` or open any scene under `{res_root}/scenes/` (`inventory_demo.tscn`, `hud_demo.tscn`, `dialogue_demo.tscn`, `main_menu_demo.tscn`).",
            "",
            "## Generated Engine Files",
            *[f"- `{gf}`" for gf in engine_files],
            "- `ui_manifest.json`",
        ]
        (pack_dir / "GODOT_IMPORT_README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    else:
        readme_lines = [
            f"# {kit['name']} — Generic PNG & JSON UI Kit",
            "",
            "- **Target Engine:** Generic PNG/JSON (engine-independent)",
            "- **Nine-Slice Margins:** See `ui_manifest.json` (`nine_slice_margins: [left, top, right, bottom]`)",
            "- **Textures:** Organized under `textures/{panels,slots,buttons,tabs,bars,icons}/`",
        ]
        (pack_dir / "IMPORT_README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    zip_path = packs_root / f"{pack_id}.zip"
    all_files = sorted(p for p in pack_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            arc = p.relative_to(pack_dir).as_posix()
            zf.write(p, arc, compress_type=export_formats.zip_compression_for(arc))

    return {
        "ok": True,
        "pack_id": pack_id,
        "kit_id": kit["id"],
        "target_engine": engine,
        "default_layout": eff_layout,
        "screen_scenes": screen_scenes if engine == "godot4" else {},
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "manifest_path": f"output/packs/{pack_id}/ui_manifest.json",
        "files_count": len(all_files),
        "components_exported": sum(1 for c in comps if c["kind"] == "structural" and c["id"] in exported_rel_map),
        "icons_exported": sum(1 for c in comps if c["kind"] == "icon" and c["id"] in exported_rel_map),
        "godot_files": engine_files if engine == "godot4" else [],
        "engine_files": engine_files,
    }
