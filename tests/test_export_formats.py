"""Unit tests for Godot 4 and Aseprite export format generators (studio_runtime/export_formats.py)."""
from __future__ import annotations

from pathlib import Path
import sys

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = STUDIO_ROOT / "studio_runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

import export_formats  # noqa: E402


def test_normalize_godot_res_root_sanitizes_and_falls_back() -> None:
    assert export_formats.normalize_godot_res_root("", "My Pack!") == "res://assets/My_Pack"
    assert export_formats.normalize_godot_res_root("res://creatures/..\\..\\secret/boar/", "fallback") == "res://creatures/secret/boar"
    assert export_formats.normalize_godot_res_root("assets\\monsters\\hero", "fallback") == "res://assets/monsters/hero"


def test_infer_anim_clip_name_and_pascal_node_name() -> None:
    assert export_formats.infer_anim_clip_name("iron_boar_idle") == "idle"
    assert export_formats.infer_anim_clip_name("iron_boar_attack") == "attack"
    assert export_formats.infer_anim_clip_name("iron_boar_walk_around") == "walk_around"
    assert export_formats.infer_anim_clip_name("iron_boar_turn180") == "turn180"
    assert export_formats.infer_anim_clip_name("custom_roar") == "default"

    assert export_formats.to_pascal_node_name("iron_boar_idle") == "IronBoarIdle"
    assert export_formats.to_pascal_node_name("2d-knight") == "Sprite2dKnight"


def test_build_aseprite_json_structure() -> None:
    anim_json = {
        "name": "iron_boar_idle",
        "spriteSheet": "iron_boar_idle_sheet.png",
        "cellWidth": 256,
        "cellHeight": 256,
        "fps": 12,
        "loop": True,
        "frames": [
            {"index": 0, "x": 0, "y": 0, "w": 256, "h": 256},
            {"index": 1, "x": 256, "y": 0, "w": 256, "h": 256},
        ],
    }
    ase = export_formats.build_aseprite_json(anim_json, (1024, 256))
    assert len(ase["frames"]) == 2
    assert ase["frames"][0]["filename"] == "iron_boar_idle_0000.png"
    assert ase["frames"][0]["duration"] == 83
    assert ase["meta"]["format"] == "RGBA8888"
    assert ase["meta"]["size"] == {"w": 1024, "h": 256}
    assert ase["meta"]["frameTags"] == [{"name": "idle", "from": 0, "to": 1, "direction": "forward"}]


def test_build_godot_4_resources_and_scenes() -> None:
    anim_json = {
        "name": "iron_boar_attack",
        "cellWidth": 256,
        "cellHeight": 256,
        "fps": 12,
        "loop": False,
        "anchor": "bottom-center",
        "frames": [
            {"index": i, "x": (i % 4) * 256, "y": (i // 4) * 256, "w": 256, "h": 256}
            for i in range(4)
        ],
    }
    tres, clip = export_formats.build_godot_spriteframes_tres(
        anim_json,
        "animations/iron_boar_attack_sheet.png",
        "res://assets/boar",
    )
    assert clip == "attack"
    assert '[gd_resource type="SpriteFrames" load_steps=6 format=3]' in tres
    assert 'path="res://assets/boar/animations/iron_boar_attack_sheet.png"' in tres
    assert 'region = Rect2(768, 0, 256, 256)' in tres
    assert '"loop": false,' in tres
    assert '"name": &"attack",' in tres

    anim_tscn = export_formats.build_godot_animated_scene_tscn(
        "iron_boar_attack",
        "res://assets/boar/godot/animations/iron_boar_attack_frames.tres",
        clip,
        256,
        "bottom-center",
    )
    assert '[gd_scene load_steps=2 format=3]' in anim_tscn
    assert '[node name="IronBoarAttack" type="AnimatedSprite2D"]' in anim_tscn
    assert 'autoplay = "attack"' in anim_tscn
    assert "offset = Vector2(0, -128)" in anim_tscn

    still_tscn = export_formats.build_godot_still_scene_tscn(
        "iron_boar",
        "sprites/iron_boar.png",
        "res://assets/boar",
        384,
    )
    assert '[node name="IronBoar" type="Sprite2D"]' in still_tscn
    assert 'path="res://assets/boar/sprites/iron_boar.png"' in still_tscn
    assert "offset = Vector2(0, -192)" in still_tscn


def test_build_godot_combined_spriteframes_and_character_scene() -> None:
    clips = [
        {
            "clip_name": "idle",
            "sheet_rel_path": "animations/boar_idle_sheet.png",
            "anim_json": {
                "name": "boar_idle",
                "cellWidth": 256,
                "cellHeight": 256,
                "fps": 12,
                "loop": True,
                "frames": [{"index": i, "x": i * 256, "y": 0, "w": 256, "h": 256} for i in range(4)],
            },
        },
        {
            "clip_name": "attack",
            "sheet_rel_path": "animations/boar_attack_sheet.png",
            "anim_json": {
                "name": "boar_attack",
                "cellWidth": 256,
                "cellHeight": 256,
                "fps": 14,
                "loop": False,
                "frames": [{"index": i, "x": i * 256, "y": 0, "w": 256, "h": 256} for i in range(4)],
            },
        },
    ]
    tres, clip_names = export_formats.build_godot_combined_spriteframes_tres(clips, "res://assets/boar_pack")
    assert clip_names == ["idle", "attack"]
    # 2 external textures + 8 sub_resources + 1 = 11 load_steps
    assert '[gd_resource type="SpriteFrames" load_steps=11 format=3]' in tres
    assert 'id="1_sheet_idle"' in tres
    assert 'id="2_sheet_attack"' in tres
    assert '[sub_resource type="AtlasTexture" id="AtlasTexture_idle_0"]' in tres
    assert '[sub_resource type="AtlasTexture" id="AtlasTexture_attack_3"]' in tres
    assert '"name": &"idle",' in tres
    assert '"name": &"attack",' in tres

    char_tscn = export_formats.build_godot_character_scene_tscn(
        "iron_boar",
        "res://assets/boar_pack/godot/animations/iron_boar_frames.tres",
        "idle",
        256,
        "bottom-center",
    )
    assert '[node name="IronBoar" type="AnimatedSprite2D"]' in char_tscn
    assert 'animation = &"idle"' in char_tscn
    assert 'autoplay = "idle"' in char_tscn

