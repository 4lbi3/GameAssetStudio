"""Slice 44A tests for Godot/Unity/LDtk/Tiled engine exporters, pivot parity, and semantic export validator gates."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any
import zipfile

from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = STUDIO_ROOT / "studio_runtime"
for p in (str(STUDIO_ROOT), str(RUNTIME_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from studio_runtime import (  # noqa: E402
    directional_character_exporters,
    engine_integrations,
    export_formats,
    export_validator,
    material_maps,
    modular_character,
    modular_character_exporters,
    refinement,
    scene_assembler,
    ui_kit,
    ui_layout_builder,
    ui_layout_exporters,
    vfx_kit,
    vfx_kit_exporters,
    world_kit,
    world_kit_exporters,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "characters",
        "dir_kits_root": tmp_path / "dir_kits",
        "mod_root": tmp_path / "modular",
        "rigs_root": tmp_path / "rigs",
        "worlds_root": tmp_path / "world_kits",
        "scenes_root": tmp_path / "scenes",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "vfx_root": tmp_path / "vfx_kits",
        "packs_root": tmp_path / "packs",
    }
    for d in roots.values():
        d.mkdir(parents=True, exist_ok=True)
    return roots


def test_world_kit_open_ground_no_collider_and_iso_blob_ldtk_tiled(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    wk_top = world_kit.create_world_kit(
        r["worlds_root"],
        name="Walkable Meadow",
        perspective="top_down",
        primary_terrain_prompt="cobble path",
        secondary_terrain_prompt="meadow grass",
        generate_gpu=False,
    )
    gd_exp = world_kit_exporters.export_world_kit_pack(r["worlds_root"], r["packs_root"], wk_top["id"], target_engine="godot4")
    gd_zip = r["packs_root"] / f"{gd_exp['pack_id']}.zip"
    assert export_validator.validate_export_pack(gd_zip)["valid"] is True
    with zipfile.ZipFile(gd_zip, "r") as zf:
        tres_name = next(n for n in zf.namelist() if n.endswith(".tres"))
        tres = zf.read(tres_name).decode("utf-8")
        assert 'id="TileSetAtlasSource_1"' in tres
        sec_block = tres.split('id="TileSetAtlasSource_1"', 1)[1].split("[sub_resource", 1)[0]
        assert "physics_layer_0" not in sec_block
        assert "TileSetAtlasSource_2" in tres and "physics_layer_0" in tres

    # Isometric LDtk + Tiled selection & coordinates
    wk_iso = world_kit.create_world_kit(
        r["worlds_root"],
        name="Iso Kingdom",
        perspective="isometric",
        primary_terrain_prompt="iso stone",
        secondary_terrain_prompt="iso lawn",
        tile_size=64,
        generate_gpu=False,
    )
    ldtk_exp = world_kit_exporters.export_world_kit_pack(r["worlds_root"], r["packs_root"], wk_iso["id"], target_engine="ldtk")
    with zipfile.ZipFile(r["packs_root"] / f"{ldtk_exp['pack_id']}.zip", "r") as zf:
        ld_name = next(n for n in zf.namelist() if n.endswith(".ldtk"))
        ld_doc = json.loads(zf.read(ld_name))
        assert "atlas_iso.png" in ld_doc["defs"]["tilesets"][0]["relPath"]

    tiled_exp = world_kit_exporters.export_world_kit_pack(r["worlds_root"], r["packs_root"], wk_iso["id"], target_engine="tiled")
    with zipfile.ZipFile(r["packs_root"] / f"{tiled_exp['pack_id']}.zip", "r") as zf:
        tsx_txt = zf.read(next(n for n in zf.namelist() if n.endswith(".tsx"))).decode("utf-8")
        tmx_txt = zf.read(next(n for n in zf.namelist() if n.endswith(".tmx"))).decode("utf-8")
        assert 'tileheight="32"' in tsx_txt and "atlas_iso.png" in tsx_txt
        assert 'orientation="isometric"' in tmx_txt and 'tileheight="32"' in tmx_txt
        # Entity Spawn X at cell_x=3 uses tile_h=32 -> 3*32 + 16 = 112.0 (not 3*64 + 32 = 224)
        assert 'name="spawn_default" type="PlayerSpawn" x="112.0"' in tmx_txt

    # 47-blob direct Tiled TSX/TMX lookup
    blob_tmx = engine_integrations.build_tiled_tmx_xml(
        name="BlobTest",
        tile_size=32,
        perspective="top_down",
        tile_grid=[[1, 1, 0], [1, 2, 0], [0, 0, 0]],
        tsx_rel_path="blob.tsx",
        tile_count=48,
    )
    assert ",48," in blob_tmx


def test_scene_godot_nondir_controller_and_unity_scene_importer(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Scene World",
        primary_terrain_prompt="stone floor",
        secondary_terrain_prompt="dirt",
        props=[{"id": "prop_crate", "name": "Crate", "shape": "crate", "prompt": "wooden crate"}],
        generate_gpu=False,
    )
    sc = scene_assembler.create_scene(
        r["scenes_root"],
        r["worlds_root"],
        r["vfx_root"],
        r["ui_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Platformer Stage",
        world_kit_id=wk["id"],
        perspective="side_scroller",
        props=[{"id": "prop_crate", "tile_x": 4, "tile_y": 5, "solid": True}],
        dir_kits_root=r["dir_kits_root"],
    )
    gd_res = scene_assembler.export_scene_pack(
        r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"],
        r["packs_root"], sc["id"], target_engine="godot4", dir_kits_root=r["dir_kits_root"],
    )
    gd_zip = r["packs_root"] / f"{gd_res['pack_id']}.zip"
    assert export_validator.validate_export_pack(gd_zip)["valid"] is True
    with zipfile.ZipFile(gd_zip, "r") as zf:
        pc_gd = zf.read("scenes/player_controller.gd").decode("utf-8")
        assert 'if direction_mode != "none":' in pc_gd
        assert 'sprite.sprite_frames.has_animation(&"walk")' in pc_gd
        assert 'KEY_SPACE' in pc_gd and "jump_pressed" in pc_gd

    un_res = scene_assembler.export_scene_pack(
        r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"],
        r["packs_root"], sc["id"], target_engine="unity", dir_kits_root=r["dir_kits_root"],
    )
    un_zip = r["packs_root"] / f"{un_res['pack_id']}.zip"
    assert export_validator.validate_export_pack(un_zip)["valid"] is True
    with zipfile.ZipFile(un_zip, "r") as zf:
        names = set(zf.namelist())
        assert any(n.endswith("/Textures/Props/prop_crate.png") for n in names)
        assert any(n.endswith("/Textures/Props/prop_crate.png.meta") for n in names)
        mf = json.loads(zf.read(next(n for n in names if n.endswith("scene_unity_manifest.json"))))
        assert len(mf["props"]) == 1 and mf["props"][0]["texture_rel"] == "Textures/Props/prop_crate.png"
        cs_txt = zf.read(next(n for n in names if n.endswith(".cs"))).decode("utf-8")
        assert "TilemapCollider2D" in cs_txt and "Rigidbody2D" in cs_txt and "Props" in cs_txt


def test_modular_rig_godot_west_offset_tints_pivots_and_unity_ik(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    ch = modular_character.create_modular_character(
        r["mod_root"],
        r["rigs_root"],
        name="Rig Hero",
        char_id="rig_hero",
        rig_id="humanoid_15bone_ik",
        cell_size=256,
    )
    modular_character.update_modular_character(
        r["mod_root"],
        char_id=ch["id"],
        slot_tints={"helmet": "#FF5522"},
        pivot_overrides={"helmet": {"offset_x": 0.05, "offset_y": -0.02}},
        rigs_root=r["rigs_root"],
    )
    gd_res = modular_character_exporters.export_modular_character_pack(
        r["mod_root"], r["rigs_root"], r["packs_root"], ch["id"], target_engine="godot4"
    )
    gd_zip = r["packs_root"] / f"{gd_res['pack_id']}.zip"
    assert export_validator.validate_export_pack(gd_zip)["valid"] is True
    with zipfile.ZipFile(gd_zip, "r") as zf:
        tscn = zf.read("scenes/modular_rig.tscn").decode("utf-8")
        gd = zf.read("scenes/modular_rig.gd").decode("utf-8")
        assert '[node name="SkeletonRoot" type="Node2D" parent="."]\nposition = Vector2(0, 0)' in tscn.replace("\r\n", "\n")
        assert '[node name="RigOffset" type="Node2D" parent="SkeletonRoot"]\nposition = Vector2(-128.0, -230.4)' in tscn.replace("\r\n", "\n")
        assert 'parent="SkeletonRoot/RigOffset"' in tscn
        assert "SLOT_TINTS" in gd and "$SkeletonRoot/RigOffset/Skeleton2D" in gd

    un_res = modular_character_exporters.export_modular_character_pack(
        r["mod_root"], r["rigs_root"], r["packs_root"], ch["id"], target_engine="unity"
    )
    un_zip = r["packs_root"] / f"{un_res['pack_id']}.zip"
    assert export_validator.validate_export_pack(un_zip)["valid"] is True
    with zipfile.ZipFile(un_zip, "r") as zf:
        cs_name = next(n for n in zf.namelist() if n.endswith(".cs"))
        cs_txt = zf.read(cs_name).decode("utf-8")
        # 15-bone IK leg segments must have baked curves in walk clip (not frozen!)
        assert "SkeletonRoot/root/pelvis/front_thigh/front_shin" in cs_txt
        assert "SkeletonRoot/root/pelvis/back_thigh/back_shin" in cs_txt


def test_ui_layout_topological_godot_bar_fill_and_unity_hierarchy(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    kit = ui_kit.create_ui_kit(
        r["ui_kits_root"],
        presets_dir=STUDIO_ROOT / "profiles" / "ui_presets",
        name="Arcade Kit",
        preset="retro_arcade_neon",
        generate_icons=False,
    )
    layout = ui_layout_builder.create_ui_layout(
        r["ui_layouts_root"],
        ui_kits_root=r["ui_kits_root"],
        name="Nested Menu",
        ui_kit_id=kit["id"],
        elements=[
            # Intentionally give child lower z_index than parent to prove topological ordering!
            {"id": "child_bar", "type": "bar", "parent_id": "parent_box", "x": 40, "y": 40, "width": 220, "height": 28, "z_index": 1, "component_id": "bar_frame", "fill_component_id": "bar_fill_health"},
            {"id": "child_icon", "type": "icon", "parent_id": "parent_box", "x": 40, "y": 80, "width": 64, "height": 64, "z_index": 2, "component_id": "slot_normal"},
            {"id": "child_grid", "type": "slot_grid", "parent_id": "parent_box", "x": 120, "y": 80, "width": 200, "height": 100, "cols": 4, "rows": 2, "gap": 6, "z_index": 3, "component_id": "slot_normal"},
            {"id": "parent_box", "type": "vbox", "x": 20, "y": 20, "width": 360, "height": 260, "z_index": 25, "gap": 8},
        ],
    )
    gd_res = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="godot4"
    )
    gd_zip = r["packs_root"] / f"{gd_res['pack_id']}.zip"
    val_gd = export_validator.validate_export_pack(gd_zip)
    assert val_gd["valid"] is True, val_gd
    with zipfile.ZipFile(gd_zip, "r") as zf:
        tscn = zf.read(next(n for n in zf.namelist() if n.endswith(".tscn"))).decode("utf-8")
        assert tscn.index('[node name="ParentBox"') < tscn.index('[node name="ChildBar"')
        assert "theme_override_styles/fill =" in tscn
        assert "theme_override_styles/background =" in tscn

    un_res = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="unity"
    )
    un_zip = r["packs_root"] / f"{un_res['pack_id']}.zip"
    val_un = export_validator.validate_export_pack(un_zip)
    assert val_un["valid"] is True, val_un
    with zipfile.ZipFile(un_zip, "r") as zf:
        doc = json.loads(zf.read("unity/ui_layout_unity.json"))
        ids = [e["id"] for e in doc["elements"]]
        assert ids.index("parent_box") < ids.index("child_bar")
        cs_txt = zf.read(next(n for n in zf.namelist() if n.endswith(".cs"))).decode("utf-8")
        assert "VerticalLayoutGroup" in cs_txt
        assert "img.preserveAspect = true;" in cs_txt
        assert "el.width > 0 ? el.width" in cs_txt


def test_vfx_material_directional_and_pivot_parity_plus_validator_gates(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)

    # 1. VFX Godot amount=1 centered + Unity stationary burst & frameOverTime cap (6 frames on 4x2)
    vk = vfx_kit.create_vfx_kit(
        r["vfx_root"],
        name="Spark Burst",
        effect_type="burst",
        blend_mode="additive",
        generation_mode="fast_kinematics",
        frame_count=6,
        frame_size=64,
        fps=12,
        loop=False,
        generate_gpu=False,
    )
    v_gd = vfx_kit_exporters.export_vfx_kit_pack(r["vfx_root"], r["packs_root"], vk["id"], target_engine="godot4")
    v_gd_zip = r["packs_root"] / f"{v_gd['pack_id']}.zip"
    assert export_validator.validate_export_pack(v_gd_zip)["valid"] is True
    with zipfile.ZipFile(v_gd_zip, "r") as zf:
        part_tscn = zf.read("scenes/vfx_particles.tscn").decode("utf-8")
        assert "amount = 1" in part_tscn and "position = Vector2(960.0, 520.0)" in part_tscn

    v_un = vfx_kit_exporters.export_vfx_kit_pack(r["vfx_root"], r["packs_root"], vk["id"], target_engine="unity")
    v_un_zip = r["packs_root"] / f"{v_un['pack_id']}.zip"
    assert export_validator.validate_export_pack(v_un_zip)["valid"] is True
    with zipfile.ZipFile(v_un_zip, "r") as zf:
        cs_txt = zf.read(next(n for n in zf.namelist() if n.endswith(".cs"))).decode("utf-8")
        assert "#if UNITY_EDITOR" in cs_txt
        assert "main.startSpeed = 0f;" in cs_txt
        assert "emission.SetBursts(" in cs_txt
        assert "shape.enabled = false;" in cs_txt
        assert "texAnim.frameOverTime" in cs_txt

    # 2. Material bundle: Godot TEXTURE + hframes/vframes + Unity HLSL single emissive & .mat.meta
    jdir = r["jobs_root"] / "20261124_mat_s44a"
    jdir.mkdir(parents=True)
    sh = Image.new("RGBA", (128, 64), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse((8, 8, 56, 56), fill=(210, 120, 60, 255))
    ImageDraw.Draw(sh).ellipse((72, 8, 120, 56), fill=(210, 120, 60, 255))
    sh.save(jdir / "spark_sheet.png", "PNG")
    (jdir / "spark_animation.json").write_text(json.dumps({
        "name": "spark", "columns": 2, "rows": 1, "cellWidth": 64, "cellHeight": 64,
        "frames": [{"index": 0, "x": 0, "y": 0, "w": 64, "h": 64}, {"index": 1, "x": 64, "y": 0, "w": 64, "h": 64}],
    }), encoding="utf-8")
    t_mat = {"target_type": "job_animation", "source_id": jdir.name, "item_id": "anim:spark"}
    m_gd = material_maps.export_material_bundle(r, r["packs_root"], t_mat, target_engine="godot4")
    m_gd_zip = r["packs_root"] / f"{m_gd['pack_id']}.zip"
    assert export_validator.validate_export_pack(m_gd_zip)["valid"] is True
    with zipfile.ZipFile(m_gd_zip, "r") as zf:
        sh_gd = zf.read(next(n for n in zf.namelist() if n.endswith(".gdshader"))).decode("utf-8")
        sc_gd = zf.read(next(n for n in zf.namelist() if n.endswith(".tscn"))).decode("utf-8")
        assert "texture(TEXTURE, UV)" in sh_gd
        assert "hframes = 2" in sc_gd and "vframes = 1" in sc_gd

    m_un = material_maps.export_material_bundle(r, r["packs_root"], t_mat, target_engine="unity")
    m_un_zip = r["packs_root"] / f"{m_un['pack_id']}.zip"
    assert export_validator.validate_export_pack(m_un_zip)["valid"] is True
    with zipfile.ZipFile(m_un_zip, "r") as zf:
        names = set(zf.namelist())
        assert any(n.endswith(".mat.meta") for n in names)
        assert any(n.endswith("_Height.png.meta") for n in names)
        assert any(n.endswith("_Roughness.png.meta") for n in names)
        sh_un = zf.read(next(n for n in names if n.endswith(".shader"))).decode("utf-8")
        assert "emTex.rgb * _EmissiveStrength * mainTex.a" in sh_un
        assert "maskTex.b" not in sh_un.split("CombinedShapeLightFragment", 1)[1]

    # 3. Directional Unity AnimatorController wires walk <-> run
    dir_cs = engine_integrations.build_unity_directional_controller_importer_cs(
        "TestDir", "Tools/TestDir", asset_root="Assets/TestDir", clip_names=["idle_s", "walk_s", "run_s"], direction_mode="4dir"
    )
    assert 'stateMap.TryGetValue("run"' in dir_cs and "0.6f" in dir_cs

    # 4. Pivot parity Aseprite + Unity pack
    aj = {
        "name": "hero_walk",
        "fps": 12,
        "pivotX": 0.25,
        "pivotY": 0.75,
        "cellWidth": 64,
        "cellHeight": 64,
        "frames": [{"index": 0, "x": 0, "y": 0, "w": 64, "h": 64}],
    }
    ase = export_formats.build_aseprite_json(aj, (64, 64))
    assert ase["meta"]["slices"][0]["keys"][0]["pivot"] == {"x": 16, "y": 48}

    # 5. Semantic export_validator gates catch all 4 new failure classes
    bad_zip = tmp_path / "semantic_fail.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        # Small 32x32 PNG
        buf_io = tmp_path / "tiny.png"
        Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(buf_io)
        zf.write(buf_io, "textures/tile_secondary.png")
        zf.write(buf_io, "unity/hero_Normal.png")
        zf.writestr(
            "resources/bad_tileset.tres",
            '[gd_resource type="TileSet" load_steps=3 format=3]\n\n'
            '[ext_resource type="Texture2D" path="res://textures/tile_secondary.png" id="2_sec"]\n\n'
            '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_1"]\n'
            'texture = ExtResource("2_sec")\n'
            '0:0/0/physics_layer_0/polygon_0/points = PackedVector2Array(-16, -16, 16, -16, 16, 16, -16, 16)\n',
        )
        zf.writestr(
            "scenes/bad_order.tscn",
            '[gd_scene format=3]\n\n[node name="Root" type="Control"]\n\n'
            '[node name="Child" type="Button" parent="LateParent"]\n\n'
            '[node name="LateParent" type="VBoxContainer" parent="."]\n',
        )
        zf.writestr(
            "unity/hero_Normal.png.meta",
            "fileFormatVersion: 2\nguid: 0123456789abcdef0123456789abcdef\nTextureImporter:\n"
            "  textureType: 1\n  spriteMode: 2\n  spriteSheet:\n    sprites:\n    - name: c0\n"
            "      rect:\n        x: 0\n        y: 0\n        width: 128\n        height: 128\n",
        )
    bad_res = export_validator.validate_export_pack(bad_zip)
    assert bad_res["valid"] is False
    joined_err = "\n".join(bad_res["errors"])
    assert "tile_secondary.png" in joined_err
    assert "out-of-order parent `LateParent`" in joined_err
    assert "NormalMap (textureType: 1)" in joined_err
    assert "exceeds `unity/hero_Normal.png` size (32x32)" in joined_err
