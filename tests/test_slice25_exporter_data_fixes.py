"""Regression tests for Slice 25 critical engine exporter data-corruption fixes."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_ROOT = STUDIO_ROOT / "studio_runtime"
for _p in (str(RUNTIME_ROOT), str(STUDIO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import directional_character  # noqa: E402
import directional_character_exporters  # noqa: E402
import engine_integrations  # noqa: E402
import export_formats  # noqa: E402
import material_maps  # noqa: E402
import scene_assembler  # noqa: E402
import ui_kit  # noqa: E402
import ui_layout_builder  # noqa: E402
import ui_layout_exporters  # noqa: E402
import vfx_kit  # noqa: E402
import vfx_kit_exporters  # noqa: E402
import world_kit  # noqa: E402


def _make_png(path: Path, size: tuple[int, int] = (128, 128), fill: tuple[int, int, int, int] = (200, 120, 60, 255)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((size[0] // 8, size[1] // 8, size[0] * 7 // 8, size[1] * 7 // 8), fill=fill)
    im.save(path, "PNG")


def _setup_scene_fixture(tmp_path: Path, *, perspective: str = "side_scroller"):
    worlds_root = tmp_path / "world_kits"
    vfx_root = tmp_path / "vfx_kits"
    ui_root = tmp_path / "ui_kits"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "characters"
    dir_root = tmp_path / "dir_kits"
    scenes_root = tmp_path / "scenes"
    packs_root = tmp_path / "packs"
    for p in (worlds_root, vfx_root, ui_root, jobs_root, chars_root, dir_root, scenes_root, packs_root):
        p.mkdir(parents=True, exist_ok=True)

    wk = world_kit.create_world_kit(
        worlds_root,
        name="Cave Side World",
        kit_id="cave_world",
        perspective=perspective,
        tile_size=128,
        pixel_crisp=False,
        backdrop_prompt="dark cavern horizon",
        props=[
            {"id": "prop_torch", "name": "Wall Torch", "shape": "lantern", "prompt": "iron torch"},
            {"id": "prop_chest", "name": "Supply Chest", "shape": "crate", "prompt": "oak chest"},
        ],
        generate_gpu=False,
    )
    dk = directional_character.create_directional_kit(
        dir_root,
        jobs_root,
        chars_root,
        name="Scout",
        kit_id="scout_4dir",
        direction_mode="4dir",
        actions=["walk", "attack"],
        generate_gpu=False,
    )
    dk_dir = dir_root / dk["id"]
    for cname_act, d in (("walk", "e"), ("attack", "e")):
        sheet = Image.new("RGBA", (1024, 256), (0, 0, 0, 0))
        frames = []
        for fi in range(4):
            fr = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
            ImageDraw.Draw(fr).ellipse((80 + fi * 4, 48, 176 + fi * 4, 240), fill=(90, 170, 220, 255))
            sheet.paste(fr, (fi * 256, 0))
            frames.append({"index": fi, "x": fi * 256, "y": 0, "w": 256, "h": 256})
        s_rel = f"assets/animations/{cname_act}_{d}_sheet.png"
        j_rel = f"assets/animations/{cname_act}_{d}_animation.json"
        (dk_dir / s_rel).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(dk_dir / s_rel, "PNG")
        (dk_dir / j_rel).write_text(
            json.dumps({"name": f"{cname_act}_{d}", "fps": 12, "loop": cname_act == "walk", "cellWidth": 256, "cellHeight": 256, "frames": frames}),
            encoding="utf-8",
        )
        dk["clips"].append({
            "clip_name": f"{cname_act}_{d}",
            "action": cname_act,
            "direction": d,
            "sheet_file": s_rel,
            "anim_json_file": j_rel,
            "frame_count": 4,
            "fps": 12,
            "loop": cname_act == "walk",
            "cell_width": 256,
            "cell_height": 256,
        })
    for d in ("s", "e", "n", "w"):
        drel = f"assets/directions/dir_{d}.png"
        _make_png(dk_dir / drel, (256, 256))
        dk["directions"].append({"direction": d, "file": drel, "mirrored_from": "e" if d == "w" else None})
    dk["status"] = "ready"
    directional_character.save_directional_kit_raw(dir_root, dk)

    grid = [[0 for _ in range(12)] for _ in range(8)]
    grid[6] = [1] * 12
    grid[5][2] = 2
    scene = scene_assembler.create_scene(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        name="Side Cavern",
        scene_id="side_cavern",
        world_kit_id=wk["id"],
        dir_kits_root=dir_root,
        player={"name": "Hero", "directional_kit_id": dk["id"], "spawn_tile_x": 7, "spawn_tile_y": 5},
        tile_grid=grid,
        props=[
            {"id": "prop_torch", "tile_x": 9, "tile_y": 5, "solid": True},
            {"id": "prop_chest", "tile_x": 11, "tile_y": 5, "solid": False},
        ],
    )
    return scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, dir_root, packs_root, scene, dk


def test_scene_ldtk_tiled_unity_preserve_exact_spawn_and_prop_coords(tmp_path: Path) -> None:
    scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, dir_root, packs_root, sc, _ = _setup_scene_fixture(tmp_path)

    for eng in ("ldtk", "tiled", "unity"):
        res = scene_assembler.export_scene_pack(
            scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root,
            sc["id"], target_engine=eng, dir_kits_root=dir_root,
        )
        pdir = packs_root / res["pack_id"]
        if eng == "ldtk":
            doc = json.loads((pdir / "ldtk" / "side_cavern.ldtk").read_text(encoding="utf-8"))
            ents = doc["levels"][0]["layerInstances"][0]["entityInstances"]
            sp = next(e for e in ents if e["__identifier"] == "PlayerSpawn")
            assert sp["__grid"] == [7, 5]
            props = [e for e in ents if e["__identifier"] == "WorldProp"]
            assert any(e["__grid"] == [9, 5] and e["fieldInstances"][0]["__value"] == "prop_torch" for e in props)
            assert any(e["__grid"] == [11, 5] and e["fieldInstances"][0]["__value"] == "prop_chest" for e in props)
        elif eng == "tiled":
            root = ET.fromstring((pdir / "tiled" / "side_cavern.tmx").read_text(encoding="utf-8"))
            objs = {o.attrib["name"]: (float(o.attrib["x"]), float(o.attrib["y"]), o.attrib["type"]) for o in root.findall(".//object")}
            assert objs["Hero"] == (7 * 128.0 + 64.0, round(5 * 128.0 + 128.0 * 0.9, 2), "PlayerSpawn")
            assert objs["prop_torch"] == (9 * 128.0 + 64.0, round(5 * 128.0 + 128.0 * 0.9, 2), "WorldProp")
            assert objs["prop_chest"] == (11 * 128.0 + 64.0, round(5 * 128.0 + 128.0 * 0.9, 2), "WorldProp")
        else:
            udoc = json.loads((pdir / "unity" / "Assets" / "GameAssetStudio" / "Scenes" / "side_cavern" / "scene_unity_manifest.json").read_text(encoding="utf-8"))
            assert (int(udoc["spawn_x"]), int(udoc["spawn_y"])) == (7, 5)
            props = {p["id"]: (int(p["x"]), int(p["y"])) for p in udoc["props"]}
            assert props["prop_torch"] == (9, 5)
            assert props["prop_chest"] == (11, 5)


def test_unity_scene_export_contains_player_textures_and_anim_clips(tmp_path: Path) -> None:
    scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, dir_root, packs_root, sc, _ = _setup_scene_fixture(tmp_path)
    res = scene_assembler.export_scene_pack(
        scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root,
        sc["id"], target_engine="unity", dir_kits_root=dir_root,
    )
    pdir = packs_root / res["pack_id"]
    u_tex = pdir / "unity" / "Assets" / "GameAssetStudio" / "Scenes" / "side_cavern" / "Textures"
    u_anim = pdir / "unity" / "Assets" / "GameAssetStudio" / "Scenes" / "side_cavern" / "Animations"
    assert (u_tex / "player_walk_e_sheet.png").is_file()
    assert (u_tex / "player_walk_e_sheet.png.meta").is_file()
    assert (u_anim / "player_walk_e.anim").is_file()
    assert (u_anim / "player_attack_e.anim").is_file()


def test_godot_scene_vfx_z_index_prop_floor_anchor_parallax_and_wall_isolation(tmp_path: Path) -> None:
    scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, dir_root, packs_root, sc, _ = _setup_scene_fixture(tmp_path)
    res = scene_assembler.export_scene_pack(
        scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root,
        sc["id"], target_engine="godot4", dir_kits_root=dir_root,
    )
    pdir = packs_root / res["pack_id"]
    tscn = (pdir / "scenes" / "playable_scene.tscn").read_text(encoding="utf-8")
    gd = (pdir / "scenes" / "playable_scene.gd").read_text(encoding="utf-8")
    p_gd = (pdir / "scenes" / "player_controller.gd").read_text(encoding="utf-8")

    assert 'type="Parallax2D"' in tscn
    assert "limit_left =" in tscn and "limit_bottom =" in tscn
    assert '[node name="VfxLayer" type="Node2D" parent="."]\nz_index = 5' in tscn
    assert "@onready var vfx_layer: Node2D = $VfxLayer" in gd
    assert "return int(TILE_GRID[y][x]) == 1" in gd
    assert "base_pos.y += float(TILE_SIZE) * 0.5" in gd
    assert "move_speed * 0.5)" in p_gd and "0.55" not in p_gd


def test_tiled_tsx_wangid_uses_edge_slots_0_2_4_6_not_corners() -> None:
    # 16-tile cardinal tileset
    tsx_16 = engine_integrations.build_tiled_tsx_xml(
        name="Moss16", tile_size=128, image_rel_path="../textures/tiles/atlas_autotile.png", image_w=512, image_h=512
    )
    root_16 = ET.fromstring(tsx_16)
    wangset_16 = root_16.find(".//wangset")
    assert wangset_16 is not None and wangset_16.attrib["type"] == "edge"
    assert len(wangset_16.findall("wangcolor")) == 2
    by_tid_16 = {int(wt.attrib["tileid"]): wt.attrib["wangid"] for wt in wangset_16.findall("wangtile")}
    # tid=1 means North edge connected: slot 0=1, slots 1,3,5,7=0, edges 2,4,6=2
    assert by_tid_16[1] == "1,0,2,0,2,0,2,0"
    assert by_tid_16[15] == "1,0,1,0,1,0,1,0"

    # 47-tile blob tileset
    tsx_47 = engine_integrations.build_tiled_tsx_xml(
        name="Moss47", tile_size=128, image_rel_path="../textures/tiles/atlas_blob.png", image_w=1024, image_h=768
    )
    root_47 = ET.fromstring(tsx_47)
    wangset_47 = root_47.find(".//wangset")
    assert wangset_47 is not None and wangset_47.attrib["type"] == "mixed"
    by_tid_47 = {int(wt.attrib["tileid"]): wt.attrib["wangid"] for wt in wangset_47.findall("wangtile")}
    full_tid = world_kit.BLOB_47_MASKS.index(255)
    assert by_tid_47[full_tid] == "1,1,1,1,1,1,1,1"
    assert by_tid_47[0] == "2,2,2,2,2,2,2,2"


def test_godot_canvas_texture_binds_inverted_specular_and_unshaded_emissive_overlay(tmp_path: Path) -> None:
    jobs_root = tmp_path / "jobs"
    packs_root = tmp_path / "packs"
    jdir = jobs_root / "job_mat"
    still_p = jdir / "stone_shield_concept_nvfp4_s1_rgba_64.png"
    _make_png(still_p, (64, 64), (100, 120, 140, 255))

    roots = {"jobs_root": jobs_root, "packs_root": packs_root}
    target = {"target_type": "job_still", "source_id": "job_mat", "item_id": "still:stone_shield"}
    res = material_maps.export_material_bundle(
        roots, packs_root, target, target_engine="godot4", params={"roughness": 0.9}
    )
    pdir = packs_root / res["pack_id"]
    ct_txt = (pdir / "materials" / "stone_shield_canvas_texture.tres").read_text(encoding="utf-8")
    sh_txt = (pdir / "materials" / "stone_shield_emissive.gdshader").read_text(encoding="utf-8")
    tscn_txt = (pdir / "scenes" / "stone_shield_lit_preview.tscn").read_text(encoding="utf-8")

    assert "stone_shield_specular.png" in ct_txt
    assert "stone_shield_roughness.png" not in ct_txt
    with Image.open(pdir / "textures" / "stone_shield_roughness.png") as rim, Image.open(pdir / "textures" / "stone_shield_specular.png") as sim:
        import numpy as np
        assert np.array_equal(np.asarray(sim.convert("L")), 255 - np.asarray(rim.convert("L")))

    assert "render_mode unshaded, blend_add;" in sh_txt
    assert '[node name="EmissiveOverlay" type="Sprite2D" parent="LitSprite"]' in tscn_txt
    assert 'load_steps=7' in tscn_txt


def test_unity_material_metas_enforce_srgb_texture_zero(tmp_path: Path) -> None:
    jobs_root = tmp_path / "jobs"
    packs_root = tmp_path / "packs"
    jdir = jobs_root / "job_mat_u"
    _make_png(jdir / "relic_concept_nvfp4_s1_rgba_64.png", (64, 64))

    roots = {"jobs_root": jobs_root, "packs_root": packs_root}
    target = {"target_type": "job_still", "source_id": "job_mat_u", "item_id": "still:relic"}
    res = material_maps.export_material_bundle(roots, packs_root, target, target_engine="unity")
    pdir = packs_root / res["pack_id"] / "unity" / "Assets" / "GameAssetStudio" / "Materials" / "relic"
    for suffix in ("_Normal.png.meta", "_Mask.png.meta", "_Height.png.meta", "_Roughness.png.meta"):
        assert "sRGBTexture: 0" in (pdir / f"relic{suffix}").read_text(encoding="utf-8")
    assert "sRGBTexture: 1" in (pdir / "relic.png.meta").read_text(encoding="utf-8")
    assert "sRGBTexture: 1" in (pdir / "relic_Emissive.png.meta").read_text(encoding="utf-8")


def test_godot_directional_script_holds_oneshot_until_finished_and_static_idle_fallback(tmp_path: Path) -> None:
    dir_root = tmp_path / "dir_kits"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "characters"
    packs_root = tmp_path / "packs"
    dk = directional_character.create_directional_kit(
        dir_root, jobs_root, chars_root, name="Paladin", kit_id="paladin_walk_only", direction_mode="4dir", actions=["walk", "attack"], generate_gpu=False
    )
    dk_dir = dir_root / dk["id"]
    for d in ("s", "e", "n", "w"):
        _make_png(dk_dir / f"assets/directions/dir_{d}.png", (256, 256))
        dk["directions"].append({"direction": d, "file": f"assets/directions/dir_{d}.png", "mirrored_from": "e" if d == "w" else None})
    # Deliberately omit idle_* clips and supply only walk_s and attack_s
    sheet = Image.new("RGBA", (512, 256), (0, 0, 0, 0))
    for act in ("walk", "attack"):
        srel = f"assets/animations/{act}_s_sheet.png"
        jrel = f"assets/animations/{act}_s_animation.json"
        (dk_dir / srel).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(dk_dir / srel, "PNG")
        (dk_dir / jrel).write_text(
            json.dumps({"name": f"{act}_s", "fps": 12, "loop": act == "walk", "cellWidth": 256, "cellHeight": 256, "frames": [{"index": 0, "x": 0, "y": 0, "w": 256, "h": 256}, {"index": 1, "x": 256, "y": 0, "w": 256, "h": 256}]}),
            encoding="utf-8",
        )
        dk["clips"].append({"clip_name": f"{act}_s", "action": act, "direction": "s", "sheet_file": srel, "anim_json_file": jrel, "frame_count": 2, "fps": 12, "loop": act == "walk", "cell_width": 256, "cell_height": 256})
    dk["status"] = "ready"
    directional_character.save_directional_kit_raw(dir_root, dk)

    res = directional_character_exporters.export_directional_character_pack(
        dir_root, packs_root, dk["id"], target_engine="godot4"
    )
    pdir = packs_root / res["pack_id"]
    gd_txt = (pdir / "scenes" / "directional_character.gd").read_text(encoding="utf-8")
    tres_txt = (pdir / "resources" / "character_directional_frames.tres").read_text(encoding="utf-8")

    assert "_oneshot_active" in gd_txt
    assert "animation_finished.connect(_on_animation_finished)" in gd_txt
    assert "if not _oneshot_active:" in gd_txt
    assert '&"idle_s"' in tres_txt and '&"attack_s"' in tres_txt


def test_unity_and_godot_ui_layout_fixes(tmp_path: Path) -> None:
    uk_root = tmp_path / "ui_kits"
    lay_root = tmp_path / "ui_layouts"
    packs_root = tmp_path / "packs"
    kit = ui_kit.create_ui_kit(
        uk_root,
        presets_dir=Path(__file__).resolve().parent.parent / "profiles" / "ui_presets",
        name="Clean UI",
        kit_id="clean_ui",
        generate_icons=False,
        default_layout="hud",
    )
    kit["status"] = "ready"
    ui_kit.save_ui_kit_raw(uk_root, kit)

    layout = ui_layout_builder.create_ui_layout(
        lay_root,
        name="Combat HUD",
        layout_id="combat_hud",
        ui_kit_id=kit["id"],
        template="hud",
        ui_kits_root=uk_root,
    )

    un_res = ui_layout_exporters.export_ui_layout_pack(lay_root, uk_root, packs_root, layout["id"], target_engine="unity")
    un_dir = packs_root / un_res["pack_id"]
    cs_txt = (un_dir / "unity" / "Assets" / "Editor" / "ImportGameAssetStudioUILayout_CombatHud.cs").read_text(encoding="utf-8")
    assert 'Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf")' in cs_txt
    assert "s.fillRect = fRt;" in cs_txt and "s.interactable = false;" in cs_txt
    assert "gl.cellSize = new Vector2(cw, ch);" in cs_txt and '"Slot_" + (si + 1)' in cs_txt
    assert "HorizontalLayoutGroup" in cs_txt and '"Tab_" + (ti + 1)' in cs_txt
    assert "SpriteState" in cs_txt and "ParseAlign" in cs_txt and "CanvasGroup" in cs_txt

    gd_res = ui_layout_exporters.export_ui_layout_pack(lay_root, uk_root, packs_root, layout["id"], target_engine="godot4")
    tscn_txt = (packs_root / gd_res["pack_id"] / "scenes" / "combat_hud.tscn").read_text(encoding="utf-8")
    assert "layout_mode = 1" in tscn_txt
    assert "autowrap_mode = 3" in tscn_txt and "clip_text = true" in tscn_txt


def test_export_formats_parses_jump_and_directional_clip_suffixes_and_aseprite_pingpong() -> None:
    assert export_formats.infer_anim_clip_name("hero_jump") == "jump"
    assert export_formats.infer_anim_clip_name("knight_attack_e") == "attack_e"
    assert export_formats.infer_anim_clip_name("knight_idle_sw") == "idle_sw"
    assert export_formats.infer_anim_clip_name("hero_grass_s") == "default"

    ase = export_formats.build_aseprite_json(
        {
            "name": "fox_idle_e",
            "fps": 12,
            "pingpong": True,
            "anchor": "bottom-center",
            "padMargin": 12,
            "frames": [
                {"index": 0, "x": 0, "y": 0, "w": 256, "h": 256, "duration_ms": 140},
                {"index": 1, "x": 256, "y": 0, "w": 256, "h": 256},
            ],
        },
        (512, 256),
    )
    assert ase["meta"]["frameTags"][0]["name"] == "idle_e"
    assert ase["meta"]["frameTags"][0]["direction"] == "pingpong"
    assert ase["frames"][0]["duration"] == 140
    assert ase["meta"]["slices"][0]["keys"][0]["pivot"] == {"x": 128, "y": 244}

    tscn_px = export_formats.build_godot_animated_scene_tscn(
        "fox_idle", "res://assets/fox/frames.tres", "idle", 256, "bottom-center", pixel_crisp=True, pad_margin=12
    )
    assert "texture_filter = 1" in tscn_px
    assert "offset = Vector2(0, -116)" in tscn_px


def test_vfx_unity_readme_pivot_material_and_godot_frame_changed(tmp_path: Path) -> None:
    vfx_root = tmp_path / "vfx_kits"
    packs_root = tmp_path / "packs"
    kit = vfx_kit.create_vfx_kit(
        vfx_root, name="Ember Plume", kit_id="ember_plume", blend_mode="additive", frame_size=128, frame_count=6, generate_gpu=False
    )
    kdir = vfx_root / kit["id"]
    sheet = Image.new("RGBA", (768, 128), (255, 160, 40, 255))
    (kdir / "assets").mkdir(parents=True, exist_ok=True)
    sheet.save(kdir / "assets" / "sheet_vfx.png", "PNG")
    kit["sheet_file"] = "assets/sheet_vfx.png"
    kit["pivot_x"] = 0.5
    kit["pivot_y"] = 0.85
    kit["status"] = "ready"
    vfx_kit.save_vfx_kit_raw(vfx_root, kit)

    un_res = vfx_kit_exporters.export_vfx_kit_pack(vfx_root, packs_root, kit["id"], target_engine="unity")
    un_dir = packs_root / un_res["pack_id"]
    readme = (un_dir / "IMPORT_README.md").read_text(encoding="utf-8")
    meta_txt = (un_dir / "unity" / "Assets" / "GameAssetStudio" / "VFX" / "ember_plume" / "Textures" / "sheet_vfx.png.meta").read_text(encoding="utf-8")
    mat_txt = (un_dir / "unity" / "Assets" / "GameAssetStudio" / "VFX" / "ember_plume" / "Materials" / "ember_plume_VFX.mat").read_text(encoding="utf-8")
    assert "Target Engine:** Unity 2D" in readme
    assert "Generic PNG/GIF/JSON" not in readme
    assert "pivot: {x: 0.5, y: 0.15}" in meta_txt  # 1.0 - 0.85 = 0.15
    assert "_DstBlend: 1" in mat_txt

    gd_res = vfx_kit_exporters.export_vfx_kit_pack(vfx_root, packs_root, kit["id"], target_engine="godot4")
    gd_txt = (packs_root / gd_res["pack_id"] / "scenes" / "vfx_demo.gd").read_text(encoding="utf-8")
    assert "frame_changed.connect(_on_frame_changed)" in gd_txt
