"""Unit and exporter tests for Slice 8B: 47-tile blob/isometric/side-scroller worlds, Wan 2.2 multi-frame VFX packing, and 2D Scene Assembler."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_runtime import projects, scene_assembler, ui_kit, vfx_kit, world_kit, world_kit_exporters  # noqa: E402


def test_blob_47_masks_inner_corners_side_scroller_caps_and_iso_diamond() -> None:
    masks = {world_kit.canonical_blob_mask(m) for m in range(256)}
    assert len(masks) == 47
    assert len(world_kit.BLOB_47_MASKS) == 47
    assert len(world_kit.BLOB_47_COORDS) == 47

    # Solid distinct primary & secondary colors to confirm diagonal inner corners & caps
    prim = Image.new("RGBA", (64, 64), (160, 140, 120, 255))
    sec = Image.new("RGBA", (64, 64), (35, 115, 55, 255))

    blob_td = world_kit.build_blob_autotile_atlas(prim, sec, 64, perspective="top_down", pixel_crisp=True)
    assert blob_td.size == (64 * 8, 64 * 6)

    # Mask 85 (all 4 cardinals connected, all 4 diagonals MISSING) vs Mask 255 (solid interior)
    c85, r85 = world_kit.BLOB_47_COORDS[85]
    c255, r255 = world_kit.BLOB_47_COORDS[255]
    t85 = np.asarray(blob_td.crop((c85 * 64, r85 * 64, (c85 + 1) * 64, (r85 + 1) * 64)))
    t255 = np.asarray(blob_td.crop((c255 * 64, r255 * 64, (c255 + 1) * 64, (r255 + 1) * 64)))
    # Top-left corner pixel (1,1) is secondary notch in mask 85, primary in mask 255
    assert float(np.abs(t85[1, 1, :3].astype(float) - t255[1, 1, :3].astype(float)).mean()) > 20.0

    # Side-scroller exposed top ledge (mask 4+16+64+... without N=1) shows opaque ledge top and transparent sky margin above
    blob_ss = world_kit.build_blob_autotile_atlas(prim, sec, 64, perspective="side_scroller", pixel_crisp=True)
    assert blob_ss.size == (64 * 8, 64 * 6)
    c_top, r_top = world_kit.BLOB_47_COORDS[4 | 16 | 64]  # E + S + W connected, N open
    t_top = np.asarray(blob_ss.crop((c_top * 64, r_top * 64, (c_top + 1) * 64, (r_top + 1) * 64)))
    assert t_top[1, 32, 3] == 0  # open sky margin above ledge
    assert t_top[32, 32, 3] == 255  # solid ledge body

    # Isometric diamond 2:1 atlas: corners outside diamond are transparent, diamond center is opaque
    iso = world_kit.build_isometric_tile_atlas(prim, sec, 128, pixel_crisp=True)
    assert iso.size == (128 * 4, 64 * 4)
    iso_arr = np.asarray(iso.crop((0, 0, 128, 64)))
    assert iso_arr[0, 0, 3] == 0
    assert iso_arr[0, 127, 3] == 0
    assert iso_arr[32, 64, 3] == 255


def test_world_exporters_all_three_perspectives_and_collisions(tmp_path: Path) -> None:
    worlds_root = tmp_path / "worlds"
    packs_root = tmp_path / "packs"

    iso_kit = world_kit.create_world_kit(
        worlds_root,
        name="Crystal Courtyard Iso",
        kit_id="crystal_iso",
        perspective="isometric",
        tile_size=128,
        collision_enabled=True,
        props=[{"id": "prop_obelisk", "name": "Crystal Obelisk", "shape": "pillar", "prompt": "crystal pillar"}],
        generate_gpu=False,
    )
    assert iso_kit["autotile_mode"] == "isometric_diamond"
    assert (worlds_root / "crystal_iso" / "assets" / "tiles" / "atlas_iso.png").is_file()
    assert (worlds_root / "crystal_iso" / "assets" / "tiles" / "atlas_blob.png").is_file()

    iso_gd = world_kit_exporters.export_world_kit_pack(
        worlds_root, packs_root, "crystal_iso", target_engine="godot4", godot_res_root="res://world/iso"
    )
    iso_dir = packs_root / iso_gd["pack_id"]
    iso_tres = (iso_dir / "tileset" / "world_tileset.tres").read_text(encoding="utf-8")
    iso_demo = (iso_dir / "scenes" / "world_demo.gd").read_text(encoding="utf-8")
    assert "tile_shape = 1" in iso_tres
    assert "tile_size = Vector2i(128, 64)" in iso_tres
    assert "physics_layer_0/collision_layer = 1" in iso_tres
    assert "physics_layer_0/polygon_0/points" in iso_tres
    assert (iso_dir / "textures" / "tiles" / "atlas_iso.png").is_file()
    assert 'PERSPECTIVE: String = "isometric"' in iso_demo

    side_kit = world_kit.create_world_kit(
        worlds_root,
        name="Obsidian Ledges Side",
        kit_id="obsidian_side",
        perspective="side_scroller",
        tile_size=128,
        collision_enabled=True,
        backdrop_prompt="dark basalt chasm horizon",
        generate_gpu=False,
    )
    assert side_kit["autotile_mode"] == "blob47"
    side_gd = world_kit_exporters.export_world_kit_pack(
        worlds_root, packs_root, "obsidian_side", target_engine="godot4", godot_res_root="res://world/side"
    )
    side_dir = packs_root / side_gd["pack_id"]
    side_tres = (side_dir / "tileset" / "world_tileset.tres").read_text(encoding="utf-8")
    side_manifest = json.loads((side_dir / "world_manifest.json").read_text(encoding="utf-8"))
    assert "physics_layer_0/collision_layer = 1" in side_tres
    assert "TileSetAtlasSource_2" in side_tres
    assert len(side_manifest["blob_autotile_bitmask_map"]) == 47

    # Generic export produces 0 Godot files
    gen_res = world_kit_exporters.export_world_kit_pack(
        worlds_root, packs_root, "crystal_iso", target_engine="generic"
    )
    assert gen_res["godot_files"] == []


def test_vfx_sequence_packing_shape_evolution_and_modes(tmp_path: Path) -> None:
    vfx_root = tmp_path / "vfx"
    # Build genuinely morphing frames (star -> expanding ring + tendrils) vs static shape
    raw_frames: list[Image.Image] = []
    for i in range(10):
        im = Image.new("RGB", (256, 256), (0, 0, 0))
        d = ImageDraw.Draw(im)
        t = i / 9.0
        r = int(20 + t * 58)
        d.ellipse((128 - r, 128 - r, 128 + r, 128 + r), fill=(255, 160, 40))
        # Growing asymmetrical tendril arms that alter normalized silhouette every frame
        for arm in range(4):
            ang = arm * 1.57 + t * 1.2
            lx = int(128 + np.cos(ang) * (30 + t * 65))
            ly = int(128 + np.sin(ang) * (30 + t * 65))
            d.line([(128, 128), (lx, ly)], fill=(255, 220, 120), width=max(3, int(10 - t * 6)))
        raw_frames.append(im)

    kdir = vfx_root / "morph_test"
    kdir.mkdir(parents=True, exist_ok=True)
    packed = vfx_kit.pack_vfx_sequence_frames(
        raw_frames,
        kdir,
        frame_count=8,
        frame_size=128,
        fps=16,
        loop=False,
        blend_mode="additive",
        effect_type="burst",
    )
    assert len(packed["frame_rels"]) == 8
    assert (kdir / packed["sheet_rel"]).is_file()
    assert (kdir / packed["gif_rel"]).is_file()

    arrays = [np.asarray(Image.open(kdir / r).convert("RGBA"), dtype=np.float32) for r in packed["frame_rels"]]
    evo = vfx_kit.compute_shape_evolution_delta(arrays)
    assert evo > 2.5

    with pytest.raises(ValueError):
        vfx_kit.create_vfx_kit(vfx_root, name="Bad Mode", generation_mode="magic_invalid")

    kit = vfx_kit.create_vfx_kit(
        vfx_root,
        name="Fast Draft VFX",
        kit_id="fast_draft_vfx",
        generation_mode="fast_kinematics",
        generate_gpu=False,
    )
    assert kit["generation_mode"] == "fast_kinematics"
    assert "shape_evolution_delta" in kit["qa_summary"]


def test_scene_assembler_crud_manifest_and_exporters(tmp_path: Path) -> None:
    worlds_root = tmp_path / "worlds"
    vfx_root = tmp_path / "vfx"
    ui_root = tmp_path / "ui"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    scenes_root = tmp_path / "scenes"
    packs_root = tmp_path / "packs"
    projects_root = tmp_path / "projects"

    proj = projects.create_project(projects_root, name="Scene Test Proj", project_id="scene_proj")
    world = world_kit.create_world_kit(
        worlds_root,
        name="Cavern Side World",
        kit_id="cavern_side",
        perspective="side_scroller",
        tile_size=128,
        backdrop_prompt="cavern horizon",
        props=[{"id": "prop_torch", "name": "Wall Torch", "shape": "lantern", "prompt": "iron torch"}],
        generate_gpu=False,
    )
    vfx_act = vfx_kit.create_vfx_kit(vfx_root, name="Fire Burst", kit_id="fire_burst", effect_type="burst", generate_gpu=False)
    vfx_amb = vfx_kit.create_vfx_kit(vfx_root, name="Ember Aura", kit_id="ember_aura", effect_type="aura_loop", loop=True, generate_gpu=False)
    uikit = ui_kit.create_ui_kit(
        ui_root,
        presets_dir=STUDIO_ROOT / "profiles" / "ui_presets",
        name="Test HUD Kit",
        kit_id="test_hud_kit",
        preset="custom",
        custom_icons=[],
        generate_icons=False,
    )

    # Synthetic character + hero + attack animation
    jid_hero = "20990101_000001_hero"
    (jobs_root / jid_hero).mkdir(parents=True, exist_ok=True)
    hero_im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hero_im).ellipse((64, 48, 192, 224), fill=(90, 175, 235, 255))
    hero_im.save(jobs_root / jid_hero / "hero.png", "PNG")
    (chars_root / "test_knight").mkdir(parents=True, exist_ok=True)
    (chars_root / "test_knight" / "identity.json").write_text(
        json.dumps({"character_id": "test_knight", "display_name": "Test Knight", "hero_job_id": jid_hero, "hero_file": "hero.png"}),
        encoding="utf-8",
    )

    scene = scene_assembler.create_scene(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        name="Cavern Playable Level",
        scene_id="cavern_playable",
        project_id=proj["id"],
        world_kit_id=world["id"],
        player={"character_id": "test_knight"},
        vfx_bindings={"action": vfx_act["id"], "ambient": vfx_amb["id"]},
        ui_kit_id=uikit["id"],
    )
    assert scene["id"] == "cavern_playable"
    assert scene["perspective"] == "side_scroller"
    assert scene["player"]["character_id"] == "test_knight"
    assert scene["vfx_bindings"]["action"] == "fire_burst"
    assert (scenes_root / "cavern_playable" / "scene_manifest.json").is_file()

    # Path traversal rejected
    with pytest.raises(ValueError):
        scene_assembler.get_scene(scenes_root, "../escape")

    # Update grid + spawn
    grid = scene["tile_grid"]
    grid[2][2] = 2
    upd = scene_assembler.update_scene(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        "cavern_playable",
        {"tile_grid": grid, "player": {"spawn_tile_x": 3, "spawn_tile_y": 5}},
    )
    assert upd["tile_grid"][2][2] == 2
    assert upd["player"]["spawn_tile_x"] == 3

    # Export Godot 4 & Generic
    gd = scene_assembler.export_scene_pack(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        packs_root,
        "cavern_playable",
        target_engine="godot4",
        godot_res_root="res://",
    )
    assert gd["godot_res_root"] != "res://"  # sanitized safely
    gd_dir = packs_root / gd["pack_id"]
    tscn = (gd_dir / "scenes" / "playable_scene.tscn").read_text(encoding="utf-8")
    p_gd = (gd_dir / "scenes" / "player_controller.gd").read_text(encoding="utf-8")
    assert "CharacterBody2D" in tscn
    assert "TileMapLayer" in tscn
    assert "NinePatchRect" in tscn
    assert "move_and_slide()" in p_gd
    assert "class_name" not in p_gd

    gen = scene_assembler.export_scene_pack(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        packs_root,
        "cavern_playable",
        target_engine="generic",
    )
    assert gen["godot_files"] == []
    with zipfile.ZipFile(packs_root / f"{gen['pack_id']}.zip", "r") as zf:
        znames = set(zf.namelist())
    assert "scene_manifest.json" in znames
    assert not any(n.endswith((".tscn", ".tres", ".gd")) for n in znames)

    assert scene_assembler.delete_scene(scenes_root, "cavern_playable") is True
    assert scene_assembler.get_scene(scenes_root, "cavern_playable") is None
