"""Unit and exporter tests for Slice 7 open-ended World Kits and VFX Flipbooks."""
from __future__ import annotations

from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_runtime import vfx_kit, vfx_kit_exporters, world_kit, world_kit_exporters  # noqa: E402


def test_seamless_tile_and_backdrop_continuity_and_atlas_shape(tmp_path: Path) -> None:
    # Smooth strongly non-tiling spatial field (raw wrap seam > 150) -> toroidal blend eliminates wrap seam
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    raw = np.zeros((128, 128, 3), dtype=np.uint8)
    raw[:, :, 0] = np.clip(xx * 1.8 + 15.0 * np.sin(yy / 10.0), 0, 255).astype(np.uint8)
    raw[:, :, 1] = np.clip(yy * 1.7 + 20.0 * np.cos(xx / 9.0), 0, 255).astype(np.uint8)
    raw[:, :, 2] = 95
    raw_im = Image.fromarray(raw, "RGB")

    tile = world_kit.make_seamless_tile(raw_im, tile_size=128, pixel_crisp=False)
    arr = np.asarray(tile, dtype=np.float32)
    lr = float(np.abs(arr[:, 0, :3] - arr[:, -1, :3]).mean())
    tb = float(np.abs(arr[0, :, :3] - arr[-1, :, :3]).mean())
    assert lr < 6.0
    assert tb < 6.0

    sec = world_kit.make_seamless_tile(Image.new("RGB", (128, 128), (45, 110, 62)), tile_size=128, pixel_crisp=True)
    atlas, var_a, var_b = world_kit.build_autotile_atlas(tile, sec, 128, pixel_crisp=True)
    assert atlas.size == (512, 512)
    assert var_a.size == (128, 128)
    assert var_b.size == (128, 128)

    # Mask 0 (isolated single cell, 0% edges connected) differs strongly from Mask 15 (interior)
    m0 = np.asarray(atlas.crop((0, 0, 128, 128)), dtype=np.float32)
    m15 = np.asarray(atlas.crop((3 * 128, 3 * 128, 4 * 128, 4 * 128)), dtype=np.float32)
    assert float(np.abs(m0 - m15).mean()) > 4.0

    bd = world_kit.make_horizontal_seamless_backdrop(raw_im, width=512, height=256)
    bd_arr = np.asarray(bd, dtype=np.float32)
    bd_lr = float(np.abs(bd_arr[:, 0, :3] - bd_arr[:, -1, :3]).mean())
    assert bd.size == (512, 256)
    assert bd_lr < 6.0


def test_open_ended_world_kit_zero_props_qa_flags_and_exporters(tmp_path: Path) -> None:
    worlds_root = tmp_path / "worlds"
    packs_root = tmp_path / "packs"

    # Zero-prop tiles-only kit succeeds without preset lock-in
    zero_kit = world_kit.create_world_kit(
        worlds_root,
        name="Tiles Only Sci-Fi",
        kit_id="tiles_only_scifi",
        perspective="top_down",
        tile_size=64,
        pixel_crisp=True,
        primary_terrain_prompt="brushed titanium floor plating",
        secondary_terrain_prompt="dark recessed grating",
        backdrop_prompt="",
        props=[],
        generate_gpu=False,
    )
    assert len(zero_kit["components"]) == 5
    assert zero_kit["qa_summary"]["flagged_count"] == 0
    assert zero_kit["qa_summary"]["max_seam_delta"] < 14.0

    # Export generic (zero Godot files)
    gen_res = world_kit_exporters.export_world_kit_pack(
        worlds_root,
        packs_root,
        "tiles_only_scifi",
        target_engine="generic",
        approved_only=False,
    )
    assert gen_res["godot_files"] == []
    with zipfile.ZipFile(packs_root / f"{gen_res['pack_id']}.zip", "r") as zf:
        znames = set(zf.namelist())
    assert "world_manifest.json" in znames
    assert "IMPORT_README.md" in znames
    assert not any(n.endswith((".tscn", ".tres", ".gd")) for n in znames)

    # Full kit with props + backdrop + QA failure detection
    full_kit = world_kit.create_world_kit(
        worlds_root,
        name="Cinder Gorge",
        kit_id="cinder_gorge",
        perspective="side_scroller",
        tile_size=128,
        pixel_crisp=True,
        primary_terrain_prompt="basalt stone blocks",
        secondary_terrain_prompt="ember magma earth",
        backdrop_prompt="volcanic skyline backdrop",
        props=[
            {"id": "prop_obelisk", "name": "Rune Obelisk", "shape": "pillar", "prompt": "basalt rune pillar"},
            {"id": "prop_brazier", "name": "Cinder Brazier", "shape": "lantern", "prompt": "glowing cinder brazier"},
        ],
        generate_gpu=False,
    )
    assert len(full_kit["components"]) == 8

    gd_res = world_kit_exporters.export_world_kit_pack(
        worlds_root,
        packs_root,
        "cinder_gorge",
        target_engine="godot4",
        approved_only=False,
        godot_res_root="res://world/cinder",
    )
    gd_dir = packs_root / gd_res["pack_id"]
    tres_txt = (gd_dir / "tileset" / "world_tileset.tres").read_text(encoding="utf-8")
    tscn_txt = (gd_dir / "scenes" / "world_demo.tscn").read_text(encoding="utf-8")
    gd_txt = (gd_dir / "scenes" / "world_demo.gd").read_text(encoding="utf-8")
    assert "TileSetAtlasSource" in tres_txt
    assert "3:3/0 = 0" in tres_txt
    assert "TileMapLayer" in tscn_txt
    assert "texture_filter = 1" in tscn_txt
    assert "res://world/cinder/" in tres_txt
    assert "class_name" not in gd_txt
    assert 'prop_obelisk.png",\n' in gd_txt

    # Corrupt tile seam & prop alpha to prove QA catches real defects
    kdir = worlds_root / "cinder_gorge"
    bad_tile = Image.new("RGBA", (128, 128), (10, 10, 10, 255))
    bad_tile_arr = np.asarray(bad_tile, dtype=np.uint8).copy()
    bad_tile_arr[:, :64, :3] = 240
    bad_tile_arr[:, 64:, :3] = 10
    Image.fromarray(bad_tile_arr, "RGBA").save(kdir / "assets" / "tiles" / "tile_primary.png", "PNG")
    Image.new("RGBA", (256, 256), (90, 90, 90, 255)).save(kdir / "assets" / "props" / "prop_obelisk.png", "PNG")
    # Padded opaque solid-background square (fg ~61% < 85%) still caught by prop_solid_background
    padded_box = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(padded_box).rectangle((28, 28, 227, 227), fill=(28, 32, 38, 255))
    padded_box.save(kdir / "assets" / "props" / "prop_brazier.png", "PNG")

    checked = world_kit.run_world_kit_qa(kdir, dict(full_kit))
    comp_map = {c["id"]: c for c in checked["components"]}
    assert "high_seam_discontinuity" in comp_map["tile_primary"]["qa_flags"]
    assert "prop_missing_transparency" in comp_map["prop_obelisk"]["qa_flags"]
    assert "prop_solid_background" in comp_map["prop_brazier"]["qa_flags"]


def test_vfx_flipbook_all_modes_extraction_qa_and_exporters(tmp_path: Path) -> None:
    vfx_root = tmp_path / "vfx"
    packs_root = tmp_path / "packs"

    # Test additive unpremultiplied extraction on pure black backdrop
    raw = Image.new("RGB", (256, 256), (0, 0, 0))
    ImageDraw.Draw(raw).ellipse((64, 64, 192, 192), fill=(64, 192, 255))
    extracted = vfx_kit.extract_vfx_rgba(raw, blend_mode="additive", target_size=256)
    ex_arr = np.asarray(extracted)
    assert ex_arr[0, 0, 3] == 0  # Outer border cleanly transparent
    assert ex_arr[128, 128, 3] > 200
    assert ex_arr[128, 128, 2] >= 200

    for eff in ("burst", "slash", "aura_loop", "projectile", "smoke_plume"):
        is_loop = eff == "aura_loop"
        blend = "alpha" if eff == "smoke_plume" else "additive"
        kit = vfx_kit.create_vfx_kit(
            vfx_root,
            name=f"Effect {eff}",
            kit_id=f"fx_{eff}",
            effect_type=eff,
            blend_mode=blend,
            frame_count=8,
            frame_size=128,
            fps=16,
            loop=is_loop,
            pixel_crisp=(eff == "slash"),
            generate_gpu=False,
        )
        assert kit["qa_summary"]["flags"] == [], f"Unexpected flags on {eff}: {kit['qa_summary']}"
        assert kit["qa_summary"]["motion_delta"] >= 0.8
        assert kit["qa_summary"]["clipped_frames"] == 0

    # Godot 4 SpriteFrames + blend_mode=1 + texture_filter=1 checks
    slash_gd = vfx_kit_exporters.export_vfx_kit_pack(
        vfx_root, packs_root, "fx_slash", target_engine="godot4", approved_only=False, godot_res_root="res://vfx/slash"
    )
    slash_dir = packs_root / slash_gd["pack_id"]
    tres = (slash_dir / "resources" / "vfx_frames.tres").read_text(encoding="utf-8")
    tscn = (slash_dir / "scenes" / "vfx_demo.tscn").read_text(encoding="utf-8")
    gd = (slash_dir / "scenes" / "vfx_demo.gd").read_text(encoding="utf-8")
    assert "SpriteFrames" in tres and "AtlasTexture_7" in tres
    assert "blend_mode = 1" in tscn
    assert "texture_filter = 1" in tscn
    assert "class_name" not in gd

    # Generic VFX export has zero Godot files
    aura_gen = vfx_kit_exporters.export_vfx_kit_pack(
        vfx_root, packs_root, "fx_aura_loop", target_engine="generic", approved_only=False
    )
    assert aura_gen["godot_files"] == []
    with zipfile.ZipFile(packs_root / f"{aura_gen['pack_id']}.zip", "r") as zf:
        znames = set(zf.namelist())
    assert "vfx_manifest.json" in znames
    assert not any(n.endswith((".tscn", ".tres", ".gd")) for n in znames)

    # Corrupt frames to verify frozen_vfx_flipbook & high_loop_seam detection
    kdir = vfx_root / "fx_aura_loop"
    solid = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(solid).ellipse((32, 32, 96, 96), fill=(100, 220, 180, 255))
    aura = vfx_kit.get_vfx_kit(vfx_root, "fx_aura_loop")
    assert aura is not None
    for rel in aura["frame_files"]:
        solid.save(kdir / rel, "PNG")
    qa_frozen = vfx_kit.run_vfx_kit_qa(kdir, dict(aura))
    assert "frozen_vfx_flipbook" in qa_frozen["qa_summary"]["flags"]

    # Break loop seam between frame 0 and frame -1
    diff_last = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(diff_last).rectangle((8, 8, 120, 120), fill=(255, 100, 40, 255))
    diff_last.save(kdir / aura["frame_files"][-1], "PNG")
    qa_seam = vfx_kit.run_vfx_kit_qa(kdir, dict(aura))
    assert "high_loop_seam" in qa_seam["qa_summary"]["flags"]


def test_brief_synthesis_remains_genre_open_ended() -> None:
    w_scifi = world_kit.suggest_world_kit_from_brief("orbital titanium space station corridor deck")
    w_desert = world_kit.suggest_world_kit_from_brief("sun-scorched ochre desert ruins platformer side-scroller")
    assert w_scifi["primary_terrain_prompt"] != w_desert["primary_terrain_prompt"]
    assert w_desert["perspective"] == "side_scroller"

    v_slash = vfx_kit.suggest_vfx_from_brief("crimson katana arc slash pixel art")
    v_smoke = vfx_kit.suggest_vfx_from_brief("volumetric dust smoke plume")
    assert v_slash["effect_type"] == "slash" and v_slash["pixel_crisp"] is True
    assert v_smoke["effect_type"] == "smoke_plume" and v_smoke["blend_mode"] == "alpha"
