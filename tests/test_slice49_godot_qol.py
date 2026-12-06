"""Slice 49 — Godot 4 Production QoL tests:
- Auto-generated Godot 4 `.png.import` sidecars (pixel-art nearest/lossless, normal/roughness flags, 2D 3D-detect lock)
- Trimmed MaxRects-BSSF bin-packed sprite atlases + Godot 4 `AtlasTexture.margin` & Aseprite trimmed JSON
- Live Godot 4 reload/sync manifest endpoints + `addons/game_asset_studio_sync` EditorPlugin verification
- Export validator checks for `.png.import` and `AtlasTexture.margin`
"""
from __future__ import annotations

import configparser
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio_runtime import (  # noqa: E402
    atlas_packer,
    export_formats,
    export_validator,
    material_maps,
    pack_spritesheet,
    projects,
)
from studio_mcp import server as mcp_server  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def _make_sparse_sprite_frames(n: int = 8, cell: int = 256) -> list[Image.Image]:
    """Generate `n` 256x256 RGBA frames where the visible sprite occupies a compact ~72x108 region."""
    frames: list[Image.Image] = []
    for i in range(n):
        im = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        shift_x = (i % 4) * 6 - 9
        arm_y = 128 + (i % 3) * 8
        # Compact knight torso + head + weapon inside 256x256 cell (bottom-anchored)
        d.rectangle([100 + shift_x, 118, 152 + shift_x, 220], fill=(70, 120, 210, 255))
        d.ellipse([108 + shift_x, 88, 144 + shift_x, 122], fill=(230, 195, 165, 255))
        d.rectangle([152 + shift_x, arm_y, 174 + shift_x, arm_y + 18], fill=(210, 165, 65, 255))
        frames.append(im)
    return frames


def test_trimmed_atlas_maxrects_packing_and_exact_godot_margin_roundtrip() -> None:
    frames = _make_sparse_sprite_frames(n=8, cell=256)
    atlas, info = atlas_packer.pack_trimmed_atlas(frames, padding=2, power_of_two=False)

    assert info["trimmed"] is True
    assert info["packingAlgorithm"] == "maxrects_bssf"
    assert info["vramSavingsPct"] >= 50.0, f"Expected >=50% VRAM savings, got {info['vramSavingsPct']}%"
    assert len(info["frames"]) == len(frames)

    # Verify zero overlap & in-bounds rects
    placed = []
    for fr in info["frames"]:
        rx, ry, rw, rh = fr["x"], fr["y"], fr["w"], fr["h"]
        assert rx >= 0 and ry >= 0 and rx + rw <= atlas.width and ry + rh <= atlas.height
        for ox, oy, ow, oh in placed:
            overlap = not (rx + rw <= ox or rx >= ox + ow or ry + rh <= oy or ry >= oy + oh)
            assert not overlap, f"Overlapping packed rects: {(rx, ry, rw, rh)} vs {(ox, oy, ow, oh)}"
        placed.append((rx, ry, rw, rh))

    # Bit-exact reconstruction of every original 256x256 frame using Godot 4 AtlasTexture.margin semantics
    for orig, fr in zip(frames, info["frames"]):
        rebuilt = atlas_packer.reconstruct_trimmed_frame(atlas, fr)
        assert rebuilt.size == orig.size
        assert np.array_equal(np.asarray(rebuilt), np.asarray(orig))

    # Godot 4 SpriteFrames emits margin = Rect2(mx, my, mw, mh) and filter_clip = true
    anim_json = {
        "name": "hero_walk",
        "spriteSheet": "hero_walk_sheet.png",
        "cellWidth": 256,
        "cellHeight": 256,
        "fps": 12,
        "loop": True,
        "anchor": "bottom-center",
        "frames": info["frames"],
    }
    tres, clip_name = export_formats.build_godot_spriteframes_tres(
        anim_json,
        "animations/hero_walk_sheet.png",
        "res://assets/hero",
    )
    assert clip_name == "walk"
    assert "margin = Rect2(" in tres
    assert "filter_clip = true" in tres

    # Aseprite JSON records trimmed=true and preserves full sourceSize & pivot slice bounds
    ase = export_formats.build_aseprite_json(anim_json, atlas.size)
    assert len(ase["frames"]) == len(frames)
    assert all(f["trimmed"] is True for f in ase["frames"])
    assert all(f["sourceSize"] == {"w": 256, "h": 256} for f in ase["frames"])
    assert ase["meta"]["slices"][0]["keys"][0]["bounds"] == {"x": 0, "y": 0, "w": 256, "h": 256}


def test_trimmed_atlas_power_of_two_and_empty_frame(tmp_path: Path) -> None:
    empty = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    solid = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(solid).rectangle([40, 50, 72, 98], fill=(255, 60, 60, 255))

    atlas, info = atlas_packer.pack_trimmed_atlas([empty, solid], padding=2, power_of_two=True)
    assert (atlas.width & (atlas.width - 1)) == 0
    assert (atlas.height & (atlas.height - 1)) == 0
    assert info["frames"][0]["empty"] is True
    assert np.array_equal(
        np.asarray(atlas_packer.reconstruct_trimmed_frame(atlas, info["frames"][1])),
        np.asarray(solid),
    )

    # End-to-end pack_spritesheet.pack_animation(..., trim_pack=True)
    fdir = tmp_path / "raw_frames"
    odir = tmp_path / "out_anim"
    fdir.mkdir()
    for i, fr in enumerate(_make_sparse_sprite_frames(n=4, cell=256)):
        fr.save(fdir / f"f_{i:02d}.png", "PNG")
    meta = pack_spritesheet.pack_animation(
        fdir,
        odir,
        "knight_attack",
        cell_size=256,
        cols=4,
        target_frames=4,
        cutout="none",
        trim_pack=True,
    )
    assert meta["trimmedAtlas"] is True
    assert meta["atlasPacking"]["vramSavingsPct"] > 0.0
    assert (odir / "knight_attack_sheet.png").is_file()


def test_godot_import_sidecars_and_material_bundle_validation(tmp_path: Path) -> None:
    px_imp = export_formats.build_godot_texture_import_file(
        "res://assets/knight/sprites/hero.png",
        role="sprite",
        pixel_crisp=True,
    )
    assert 'importer="texture"' in px_imp
    assert 'type="CompressedTexture2D"' in px_imp
    assert 'source_file="res://assets/knight/sprites/hero.png"' in px_imp
    assert "compress/mode=0" in px_imp
    assert "mipmaps/generate=false" in px_imp
    assert "process/fix_alpha_border=false" in px_imp
    assert "detect_3d/compress_to=0" in px_imp

    norm_imp = export_formats.build_godot_texture_import_file(
        "res://assets/mat/textures/hero_normal.png",
        role=export_formats.classify_godot_texture_role("textures/hero_normal.png"),
    )
    assert "compress/normal_map=1" in norm_imp
    assert "process/fix_alpha_border=false" in norm_imp

    rough_imp = export_formats.build_godot_texture_import_file(
        "res://assets/mat/textures/hero_roughness.png",
        role=export_formats.classify_godot_texture_role("textures/hero_roughness.png"),
    )
    assert "roughness/mode=5" in rough_imp
    assert "compress/normal_map=0" in rough_imp

    # Material bundle export emits valid .png.import for all 6 PBR textures and passes validator
    jobs_root = tmp_path / "studio_jobs"
    job_id = "20261125_010000_mat_test"
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True)
    src_png = jdir / "stone.png"
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse([8, 8, 56, 56], fill=(120, 145, 160, 255))
    im.save(src_png, "PNG")
    (jdir / "manifest.json").write_text(
        json.dumps({"defaults": {"profile": "pixel_art"}, "stills": [{"name": "stone"}]}),
        encoding="utf-8",
    )

    packs_root = tmp_path / "packs"
    res = material_maps.export_material_bundle(
        {"jobs_root": jobs_root},
        packs_root,
        target={"target_type": "job_still", "source_id": job_id, "item_id": "still:stone"},
        target_engine="godot4",
        godot_res_root="res://assets/stone_mat",
    )
    zpath = packs_root / f"{res['pack_id']}.zip"
    val = export_validator.validate_export_pack(zpath)
    assert val["valid"] is True, f"Validation failed: {val['errors']}"
    with zipfile.ZipFile(zpath, "r") as zf:
        znames = set(zf.namelist())
        assert any(n.endswith("_normal.png.import") for n in znames)
        assert any(n.endswith("_roughness.png.import") for n in znames)


def test_export_validator_catches_bad_godot_import_and_margin(tmp_path: Path) -> None:
    bad_zip = tmp_path / "bad_godot.zip"
    png_buf = io.BytesIO()
    Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(png_buf, "PNG")
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("pack_manifest.json", json.dumps({"godot_res_root": "res://assets/bad"}))
        zf.writestr("textures/foo_normal.png", png_buf.getvalue())
        # Broken normal-map sidecar (compress/normal_map=0)
        zf.writestr(
            "textures/foo_normal.png.import",
            '[remap]\nimporter="texture"\ntype="CompressedTexture2D"\n'
            '[deps]\nsource_file="res://assets/bad/textures/foo_normal.png"\n'
            "[params]\ncompress/normal_map=0\ndetect_3d/compress_to=0\n",
        )
        # Orphaned sidecar
        zf.writestr(
            "textures/ghost.png.import",
            '[remap]\nimporter="texture"\n[deps]\nsource_file="res://assets/bad/textures/ghost.png"\n[params]\n',
        )
        # Invalid AtlasTexture margin (mw < mx)
        zf.writestr(
            "godot/bad.tres",
            '[gd_resource type="SpriteFrames" load_steps=3 format=3]\n'
            '[ext_resource type="Texture2D" path="res://assets/bad/textures/foo_normal.png" id="1"]\n'
            '[sub_resource type="AtlasTexture" id="a0"]\n'
            'atlas = ExtResource("1")\n'
            "region = Rect2(0, 0, 32, 32)\n"
            "margin = Rect2(20, 0, 10, 0)\n"
            "[resource]\nanimations = []\n",
        )

    res = export_validator.validate_export_pack(bad_zip)
    assert res["valid"] is False
    joined = "\n".join(res["errors"])
    assert "compress/normal_map=1" in joined
    assert "orphaned Godot .import" in joined
    assert "AtlasTexture margin" in joined


@pytest.mark.asyncio
async def test_server_trimmed_export_and_godot_live_sync_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs_root = tmp_path / "studio_jobs"
    packs_root = tmp_path / "packs"
    projects_root = tmp_path / "projects"
    jobs_root.mkdir()
    packs_root.mkdir()
    projects_root.mkdir()

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", projects_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")

    # Seed a pixel-art job with 1 still + 1 uniform 4-frame animation sheet
    job_id = "20261125_010000_pixel_knight"
    jdir = jobs_root / job_id
    jdir.mkdir()
    (jdir / "manifest.json").write_text(
        json.dumps({
            "defaults": {"profile": "pixel_art_32"},
            "stills": [{"name": "knight_idle", "prompt": "pixel knight"}],
            "animations": [{"name": "knight_walk", "prompt": "pixel knight walking"}],
        }),
        encoding="utf-8",
    )
    hero_still = _make_sparse_sprite_frames(n=1, cell=256)[0]
    hero_still.save(jdir / "knight_idle_concept_nvfp4_s1_pixel32_00001.png", "PNG")

    frames = _make_sparse_sprite_frames(n=4, cell=256)
    frames[0].convert("P", palette=Image.Palette.ADAPTIVE).save(
        jdir / "knight_walk_preview.gif",
        save_all=True,
        append_images=[f.convert("P", palette=Image.Palette.ADAPTIVE) for f in frames[1:]],
        duration=83,
        loop=0,
    )
    sheet = Image.new("RGBA", (1024, 256), (0, 0, 0, 0))
    for i, fr in enumerate(frames):
        sheet.paste(fr, (i * 256, 0))
    sheet.save(jdir / "knight_walk_sheet.png", "PNG")
    (jdir / "knight_walk_animation.json").write_text(
        json.dumps({
            "formatVersion": 1,
            "name": "knight_walk",
            "spriteSheet": "knight_walk_sheet.png",
            "cellWidth": 256,
            "cellHeight": 256,
            "columns": 4,
            "rows": 1,
            "frameCount": 4,
            "fps": 12,
            "loop": True,
            "anchor": "bottom-center",
            "frames": [{"index": i, "x": i * 256, "y": 0, "w": 256, "h": 256} for i in range(4)],
        }),
        encoding="utf-8",
    )

    proj = projects.create_project(
        projects_root,
        name="Pixel RPG",
        linked_jobs=[job_id],
    )

    app = ui_server.build_app(ui_server.StudioState())
    async with TestClient(TestServer(app)) as client:
        # 1. Export pack with trimAtlas=True (pixel_crisp auto-detected from pixel_art_32 profile!)
        resp = await client.post(
            "/api/export_pack",
            json={
                "jobId": job_id,
                "packName": "knight_trimmed",
                "includeGodot": True,
                "includeAseprite": True,
                "godotResRoot": "res://assets/knight",
                "trimAtlas": True,
            },
        )
        assert resp.status == 200, await resp.text()
        data = await resp.json()
        assert data["ok"] is True
        assert data["pixel_crisp"] is True
        assert data["trimmed_atlas"] is True
        pack_id = data["pack_id"]
        assert any(f.endswith(".png.import") for f in data["godot_files"])

        # Validate generated ZIP cleanly
        zpath = packs_root / f"{pack_id}.zip"
        val = export_validator.validate_export_pack(zpath)
        assert val["valid"] is True, f"Trimmed Godot pack failed validation: {val['errors']}"

        with zipfile.ZipFile(zpath, "r") as zf:
            scene_txt = zf.read("godot/scenes/knight_walk.tscn").decode("utf-8")
            assert "texture_filter = 1" in scene_txt
            tres_txt = zf.read("godot/animations/knight_walk_frames.tres").decode("utf-8")
            assert "margin = Rect2(" in tres_txt
            assert "filter_clip = true" in tres_txt
            imp_txt = zf.read("animations/knight_walk_sheet.png.import").decode("utf-8")
            assert "compress/mode=0" in imp_txt
            assert "process/fix_alpha_border=false" in imp_txt

        # 2. Pack Godot live-sync manifest + SHA-256 verified file download
        mresp = await client.get(f"/api/packs/{pack_id}/godot_sync_manifest")
        assert mresp.status == 200
        mdata = await mresp.json()
        assert mdata["ok"] is True
        assert mdata["godot_res_root"] == "res://assets/knight"
        assert mdata["file_count"] >= 6
        sheet_entry = next(f for f in mdata["files"] if f["rel_path"] == "animations/knight_walk_sheet.png")
        fresp = await client.get(sheet_entry["url"])
        assert fresp.status == 200
        raw_bytes = await fresp.read()
        assert hashlib.sha256(raw_bytes).hexdigest() == sheet_entry["sha256"]

        # Security: block path traversal & disallowed extension on sync file endpoint
        bad_trav = await client.get(f"/api/packs/{pack_id}/files/../../secret.txt")
        assert bad_trav.status in (400, 403, 404)

        # 3. Project Godot live-sync manifest merges linked packs cleanly
        pmresp = await client.get(f"/api/projects/{proj['id']}/godot_sync_manifest")
        assert pmresp.status == 200
        pmdata = await pmresp.json()
        assert pmdata["ok"] is True
        assert pmdata["project_id"] == proj["id"]
        assert any(p["pack_id"] == pack_id for p in pmdata["packs_included"])
        assert any(f["res_path"] == "res://assets/knight/animations/knight_walk_sheet.png.import" for f in pmdata["files"])

        # 4. Godot 4 EditorPlugin ZIP download endpoint
        zresp = await client.get("/api/integrations/godot4_plugin.zip")
        assert zresp.status == 200
        zbytes = await zresp.read()
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as pzf:
            pnames = set(pzf.namelist())
            assert "addons/game_asset_studio_sync/plugin.cfg" in pnames
            assert "addons/game_asset_studio_sync/plugin.gd" in pnames
            assert "addons/game_asset_studio_sync/studio_sync_dock.gd" in pnames


def test_godot4_sync_plugin_structure_and_mcp_schemas() -> None:
    plugin_dir = ROOT / "integrations" / "godot4" / "addons" / "game_asset_studio_sync"
    cfg_path = plugin_dir / "plugin.cfg"
    plugin_gd = plugin_dir / "plugin.gd"
    dock_gd = plugin_dir / "studio_sync_dock.gd"
    assert cfg_path.is_file() and plugin_gd.is_file() and dock_gd.is_file()

    cp = configparser.ConfigParser()
    cp.read(cfg_path, encoding="utf-8")
    assert cp.has_section("plugin")
    assert cp.get("plugin", "script").strip('"') == "plugin.gd"

    pg_txt = plugin_gd.read_text(encoding="utf-8")
    assert "@tool" in pg_txt and "extends EditorPlugin" in pg_txt
    assert "add_control_to_dock" in pg_txt and "remove_control_from_docks" in pg_txt

    dk_txt = dock_gd.read_text(encoding="utf-8")
    assert "@tool" in dk_txt and "extends VBoxContainer" in dk_txt
    assert "FileAccess.get_sha256" in dk_txt
    assert "get_resource_filesystem()" in dk_txt
    assert "_merge_import_preserving_uid" in dk_txt
    assert dk_txt.count("(") == dk_txt.count(")")
    assert dk_txt.count("[") == dk_txt.count("]")

    # MCP export schemas expose trim_atlas, power_of_two, and pixel_crisp
    tools_by_name = {t["name"]: t for t in mcp_server.TOOLS}
    for tname in ("export_pack", "export_character_pack"):
        props = tools_by_name[tname]["inputSchema"]["properties"]
        assert "trim_atlas" in props
        assert "power_of_two" in props
        assert "pixel_crisp" in props
