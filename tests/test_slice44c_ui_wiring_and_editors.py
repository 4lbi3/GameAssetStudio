"""Slice 44C verification: End-to-end wiring of Web UI stages, editors, and Workbench integrity."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import time
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

from studio_runtime import (
    ai_inpaint,
    animation_rig,
    export_validator,
    material_maps,
    modular_character,
    modular_character_exporters,
    pixel_editor,
    projects,
    refinement,
    scene_assembler,
    ui_kit,
    ui_layout_builder,
    ui_layout_exporters,
    version_history,
    world_kit,
    world_kit_exporters,
)
from studio_ui import server as ui_server

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_PRESETS_DIR = REPO_ROOT / "ui_presets"
STAGED_ROOT_SUB = "staged_inpaint"


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    r = {
        "jobs_root": tmp_path / "jobs",
        "worlds_root": tmp_path / "worlds",
        "vfx_root": tmp_path / "vfx",
        "ui_kits_root": tmp_path / "ui_kits",
        "dir_kits_root": tmp_path / "dir_kits",
        "mod_root": tmp_path / "mod_chars",
        "rigs_root": tmp_path / "rigs",
        "scenes_root": tmp_path / "scenes",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "projects_root": tmp_path / "projects",
        "chars_root": tmp_path / "characters",
        "packs_root": tmp_path / "packs",
        "staged_root": tmp_path / STAGED_ROOT_SUB,
    }
    for p in r.values():
        p.mkdir(parents=True, exist_ok=True)
    return r


def _png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_hero_160() -> Image.Image:
    im = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((66, 18, 94, 46), fill=(220, 180, 140, 255))
    d.rectangle((66, 44, 94, 96), fill=(70, 110, 170, 255))
    d.rectangle((66, 94, 77, 144), fill=(60, 50, 45, 255))
    d.rectangle((82, 94, 94, 144), fill=(70, 60, 55, 255))
    d.rectangle((94, 52, 134, 62), fill=(210, 215, 225, 255))
    return im


def test_scene_typed_entities_split_and_multi_engine_export(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Ruins World",
        primary_terrain_prompt="mossy bricks",
        secondary_terrain_prompt="dirt floor",
        props=[{"id": "prop_chest_art", "name": "Prop Urn", "shape": "barrel", "prompt": "stone urn"}],
        generate_gpu=False,
    )

    # 1. Mixed legacy `props` (world prop + Slice 42 ent_* entity) no longer throws HTTP 400 ValueError
    sc = scene_assembler.create_scene(
        r["scenes_root"],
        r["worlds_root"],
        r["vfx_root"],
        r["ui_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Entity Ruin",
        world_kit_id=wk["id"],
        perspective="top_down",
        props=[
            {"id": "prop_chest_art", "tile_x": 3, "tile_y": 3, "solid": True},
            {"id": "ent_170001", "name": "Loot Chest", "entity_type": "loot_chest", "tile_x": 5, "tile_y": 4, "solid": True, "hp": 25, "loot": "gold_50", "trigger_event": "open_chest"},
        ],
        entities=[
            {"id": "ent_slime_1", "name": "Slime", "entity_type": "enemy", "tile_x": 6, "tile_y": 4, "solid": False, "hp": 40, "loot": "slime_gel", "trigger_event": "aggro"},
        ],
        dir_kits_root=r["dir_kits_root"],
    )
    assert len(sc["props"]) == 1 and sc["props"][0]["id"] == "prop_chest_art"
    assert len(sc["entities"]) == 2
    ent_by_id = {e["id"]: e for e in sc["entities"]}
    assert ent_by_id["ent_170001"]["loot"] == "gold_50" and ent_by_id["ent_170001"]["hp"] == 25
    assert ent_by_id["ent_slime_1"]["entity_type"] == "enemy" and ent_by_id["ent_slime_1"]["trigger_event"] == "aggro"

    # Truly unknown non-entity bare prop IDs still raise ValueError
    with pytest.raises(ValueError, match="Unknown world prop"):
        scene_assembler.update_scene(
            r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"],
            sc["id"], {"props": [{"id": "bogus_missing_prop", "tile_x": 1, "tile_y": 1}]}, dir_kits_root=r["dir_kits_root"],
        )

    # 2. Godot 4 exports PLACED_ENTITIES + _spawn_entities metadata & groups
    gd_res = scene_assembler.export_scene_pack(
        r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"],
        r["packs_root"], sc["id"], target_engine="godot4", dir_kits_root=r["dir_kits_root"],
    )
    gd_zip = r["packs_root"] / f"{gd_res['pack_id']}.zip"
    assert export_validator.validate_export_pack(gd_zip)["valid"] is True
    with zipfile.ZipFile(gd_zip, "r") as zf:
        sc_gd = zf.read("scenes/playable_scene.gd").decode("utf-8")
        assert "PLACED_ENTITIES" in sc_gd and "func _spawn_entities()" in sc_gd
        assert '"loot": "gold_50"' in sc_gd and 'set_meta("entity_type", etype)' in sc_gd

    # 3. Tiled & LDtk carry typed entity properties; Unity keeps single .cs importer + entities array
    t_res = scene_assembler.export_scene_pack(
        r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"],
        r["packs_root"], sc["id"], target_engine="tiled", dir_kits_root=r["dir_kits_root"],
    )
    with zipfile.ZipFile(r["packs_root"] / f"{t_res['pack_id']}.zip", "r") as zf:
        tmx = zf.read(next(n for n in zf.namelist() if n.endswith(".tmx"))).decode("utf-8")
        assert 'name="loot" value="gold_50"' in tmx and 'name="trigger_event" value="aggro"' in tmx

    l_res = scene_assembler.export_scene_pack(
        r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"],
        r["packs_root"], sc["id"], target_engine="ldtk", dir_kits_root=r["dir_kits_root"],
    )
    with zipfile.ZipFile(r["packs_root"] / f"{l_res['pack_id']}.zip", "r") as zf:
        ldtk = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith(".ldtk"))))
        einsts = ldtk["levels"][0]["layerInstances"][0]["entityInstances"]
        assert any(e["__identifier"] == "loot_chest" for e in einsts)

    u_res = scene_assembler.export_scene_pack(
        r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"],
        r["packs_root"], sc["id"], target_engine="unity", dir_kits_root=r["dir_kits_root"],
    )
    with zipfile.ZipFile(r["packs_root"] / f"{u_res['pack_id']}.zip", "r") as zf:
        cs_files = [n for n in zf.namelist() if n.endswith(".cs")]
        assert len(cs_files) == 1
        cs_txt = zf.read(cs_files[0]).decode("utf-8")
        assert "class EntityCfg" in cs_txt and "Entities" in cs_txt
        um = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("scene_unity_manifest.json"))))
        um_by_id = {e["id"]: e for e in um["entities"]}
        assert len(um_by_id) == 2 and um_by_id["ent_170001"]["loot"] == "gold_50" and um_by_id["ent_slime_1"]["loot"] == "slime_gel"


@pytest.mark.asyncio
async def test_server_http_routes_anim_meta_sort_parallax_dopesheet_entities(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = _make_roots(tmp_path)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", r["worlds_root"])
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", r["vfx_root"])
    monkeypatch.setattr(ui_server, "UI_KITS_ROOT", r["ui_kits_root"])
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", r["dir_kits_root"])
    monkeypatch.setattr(ui_server, "MODULAR_CHARS_ROOT", r["mod_root"])
    monkeypatch.setattr(ui_server, "ANIMATION_RIGS_ROOT", r["rigs_root"])
    monkeypatch.setattr(ui_server, "SCENES_ROOT", r["scenes_root"])
    monkeypatch.setattr(ui_server, "UI_LAYOUTS_ROOT", r["ui_layouts_root"])
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    monkeypatch.setattr(ui_server, "PACKS_ROOT", r["packs_root"])

    # 1. Create two jobs in a project -> older sprite vs newer sprite + animation metadata
    proj = projects.create_project(r["projects_root"], name="Sort Proj", project_id="sort_proj")
    old_jdir = r["jobs_root"] / "job_old"
    new_jdir = r["jobs_root"] / "job_new"
    old_jdir.mkdir(parents=True)
    new_jdir.mkdir(parents=True)
    old_p = old_jdir / "old_hero_fast_nvfp4_s1_rgba_512.png"
    new_p = new_jdir / "new_hero_fast_nvfp4_s2_rgba_512.png"
    Image.new("RGBA", (64, 64), (100, 120, 140, 255)).save(old_p)
    Image.new("RGBA", (64, 64), (200, 80, 80, 255)).save(new_p)
    t_old = time.time() - 120.0
    os.utime(old_p, (t_old, t_old))
    # Animation files in job_new
    sheet_p = new_jdir / "walk_sheet.png"
    Image.new("RGBA", (256, 128), (120, 180, 220, 255)).save(sheet_p)
    Image.new("RGBA", (64, 64), (120, 180, 220, 255)).save(new_jdir / "walk_preview.gif", save_all=True)
    (new_jdir / "walk_animation.json").write_text(json.dumps({
        "frameCount": 6, "columns": 4, "rows": 2, "fps": 14, "cellWidth": 64, "cellHeight": 64,
    }), encoding="utf-8")

    projects.attach_job_to_project(r["projects_root"], proj["id"], "job_old")
    projects.attach_job_to_project(r["projects_root"], proj["id"], "job_new")

    scan_anim = ui_server._scan_job_assets_sync("job_new")
    anim_item = next(a for a in scan_anim["assets"] if a["kind"] == "animation")
    assert anim_item["frames"] == 6 and anim_item["cols"] == 4 and anim_item["rows"] == 2 and anim_item["fps"] == 14
    assert anim_item["sheet_url"] and "?v=" in anim_item["sheet_url"]

    proj_assets = ui_server._list_project_assets_sync(proj["id"], kind="still")
    assert [a["name"] for a in proj_assets["assets"]][:2] == ["new_hero", "old_hero"]

    # 2. HTTP routes: parallax PATCH, modular dopesheet PATCH, scene entities PATCH
    wk = world_kit.create_world_kit(
        r["worlds_root"], name="Parallax World", primary_terrain_prompt="grass", secondary_terrain_prompt="soil", generate_gpu=False
    )
    ch = modular_character.import_sprite_as_heuristic_layers(
        r["mod_root"], r["rigs_root"], char_name="Dope Hero", sprite_im=_draw_hero_160(), rig_id="humanoid_standard"
    )
    sc = scene_assembler.create_scene(
        r["scenes_root"], r["worlds_root"], r["vfx_root"], r["ui_kits_root"], r["jobs_root"], r["chars_root"],
        name="HTTP Scene", world_kit_id=wk["id"], dir_kits_root=r["dir_kits_root"],
    )

    state = ui_server.StudioState()
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        r_par = await client.patch(f"/api/world_kits/{wk['id']}/parallax", json={
            "parallaxPlanes": [
                {"id": "sky", "label": "Sky", "mul": 0.15, "visible": True, "srcUrl": "/x/bd.png", "compId": "backdrop_parallax"},
                {"id": "far", "label": "Far", "mul": 0.45, "visible": True, "srcUrl": "/x/tile.png", "compId": "tile_primary"},
            ],
        })
        assert r_par.status == 200
        d_par = await r_par.json()
        assert len(d_par["world_kit"]["parallax_planes"]) == 2
        assert d_par["world_kit"]["parallax_planes"][0]["compId"] == "backdrop_parallax"

        r_ds = await client.patch(f"/api/modular_characters/{ch['id']}", json={
            "dopesheetOverrides": {
                "bone_rot": {"head": 14.0},
                "clips": {
                    "walk": {
                        "frameCount": 16,
                        "easing": "linear",
                        "keyframes": {"front_arm": {"0": {"dx": 0.04, "dy": -0.02, "rot": 22.0, "scale": 1.1}}},
                        "events": {"4": "footstep"},
                    },
                },
            },
        })
        assert r_ds.status == 200
        d_ds = await r_ds.json()
        assert d_ds["modular_character"]["dopesheet_overrides"]["clips"]["walk"]["events"]["4"] == "footstep"

        r_sc = await client.patch(f"/api/scenes/{sc['id']}", json={
            "props": [{"id": "ent_inline_portal", "name": "Portal", "entity_type": "portal", "tile_x": 4, "tile_y": 4, "solid": False, "hp": 0, "loot": "", "trigger_event": "warp"}],
        })
        assert r_sc.status == 200
        d_sc = await r_sc.json()
        assert len(d_sc["scene"]["entities"]) == 1 and d_sc["scene"]["entities"][0]["trigger_event"] == "warp"


def test_world_parallax_godot_and_modular_dopesheet_render_export(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Layers World",
        primary_terrain_prompt="stone",
        secondary_terrain_prompt="moss",
        backdrop_prompt="misty mountain sky",
        generate_gpu=False,
    )
    world_kit.update_world_kit_parallax(r["worlds_root"], wk["id"], [
        {"id": "sky", "label": "Sky", "mul": 0.12, "visible": True, "compId": "backdrop_parallax"},
        {"id": "far", "label": "Far", "mul": 0.35, "visible": True, "compId": "tile_primary"},
    ])
    w_res = world_kit_exporters.export_world_kit_pack(r["worlds_root"], r["packs_root"], wk["id"], target_engine="godot4")
    with zipfile.ZipFile(r["packs_root"] / f"{w_res['pack_id']}.zip", "r") as zf:
        tscn = zf.read("scenes/world_demo.tscn").decode("utf-8")
        assert 'name="Parallax_Sky" type="Parallax2D"' in tscn
        assert "scroll_scale = Vector2(0.12, 0.15)" in tscn
        assert 'name="Parallax_Far" type="Parallax2D"' in tscn

    hero = _draw_hero_160()
    ch = modular_character.import_sprite_as_heuristic_layers(
        r["mod_root"], r["rigs_root"], char_name="Dopesheet Paladin", sprite_im=hero, rig_id="humanoid_standard"
    )
    cdir = modular_character.safe_mod_char_dir(r["mod_root"], ch["id"])
    rig = animation_rig.BUILTIN_RIGS["humanoid_standard"]
    base_fr = np.asarray(modular_character.render_modular_frame(cdir, ch, rig, action="walk", t=0.0, direction="e"))
    updated = modular_character.update_modular_character(
        r["mod_root"],
        char_id=ch["id"],
        dopesheet_overrides={
            "bone_rot": {"head": 25.0},
            "clips": {
                "walk": {
                    "frameCount": 16,
                    "easing": "linear",
                    "keyframes": {"front_arm": {"0": {"dx": 0.08, "dy": -0.05, "rot": 35.0, "scale": 1.15}}},
                    "events": {"4": "footstep"},
                }
            },
        },
        rigs_root=r["rigs_root"],
    )
    ovr_fr = np.asarray(modular_character.render_modular_frame(cdir, updated, rig, action="walk", t=0.0, direction="e"))
    assert float(np.abs(ovr_fr.astype(np.float32) - base_fr.astype(np.float32)).mean()) > 0.5

    m_res = modular_character_exporters.export_modular_character_pack(
        r["mod_root"], r["rigs_root"], r["packs_root"], ch["id"], target_engine="godot4"
    )
    with zipfile.ZipFile(r["packs_root"] / f"{m_res['pack_id']}.zip", "r") as zf:
        skel = json.loads(zf.read("rig_skeleton.json"))
        assert skel["dopesheet_overrides"]["clips"]["walk"]["events"]["4"] == "footstep"
        lib = zf.read("resources/rig_animations.tres").decode("utf-8")
        gd = zf.read("scenes/modular_rig.gd").decode("utf-8")
        assert '_on_dopesheet_event' in lib and 'footstep' in lib
        assert 'func _on_dopesheet_event' in gd


def test_workbench_double_refine_reset_material_invalidation_non_destructive_revert_and_aspect(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    jdir = r["jobs_root"] / "job_wb44c"
    jdir.mkdir(parents=True)
    # 192x64 non-square sprite to also test _apply_pixel_quantize aspect preservation
    wide_im = Image.new("RGBA", (192, 64), (0, 0, 0, 0))
    ImageDraw.Draw(wide_im).rectangle((16, 8, 176, 56), fill=(180, 120, 70, 255))
    img_p = jdir / "sword_banner_fast_nvfp4_s1_rgba_512.png"
    wide_im.save(img_p)
    orig_bytes = img_p.read_bytes()
    target = {"target_type": "job_still", "source_id": "job_wb44c", "item_id": "still:sword_banner"}

    # Aspect ratio preserved in _apply_pixel_quantize
    q_arr = refinement._apply_pixel_quantize(np.asarray(wide_im), grid=32, palette_colors=0)
    assert q_arr.shape == (64, 192, 4)
    # Uniform square distortion would differ from preserving exact wide 192x64 silhouette
    assert int((q_arr[8:56, 16:176, 3] > 200).sum()) > 6000

    # Generate material sidecars, refine brightness=1.5 -> verify backup exists
    mat = material_maps.generate_material_maps(r, target)
    mat_dir = Path(r["jobs_root"] / "job_wb44c" / "_materials" / refinement._backup_key("job_still", "still:sword_banner"))
    assert mat_dir.is_dir() and (mat_dir / mat["files"]["normal"]).is_file()

    ref = refinement.apply_target(r, target, {"brightness": 1.5, "pivot_x": 0.42, "pivot_y": 0.91})
    assert ref["can_revert"] is True and ref["saved_ops"]["brightness"] == 1.5

    # Stage & apply offline AI inpaint -> must reset brightness to 1.0 (avoiding double 1.5*1.5), keep pivot, and invalidate materials!
    mask_im = Image.new("RGBA", (192, 64), (0, 0, 0, 0))
    ImageDraw.Draw(mask_im).rectangle((60, 16, 120, 48), fill=(255, 255, 255, 255))
    st = ai_inpaint.stage_ai_edit(
        r, r["staged_root"], target, prompt="blue gem", mask_png_b64=_png_b64(mask_im), simulate_offline=True
    )
    app_inp = ai_inpaint.apply_staged_edit(r, r["staged_root"], st["edit_id"])
    assert app_inp["saved_ops"]["brightness"] == 1.0
    assert app_inp["saved_ops"]["pivot_x"] == pytest.approx(0.42, abs=1e-3)
    assert app_inp["saved_ops"]["pivot_y"] == pytest.approx(0.91, abs=1e-3)
    assert not mat_dir.exists()

    # Re-generate materials -> pixel_editor must reset visual ops + invalidate materials
    material_maps.generate_material_maps(r, target)
    assert mat_dir.is_dir()
    refinement.apply_target(r, target, {"brightness": 1.3, "pivot_x": 0.42, "pivot_y": 0.91})
    px_res = pixel_editor.apply_pixel_edit_to_target(
        r, target, {"ops": {"strokes": [{"points": [[80, 30], [90, 30]], "color": "#FF4422", "size": 2}]}}
    )
    assert px_res["saved_ops"]["brightness"] == 1.0
    assert px_res["saved_ops"]["pivot_x"] == pytest.approx(0.42, abs=1e-3)
    assert not mat_dir.exists()

    # Revert -> can_revert is False (legacy invariant) BUT _originals backup stays on disk;
    # restoring an earlier version via version_history invalidates materials & restores can_revert=True pointing at TRUE original!
    rev = refinement.revert_target(r, target)
    assert rev["reverted"] is True and rev["can_revert"] is False
    assert (jdir / "_originals" / refinement._backup_key("job_still", "still:sword_banner") / img_p.name).is_file()
    assert img_p.read_bytes() == orig_bytes

    material_maps.generate_material_maps(r, target)
    assert mat_dir.is_dir()
    hist = version_history.list_versions(r, target)
    px_ver_idx = next(i for i, v in enumerate(hist["versions"]) if v.get("action") == "pixel_edit")
    ctx = refinement._resolve_target_context(r, target)
    restored = version_history.restore_version_index(r, ctx, px_ver_idx)
    assert restored["can_revert"] is True
    assert not mat_dir.exists()
    # Second revert still returns exact original bytes!
    rev2 = refinement.revert_target(r, target)
    assert rev2["reverted"] is True and img_p.read_bytes() == orig_bytes


def test_ui_layout_parent_relative_export_parity(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    uk = ui_kit.create_ui_kit(
        r["ui_kits_root"], presets_dir=UI_PRESETS_DIR, name="Parity HUD", description="clean dark hud", generate_icons=False
    )
    layout = ui_layout_builder.create_ui_layout(
        r["ui_layouts_root"],
        ui_kits_root=r["ui_kits_root"],
        name="Parent Relative",
        ui_kit_id=uk["id"],
        elements=[
            {"id": "par_panel", "type": "panel", "anchor": "top_left", "x": 96, "y": 80, "width": 400, "height": 320, "component_id": "panel_window"},
            {"id": "child_btn", "type": "button", "parent_id": "par_panel", "anchor": "top_left", "x": 32, "y": 32, "width": 160, "height": 48, "component_id": "button_normal", "text": "Go"},
        ],
    )
    by_id = {e["id"]: e for e in layout["elements"]}
    rx, ry, rw, rh = ui_layout_builder.compute_responsive_rect(by_id["child_btn"], 1280, 720, 1280, 720, elements_by_id=by_id)
    assert (rx, ry, rw, rh) == (128, 112, 160, 48)

    gd_res = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="godot4"
    )
    with zipfile.ZipFile(r["packs_root"] / f"{gd_res['pack_id']}.zip", "r") as zf:
        tscn = zf.read(next(n for n in zf.namelist() if n.endswith(".tscn"))).decode("utf-8")
        # Child offset inside ParPanel must be +32, +32 (NOT 32 - 96 = -64)
        child_seg = tscn.split('[node name="ChildBtn"')[1].split("\n\n")[0]
        assert "offset_left = 32.0" in child_seg and "offset_top = 32.0" in child_seg

    un_res = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="unity"
    )
    with zipfile.ZipFile(r["packs_root"] / f"{un_res['pack_id']}.zip", "r") as zf:
        doc = json.loads(zf.read("unity/ui_layout_unity.json"))
        cb = next(e for e in doc["elements"] if e["id"] == "child_btn")
        # Parent width=400, height=320; child at rel=(32,32) size=(160,48) -> cx=112 -> anchoredPosition.x=+112, y=320-56=264 relative to top-left 320 -> -56
        assert cb["rectTransform"]["anchoredPosition"] == [112.0, -56.0]


def test_frontend_slice44c_wiring_contracts() -> None:
    wb_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_workbench.js").read_text(encoding="utf-8")
    stages_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_canvas_stages.js").read_text(encoding="utf-8")
    studios_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_studios.js").read_text(encoding="utf-8")
    pro_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_pro_editors.js").read_text(encoding="utf-8")
    core_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_core.js").read_text(encoding="utf-8")
    idx_html = (REPO_ROOT / "studio_ui" / "index.html").read_text(encoding="utf-8")

    # Workbench: Blank Save payload + applyAllFrames + Button Space exclude + Movable Marquee + pxDraftDirty auto-commit
    assert "imageB64: srcCv.toDataURL(\"image/png\")" in wb_js and "assetName: name" in wb_js
    assert "imageDataUrl:" not in wb_js
    assert "wbPxAllFramesChk" in wb_js
    assert "INPUT|TEXTAREA|SELECT|BUTTON" in wb_js
    assert "pxMarqueeFloat" in wb_js

    # Canvas Stages: Animations sheet_url, Mannequin auto-check, Layers pxDraftDirty, Parallax worldKits + save
    assert "a.sheet_url || a.preview_url" in stages_js
    assert "kitUseMannequinChk" in stages_js
    assert "wbState.pxDraftDirty = true;" in stages_js
    assert "/parallax" in stages_js and "getSelectedWorldKit" in stages_js
    assert "for=\"envParScrub\"" in idx_html

    # Studios & Pro Editors: Dir Refine clip_name, Scene cellFromEvent unprojection & entities save, Mod unified rig & dopesheet, UIL reparent + name/uiKitId
    assert "clip ? clip.clip_name" in studios_js and "clip.id" not in studios_js.split("dirRefineWbBtn")[1].split("});")[0]
    assert "spState.panX" in studios_js and "entities: sc.entities || []" in studios_js
    assert "uiKitId: nextKitId" in studios_js
    assert "const _modCanvasEl = document.getElementById(\"modStageCanvas\");" not in studios_js
    assert "dopesheetOverrides" in pro_js and "back_arm" in pro_js and "bones.slice(0, 7)" not in pro_js
    assert "window._scProState = scPro;" in pro_js and "playCollected" in pro_js
    assert "uikLiveBgCol: \"uikColBg\"" in core_js
