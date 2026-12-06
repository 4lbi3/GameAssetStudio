"""Unit & exporter tests for Slice 14 (Visual UI Layout Builder) and Slice 15 (2D Material Maps & Lighting)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from studio_runtime import (
    material_maps,
    projects,
    ui_kit,
    ui_layout_builder,
    ui_layout_exporters,
)


def _roots(tmp_path: Path) -> dict[str, Path]:
    r = {
        "jobs_root": tmp_path / "studio_jobs",
        "worlds_root": tmp_path / "world_kits",
        "vfx_root": tmp_path / "vfx_kits",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "dir_kits_root": tmp_path / "directional_characters",
        "projects_root": tmp_path / "projects",
        "packs_root": tmp_path / "packs",
    }
    for p in r.values():
        p.mkdir(parents=True, exist_ok=True)
    return r


def test_ui_layout_crud_templates_snapping_responsive_anchors_and_qa(tmp_path: Path) -> None:
    r = _roots(tmp_path)
    kit = ui_kit.create_ui_kit(
        r["ui_kits_root"],
        presets_dir=Path(__file__).resolve().parent.parent / "profiles" / "ui_presets",
        name="Test Fantasy HUD",
        kit_id="test_hud_kit",
        generate_icons=False,
        default_layout="hud",
    )
    proj = projects.create_project(r["projects_root"], name="Slice14 Proj", project_id="s14_proj")

    # 1. Create HUD template layout bound to UI kit & check responsive QA across 3 viewports
    hud = ui_layout_builder.create_ui_layout(
        r["ui_layouts_root"],
        ui_kits_root=r["ui_kits_root"],
        name="Hero HUD",
        layout_id="hero_hud",
        ui_kit_id=kit["id"],
        project_id=proj["id"],
        template="hud",
        canvas_width=1280,
        canvas_height=720,
        grid_size=16,
        snap_to_grid=True,
    )
    assert hud["id"] == "hero_hud"
    assert hud["qa"]["score"] == 100
    assert hud["qa"]["grade"] == "A"
    assert all(vc["ok"] for vc in hud["qa"]["viewport_checks"])
    assert (r["ui_layouts_root"] / "hero_hud" / "preview.png").is_file()

    # Check other templates pass cleanly across (1280x720, 1920x1080, 800x600)
    for tpl in ("inventory", "dialogue", "main_menu"):
        tlay = ui_layout_builder.create_ui_layout(
            r["ui_layouts_root"],
            ui_kits_root=r["ui_kits_root"],
            name=f"Tpl {tpl}",
            ui_kit_id=kit["id"],
            template=tpl,
        )
        assert tlay["qa"]["score"] == 100, f"{tpl} failed QA: {tlay['qa']}"

    # 2. Verify anchor projection math across resize (top_right stays pinned 24px from right!)
    banner = next(e for e in hud["elements"] if e["id"] == "currency_banner")
    rx_1920, ry_1920, rw_1920, _ = ui_layout_builder.compute_responsive_rect(banner, 1280, 720, 1920, 1080)
    assert rx_1920 + rw_1920 == 1920 - 24
    assert ry_1920 == 24

    full_el = {"anchor": "full_rect", "x": 20, "y": 20, "width": 1240, "height": 680}
    fx, fy, fw, fh = ui_layout_builder.compute_responsive_rect(full_el, 1280, 720, 1920, 1080)
    assert (fx, fy, fw, fh) == (20, 20, 1880, 1040)

    # 3. Verify grid snapping & QA flagging missing component / interactive overlap / clipping
    updated = ui_layout_builder.update_ui_layout(
        r["ui_layouts_root"],
        "hero_hud",
        ui_kits_root=r["ui_kits_root"],
        snap_to_grid=True,
        grid_size=16,
        elements=[
            {
                "id": "btn_a", "type": "button", "component_id": "button_normal",
                "anchor": "top_left", "x": 19, "y": 31, "width": 125, "height": 45, "text": "Play",
            },
            {
                "id": "btn_b", "type": "button", "component_id": "nonexistent_tex",
                "anchor": "top_left", "x": 30, "y": 35, "width": 128, "height": 48, "text": "Overlap",
            },
        ],
    )
    btn_a = updated["elements"][0]
    assert (btn_a["x"], btn_a["y"], btn_a["width"], btn_a["height"]) == (16, 32, 128, 48)
    assert updated["qa"]["score"] < 90
    assert any("missing_kit_components" in f for f in updated["qa"]["flags"])
    assert any("interactive_overlap" in f for f in updated["qa"]["flags"])

    # 4. Preview rendering on arbitrary viewport + grid & anchor overlay + project linking + delete
    prev_800 = ui_layout_builder.render_ui_layout_preview(
        r["ui_layouts_root"], r["ui_kits_root"], "hero_hud",
        viewport_width=800, viewport_height=600, show_grid=True, show_anchors=True,
    )
    assert prev_800.size == (800, 600)
    proj_up = projects.attach_ui_layout_to_project(r["projects_root"], proj["id"], "hero_hud")
    assert proj_up["ui_layout_count"] == 1
    assert ui_layout_builder.delete_ui_layout(r["ui_layouts_root"], "hero_hud") is True
    assert ui_layout_builder.get_ui_layout(r["ui_layouts_root"], "hero_hud") is None


def test_ui_layout_exporters_godot4_unity_and_generic(tmp_path: Path) -> None:
    r = _roots(tmp_path)
    kit = ui_kit.create_ui_kit(
        r["ui_kits_root"],
        presets_dir=Path(__file__).resolve().parent.parent / "profiles" / "ui_presets",
        name="Export Kit",
        kit_id="exp_ui_kit",
        generate_icons=False,
        default_layout="inventory",
    )
    layout = ui_layout_builder.create_ui_layout(
        r["ui_layouts_root"],
        ui_kits_root=r["ui_kits_root"],
        name="Inventory Export",
        layout_id="inv_export",
        ui_kit_id=kit["id"],
        template="inventory",
    )

    # 1. Godot 4 export (.tscn with exact load_steps, .gd script, ui_theme.tres, NinePatchRect & GridContainer)
    gd_res = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="godot4"
    )
    assert gd_res["ok"] is True
    gd_zip = r["packs_root"] / f"{gd_res['pack_id']}.zip"
    assert gd_zip.is_file()
    with zipfile.ZipFile(gd_zip, "r") as zf:
        names = set(zf.namelist())
        assert "theme/ui_theme.tres" in names
        tscn_name = next(n for n in names if n.startswith("scenes/") and n.endswith(".tscn"))
        gd_name = next(n for n in names if n.startswith("scenes/") and n.endswith(".gd"))
        tscn_txt = zf.read(tscn_name).decode("utf-8")
        gd_txt = zf.read(gd_name).decode("utf-8")
        m = re.search(r"load_steps=(\d+)", tscn_txt)
        assert m is not None
        ext_count = tscn_txt.count("[ext_resource ")
        sub_count = tscn_txt.count("[sub_resource ")
        assert int(m.group(1)) == ext_count + sub_count + 1
        assert "NinePatchRect" in tscn_txt
        assert "GridContainer" in tscn_txt
        assert "TabBar" in tscn_txt
        assert "signal action_triggered" in gd_txt

    # 2. Unity uGUI export (RectTransform Y-up JSON, .png.meta 9-slice borders, C# Prefab builder)
    un_res = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="unity"
    )
    assert un_res["ok"] is True
    un_zip = r["packs_root"] / f"{un_res['pack_id']}.zip"
    with zipfile.ZipFile(un_zip, "r") as zf:
        names = set(zf.namelist())
        assert "unity/ui_layout_unity.json" in names
        assert any(n.endswith(".png.meta") for n in names)
        cs_name = next(n for n in names if n.endswith(".cs"))
        cs_txt = zf.read(cs_name).decode("utf-8")
        assert "RectTransform" in cs_txt and "PrefabUtility.SaveAsPrefabAsset" in cs_txt
        udoc = json.loads(zf.read("unity/ui_layout_unity.json").decode("utf-8"))
        assert udoc["canvasScaler"]["referenceResolution"] == [1280, 720]
        assert len(udoc["elements"]) == len(layout["elements"])
        meta_txt = zf.read(next(n for n in names if n.endswith("panel_window.png.meta"))).decode("utf-8")
        assert "textureType: 8" in meta_txt and "spriteBorder:" in meta_txt

    # 3. Generic export
    gen_res = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], layout["id"], target_engine="generic"
    )
    assert gen_res["ok"] is True
    with zipfile.ZipFile(r["packs_root"] / f"{gen_res['pack_id']}.zip", "r") as zf:
        assert "layout_manifest.json" in zf.namelist()
        assert "qa_report.json" in zf.namelist()


def test_material_maps_sphere_normals_seamless_tile_emissive_and_lighting(tmp_path: Path) -> None:
    # 1. Cutout glowing orb: OpenGL normal direction (+X right, +Y up, +Z out), unit length, emissive detection
    sphere = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(sphere)
    d.ellipse([24, 24, 104, 104], fill=(65, 90, 125, 255))
    d.ellipse([54, 54, 74, 74], fill=(255, 225, 65, 255))

    maps, qa = material_maps.compute_material_maps(sphere)
    narr = np.asarray(maps["normal"], dtype=np.uint8)
    em_arr = np.asarray(maps["emissive"], dtype=np.uint8)
    assert qa["tile_mode"] is False
    assert qa["normal_unit_error_max"] < 0.03
    assert narr[64, 28, 0] < 120   # Left faces -X (R < 128)
    assert narr[64, 100, 0] > 136  # Right faces +X (R > 128)
    assert narr[28, 64, 1] > 136   # Top faces +Y OpenGL (G > 128)
    assert narr[100, 64, 1] < 120  # Bottom faces -Y (G < 128)
    assert em_arr[64, 64, 0] > 150 and em_arr[64, 34, 0] == 0  # Core glows, outer blue non-emissive
    assert narr[4, 4].tolist() == [128, 128, 255]  # Transparent stays neutral

    # DirectX invert_y flips Y slope cleanly
    dx_maps, dx_qa = material_maps.compute_material_maps(sphere, params={"invert_y": True})
    dx_narr = np.asarray(dx_maps["normal"], dtype=np.uint8)
    assert dx_qa["y_convention"] == "directx_-y"
    assert dx_narr[28, 64, 1] < 120 and dx_narr[100, 64, 1] > 136

    # Blinn-Phong point light from left makes left side brighter than right side
    lit_left = np.asarray(material_maps.render_lit_preview(
        sphere, maps["normal"], maps["emissive"], maps["roughness"],
        lights=[{"x": 0.12, "y": 0.5, "z": 0.25, "color": "#FFFFFF", "intensity": 2.4, "radius": 1.4}],
        ambient_intensity=0.1,
    ))
    assert float(lit_left[64, 30, :3].mean()) > float(lit_left[64, 98, :3].mean()) + 40.0

    # 2. Seamless periodic tile mode has ~0 edge seam discontinuity on wrap
    ys, xs = np.mgrid[0:64, 0:64]
    pat = (128 + 50 * np.sin(2 * np.pi * xs / 32.0) * np.cos(2 * np.pi * ys / 32.0)).astype(np.uint8)
    tile_im = Image.fromarray(np.dstack([pat, pat, pat, np.full_like(pat, 255)]), "RGBA")
    t_maps, t_qa = material_maps.compute_material_maps(tile_im, params={"tile_mode": True})
    assert t_qa["tile_mode"] is True
    t_norm = np.asarray(t_maps["normal"], dtype=np.float32)
    # Rolled by 1px matches wrapped gradients closely (low seam delta)
    assert t_qa["tile_seam_delta"] < 0.08
    assert t_norm.shape == (64, 64, 3)


def test_material_bundle_exporters_godot4_unity_urp_and_generic(tmp_path: Path) -> None:
    r = _roots(tmp_path)
    jdir = r["jobs_root"] / "20990101_000010_mat_test"
    jdir.mkdir(parents=True, exist_ok=True)
    still_p = jdir / "crystal_blade_concept_nvfp4_s1_rgba_128.png"
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([48, 18, 80, 110], fill=(120, 140, 165, 255))
    d.ellipse([54, 48, 74, 68], fill=(110, 245, 255, 255))
    im.save(still_p, "PNG")
    orig_bytes = still_p.read_bytes()

    target = {"target_type": "job_still", "source_id": jdir.name, "item_id": "still:crystal_blade"}
    gen = material_maps.generate_material_maps(r, target)
    assert gen["ok"] is True and gen["stale"] is False
    # Non-destructive: source image must remain byte-for-byte untouched!
    assert still_p.read_bytes() == orig_bytes

    got = material_maps.get_material_maps(r, target)
    assert got is not None and got["stale"] is False

    lit_res = material_maps.preview_material_lighting(
        r, target, lights=[{"x": 0.8, "y": 0.2, "z": 0.3, "color": "#88CCFF", "intensity": 2.0}]
    )
    assert lit_res["ok"] is True
    lit_im = Image.open(io.BytesIO(base64.b64decode(lit_res["lit_preview_b64"])))
    assert lit_im.size == (128, 128)

    # Godot 4 CanvasTexture + ShaderMaterial + PointLight2D scene
    gd_exp = material_maps.export_material_bundle(r, r["packs_root"], target, target_engine="godot4")
    assert gd_exp["ok"] is True
    with zipfile.ZipFile(r["packs_root"] / f"{gd_exp['pack_id']}.zip", "r") as zf:
        names = set(zf.namelist())
        ct_name = next(n for n in names if n.endswith("_canvas_texture.tres"))
        tscn_name = next(n for n in names if n.endswith("_lit_preview.tscn"))
        ct_txt = zf.read(ct_name).decode("utf-8")
        tscn_txt = zf.read(tscn_name).decode("utf-8")
        assert 'type="CanvasTexture"' in ct_txt and "normal_texture" in ct_txt and "specular_texture" in ct_txt
        assert "PointLight2D" in tscn_txt and "CanvasModulate" in tscn_txt

    # Unity URP 2D Secondary Textures + Mask + .meta + C#
    un_exp = material_maps.export_material_bundle(r, r["packs_root"], target, target_engine="unity")
    assert un_exp["ok"] is True
    with zipfile.ZipFile(r["packs_root"] / f"{un_exp['pack_id']}.zip", "r") as zf:
        names = set(zf.namelist())
        alb_meta = zf.read(next(n for n in names if n.endswith(".png.meta") and "_Normal" not in n and "_Mask" not in n and "_Emissive" not in n and "_Height" not in n and "_Roughness" not in n)).decode("utf-8")
        norm_meta = zf.read(next(n for n in names if n.endswith("_Normal.png.meta"))).decode("utf-8")
        assert "secondarySpriteTextures:" in alb_meta and "_NormalMap" in alb_meta and "_MaskTex" in alb_meta
        assert "textureType: 1" in norm_meta

    # Generic bundle
    gn_exp = material_maps.export_material_bundle(r, r["packs_root"], target, target_engine="generic")
    assert gn_exp["ok"] is True
    assert (r["packs_root"] / f"{gn_exp['pack_id']}.zip").is_file()
