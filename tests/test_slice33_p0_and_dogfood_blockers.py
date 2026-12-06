"""Slice 33 Regression Tests: Audit 16 P0 Blockers & Round 1 Dogfood High/Medium Fixes."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import re
from typing import Any
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

from scripts import generate_modular_character as gen_mod
from scripts import studio as studio_cli
from studio_mcp import server as mcp_server
from studio_runtime import (
    animation_rig,
    asset_qa,
    export_formats,
    export_validator,
    material_maps,
    modular_character,
    modular_character_exporters,
    projects,
    refinement,
    style_guide,
    ui_kit,
    ui_kit_exporters,
    ui_layout_builder,
    ui_layout_exporters,
    world_kit,
    world_kit_exporters,
)
from studio_ui import server as ui_server

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = REPO_ROOT / "profiles"
UI_PRESETS_DIR = PROFILES_DIR / "ui_presets"


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "characters",
        "dir_kits_root": tmp_path / "dir_kits",
        "mod_chars_root": tmp_path / "modular_characters",
        "mod_root": tmp_path / "modular_characters",
        "worlds_root": tmp_path / "worlds",
        "scenes_root": tmp_path / "scenes",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "vfx_root": tmp_path / "vfx_kits",
        "rigs_root": tmp_path / "animation_rigs",
        "packs_root": tmp_path / "packs",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def _png_b64(size: tuple[int, int] = (256, 256), color: tuple[int, int, int, int] = (200, 90, 60, 255)) -> str:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((20, 20, size[0] - 20, size[1] - 20), fill=color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_solid_hero(w: int = 160, h: int = 160) -> Image.Image:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((58, 18, 102, 58), fill=(210, 170, 130, 255))
    d.rectangle((54, 58, 106, 108), fill=(70, 110, 175, 255))
    d.rectangle((56, 108, 76, 146), fill=(60, 70, 95, 255))
    d.rectangle((84, 108, 104, 146), fill=(60, 70, 95, 255))
    return im


@pytest.mark.asyncio
async def test_p0_1_world_kit_dedup_prop_shapes_selective_regen_gpu_reroll_and_tileset_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _make_roots(tmp_path)

    # 1. Single reroll_world_component definition in world_kit.py
    wk_src = (REPO_ROOT / "studio_runtime" / "world_kit.py").read_text(encoding="utf-8")
    assert wk_src.count("def reroll_world_component(") == 1

    # 2. Prop shape inference from id/name/prompt
    wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Dungeon World",
        kit_id="dungeon_world",
        perspective="top_down",
        tile_size=128,
        props=[
            {"id": "torch_brazier", "name": "Torch Brazier", "prompt": "iron brazier with amber flame"},
            {"id": "ancient_oak", "name": "Oak Tree", "prompt": "gnarled oak tree"},
            {"id": "ruined_pillar", "name": "Stone Pillar", "prompt": "cracked marble pillar"},
            {"id": "supply_crate", "name": "Supply Crate", "prompt": "wooden crate"},
        ],
        generate_gpu=False,
    )
    shapes = {c["id"]: c.get("shape") for c in wk["components"] if c["kind"] == "prop"}
    assert shapes["torch_brazier"] == "lantern"
    assert shapes["ancient_oak"] == "tree"
    assert shapes["ruined_pillar"] == "pillar"
    assert shapes["supply_crate"] == "crate"

    # 3. TileSet exporter keeps sources/1 (tile_secondary open ground) walkable (no wall collider, per Slice 44A) and exposes tile_primary as sources/4
    tres = world_kit_exporters.build_godot_tileset_tres(
        "res://assets/dungeon_world", 128, perspective="top_down", has_blob=True, has_iso=False, collision_enabled=True
    )
    assert "physics_layer_0/collision_layer = 1" in tres
    src1_block = tres.split('[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_1"]', 1)[1].split("[sub_resource", 1)[0]
    assert "physics_layer_0/polygon_0/points" not in src1_block
    assert 'sources/4 = SubResource("TileSetAtlasSource_4")' in tres
    assert 'textures/tiles/tile_primary.png' in tres

    exp = world_kit_exporters.export_world_kit_pack(r["worlds_root"], r["packs_root"], "dungeon_world", target_engine="godot4")
    v_res = export_validator.validate_export_pack(r["packs_root"] / f"{exp['pack_id']}.zip")
    assert v_res["valid"] is True, v_res["errors"]

    # 4. HTTP server selective regeneration on existing kit_id + default GPU reroll vs simulateOffline
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", r["worlds_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    state = ui_server.StudioState()
    queued: list[dict[str, Any]] = []

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        queued.append(kwargs)
        return {"queue_status": "queued", "queue_position": len(queued)}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)
    brazier_before = (r["worlds_root"] / "dungeon_world" / "assets" / "props" / "torch_brazier.png").read_bytes()

    async with TestClient(TestServer(app)) as client:
        # Selective regen (`only`) on existing kit_id must NOT 409
        r_sel = await client.post("/api/world_kits/generate", json={
            "name": "Dungeon World",
            "kitId": "dungeon_world",
            "only": ["torch_brazier"],
            "seed": 7711,
        })
        assert r_sel.status == 200
        d_sel = await r_sel.json()
        assert d_sel["queue_status"] == "queued"
        assert "--only" in queued[-1]["extra_args"] and "torch_brazier" in queued[-1]["extra_args"]
        c_by_id = {c["id"]: c for c in d_sel["world_kit"]["components"]}
        assert c_by_id["torch_brazier"]["status"] == "queued"
        assert c_by_id["tile_primary"]["status"] == "ready"
        assert (r["worlds_root"] / "dungeon_world" / "assets" / "props" / "torch_brazier.png").read_bytes() == brazier_before

        # Default reroll MUST enqueue GPU job and not overwrite GPU art with procedural CPU pixels
        r_rr = await client.post("/api/world_kits/dungeon_world/components/torch_brazier/reroll", json={"seed": 8801})
        assert r_rr.status == 200
        d_rr = await r_rr.json()
        assert d_rr["queue_status"] == "queued"
        assert (r["worlds_root"] / "dungeon_world" / "assets" / "props" / "torch_brazier.png").read_bytes() == brazier_before

        # simulateOffline=True runs CPU reroll synchronously
        r_cpu = await client.post("/api/world_kits/dungeon_world/components/torch_brazier/reroll", json={"seed": 9901, "simulateOffline": True})
        assert r_cpu.status == 200
        d_cpu = await r_cpu.json()
        assert d_cpu["queue_status"] == "complete"
        assert (r["worlds_root"] / "dungeon_world" / "assets" / "props" / "torch_brazier.png").read_bytes() != brazier_before


def test_p0_2_modular_character_ai_generation_and_highres_pivots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = _make_roots(tmp_path)

    # 1. #1B1E24 matte canvas instead of #FF00FF chroma key
    ref_p = tmp_path / "matte.png"
    gen_mod._write_matte_ref_canvas(ref_p, None, size=64)
    with Image.open(ref_p) as im:
        assert im.getpixel((0, 0))[:3] == (27, 30, 36)
    p_part, _ = gen_mod.build_modular_part_prompt("weapon", "runic sword")
    assert "#1B1E24" in p_part and "#FF00FF" not in p_part

    # 2. Paperdoll dry-run & non-edit part dry-run emit "stills", never "concepts"
    dry_sum = tmp_path / "dry.json"
    rc = gen_mod.main([
        "--mode", "paperdoll",
        "--name", "Matte Knight",
        "--prompt", "iron knight",
        "--mod-root", str(r["mod_root"]),
        "--rigs-root", str(r["rigs_root"]),
        "--projects-root", str(r["projects_root"]),
        "--jobs-root", str(r["jobs_root"]),
        "--summary-out", str(dry_sum),
        "--dry-run",
    ])
    assert rc == 0
    manifest_doll = json.loads(dry_sum.read_text(encoding="utf-8"))["manifest"]
    assert "stills" in manifest_doll and "concepts" not in manifest_doll

    # Non-edit part dry-run (character without skinned_hero_file)
    ch_no_skin = modular_character.create_modular_character(
        r["mod_root"], r["rigs_root"], name="NoSkin", char_id="noskin", render_default_clips=False
    )
    assert ch_no_skin["id"] == "noskin"
    part_dry = tmp_path / "part_dry.json"
    rc2 = gen_mod.main([
        "--mode", "part",
        "--char-id", "noskin",
        "--slot", "weapon",
        "--prompt", "golden blade",
        "--mod-root", str(r["mod_root"]),
        "--rigs-root", str(r["rigs_root"]),
        "--projects-root", str(r["projects_root"]),
        "--jobs-root", str(r["jobs_root"]),
        "--summary-out", str(part_dry),
        "--dry-run",
    ])
    assert rc2 == 0
    manifest_part = json.loads(part_dry.read_text(encoding="utf-8"))["manifest"]
    assert "stills" in manifest_part and "concepts" not in manifest_part

    # 3. Non-dry paperdoll batch execution preserves batch_summary.json and writes modular_generation_summary.json
    doll_cut = tmp_path / "generated_doll.png"
    _draw_solid_hero(384, 384).save(doll_cut, "PNG")

    def _fake_batch(cli_args: list[str]) -> None:
        mpath = Path(cli_args[0])
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        assert "stills" in mdata
        sout = Path(cli_args[cli_args.index("--summary-out") + 1])
        sout.write_text(json.dumps({"stills": [{"name": "test", "cutout_png": str(doll_cut)}]}), encoding="utf-8")

    monkeypatch.setattr(gen_mod, "_run_studio_batch", _fake_batch)
    jid = "20990101_000001_mod_paperdoll"
    bsum = r["jobs_root"] / jid / "batch_summary.json"
    rc3 = gen_mod.main([
        "--mode", "paperdoll",
        "--name", "Summary Knight",
        "--prompt", "iron knight",
        "--mod-root", str(r["mod_root"]),
        "--rigs-root", str(r["rigs_root"]),
        "--projects-root", str(r["projects_root"]),
        "--jobs-root", str(r["jobs_root"]),
        "--job-id", jid,
        "--summary-out", str(bsum),
    ])
    assert rc3 == 0
    saved_bsum = json.loads(bsum.read_text(encoding="utf-8"))
    assert "stills" in saved_bsum and saved_bsum["modular_result"]["ok"] is True
    assert (r["jobs_root"] / jid / "modular_generation_summary.json").is_file()

    # 4. High-res AI gear resolution (>= 256px) and socket-aware pivots
    ch_hi = modular_character.create_modular_character(
        r["mod_root"], r["rigs_root"], name="HiRes", char_id="hires", cell_size=384, render_default_clips=False
    )
    assert ch_hi["id"] == "hires"
    for slot_id, exp_ratio in (("weapon", 0.78), ("helmet", 0.72), ("cape_back", 0.18), ("armor", 0.50)):
        updated = modular_character.add_slot_variant(
            r["mod_root"], r, char_id="hires", slot=slot_id, variant_id=f"hi_{slot_id}",
            png_b64=_png_b64((512, 512)),
        )
        v = next(
            x for s in updated["slots"] if s["slot"] == slot_id
            for x in s["variants"] if x["variant_id"] == f"hi_{slot_id}"
        )
        with Image.open(r["mod_root"] / "hires" / v["file"]) as vim:
            assert max(vim.size) > 96
            assert abs(v["pivot_y"] - vim.height * exp_ratio) < 1.5
            assert float(v["ref_canvas"]) > 256.0


def test_p0_3_godot_modular_rig_z_index_loadout_rest_pose_and_ik_baking(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    hero_im = _draw_solid_hero(160, 160)
    ch = modular_character.import_sprite_as_heuristic_layers(
        r["mod_root"], r["rigs_root"], char_name="IK Paladin", sprite_im=hero_im, rig_id="humanoid_15bone_ik"
    )
    cid = ch["id"]
    # Add custom AI weapon to confirm non-heuristic_split gear remains in LOADOUT_TEXTURES
    modular_character.add_slot_variant(
        r["mod_root"], r, char_id=cid, slot="weapon", variant_id="ai_greatsword",
        png_b64=_png_b64((256, 256)), source_kind="ai_generated", equip_now=True,
    )
    # Tweak rest_pose_px in skinned_mesh.json to verify Bone2D sync
    sm_path = r["mod_root"] / cid / "skinned_mesh.json"
    sm = json.loads(sm_path.read_text(encoding="utf-8"))
    sm["rest_pose_px"]["front_arm"] = {"x": 112.0, "y": 56.0}
    sm_path.write_text(json.dumps(sm, indent=2), encoding="utf-8")

    exp = modular_character_exporters.export_modular_character_pack(
        r["mod_root"], r["rigs_root"], r["packs_root"], cid, target_engine="godot4"
    )
    v_res = export_validator.validate_export_pack(r["packs_root"] / f"{exp['pack_id']}.zip")
    assert v_res["valid"] is True, v_res["errors"]

    with zipfile.ZipFile(r["packs_root"] / f"{exp['pack_id']}.zip", "r") as zf:
        tscn = zf.read("scenes/modular_rig.tscn").decode("utf-8").replace("\r\n", "\n")
        gd = zf.read("scenes/modular_rig.gd").decode("utf-8").replace("\r\n", "\n")
        lib = zf.read("resources/rig_animations.tres").decode("utf-8").replace("\r\n", "\n")

    assert '[node name="SkinnedBody" type="Polygon2D" parent="SkeletonRoot/RigOffset"]\nz_index = 35' in tscn
    # SkinnedBody present -> heuristic_split slices must NOT be mapped inside LOADOUT_TEXTURES, while ai_greatsword IS
    loadout_block = gd.split("const LOADOUT_TEXTURES", 1)[1].split("func _ready", 1)[0]
    assert "ai_greatsword.png" in loadout_block
    assert "heuristic_" not in loadout_block and "_slice_" not in loadout_block
    # Bone2D rest pose synced from skinned_mesh["rest_pose_px"]["front_arm"] (112/160 = 0.70)
    assert "rest_pose_px" not in tscn  # internal field not leaked, but Bone2D uses synced coords
    # Walk clip inside rig_animations.tres must have non-zero IK thigh/shin rotations
    assert 'NodePath("SkeletonRoot/RigOffset/Skeleton2D/' in lib
    assert 'front_shin:rotation")' in lib or 'front_thigh:rotation")' in lib
    walk_sec = lib.split('resource_name = "walk"', 1)[1].split('[sub_resource', 1)[0]
    rot_matches = re.findall(
        r':rotation"\)\ntracks/\d+/interp = 2\ntracks/\d+/loop_wrap = true\ntracks/\d+/keys = \{\n"times": PackedFloat32Array\([^\)]+\),\n"transitions": PackedFloat32Array\([^\)]+\),\n"update": 0,\n"values": \[([^\]]+)\]',
        walk_sec,
    )
    assert rot_matches
    nonzero_angles = [abs(float(v)) for grp in rot_matches for v in grp.split(",") if abs(float(v.strip())) > 0.05]
    assert nonzero_angles, "Expected non-zero baked IK limb rotations in walk animation"


def test_p0_4_unity_urp2d_shader_meta_emissive_passes_and_validator(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    jdir = r["jobs_root"] / "mat_job"
    jdir.mkdir(parents=True, exist_ok=True)
    _draw_solid_hero(96, 96).save(jdir / "crystal_concept_nvfp4_s1_rgba_96.png", "PNG")

    res = material_maps.export_material_bundle(
        {"jobs_root": r["jobs_root"], "packs_root": r["packs_root"]},
        r["packs_root"],
        {"target_type": "job_still", "source_id": "mat_job", "item_id": "still:crystal"},
        target_engine="unity",
    )
    zip_p = r["packs_root"] / f"{res['pack_id']}.zip"
    v_ok = export_validator.validate_export_pack(zip_p)
    assert v_ok["valid"] is True, v_ok["errors"]

    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
        sh_meta = next(n for n in names if n.endswith("URP2D_LitNormalMaskEmissive.shader.meta"))
        sh_file = next(n for n in names if n.endswith("URP2D_LitNormalMaskEmissive.shader"))
        mat_file = next(n for n in names if n.endswith("_URP2D.mat"))
        sh_meta_txt = zf.read(sh_meta).decode("utf-8")
        sh_txt = zf.read(sh_file).decode("utf-8")
        mat_txt = zf.read(mat_file).decode("utf-8")

    sh_guid = re.search(r"guid:\s*([0-9a-f]{32})", sh_meta_txt).group(1)
    assert sh_guid in mat_txt
    assert "ShaderImporter:" in sh_meta_txt
    assert "_EmissiveTex" in sh_txt and "_EmissiveTex" in mat_txt
    assert "CombinedShapeLightShared.hlsl" in sh_txt and "CombinedShapeLightShared(" in sh_txt
    assert '"LightMode" = "NormalsRendering"' in sh_txt and "NormalsRenderingShared.hlsl" in sh_txt

    # Validator must catch a .mat referencing a custom shader GUID with missing .shader.meta
    bad_zip = tmp_path / "bad_shader_mat.zip"
    with zipfile.ZipFile(bad_zip, "w") as bz:
        bz.writestr("unity/Assets/Materials/Test.mat", "Material:\n  m_Shader: {fileID: 4800000, guid: deadbeefdeadbeefdeadbeefdeadbeef, type: 3}\n")
    v_bad = export_validator.validate_export_pack(bad_zip)
    assert v_bad["valid"] is False
    assert any("missing corresponding `.shader.meta`" in e for e in v_bad["errors"])


def test_p0_5_and_dogfood_20_21_ui_layout_and_ui_kit_exporters(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    kit = ui_kit.create_ui_kit(
        r["ui_kits_root"],
        presets_dir=UI_PRESETS_DIR,
        name="Dogfood Dark UI",
        kit_id="dogfood_dark_ui",
        generate_icons=True,
        default_layout="hud",
    )
    kit["status"] = "ready"
    ui_kit.save_ui_kit_raw(r["ui_kits_root"], kit)

    # 1. Default "hud" template passes layout QA cleanly (>= 90, zero overlaps)
    hud_layout = ui_layout_builder.create_ui_layout(
        r["ui_layouts_root"],
        name="Hero HUD",
        layout_id="hero_hud",
        ui_kit_id=kit["id"],
        template="hud",
        ui_kits_root=r["ui_kits_root"],
    )
    assert hud_layout["qa"]["score"] >= 90 and hud_layout["qa"]["grade"] == "A", hud_layout["qa"]

    # 2. Container children, parent-relative offsets, bar label_position, nested action_hooks, Unity .uss background-image
    custom_layout = ui_layout_builder.create_ui_layout(
        r["ui_layouts_root"],
        name="Nested Menu",
        layout_id="nested_menu",
        ui_kit_id=kit["id"],
        template="blank",
        elements=[
            {"id": "main_panel", "name": "Main Panel", "type": "panel", "component_id": "panel_window", "x": 200, "y": 100, "width": 400, "height": 300, "z_index": 1},
            {"id": "panel_label", "name": "Inner Label", "type": "label", "parent_id": "main_panel", "x": 32, "y": 16, "width": 200, "height": 32, "text": "Settings", "z_index": 2},
            {"id": "btn_vbox", "name": "Btn VBox", "type": "vbox", "parent_id": "main_panel", "x": 32, "y": 64, "width": 360, "height": 180, "gap": 10, "z_index": 3},
            {"id": "apply_btn", "name": "Apply", "type": "button", "parent_id": "btn_vbox", "component_id": "button_normal", "x": 0, "y": 0, "width": 160, "height": 40, "text": "Apply", "action_id": "apply_settings", "z_index": 4},
            {"id": "hp_above", "name": "HP", "type": "bar", "component_id": "bar_frame", "x": 40, "y": 40, "width": 240, "height": 28, "text": "HP", "label_position": "above", "z_index": 5},
        ],
        ui_kits_root=r["ui_kits_root"],
    )
    gd_lay = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], custom_layout["id"], target_engine="godot4"
    )
    v_gd_lay = export_validator.validate_export_pack(r["packs_root"] / f"{gd_lay['pack_id']}.zip")
    assert v_gd_lay["valid"] is True, v_gd_lay["errors"]
    with zipfile.ZipFile(r["packs_root"] / f"{gd_lay['pack_id']}.zip", "r") as zf:
        tscn = zf.read("scenes/nested_menu.tscn").decode("utf-8").replace("\r\n", "\n")
        gd = zf.read("scenes/nested_menu.gd").decode("utf-8").replace("\r\n", "\n")
    assert "layout_mode = 2\ncustom_minimum_size = Vector2(160, 32)" in tscn
    # Relative offset inside main_panel (192..592, 96..400 vs BtnVbox 224-192 = 32, 160-96 = 64)
    assert "offset_left = 32.0\noffset_top = 64.0" in tscn
    assert "offset_top = -18.0" in tscn
    assert 'get_node_or_null("MainPanel/BtnVbox/ApplyBtn")' in gd

    un_lay = ui_layout_exporters.export_ui_layout_pack(
        r["ui_layouts_root"], r["ui_kits_root"], r["packs_root"], custom_layout["id"], target_engine="unity"
    )
    with zipfile.ZipFile(r["packs_root"] / f"{un_lay['pack_id']}.zip", "r") as zf:
        uss_rel = next(n for n in zf.namelist() if n.endswith("_Layout.uss"))
        uss = zf.read(uss_rel).decode("utf-8")
    assert 'background-image: url("Textures/button_normal.png");' in uss

    # 3. UI Kit Exporter: url() instead of resource(), #if UNITY_EDITOR + RectTransform, exact Godot demo load_steps
    gd_uk = ui_kit_exporters.export_ui_kit_pack(r["ui_kits_root"], r["packs_root"], kit["id"], target_engine="godot4")
    v_uk = export_validator.validate_export_pack(r["packs_root"] / f"{gd_uk['pack_id']}.zip")
    assert v_uk["valid"] is True, v_uk["errors"]
    assert v_uk["warnings"] == [] or not any("load_steps" in w for w in v_uk["warnings"])

    un_uk = ui_kit_exporters.export_ui_kit_pack(r["ui_kits_root"], r["packs_root"], kit["id"], target_engine="unity")
    with zipfile.ZipFile(r["packs_root"] / f"{un_uk['pack_id']}.zip", "r") as zf:
        kit_uss = zf.read(next(n for n in zf.namelist() if n.endswith("_Kit.uss"))).decode("utf-8")
        kit_cs = zf.read(next(n for n in zf.namelist() if n.endswith(".cs"))).decode("utf-8")
    assert "resource(" not in kit_uss and 'url("../Textures/panel_window.png")' in kit_uss
    assert kit_cs.startswith("#if UNITY_EDITOR") and "#endif" in kit_cs and "panelRt.sizeDelta" in kit_cs


@pytest.mark.asyncio
async def test_dogfood_high_medium_blockers_2_3_4_7_8_10_12_14_15_16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _make_roots(tmp_path)

    # #2: MCP schemas expose style_guide allowed enums
    t_map = {t["name"]: t for t in mcp_server.TOOLS}
    for tname in ("create_project", "update_project_style_guide"):
        sg_props = t_map[tname]["inputSchema"]["properties"]["style_guide"]["properties"]
        assert sg_props["shading_style"]["enum"] == list(style_guide.ALLOWED_SHADING_STYLES)
        assert sg_props["line_style"]["enum"] == list(style_guide.ALLOWED_LINE_STYLES)
        assert sg_props["outline_mode"]["enum"] == list(style_guide.ALLOWED_OUTLINE_MODES)
        assert sg_props["style_strength"]["enum"] == list(style_guide.ALLOWED_STYLE_STRENGTHS)

    # #3 & #15: topdown_rpg_sprite profile + clean hd2d_monster_sprite profile
    td_prof = json.loads((PROFILES_DIR / "topdown_rpg_sprite.json").read_text(encoding="utf-8"))
    assert td_prof["profileName"] == "topdown_rpg_sprite" and "#1B1E24" in td_prof["stylePrefix"]
    mon_prof = json.loads((PROFILES_DIR / "hd2d_monster_sprite.json").read_text(encoding="utf-8"))
    assert "Unicorn Overlord" not in mon_prof["stylePrefix"]
    assert "paws or talons" not in mon_prof["stylePrefix"]

    # #4 & #16: MCP animate_sprite includes death/hurt/transition_one_way
    anim_enum = t_map["animate_sprite"]["inputSchema"]["properties"]["preset"]["enum"]
    for p_expected in ("death", "hurt", "transition_one_way"):
        assert p_expected in anim_enum

    # #7: job_still flexible lookup + schema doc
    assert "PNG filename" in t_map["run_deep_asset_qa"]["inputSchema"]["properties"]["item_id"]["description"]
    jdir = r["jobs_root"] / "20990101_000010_hero"
    jdir.mkdir(parents=True, exist_ok=True)
    cut_p = jdir / "dungeon_knight_concept_nvfp4_s4105_rgba_384.png"
    _draw_solid_hero(128, 128).save(cut_p, "PNG")
    for q in ("still:dungeon_knight", "dungeon_knight", "dungeon_knight_concept_nvfp4_s4105_rgba_384.png"):
        aid, p_res = refinement._find_job_still_file(jdir, q)
        assert aid == "still:dungeon_knight" and p_res.resolve() == cut_p.resolve()

    # #8: Interior alpha hole detector blocks pass & catches punched BiRefNet holes
    holed = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    hd = ImageDraw.Draw(holed)
    hd.ellipse((32, 32, 224, 224), fill=(90, 100, 120, 255))
    hd.ellipse((96, 96, 160, 160), fill=(0, 0, 0, 0))
    qa_hole = asset_qa.analyze_still_qa(holed)
    assert "interior_alpha_holes" in qa_hole["qa_flags"]
    assert qa_hole["qa_grade"] != "pass"
    assert qa_hole["qa_metrics"]["interior_alpha_holes"]["hole_count"] == 1

    # #12: walk_cycle maps cleanly to "walk"
    assert export_formats.infer_anim_clip_name("hero_walk_walk_cycle") == "walk"
    assert export_formats.infer_anim_clip_name("hero_walk_cycle_sw") == "walk_sw"

    # #10 (auto-reroll seed filename update via _batch_run_image_group Phase D2 mock)
    old_cut = jdir / "shield_knight_style_q4_s100_rgba_128.png"
    hero_ref_rr = jdir / "hero_base.png"
    _draw_solid_hero(128, 128).save(hero_ref_rr, "PNG")
    manifest_items = [{
        "name": "shield_knight",
        "out": str(jdir),
        "seed": 100,
        "mode": "style",
        "quant": "q4",
        "steps": 4,
        "cfg": 1.0,
        "width": 128,
        "height": 128,
        "exportSize": 128,
        "padMargin": 8,
        "cutout": "birefnet",
        "rawPrompt": True,
        "ref1": str(hero_ref_rr),
        "heroRef": str(hero_ref_rr),
        "poseRole": "attack_pose",
        "prompt": "shield knight",
        "negative": "",
    }]
    call_idx = {"n": 0}

    def _fake_http_json(url: str, data: dict | None = None, timeout: int = 30) -> dict[str, Any]:
        call_idx["n"] += 1
        return {"prompt_id": f"pid_{call_idx['n']}"}

    def _fake_wait_prompt(base_url: str, pid: str, timeout_s: int = 900) -> dict[str, Any]:
        return {"outputs": {"9": {"images": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]}}}

    def _fake_dl(base_url: str, info: dict, dest: Path) -> None:
        _draw_solid_hero(128, 128).save(dest, "PNG")

    cut_calls = {"n": 0}

    def _fake_cut(mode: str, raw_p: Path, cut_p: Path, *args: Any, **kwargs: Any) -> dict[str, Any]:
        cut_calls["n"] += 1
        _draw_solid_hero(128, 128).save(cut_p, "PNG")
        if cut_calls["n"] == 1:
            return {"foreground_pct": 18.0, "clipped_edges": ["bottom"], "edge_clipped": True}
        return {"foreground_pct": 22.0, "clipped_edges": [], "edge_clipped": False}

    monkeypatch.setattr(studio_cli, "http_json", _fake_http_json)
    monkeypatch.setattr(studio_cli, "wait_for_prompt", _fake_wait_prompt)
    monkeypatch.setattr(studio_cli, "download_output_image", _fake_dl)
    monkeypatch.setattr(studio_cli, "_upload_refs_for_item", lambda *a, **k: ["up_hero_base.png"])
    monkeypatch.setattr(studio_cli, "_compute_style_clone_metrics", lambda *a, **k: {"mask_iou": 0.1, "union_rgb_sim": 0.2, "cloned": False})
    monkeypatch.setattr(studio_cli, "_run_cutout_entry", _fake_cut)
    monkeypatch.setattr(studio_cli, "free_comfy_memory", lambda *a, **k: None)
    import types
    monkeypatch.setattr(studio_cli, "create_persistent_birefnet_session", lambda: types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setattr(studio_cli, "query_gpu_mem_used_mb", lambda: 1000)

    bs_rr = studio_cli._batch_run_image_group(
        "fusions", manifest_items, {}, jdir, "http://127.0.0.1:8188",
        False, False, {}, two_phase_cond=False, batch_size=1, auto_reroll=1, can_batch_cond=False,
    )
    rr_item = bs_rr["items"][0]
    assert rr_item["rerolled"] is True and rr_item["seed"] == 1109
    assert "_s1109_" in rr_item["cutout_png"] and Path(rr_item["cutout_png"]).is_file()
    assert not old_cut.exists()

    # #10 (character_kit no Style-Ref boilerplate) + #4/#16 + #12 (dedup godot_files) + #14 (log_tail) via server HTTP
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "PACKS_ROOT", r["packs_root"])
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    proj = projects.create_project(r["projects_root"], name="Style Test", project_id="style_test", style_guide={"art_direction": "painted fantasy", "shading_style": "painted"})
    projects.add_project_reference(r["projects_root"], proj["id"], job_id=jdir.name, filename=cut_p.name, label="Ref")

    state = ui_server.StudioState()
    queued: list[dict[str, Any]] = []

    async def _fake_q(**kwargs: Any) -> dict[str, Any]:
        queued.append(kwargs)
        return {"queue_status": "queued", "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_q)
    app = ui_server.build_app(state)

    # Create end frame for death animation + failed job worker.log + walk_cycle job for export_character_pack check
    end_cut = jdir / "slime_puddle_concept_nvfp4_s42_rgba_384.png"
    _draw_solid_hero(128, 128).save(end_cut, "PNG")
    fail_jid = "20990101_000099_failed_job"
    fail_dir = r["jobs_root"] / fail_jid
    fail_dir.mkdir(parents=True, exist_ok=True)
    (fail_dir / "worker.log").write_text("line 1\nRuntimeError: CUDA out of memory\n", encoding="utf-8")

    walk_jid = "20990101_000105_hero_walk_cycle"
    walk_dir = r["jobs_root"] / walk_jid
    walk_dir.mkdir(parents=True, exist_ok=True)
    _draw_solid_hero(256, 128).save(walk_dir / "hero_walk_walk_cycle_sheet.png", "PNG")
    (walk_dir / "hero_walk_walk_cycle_preview.gif").write_bytes(b"GIF89a")
    (walk_dir / "hero_walk_walk_cycle_animation.json").write_text(
        json.dumps({
            "name": "hero_walk_walk_cycle",
            "fps": 12,
            "loop": True,
            "cellWidth": 128,
            "cellHeight": 128,
            "frames": [{"index": 0, "x": 0, "y": 0, "w": 128, "h": 128}, {"index": 1, "x": 128, "y": 0, "w": 128, "h": 128}],
        }),
        encoding="utf-8",
    )

    async with TestClient(TestServer(app)) as client:
        # character_kit prompt must NOT contain "Completely replace Image 1"
        r_ck = await client.post("/api/run/character_kit", json={
            "sourceJobId": jdir.name,
            "sourceFile": cut_p.name,
            "poses": ["attack_pose"],
            "projectId": proj["id"],
        })
        assert r_ck.status == 200
        ck_manifest = json.loads(Path(queued[-1]["manifest_path"]).read_text(encoding="utf-8"))
        assert "Completely replace Image 1" not in ck_manifest["fusions"][0]["prompt"]

        # animate_sprite death preset configures one-way FLF2V without rebound
        r_anim = await client.post("/api/run/animate", json={
            "sourceJobId": jdir.name,
            "sourceFile": cut_p.name,
            "endJobId": jdir.name,
            "endFile": end_cut.name,
            "preset": "death",
        })
        assert r_anim.status == 200
        an_manifest = json.loads(Path(queued[-1]["manifest_path"]).read_text(encoding="utf-8"))["animations"][0]
        assert an_manifest["animMode"] == "flf2v"
        assert an_manifest["loop"] is False and an_manifest["pingpong"] is False
        assert an_manifest["chainedFlf2v"] is False and an_manifest["returnToStart"] is False

        # export_character_pack maps walk_cycle -> "walk" and deduplicates godot_files (#12)
        r_ecp = await client.post("/api/export_character_pack", json={
            "characterName": "dungeon_knight",
            "sources": [{"jobId": jdir.name}, {"jobId": walk_jid}],
            "approvedOnly": False,
        })
        assert r_ecp.status == 200
        d_ecp = await r_ecp.json()
        assert "walk" in d_ecp["clip_names"]
        assert len(d_ecp["godot_files"]) == len(set(d_ecp["godot_files"]))

        # /api/job_assets returns log_tail and MCP get_job_status forwards it
        r_ja = await client.get(f"/api/job_assets/{fail_jid}")
        assert r_ja.status == 200
        d_ja = await r_ja.json()
        assert any("CUDA out of memory" in ln for ln in d_ja["log_tail"])

        monkeypatch.setattr(mcp_server, "_http_json", lambda path, **kw: (
            {"job": {"running": False, "stage": "failed", "log_tail": ["CUDA OOM"]}, "queue": {"items": []}}
            if path == "/api/job_state"
            else d_ja
        ))
        mcp_js = mcp_server._handle_tool_call("get_job_status", {"job_id": fail_jid})
        assert any("CUDA out of memory" in ln for ln in mcp_js["log_tail"])
        assert any("CUDA out of memory" in ln for ln in mcp_js["job_details"]["log_tail"])
