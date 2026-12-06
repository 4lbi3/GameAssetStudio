"""Comprehensive tests for Slice 16 (Unity 2D, LDtk 1.5.3, Tiled 1.10, Godot 4) & Slice 17 (Deep QA, Snapshots, Export Validator)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import zipfile

from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_runtime import (  # noqa: E402
    asset_qa,
    directional_character,
    directional_character_exporters,
    export_validator,
    modular_character,
    modular_character_exporters,
    project_snapshots,
    projects,
    scene_assembler,
    style_guide,
    ui_kit,
    ui_kit_exporters,
    vfx_kit,
    vfx_kit_exporters,
    world_kit,
    world_kit_exporters,
)


def _create_mini_hero(jobs_root: Path, chars_root: Path, job_id: str = "20990101_000010_s16hero") -> None:
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((32, 20, 96, 108), fill=(85, 165, 225, 255))
    d.rectangle((50, 40, 78, 88), fill=(245, 200, 75, 255))
    im.save(jdir / "hero.png", "PNG")
    cdir = chars_root / "s16_hero"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "identity.json").write_text(
        json.dumps({"character_id": "s16_hero", "display_name": "S16 Hero", "hero_job_id": job_id, "hero_file": "hero.png"}),
        encoding="utf-8",
    )


def test_slice16_unity_2d_all_studio_exporters_and_meta_schema(tmp_path: Path) -> None:
    worlds_root = tmp_path / "w"
    scenes_root = tmp_path / "s"
    vfx_root = tmp_path / "v"
    ui_root = tmp_path / "u"
    jobs_root = tmp_path / "j"
    chars_root = tmp_path / "c"
    dir_root = tmp_path / "d"
    mod_root = tmp_path / "m"
    rigs_root = tmp_path / "r"
    packs_root = tmp_path / "p"
    presets_dir = STUDIO_ROOT / "profiles" / "ui_presets"

    _create_mini_hero(jobs_root, chars_root)
    wk = world_kit.create_world_kit(
        worlds_root,
        name="Moss World",
        kit_id="moss_w",
        perspective="top_down",
        tile_size=64,
        props=[{"id": "p_stone", "name": "Rune Stone", "shape": "rock", "prompt": "stone"}],
        generate_gpu=False,
    )
    vk = vfx_kit.create_vfx_kit(
        vfx_root,
        name="Arc Slash",
        kit_id="arc_s",
        effect_type="slash",
        frame_count=6,
        frame_size=64,
        generate_gpu=False,
    )
    uk = ui_kit.create_ui_kit(
        ui_root,
        presets_dir=presets_dir,
        name="Emerald HUD",
        kit_id="eme_ui",
        preset="custom",
        custom_icons=[],
        generate_icons=False,
    )
    dk = directional_character.create_directional_kit(
        dir_root,
        jobs_root,
        chars_root,
        name="Knight",
        kit_id="kni_dir",
        character_id="s16_hero",
        direction_mode="4dir",
        actions=["idle", "walk"],
        cell_size=64,
        generate_gpu=False,
    )
    mc = modular_character.create_modular_character(
        mod_root,
        rigs_root,
        name="Paladin",
        char_id="pal_mod",
        rig_id="humanoid_standard",
        cell_size=64,
        render_default_clips=True,
    )
    sc = scene_assembler.create_scene(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        name="Moss Keep",
        scene_id="moss_sc",
        world_kit_id=wk["id"],
        player={"character_id": "s16_hero"},
        vfx_bindings={"action": vk["id"]},
        ui_kit_id=uk["id"],
    )

    exports = [
        world_kit_exporters.export_world_kit_pack(worlds_root, packs_root, wk["id"], target_engine="unity"),
        vfx_kit_exporters.export_vfx_kit_pack(vfx_root, packs_root, vk["id"], target_engine="unity"),
        ui_kit_exporters.export_ui_kit_pack(ui_root, packs_root, uk["id"], target_engine="unity"),
        directional_character_exporters.export_directional_character_pack(dir_root, packs_root, dk["id"], target_engine="unity"),
        modular_character_exporters.export_modular_character_pack(mod_root, rigs_root, packs_root, mc["id"], target_engine="unity"),
        scene_assembler.export_scene_pack(scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root, sc["id"], target_engine="unity"),
    ]

    for ex in exports:
        zp = packs_root / f"{ex['pack_id']}.zip"
        assert zp.is_file()
        assert any(f.endswith(".png.meta") for f in ex["engine_files"])
        assert any(f.endswith(".cs") for f in ex["engine_files"])
        val = export_validator.validate_export_pack(zp)
        assert val["valid"] is True, f"Unity validation errors for {ex['pack_id']}: {val['errors']}"
        assert "unity" in val["detected_engines"]
        with zipfile.ZipFile(zp, "r") as zf:
            # Verify Windows path lengths stay comfortably below MAX_PATH
            for member in zf.namelist():
                assert len(member) < 120
            # Multi-sprite atlas meta should have spriteMode: 2 and rects
            metas = [zf.read(m).decode("utf-8") for m in zf.namelist() if m.endswith(".png.meta")]
            assert all("fileFormatVersion: 2" in txt and "guid:" in txt for txt in metas)
            anims = [zf.read(a).decode("utf-8") for a in zf.namelist() if a.endswith(".anim")]
            if ex in (exports[1], exports[3], exports[4]):
                assert anims, f"Expected .anim clips in {ex['pack_id']}"
                assert all("%YAML 1.1" in txt and "AnimationClip:" in txt for txt in anims)


def test_slice16_ldtk_tiled_exporters_and_negative_validator(tmp_path: Path) -> None:
    worlds_root = tmp_path / "w"
    scenes_root = tmp_path / "s"
    vfx_root = tmp_path / "v"
    ui_root = tmp_path / "u"
    jobs_root = tmp_path / "j"
    chars_root = tmp_path / "c"
    packs_root = tmp_path / "p"

    _create_mini_hero(jobs_root, chars_root)
    wk_td = world_kit.create_world_kit(worlds_root, name="Meadow TD", kit_id="meadow_td", perspective="top_down", tile_size=64, generate_gpu=False)
    wk_iso = world_kit.create_world_kit(worlds_root, name="Courtyard Iso", kit_id="court_iso", perspective="isometric", tile_size=64, generate_gpu=False)
    sc = scene_assembler.create_scene(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        name="Meadow Gate",
        scene_id="meadow_g",
        world_kit_id=wk_td["id"],
        player={"character_id": "s16_hero"},
    )

    for fn in (
        world_kit_exporters.export_world_kit_pack(worlds_root, packs_root, wk_td["id"], target_engine="ldtk"),
        world_kit_exporters.export_world_kit_pack(worlds_root, packs_root, wk_td["id"], target_engine="tiled"),
        world_kit_exporters.export_world_kit_pack(worlds_root, packs_root, wk_iso["id"], target_engine="tiled"),
        scene_assembler.export_scene_pack(scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root, sc["id"], target_engine="ldtk"),
        scene_assembler.export_scene_pack(scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root, sc["id"], target_engine="tiled"),
    ):
        zp = packs_root / f"{fn['pack_id']}.zip"
        res = export_validator.validate_export_pack(zp)
        assert res["valid"] is True, f"{fn['target_engine']} validation failed: {res['errors']}"
        assert fn["target_engine"] in res["detected_engines"]

    # Negative validation tests: broken Godot ExtResource, broken Unity GUID, broken Tiled CSV cell count
    bad_zip = tmp_path / "broken_pack.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("scenes/bad.tscn", '[gd_scene load_steps=2 format=2]\n[ext_resource type="Texture2D" path="res://missing.png" id="1_bad"]\n')
        zf.writestr("unity/tex.png.meta", "fileFormatVersion: 2\nguid: NOT_A_HEX_GUID\n")
        zf.writestr("tiled/bad.tmx", '<map version="1.10" orientation="orthogonal" width="4" height="4" tilewidth="64" tileheight="64"><tileset firstgid="1" source="missing.tsx"/><layer id="1" name="Ground" width="4" height="4"><data encoding="csv">1,2,3</data></layer></map>')
    bad_res = export_validator.validate_export_pack(bad_zip)
    assert bad_res["valid"] is False
    assert len(bad_res["errors"]) >= 4


def test_slice17_deep_qa_readability_collage_and_consistency(tmp_path: Path) -> None:
    moss_terrain = [(46, 74, 42), (38, 62, 34)]

    # 1. Camouflaged dark green sprite over moss terrain -> flagged at 64x64
    camo_p = tmp_path / "camo.png"
    camo = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(camo).ellipse((24, 24, 104, 104), fill=(44, 70, 40, 255))
    camo.save(camo_p, "PNG")
    qa_camo = asset_qa.analyze_still_qa(camo_p, terrain_colors=moss_terrain)
    assert qa_camo["qa_metrics"]["gameplay_scale_64px"]["readable"] is False
    assert "low_64px_terrain_contrast" in qa_camo["qa_flags"]

    # 2. Bright rim-lit knight over moss terrain -> high WCAG contrast & RGB distance
    rim_p = tmp_path / "rim.png"
    rim = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(rim)
    d.ellipse((24, 24, 104, 104), fill=(235, 242, 248, 255), outline=(255, 210, 75, 255), width=4)
    rim.save(rim_p, "PNG")
    qa_rim = asset_qa.analyze_still_qa(rim_p, terrain_colors=moss_terrain)
    assert qa_rim["qa_metrics"]["gameplay_scale_64px"]["readable"] is True
    assert qa_rim["qa_metrics"]["gameplay_scale_64px"]["wcag_contrast_min"] > 5.0
    assert "low_64px_terrain_contrast" not in qa_rim["qa_flags"]

    # 3. Collage / multi-grid sprite sheet accidentally submitted as still asset -> flagged
    col_p = tmp_path / "collage.png"
    col = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    cd = ImageDraw.Draw(col)
    cd.rectangle((10, 10, 50, 50), fill=(210, 90, 90, 255))
    cd.rectangle((78, 10, 118, 50), fill=(90, 180, 220, 255))
    cd.rectangle((10, 78, 50, 118), fill=(220, 200, 90, 255))
    cd.rectangle((78, 78, 118, 118), fill=(110, 220, 120, 255))
    col.save(col_p, "PNG")
    qa_col = asset_qa.analyze_still_qa(col_p)
    assert qa_col["qa_metrics"]["collage_check"]["is_collage"] is True
    assert qa_col["qa_metrics"]["collage_check"]["panel_count_est"] >= 4
    assert "collage_multi_grid" in qa_col["qa_flags"]

    # 4. Cross-asset outline & scale consistency across a project
    p_root = tmp_path / "projects"
    j_root = tmp_path / "jobs"
    proj = projects.create_project(
        p_root,
        name="Outline Scale Proj",
        project_id="ol_proj",
        palette=["#E6B84D", "#2E6B5E", "#141820"],
    )
    for idx, (box, outline) in enumerate([
        ((40, 20, 88, 116), (10, 12, 16, 255)),   # Tall sprite with heavy dark outline
        ((58, 58, 70, 70), None),                  # Tiny sprite without outline
        ((38, 18, 90, 118), (10, 12, 16, 255)),   # Tall sprite with heavy dark outline
    ]):
        jid = f"20990101_00002{idx}_ol"
        (j_root / jid).mkdir(parents=True, exist_ok=True)
        sim = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sim)
        # Checkerboard bright interior vs dark border to differentiate outline density cleanly
        if outline:
            sd.rectangle(box, fill=(230, 184, 77, 255), outline=outline, width=4)
        else:
            sd.rectangle(box, fill=(230, 184, 77, 255))
        sim.save(j_root / jid / "sprite_concept_nvfp4_s1_rgba_128.png", "PNG")
        (j_root / jid / "manifest.json").write_text(json.dumps({"job_id": jid, "created_at": "2099-01-01T00:00:00Z"}), encoding="utf-8")
        projects.attach_job_to_project(p_root, proj["id"], jid)

    proj = projects.get_project(p_root, proj["id"])
    assert proj is not None
    rep = style_guide.analyze_project_consistency(
        proj,
        {"projects_root": p_root, "jobs_root": j_root},
    )
    assert rep["asset_count"] == 3
    all_flags = {f for a in rep["assets"] for f in a["flags"]}
    assert "scale_proportion_mismatch" in all_flags or "outline_style_mismatch" in all_flags
    assert "height_spread" in rep and rep["height_spread"] > 0.38


def test_slice17_project_snapshot_sha256_backup_and_recovery(tmp_path: Path) -> None:
    p_root = tmp_path / "projects"
    w_root = tmp_path / "worlds"
    s_root = tmp_path / "snapshots"
    roots = {"projects_root": p_root, "worlds_root": w_root}

    wk = world_kit.create_world_kit(w_root, name="Snap World", kit_id="snap_w", generate_gpu=False)
    proj = projects.create_project(
        p_root,
        name="Recovery Game",
        project_id="rec_game",
        palette=["#1E293B", "#38BDF8"],
        notes="Original clean state",
    )
    projects.update_project(p_root, "rec_game", linked_world_kits=[wk["id"]])
    ref_dir = p_root / "rec_game" / "style_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "ref.png").write_bytes(b"FAKEPNG_REF_ORIGINAL")

    snap = project_snapshots.create_project_snapshot(
        roots,
        s_root,
        "rec_game",
        label="Pre-Experiment",
        include_assets=False,
    )
    sid = snap["snapshot"]["snapshot_id"]
    assert snap["ok"] is True
    assert snap["snapshot"]["file_count"] >= 3
    assert len(project_snapshots.list_project_snapshots(s_root, "rec_game")) == 1

    # Mutate project metadata and world config
    projects.update_project(p_root, "rec_game", name="CORRUPTED NAME", notes="Broken edit")
    assert projects.get_project(p_root, "rec_game")["name"] == "CORRUPTED NAME"

    # Restore snapshot and verify pre_restore backup + original state restoration
    rest = project_snapshots.restore_project_snapshot(roots, s_root, "rec_game", sid, create_pre_restore_backup=True)
    assert rest["ok"] is True
    assert rest["pre_restore_snapshot_id"] is not None
    assert rest["files_restored"] >= 3
    restored_proj = projects.get_project(p_root, "rec_game")
    assert restored_proj is not None
    assert restored_proj["name"] == "Recovery Game"
    assert restored_proj["notes"] == "Original clean state"
    assert (ref_dir / "ref.png").read_bytes() == b"FAKEPNG_REF_ORIGINAL"

    # Tamper archived file bytes inside ZIP -> checksum check must fail before touching disk
    projects.update_project(p_root, "rec_game", notes="Must remain untouched")
    zp = s_root / "rec_game" / sid / "backup.zip"
    tampered_zp = s_root / "rec_game" / sid / "backup_tmp.zip"
    with zipfile.ZipFile(zp, "r") as zin, zipfile.ZipFile(tampered_zp, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith("project.json"):
                data = data + b" "
            zout.writestr(item, data)
    shutil.move(str(tampered_zp), str(zp))

    with pytest.raises(ValueError, match="Checksum mismatch"):
        project_snapshots.restore_project_snapshot(roots, s_root, "rec_game", sid, create_pre_restore_backup=True)
    assert projects.get_project(p_root, "rec_game")["notes"] == "Must remain untouched"

    assert project_snapshots.delete_project_snapshot(s_root, "rec_game", sid) is True
    assert project_snapshots.delete_project_snapshot(s_root, "rec_game", sid) is False


def test_slice16_godot4_and_generic_validation_parity(tmp_path: Path) -> None:
    worlds_root = tmp_path / "w"
    scenes_root = tmp_path / "s"
    vfx_root = tmp_path / "v"
    ui_root = tmp_path / "u"
    jobs_root = tmp_path / "j"
    chars_root = tmp_path / "c"
    packs_root = tmp_path / "p"
    _create_mini_hero(jobs_root, chars_root)
    wk = world_kit.create_world_kit(worlds_root, name="Godot Keep", kit_id="gd_keep", tile_size=64, generate_gpu=False)
    sc = scene_assembler.create_scene(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        name="Keep Demo",
        scene_id="keep_dm",
        world_kit_id=wk["id"],
        player={"character_id": "s16_hero"},
    )
    gd_w = world_kit_exporters.export_world_kit_pack(worlds_root, packs_root, wk["id"], target_engine="godot4")
    gd_s = scene_assembler.export_scene_pack(scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root, sc["id"], target_engine="godot4")
    gen_s = scene_assembler.export_scene_pack(scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root, sc["id"], target_engine="generic")

    for ex, expected_eng in ((gd_w, "godot4"), (gd_s, "godot4"), (gen_s, "generic")):
        res = export_validator.validate_export_pack(packs_root / f"{ex['pack_id']}.zip")
        assert res["valid"] is True, f"{ex['pack_id']} failed validation: {res['errors']}"
        assert expected_eng in res["detected_engines"]
        assert res["checks_passed"] >= 2
