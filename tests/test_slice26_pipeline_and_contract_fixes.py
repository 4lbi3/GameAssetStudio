"""Regression tests for Slice 26 — Prompt Sabotage, Pipeline Contracts, Snapshot/LoRA Integrity & Export Validator."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = STUDIO_ROOT / "scripts"
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_vfx_kit  # noqa: E402
import studio  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    character_identity,
    export_validator,
    lora_trainer,
    material_maps,
    pack_spritesheet,
    project_snapshots,
    projects,
    refinement,
    style_guide,
    version_history,
    vfx_kit,
    world_kit,
)


def _rgba_sprite(path: Path, size: tuple[int, int] = (96, 96), fill=(210, 120, 45, 255)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    # Dark ink outline + vibrant body
    draw.rectangle((16, 16, size[0] - 17, size[1] - 17), fill=(12, 12, 14, 255))
    draw.rectangle((22, 22, size[0] - 23, size[1] - 23), fill=fill)
    im.save(path, "PNG")
    return path


def test_vfx_prompt_uses_single_centered_isolated_and_style_guide_strips_scenery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p_root = tmp_path / "projects"
    v_root = tmp_path / "vfx_kits"
    j_root = tmp_path / "jobs"
    c_root = tmp_path / "characters"
    w_root = tmp_path / "worlds"
    u_root = tmp_path / "ui_kits"
    d_root = tmp_path / "dir_kits"
    for p in (p_root, v_root, j_root, c_root, w_root, u_root, d_root):
        p.mkdir(parents=True, exist_ok=True)

    proj = projects.create_project(
        p_root,
        name="Ruins VFX Test",
        project_id="ruins_vfx",
        style_guide={
            "art_direction": "painted ruined cathedral courtyard, bold cel brushwork",
            "shading_style": "cel_shaded",
        },
    )
    vk = vfx_kit.create_vfx_kit(
        v_root,
        name="Flame Nova",
        kit_id="flame_nova",
        project_id=proj["id"],
        blend_mode="additive",
        effect_type="burst",
        prompt="blazing orange fire ring",
        generate_gpu=False,
    )

    roots = {
        "projects_root": p_root,
        "vfx_root": v_root,
        "jobs_root": j_root,
        "chars_root": c_root,
        "worlds_root": w_root,
        "ui_kits_root": u_root,
        "dir_kits_root": d_root,
    }
    dv = style_guide.compile_style_directives(proj, asset_category="vfx", roots=roots)
    assert "ruined" not in dv["positive_prefix"].lower()
    assert "sprite sheet" in dv["negative_append"].lower()
    dui = style_guide.compile_style_directives(proj, asset_category="ui_icon", roots=roots)
    assert "courtyard" not in dui["positive_prefix"].lower()

    captured: dict = {}

    def _fake_batch(argv: list[str]) -> None:
        mpath = Path(argv[0])
        captured["manifest"] = json.loads(mpath.read_text(encoding="utf-8"))
        # Write fake hero cutout so downstream lookup doesn't run further
        out_dir = Path(captured["manifest"]["stills"][0]["out"])
        _rgba_sprite(out_dir / "hero_vfx_concept_nvfp4_s13101.png", (256, 256))
        captured["manifest_only"] = True
        raise RuntimeError("stop_after_manifest")

    monkeypatch.setattr(generate_vfx_kit, "VFX_ROOT", v_root)
    monkeypatch.setattr(generate_vfx_kit, "PROJECTS_ROOT", p_root)
    monkeypatch.setattr(generate_vfx_kit, "JOBS_ROOT", j_root)
    monkeypatch.setattr(generate_vfx_kit, "CHARACTERS_ROOT", c_root)
    monkeypatch.setattr(generate_vfx_kit, "WORLDS_ROOT", w_root)
    monkeypatch.setattr(generate_vfx_kit, "UI_KITS_ROOT", u_root)
    monkeypatch.setattr(generate_vfx_kit, "DIR_KITS_ROOT", d_root)
    monkeypatch.setattr(generate_vfx_kit, "_run_studio_batch", _fake_batch)

    with pytest.raises(RuntimeError, match="stop_after_manifest"):
        generate_vfx_kit.run_generation(vk["id"])

    st = captured["manifest"]["stills"][0]
    assert "rawPrompt" not in st
    assert "sprite sheet" not in st["prompt"].lower()
    assert "single centered isolated" in st["prompt"].lower()
    assert "sprite sheet" in st["negative"].lower()


def test_studio_qwen_edit_scaling_negative_denoise_klein_matte_and_clone_guard(tmp_path: Path) -> None:
    # 1. prepare_reference_image defaults to #1B1E24 matte
    src_p = _rgba_sprite(tmp_path / "hero.png", (64, 64))
    ref_im = studio.prepare_reference_image(src_p, target_size=128)
    assert ref_im.getpixel((0, 0)) == (27, 30, 36)

    # 2. build_edit_2511_prompt scales ALL refs, omits refs from negative node 31, and respects lock_layout denoise
    g_var = studio.build_edit_2511_prompt(
        ["r1.png", "r2.png", "r3.png"],
        "pose",
        "bad",
        42,
        "q6",
        20,
        True,
        768,
        768,
        "p",
    )
    assert g_var["20"]["class_type"] == "FluxKontextImageScale"
    assert g_var["20_1"]["class_type"] == "FluxKontextImageScale"
    assert g_var["20_2"]["class_type"] == "FluxKontextImageScale"
    assert g_var["30"]["inputs"]["image2"] == ["20_1", 0]
    assert g_var["30"]["inputs"]["image3"] == ["20_2", 0]
    assert "image1" not in g_var["31"]["inputs"]
    assert "image2" not in g_var["31"]["inputs"]
    assert g_var["40"]["inputs"]["denoise"] == pytest.approx(0.62)

    g_style = studio.build_edit_2511_prompt(
        ["r1.png"], "pose", "bad", 42, "q6", 20, False, 768, 768, "p", denoise=0.78
    )
    assert g_style["40"]["inputs"]["denoise"] == pytest.approx(0.78)

    g_cond = studio.build_edit_2511_from_cond_prompt(
        "p.pt", "n.pt", ["r1.png"], 42, "q4", 8, True, 512, 512, "p"
    )
    assert g_cond["40"]["inputs"]["denoise"] == pytest.approx(0.62)

    # 3. build_flux2_fast_prompt uses bicubic upscaler
    g_fast = studio.build_flux2_fast_prompt(["r1.png"], "knight", 11, 4, 512, 512, "f")
    assert g_fast["21"]["inputs"]["upscale_method"] == "bicubic"

    # 4. #1B1E24 flood-fill in both cutout_black_flood and pack_spritesheet._black_flood_alpha
    matte_im = Image.new("RGB", (96, 96), (27, 30, 36))
    ImageDraw.Draw(matte_im).ellipse((24, 24, 72, 72), fill=(210, 140, 55))
    raw_matte = tmp_path / "matte_raw.png"
    out_matte = tmp_path / "matte_cut.png"
    matte_im.save(raw_matte, "PNG")
    studio.cutout_black_flood(raw_matte, out_matte, export_size=64, pad_margin=4)
    with Image.open(out_matte) as cut_im:
        assert cut_im.getpixel((0, 0))[3] == 0
        assert cut_im.getpixel((32, 32))[3] == 255
    alpha_arr = pack_spritesheet._black_flood_alpha(matte_im)
    assert alpha_arr[0, 0] == 0 and alpha_arr[48, 48] == 255

    # 5. Clone-Guard flags silhouette clone even if recolored (OR at IoU >= 0.75)
    c1 = _rgba_sprite(tmp_path / "c1.png", (128, 128), fill=(230, 60, 40, 255))
    c2 = _rgba_sprite(tmp_path / "c2.png", (128, 128), fill=(40, 180, 230, 255))
    cm = studio._compute_style_clone_metrics(c1, c2)
    assert cm["cloned"] is True and cm["mask_iou"] >= 0.75


def test_world_brief_regex_and_character_non_ink_color_signature(tmp_path: Path) -> None:
    d_river = world_kit.suggest_world_kit_from_brief("sunlit riverside ruin with moss stones")
    assert d_river["perspective"] == "top_down"
    d_poison = world_kit.suggest_world_kit_from_brief("toxic poison swamp")
    assert d_poison["perspective"] == "top_down"
    d_roof = world_kit.suggest_world_kit_from_brief("rainy brass rooftop alley")
    assert d_roof["perspective"] == "top_down"
    d_side = world_kit.suggest_world_kit_from_brief("16-bit side-scroller crystal cavern")
    assert d_side["perspective"] == "side_scroller"

    # Character with heavy dark outline ink (60%+ dark pixels) still extracts body color in dominant_rgb
    heavy_ink = tmp_path / "heavy_ink.png"
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rectangle((10, 10, 89, 89), fill=(10, 10, 12, 255))  # 6400 dark ink px
    draw.rectangle((30, 30, 69, 69), fill=(220, 110, 40, 255))  # 1600 orange body px (20% of fg)
    im.save(heavy_ink, "PNG")
    sig = character_identity.extract_hero_color_signature(heavy_ink)
    assert sig["dominant_rgb"], "dominant_rgb must not be empty"
    assert max(sig["dominant_rgb"][0]) > 150


def test_refinement_defringe_no_wrap_glow_preserve_levels_and_stale_material_cleanup(tmp_path: Path) -> None:
    # 1. _defringe_rgba must NOT wrap opposite edge pixels and must preserve bright saturated glow
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    arr[:, 12:, :3] = (20, 220, 60)
    arr[:, 12:, 3] = 255
    arr[8, 0, :3] = (10, 20, 30)
    arr[8, 0, 3] = 120  # Semi-transparent at x=0 (must NOT pull from x=15)
    arr[8, 11, :3] = (255, 220, 30)  # Saturated bright gold rim glow next to green interior
    arr[8, 11, 3] = 180
    def_out = refinement._defringe_rgba(arr, 1.0)
    assert def_out[8, 0, 1] < 100
    assert def_out[8, 11, 0] > 200  # Gold glow preserved!

    # 2. normalize_refinement_ops preserves black_point, white_point, tint and applies levels
    ops = refinement.normalize_refinement_ops({"blackPoint": 25, "whitePoint": 220, "tint": 0.4})
    assert ops["black_point"] == 25 and ops["white_point"] == 220 and ops["tint"] == pytest.approx(0.4)
    src_im = Image.new("RGBA", (32, 32), (80, 120, 160, 255))
    graded = refinement.apply_image_refinements(src_im, ops)
    assert graded.getpixel((16, 16))[:3] != (80, 120, 160)

    # 3. Stale _materials invalidated on apply & revert; approved version status preserved on restore
    j_root = tmp_path / "jobs"
    jdir = j_root / "20990101_000001_ref"
    still = _rgba_sprite(jdir / "knight_concept_nvfp4_s1_rgba_96.png")
    (jdir / "review.json").write_text(json.dumps({"assets": {"still:knight": {"state": "approved"}}}), encoding="utf-8")
    roots = {"jobs_root": j_root}
    target = {"target_type": "job_still", "source_id": jdir.name, "item_id": "still:knight"}
    ctx = refinement._resolve_target_context(roots, target)
    mat_dir = material_maps._material_sidecar_dir(ctx)
    mat_dir.mkdir(parents=True, exist_ok=True)
    (mat_dir / "knight_normal.png").write_bytes(b"stale")

    refinement.apply_target(roots, target, {"hue_shift": 45.0})
    assert not mat_dir.exists()
    # Restoring v000_original (which had state=approved) preserves approved status
    rest = version_history.restore_version(roots, target, "v000_original")
    assert rest["approval_reset"] is False
    rev_after = json.loads((jdir / "review.json").read_text(encoding="utf-8"))
    assert rev_after["assets"]["still:knight"]["state"] == "approved"
    assert still.is_file()


def test_lora_caption_and_project_snapshot_linked_characters_and_orphan_prune(tmp_path: Path) -> None:
    p_root = tmp_path / "projects"
    c_root = tmp_path / "characters"
    j_root = tmp_path / "jobs"
    s_root = tmp_path / "snapshots"
    for p in (p_root, c_root, j_root, s_root):
        p.mkdir(parents=True, exist_ok=True)

    hero_src = _rgba_sprite(j_root / "20990101_000100_knight" / "20261123_paladin_concept_nvfp4_s9601_rgba_384.png")
    (hero_src.parent / "review.json").write_text(
        json.dumps({"assets": {"still:20261123_paladin_concept_nvfp4_s9601": {"state": "approved"}}}),
        encoding="utf-8",
    )
    proj = projects.create_project(
        p_root,
        name="Cel Paladin",
        project_id="cel_pal",
        palette=["#112233", "#EE8822"],
        style_guide={"art_direction": "hand painted cel style"},
    )
    projects.attach_job_to_project(p_root, proj["id"], hero_src.parent.name)
    cid = character_identity.save_character_identity(
        c_root,
        {"name": "Sir Aurelius", "character_id": "sir_aurelius", "species_archetype": "humanoid"},
        hero_src,
    )["character_id"]
    projects.attach_character_to_project(p_root, proj["id"], cid)
    ref_p = projects.save_project_style_reference_image(
        p_root, proj["id"], filename="ref_a.png", png_bytes=hero_src.read_bytes(), label="Ref A", role="character"
    )
    assert Path(ref_p["saved_path"]).is_file()

    # LoRA caption has single trigger token, clean subject (no nvfp4/s9601/rgba leaks), and multi-bucket YAML
    roots = {"projects_root": p_root, "chars_root": c_root, "jobs_root": j_root}
    proj_latest = projects.get_project(p_root, proj["id"])
    assert proj_latest is not None
    ds = lora_trainer.prepare_project_lora_dataset(proj_latest, roots, tmp_path / "lora_out", trigger_token="celpal", resolution=1024)
    manifest_doc = json.loads(Path(ds["manifest_path"]).read_text(encoding="utf-8"))
    cap_txt = next(r["caption"] for r in manifest_doc["samples"] if "job:" in r["source"])
    assert cap_txt.count("celpal") == 1
    assert "nvfp4" not in cap_txt and "s9601" not in cap_txt and "384" not in cap_txt and "20261123" not in cap_txt
    yaml_txt = Path(ds["yaml_path"]).read_text(encoding="utf-8")
    assert "[256, 384, 512, 768, 1024]" in yaml_txt and "mask_loss: true" in yaml_txt and "cache_latents_to_disk: true" in yaml_txt

    # Snapshot backs up linked_characters and prunes orphan style_refs added after snapshot
    snap = project_snapshots.create_project_snapshot(roots, s_root, proj["id"], label="base", include_assets=True)
    snap_id = snap["snapshot"]["snapshot_id"]
    with zipfile.ZipFile(s_root / proj["id"] / snap_id / "backup.zip", "r") as zf:
        znames = set(zf.namelist())
        assert f"characters/{cid}/identity.json" in znames
    orphan_ref = p_root / proj["id"] / "style_refs" / "orphan_extra.png"
    orphan_ref.write_bytes(hero_src.read_bytes())
    assert orphan_ref.is_file()
    # Remove character identity on disk, then restore snapshot
    (c_root / cid / "identity.json").unlink()
    project_snapshots.restore_project_snapshot(roots, s_root, proj["id"], snap_id)
    assert (c_root / cid / "identity.json").is_file()
    assert not orphan_ref.is_file()


def test_export_validator_catches_corrupt_png_oob_atlas_roughness_spec_srgb_and_edge_wang(tmp_path: Path) -> None:
    bad_zip = tmp_path / "bad_export.zip"
    valid_png = _rgba_sprite(tmp_path / "albedo.png", (64, 64))
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("textures/albedo.png", valid_png.read_bytes())
        zf.writestr("textures/broken.png", b"NOT_A_PNG")
        zf.writestr(
            "resources/frames.tres",
            '[gd_resource type="SpriteFrames" load_steps=2 format=3]\n'
            '[ext_resource type="Texture2D" path="res://textures/albedo.png" id="1_albedo"]\n'
            '[sub_resource type="AtlasTexture" id="Atlas_oob"]\n'
            'atlas = ExtResource("1_albedo")\n'
            'region = Rect2(48, 0, 32, 32)\n'
            '[resource]\n'
            'animations = [{"frames": [{"texture": SubResource("Atlas_oob")}]}]\n',
        )
        zf.writestr(
            "materials/bad_mat.tres",
            '[gd_resource type="CanvasTexture" load_steps=2 format=3]\n'
            '[ext_resource type="Texture2D" path="res://textures/relic_roughness.png" id="1_rough"]\n'
            '[sub_resource type="CanvasTexture" id="CT_bad"]\n'
            'specular_texture = ExtResource("1_rough")\n',
        )
        zf.writestr(
            "unity/Assets/relic_Normal.png.meta",
            "fileFormatVersion: 2\nguid: 0123456789abcdef0123456789abcdef\nTextureImporter:\n  sRGBTexture: 1\n",
        )
        zf.writestr(
            "tiled/bad_edge.tsx",
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<tileset version="1.10" name="bad" tilewidth="64" tileheight="64" tilecount="1" columns="1">\n'
            ' <image source="../textures/albedo.png" width="64" height="64"/>\n'
            ' <wangsets><wangset name="t" type="edge" tile="-1">'
            '  <wangtile tileid="0" wangid="1,1,0,0,0,0,0,0"/>'
            ' </wangset></wangsets>\n'
            '</tileset>\n',
        )
        zf.writestr("scripts/empty.gd", "   \n")
        zf.writestr("shaders/bad.gdshader", "render_mode unshaded;\n")

    res = export_validator.validate_export_pack(bad_zip)
    assert res["valid"] is False
    joined = "\n".join(res["errors"])
    assert "corrupt or unreadable PNG" in joined
    assert "AtlasTexture Rect2" in joined
    assert "raw roughness map" in joined
    assert "sRGBTexture: 0" in joined
    assert "corner slots 1,3,5,7" in joined
    assert "empty GDScript" in joined
    assert "shader_type" in joined


def test_mcp_and_ui_contracts_walk_cycle_timeout_and_profile_cutouts() -> None:
    assert mcp_server.HTTP_TIMEOUT >= 300.0
    anim_tool = next(t for t in mcp_server.TOOLS if t["name"] == "animate_sprite")
    assert "walk_cycle" in anim_tool["inputSchema"]["properties"]["preset"]["enum"]

    html = (STUDIO_ROOT / "studio_ui" / "index.html").read_text(encoding="utf-8")
    assert '<option value="walk_cycle">' in html
    assert '<option value="rembg">' not in html
    assert '<option value="colorkey">' not in html
    assert '<option value="black_flood">' in html
