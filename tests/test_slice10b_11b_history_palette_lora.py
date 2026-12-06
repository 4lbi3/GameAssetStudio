"""Unit & integration tests for Slice 10B (Multi-step Undo/Redo/History) & Slice 11B (Palette Lock, LoRA, UI/VFX scoping)."""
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

from scripts import studio  # noqa: E402
from studio_runtime import (  # noqa: E402
    ai_inpaint,
    directional_character,
    lora_trainer,
    projects,
    refinement,
    style_guide,
    version_history,
    vfx_kit,
)


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "chars",
        "worlds_root": tmp_path / "worlds",
        "vfx_root": tmp_path / "vfx",
        "ui_kits_root": tmp_path / "ui_kits",
        "dir_kits_root": tmp_path / "dir_kits",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def _make_sprite_png(path: Path, rgb: tuple[int, int, int], size: int = 128) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((24, 24, size - 24, size - 24), fill=(*rgb, 255))
    im.save(path, "PNG")
    return path.read_bytes()


def test_multistep_undo_redo_branch_restore_and_inpaint_base_sync(tmp_path: Path) -> None:
    roots = _make_roots(tmp_path)
    staged_root = tmp_path / "staged"
    jdir = roots["jobs_root"] / "20990101_000101_hist_still"
    still_p = jdir / "knight_concept_nvfp4_s1_rgba_128.png"
    orig_bytes = _make_sprite_png(still_p, (210, 75, 50), size=128)

    # Pre-approve original asset
    (jdir / "review.json").write_text(
        json.dumps({"assets": {"still:knight": {"state": "approved", "updated_by": "user"}}}),
        encoding="utf-8",
    )
    target = {"target_type": "job_still", "source_id": jdir.name, "item_id": "still:knight"}

    # Step 1: Refine (hue shift) -> records v000_original + v001_refine & resets approval
    ap1 = refinement.apply_target(roots, target, {"hue_shift": 90.0})
    v1_bytes = still_p.read_bytes()
    assert v1_bytes != orig_bytes
    assert ap1["approval_reset"] is True
    assert ap1["total_versions"] == 2
    assert ap1["current_version_id"].startswith("v001_")
    assert ap1["can_undo"] is True and ap1["can_redo"] is False
    rev_state = json.loads((jdir / "review.json").read_text(encoding="utf-8"))
    assert rev_state["assets"]["still:knight"]["state"] == "pending"

    # Step 2: AI Inpaint inside center mask -> records v002_ai_inpaint and creates _inpaint_base_*
    staged = ai_inpaint.stage_ai_edit(
        roots,
        staged_root,
        target,
        prompt="paint glowing sapphire gem",
        mask_rects=[{"x": 0.35, "y": 0.35, "w": 0.3, "h": 0.3}],
        simulate_offline=True,
    )
    ap2 = ai_inpaint.apply_staged_edit(roots, staged_root, staged["edit_id"])
    v2_bytes = still_p.read_bytes()
    assert v2_bytes != v1_bytes
    assert ap2["total_versions"] == 3
    assert ap2["current_version_id"].startswith("v002_")
    ctx = refinement._resolve_target_context(roots, target)
    assert (ctx["backup_dir"] / f"_inpaint_base_{still_p.name}").is_file()

    # Step 3: Refine outline on top of inpaint -> records v003_refine
    ap3 = refinement.apply_target(roots, target, {"outline_px": 2, "outline_color": "#112233"})
    v3_bytes = still_p.read_bytes()
    assert v3_bytes != v2_bytes
    assert ap3["total_versions"] == 4
    assert ap3["current_version_id"].startswith("v003_")

    # Undo v3 -> v2, then Undo v2 -> v1 (_inpaint_base_ must vanish on v1!)
    u1 = version_history.undo_target(roots, target)
    assert u1["undone"] is True and u1["current_version_id"].startswith("v002_")
    assert still_p.read_bytes() == v2_bytes
    assert (ctx["backup_dir"] / f"_inpaint_base_{still_p.name}").is_file()

    u2 = version_history.undo_target(roots, target)
    assert u2["undone"] is True and u2["current_version_id"].startswith("v001_")
    assert still_p.read_bytes() == v1_bytes
    assert not (ctx["backup_dir"] / f"_inpaint_base_{still_p.name}").is_file()

    # Redo v1 -> v2 restores pixels AND _inpaint_base_*, then Undo back to v1
    r1 = version_history.redo_target(roots, target)
    assert r1["redone"] is True and still_p.read_bytes() == v2_bytes
    assert (ctx["backup_dir"] / f"_inpaint_base_{still_p.name}").is_file()
    version_history.undo_target(roots, target)

    # Branch edit from v1 (saturation) must truncate forward v2/v3 redo history
    br = refinement.apply_target(roots, target, {"hue_shift": 90.0, "saturation": 1.6})
    assert br["can_redo"] is False
    assert br["total_versions"] == 3  # v000, v001, new branched v004
    br_bytes = still_p.read_bytes()

    # Direct restore to v000_original matches untouched original bytes cleanly
    rest = version_history.restore_version(roots, target, "v000_original")
    assert rest["restored"] is True and rest["current_version_id"] == "v000_original"
    assert still_p.read_bytes() == orig_bytes
    # Redo still works back to branch tip, and revert_target remains backward-compatible
    assert version_history.redo_target(roots, target)["can_redo"] is True
    version_history.redo_target(roots, target)
    assert still_p.read_bytes() == br_bytes
    rev = refinement.revert_target(roots, target)
    assert rev["can_revert"] is False
    assert still_p.read_bytes() == orig_bytes


def test_multistep_history_across_vfx_and_directional_clip(tmp_path: Path) -> None:
    roots = _make_roots(tmp_path)

    # 1. vfx_kit: trim -> color shift -> undo -> redo
    vk = vfx_kit.create_vfx_kit(
        roots["vfx_root"], name="Hist VFX", kit_id="hist_vfx", frame_count=8, frame_size=64, fps=12, loop=False, generate_gpu=False
    )
    vk["review_state"] = "approved"
    vfx_kit.save_vfx_kit_raw(roots["vfx_root"], vk)
    t_vfx = {"target_type": "vfx_kit", "source_id": "hist_vfx", "item_id": "hist_vfx"}

    ap1 = refinement.apply_target(roots, t_vfx, {"trim_end": 2, "fps": 20, "loop": True})
    assert ap1["frame_count"] == 6 and ap1["fps"] == 20 and ap1["loop"] is True
    assert vfx_kit.get_vfx_kit(roots["vfx_root"], "hist_vfx")["review_state"] == "pending"

    ap2 = refinement.apply_target(roots, t_vfx, {"trim_end": 4, "fps": 24, "hue_shift": 120.0})
    assert ap2["frame_count"] == 4 and ap2["fps"] == 24

    undone = version_history.undo_target(roots, t_vfx)
    assert undone["frame_count"] == 6 and undone["fps"] == 20 and undone["loop"] is True
    assert vfx_kit.get_vfx_kit(roots["vfx_root"], "hist_vfx")["review_state"] == "pending"

    undone0 = version_history.undo_target(roots, t_vfx)
    assert undone0["frame_count"] == 8 and undone0["fps"] == 12 and undone0["loop"] is False

    redone = version_history.redo_target(roots, t_vfx)
    assert redone["frame_count"] == 6 and redone["fps"] == 20

    # 2. directional_clip: drop frame -> outline -> undo
    dk = directional_character.create_directional_kit(
        roots["dir_kits_root"],
        roots["chars_root"],
        roots["jobs_root"],
        name="Hist Knight",
        kit_id="hist_knight",
        direction_mode="2dir",
        actions=["idle"],
        auto_mirror=False,
        anim_mode="fast_procedural",
        cell_size=64,
        generate_gpu=False,
    )
    assert dk["id"] == "hist_knight" and dk.get("clips")
    clip_rec = dk["clips"][0]
    orig_fc = int(clip_rec["frame_count"])
    t_clip = {"target_type": "directional_clip", "source_id": "hist_knight", "item_id": clip_rec["clip_name"]}
    refinement.apply_target(roots, t_clip, {"drop_frames": [min(3, orig_fc - 1)], "fps": 16})
    ap_c2 = refinement.apply_target(roots, t_clip, {"outline_px": 1, "fps": 18})
    assert ap_c2["frame_count"] == orig_fc and ap_c2["fps"] == 18
    u_c = version_history.undo_target(roots, t_clip)
    assert u_c["frame_count"] == orig_fc - 1 and u_c["fps"] == 16


def test_palette_lock_scoping_and_ui_dark_panel_synthesis() -> None:
    pal = ["#1A2233", "#E86A33", "#F4C95D", "#3FA7D6", "#F7EFE2"]
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Hot off-palette magenta left box, bright green right box, transparent top/bottom margins
    d.rectangle((8, 16, 30, 48), fill=(250, 20, 220, 255))
    d.rectangle((34, 16, 56, 48), fill=(30, 225, 110, 180))

    arr_orig = np.asarray(im, dtype=np.uint8)
    locked_full = style_guide.apply_palette_lock(im, pal, 1.0, dither=False)
    arr_full = np.asarray(locked_full, dtype=np.uint8)

    # Alpha channel & transparent pixels stay 100% bit-exact
    assert np.array_equal(arr_full[:, :, 3], arr_orig[:, :, 3])
    assert (arr_full[arr_full[:, :, 3] == 0] == 0).all()

    pal_tuples = {(26, 34, 51), (232, 106, 51), (244, 201, 93), (63, 167, 214), (247, 239, 226)}
    fg_colors = {tuple(int(c) for c in px) for px in arr_full[arr_full[:, :, 3] > 0][:, :3]}
    assert fg_colors.issubset(pal_tuples)

    # Partial strength 0.5 stays between original and snapped palette color
    locked_half = style_guide.apply_palette_lock(im, pal, 0.5, dither=False)
    arr_half = np.asarray(locked_half, dtype=np.uint8)
    assert tuple(int(c) for c in arr_half[32, 16, :3]) != tuple(int(c) for c in arr_orig[32, 16, :3])
    assert tuple(int(c) for c in arr_half[32, 16, :3]) not in pal_tuples

    # Ordered Bayer dither still maps 100% to palette colors at strength=1.0
    locked_dither = style_guide.apply_palette_lock(im, pal, 1.0, dither=True)
    arr_d = np.asarray(locked_dither, dtype=np.uint8)
    assert {tuple(int(c) for c in px) for px in arr_d[arr_d[:, :, 3] > 0][:, :3]}.issubset(pal_tuples)

    # UI panel_bg must synthesize dark subtle surface for single-dark palettes instead of bright #E86A33
    ds = style_guide.apply_project_ui_defaults(
        {"id": "coastal", "palette": pal, "style_guide": {"enabled": True}},
        None,
    )
    assert ds is not None
    assert ds["palette"]["panel_bg_deep"] == "#1A2233"
    assert ds["palette"]["panel_bg"] != "#E86A33"
    r, g, b = style_guide._hex_to_rgb(ds["palette"]["panel_bg"])
    assert style_guide._rgb_luma((r, g, b)) <= 0.35

    # Tile & VFX directives omit concrete `materials:` noun list; still retains it + lora + palette_lock_ops
    proj = {
        "id": "scoping_proj",
        "name": "Scoping Test",
        "palette": pal,
        "style_guide": {
            "art_direction": "painterly cel art",
            "materials": "weathered driftwood and brass",
            "palette_lock_strength": 0.65,
            "lora_name": "coastal_style_v1.safetensors",
            "lora_strength": 0.8,
        },
    }
    d_tile = style_guide.compile_style_directives(proj, asset_category="world_tile")
    d_vfx = style_guide.compile_style_directives(proj, asset_category="vfx")
    d_still = style_guide.compile_style_directives(proj, asset_category="still")
    assert "driftwood" not in d_tile["positive_suffix"]
    assert "driftwood" not in d_vfx["positive_suffix"]
    assert "driftwood" in d_still["positive_suffix"]
    assert d_still["palette_lock_ops"]["strength"] == 0.65
    assert d_still["style_lora"] == {"name": "coastal_style_v1.safetensors", "strength": 0.8}


def test_lora_graph_chaining_capabilities_and_dataset_export(tmp_path: Path) -> None:
    # 1. Graph node chaining in studio.build_concept_prompt & build_edit_2511_prompt
    lora_spec = {"name": "custom_coastal_v1.safetensors", "strength": 0.85}
    g_concept = studio.build_concept_prompt(
        "crate", "blurry", 1, 8, 768, 768, "p", quant="nvfp4", style_lora=lora_spec
    )
    assert g_concept["4b"]["class_type"] == "LoraLoaderModelOnly"
    assert g_concept["4b"]["inputs"]["lora_name"] == "custom_coastal_v1.safetensors"
    assert g_concept["4b"]["inputs"]["strength_model"] == pytest.approx(0.85)
    assert g_concept["5"]["inputs"]["model"] == ["4b", 0]

    g_edit = studio.build_edit_2511_prompt(
        ["ref1.png"], "crate", "blurry", 1, "q4", 8, False, 768, 768, "p", style_lora=lora_spec
    )
    assert g_edit["6b"]["class_type"] == "LoraLoaderModelOnly"
    assert g_edit["6b"]["inputs"]["lora_name"] == "custom_coastal_v1.safetensors"
    assert g_edit["40"]["inputs"]["model"] == ["6b", 0]

    # 2. LoRA discovery & capabilities
    loras_dir = tmp_path / "loras"
    loras_dir.mkdir(parents=True)
    (loras_dir / "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors").write_bytes(b"builtin")
    (loras_dir / "my_custom_pixel_style.safetensors").write_bytes(b"custom")
    listed = lora_trainer.list_available_loras(loras_dir)
    assert len(listed) == 2
    by_name = {x["name"]: x for x in listed}
    assert by_name["Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"]["builtin"] is True
    assert by_name["my_custom_pixel_style.safetensors"]["builtin"] is False

    caps = lora_trainer.inspect_lora_training_capabilities(loras_dir)
    assert caps["ok"] is True
    assert len(caps["custom_loras"]) == 1
    assert "ai-toolkit" in caps["recommended_trainer"]

    # 3. Project LoRA training dataset curation + captions + YAML + ZIP
    roots = _make_roots(tmp_path)
    proj = projects.create_project(
        roots["projects_root"],
        name="Coastal Dataset Game",
        project_id="coastal_ds",
        palette=["#1A2233", "#E86A33", "#3FA7D6"],
        style_guide={"art_direction": "clean coastal cel art", "shading_style": "cel_shaded"},
    )
    jdir = roots["jobs_root"] / "20990101_000202_ds_job"
    still_p = jdir / "lantern_concept_nvfp4_s1_rgba_128.png"
    _make_sprite_png(still_p, (232, 106, 51), size=128)
    (jdir / "review.json").write_text(
        json.dumps({"assets": {"still:lantern_concept_nvfp4_s1": {"state": "approved"}}}),
        encoding="utf-8",
    )
    projects.attach_job_to_project(roots["projects_root"], "coastal_ds", jdir.name)
    projects.save_project_style_reference_image(
        roots["projects_root"],
        "coastal_ds",
        filename="hero_ref.png",
        png_bytes=_make_sprite_png(tmp_path / "tmp_ref.png", (63, 167, 214), size=96),
        label="Hero Ref",
        role="character",
    )
    latest = projects.get_project(roots["projects_root"], "coastal_ds")
    assert latest is not None

    ds_res = lora_trainer.prepare_project_lora_dataset(
        latest, roots, tmp_path / "lora_ds_out", trigger_token="coastcel", resolution=512
    )
    assert ds_res["sample_count"] == 2
    assert ds_res["trigger_token"] == "coastcel"
    zip_p = Path(ds_res["zip_path"])
    assert zip_p.is_file()
    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
        assert "dataset_manifest.json" in names
        assert "train_config_aitoolkit.yaml" in names
        assert any(n.startswith("images/") and n.endswith(".png") for n in names)
        txt_files = [n for n in names if n.startswith("images/") and n.endswith(".txt")]
        assert len(txt_files) == 2
        cap = zf.read(txt_files[0]).decode("utf-8")
        assert "coastcel" in cap and "clean coastal cel art" in cap
