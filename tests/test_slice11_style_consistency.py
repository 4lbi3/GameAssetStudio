"""Slice 11 tests for Project-Wide Art Style Bible, Reference Library & Consistency QA."""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from studio_runtime import (
    directional_character,
    projects,
    style_guide,
    ui_kit,
    vfx_kit,
    world_kit,
)


def _png_bytes(color: tuple[int, int, int, int], size: int = 96) -> bytes:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((12, 12, size - 12, size - 12), fill=color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def test_style_guide_normalization_and_color_phrases() -> None:
    norm = style_guide.normalize_style_guide({
        "artDirection": "  sunlit cel-shaded adventure 2D game art  ",
        "shadingStyle": "CEL_SHADED",
        "lineStyle": "crisp_dark_ink",
        "outlinePx": 9,
        "outlineMode": "outer",
        "outlineColor": "#1a2233",
        "paletteLockStrength": 1.7,
        "useStyleReferences": True,
    })
    assert norm["art_direction"] == "sunlit cel-shaded adventure 2D game art"
    assert norm["shading_style"] == "cel_shaded"
    assert norm["line_style"] == "crisp_dark_ink"
    assert norm["outline_px"] == 4
    assert norm["outline_color"] == "#1A2233"
    assert norm["palette_lock_strength"] == 1.0

    with pytest.raises(ValueError, match="line_style"):
        style_guide.normalize_style_guide({"line_style": "invalid_line"})
    with pytest.raises(ValueError, match="shading_style"):
        style_guide.normalize_style_guide({"shading_style": "invalid_shade"})

    assert "orange" in style_guide.hex_to_color_phrase("#E86A33")
    assert "blue" in style_guide.hex_to_color_phrase("#3FA7D6") or "cyan" in style_guide.hex_to_color_phrase("#3FA7D6")
    assert "charcoal" in style_guide.hex_to_color_phrase("#1A2233") or "navy" in style_guide.hex_to_color_phrase("#1A2233")


def test_compile_directives_category_scoping_and_prompt_injection() -> None:
    proj = {
        "id": "coastal_proj",
        "name": "Coastal Adventure",
        "perspective": "top_down",
        "palette": ["#1A2233", "#E86A33", "#F4C95D", "#3FA7D6"],
        "style_guide": {
            "enabled": True,
            "art_direction": "sunlit cel-shaded coastal 2D game art",
            "lighting": "warm top-left key light",
            "proportions": "1:5 stylized chunky hero proportions",
            "materials": "matte painted timber and woven canvas",
            "line_style": "crisp_dark_ink",
            "shading_style": "cel_shaded",
            "outline_px": 2,
            "outline_mode": "outer",
            "outline_color": "#1A2233",
            "negative_guardrails": "neon cyberpunk, photorealistic",
            "style_strength": "strict",
            "camera_notes": "overhead 3/4 RPG camera",
        },
    }

    d_still = style_guide.compile_style_directives(proj, asset_category="still")
    assert d_still["active"] is True
    assert d_still["outline_ops"]["outline_px"] == 2
    assert "proportions:" in d_still["positive_suffix"]
    assert "lighting:" in d_still["positive_suffix"]
    assert "overhead 3/4 RPG camera" in d_still["positive_suffix"]

    d_tile = style_guide.compile_style_directives(proj, asset_category="world_tile")
    assert d_tile["perspective"] == "top_down"
    assert d_tile["outline_ops"]["outline_px"] == 0
    assert "proportions:" not in d_tile["positive_suffix"]

    d_vfx = style_guide.compile_style_directives(proj, asset_category="vfx")
    assert d_vfx["outline_ops"]["outline_px"] == 0
    assert "proportions:" not in d_vfx["positive_suffix"]

    d_prop = style_guide.compile_style_directives(proj, asset_category="world_prop")
    assert d_prop["outline_ops"]["outline_px"] == 2
    assert "proportions:" not in d_prop["positive_suffix"]

    p_ref, n_ref = style_guide.inject_style_into_prompt(
        "wooden supply crate", "blurry", d_still, using_style_refs=True
    )
    assert "do NOT copy Image 1's subject" in p_ref
    assert "sunlit cel-shaded coastal 2D game art" in p_ref
    assert "neon cyberpunk" in n_ref
    # Idempotent repeat injection
    p_ref2, n_ref2 = style_guide.inject_style_into_prompt(
        p_ref, n_ref, d_still, using_style_refs=True
    )
    assert p_ref2.count("do NOT copy Image 1's subject") == 1
    assert n_ref2.count("neon cyberpunk") == 1


def test_project_style_guide_persistence_and_uploaded_reference_resolution(tmp_path: Path) -> None:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "chars",
        "worlds_root": tmp_path / "worlds",
        "vfx_root": tmp_path / "vfx",
        "ui_kits_root": tmp_path / "ui",
        "dir_kits_root": tmp_path / "dir",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)

    created = projects.create_project(
        roots["projects_root"],
        name="Coastal Guild",
        project_id="coastal_guild",
        perspective="top_down",
        palette=["#1A2233", "#E86A33", "#F4C95D"],
        style_guide={
            "art_direction": "painterly cel-shaded island fantasy",
            "outline_px": 2,
            "outline_color": "#1A2233",
        },
    )
    assert created["style_guide"]["art_direction"] == "painterly cel-shaded island fantasy"
    assert created["style_guide"]["outline_px"] == 2

    saved_ref = projects.save_project_style_reference_image(
        roots["projects_root"],
        "coastal_guild",
        filename="AnchorHero.png",
        png_bytes=_png_bytes((232, 106, 51, 255)),
        label="Harbor Anchor",
        role="character",
    )
    reloaded = projects.get_project(roots["projects_root"], "coastal_guild")
    assert reloaded is not None
    assert len(reloaded["references"]) == 1
    assert reloaded["references"][0]["role"] == "character"

    resolved = style_guide.resolve_project_reference_paths(reloaded, roots)
    assert len(resolved) == 1
    assert Path(saved_ref["saved_path"]).resolve() == resolved[0].resolve()


def test_apply_project_ui_and_vfx_defaults() -> None:
    proj = {
        "id": "ui_vfx_test",
        "palette": ["#1A2233", "#253147", "#E86A33", "#3FA7D6", "#F7EFE2"],
        "style_guide": {"enabled": True, "shading_style": "pixel_clustered"},
    }
    ds = style_guide.apply_project_ui_defaults(proj, {"scale": 1.15})
    assert ds is not None
    assert ds["palette"]["panel_bg_deep"] == "#1A2233"
    assert ds["palette"]["text_primary"] == "#F7EFE2"
    assert ds["palette"]["accent_gold"] in {"#E86A33", "#3FA7D6"}
    assert ds["geometry_style"] == "pixel_crisp"
    assert ds["scale"] == 1.15

    p_col, s_col = style_guide.apply_project_vfx_defaults(
        proj, "#38BDF8", "#FDE68A", explicit_primary=False, explicit_secondary=False
    )
    assert p_col != "#38BDF8"
    assert p_col in proj["palette"] and s_col in proj["palette"]

    p_exp, s_exp = style_guide.apply_project_vfx_defaults(
        proj, "#FF00AA", "#11FF99", explicit_primary=True, explicit_secondary=True
    )
    assert (p_exp, s_exp) == ("#FF00AA", "#11FF99")


def test_project_consistency_qa_detects_aligned_vs_drifted_assets(tmp_path: Path) -> None:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "chars",
        "worlds_root": tmp_path / "worlds",
        "vfx_root": tmp_path / "vfx",
        "ui_kits_root": tmp_path / "ui",
        "dir_kits_root": tmp_path / "dir",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)

    proj = projects.create_project(
        roots["projects_root"],
        name="Audit Game",
        project_id="audit_game",
        palette=["#1A2233", "#E86A33", "#F4C95D", "#3FA7D6", "#F7EFE2"],
        style_guide={"art_direction": "warm coastal cel-shaded 2D sprites"},
    )

    # Create a job with 1 palette-aligned asset and 1 glaring neon-magenta/green off-palette asset
    jid = "20990101_000010_audit"
    jdir = roots["jobs_root"] / jid
    jdir.mkdir(parents=True, exist_ok=True)
    aligned_png = jdir / "courier_concept_nvfp4_s1_rgba_128.png"
    drifted_png = jdir / "neon_outlier_concept_nvfp4_s2_rgba_128.png"
    aligned_png.write_bytes(_png_bytes((232, 106, 51, 255), size=128))
    drifted_png.write_bytes(_png_bytes((255, 0, 220, 255), size=128))
    projects.attach_job_to_project(roots["projects_root"], "audit_game", jid)

    # Link an offline world kit & ui kit matching palette
    wk = world_kit.create_world_kit(
        roots["worlds_root"],
        name="Audit Coast",
        kit_id="audit_coast",
        project_id="audit_game",
        perspective="top_down",
        generate_gpu=False,
    )
    projects.attach_world_kit_to_project(roots["projects_root"], "audit_game", wk["id"])

    uk = ui_kit.create_ui_kit(
        roots["ui_kits_root"],
        presets_dir=Path(__file__).resolve().parent.parent / "profiles" / "ui_presets",
        name="Audit UI",
        kit_id="audit_ui",
        project_id="audit_game",
        design_system_overrides=style_guide.apply_project_ui_defaults(proj, None),
        generate_icons=False,
    )
    projects.attach_ui_kit_to_project(roots["projects_root"], "audit_game", uk["id"])

    latest_proj = projects.get_project(roots["projects_root"], "audit_game")
    assert latest_proj is not None
    report = style_guide.analyze_project_consistency(latest_proj, roots)
    assert report["asset_count"] >= 4
    assert "still" in report["categories_covered"]
    assert "world_tile" in report["categories_covered"]

    by_id = {a["asset_id"]: a for a in report["assets"]}
    al_rec = by_id[f"{jid}/courier_concept_nvfp4_s1_rgba_128.png"]
    dr_rec = by_id[f"{jid}/neon_outlier_concept_nvfp4_s2_rgba_128.png"]
    assert al_rec["score"] > dr_rec["score"]
    assert al_rec["palette_distance"] < dr_rec["palette_distance"]
    assert "palette_drift" in dr_rec["flags"]


def test_style_clone_guard_and_subject_first_prompting(tmp_path: Path) -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import studio  # noqa: PLC0415

    directives = style_guide.compile_style_directives(
        {
            "id": "sg_order",
            "name": "Order Check",
            "perspective": "top_down",
            "palette": ["#1A2233", "#E86A33", "#F4C95D"],
            "style_guide": {
                "enabled": True,
                "art_direction": "cel-shaded coastal 2D art",
                "shading_style": "cel_shaded",
                "outline_px": 2,
            },
        },
        asset_category="still",
    )
    inj_p, _ = style_guide.inject_style_into_prompt(
        "small stone lighthouse shrine tower", "", directives, using_style_refs=True
    )
    assert inj_p.startswith("small stone lighthouse shrine tower")
    assert inj_p.index("small stone lighthouse shrine tower") < inj_p.index("Image 1")
    inj_p2, _ = style_guide.inject_style_into_prompt(inj_p, "", directives, using_style_refs=True)
    assert inj_p2.count("do NOT copy Image 1's subject") == 1

    stripped = studio._strip_image1_style_clause(inj_p)
    assert "Image 1" not in stripped
    assert "small stone lighthouse shrine tower" in stripped
    assert "cel-shaded coastal 2D art" in stripped

    # Clone vs distinct silhouette check via PIL rectangles on transparent canvas
    from PIL import Image, ImageDraw

    def _shape_png(path: Path, box: tuple[int, int, int, int], color: tuple[int, int, int, int]) -> None:
        img = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(img).rectangle(box, fill=color)
        img.save(path)

    ref_png = tmp_path / "ref.png"
    clone_png = tmp_path / "clone.png"
    crate_png = tmp_path / "crate.png"
    _shape_png(ref_png, (40, 16, 88, 116), (220, 105, 55, 255))
    _shape_png(clone_png, (40, 16, 88, 116), (218, 108, 56, 255))
    _shape_png(crate_png, (18, 48, 110, 112), (45, 160, 210, 255))

    clone_res = studio._compute_style_clone_metrics(clone_png, ref_png)
    assert clone_res["cloned"] is True
    assert clone_res["mask_iou"] == 1.0
    assert clone_res["union_rgb_sim"] > 0.98

    distinct_res = studio._compute_style_clone_metrics(crate_png, ref_png)
    assert distinct_res["cloned"] is False
    assert distinct_res["mask_iou"] < 0.78


def test_slice18_dogfooding_vfx_world_tile_scoping_and_outline_exclusion(tmp_path: Path) -> None:
    import json
    from PIL import Image, ImageDraw

    ref_img = tmp_path / "hero_ref.png"
    Image.new("RGBA", (64, 64), (210, 160, 70, 255)).save(ref_img)
    p_root = tmp_path / "projects"
    proj = projects.create_project(
        p_root,
        name="Amber Test",
        project_id="amber_t",
        palette=["#1B2336", "#D9A441", "#2EC4B6"],
        style_guide={
            "enabled": True,
            "art_direction": "sunlit desert oasis ruins",
            "lighting": "bright warm top-left sunlight",
            "shading_style": "cel_shaded",
            "line_style": "crisp_dark_ink",
            "outline_px": 2,
            "use_style_references": True,
        },
    )
    style_ref = p_root / "amber_t" / "style_refs" / "hero.png"
    style_ref.parent.mkdir(parents=True, exist_ok=True)
    ref_img.replace(style_ref)
    projects.add_project_reference(p_root, "amber_t", custom_file="hero.png", role="style", label="Hero")
    proj_loaded = projects.get_project(p_root, "amber_t")
    assert proj_loaded is not None

    roots = {"projects_root": p_root, "jobs_root": tmp_path / "jobs", "worlds_root": tmp_path / "worlds"}
    d_still = style_guide.compile_style_directives(proj_loaded, asset_category="still", roots=roots)
    assert "sunlit desert oasis ruins" not in d_still["positive_prefix"]
    assert "lighting: bright warm top-left sunlight" in d_still["positive_suffix"]
    assert len(d_still["reference_paths"]) == 1
    d_bg = style_guide.compile_style_directives(proj_loaded, asset_category="world_backdrop", roots=roots)
    assert "sunlit desert oasis ruins" in d_bg["positive_prefix"]

    for cat in ("vfx", "world_tile"):
        dc = style_guide.compile_style_directives(proj_loaded, asset_category=cat, roots=roots)
        assert "sunlit desert oasis ruins" not in dc["positive_prefix"]
        assert "bright warm top-left sunlight" not in dc["positive_suffix"]
        assert dc["reference_paths"] == []
        assert "cel-shaded" in dc["positive_prefix"]
        # Neither VFX nor world tiles get hijacked by project-wide still palette phrase (Dogfood #23)
        assert "unified color palette emphasizing" not in dc["positive_suffix"]
    d_tile = style_guide.compile_style_directives(proj_loaded, asset_category="world_tile", roots=roots)
    assert "strictly flat 90-degree orthographic top-down seamless repeating ground surface texture" in d_tile["positive_suffix"]

    # Two consistently outlined still sprites + one opaque world tile must NOT trigger outline_style_mismatch
    for idx in range(2):
        jid = f"20990101_00003{idx}_ok"
        jdir = roots["jobs_root"] / jid
        jdir.mkdir(parents=True, exist_ok=True)
        sim = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(sim).ellipse((28, 28, 100, 100), fill=(217, 164, 65, 255), outline=(27, 35, 54, 255), width=3)
        sim.save(jdir / "knight_concept_nvfp4_s1_rgba_128.png")
        (jdir / "manifest.json").write_text(json.dumps({"job_id": jid}), encoding="utf-8")
        projects.attach_job_to_project(p_root, "amber_t", jid)

    wk = world_kit.create_world_kit(roots["worlds_root"], name="Sand", kit_id="sand_t", generate_gpu=False)
    projects.attach_world_kit_to_project(p_root, "amber_t", wk["id"])
    latest = projects.get_project(p_root, "amber_t")
    assert latest is not None
    rep = style_guide.analyze_project_consistency(latest, roots)
    for a in rep["assets"]:
        assert "outline_style_mismatch" not in a["flags"], f"Unexpected outline flag on {a}"


