"""Unit tests for open-ended UI kit generation, geometry primitives, custom presets, QA, versioning, and engine adapters."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from studio_runtime import projects, ui_kit, ui_kit_exporters

STUDIO_ROOT = Path(__file__).resolve().parent.parent
PRESETS_DIR = STUDIO_ROOT / "profiles" / "ui_presets"


def test_presets_loading_and_coming_soon_guard(tmp_path: Path) -> None:
    presets = ui_kit.list_presets(PRESETS_DIR)
    by_id = {p["id"]: p for p in presets}
    assert by_id["dark_fantasy"]["available"] is True
    assert by_id["scifi_strategy"]["available"] is True
    assert by_id["retro_pixel"]["available"] is True
    assert by_id["retro_pixel"]["default_design_system"]["geometry_style"] == "pixel_crisp"

    # Synthetic unavailable Coming Soon preset is still guarded cleanly
    custom_presets_dir = tmp_path / "builtin_like_presets"
    custom_presets_dir.mkdir(parents=True, exist_ok=True)
    (custom_presets_dir / "locked_demo.json").write_text(
        json.dumps({"id": "locked_demo", "name": "Locked Demo", "available": False, "badge": "Coming Soon"}),
        encoding="utf-8",
    )
    kits_root = tmp_path / "ui_kits"
    with pytest.raises(ValueError, match="Coming Soon"):
        ui_kit.create_ui_kit(
            kits_root,
            presets_dir=custom_presets_dir,
            name="Blocked Demo",
            preset="locked_demo",
            generate_icons=False,
        )


def test_all_five_geometry_primitives_custom_zero_icons_and_brief_suggest(tmp_path: Path) -> None:
    kits_root = tmp_path / "ui_kits"
    custom_presets_dir = tmp_path / "custom_presets"

    # 1. Brief-to-Design-System suggestion for an arbitrary genre (cozy bakery)
    cozy_draft = ui_kit.suggest_design_system_from_brief("cozy woodland bakery HUD with warm oak and cream linen")
    assert cozy_draft["geometry_style"] == "soft_rounded"
    assert cozy_draft["default_layout"] == "hud"
    assert len(cozy_draft["icons"]) >= 2

    horror_draft = ui_kit.suggest_design_system_from_brief("minimalist survival horror dialogue screen")
    assert horror_draft["geometry_style"] == "flat_minimal"
    assert horror_draft["default_layout"] == "dialogue"

    # 2. All 5 geometry styles synthesize cleanly with QA 100
    for idx, geom in enumerate(sorted(ui_kit.ALLOWED_GEOMETRY_STYLES)):
        kit = ui_kit.create_ui_kit(
            kits_root,
            presets_dir=PRESETS_DIR,
            name=f"Geom {geom}",
            preset="custom",
            kit_id=f"geom_{idx}_{geom}",
            design_system_overrides={"geometry_style": geom},
            custom_icons=[],
            default_layout="hud" if geom == "soft_rounded" else "inventory",
            generate_icons=True,  # 0 icons + empty surface prompt -> immediately ready!
        )
        assert kit["status"] == "ready"
        assert len(kit["components"]) == 21
        assert kit["qa_summary"]["avg_score"] == 100.0
        assert kit["qa_summary"]["flagged_count"] == 0
        assert kit["design_system"]["geometry_style"] == geom

    # 3. Save reusable custom preset, list & reuse it, then delete it cleanly
    saved_p = ui_kit.save_custom_preset(
        custom_presets_dir,
        name="Bakery Cozy Custom",
        preset_id="cozy_bakery_custom",
        description="Reusable cozy template",
        design_system=cozy_draft["design_system"],
        ui_copy=cozy_draft["ui_copy"],
        default_icons=cozy_draft["icons"],
        surface_texture_prompt=cozy_draft["surface_texture_prompt"],
        default_layout="hud",
    )
    assert saved_p["is_custom"] is True
    merged = {p["id"]: p for p in ui_kit.list_presets(PRESETS_DIR, custom_presets_dir)}
    assert "cozy_bakery_custom" in merged and merged["cozy_bakery_custom"]["is_custom"] is True

    reused_kit = ui_kit.create_ui_kit(
        kits_root,
        presets_dir=PRESETS_DIR,
        custom_presets_dir=custom_presets_dir,
        name="Reused Cozy Kit",
        preset="cozy_bakery_custom",
        kit_id="reused_cozy",
        generate_icons=False,
    )
    assert reused_kit["default_layout"] == "hud"
    assert len(reused_kit["components"]) == 21 + len(cozy_draft["icons"])

    # Add & remove custom icons via revise_ui_kit_design; structural removal must fail
    with pytest.raises(ValueError, match="structural"):
        ui_kit.revise_ui_kit_design(kits_root, "reused_cozy", remove_icon_ids=["panel_window"])
    first_ic = next(c["id"] for c in reused_kit["components"] if c["kind"] == "icon")
    rev = ui_kit.revise_ui_kit_design(
        kits_root,
        "reused_cozy",
        default_layout="dialogue",
        add_icons=[{"id": "icon_extra_tea", "name": "Chamomile Tea", "category": "ingredients", "prompt": "steaming ceramic mug"}],
        remove_icon_ids=[first_ic],
        regenerate_procedural=True,
        reason="Add tea & switch to dialogue",
    )
    rev_ids = {c["id"] for c in rev["components"]}
    assert rev["default_layout"] == "dialogue"
    assert "icon_extra_tea" in rev_ids and first_ic not in rev_ids

    assert ui_kit.delete_custom_preset(custom_presets_dir, "cozy_bakery_custom") is True
    assert "cozy_bakery_custom" not in {p["id"] for p in ui_kit.list_presets(PRESETS_DIR, custom_presets_dir)}


def test_dual_genre_synthesis_qa_versioning_and_project_isolation(tmp_path: Path) -> None:
    kits_root = tmp_path / "ui_kits"
    proj_root = tmp_path / "projects"

    p_fantasy = projects.create_project(proj_root, name="Fantasy Game", project_id="proj_fantasy")
    p_scifi = projects.create_project(proj_root, name="Sci-Fi Game", project_id="proj_scifi", target_engine="godot4")

    k_df = ui_kit.create_ui_kit(
        kits_root,
        presets_dir=PRESETS_DIR,
        name="Fantasy Kit",
        preset="dark_fantasy",
        kit_id="kit_df",
        project_id=p_fantasy["id"],
        generate_icons=False,
    )
    k_sf = ui_kit.create_ui_kit(
        kits_root,
        presets_dir=PRESETS_DIR,
        name="Sci-Fi Kit",
        preset="scifi_strategy",
        kit_id="kit_sf",
        project_id=p_scifi["id"],
        generate_icons=False,
    )

    projects.attach_ui_kit_to_project(proj_root, p_fantasy["id"], k_df["id"])
    projects.set_project_ui_design_system(proj_root, p_fantasy["id"], k_df["design_system"])
    projects.attach_ui_kit_to_project(proj_root, p_scifi["id"], k_sf["id"])
    projects.set_project_ui_design_system(proj_root, p_scifi["id"], k_sf["design_system"])

    assert k_df["design_system"]["geometry_style"] == "ornate_bevel"
    assert len(k_df["components"]) == 33
    assert k_df["qa_summary"]["avg_score"] == 100.0
    assert k_df["qa_summary"]["flagged_count"] == 0

    assert k_sf["design_system"]["geometry_style"] == "tactical_chamfer"
    assert len(k_sf["components"]) == 27
    assert k_sf["qa_summary"]["avg_score"] == 100.0

    ui_kit.update_kit_component_review(
        kits_root, "kit_df", component_ids=["panel_window", "icon_sword"], state="approved", updated_by="user"
    )
    rec = ui_kit.update_kit_component_recommendation(
        kits_root, "kit_df", component_ids=["icon_shield"], state="approve", note="Clean silhouette"
    )
    shield_pre = next(c for c in rec["components"] if c["id"] == "icon_shield")
    assert shield_pre["review_state"] == "pending"
    assert shield_pre["agent_recommendation"]["state"] == "approve"

    revised = ui_kit.revise_ui_kit_design(
        kits_root,
        "kit_df",
        design_system_patch={"palette": {"accent_gold": "#D4AF37"}},
        component_ids=["icon_sword"],
        prompt_overrides={"icon_sword": "refined glowing golden runeblade"},
        regenerate_procedural=True,
        reason="Gold tune + sword refine",
    )
    assert revised["current_version"] == 2
    assert len(revised["versions"]) == 1 and revised["versions"][0]["label"] == "v1"
    by_id = {c["id"]: c for c in revised["components"]}
    assert by_id["panel_window"]["review_state"] == "approved"
    assert by_id["panel_window"]["approval_source"] == "human"
    assert by_id["icon_sword"]["review_state"] == "pending"
    assert by_id["icon_sword"]["prompt"] == "refined glowing golden runeblade"

    p_df_reload = projects.get_project(proj_root, "proj_fantasy")
    p_sf_reload = projects.get_project(proj_root, "proj_scifi")
    assert p_df_reload is not None and p_sf_reload is not None
    assert p_df_reload["linked_ui_kits"] == ["kit_df"]
    assert p_sf_reload["linked_ui_kits"] == ["kit_sf"]
    assert p_df_reload["ui_design_system"]["geometry_style"] == "ornate_bevel"
    assert p_sf_reload["ui_design_system"]["geometry_style"] == "tactical_chamfer"


def test_engine_adapters_godot4_multi_layout_pixel_zero_icons_and_generic(tmp_path: Path) -> None:
    kits_root = tmp_path / "ui_kits"
    packs_root = tmp_path / "packs"

    ui_kit.create_ui_kit(kits_root, presets_dir=PRESETS_DIR, name="DF Pack", preset="dark_fantasy", kit_id="df", generate_icons=False)
    ui_kit.create_ui_kit(kits_root, presets_dir=PRESETS_DIR, name="SF Pack", preset="scifi_strategy", kit_id="sf", generate_icons=False)
    ui_kit.create_ui_kit(kits_root, presets_dir=PRESETS_DIR, name="Pixel Pack", preset="retro_pixel", kit_id="px", generate_icons=False)
    ui_kit.create_ui_kit(
        kits_root,
        presets_dir=PRESETS_DIR,
        name="Minimal Dialogue",
        preset="custom",
        kit_id="min_dlg",
        design_system_overrides={"geometry_style": "flat_minimal"},
        default_layout="dialogue",
        custom_icons=[],
        generate_icons=False,
    )

    with pytest.raises(ValueError, match="approved"):
        ui_kit_exporters.export_ui_kit_pack(kits_root, packs_root, "df", target_engine="godot4", approved_only=True)

    # Generic adapter must stay engine-independent
    gen_res = ui_kit_exporters.export_ui_kit_pack(kits_root, packs_root, "sf", target_engine="generic", approved_only=False)
    gen_zip = packs_root / f"{gen_res['pack_id']}.zip"
    assert gen_zip.is_file()
    with zipfile.ZipFile(gen_zip, "r") as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("ui_manifest.json").decode("utf-8"))
    assert "IMPORT_README.md" in names
    assert not any(n.endswith((".tscn", ".tres", ".gd")) for n in names)
    assert manifest["target_engine"] == "generic"
    assert len(manifest["components"]) == 27

    # Godot 4 emits all 4 screen layouts, zero global class_name, and nearest-neighbor filter for pixel_crisp
    expected_scenes = {
        "theme/ui_theme.tres",
        "scenes/components/InventorySlot.tscn",
        "scenes/components/StatBar.tscn",
        "scenes/components/ItemTooltipPanel.tscn",
        "scenes/inventory_demo.tscn",
        "scenes/inventory_demo.gd",
        "scenes/hud_demo.tscn",
        "scenes/hud_demo.gd",
        "scenes/dialogue_demo.tscn",
        "scenes/dialogue_demo.gd",
        "scenes/main_menu_demo.tscn",
        "scenes/main_menu_demo.gd",
        "ui_manifest.json",
        "GODOT_IMPORT_README.md",
    }
    for kid in ("df", "sf", "px", "min_dlg"):
        gd_res = ui_kit_exporters.export_ui_kit_pack(
            kits_root, packs_root, kid, target_engine="godot4", approved_only=False, godot_res_root=f"res://ui/{kid}"
        )
        gd_zip = packs_root / f"{gd_res['pack_id']}.zip"
        assert gd_zip.is_file()
        with zipfile.ZipFile(gd_zip, "r") as zf:
            znames = set(zf.namelist())
            tres = zf.read("theme/ui_theme.tres").decode("utf-8")
            demo_tscn = zf.read("scenes/inventory_demo.tscn").decode("utf-8")
            dlg_tscn = zf.read("scenes/dialogue_demo.tscn").decode("utf-8")
            gd_manifest = json.loads(zf.read("ui_manifest.json").decode("utf-8"))
            slot_gd = zf.read("scenes/components/inventory_slot.gd").decode("utf-8")
        assert expected_scenes.issubset(znames)
        assert "class_name" not in slot_gd
        for st in ("normal", "hover", "pressed", "focus", "disabled"):
            assert f"Button/styles/{st} =" in tres
        if kid in ("df", "sf"):
            assert "texture_margin_left = 36.0" in tres
        if kid == "px":
            assert "texture_filter = 1" in demo_tscn
            assert "texture_filter = 1" in dlg_tscn
        if kid == "min_dlg":
            assert gd_manifest["demo_scene_path"].endswith("/scenes/dialogue_demo.tscn")
