"""Slice 41-42 regression tests for canvas-first studio stages, layered pixel undo, pro rig dopesheet, WASD playtest, and Ctrl+K palette."""

from __future__ import annotations

from pathlib import Path
import re

STUDIO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = STUDIO_ROOT / "studio_ui"
CSS_DIR = UI_DIR / "static" / "css"
JS_DIR = UI_DIR / "static" / "js"


def test_slice41_and_42_assets_and_html_containers() -> None:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")

    for asset in (
        "tokens.css?v=slice",
        "layout.css?v=slice",
        "components.css?v=slice",
        "app_core.js?v=slice",
        "app_studios.js?v=slice",
        "app_workbench.js?v=slice",
        "app_canvas_stages.js?v=slice",
        "app_pro_editors.js?v=slice",
    ):
        assert re.search(rf"{re.escape(asset)}\d+", html), f"Missing versioned asset: {asset}"

    required_ids = (
        # Topbar Command Palette trigger & modal
        "topbarCmdKBtn",
        "cmdPaletteModal",
        "cmdkInput",
        "cmdkList",
        # Slice 41 Stages
        "variationStageCard",
        "varGrid4Up",
        "itemsScaleStripWrap",
        "itemsScaleStrip",
        "itemsRaritySel",
        "poseMannequinCard",
        "poseMannequinCanvas",
        "poseGhostAlpha",
        "poseMannequinDesc",
        "animStageCard",
        "animClipSel",
        "animStageCanvas",
        "animPlayBtn",
        "animOnionChk",
        "animSeamChk",
        "animFilmstrip",
        "envParallaxCard",
        "envParallaxCanvas",
        "envParPlayBtn",
        "envParLayersList",
        # Slice 41 Workbench enhancements
        "wbPxUndoBtn",
        "wbPxRedoBtn",
        "wbLayersToggleBtn",
        "wbLayersPanel",
        "wbLayerAddBtn",
        "wbLayerMergeBtn",
        "wbLayerFlattenBtn",
        "wbMatExpandBtn",
        # Slice 42 Modular Rig Dopesheet
        "modModeSeg",
        "modSelBoneLabel",
        "modBoneRotRange",
        "modBoneScaleRange",
        "modCommitRigBtn",
        "modDiscardRigBtn",
        "modBoneOutliner",
        "modDopesheetPanel",
        "modDsPlayBtn",
        "modDsAddKfBtn",
        "modDsDelKfBtn",
        "modDsEaseSel",
        "modDsOnionChk",
        "modDsAddEventBtn",
        "modDsGrid",
        # Slice 42 Scenes Layer Bar, Entity Palette & Playtest
        "scPlaytestBtn",
        "scResetViewBtn",
        "scLayerBar",
        "scEntityPaletteCard",
        "scEntityPalette",
        "scEntityInspector",
        "scEntName",
        "scEntType",
        "scEntSolid",
        "scEntHp",
        "scEntLoot",
        "scEntTrigger",
        "scEntDeleteBtn",
    )
    for el_id in required_ids:
        assert f'id="{el_id}"' in html, f"Missing Slice 41-42 element #{el_id} in index.html"

    pose_presets = set(re.findall(r'data-pose-preset="([^"]+)"', html))
    assert pose_presets == {
        "idle_stance",
        "guard_block",
        "punch_strike",
        "uppercut",
        "kick_strike",
        "crouch_kick",
        "special_windup",
        "ko_knockdown",
        "reset",
    }


def test_slice41_and_42_css_and_js_mechanics() -> None:
    layout_css = (CSS_DIR / "layout.css").read_text(encoding="utf-8")
    comp_css = (CSS_DIR / "components.css").read_text(encoding="utf-8")
    workbench_js = (JS_DIR / "app_workbench.js").read_text(encoding="utf-8")
    core_js = (JS_DIR / "app_core.js").read_text(encoding="utf-8")
    stages_js = (JS_DIR / "app_canvas_stages.js").read_text(encoding="utf-8")
    pro_js = (JS_DIR / "app_pro_editors.js").read_text(encoding="utf-8")

    # CSS classes
    assert ".stage-card-wrap.open" in layout_css
    assert "#viewScenes .projects-layout" in layout_css
    for cls in (
        ".var-grid-4up",
        ".items-scale-strip",
        ".mannequin-layout",
        ".wb-layers-panel",
        ".wb-mat-expanded",
        ".parallax-layer-row",
        ".mod-dopesheet",
        ".sc-layer-bar",
        ".sc-entity-palette",
        ".cmdk-box",
    ):
        assert cls in comp_css, f"Missing Slice 41-42 CSS selector {cls}"

    # Workbench hover bug fix + live Material Brush + client undo hooks + Shift-constrain
    assert "ev.buttons === 0 && state.wbMat.litCache" not in workbench_js
    assert "liveBrushStrokes" in workbench_js
    assert "_constrainPxShapeEnd" in workbench_js
    assert "window.wbPushClientStrokeUndo" in workbench_js
    assert "window.wbClientUndo" in workbench_js
    assert "window.syncSlice41Stages" in workbench_js

    # app_core hooks
    assert "window.renderVariationStage" in core_js
    assert "updateStudioStageMode" in core_js

    # app_canvas_stages features
    assert "wbInitLayersFromCanvas" in stages_js
    assert "wbCompositeLayers" in stages_js
    assert "POSE_PRESETS" in stages_js
    assert "_tickAnimPlayer" in stages_js
    assert "_tickEnvParallax" in stages_js

    # app_pro_editors features
    assert "_tickModProLoop" in pro_js
    assert "_stepPlaytest" in pro_js
    assert "openCommandPalette" in pro_js
