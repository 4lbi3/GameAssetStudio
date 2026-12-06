"""Slice 40 tests covering live Web UI bug fixes (B1-B10), CSS/JS regressions, and Slice 36-39 UI parity."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

from aiohttp.test_utils import TestClient, TestServer
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_ui import server as ui_server  # noqa: E402

UI_DIR = STUDIO_ROOT / "studio_ui"
CSS_DIR = UI_DIR / "static" / "css"
JS_DIR = UI_DIR / "static" / "js"


def test_builtin_profiles_covers_all_17_shipped_profiles() -> None:
    shipped = {p.name for p in (STUDIO_ROOT / "profiles").glob("*.json")}
    assert len(ui_server.BUILTIN_PROFILES) == 17
    assert ui_server.BUILTIN_PROFILES.issubset(shipped)
    for fname in (
        "arcade_fighter_sprite.json",
        "arcade_stage_backdrop.json",
        "pixel_ortho_prop.json",
        "topdown_rpg_sprite.json",
    ):
        assert fname in ui_server.BUILTIN_PROFILES


@pytest.mark.asyncio
async def test_save_profile_preserves_slice36_to_39_fields_and_blocks_builtin_delete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prof_dir = tmp_path / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    # Seed one protected built-in profile copy inside tmp_path so DELETE can assert 400/403
    (prof_dir / "arcade_fighter_sprite.json").write_text(
        (STUDIO_ROOT / "profiles" / "arcade_fighter_sprite.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "PROFILES_DIR", prof_dir)

    state = ui_server.StudioState()
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        # 1. Save custom profile with Slice 36-39 extended metadata fields
        payload = {
            "profileName": "nan_fighter_custom",
            "description": "Custom arcade fighter profile",
            "mode": "concept",
            "quant": "nvfp4",
            "noLightning": True,
            "steps": 20,
            "cfg": 3.5,
            "easyCache": 0.15,
            "width": 768,
            "height": 768,
            "exportSize": 512,
            "padMargin": 16,
            "pixelArtGrid": 96,
            "pixelColors": 48,
            "cutout": "birefnet",
            "assetCategory": "arcade_fighter",
            "cameraLock": "strict orthographic side-on fighting game stance",
            "negativeLock": "perspective tilt, split screen",
            "anchor": "bottom-center",
            "stylePrefix": "pixel art fighter",
            "negativePrompt": "blurry",
        }
        resp = await client.post("/api/profiles", json=payload)
        assert resp.status == 200, await resp.text()
        body = await resp.json()
        assert body["ok"] is True
        saved = body["profile"]
        assert saved["assetCategory"] == "arcade_fighter"
        assert saved["cameraLock"] == "strict orthographic side-on fighting game stance"
        assert saved["negativeLock"] == "perspective tilt, split screen"
        assert saved["anchor"] == "bottom-center"
        assert saved["pixelColors"] == 48

        # 2. Reload via GET /api/profiles/{file}
        get_resp = await client.get(f"/api/profiles/{body['file']}")
        assert get_resp.status == 200
        loaded = await get_resp.json()
        assert loaded["assetCategory"] == "arcade_fighter"
        assert loaded["cameraLock"] == "strict orthographic side-on fighting game stance"
        assert loaded["negativeLock"] == "perspective tilt, split screen"
        assert loaded["anchor"] == "bottom-center"
        assert loaded["pixelColors"] == 48

        # 3. Invalid anchor is rejected cleanly
        bad_resp = await client.post("/api/profiles", json={**payload, "anchor": "top-left"})
        assert bad_resp.status == 400

        # 4. Deleting a Slice 39 built-in profile is rejected
        del_resp = await client.delete("/api/profiles/arcade_fighter_sprite.json")
        assert del_resp.status in (400, 403)


def test_css_bug_fixes_b1_b2_b10_scrollbars_and_contrast() -> None:
    tokens_css = (CSS_DIR / "tokens.css").read_text(encoding="utf-8")
    layout_css = (CSS_DIR / "layout.css").read_text(encoding="utf-8")
    components_css = (CSS_DIR / "components.css").read_text(encoding="utf-8")

    # Contrast & dark custom scrollbars
    assert "--dim: #8B9DB8;" in tokens_css
    assert "scrollbar-color:" in tokens_css
    assert "::-webkit-scrollbar" in tokens_css

    # B1: components.css must NOT override layout.css responsive grids or sticky offset
    assert "grid-template-columns: 360px minmax(0, 1fr);" not in components_css
    assert "grid-template-columns: 340px 1fr;" not in components_css
    assert "grid-template-columns: 360px 1fr;" not in components_css
    assert re.search(r"@media\s*\(\s*max-width:\s*1120px\s*\)\s*\{[^}]*\.uik-custom-icon-row", components_css, re.S)

    # B2: .wb-sticky-canvas top: 72px in layout.css not overwritten by top: 14px in components.css
    assert re.search(r"\.wb-sticky-canvas\s*\{[^}]*top:\s*72px", layout_css)
    assert not re.search(r"\.wb-sticky-canvas\s*\{[^}]*top:\s*14px", components_css)

    # B10d + compact header/topbar + collapsible rail
    assert ".toast.warn" in components_css
    assert ".pill.warn" in components_css
    assert "overflow-x: clip;" in layout_css
    assert ".studio-modal-inner" in components_css
    assert ".studio-pose-grid" in components_css
    assert "#viewCreate.studio-open.rail-collapsed" in layout_css


def test_html_and_js_bug_fixes_b3_to_b10_and_slice36_to_39_parity() -> None:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    app_core = (JS_DIR / "app_core.js").read_text(encoding="utf-8")
    app_studios = (JS_DIR / "app_studios.js").read_text(encoding="utf-8")
    app_workbench = (JS_DIR / "app_workbench.js").read_text(encoding="utf-8")

    # Cache-busting ?v=slice40+
    for asset in (
        "tokens.css",
        "layout.css",
        "components.css",
        "app_core.js",
        "app_studios.js",
        "app_workbench.js",
    ):
        assert re.search(rf"{re.escape(asset)}\?v=slice4\d+", html), f"Missing cache-busted {asset} in index.html"

    # All 11 sidebar studios
    for rail_id in (
        "railHeroStudioBtn",
        "railPoseKitBtn",
        "railDirStudioBtn",
        "railModStudioBtn",
        "railItemsStudioBtn",
        "railAnimStudioBtn",
        "railWorldStudioBtn",
        "railEnvStudioBtn",
        "railUiStudioBtn",
        "railLayoutStudioBtn",
        "railVfxStudioBtn",
    ):
        assert f'id="{rail_id}"' in html

    # B3: activity drawer busy detection + #topQueuePill.has-active
    assert "state.job && state.job.running" in app_workbench
    assert "wan_high" in app_workbench
    assert 'queuePill.classList.toggle("has-active"' in app_workbench

    # B4: removed non-existent refreshProjects() call on snapshot restore
    assert "refreshProjects(" not in app_core

    # B5: Space key guarded to Workbench view
    assert 'if (state.activeView !== "workbench") return;' in app_workbench

    # B6 & B7: Scoped Ctrl+Z / Delete / Arrow shortcuts
    assert 'if (state.activeView === "scenes")' in app_studios
    assert 'if (state.activeCategory === "scenes")' not in app_studios
    assert 'state.activeView === "create" && state.createMode === "studio" && state.activeCategory === "ui_kits" && state.uikSubMode === "builder"' in app_studios

    # B8: Isometric paintCell coordinate inversion
    assert 'if (modeSel === "iso")' in app_studios
    assert "Math.round((dx + dy) * 0.5)" in app_studios

    # B9: Extended profile metadata preserved in JS
    for field in ("assetCategory", "cameraLock", "negativeLock", "anchor", "pixelColors"):
        assert field in app_core

    # B10b, B10c, B10e
    assert "_formatWbQaSummary" in app_workbench
    assert 'state.charSubMode !== "mod"' in app_studios
    assert '<option value="jump">' not in html

    # Slice 36-39 UI controls & modals
    for el_id in (
        "catImportBtn",
        "toggleRailBtn",
        "tierFast",
        "stillsUseProjStyle",
        "stillsUseProjRefs",
        "stillsExcludeMaterials",
        "stillsConfirmLarge",
        "kitPresetRpgBtn",
        "kitPresetFighterBtn",
        "kitQuantSel",
        "kitPixelGridSel",
        "kitExportSizeSel",
        "kitPixelColors",
        "kitRerollSel",
        "dirOpenBatchBtn",
        "dirOpenCloneBtn",
        "dirRefineWbBtn",
        "animPixelGridSel",
        "animPixelColors",
        "animJobName",
        "animCanonicalScale",
        "vfxAtlasLayoutSel",
        "libAllProjectsCb",
        "libImportBtn",
        "libDeepQaBtn",
        "libExportOptsBtn",
        "importImageModal",
        "dirCloneModal",
        "dirBatchModal",
        "exportOptionsModal",
    ):
        assert f'id="{el_id}"' in html, f"Missing element #{el_id} in index.html"

    # All 11 pose checkboxes present
    poses = set(re.findall(r'class="kit-pose-cb"\s+value="([^"]+)"', html))
    assert poses == {
        "front",
        "back",
        "attack_pose",
        "hurt_pose",
        "idle_stance",
        "guard_block",
        "punch_strike",
        "kick_strike",
        "special_windup",
        "monster_roar",
        "ko_knockdown",
    }

    # VFX auto mode option present
    assert '<option value="auto" selected>' in html

    # Check wired endpoints exist in JS
    assert "/api/jobs/import_image" in app_core
    assert "/api/qa/deep_inspect" in app_core
    assert "/api/export_pack" in app_core
    assert "/api/packs" in app_core
    assert "/api/directional_characters/batch_generate" in app_studios
    assert "/clone" in app_studios
