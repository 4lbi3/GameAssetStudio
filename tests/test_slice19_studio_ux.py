"""DOM, CSS, JS hook, and live HTTP route tests for Slice 19 canvas-first studio UX."""
from __future__ import annotations

from html.parser import HTMLParser
import os
from pathlib import Path
import sys
import urllib.request

import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

UI_DIR = STUDIO_ROOT / "studio_ui"
STATIC_DIR = UI_DIR / "static"
STUDIO_URL = os.environ.get("GAME_ASSET_STUDIO_URL", "http://127.0.0.1:8190").rstrip("/")


def _studio_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{STUDIO_URL}/api/state", timeout=2.5) as resp:
            return resp.status == 200
    except Exception:
        return False


class _DomInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.tag_balance: dict[str, int] = {"div": 0, "section": 0}
        self.wb_tabs: list[str] = []
        self.wb_panels: list[str] = []
        self.lib_tabs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.tag_balance:
            self.tag_balance[tag] += 1
        amap = {k: (v or "") for k, v in attrs}
        if amap.get("id"):
            self.ids.append(amap["id"])
        if "data-wbtab-btn" in amap:
            self.wb_tabs.append(amap["data-wbtab-btn"])
        if "data-wbtab-panel" in amap:
            self.wb_panels.append(amap["data-wbtab-panel"])
        if "data-libtab" in amap:
            self.lib_tabs.append(amap["data-libtab"])

    def handle_endtag(self, tag: str) -> None:
        if tag in self.tag_balance:
            self.tag_balance[tag] -= 1


def test_slice19_html_landmarks_tabs_and_tag_balance() -> None:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    parser = _DomInspector()
    parser.feed(html)

    assert len(parser.ids) == len(set(parser.ids)), "Duplicate DOM IDs found"
    assert parser.tag_balance == {"div": 0, "section": 0}

    required_ids = {
        "activityToggleBtn",
        "activityToggleText",
        "activityDot",
        "activityDrawerCloseBtn",
        "studioStatusCard",
        "studioLiveStage",
        "latestPreviewCard",
        "createHubAuxRow",
        "libUnifiedTabs",
        "libTabCntAll",
        "libTabCntSprites",
        "libTabCntDir",
        "libTabCntMod",
        "libTabCntWorlds",
        "libTabCntUi",
        "libTabCntVfx",
        "unifiedKitGrid",
        "wbInspectorTabs",
        "wbShortcutsBtn",
        "wbShortcutsPop",
        "wbInpaintCard",
        "wbCleanupCard",
        "wbColorCard",
        "wbPaletteCard",
        "wbOutpaintUpscaleCard",
        "wbMaterialsCard",
        "wbQaCard",
    }
    missing = sorted(required_ids - set(parser.ids))
    assert not missing, f"Missing Slice 19 IDs: {missing}"

    assert parser.lib_tabs == ["all", "sprites", "directional", "modular", "worlds", "ui", "vfx"]
    assert parser.wb_tabs == ["cleanup", "pixel", "ai", "lighting", "all"]
    assert {"cleanup", "pixel", "ai", "lighting", "always"}.issubset(set(parser.wb_panels))


def test_slice19_css_and_js_features() -> None:
    layout = (STATIC_DIR / "css" / "layout.css").read_text(encoding="utf-8")
    components = (STATIC_DIR / "css" / "components.css").read_text(encoding="utf-8")
    core_js = (STATIC_DIR / "js" / "app_core.js").read_text(encoding="utf-8")
    wb_js = (STATIC_DIR / "js" / "app_workbench.js").read_text(encoding="utf-8")

    for css_tok in (
        "#viewCreate.studio-open .create-layout",
        "has-dedicated-stage",
        ".activity-drawer.drawer-floating.drawer-open",
    ):
        assert css_tok in layout

    for comp_tok in (
        ".lib-unified-tabs",
        ".unified-kit-grid",
        ".kit-lib-card",
        ".wb-inspector-tabs",
        ".wb-tab-hidden",
        ".wb-shortcuts-pop",
    ):
        assert comp_tok in components

    assert "use-dir-btn" in core_js and "handoff-light-btn" in core_js
    assert "renderUnifiedLibrary" in core_js and "updateActivityDrawerState" in core_js

    for fn in (
        "function updateStudioStageMode()",
        "function updateActivityDrawerState(",
        "function renderUnifiedLibrary()",
        "function setWbInspectorTab(",
        "function _handoffAssetToDirStudio(",
        "function _handoffTargetToLighting(",
    ):
        assert fn in wb_js


@pytest.mark.skipif(not _studio_reachable(), reason=f"Dashboard not reachable at {STUDIO_URL}")
def test_slice19_live_static_delivery() -> None:
    for rel, needle in (
        ("/", b"libUnifiedTabs"),
        ("/static/css/layout.css?v=18", b"has-dedicated-stage"),
        ("/static/css/components.css?v=18", b"wb-inspector-tabs"),
        ("/static/js/app_workbench.js?v=18", b"renderUnifiedLibrary"),
    ):
        with urllib.request.urlopen(f"{STUDIO_URL}{rel}", timeout=4) as resp:
            assert resp.status == 200
            assert needle in resp.read()
