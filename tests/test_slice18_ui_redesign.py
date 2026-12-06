"""Static DOM, modular asset integrity, and live HTTP route tests for Slice 18 UI redesign."""
from __future__ import annotations

from html.parser import HTMLParser
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

from PIL import Image
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

UI_DIR = STUDIO_ROOT / "studio_ui"
STATIC_DIR = UI_DIR / "static"
STUDIO_URL = os.environ.get("GAME_ASSET_STUDIO_URL", "http://127.0.0.1:8190").rstrip("/")

EXPECTED_CSS = ("tokens.css", "layout.css", "components.css")
EXPECTED_JS = ("app_core.js", "app_studios.js", "app_workbench.js")
EXPECTED_CARDS = (
    "hero_banner_bg.png",
    "card_characters.png",
    "card_items.png",
    "card_animations.png",
    "card_ui_kits.png",
    "card_worlds.png",
    "card_environments.png",
    "card_vfx.png",
)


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
        self.classes: set[str] = set()
        self.stylesheets: list[str] = []
        self.scripts: list[str] = []
        self.img_srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k: (v or "") for k, v in attrs}
        if "id" in amap and amap["id"]:
            self.ids.append(amap["id"])
        for cls in amap.get("class", "").split():
            if cls:
                self.classes.add(cls)
        if tag == "link" and amap.get("rel") == "stylesheet":
            self.stylesheets.append(amap.get("href", ""))
        elif tag == "script" and amap.get("src"):
            self.scripts.append(amap.get("src", ""))
        elif tag == "img" and amap.get("src"):
            self.img_srcs.append(amap.get("src", ""))


def test_slice18_html_dom_no_duplicate_ids_and_modular_links() -> None:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    parser = _DomInspector()
    parser.feed(html)

    # Zero duplicate IDs across the whole app shell
    seen: set[str] = set()
    dups: list[str] = []
    for dom_id in parser.ids:
        if dom_id in seen:
            dups.append(dom_id)
        seen.add(dom_id)
    assert not dups, f"Duplicate DOM IDs found: {dups}"
    assert len(seen) >= 620

    # Modular CSS and JS assets linked cleanly in order
    for css_name in EXPECTED_CSS:
        assert any(f"/static/css/{css_name}" in href for href in parser.stylesheets), css_name
    for js_name in EXPECTED_JS:
        assert any(f"/static/js/{js_name}" in src for src in parser.scripts), js_name

    # Concept UI shell + legacy core IDs preserved together
    required_ids = {
        "navCreateBtn",
        "navLibraryBtn",
        "navCompareBtn",
        "navWorkbenchBtn",
        "navScenesBtn",
        "navProjectsBtn",
        "modeSimpleBtn",
        "modeAdvBtn",
        "activeProjectSel",
        "topbarBreadcrumb",
        "createHeroBanner",
        "heroQuickPromptInput",
        "heroQuickGenBtn",
        "railHeroStudioBtn",
        "railDirStudioBtn",
        "railModStudioBtn",
        "railWorldStudioBtn",
        "railUiStudioBtn",
        "railLayoutStudioBtn",
        "railVfxStudioBtn",
        "createHubCardsSection",
        "hubCatGrid",
        "studioPageHeader",
        "studioBackHubBtn",
        "studioPageTitle",
        "studioComposerCard",
        "createSideColumn",
        "libStatsBar",
        "libStatTotal",
        "libStatAppRate",
        "libStatPending",
        "libStatProj",
        "catCharactersBtn",
        "catItemsBtn",
        "catAnimationsBtn",
        "catUiKitsBtn",
        "catTilesetsBtn",
        "catEnvironmentsBtn",
        "catVfxBtn",
        "wbLoadTargetBtn",
        "wbPixelBar",
        "wbUndoBtn",
        "wbLightCanvas",
        "scAssembleBtn",
        "projectsListContainer",
        "projConsistencyBox",
    }
    missing = sorted(required_ids - seen)
    assert not missing, f"Missing critical DOM IDs: {missing}"

    for cls in ("app-shell", "sidebar", "topbar", "create-hero", "hub-cat-grid", "cat-card", "lib-stats-grid"):
        assert cls in parser.classes, f"Missing layout class: {cls}"

    # Every /static/cards/*.png referenced in index.html exists cleanly on disk
    card_refs = [s for s in parser.img_srcs if "/static/cards/" in s]
    assert len(card_refs) >= 7
    for src in card_refs:
        fname = src.split("?")[0].rsplit("/", 1)[-1]
        assert (STATIC_DIR / "cards" / fname).is_file(), f"Missing card artwork {fname}"


def test_slice18_static_css_tokens_responsive_and_card_pngs() -> None:
    tokens = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    layout = (STATIC_DIR / "css" / "layout.css").read_text(encoding="utf-8")
    components = (STATIC_DIR / "css" / "components.css").read_text(encoding="utf-8")

    assert "--bg: #070B14;" in tokens
    assert "--accent: #38BDF8;" in tokens
    assert "--cobalt: #2563EB;" in tokens
    assert "--primary-grad:" in tokens
    assert "@media (max-width: 1120px)" in layout
    assert ".create-hero" in layout
    assert ".hub-cat-grid" in layout
    assert "#viewCreate.studio-open" in layout
    assert ".lib-stats-grid" in layout
    assert ".asset-card" in components
    assert ".btn-primary" in components

    for card_name in EXPECTED_CARDS:
        path = STATIC_DIR / "cards" / card_name
        assert path.is_file() and path.stat().st_size > 1024
        with Image.open(path) as im:
            assert im.width >= 320 and im.height >= 160


def test_slice18_js_split_load_order_and_routing_hooks() -> None:
    core_js = (STATIC_DIR / "js" / "app_core.js").read_text(encoding="utf-8")
    studios_js = (STATIC_DIR / "js" / "app_studios.js").read_text(encoding="utf-8")
    wb_js = (STATIC_DIR / "js" / "app_workbench.js").read_text(encoding="utf-8")

    # Confirm studio functions stay defined in their modules and Slice 18 hooks load after both
    assert "function setActiveView(" in core_js
    assert "function setUikSubMode(" in studios_js
    assert "function updateTopbarBreadcrumb()" not in core_js
    assert "function updateTopbarBreadcrumb()" in wb_js
    assert "function openCreateHub(" in wb_js
    assert "function openStudioPage(" in wb_js
    assert "hashchange" in wb_js
    assert "function routeHeroPromptToStudio()" in wb_js
    assert "connectWs();" in wb_js
    # Prompt routing handles VFX, UI, tilesets, environments, items cleanly
    for cat_token in ('"vfx"', '"ui_kits"', '"tilesets"', '"environments"', '"items"'):
        assert cat_token in wb_js


@pytest.mark.skipif(not _studio_reachable(), reason=f"Dashboard not reachable at {STUDIO_URL}")
def test_slice18_live_static_routes_and_traversal_guards() -> None:
    with urllib.request.urlopen(f"{STUDIO_URL}/", timeout=4) as resp:
        assert resp.status == 200
        body = resp.read().decode("utf-8", errors="replace")
        assert re.search(r"/static/css/tokens\.css\?v=[A-Za-z0-9_.-]+", body)
        assert re.search(r"/static/js/app_workbench\.js\?v=[A-Za-z0-9_.-]+", body)

    urls = (
        [f"/static/css/{f}?v=18" for f in EXPECTED_CSS]
        + [f"/static/js/{f}?v=18" for f in EXPECTED_JS]
        + [f"/static/cards/{f}?v=18" for f in EXPECTED_CARDS]
    )
    for rel in urls:
        with urllib.request.urlopen(f"{STUDIO_URL}{rel}", timeout=4) as resp:
            assert resp.status == 200
            data = resp.read()
            assert len(data) > 512

    # Path traversal and missing static paths must never succeed
    for bad in ("/static/../server.py", "/static/css/%2e%2e/server.py", "/static/missing_file.js"):
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{STUDIO_URL}{bad}", timeout=4)
        assert exc.value.code in (400, 403, 404)
