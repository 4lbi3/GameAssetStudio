# Slice 19 — Canvas-First Split Studios, Unified Multi-Asset Library & Tabbed Pro Workbench

**Branch:** `slice19-canvas-first-studio-ux` (off `slice18-ui-redesign-and-style-fixes` @ `4b8e7c8`; `main` remains at `bb1c4a5` pending review)  
**Test Verdict:** `107 passed in 86.27s` (`0 failed`, `0 skipped`) via `python -m pytest -v` against live `http://127.0.0.1:8190` (`game-asset-studio-ui`)  
**Browser Verdict:** `0` console errors, `0` uncaught page errors, `0` HTTP `>= 400` responses, `0px` horizontal overflow (`1425 <= 1440` and `1009 <= 1024`).

---

## 1. Canvas-First Split Studio Layout (`[Left Controls | Right Live Stage]`)

Transformed all dedicated Studio pages (`4/8-Dir`, `Modular Rig`, `World Builder`, `UI Kits`, `Layout Builder`, `VFX`) so the interactive preview/editor renders **above the fold** side-by-side with a compact sticky controls rail:

- **Split Workspace Grid ([layout.css](../studio_ui/static/css/layout.css), [index.html](../studio_ui/index.html))**:
  - Desktop (`> 1120px`) renders `#studioComposerCard` (`minmax(340px, 405px)`, sticky scrollable rail) alongside `#studioLiveStage` (`minmax(0, 1fr)`), containing all 6 interactive `.uik-editor-wrap` stages (`#uikEditorCard`, `#uiLayoutBuilderCard`, `#worldEditorCard`, `#vfxEditorCard`, `#dirCharEditorCard`, `#modCharEditorCard`).
  - `updateStudioStageMode()` toggles `.has-dedicated-stage` so `#latestPreviewCard` hides cleanly in dedicated editor studios while remaining visible for `Hero Sprites`, `Items`, and `Animations`.
  - Below `1120px` (verified at `1024×800`), the split layout collapses cleanly to a single column (`#studioComposerCard` unsticks, `1009px <= 1024px`, `0px` horizontal overflow).
- **Verified Above-the-Fold Geometry (`1440×900`, `scrollY = 0`)**:
  - `#studio/characters/dir`: `#studioComposerCard` (`x: 252, w: 405`) beside `#dirCharEditorCard` (`x: 675, w: 730`), `#dirEditorTitle` at `y: 285.94 < 400` with Interactive Turntable Player & N/E/S/W compass inside the initial viewport.
  - `#studio/tilesets`: `#studioComposerCard` (`x: 252, w: 405`) beside `#worldEditorCard` (`x: 675`), Interactive `10×7` Autotile Painter visible inside `y < 900` (`574.44..757.03`).

---

## 2. Collapsible Activity & Queue Drawer

Removed the idle `Production Studio Status` block from competing with live studio previews:

- Added `#activityToggleBtn` (`#activityDot` + `#activityToggleText`) inside `.topbar` and `#activityDrawerCloseBtn` (`✕`) on `#studioStatusCard` ([index.html](../studio_ui/index.html), [components.css](../studio_ui/static/css/components.css)).
- `updateActivityDrawerState()` keeps `#studioStatusCard` inline inside `#createHubAuxRow` on the Create Hub, and docks it onto `document.body` as a solid opaque floating bottom-right drawer (`.card.activity-drawer.drawer-floating.drawer-open`, `background: #0B1222; background-image: none;`) on Studio pages and all other views — auto-opening when generation runs or queues, and staying hidden while `Idle`.

---

## 3. Unified Multi-Asset Library & 1-Click Pipeline Handoffs

Unified all project asset types into one browsable gallery in `#viewLibrary` ([app_core.js](../studio_ui/static/js/app_core.js), [app_workbench.js](../studio_ui/static/js/app_workbench.js)):

- **Unified Filter Bar (`#libUnifiedTabs`) & Gallery (`#unifiedKitGrid`)**:
  - `All Creations`, `Sprites & Anims`, `4/8-Dir`, `Modular Rigs`, `World Kits`, `UI Kits & Layouts`, and `VFX Flipbooks` with live counts populated by `renderUnifiedLibrary()` on initial hydration, project changes, search typing, and WebSocket kit list updates.
  - Verified live on `amber_sands_showcase`: `All Creations: 8 (2s · 6k)`, `Sprites & Anims: 2`, `4/8-Dir: 1`, `Modular Rigs: 1`, `World Kits: 1`, `UI Kits & Layouts: 2`, `VFX Flipbooks: 1` — each kit card displays its sheet/atlas/GIF/UI layout preview and an **Open in Studio** button (`_collectUnifiedKits()` + `[data-open-kit-kind]` launcher).
- **1-Click Sprite Card Handoffs**:
  - Added **4/8-Dir** (`.use-dir-btn` / `.strip-dir-btn` → `_handoffAssetToDirStudio()`) and **2D Light** (`.handoff-light-btn` / `.strip-light-btn` → `_handoffTargetToLighting()`) directly on Library asset cards and Create Hub Recent Preview cards.

---

## 4. Tabbed Pro Refine Workbench & Canvas Hotkeys

Streamlined `#viewWorkbench` from one long scrolling inspector stack into a focused tabbed workstation:

- **Inspector Panel Tabs (`#wbInspectorTabs`, `setWbInspectorTab()`)**:
  - Five tabs: **Cleanup & Color** (`cleanup`), **Pixel & Palette** (`pixel`), **AI Edit & Upscale** (`ai`), **2D Lighting** (`lighting`), and **All Panels** (`all`), while `#wbQaCard` (`data-wbtab-panel="always"`) stays visible at all times.
  - Selecting canvas tools (`AI Mask`, `Pencil`/`Px Erase`/`Fill`/`Pick`, `Erase Brush`/`Set Pivot`) automatically switches to the matching inspector tab.
- **Shortcuts Bar (`#wbShortcutsBtn` / `#wbShortcutsPop`), Wheel Zoom & Hotkeys**:
  - `#wbCanvas` mouse-wheel zoom steps smoothly across `#wbZoomSel` presets (`1×`, `2×`, `4×`, `8×`).
  - Document `keydown` handler (inactive while typing inside form fields) supports `Ctrl+Z` / `Ctrl+Y`, `b` (Pencil), `e` (Pixel Erase), `m` (AI Mask + switches to `ai` tab), `g` (Fill), `i` (Pick), `v` (Compare Split), `[` / `]` (also matching `BracketLeft` / `BracketRight` for brush sizing), and `?` (shortcuts bar toggle).
  - Verified live in browser (`m` hotkey tab switch, wheel zoom `1× -> 2×`, `2D Light` handoff auto-tab, `? Shortcuts` bar) and Chromium Playwright (`[`: `6 -> 5`, `]`: `5 -> 6`).

---

## 5. Verification & Artifacts

- **Updated Files**:
  - [studio_ui/index.html](../studio_ui/index.html) (`2,319` lines, `670` unique IDs, `0` duplicates, balanced tags)
  - [studio_ui/static/css/layout.css](../studio_ui/static/css/layout.css) (`513` lines)
  - [studio_ui/static/css/components.css](../studio_ui/static/css/components.css) (`909` lines)
  - [studio_ui/static/js/app_core.js](../studio_ui/static/js/app_core.js) (`2,839` lines)
  - [studio_ui/static/js/app_workbench.js](../studio_ui/static/js/app_workbench.js) (`2,128` lines)
  - [tests/test_slice19_studio_ux.py](../tests/test_slice19_studio_ux.py) (`3` tests)
- **Full Test Suite**: `python -m pytest -v` → **`107 passed in 86.27s`** (`0 failed`, `0 skipped`), passing all Slice 18 + Slice 19 UI/static/live-route checks alongside all backend/MCP tests.
- **Visual Evidence (`docs/evidence/slice19_studio_ux/`)**:
  - [01_split_4dir_above_fold.png](./evidence/slice19_studio_ux/01_split_4dir_above_fold.png) — 4/8-Dir Split Studio at `1440×900` (`scrollY = 0`)
  - [02_split_world_above_fold.png](./evidence/slice19_studio_ux/02_split_world_above_fold.png) — World Builder Split Studio at `1440×900` (`10×7` Autotile Painter above the fold)
  - [03_unified_library_all_creations.png](./evidence/slice19_studio_ux/03_unified_library_all_creations.png) — Unified Multi-Asset Library (`All Creations 8`, `6` kits + `2` sprites)
  - [04_tabbed_workbench_lighting_and_hotkeys.png](./evidence/slice19_studio_ux/04_tabbed_workbench_lighting_and_hotkeys.png) — Tabbed Workbench on `2D Lighting` + `? Shortcuts` bar
  - [05_activity_drawer_and_responsive_1024.png](./evidence/slice19_studio_ux/05_activity_drawer_and_responsive_1024.png) — Responsive `1024×800` collapsed split layout with opaque bottom-right floating Activity Drawer
