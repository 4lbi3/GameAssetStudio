# Slice 18 — Concept-Faithful UI Redesign, Modular Frontend Refactor & Dogfooding Pipeline Fixes

**Branch:** `slice18-ui-redesign-and-style-fixes` (off `main` @ `bb1c4a5`, pushed to `origin`; `main` remains untouched pending human visual sign-off)  
**Test Verdict:** `104 passed in 87.81s` (`0 failed`, `0 skipped`) via `python -m pytest -v` on Windows host against live `http://127.0.0.1:8190` (`game-asset-studio-ui`)  
**Browser Verdict:** `0` console errors, `0` uncaught page errors, `0` HTTP `>= 400` responses across all tested views (`1440x900` and `1024x800`), `0px` horizontal overflow (`1425 <= 1440` and `1009 <= 1024`).

---

## 1. Visual UI Redesign (Concept-Faithful Shell + Hub & Dedicated Studio Pages)

Redesigned the dashboard UI around a deep midnight-navy and cobalt visual language (`#070B14` canvas, `#0B1120` persistent sidebar, `#111A30` elevated panels, `#2563EB -> #4F46E5` primary CTA gradient, `#38BDF8` active studio accent) with a clean Create Hub that launches each studio on its own dedicated page:

- **Create Hub (`#create`) vs Dedicated Studio Pages (`#studio/<cat>`, `#studio/<cat>/<sub>`)**:
  - **Create Hub (`#viewCreate:not(.studio-open)`)** displays the Hero Prompt Router, Active Project summary, 7 full-width studio cards (`.hub-cat-grid` in `#createHubCardsSection`), and the Production Status / Recent Preview strip (`#createSideColumn`) without any stacked forms or interactive editors cluttering the landing page.
  - **Dedicated Studio Page (`#viewCreate.studio-open`)** hides the Hub hero/cards and opens `#studioPageHeader` (`← All Studios` `#studioBackHubBtn`, `#studioPageTitle`, `#studioPageDesc`, and `View Assets in Library`) above `#studioComposerCard` and only the active studio's editor panel.
  - **URL Hash Routing (`applyHashRoute()` / `hashchange`)** supports `#create`, `#studio/<cat>`, `#studio/<cat>/<sub>`, `#library`, `#compare`, `#workbench`, `#scenes`, and `#projects` so browser Back/Forward buttons transition smoothly between Create Hub and individual Studios.
- **Persistent Navigation Rail & Studios Quick-Jump Sidebar (`.sidebar`)**:
  - Top navigation pills (`Create`, `Library`, `Compare`, `Refine`, `Scenes`, `Projects`) plus direct **STUDIOS** shortcuts (`#railHeroStudioBtn`, `#railDirStudioBtn`, `#railModStudioBtn`, `#railWorldStudioBtn`, `#railUiStudioBtn`, `#railLayoutStudioBtn`, `#railVfxStudioBtn`) and the bottom **Simple / Advanced** mode switch (`#modeSimpleBtn` / `#modeAdvBtn`).
  - Uses `position: fixed` on desktop (`> 1120px`) with `scroll-margin-top: 72px` so sidebar coordinates stay invariant when scrolled and collapses cleanly into a compact top strip at `<= 1120px` (verified at `1024x800`).
- **Top Breadcrumb & Project Header (`.topbar`)**:
  - Live `#topbarBreadcrumb` dynamically tracks active project, clickable `Create Hub` link (`#bcCreateHubBtn`), studio page, and sub-mode (`updateTopbarBreadcrumb()`), alongside `#activeProjectSel`, `+ New`, GPU Ready status (`#topGpuPill`), and FIFO Queue control (`.adv-only`).
- **Hero Prompt Router (`#createHeroBanner`)**:
  - Centered hero banner backed by artwork (`hero_banner_bg.png`) with `#heroQuickPromptInput` + `#heroQuickGenBtn` (`routeHeroPromptToStudio()`), automatically opening the dedicated target studio page (`vfx`, `ui_kits`, `tilesets`, `environments`, `items`, or `characters`) with the brief pre-filled and zero accidental GPU jobs triggered.
- **Artwork-Backed Studio Category Grid (`.hub-cat-grid`)**:
  - Seven category cards (`Characters & Creatures`, `Tilesets & Worlds`, `UI Kits & Layouts`, `VFX Flipbooks`, `Items & Icons`, `Animations`, `Environments & Props`) rendered with local PNG covers under `studio_ui/static/cards/` and top-right corner badges (`4/8-Dir`, `Autotile`, `HUD`, `FX`, `Icons`, `Cycles`, `Props`) positioned clear of card titles (`117.19px` vertical clearance measured at `1440x900`).
- **Library KPI Summary Strip (`#libStatsBar`)**:
  - Four summary cards above the Asset Library toolbar displaying live Visible Assets (`#libStatTotal`), Approval Rate (`#libStatAppRate`), Pending Review (`#libStatPending`), and Workspace Scope (`#libStatProj`).

---

## 2. Modular Frontend & Static Server Architecture

Refactored the previous ~9,200-line monolithic `studio_ui/index.html` into modular static assets served safely by [studio_ui/server.py](../studio_ui/server.py):

| Artifact | Purpose | Size / Lines |
|---|---|---:|
| [studio_ui/index.html](../studio_ui/index.html) | Semantic app shell, sidebar, topbar, Hub cards, `#studioPageHeader`, library KPIs & legacy IDs (`0` duplicate IDs) | 2,277 lines |
| [studio_ui/static/css/tokens.css](../studio_ui/static/css/tokens.css) | Midnight-navy, cobalt gradient, cyan accent & elevation design tokens | 53 lines |
| [studio_ui/static/css/layout.css](../studio_ui/static/css/layout.css) | Fixed sidebar shell, sticky topbar, Create Hub vs `.studio-open` rules, `.hub-cat-grid`, KPI cards & `<= 1120px` responsive rules | 479 lines |
| [studio_ui/static/css/components.css](../studio_ui/static/css/components.css) | Forms, dark-navy cards, checkerboard transparent stages, segmented tabs, workbench & 2D lighting controls | 761 lines |
| [studio_ui/static/js/app_core.js](../studio_ui/static/js/app_core.js) | State, WebSocket sync, view/category switching, asset library filtering & project management | 2,819 lines |
| [studio_ui/static/js/app_studios.js](../studio_ui/static/js/app_studios.js) | Directional 4/8-dir, Modular Rigs, World Builder autotiles/props, UI Kits, Layout Builder, VFX & Scene Assembler | 2,048 lines |
| [studio_ui/static/js/app_workbench.js](../studio_ui/static/js/app_workbench.js) | Pixel editor, AI Mask inpainting, 2D Lighting live preview, `openCreateHub()` / `openStudioPage()` hash routing, KPIs & `connectWs()` | 1,651 lines |
| [studio_ui/server.py](../studio_ui/server.py) | Added `STATIC_DIR` & `GET /static/{relpath:.+}` with `target.relative_to(STATIC_DIR)` path-traversal guard | +15 lines |
| `studio_ui/static/cards/*.png` | 8 artwork PNGs (`hero_banner_bg`, `card_characters`, `card_worlds`, `card_ui_kits`, `card_vfx`, `card_items`, `card_animations`, `card_environments`) | 8 PNGs |

Syntax verified cleanly across all three JavaScript modules (`node --check`).

---

## 3. Dogfooding Pipeline Fixes (from Phase 1 Live-GPU Showcase Findings)

Addressed three generation/QA findings uncovered during the Phase 1 live-GPU run (`amber_sands_showcase`):

1. **Scoped VFX & Seamless Ground Prompt Injection ([studio_runtime/style_guide.py](../studio_runtime/style_guide.py))**:
   - Updated `compile_style_directives()` so `"vfx"` and `"world_tile"` categories omit project `art_direction`, `lighting`, and `reference_paths` (preventing environment/sun-shaft leakage onto spell flipbooks and top-down tile textures), while `"world_tile"` injects flat seamless orthographic ground constraints (`"flat seamless orthographic top-down ground texture, no stairs, no buildings, no characters"`).
2. **Scoped Outline Consistency Metric ([studio_runtime/style_guide.py](../studio_runtime/style_guide.py))**:
   - Updated `analyze_project_consistency()` so `outline_vals` and `outline_style_mismatch` evaluate only transparent cutout sprite/prop categories (`("still", "directional", "world_prop", "modular_character")`), preventing opaque textures (`world_tile`), UI sheets, or additive VFX flipbooks from skewing outline spread checks.
3. **Stronger Straight Front (`"s"`) Turnaround Directive ([studio_runtime/directional_character.py](../studio_runtime/directional_character.py))**:
   - Strengthened the `"s"` entry in directional turnaround directives to explicitly enforce symmetrical front-facing anatomy and reject three-quarter or sideways poses.
- Covered by regression test `test_slice18_dogfooding_vfx_world_tile_scoping_and_outline_exclusion` in [tests/test_slice11_style_consistency.py](../tests/test_slice11_style_consistency.py).

---

## 4. Live Browser QA & Verification Matrix

Tested interactively in Chromium against live `http://127.0.0.1:8190` on project `amber_sands_showcase` (*Amber Sands Alchemy*):

- **Error / Network Integrity**: `0` console errors, `0` uncaught page errors, `0` failed HTTP requests (`status >= 400`).
- **Responsive Overflow**:
  - `1440x900`: `html` / `body` bounding width = `1425px` (`<= 1440px`, `0px` horizontal overflow).
  - `1024x800`: `html` / `body` / `.sidebar` / `main` width = `1009px` (`<= 1024px`, `0px` horizontal overflow).
- **Interactive Flows Verified**:
  - `#activeProjectSel` -> `amber_sands_showcase` synced `#topbarBreadcrumb`, active style banner, and project assets.
  - Landing `/` shows clean Create Hub only (`hero` + 7 Hub cards + status/preview row; composer & editor cards hidden).
  - Clicking `#catTilesetsBtn` opens dedicated `#studio/tilesets` World Builder page (`← All Studios`, `Amber Oasis Courtyard`), browser `Back` returns cleanly to Create Hub, clicking `#railDirStudioBtn` opens `#studio/characters/dir` (`4/8-Direction Turnaround Studio` with `dune_alchemist_4dir`), and clicking `#studioBackHubBtn` returns to `#create`.
  - `#heroQuickPromptInput` (`"glowing amethyst spell fireball vfx"`) + `#heroQuickGenBtn` opens dedicated `VFX Flipbooks` studio page and populates `#vfxBriefInput` / `#vfxPromptInput` cleanly.
  - `#modeAdvBtn` / `#modeSimpleBtn` toggles `body.ui-simple`.
  - Library `#libStatsBar`, Workbench `dune_alchemist` + `2D Lighting & Material Maps` (`Lit 2D`), and Projects Style Bible render cleanly with zero clipped badges (`0` card title/badge intersections across all 7 `.hub-cat-grid` cards at both `1440x900` and `1024x800`).
- **Full Pytest Suite**: `python -m pytest -v` -> **`104 passed in 87.81s`** (`0 failed`, `0 skipped`), including all 4 tests in [tests/test_slice18_ui_redesign.py](../tests/test_slice18_ui_redesign.py) and `test_slice18_dogfooding_vfx_world_tile_scoping_and_outline_exclusion`.

---

## 5. Visual Evidence (`docs/evidence/slice18_ui_redesign/`)

- [01_create_hub_hero_and_cards.png](./evidence/slice18_ui_redesign/01_create_hub_hero_and_cards.png) — Create Hub at `1440x900` (fixed rail, breadcrumb, hero prompt router, 7 artwork category cards, project status & recent previews)
- [02_character_4dir_studio.png](./evidence/slice18_ui_redesign/02_character_4dir_studio.png) — 4/8-Dir Character Studio (`dune_alchemist_4dir` turntable, N/E/S/W compass, turnaround strip)
- [03_world_kit_studio.png](./evidence/slice18_ui_redesign/03_world_kit_studio.png) — World Kit Studio (`amber_oasis_world` interactive 10x7 autotile painter, 3x3 wrap check & tiles inspector)
- [04_asset_library_kpi_grid.png](./evidence/slice18_ui_redesign/04_asset_library_kpi_grid.png) — Asset Library (`#libStatsBar` KPI strip, filter chips & project assets)
- [05_refinement_workbench.png](./evidence/slice18_ui_redesign/05_refinement_workbench.png) — Refinement Workbench (`dune_alchemist` canvas split + 2D Lighting & Material Maps)
- [06_projects_style_bible.png](./evidence/slice18_ui_redesign/06_projects_style_bible.png) & [06b_projects_style_bible_controls.png](./evidence/slice18_ui_redesign/06b_projects_style_bible_controls.png) — Projects workspace & Art Style Bible settings
- [07_responsive_1024x800.png](./evidence/slice18_ui_redesign/07_responsive_1024x800.png) — Compact `1024x800` responsive shell with `0px` horizontal overflow
