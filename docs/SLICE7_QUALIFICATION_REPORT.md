# GameAssetStudio — Slice 7 Qualification Report (Open-Ended World Kits & VFX Flipbook Studio)

- **Branch:** `slice7-worlds-and-vfx` (branched from `main` @ `d506f99`; private repo untouched visibility)
- **Status:** **PASS**
- **Qualification Date:** 2026-11-22
- **Automated Test Suite (`python -m pytest -v`):** **`44 passed in 21.72s`** (`0` failed, `0` skipped)
- **Workspace Isolation:** `git -C  status --short` clean (`0` uncommitted changes)

---

## 1. Scope Implemented

Activated the final 3 disabled Create categories (**Tilesets**, **Environments**, **VFX**) with open-ended, zero-lock-in asset production across local GPU generation, mathematical QA, interactive browser tooling, MCP automation, and Godot 4 + generic exporters:

1. **Neutral Style Profiles (`profiles/`):**
   - `profiles/world_tile_texture.json` (`cutout: "none"`, flat tileable terrain textures)
   - `profiles/world_prop_sprite.json` (`cutout: "birefnet"`, isolated environment props)
   - `profiles/vfx_sprite.json` (`cutout: "none"`, luminous VFX core on `#000000`)
2. **Open-Ended World Kits (`studio_runtime/world_kit.py`, `studio_runtime/world_kit_exporters.py`, `scripts/generate_world_kit.py`):**
   - Two-pass toroidal wrap blending (`make_seamless_tile`) and horizontal wrap blending (`make_horizontal_seamless_backdrop`).
   - 4-bit cardinal (`N=1, E=2, S=4, W=8`) 4×4 autotile atlas synthesis (`build_autotile_atlas`) with shifted variants (`tile_variant_a`, `tile_variant_b`).
   - Genre-neutral brief synthesis (`suggest_world_kit_from_brief`) supporting `top_down`, `side_scroller`, `isometric`, `pixel_crisp`, optional backdrops, and `0..N` props.
   - Mathematical QA (`run_world_kit_qa`) checking edge seam continuity (`high_seam_discontinuity`, `high_horizontal_seam`) and prop cutout hygiene (`prop_missing_transparency`, `prop_solid_background`, `prop_edge_clipped`, `empty_prop`).
   - Exporters (`export_world_kit_pack`): `godot4` emits 2-source `TileSet` (`tileset/world_tileset.tres` with `TileSetAtlasSource_0` 16 coords + `TileSetAtlasSource_1` secondary ground), `scenes/world_demo.tscn` + `scenes/world_demo.gd` using Godot 4 `TileMapLayer`, `texture_filter = 1` when `pixel_crisp`, and zero global `class_name`; `generic` emits PNGs + `world_manifest.json` + `IMPORT_README.md` (`0` Godot files).
3. **VFX Flipbook Studio (`studio_runtime/vfx_kit.py`, `studio_runtime/vfx_kit_exporters.py`, `scripts/generate_vfx_kit.py`):**
   - Unpremultiplied additive + edge-clean extractor (`extract_vfx_rgba`) eliminating pitch-black borders when compositing bright effects.
   - Multi-frame flipbook synthesis (`synthesize_vfx_flipbook`) across `burst`, `slash`, `aura_loop`, `projectile`, and `smoke_plume` outputting individual frames, spritesheets, and animated GIF previews.
   - Flipbook QA (`run_vfx_kit_qa`) detecting frozen flipbooks (`frozen_vfx_flipbook`), empty frames (`empty_vfx_frame`), border clipping (`vfx_edge_clipped`), broken loop seams (`high_loop_seam`), and abrupt tails (`abrupt_end_frame`).
   - Exporters (`export_vfx_kit_pack`): `godot4` emits `resources/vfx_frames.tres` (`SpriteFrames` + `AtlasTexture`), `scenes/vfx_demo.tscn` + `scenes/vfx_demo.gd` (`AnimatedSprite2D` with `CanvasItemMaterial blend_mode = 1` when `additive`, optional `texture_filter = 1`, zero `class_name`); `generic` emits spritesheet + frames + `vfx_manifest.json` (`0` Godot files).
4. **Projects, HTTP API, 45-Tool MCP Server, & Dashboard UI (`studio_runtime/projects.py`, `studio_ui/server.py`, `studio_mcp/server.py`, `studio_ui/index.html`):**
   - Extended project linkage (`linked_world_kits`, `linked_vfx_kits`), added 16 `/api/world_kits*` + `/api/vfx_kits*` routes with HTTP 400 malformed JSON validation and WebSocket broadcasts (`world_kits_list`, `vfx_kits_list`), and expanded MCP registry from `33` to **`45`** tools (`+6` world tools, `+6` VFX tools).
   - Enabled all `7/7` Create cards in `studio_ui/index.html` (`308` unique HTML IDs, `0` duplicates), adding `#composerWorldSection` + `#worldEditorCard` (interactive 10×7 autotile painter `#wkCanvas`, 3×3 wrap check, backdrop & prop cards) and `#composerVfxSection` + `#vfxEditorCard` (animated `#vfxPlayerCanvas` with Play/Pause, scrubber, Dark/Light/Checker backdrop toggles).

---

## 2. Live Local GPU Generation & Persistence Verification (`pbr20`, Linked to `creature_rpg`)

### A. `mossy_ruins_world` (`top_down`, `128px`, 8 components)
- **Timings:** Initial 5-item GPU batch (`tile_primary`, `tile_secondary`, `backdrop_parallax`, `prop_stone_lantern`, `prop_oak_barrel`) completed in `93.91s` (`reroll_count: 0`, `stills_avg_s: 18.78`); prop BiRefNet cutout regeneration (`--only prop_stone_lantern,prop_oak_barrel`, `CUDAExecutionProvider`) completed in `80.04s` (`reroll_count: 0`).
- **QA Metrics (`avg_score: 100.0`, `flagged_count: 0`, `max_seam_delta: 14.51`):**
  - `tile_primary`: QA `100`, Seam Δ `13.93`
  - `tile_secondary`: QA `100`, Seam Δ `14.0`
  - `tile_variant_a`: QA `100`, Seam Δ `9.2`
  - `tile_variant_b`: QA `100`, Seam Δ `14.51`
  - `atlas_autotile`: QA `100` (`512×512`, 16 masks)
  - `backdrop_parallax`: QA `100`, Seam Δ `3.01` (`1024×512`)
  - `prop_stone_lantern`: QA `100`, Foreground `27.4%` (`BiRefNet` cutout)
  - `prop_oak_barrel`: QA `100`, Foreground `43.5%` (`BiRefNet` cutout)
- **Review & Restart Persistence:** Approved `8/8` components via `"user"`; restarted `studio-ui` Docker container and verified persisted metadata & approval counts via `GET /api/world_kits/mossy_ruins_world`.

### B. `plasma_burst_vfx` (`burst`, `additive`, 8 frames `256px` @ `16fps`)
- **Timings:** `62.73s` (`reroll_count: 0`, `stills_encode_s: 17.15`)
- **QA Metrics (`score: 100`, Grade `A`, `flags: []`):** `motion_delta: 11.37`, `peak_fg_pct: 29.95%`, `tail_fg_pct: 0.1%`, `clipped_frames: 0`.
- **Review & Restart Persistence:** Approved via `"user"`; persisted across `studio-ui` restart.

### C. `arcane_aura_vfx` (`aura_loop`, `additive`, 8 frames `256px` @ `12fps`, `loop: true`)
- **Timings:** `58.39s` (`reroll_count: 0`, `stills_encode_s: 17.04`)
- **QA Metrics (`score: 100`, Grade `A`, `flags: []`):** `motion_delta: 12.08`, `loop_seam_delta: 14.77`, `peak_fg_pct: 31.71%`, `tail_fg_pct: 21.67%`, `clipped_frames: 0`.
- **Review & Restart Persistence:** Approved via `"user"`; persisted across `studio-ui` restart.

---

## 3. Real Godot 4.7.2 & Generic Exporter Verification

- **Engine Packs Exported (`approvedOnly: true`):**
  - `mossy_ruins_world` (`godot4`: `res://packs/mossy_ruins_world`, `generic`: 0 Godot files verified)
  - `plasma_burst_vfx` (`godot4`: `res://packs/plasma_burst_vfx`, `generic`: 0 Godot files verified)
  - `arcane_aura_vfx` (`godot4`: `res://packs/arcane_aura_vfx`)
- **Godot 4.7.2 Headless Import & OpenGL3 Capture (`RTX 5070 Ti` OpenGL 3.3.0):**
  - `--headless --import --quit`: **`RC: 0`**, `0` import/parse errors across 26 imported assets.
  - OpenGL3 `SubViewport` verification (`1920×1080`, `RC: 0`, `GODOT_SLICE7_ALL_OK`):
    - `WORLD_VERIFIED cells=96 props=2` (`TileMapLayer` autotiled cobblestone island surrounded by meadow ground + clean transparent `prop_stone_lantern` and `prop_oak_barrel` over ruins backdrop).
    - `BURST_VERIFIED frames=8` (`AnimatedSprite2D` + `CanvasItemMaterial blend_mode = 1`).
    - `AURA_VERIFIED frames=8 loop=true` (`SpriteFrames` loop verified).

---

## 4. Playwright Browser Dashboard Verification (`http://127.0.0.1:8190/`)

Verified across repeated runs after final UI CSS/cutout fixes (`BROWSER_HOST_FACTS` confirmed visited origin `http://127.0.0.1:8190`, `blocked_origins: none`):

- **All `7/7` Create Categories Active:** `#catCharactersBtn`, `#catItemsBtn`, `#catAnimationsBtn`, `#catUiKitsBtn`, `#catTilesetsBtn`, `#catEnvironmentsBtn`, `#catVfxBtn` enabled (`0` `.cat-card:disabled`, `0` "Coming Soon" badges).
- **Network Health & Unique Locators:** `0` HTTP `>= 400` responses across tracked sessions (`0/47`, `0/29`, `0/19`); `#worldEditorCard.open` (`count=1`), `#wkComponentsGrid .uik-comp-card` (`count=8`, `8/8 Approved`), `#vfxEditorCard.open` (`count=1`).
- **Interactive Controls & Visual Inspection:** Verified `#wkCanvas` click autotile painting, `#vfxPlayerCanvas` checkerboard toggle & frame scrubber (`Frame 4/8 · 16 FPS`), and zero horizontal overflow (`scrollWidth <= innerWidth`) at both **`1440×900`** (`html/body/main` width `1425`) and **`1024×800`** (`html/body/main` width `1009`) across both World Kit and VFX views.

---

## 5. Evidence Files (`docs/evidence/slice7/`)

- `docs/evidence/slice7/slice7_world_and_vfx_sheet.png` — Combined contact sheet of mossy tiles, 4×4 autotile atlas, transparent props, parallax backdrop, plasma burst & arcane aura flipbooks
- `docs/evidence/slice7/godot_world_tilemap_1080p.png` — Godot 4.7.2 OpenGL3 render of `TileMapLayer` autotiles, meadow ground, props & backdrop
- `docs/evidence/slice7/godot_vfx_burst_1080p.png` — Godot 4.7.2 OpenGL3 render of `plasma_burst_vfx` (`blend_mode = 1`)
- `docs/evidence/slice7/godot_vfx_aura_1080p.png` — Godot 4.7.2 OpenGL3 render of `arcane_aura_vfx` (`loop = true`, `blend_mode = 1`)
- `docs/evidence/slice7/dashboard_world_kit_1440p.png` — Dashboard `#worldEditorCard` with interactive autotile canvas & 8 approved components
- `docs/evidence/slice7/dashboard_vfx_player_1440p.png` — Dashboard `#vfxEditorCard` playing scrubbed `plasma_burst_vfx` on checkerboard backdrop

---

## 6. Known Limitations & Issues Caught During Verification

- **VFX Kinematic Flipbook Synthesis:** Multi-frame VFX effects (`burst`, `slash`, `aura_loop`, `projectile`, `smoke_plume`) derive motion frames deterministically from a single GPU-generated core hero sprite rather than running per-effect `I2V` video diffusion, favoring edge hygiene, exact loop closure, and ~60s generation times.
- **Asymmetric Horizon Lighting in Seamless Backdrops:** `make_horizontal_seamless_backdrop` mathematically enforces zero wrap seam (`seam_delta = 3.01`), though when the raw generated skyline has strongly asymmetric left-vs-right brightness (bright mist on left, dark trees on right), the center cosine blend zone retains a visible vertical brightness transition.
- **Playwright Sandbox API:** `page.evaluate()` and direct `page.on('console')`/`page.on('pageerror')` bindings are restricted inside the browser worker sandbox; verification relied on DOM bounding-box/strict-locator checks, HTTP network logs (`0` responses `>= 400`), and visual inspection of screenshots.
- **Defects Found & Fixed Prior to Sign-Off:** Visual inspection and Godot runtime verification caught (1) a batch-default `cutout="none"` override in `scripts/generate_world_kit.py` that initially left dark backdrops behind props (fixed + guarded via `prop_solid_background` QA check and re-run on GPU), (2) missing commas in multi-prop GDScript `PROP_PATHS` output, (3) missing secondary terrain source (`TileSetAtlasSource_1`) in Godot `world_tileset.tres`, and (4) `.uik-comp-thumb` CSS class mismatch causing horizontal overflow in `#wkComponentsGrid`.
