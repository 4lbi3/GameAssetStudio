# GameAssetStudio — Slice 14 & Slice 15 Qualification Report (Tranche 3)

**Branch:** `slice14-15-ui-builder-and-2d-lighting` (branched from `slice12-13-modular-rigs-and-pixel-editor` @ `3149a88`)  
**MCP Tools Registered:** `90` (`+10` new tools across Slice 14 and Slice 15)  
**Target Scope:** Interactive Visual UI Layout Builder (`Slice 14`) and Non-Destructive 2D Lighting & Material Maps (`Slice 15`) integrated across core Python runtime, HTTP API, MCP server, project workspaces, and live web dashboard.

---

## 1. Slice 14 — Visual UI Layout Builder

### Implemented Architecture
- **`studio_runtime/ui_layout_builder.py`:**
  - Safe workspace CRUD (`create_ui_layout`, `list_ui_layouts`, `get_ui_layout`, `update_ui_layout`, `delete_ui_layout`) with containment checks (`safe_layout_dir`).
  - `ANCHOR_PRESETS` (`top_left`, `top_center`, `top_right`, `center_left`, `center`, `center_right`, `bottom_left`, `bottom_center`, `bottom_right`, `full_rect`) and `compute_responsive_rect()` preserving exact anchor edge/corner/center offsets when reflowing across screen resolutions (`1280×720`, `1920×1080`, `800×600`, `390×844`).
  - `9` element widget types (`panel`, `button`, `bar`, `slot`, `slot_grid`, `label`, `icon`, `separator`, `tab_bar`), `snap_value()` grid snapping, `5` starting templates (`hud`, `inventory`, `dialogue`, `main_menu`, `blank`), true clamped 9-slice compositor (`_draw_nine_slice`), and cross-viewport QA (`run_ui_layout_qa`).
- **`studio_runtime/ui_layout_exporters.py` (`godot4`, `unity`, `generic`):**
  - **Godot 4:** Copies kit textures, emits `theme/ui_theme.tres` (when full theme textures exist), `scenes/<slug>.tscn` (`format=3`, dynamic `load_steps = len(ext_resources) + len(sub_resources) + 1`, `NinePatchRect`, `Button`, `ProgressBar`, `GridContainer`, `TabBar`, `Label`, `TextureRect` with exact anchors/offsets), and `scenes/<slug>.gd` with `signal action_triggered(action_id: String)` plus bar/label helpers.
  - **Unity uGUI:** Emits `unity/ui_layout_unity.json` (`CanvasScaler` `ScaleWithScreenSize` + Y-up `RectTransform` `anchorMin`/`anchorMax`/`anchoredPosition`/`sizeDelta` + `nineSliceBorder`), `textureType: 8` `.png.meta` files with deterministic MD5 GUIDs & 9-slice `spriteBorder`, and `unity/Assets/Editor/ImportGameAssetStudioUILayout_<Pascal>.cs` C# MenuItem script building a `.prefab` hierarchy.
  - **Generic:** Emits `layout_manifest.json`, `preview.png`, `qa_report.json`, and textures ZIP.
- **`studio_runtime/projects.py`:** Backward-compatible `linked_ui_layouts`, `ui_layout_count`, and `attach_ui_layout_to_project`.
- **Dashboard (`Create -> UI Kits -> 2. Visual Layout Builder`):** Live 3-column canvas editor with 9-slice rendering, drag-to-move, bottom-right handle resize, responsive viewport toggle, snap grid, yellow anchor overlay, z-ordered layers list, property inspector, and engine ZIP export.

---

## 2. Slice 15 — 2D Lighting & Material Maps

### Implemented Architecture
- **`studio_runtime/material_maps.py`:**
  - Works non-destructively across all `7` Refine targets (`job_still`, `job_animation`, `world_component`, `vfx_kit`, `ui_component`, `directional_direction`, `directional_clip`), writing sidecars under `_materials/<target_key>/` (`normal.png`, `height.png`, `emissive.png`, `roughness.png`, `lit_preview.png`, `materials.json` with `source_sha256` staleness detection) without modifying source PNG bytes or resetting review approvals.
  - **Normal & Height Generation:** Vectorized `numpy` + `scipy.ndimage` (`distance_transform_edt` hemispherical silhouette dome + multi-scale Gaussian relief, or seamless `mode="wrap"` periodicity for terrain tiles) convolved with `SCHARR_X`/`SCHARR_Y` via `ndimage.correlate` (true finite-difference sign in OpenGL `+X right, +Y up, +Z out`, optional `invert_y` DirectX mode). Sequence spritesheets are sliced per cell frame before normal/height calculation so silhouette domes never bleed across adjacent cells.
  - **Emissive & Roughness Maps:** `auto_glow`, `saturation_bright`, `luminance`, `color_key`, and `off` emissive isolation modes plus local slope/luminance roughness estimation.
  - **Lighting & Engine Bundles:** Vectorized Blinn-Phong 2D multi-point-light renderer (`render_lit_preview`, up to 4 lights) + live client-side 60 FPS interactive `#wbLightCanvas` point-light stage in `Refine`. Exports **Godot 4** (`CanvasTexture` + `ShaderMaterial` + `PointLight2D` preview `.tscn` + orbit script), **Unity URP 2D** (`_Normal.png` `textureType: 1`, `_Mask.png` `[Height, 1-Roughness, Emissive, Alpha]`, main sprite `.png.meta` with `_NormalMap` & `_MaskTex` `secondarySpriteTextures`, plus C# importer), and **Generic** bundles.

---

## 3. Verified Real-Asset Evidence & Metrics

All visual proofs were generated from real project assets and inspected directly:

1. **`docs/evidence/slice14_15/slice14_ui_layout_builder_proof.png` (`1328×848`):**
   - Renders real UI kit `dark_fantasy_inventory` across `HUD 1280×720` (with 16px snap grid + anchor overlay), responsive `1920×1080` reflow (corners/center pinned), compact `800×600` (`0` clipped, `0` interactive overlaps), and `Inventory 1280×720` (`QA 100/100 Grade A` on both templates).
2. **`docs/evidence/slice14_15/slice15_2d_lighting_and_materials_proof.png` (`1660×746`):**
   - `Harbor Courier (384×384)` sprite: `mean_normal_z = 0.9439`, `normal_unit_error_max = 0.0`, `emissive_coverage_pct = 3.57%`, `tile_mode = False`.
   - `Lighthouse Shrine (384×384)` prop (`emissive_threshold = 0.65`): `mean_normal_z = 0.9012`, `normal_unit_error_max = 0.0`, `emissive_coverage_pct = 43.36%`.
   - `Mossy Cobble (128×128, 2×2 tiled)` terrain (`tile_mode = True`, `normal_strength = 3.2`): `mean_normal_z = 0.9509`, `normal_unit_error_max = 0.0`, `tile_seam_delta = 0.0654`.
3. **Live Browser Verification (`http://127.0.0.1:8190` via `browser` subagent):**
   - **`docs/evidence/slice14_15/dashboard_slice14_ui_builder_1440p.png`:** Created `"Browser QA UI Layout"` with `dark_fantasy_inventory`, verified `QA 100/100 (A)`, added `BUTTON 11`, verified `1920×1080` / `1280×720` reflow and `0px` horizontal overflow at `1440×900` & `1024×800`.
   - **`docs/evidence/slice14_15/dashboard_slice15_2d_lighting_1440p.png`:** Loaded `still:harbor_courier (384×384)`, generated maps (`Maps Ready`, `384×384 · opengl_+y · Tile: Bevel · Mean Nz: 0.9439 · Emissive: 3.57%`), aimed live point light over `#wbLightCanvas`, verified 4 loaded map thumbnails.
   - Follow-up browser verification after tightening `.wb-sticky-canvas` media breakpoint to `min-width: 1121px` confirmed `static` non-sticky behavior at `1024×800` (`overlapsMatCard: false`, identical `-3008.0px` scroll delta), `0` console errors, `0` uncaught page errors, `0` HTTP `>= 400` responses, and `0px` horizontal overflow at both `1024×800` and `1440×900`.

---

## 4. Automated Test Coverage & Honest Limits

- **Targeted Unit + Integration Verification Run:** `tests/test_slice14_15_ui_builder_and_materials.py` (4 tests covering CRUD, snapping, responsive anchors, QA flags, Godot 4 / Unity / Generic layout exporters, sphere OpenGL/DirectX normals, seamless tile mode, lighting attenuation, and Godot 4 / Unity URP 2D material exports) + `test_mcp_tool_registry_and_metadata_tools` (`90` tools) + `test_mcp_and_api_slice14_and_15_lifecycle` (live MCP + HTTP + `400` bad-JSON guard) passed `6/6 in 4.73s` against the live Docker UI server.
- **Full Regression Run:** Executed cleanly on the full repository test suite immediately after all documentation edits (verified in final commit checks).
- **Honest Scope Limits:**
  - Godot 4 `.tscn`/`.tres` and Unity C#/`.meta` assets are validated structurally via automated assertions (including exact `load_steps`, `RectTransform` anchor math, and `secondarySpriteTextures` GUIDs) rather than launched inside external headless Godot or Unity editors in this environment.
  - Single-image 2D normal estimation infers height geometrically from silhouette distance and luminance relief; strongly stylized ink/cel shading or bright sunlit diffuse albedo (`Lighthouse Shrine` at lower thresholds) benefits from tuning `Normal Strength`, `Silhouette Bevel`, and `Emissive Detection` controls provided in the UI.
  - The browser UI does not run client-side video encoding; real-time lighting runs interactively on a 240×240 cached pixel buffer at 60 FPS for responsiveness while full-resolution exports use the backend NumPy/SciPy maps.
