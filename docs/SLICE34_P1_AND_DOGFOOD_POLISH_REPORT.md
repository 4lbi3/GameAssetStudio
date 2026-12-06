# Slice 34 Report — Audit 16 P1 Wiring & Dogfood Round 1 Polish

**Branch:** `feat/slice34-p1-wiring-and-dogfood-polish` merged `--no-ff` onto `main`
**Predecessor:** Slice 33 (`cfed751`, merged onto `main` @ `f400b27`)
**Sources Addressed:**
- [`16_SLICES_23_TO_32_VERIFICATION_AUDIT.md`](16_SLICES_23_TO_32_VERIFICATION_AUDIT.md) — All 12 `P1` items (`P1-1` through `P1-12`)
- [`DOGFOOD_LOG.md`](DOGFOOD_LOG.md) — Remaining Round 1 items (`#1`, `#5`, `#6`, `#11`, `#13`, `#17`, `#18`, `#22`, `#23`)

---

## 1. Audit 16 P1 Fixes (`P1-1` .. `P1-12`)

- **P1-1 (Skinned Mesh & Modular Stage Landmarks):**
  - Raised `skinned_mesh.CANONICAL_WORK_SIZE` from `160` to `384` in [skinned_mesh.py](../studio_runtime/skinned_mesh.py) and updated `test_slice30_modular_skinned_mesh_and_rigs.py` L357 to check against `sm["width"]`.
  - Updated `rasterize_skinned_mesh` to compare `tri_z_min` against `dst_z_px` so intra-joint bridge triangles do not double-alpha-over onto adjacent limb seams while distinct higher Z layers still alpha-over cleanly.
  - Updated `_hydrate_modular_character` in [modular_character.py](../studio_runtime/modular_character.py) to expose `skinned_mesh_rest_pose_norm` from `skinned_mesh.json` (stripped before saving) and updated `_computeModBonePoints` in [app_studios.js](../studio_ui/static/js/app_studios.js) to plot handles on fitted landmarks before `bone_overrides`.
- **P1-2 (BiRefNet Grounding Anchor CLI & Batch Wiring):**
  - Added `--anchor {center,bottom-center}` to [birefnet_cutout.py](../studio_runtime/birefnet_cutout.py) `main()`.
  - Added `_infer_cutout_anchor` and `anchor` parameter plumbing across `run_birefnet_cutout`, `cutout_birefnet_docker`, and `_run_cutout_entry` in [studio.py](../scripts/studio.py), defaulting character/monster/top-down sprite profiles to `"bottom-center"` while retaining `"center"` for props, UI icons, and VFX (with an `inspect.signature` guard for monkeypatched mocks).
- **P1-3 (Asymmetric Equipment `auto_mirror` Guard & `*_to_idle` Transition Prompts):**
  - Added `_detect_kit_asymmetric_equipment` in [directional_character.py](../studio_runtime/directional_character.py) and changed `create_directional_kit` `auto_mirror` default to `None` (automatically sets `False` when asymmetric handed gear is detected, while honoring explicit `True`/`False`). Updated `/api/directional_characters/generate` in [server.py](../studio_ui/server.py) and [studio_mcp/server.py](../studio_mcp/server.py) to preserve omitted `auto_mirror` as `None`.
  - Updated `_motion_template` in [generate_directional_character.py](../scripts/generate_directional_character.py) with dedicated recovery/settle prompts for `attack_to_idle`, `hurt_to_idle`, `jump_to_idle`, `walk_to_idle`, `run_to_idle`, and generic `*_to_idle` transitions.
- **P1-4 (Animation Studio UI Presets & FLF2V End Keyframe):**
  - Added `hurt`, `death`, `jump`, and `transition_one_way` presets to `#animPresetSel` in [index.html](../studio_ui/index.html) and updated `updateAnimEndKeyframeRow` / submission in [app_core.js](../studio_ui/static/js/app_core.js) so `#animEndKeyframeRow` and `endFile` work across `attack`, `death`, `hurt`, and `transition_one_way`.
- **P1-5 (World Kit Pixel-Crisp Seams, Iso Full-Period Diamond, & Godot `tile_layout = 5`):**
  - Updated `make_seamless_tile` and `_seam_blend_axis` in [world_kit.py](../studio_runtime/world_kit.py) to use `feather = 0` hard binary DP seam cuts when `pixel_crisp=True`.
  - Fixed `_project_square_to_iso_diamond` (`half = max(8, int(round(s / math.sqrt(2.0))))`) and updated `build_isometric_tile_atlas` so `mask=15` and `mask=0` omit artificial edge bevel darkening (`bevel = 1.0`), reserving directional bevel shading for transition masks `1..14` (updated [test_slice28_world_kits_tiles_and_terrains.py](../tests/test_slice28_world_kits_tiles_and_terrains.py) to check transition `t9` and seamless `t15`).
  - Added `tile_layout = 5` (`TILE_LAYOUT_DIAMOND_DOWN`) for isometric `TileSet` exports in [world_kit_exporters.py](../studio_runtime/world_kit_exporters.py).
- **P1-6 (Scene Assembler Canvas & Directional Kit URLs):**
  - Updated `renderSceneCanvas` in [app_studios.js](../studio_ui/static/js/app_studios.js) to read `world.blob_atlas_url` / `world.iso_atlas_url` with component fallback, changed `state.dirKits` to `state.directionalKits`, and fixed hero preview URLs from `/output/studio_jobs/...` to `/assets/...`.
- **P1-7 (UI Layout Containers, `bar` `label_position`, & Magnetic Snap):**
  - Added `+ VBox` (`vbox`), `+ HBox` (`hbox`), `+ Grid` (`grid_container`), and `+ Margin` (`margin_container`) toolbox buttons plus `#uilElParentSel` and `#uilElLabelPosSel` (`overlay`, `above`, `left`) in [index.html](../studio_ui/index.html) and [app_studios.js](../studio_ui/static/js/app_studios.js).
  - Updated `drawUiLayoutCanvas` to render `bar` labels in `above`/`left`/`overlay` positions and dashed container guides; updated drag snapping to use rendered `_uilRespRect` coordinates and full sibling edge/center magnetic guides.
- **P1-8 (UI Kit Pixel-Crisp Stepped Corners):**
  - Fixed `_box_sdf` `pixel_crisp` branch in [ui_kit.py](../studio_runtime/ui_kit.py) with true orthogonal staircase corner cutouts.
- **P1-9 (VFX Dark Smoke Alpha, `pot_grid` Wiring, & Multi-Row Material Maps):**
  - Hardened `extract_vfx_rgba(..., blend_mode="alpha")` in [vfx_kit.py](../studio_runtime/vfx_kit.py) to preserve dark charcoal smoke in mixed fire+smoke frames.
  - Added `_vfx_grid_dims` (`ALLOWED_ATLAS_LAYOUTS`) supporting `pot_grid` end-to-end through `create_vfx_kit`, `pack_vfx_sequence_frames`, [generate_vfx_kit.py](../scripts/generate_vfx_kit.py), [server.py](../studio_ui/server.py), and [studio_mcp/server.py](../studio_mcp/server.py), plus `anim_speed_min`/`anim_speed_max` clamping in [vfx_kit_exporters.py](../studio_runtime/vfx_kit_exporters.py) for `vfx_particles.tscn`.
  - Updated VFX sheet reconstruction in [material_maps.py](../studio_runtime/material_maps.py) to use `cols`/`rows` coordinates instead of assuming a 1-row strip.
- **P1-10 (Material Maps Solid-Core Glow, Frame-Scoped Brush, & Micro-Normals):**
  - Updated `auto_glow` in [material_maps.py](../studio_runtime/material_maps.py) with multi-scale prominence plus enclosed/standalone glowing-orb core preservation (keeping sunlit sand tiles below 1%).
  - Added optional `frame_index` scoping to `apply_material_brush_strokes` and `/api/workbench/materials/paint`, preserved albedo micro-normals when painting height maps, and removed the `slice(0, 64)` cap while passing `wbState.frameIdx` in [app_workbench.js](../studio_ui/static/js/app_workbench.js).
- **P1-11 (Inpaint/Outpaint LoRA Keys, Negative Conditioning Refs, & ESRGAN Enum):**
  - Added `_extract_style_lora` in [ai_inpaint.py](../studio_runtime/ai_inpaint.py) and reused it across both inpaint graph builders and both upscale builders in [ai_outpaint_upscale.py](../studio_runtime/ai_outpaint_upscale.py); removed `image1`/`image2` from negative `TextEncodeQwenImageEditPlus` nodes (`"31"`).
  - Added `"esrgan"` to `ai_upscale_preview` `mode` enum in [studio_mcp/server.py](../studio_mcp/server.py).
- **P1-12 (Snapshots `review.json`, Orphan Pruning, & LoRA YAML `arch:`):**
  - Included `"review.json"` in `project_snapshots.py` [project_snapshots.py](../studio_runtime/project_snapshots.py) linked-job snapshot manifests and pruned orphan project files recursively on restore (excluding `snapshots/`).
  - Emitted `arch:` under `model:` in `train_config_aitoolkit.yaml` inside [lora_trainer.py](../studio_runtime/lora_trainer.py).

---

## 2. Dogfood Round 1 Polish (`#1`, `#5`, `#6`, `#11`, `#13`, `#17`, `#18`, `#22`, `#23`)

- **#1 (`telemetry.comfy_online` sync):** Kept `telemetry.comfy_online` initialized from `self.comfy.get("ws_connected") or self._comfy_http_online` during idle ticks in [server.py](../studio_ui/server.py).
- **#5 (Painterly Dungeon World Briefs):** Removed `"dungeon"`/`"cavern"` from forcing `pixel_crisp: True` and added a painterly `"Dark Fantasy Dungeon Stone World Kit"` recipe in [world_kit.py](../studio_runtime/world_kit.py).
- **#6 (MCP Queue Summary Count):** Fixed `get_job_status` `status_summary` in [studio_mcp/server.py](../studio_mcp/server.py) to use `queued_count` / `"queued"` status items instead of `len(items)`.
- **#11 (Walk-Cycle Loop Seam Ghosting):** Tightened `_close_cyclic_loop_seam` (`blend_frames=2`, weight `0.20..0.48`, attenuated crossfade on diverged limb pixels) in [pack_spritesheet.py](../studio_runtime/pack_spritesheet.py).
- **#13 (Per-Job `exclude_materials` Option):** Added `exclude_materials` on `compile_style_directives` and exposed `excludeMaterials` / `exclude_materials` on `/api/run/stills` and MCP `generate_stills`.
- **#17 (VFX Brief Matcher & Color Extraction):** Weighted specific effect nouns (`slash`, `smoke`, `fireball`, `aura`) above generic `"impact"`/`"burst"` and extracted requested color words into `primary_color` / `secondary_color` in [vfx_kit.py](../studio_runtime/vfx_kit.py).
- **#18 (Dark Fantasy UI Brief Recipe):** Added `"Dark Fantasy Dungeon RPG UI"` (`ornate_bevel`) and removed generic `"dark"` from `"Survival Horror Terminal UI"` keywords in [ui_kit.py](../studio_runtime/ui_kit.py).
- **#22 (Consistency Audit Excludes Rejected Assets):** Updated `analyze_project_consistency` in [style_guide.py](../studio_runtime/style_guide.py) to read `review.json` and skip `"rejected"` assets across all categories (plus optional `approved_only`).
- **#23 (VFX Color Isolation & Smooth Dissipation):** Excluded `"vfx"` from global project palette injection in [style_guide.py](../studio_runtime/style_guide.py) (updated [test_slice11_style_consistency.py](../tests/test_slice11_style_consistency.py)), reinforced explicit VFX colors in [generate_vfx_kit.py](../scripts/generate_vfx_kit.py), and tightened non-looping end-frame fade in `pack_vfx_sequence_frames`.
- **Frontend Cache Busting:** Updated `app_core.js`, `app_studios.js`, and `app_workbench.js` script tags in [index.html](../studio_ui/index.html) to `?v=slice34`.

---

## 3. Verification Results

- **JavaScript Syntax Checks (`node --check`):**
  - `studio_ui/static/js/app_core.js`: exit `0`
  - `studio_ui/static/js/app_studios.js`: exit `0`
  - `studio_ui/static/js/app_workbench.js`: exit `0`
- **Targeted Tests (`tests/test_slice11_style_consistency.py`, `tests/test_slice22_lossless_speed.py`, `tests/test_slice28_world_kits_tiles_and_terrains.py`, `tests/test_slice34_p1_and_dogfood_polish.py`):** `35 passed in 7.65s` (0 failed, 0 skipped).
- **Full Test Suite (`pytest -v` in `.`):** **`213 passed in 223.02s (0:03:43)`**, `0 failed`, `0 skipped`.
- **Live Docker Verification (`docker compose restart studio-ui`):**
  - `GET http://127.0.0.1:8190/` -> HTTP `200`, `?v=slice34` cache-busters present.
  - `GET http://127.0.0.1:8190/api/state` -> HTTP `200`, `ws_connected=True`, `comfy_online=True`, `profiles_count=14`.
