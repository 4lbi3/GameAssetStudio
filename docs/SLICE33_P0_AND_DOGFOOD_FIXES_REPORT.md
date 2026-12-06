# Slice 33 Report — Audit 16 P0 Blockers & Round 1 Dogfood High/Medium Fixes

## Overview
Implemented and verified all five **P0 critical blockers** from Audit 16 (`audits/16_SLICES_23_TO_32_VERIFICATION_AUDIT.md`) alongside all High and Medium issues surfaced during Round 1 independent dogfood testing in `DOGFOOD_LOG.md`.

---

## Implemented Changes

### P0-1 & Dogfood #9, #19 — World Kits, Selective Regeneration, GPU Reroll & TileSet Collisions
- **`studio_runtime/world_kit.py`**:
  - Removed duplicate `reroll_world_component` definition (single implementation retained for offline/CPU callers).
  - Replaced hardcoded `"crate"` prop shape default in `_normalize_props_spec` with semantic shape inference via `_infer_prop_shape(...)` (`lantern`, `tree`, `pillar`, `rock`, `crate`).
- **`studio_ui/server.py`**:
  - `POST /api/world_kits/generate` now accepts `only` component IDs against existing `kit_id` workspaces without raising HTTP 409, validates component IDs, resets targeted component statuses cleanly, and dispatches GPU `--only` jobs (or CPU reroll when `generateGpu=false`).
  - `POST /api/world_kits/{kit_id}/components/{comp_id}/reroll` now defaults to queuing a GPU `world_kit` job with `--only <comp_id>` and `--seed <new_seed>`, requiring explicit `simulateOffline=true` to invoke procedural CPU synthesis.
- **`studio_runtime/world_kit_exporters.py`**:
  - Attached `physics_layer_0` collision polygons to `sources/1` (`tile_secondary.png`) when `collision_enabled=true`.
  - Exposed `tile_primary.png` as an additional `TileSetAtlasSource` (`sources/4` / `sources/3`) while preserving `sources/0..3` compatibility.

### P0-2 — Modular Character AI Generation
- **`scripts/generate_modular_character.py`**:
  - Replaced `#FF00FF` magenta chroma background / reference fill `(255, 0, 255, 255)` with native `#1B1E24` studio matte `(27, 30, 36, 255)` (`_write_matte_ref_canvas`, keeping `_write_magenta_ref_canvas` alias).
  - Updated non-edit `part` and `paperdoll` manifests from `"concepts"` to `"stills"` (`batch_sum.get("fusions") or batch_sum.get("stills") or []`).
  - Added `_write_modular_summary_outputs` to persist `modular_generation_summary.json` and merge `"modular_result"` into `batch_summary.json` without clobbering `studio.py` batch keys.
- **`studio_runtime/modular_character.py`**:
  - Raised `add_slot_variant` max dimension cap from `96` to `max(256, int(existing.get("cell_size") or 256))`, added slot-aware default pivots, and scaled `ref_canvas` proportionally when `max_dim > 96`.
- **`tests/test_slice30_modular_skinned_mesh_and_rigs.py`**:
  - Updated prompt-builder test assertions on lines 287 & 289 from `#FF00FF` to `#1B1E24`.

### P0-3 — Godot 4 Modular Rig Export
- **`studio_runtime/modular_character_exporters.py`**:
  - Set `z_index = 35` on `SkinnedBody` (`Polygon2D`).
  - Excluded `source_kind == "heuristic_split"` variants from `LOADOUT_TEXTURES` when `SkinnedBody` is active while retaining AI/custom slot attachments.
  - Added `_resolve_effective_bone_overrides` to normalize `skinned_mesh["rest_pose_px"]` (dict or coordinate pair) before applying `bone_overrides`, keeping `Bone2D` transforms synced.
  - Evaluated keyframes via `animation_rig.evaluate_rig_pose(...)` in `_build_godot_rig_animation_library_tres` so FK and IK chain bones (`humanoid_15bone_ik`) bake non-zero transforms into `rig_animations.tres`.

### P0-4 — Unity URP 2D Material Shader, `.shader.meta` & Validator
- **`studio_runtime/material_maps.py`**:
  - Generated `URP2D_LitNormalMaskEmissive.shader.meta` matching `m_Shader` GUID in `{slug}_URP2D.mat`.
  - Wired `_EmissiveTex` in both shader `Properties` and `.mat` `m_TexEnvs`, and implemented both `"Universal2D"` (`CombinedShapeLightShared.hlsl`) and `"NormalsRendering"` (`NormalsRenderingShared.hlsl`) passes.
- **`studio_runtime/export_validator.py`**:
  - Added `.mat` `m_Shader` GUID validation against pack `.shader.meta` / `.meta` GUIDs (allowing Unity built-in `0000000000000000...` and URP package shader GUID `933532a4fcc9baf4fa0491de14d08ed7`).

### P0-5 & Dogfood #20, #21 — UI Layout Builder & UI Kit Exporters
- **`studio_runtime/ui_layout_builder.py`**:
  - Repositioned `quick_icon` in the default `"hud"` template to `top_right` (`max(356, w - 308), y=28`), resolving sibling overlap with `hotbar_slots` across desktop viewports (`QA score 100 / grade A`).
- **`studio_runtime/ui_layout_exporters.py`**:
  - Emitted `layout_mode = 2` + `custom_minimum_size` for Godot `Container` children, parent-relative offsets for non-container children, `label_position` (`above`/`left`) offsets on `ProgressBar` labels, and full nested scene paths in `action_hooks`.
  - Emitted `background-image: url("Textures/{tex_fname}");` in Unity UI Toolkit `.uss` rules.
- **`studio_runtime/ui_kit_exporters.py`**:
  - Replaced invalid `resource("../Textures/...")` with `url("../Textures/...")` in `.uss`.
  - Wrapped `ImportUIKit_*.cs` in `#if UNITY_EDITOR` / `#endif` with explicit `RectTransform` `sizeDelta`/`anchoredPosition`.
  - Fixed off-by-one `load_steps` headers across the 4 Godot demo `.tscn` templates (`7, 5, 5, 5`).

### Dogfood Round 1 High & Medium Blockers
- **#2 (`studio_mcp/server.py`)**: Exposed explicit enums (`shading_style`, `line_style`, `outline_mode`, `style_strength`) and typed properties in `STYLE_GUIDE_SCHEMA` for `create_project` and `update_project_style_guide`.
- **#3 & #15 (`profiles/topdown_rpg_sprite.json`, `profiles/hd2d_monster_sprite.json`)**: Added general painterly `topdown_rpg_sprite.json`; removed franchise name and quadruped anatomy bias from `hd2d_monster_sprite.json`.
- **#4 & #16 (`studio_ui/server.py`, `studio_mcp/server.py`)**: Added `death`, `hurt`, and `transition_one_way` presets in `animate_sprite` with one-way FLF2V/I2V support (`loop=false`, `pingpong=false`, `chainedFlf2v=false`, `returnToStart=false` on `death`/`transition_one_way`).
- **#7 (`studio_runtime/refinement.py`, `studio_mcp/server.py`)**: `_find_job_still_file` now resolves `still:<name>`, bare asset names, or exact `.png` filenames; updated MCP `item_id` parameter docs.
- **#8 (`studio_runtime/asset_qa.py`)**: Added `_detect_interior_alpha_holes` (SciPy `binary_fill_holes` + component sizing) to `analyze_still_qa`, flagging punched holes and blocking `"pass"`.
- **#10 (`studio_ui/server.py`, `scripts/studio.py`)**: Disabled erroneous `"Completely replace Image 1"` style-ref phrasing in `api_run_character_kit` (`using_style_refs=False`), and renamed accepted auto-reroll files from `_s{old}` to `_s{new}` cleanly (`_apply_reroll_files`).
- **#12 (`studio_runtime/export_formats.py`, `studio_ui/server.py`)**: Mapped `walk_cycle` -> `walk` (with compass direction preservation) in `infer_anim_clip_name`, and deduplicated `godot_files` in `_export_character_pack_sync`.
- **#14 (`studio_ui/server.py`, `studio_mcp/server.py`)**: Persisted subprocess tail logs to `worker.log` and `self.job["log_tail"]`, surfaced `log_tail` in `/api/job_assets/{job_id}`, and forwarded `log_tail` in MCP `get_job_status`.

---

## Verification
1. **Regression suite additions**: [tests/test_slice33_p0_and_dogfood_blockers.py](../tests/test_slice33_p0_and_dogfood_blockers.py) (`6 tests`)
2. **JavaScript syntax checks**: `node --check` exited `0` on `app_core.js`, `app_studios.js`, and `app_workbench.js`.
3. **Full `pytest -v` run**: **202 passed in 151.65s (0:02:31), 0 failed, 0 skipped**.
4. **Live Docker container check (`docker compose restart studio-ui`)**:
   - `http://127.0.0.1:8190/` -> HTTP `200`
   - `http://127.0.0.1:8190/api/state` -> HTTP `200`
   - `http://127.0.0.1:8190/api/profiles` -> HTTP `200`, `14` profiles loaded including `topdown_rpg_sprite.json`.
