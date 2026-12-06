# Slice 26 Report: Prompt Sabotage, Pipeline Contracts, Snapshot/LoRA Integrity & Export Validator (Audit Sprint 1B)

**Branch:** `feat/slice26-pipeline-and-contract-fixes` (merged to `main`)  
**Audits Addressed:** `01`, `02`, `05`, `06`, `10`, `11`, `14`

## Summary of Changes

### 1. VFX Prompts & Cutout Style Safety (`scripts/generate_vfx_kit.py`, `studio_runtime/style_guide.py`)
- Replaced `"2D game visual effect sprite sheet hero impact"` with `"single centered isolated 2D game visual effect impact"` and removed the `rawPrompt = True` bypass so `vfx_sprite.json` positive/negative templates apply while merging and deduplicating negative clauses.
- Added `"vfx"` and `"ui_icon"` to `_CUTOUT_SCENERY_SAFE_CATEGORIES`, expanded `_SCENERY_CLAUSE_RE` with `ruined`, `underground`, `cathedral`, and `backdrop`, and added dedicated negative guardrails for `vfx` and `ui_icon` style directives.

### 2. Core Generation Graph, Matte Extraction & Reroll (`scripts/studio.py`, `studio_runtime/pack_spritesheet.py`)
- Switched `prepare_reference_image` default matte fill from `(0, 0, 0)` to `(27, 30, 36)` (`#1B1E24`).
- Updated `build_edit_2511_prompt`, `build_encode_edit_2511_prompt`, and `_pre_encode_unique_edit_prompts` to route all uploaded reference images (`image1`, `image2`, `image3`) through `FluxKontextImageScale`.
- Stopped passing reference images into negative `TextEncodeQwenImageEditPlus` (node `31`) and two-phase negative requests so CFG does not cancel hero/style reference identity.
- Added optional `denoise: float | None` defaulting to `0.62` when `lock_layout=True` (`1.0` otherwise) on `build_edit_2511_prompt` and `build_edit_2511_from_cond_prompt`.
- Updated `build_flux2_fast_prompt` image scaling from `"nearest-exact"` to `"bicubic"`.
- Made `cutout_black_flood` and `pack_spritesheet._black_flood_alpha` matte-relative against corner/border median RGB (`<= 22` Chebyshev delta) so both `#000000` and `#1B1E24` mattes flood-fill cleanly, and normalized legacy cutout aliases (`rembg` -> `birefnet`, `colorkey`/`black` -> `black_flood`).
- Updated `_compute_style_clone_metrics` to flag silhouette clones via `iou >= 0.75` OR `(iou >= iou_threshold and rgb_sim >= rgb_threshold)`.
- Expanded Phase D auto-reroll to recover tiny subjects (`foreground_pct < 4.0`) and non-fusion `edit_items` (`stills` with style refs), and removed `front`/`back` exemptions from Phase D2 `_fusion_needs_reroll`.

### 3. Server, UI & MCP Contracts (`studio_ui/server.py`, `studio_ui/index.html`, `studio_mcp/server.py`)
- `api_run_stills`: added `tier="fast"` support, stopped silently downgrading `tier="pbr20"` to `q4`/`8 steps`/`cfg 1.0` when using style references, and normalized legacy cutout profile values.
- `api_run_animation`, `studio_ui/index.html`, and `studio_mcp/server.py`: added genuine looping `"walk_cycle"` animation preset (`loop=True`, `pingpong=False`, `frames=25`) alongside `"walk_around"`.
- `api_run_character_kit`: compiled and injected project `style_guide` directives (prompts, negatives, outline/palette-lock/LoRA options) when `projectId` and `useProjectStyle` are active.
- `api_restore_project_snapshot`: broadcast refreshed studio collection lists (`projects_list`, `jobs_list`, `ui_kits_list`, `ui_layouts_list`, `world_kits_list`, `vfx_kits_list`, `directional_kits_list`, `modular_characters_list`, `scenes_list`).
- `api_workbench_revert`: recorded a `"Reverted to original"` version history entry when version history already exists for the target so revert actions remain undoable in history while preserving `can_revert == False`.
- `save_profile` & `#profCutout`: replaced invalid `rembg`/`colorkey` UI options with `birefnet`/`black_flood`/`none` and normalized legacy values cleanly.
- Raised `studio_mcp/server.py` default `HTTP_TIMEOUT` from `30` to `300` seconds.

### 4. World Briefs, Character Signatures, Workbench Refinement, Version Restore, LoRA & Snapshots
- `studio_runtime/world_kit.py`: replaced raw substring checks in `suggest_world_kit_from_brief` with word-boundary regexes so words like `"riverside"`, `"poison"`, or `"rooftop"` do not misclassify perspective.
- `studio_runtime/character_identity.py`: excluded dark ink pixels (`max < 38` or `luma < 32`) when computing `dominant_rgb` whenever at least 20% of foreground pixels are non-ink.
- `studio_runtime/refinement.py`: preserved `black_point` (`0..120`), `white_point` (`135..255`), and `tint` (`-1.0..1.0`) in `normalize_refinement_ops` and `apply_image_refinements`; replaced wrap-around `np.roll` in `_defringe_rgba` with zero-padded slicing and saturated glow preservation; invalidated stale `_materials/<key>` caches on `apply_target` and `revert_target`.
- `studio_runtime/version_history.py`: preserved explicit `"approved"` review state when restoring a snapshot that originally recorded approval.
- `studio_runtime/lora_trainer.py`: added `_clean_subject_hint` to strip timestamps/quant/resolution artifacts, removed duplicate trigger tokens in captions, and emitted `[384, 512, 768, 1024]` resolution buckets with `cache_latents_to_disk: true`.
- `studio_runtime/project_snapshots.py`: backed up and restored `linked_characters` (`characters/<id>/identity.json` and `hero.png`) and pruned post-snapshot orphan files inside `style_refs` / `style_references`.

### 5. Structural Export Validator (`studio_runtime/export_validator.py`)
- Decoded and verified every `.png` member in export ZIPs and cached pixel dimensions.
- Added bounds checking for Godot `AtlasTexture` `Rect2(...)` and Unity `.png.meta` `rect: {...}` against decoded texture dimensions.
- Flagged Godot `CanvasTexture` `specular_texture` references pointing to raw `_roughness.png`, Unity non-color maps (`_Normal`, `_Mask`, `_Height`, `_Roughness`) with `sRGBTexture: 1`, empty `.gd` scripts, `.gdshader` files missing `shader_type`, and Tiled `type="edge"` `<wangtile>` entries with non-zero corner slots (`1, 3, 5, 7`).

## Verification
- **Slice 26 regression tests:** [tests/test_slice26_pipeline_and_contract_fixes.py](../tests/test_slice26_pipeline_and_contract_fixes.py) — `7 passed in 1.00s`.
- **Docker UI container:** `docker compose restart studio-ui` succeeded; `http://127.0.0.1:8190/api/state` returned HTTP `200`.
- **Full regression suite (`pytest -v`):** **`161 passed in 95.60s`** (`0 failed, 0 skipped`).
