# Slice 29 Report: Character Identity & Pose Kits, Directional 4/8-Dir Studio & Standalone Sprite Animation Pipeline (Audits `02`, `03`, `05`)

**Branch:** `feat/slice29-character-directional-and-animation-upgrades` (merged to `main`)  
**Audits Addressed:** `02` (Character Identity & Multi-Pose Kits), `03` (Directional 4/8-Dir Studio), `05` (Standalone Sprite Animation & Wan 2.2 Pipeline)

## Summary of Upgrades

### 1. Character Identity Signatures, CRUD, Symmetry & Pose QA (`studio_runtime/character_identity.py`, `studio_runtime/asset_qa.py`, `scripts/studio.py`)
- **Perceptual OKLab Dominant Color Extraction:** Upgraded `extract_hero_color_signature()` to erode outer `2px` ink outlines (`ndimage.binary_erosion`), exclude dark shadow creases unless >85% dark, and cluster up to 6 dominant swatches in perceptual OKLab via farthest-point initialization + Lloyd refinement.
- **Full Identity CRUD & Handedness/Archetype Metadata:** Added `update_character_identity()`, `delete_character_identity()`, `detect_asymmetric_equipment()`, `front_bilateral_symmetry` in `compute_pose_change_vs_ref()` (also surfaced in `analyze_still_qa()` metrics), and `attack_archetype` specialization (`slash`, `thrust`, `cast_spell`, `heavy_slam`) in `build_identity_pose_prompts()`.
- **Tightened Pose Reroll & Rewind/Hitch QA:** Tightened `scripts/studio.py` Phase D2 reroll acceptance (`canvas_mask_iou` delta `< -0.04` plus 512-bin palette intersection `>= 0.42`), and added `reversed_duplicate_recovery`, `duplicate_loop_endpoint`, and `max_foot_x_slide_px` checks to `analyze_animation_qa()`.

### 2. Directional Torso Normalization, Single-Direction Rerolls & Unity BlendTree Controller (`studio_runtime/directional_character.py`, `scripts/generate_directional_character.py`, `studio_runtime/engine_integrations.py`, `studio_runtime/directional_character_exporters.py`)
- **Uniform Core-Torso Scale Across Compass Angles:** Added `measure_core_body_box()` and `normalize_direction_set()` plus `target_core_height_px`/`max_width_ratio` options in `normalize_direction_sprite()`, keeping wide quadruped profiles and front/back views matched to uniform core torso height.
- **Handedness Prompts, Partial Regeneration & Hardened QA:** Added handedness preservation guidance for `w`/`nw`/`sw` when asymmetric gear is detected; added `only_directions` / `--only-directions` support + wrap-around seam checks + multi-neighbor reroll verification + Stage B `canonicalScale` / `closeCyclicLoop` flags in `scripts/generate_directional_character.py`; hardened `run_directional_character_qa()` with wrap-around pair checks, `direction_scale_mismatch > 1.18` (`-35`), `adjacent_angle_collapse` (`-35`), and `analyze_animation_qa()` checks on non-procedural clips.
- **Unity 2D Freeform Directional AnimatorController Importer:** Added `build_unity_directional_controller_importer_cs()` in `studio_runtime/engine_integrations.py` and wired it into `export_directional_character_pack(..., target_engine="unity")` to generate a 2D `BlendTreeType.FreeformDirectional2D` (`MoveX`/`MoveY`/`Speed` + `Attack`/`Hurt`/`Jump` triggers) and `.prefab`.

### 3. Wan 2.2 CLIPVision, Chained FLF2V, Temporal Clean Packing & Unity/Hitstop Exporters (`studio_runtime/pack_spritesheet.py`, `scripts/studio.py`, `studio_runtime/export_formats.py`)
- **Temporal Ground-Puddle Stripping, Canonical Scale, Smooth Cyclic Loop & Hitstop:** Added `_alpha_composite_clipped()`, `_measure_core_body_and_foot()`, `_temporal_clean_rgba_frames()`, `_close_cyclic_loop_seam()`, `canonical_scale`/`fixed_scale`/`fixed_foot_y`/`reference_frame_path`, `close_cyclic_loop`, and per-frame `frame_durations` support to `pack_animation()`.
- **Optional `CLIPVision` & Chained 2-Segment FLF2V:** Added `_discover_wan_clip_vision_model()` and optional `clip_vision_name` wiring (`CLIPVisionLoader` + `CLIPVisionEncode` -> `clip_vision_start_image`/`clip_vision_end_image`) across Wan 2.2 graph builders in `scripts/studio.py`, plus `build_chained_flf2v_segments()` (`Start -> Strike`, `Strike -> Start`) and full parameter forwarding in `_batch_run_animations()`.
- **Variable Frame Durations & Unity Pack Export Helper:** Updated `_append_clip_atlas_entries()` in `studio_runtime/export_formats.py` to emit per-frame Godot `SpriteFrames` durations, and added `build_unity_pack_files()` for `.png.meta` + `.anim` + Editor importer exports.

### 4. Server Endpoints & Studio UI (`studio_ui/server.py`, `studio_ui/index.html`, `studio_ui/static/js/app_core.js`, `studio_ui/static/js/app_studios.js`)
- Added `PUT/DELETE /api/characters/{character_id}`, `attackArchetype` support on `/api/run/character_kit`, `POST /api/directional_characters/{kit_id}/regenerate_direction`, `fps`/`targetFrames`/`cellSize`/`qualityTier`/`loopMode`/`chainedFlf2v`/`canonicalScale` controls on `/api/run/animate`, and optional `includeUnity` / `targetEngine="unity"` export support on `/api/export_pack` and `/api/export_character_pack`.
- Exposed `#idColorPalette`, `#idNegativeLocks`, `#deleteIdentityBtn`, `#kitAttackStyleSel`, `run` + transition checkboxes (`attack_to_idle`, `hurt_to_idle`, `jump_to_idle`), per-direction `Reroll` buttons, and animation studio FPS/Frames/CellSize/QualityTier/LoopMode selectors in the web UI.

## Verification
- **JS syntax checks:** `node --check studio_ui/static/js/app_core.js` and `node --check studio_ui/static/js/app_studios.js` -> `JS_SYNTAX_OK`.
- **Slice 29 tests:** [tests/test_slice29_character_directional_and_animation.py](../tests/test_slice29_character_directional_and_animation.py) — **`9 passed in 1.98s`**.
- **Docker UI container:** `docker compose restart studio-ui` succeeded; `http://127.0.0.1:8190/api/state` returned `HTTP_STATUS=200`.
- **Full regression suite (`pytest -v`):** **`182 passed in 96.57s`** (`0 failed, 0 skipped`).
