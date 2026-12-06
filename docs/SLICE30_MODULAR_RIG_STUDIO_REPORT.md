# Slice 30 Report — Modular Layered Character & Skinned Mesh Rig Studio (Audit 04)

**Status:** Complete & Verified on `main`
**Audit Covered:** `audits/04_MODULAR_LAYERED_CHARACTER_AND_RIG_STUDIO.md`

---

## 1. Key Changes Implemented

1. **2D Geodesic Bone-Weighted Delaunay Skinned Mesh (`studio_runtime/skinned_mesh.py`)**
   - `normalize_sprite_to_work_canvas`: fits source hero sprites onto a canonical `160x160` RGBA canvas aligned to floor `y = 0.90` via premultiplied resizing.
   - `fit_silhouette_landmarks`: uses core trunk column density (`>= 55%` of peak vertical foreground thickness) to anchor axial and leg bones inside the body trunk while stretching arm/socket landmarks across asymmetric extremities (plus explicit `bone_overrides`).
   - `build_geodesic_skinned_mesh`: samples 1-px outer silhouette contour + interior grid + foreground-snapped joints, runs `scipy.spatial.Delaunay`, prunes exterior gap triangles whose barycenter or edge midpoints cross background, and runs 8-connected foreground-interior `scipy.sparse.csgraph.dijkstra` (`exp(-gamma * d_geo^2)`, top-3 normalized weights) so held items do not leak weights across air gaps.
   - `rasterize_skinned_mesh`: Linear Blend Skinning relative to rest-pose displacement with vectorized premultiplied-RGBA barycentric rasterization and depth-layered Z ordering.

2. **2-Bone Analytic IK & 15-Bone Humanoid Rig (`studio_runtime/animation_rig.py`)**
   - Added `solve_two_bone_ik` exact 2D law-of-cosines solver.
   - Added built-in **`humanoid_15bone_ik`** (`15` bones: `root`, `pelvis`, `torso`, `chest`, `head`, 2-segment upper/lower arms, 2-segment thighs/shins, `weapon_socket`, `shield_socket`) with `floor_y = 0.90` and `ik_chains` (`front_leg`, `back_leg`, `front_arm`).
   - Preserved `humanoid_standard` 11-bone Slice 12 contract while clamping `weapon_socket` keyframes in `attack` to eliminate head self-impaling.
   - Added `bone_overrides`, `allow_direction_squash=False` default (preserving non-squashed `s`/`n` directions while keeping `z_overrides`), and leg floor clamping in `evaluate_rig_pose`.

3. **Modular Character Runtime & Structural QA Gates (`studio_runtime/modular_character.py`)**
   - Updated `apply_sprite_heuristic_layers` and `render_modular_frame` to build/render `parts/_skinned_hero.png` and `skinned_mesh.json` (`deform_mode = "geodesic_skinned_mesh"`) while retaining fitted `heuristic_split` metadata for Slice 12 parity and compositing separated non-heuristic equipment (`weapon`, `shield`, `helmet`, etc.) on top with `pivot_overrides`.
   - Updated `update_modular_character` to validate/store `bone_overrides` & `pivot_overrides` and automatically rebuild `skinned_mesh.json` when `bone_overrides` changes on skinned characters.
   - Added 4 structural QA gates to `run_modular_character_qa`:
     - `exposed_slice_seam` (`-35`)
     - `detached_limb_island` (`-30`)
     - `rest_pose_misalignment` (`-25`, `IoU < 0.65` vs canonical `_skinned_hero.png`)
     - `mixed_placeholder_and_painted_slots` (`-25`)

4. **GPU Modular Paperdoll & Swappable Gear Generator (`scripts/generate_modular_character.py`)**
   - Added `build_modular_part_prompt` & `build_modular_paperdoll_prompt` with `#FF00FF` isolation and Project Style Bible injection.
   - Added CLI (`--mode part|paperdoll`, `--char-id`, `--slot`, `--variant-id`, `--prompt`, `--project-id`, `--mod-root`, `--rigs-root`, `--projects-root`, `--jobs-root`, `--dry-run`).

5. **Godot 4 `Skeleton2D`/`Bone2D`/`Polygon2D` & Unity 2D Prefab Exporters (`studio_runtime/modular_character_exporters.py`, `studio_runtime/engine_integrations.py`)**
   - Godot 4 export retains outer `SkeletonRoot` and emits hierarchical `Skeleton2D` + `Bone2D` nodes (`rest = Transform2D`), weighted `SkinnedBody` (`Polygon2D` with `skeleton`, `polygon`, `uv`, `polygons`, `bones`), `:scale` tracks, non-linear easing transitions (`-2`, `2`, `0.5`, `0.25`), and `Z_OVERRIDES` / `set_direction` in `modular_rig.gd`.
   - Unity 2D export emits separated `Parts/<slot>/<variant>.png` + normalized `spritePivot` `.png.meta` files and `unity/Assets/Editor/ModularRigImporter.cs` via `build_unity_modular_rig_importer_cs` (`PrefabUtility.SaveAsPrefabAsset` + `AnimationClip` `Transform` curves).

6. **Server Routes & Interactive Canvas UI (`studio_ui/server.py`, `studio_ui/index.html`, `studio_ui/static/js/app_studios.js`)**
   - Extended `PATCH /api/modular_characters/{char_id}` (`boneOverrides`, `pivotOverrides`), wired `modular_character` subprocess dispatch/broadcast, and added `POST /api/modular_characters/generate` and `POST /api/modular_characters/{char_id}/generate_part`.
   - Added `humanoid_15bone_ik` selector, interactive `<canvas id="modStageCanvas">` with Play/Pause, frame scrubber, conditional `image-rendering` (`pixel_crisp` only), draggable yellow bone joints (`bone_overrides`) & cyan part pivots (`pivot_overrides`), `36x36` checkerboard thumbnails, ellipsis slot layout, disabled `Visible` on `"none"`, and inline `[+ AI Gear]` / `[Generate AI Paperdoll]` flows.

---

## 2. Verification Results

- **`node --check studio_ui/static/js/app_studios.js`:** `JS_SYNTAX_OK` (`exit code 0`).
- **Targeted Tests (`pytest -v tests/test_slice30_modular_skinned_mesh_and_rigs.py tests/test_slice12_13_rigs_modular_and_pixel_editor.py tests/test_slice16_17_engines_and_qa_hardening.py`):** `15 passed in 21.36s` (`0 failed, 0 skipped`).
- **Docker Live Service (`docker compose restart studio-ui`):** `HTTP_STATUS=200` on `http://localhost:8190/`, `/api/animation_rigs` serves all `4` rigs (`RIG_COUNT=4`).
- **Full Regression Suite (`pytest -v`):** **`188 passed in 115.22s (0:01:55)`** (`0 failed, 0 skipped`).
