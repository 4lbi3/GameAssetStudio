# GameAssetStudio — Slice 9 Qualification Report (`slice9-directional-character-studio`)

**Status:** Qualified (`62/62` pytest tests passing, RTX 5090 8-direction GPU turnaround & Wan 2.2 animations generated, Godot 4.7.2 standalone & scene runtime verified with `0` errors, Playwright 1440×900/1024×800 live UI verified)  
**Branch:** `slice9-directional-character-studio` (built on `main` @ `3861a8b`, following fast-forward merge of Slice 8B)  
**Repository:** `JaySpiffy/GameAssetStudio` (private; awaiting review before merge to `main`)

---

## 1. Architecture Delivered

1. **Genre-Agnostic 2/4/8-Direction Character Turnaround & Animation Core (`studio_runtime/directional_character.py`):**
   - Supports open-ended `2dir` (`e, w`), `4dir` (`s, e, n, w`), and `8dir` (`s, se, e, ne, n, nw, w, sw`) character packs across actions `idle`, `walk`, `attack`, `hurt`, and `jump`.
   - `compute_unique_directions()` avoids redundant GPU synthesis via `auto_mirror=True` symmetric horizontal mirroring (`w <- e`, `nw <- ne`, `sw <- se`) and optional `reuse_hero_for_dir=True` for `hero_facing`.
   - `mirror_spritesheet_horizontal()` mirrors each cell inside a spritesheet individually so frame sequence order is preserved across mirrored clips.
   - `run_directional_character_qa()` evaluates foreground bounding-box height spread (`> 1.28` -> `direction_scale_mismatch`), median RGB color drift (`> 58.0` -> `direction_color_drift`), edge clipping (`direction_edge_clipped`), and per-clip frame alpha deltas (`< 0.4` -> `frozen_directional_clip`), producing `avg_score`, `grade`, and `human_review_required: true`.

2. **GPU Pipeline (`scripts/generate_directional_character.py`):**
   - **Stage A:** Runs `studio.py batch --two-phase-cond` (`Qwen-Image-Edit-2511` `style` mode + `BiRefNet` cutout) across only the unique un-mirrored non-reused directions, then calls `free_comfy_memory(unload_models=True)` to release VRAM cleanly.
   - **Stage B:** Runs `studio.py batch --two-phase-cond --two-phase-wan` (Two-Phase `Wan 2.2 14B` `i2v` with lightning 4-step defaults) across unique un-mirrored directions × requested actions, then synthesizes per-cell horizontally mirrored sheets/JSONs/GIFs (or runs `fast_procedural` kinematics when selected).

3. **Engine Exporters & Scene Assembler Integration (`studio_runtime/directional_character_exporters.py`, `studio_runtime/scene_assembler.py`):**
   - `export_directional_character_pack()` exports either a self-contained **Godot 4** pack (`resources/character_directional_frames.tres`, `scenes/directional_character.gd` with `vec_to_dir` + `step_controller`, `scenes/directional_character.tscn`, `.zip`) or a **Generic** PNG spritesheet + Aseprite JSON bundle (`godot_files=[]`).
   - `scene_assembler.py` accepts `player.directional_kit_id`, bundles all directional clips into `resources/player_frames.tres`, and generates directional `vec_to_dir` / `step_controller` switching in `scenes/player_controller.gd`.

4. **Backend API, Project Linkage, MCP Tools & Web Dashboard:**
   - **Projects (`studio_runtime/projects.py`):** Added `linked_directional_kits`, `directional_kit_count`, and `attach_directional_kit_to_project()`.
   - **HTTP API (`studio_ui/server.py`):** Added `/api/directional_characters`, `/api/directional_characters/generate`, `/api/directional_characters/{kit_id}`, `/api/directional_characters/{kit_id}/assets/{relpath:.+}`, `/api/directional_characters/{kit_id}/review` (server-cookie `_resolve_review_actor` provenance), `/api/directional_characters/{kit_id}/recommend`, and `/api/directional_characters/{kit_id}/export`, plus `dir_kits_root=DIRECTIONAL_KITS_ROOT` passed into `/api/scenes*`.
   - **MCP (`studio_mcp/server.py`):** Added 5 tools (`52 -> 57` total): `generate_directional_character`, `list_directional_characters`, `get_directional_character`, `review_directional_character`, `export_directional_character`, plus `directional_kits_count` in `get_studio_status`.
   - **Web UI (`studio_ui/index.html`):** Added submode **`3. 4/8-Dir Studio`** (`#charSubDirBtn`), generation form (`#dirCharFormPanel`), live interactive 8-way compass + action turntable (`#dirCharEditorCard` / `#dirPlayerCanvas`), QA readout, human approve/reject controls, Godot 4 / Generic export actions, and `#scCharSel` `Directional (<mode>): <name>` integration (`415` static IDs, `0` duplicates).

---

## 2. Live RTX 5090 GPU Proof (`moss_knight_8dir`)

Executed via `POST /api/directional_characters/generate` linked to `creature_rpg` (`characterId: "moss_knight_v2"`, `directionMode: "8dir"`, `actions: ["idle", "walk"]`, `autoMirror: true`, `reuseHeroForDir: true`, `heroFacing: "e"`, `animMode: "gpu_wan"`, `tier: "fast8"`, `cellSize: 256`, `fps: 12`, `seed: 21101`):

- **Job ID:** `20261122_213906_dir_moss_knight_8dir`
- **Generation Timings:** `turnaround_wall_s = 343.02s` (`4` unique Qwen-Image-Edit views: `s, se, ne, n`, plus reused hero `e` and mirrored `w, nw, sw`) · `anim_wall_s = 424.74s` (`10` unique Two-Phase Wan 2.2 14B clips + `6` per-cell horizontally mirrored clips = `16` clips total) · `wall_total_s = 769.34s`.
- **Cross-Direction QA (`qa_summary`):**
  - `grade`: **`A` (`100/100`)**
  - `directions_checked`: `8` · `clips_checked`: `16`
  - `height_ratio_spread`: **`1.0`** (`bbox_h = 200` across all 8 directions)
  - `max_color_drift`: **`4.66`** (limit `58.0`)
  - `clipped_directions`: **`0`** · `frozen_clips`: **`[]`** · `flagged_count`: **`0`**
- **Human Review & Exports:**
  - Approved via cookie-authenticated session (`approval_source = "human"`, `human_session_verified = true`, `review_state = "approved"`).
  - Exported standalone Godot 4 pack `20261122_215224_moss_knight_8dir_godot4_directional` (`16` clips, `46` files).
  - Assembled & exported top-down scene `mossy_ruins_8dir_demo` (`mossy_ruins_world` + `moss_knight_8dir` + `inferno_flame_burst` / `arcane_aura_vfx`) -> Godot 4 pack `20261122_215226_mossy_ruins_8dir_demo_godot4_scene` (`36` files).

---

## 3. Verification Results

### Automated Test Suite
- `python -m pytest -v` (executed after all Slice 9 code, test, and documentation edits): **`62 passed`, `0` failed, `0` skipped**.
- `tests/test_slice9_directional_character.py` covers unique direction/mirror calculation, per-cell `mirror_spritesheet_horizontal` frame-order preservation, synthetic 8-dir kit + QA fault injection (`direction_scale_mismatch`, `direction_color_drift`, `frozen_directional_clip`), Godot 4 + Generic exporters, `scene_assembler` directional player integration, and `projects.attach_directional_kit_to_project`.
- `tests/test_mcp_and_api_integration.py` verifies `57` MCP tools (`EXPECTED_TOOLS`), directional CRUD/project linkage, agent recommend vs human cookie provenance enforcement (blocking unauthenticated `updatedBy: "user"` spoofing and blocking `approved_only` export pre-approval), Godot 4 directional pack export, and directional scene assembly/export.

### Godot Engine v4.7.2 Headless Runtime Verification
Binary: `Godot_v4.7.2-stable_mono_win64_console.exe`
- **Import:** `IMPORT_RC = 0`, `IMPORT_STDERR_LEN = 0`
- **Standalone Directional Pack (`res://chars/moss_knight_8dir/scenes/directional_character.tscn`):**
  - `DIR_RUN_RC = 0`, empty `stderr`
  - Verified all `16` clips (`idle_<dir>` & `walk_<dir>` across `s, se, e, ne, n, nw, w, sw`, `8` frames each, valid imported textures), stepped `step_controller()` across all 8 input vectors confirming transitions to `walk_s..walk_sw`, and stopped at `Vector2.ZERO` -> `idle_sw`.
- **Assembled 8-Dir Playable Scene (`res://scenes/mossy_ruins_8dir_demo/scenes/playable_scene.tscn`):**
  - `SCENE_RUN_RC = 0`, empty `stderr`
  - Output: `GODOT_SCENE_8DIR_OK mode=8dir anims=16 stop_anim=idle_sw tiles=126 vfx=2` (verifying `WorldEntities/Player` `8dir` controller switching across all 8 directions, `GroundTiles` tilemap population, and `ActionVFX_0` spawn).

### Live Playwright Dashboard Verification (`1440×900` & `1024×800`)
- Loaded `http://127.0.0.1:8190/`, switched to **Create → Characters → `3. 4/8-Dir Studio`**, confirmed `moss_knight_8dir` loaded with QA Grade `A (100/100)`, `8` direction thumbnails (`NW ⇄`, `W ⇄`, `SW ⇄` mirror indicators), live `#dirPlayerCanvas` turntable playback across compass (`N`, `NW`, `E`, `S`) & action pills (`idle` / `walk`), and confirmed `#scCharSel` lists `Directional (8dir): Moss Knight 8-Dir` plus `mossy_ruins_8dir_demo` preview in **Scenes**.
- `0` console errors, `0` HTTP responses `>= 400` (`30` requests), `0` horizontal overflow at `1440×900` and `1024×800`.

---

## 4. Visual Evidence

- **8-Direction Turnaround Sheet:** [`docs/evidence/slice9/slice9_8dir_turnaround_sheet.png`](evidence/slice9/slice9_8dir_turnaround_sheet.png)
- **8-Direction Wan 2.2 Walk Keyframes Sheet:** [`docs/evidence/slice9/slice9_directional_anims_sheet.png`](evidence/slice9/slice9_directional_anims_sheet.png)
- **Live 1440×900 4/8-Dir Studio Dashboard:** [`docs/evidence/slice9/dashboard_directional_1440p.png`](evidence/slice9/dashboard_directional_1440p.png)

---

## 5. Honest Limitations

1. **Single-Pass Turnaround Angle Separation:** `Qwen-Image-Edit-2511` rotated back (`N`) and 3/4-back (`NE`/`NW`) angles decisively from the side-facing hero ref while maintaining identity (`max_color_drift = 4.66`, `height_ratio_spread = 1.0`), whereas front/front-diagonal/side angles (`S`, `SE`, `E`) stay closer together in torso rotation.
2. **Symmetric Mirroring Assumption:** `auto_mirror=True` cuts Stage A & Stage B GPU workload in half (`343s + 425s = 769s` for 8-dir `idle`+`walk`), but swaps held weapons/shields horizontally for `W`/`NW`/`SW`. Games requiring strict handedness can disable `auto_mirror=False` at roughly double GPU synthesis time.
3. **Full GPU Turnaround + Motion Time:** Generating full neural motion (`gpu_wan`) for 8 directions × multiple actions takes ~12.8 minutes on an RTX 5090; `fast_procedural` provides instant multi-direction turnaround previews when iterating quickly.
4. **Scope:** Slice 9 targets `godot4` (`SpriteFrames` + `CharacterBody2D`) and `generic` PNG/Aseprite JSON exports; Unity/LDtk exporters, inpainting brush UI, and style-LoRA training remain future roadmap slices.
