# GameAssetStudio — Slice 8B Qualification Report (Multi-Perspective Worlds, Wan 2.2 Multi-Frame VFX & Playable 2D Scene Assembler)

- **Predecessor Merged:** Fast-forward merged `slice8a-workbench-and-hardening` (`9e2eb62`) into `main` and pushed `origin/main`.
- **Branch:** `slice8b-worlds-vfx-scene-assembler` (keep private; do not merge Slice 8B to `main` yet)
- **Status:** **PASS**
- **Qualification Date:** 2026-11-22
- **Automated Test Suite (`python -m pytest -v`):** **`54 passed`** (`0` failed, `0` skipped)
- **MCP Tool Parity:** **`52`** registered tools (`list_scenes`, `create_scene`, `get_scene`, `export_scene_pack`, plus `collision_enabled` & `generation_mode` extensions)
- **Workspace Isolation:** `git -C  status --short` clean (`0` uncommitted changes)

---

## 1. Scope Implemented

1. **Multi-Perspective Game Worlds, 47-Tile Blob Autotiling & Godot 4 Physics Colliders (`studio_runtime/world_kit.py`, `studio_runtime/world_kit_exporters.py`):**
   - **47-Tile Canonical Blob Autotiling (`BLOB_47_MASKS`, `build_blob_autotile_atlas`):** Extends terrain transitions from 16 cardinal states to all 47 valid 8-neighbor combinations (`N, NE, E, SE, S, SW, W, NW`), handling outer convex corners, inner concave diagonal corner notches, and exposed platformer top ledges/caps for `side_scroller`.
   - **2:1 Isometric Diamond Projection (`build_isometric_tile_atlas`):** Builds a crisp 2:1 diamond atlas (`atlas_iso.png`) with transparent corners (`alpha = 0` outside the diamond) and beveled edges.
   - **Godot 4 Physics & Perspective Exports (`build_godot_tileset_tres`):** Adds `physics_layer_0` collision polygons (`PackedVector2Array`) on wall/obstacle cells, all 47 `side_scroller` solid terrain cells, and isometric obstacles (`tile_shape = 1`, `Vector2i(ts, ts // 2)`), plus `StaticBody2D` + `CollisionShape2D` prop bodies with Y-sorting and saved Workbench pivots.
   - Preserved backward compatibility with 4×4 `atlas_autotile.png` and `refinement.py` live atlas rebuilding across edit and revert.

2. **Genuine Multi-Frame GPU VFX via Wan 2.2 14B (`studio_runtime/vfx_kit.py`, `scripts/generate_vfx_kit.py`, `studio_runtime/vfx_kit_exporters.py`):**
   - Added `generation_mode` (`"gpu_video"` vs `"fast_kinematics"`):
     - **`gpu_video`:** Generates a clean hero VFX frame on `#000000` matte via Qwen-Image, unloads ComfyUI image models, executes **Wan 2.2 14B 4-step LightX2V** (`i2v` for one-shots, `flf2v` for seamless loops, 17 raw frames at `512×512`), extracts clean unpremultiplied transparent RGBA per frame via `pack_vfx_sequence_frames`, smooths dissipation tails/loop seams, packs spritesheet + animated GIF, and records `frame_source = "wan2.2_14b_i2v"` / `"wan2.2_14b_flf2v"`.
     - Added **`compute_shape_evolution_delta`** to VFX QA to measure morphological silhouette evolution separately from uniform zoom/shift.

3. **Open-Ended 2D Scene Assembler & Playable Godot 4 Demo (`studio_runtime/scene_assembler.py`, `studio_runtime/projects.py`, `studio_ui/server.py`, `studio_ui/index.html`, `studio_mcp/server.py`):**
   - Combines any existing **World Kit** + **Character/Hero** (with animations & saved pivots) + **Props** + **Action/Ambient VFX Flipbooks** + optional **UI Kit HUD** into an engine-neutral `scene_manifest.json` (`schema_version: 1`) designed as a clean integration boundary for a future external Game Mechanics Library.
   - Added `/api/scenes`, `/api/scenes/{scene_id}`, `/api/scenes/{scene_id}/export`, project linkage (`linked_scenes`), MCP parity (`list_scenes`, `create_scene`, `get_scene`, `export_scene_pack`), and the dashboard **Scenes** tab (`#navScenesBtn` / `#viewScenes`) with interactive tile/spawn painting canvas and one-click Godot 4 playable bundle & Generic JSON/PNG export.

---

## 2. Live GPU Generation & Godot 4.7.2 Runtime Results

### Real RTX 5090 Generations
- **`inferno_flame_burst` (`gpu_video`, `wan2.2_14b_i2v`, `lightning8`):**
  - `17` Wan 2.2 frames generated (`wan_gen_s = 131.33s`, hero `still_wall_s = 69.02s`, total `201.53s`), sampled to `8` transparent additive frames.
  - **QA:** **`100/100 (Grade A)`**, `motion_delta = 23.22`, **`shape_evolution_delta = 9.17`**, `peak_fg_pct = 39.16%`, `tail_fg_pct = 18.46%`, `clipped_frames = 0`, `flags = []`.
- **`crystal_courtyard_iso` (`isometric`, `isometric_diamond`, `collision_enabled = True`):**
  - **QA:** **`100.0/100`**, `7` components checked, `max_seam_delta = 16.75`, `flagged_count = 0`.
- **`obsidian_cavern_side` (`side_scroller`, `blob47`, `collision_enabled = True`):**
  - **QA:** **`100.0/100`**, `8` components checked, `max_seam_delta = 12.79`, `flagged_count = 0`.

### Godot Engine v4.7.2 Headless Import & Physics Execution (`IMPORT_RC: 0`, `RUN_RC: 0`, `0` Errors)
- **All 3 World Kits verified:**
  - `mossy_ruins_world`: `cells=126`, `phys_layers=1`, `tile_shape=0`, `props=2`
  - `crystal_courtyard_iso`: `cells=126`, `phys_layers=1`, `tile_shape=1` (Isometric), `props=2`
  - `obsidian_cavern_side`: `cells=33`, `phys_layers=1`, `tile_shape=0`, `props=2`
- **Playable Scene 1 (`obsidian_platformer_demo` — `side_scroller`, `iron_boar_v2`, `inferno_flame_burst`, `arcane_aura_vfx`, `dark_fantasy_inventory`):**
  - `PLAYABLE_SIDE start_y=774.0 land_y=962.4 on_floor=true jump_vy=-620.0 vfx_spawned=1 vfx_playing=true`
- **Playable Scene 2 (`mossy_ruins_adventure_demo` — `top_down`, `moss_knight_v2`, `inferno_flame_burst`, `arcane_aura_vfx`, `dark_fantasy_inventory`):**
  - `PLAYABLE_TOP start_x=656.0 end_x=689.3 hit_wall=true vfx_spawned=1`
- Printed `SLICE8B_GODOT_ALL_OK` with empty `stderr` (`0` GDScript / resource errors).

### Playwright Live Dashboard Check (`http://127.0.0.1:8190/`, `BROWSER_HOST_FACTS` verified)
- All `6/6` main navigation tabs visible (`Create`, `Library`, `Compare`, `Refine`, `Scenes`, `Projects`).
- Verified `#wkCollisionEnabled` checked (`obsidian_cavern_side` -> `side_scroller · 128px · blob47 · Collisions`) and `#vfxGenModeSel` (`gpu_video` + `inferno_flame_burst` -> `burst · additive · wan2.2_14b_i2v`, `QA 100/100 (A) · Motion Δ 23.22 · Shape Evo Δ 9.17`).
- Verified `#viewScenes` loading `obsidian_platformer_demo`, rendering live backdrop/platforms/props/spawn marker on `#scPreviewCanvas`, exporting a 23-file Godot 4 playable bundle (`Download ZIP`), `0` HTTP `>= 400` errors across `29` requests, `0` console errors, and `0` horizontal overflow at `1024×800` and `1440×900`.

### Evidence Files
- `docs/evidence/slice8b/slice8b_wan22_vfx_frames.png` — 8 extracted Wan 2.2 14B frames showing true morphological flame evolution & clean transparency
- `docs/evidence/slice8b/slice8b_world_perspectives_sheet.png` — Side-by-side `top_down` (47-blob), `isometric` (2:1 diamond), and `side_scroller` (ledge caps & physics) worlds
- `docs/evidence/slice8b/slice8b_playable_scene_preview.png` — Assembled playable side-scroller (`Iron Boar` + `Obsidian Cavern` + `Inferno Flame Burst` + `Dark Fantasy HUD`) and top-down scenes
- `docs/evidence/slice8b/dashboard_scenes_1440p.png` — Live Playwright capture of `#viewScenes` at `1440×900`

---

## 3. Known Limitations & Defect Caught

- **Wan 2.2 14B Generation Time vs Fast Drafts:** `gpu_video` mode executes real 17-frame video diffusion (~`131s` for Wan 2.2 on top of hero generation), whereas `fast_kinematics` remains selectable for rapid drafts.
- **No Unattended Looping Live Proof on `gpu_video`:** Live GPU proof exercised non-looping `wan2.2_14b_i2v` (`inferno_flame_burst`), while looping `wan2.2_14b_flf2v` code path was implemented using the same validated `studio.py` FLF2V builder and remains to be GPU-timed on a looping aura effect.
- **Minimal Reference Controller Only:** Exported `player_controller.gd` provides clean 2D movement, tile/prop collisions, jumping, and action VFX spawning without prescribing full RPG/strategy mechanics (intentionally reserved for a separate Game Mechanics Library reading `scene_manifest.json`).
- **Defect Caught & Fixed During Godot Verification:** Initial Godot 4.7.2 headless run caught `SCRIPT ERROR: Trying to assign an array of type "Array" to a variable of type "Array[Vector2i]"` in `world_kit_exporters.py`'s generated `world_demo.gd`; changed to untyped `Array` assignment and re-verified `0` script errors across all 5 exported Godot scenes.
