# Slice 25 Report: Critical Engine Exporter Data-Corruption Fixes (Audit Sprint 1A)

**Branch:** `feat/slice25-exporter-data-fixes` (merged to `main`)  
**Audits Addressed:** `03` (Directional Character), `05` (Sprite Animation), `06` (World Kits & Autotiles), `07` (Scene Assembler), `09` (UI Layout Builder), `10` (VFX Flipbooks), `13` (2D Lighting & Material Maps)

## Summary of Fixes

### 1. Scene Assembler & Multi-Engine Export (`studio_runtime/scene_assembler.py`)
- Updated `_build_player_frames_and_tex(..., out_clips=None)` to record `resolved_player_clips` without altering its 3-tuple return signature.
- Fixed `_scene_entities_list()` to preserve `player["spawn_tile_x"]` / `spawn_tile_y` (with `player["spawn"]` fallback) and each prop's `id`, `tile_x`, `tile_y`, `solid`, `pivot_x`, and `pivot_y` instead of hardcoding defaults `(3, 3)` and `prop_0..N` at `(4, 4)`.
- Fixed `_export_scene_multi_engine()` Unity player spritesheet resolution to export `textures/player/player_<cname>_sheet.png` cleanly without a duplicate `player_player_` filename prefix, emitting `.png.meta` and `Animations/player_<cname>.anim`.
- Fixed Godot 4 export:
  - Isometric player Y speed corrected from `0.55` to `0.5` in `player_controller.gd`.
  - Declared `@onready var vfx_layer: Node2D = $VfxLayer` in `playable_scene.gd` and isolated walls from ground autotiling (`return int(TILE_GRID[y][x]) == 1`).
  - Anchored side-scroller props to tile floor (`base_pos.y += float(TILE_SIZE) * 0.5`).
  - Added `Parallax2D` (`scroll_scale = Vector2(0.25, 0.15)`), bounded `Camera2D` `limit_left/top/right/bottom`, and top-level `VfxLayer` (`z_index = 5`) in `playable_scene.tscn`.

### 2. Tiled `.tsx` WangSet Edge & Mixed Terrain Mapping (`studio_runtime/engine_integrations.py`)
- Fixed `build_tiled_tsx_xml()` WangID slot ordering to use Tiled clockwise indices `[0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW]`.
- Emits `{n},0,{e},0,{s},0,{w},0` (`type="edge"`) for 16-tile cardinal atlases and `type="mixed"` 8-bit `BLOB_47_MASKS` mappings when `tile_count >= 47`, along with `PrimaryGround` and `SecondaryGround` `<wangcolor>` definitions.

### 3. Godot `CanvasTexture`, Additive Emissive Shader & Unity Linear Maps (`studio_runtime/material_maps.py`)
- Generated inverted `{slug}_specular.png = 255 - roughness` (recorded in `manifest["textures"]["specular"]`) and bound it to Godot `CanvasTexture.specular_texture` instead of raw roughness.
- Changed `{slug}_emissive.gdshader` to `render_mode unshaded, blend_add;` and added an `EmissiveOverlay` child node in `{slug}_lit_preview.tscn` (`load_steps=7`) so `CanvasModulate` does not darken emissive glow.
- Added `srgb: bool = True` to `_unity_tex_meta()` so `_Normal`, `_Mask`, `_Height`, and `_Roughness` `.png.meta` files emit `sRGBTexture: 0`, while Albedo and Emissive emit `sRGBTexture: 1`.

### 4. Directional Character Exporter (`studio_runtime/directional_character_exporters.py`)
- Registered a 1-frame `idle_<dir>` fallback from `dir_<dir>.png` in `clips_for_tres` whenever an `idle_<dir>` clip is absent, even when `walk`/`attack` clips exist.
- Added `_oneshot_active` state and `sprite.animation_finished.connect(_on_animation_finished)` guard inside `directional_character.gd` (`if not _oneshot_active:` inside `step_controller()`) so one-shot animations are not interrupted on the next physics frame.
- Unified Godot `AnimatedSprite2D` foot pivot calculation and scaled `CircleShape2D` radius (`csz * 0.11`) and offset (`-csz * 0.09`).

### 5. UI Layout Builder Godot & Unity Importers (`studio_runtime/ui_layout_exporters.py`)
- Godot `.tscn`: emitted `layout_mode = 1` in `_rect_props()` and `autowrap_mode = 3` + `clip_text = true` on all `Label` nodes.
- Unity `unity_doc` & `ImportGameAssetStudioUILayout_*.cs`:
  - Included `fill_texture_guid`, `hover_texture_guid`, `pressed_texture_guid`, `disabled_texture_guid`, `align`, `rows`, and `tabs`.
  - Replaced legacy Unity font lookup with `Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf")`.
  - Added `CanvasGroup` opacity wiring, `ParseAlign` helper, `Slider.fillRect` with `interactable = false`, instantiated `slot_grid` `Slot_i` child buttons with fitted `cellSize`, `tab_bar` `HorizontalLayoutGroup` with `Tab_i` buttons and labels, and `Button.spriteState` `SpriteSwap` + `text_color`.

### 6. Shared Export Formats (`studio_runtime/export_formats.py`)
- Added `"jump"` to `KNOWN_CLIP_SUFFIXES` and `COMPASS_DIRS` handling in `infer_anim_clip_name()` (`"knight_attack_e" -> "attack_e"`, `"knight_idle_sw" -> "idle_sw"`, `"hero_jump" -> "jump"`).
- Updated `build_aseprite_json()` to emit `"direction": "pingpong"` when `pingpong=True`, preserve per-frame `duration_ms`, and include `"slices"` pivot metadata.
- Added `pixel_crisp: bool = False` (`texture_filter = 1`) and `pad_margin: int = 0` support on Godot scene builders (`build_godot_still_scene_tscn`, `build_godot_animated_scene_tscn`, `build_godot_character_scene_tscn`).

### 7. VFX Flipbook Exporter (`studio_runtime/vfx_kit_exporters.py`)
- Connected `sprite.frame_changed.connect(_on_frame_changed)` in Godot `vfx_demo.gd`.
- Wired real `kit["pivot_x"]` / `kit["pivot_y"]` into Unity `.png.meta` export, emitted `Materials/{slug}_VFX.mat` with additive (`_DstBlend: 1`) vs alpha (`_DstBlend: 10`) blending, and added a dedicated `elif engine == "unity":` branch in `IMPORT_README.md`.

## Verification
- **New regression suite:** [tests/test_slice25_exporter_data_fixes.py](../tests/test_slice25_exporter_data_fixes.py) — `10 passed in 5.85s`.
- **Docker live container check:** `docker compose restart studio-ui` succeeded; `http://127.0.0.1:8190/api/state` returned HTTP `200`.
- **Full regression suite (`pytest -v`):** **`154 passed in 94.28s`** (`0 failed, 0 skipped`).
