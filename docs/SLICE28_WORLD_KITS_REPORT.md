# Slice 28 Report: World Kits, Seamless DP Quilting, Edge-Periodic 47-Blob Transitions, 45° Isometric Projection & Godot 4 Terrains (Audit `06`)

**Branch:** `feat/slice28-world-kits-tiles-and-terrains` (merged to `main`)  
**Audit Addressed:** `06` (World Kits, Tilesets & Autotiles)

## Summary of Upgrades

### 1. Seamless DP Minimum-Error Seam Quilting & Horizontal Looping (`studio_runtime/world_kit.py`)
- Added `_dp_vertical_seam_cut()` and `_seam_blend_axis()` to compute minimum-error cut paths along narrow wrap margins instead of wide center-spanning linear crossfades that wash out high-frequency interior texture detail.
- Upgraded `make_seamless_tile()` to operate at `work_sz = max(ts, min(512, src_min))` before LANCZOS downscale for smooth tiles (`band = max(4, min(work_sz // 6, int(round(work_sz * 0.14))))`), preserving center texture sharpness.
- Upgraded `make_horizontal_seamless_backdrop()` with a narrow DP cut (`band = max(12, min(width // 6, int(round(width * 0.10))))`, `feather = 2 if pixel_crisp else 6`).

### 2. Edge-Periodic 47-Blob Transitions & Clean Side-Scroller Cutouts (`studio_runtime/world_kit.py`)
- Added `_edge_periodic_wobble()` keyed solely by `side_id` (`0..3`) and `seed` (independent of neighbor bitmasks) with endpoint taper so neighboring blob tiles meet smoothly across shared boundaries.
- Upgraded `build_blob_autotile_atlas()` to use `edge_ratio = 0.12` for `side_scroller` (preserving clean platform edge profiles), height-modulated luma transitions on non-side-scroller interior borders, and zeroed RGB channels on `alpha == 0` pixels for `side_scroller` to eliminate exterior matte grey halos.

### 3. True 45° Isometric Projection & Bevel Shading (`studio_runtime/world_kit.py`)
- Added `_project_square_to_iso_diamond()` to tile textures into a `2x2` wrap canvas, rotate `45.0` degrees, crop the inscribed square, and compress `2:1` to `(iso_w, iso_h)` before assembling `build_isometric_tile_atlas()` with directional lower-rim bevel shading (`0.82` left vs `0.90` right).

### 4. World Kit Generation & Quantitative QA Checks (`scripts/generate_world_kit.py`, `studio_runtime/world_kit.py`)
- Differentiated tile generation prompts by perspective (`side_scroller` cross-section/ledge crust vs `isometric` / `top_down` flat orthographic).
- Added `_PROP_SCALE_RATIOS` (`small`, `medium`, `large`, `monument`), `_infer_prop_scale_class()`, bottom-center prop anchoring, `birefnet_cutout.resize_premultiplied_rgba()`, and optional grounded contact AO in `_fit_prop_rgba()`.
- Fixed `use_prop_refs` to respect active `pbr20` settings (`quant = "q6"`, `steps = 20`, `cfg = 3.5`, `noLightning = True`), gated `outlineOps` on `is_px or line_style in ("pixel_outline", "ink_bold")`, and invalidated stale `_materials/world_component__*` caches on regeneration.
- Upgraded `run_world_kit_qa()` to flag `"tile_center_blur"` (`-20` when central Laplacian variance drops below `0.55` of sharp corners) and `"atlas_edge_haze"` (`-15` when `side_scroller` partial-alpha haze exceeds `0.14`).

### 5. Godot 4 Terrain Peering Bits & Parallax2D Backdrop (`studio_runtime/world_kit_exporters.py`)
- Extended `build_godot_tileset_tres()` to emit `terrain_set_0/mode = 0`, `terrain_set_0/terrain_0/name = "PrimaryGround"`, and per-tile `terrain_set`, `terrain`, and `terrains_peering_bit/*` properties across 47-blob tiles.
- Updated `world_demo.tscn` to mount `Backdrop` inside `BackdropParallax` (`type="Parallax2D"`, `z_index = -10`, `scroll_scale = Vector2(0.25, 0.15)`).

## Verification
- **Slice 28 & related tests:** `pytest tests/test_slice28_world_kits_tiles_and_terrains.py tests/test_slice8b_worlds_vfx_scenes.py tests/test_world_and_vfx.py tests/test_slice24_cpu_backend_speed.py -v` — **`25 passed in 4.17s`**.
- **Docker UI container:** `docker compose restart studio-ui` succeeded; `http://127.0.0.1:8190/api/state` returned `HTTP_STATUS=200`.
- **Full regression suite (`pytest -v`):** **`173 passed in 97.55s`** (`0 failed, 0 skipped`).
