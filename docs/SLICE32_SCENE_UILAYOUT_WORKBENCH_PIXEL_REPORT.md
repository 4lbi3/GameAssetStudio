# Slice 32 — Scene Assembler, Visual UI Layout Builder, Refine Workbench & Pixel / World Studio Hardening Report

**Branch merged:** `feat/slice32-scene-uilayout-workbench-pixel-qa` → `main`  
**Audit scope completed:** Remaining items from Forensic Audits **07** (Scene Assembler), **09** (Visual UI Layout Builder), **11** (Refinement Workbench), **12** (Pixel Editor & Pixel QA), and **06** (World Kit Studio derived atlas UI & component reroll).

---

## Summary of Implemented Improvements

### Track A — Scene Assembler & Binary Godot TileMapData (Audit 07)
- **Binary Godot 4.3 `TileMapLayer` encoding** (`studio_runtime/world_kit_exporters.py`, `studio_runtime/scene_assembler.py`):
  - Added `pack_godot_tile_map_data`, `compute_godot_tile_map_cells`, and `_default_world_demo_grid` to emit populated `tile_map_data = PackedByteArray(...)` streams in both `world_demo.tscn` and `playable_scene.tscn`.
  - Updated `studio_runtime/export_validator.py` to verify that every `[node ... type="TileMapLayer"]` in exported `.tscn` scenes includes populated `tile_map_data = PackedByteArray(...)` bytes.
- **Large grids, Scene QA & WYSIWYG Scene Painter** (`studio_runtime/scene_assembler.py`, `studio_ui/server.py`, `studio_ui/index.html`, `studio_ui/static/js/app_studios.js`):
  - Raised `_normalize_tile_grid` upper bounds from `32×24` up to `256×256` and added `resize_tile_grid` + resize inputs (`#scMapWInput`, `#scMapHInput`, `#scResizeBtn`) wired through `PATCH /api/scenes/{scene_id}`.
  - Added `run_scene_qa` checking `player_spawn_in_wall`, `player_spawn_over_pit`, `prop_in_wall`, `floating_prop`, and `missing_platformer_locomotion_clips`, persisted on creation/update and exposed via `GET/POST /api/scenes/{scene_id}/qa`.
  - Upgraded the Scene canvas with `paint`/`fill`/`rect`/`eyedropper` modes, `1×1`/`2×2`/`3×3` brushes, 50-step Undo/Redo (`Ctrl+Z`/`Ctrl+Y`), `Alt+Click` prop solid/remove editing, `1×1` fast-path redraw guard, and WYSIWYG 47-blob / `atlas_iso` / parallax backdrop / hero sprite rendering.

### Track B — Visual UI Layout Builder & Exporters (Audit 09)
- **Hierarchical containers, typography, and mobile QA** (`studio_runtime/ui_layout_builder.py`):
  - Added layout containers (`vbox`, `hbox`, `grid_container`, `margin_container`), `parent_id` nested `compute_responsive_rect(..., elements_by_id=...)`, `label_position` (`overlay`, `above`, `left`), bundled DejaVu fonts in `_load_font_cached`, word-wrapping (`_wrap_text_lines`), clipped text drawing (`_draw_text_aligned`), and single-inset vital bars.
  - Extended `run_ui_layout_qa` with portrait/landscape mobile viewport checks (`390×844`, `844×390`), text overflow checks, and sibling overlap detection while skipping deliberate container enclosures.
- **Godot 4 & Unity UI Toolkit exports** (`studio_runtime/ui_layout_exporters.py`):
  - Godot 4 export copies bundled `.ttf` fonts and emits nested container `parent="..."` node paths.
  - Unity export generates native UI Toolkit `{slug}_Layout.uxml` + `{slug}_Layout.uss` stylesheets alongside uGUI prefabs.
- **Interactive UI Builder canvas** (`studio_ui/index.html`, `studio_ui/static/js/app_studios.js`):
  - Added `21:9`, `16:10`, and `844×390` responsive viewport presets, `#uilUndoBtn`/`#uilRedoBtn`, inspector fields (`#uilElAlignSel`, `#uilElFillCompSel`, `#uilElGap`, `#uilElTabs`), 8-way resize handles, magnetic alignment guides, arrow-key nudging, `Ctrl+D`, and `Delete`.

### Track C — Refine Workbench Inpaint, Outpaint, ESRGAN & Non-Destructive Revert (Audit 11)
- **Masked Qwen-Image-Edit fidelity** (`studio_runtime/ai_inpaint.py`):
  - Raised mask stroke cap (`[:8000]`), added `_compute_mask_crop_box` local crop-and-stitch so small edits on large textures retain native detail instead of downscaling the full sprite, passed `expand_px=0` to avoid double `GrowMask` expansion, and wired project `style_lora` and `uploaded_style_ref` (`image2`) into `build_qwen_inpaint_graph` and `build_qwen_inpaint_encode_graph`.
  - Updated `_extract_inpaint_alpha` with `skip_birefnet=True` for opaque/interior-only edits and `scipy.ndimage.label` exterior-seeded flood-fill for removal prompts so disconnected dark `#1B1E24` interior pixels stay intact.
  - Rescaled saved normalized pivots (`pivot_x`/`pivot_y` and `pivotX`/`pivotY`) on `ai_outpaint` commits in `apply_staged_edit` and rebuilt `_frames_board.png` on `job_animation` updates.
- **Outpaint seam blending, margin QA & ESRGAN upscaling** (`studio_runtime/ai_outpaint_upscale.py`, `studio_ui/server.py`):
  - Fixed the `feather_px > 0` outpaint seam moat by blending against edge-extended context rather than `(0, 0, 0, 0)` transparent padding, and emitted `qa_warnings` (`excessive_empty_margin_before_outpaint`, `outpaint_no_visible_change`).
  - Added `esrgan` mode (`build_esrgan_upscale_graph` using `UpscaleModelLoader` + `ImageUpscaleWithModel`), sharpened upscaled alpha edges, registered `/api/workbench/ai_upscale/preview` alias, and exempted `pixel_nearest` / `crisp_lanczos` / `pixel_epx` from `_workbench_gpu_guard`.
- **History-preserving revert & storyboard sync** (`studio_runtime/refinement.py`):
  - Raised erase stroke cap (`[:4000]`), added `_build_frames_board` refresh on `job_animation` `apply_target`, and updated `revert_target` to unlink only direct files in `backup_dir` so `bdir/h` Undo/Redo version history survives and records a `"revert"` snapshot using the module-level `version_history` import (compatible with both package and standalone `studio_mcp` execution).

### Track D — Pixel Art Tools, Pixel QA & World Studio UI (Audits 12 & 06)
- **Pixel Editor backend accuracy & features** (`studio_runtime/pixel_editor.py`, `tests/test_slice23_runtime_speed.py`):
  - Uniformly strided `extract_palette` sampling across the full sprite height (`[::step]`).
  - Exact integer Bresenham midpoint outline ellipse (`draw_pixel_ellipse(..., filled=False)`), Aseprite-style `prune_l_corners` Pixel-Perfect filtering, selective outlining (`apply_pixel_outline(..., mode="selout")`), movable `symmetry_axis_x`/`symmetry_axis_y`, and pre-quantize dither weighting in `apply_dither_to_palette` so `0 < strength < 1` emits only colors from `palette_hex` (matching updated reference parity in `tests/test_slice23_runtime_speed.py`).
- **Deterministic pixel-art QA** (`studio_runtime/asset_qa.py`):
  - Added `analyze_pixel_art_quality` (palette budget overflow, grid-phase mixel scale consistency, exterior L-corner jaggy ratio, 1px orphan/color speckles) wired optionally via `analyze_still_qa(..., pixel_art=True)`.
- **World Kit component reroll & Workbench/World UI** (`studio_runtime/world_kit.py`, `studio_ui/server.py`, `studio_ui/index.html`, `studio_ui/static/js/app_workbench.js`, `studio_ui/static/js/app_studios.js`):
  - Added `reroll_world_component` + `POST /api/world_kits/{kit_id}/components/{comp_id}/reroll` and UI `[Reroll]` buttons, `#wkAtlasModeSel` (`blob47`, `cardinal16`, `iso`) painter switching, and lightbox cards for derived `atlas_blob.png` and `atlas_iso.png` atlases.
  - Added Workbench canvas `(panX, panY)` Space+Drag/middle-click pan, `#wbResetViewBtn`, polyline stroke interpolation, hover cursor ring, split auto-hide during painting, outpaint feather input + QA warning status, `pixel_ellipse` tool, `Mirror Y`, `Axis X`, `Pixel-Perfect`, `Onion Skin`, `All Frames`, `Apply 1px Pixel Outline`, `1×` PiP `#wbPipCanvas`, exact `tolerance=0` flood fill, and `?v=slice32` cache-busters.

---

## Modified & Added Files
- `studio_runtime/ai_inpaint.py`
- `studio_runtime/ai_outpaint_upscale.py`
- `studio_runtime/asset_qa.py`
- `studio_runtime/export_validator.py`
- `studio_runtime/pixel_editor.py`
- `studio_runtime/refinement.py`
- `studio_runtime/scene_assembler.py`
- `studio_runtime/ui_layout_builder.py`
- `studio_runtime/ui_layout_exporters.py`
- `studio_runtime/world_kit.py`
- `studio_runtime/world_kit_exporters.py`
- `studio_ui/index.html`
- `studio_ui/server.py`
- `studio_ui/static/js/app_studios.js`
- `studio_ui/static/js/app_workbench.js`
- `tests/test_slice23_runtime_speed.py`
- `tests/test_slice32_scene_uilayout_workbench_pixel_qa.py`
- `docs/SLICE32_SCENE_UILAYOUT_WORKBENCH_PIXEL_REPORT.md`

---

## Verification Results
- **Frontend JS syntax (`node --check`)**: `app_core.js`, `app_studios.js`, `app_workbench.js` — exit code `0`.
- **Docker live UI verification (`docker compose restart studio-ui`)**:
  - `GET http://127.0.0.1:8190/` → HTTP `200` (`v=slice32` active in HTML).
  - `GET http://127.0.0.1:8190/api/workbench/upscale/capabilities` → HTTP `200` (`esrgan` listed in modes).
  - `GET http://127.0.0.1:8190/api/scenes` → HTTP `200`.
- **Full automated test suite (`pytest -v`)**: **196 passed in 143.57s (0:02:23)**, **0 failed, 0 skipped**.
