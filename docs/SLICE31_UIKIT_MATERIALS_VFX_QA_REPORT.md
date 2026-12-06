# Slice 31 Report — UI Kits (Audit 08), 2D Materials & Lighting (Audit 13), VFX (Audit 10), and Semantic QA / Style / LoRA / Aseprite Binary (Audits 12 & 14)

**Branch:** `feat/slice31-uikit-materials-vfx-semantic-qa` -> merged `--no-ff` into `main`

## Implemented Changes

### 1. UI Kit Synthesis, Harmony & Engine Exports (Audit 08)
- **Bundled Font Suite (`studio_runtime/assets/fonts/`):** Bundled `DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`, `DejaVuSerif.ttf`, `DejaVuSerif-Bold.ttf`, `DejaVuSansMono.ttf`, `DejaVuSansMono-Bold.ttf`, and `LICENSE.txt`.
- **Core UI Generator (`studio_runtime/ui_kit.py`, `scripts/generate_ui_kit.py`):**
  - Added OKLab / OKLCH perceptual color helpers, `wcag_contrast_ratio`, `harmonize_ui_palette_oklch` (13 cohesive tokens with `>= 4.5:1` text contrast), and `detect_nine_slice_margins`.
  - Upgraded procedural synthesis to 4x SSAA analytical SDF (keeping 1x crisp for `pixel_crisp`), OKLab `_apply_surface_patina` panel/button/slot/tab shading, sunken `button_pressed` bevel, open-bottom `tab_*`, and 0-padding `bar_fill_*`.
  - Extended `run_ui_kit_qa` to detect `stretch_band_artifact`, `indistinguishable_button_states` (OKLab ΔE `< 1.8`), and `low_text_contrast` (`< 4.5:1`).
  - Updated `scripts/generate_ui_kit.py` to prefer processed/cutout surface textures over raw PNGs.
- **UI Exporters & UI (`studio_runtime/ui_kit_exporters.py`, `studio_ui/server.py`, `studio_ui/index.html`, `studio_ui/static/js/app_core.js`):**
  - Godot 4 export copies bundled `.ttf` fonts into `fonts/` (`FontFile` `ExtResource`, zero `SystemFont`), derives `Button/colors/font_pressed_color`, uses dynamic `separator_ornate` margins, and themes `LineEdit`, `CheckBox`, `HSlider`, `OptionButton`, `HScrollBar`, and `VScrollBar`.
  - Unity export adds UI Toolkit `UI/{slug}_Kit.uxml` + `UI/{slug}_Kit.uss` (`-unity-slice-*`) and compiles `ImportUIKit_{slug}.cs` uGUI Prefab generation.
  - Added `POST /api/ui_kits/harmonize_palette`, all 13 UI palette inputs, `#uikAutoHarmonizeBtn`, dynamic `border-image-slice`, and `#uikNineSliceStressStrip`.

### 2. 2D Material Maps, Normal Mirroring & URP 2D (Audit 13)
- **Material Pipeline (`studio_runtime/material_maps.py`, `studio_runtime/directional_character.py`):**
  - Added `_inpaint_dark_ink_lines` (`inpaint_ink_lines`) and `pixel_bevel` to suppress ink-outline normal trenches.
  - Added `flip_normal_map_horizontal` (`255 - R`, preserving `[128, 128, 255]`) and `directional_character.mirror_sprite_with_normal`.
  - Switched `auto_glow` detection to foreground-normalized local prominence to prevent sunlit-tile false positives, added `excessive_emissive_coverage` QA warning (`> 20%` on non-VFX targets), and micro-contrast roughness weighting.
  - Added interactive `apply_material_brush_strokes` (`height`, `emissive`, `roughness` with automatic normal recompute).
  - Unity export generates `Shaders/URP2D_LitNormalMaskEmissive.shader`, `{slug}_URP2D.mat`, and `spriteMode: 2` synced sequence slice rects in `_Normal.png.meta` / `_Mask.png.meta`.
- **Workbench UI (`studio_ui/server.py`, `studio_ui/index.html`, `studio_ui/static/js/app_workbench.js`):**
  - Added `POST /api/workbench/materials/paint`, upgraded `#wbLightCanvas` up to `512x512` with up to 4 draggable colored lights and interactive brush controls.

### 3. VFX Flipbooks & Engine Particles (Audit 10)
- **VFX Synthesis & QA (`studio_runtime/vfx_kit.py`, `studio_runtime/vfx_kit_exporters.py`, `studio_ui/static/js/app_studios.js`):**
  - Replaced concentric rings with smooth float32 curl-noise plasma advection (`_curl_noise_plasma_layer`) and tail dissipation, plus `atlas_layout="pot_grid"`.
  - Extended `run_vfx_kit_qa` with `vfx_inner_box_frame`, `vfx_multi_grid_collage`, and `weak_vfx_shape_evolution`.
  - Godot 4 export adds `scenes/vfx_particles.tscn` (`GPUParticles2D`); Unity `ImportVFX_{slug}.cs` generates `ParticleSystem` + `TextureSheetAnimationModule` Prefab.
  - Fixed VFX preview `globalCompositeOperation` to retain `"lighter"` for `additive` kits across backdrops.

### 4. Binary `.aseprite`, Semantic QA, Concurrency, Style & LoRA Curation (Audits 12 & 14)
- **Aseprite Binary (`studio_runtime/export_formats.py`, `studio_ui/server.py`):** Added pure-Python `build_aseprite_binary` (`0xA5E0` header, `0xF1FA` frames, `0x2019` Palette, `0x2004` Layer, `0x2018` Tags, `0x2005` zlib-compressed RGBA Cel) and pack emission of `animations/{out_name}.aseprite`.
- **Semantic QA & Cancel (`studio_runtime/asset_qa.py`, `studio_ui/server.py`):** Added `detect_collage_grid` alias, optional HTTP OpenAI-compatible `run_vlm_semantic_qa` (`STUDIO_VLM_URL`), `POST /api/jobs/{job_id}/qa`, ComfyUI `/queue` clearing on `cancelAll`, and `POST /api/comfy/interrupt`.
- **Concurrency & Style Bible (`studio_runtime/projects.py`, `studio_runtime/style_guide.py`):** Added per-project `RLock` (`_get_project_lock`) and PID/thread-scoped atomic JSON writes; enforced WCAG `>= 4.5:1` UI text fallback; switched consistency color distance to perceptual OKLab ΔE; included animation `*_sheet*.png` in project consistency checks.
- **LoRA Dataset Curation & MCP (`studio_runtime/lora_trainer.py`, `studio_ui/server.py`, `studio_ui/index.html`, `studio_ui/static/js/app_core.js`, `studio_mcp/server.py`):** Defaulted `include_unapproved` to `False`, added non-upscaling `ALLOWED_DATASET_BUCKETS = (256, 384, 512, 768, 1024)`, generated `masks/*.png` with `mask_loss: true` / `mask_path: ./masks`, added selectable `base_model` (`qwen_2512`, `qwen_edit_2511`, `flux_1_dev`), added `#projSnapIncludeAssetsChk`, and surfaced compact `file_paths`/`status_summary` in MCP `get_job_status`/`export_pack`.

## Verification
- Frontend syntax check: `node --check studio_ui/static/js/app_core.js`, `app_studios.js`, `app_workbench.js` -> exit code `0`.
- Container restart & live HTTP check (`docker compose restart studio-ui`):
  - `GET http://127.0.0.1:8190/` -> HTTP `200`
  - `POST http://127.0.0.1:8190/api/ui_kits/harmonize_palette` -> HTTP `200` (`"ok": true`)
- Full test suite: `pytest -v` in `.` -> **192 passed in 137.39s (0 failed, 0 skipped)**.
