# Slice 12 & Slice 13 Qualification Report — Tranche 2 (Modular Animation Rigs & Pixel/Outpaint/Upscale Editor)

**Branch:** `slice12-13-modular-rigs-and-pixel-editor` (branched from `slice10b-11b-history-and-art-director` @ `2f68b57`, `main` untouched)  
**Roadmap Reference:** [Phase 1 Master Plan](PHASE1_MASTER_PLAN.md)  
**Hardware Stack Tested:** `NVIDIA GeForce RTX 5070 Ti` (`15,591 MB` free VRAM observed via ComfyUI `/system_stats`), local ComfyUI `Qwen-Image-Edit-2511` (`8188`) + `BiRefNet` (`CUDAExecutionProvider`) + Studio Dashboard (`8190`).

---

## 1. Delivered Capabilities

### Slice 12 — Professional Character Animation, Layered Equipment & Reusable Rigs
1. **Reusable 2D Skeletal Rigs & Multi-Phase Curves (`studio_runtime/animation_rig.py`):**
   - Built-in reusable templates (`humanoid_standard` 11 bones, `quadruped_standard` 9 bones, `flying_standard` 7 bones) plus custom rig CRUD (`list_rigs`, `get_rig`, `create_custom_rig`, `delete_custom_rig` with protection against deleting built-ins).
   - Forward Kinematics solver (`evaluate_rig_pose`) with affine parent-child matrix composition, Hermite/cubic/ease-in/ease-out/snap curves, direction-aware z-overrides (`n`/`ne`/`nw`), and west-facing coordinate mirroring.
   - Multi-phase curves across `idle`, `walk` (Contact -> Down -> Passing -> Up double-bounce stride), `run`, `attack` (Anticipation pullback -> Snap Strike -> Follow-Through -> Recovery), `hurt`, and `jump`, plus smooth boundary-matched `synthesize_transition_clip` (`attack_to_idle`, `walk_to_idle`, `jump_to_idle`, `hurt_to_idle`, `run_to_idle`).
   - Upgraded `studio_runtime/directional_character.py` and `scripts/generate_directional_character.py` to support `"run"` and smooth multi-phase curves while preserving directional QA thresholds.
2. **Modular Layered Equipment Characters (`studio_runtime/modular_character.py`, `studio_runtime/projects.py`):**
   - Slot definitions bound to rig bones with starter multi-variant equipment PNGs (`paladin`, `mage`, `berserker` loadouts; weapons, helmets, armor, shields, cloaks), custom slot variant import (`add_slot_variant` from uploads or existing studio assets), heuristic flat-sprite anatomy splitting (`import_sprite_as_heuristic_layers`, honestly tagged `source_kind: "heuristic_split"`), per-slot tinting & visibility, FK spritesheet/GIF/contact rendering, and automated rig/motion QA (`run_modular_character_qa`).
   - Added backward-compatible `linked_modular_characters` support in `studio_runtime/projects.py`.
3. **Engine Exporters (`studio_runtime/modular_character_exporters.py`):**
   - **`godot4`**: Exports BOTH baked `resources/character_modular_frames.tres` (`SpriteFrames`) + state-machine controller (`scenes/modular_character.tscn` / `.gd` handling `*_to_idle` transitions) AND a live hierarchical swappable bone rig bundle (`resources/rig_animations.tres` `AnimationLibrary`, `scenes/modular_rig.tscn` `Node2D` bone hierarchy + `Sprite2D` slot offsets, `scenes/modular_rig.gd` with runtime `set_equipment_slot()` and `apply_loadout()`, plus separated part textures).
   - **`generic`**: Exports separated part PNGs, rendered spritesheets, Aseprite JSONs, `rig_skeleton.json`, and `modular_manifest.json` in ZIP archives under `output/packs/`.

### Slice 13 — Advanced Image & Pixel Editor, AI Outpainting & AI Upscaling
1. **Native Pixel Art Editor, Palette Lab & Tone Curves (`studio_runtime/pixel_editor.py`, `studio_runtime/refinement.py`, `studio_runtime/version_history.py`):**
   - `extract_palette` (dominant frequency-sorted opaque hex swatches & unique count), crisp zero-AA integer primitives (`draw_pixel_point`, `draw_bresenham_line`, `draw_pixel_rect`, `draw_pixel_ellipse`, `flood_fill_rgba`) with X/Y mirror symmetry.
   - `apply_palette_remap` (exact/tolerance hex swap preserving alpha), `apply_dither_to_palette` (`none`, ordered `bayer_4x4`, and alpha-preserving `floyd_steinberg` keeping transparent pixels and alpha channel bit-identical), `apply_pixel_outline` (`4neighbor` cardinal vs `8neighbor`), and `apply_advanced_corrections` (`gamma`, black/white levels, `shadows`/`midtones`/`highlights`, `temperature`/`tint`, RGB `sharpen`).
   - Unified `apply_pixel_edit_to_target` across all 7 Refine targets integrating directly with Slice 10B `version_history` (preserving `frame_size`/`cell_width`/`cell_height` across undo/redo) and resetting approvals with `updated_by="system:pixel_editor"`.
2. **Local GPU AI Outpainting & Multi-Mode Upscaling (`studio_runtime/ai_outpaint_upscale.py`, `studio_runtime/ai_inpaint.py`):**
   - `stage_ai_outpaint`: Expands canvas margins `(top, bottom, left, right)` up to `2048px`, runs local ComfyUI `Qwen-Image-Edit-2511` (`+ BiRefNet` sprite cutout when transparent) on masked border regions, and guarantees bit-exact preservation of all original inner pixels (`inner_pixels_changed == 0`).
   - `stage_ai_upscale` & `inspect_upscale_capabilities`: Supports `2×`/`4×` via `pixel_nearest`, vectorized NumPy `pixel_epx` (Scale2x), `crisp_lanczos`, and local GPU `ai_detail` (`build_qwen_upscale_graph` low-denoise detail polish with optional project LoRA chaining); stages Before/After previews guarded by `StaleEditError` (`409 Conflict`), resets approval on apply, and supports full Undo back to original dimensions.
3. **Dashboard UI, HTTP API & MCP Suite (`studio_ui/server.py`, `studio_ui/index.html`, `studio_mcp/server.py`):**
   - Added 10 new MCP tools (`list_animation_rigs`, `create_modular_character`, `equip_modular_character`, `render_modular_character_animations`, `export_modular_character`, `extract_asset_palette`, `apply_pixel_art_edit`, `ai_outpaint_preview`, `ai_upscale_preview`, `list_upscale_capabilities`), bringing total MCP tool count to **80**.
   - Added **4. Modular Rig Studio** tab under Characters and sticky dual-pane native **Pixel Editor (`Pencil`, `Px Erase`, `Fill`, `Pick`, `Line`, `Rect`, `Pixel Grid`, `Mirror X`, `4×/8× Zoom`), Palette Lab & Dithering, Tone Curves, and AI Outpainting & Upscaling** panels under Refine (`TOTAL_IDS: 525`, `DUPS: 0`, `MISSING_DOM_IDS: []`).

---

## 2. Visual & Real GPU Proof Evidence

### Slice 12 — Modular Rig, Loadouts, Multi-Phase Walk/Attack & Attack->Idle Transitions
![Slice 12 Modular Rig and Transitions Proof](evidence/slice12_13/slice12_modular_rig_and_transitions_proof.png)

- Demonstrates the 11-bone `humanoid_standard` skeleton overlay alongside 3 distinct swappable equipment loadouts (`paladin`, `mage`, `berserker`), 4 walk phases (`Contact R` -> `Down` -> `Contact L` -> `Passing L`), and multi-phase `Attack Anticipation` -> `Snap Strike` -> `Follow-Through` -> `attack_to_idle` transition.

### Slice 13 — Native Pixel Editor + Real RTX 5070 Ti GPU AI Outpaint & AI Detail 2× Upscale
![Slice 13 Pixel Editor and Real GPU Outpaint Upscale Proof](evidence/slice12_13/slice13_pixel_outpaint_upscale_gpu_proof.png)

- **Top Row (Pixel Art Tools):** 48×48 `ember_fox` sprite with X-symmetry cyan eye/tail draw, 6-color `floyd_steinberg` dither, and `bayer_4x4` + 4-neighbor `#141820` pixel outline.
- **Middle Row (Real RTX 5070 Ti GPU AI Outpaint — `52.66s`):** Tail-cropped `240×332` `ember_fox` expanded `+112px` left / `+32px` top -> `352×364`. Synthesized `11,702` outer border pixels seamlessly reconstructing the fiery tail and hind limb while preserving **`0 / 79,680` inner pixels changed (bit-exact)**.
- **Bottom Row (Real RTX 5070 Ti GPU AI Detail 2× Upscale — `42.90s`):** Low-res `192×192` `storm_owl` -> `384×384` comparing `pixel_nearest`, `pixel_epx` (Scale2x), and `Qwen AI Detail` (`rgb_mad_vs_lanczos: 5.13`).

---

## 3. Live Browser UI Verification (`http://127.0.0.1:8190/`)

### Modular Rig Studio (`1440×900`)
![GameAssetStudio Modular Rig Studio at 1440x900](evidence/slice12_13/dashboard_slice12_modular_rig_1440p.png)

- Verified creation, loadout swap (`paladin` -> `mage`), `attack_to_idle` preview rendering (`18` clips, `QA 100/100 (Grade A) · Bound Slots: 11 · Flags: None`), and `11` bone-bound slot cards with `0` console/page errors, `0` HTTP `>=400` responses, and `0` horizontal overflow at `1024×800` and `1440×900`.

### Sticky Dual-Pane Refine Pixel Editor, Palette Lab & AI Outpaint/Upscale (`1440×900`)
![GameAssetStudio Refine Pixel Editor at 1440x900](evidence/slice12_13/dashboard_slice13_pixel_editor_1440p.png)

- Loaded `20261123_004539_slice11_a1_courier / still:harbor_courier (384×384)`, extracted `28124` total unique colors with `24` top clickable swatches rendered in `Palette Lab & Dithering`, enabled `Pencil` + `Pixel Grid` on `#wbCanvas` (`wb-sticky-canvas`), verified interactive native pixel coordinate tracking (`px (195, 193)`), and confirmed `0` console/page errors, `0` HTTP `>=400`, and `0` overflow at both `1024×800` (`1009px`) and `1440×900` (`1425px`).

---

## 4. Automated Test Coverage

- **Unit & Sandbox Lifecycle Tests:** [tests/test_slice12_13_rigs_modular_and_pixel_editor.py](../tests/test_slice12_13_rigs_modular_and_pixel_editor.py)
- **Live MCP (80 tools) & HTTP Integration Tests:** [tests/test_mcp_and_api_integration.py](../tests/test_mcp_and_api_integration.py)
- **Execution Command:** Full `python -m pytest -v` suite executed strictly after writing this qualification report (results reported in delivery summary; `0` failed, `0` skipped).
