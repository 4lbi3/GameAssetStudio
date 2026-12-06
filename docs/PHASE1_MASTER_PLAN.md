# GameAssetStudio — Phase 1 Master Plan (Slices 10B through 17)

**Baseline:** `slice11-project-art-consistency` (`ea0baeb`, on top of `main` @ `c09405d`)
**Hardware & Container Stack:** Local Docker ComfyUI (`game-asset-studio`, `8188`) + UI/API (`game-asset-studio-ui`, `8190`), `NVIDIA GeForce RTX 5070 Ti` (`16,303 MB` VRAM), `torch`, `safetensors`, `scipy`, `PIL`, `BiRefNet ONNX`, `Qwen-Image-2512`, `Qwen-Image-Edit-2511`, `FLUX.2 [klein] 4B`, `Wan 2.2 14B`.

Phase 1 completes all professional 2D game production tools across 4 verified implementation tranches before any merge into `main`:

| Tranche | Slices | Branch / Commit | Pytest Result | MCP Tools |
| :--- | :--- | :--- | :--- | :---: |
| Tranche 1 | **10B & 11B** — History, Palette Lock, LoRA Stack/Dataset | `2f68b57` | Verified | 70 |
| Tranche 2 | **12 & 13** — Modular Rigs, Transitions, Pixel Editor, Outpaint/Upscale | `3149a88` | `88 passed` | 80 |
| Tranche 3 | **14 & 15** — Visual UI Layout Builder & 2D Lighting / Material Maps | `a134e62` | `93 passed` | 90 |
| Tranche 4 | **16 & 17** — Unity/LDtk/Tiled Exports, Deep QA, SHA-256 Snapshots, Validator | `slice16-17-engines-and-qa-hardening` | `99 passed` (`82.22s`) | 96 |

---

## Tranche 1 — Finish Editing History & Project Art Director (Slices 10B & 11B)

### Slice 10B — Finish AI Editing (Multi-Step Undo, Redo & Version History)
- **Delivered in Slice 10 (`c09405d`):** Masked AI inpainting (`Qwen-Image-Edit-2511` + BiRefNet + bit-exact outside preservation), stale-preview `source_sha256` `409 Conflict` guard, approval reset on edit apply, and single-step Revert to Original.
- **Completed in Slice 10B:**
  - `studio_runtime/version_history.py`: Per-target version timeline (`backup_dir/history/history.json` + up to `20` snapshots, pinning `v000_original`) across all 7 Refine targets (`job_still`, `job_animation`, `world_component`, `vfx_kit`, `ui_component`, `directional_direction`, `directional_clip`).
  - Forward-redo truncation when branching edits after undo, `_inpaint_base_*` synchronization on restore, metadata/pivot/FPS restoration, derived atlas/turnaround rebuilding, approval reset on non-no-op restore, and full backward compatibility with `revert_target`.
  - HTTP (`/api/workbench/history`, `undo`, `redo`, `restore_version`), MCP (`list_asset_versions`, `undo_asset_edit`, `redo_asset_edit`, `restore_asset_version`), and Refine UI Undo/Redo/Version selector toolbar.

### Slice 11B — Project Art Director Completion
- **Delivered in Slice 11 (`ea0baeb`):** Project Art Style Bible, multi-category reference library, automatic generator injection, post-cutout outline pass, Subject-First prompting + `Phase C.5` Clone Guard, Consistency QA, 4 MCP tools, Dashboard Style Bible UI.
- **Completed in Slice 11B:**
  - Real perceptual pixel-level **Palette Locking** (`style_guide.apply_palette_lock`) wired post-cutout before outline (`paletteLockOps` in `studio.py` + generators) preserving transparent pixels bit-exact and supporting ordered 4×4 Bayer dithering for pixel art.
  - Category-safe Style Bible scoping fixes: omit `materials:` on seamless `world_tile` / `world_backdrop` / `vfx` to prevent noun leakage, and dark-surface synthesis in `apply_project_ui_defaults` when a project palette contains only one dark swatch.
  - Project **Style LoRA stacking** (`lora_name`, `lora_strength`) in `studio.py` (`LoraLoaderModelOnly` chained on `concept` and `edit_2511` graphs) and **LoRA Dataset Curation & Export** (`studio_runtime/lora_trainer.py`: capability introspection, `1024×1024` composited training pairs + `.txt` trigger captions + `ai-toolkit` YAML + downloadable ZIP, `/api/loras`, `/api/lora/capabilities`, `/api/projects/{id}/lora_dataset*`, MCP `list_available_loras` & `export_project_lora_dataset`). *Honest local stack note:* `peft`/`diffusers`/`accelerate` are not installed in the ComfyUI container, so weight training itself is exported cleanly for external `ai-toolkit`/`kohya_ss` while inference `.safetensors` loading runs natively in ComfyUI.

---

## Tranche 2 — Pro Character Animation, Modular Rigs & Advanced Pixel/Image Editor (Slices 12 & 13)

### Slice 12 — Professional Character Animation & Modular Rigs
- Improved multi-phase locomotion/combat animation curves (contact/passing/stride walk, anticipation/strike/follow-through attack, seamless action-to-idle transitions).
- Layered equipment / modular paper-doll character assembly (`studio_runtime/modular_character.py`) and reusable 2D bone/part animation rigs (`studio_runtime/animation_rig.py`) with Godot & generic/Unity rig/animation export.

### Slice 13 — Advanced Image & Pixel Editor
- Native browser pixel-art canvas editor: pencil, eraser, flood fill, eyedropper, line/rectangle, horizontal symmetry, live crisp pixel grid overlay, palette color picker & snapping, ordered Bayer & Floyd-Steinberg dithering.
- Local GPU AI Outpainting (canvas border expansion + `Qwen-Image-Edit-2511` masked outpaint preserving original inner pixels bit-exact).
- Local GPU AI Upscaling (2×/4× crisp nearest/pixel upscale + low-denoise Qwen detail-preserving upscale + alpha edge polish) plus curve/tone adjustments integrated directly with Slice 10B version history.

---

## Tranche 3 — Visual UI Layout Builder & 2D Lighting / Material Maps (Slices 14 & 15)

### Slice 14 — Visual UI Layout Builder
- Interactive drag-and-drop screen/HUD composer (`studio_runtime/ui_layout_builder.py` + Dashboard view) for generated UI buttons, panels, bars, inventory slots, and typography labels.
- Anchoring, snap-to-grid, resizing, z-order controls, responsive preview, and live editable exports for Godot 4 `.tscn` and Unity uGUI/JSON prefabs.

### Slice 15 — Lighting & Material Maps
- Automatic 2D **Normal Maps**, **Height Maps**, **Emissive Masks**, and **Roughness Maps** (`studio_runtime/material_maps.py`) generated cleanly alongside alpha sprites, tiles, and props.
- Interactive real-time dynamic 2D point-light preview in the browser and direct Godot `CanvasTexture` / Unity URP 2D Secondary Texture export bundles.

---

## Tranche 4 — More Engine Integrations & Quality / Reliability Hardening (Slices 16 & 17 — COMPLETE)

### Slice 16 — More Engine Integrations
- **Unity 2D** export adapter (`studio_runtime/engine_integrations.py`): Sprite `.png.meta` files (single & sliced multi-sprite rects, PPU, custom pivots, 9-slice borders, Secondary Textures), `%YAML 1.1` `.anim` clips, and `#if UNITY_EDITOR` C# importer scripts across World Kits, Scenes, Directional Characters, Modular Rigs, VFX Kits, UI Kits, UI Layouts, and Material Bundles.
- **LDtk 1.5.3** (`.ldtk` valid JSON with tileset defs, IntGrid collisions, Tile layers, Entity placement) and **Tiled 1.10** (`.tsx` XML + WangSets + `.tmx` Orthogonal/Isometric CSV layers + object groups) on World Kits & Scenes, keeping **Godot 4** exports first-class.

### Slice 17 — Quality & Reliability
- Stronger artistic & technical QA (`studio_runtime/asset_qa.py`, `studio_runtime/style_guide.py`): 64×64 gameplay-scale silhouette/WCAG 2.1 terrain contrast check, collage/multi-grid artifact detection, and cross-asset outline/palette/scale spread checks.
- Cryptographic SHA-256 project snapshot backup & atomic version recovery (`studio_runtime/project_snapshots.py`) and automated multi-engine export schema/cross-reference validator (`studio_runtime/export_validator.py`) across Godot 4, Unity, LDtk, and Tiled. See [SLICE16_17_QUALIFICATION_REPORT.md](./SLICE16_17_QUALIFICATION_REPORT.md).
