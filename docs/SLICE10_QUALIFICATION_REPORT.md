# Slice 10 Qualification Report — Local AI Brush & Mask Inpainting + Sprite Outline Polish

**Branch:** `slice10-ai-mask-inpainting` (hardened and fast-forward merged into `main`)  
**Hardware:** Local RTX 5090 + Dockerized ComfyUI (`http://comfyui:8188`) + Dashboard (`http://127.0.0.1:8190`)  
**Constraint Compliance:** Uses already-installed local weights only (`qwen-image-edit-2511-Q4_K_M.gguf`, `Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors`, `qwen_2.5_vl_7b_fp8_scaled.safetensors`, `qwen_image_vae.safetensors`, `BiRefNet-general-epoch_244.onnx`); zero model downloads, zero external paid APIs. Repository stays private.

---

## 1. Summary of Implemented Capabilities

1. **Local AI Masked Inpainting Engine (`studio_runtime/ai_inpaint.py`)**:
   - Rasterizes mask overlays from brush stroke arrays, rectangular selections, or PNG base64 masks (`build_mask_image`), automatically handling both normalized `[0..1]` and pixel coordinates with dilation (`expand_px`) and strictly inward alpha feathering (`feather_px`).
   - Executes local ComfyUI `Qwen-Image-Edit-2511` graph with `ImageToMask`, `GrowMask`, `SetLatentNoiseMask`, `DifferentialDiffusion`, `VAEEncode`, and `KSampler`, followed by `BiRefNet` matte cutout recovery (`_extract_inpaint_alpha`).
   - Enforces bit-exact preservation of all pixels outside `hard_mask_u8 == 0` via `composite_inpainted_region()`, returning exact pixel-preservation telemetry (`outside_mask_pixels_changed == 0`).
   - Implements full Stage → Preview (`before`, `mask`, `after`, `diff`) → Apply / Discard workflow (`stage_ai_edit`, `get_staged_edit`, `apply_staged_edit`, `discard_staged_edit`), supporting both single still assets and single frames inside multi-frame sprite sheets (`frame_index`) without altering sibling frames.
   - Records `source_sha256` during staging and verifies the target image/sheet digest before committing (`StaleEditError` / HTTP `409 Conflict` if the asset changed after preview generation), preventing stale previews from overwriting newer revisions.
   - Automatically resets any existing approval state back to `"pending"` across all 7 target types (including derived world tile atlases) upon AI inpaint commit (`approved_only=true` exports stay blocked until re-approved by a human).
   - Records `_inpaint_base_*` inside `_originals/` after each committed AI edit so subsequent non-destructive Workbench slider adjustments (hue, alpha, outline) build on the AI-repaired pixels rather than reverting them, while `Revert Original` still restores the untouched pre-edit original.

2. **Workbench Directional Targets & Sprite Outline Polish (`studio_runtime/refinement.py`)**:
   - Extended `VALID_TARGET_TYPES` with `"directional_direction"` and `"directional_clip"` across `inspect_target`, `preview_target`, `apply_target`, and `revert_target`.
   - Added deterministic silhouette outline controls (`outline_px: 0..4`, `outline_mode: "outer" | "rim_light" | "auto_dark"`, `outline_color`) via `_apply_outline_rgba`.

3. **HTTP API, MCP Tools (`57 -> 60`), and Refine UI (`studio_ui/server.py`, `studio_mcp/server.py`, `studio_ui/index.html`)**:
   - Added HTTP routes `POST /api/workbench/inpaint/preview`, `GET /api/workbench/inpaint/{edit_id}`, `POST /api/workbench/inpaint/apply`, `POST /api/workbench/inpaint/discard`.
   - Added MCP tools `ai_inpaint_preview`, `apply_ai_inpaint`, `discard_ai_inpaint` (registry expanded from `57` to `60` tools) and updated Workbench target enums.
   - Added **AI Mask Brush** (`#wbToolMaskBtn`), canvas mask overlay, **AI Regional Brush & Mask Inpainting** staging controls + Before/After diff inspector (`#wbStagedBox`), and **Sprite Outline** controls (`#wbOutlinePx`, `#wbOutlineMode`, `#wbOutlineColor`) in the Refine tab.

---

## 2. Live RTX 5090 & Outline Proof Results

All GPU proofs ran against the live Dockerized `studio-ui` (`http://127.0.0.1:8190`) + ComfyUI RTX 5090 pipeline (`fast8`, 8-step Lightning tier) on Slice 9B's generated `moss_knight_8dir_v2` kit and `mossy_ruins_world` ground tile.

| Proof | Target | Edit / Mode | GPU Wall Time | Outside-Mask Changed | Outcome |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Proof 1 — Still Defect Removal** | `directional_direction` (`moss_knight_8dir_v2` / `e`) | Remove glowing yellow stray orb atop helmet (`rect (121, 39, 18, 18)`) | `183.77s` *(incl. cold load)* | `0 / 65,052 px` | **Applied** (`283 / 484` inside-mask px updated; stray orb completely removed) |
| **Proof 2 — Local Swap Preview + Discard** | `directional_direction` (`moss_knight_8dir_v2` / `s`) | Wooden round shield → frost-blue crystal kite shield (`ellipse (158, 92, 204, 174)`) | `84.94s` | `0 / 61,939 px` | **Staged & Discarded** (`3,358 / 3,597` inside-mask px updated in preview; `dir_s.png` SHA256 identical before/after discard) |
| **Proof 3 — Single Animation Frame Repair** | `directional_clip` (`moss_knight_8dir_v2` / `walk_e`, `frame_index=4`) | Remove glowing yellow helmet orb on frame 4 (`rect (122, 21, 18, 18)`) | `62.28s` | `0 / 65,052 px` | **Applied to Frame 4 Only** (`367` px updated on frame `4`; sibling frames `0,1,2,3,5,6,7` had **`0` changed px**) |
| **Proof 4 — Gameplay-Scale Outlines over Terrain** | `directional_direction` (`moss_knight_8dir_v2` / `e`, post-Proof 1) | `0px` Original vs `2px outer #141820` vs `1px rim_light #e8f6ff` at `128px` & `64px` | `<0.1s` (CPU) | N/A | **Verified** (`FG%`: `23.65%` → `27.37%` outer / `25.07%` rim light) |

### Visual Evidence Sheets
- [Inpaint Repairs Sheet (`slice10_inpaint_repairs_sheet.png`)](evidence/slice10/slice10_inpaint_repairs_sheet.png) — Before / Mask Overlay / After / Diff Heatmap / 2.5× detail crop for Proofs 1, 2, and 3.
- [64px & 128px Outline Comparison (`slice10_outline_64px_comparison.png`)](evidence/slice10/slice10_outline_64px_comparison.png) — Original vs 2px Outer Ink vs 1px Rim-Light over `mossy_ruins_world` ground tiles.
- [Live Dashboard Refine UI (`dashboard_refine_inpaint_1440p.png`)](evidence/slice10/dashboard_refine_inpaint_1440p.png) — Refine workbench showing `moss_knight_8dir_v2 / e`, active `AI Mask Brush` stroke overlay (`Clear AI Mask (9)`), and live `Sprite Outline (2px)` split preview.

### Honest Visual Critique & Known Limitations
1. **Proof 3 Single-Frame Edge Quality:** On `walk_e` frame `4`, the bright glowing yellow orb was removed cleanly without touching the golden horn or any sibling frame, though a minor rounded dark helmet-crest bump remains behind the green feathers along the upper-back rim of the mask.
2. **GPU Inpaint Latency:** Cold model load plus first Qwen-Image-Edit 8-step pass took `183.77s`, and subsequent warm passes took `62.28s–84.94s`. Regional AI brush editing is well suited to targeted cleanup or prop swaps, not interactive slider scrubbing.
3. **Target Coverage on RTX 5090:** Real GPU inpainting was executed on `directional_direction` and `directional_clip` assets; `job_still`, `world_component`, `vfx_kit`, and `ui_component` routes share the same `stage_ai_edit` / `apply_staged_edit` implementation and were verified through automated tests (`simulate_offline=True`) and Workbench resolution checks.
4. **Undo Granularity:** Non-destructive refinement sliders preserve the latest committed AI inpaint via `_inpaint_base_*`, while `Revert Original` restores the initial pre-edit, pre-inpaint original as a single reset step rather than a multi-step history stack.

---

## 3. Automated & Browser Verification

- **Automated Test Suite (`python -m pytest -v`):**
  - Covers `tests/test_slice10_ai_inpaint.py` (mask coordinate normalization & pixel handling, bit-exact outside-mask compositing, `outer` / `auto_dark` / `rim_light` outlines, Qwen ComfyUI graph structure, single-frame clip edit zero-sibling-diff, post-inpaint outline preservation + revert, approval reset + stale `StaleEditError` blocking), `tests/test_mcp_and_api_integration.py` (60-tool MCP registry, full AI inpaint/discard/apply/outline lifecycle, and human-approval reset + HTTP `409 Conflict` stale preview rejection), and all existing Slices 1–9B suites (**71 automated tests**, 0 failed, 0 skipped).
- **Live Playwright Browser Verification (`http://127.0.0.1:8190/`):**
  - Checked at `1440×900` and `1024×800`: **0 console errors**, **0 HTTP `>= 400`** responses across 15 tracked requests (`POST /api/workbench/preview` returned HTTP `200`).
  - Verified loading `directional_direction` → `moss_knight_8dir_v2` → `e`, painting an active `AI Mask Brush` stroke (`#wbToolMaskBtn`, `Clear AI Mask (9)`), toggling live `Sprite Outline (2px)` preview (`27.37%`), and **0px horizontal overflow** at both `1440×900` (`maxRight 1405 <= 1440`) and `1024×800` (`maxRight 980 <= 1024`).
