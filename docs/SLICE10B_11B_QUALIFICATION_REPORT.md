# Slice 10B & Slice 11B Qualification Report — Tranche 1 (Finish AI Editing & Project Art Director)

**Branch:** `slice10b-11b-history-and-art-director` (branched from `slice11-project-art-consistency` @ `ea0baeb`, `main` untouched)  
**Roadmap Reference:** [Phase 1 Master Plan](PHASE1_MASTER_PLAN.md)  
**Scope:** Implementation, automated unit/API/MCP tests, offline sandbox visual proof, and live browser UI verification for **Slice 10B (Multi-Step Undo/Redo/Restore & AI Edit Safeguards)** and **Slice 11B (Palette Locking, Category-Safe Style Bible Scoping, LoRA Stacking & Dataset Export)**.

---

## 1. Delivered Capabilities

### Slice 10B — Finish AI Editing & Multi-Step Version History
1. **Bounded Short-Path Snapshot History (`studio_runtime/version_history.py`):**
   - Stores up to `MAX_VERSIONS = 20` version snapshots per target across all 7 Refine target types (`image_item`, `directional_still`, `directional_frame`, `world_tile`, `world_backdrop`, `ui_widget`, `vfx_frame`) under compact snapshot paths (`bdir / "h" / f"v{seq}"`, using `ip/i0.*`, `td/d0.*`, `fr/f0.*`, `main.*`, `meta.json`) to stay safely within Windows 260-character `MAX_PATH` limits.
   - Core operations: `ensure_initial_version`, `record_version`, `get_history_summary`, `restore_version_index`, `list_versions`, `undo_target`, `redo_target`, `restore_version`, and `reset_target_approval` (with explicit `updated_by` provenance).
   - Performing a new edit while rewound truncates invalidated redo states cleanly; restoring/undoing/redoing synchronizes `_inpaint_base_*` files in `bdir` so subsequent slider refinements apply to the active restored revision rather than stale bases.
2. **Refine & AI Inpaint Integration (`studio_runtime/refinement.py`, `studio_runtime/ai_inpaint.py`):**
   - `inspect_target` returns full version timeline state (`versions`, `current_index`, `can_undo`, `can_redo`, `_summarize_refine_label`), while `apply_target` records labeled refinement steps.
   - `apply_staged_edit` preserves the `StaleEditError` hash guard, resets prior approval with `updated_by="system:ai_inpaint"`, and records `ai_inpaint` versions on the timeline.
3. **HTTP API, MCP Tools & Refine Toolbar (`studio_ui/server.py`, `studio_mcp/server.py`, `studio_ui/index.html`):**
   - Added `POST /api/workbench/history`, `POST /api/workbench/undo`, `POST /api/workbench/redo`, and `POST /api/workbench/restore_version`.
   - Added 4 MCP tools: `list_asset_versions`, `undo_asset_edit`, `redo_asset_edit`, and `restore_asset_version`.
   - Wired `#wbUndoBtn`, `#wbRedoBtn`, `#wbVersionBadge`, `#wbVersionSelect`, `syncWbHistoryUi()`, and `applyWbVersionState()` in the Refine tab.

### Slice 11B — Project Art Director Completion
1. **Perceptual Palette Locking & Scoping Fixes (`studio_runtime/style_guide.py`):**
   - Added `lora_name` and `lora_strength` fields to the normalized Style Bible schema (`default_style_guide` / `normalize_style_guide`).
   - Implemented `apply_palette_lock` using perceptual weighted RGB distance, preserving transparent pixels and the original alpha channel bit-exact, with optional ordered 4x4 Bayer dithering (`_BAYER_4X4`).
   - Updated `compile_style_directives` to output `palette_lock_ops` and `style_lora`, omitted entity `materials:` clauses on `world_tile`, `world_backdrop`, and `vfx` categories, and added dark UI panel fallback synthesis (`_blend_hex`) in `apply_project_ui_defaults` when `by_luma[1]` exceeds `0.35` luminance.
2. **LoRA Runtime Stacking & Honest Training Capability / Dataset Export (`studio_runtime/lora_trainer.py`, ComfyUI pipelines):**
   - Added `list_available_loras`, `inspect_lora_training_capabilities`, and `prepare_project_lora_dataset` (`1024x1024` matted PNGs, `.txt` trigger captions, `train_config_aitoolkit.yaml`, `dataset_manifest.json`, and downloadable ZIP archive).
   - Threaded `_apply_cutout_palette_lock` (prior to `_apply_cutout_outline` in `_run_cutout_entry`) and `LoraLoaderModelOnly` model stacking (nodes `"4b"` / `"6b"`) through `scripts/studio.py`, `studio_ui/server.py` (`api_run_stills`), `scripts/generate_world_kit.py`, `scripts/generate_ui_kit.py`, and `scripts/generate_directional_character.py`.
   - Added HTTP routes `GET /api/loras`, `GET /api/lora/capabilities`, `POST /api/projects/{project_id}/lora_dataset` (accepting empty or JSON bodies), and `GET /api/projects/{project_id}/lora_dataset/download`.
   - Added 2 MCP tools: `list_available_loras` and `export_project_lora_dataset` (total MCP tool suite: `70` tools).
   - Added Projects Style Bible controls: `#epStylePaletteLock`, `#epStylePaletteLockVal`, `#epStyleLoraSel`, `#epStyleLoraStrength`, `#exportLoraDatasetBtn`, `#loraDatasetStatusBox`, and `refreshAvailableLoras()` (`TOTAL_IDS = 464`, `DUPS = 0`).

---

## 2. Container LoRA Capability Truth & Provenance

Package inspection inside the active `game-asset-studio` Docker container reported:
- **Installed:** `torch`, `safetensors`, `scipy`, `PIL`
- **Not installed:** `peft`, `diffusers`, `accelerate`, `bitsandbytes`, `cv2`, `skimage`
- **`GET /api/lora/capabilities`:** Accurately reports `ready_for_local_training: false` with missing dependencies `peft`, `diffusers`, `accelerate`.
- **`GET /api/loras`:** Lists `5` built-in Lightning/lightx2v `.safetensors` files present in `models/loras` (`0` custom project style LoRAs installed). Dropping an externally trained `.safetensors` style LoRA into `models/loras/` activates ComfyUI `LoraLoaderModelOnly` stacking per project immediately.

---

## 3. Visual & Browser Verification Evidence

### Palette Lock & Version History Sandbox Proof Sheet
![Slice 10B & 11B Palette Lock and History Proof](evidence/slice10b_11b/slice10b_11b_palette_lock_and_history_proof.png)

- **Top Row (`harbor_courier` Palette Lock):** Visual comparison across `0.0` (Off), `0.50` blend, `1.00` hard lock, and `1.00 + Bayer Dither` onto the project's Coastal Cel swatches with transparent cutout edges preserved.
- **Bottom Row (`lighthouse_shrine` Version Timeline in isolated sandbox):** Demonstrates sequential `v000_original` (`SHA eee4cf0d8b...`) -> `v001_refine` -> `v002_ai_inpaint` -> `v003_refine`, followed by `Undo v3->v2 exact: True` and `Restore v000 exact SHA-256: True`.

### Live Studio UI Verification (`http://127.0.0.1:8190/`, `1440x900` & `1024x800`)
![GameAssetStudio Projects Style Bible & LoRA UI at 1440x900](evidence/slice10b_11b/dashboard_slice10b_11b_1440p.png)

- **Runtime Health:** `0` console errors, `0` uncaught page errors, `0` HTTP `>=400` responses across `12` requests (`GET /api/loras` returned `200`; `POST /api/projects/coastal_cel_style_proj/lora_dataset` returned `200`).
- **Layout:** `0` horizontal overflow at both `1024x800` (`1000px` content width) and `1440x900` (`1425px` content width).
- **Interactive Controls Verified:**
  - Refine tab: `#wbUndoBtn`, `#wbRedoBtn`, `#wbVersionBadge="v0/0"`, `#wbVersionSelect="Original (unmodified)"`.
  - Projects tab (`Coastal Cel Adventure`): `#epStylePaletteLock="0.35"` (`Palette Lock Strength (35%)`), `#epStyleLoraSel` (`6` options: `None (Prompt + Ref Only)` + `5` `.safetensors`), `#epStyleLoraStrength="0.75"`, `#exportLoraDatasetBtn`, `#saveStyleGuideBtn`, and `#loraDatasetStatusBox` displaying `Exported 4 sample(s) (trigger: gas_coastal_cel_style_proj)` alongside the `Download coastal_cel_style_proj_lora_dataset.zip` link and honest training-package guidance.

---

## 4. Automated Test Suite

- **New Tests:** `tests/test_slice10b_11b_history_palette_lora.py` (multi-step undo/redo/restore across edits, branching redo truncation, `MAX_VERSIONS` pruning, `apply_palette_lock` perceptual locking + alpha invariance + Bayer dither, `compile_style_directives` category scoping & dark UI panel synthesis, `lora_trainer` capability disclosure & ZIP dataset export).
- **Updated Integration Tests:** `tests/test_mcp_and_api_integration.py` (`EXPECTED_TOOLS = 70`, plus `test_mcp_and_api_version_history_and_lora_lifecycle`).
- **Command Run After Final File Edit:** `python -m pytest -v` -> **`83 passed` (`0` failed, `0` skipped)**.
