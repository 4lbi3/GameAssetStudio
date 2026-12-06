# Slice 23 Report: Lossless Runtime, GPU, Backend & Canvas Speed Pass

- **Branch:** `slice23-runtime-and-gpu-speed-pass` (base `main` @ `9c1e6c6` with Slice 22 merged)
- **Hardware / Stack:** Single 16 GB NVIDIA RTX 5070 Ti, Docker Compose (`game-asset-studio` ComfyUI + `game-asset-studio-ui`), ONNX Runtime CUDA + PyTorch + `aiohttp` + Vanilla Canvas UI
- **Strict Constraints Respected:** Zero quality loss — bit-exact pixel parity verified across image math, no approximate `EasyCache` added to `pbr20`, and `Qwen-Image-Edit` kept at `batch_size=1` inside 16 GB VRAM.

---

## 1. Summary of Optimizations Implemented

### 1.1 GPU, ComfyUI & ONNX Pipelines
- **Adaptive ComfyUI Polling & Zero-HTTP Local Output Reads:**
  - [studio.py](../scripts/studio.py) (`wait_for_prompt`) and [ai_inpaint.py](../studio_runtime/ai_inpaint.py) (`_wait_comfy_image`, `_wait_prompt_done`) replace fixed `1.0s` / `0.8s` polling sleeps with adaptive `0.08s -> 0.15s -> 0.35s` intervals.
  - `_wait_comfy_image` reads `type == "output"` images directly from `STUDIO_ROOT / "output"` (with `relative_to(out_root)` path-traversal check) before HTTP `/view`.
- **Combined Single-Graph Phase A Conditioning:**
  - [studio.py](../scripts/studio.py) (`_pre_encode_unique_prompts`, `_pre_encode_unique_edit_prompts`) combines all unique prompts per `clip_device` into a single ComfyUI graph (`1 × CLIPLoader`, deduplicated `LoadImage` + `FluxKontextImageScale`) fanning out to multiple `StudioSaveConditioning` outputs.
- **Single-Clip Two-Phase Wan 2.2 + Eliminated Double `WanImageToVideo` VAE Encode:**
  - `build_wan22_phase_high_prompt(..., save_pos_cond_rel, save_neg_cond_rel)` saves `["67", 0]` and `["67", 1]` once after `WanImageToVideo`/`WanFirstLastFrameToVideo`.
  - `build_wan22_phase_low_prompt(..., precomputed_pos_rel, precomputed_neg_rel)` loads those `.pt` tensors via `StudioLoadConditioningBatch` and skips re-running `LoadImage` + `WanImageToVideo` in Phase Low.
  - Extracted reusable `run_wan22_two_phase_clip()`, enabled two-phase Wan for `len(jobs) >= 1` in `_batch_run_animations()`, added `anim_upload_cache` + `compress_level=1` staging PNGs, and routed both `cmd_animate` ([studio.py](../scripts/studio.py)) and `_generate_wan22_vfx_frames` ([generate_vfx_kit.py](../scripts/generate_vfx_kit.py)) through two-phase Wan when batch nodes are available.
- **Workbench SHA-256 Conditioning Cache + Process-Cached BiRefNet Session:**
  - Added `get_cached_session()` and `release_cached_session()` in [birefnet_cutout.py](../studio_runtime/birefnet_cutout.py), plus in-place float32 normalization (`_INV_255_STD`, `_MEAN_DIV_STD`).
  - Added `build_qwen_inpaint_encode_graph`, `build_qwen_inpaint_from_cond_graph`, `_ensure_edit_cond_cached` in [ai_inpaint.py](../studio_runtime/ai_inpaint.py) and `build_qwen_upscale_from_cond_graph` in [ai_outpaint_upscale.py](../studio_runtime/ai_outpaint_upscale.py) for masked inpaint, AI outpaint, and AI upscale (keyed by SHA-256 of matte + prompts + device, releasing cached BiRefNet before ComfyUI diffusion and unloading ComfyUI before BiRefNet).
  - Vectorized `make_checkerboard()` and cached decoded RGB frames across `_trim_static_raw_frames`, `_peak_diff_vs_start`, and matting in [pack_spritesheet.py](../studio_runtime/pack_spritesheet.py).

### 1.2 Backend Server & MCP Latency
- **[server.py](../studio_ui/server.py):**
  - `telemetry_loop()` backs off to `5.0s` when idle (`0` WS clients and no active job) instead of spawning `nvidia-smi` every `1.5s`, falls back to ComfyUI `/system_stats` VRAM, and caches `_check_models_status()` on a `30.0s` TTL via `asyncio.to_thread`.
  - `_list_jobs_sync()` uses `os.scandir`, sorts by `mtime` descending, and slices `[:40]` **before** parsing `batch_summary.json`.
  - Added lightweight `GET /api/job_state` (O(1) in-memory) and `GET /api/profiles`; served cached `preview.png` directly in `api_preview_ui_layout` for default queries (`w`/`h`/`grid`/`anchors` omitted); trimmed redundant asset rescan triggers in `_update_stage_from_line`.
- **[studio_mcp/server.py](../studio_mcp/server.py):**
  - Routed `get_job_status` -> `/api/job_state` and `list_profiles` -> `/api/profiles`; replaced per-request `urlopen` with persistent thread-local `http.client.HTTPConnection` keep-alive + auto-reconnect retry.

### 1.3 Vectorized Image Math, Lossless Compression & Frontend Canvas
- **[pixel_editor.py](../studio_runtime/pixel_editor.py):** Replaced Python DFS stack in `flood_fill_rgba` with 4-connected `scipy.ndimage.label`; chunked `_nearest_palette_rgb` at `65536` rows; replaced inner NumPy per-pixel allocations in `floyd_steinberg` with flat-list scalar arithmetic + empty-row skipping.
- **[style_guide.py](../studio_runtime/style_guide.py):** Chunked `apply_palette_lock` distance calculations at `65536` rows.
- **[refinement.py](../studio_runtime/refinement.py):** Sliced `[y0:y1, x0:x1]` bounding boxes per stroke in `_apply_erase_strokes`, replaced `k` repeated `MinFilter(3)` calls with single `MinFilter(2 * k + 1)`, and passed `compress_level=1` to `_encode_png_b64`.
- **[material_maps.py](../studio_runtime/material_maps.py):** Reused `filled_luma` as `luma_src` when `not is_tile`, removing duplicate full-image EDT computation.
- **`ZIP_STORED` Media Archives:** Added `zip_compression_for()` in [export_formats.py](../studio_runtime/export_formats.py) so `.png`/`.gif`/`.webp`/`.jpg`/`.mp4`/`.webm`/`.ogg` entries use `ZIP_STORED` across all 11 exporter/snapshot/server ZIP writers while keeping `ZIP_DEFLATED` for JSON/text/engine metadata.
- **Frontend JS ([app_workbench.js](../studio_ui/static/js/app_workbench.js), [app_core.js](../studio_ui/static/js/app_core.js), [app_studios.js](../studio_ui/static/js/app_studios.js)):** Reused `state.wbMat.offCanvas`, added rAF throttling on light drag & UI layout drags, paused background rAF loops (`wbLightOrbitChk`, `ensureVfxLoop`, `ensureDirPlayerLoop`) when paused/off-view/`document.hidden`, debounced `#searchInput` (`120ms`), deferred hidden Library kit rebuilds (`_libraryDirty`), and parallelized initial WS fetches via `Promise.all`.

---

## 2. Measured Benchmarks & Honest Findings

| Benchmark | Before | After | Speedup | Parity Verification |
| :--- | :--- | :--- | :--- | :--- |
| **`flood_fill_rgba` (`512x512`, `tol=10`)** | `0.5183s` | **`0.0212s`** | **`24.4x`** | `np.array_equal` bit-exact (`0` diff) |
| **`floyd_steinberg` (`512x512`, 5 colors)** | `3.704s` | **`0.444s`** | **`8.3x`** | `np.array_equal` bit-exact (`0` diff) |
| **Single-Clip Two-Phase Wan (`walk_e`, 384px 17f->8f)** | Single-pass (~32.9 GB combined graph in VRAM) | **`two_phase=True`** (`18.29s` enc, `53.54s` hi, `55.11s` lo, **`3.15s` pack**, Phase Low skips `WanImageToVideo`) | Executed cleanly within 16 GB VRAM | `mean_peak_diff=6.85`, `moved>15=20.7%` |
| **Combined Phase A Edit Encode (3 prompts, cold VL-7B)** | `23.69s` (Slice 22, 3 submits) | `26.0s` (1 combined submit) | Comparable (dominated by cold VL-7B load) | Identical `.pt` outputs |
| **BiRefNet `.opt.onnx` Graph Cache (RTX 5070 Ti Docker)** | **`6.699s`** raw load | `23.413s` miss / `21.975s` hit | **Removed** (`3.28x` slower over bind-mount) | `alpha_max_diff = 0`; kept raw load + `get_cached_session()` (`0.0s` hit) |

*Note on `.opt.onnx`:* Live benchmark `task-8900` proved that ORT `.opt.onnx` serialization/reload over Docker bind-mounted storage took `21.975s–23.413s` vs `6.699s` for raw `.onnx` loading. Following our measure-not-guess policy, `.opt.onnx` disk serialization was reverted and `*.opt.onnx` removed from `models/birefnet/`, while process-level `get_cached_session()` / `release_cached_session()` remains enabled for instant `0.00s` reuse across interactive inpaint/outpaint edits (`alpha_max_diff = 0`).

---

## 3. Verification

- Added [test_slice23_runtime_speed.py](../tests/test_slice23_runtime_speed.py) and updated multi-output Phase A mocks in [test_slice22_lossless_speed.py](../tests/test_slice22_lossless_speed.py).
- Verified live container restart on `game-asset-studio-ui` (`/api/state`, `/api/job_state`, `/api/profiles` all HTTP `200`).
- Ran full suite `pytest -v` cleanly after all final edits.
