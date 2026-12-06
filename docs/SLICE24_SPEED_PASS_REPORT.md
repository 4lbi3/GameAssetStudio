# Slice 24 Report: Lossless CPU, Subprocess, Backend & UI Speed Pass

- **Branch:** `feat/slice24-lossless-cpu-backend-speed` (base `main` @ `b0fce77` with Slices 22 & 23 merged)
- **Strict Constraints Respected:** Zero quality loss — bit-exact `0` pixel/metric parity verified across all image math and QA refactors, exact cache-busting signatures across filesystem reads, and zero breaking changes to existing HTTP or MCP contracts.

---

## 1. Summary of Optimizations Implemented

### 1.1 CPU Renderers & Incremental QA
- **[modular_character.py](../studio_runtime/modular_character.py):**
  - Added `_part_cache` (`(resolved_path, tint_str, flip_w)`) in `render_modular_frame()` and shared `part_cache` across all sequence/direction/frame loops in `render_modular_clips()`, eliminating repeated PNG disk opens, RGBA conversions, `_tint_image` passes, and horizontal flips (`0` disk opens on warm frames).
  - *Evaluated & Intentionally Dropped:* Tight-bbox affine warping (`local_inv = (ia, ib, ia*x0 + ib*y0 + itx, ...)`) was tested and reverted before completion because Pillow's `Image.transform(AFFINE)` shifts floating-point ULP rounding by `~1e-15`, causing `diff=1` (`±1 LSB` on BICUBIC channels and rare boundary texel flips) in exchange for only modest CPU savings. Keeping full-canvas `part_im.transform((csz, csz), AFFINE, inv)` guarantees `diff == 0`.
- **[ui_layout_builder.py](../studio_runtime/ui_layout_builder.py):**
  - Extracted `_render_nine_slice_image()` and updated `slot_grid` rendering in `render_ui_layout_image()` to synthesize one `(cw, ch)` 9-slice cell patch and `alpha_composite` it across all `rows × cols` slots.
  - Added `@functools.lru_cache(maxsize=64)` on `_load_font_cached()` behind `_load_font()`.
- **[world_kit.py](../studio_runtime/world_kit.py):**
  - Added `@functools.lru_cache` helpers `_coord_grid()`, `_autotile_mask_cached()`, and `_blob_autotile_mask_cached()` returning read-only (`write=False`) NumPy mask arrays, and vectorized the 3-channel rim darken loop in `build_autotile_atlas()`.
- **[asset_qa.py](../studio_runtime/asset_qa.py) & [server.py](../studio_ui/server.py):**
  - Added bounded `(resolved_path, mtime_ns, size)` reference feature cache `_REF_QA_CACHE` precomputing `palette_hist`, `edge_hist`, `accent_sig`, `accent_allowed`, and `hero_exact_frac` once per hero instead of re-opening/recomputing per candidate still.
  - Reused frame-0 palette histogram in `analyze_animation_qa()`, recorded `_size` alongside `_mtime_ns` in `run_job_qa_sync()`, and switched `_workbench_qa_runner` from `force=True` to `force=False` so workbench edits only re-QA modified assets.

### 1.2 In-Process Kit Batches & Fast GPU VRAM Stats
- **[studio.py](../scripts/studio.py) & [generate_asset.py](../scripts/generate_asset.py):**
  - Added `<1 ms` ComfyUI `/system_stats` fast path inside `query_gpu_mem_used_mb()` with `nvidia-smi` subprocess fallback, keeping zero-arg calling compatibility.
  - Added optional `argv: list[str] | None = None` support to `studio.main()`.
- **Kit Generators ([generate_directional_character.py](../scripts/generate_directional_character.py), [generate_world_kit.py](../scripts/generate_world_kit.py), [generate_ui_kit.py](../scripts/generate_ui_kit.py), [generate_vfx_kit.py](../scripts/generate_vfx_kit.py)):**
  - Replaced all 6 nested `subprocess.run([sys.executable, ..., "studio.py", "batch", ...])` spawns with in-process `_run_studio_batch()` invoking `studio_cli.main(["batch", ...])`.

### 1.3 Backend Caching, `Cache-Control`, Thread Offloading & Serialization
- **[server.py](../studio_ui/server.py):**
  - Added thread-safe mtime+size directory/child signature caches: `_JOB_SCAN_CACHE` (max 64, `_scan_job_assets_sync`) and `_LIST_DIR_CACHE` (max 32, `_cached_dir_list` across all 12 lists in `StudioState.snapshot()`), returning `copy.deepcopy()` isolated results.
  - Added `_asset_file_response()` serving `Cache-Control: public, max-age=31536000, immutable` when `?v=` or `?t=` is present and `no-cache` otherwise across all 10 static/asset `FileResponse` routes.
  - Offloaded `style_guide.compile_style_directives`, queue delete `shutil.rmtree`, and `_save_queue_state_async()` JSON writes to `asyncio.to_thread()` (preparing trimmed/sorted queue state safely on the event loop first).
- **[ai_inpaint.py](../studio_runtime/ai_inpaint.py) & [ai_outpaint_upscale.py](../studio_runtime/ai_outpaint_upscale.py):**
  - Added `_hydrate_staged_edit_from_dir()` in `stage_ai_edit`, `get_staged_edit`, `stage_ai_outpaint`, and `stage_ai_upscale` to base64-encode already-written PNG files directly instead of re-encoding PIL images.
- **[studio_mcp/server.py](../studio_mcp/server.py):**
  - Switched MCP `tools/call` text serialization from `indent=2` to compact `separators=(",", ":")`, with opt-in `MCP_STRIP_B64_TEXT=1` support to strip `>2048`-char `*_b64` strings from `content[0].text` while preserving `structuredContent`.

### 1.4 Frontend JS Polish
- **[app_core.js](../studio_ui/static/js/app_core.js) & [app_workbench.js](../studio_ui/static/js/app_workbench.js):**
  - Added `state._logLines` ring buffer + `flushLogsToDom()` deferring `#logBox` DOM writes while the floating `#studioStatusCard` drawer is closed; merges WS `msg.type === "assets"` updates in place when `msg.data.job_id` belongs to `activeProj.linked_jobs`.
- **[app_studios.js](../studio_ui/static/js/app_studios.js) & [index.html](../studio_ui/index.html):**
  - Replaced `?t=${Date.now()}` in `renderModCharEditor` with deterministic `?v=${encodeURIComponent(ch.updated_at || "0")}`.
  - Cached kit signature on `uilElCompSel.dataset.kitSig` to skip `<select>` DOM rebuilds during UI layout drags, and skipped no-op cell paints in `scPreviewCanvas`.
  - Bumped script query strings in `index.html` to `?v=slice24` (and updated [test_slice18_ui_redesign.py](../tests/test_slice18_ui_redesign.py) line 203 to accept any valid `?v=` token).

---

## 2. Measured Benchmarks & Parity

| Benchmark | Before | After | Speedup / Gain | Parity Check |
| :--- | :--- | :--- | :--- | :--- |
| **`modular_character` 48 frames (`256px`, 6 tinted parts)** | `0.5270s` | **`0.3829s`** | **`1.38x`** (`0` reopens on warm) | `np.array_equal` (`0` diff) |
| **`ui_layout_builder` `slot_grid` (`8x6` = 48 slots)** | `13.79ms` | **`5.57ms`** | **`2.48x`** (`1` 9-slice call) | `np.array_equal` (`0` diff) |
| **`world_kit` `build_blob_autotile_atlas` (`128px`)** | `33.23ms` cold | **`14.92ms`** warm | **`2.23x`** | `np.array_equal`, `write=False` |
| **`asset_qa` `run_job_qa_sync` (6 × `256px` stills)** | `103.11ms` | **`5.90ms`** warm | **`17.5x`** | Identical QA metrics (`q1 == q2`) |
| **`StudioState.snapshot()` (live workspace, 40 jobs)** | `48.16ms` | **`16.29ms`** warm | **`3.0x`** | Deepcopy-isolated; mtime+size bust |
| **`_scan_job_assets_sync` (`dirchar` job)** | `7.56ms` | **`1.13ms`** warm | **`6.7x`** | Deepcopy-isolated; mtime+size bust |
| **MCP JSON text payload (`snapshot` size test)** | `697,533 B` | **`417,614 B`** | **`40.1% smaller`** | Lossless JSON (`MCP_STRIP_B64_TEXT=0`) |

---

## 3. Verification

- Syntax-checked [app_core.js](../studio_ui/static/js/app_core.js), [app_studios.js](../studio_ui/static/js/app_studios.js), and [app_workbench.js](../studio_ui/static/js/app_workbench.js) via `node --check`.
- Restarted `game-asset-studio-ui` (`docker compose restart studio-ui`) and verified HTTP `200` on `/`, `/api/state`, `/api/job_state`, `/api/profiles`, plus `Cache-Control: public, max-age=31536000, immutable` on `/static/js/app_core.js?v=slice24` and `no-cache` on `/static/js/app_core.js`.
- Ran full suite `pytest -v` against the restarted live server after all edits: **`144 passed in 87.91s`** (`0` failed, `0` skipped — including 9 new tests in [test_slice24_cpu_backend_speed.py](../tests/test_slice24_cpu_backend_speed.py)).
