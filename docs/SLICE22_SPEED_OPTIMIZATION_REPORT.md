# Slice 22 Report: Lossless Speed Optimizations (RTX 5070 Ti)

- **Branch:** `slice22-lossless-speed-optimizations` (base `main` @ `5ae3f12`)
- **Hardware / Stack:** Single 16 GB NVIDIA RTX 5070 Ti, Docker Compose (`game-asset-studio` ComfyUI + `game-asset-studio-ui`), ONNX Runtime CUDA + PyTorch ComfyUI
- **Scope Constraint:** Zero quality compromises — exact same model weights, samplers, schedulers, step counts, CFG, resolutions, and BiRefNet alpha matting.

---

## 1. Three Implemented Lossless Optimizations

### 1.1 Uncontested CUDA BiRefNet + Non-Overshooting BFC Arena
- **Files:** [birefnet_cutout.py](../studio_runtime/birefnet_cutout.py), [studio.py](../scripts/studio.py)
- **Root Causes Identified:**
  1. ComfyUI kept `Wan 2.2` / `Qwen` UNets pinned in the 16 GB GPU (`unload_models=False`) during host BiRefNet passes, causing PCIe VRAM thrashing.
  2. Default ORT `CUDAExecutionProvider` ran `EXHAUSTIVE` cuDNN convolution search (`0.713s` -> `0.388s` warm with `HEURISTIC`, `max_pixel_diff = 0`).
  3. Even with ComfyUI unloaded (`686 MiB` used), ORT's default `arena_extend_strategy = "kNextPowerOfTwo"` doubled the BFC arena to **`15,928 MiB`** (`68 MiB` free) after frame 0, spilling frames 1+ over PCIe (`3.59–5.49s/frame` instead of `0.33–0.47s/frame`).
- **Fixes Applied:**
  - Configured `create_session()` CUDA provider options with `cudnn_conv_algo_search="HEURISTIC"`, `do_copy_in_default_stream=True`, and `arena_extend_strategy="kSameAsRequested"`. *(Note: `BiRefNet-general-epoch_244.onnx` has a static `[1, 3, 1024, 1024]` input tensor shape, so `N > 1` batching inside `sess.run()` is invalid.)*
  - Updated `_batch_run_image_group()` (`pending_cutouts`, `clone_recovery_items`, `staged_rerolls`) and `_batch_run_animations()` to pass `unload_models=True` to `free_comfy_memory()` whenever `cutout == "birefnet"`, and between `WanHigh` and `WanLow` phases.

### 1.2 Two-Phase Conditioning Cache for `Qwen-Image-Edit-2511`
- **File:** [studio.py](../scripts/studio.py)
- **Root Cause:** Single-pass `mode="style"` and `mode="variant"` loaded `qwen_2.5_vl_7b_fp8_scaled.safetensors` alongside `qwen-image-edit-2511-Q4_K_M.gguf` (`~20.7 GB` total on a `16 GB` GPU) and re-encoded shared negative prompts on every view.
- **Fixes Applied:**
  - Added `build_encode_edit_2511_prompt()`, `build_edit_2511_from_cond_prompt()`, and `_pre_encode_unique_edit_prompts()`.
  - Updated `_batch_run_image_group()` (`two_phase_cond=True` & `can_batch_cond=True`) to upload refs once via `ref_upload_cache`, encode unique `(clip_device, uploaded_refs, text)` conditioning tensors to CPU `.pt` in Phase A while VL-7B stays warm, call `free_comfy_memory(base_url, unload_models=True)` before loading GGUF in Phase B, and include `edit_items` in Phase C.5 style-reference clone guard recovery.

### 1.3 Zero-HTTP Local Output Copy & Parallel Sheet/GIF/Board Encoding
- **Files:** [studio.py](../scripts/studio.py), [pack_spritesheet.py](../studio_runtime/pack_spritesheet.py)
- **Fixes Applied:**
  - `download_output_image()` copies local ComfyUI `"output"` artifacts directly via `shutil.copy2` from `STUDIO_ROOT / "output"` with a `rel_path.relative_to(out_root)` path-traversal guard, falling back to HTTP `/view` otherwise.
  - `pack_spritesheet.pack_animation()` writes `_sheet.png`, `_preview.gif`, and `_frames_board.png` concurrently using `ThreadPoolExecutor(max_workers=3)`.

---

## 2. Measured RTX 5070 Ti Before/After Benchmarks & Pixel Parity

### 2.1 Multi-Frame BiRefNet CUDA Latency (Standalone Diagnostic on `1024x1024` Input)

| Strategy | Frame 0..5 Latencies (s) | End VRAM Used / Free | Alpha Diff (`mean` / `max`) |
| :--- | :--- | :--- | :--- |
| `HEURISTIC` + default `kNextPowerOfTwo` | `[0.637, 4.912, 5.273, 5.492, 3.745, 3.594]` | `15,928 MiB` / `68 MiB` | baseline |
| `HEURISTIC` + `kSameAsRequested` | **`[0.568, 0.474, 0.423, 0.420, 0.374, 0.327]`** | **`14,097 MiB` / `1,899 MiB`** | **`0.000000` / `0`** (bit-exact) |

### 2.2 `Qwen-Image-Edit-2511` Q4 8-Step (512x512 -> 384px RGBA Cutout)

| Benchmark | Baseline | Slice 22 Two-Phase | Speedup | Pixel Parity (`mean` / `max` diff) |
| :--- | :--- | :--- | :--- | :--- |
| **Single-Item Cold VRAM** (`seed=77701`) | `164.467s` | **`112.569s`** (`24.418s` encode + `0.001s` unload + `88.150s` sample) | **`1.461x`** | **`0.0` / `0.0`** (`100.0%` within `<= 2`) |
| **2-View Turnaround Batch** (`dir_s` + `dir_n`) | `299.79s` | **`227.61s`** (`23.69s` encode for 3 unique prompts; clone guard recovered `dir_s` identically) | **`1.317x`** | **`0.0` / `0.0`** on both `dir_s` & `dir_n` |
| **Warm Subsequent View (`dir_n` gen only)** | `44.25s` | **`22.27s`** | **`1.99x`** | **`0.0` / `0.0`** (`cutout=1.08s`) |

### 2.3 Wan 2.2 Two-Clip Animation + CUDA BiRefNet Packing (`idle_e` + `walk_e`, 384px 17f -> 8f 256px Sheet)

| Metric | Before (`kNextPowerOfTwo`) | After (`kSameAsRequested`) | Speedup | Pixel Parity (`walk_e_sheet.png`) |
| :--- | :--- | :--- | :--- | :--- |
| **`idle_e` Pack Time (8 frames)** | `36.28s` | **`3.10s`** | **`11.70x`** | Bit-exact (`mean_abs_diff = 0.0`, `max = 0.0`) |
| **`walk_e` Pack Time (8 frames)** | `53.21s` | **`2.68s`** | **`19.85x`** | Bit-exact (`mean_abs_diff = 0.0`, `max = 0.0`) |
| **Per-Clip Pack Subtotal (`idle_e` + `walk_e`)** | `89.49s` | **`5.78s`** | **`15.48x`** | Identical `meanPeakMotionDiff` (`6.16` / `6.28`) |
| **Total `pack_s` (incl. 1x ORT init)** | `100.41s` | **`15.59s`** | **`6.44x`** | Identical `pctMovedPixelsGt15` (`18.63%` / `19.29%`) |
| **End-to-End 2-Clip Batch `wall_s`** | `241.10s` | **`152.84s`** | **`1.58x`** | Warm `walk_e` Wan gen `8.89s` (`hi=3.34s`, `lo=5.55s`) |

Visual inspection of `single.png` vs `two_phase.png`, `dir_n_style_q4_s88802_rgba_384.png`, and `walk_e_sheet.png` confirmed zero visual regressions and crisp silhouette edges.

---

## 3. Regression Tests

- Added [test_slice22_lossless_speed.py](../tests/test_slice22_lossless_speed.py) (`6 passed`):
  - `CUDAExecutionProvider` `HEURISTIC` + `do_copy_in_default_stream` + `arena_extend_strategy="kSameAsRequested"` configuration and CPU fallback
  - Two-phase `Qwen-Image-Edit-2511` graph separation (`CLIPLoader`/`TextEncodeQwenImageEditPlus` only in Phase A; `UnetLoaderGGUF`/`StudioLoadConditioningBatch` only in Phase B; `lock_layout=False`/`True`)
  - Local `download_output_image()` copy without HTTP calls, `../` traversal rejection, and `/view` HTTP fallback
  - Concurrent `pack_animation()` sheet/GIF/board/JSON completeness
  - `_batch_run_image_group()` negative-prompt deduplication (`3` Phase A encodes for `2` views) + `unload_models=True` ordering before Phase B and BiRefNet
  - `_batch_run_animations()` `unload_models=True` ordering between `WanHigh` -> `WanLow` -> CUDA BiRefNet packing
