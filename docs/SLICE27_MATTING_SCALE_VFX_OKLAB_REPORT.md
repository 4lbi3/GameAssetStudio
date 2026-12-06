# Slice 27 Report: Matte Decontamination, Premultiplied Resampling, Canonical Scale, VFX Matte Extraction & OKLab Quantization (Audit Sprint 2A)

**Branch:** `feat/slice27-matting-scale-vfx-oklab` (merged to `main`)  
**Audits Addressed:** `01` (Stills & Cutouts), `03` (Directional Character), `05` (Sprite Animation), `10` (VFX Flipbooks), `12` (Pixel Editor)

## Summary of Upgrades

### 1. Matte Decontamination, Interior Pocket Punch & Premultiplied Resampling (`studio_runtime/birefnet_cutout.py`)
- Added `estimate_matte_rgb()` to infer background matte RGB from 4px border samples (preferring low-alpha border pixels).
- Added `decontaminate_matte_rgba()` combining 3-pass zero-padded interior color propagation with closed-form background matte unmixing `((rgb - (1 - a) * bg) / a)` across semi-transparent edge halos.
- Added `punch_interior_matte_pockets()` to locate closed interior regions matching the background matte color (`binary_propagation` border exclusion + 45% area safety guard) and clear trapped background pockets (e.g. between legs/arms).
- Added `resize_premultiplied_rgba()` performing float32 `"F"` premultiplied Lanczos resampling across RGB + Alpha before unpremultiplying, eliminating dark border bleed when downscaling transparent sprites.
- Wired pocket punching, matte decontamination, premultiplied smooth scaling, `anchor="bottom-center"` alignment, and OKLab k-centroid pixel art export into `export_clean_sprite()`.

### 2. OKLab Perceptual Quantization, Native Pixel Downsampling & Sequence Palette Sharing (`studio_runtime/pixel_editor.py`, `studio_runtime/pack_spritesheet.py`)
- Implemented vectorized `srgb_to_oklab()`, `oklab_to_srgb()`, and chunked `_nearest_palette_oklab()` using exact OKLab matrices, plus `color_space="oklab"` option on `apply_dither_to_palette()` (retaining `"rgb"` default for bit-exact parity).
- Implemented `quantize_oklab_kcentroid()` with deterministic farthest-point initialization and Lloyd iterations in OKLab across single frames or full multi-frame sequences so animations share a unified crisp palette without per-frame color flicker.
- Implemented `downsample_pixel_art_native()` using per-cell k-centroid/medoid color selection instead of blurry `BOX` averaging.
- Upgraded `pack_spritesheet.pack_animation()` to apply interior pocket punch + matte decontamination on BiRefNet frames, premultiplied Lanczos scaling for smooth animations, and native k-centroid downsampling + shared sequence OKLab quantization for `pixel_art_grid > 0` animations.

### 3. Core-Body Directional Scaling (`studio_runtime/directional_character.py`)
- Updated `normalize_direction_sprite(..., normalize_core_scale=True)` to isolate core body columns (`col_h >= 0.35 * max_col_h`) so thin spears/crests do not distort torso height ratios across directions, paired with `resize_premultiplied_rgba()` for non-pixel sprites.

### 4. VFX Dual Alpha/Smoke Matte Extraction & Premultiplied Loop Seam (`studio_runtime/vfx_kit.py`)
- Updated `extract_vfx_rgba()` so `blend_mode="alpha"` extracts foreground alpha by perceptual distance from border matte RGB (`bg_noise .. hi_dist`) followed by `decontaminate_matte_rgba()` and premultiplied Lanczos scaling—allowing dark smoke plumes on `#1B1E24` mattes to retain smooth opacity instead of vanishing while keeping `blend_mode="additive"` black-screen extraction intact.
- Updated `pack_vfx_sequence_frames()` loop-seam blending to operate in premultiplied RGBA space so transparent pixels do not darken bright glow edges on the final frame.

## Verification
- **Slice 27 tests:** [tests/test_slice27_matting_scale_vfx_oklab.py](../tests/test_slice27_matting_scale_vfx_oklab.py) — `4 passed in 0.74s`.
- **Docker UI container:** `docker compose restart studio-ui` succeeded; `http://127.0.0.1:8190/api/state` returned HTTP `200`.
- **Full regression suite (`pytest -v`):** **`165 passed in 95.17s`** (`0 failed, 0 skipped`).
