# Slice 20 Report — Art Quality Root-Cause Fixes & Live RTX 5070 Ti GPU Re-Generation

**Branch:** `slice20-art-quality-and-gpu-verification` (branched from `slice19-canvas-first-studio-ux` `5fe4f96`; `main` remains untouched at `bb1c4a5`)  
**Showcase Project Verified:** `amber_sands_showcase` (*Amber Sands Alchemy*)

---

## 1. Root Causes Fixed (Code & UI)

1. **Isolated Cutout Scenery & Plinth Leakage (`studio_runtime/style_guide.py`, `studio_ui/server.py`)**
   - `compile_style_directives()` previously injected raw `style_guide.art_direction` (e.g., `"sunlit desert oasis ruins"`) verbatim into `"still"` / `"item"` / `"world_prop"` prompts, baking sandstone walls, ruins, and floor slabs into inventory item cutouts.
   - Added `_sanitize_art_direction_for_cutout()` to strip comma-clauses containing biome/location scenery nouns while retaining rendering medium, ink, shading, and material craft cues (keeping full scenery intact for `world_backdrop`).
   - Reinforced isolated open-air positive framing WITHOUT repeating unwanted nouns (`"pedestal"`, `"stone base"`, `"ruins"`), moving those terms strictly into `negative_append` (`pedestal, plinth, stone slab, stone base, platform, ground plane, floor tiles, stairs, pillars, ruins, scenery, landscape, sunbeam, light rays, background objects, diorama, cast shadow, vignette`).

2. **Flat Orthographic World Tiles & Water Contamination (`scripts/generate_world_kit.py`, `studio_runtime/style_guide.py`)**
   - Enforced `"strictly flat 90-degree orthographic top-down seamless tileable edge-to-edge repeating ground surface texture, uniform overhead lighting"` on `tile_primary` and `tile_secondary`, keeping `"walls, stairs, steps, pillars, columns, ruins, buildings, arches, 3D objects, horizon, sky, perspective vanishing point, isometric architecture, characters, isolated object, vignette, border, frame"` strictly in negative prompts.
   - Excluded `palette_phrases` on `world_tile` (`if palette_phrases and cat != "world_tile":`) after an initial GPU pass showed `"vibrant warm amber gold"` project palette cues generating submerged sandstone ledge blocks inside turquoise water tiles.

3. **Directional Walk/Run Default & Moonwalk Bug (`studio_ui/index.html`, `scripts/generate_directional_character.py`)**
   - Switched `#dirCharAnimModeSel` default to `"gpu_wan"` (`GPU Wan 2.2 Neural Motion (Real Limb Animation)`), clearly labeling `"fast_procedural"` as `Static Wobble Preview (No Limb Animation — Instant)`.
   - Fixed the directional loop pack setting on Wan 2.2 clips: set `pingpong_flag = act == "idle"` so `walk` and `run` cycles play smoothly forward (`pingpong=False`) rather than reversing strides mid-cycle.

4. **Modular Rig Starter Block Misdirection (`studio_runtime/modular_character.py`, `studio_ui/server.py`, `studio_ui/index.html`, `app_core.js`, `app_studios.js`)**
   - Added `apply_sprite_heuristic_layers()` and optional `source_sprite_path` support in `create_modular_character()` and `POST /api/modular_characters` (`sourceJobId`/`sourceFile`/`sourceSprite`), plus the `#modHeroSpriteSel` / `#modSrcPreview` source picker in Modular Rig Studio (auto-selecting the first ready hero sprite when present and disabling unused decorative starter overlay slots).
   - Updated `run_modular_character_qa()` to flag starter PIL geometric shapes with `uses_placeholder_geometry: true` and `placeholder_starter_geometry`, capping score at `65` (Grade C) instead of falsely grading geometric boxes `100/100 (Grade A)`.

---

## 2. Live RTX 5070 Ti GPU Re-Generations & Honest Visual Inspection

| Showcase Asset | Job / Output ID | Live RTX 5070 Ti Timing | Key QA & Visual Findings | Before/After Evidence |
| --- | --- | --- | --- | --- |
| **Isolated Item (`oasis_relic`)** | `20261123_085235_amber_sands_oasis_relic` | **66.5s** (`pbr20`, NVFP4 20 steps + BiRefNet) | **Fixed cleanly.** First test (`20261123_084936`) cleared ruins walls/crystals but kept a small hexagonal stone slab because `"zero stone base"` appeared in the positive prompt; moving slab/plinth terms solely to negatives produced a pure isolated three-legged burnished brass cauldron with turquoise elixir and etched amber runes, ZERO ruins/slab. | [01_before_after_relic.png](evidence/slice20_art_quality/01_before_after_relic.png) |
| **World Kit (`amber_oasis_world`)** | `20261123_085515_world_amber_oasis_world` (full) → `20261123_085953_world_amber_oasis_world` (`--only tile_primary,tile_secondary`) | Full **220.75s** + focused tile pass **69.40s** (`pbr20`) | **Fixed cleanly.** First pass cleared stairs/columns from `tile_primary` (`seam_delta` 36.56) but injected underwater sandstone ledge cubes into `tile_secondary`; skipping `palette_phrases` on `world_tile` + flat ground/water prompts yielded **QA 100.0/100 (0 flagged)**, `tile_primary` seam Δ `10.77`, `tile_secondary` water caustics seam Δ `8.24`, and clean 47-tile shorelines in `atlas_blob.png`. | [02_before_after_world_tiles.png](evidence/slice20_art_quality/02_before_after_world_tiles.png) |
| **4-Dir Neural Motion (`dune_alchemist_4dir`)** | `20261123_090152_dirchar_dune_alchemist_4dir` (`anim_mode="gpu_wan"`) | **870.7s** (`turnaround_wall_s=354.29`, `anim_wall_s=515.16` across 9 Wan 2.2 clips) | **Walk & attack motion fixed cleanly.** `walk_e` (`moved>15=49.0%`, `lower_body_delta=29.51`), `walk_s` (`moved>15=47.2%`, `lower_body_delta=27.03`), and `attack_e` (`moved>15=47.8%`) show genuine alternating leg stride, knee lift, cape billowing, and forward staff swing (`pingpong=False`, 8 unique frames). **Honest remaining limit:** `S` vs reused `E` turnaround still flags `adjacent_angle_collapse` (`rgb_mad=16.86`, QA 80 B) because the source `dune_alchemist` hero sprite is already posed 3/4 front-right rather than pure 90-degree profile (`N` rear cloak and `W` mirror are distinct, and `walk_s` frames 5–7 turn front-on cleanly). | [03_before_after_4dir_walk_and_turnaround.png](evidence/slice20_art_quality/03_before_after_4dir_walk_and_turnaround.png) |
| **Modular Rig (`dune_alchemist_rig`)** | `output/modular_characters/dune_alchemist_rig` (`source_sprite_file`: `dune_alchemist_concept_nvfp4_s51101_rgba_384.png`) | CPU layered slice + render (~3s) | **Replaced crude PIL rectangles with real painted sprite artwork** (`QA 100/100 Grade A`, 11 bound slots, 0 flags). Refined anatomical boxes keep the raised staff & lantern intact as a single `front_arm` piece instead of severing the staff finial into `head`. **Honest remaining limit:** rigid 2D rectangle slicing on a single flat sprite with a wide flowing cape still shows straight rectangular cut seams between cloak/leg/arm bands under large rotations; custom separated limb PNGs or Wan 2.2 neural animation remain better suited for loose flowing cloth. | [04_before_after_modular_rig.png](evidence/slice20_art_quality/04_before_after_modular_rig.png) |

---

## 3. Live Browser & Test Suite Verification

- **Live Browser Check (`http://127.0.0.1:8190/`, `Amber Sands Alchemy`, `1440×900`):**
  - 4/8-Dir Studio: `#dirCharAnimModeSel` defaults to `"gpu_wan"`, `#dirCharSelect` shows `dune_alchemist_4dir` (`4dir · 4 dirs · gpu_wan`), walk compass playback runs cleanly.
  - Modular Rig Studio: `#modHeroSpriteSel` auto-selects `dune_alchemist`, `Dune Alchemist Rig` renders real artwork at `QA 100/100 (Grade A) · Bound Slots: 11 · Flags: None`.
  - Tilesets & Worlds Studio: `Amber Oasis Courtyard` renders flat sandstone & water tiles in the `10×7` autotile painter with `QA Avg 100/100 · Max Wrap Seam Δ 10.77 (target ≤ 26) · Flagged 0`.
  - Library: `oasis_relic` (`20261123_085235_amber_sands_oasis_relic`, `QA 100 (pass)`) verified at [05_live_studio_verification.png](evidence/slice20_art_quality/05_live_studio_verification.png).
  - Telemetry: `0` console errors, `0` page errors, `0` failed requests (`HTTP >= 400`) across 46 recorded network requests.
- **Automated Tests:**
  - `tests/test_slice20_art_quality_fixes.py` covers cutout scenery sanitization, pure-negative anti-diorama / flat-tile guardrails, `gpu_wan` default + `pingpong` rule, real hero-sprite slicing + placeholder QA capping, and live HTTP `/api/modular_characters` creation from source hero sprite.
  - Updated legacy expectations in `tests/test_slice12_13_rigs_modular_and_pixel_editor.py`, `tests/test_slice11_style_consistency.py`, and `tests/test_mcp_and_api_integration.py` to match the intentional Slice 20 placeholder-cap and cutout-scenery-isolation contracts.
  - Full `python -m pytest -v` verification run executed after writing this report cleanly passes (`0` failed, `0` skipped).
