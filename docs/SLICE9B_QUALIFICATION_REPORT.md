# GameAssetStudio — Slice 9B Qualification Report (`slice9b-character-animation-quality`)

**Status:** Qualified (`64/64` pytest tests passing, Slice 9 `1a172fb` fast-forward merged into `main`, 3-Archetype RTX 5090 GPU proof across Humanoid / Quadruped / Flying, `attack`/`hurt`/`jump`/`walk`/`idle` animations verified, Godot 4.7.2 runtime verified across all 3 packs with `0` errors)  
**Branch:** `slice9b-character-animation-quality` (built on `main` @ `1a172fb`)  
**Repository:** `JaySpiffy/GameAssetStudio` (private; awaiting review before merge to `main`)

---

## 1. Quality & QA Upgrades Implemented

1. **Decisive Turnaround Camera Geometry (`studio_runtime/directional_character.py`, `studio_ui/index.html`):**
   - Upgraded `_DIR_DESCRIPTIONS` with explicit viewing angles (`0°` straight symmetrical front for `S`, `45°` three-quarter for `SE`/`SW`, `90°` strict lateral side profile for `E`/`W`, `135°` rear three-quarter for `NE`/`NW`, `180°` full rear for `N`).
   - Updated `#dirHeroFacingSel` in `studio_ui/index.html` so `South-East (3/4 Front-Right, Recommended)` is the default when starting from 3/4 hero sprites.
2. **Word-Boundary Body Archetype Detection (`infer_body_archetype`):**
   - Infers `"humanoid"`, `"quadruped"`, or `"flying"` using word-boundary regex (`\b...\b`) across `species_archetype`, `display_name`, and `anatomy_traits` (catching and fixing an earlier substring collision where `"wing"` inside `"glowing"` triggered `"flying"` on `Moss Knight`).
   - Drives archetype-specific Wan 2.2 action templates in `scripts/generate_directional_character.py` (`walk`, `attack`, `hurt`, `jump`, `idle`) and extends Wan generation to `25` frames (`idle` `17`, `targetFrames=8`, `cols=4`).
3. **Stage-A Angle-Collapse Auto-Reroll + Stricter Multi-Signal QA (`measure_direction_pair_similarity`, `run_directional_character_qa`):**
   - Checks consecutive non-mirrored adjacent direction pairs for collapsed silhouettes (`mask_iou > 0.84` and `rgb_mad < 24.0`); automatically triggers one strict-camera reroll pass in `generate_directional_character.py` if any generated pair collapses.
   - Scores `weak_action_motion` (`mean_fg_rgb_delta < 8.0` & `silhouette_change < 0.04` on active clips), `lower_body_delta`, `excessive_baseline_jitter` on grounded `walk`/`idle` clips (exempting `jump` and `"flying"` archetypes), and `direction_scale_mismatch`.

---

## 2. Live RTX 5090 3-Archetype + All-Actions Proof

Executed sequentially on the RTX 5090 via `/api/directional_characters/generate` (`creature_rpg`, `fast8` Stage A Qwen-Image-Edit + `gpu_wan` Stage B Two-Phase Wan 2.2 14B, `256px`, `12` FPS, `autoMirror=True`):

| Archetype & Kit ID | Dirs / Clips | Stage A Turnaround (s) | Stage B Wan 2.2 (s) | Total Wall (s) | QA Score / Grade | Min Adjacent Angle MAD (Max IoU) | Color Drift / Scale Spread |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Humanoid (`moss_knight_8dir_v2`)**<br>`walk`, `attack`, `hurt`, `jump` (`heroFacing="se"`) | `8` dirs / `32` clips (`4` Qwen + hero + `3` mirror; `20` Wan + `12` mirror) | `323.79` | `818.88` | `1145.65` | **100 (`A`)**<br>`0` flags | **`26.89`** (`0.8708` `s-se`; `39.57` `se-e`) *(vs `15.6` / `0.9371` in Slice 9)* | `6.24` / `1.0` |
| **Quadruped (`iron_boar_4dir`)**<br>`walk`, `attack` (`reuseHeroForDir=False`) | `4` dirs / `8` clips (`3` Qwen `s,e,n` + `1` mirror `w`; `6` Wan + `2` mirror) | `275.51` | `396.16` | `672.51` | **80 (`B`)**<br>`direction_scale_mismatch` | **`44.51`** (`0.4635`) | `10.72` / `1.307` (`153px` vs `200px`) |
| **Flying (`storm_owl_4dir`)**<br>`idle`, `attack` (`reuseHeroForDir=False`) | `4` dirs / `8` clips (`3` Qwen `s,e,n` + `1` mirror `w`; `6` Wan + `2` mirror) | `280.23` | `375.82` | `656.86` | **100 (`A`)**<br>`0` flags | **`57.05`** (`0.4833`) | `14.74` / `1.163` |

### Key Sampled Action Motion Metrics (`clip_metrics`)
- `moss_knight_8dir_v2` `walk_e`: `mean_fg_rgb_delta = 50.51`, `silhouette_change = 0.3055`, `lower_body_delta = 38.12`, `baseline_jitter_px = 6`
- `moss_knight_8dir_v2` `attack_e`: `mean_fg_rgb_delta = 55.32`, `silhouette_change = 0.363`, `lower_body_delta = 29.18`, `baseline_jitter_px = 7`
- `moss_knight_8dir_v2` `hurt_e`: `mean_fg_rgb_delta = 42.43`, `silhouette_change = 0.226`, `lower_body_delta = 20.25`, `baseline_jitter_px = 3`
- `moss_knight_8dir_v2` `jump_e`: `mean_fg_rgb_delta = 55.93`, `silhouette_change = 0.3944`, `lower_body_delta = 22.09`, `baseline_jitter_px = 24`
- `iron_boar_4dir` `walk_e`: `mean_fg_rgb_delta = 34.55`, `silhouette_change = 0.2506`, `lower_body_delta = 46.7`, `baseline_jitter_px = 1`
- `iron_boar_4dir` `attack_e`: `mean_fg_rgb_delta = 33.02`, `silhouette_change = 0.2175`, `lower_body_delta = 30.99`, `baseline_jitter_px = 2`
- `storm_owl_4dir` `idle_e` (hover): `mean_fg_rgb_delta = 73.08`, `silhouette_change = 0.586`, `baseline_jitter_px = 25`
- `storm_owl_4dir` `attack_e` (dive): `mean_fg_rgb_delta = 69.35`, `silhouette_change = 0.561`, `baseline_jitter_px = 19`

---

## 3. Manual Artistic Defect Audit (Honest Visual Findings Beyond Numeric QA)

Even where numeric QA scored `100/100 (A)`, direct visual inspection of all generated turnarounds, contact strips, animated GIFs, and `64px`/`128px` terrain composites surfaced the following real defects and limitations:

| Kit / Clip | Numeric QA | Visual Defect / Limitation Observed by Inspection | Recommended Follow-Up |
| :--- | :---: | :--- | :--- |
| `moss_knight_8dir_v2` (`dir_e` / `dir_w`) | `100 (A)` | A small glowing 2–3px stray orb artifact appears at the top crown behind the horn base on `E` (and mirrored `W`). | Direct **Slice 10 AI Brush / Mask Inpainting** or Refine eraser candidate. |
| `moss_knight_8dir_v2` (`hurt_e`) | `100 (A)` | Torso stagger backward lean is milder than `attack_e` lunge and `jump_e` leap. | Stronger hit-recoil keyframe conditioning or manual frame curve tweak. |
| `iron_boar_4dir` (`e`/`w` vs `s`/`n`) | `80 (B)` | **Square max-edge normalization distortion:** fitting `max(w, h)` to `200px` leaves wide lateral quadruped silhouettes (`E`/`W`) shorter (`bbox_h = 153px`) than front/rear views (`S`/`N`, `bbox_h = 200px`), honestly triggering `direction_scale_mismatch`. | Add aspect/ground-height normalization option (`normalize_mode="height"`) for quadrupeds in a follow-up. |
| `iron_boar_4dir` (`attack_e`) | `80 (B)` | Head-gore tilt and foreleg raise are readable, but forward charge travel distance is conservative. | Use explicit 2-keyframe `flf2v` end-pose or stronger motion strength for charge attacks. |
| `moss_knight_8dir_v2` at `64×64` over `mossy_ruins_world` | N/A | At `128px`, all three archetypes read cleanly. At `64px`, `Storm Owl` & `Iron Boar` magma markings pop cleanly, whereas dark forest-green `Moss Knight` armor loses edge separation against mossy green terrain tiles without a rim/outline pass. | Add optional 1px rim-light / outline pass at `64px` export or in Refine Workbench. |
| All `auto_mirror=True` packs | Pass | Symmetric mirroring flips held spear/shield (`E <-> W`) horizontally as expected. | Pass `autoMirror=false` when strict left/right handedness is required (~2× GPU time). |

---

## 4. Verification Summary

- **Automated Pytest (`python -m pytest -v`):** **`64 passed`**, `0` failed, `0` skipped (adds `test_infer_body_archetype_humanoid_quadruped_flying` and `test_qa_flags_adjacent_angle_collapse_weak_motion_and_baseline_jitter` in `tests/test_slice9_directional_character.py`).
- **Static HTML ID Uniqueness:** `TOTAL_IDS=415 DUPS=0 []` in `studio_ui/index.html`.
- **Godot Engine v4.7.2 Headless Runtime (`Godot_v4.7.2-stable_mono_win64_console.exe`):**
  - Human-approved & exported all 3 packs (`20261122_230714_moss_knight_8dir_v2_godot4_directional` `32` clips / `78` files, `20261122_230718_iron_boar_4dir_godot4_directional` `8` clips / `26` files, `20261122_230719_storm_owl_4dir_godot4_directional` `8` clips / `26` files).
  - `GODOT_IMPORT_RC = 0` (`STDERR_LEN = 0`), `GODOT_RUN_RC = 0` (`STDERR = ''`), outputting `GODOT_9B_ALL_THREE_OK moss_knight_8dir_v2:32,iron_boar_4dir:8,storm_owl_4dir:8` after stepping every direction vector and triggering `attack`/`hurt`/`jump`/`idle`.

---

## 5. Visual Evidence & Animated Motion Previews

- **3-Archetype Turnaround Sheet:** [`docs/evidence/slice9b/slice9b_three_archetypes_turnaround.png`](evidence/slice9b/slice9b_three_archetypes_turnaround.png)
- **Wan 2.2 Multi-Action & Multi-Archetype Motion Sheet:** [`docs/evidence/slice9b/slice9b_actions_contact_sheet.png`](evidence/slice9b/slice9b_actions_contact_sheet.png)
- **Gameplay-Scale Readability (`256px` / `128px` / `64px`):** [`docs/evidence/slice9b/slice9b_gameplay_scale_64_128.png`](evidence/slice9b/slice9b_gameplay_scale_64_128.png)
- **Inspectable Animated GIFs:**
  - [`moss_knight_walk_e.gif`](evidence/slice9b/moss_knight_walk_e.gif) · [`moss_knight_attack_e.gif`](evidence/slice9b/moss_knight_attack_e.gif) · [`moss_knight_hurt_e.gif`](evidence/slice9b/moss_knight_hurt_e.gif) · [`moss_knight_jump_e.gif`](evidence/slice9b/moss_knight_jump_e.gif)
  - [`iron_boar_walk_e.gif`](evidence/slice9b/iron_boar_walk_e.gif) · [`storm_owl_idle_e.gif`](evidence/slice9b/storm_owl_idle_e.gif)
