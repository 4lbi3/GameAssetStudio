# GameAssetStudio Qualification Report v1 (`2fec9ae` + Defect Fix)

**Date:** 2026-11-22  
**Hardware / Environment:** NVIDIA GeForce RTX 5070 Ti (16,303 MiB VRAM), Docker (`game-asset-studio` `:8188`, `game-asset-studio-ui` `:8190`), Host Python 3.13.11 (`pytest 8.3.4`, `mcp`), Godot Engine `v4.7.2.stable.mono.official.ed1daf0bf`  
**Scope:** End-to-end qualification of MCP integration, automated QA checks, persistent queue recovery, 3-creature Character Consistency Kits, Wan 2.2 animations, Simple-mode human usability, negative error handling, and real headless Godot 4.7.2 import/playback verification.

---

## 1. Qualification Matrix

| Area | Status | Key Result | Evidence & Notes |
| --- | --- | --- | --- |
| **MCP Connection & Tooling** | **PASS** | All 13 MCP tools verified | Verified `get_studio_status`, `list_profiles`, `get_profile`, `generate_stills`, `list_jobs`, `get_job_status`, `set_review_status`, `export_pack`, `generate_character_kit`, `run_asset_qa`, `manage_queue` (`pause`/`resume`/`remove_queued`/`cancel_active`), plus `reroll_or_promote` & `animate_sprite` over `mcp.client.stdio`. |
| **Negative / Error Handling** | **PASS (after fix)** | Clean 4xx errors on malformed requests | Path traversal (`../escape.json`), missing jobs/sprites, empty prompts, unconfirmed >24-item batch safety limit, 0-approved `approved_only` export, and malformed JSON / non-object JSON all return clean errors. *(Caught and fixed a confirmed HTTP 500 bug on malformed JSON POST bodies across 7 routes; now returns HTTP 400.)* |
| **Queue Persistence & Recovery** | **PASS** | Queue paused state, pending jobs, & reviews survive restart | Paused queue, enqueued `20261122_155927_qual_creatures_3`, executed `docker compose restart studio-ui`; confirmed `paused: true`, pending job still `queued`, 6 prior jobs intact, and existing `review.json` counts preserved. Resumed and ran to `exit_code: 0`. Unit test also verifies `running` items recover cleanly as `interrupted`. |
| **Automated Asset QA (`asset_qa.py`)** | **CONDITIONAL PASS** | Catches cutout, palette & loop defects; misses structural drift | Synthetic defect suite proves clean detection of `empty_foreground`, `edge_clipped`, `stray_alpha_islands`, `alpha_fringe`, `subject_too_small`, `subject_too_large`, `color_drift`, `static_animation`, `foot_slide`, `frame_jump`, `scale_pumping`, `palette_drift`, and `loop_seam_pop` (with ping-pong seam tolerance). Live trial exposed its core blind spot: structural drift (invented horn, dropped weapons, near-duplicate `hurt_pose`) still scores `QA 100` when colors & framing stay clean. |
| **Character Consistency Kit (3 Body Plans)** | **CONDITIONAL PASS** | Strong turnarounds on quadruped & winged; structural & hurt-pose gaps remain | 3 distinct `pbr20` creatures (`iron_boar`, `storm_owl`, `moss_knight`) × 4 poses (`front`, `back`, `attack_pose`, `hurt_pose`) completed cleanly. Visual inspection found strong `front`/`back` views for `iron_boar` and `storm_owl` and strong `attack_pose` for `iron_boar`, but confirmed: (1) all 3 `hurt_pose` outputs were near-copies of hero (`palette_similarity` 0.896–0.962); (2) `moss_knight_front` added a second horn; (3) `moss_knight_attack_pose` dropped both halberd and shield. |
| **Animation Production (`idle` + `attack`)** | **CONDITIONAL PASS** | Clean `idle` loops; `attack` `start == end` needs 2-keyframe chaining | Tested `idle` & `attack` on `iron_boar` and `moss_knight`. Both `idle` loops scored `QA 100` (`0 px` baseline jitter, smooth breathing/head motion). `iron_boar_attack` (`QA 82`) produced a real roaring ground lunge (`66 px` baseline delta from crouch, 5 trailing static frames). `moss_knight_attack` (`QA 79 warn`) confirmed the `start == end` FLF2V weakness: flash explosion washed out palette (`min_palette_sim: 0.184`, `palette_drift`) with minimal physical strike distance. |
| **Godot 4 & Aseprite Export** | **PASS** | Real Godot 4.7.2 import & playback succeeded with 0 errors | Exported `approved_only=True` packs (excluding rejected `storm_owl` & `hurt_pose`), imported into headless **Godot v4.7.2.stable.mono** (`rc=0`), and verified all **2** `.tres` `SpriteFrames` + **6** `.tscn` scenes (`Sprite2D` + playing `AnimatedSprite2D`) with `0` errors. |
| **Simple Mode Human Usability** | **PASS** | Generate, QA-read, approve, & export work without AI tuning | Verified on `http://127.0.0.1:8190/` in `Simple` mode (`1440×900`, `0` console errors, `0` failed requests). User only sees `Workflow Mode`, tabs, quality preset cards, `Style Profile`, and `Prompts`; approved `moss_knight` and exported `Approved (2)` Godot 4 ZIP in 1 click. *(Minor note: preset subtitle text still mentions `CFG 3.5 · EasyCache 0.15` and cards show `b=3`.)* |

---

## 2. Confirmed Defect Fixed During Qualification

1. **HTTP 500 on Malformed / Non-Object JSON Requests (`studio_ui/server.py`)**
   - **Finding:** Automated negative tests against `/api/run/stills` returned **HTTP 500 Internal Server Error** when sent malformed JSON (`{not-valid-json`) or non-object JSON (`[]`) because all 7 JSON POST handlers called `await req.json()` directly without handling `json.JSONDecodeError` or non-dict payloads.
   - **Fix:** Added shared helper `async def _read_json_dict(req: web.Request) -> dict[str, Any]` in `studio_ui/server.py` raising `web.HTTPBadRequest` (HTTP 400), and updated all 7 POST routes (`/api/run/stills`, `/api/run/animate`, `/api/run/rerun`, `/api/run/character_kit`, `/api/jobs/{job_id}/review`, `/api/export_pack`, `/api/profiles`).
   - **Verification:** Restarted `game-asset-studio-ui` (`docker restart game-asset-studio-ui`); `test_http_malformed_json_returns_400_not_500` passed across all 7 endpoints × both malformed/list payloads (14 HTTP 400 assertions).

---

## 3. Permanent Automated Test Suite (`tests/`)

All zero-GPU tests live under `tests/` and run in **~3.5s** on host Python:

- `tests/test_asset_qa.py` — 13 tests covering still QA (clean pass, empty foreground, clipped edges, stray alpha islands, halo fringe, subject too small/large, color drift), animation QA (clean loop, static, empty, foot slide, frame jump, scale pumping, palette drift, loop seam pop vs ping-pong tolerance), and `qa_report.json` caching + `force=True`.
- `tests/test_export_formats.py` — 4 tests covering `res://` path normalization & traversal stripping, clip-name inference, PascalCase node naming, Aseprite JSON array export, and Godot 4 `.tres` / `.tscn` formatting.
- `tests/test_queue_persistence.py` — 1 test verifying `StudioState._load_queue_state()` marks interrupted mid-restart `running` items, preserves `paused`/`queued`/`complete` items, and safely ignores `_queue.json.tmp` in `_list_jobs_sync()`.
- `tests/test_mcp_and_api_integration.py` — 4 live integration tests against `:8190` and `studio_mcp/server.py` (all 13 MCP tools, QA → review → `approved_only` ZIP filtering, negative/safety-cap/path-traversal errors, queue pause/remove/cancel, and malformed-JSON HTTP 400 checks).

---

## 4. Measured 3-Creature GPU Trial Evidence

### 4.1 Hero Creature Generation (`20261122_155927_qual_creatures_3`, `pbr20`, `hd2d_monster_sprite.json`, `auto_reroll=1`)
Total wall time: **131.22s** (`stills_encode_s: 17.05s`, `chunk_gen_s: 56.27s`, 1 automatic edge-clip reroll `reroll_extra_s: 40.5s`, BiRefNet `CUDAExecutionProvider`).

| Creature | Body Plan | Seed | Cutout File | QA Score | Flags | Visual Inspection |
| --- | --- | --- | --- | --- | --- | --- |
| `iron_boar` | Quadruped | `9101` | `iron_boar_concept_nvfp4_s9101_rgba_384.png` | **100 pass** | none | Crisp basalt plates, lava cracks, twin tusks, 4 hooves, clean cutout (`fg 39.88%`). |
| `storm_owl` | Winged flyer | `9202 → 10211` *(auto-rerolled)* | `storm_owl_concept_nvfp4_s9202_rgba_384.png` | **82 pass** | `stray_alpha_islands` (`7` / `15 px`) | Auto-reroll cured initial edge clip; wide indigo wings, brass pauldron, cyan lightning tail sparks (`fg 29.65%`). |
| `moss_knight` | Bipedal warrior | `9303` | `moss_knight_concept_nvfp4_s9303_rgba_384.png` | **100 pass** | none | Upright mossy-bronze knight with 1 amber horn, amber halberd, round shield (`fg 33.12%`). |

### 4.2 Character Consistency Kits (`fast8` Qwen-Image-Edit-2511 `q4` `mode="style"`, `auto_reroll=1`)

- **`20261122_160156_qual_iron_boar_kit`** (`wall_total_s: 315.57s`, `QA avg: 100.0`)
  - `front` (`s9401`, QA `100`, `pal 0.8135`): Symmetrical front view, exact armor & tusks preserved.
  - `back` (`s9502`, QA `100`, `pal 0.889`): Rear three-quarter view with magma fissures, basalt plates, left pauldron, tail.
  - `attack_pose` (`s9603`, QA `100`, `pal 0.92`): Rearing lunge with front hooves lifted, intact anatomy.
  - `hurt_pose` (`s9704`, QA `100`, `pal 0.9616`): **Weak pose change** — nearly identical silhouette to hero.
- **`20261122_160157_qual_storm_owl_kit`** (`wall_total_s: 278.86s`, `QA avg: 97.5`)
  - `front` (`s10401`, QA `100`, `pal 0.8089`): Clean symmetrical spread-wing front view, twin pauldrons, cyan lightning tail.
  - `back` (`s10502`, QA `100`, `pal 0.4698`): Accurate rear flight view showing back armor crest & lightning tail (lower `palette_similarity` driven by lighter lavender-indigo back lighting).
  - `attack_pose` (`s10603`, QA `100`, `pal 0.91`): Claws thrust forward with added brass bracers; moderate dive difference.
  - `hurt_pose` (`s10704`, QA `90`, `stray_alpha_islands: 4 / 15px`, `pal 0.8957`): **Weak pose change** — nearly identical to hero reference.
- **`20261122_160157_qual_moss_knight_kit`** (`wall_total_s: 272.53s`, `QA avg: 100.0`)
  - `front` (`s11401`, QA `100`, `pal 0.8884`): Front stance preserves spear & shield, but **invented a second horn** on helmet (hero had 1).
  - `back` (`s11502`, QA `100`, `pal 0.8317`): Clean rear view showing scaled leaf cloak and angled halberd behind body.
  - `attack_pose` (`s11603`, QA `100`, `pal 0.8195`): Dynamic lunge punching forward, but **dropped both amber halberd and shield**.
  - `hurt_pose` (`s11704`, QA `100`, `pal 0.9577`): **Weak pose change** — minimal stagger difference from hero.

### 4.3 Wan 2.2 Sprite-Sheet Animations (`16` exported frames from `25` generated, `512×512 → 256×256` cells @ `12 FPS`)

| Job | Mode | Wall (s) | Gen / Pack (s) | QA Score & Grade | Flags | Metrics (`seam` / `jitter` / `jump` / `pump` / `min_pal` / `delta`) | Visual Assessment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261122_161640_qual_iron_boar_idle` | `i2v` | `149.73` | `133.39 / 5.08` | **100 pass** | none | `6.63` / `0 px` / `0.72 px` / `0.99%` / `0.943` / `11.89` | Clean breathing & magma-crack pulse; hooves pinned. |
| `20261122_161640_qual_iron_boar_attack` | `flf2v` (`start == end`) | `148.85` | `129.40 / 7.93` | **82 pass** | `foot_slide` | `6.61` / `66 px` / `22.56 px` / `14.0%` / `0.6043` / `26.82` | Crouches low with glowing molten jaws (`F04–F07`), springs back (`F08–F10`); `F11–F15` sit nearly static. |
| `20261122_161641_qual_moss_knight_idle` | `i2v` | `158.05` | `129.30 / 17.10` | **100 pass** | none | `14.84` / `0 px` / `2.00 px` / `2.2%` / `0.8866` / `17.97` | Smooth breathing & head turn; halberd, shield, horn, feet preserved. |
| `20261122_161641_qual_moss_knight_attack` | `flf2v` (`start == end`) | `182.34` | `128.37 / 42.83` | **79 warn** | `palette_drift`, `stray_alpha_islands` | `5.75` / `1 px` / `5.32 px` / `14.12%` / `0.184` / `34.45` | `F00–F03` & `F10–F15` mostly static; `F06–F07` overexpose upper body in golden flash instead of wide physical halberd slash. |

---

## 5. Godot 4.7.2 Headless Verification

Approved `iron_boar` packs exported via MCP (`approved_only=True`, `include_godot=True`, `include_aseprite=True`):
- `20261122_162818_qual_boar_stills` (`1` approved sprite; rejected `storm_owl` & pending `moss_knight` excluded)
- `20261122_162818_qual_boar_kit` (`3` approved poses: `front`, `back`, `attack_pose`; rejected `hurt_pose` excluded)
- `20261122_162818_qual_boar_idle` (`1` approved animation + Godot `.tres`/`.tscn` + Aseprite JSON)
- `20261122_162819_qual_boar_attack` (`1` approved animation + Godot `.tres`/`.tscn` + Aseprite JSON)

Verified in headless **Godot v4.7.2.stable.mono**:
```json
{"errors":[],"files_checked":8,"ok":true,"tres":[{"animations":[{"fps":12.0,"frames":16,"loop":false,"name":"attack"}],"path":"res://assets/qual_creature_attack/godot/animations/qual_iron_boar_attack_frames.tres"},{"animations":[{"fps":12.0,"frames":16,"loop":true,"name":"idle"}],"path":"res://assets/qual_creature_idle/godot/animations/qual_iron_boar_idle_frames.tres"}],"tres_count":2,"tscn":[{"animation":"attack","node_name":"QualIronBoarAttack","offset":[0.0,-128.0],"path":"res://assets/qual_creature_attack/godot/scenes/qual_iron_boar_attack.tscn","playing":true,"type":"AnimatedSprite2D"},{"animation":"idle","node_name":"QualIronBoarIdle","offset":[0.0,-128.0],"path":"res://assets/qual_creature_idle/godot/scenes/qual_iron_boar_idle.tscn","playing":true,"type":"AnimatedSprite2D"},{"node_name":"QualIronBoarAttackPose","offset":[0.0,-192.0],"path":"res://assets/qual_creature_kit/godot/scenes/qual_iron_boar_attack_pose.tscn","size":[384,384],"type":"Sprite2D"},{"node_name":"QualIronBoarBack","offset":[0.0,-192.0],"path":"res://assets/qual_creature_kit/godot/scenes/qual_iron_boar_back.tscn","size":[384,384],"type":"Sprite2D"},{"node_name":"QualIronBoarFront","offset":[0.0,-192.0],"path":"res://assets/qual_creature_kit/godot/scenes/qual_iron_boar_front.tscn","size":[384,384],"type":"Sprite2D"},{"node_name":"IronBoar","offset":[0.0,-192.0],"path":"res://assets/qual_creature_stills/godot/scenes/iron_boar.tscn","size":[384,384],"type":"Sprite2D"}],"tscn_count":6}
```

---

## 6. Reproducible Commands

```powershell
# 1. Automated QA, export format, queue recovery, and live MCP/API integration tests (zero GPU)
cd .
python -m pytest -v

# 2. Headless Godot 4.7.2 pack import & playback verification (after extracting exported ZIPs)
$godot = 'E:\SovereignReachTools\Godot\4.7.2-dotnet\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64_console.exe'
& $godot --headless --path <godot_project_dir> --import --quit
& $godot --headless --path <godot_project_dir> --script res://verify_pack.gd
```

---

## 7. Prioritized Next Improvements (Based on Evidence)

1. **Structural Identity & Pose-Delta QA:** Pair the existing 8×8×8 histogram check with an image embedding similarity check (e.g. DINOv2) plus a pose-change minimum so near-duplicate `hurt_pose`s are flagged and weapon/horn drops are caught.
2. **Weapon/Trait-Aware Character Kit Prompts & `auto_reroll` Support:** Update `attack_pose` prompts to explicitly retain held weapons/shields/horns, make `hurt_pose` demand a dramatic recoil posture (rearing back, shielded stagger, flashed eyes/crumpled stance), and wire `auto_reroll` inside `scripts/studio.py` for `fusions`.
3. **2-Keyframe Attack Chaining (`hero -> attack_pose`):** Replace `attack` preset's `start == end` FLF2V constraint with optional chaining from `hero` to a Character Kit `attack_pose` (or trim static tail frames), eliminating overexposed "standing flash" attacks like `moss_knight_attack`.
