# GameAssetStudio — Slice 4: Character & Animation Quality Report

**Branch:** `slice4-character-animation-quality` (branched from `9d90472`)  
**Date:** 2026-11-22  
**Hardware / Engine:** NVIDIA GeForce RTX 5070 Ti (16,303 MiB VRAM), ComfyUI + Qwen-Image-Edit-2511 (`q4`) + Wan 2.2 14B (`i2v`/`flf2v`) + BiRefNet CUDA (`CUDAExecutionProvider`), Godot Engine `v4.7.2.stable.mono.official.ed1daf0bf`

---

## 1. Slice 4 PASS / CONDITIONAL PASS Matrix

| Objective | Verdict | Measured Summary |
| --- | --- | --- |
| **Attack Animation Pipeline (2-Keyframe Wind-Up → Impact → Recovery)** | **PASS** | Replaced broken `flf2v(start == end)` with optional `hero -> attack_pose` (`flf2v`, 21f, `trim_static=True`, `return_to_start=True`, `loop=False`) + anti-flash negatives + `i2v` fallback. Eliminated `moss_knight_attack` flash washout (`min_palette_sim` `0.184 → 0.7139`, `max_luma_spike_pct` `36.54% → 2.0%`, `QA 79 warn → QA 100 pass`) and cured `iron_boar_attack` crouch/static-tail (`baseline_jitter_px` `66 px → 1 px`, `min_palette_sim` `0.6043 → 0.9281`, `QA 82 → QA 100`). |
| **Character Identity System (`character_identity.py`)** | **PASS (with 1 pose artifact noted)** | Persistent `output/characters/<id>/identity.json` locks anatomy counts, held gear, palette signature, and negative constraints. Solved BOTH headline v1 regressions on `moss_knight`: `front` now keeps **1 single central amber horn** (no 2nd horn) and `attack_pose` retains **both amber halberd and round bark shield**. All 3 `hurt_pose`s broke out of the v1 near-duplicate stall (`canvas_mask_iou`: Boar `0.8865 → 0.5803`, Owl `0.9188 → 0.4951`, Knight `0.7961 → 0.7661`), though `s4_moss_knight_v2_hurt_pose` had a visual helmet/pauldron artifact and was properly rejected by human review. |
| **Upgraded QA Detection & Separated Agent Recommendations** | **PASS** | Added `insufficient_pose_change`, `structure_shift_review`, `accent_retention`, `overexposure_flash`, `static_tail_or_lead`, `qa_advisory`, and `human_review_required: true`. Retroactively flagged v1 defects (`boar_hurt`, `moss_knight_attack_pose`, `moss_knight_attack`). Added `/api/jobs/{id}/recommend` + MCP `recommend_asset_review` keeping `agent_recommendation` completely separate from human `review_state`. |
| **Combined Multi-Job Character Pack & Godot 4 `SpriteFrames`** | **PASS** | `POST /api/export_character_pack` and MCP `export_character_pack` collect approved stills, poses, and animations across multiple jobs into one ZIP with one combined Godot 4 `SpriteFrames` `.tres` containing both `&"idle"` (`loop=true`) and `&"attack"` (`loop=false`). Verified in headless **Godot 4.7.2** (`IMPORT_RC=0`, `VERIFY_RC=0`, `19` files, `0` errors). |
| **Automated Test Suite (`pytest`)** | **PASS** | **30 / 30 passed** in `5.36s` (unit + integration + negative tests + retroactive v1 regression checks + live 18-tool MCP stdio tests). |
| **Live Browser Dashboard Sanity** | **PASS** | Verified separated `APPROVED`/`REJECTED` vs `AGENT: APPROVE`/`AGENT: REJECT` badges, updated QA tooltips, and animated GIF playback on `http://127.0.0.1:8190/` (`0` console errors, `0` HTTP `>= 400`). |

---

## 2. Before vs. After Comparisons (Same 3 Creatures)

- **Moss Knight Kit (`moss_knight_v2`)**: [`moss_knight_kit_before_after.png`](evidence/slice4/moss_knight_kit_before_after.png)
- **Hurt Pose Recoil Separation (Boar / Owl / Knight)**: [`hurt_poses_before_after.png`](evidence/slice4/hurt_poses_before_after.png)
- **Attack Animation Keyframes (`F00, F03, F06, F09, F12, F15`)**: [`attacks_before_after.png`](evidence/slice4/attacks_before_after.png)

### 2.1 Character Kits (`fast8` Qwen-Image-Edit-2511 `q4` `mode="style"`, `auto_reroll=1`)

| Creature | Job ID | Wall Time | v1 Outcome | Slice 4 Outcome (Visual + QA) |
| --- | --- | --- | --- | --- |
| **Iron Boar** (`iron_boar_v2`) | `20261122_172145_s4_iron_boar_v2_kit` | `348.60s` (`4` poses) | Strong `front`/`back`/`attack_pose`; `hurt_pose` near-duplicate (`IoU 0.8865`, `MAD 22.2`) | All 4 poses **PASS** visually & QA `100` (`pal 0.809–0.930`). `hurt_pose` shows clear rearing hit-shock (`IoU 0.5803`, `MAD 42.09`). |
| **Storm Owl** (`storm_owl_v2`) | `20261122_172145_s4_storm_owl_v2_kit` | `289.10s` (`4` poses) | Strong `front`/`back`/`attack_pose`; `hurt_pose` virtually identical (`IoU 0.9188`, `MAD 19.1`) | All 4 poses **PASS** visually (`QA avg 97.0`; `back` `QA 88` for minor tail spark islands). `hurt_pose` shows knocked-back open-beak air stagger (`IoU 0.4951`, `MAD 53.95`). |
| **Moss Knight** (`moss_knight_v2`) | `20261122_172146_s4_moss_knight_v2_kit` | `287.13s` (`4` poses) | `front` invented 2nd horn (`edge_sim 0.900`); `attack_pose` dropped halberd & shield (`edge_sim 0.928`); `hurt_pose` weak (`IoU 0.7961`) | `front` (`IoU 0.8223`, `edge_sim 0.9963`) keeps **1 single amber horn**, halberd, & shield. `back` retains cloak, buckler shield & halberd. `attack_pose` (`IoU 0.6714`) lunges forward holding **both halberd and shield**. `hurt_pose` (`IoU 0.7661`) had an unprompted helmet-visor/shoulder-turret artifact despite `QA 100` — flagged `AGENT: REJECT` and **rejected** by human review. |

### 2.2 Attack Animations (Wan 2.2 14B, `21` raw → `16` packed frames @ `12 FPS`, `loop=false`, `return_to_start=true`)

| Creature | v1 Attack Job & Metrics | Slice 4 Attack Job & Metrics |
| --- | --- | --- |
| **Iron Boar Attack** | `20261122_161640_qual_iron_boar_attack` (`148.85s`) · **`QA 82 pass`** (`foot_slide`: jitter `66 px`, `min_palette_sim 0.6043`, `mean_delta 26.82`, 5 static tail frames) | `20261122_173816_s4_iron_boar_attack` (`180.07s`: gen `130.48s` / pack `38.41s`) · **`QA 100 pass`** (`jitter 1 px`, `max_jump 8.38 px`, `scale_pump 22.38%`, `min_palette_sim 0.9281`, `max_luma_spike_pct 0.06%`, `static_segment_ratio 0.0`, `mean_delta 34.2`) · [GIF Preview](../../output/studio_jobs/20261122_173816_s4_iron_boar_attack/s4_iron_boar_attack_preview.gif) |
| **Moss Knight Attack** | `20261122_161641_qual_moss_knight_attack` (`182.34s`) · **`QA 79 warn`** (`palette_drift`, `overexposure_flash`, `stray_alpha_islands`: `min_palette_sim 0.184`, `max_luma_spike_pct 36.54%`) | `20261122_173817_s4_moss_knight_attack` (`169.70s`: gen `127.39s` / pack `30.99s`) · **`QA 100 pass`** (`jitter 4 px`, `max_jump 18.18 px`, `scale_pump 17.04%`, `min_palette_sim 0.7139`, `max_luma_spike_pct 2.0%`, `static_segment_ratio 0.0`, `mean_delta 46.32`) · [GIF Preview](../../output/studio_jobs/20261122_173817_s4_moss_knight_attack/s4_moss_knight_attack_preview.gif) *(Note: lunges smoothly with halberd & shield intact; horn glows slightly warmer mid-strike from the attack keyframe.)* |

---

## 3. Combined Character Pack & Headless Godot 4.7.2 Verification

Exported two unified approved-only ZIP packs via `export_character_pack`:
- `20261122_174600_iron_boar_character_pack` (`5` approved sprites, `2` animations `["idle", "attack"]`, single `godot/animations/iron_boar_frames.tres` + `godot/scenes/iron_boar.tscn`)
- `20261122_174601_moss_knight_character_pack` (`4` approved sprites — rejected `hurt_pose` excluded, `2` animations `["idle", "attack"]`, single `godot/animations/moss_knight_frames.tres` + `godot/scenes/moss_knight.tscn`)

Executed headless Godot `v4.7.2.stable.mono.official.ed1daf0bf`:
```text
IMPORT_RC=0
VERIFY_RC=0
GODOT_SLICE4_VERIFY_JSON:{"errors":[],"files_checked":19,"multi_clip_spriteframes":2,"ok":true,"scenes":[...,"node_name":"IronBoar","played_clips":["attack","idle"],...,"node_name":"MossKnight","played_clips":["attack","idle"],...],"spriteframes":[{"animation_count":2,"animations":[{"fps":12.0,"frames":16,"loop":false,"name":"attack"},{"fps":12.0,"frames":16,"loop":true,"name":"idle"}],"path":"res://assets/iron_boar_pack/godot/animations/iron_boar_frames.tres"},...,{"animation_count":2,"animations":[{"fps":12.0,"frames":16,"loop":false,"name":"attack"},{"fps":12.0,"frames":16,"loop":true,"name":"idle"}],"path":"res://assets/moss_knight_pack/godot/animations/moss_knight_frames.tres"},...]}
```

---

## 4. Honest Limitations & Architectural Notes

1. **Human Review Remains Mandatory:** As `s4_moss_knight_v2_hurt_pose` demonstrated (`QA 100` technically despite a mutated helmet visor and shoulder spikes), deterministic pixel/contour heuristics cannot replace visual inspection for anatomy errors. Keeping `agent_recommendation` separated from `review_state` with explicit `human_review_required: true` enforces that boundary cleanly.
2. **Next Logical Milestone (`Slice 5`):** With character identity locking, 2-keyframe attacks, separated agent recommendations, and combined Godot `SpriteFrames` packs proven end-to-end, the pipeline is ready for the project-workspace website UI and dedicated UI-kit generator (`Slice 5`), plus testing stylized/pixel art profiles at true target game resolution.
