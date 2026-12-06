# GameAssetStudio Reference: Profiles, Enums & Parameters

## 1. Style Bible Enums (`update_project_style_guide`)

Source: `studio_runtime/style_guide.py`

- `line_style`: `"none"` | `"crisp_dark_ink"` | `"colored_outline"` | `"rim_contrast"` | `"pixel_outline"`
- `shading_style`: `"auto"` | `"painted"` | `"cel_shaded"` | `"flat_vector"` | `"pixel_clustered"`
- `style_strength`: `"subtle"` | `"balanced"` | `"strict"`
- `outline_mode`: `"outer"` | `"rim_light"` | `"auto_dark"`
- `outline_color`: 6-digit hex e.g. `"#12101B"`, `outline_px`: `0..4`
- `negative_guardrails`: up to `600` chars (Slice 54).
- `subject_rules`: optional map keyed by subject scope (`"human"`, `"creature"`, `"environment"`, `"item"`), automatically scoped via `subject_type` or prompt tokens (strips creature traits like scales/fur/tails for humans, and strips standing-stance phrases on `ko_knockdown`). World Kit props (`world_prop`) automatically ignore pinned character/creature style refs unless `role="environment"` or `world_kit_id` is set.
- Partial updates (Slice 57): `update_project_style_guide` merges incoming fields & `subject_rules` keys onto the existing Style Bible instead of resetting omitted settings.

## 2. All 17 Built-In & Custom Profiles (`profiles/`) — Custom via `save_profile`

| Profile | Category | Gen W×H | Export Size | Cutout | Pixel Grid | Purpose |
|---|---|---|---|---|---|---|
| `arcade_fighter_sprite.json` | `character` | 768×768 | 512 | `birefnet` | 96 | 1980s retro side-on arcade fighter sprite facing right (`bottom-center`) |
| `arcade_stage_backdrop.json` | `world_backdrop` | 1024×576 | 1024 | `none` | 0 | Wide 16:9 retro arcade stage backdrop with lower floor plane |
| `pixel_art_retro.json` | — | 768×768 | 512 | `birefnet` | 64 | Crisp retro 2D pixel sprite with dark outer outline |
| `pixel_ortho_prop.json` | `world_prop` | 512×512 | 128 | `birefnet` | 64 | Strict flat front-orthographic pixel furniture/prop (zero 45° tilt) |
| `pixel_ui_icon.json` | — | 512×512 | 128 | `birefnet` | 64 | Crisp 16-bit pixel UI item icon |
| `sideview_2d_sprite.json` | — | 768×768 | 256 | `birefnet` | 0 | Flat orthographic side-view PBR 2D game sprite |
| `topdown_rpg_sprite.json` | — | 768×768 | 256 | `birefnet` | 0 | Balanced 3/4 top-down RPG unit/character |
| `isometric_rpg_sprite.json` | — | 768×768 | 256 | `birefnet` | 0 | Fixed 45° orthographic isometric unit/prop |
| `hd2d_monster_sprite.json` | — | 768×768 | 384 | `birefnet` | 0 | High-detail 2.5D dark-fantasy HD-2D battle sprite |
| `generic_2d_rpg.json` | — | 768×768 | 512 | `birefnet` | 0 | Character portrait / dialogue card / key art |
| `custom_ui_icon.json` | — | 768×768 | 256 | `birefnet` | 0 | Genre-neutral UI item icon |
| `dark_fantasy_ui_icon.json` | — | 768×768 | 256 | `birefnet` | 0 | Painterly dark-fantasy UI icon |
| `scifi_ui_icon.json` | — | 768×768 | 256 | `birefnet` | 0 | High-contrast sci-fi tactical hardware/module icon |
| `topdown_scifi_rts.json` | — | 768×768 | 256 | `birefnet` | 0 | Pre-rendered PBR 90° overhead sci-fi unit |
| `vfx_sprite.json` | `vfx` | 768×768 | 256 | `none` | 0 | Centered VFX core on pure black `#000000` |
| `world_prop_sprite.json` | `world_prop` | 768×768 | 256 | `birefnet` | 0 | Genre-neutral environment prop cutout |
| `world_tile_texture.json` | `world_tile` | 768×768 | 256 | `none` | 0 | Seamless flat terrain texture (no cutout) |

## 3. Slice 39 Tool Contracts

### `import_image_asset` (Slice 39 + Slice 69 Cleanup)
- **Inputs:** `file_path` (local `.png`/`.jpg`/`.jpeg`/`.webp`/`.bmp`, `<= 20 MB`) OR `image_b64`, plus `asset_name`, `filename`, `job_name`, `project_id`, `run_cutout` (`bool`), `export_size` (`0` keeps original unless `run_cutout=true` -> `512`), `pad_margin` (`0..128`), `pixel_art_grid` (`0` or `16..256`), `pixel_colors` (`8..256`), `anchor` (`"bottom-center"` | `"center"`), `crop_box` (`[x1, y1, x2, y2]` normalized `0..1` when all values `<= 1.0`, else pixels), `notes`.
- **Slice 69 conservative alpha cleanup (`run_cutout=false`):** `cleanup_preset` (`"none"` [default] | `"preserve_authored_alpha"` | `"auto"`), `alpha_cutoff` (`0..240`, default `8`), `defringe_strength` (`0.0..1.0`, default `0.15`), `strip_floor_shadow` (`bool`, default `false` — cleans dark semi-transparent floor shadows below solid feet without eroding footwear).
- **Output files:** `{asset_name}_import_src_s0.png` + `{asset_name}_import_src_s0_{rgba|pixelN}_{size}.png`, compatible with `save_character_identity`, `generate_character_kit`, `animate_sprite`, and `generate_directional_character`.

### `generate_stills` (Slice 51–57 Upgrades)
- **Geometry, pixel-grid & sampling overrides:** `width` (`256..1536`), `height` (`256..1536`), `steps` (`4..50`), `cfg` (`1.0..10.0`), `easy_cache` (`0.0..0.5` — overrides profile `easyCache`, which Slice 57 now honors cleanly instead of forcing `0.15`), `quant` (`"nvfp4"` | `"q4"` | `"q6"`), `pixel_art_grid` (`0` or `16..640` — Slice 55 also pixel-quantizes `cutout="none"` full-bleed backdrops such as `arcade_stage_backdrop.json` aspect-preserving to e.g. `320×180` or `480×270` texels, then nearest-upscales to `width×height`), `pixel_colors` (`8..256`, default profile `pixelColors` or `48`; use `16..24` for cleaner 16-bit sprites and `24..32` for pixel backdrops).
- **Entity scope & reference edits:** `subject_type` (`"human"` | `"creature"` | `"environment"`), and optional `ref_job_id` + `ref_file` to edit/recolor/pose any hero sprite in Qwen-Edit `style` mode outside the fixed Character Kit pose list.
- **`cutout="none"` profiles (`arcade_stage_backdrop.json`, `world_tile_texture.json`, `vfx_sprite.json`):** Assets mark `"status": "ready"` cleanly and export directly via `export_pack`.

### `generate_character_kit`
- **All 11 poses:**
  - Core views/reactions: `front`, `back`, `attack_pose`, `hurt_pose`
  - Fighting keyframes: `idle_stance`, `guard_block`, `punch_strike`, `kick_strike`, `special_windup`, `monster_roar`, `ko_knockdown`
- **Quant & grid args:** `quant` (`"auto"` [default — prefers `qwen_image_edit_2511_nvfp4.safetensors`], `"nvfp4"`, `"q4"`, `"q6"`), `tier` (`"fast8"` | `"pbr20"`), `export_size` (`64..1024`), `pixel_art_grid` (`0..256`), `pixel_colors` (`8..256`), `attack_archetype` (`"slash"` | `"thrust"` | `"cast_spell"` | `"heavy_slam"`).
- **Slice 51–52 controls:** `subject_type` (`"human"` | `"creature"`), `use_project_style` (`bool`), `auto_pose_guide` (`bool`, auto-disabled on non-humanoids/quadrupeds), `pose_guide_prompt`, `pose_guide_target`, `pose_guide_b64`.

### `animate_sprite` & `batch_animate_sprites` (Slice 53–57 Upgrades)
- **Presets & move-aware defaults:** `"hurt"` (`6`f), `"idle"` (`8`f), `"walk_cycle"` (`10`f), `"attack"` (`12`f), `"turn180"` (`12`f), `"transition_one_way"` (`12`f, holds on `end_file`), `"death"` (`14`f, holds on `end_file`), `"walk_around"` (`16`f).
- **Sampling & pixel args:** `fps` (`4..30`), `target_frames` (`4..48`, dynamic `4k+1` Wan raw frames `17..49`; adaptive sheet `cols`: `4` for `<=16`f, `6` for `17..36`f, `8` for `37..48`f), `cell_size` (`64..512`, raised in Slice 57 for HD sprites), `easy_cache` (`0.0..0.5`), `pixel_art_grid` (`0..256`), `pixel_colors` (`8..256`), `loop_mode` (`"auto"` | `"pingpong"` | `"forward_loop"`), `quality_tier` (`"lightning4"` | `"pixel_high"` [`512x512`, `16` steps, `cfg=3.5`] | `"high20"`), `motion_control` (`"auto"` [default — engages Two-Phase Wan 2.2 Fun-Control 14B + thick OpenPose on humanoids while skipping bipedal skeletons on quadrupeds; returns `400` if `"fun_control"`/`"vace"` is explicitly requested without installed weights], `"fun_control"`, `"vace"`, `"none"`), `custom_pose_joints`, `custom_pose_keyframes` (`1..6` `[{t, joints}]`), `wan_quant` (`"auto"` | `"nvfp4"` | `"fp8"`), `sage_attention` (`"auto"` | `"sdpa"` | `"cuda_fp16"` | `"triton"`), `compile_backend`, `canonical_scale` (`bool`). Note: Studio now defaults to serial cutouts (`--no-async-cutout`) after GPU phases so BiRefNet never competes with Wan/Qwen VRAM.
- **Multi-keyframe FLF2V chaining:** Pass `keyframes` (`1..6` ordered `{job_id?, file, prompt?}` poses) to chain sequential Wan 2.2 FLF2V segments (`source -> k0 -> k1 -> ...`) stitched seamlessly into `20..48`f combo/super sprite sheets without 16 GB VRAM OOM; set `return_to_start` (`bool`, defaults `true` on `attack`/`hurt`, `false` on `death`/`transition_one_way`) to control recovery back to `source_file`.
- **Per-item batch overrides (`batch_animate_sprites.items`):** Each item may specify its own `target_frames`, `fps`, `loop_mode`, `keyframes`, `return_to_start`, `motion_control`, `end_job_id`, and `end_file` so a full moveset with mixed `6–48`f budgets runs in one batched GPU job.
- **Best practice (Slice 50–53):** Use `batch_animate_sprites` with `quality_tier="pixel_high"` + `wan_quant="nvfp4"` + `motion_control="auto"` so Wan 2.2 UNETs stay VRAM-resident with SageAttention 2.2 across all clips.

### `export_pack` & `export_character_pack` (Slice 49 Godot 4 QoL)
- **Trimmed bin-packed atlases:** `trim_atlas` (`bool`, default `false`) trims transparent margins and MaxRects-BSSF bin-packs sprite sheets (`50–65%` VRAM reduction), automatically emitting Godot 4 `AtlasTexture` `margin = Rect2(...)` + `filter_clip = true` and Aseprite `"trimmed": true`. Optional `power_of_two` (`bool`) and `pixel_crisp` (`bool`, auto-detected from profile if omitted).
- **Auto `.png.import` sidecars:** All 9 Godot 4 exporters automatically emit valid `.png.import` sidecars (`compress/mode=0`, `detect_3d/compress_to=0`, `compress/normal_map=1` for `*_normal.png`, `roughness/mode=5` for `*_roughness.png`) and `texture_filter = 1` on pixel-art `.tscn` scenes.
- **Godot 4 Live Sync Plugin & Endpoints:** Ready-to-drop addon at `integrations/godot4/addons/game_asset_studio_sync` (or `GET http://127.0.0.1:8190/api/integrations/godot4_plugin.zip`); incremental SHA-256 sync manifests at `GET /api/packs/{pack_id}/godot_sync_manifest` and `GET /api/projects/{project_id}/godot_sync_manifest`.

## 4. Slice 50–54 MCP Controls Quick Reference
- `wait_for_job(job_id, timeout_s=120, poll_interval_s=3)`: Wait internally until a queued/running job finishes and return final `assets`, `file_paths`, and `log_tail`.
- `get_job_contact_sheet(job_id, max_items=16, thumb_size=192, include_image=true)`: Build & return a labeled checkerboard contact sheet (`png` image block + metadata).
- `save_profile(profile_name, ...)`: Create or overwrite reusable custom `<slug>.json` style profiles.
- `reroll_world_component(kit_id, comp_id, seed=..., tier="pbr20")`: Regenerate a single tile, backdrop, or prop in an existing World Kit.
- `regenerate_direction(kit_id, direction, seed=..., tier="fast8")`: Regenerate one facing wedge in a Directional Character kit.
- `pin_project_style_reference(project_id, job_id=..., filename=..., role="style")`: Pin an existing Studio asset directly to the Project Style Bible.
- `batch_generate_vfx_kits(kits=[...], project_id=..., tier=...)`: Batch multiple VFX hero stills in one Qwen pass.

## 5. Slice 68–69 Multi-Agent & External Sprite-Sheet Tool Contracts

### Slice 68 — Multi-Agent Shared Studio Coordination
| Tool | New / Updated Parameters | Shared-Studio Behaviour & Returns |
|---|---|---|
| `manage_queue` | `action` (`"status"` \| `"pause"` \| `"resume"` \| `"cancel_active"` \| `"remove_queued"`), optional `job_id`, optional `project_id`, `cancel_all` (`bool`) | `status` accepts `project_id` to filter queue items & return `project_queued_count`. Passing `job_id` / `project_id` on `cancel_active` or `remove_queued` returns **HTTP `409`** if another project owns that active/queued job; `cancel_all=true` + `project_id` cancels only that project's queued items. |
| `wait_for_job` | `job_id`, `timeout_s` (`5..600`, default `120`), `poll_interval_s` (`0.2..10`, default `3`) | Returns `project_id`, `queue_position` (`0` if active, `1..N` if queued), `jobs_ahead`, `active_job_id`, and `active_job_project_id` so agents know which project holds the FIFO GPU queue on timeout. |
| `ai_inpaint_preview`, `ai_outpaint_preview`, `ai_upscale_preview` | `wait_for_gpu_s` (`number`, `0..120`, default `0`) | Polls cleanly for up to `wait_for_gpu_s` seconds when another agent's batch job or preview holds the GPU before returning structured `409` JSON (`error: "gpu_busy"`, `busy_job_id`, `busy_project_id`, `busy_op`, `waited_s`). |

### Slice 69 — External Sprite-Sheet Ingest, Continuity QA, Layered Review & Frame Upscale
| Tool | Key Parameters | Notes & Outputs |
|---|---|---|
| `import_sprite_sheet_animation` | **Source (one of):** single sheet `file_path` (`<= 20 MB`) or `image_b64`, multi-sheet `sheets` (`[{file_path\|image_b64, cols, rows, frame_count, explicit_rects}, ...]`, `<= 28 MB` total, up to `16` sheets / `256` combined frames), or pre-sliced `frame_paths` / `frames_b64` (up to `128` ordered frames); **required** `anim_name`, `cols` (`1..16`), `rows` (`1..16`), optional `frame_count` (`1..256`), `project_id`, `job_name`. **Cleanup:** `cleanup_preset` (`"auto"` [default] \| `"preserve_authored_alpha"` \| `"birefnet"` \| `"none"`), `alpha_cutoff` (`0..240`, default `8`), `defringe_strength` (`0..1`, default `0.15`), `strip_floor_shadow` (`bool`), `preserve_sparse_alpha` (`bool`), `pixel_crisp` (`bool`, default `false`). **Slicing & Registration:** `adaptive_gutters` (`bool`, default `true`), `explicit_rects`, `source_order` (permutation of `0..N-1`), `anchor_mode` (`"bottom-center"` \| `"rear-foot"` \| `"center"` \| `"raw"`), `facing` (`"right"` [default] \| `"left"`), `custom_anchors`, `target_cell_size` (`0` native constant-scale, or `64..1024`), `pad_margin` (`0..64`, default `4`). **Timing & Timeline:** `fps` (`1..60`), `tick_rate` (`12..120`, default `60`), `frame_durations_ticks`, `phases`, `loop` (`bool`, default `true`), `boxes` (seeded hitbox/hurtbox rects). | Ingests single/multi-pose sprite sheets or ordered pre-sliced frames in 1 call as native `job_animation` (`_frames/`, `_sheet.png`, `_preview.gif`, `_frames_board.png`, `_animation.json`, optional `_timeline.json`). Runs sheet-aware continuity QA (`unique_frame_count`, `duplicate_frames`, `frame_boundary_bleed`, `scale_pumping`, and `preserve_sparse_alpha` dust tolerance) and bakes exact tick-derived per-frame `frame_durations_ticks` into Godot `SpriteFrames` (`.tres` `duration`) and Aseprite JSON/`.aseprite` exports while preserving custom clip names. |
| `render_animation_review` | **Required:** `job_id`, `anim_name`. **Options:** `layers` (`[{job_id, anim_name, start_tick, offset_x, offset_y, scale, velocity_x_per_tick, z_index, hold_last}]`), `include_face_strip` (`bool`, default `true`), `face_focus` (`"auto"` [default] \| `"front"` \| `"center"` \| `[cx, cy, size]` normalized `0..1` ROI), `facing` (`"right"` [default] \| `"left"`), `include_video` (`bool`, default `true`), `normal_loops` (`0..6`, default `2`), `slow_loops` (`0..4`, default `1`), `slow_factor` (`2..8`, default `4`), `canvas_width` (`320..1920`, default `896`), `canvas_height` (`240..1080`, default `640`), `review_slug`, `include_image` (`bool`, default `true`). | Renders labeled contact sheet (plus multi-layer composite key ticks when `layers` is passed), `2x` face-detail zoom strip (using primary connected-component + leading-edge tracking for leaning/mounted poses when `face_focus="auto"`/`"front"`), and normal + slow-motion H.264 MP4 (or GIF fallback) directly under `/assets/{job_id}/...`. Returns `_mcp_image_b64` when `include_image=true`. |
| `upscale_animation_frames` | **Required:** `job_id`, `anim_name`. **Options:** `scale_factor` (`2` \| `4`, default `2`), `target_cell_size` (`0` or `64..1024`), `mode` (`"crisp_lanczos"` \| `"pixel_epx"` \| `"pixel_nearest"` \| `"ai_detail"` \| `"esrgan"`), `sharpen` (`0..1.5`, default `0.25`), `denoise` (`0.15..0.65`, default `0.28`), `tier` (`"fast8"` \| `"pbr20"`), `prompt`, `seed`, `simulate_offline` (`bool`), `wait_for_gpu_s` (`0..120`). | Uniformly upscales all extracted frames (`max 1024px`/cell), remaps `anchor`/pivot/timeline hitbox coordinates under `target_cell_size` letterboxing, stores canonical backups & `_inpaint_base_*` under `_originals/job_animation__anim_<anim_name>` with Workbench version history, repacks `_sheet.png`/`_preview.gif`/`_animation.json`, and re-runs continuity QA. Honors `_workbench_gpu_guard` for GPU modes. |

## 6. Host Godot 4.6.3 Verification & Export Commands

- **Godot Console Binary:** `C:\Godot_v4.6.3-stable_win64_console.exe`
- **Windows Export Templates (`4.6.3.stable`):** `%APPDATA%\Godot\export_templates\4.6.3.stable`
- **Headless Tests:** `C:\Godot_v4.6.3-stable_win64_console.exe --headless --path <GAME_DIR> --script res://tests/<test_script>.gd`
- **Live OpenGL 3 Screenshots (`1280×720`):** `C:\Godot_v4.6.3-stable_win64_console.exe --rendering-driver opengl3 --path <GAME_DIR> ...`
- **Windows `.exe` Export:** `C:\Godot_v4.6.3-stable_win64_console.exe --headless --path <GAME_DIR> --export-release "Windows Desktop" _exports/<GameName>.exe`
