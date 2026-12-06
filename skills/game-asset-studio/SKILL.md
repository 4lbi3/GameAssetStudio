---
name: game-asset-studio
description: >-
  Workflow runbook, profile selector, QA/repair playbook, and verified gotchas for generating,
  importing, animating, and exporting 2D game assets with the local GameAssetStudio MCP server.
  Use when creating or managing game sprites, photos/concept imports, character kits, animations,
  tilesets, VFX, UI kits, or Godot/Unity asset packs via game-asset-studio.
---

# GameAssetStudio MCP Workflow Playbook

Local dashboard: `http://127.0.0.1:8190` · Full profile & parameter tables: [profiles_and_enums.md](./references/profiles_and_enums.md)

> **Building a 2D game?** Also read the companion skills **[2d-game-art-direction](../2d-game-art-direction/SKILL.md)** (zero mixels, readable palettes, contact shadows, organic level composition, genre UI) and **[godot4-2d-polish-and-shaders](../godot4-2d-polish-and-shaders/SKILL.md)** (pixel-perfect viewport scaling, `TileMapLayer`, `.gdshader` effects, game feel) so assets look genuinely cohesive instead of AI-generated.

## 1. Startup & Project Setup

1. Call `get_studio_status` and `list_profiles` first to confirm `comfy_online: true`, `ws_connected: true`, `birefnet: true`, NVFP4/Wan models loaded, **`server_version` / `capabilities`** (`max_cell_size: 512`, `serial_cutout_default`, `partial_style_guide_merge`, `easy_cache_override`, `audio_studio`, `voice_identities`, `animation_timeline`, `scene_audio_and_collisions`, `custom_pose_skeleton`, `scene_collision_painter`, `multi_agent_queue_isolation`, `external_sprite_sheet_ingest`, `animation_continuity_qa`, `animation_review_renderer`, `animation_batch_frame_upscale`), and available profiles (`17` built-in + custom via `save_profile`).
   - If Slice 50–69 tools (`import_sprite_sheet_animation`, `render_animation_review`, `upscale_animation_frames`, `batch_animate_sprites`, `batch_generate_vfx_kits`, `generate_sfx`, `save_voice_identity`, `lock_voice_anchor`, `generate_voice_line`, `generate_music_track`, `set_animation_timeline`, `export_animation_timeline_pack`, `update_scene`, `wait_for_job`, `get_job_contact_sheet`, `save_profile`, `reroll_world_component`, `regenerate_direction`, `pin_project_style_reference`) or expected `capabilities` are missing, reload/reconnect the `game-asset-studio` MCP client before starting (`126` tools total).
2. Create or open a project workspace (`create_project` / `get_project`), call `get_project_style_guide`, and configure `update_project_style_guide` (Slice 57+ merges omitted fields & `subject_rules` cleanly instead of wiping them):
   - `line_style` MUST be one of `("none", "crisp_dark_ink", "colored_outline", "rim_contrast", "pixel_outline")` — **not** `"dark_outline"`.
   - `shading_style` MUST be one of `("auto", "painted", "cel_shaded", "flat_vector", "pixel_clustered")`.
   - For mixed-cast games (humans + monsters), populate `style_guide.subject_rules` (e.g. `"human": "..."`, `"creature": "..."`) so monster descriptors like scales, fur, or tails never bleed onto human characters.
3. **Commit to ONE Visual Track up front** — do **not** mix retro pixel defaults into HD painted games or vice versa:
   - **Track A (Pixel Art — 16-bit RPG / Retro Arcade):** `pixel_art_grid = 64..96` for sprites (`pixel_colors=16..24`), `pixel_art_grid = 320|480` + `pixel_colors=24..32` on backdrops, `pixel_crisp=true` on UI/world/VFX kits, `Silkscreen` font.
   - **Track B (HD Painted / SF4 Ink-and-Paint):** **`pixel_art_grid = 0`** everywhere, `cutout="birefnet"` (sprites/portraits `export_size=512`) or `"none"` (`1280×720` backdrops), custom HD profile via `save_profile(..., easy_cache=0.0, pixel_art_grid=0)`, `cell_size=512` on `animate_sprite` / `batch_animate_sprites`, `pixel_crisp=false` on VFX, `1280×720` smooth fonts.
   - Only place actually **held items** (`wooden ladle`, `pot lid shield`) in `character_identity.equipment` — garments (`apron`, `blouse`, `boots`) belong in `anatomy_traits` / prompt prose (Studio also guards clothing nouns automatically as of Slice 58).
4. Pin existing hero/style references directly with `pin_project_style_reference(project_id, job_id=..., filename=..., role="style"|"character")` or `upload_project_style_reference(project_id, png_b64, role="style"|"character")`.

### Multi-Agent / Shared Studio Coordination (Slice 68)

1. **Always isolate by `project_id`:** Create/use a distinct `project_id` per game/workspace and pass it on every generation call (`generate_stills`, `generate_character_kit`, `animate_sprite`, `generate_world_kit`, `generate_ui_kit`, `generate_vfx_kit`, `generate_sfx`, etc.). Studio tags every queued job with `project_id` and never coalesces jobs across different projects.
2. **Expect fair FIFO sharing — re-poll instead of aborting:** Studio drives one local GPU through a shared FIFO queue. If `wait_for_job` returns `timed_out: true` with `queue_position > 0` or `active_job_project_id` belonging to another agent's project, simply call `wait_for_job` again instead of cancelling or failing.
3. **Scope all cancellations:** Always pass `project_id` (and `job_id` for `cancel_active`) when calling `manage_queue(action="cancel_active"|"remove_queued"|"status", ...)`. Studio rejects mismatched active/queued cancellations with HTTP `409 Conflict` and scopes `cancel_all=true` to your `project_id` only.
4. **Wait cleanly for interactive previews:** When using `ai_inpaint_preview`, `ai_outpaint_preview`, or AI `ai_upscale_preview` on a shared Studio, pass `wait_for_gpu_s=60` (up to `120`) so your preview waits for another agent's active GPU step to finish instead of failing immediately with `409`.
5. **Never disrupt global services:** Do not restart Docker containers (`docker compose restart`) or call `manage_queue(action="pause")` / unscoped `cancel_active` while `get_studio_status().queue.active_job_project_id` belongs to another project.

## 2. Choose the Right Pipeline (By Asset & Genre)

| Goal | Recommended Tool & Settings | Notes |
|---|---|---|
| **Ingest existing photo or concept sheet** | `import_image_asset(file_path=..., crop_box=[x1,y1,x2,y2], run_cutout=true, cleanup_preset="preserve_authored_alpha", pixel_art_grid=0|96, export_size=512, anchor="bottom-center")` | Normalized `0..1` crop when all coords `<= 1.0`, otherwise pixels. Use `cleanup_preset="preserve_authored_alpha"` when alpha is already authored and you want gentle defringe without hole-filling. |
| **Ingest external multi-pose sprite sheet(s) / frames** | `import_sprite_sheet_animation(file_path=...|sheets=[...]|frame_paths=[...], anim_name=..., cols=..., rows=..., frame_count=..., cleanup_preset="auto", anchor_mode="rear-foot", frame_durations_ticks=[...], phases=[...], preserve_sparse_alpha=false)` | 1-call adaptive gutter slicer (or multi-sheet / pre-sliced ordered frame ingest) + constant-scale registration + continuity QA (`duplicate_frames`, `frame_boundary_bleed`). Follow with `render_animation_review` (contact + 2x face zoom with `face_focus`/`facing` + MP4) and optional `upscale_animation_frames` (`2x`) before `set_animation_timeline` & `export_character_pack` (bakes per-frame durations into Godot `SpriteFrames`). |
| **Icons, props, portraits, backdrops** | `generate_stills` (up to `24`/call; supports `width`, `height`, `steps`, `cfg`, `easy_cache`, `quant`, `pixel_art_grid`, `pixel_colors`, `subject_type`) | **Pixel:** `pixel_ortho_prop.json`, `arcade_fighter_sprite.json`, `arcade_stage_backdrop.json` (`pixel_art_grid=320|480`). **HD Painted:** custom `save_profile` (`pixel_art_grid=0`, `easy_cache=0.0`). Portrait profiles/prompts automatically omit full-body camera prose. |
| **Custom hero poses / recolors / evolutions** | `generate_stills(..., ref_job_id=..., ref_file=..., pixel_art_grid=0|..., pixel_colors=48)` | Locks `image1` via Qwen-Edit without restricting you to the 11 Character Kit pose names. |
| **Seamless tilesets & walls** | `generate_world_kit` (`64x64`, `pixel_crisp=true|false`) | Fix individual weak tiles/props with `reroll_world_component` instead of redoing the whole kit. |
| **Animated VFX flipbooks** | `batch_generate_vfx_kits` (`generation_mode="fast_kinematics"` or GPU flipbook, `pixel_crisp=true|false`) | Micro-batches multiple VFX hero stills ~3× faster; `get_job_contact_sheet` supports VFX batch jobs cleanly (Slice 58). |
| **Side-on 2D fighters (humanoid)** | `import_image_asset` -> `save_character_identity` -> `generate_character_kit(..., quant="auto", subject_type="human")` -> `batch_animate_sprites(..., quality_tier="pixel_high"|"high20", cell_size=256|512, wan_quant="nvfp4")` | Mirror sprites horizontally in-engine (`P1` vs `P2`); **skip** 4-dir N/S turnarounds. `pixel_high` (`512x512`, `16` steps) works great for both pixel (`pixel_art_grid=96`) and crisp HD (`pixel_art_grid=0`, `cell_size=512`). |
| **Quadruped / Beast / Monster RPGs** | `save_character_identity(species_archetype="quadruped ...")` -> `generate_character_kit(..., subject_type="creature")` -> `batch_animate_sprites(..., quality_tier="pixel_high", wan_quant="nvfp4")` | Disables humanoid mannequins, clothing/weapon prompts, and bipedal Fun-Control on creatures (`motion_control="auto"`). Pass `end_file` + `end_job_id` for bold FLF2V attacks. |
| **Top-down / 4-dir RPG NPCs & heroes** | `batch_directional_characters` (coalesced Stage A → Stage B) | `fast_procedural` for clean walk/idle NPCs; `gpu_wan` for melee/attack swings. Fix single bad facings via `regenerate_direction(kit_id, direction=...)`. |
| **Palette variants (0.4s OKLab)** | `clone_directional_character` | Instant hue/palette recolors preserving dark `#12101B` outlines cleanly (or use a protected-skin Godot shader for HD fighters). |
| **Arcade HUD / menus** | `generate_ui_kit` (+ `review_ui_kit_component`, `export_ui_kit`) | Keep compact (`<= 18px`) pixel UI buttons on `slot_normal`; use bold brush/angled frames for HD fighters. |
| **Game SFX & batch packs** | `generate_sfx` / `batch_generate_sfx` (`tangoflux` [research], `stable_audio_open_small` [commercial indie w/ HF_TOKEN], or `procedural_synth` [CC0]) | Auto-unloads ComfyUI via `/free` before running `studio-audio` (`8192`); applies frame-0 trim, `-12 LUFS`, `-1 dBTP` limiter, and Audio QA. |
| **Emotional VO & dialogue** | `save_voice_identity` -> `generate_voice_line` / `batch_generate_dialogue` (`qwen3_tts_voicedesign`/`clone`/`custom` [Apache 2.0], `chatterbox`/`turbo` [MIT]) | Supports emotion presets, `exaggeration`, `[laugh]`/`[chuckle]`/`[gasp]`/`[sigh]`/`[cough]` tags, `-16 LUFS`, and anchor lock (`reference.wav`). |
| **Seamless looping BGM** | `generate_music_track` (`ace_step_1_5` [MIT] or `procedural_music` [CC0]) | Generates BPM/key-aware stage tracks with equal-power loop crossfade (`-14 LUFS`), loop seam QA, and Godot 4 `.import` loop flags (`export_audio_pack`). |
| **Frame-timed SFX/hitboxes** | `get_animation_timeline` -> `set_animation_timeline` -> `export_animation_timeline_pack` | Attaches frame-accurate audio cues (volume/pitch variance), hitstop `frame_durations`, and normalized `hitbox`/`hurtbox` rects; exports `animation_events.json` + `animation_audio_sync.gd`. |

### Audio Suite & Animation Timeline Workflow (Slices 60–67)

- **VRAM mutual exclusion is automatic:** Every audio generation queued through `generate_sfx`, `generate_voice_line`, `batch_generate_dialogue`, or `generate_music_track` runs in Studio's single FIFO queue, calls ComfyUI `POST /free` first, runs one `studio-audio` model at a time, and finishes with `POST /unload` so Qwen/Wan never contend with audio weights on 16 GB VRAM.
- **Keep Voice Consistency Locked:** Create a persistent profile with `save_voice_identity(character_id=..., engine="qwen3_tts_voicedesign", voice_description=...)`, generate initial lines, and pin the best approved take as `reference.wav` via `lock_voice_anchor` (or Studio UI **Lock Voice Anchor**) so subsequent `generate_voice_line` / `batch_generate_dialogue` runs automatically clone the locked anchor across scripts.
- **Respect `license_tier`:** Every kit, take, and `audio_manifest.json` explicitly tags `commercial_indie`, `apache_2_0`, `mit`, `cc0_procedural`, or `non_commercial_research` (`tangoflux`). `export_audio_pack`, `export_scene_pack`, and `export_animation_timeline_pack` block `non_commercial_research` exports unless `allow_non_commercial=True` is explicitly set.
- **Bind Sound & Music to Gameplay:** Use `set_animation_timeline(target_type="job_animation"|"vfx_kit"|"directional_clip", ...)` for attack hit-frames and footsteps (`export_animation_timeline_pack`), and pass `entities=[...]` + `audio={"bgm_kit_id": ...}` + `collisions=[...]` to `create_scene` / `update_scene` so `scene_assembler` exports working Godot 4 collision shapes and `StageBGM`/`AmbientAudio` `AudioStreamPlayer` nodes alongside terrain.

### External Sprite-Sheet Hybrid Pipeline (Slice 69)

When external image generation authors multi-pose sprite sheets or individual cleaned frames, ingest them natively in one flow instead of importing frames one by one:
1. Call `import_sprite_sheet_animation(file_path=..., anim_name=..., cols=..., rows=..., frame_count=..., project_id=..., cleanup_preset="auto", anchor_mode="rear-foot", frame_durations_ticks=[...], phases=[...], preserve_sparse_alpha=...)` — or pass `sheets=[{file_path|image_b64, cols, rows, frame_count, ...}, ...]` to combine multiple sheets in order, or `frame_paths=[...]` / `frames_b64=[...]` for already-cleaned individual frames (uses adaptive alpha gutters, constant-scale registration, `strip_floor_shadow` on airborne clips, seeds `60 Hz` timelines, and bakes per-frame `frame_durations_ticks` directly into exported Godot `SpriteFrames` `.tres`, Aseprite JSON, and `.aseprite` files).
2. Inspect motion & face drift in one call via `render_animation_review(job_id=..., anim_name=..., layers=[...], include_face_strip=True, face_focus="auto", facing="right", include_video=True)` (supports synced multi-layer summon previews, connected-component leading-edge face crop tracking with `face_focus="auto"|"front"|"center"|[cx, cy, size]` and `facing="right"|"left"` for forward-leaning/caped poses, and normal/quarter-speed MP4s).
3. If dense grid cells (`<= 256px`) look soft next to `384–512px` assets, run `upscale_animation_frames(job_id=..., anim_name=..., scale_factor=2, mode="crisp_lanczos"|"ai_detail", target_cell_size=512, wait_for_gpu_s=60)`.
4. Wire hitboxes/audio via `set_animation_timeline` and export combined Godot 4 `SpriteFrames` via `export_character_pack(trim_atlas=True)`.

### Animation Frame Budget by Genre & Move (Slice 53)

Do **not** hardcode `8` or `16` frames for every sprite — size `target_frames` (`4..48`) and `fps` (`4..30`) to the game's genre and move weight. Omitting `target_frames` selects move-aware defaults (`hurt=6`, `idle=8`, `walk_cycle=10`, `attack=12`, `turn180=12`, `transition_one_way=12`, `death=14`, `walk_around=16`), and `batch_animate_sprites` accepts **per-item** `target_frames`, `fps`, `keyframes`, and `return_to_start` inside one shared Wan 2.2 GPU pass:

| Genre / Style | `fps` | Move Budgets (`target_frames`) | Notes |
|---|---|---|---|
| **16-bit RPG / Monster Battler** | `8–12` | `hurt` `6`, `idle` `6–8`, `walk_cycle` `8–10`, `attack` `10–12`, `death` `10–14` | Snappy, compact sheets (`4` cols), crisp pixel timing. |
| **Arcade Fighter (SF2 / SFA)** | `12–15` | `idle` `6–8`, light jab `6–8`, `walk_cycle` `8–12`, heavy strike/kick `12–16`, special `14–18`, `ko_knockdown` `12–16` | Use `attack` hit-stop `frameDurations` + `end_file` (`attack_pose`/`punch_strike`/`kick_strike`). |
| **Fluid Fighter / SF3 / Supers** | `15–24` | `idle` `10–16`, `walk_cycle` `12–16`, multi-hit combos & supers `20–48` | Pass ordered `keyframes` (`[windup, hit1, hit2, finish]`) so Wan 2.2 runs sequential `13–21`f FLF2V beats within 16 GB VRAM without drift; sheets auto-pack to `6`/`8` cols. |

## 3. Verified Gotchas (Do Not Repeat These Mistakes)

1. **`save_character_identity` before `character_id`:** Passing an unsaved `character_id` to `generate_directional_character` returns HTTP `404`. Either call `save_character_identity` first OR omit `character_id` and pass `source_job_id` + `source_file`.
2. **Never write negative words (`"NO tail"`, `"no horns"`) in positive prompts:** Image encoders attend to the noun (`tail`) and paint it anyway! Put unwanted nouns in negative locks / `negative_guardrails` and rely on entity-scoped `subject_type` + `subject_rules`.
3. **Flat-front orthographic props vs `top_down` camera drift:** Under `perspective: "top_down"` with empty `camera_notes`, Style Bible injects `"3/4 overhead game camera perspective"` and skews furniture `45°`. Set explicit straight-on `camera_notes` when generating `pixel_ortho_prop.json` batches, then restore if needed.
4. **Always verify `generate_world_kit` approval rules:** `export_world_kit(approved_only=true)` requires `tile_primary` to be approved even if you prefer `tile_variant_a` in your game's `ASSET_MANIFEST.json`.
5. **Do not poll in tight loops:** After queuing long GPU batches, call **`wait_for_job(job_id, timeout_s=120)`** instead of spamming `get_job_status` across multiple turns.
6. **Godot 4 zero-boilerplate exports (Slice 49):** Every Godot 4 export automatically emits valid `.png.import` sidecars (lossless 2D, `compress/normal_map=1`, `roughness/mode=5`, `detect_3d/compress_to=0`) and `texture_filter = 1` for pixel art. Pass `trim_atlas=True` to `export_pack` / `export_character_pack` for `50–65%` smaller MaxRects bin-packed atlases with native Godot 4 `AtlasTexture.margin` + `filter_clip = true`. Drop `integrations/godot4/addons/game_asset_studio_sync` (or `/api/integrations/godot4_plugin.zip`) into a Godot 4 project's `addons/` for 1-click SHA-256 live sync.
7. **Honest Slice 48–54 QA & Style Isolation gates:** `run_asset_qa` enforces action-specific minimum motion (`insufficient_action_motion`), foot sliding (`foot_x_slide`), backdrop horizontal wrap seams, aligned `pixelColors` (`48` default instead of `32`), and OKLab hero identity drift (`identity_mannequin_drift` forces immediate `fail` if a wooden mannequin or wrong species replaces the hero). Directional QA checks opposite `e-w` facing (`same_facing_e_w`) and `n-s` front/back head collapse (`north_south_face_collapse`). World Kit props automatically ignore pinned character/creature style refs (only `role="environment"` or `world_kit_id` refs apply), and `ko_knockdown` automatically strips standing-stance phrases from `subject_rules`. Always run `validate_export_pack` on exported Godot ZIPs.

## 4. Quota Discipline, Visual Inspection & Repair Loop

**Never burn unbounded quota or GPU hours on blind retries:**
- **Prove 1 vertical fighter/character slice first:** Before queuing 60–90 animations across a whole roster, prove 1 character (`idle`, `walk`, `low/crouch`, `attack`, `hurt`, `ko`, export & in-engine render) cleanly first.
- **Hard 2-retry cap per defect:** At most **1 initial generation + 2 targeted repairs** (`2` repairs total). If likeness, extra limbs, or crouch geometry still fails after 2 repairs, stop rerolling that recipe — change strategy (different reference, `ai_inpaint_preview` masked fix, or explicit authored pose sequence if approved by user) instead of chaining reference-of-reference edits that drift.
- **Freeze acceptable art promptly:** Never keep re-rolling minor portrait or optional pose polish while required core animations wait in the queue.
- **Keep waiting & review compact:** Call **`wait_for_job(job_id, timeout_s=120)`** (`ok`/`completed` is now `True` ONLY when `status == "complete"`) then **`get_job_contact_sheet(job_id)`** to inspect QA + thumbnails in one call; only open full-res sheets via `read_file` for faces, contacts, or uncertain frames.
- **Never approve by QA score alone:** `QA 100` can still have wrong facing, extra limbs, age drift, or an upright "crouch". Likewise, open gaps (bows, rings, spectral hair) can trigger false-positive hole warnings — keep valid art if visual review passes.
- **Deterministic repairs before GPU rerolls:**
  - **Wan BiRefNet pinholes in frames:** `apply_pixel_art_edit(..., ops={"fill_interior_holes": True}, apply_all_frames=True)` (skip if open negative space between legs/handles could bridge).
  - **Attack rebound/exposure-pop tail frames:** `refine_asset(target_type=..., source_id=..., item_id=..., drop_frames=[...], loop=False)` (note: omit `pixel_art_grid` when preserving an existing grid `0` HD pack).

## 5. Verification Checklist Before Finishing Any Game

- Every asset ID in `ASSET_MANIFEST.json` resolves to an approved exported PNG (zero `ColorRect`/`Polygon2D` stand-ins), and every required animation slot is installed (or explicitly documented if scope-reduced).
- Run `--import` first, then Godot headless automated suite (`--headless --script res://tests/... --quit-after 60`) with zero script/shader errors.
- Capture live OpenGL 3 screenshots (`--rendering-driver opengl3`) while Studio GPU inference is idle, visually inspect every PNG via `read_file` (plus short playback check for core animations), and verify HUD safe areas + cross-pose head-scale consistency.
- Rebuild and smoke-launch the final Windows `.exe` (`--export-release "Windows Desktop"`) *after* the last asset/UI change, and record exact job IDs, asset status, and friction in `DOGFOOD_LOG.md`.
