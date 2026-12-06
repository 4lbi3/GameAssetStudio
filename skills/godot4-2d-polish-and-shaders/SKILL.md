---
name: godot4-2d-polish-and-shaders
description: >-
  Godot 4.3+ / 4.6 2D visual polish, pixel-perfect scaling, TileMapLayer autotiling, Y-sorting,
  CanvasItem .gdshader effects (hit-flash, foliage wind sway, water shimmer, contact shadows,
  atmosphere), and game-feel juice (hitstop, trauma shake, squash-stretch, GPUParticles2D).
  Use when implementing any 2D game scene, tilemap, shader, camera, or combat feel in Godot 4.
---

# Godot 4 2D Visual Polish, Shaders & Game Feel

Modern Godot 4 2D recipes to make exported `GameAssetStudio` sprites and tiles look alive, grounded, and cohesive — full copy-ready `.gdshader` and `GameFeel.gd` code lives in [shaders_and_juice.md](./references/shaders_and_juice.md).

---

## 1. Choose the Right `project.godot` Display Setup

### Option 1A — Pixel-Perfect Setup (16-bit RPG / Retro Arcade)
Lock to ONE integer-divisible base resolution (`320×180`, `480×270`, or `640×360` with `Silkscreen` font and Nearest filtering):

```ini
[display]
window/size/viewport_width = 480
window/size/viewport_height = 270
window/size/window_width_override = 1280
window/size/window_height_override = 720
window/stretch/mode = "viewport"
window/stretch/aspect = "keep"
window/stretch/scale_mode = "integer" ; or "fractional"

[rendering]
textures/canvas_textures/default_texture_filter = 0 ; ProjectSettings: Nearest Neighbor globally
2d/snap/snap_2d_transforms_to_pixel = true
2d/snap/snap_2d_vertices_to_pixel = true
```

### Option 1B — HD Painted 2D / 2.5D Setup (SF4 Ink-and-Paint / Hand-Painted Action)
Use full HD canvas scaling and Linear filtering (`ProjectSettings default_texture_filter = 1`):

```ini
[display]
window/size/viewport_width = 1280
window/size/viewport_height = 720
window/stretch/mode = "canvas_items"
window/stretch/aspect = "keep"

[rendering]
renderer/rendering_method = "gl_compatibility"
textures/canvas_textures/default_texture_filter = 1 ; ProjectSettings: Linear for smooth HD paintings
```
*(Note: `ProjectSettings` filter indices `0=Nearest, 1=Linear` differ from `CanvasItem.TextureFilter` node enums!)*

- Set `Camera2D.process_callback = Camera2D.CAMERA2D_PROCESS_PHYSICS` and bound camera overscan + zoom-out cleanly when characters jump high so heads never touch top HUD bars.

---

## 2. Multi-Layer `TileMapLayer` & Y-Sort Scene Tree (Godot 4.3+)

Do **not** use deprecated Godot 3/4.0 `TileMap`; use stacked `TileMapLayer` nodes cleanly separated by depth:

```text
OverworldScene (Node2D)
├── GroundLayer (TileMapLayer)          # Seamless base grass / water / soil (z_index = -3)
├── PathAutotileLayer (TileMapLayer)    # 47-tile blob dirt/stone road from world_tileset.tres (z_index = -2)
├── DecorScatterLayer (TileMapLayer)    # Wildflowers, pebbles, small clover, grass tufts (z_index = -1)
├── YSortEntities (Node2D, y_sort_enabled = true)
│   ├── Player (CharacterBody2D, bottom-center shadow + sprite)
│   ├── NPCs...
│   ├── TallGrassClusters...            # Overlapping organic clusters (not spaced 5x2 grids!)
│   ├── Trees / Boulders / Signs        # Bottom-center anchor + contact shadow
├── AtmosphereCanvas (CanvasModulate / sunbeam overlay shader)
└── HUDLayer (CanvasLayer)              # Crisp pixel_crisp UI + Silkscreen pixel font + TextureFilter=NEAREST
```

---

## 3. Essential `.gdshader` & Juice Checklist

Every finished 2D game should apply at least:

1. **Contact Shadows (`contact_shadow.gdshader` or scaled dark-slate `Sprite2D`):** Attached under every character, monster, tree trunk, and rock (`z_index = -1` relative to entity) so nothing floats.
2. **Hit Flash & KO Dissolve (`hit_flash.gdshader`):** Brief `0.08s` pure-white flash (`flash_amount` uniform) on every attack hit + crisp wipe/dissolve or knockback settle on KO — never just static sprite flicker.
3. **Wind Sway on Foliage (`foliage_sway.gdshader`):** Applied cleanly to tall grass, trees, and flowers (`UV.y`-pinned so roots stay planted while tips sway gently in breeze) — makes an overworld feel 10× more alive even in stills/video.
4. **Ambient Particles (`GPUParticles2D` / `CPUParticles2D`):** Subtle drifting leaf/pollen motes in sunlit meadows, water sparkles near streams, footstep dust puffs when sprinting/landing, elemental hit sparks synced to VFX flipbooks.
5. **Combat Hitstop + Trauma Camera Shake + Squash-and-Stretch (`GameFeel.gd`):**
   - Brief `0.05–0.09s` hitstop (on crisp impact frame, NOT motion-blurred transition frames!).
   - Decaying trauma-squared `Camera2D.offset` shake on heavy/super hits.
   - `1.18×0.84` squash / `0.86×1.16` stretch `Tween` on lunges, landings, and Capture Orb bounces.
   - Crisp pixel bitmap damage/status popups rising with gravity arc.

---

## 4. Reusable Node-Based Combat Kit (`GodotCombatKit/addons/combat_kit`)

When building a 2D fighting or action-combat game in Godot 4, copy/enable `GodotCombatKit/addons/combat_kit` (`res://addons/combat_kit`) on Turn 1 instead of rewriting state machines and hitbox math from scratch:
- `MoveData.gd` (`Resource`): `startup_frames`, `active_frames`, `recovery_frames`, `damage`, `hitstop_s`, `hitbox_rect`, `hit_beats`, `cancel_into`.
- `InputBufferComponent.gd`: 8-frame button buffer, QCF/QCB motion detection, 10-frame SF3 forward-tap Parry window.
- `HitboxComponent.gd` & `HurtboxComponent.gd`: frame-driven hitbox rects with single-hit-per-beat guards.
- `FighterStateMachine.gd`, `CombatFeelComponent.gd`, `ContactShadow.gd`, `AIControllerComponent.gd`, `ProjectileComponent.gd`, plus `gl_compatibility`-safe `.gdshader` files.

> **Important `gl_compatibility` Spritesheet & Shader Rules:**
> - Do NOT put a trimmed `AtlasTexture` directly inside `CanvasTexture.diffuse_texture` alongside a custom `canvas_item` `.gdshader` — OpenGL 3 binds the entire packed sheet to `UV 0..1` and bleeds neighbor cells. Unpack each frame with `unpack_atlas_frame` into a standalone `ImageTexture` first (converting RGB/L8 sources to RGBA8 cleanly).
> - In custom `CanvasItem` `.gdshader` `light()` functions on Godot 4.6, `SPECULAR_SHININESS_TEXTURE` is not exposed inside `light()` — read `SPECULAR_SHININESS` directly instead, and mask arena/attack `PointLight2D`s onto fighter layers (`light_mask` / `range_item_cull_mask`) so lights don't wash out painted stage backdrops.
> - **Verification order:** Run `Godot --headless --import` before `--script ... --quit-after 60` so `class_name` scripts are cached; inspect logs for `SCRIPT ERROR` / shader errors (not just assertion counts); capture live `--rendering-driver opengl3` screenshots only while Studio GPU inference is idle; always rebuild the `.exe` after the final asset/UI change.

Full copy-ready code for every shader, `unpack_atlas_frame`, and `GameFeel` helper is in [shaders_and_juice.md](./references/shaders_and_juice.md).
