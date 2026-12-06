---
name: 2d-game-art-direction
description: >-
  2D game visual craft, pixel-art cohesion, color-ramp discipline, grounding/shadows, level
  composition, and anti-AI-slop critique rules. Use alongside game-asset-studio whenever building
  a 2D game (especially pixel-art RPGs, fighters, platformers, or roguelikes) so finished
  screenshots look hand-crafted rather than AI-generated.
---

# 2D Game Art Direction & Anti-AI-Slop Rules

Every generated sprite, tile, backdrop, UI box, and screenshot must satisfy these **6 visual craft laws**. Technical pass rates (`validate_export_pack` / `QA 100`) do NOT excuse an AI-looking game.

> **Pick ONE Visual Track upfront and never mix them:**
> - **Track A — Pixel Art** (`320×180`, `480×270`, or `640×360`; `default_texture_filter = 0` Nearest)
> - **Track B — HD Painted / SF4 Ink-and-Paint** (`1280×720+`; `pixel_art_grid = 0`; `default_texture_filter = 1` Linear)

---

## Law 1 — Medium Cohesion (Zero "Mixels" or Style Clashes)

Mixing chunky pixel sprites with high-res AI paintings, smooth fonts, or thin vector borders — OR mixing blocky pixel cutouts into an HD painted fighter — is the #1 giveaway of an AI-made game.

- **Track A (Pixel Art):**
  - Lock **one** native game canvas resolution (`320×180` or `480×270` with `viewport` stretch mode, `default_texture_filter = 0`).
  - Match backdrop texels (`pixel_art_grid=320|480`, `pixel_colors=24..32`) and UI (`pixel_crisp` + `Silkscreen` font).
- **Track B (HD Painted / 2.5D Ink-and-Paint):**
  - Keep **`pixel_art_grid = 0`** across heroes, portraits, props, stages (`1280×720`), VFX (`pixel_crisp=false`), and normal/roughness maps; set `cell_size = 512` for HD sprite sheets.
  - Pair fighters with clean crisp ink contours, unified shading brightness (avoid shader double-multiplication), and smooth high-res fonts (`Anton` / `Barlow`).

---

## Law 2 — Curated Values, Consistent Anatomy & Likeness

- **Track A palette discipline:** Pass `pixel_colors=16` to `24` (max `32`) with cool indigo shadows and warm highlights.
- **Cross-pose proportion lock (critical for crouch / attack / jump):** Fit sprites by canonical head-to-heel landmarks and stable pixels-per-head, NEVER shrinking a character into their crouched bounding box so they look like a smaller person! Never rotate a standing PNG to fake a sweep.
- **Likeness, age & costume fidelity:** Keep faces, age, hairstyles, and signature props consistent between portraits, standing idles, and active moves (never invent unrequested glasses or drop signature belt/costume motifs). Review all cast portraits side-by-side at HUD and cut-in sizes before approval.
- **High figure-ground separation & readable hits:** Ensure limbs, faces, and impact VFX pop clearly against the stage without giant opaque explosions burying the fighters.
- **Avoid prompt traps:** Keep every prompt free of negative tokens (`"NO tail"`, `"no glasses"`); put exclusions strictly in negative prompts / `negative_guardrails`.

---

## Law 3 — Mandatory Grounding & Depth (Zero Floating Stickers)

AI sprites placed directly onto a canvas look like stickers pasted on wallpaper.

- **Contact shadows under EVERY grounded entity:**
  - *Track A (Pixel):* Flat soft-stepped dark-indigo pixel ellipse under feet (`alpha ~0.35`).
  - *Track B (HD Painted):* Smooth painted radial/foot-derived soft shadow patches hugging shoe/foot contacts, shrinking on jumps and suppressing cleanly on flat KOs.
- **Dedicated battle terrain / clear combat floor:** Never stand fighters in mid-air or on a distant horizon line; keep a clean foreground floor lane clearly below backdrop props/walls.
- **Strict Y-sorting (`y_sort_enabled = true`) + bottom-center pivot:** Anchor characters and props at their floor contact point cleanly.

---

## Law 4 — Organic Level Composition (Anti-Waffle / Anti-Polka-Dot)

AI-built maps fail most visibly on the ground and props: repeating square dirt blocks ("waffles"), evenly spaced polka-dot bushes, and wallpaper-border trees.

- **Inspect `tile_primary` and `tile_secondary` at `4×4` tiling:** If you can spot a repeating square grid, yellow waffle pattern, or diagonal pebble dots, reject and `reroll_world_component` immediately.
- **Organic clustered tall grass & foliage:** Never place encounter bushes in an empty `5×2` polka-dot grid with big gaps of flat green between them. Pack overlapping meadow/tall-grass clusters into organic crescent shapes and meadows bordered by wildflowers, pebbles, small grass tufts, cliff ledges, or wooden fences.
- **Break path monotony:** Use the 47-tile blob `TileMapLayer` autotile cleanly AND scatter 2–3 subtle ground detail decals (pebbles, clover, wildflowers, shadows under canopy edges) on a `DecorLayer` so paths and grass feel hand-painted.
- **Tree border variety:** Alternate 2+ tree sizes/tints or organic cluster shapes with irregular staggering rather than an exact pixel-identical row along all four screen edges.

---

## Law 5 — Authentic Genre UI (Anti-SaaS Dashboard)

Dark navy rounded boxes with razor-thin gold borders and smooth sans-serif fonts scream "AI-generated HTML/SaaS mockup."

- **Match UI craft to the game's era:**
  - *16-bit JRPG / Monster Battler:* Chunky beveled pixel frames (`2–3px` outer dark outline, warm cream/parchment or slate-blue inner bevel, subtle corner rivets), `Silkscreen` crisp pixel font with `1px` drop shadow, stepped HP/XP fill bars (no blurry gradients), cursor hand/arrow icon on hovered move.
  - *1987 Arcade Fighter:* High-contrast yellow/red chamfered pixel health bars draining inward toward bold bitmap `99` round timer, pixelated VS portrait frames, flashy KO stamp.
- **Breathing room & scannable hierarchy:** Give HUD cards generous inner padding (`10–14px` logical at low res, zero cramped single-pixel border grazing), keep overworld HUD minimal (small top-left party badge + compact prompt pill, freeing 85%+ of the screen for the world).

---

## Law 6 — Brutal Visual Critique Gate & Playback Check Before Passing

Inspect every captured `screenshots/*.png` via `read_file` (plus short core playback checks on idle/walk/attack/hurt/KO transitions) and **FAIL immediately** if you see any of these:
1. **Mixels or resolution mismatch** (pixel fonts/assets mixed into HD painted art, or HD paintings behind chunky pixel sprites).
2. **Head/body scale popping across poses** (crouching/attacking fighter shrinking smaller than standing idle, or likeness/age/costume drifting).
3. **Floating feet / zero contact shadow** or fighter clipping behind corner boundaries / overlapping HUD bars.
4. **HUD crowding or hard rectangular portrait crops** (move callouts grazing rage labels, modals cutting across bottom buttons, flat square portrait cut-ins).
5. **Waffle-grid dirt / polka-dot bushes / repetitive border-tree wallpaper** on tilemaps.
6. **Obscured silhouettes or motion-blurred attack peaks** (giant effects burying characters, or hitstop freezing a smeared transition frame instead of a crisp strike peak).

Fix the root art/shader/layout cause and re-capture until every screenshot and animation beat looks genuinely cohesive.
