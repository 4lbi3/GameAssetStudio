# Slice 11 Qualification Report — Project-Wide Art Consistency

- **Branch:** `slice11-project-art-consistency` (branched from `main` @ `c09405d`)
- **Repository:** `JaySpiffy/GameAssetStudio` (private)
- **GPU Verified On:** NVIDIA GeForce RTX 5070 Ti (`16,303 MB` VRAM, local Docker ComfyUI + BiRefNet ONNX)
- **MCP Tool Surface:** 64 tools (`60 -> 64`)
- **Automated Test Suite:** `python -m pytest -v` -> **78 passed, 0 failed, 0 skipped** (`tests/test_slice11_style_consistency.py`: 6/6, `tests/test_mcp_and_api_integration.py`: 14/14 including `test_mcp_and_api_project_style_guide_and_consistency_lifecycle`, plus full regression suite)

---

## 1. Summary of Implemented Architecture

Slice 11 upgrades GameAssetStudio projects from passive metadata/folder groupings into reusable **Project Art Style Bibles** that automatically guide prompts, palettes, perspectives, outlines, style references, and cross-asset audits across generators:

1. **Project Style Bible & Multi-Category Reference Library (`studio_runtime/style_guide.py`, `studio_runtime/projects.py`):**
   - Persists normalized `style_guide` schemas (`enabled`, `art_direction`, `lighting`, `proportions`, `materials`, `line_style`, `shading_style`, `outline_px`, `outline_mode`, `outline_color`, `negative_guardrails`, `style_strength`, `use_style_references`, `palette_lock_strength`, `camera_notes`).
   - Extends `references` with `role` metadata, custom uploaded PNG references (`style_refs/*.png` via `save_project_style_reference_image`), and kit-backed reference resolution across studio jobs, characters, world kits, UI kits, VFX kits, and directional kits (`resolve_project_reference_paths`).
   - Maps hex project palettes to natural-language prompt phrases (`hex_to_color_phrase`) and compiles category-safe directives (`compile_style_directives`) so proportions/outlines apply only where geometrically appropriate (`still`, `character`, `directional`, `world_prop`, `ui_icon`) and never pollute seamless terrain tiles, backdrops, or VFX.
2. **Automatic Cross-Generator Injection:**
   - **Stills (`studio_ui/server.py` `/api/run/stills`):** Compiles `still` directives, overrides conflicting profile `stylePrefix`/`negativePrompt` entries (`rawPrompt: true`) when a Style Bible sets rendering rules, attaches resolved style references (`mode="style"`, `q4`, `ref1..ref3`), and passes `outlineOps`.
   - **World Kits (`scripts/generate_world_kit.py`, `studio_ui/server.py`):** Inherits `perspective` from the linked project when omitted and injects category-scoped `world_tile`, `world_backdrop`, and `world_prop` directives + `outlineOps` on cutout props.
   - **UI Kits (`scripts/generate_ui_kit.py`, `studio_ui/server.py`):** Derives nested `design_system["palette"]` tokens (`apply_project_ui_defaults`) and injects `ui_icon` / `ui_surface` directives + `outlineOps` on generated icons.
   - **VFX Kits (`scripts/generate_vfx_kit.py`, `studio_ui/server.py`):** Inherits `primary_color` / `secondary_color` from the project palette when omitted (`apply_project_vfx_defaults`) and injects `vfx` style directives into both keyframe synthesis and Wan 2.2 evolution.
   - **Directional Character Studio & AI Mask Inpainting (`scripts/generate_directional_character.py`, `studio_runtime/ai_inpaint.py`):** Injects project style directives, proportions, and cutout outlines into directional kits and staged local inpaint edits.
   - **Deterministic Cutout Outline Pass (`scripts/studio.py`):** Applies `_apply_cutout_outline` after BiRefNet segmentation in `_run_cutout_entry` when `outlineOps` is configured.
3. **Subject-First Style Prompting & Reference Clone Guard (`studio_runtime/style_guide.py`, `scripts/studio.py`):**
   - **Bug found during first live proof attempt (`20261123_003555_slice11_a2_props`):** With `harbor_courier` pinned as `ref1`, placing `"Match the exact rendering medium... of Image 1"` ahead of the target subject caused `Qwen-Image-Edit-2511` (`mode="style"`, `q4`, `cfg=1.0`) to ignore `"lighthouse_shrine"` (`seed=1102`) and clone the courier silhouette almost verbatim (`mask_iou=0.9606`, `union_rgb_sim=0.9446`), even though BiRefNet cutout QA reported `100/100`.
   - **Fix applied:** Reordered `inject_style_into_prompt`, `api_run_stills`, and `generate_world_kit.py` to put the target subject FIRST followed by `"Completely replace Image 1 with a brand-new subject..."`, and added `Phase C.5` in `scripts/studio.py` (`_compute_style_clone_metrics`, `_strip_image1_style_clause`) to automatically re-generate via `nvfp4` `concept` fallback whenever `mask_iou >= 0.78` and `union_rgb_sim >= 0.80`.
4. **Cross-Asset Consistency QA, HTTP Routes, MCP & Dashboard UI (`studio_ui/server.py`, `studio_mcp/server.py`, `studio_ui/index.html`):**
   - Added `/api/projects/{id}/style_guide` (`GET`/`PUT`), `/api/projects/{id}/style_references/upload` (`POST`), `/api/projects/{id}/style_refs/{filename}` (`GET`), and `/api/projects/{id}/consistency_qa` (`GET`).
   - Added 4 MCP tools (`get_project_style_guide`, `update_project_style_guide`, `upload_project_style_reference`, `run_project_consistency_qa`), bringing total MCP tools from 60 to 64, and omitted unset default `perspective`/`primary_color`/`secondary_color` parameters in MCP generation tools so project inheritance activates properly.
   - Added `#activeProjectStyleBanner` on the Create tab and the Project Art Style Bible editor, reference uploader, and Consistency Audit panel on the Projects tab.

---

## 2. Live RTX 5070 Ti GPU Proof Results

All GPU runs below executed via the live Docker UI API (`http://127.0.0.1:8190`) on `NVIDIA GeForce RTX 5070 Ti` (`16,303 MB` VRAM) using existing local models (`tier="lightning8"`).

### Project A — Multi-Category Cohesion (`coastal_cel_style_proj`)

- **Settings:** `perspective="top_down"`, `palette=["#1A2233", "#E86A33", "#F4C95D", "#3FA7D6", "#F7EFE2"]`, `shading_style="cel_shaded"`, `line_style="crisp_dark_ink"`, `outline_px=2`, `outline_mode="outer"`, `outline_color="#1A2233"`, `use_style_references=True`.

| Proof | Endpoint / Kit ID | Job ID | Wall Time | Key Verified Behaviors |
|---|---|---|---:|---|
| **A1** Still Hero | `POST /api/run/stills` (`harbor_courier`, seed `1101`) | `20261123_004539_slice11_a1_courier` | `80.44s` | `nvfp4` concept still with `2px #1A2233` outer outline; pinned to project as `role="character"`. |
| **A2** Ref-Guided Stills | `POST /api/run/stills` (`lighthouse_shrine` s`1102`, `supply_crate` s`1203`) | `20261123_004703_slice11_a2_props` | `218.24s` | Manifest verified: `stills[*].mode="style"`, `ref1` set to A1 courier, `defaults.outlineOps.outline_px=2`, `rawPrompt=True`. Subject-First prevented cloning directly (`lighthouse_shrine` `style_ref_mask_iou=0.6231`, `rgb_sim=0.7357`; `supply_crate` `0.5845`, `0.7266`; `style_clone_detected=False`). |
| **A3** World Kit | `POST /api/world_kits/generate` (`coastal_world_kit`, `perspective` omitted) | `20261123_005043_world_coastal_world_kit` | `324.62s` | Inherited `perspective="top_down"`. Generated `tile_primary` (`100/A`, seam delta `19.45`), `tile_secondary`, autotile/blob atlases, and cutout `prop_buoy`. |
| **A4** UI Kit | `POST /api/ui_kits/generate` (`coastal_ui_kit`, `preset="custom"`, 2 icons) | `20261123_005610_uikit_coastal_ui_kit` | `65.68s` | Derived `design_system["palette"]` tokens (`panel_bg_deep=#1A2233`, `panel_bg=#E86A33`, `panel_sub_bg=#3FA7D6`, `text_primary=#F7EFE2`, `vital_1=#E86A33`, `vital_2=#3FA7D6`, `vital_3=#F4C95D`) + generated `icon_compass` & `icon_scroll`. |
| **A5** VFX Kit | `POST /api/vfx_kits/generate` (`coastal_vfx_kit`, `generationMode="gpu_video"`, colors omitted) | `20261123_005840_vfx_coastal_vfx_kit` | `192.01s` | Inherited `primary_color=#E86A33` & `secondary_color=#F4C95D` from project palette; synthesized `assets/sheet_vfx.png` and evolved Wan 2.2 flipbook frames. |

- **Project A Consistency QA (`GET /api/projects/coastal_cel_style_proj/consistency_qa`):**
  - **Score:** `91/100` (**Grade `A`**), **`0` flagged** across **`11` inspected assets** spanning all **5 categories** (`still`, `ui_structural`, `vfx`, `world_prop`, `world_tile`), `median_luma=0.415`, `median_saturation=0.54`.
  - Per-asset scores ranged from `76` (`world:coastal_world_kit:tile_secondary`, `ΔRGB=71.12`) and `80` (`lighthouse_shrine`, `ΔRGB=66.32`) up to `95` (`prop_buoy`, `ΔRGB=44.47`), `91` (`vfx:coastal_vfx_kit`), and `100` on all 4 structural UI panels (`ΔRGB=14.67..23.3`).

### Project B — Controlled Cross-Style A/B (`neon_noir_style_proj`)

- **Settings:** `perspective="top_down"`, `palette=["#0B0F1A", "#1E293B", "#00E5FF", "#FF2E93", "#F8FAFC"]`, `shading_style="flat_vector"`, `line_style="rim_contrast"`, `outline_px=1`, `outline_mode="rim_light"`, `outline_color="#00E5FF"`, `use_style_references=False`.
- **B1 Proof (`20261123_010152_slice11_b1_neon_ab`, `99.59s`):** Executed the **exact same base prompts** (`harbor_courier` & `supply_crate`) and base seed `1101` (`nvfp4` concept batch, `gen_s=28.65s` each). Manifest verified `defaults.outlineOps = {"outline_px": 1, "outline_mode": "rim_light", "outline_color": "#00E5FF"}`.
- **Project B Consistency QA:** **`100/100` (Grade `A`)**, `2` stills inspected, `0` flagged (`ΔRGB=37.01` & `30.51`).

---

## 3. Honest Visual Inspection & Known Limitations

Every generated PNG across A1–A5, B1, and the assembled sheets was directly visually inspected:

- **What worked well visually:**
  - **Subject-First style transfer (`A2`):** Unlike the initial cloned output, `lighthouse_shrine_style_q4_s1102_rgba_384.png` rendered a coherent stone coastal shrine tower with dome, arched doorway, driftwood benches, brass beacon, and crisp `2px #1A2233` outline matching `harbor_courier` and `supply_crate`.
  - **World Prop & UI (`A3` `prop_buoy`, `A4`):** `prop_buoy.png` rendered a clean amber-glowing wooden harbor lantern post with `2px #1A2233` outline; `panel_tooltip.png`, `button_normal.png`, and `icon_compass.png` share exact navy/orange/cyan/gold harmony.
  - **Cross-Style A/B Divergence (`A` vs `B`):** Project B converted the exact same courier and crate inputs into dark obsidian-and-cyan/magenta sci-fi renders with crisp `1px #00E5FF` rim outlines.
- **Visual caveats & authoring lessons observed:**
  - **Literal object leakage from noun-heavy Style Bibles:** Project A's `art_direction` & `materials` included concrete objects (`"weathered driftwood"`, `"sandstone masonry"`, `"terracotta cloth"`), which bled into unrelated categories: `harbor_courier` A1 grew a driftwood branch behind his cloak, `tile_primary` formed diamond water cutouts, `tile_secondary` placed miniature boats/structures into water tiles, `icon_scroll` framed a miniature beach scene with driftwood bundles, and `coastal_vfx_kit` frames (`frame_02.png`, `sheet_vfx.png`) produced a 3×3 multi-object grid (driftwood bundles, lantern, woven cloth, splash rings) instead of a single centered radial burst. Similarly, Project B's `art_direction` (`"obsidian matte armor"`) pushed `supply_crate` B1 to sprout an armored torso/helmet behind the chest.
  - **Practical guidance:** Project Style Bibles work best when `art_direction` and `materials` describe **rendering medium, brushwork, contrast, light angle, and surface finish** rather than specific physical objects.
  - **Fallback path live trigger note:** Because Subject-First prompting succeeded directly on `lighthouse_shrine` (`mask_iou=0.6231`), `Phase C.5` concept fallback is verified by unit tests (`test_style_clone_guard_and_subject_first_prompting`) rather than triggered mid-run during the final live proof.
  - **UI panel palette heuristic note:** In `coastal_ui_kit`, `panel_window.png` received bright `#E86A33` as `panel_bg` because Project A's palette had only one dark shade (`#1A2233`), whereas `panel_tooltip.png` rendered `#1A2233`.

---

## 4. Browser Verification (`http://127.0.0.1:8190/`)

Verified live via Chromium Playwright across `1024×800` and `1440×900`:

- **Console Errors:** `0`
- **Failed Network Requests (`>= 400`):** `0` across 23 requests
- **Horizontal Overflow:** `0` at both `1024×800` (`1000px` layout width) and `1440×900` (`1425px` layout width)
- **Interactive Checks Passed:**
  - **Create View (`#activeProjectSel` -> `coastal_cel_style_proj`):** `#activeProjectStyleBanner` became visible showing `Style Bible Active: Sunlit Mediterranean coastal adventure 2D game art, crisp hand-i · 5 colors · 1 ref(s) · 2px outer outline` alongside the 5 palette swatches.
  - **Projects View (`coastal_cel_style_proj`):** `#epStyleArtDir`, `#epStyleOutlinePx="2"`, `#saveStyleGuideBtn`, `#uploadStyleRefBtn`, `#epRefsGrid` (`Harbor Courier` PNG HTTP `200`, `76×76` box), and live `#runProjConsistencyBtn` -> `#projConsistencyBox` (`Consistency Score: 91/100 (Grade A) · 11 asset(s) · 5 category(s) · 0 flagged` + all 11 rows) rendered cleanly.
  - Minor cosmetic UI notes observed: Projects view's left project-list column stays anchored near top when scrolling long details down, `scrollIntoView` aligns sections under the `59px` sticky header without scroll margin, and long Style Bible strings sit in single-line inputs.

---

## 5. Evidence Artifacts

- Multi-category cohesion showcase: [slice11_project_cohesion_sheet.png](evidence/slice11/slice11_project_cohesion_sheet.png)
- Cross-style A/B comparison: [slice11_cross_style_ab_sheet.png](evidence/slice11/slice11_cross_style_ab_sheet.png)
- Live dashboard Style Bible & Consistency Audit (`1440×900`): [dashboard_project_style_bible_1440p.png](evidence/slice11/dashboard_project_style_bible_1440p.png)
