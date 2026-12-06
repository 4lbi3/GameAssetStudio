# GameAssetStudio — Slice 8A Qualification Report (Visual Refinement Workbench & Approval Provenance Hardening)

- **Predecessor Merged:** Fast-forward merged `slice7-worlds-and-vfx` (`b0245a2`) into `main` and pushed `origin/main`.
- **Branch:** `slice8a-workbench-and-hardening` (keep private; do not merge Slice 8A to `main` yet)
- **Status:** **PASS**
- **Qualification Date:** 2026-11-22
- **Automated Test Suite (`python -m pytest -v`):** **`49 passed in 24.03s`** (`0` failed, `0` skipped)
- **Workspace Isolation:** `git -C  status --short` clean (`0` uncommitted changes)

---

## 1. Scope Implemented

1. **Universal Non-Destructive Visual Refinement Workbench (`studio_runtime/refinement.py`):**
   - Works uniformly across **all 5 asset targets** (`job_still`, `job_animation`, `world_component`, `vfx_kit`, `ui_component`) without requiring GPU regeneration.
   - Supported operations (`normalize_refinement_ops` + `apply_image_refinements`):
     - Edge/Alpha polish: `alpha_erode_px` (`0..4px`), `alpha_threshold` (`0..240`), `defringe_strength` (`0..1.0`), `auto_center_trim`, `pad_margin`.
     - Color & style grading: HSV `hue_shift` (`-180°..+180°`), `saturation`, `brightness`, `contrast`, `pixel_snap_grid` (`0, 32, 48, 64, 96, 128`), and `palette_colors` (`4..64`).
     - Interactive canvas tools: freehand normalized `erase_strokes`, live Before/After split slider, Backdrop toggle (`Checker` / `Dark` / `Light`), and custom `pivot_x` / `pivot_y` (`0..1`) positioning.
     - Frame sequence editing (`job_animation`, `vfx_kit`): `trim_start`, `trim_end`, `drop_frames`, `fps`, `loop`, automatically repacking spritesheets, animated GIF previews, and re-running QA.
     - World autotile propagation: refining `tile_primary` or `tile_secondary` automatically rebuilds `atlas_autotile.png`, `tile_variant_a.png`, and `tile_variant_b.png` and re-runs seam QA.
   - Non-destructive backup under `_originals/`: `apply_target` preserves untouched originals on first edit so iterative refinements always compute cleanly from source pixels and `revert_target` restores byte-exact originals & metadata.

2. **Godot 4 Pivot Export Integration (`studio_runtime/export_formats.py`, `studio_ui/server.py`, `studio_runtime/vfx_kit_exporters.py`, `studio_runtime/world_kit_exporters.py`):**
   - Extended `build_godot_still_scene_tscn`, `build_godot_animated_scene_tscn`, and `build_godot_character_scene_tscn` with optional normalized `(pivot_x, pivot_y)` converted to exact `offset = Vector2((0.5 - px) * width, (0.5 - py) * height)` (preserving `bottom-center` default when unset).
   - Wired job/animation/VFX/world prop saved pivots directly into all Godot 4 `.tscn`/`.gd` exporters.

3. **Server-Enforced Human vs Agent Approval Provenance (`studio_ui/server.py`, `studio_mcp/server.py`):**
   - On `GET /`, the dashboard sets a per-process cryptographic `HttpOnly; SameSite=Strict` cookie (`gas_human_session`) whose secret is never exposed in `/api/state`, `/api/queue`, or MCP responses.
   - All 4 `/review` routes (`/api/jobs/{id}/review`, `/api/ui_kits/{id}/review`, `/api/world_kits/{id}/review`, `/api/vfx_kits/{id}/review`) derive actor provenance via `_resolve_review_actor`: caller-supplied `updatedBy="user"` / `"human"` values are ignored. Requests without the valid `HttpOnly` cookie or carrying `X-Studio-Actor: mcp_agent` are enforced as `approval_source = "agent"`; `/recommend` routes always record `"agent"`.
   - `studio_mcp/server.py` attaches `X-Studio-Actor: mcp_agent` to every HTTP call, reports `approval_provenance` in `get_studio_status`, and expands the MCP tool registry from `45` to **`48`** tools (`inspect_asset_workbench`, `refine_asset`, `revert_asset_refinement`).

4. **Dashboard Workbench Tab & Launchers (`studio_ui/index.html`):**
   - Added `#navWorkbenchBtn` (`Refine`) and `#viewWorkbench` (`354` unique HTML IDs, `0` duplicate IDs), one-click `Refine` launch buttons across Library, UI Kit, World Kit, and VFX editors, and clear `Human` / `Agent` approval provenance badges.

---

## 2. Verification & Evidence Results

- **Pytest Full Suite (`49 passed in 24.03s`, `0` failed, `0` skipped):**
  - `tests/test_workbench_and_provenance.py`: verifies every image operator, `apply_target`/`revert_target` across all 5 target types (including world autotile rebuild and VFX frame trimming), Godot 4 custom pivot math, and live HTTP cookie anti-spoofing across all 4 `/review` endpoints + `X-Studio-Actor: mcp_agent` guard + `/api/state` non-leakage.
  - `tests/test_mcp_and_api_integration.py`: verifies all **48** MCP tools, `inspect_asset_workbench` -> `refine_asset` -> `revert_asset_refinement` roundtrip, malformed JSON HTTP 400 guards on `/api/workbench/{preview,apply,revert}`, and cookie-jar human review flows alongside Slice 1–7 tests.
- **Non-Destructive Visual Refinement Evidence & Clean Revert:**
  - Verified live `/api/workbench/apply` + `/api/workbench/revert` on `mossy_ruins_world / prop_stone_lantern` (`hue_shift=135`, `alpha_erode_px=1`, `defringe_strength=0.7`, `pixel_snap_grid=64`, `palette_colors=24`, `pivot=(0.5, 0.92)`) and `plasma_burst_vfx` (`hue_shift=115`, `trim_end=1`, `drop_frames=[0]`, `fps=20` -> `8f` to `6f`), confirming byte-exact original restoration on revert (`LANTERN_WORKBENCH_REVERT_OK`, `VFX_WORKBENCH_REVERT_OK`).
- **Godot 4.7.2 Pivot Runtime Check:**
  - Verified exported `Sprite2D` scene with non-default `pivot=(0.25, 0.85)` at `256×256` (`--headless --import --quit` -> `RC: 0`, headless runtime -> `GODOT_PIVOT_RC: 0`, `GODOT_SPRITE_OFFSET=(64.0, -89.6) EXPECTED=(64.0, -89.6)`, `GODOT_PIVOT_OK`, `0` errors).
- **Playwright Live Dashboard & Cookie Check (`http://127.0.0.1:8190/`, `BROWSER_HOST_FACTS` verified):**
  - Confirmed `5/5` unique active nav tabs (`Create`, `Library`, `Compare`, `Refine`, `Projects`).
  - Clicked `#wkApproveAllBtn` in Chromium on `mossy_ruins_world`: confirmed all `8/8` cards displayed `approved · Human` via server-issued `HttpOnly` cookie.
  - Clicked `[data-wb-item="prop_stone_lantern"]` directly from World Kit Inspector: confirmed single `GET /api/workbench/inspect` (`200 OK`, `0` failed fetches, `0` JS/console errors), `#wbTargetBadge = Mossy Ruins World / Stone Lantern (256×256)`, interactive hue/erode preview (`200 OK`), 50% Before/After split, and `#wbCanvas` pivot click updating `#wbPivotLabel` to `Pivot: (0.50, 0.86) · Godot offset (0.0, -91.6)`.
  - Verified `0` horizontal overflow at `1024×800` (`html/body/main` width `1009 <= 1024`) and `1440×900` (`html/body/main` width `1425 <= 1440`).
- **Evidence Files:**
  - `docs/evidence/slice8a/slice8a_workbench_before_after.png` — Before/After + split + pivot comparison on `Stone Lantern` & `plasma_burst_vfx`
  - `docs/evidence/slice8a/dashboard_workbench_1440p.png` — Live Workbench screenshot showing Before/After split, pivot crosshair, and controls

---

## 3. Known Limitations & Issues Caught

- **Ephemeral Per-Process Session Secret:** `HUMAN_SESSION_SECRET` is generated in memory per `studio-ui` process restart; restarting the container requires reloading `GET /` cleanly to obtain a fresh `gas_human_session` cookie (already handled transparently on page refresh).
- **Same-Origin Local Trust Model:** Browser provenance relies on `HttpOnly; SameSite=Strict` cookie issuance from `GET /` on local workstation / Docker dashboard (`127.0.0.1:8190`) rather than multi-user password login accounts.
- **Defect Caught & Fixed During Playwright Check:** Initial browser test exposed an infinite recursion stack overflow when clicking card `Refine` buttons directly because `openWorkbenchTarget` invoked `setActiveView("workbench")` before populating `wbState.target`, causing `initWorkbenchSelectors()` to re-trigger `loadSelectedWorkbenchTarget()`. Reordering `wbState.target` assignment first eliminated the recursion completely and passed clean verification.
