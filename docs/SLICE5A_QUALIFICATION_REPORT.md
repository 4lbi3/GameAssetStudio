# GameAssetStudio — Slice 5A Qualification Report

**Branch:** `slice5-projects-web-ui-kits` (branched from `main` after fast-forward merge of Slice 4 commit `1551853`)  
**Date:** 2026-11-22  
**Status:** PASS (Workspace persistence, 24 MCP tools, offline website-style UI, restart recovery, and browser responsiveness verified)

---

## 1. Slice 4 Merge & Scope Delivered in Slice 5A

- **Slice 4 fast-forward merge:** Confirmed `30/30` pre-merge `pytest` pass, merged `slice4-character-animation-quality` (`1551853`) cleanly into `main` with `--ff-only`, and pushed `origin/main`.
- **Persistent Project Workspaces (`studio_runtime/projects.py`):**
  - Stores atomic `output/projects/<project_id>/project.json` manifests preserving `name`, `description`, `default_profile`, `target_engine` (`godot4` | `unity` | `generic`), `perspective` (`2d_side` | `top_down` | `isometric` | `ui_hud`), `default_resolution` (`64..1024`), hex `palette`, `tags`, `references`, `linked_jobs`, `linked_characters`, and `notes`.
  - Strict `SAFE_ID_RE` + `.relative_to` traversal guards; non-destructive `delete_project` removes only project metadata and leaves generated jobs/sprites intact.
- **HTTP API & Auto-Linking (`studio_ui/server.py`):**
  - Added `GET/POST /api/projects`, `GET/PATCH/DELETE /api/projects/{project_id}`, `POST /api/projects/{project_id}/jobs`, `POST /api/projects/{project_id}/references`, `GET /api/projects/{project_id}/assets`, plus `projects` in `/api/state` and WebSocket `snapshot` / `projects_list` broadcasts.
  - Added optional `projectId` auto-linking across `/api/run/stills`, `/api/run/character_kit`, `/api/run/animate`, `/api/run/rerun`, and `/api/characters`, rejecting unknown `projectId` values with HTTP 400 before queueing.
  - Added `"approval_source"` (`"human"` vs `"agent"`) provenance alongside separated `"agent_recommendation"` advisories.
- **MCP Tool Parity (`studio_mcp/server.py`):**
  - Expanded from 18 to **24 tools** by adding `create_project`, `list_projects`, `get_project`, `update_project`, `link_job_to_project`, and `list_project_assets`, plus optional `project_id` on `generate_stills`, `generate_character_kit`, `animate_sprite`, and `save_character_identity`.
- **Offline Website-Style UI Redesign (`studio_ui/index.html`):**
  - Zero external CDN fonts/scripts; top navigation (`Create | Library | Compare | Projects`), active **Project Switcher** (`localStorage`-backed), and **`Simple | Advanced`** complexity toggle.
  - **Create:** Category-first cards (`Characters & Creatures`, `Items & Icons`, `Animations` active; `UI Kits` clearly badged `Slice 5B`; `Tilesets`, `Environments`, `VFX` disabled with `Coming Soon`). `Simple` hides raw seeds, CFG, logs, and profile internals; `Animations -> attack` exposes the 2-keyframe Target Impact Keyframe selector.
  - **Library:** Switch between `All Project Assets` across linked jobs and `Single Job`, live search, review/type filters, separated human vs `Agent:` advisory vs `QA` score pills, single-job or multi-job Godot 4 `.zip` pack export, lightbox preview, and reference pinning.
  - **Compare & Projects:** Side-by-side Asset A / Asset B inspection with QA metrics and workspace editor for style defaults, palette swatches, references, and linked jobs/characters.

---

## 2. Automated Verification (`pytest`)

- **Command:** `python -m pytest -v` (with live `game-asset-studio-ui` restarted on port `8190`)
- **Result:** **34 passed, 0 failed**
  - `tests/test_projects.py` (`3` unit tests: CRUD/idempotent links/references, non-destructive delete, strict validation & traversal guards)
  - `tests/test_mcp_and_api_integration.py` (`6` live stdio MCP + HTTP tests: 24-tool registry verification, malformed JSON HTTP 400 checks on all endpoints including project endpoints, project workspace lifecycle + `list_project_assets` + `approval_source` `"human"` vs `"agent"` separation, queue pause/cancel/remove, character pack export)
  - Existing QA, character identity, export format, and queue recovery suites (`25` tests) all passing with zero regressions.

---

## 3. Live Restart Persistence Verification (`creature_rpg`)

Created persistent workspace `creature_rpg` ("Creature Fusion RPG") via MCP, linked 8 existing verified Slice 3/4 jobs, linked 3 character identities (`iron_boar_v2`, `storm_owl_v2`, `moss_knight_v2`), and pinned 3 hero reference sprites, then ran `docker compose restart studio-ui` and queried `get_project` + `list_project_assets` over MCP stdio:

- `id`: `creature_rpg`, `target_engine`: `godot4`, `default_profile`: `hd2d_monster_sprite.json`, `default_resolution`: `384`, `palette`: `["#2E4057", "#E07A5F", "#F4D35E", "#81B29A"]`
- `linked_jobs`: `8` survived restart
- `linked_characters`: `3` survived restart
- `references`: `3` survived restart
- `list_project_assets`: `19` assets (`13` approved, `4` pending, `2` rejected) aggregated intact across all 8 jobs.

---

## 4. Browser Verification & Responsive Checks

Verified against live `http://127.0.0.1:8190/` in Playwright Chromium across `1440x900` desktop and `1024x800` narrow desktop (plus earlier `390x844` mobile check):

- **Console & Network Health:** `0` `console.error`, `0` uncaught `pageerror`, `0` HTTP `>= 400` responses across tracked loads.
- **Simple vs Advanced:** Confirmed `Simple` hides technical `.adv-only` controls (`#seedInput`, `#logBox`, `#profileEditorCard`) and shows `Slice 5B` / `Coming Soon` disabled category states; `Advanced` reveals full GPU telemetry, live log, seed/batch controls, and the Style Profile Editor.
- **Responsive Overflow (`1024x800`):** Verified `scrollWidth <= innerWidth` (`1009px` content width inside `1024px` viewport minus scrollbar) on all four tabs (`Create`, `Library`, `Compare`, `Projects`).
- **Image Containment Fix:** Initial check flagged `384x384` sprite images protruding below CSS-grid preview containers in `Library` and `Compare`; switched `.asset-thumb`, `.compare-stage`, `.preview-thumb-box`, `.ref-img-box`, and `.lb-img-wrap` to flex containers with `overflow: hidden` + `height: auto`, then hard-reloaded and confirmed `0` thumbnail overflows across all 19 `Library` cards and both `Compare` slots.

**Captured Host-Verified Evidence Screenshots (post-final UI fix):**
- `docs/evidence/slice5a/library_project_1440.png` — `Library` (`All Project Assets`, `19` linked assets, separated human/agent/QA badges, `Export Approved Pack (13)`)
- `docs/evidence/slice5a/projects_1440.png` — `Projects` (`Creature Fusion RPG` settings, palette, pinned references, linked jobs)

---

## 5. Scope Note & Next Step

- **Not in Slice 5A (honestly disabled in UI):** `UI Kits` (`Slice 5B`) and future categories (`Tilesets`, `Environments`, `VFX`) cannot be submitted yet and carry explicit disabled badges.
- **Next:** Implement **Slice 5B** — Godot 4 Dark-Fantasy UI-Kit Generator (button states, nine-slice frames, inventory slots, health/mana bars, panel styles, `ui_manifest.json`, `.tscn`/`.tres` export, and MCP parity).
