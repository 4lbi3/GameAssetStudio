# Slice 16 & 17 Qualification Report — Multi-Engine Integrations, Deep Artistic QA & Reliability Hardening

**Branch:** `slice16-17-engines-and-qa-hardening` (off `a134e62`, **NOT merged into `main`**)  
**Test Verification:** **`99 passed in 82.22s` (`0 failed`, `0 skipped`)** (`python -m pytest -v`)  
**MCP Registry:** **`96` validated MCP tools** (`test_mcp_tool_registry_and_metadata_tools` + `test_mcp_and_api_slice16_and_17_lifecycle` passed)  
**HTML UI Check:** `621` unique element IDs (`0` duplicates)  
**Live Browser QA (`http://127.0.0.1:8190`):** Passed with `0` console errors, `0` page errors, `0` HTTP `>= 400` responses, and `0px` horizontal overflow (`1440×900` & `1024×800`)

---

## 1. Slice 16 — More Engine Integrations (`Unity 2D`, `LDtk 1.5.3`, `Tiled 1.10`, `Godot 4`)

### Core Module
- [engine_integrations.py](../studio_runtime/engine_integrations.py)
  - **`deterministic_guid(seed_key)` & `safe_cs_identifier(raw, fallback)`**: Reproducible 32-hex Unity GUIDs and C#-safe identifiers without keyword collisions or filesystem-path bloat (Windows `260`-char `MAX_PATH` safe slugs capped at `<= 20` characters).
  - **`build_unity_sprite_meta`**: Generates `fileFormatVersion: 2` `.png.meta` files supporting single sprites (custom pivot, PPU, 9-slice border) and sliced multi-sprite sheets (`spriteMode: 2`, cell/tile rects, pivot alignment, filterMode Point/Bilinear, secondary texture GUID linking).
  - **`build_unity_anim_yaml` & `build_unity_editor_importer_cs`**: Generates native `%YAML 1.1` `.anim` `AnimationClip` `m_PPtrCurves` keyframe assets and `#if UNITY_EDITOR` C# importer menu commands across kits and scenes.
  - **`build_ldtk_project_json`**: Exports valid **LDtk 1.5.3** `.ldtk` projects containing tileset definitions, IntGrid collision layers (`Solid`), Tile layers, and placed Entity instances (`PlayerSpawn`, Props, VFX triggers).
  - **`build_tiled_tsx_xml` & `build_tiled_tmx_xml`**: Exports valid **Tiled 1.10** `.tsx` tileset definitions (WangSets + collision metadata) and `.tmx` Orthogonal or Isometric maps with valid CSV tile layers and `<objectgroup>` Entity layers.

### Studio Exporter Integrations
- [world_kit_exporters.py](../studio_runtime/world_kit_exporters.py) — supports `godot4`, `unity`, `ldtk`, `tiled`, `generic`
- [scene_assembler.py](../studio_runtime/scene_assembler.py) — supports `godot4`, `unity`, `ldtk`, `tiled`, `generic`
- [directional_character_exporters.py](../studio_runtime/directional_character_exporters.py) — supports `godot4`, `unity`, `generic`
- [modular_character_exporters.py](../studio_runtime/modular_character_exporters.py) — supports `godot4`, `unity`, `generic`
- [vfx_kit_exporters.py](../studio_runtime/vfx_kit_exporters.py) — supports `godot4`, `unity`, `generic`
- [ui_kit_exporters.py](../studio_runtime/ui_kit_exporters.py) — supports `godot4`, `unity`, `generic`
- **Godot 4 Parity Preserved:** All `godot4` packs continue producing native `.tres` (`TileSet`, `SpriteFrames`, `Theme`), `.tscn`, `.gd` controllers, and pass automated schema validation (`format=3`, `load_steps`, `ExtResource`, `SubResource`).

---

## 2. Slice 17 — Deep Artistic QA, Project Snapshots & Automated Export Validation

### Deep Artistic & Readability QA
- [asset_qa.py](../studio_runtime/asset_qa.py)
  - **`analyze_gameplay_scale_readability` (`64×64` check):** Downsamples sprites to actual `64×64` gameplay scale, evaluates solid boundary pixels with true WCAG 2.1 sRGB linearization (`_srgb_to_linear_np`) and Euclidean RGB distance against game terrain backdrops (`readable`, `wcag_contrast_min`, `min_terrain_rgb_dist`, `silhouette_fill_64px`, `recommended_outline`), flagging `low_64px_terrain_contrast` when camouflaged.
  - **`detect_collage_multi_grid`:** Uses morphological closing, connected component labeling (`scipy.ndimage.label`), and transparent-gutter / uniform-divider-band analysis to catch accidental multi-panel sprite collages (`is_collage`, `panel_count_est`, `gutter_axes`, `collage_multi_grid`).
  - **`analyze_still_qa`:** Now accepts both file `Path` and in-memory `PIL.Image.Image` instances cleanly.
- [style_guide.py](../studio_runtime/style_guide.py)
  - Added cross-asset **`outline_edge_ratio`** (`outline_spread`, `outline_style_mismatch`) and **`subject_height_ratio`** (`height_spread`, `scale_proportion_mismatch`) consistency diagnostics across linked stills, directional sprites, world props, and modular characters (`linked_modular_characters`).

### Cryptographic SHA-256 Project Snapshots & Version Recovery
- [project_snapshots.py](../studio_runtime/project_snapshots.py)
  - **`create_project_snapshot`**: Creates atomic ZIP archives containing `project.json`, style references (`style_refs` & `style_references`), and linked kit manifests (`ui_layouts`, `ui_kits`, `world_kits`, `vfx_kits`, `directional_characters`, `modular_characters`, `scenes`, `studio_jobs`) with per-member SHA-256 checksum manifests.
  - **`restore_project_snapshot`**: Runs full `zipfile.testzip()` + verifies every archive entry against its recorded SHA-256 checksum **before writing disk** (aborting cleanly with `ValueError("Checksum mismatch ...")` on tampering), automatically creates a `pre_restore` safety backup of current state, and performs atomic `os.replace` writes.

### Multi-Engine Automated Export Pack Schema Validator
- [export_validator.py](../studio_runtime/export_validator.py)
  - **`validate_export_pack(zip_path)`**: Performs ZIP CRC integrity checks, JSON validity parsing, and cross-engine structural validation across:
    - **Godot 4:** `format=3`, `load_steps` arithmetic, declared vs used `ExtResource` & `SubResource` IDs, and `res://` target resolution inside the ZIP.
    - **Unity 2D:** `.png.meta` `fileFormatVersion: 2`, valid 32-hex GUIDs, `secondarySpriteTextures` GUID cross-referencing, `%YAML 1.1` `AnimationClip` `m_PPtrCurves`, and balanced C# braces (`UnityEditor`/`UnityEngine`).
    - **LDtk 1.5.3:** Schema structure (`jsonVersion`, `defs`, `levels`) and `tilesets[].relPath` image resolution.
    - **Tiled 1.10:** `.tsx` `<tileset>` + `<image>` existence, `.tmx` `<map>` + referenced `.tsx` resolution, and exact CSV layer cell count (`width * height`).

### HTTP API, MCP Tools & Dashboard Controls
- **HTTP Endpoints ([studio_ui/server.py](../studio_ui/server.py)):**
  - `GET/POST /api/projects/{project_id}/snapshots`
  - `POST /api/projects/{project_id}/snapshots/{snapshot_id}/restore`
  - `DELETE /api/projects/{project_id}/snapshots/{snapshot_id}`
  - `POST /api/packs/validate`
  - `POST /api/qa/deep_inspect`
- **MCP Tools ([studio_mcp/server.py](../studio_mcp/server.py)):** Added `create_project_snapshot`, `list_project_snapshots`, `restore_project_snapshot`, `delete_project_snapshot`, `validate_export_pack`, `run_deep_asset_qa` (`96` tools total), and expanded `target_engine` schemas on `export_ui_kit`, `export_world_kit`, `export_vfx_kit`, `export_modular_character`, `export_scene_pack`, and `export_directional_character`.
- **Dashboard UI ([studio_ui/index.html](../studio_ui/index.html)):** Added Unity / LDtk / Tiled engine options and buttons across UI Kits, World Kits, VFX Kits, Directional Characters, Modular Rigs, and Scenes; added `#exportValidateBtn` + `#exportValidateBadge` to `#exportBanner`; added `Outline spread` & `Scale spread` pills in Consistency Audit; added `Project Snapshots & Version Recovery` card (`#projSnapLabelInput`, `#projCreateSnapBtn`, `#projSnapshotsList` with `Restore` and `Delete`).

---

## 3. Visual & Live Browser Verification Evidence

Real Studio asset proofs and live Playwright browser captures are committed under [docs/evidence/slice16_17](./evidence/slice16_17):

1. [slice16_engine_integrations_proof.png](./evidence/slice16_17/slice16_engine_integrations_proof.png)
   - Real exported bundles of `mossy_ruins_world`, `mossy_ruins_adventure_demo`, and `moss_knight_8dir_v2` validated by `validate_export_pack`:
     - **Godot 4:** `VALID=True` (`106` schema checks passed)
     - **Unity 2D:** `VALID=True` (`131` schema checks passed)
     - **LDtk 1.5.3:** `VALID=True` (`4` schema checks passed)
     - **Tiled 1.10:** `VALID=True` (`8` schema checks passed)
2. [slice17_deep_qa_and_contrast_proof.png](./evidence/slice16_17/slice17_deep_qa_and_contrast_proof.png)
   - **64×64 Gameplay Readability:** Real Moss Knight over Mossy Ruins ground tile improves from `1.926 : 1` WCAG (`71.3` RGB dist) to **`4.605 : 1` WCAG (`184.6` RGB dist)** with a 3px warm highlight rim (`#FCE588`).
   - **Collage Gate:** Real `moss_knight_8dir_v2` turnaround strip detected as `is_collage=True`, `panels=8`, `axes=['vertical']`, flagged `['collage_multi_grid']`; single sprite passes (`is_collage=False`).
   - **SHA-256 Recovery Proof:** Real `creature_rpg` workspace snapshot (`31` linked files, `41,956` bytes ZIP) with per-entry SHA-256 digest verification.
3. [dashboard_slice16_engines_1440p.png](./evidence/slice16_17/dashboard_slice16_engines_1440p.png)
   - Live Scenes export of `Mossy Ruins Adventure Demo` to Tiled (`18` files) + live `#exportValidateBtn` verification displaying **`VALID · 8 checks (tiled)`**.
4. [dashboard_slice17_qa_snapshots_1440p.png](./evidence/slice16_17/dashboard_slice17_qa_snapshots_1440p.png)
   - Live Projects Consistency Audit on `Creature Fusion RPG` (`Consistency Score: 77/100 (Grade B)`, `50 asset(s)`, `Outline spread 0.833`, `Scale spread 0.302`) and toast confirmation `Created SHA-256 snapshot (31 files)` before cleanup.
