# GameAssetStudio Live Sync (Godot 4 EditorPlugin)

Zero-boilerplate incremental asset sync between **GameAssetStudio** (`http://127.0.0.1:8190`) and your Godot 4.2+ project.

## Why Use This?
- **No manual ZIP extraction or `AnimSheetLoader.gd` hacks:** Pulls PNG sprites, trimmed `AtlasTexture` `SpriteFrames` (`.tres`), `.tscn` scenes, tilesets, shaders, and pre-configured `.png.import` sidecars straight into `res://`.
- **SHA-256 Incremental Sync:** Only downloads files whose contents actually changed.
- **UID-Safe `.import` Sidecars:** Preserves existing Godot `uid="uid://..."` references on re-sync while applying lossless 2D / normal-map / pixel-art settings.
- **Instant Live Reload:** Automatically calls `EditorInterface.get_resource_filesystem().scan()` and `reimport_files(...)` so open scenes update immediately.

## Install (3 Steps)
1. Copy `addons/game_asset_studio_sync/` into your Godot project's `addons/` folder (or download it from `http://127.0.0.1:8190/api/integrations/godot4_plugin.zip`).
2. In Godot 4, open **Project -> Project Settings -> Plugins** and enable **GameAssetStudio Sync**.
3. Open the **AssetStudio** dock on the right, pick either an **Exported Pack** or a **Project Workspace**, and click **Sync Changed Assets** (or toggle **Auto-sync every 5s**).
