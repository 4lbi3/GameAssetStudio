"""Engine-specific exporters for 2/4/8-Direction Character Packs (`godot4` unified SpriteFrames + CharacterBody2D & `generic` PNG/Aseprite JSON)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any
import zipfile

from PIL import Image

try:
    from studio_runtime import directional_character, engine_integrations, export_formats
except ImportError:
    import directional_character  # type: ignore[no-redef]
    import engine_integrations  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]

SUPPORTED_ENGINES = ("godot4", "unity", "generic")


def _gd_escape(text: Any) -> str:
    return str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def export_directional_character_pack(
    dir_root: Path,
    packs_root: Path,
    kit_id: str,
    *,
    target_engine: str = "godot4",
    approved_only: bool = False,
    godot_res_root: str = "",
    pack_name: str = "",
) -> dict[str, Any]:
    engine = str(target_engine or "godot4").strip().lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported target_engine {engine!r}; supported: {SUPPORTED_ENGINES}")

    kit = directional_character.get_directional_kit(dir_root, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Unknown directional character kit: {kit_id}")
    if kit.get("status") != "ready":
        raise ValueError(f"Directional character `{kit_id}` is not ready (status={kit.get('status')})")
    if approved_only and kit.get("review_state") != "approved":
        raise ValueError(f"Approved-only export requires `{kit_id}` to be human-approved")

    kdir = directional_character.safe_dir_kit_dir(dir_root, kit_id)
    slug = directional_character.sanitize_slug(pack_name or kit["id"])[:20].strip("_-") or "dirchar"
    ts_utc = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"{ts_utc}_{slug}_{engine}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug) if engine == "godot4" else None

    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    tex_files: list[str] = []
    aseprite_files: list[str] = []
    clips_for_tres: list[dict[str, Any]] = []

    turn_rel = kit.get("turnaround_sheet_file")
    if turn_rel and (kdir / turn_rel).is_file():
        dst = pack_dir / "textures" / "turnaround_sheet.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kdir / turn_rel, dst)
        tex_files.append("textures/turnaround_sheet.png")

    dir_tex_rels: dict[str, str] = {}
    for d_rec in kit.get("directions", []):
        src = (kdir / str(d_rec.get("file") or "")).resolve()
        if not src.is_file():
            continue
        rel = f"textures/directions/{src.name}"
        dst = pack_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        tex_files.append(rel)
        dir_tex_rels[d_rec["direction"]] = rel

    for clip in kit.get("clips", []):
        cname = str(clip["clip_name"])
        ssrc = (kdir / str(clip.get("sheet_file") or "")).resolve()
        jsrc = (kdir / str(clip.get("anim_json_file") or "")).resolve()
        if not ssrc.is_file() or not jsrc.is_file():
            continue
        srel = f"textures/animations/{ssrc.name}"
        sdst = pack_dir / srel
        sdst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ssrc, sdst)
        tex_files.append(srel)

        with Image.open(sdst) as sim:
            sheet_size = (int(sim.width), int(sim.height))
        aj = json.loads(jsrc.read_text(encoding="utf-8"))
        ase_rel = f"aseprite/{cname}_aseprite.json"
        (pack_dir / ase_rel).parent.mkdir(parents=True, exist_ok=True)
        (pack_dir / ase_rel).write_text(
            json.dumps(export_formats.build_aseprite_json(aj, sheet_size), indent=2),
            encoding="utf-8",
        )
        aseprite_files.append(ase_rel)

        clips_for_tres.append({
            "clip_name": cname,
            "sheet_rel_path": srel,
            "anim_json": aj,
        })

    # Guarantee an idle_<dir> fallback for every direction so standing still never plays walk_<dir> in place
    if dir_tex_rels:
        existing_clip_names = {c["clip_name"] for c in clips_for_tres}
        csz = int(kit.get("cell_size") or 256)
        for d, rel in dir_tex_rels.items():
            idle_name = f"idle_{d}"
            if idle_name not in existing_clip_names:
                clips_for_tres.append({
                    "clip_name": idle_name,
                    "sheet_rel_path": rel,
                    "anim_json": {
                        "name": idle_name,
                        "fps": int(kit.get("fps") or 12),
                        "loop": True,
                        "frames": [{"index": 0, "x": 0, "y": 0, "w": csz, "h": csz}],
                    },
                })

    engine_files: list[str] = []
    clip_names: list[str] = []
    if engine == "godot4":
        assert res_root is not None
        res_dir = pack_dir / "resources"
        scenes_dir = pack_dir / "scenes"
        res_dir.mkdir(parents=True, exist_ok=True)
        scenes_dir.mkdir(parents=True, exist_ok=True)

        tres_txt, clip_names = export_formats.build_godot_combined_spriteframes_tres(clips_for_tres, res_root)
        (res_dir / "character_directional_frames.tres").write_text(tres_txt, encoding="utf-8")
        engine_files.append("resources/character_directional_frames.tres")

        dmode = str(kit["direction_mode"])
        default_dir = "e" if dmode == "2dir" else "s"
        default_clip = f"idle_{default_dir}" if f"idle_{default_dir}" in clip_names else clip_names[0]
        csz = int(kit.get("cell_size") or 256)
        bottom_margin = round(csz * 0.08)
        foot_pivot_y = round((csz - float(bottom_margin)) / float(max(32, csz)), 4)
        off = export_formats._resolve_pivot_offset(csz, csz, "bottom-center", pivot_x=0.5, pivot_y=foot_pivot_y)
        assert off is not None
        px_line = "texture_filter = 1\n" if bool(kit.get("pixel_crisp", False)) else ""
        col_r = round(max(12.0, csz * 0.11), 1)
        col_y = -round(max(10.0, csz * 0.09), 1)

        (scenes_dir / "directional_character.gd").write_text(
            "\n".join([
                "extends CharacterBody2D",
                "",
                f'@export var direction_mode: String = "{dmode}"',
                "@export var move_speed: float = 280.0",
                "",
                "@onready var sprite: AnimatedSprite2D = $AnimatedSprite2D",
                "",
                f'var current_dir: String = "{default_dir}"',
                "var current_action: String = \"idle\"",
                "var _oneshot_active: bool = false",
                "",
                "func _ready() -> void:",
                "\tif sprite and not sprite.animation_finished.is_connected(_on_animation_finished):",
                "\t\tsprite.animation_finished.connect(_on_animation_finished)",
                "\t_update_anim()",
                "",
                "func _on_animation_finished() -> void:",
                "\tif _oneshot_active:",
                "\t\t_oneshot_active = false",
                '\t\tcurrent_action = "idle"',
                "\t\t_update_anim()",
                "",
                "static func vec_to_dir(v: Vector2, mode: String, prev_dir: String = \"s\") -> String:",
                "\tif v.length() < 0.05:",
                "\t\treturn prev_dir",
                '\tif mode == "2dir":',
                '\t\treturn "w" if v.x < 0.0 else "e"',
                '\tif mode == "4dir":',
                "\t\tif absf(v.x) >= absf(v.y):",
                '\t\t\treturn "w" if v.x < 0.0 else "e"',
                '\t\treturn "n" if v.y < 0.0 else "s"',
                "\tvar ang: float = atan2(v.y, v.x)",
                "\tvar oct: int = posmod(int(round(ang / (PI / 4.0))), 8)",
                '\tvar oct_names: Array = ["e", "se", "s", "sw", "w", "nw", "n", "ne"]',
                "\treturn str(oct_names[oct])",
                "",
                "func step_controller(input_dir: Vector2, _delta: float = 0.016) -> void:",
                "\tif input_dir.length() > 0.05:",
                "\t\tcurrent_dir = vec_to_dir(input_dir, direction_mode, current_dir)",
                "\t\tvelocity = input_dir.normalized() * move_speed",
                "\t\tif not _oneshot_active:",
                '\t\t\tcurrent_action = "walk"',
                "\telse:",
                "\t\tvelocity = Vector2.ZERO",
                "\t\tif not _oneshot_active:",
                '\t\t\tcurrent_action = "idle"',
                "\tmove_and_slide()",
                "\tif not _oneshot_active:",
                "\t\t_update_anim()",
                "",
                "func trigger_action(act: String = \"attack\") -> void:",
                "\tcurrent_action = act",
                '\t_oneshot_active = act not in ["idle", "walk", "run"]',
                "\t_update_anim()",
                "",
                "func _update_anim() -> void:",
                "\tif not sprite or not sprite.sprite_frames:",
                "\t\t_oneshot_active = false",
                "\t\treturn",
                '\tvar cand: StringName = StringName("%s_%s" % [current_action, current_dir])',
                "\tif sprite.sprite_frames.has_animation(cand):",
                "\t\tif sprite.animation != cand or not sprite.is_playing():",
                "\t\t\tsprite.play(cand)",
                "\t\treturn",
                "\t_oneshot_active = false",
                '\tvar fb_idle: StringName = StringName("idle_%s" % current_dir)',
                "\tif sprite.sprite_frames.has_animation(fb_idle):",
                "\t\tif sprite.animation != fb_idle or not sprite.is_playing():",
                "\t\t\tsprite.play(fb_idle)",
                "",
            ]),
            encoding="utf-8",
        )
        engine_files.append("scenes/directional_character.gd")

        (scenes_dir / "directional_character.tscn").write_text(
            f'''[gd_scene load_steps=4 format=3]

[ext_resource type="SpriteFrames" path="{res_root}/resources/character_directional_frames.tres" id="1_frames"]
[ext_resource type="Script" path="{res_root}/scenes/directional_character.gd" id="2_script"]

[sub_resource type="CircleShape2D" id="CircleShape2D_body"]
radius = {col_r}

[node name="DirectionalCharacter" type="CharacterBody2D"]
{px_line}script = ExtResource("2_script")

[node name="AnimatedSprite2D" type="AnimatedSprite2D" parent="."]
sprite_frames = ExtResource("1_frames")
animation = &"{default_clip}"
autoplay = "{default_clip}"
offset = Vector2({off[0]}, {off[1]})

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
position = Vector2(0, {col_y})
shape = SubResource("CircleShape2D_body")
''',
            encoding="utf-8",
        )
        engine_files.append("scenes/directional_character.tscn")
    elif engine == "unity":
        u_root = pack_dir / "unity" / "Assets" / "GameAssetStudio" / "Chars" / slug
        u_tex = u_root / "Textures"
        u_anim = u_root / "Animations"
        u_ed = pack_dir / "unity" / "Assets" / "Editor"
        u_tex.mkdir(parents=True, exist_ok=True)
        u_anim.mkdir(parents=True, exist_ok=True)
        u_ed.mkdir(parents=True, exist_ok=True)
        is_px = bool(kit.get("pixel_crisp", False))
        unity_clips: list[str] = []

        for clip in clips_for_tres:
            cname = str(clip["clip_name"])
            srel = str(clip["sheet_rel_path"])
            src = pack_dir / srel
            if not src.is_file():
                continue
            dst = u_tex / src.name
            shutil.copy2(src, dst)
            with Image.open(dst) as cim:
                sw, sh = cim.size
            aj = clip["anim_json"]
            frames = aj.get("frames") or []
            sguid = engine_integrations.deterministic_guid(f"dir:{kit['id']}:{cname}")
            meta_txt, fids = engine_integrations.build_unity_sprite_meta(
                sguid, width=sw, height=sh, frames=frames, ppu=100,
                pivot_x=0.5, pivot_y=0.90, pixel_crisp=is_px, sprite_prefix=cname,
            )
            (u_tex / f"{src.name}.meta").write_text(meta_txt, encoding="utf-8")
            anim_rel = f"unity/Assets/GameAssetStudio/Chars/{slug}/Animations/{cname}.anim"
            (pack_dir / anim_rel).write_text(
                engine_integrations.build_unity_anim_yaml(
                    cname, sguid, fids, fps=int(aj.get("fps") or 12), loop=bool(aj.get("loop", True)),
                ),
                encoding="utf-8",
            )
            tex_u_rel = f"unity/Assets/GameAssetStudio/Chars/{slug}/Textures/{src.name}"
            engine_files.extend([tex_u_rel, f"{tex_u_rel}.meta", anim_rel])
            unity_clips.append(cname)

        pascal = engine_integrations.safe_cs_identifier(f"ImportChar_{slug}", "ImportChar")
        cs_rel = f"unity/Assets/Editor/{pascal}.cs"
        (pack_dir / cs_rel).write_text(
            engine_integrations.build_unity_directional_controller_importer_cs(
                pascal, f"Tools/GameAssetStudio/Chars/{pascal}",
                asset_root=f"Assets/GameAssetStudio/Chars/{slug}",
                clip_names=unity_clips,
                direction_mode=str(kit.get("direction_mode") or "4dir"),
            ),
            encoding="utf-8",
        )
        engine_files.append(cs_rel)

    if engine == "godot4":
        assert res_root is not None
        import_sidecars = export_formats.write_godot_import_sidecars_for_pack(
            pack_dir,
            res_root,
            pixel_crisp=bool(kit.get("pixel_crisp", False)),
        )
        engine_files.extend(s for s in import_sidecars if s not in engine_files)

    manifest_out = {
        "schema_version": 1,
        "pack_id": pack_id,
        "kit_id": kit["id"],
        "name": kit["name"],
        "direction_mode": kit["direction_mode"],
        "directions": kit["directions_list"],
        "actions": kit["actions"],
        "clip_names": clip_names or [c["clip_name"] for c in clips_for_tres],
        "target_engine": engine,
        "godot_res_root": res_root,
        "spriteframes_path": f"{res_root}/resources/character_directional_frames.tres" if engine == "godot4" else None,
        "scene_path": f"{res_root}/scenes/directional_character.tscn" if engine == "godot4" else None,
        "engine_files": engine_files,
        "aseprite_files": aseprite_files,
        "texture_files": tex_files,
    }
    (pack_dir / "directional_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    if engine == "godot4":
        assert res_root is not None
        subpath = res_root[len("res://"):]
        (pack_dir / "GODOT_IMPORT_README.md").write_text(
            f"# {kit['name']} — Godot 4 Directional Character Pack ({kit['direction_mode']})\n\n"
            f"- **Expected Resource Path:** `{res_root}`\n"
            f"- **Unified SpriteFrames:** `{res_root}/resources/character_directional_frames.tres` ({len(clip_names)} clips)\n"
            f"- **Character Scene:** `{res_root}/scenes/directional_character.tscn`\n\n"
            f"Extract under `{subpath}/` in your Godot 4.3+ project.\n",
            encoding="utf-8",
        )
    else:
        (pack_dir / "IMPORT_README.md").write_text(
            f"# {kit['name']} — Generic Directional Character Pack ({kit['direction_mode']})\n\n"
            f"- **Directions:** {', '.join(kit['directions_list'])}\n"
            f"- **Clips Exported:** {len(clips_for_tres)} spritesheets + Aseprite JSONs\n",
            encoding="utf-8",
        )

    zip_path = packs_root / f"{pack_id}.zip"
    all_files = sorted(p for p in pack_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            arc = p.relative_to(pack_dir).as_posix()
            zf.write(p, arc, compress_type=export_formats.zip_compression_for(arc))

    return {
        "ok": True,
        "pack_id": pack_id,
        "kit_id": kit["id"],
        "target_engine": engine,
        "direction_mode": kit["direction_mode"],
        "clips_exported": len(clips_for_tres),
        "clip_names": clip_names or [c["clip_name"] for c in clips_for_tres],
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "manifest_path": f"output/packs/{pack_id}/directional_manifest.json",
        "files_count": len(all_files),
        "godot_files": engine_files if engine == "godot4" else [],
        "aseprite_files": aseprite_files,
        "engine_files": engine_files,
    }
