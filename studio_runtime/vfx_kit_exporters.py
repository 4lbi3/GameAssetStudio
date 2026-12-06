"""Engine-specific exporters for VFX flipbook kits (`godot4` SpriteFrames/AnimatedSprite2D + `generic` PNG/GIF/JSON)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any
import zipfile

from PIL import Image

try:
    from studio_runtime import engine_integrations, export_formats, vfx_kit
except ImportError:
    import engine_integrations  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]
    import vfx_kit  # type: ignore[no-redef]

SUPPORTED_ENGINES = ("godot4", "unity", "generic")


def _gd_escape(text: Any) -> str:
    return str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def build_godot_spriteframes_tres(
    res_root: str,
    kit: dict[str, Any],
    *,
    sheet_rel: str = "textures/sheet_vfx.png",
) -> str:
    fc = int(kit["frame_count"])
    fsz = int(kit["frame_size"])
    cols = int(kit["cols"])
    fps = float(kit.get("fps") or 16)
    loop_str = "true" if bool(kit.get("loop", False)) else "false"
    root_clean = res_root if res_root.endswith("://") else res_root.rstrip("/")
    sep = "" if root_clean.endswith("://") else "/"
    tex_path = f"{root_clean}{sep}{sheet_rel.lstrip('/')}"

    sub_lines: list[str] = []
    frame_entries: list[str] = []
    for i in range(fc):
        col = i % cols
        row = i // cols
        x = col * fsz
        y = row * fsz
        sub_id = f"AtlasTexture_{i}"
        sub_lines.extend([
            f'[sub_resource type="AtlasTexture" id="{sub_id}"]',
            'atlas = ExtResource("1_sheet")',
            f"region = Rect2({x}, {y}, {fsz}, {fsz})",
            "",
        ])
        frame_entries.append(
            "{\n"
            '"duration": 1.0,\n'
            f'"texture": SubResource("{sub_id}")\n'
            "}"
        )

    load_steps = fc + 2
    return (
        f'[gd_resource type="SpriteFrames" load_steps={load_steps} format=3]\n\n'
        f'[ext_resource type="Texture2D" path="{tex_path}" id="1_sheet"]\n\n'
        + "\n".join(sub_lines)
        + "[resource]\n"
        + 'animations = [{\n'
        + f'"frames": [{", ".join(frame_entries)}],\n'
        + f'"loop": {loop_str},\n'
        + '"name": &"effect",\n'
        + f'"speed": {fps:.1f}\n'
        + "}]\n"
    )


def _export_godot4_vfx_files(pack_dir: Path, res_root: str, kit: dict[str, Any]) -> list[str]:
    is_px = bool(kit.get("pixel_crisp", False))
    is_add = str(kit.get("blend_mode") or "additive") == "additive"
    pixel_filter_line = "texture_filter = 1\n" if is_px else ""

    res_dir = pack_dir / "resources"
    scenes_dir = pack_dir / "scenes"
    res_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir.mkdir(parents=True, exist_ok=True)

    (res_dir / "vfx_frames.tres").write_text(build_godot_spriteframes_tres(res_root, kit), encoding="utf-8")

    (scenes_dir / "vfx_demo.gd").write_text(
        "\n".join([
            "extends Node2D",
            "",
            "@onready var sprite: AnimatedSprite2D = $EffectSprite",
            "@onready var replay_btn: Button = $HUD/ReplayBtn",
            "@onready var info_label: Label = $HUD/InfoLabel",
            "",
            "func _ready() -> void:",
            "\treplay_btn.pressed.connect(replay)",
            "\tsprite.frame_changed.connect(_on_frame_changed)",
            '\tsprite.play(&"effect")',
            "\t_on_frame_changed()",
            "",
            "func _on_frame_changed() -> void:",
            f'\tinfo_label.text = "{_gd_escape(kit["name"])} · Frame %d / {kit["frame_count"]}" % (sprite.frame + 1)',
            "",
            "func replay() -> void:",
            "\tsprite.stop()",
            "\tsprite.frame = 0",
            '\tsprite.play(&"effect")',
            "\t_on_frame_changed()",
            "",
        ]),
        encoding="utf-8",
    )

    mat_sub = (
        '[sub_resource type="CanvasItemMaterial" id="CanvasItemMaterial_add"]\n'
        'blend_mode = 1\n\n'
        if is_add else ""
    )
    mat_attr = 'material = SubResource("CanvasItemMaterial_add")\n' if is_add else ""
    load_steps = 4 if is_add else 3
    zoom_scale = round(min(2.6, max(1.4, 420.0 / max(64, int(kit["frame_size"])))), 2)
    fsz = int(kit["frame_size"])
    px = kit.get("pivot_x")
    py = kit.get("pivot_y")
    offset_line = ""
    if px is not None and py is not None:
        ox = round((0.5 - float(px)) * fsz, 1)
        oy = round((0.5 - float(py)) * fsz, 1)
        offset_line = f"offset = Vector2({ox}, {oy})\n"

    (scenes_dir / "vfx_demo.tscn").write_text(
        f'''[gd_scene load_steps={load_steps} format=3]

[ext_resource type="SpriteFrames" path="{res_root}/resources/vfx_frames.tres" id="1_frames"]
[ext_resource type="Script" path="{res_root}/scenes/vfx_demo.gd" id="2_script"]

{mat_sub}[node name="VfxDemo" type="Node2D"]
{pixel_filter_line}script = ExtResource("2_script")

[node name="Backdrop" type="ColorRect" parent="."]
offset_right = 1920.0
offset_bottom = 1080.0
color = Color(0.05, 0.06, 0.09, 1)

[node name="EffectSprite" type="AnimatedSprite2D" parent="."]
{mat_attr}{offset_line}position = Vector2(960, 520)
scale = Vector2({zoom_scale}, {zoom_scale})
sprite_frames = ExtResource("1_frames")
animation = &"effect"
autoplay = "effect"

[node name="HUD" type="CanvasLayer" parent="."]

[node name="InfoLabel" type="Label" parent="HUD"]
offset_left = 24.0
offset_top = 20.0
offset_right = 760.0
offset_bottom = 52.0
theme_override_colors/font_color = Color(0.95, 0.96, 0.98, 1)
theme_override_font_sizes/font_size = 20
text = "{_gd_escape(kit['name'])} · {kit['effect_type']} · {kit['blend_mode']} · {kit['frame_count']} frames @ {kit['fps']} FPS"

[node name="ReplayBtn" type="Button" parent="HUD"]
offset_left = 24.0
offset_top = 64.0
offset_right = 180.0
offset_bottom = 102.0
text = "Replay Effect"
''',
        encoding="utf-8",
    )

    fc_v = int(kit["frame_count"])
    cols_v = int(kit["cols"])
    rows_v = int(kit["rows"])
    total_cells_v = max(1, cols_v * rows_v)
    anim_spd_v = round(fc_v / float(total_cells_v), 4) if total_cells_v > fc_v else 1.0

    (scenes_dir / "vfx_particles.tscn").write_text(
        f'''[gd_scene load_steps=4 format=3]

[ext_resource type="Texture2D" path="{res_root}/textures/sheet_vfx.png" id="1_sheet"]

[sub_resource type="CanvasItemMaterial" id="CanvasItemMaterial_part"]
{"blend_mode = 1\n" if is_add else ""}particles_animation = true
particles_anim_h_frames = {cols_v}
particles_anim_v_frames = {rows_v}
particles_anim_loop = {"true" if bool(kit.get("loop", False)) else "false"}

[sub_resource type="ParticleProcessMaterial" id="ParticleProcessMaterial_vfx"]
particle_flag_disable_z = true
gravity = Vector3(0, 0, 0)
anim_speed_min = {anim_spd_v}
anim_speed_max = {anim_spd_v}
anim_offset_min = 0.0
anim_offset_max = 0.0

[node name="VfxParticlesDemo" type="Node2D"]
{pixel_filter_line}
[node name="GPUParticles2D" type="GPUParticles2D" parent="."]
position = Vector2({round(960.0 + (0.5 - float(kit.get("pivot_x") or 0.5)) * int(kit.get("frame_size") or 128), 1)}, {round(520.0 + (0.5 - float(kit.get("pivot_y") or 0.5)) * int(kit.get("frame_size") or 128), 1)})
material = SubResource("CanvasItemMaterial_part")
amount = 1
lifetime = {round(max(0.25, fc_v / max(1.0, float(kit.get("fps") or 16))), 3)}
one_shot = {"false" if bool(kit.get("loop", False)) else "true"}
explosiveness = {0.2 if bool(kit.get("loop", False)) else 1.0}
process_material = SubResource("ParticleProcessMaterial_vfx")
texture = ExtResource("1_sheet")
''',
        encoding="utf-8",
    )

    return [
        "resources/vfx_frames.tres",
        "scenes/vfx_demo.gd",
        "scenes/vfx_demo.tscn",
        "scenes/vfx_particles.tscn",
    ]


def export_vfx_kit_pack(
    vfx_root: Path,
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
        raise ValueError(f"Unsupported export target_engine {engine!r}; supported: {SUPPORTED_ENGINES}")

    kit = vfx_kit.get_vfx_kit(vfx_root, kit_id)
    if kit is None:
        raise FileNotFoundError(f"Unknown VFX kit: {kit_id}")
    if kit.get("status") != "ready":
        raise ValueError("VFX kit is not ready to export yet")
    if approved_only and kit.get("review_state") != "approved":
        raise ValueError("Approved-only export requires human approval on the VFX kit first")

    kdir = vfx_kit.safe_vfx_dir(vfx_root, kit_id)
    slug = vfx_kit.sanitize_slug(pack_name or kit["id"])[:20].strip("_-") or "vfx"
    ts_utc = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"{ts_utc}_{slug}_{engine}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug) if engine == "godot4" else None

    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    tex_files: list[str] = []
    sheet_src = kdir / str(kit["sheet_file"])
    if sheet_src.is_file():
        (pack_dir / "textures").mkdir(parents=True, exist_ok=True)
        shutil.copy2(sheet_src, pack_dir / "textures" / "sheet_vfx.png")
        tex_files.append("textures/sheet_vfx.png")

    gif_src = kdir / str(kit["gif_file"])
    if gif_src.is_file():
        shutil.copy2(gif_src, pack_dir / "preview_vfx.gif")

    (pack_dir / "textures" / "frames").mkdir(parents=True, exist_ok=True)
    frame_dests: list[str] = []
    for rel in kit.get("frame_files", []):
        src = kdir / rel
        if src.is_file():
            dest_rel = f"textures/frames/{src.name}"
            shutil.copy2(src, pack_dir / dest_rel)
            frame_dests.append(dest_rel)
            tex_files.append(dest_rel)

    engine_files: list[str] = []
    if engine == "godot4":
        assert res_root is not None
        engine_files = _export_godot4_vfx_files(pack_dir, res_root, kit)
    elif engine == "unity" and (pack_dir / "textures" / "sheet_vfx.png").is_file():
        u_root = pack_dir / "unity" / "Assets" / "GameAssetStudio" / "VFX" / slug
        u_tex = u_root / "Textures"
        u_anim = u_root / "Animations"
        u_ed = pack_dir / "unity" / "Assets" / "Editor"
        u_tex.mkdir(parents=True, exist_ok=True)
        u_anim.mkdir(parents=True, exist_ok=True)
        u_ed.mkdir(parents=True, exist_ok=True)
        u_sh = u_tex / "sheet_vfx.png"
        shutil.copy2(pack_dir / "textures" / "sheet_vfx.png", u_sh)
        with Image.open(u_sh) as sim:
            sw, sh = sim.size
        fc = int(kit["frame_count"])
        fsz = int(kit["frame_size"])
        cols_v = int(kit["cols"])
        vframes = [
            {"name": f"effect_{i}", "x": (i % cols_v) * fsz, "y": (i // cols_v) * fsz, "w": fsz, "h": fsz}
            for i in range(fc)
        ]
        u_mat_dir = u_root / "Materials"
        u_mat_dir.mkdir(parents=True, exist_ok=True)
        px_v = float(kit["pivot_x"]) if kit.get("pivot_x") is not None else 0.5
        py_v = float(kit["pivot_y"]) if kit.get("pivot_y") is not None else 0.5
        sguid = engine_integrations.deterministic_guid(f"vfx:{kit['id']}:sheet")
        meta_txt, fids = engine_integrations.build_unity_sprite_meta(
            sguid, width=sw, height=sh, frames=vframes, ppu=100,
            pivot_x=px_v, pivot_y=py_v, pixel_crisp=bool(kit.get("pixel_crisp", False)), sprite_prefix="effect",
        )
        (u_tex / "sheet_vfx.png.meta").write_text(meta_txt, encoding="utf-8")
        anim_rel = f"unity/Assets/GameAssetStudio/VFX/{slug}/Animations/effect.anim"
        (pack_dir / anim_rel).write_text(
            engine_integrations.build_unity_anim_yaml(
                "effect", sguid, fids, fps=int(kit.get("fps") or 16), loop=bool(kit.get("loop", False)),
            ),
            encoding="utf-8",
        )
        is_add_v = str(kit.get("blend_mode") or "additive").lower() == "additive"
        src_blend = 5  # SrcAlpha
        dst_blend = 1 if is_add_v else 10  # One (additive) vs OneMinusSrcAlpha
        mat_rel = f"unity/Assets/GameAssetStudio/VFX/{slug}/Materials/{slug}_VFX.mat"
        (pack_dir / mat_rel).write_text(
            "\n".join([
                "%YAML 1.1",
                "%TAG !u! tag:unity3d.com,2011:",
                "--- !u!21 &2100000",
                "Material:",
                "  serializedVersion: 8",
                f"  m_Name: {slug}_VFX",
                "  m_Shader: {fileID: 4800000, guid: 933532a4fcc9baf4fa0491de14d08ed7, type: 3}",
                "  m_SavedProperties:",
                "    m_TexEnvs:",
                "    - _BaseMap:",
                f"        m_Texture: {{fileID: 2800000, guid: {sguid}, type: 3}}",
                "        m_Scale: {x: 1, y: 1}",
                "        m_Offset: {x: 0, y: 0}",
                "    - _MainTex:",
                f"        m_Texture: {{fileID: 2800000, guid: {sguid}, type: 3}}",
                "        m_Scale: {x: 1, y: 1}",
                "        m_Offset: {x: 0, y: 0}",
                "    m_Floats:",
                f"    - _SrcBlend: {src_blend}",
                f"    - _DstBlend: {dst_blend}",
                "    - _Surface: 1",
                f"    - _Blend: {2 if is_add_v else 0}",
                "    m_Colors:",
                "    - _BaseColor: {r: 1, g: 1, b: 1, a: 1}",
                "",
            ]),
            encoding="utf-8",
        )
        pascal = engine_integrations.safe_cs_identifier(f"ImportVFX_{slug}", "ImportVFX")
        cs_rel = f"unity/Assets/Editor/{pascal}.cs"
        rows_v = int(kit.get("rows") or 1)
        is_loop_v = bool(kit.get("loop", False))
        fps_v = max(1, int(kit.get("fps") or 16))
        life_v = round(max(0.25, fc / float(fps_v)), 3)
        total_cells_v = max(1, cols_v * rows_v)
        max_frac_v = round(max(0.0, float(max(1, fc) - 1) / float(total_cells_v)), 5)
        ps_cs = f'''#if UNITY_EDITOR
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

public static class {pascal}
{{
    private const string AssetRoot = "Assets/GameAssetStudio/VFX/{slug}";

    [MenuItem("Tools/GameAssetStudio/VFX/{pascal}")]
    public static void ImportAndBuildParticles()
    {{
        string texPath = AssetRoot + "/Textures/sheet_vfx.png";
        var importer = AssetImporter.GetAtPath(texPath) as TextureImporter;
        if (importer != null)
        {{
            var wantFilter = {"FilterMode.Point" if bool(kit.get("pixel_crisp", False)) else "FilterMode.Bilinear"};
            if (importer.filterMode != wantFilter)
            {{
                importer.filterMode = wantFilter;
                importer.SaveAndReimport();
            }}
        }}

        var go = new GameObject("{slug}_VFX", typeof(ParticleSystem));
        var ps = go.GetComponent<ParticleSystem>();
        var main = ps.main;
        main.duration = {life_v}f;
        main.startLifetime = {life_v}f;
        main.startSpeed = 0f;
        main.loop = {"true" if is_loop_v else "false"};
        main.playOnAwake = true;

        var emission = ps.emission;
        emission.enabled = true;
        emission.rateOverTime = 0f;
        emission.SetBursts(new[] {{ new ParticleSystem.Burst(0f, 1) }});

        var shape = ps.shape;
        shape.enabled = false;

        var texAnim = ps.textureSheetAnimation;
        texAnim.enabled = true;
        texAnim.mode = ParticleSystemAnimationMode.Grid;
        texAnim.numTilesX = {cols_v};
        texAnim.numTilesY = {rows_v};
        texAnim.animation = ParticleSystemAnimationType.WholeSheet;
        texAnim.cycleCount = 1;
        texAnim.frameOverTime = new ParticleSystem.MinMaxCurve(1f, AnimationCurve.Linear(0f, 0f, 1f, {max_frac_v}f));

        var psr = go.GetComponent<ParticleSystemRenderer>();
        var mat = AssetDatabase.LoadAssetAtPath<Material>(AssetRoot + "/Materials/{slug}_VFX.mat");
        if (mat != null)
        {{
            Shader partShader = Shader.Find("Universal Render Pipeline/Particles/Unlit") ?? Shader.Find("Particles/Standard Unlit");
            if (partShader != null) mat.shader = partShader;
            EditorUtility.SetDirty(mat);
            if (psr != null) psr.sharedMaterial = mat;
        }}

        string prefabPath = AssetRoot + "/{slug}_Particles.prefab";
        PrefabUtility.SaveAsPrefabAsset(go, prefabPath);
        Object.DestroyImmediate(go);
        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
        Debug.Log("[GameAssetStudio] Built Unity ParticleSystem Prefab: " + prefabPath);
    }}
}}
#endif
'''
        (pack_dir / cs_rel).write_text(ps_cs, encoding="utf-8")
        t_rel = f"unity/Assets/GameAssetStudio/VFX/{slug}/Textures/sheet_vfx.png"
        engine_files.extend([t_rel, f"{t_rel}.meta", anim_rel, mat_rel, cs_rel])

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
        "effect_type": kit["effect_type"],
        "blend_mode": kit["blend_mode"],
        "frame_count": kit["frame_count"],
        "frame_size": kit["frame_size"],
        "cols": kit["cols"],
        "rows": kit["rows"],
        "fps": kit["fps"],
        "loop": kit["loop"],
        "pixel_crisp": kit["pixel_crisp"],
        "target_engine": engine,
        "godot_res_root": res_root,
        "spriteframes_path": f"{res_root}/resources/vfx_frames.tres" if engine == "godot4" else None,
        "demo_scene_path": f"{res_root}/scenes/vfx_demo.tscn" if engine == "godot4" else None,
        "sheet_file": "textures/sheet_vfx.png",
        "frame_files": frame_dests,
        "engine_files": engine_files,
        "texture_files": tex_files,
    }
    (pack_dir / "vfx_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    if engine == "godot4":
        assert res_root is not None
        subpath = res_root[len("res://"):]
        (pack_dir / "GODOT_IMPORT_README.md").write_text(
            f"# {kit['name']} — Godot 4 VFX Flipbook Pack\n\n"
            f"- **Expected Resource Path:** `{res_root}`\n"
            f"- **SpriteFrames:** `{res_root}/resources/vfx_frames.tres`\n"
            f"- **Demo Scene:** `{res_root}/scenes/vfx_demo.tscn` (`blend_mode = {kit['blend_mode']}`)\n\n"
            f"Extract under `{subpath}/` in your Godot 4.3+ project.\n",
            encoding="utf-8",
        )
    elif engine == "unity":
        pascal = engine_integrations.safe_cs_identifier(f"ImportVFX_{slug}", "ImportVFX")
        (pack_dir / "IMPORT_README.md").write_text(
            f"# {kit['name']} — Unity 2D VFX Flipbook Pack\n\n"
            f"- **Target Engine:** Unity 2D / URP (`unity/Assets/GameAssetStudio/VFX/{slug}`)\n"
            f"- **Material & Blend Mode:** `Materials/{slug}_VFX.mat` (`blend_mode={kit['blend_mode']}`)\n"
            f"- **Spritesheet:** `{kit['cols']}x{kit['rows']}` grid (`{kit['frame_size']}x{kit['frame_size']}` per frame, pivot `({kit.get('pivot_x', 0.5)}, {kit.get('pivot_y', 0.5)})`)\n"
            f"- **Editor Setup:** Copy `unity/Assets/` into your Unity project and run `Tools/GameAssetStudio/VFX/{pascal}`.\n",
            encoding="utf-8",
        )
    else:
        (pack_dir / "IMPORT_README.md").write_text(
            f"# {kit['name']} — Generic VFX Flipbook Pack\n\n"
            f"- **Target Engine:** Generic PNG/GIF/JSON\n"
            f"- **Sprite Sheet:** `textures/sheet_vfx.png` (`{kit['cols']}x{kit['rows']}` grid, `{kit['frame_size']}x{kit['frame_size']}` per frame)\n"
            f"- **FPS / Loop:** `{kit['fps']} FPS`, `loop={kit['loop']}`, `blend_mode={kit['blend_mode']}`\n",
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
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "manifest_path": f"output/packs/{pack_id}/vfx_manifest.json",
        "files_count": len(all_files),
        "frames_exported": len(frame_dests),
        "godot_files": engine_files if engine == "godot4" else [],
        "engine_files": engine_files,
    }
