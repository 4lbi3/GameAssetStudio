"""Slice 16 — Unity 2D, LDtk 1.5, and Tiled 1.10 native format builders."""

from __future__ import annotations

import hashlib
import re
from typing import Any
from xml.sax.saxutils import quoteattr

try:
    from studio_runtime import export_formats
except ImportError:
    import export_formats  # type: ignore[no-redef]


def deterministic_guid(seed: str) -> str:
    """Return a deterministic 32-hex lowercase GUID compatible with Unity .meta files."""
    return hashlib.md5(str(seed).encode("utf-8")).hexdigest()


def safe_cs_identifier(raw: str, fallback: str = "ImportAsset") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "")).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"{fallback}_{cleaned}".strip("_")
    return cleaned[:48] or fallback


def build_unity_sprite_meta(
    guid: str,
    *,
    width: int,
    height: int,
    frames: list[dict[str, Any]] | None = None,
    ppu: int = 100,
    pivot_x: float = 0.5,
    pivot_y: float = 0.90,
    pixel_crisp: bool = False,
    sprite_border: tuple[int, int, int, int] = (0, 0, 0, 0),
    secondary_textures: list[tuple[str, str]] | None = None,
    sprite_prefix: str = "frame",
) -> tuple[str, list[int]]:
    """Generate a Unity TextureImporter .png.meta YAML for single or multi-sliced spritesheets."""
    px = round(max(0.0, min(1.0, float(pivot_x))), 4)
    # Godot / image space uses top-down Y (0.9 = feet near bottom); Unity sprite pivot uses bottom-up Y (0.1 = feet)
    py_unity = round(max(0.0, min(1.0, 1.0 - float(pivot_y))), 4)
    filter_mode = 0 if pixel_crisp else 1
    comp_mode = 0 if pixel_crisp else 1
    bl, bt, br, bb = (max(0, int(v)) for v in sprite_border)

    sec_lines = ["  secondarySpriteTextures: []"]
    if secondary_textures:
        sec_lines = ["  secondarySpriteTextures:"]
        for sname, sguid in secondary_textures:
            sec_lines.append(f"  - name: {sname}")
            sec_lines.append(f"    texture: {{fileID: 2800000, guid: {sguid}, type: 3}}")

    is_multi = bool(frames and len(frames) > 0)
    internal_ids: list[int] = []
    if not is_multi:
        internal_ids = [21300000]
        lines = [
            "fileFormatVersion: 2",
            f"guid: {guid}",
            "TextureImporter:",
            "  internalIDToNameTable: []",
            "  externalObjects: {}",
            "  serializedVersion: 13",
            "  mipmaps:",
            "    mipMapMode: 0",
            "    enableMipMap: 0",
            "  textureType: 8",
            "  spriteMode: 1",
            f"  spritePixelsToUnits: {max(1, int(ppu))}",
            f"  spritePivot: {{x: {px}, y: {py_unity}}}",
            f"  spriteBorder: {{x: {bl}, y: {bb}, z: {br}, w: {bt}}}",
            f"  filterMode: {filter_mode}",
            f"  textureCompression: {comp_mode}",
            "  alphaIsTransparency: 1",
            "  spriteMeshType: 1",
            *sec_lines,
            "  platformSettings: []",
            "",
        ]
        return ("\n".join(lines), internal_ids)

    assert frames is not None
    lines = [
        "fileFormatVersion: 2",
        f"guid: {guid}",
        "TextureImporter:",
        "  internalIDToNameTable:",
    ]
    sprite_blocks: list[str] = []
    h_tot = max(1, int(height))
    for i, fr in enumerate(frames):
        fid = 21300000 + i * 2
        internal_ids.append(fid)
        sname = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(fr.get("name") or f"{sprite_prefix}_{i}"))
        fx = max(0, int(fr.get("x") or 0))
        fy_top = max(0, int(fr.get("y") or 0))
        fw = max(1, int(fr.get("w") or fr.get("width") or 64))
        fh = max(1, int(fr.get("h") or fr.get("height") or 64))
        # Unity spriteSheet rect y=0 is bottom of texture
        fy_unity = max(0, h_tot - fy_top - fh)
        sp_px = px
        sp_py_unity = py_unity
        if fr.get("trimmed") or fr.get("sourceWidth") or fr.get("sourceHeight"):
            src_w = max(fw, int(fr.get("sourceWidth") or fw))
            src_h = max(fh, int(fr.get("sourceHeight") or fh))
            tx = int(fr.get("trimX", fr.get("marginLeft", 0)))
            ty = int(fr.get("trimY", fr.get("marginTop", 0)))
            pivot_y_top = max(0.0, min(1.0, float(pivot_y)))
            sp_px = round(max(0.0, min(1.0, (float(px) * float(src_w) - float(tx)) / max(1.0, float(fw)))), 4)
            sp_py_top = (pivot_y_top * float(src_h) - float(ty)) / max(1.0, float(fh))
            sp_py_unity = round(max(0.0, min(1.0, 1.0 - sp_py_top)), 4)
        lines.extend([
            "  - first:",
            f"      213: {fid}",
            f"    second: {sname}",
        ])
        sprite_blocks.extend([
            "    - serializedVersion: 2",
            f"      name: {sname}",
            "      rect:",
            "        serializedVersion: 2",
            f"        x: {fx}",
            f"        y: {fy_unity}",
            f"        width: {fw}",
            f"        height: {fh}",
            "      alignment: 9",
            f"      pivot: {{x: {sp_px}, y: {sp_py_unity}}}",
            f"      border: {{x: {bl}, y: {bb}, z: {br}, w: {bt}}}",
            "      outline: []",
            "      physicsShape: []",
            "      tessellationDetail: 0",
            f"      spriteID: {deterministic_guid(f'{guid}:{fid}:{sname}')}",
            f"      internalID: {fid}",
        ])

    lines.extend([
        "  externalObjects: {}",
        "  serializedVersion: 13",
        "  mipmaps:",
        "    mipMapMode: 0",
        "    enableMipMap: 0",
        "  textureType: 8",
        "  spriteMode: 2",
        f"  spritePixelsToUnits: {max(1, int(ppu))}",
        f"  spritePivot: {{x: {px}, y: {py_unity}}}",
        f"  filterMode: {filter_mode}",
        f"  textureCompression: {comp_mode}",
        "  alphaIsTransparency: 1",
        "  spriteSheet:",
        "    serializedVersion: 2",
        "    sprites:",
        *sprite_blocks,
        *sec_lines,
        "  platformSettings: []",
        "",
    ])
    return ("\n".join(lines), internal_ids)


def build_unity_anim_yaml(
    clip_name: str,
    sheet_guid: str,
    frame_internal_ids: list[int],
    *,
    fps: int = 12,
    loop: bool = True,
    frame_durations_s: list[float] | None = None,
) -> str:
    """Generate a Unity 2D SpriteRenderer .anim YAML AnimationClip referencing sliced sprite fileIDs."""
    rate = max(1, int(fps))
    ids = frame_internal_ids or [21300000]
    pptr_entries = []
    curve_keys = []
    use_var = bool(frame_durations_s and len(frame_durations_s) == len(ids))
    t_acc = 0.0
    for i, fid in enumerate(ids):
        t = round(t_acc if use_var else (i / float(rate)), 4)
        pptr_entries.append(f"  - {{fileID: {fid}, guid: {sheet_guid}, type: 3}}")
        curve_keys.extend([
            "    - serializedVersion: 2",
            f"      time: {t}",
            f"      value: {{fileID: {fid}, guid: {sheet_guid}, type: 3}}",
        ])
        if use_var and frame_durations_s is not None:
            t_acc += max(0.001, float(frame_durations_s[i]))
    stop_t = round(t_acc, 4) if use_var else round(len(ids) / float(rate), 4)

    lines = [
        "%YAML 1.1",
        "%TAG !u! tag:unity3d.com,2011:",
        "--- !u!74 &7400000",
        "AnimationClip:",
        "  m_ObjectHideFlags: 0",
        f"  m_Name: {clip_name}",
        "  serializedVersion: 7",
        "  m_Legacy: 0",
        "  m_Compressed: 0",
        f"  m_SampleRate: {rate}",
        "  m_WrapMode: 0",
        "  m_PPtrCurves:",
        "  - serializedVersion: 2",
        "    curve:",
        *curve_keys,
        "    attribute: m_Sprite",
        "    path: ",
        "    classID: 212",
        "    script: {fileID: 0}",
        "    flags: 2",
        "  m_AnimationClipSettings:",
        "    serializedVersion: 2",
        "    m_StartTime: 0",
        f"    m_StopTime: {stop_t}",
        f"    m_LoopTime: {1 if loop else 0}",
        "  m_ClipBindingConstant:",
        "    genericBindings:",
        "    - serializedVersion: 2",
        "      path: 0",
        "      attribute: 0",
        "      script: {fileID: 0}",
        "      typeID: 212",
        "      customType: 23",
        "      isPPtrCurve: 1",
        "      isIntCurve: 0",
        "    pptrCurveMapping:",
        *pptr_entries,
        "",
    ]
    return "\n".join(lines)


def build_unity_editor_importer_cs(
    class_name: str,
    menu_path: str,
    *,
    asset_root: str,
    clip_names: list[str] | tuple[str, ...] = (),
    is_world: bool = False,
    is_ui: bool = False,
    extra_json_rel: str = "",
) -> str:
    """Emit a self-contained compiling #if UNITY_EDITOR C# importer helper for GameAssetStudio bundles."""
    cls = safe_cs_identifier(class_name, "ImportGameAssetStudioPack")
    mpath = str(menu_path or f"Tools/GameAssetStudio/{cls}").replace('"', "'")
    root_esc = str(asset_root).replace('"', "'")
    json_esc = str(extra_json_rel).replace('"', "'")
    clips_list = ", ".join(f'"{str(c).replace(chr(34), "")}"' for c in clip_names[:32])
    kind_desc = "World" if is_world else ("UI" if is_ui else "SpriteAnimation")

    return f'''#if UNITY_EDITOR
using System.IO;
using UnityEditor;
using UnityEngine;

public static class {cls}
{{
    private static readonly string AssetRoot = "{root_esc}";
    private static readonly string ExtraManifest = "{json_esc}";
    private static readonly string[] ClipNames = new string[] {{ {clips_list} }};

    [MenuItem("{mpath}")]
    public static void ImportPack()
    {{
        if (Directory.Exists(AssetRoot))
        {{
            AssetDatabase.Refresh();
            foreach (string g in AssetDatabase.FindAssets("t:Texture2D", new[] {{ AssetRoot }}))
            {{
                string p = AssetDatabase.GUIDToAssetPath(g);
                AssetDatabase.ImportAsset(p, ImportAssetOptions.ForceUpdate);
            }}
        }}
        GameObject root = new GameObject("{cls}_{kind_desc}");
        if (!string.IsNullOrEmpty(ExtraManifest) && File.Exists(ExtraManifest))
        {{
            Debug.Log("Loaded GameAssetStudio manifest: " + ExtraManifest);
        }}
        if (ClipNames.Length > 0 && !{str(is_world or is_ui).lower()})
        {{
            root.AddComponent<SpriteRenderer>();
            Animator anim = root.AddComponent<Animator>();
            Debug.Log("Prepared {cls} with " + ClipNames.Length + " AnimationClips under " + AssetRoot + " (Animator: " + anim.name + ")");
        }}
        Debug.Log("Imported GameAssetStudio {kind_desc} bundle cleanly from " + AssetRoot);
    }}
}}
#endif
'''


def build_unity_directional_controller_importer_cs(
    class_name: str,
    menu_path: str,
    *,
    asset_root: str,
    clip_names: list[str] | tuple[str, ...],
    direction_mode: str = "4dir",
) -> str:
    """Emit a compiling #if UNITY_EDITOR C# importer that builds a 2D Freeform Directional AnimatorController + Prefab."""
    cls = safe_cs_identifier(class_name, "ImportDirectionalChar")
    mpath = str(menu_path or f"Tools/GameAssetStudio/{cls}").replace('"', "'")
    root_esc = str(asset_root).replace('"', "'")
    clips_list = ", ".join(f'"{str(c).replace(chr(34), "")}"' for c in clip_names[:128])
    dmode_esc = str(direction_mode or "4dir").replace('"', "'")

    return f'''#if UNITY_EDITOR
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

public static class {cls}
{{
    private static readonly string AssetRoot = "{root_esc}";
    private static readonly string DirectionMode = "{dmode_esc}";
    private static readonly string[] ClipNames = new string[] {{ {clips_list} }};

    private static readonly Dictionary<string, Vector2> CompassVectors = new Dictionary<string, Vector2>
    {{
        {{ "s",  new Vector2(0.0f, -1.0f) }},
        {{ "se", new Vector2(0.7071f, -0.7071f) }},
        {{ "e",  new Vector2(1.0f, 0.0f) }},
        {{ "ne", new Vector2(0.7071f, 0.7071f) }},
        {{ "n",  new Vector2(0.0f, 1.0f) }},
        {{ "nw", new Vector2(-0.7071f, 0.7071f) }},
        {{ "w",  new Vector2(-1.0f, 0.0f) }},
        {{ "sw", new Vector2(-0.7071f, -0.7071f) }}
    }};

    [MenuItem("{mpath}")]
    public static void ImportPack()
    {{
        if (Directory.Exists(AssetRoot))
        {{
            AssetDatabase.Refresh();
            foreach (string g in AssetDatabase.FindAssets("t:Texture2D", new[] {{ AssetRoot }}))
            {{
                string p = AssetDatabase.GUIDToAssetPath(g);
                AssetDatabase.ImportAsset(p, ImportAssetOptions.ForceUpdate);
            }}
        }}

        string controllerPath = $"{root_esc}/DirectionalController.controller";
        AnimatorController ctrl = AnimatorController.CreateAnimatorControllerAtPath(controllerPath);
        ctrl.AddParameter("MoveX", AnimatorControllerParameterType.Float);
        ctrl.AddParameter("MoveY", AnimatorControllerParameterType.Float);
        ctrl.AddParameter("Speed", AnimatorControllerParameterType.Float);
        ctrl.AddParameter("Attack", AnimatorControllerParameterType.Trigger);
        ctrl.AddParameter("Hurt", AnimatorControllerParameterType.Trigger);
        ctrl.AddParameter("Jump", AnimatorControllerParameterType.Trigger);

        var rootSm = ctrl.layers[0].stateMachine;
        var clipsByAction = new Dictionary<string, List<(string dir, AnimationClip clip)>>();
        foreach (string cname in ClipNames)
        {{
            int sep = cname.LastIndexOf('_');
            string act = sep > 0 ? cname.Substring(0, sep) : cname;
            string dir = sep > 0 ? cname.Substring(sep + 1) : "s";
            string animPath = $"{root_esc}/Animations/{{cname}}.anim";
            AnimationClip clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(animPath);
            if (clip == null) continue;
            if (!clipsByAction.ContainsKey(act)) clipsByAction[act] = new List<(string, AnimationClip)>();
            clipsByAction[act].Add((dir, clip));
        }}

        var stateMap = new Dictionary<string, AnimatorState>();
        foreach (var kv in clipsByAction)
        {{
            AnimatorState st = ctrl.CreateBlendTreeInController(kv.Key, out BlendTree tree);
            tree.name = kv.Key + "_BlendTree";
            tree.blendType = BlendTreeType.FreeformDirectional2D;
            tree.blendParameter = "MoveX";
            tree.blendParameterY = "MoveY";
            foreach (var item in kv.Value)
            {{
                Vector2 pos = CompassVectors.ContainsKey(item.dir) ? CompassVectors[item.dir] : new Vector2(0.0f, -1.0f);
                tree.AddChild(item.clip, pos);
            }}
            stateMap[kv.Key] = st;
        }}

        if (stateMap.TryGetValue("idle", out AnimatorState idleState))
        {{
            rootSm.defaultState = idleState;
            if (stateMap.TryGetValue("walk", out AnimatorState walkState))
            {{
                var toWalk = idleState.AddTransition(walkState);
                toWalk.hasExitTime = false;
                toWalk.AddCondition(AnimatorConditionMode.Greater, 0.1f, "Speed");
                var toIdle = walkState.AddTransition(idleState);
                toIdle.hasExitTime = false;
                toIdle.AddCondition(AnimatorConditionMode.Less, 0.1f, "Speed");
                if (stateMap.TryGetValue("run", out AnimatorState runState))
                {{
                    var toRun = walkState.AddTransition(runState);
                    toRun.hasExitTime = false;
                    toRun.AddCondition(AnimatorConditionMode.Greater, 0.6f, "Speed");
                    var toWalkBack = runState.AddTransition(walkState);
                    toWalkBack.hasExitTime = false;
                    toWalkBack.AddCondition(AnimatorConditionMode.Less, 0.6f, "Speed");
                }}
            }}
            else if (stateMap.TryGetValue("run", out AnimatorState runOnlyState))
            {{
                var toRunOnly = idleState.AddTransition(runOnlyState);
                toRunOnly.hasExitTime = false;
                toRunOnly.AddCondition(AnimatorConditionMode.Greater, 0.1f, "Speed");
                var toIdleFromRun = runOnlyState.AddTransition(idleState);
                toIdleFromRun.hasExitTime = false;
                toIdleFromRun.AddCondition(AnimatorConditionMode.Less, 0.1f, "Speed");
            }}
            foreach (var oneshot in new[] {{ ("attack", "Attack"), ("hurt", "Hurt"), ("jump", "Jump") }})
            {{
                if (stateMap.TryGetValue(oneshot.Item1, out AnimatorState actState))
                {{
                    var trig = rootSm.AddAnyStateTransition(actState);
                    trig.hasExitTime = false;
                    trig.AddCondition(AnimatorConditionMode.If, 0.0f, oneshot.Item2);
                    var ret = actState.AddTransition(idleState);
                    ret.hasExitTime = true;
                    ret.exitTime = 0.95f;
                }}
            }}
        }}

        EditorUtility.SetDirty(ctrl);
        AssetDatabase.SaveAssets();

        GameObject go = new GameObject("{cls}_DirectionalCharacter");
        go.AddComponent<SpriteRenderer>();
        Animator anim = go.AddComponent<Animator>();
        anim.runtimeAnimatorController = ctrl;
        string prefabPath = $"{root_esc}/{cls}_DirectionalCharacter.prefab";
        PrefabUtility.SaveAsPrefabAsset(go, prefabPath);
        Object.DestroyImmediate(go);
        Debug.Log("Imported GameAssetStudio Directional (" + DirectionMode + ") Controller & Prefab cleanly: " + prefabPath);
    }}
}}
#endif
'''


def _ldtk_bitmask_index(grid: list[list[int]], x: int, y: int) -> int:
    h = len(grid)
    w = len(grid[0]) if h else 0
    val = int(grid[y][x])
    if val != 1:
        return 15  # Full center tile for solid blocks / fallback
    mask = 0
    if y > 0 and grid[y - 1][x] == 1:
        mask |= 1
    if x + 1 < w and grid[y][x + 1] == 1:
        mask |= 2
    if y + 1 < h and grid[y + 1][x] == 1:
        mask |= 4
    if x > 0 and grid[y][x - 1] == 1:
        mask |= 8
    return mask


def _blob_47_tile_coord(grid: list[list[int]], x: int, y: int) -> tuple[int, int]:
    try:
        from studio_runtime import world_kit  # noqa: PLC0415
    except ImportError:
        import world_kit  # type: ignore[no-redef]
    h = len(grid)
    w = len(grid[0]) if h else 0
    if int(grid[y][x]) != 1:
        return world_kit.BLOB_47_COORDS.get(255, (7, 5))
    n = y > 0 and grid[y - 1][x] == 1
    e = x + 1 < w and grid[y][x + 1] == 1
    s = y + 1 < h and grid[y + 1][x] == 1
    w_ok = x > 0 and grid[y][x - 1] == 1
    ne = n and e and y > 0 and x + 1 < w and grid[y - 1][x + 1] == 1
    se = s and e and y + 1 < h and x + 1 < w and grid[y + 1][x + 1] == 1
    sw = s and w_ok and y + 1 < h and x > 0 and grid[y + 1][x - 1] == 1
    nw = n and w_ok and y > 0 and x > 0 and grid[y - 1][x - 1] == 1
    mask = (
        (world_kit.BLOB_N if n else 0)
        | (world_kit.BLOB_NE if ne else 0)
        | (world_kit.BLOB_E if e else 0)
        | (world_kit.BLOB_SE if se else 0)
        | (world_kit.BLOB_S if s else 0)
        | (world_kit.BLOB_SW if sw else 0)
        | (world_kit.BLOB_W if w_ok else 0)
        | (world_kit.BLOB_NW if nw else 0)
    )
    return world_kit.BLOB_47_COORDS.get(mask, world_kit.BLOB_47_COORDS.get(255, (7, 5)))


def build_ldtk_project_json(
    *,
    name: str,
    tile_size: int,
    perspective: str,
    tile_grid: list[list[int]],
    tileset_rel_path: str,
    tileset_px_size: tuple[int, int],
    entities: list[dict[str, Any]] | None = None,
    collisions: list[dict[str, Any]] | None = None,
    collision_enabled: bool = True,
    world_id: str = "world",
) -> dict[str, Any]:
    """Build a valid LDtk 1.5.3 JSON project with IntGrid collisions, Tile tileset, and Entity instances."""
    ts = max(16, int(tile_size))
    persp = str(perspective or "top_down").lower()
    h = len(tile_grid)
    w = len(tile_grid[0]) if h else 1
    tw, th = max(ts, int(tileset_px_size[0])), max(ts, int(tileset_px_size[1]))
    cols = max(1, tw // ts)
    tile_h = max(16, ts // 2) if persp == "isometric" and (th // max(1, cols)) <= max(16, ts // 2) else ts
    rows = max(1, th // tile_h)
    tile_count = cols * rows
    is_blob = tile_count >= 47

    intgrid_csv: list[int] = []
    tile_instances: list[dict[str, Any]] = []
    for y in range(h):
        for x in range(w):
            v = int(tile_grid[y][x]) if x < len(tile_grid[y]) else 0
            intgrid_csv.append(v if v in (0, 1, 2) else 0)
            if v in (1, 2):
                if is_blob:
                    if v == 2:
                        tx, ty = (cols - 1, rows - 1) if tile_count >= 48 else (7, 5)
                    else:
                        tx, ty = _blob_47_tile_coord(tile_grid, x, y)
                    tid = ty * cols + tx
                else:
                    tid = (tile_count - 1 if tile_count > 16 else 15) if v == 2 else _ldtk_bitmask_index(tile_grid, x, y)
                    tx = tid % cols
                    ty = tid // cols
                tile_instances.append({
                    "px": [x * ts, y * tile_h],
                    "src": [tx * ts, ty * tile_h],
                    "f": 0,
                    "t": tid,
                    "d": [y * w + x],
                    "a": 1,
                })

    entity_defs = [
        {"identifier": "PlayerSpawn", "uid": 201, "width": ts, "height": ts, "color": "#38BDF8", "fieldDefs": []},
        {"identifier": "WorldProp", "uid": 202, "width": ts, "height": ts, "color": "#34D399", "fieldDefs": []},
        {"identifier": "ActionVfx", "uid": 203, "width": ts, "height": ts, "color": "#F59E0B", "fieldDefs": []},
        {"identifier": "AmbientVfx", "uid": 204, "width": ts, "height": ts, "color": "#A78BFA", "fieldDefs": []},
        {"identifier": "loot_chest", "uid": 205, "width": ts, "height": ts, "color": "#F59E0B", "fieldDefs": []},
        {"identifier": "enemy", "uid": 206, "width": ts, "height": ts, "color": "#F87171", "fieldDefs": []},
        {"identifier": "hazard", "uid": 207, "width": ts, "height": ts, "color": "#FB7185", "fieldDefs": []},
        {"identifier": "portal", "uid": 208, "width": ts, "height": ts, "color": "#A78BFA", "fieldDefs": []},
        {"identifier": "npc", "uid": 209, "width": ts, "height": ts, "color": "#2DD4BF", "fieldDefs": []},
        {"identifier": "CollisionSolid", "uid": 210, "width": ts, "height": ts, "color": "#EF4444", "fieldDefs": []},
        {"identifier": "CollisionPlatform", "uid": 211, "width": ts, "height": ts, "color": "#38BDF8", "fieldDefs": []},
        {"identifier": "CollisionHazard", "uid": 212, "width": ts, "height": ts, "color": "#F59E0B", "fieldDefs": []},
    ]
    ent_uid_map = {e["identifier"]: e["uid"] for e in entity_defs}
    ent_instances: list[dict[str, Any]] = []
    for idx, ent in enumerate(entities or []):
        etype = str(ent.get("entity_type") or ent.get("type") or "WorldProp")
        gx = float(ent.get("cell_x") if ent.get("cell_x") is not None else ent.get("x", 2))
        gy = float(ent.get("cell_y") if ent.get("cell_y") is not None else ent.get("y", 2))
        finst = [
            {"__identifier": "asset_id", "__type": "String", "__value": str(ent.get("id") or etype)},
        ]
        if ent.get("entity_type"):
            finst.append({"__identifier": "entity_type", "__type": "String", "__value": str(ent["entity_type"])})
            finst.append({"__identifier": "hp", "__type": "Int", "__value": int(ent.get("hp", 0))})
            finst.append({"__identifier": "loot", "__type": "String", "__value": str(ent.get("loot") or "")})
            finst.append({"__identifier": "trigger_event", "__type": "String", "__value": str(ent.get("trigger_event") or "")})
        ent_instances.append({
            "__identifier": etype if etype in ent_uid_map else "WorldProp",
            "__grid": [int(round(gx)), int(round(gy))],
            "__pivot": [0.5, 0.9],
            "__tags": [],
            "__tile": None,
            "iid": deterministic_guid(f"{world_id}:ent:{idx}:{etype}:{gx}:{gy}"),
            "defUid": ent_uid_map.get(etype, 202),
            "px": [int(round(gx * ts + ts * 0.5)), int(round(gy * tile_h + tile_h * 0.9))],
            "width": ts,
            "height": ts,
            "fieldInstances": finst,
        })
    col_def_map = {"solid": ("CollisionSolid", 210), "platform": ("CollisionPlatform", 211), "hazard": ("CollisionHazard", 212)}
    for idx, col in enumerate(collisions or []):
        ckind = str(col.get("kind") or "solid").strip().lower()
        cident, cuid = col_def_map.get(ckind, ("CollisionSolid", 210))
        cx = max(0, int(col.get("x", 0)))
        cy = max(0, int(col.get("y", 0)))
        cw = max(1, int(col.get("w", 1)))
        ch = max(1, int(col.get("h", 1)))
        ent_instances.append({
            "__identifier": cident,
            "__grid": [cx, cy],
            "__pivot": [0.0, 0.0],
            "__tags": ["collision", ckind],
            "__tile": None,
            "iid": deterministic_guid(f"{world_id}:col:{idx}:{ckind}:{cx}:{cy}:{cw}:{ch}"),
            "defUid": cuid,
            "px": [cx * ts, cy * tile_h],
            "width": cw * ts,
            "height": ch * tile_h,
            "fieldInstances": [
                {"__identifier": "collider_id", "__type": "String", "__value": str(col.get("id") or f"col_{idx}")},
                {"__identifier": "collider_kind", "__type": "String", "__value": ckind},
            ],
        })

    level_iid = deterministic_guid(f"{world_id}:level_0")
    return {
        "__header__": {"fileType": "LDtk Project JSON", "app": "GameAssetStudio", "schema": "1.5.3"},
        "jsonVersion": "1.5.3",
        "appBuildId": 1,
        "worldGridWidth": w * ts,
        "worldGridHeight": h * tile_h,
        "worldLayout": "Free",
        "defaultLevelWidth": w * ts,
        "defaultLevelHeight": h * tile_h,
        "defaultPivotX": 0.5,
        "defaultPivotY": 0.9,
        "defaultGridSize": ts,
        "bgColor": "#0E131B" if persp != "side_scroller" else "#162436",
        "defs": {
            "layers": [
                {
                    "__type": "Entities",
                    "identifier": "Entities",
                    "uid": 103,
                    "gridSize": ts,
                    "displayOpacity": 1.0,
                },
                {
                    "__type": "Tiles",
                    "identifier": "GroundTiles",
                    "uid": 102,
                    "gridSize": ts,
                    "tilesetDefUid": 1,
                    "displayOpacity": 1.0,
                },
                {
                    "__type": "IntGrid",
                    "identifier": "Collision",
                    "uid": 101,
                    "gridSize": ts,
                    "displayOpacity": 0.65 if collision_enabled else 0.0,
                    "intGridValues": [
                        {"value": 1, "identifier": "Ground", "color": "#2DD4BF"},
                        {"value": 2, "identifier": "SolidWall", "color": "#F87171"},
                    ],
                },
            ],
            "entities": entity_defs,
            "tilesets": [
                {
                    "__cWid": cols,
                    "__cHei": rows,
                    "uid": 1,
                    "identifier": export_formats.to_pascal_node_name(name) or "WorldTileset",
                    "relPath": tileset_rel_path,
                    "pxWid": tw,
                    "pxHei": th,
                    "tileGridSize": ts,
                    "spacing": 0,
                    "padding": 0,
                }
            ],
            "enums": [],
            "externalEnums": [],
            "levelFields": [],
        },
        "levels": [
            {
                "identifier": "Level_0",
                "iid": level_iid,
                "uid": 1000,
                "worldX": 0,
                "worldY": 0,
                "pxWid": w * ts,
                "pxHei": h * ts,
                "layerInstances": [
                    {
                        "__identifier": "Entities",
                        "__type": "Entities",
                        "__cWid": w,
                        "__cHei": h,
                        "__gridSize": ts,
                        "layerDefUid": 103,
                        "entityInstances": ent_instances,
                    },
                    {
                        "__identifier": "GroundTiles",
                        "__type": "Tiles",
                        "__cWid": w,
                        "__cHei": h,
                        "__gridSize": ts,
                        "__tilesetDefUid": 1,
                        "__tilesetRelPath": tileset_rel_path,
                        "layerDefUid": 102,
                        "gridTiles": tile_instances,
                    },
                    {
                        "__identifier": "Collision",
                        "__type": "IntGrid",
                        "__cWid": w,
                        "__cHei": h,
                        "__gridSize": ts,
                        "layerDefUid": 101,
                        "intGridCsv": intgrid_csv,
                    },
                ],
            }
        ],
    }


def build_tiled_tsx_xml(
    *,
    name: str,
    tile_size: int,
    image_rel_path: str,
    image_w: int,
    image_h: int,
    collision_enabled: bool = True,
    perspective: str = "top_down",
) -> str:
    """Build a Tiled 1.10 .tsx XML tileset definition with WangSets and optional solid collision box."""
    ts = max(16, int(tile_size))
    tw = max(ts, int(image_w))
    th = max(ts, int(image_h))
    cols = max(1, tw // ts)
    persp = str(perspective or "top_down").lower()
    iso_row_h = max(16, ts // 2)
    tile_h = iso_row_h if (persp == "isometric" and (th // max(1, (th // iso_row_h))) <= iso_row_h and th % ts != 0 or (persp == "isometric" and th <= 4 * iso_row_h + 4)) else ts
    if persp == "isometric" and th < cols * ts:
        tile_h = iso_row_h
    rows = max(1, th // tile_h)
    tile_count = cols * rows

    wang_tiles = []
    if tile_count >= 47:
        try:
            from studio_runtime import world_kit  # noqa: PLC0415
        except ImportError:
            import world_kit  # type: ignore[no-redef]
        wangset_type = "mixed"
        wangset_tile = int(world_kit.BLOB_47_MASKS.index(255)) if 255 in world_kit.BLOB_47_MASKS else 0
        for tid, mask in enumerate(world_kit.BLOB_47_MASKS):
            # Clockwise Tiled slots: 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW
            n = 1 if (mask & world_kit.BLOB_N) else 2
            ne = 1 if (mask & world_kit.BLOB_NE) else 2
            e = 1 if (mask & world_kit.BLOB_E) else 2
            se = 1 if (mask & world_kit.BLOB_SE) else 2
            s = 1 if (mask & world_kit.BLOB_S) else 2
            sw = 1 if (mask & world_kit.BLOB_SW) else 2
            w = 1 if (mask & world_kit.BLOB_W) else 2
            nw = 1 if (mask & world_kit.BLOB_NW) else 2
            wangid = f"{n},{ne},{e},{se},{s},{sw},{w},{nw}"
            wang_tiles.append(f'   <wangtile tileid="{tid}" wangid="{wangid}"/>')
        primary_tile = wangset_tile
        secondary_tile = 0
    else:
        wangset_type = "edge"
        wangset_tile = 15 if tile_count >= 16 else 0
        for tid in range(min(16, tile_count)):
            # Clockwise Tiled edge slots at indices 0 (N), 2 (E), 4 (S), 6 (W); corners 0
            n = 1 if (tid & 1) else 2
            e = 1 if (tid & 2) else 2
            s = 1 if (tid & 4) else 2
            w = 1 if (tid & 8) else 2
            wangid = f"{n},0,{e},0,{s},0,{w},0"
            wang_tiles.append(f'   <wangtile tileid="{tid}" wangid="{wangid}"/>')
        primary_tile = wangset_tile
        secondary_tile = 0

    col_block = []
    if collision_enabled and tile_count >= 16:
        col_block = [
            f' <tile id="{primary_tile}">',
            '  <objectgroup draworder="index" id="2">',
            f'   <object id="1" x="0" y="0" width="{ts}" height="{tile_h}"/>',
            '  </objectgroup>',
            ' </tile>',
        ]

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<tileset version="1.10" tiledversion="1.10.2" name={quoteattr(str(name))} tilewidth="{ts}" tileheight="{tile_h}" tilecount="{tile_count}" columns="{cols}">',
        f' <image source={quoteattr(image_rel_path)} width="{tw}" height="{th}"/>',
        *col_block,
        ' <wangsets>',
        f'  <wangset name={quoteattr(f"{name} Terrain")} type="{wangset_type}" tile="{wangset_tile}">',
        f'   <wangcolor name="PrimaryGround" color="#34D399" tile="{primary_tile}" probability="1"/>',
        f'   <wangcolor name="SecondaryGround" color="#64748B" tile="{secondary_tile}" probability="1"/>',
        *wang_tiles,
        '  </wangset>',
        ' </wangsets>',
        '</tileset>',
        "",
    ]
    return "\n".join(lines)


def build_tiled_tmx_xml(
    *,
    name: str,
    tile_size: int,
    perspective: str,
    tile_grid: list[list[int]],
    tsx_rel_path: str,
    entities: list[dict[str, Any]] | None = None,
    collisions: list[dict[str, Any]] | None = None,
    tile_count: int = 16,
) -> str:
    """Build a valid Tiled 1.10 .tmx XML map with Ground & Collision CSV layers + Entity objectgroup."""
    ts = max(16, int(tile_size))
    h = len(tile_grid)
    w = len(tile_grid[0]) if h else 1
    persp = str(perspective or "top_down").lower()
    orient = "isometric" if persp == "isometric" else "orthogonal"
    tile_h = max(16, ts // 2) if orient == "isometric" else ts
    is_blob = int(tile_count) >= 47
    wall_gid = "48" if int(tile_count) >= 48 else ("47" if is_blob else "16")

    ground_rows: list[str] = []
    col_rows: list[str] = []
    for y in range(h):
        g_vals: list[str] = []
        c_vals: list[str] = []
        for x in range(w):
            v = int(tile_grid[y][x]) if x < len(tile_grid[y]) else 0
            if v == 1:
                if is_blob:
                    tx, ty = _blob_47_tile_coord(tile_grid, x, y)
                    gid = 1 + ty * 8 + tx
                else:
                    gid = 1 + _ldtk_bitmask_index(tile_grid, x, y)
                g_vals.append(str(gid))
                c_vals.append("0")
            elif v == 2:
                g_vals.append(wall_gid)
                c_vals.append(wall_gid)
            else:
                g_vals.append("0")
                c_vals.append("0")
        ground_rows.append(",".join(g_vals))
        col_rows.append(",".join(c_vals))

    ground_csv = ",\n".join(ground_rows)
    col_csv = ",\n".join(col_rows)

    obj_lines: list[str] = []
    for idx, ent in enumerate(entities or []):
        etype = str(ent.get("entity_type") or ent.get("type") or "WorldProp")
        ename = str(ent.get("name") or ent.get("id") or etype)
        gx = float(ent.get("cell_x") if ent.get("cell_x") is not None else ent.get("x", 2))
        gy = float(ent.get("cell_y") if ent.get("cell_y") is not None else ent.get("y", 2))
        px = round(gx * tile_h + tile_h * 0.5, 2) if orient == "isometric" else round(gx * ts + ts * 0.5, 2)
        py = round(gy * tile_h + tile_h * 0.9, 2)
        if ent.get("entity_type"):
            obj_lines.extend([
                f'  <object id="{idx + 1}" name={quoteattr(ename)} type={quoteattr(etype)} x="{px}" y="{py}" width="{ts}" height="{ts}">',
                '   <properties>',
                f'    <property name="entity_id" value={quoteattr(str(ent.get("id") or ename))}/>',
                f'    <property name="entity_type" value={quoteattr(etype)}/>',
                f'    <property name="hp" type="int" value="{int(ent.get("hp", 0))}"/>',
                f'    <property name="loot" value={quoteattr(str(ent.get("loot") or ""))}/>',
                f'    <property name="trigger_event" value={quoteattr(str(ent.get("trigger_event") or ""))}/>',
                '   </properties>',
                '  </object>',
            ])
        else:
            obj_lines.append(
                f'  <object id="{idx + 1}" name={quoteattr(ename)} type={quoteattr(etype)} x="{px}" y="{py}" width="{ts}" height="{ts}"/>'
            )

    col_obj_lines: list[str] = []
    next_oid = len(entities or []) + 1
    for c_idx, col in enumerate(collisions or []):
        ckind = str(col.get("kind") or "solid").strip().lower()
        cid = str(col.get("id") or f"col_{c_idx + 1}")
        cx = max(0, int(col.get("x", 0)))
        cy = max(0, int(col.get("y", 0)))
        cw = max(1, int(col.get("w", 1)))
        ch = max(1, int(col.get("h", 1)))
        cpx = cx * ts
        cpy = cy * tile_h
        cpw = cw * ts
        cph = ch * tile_h
        col_obj_lines.append(
            f'  <object id="{next_oid}" name={quoteattr(cid)} type={quoteattr(ckind)} x="{cpx}" y="{cpy}" width="{cpw}" height="{cph}"/>'
        )
        next_oid += 1

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<map version="1.10" tiledversion="1.10.2" orientation={quoteattr(orient)} renderorder="right-down" width="{w}" height="{h}" tilewidth="{ts}" tileheight="{tile_h}" infinite="0" nextlayerid="5" nextobjectid="{next_oid}">',
        f' <tileset firstgid="1" source={quoteattr(tsx_rel_path)}/>',
        f' <layer id="1" name="Ground" width="{w}" height="{h}">',
        '  <data encoding="csv">',
        ground_csv,
        '  </data>',
        ' </layer>',
        f' <layer id="2" name="Collision" width="{w}" height="{h}">',
        '  <data encoding="csv">',
        col_csv,
        '  </data>',
        ' </layer>',
        ' <objectgroup id="3" name="Entities">',
        *obj_lines,
        ' </objectgroup>',
        ' <objectgroup id="4" name="PaintedCollisions">',
        *col_obj_lines,
        ' </objectgroup>',
        '</map>',
        "",
    ]
    return "\n".join(lines)


def build_unity_modular_rig_importer_cs(
    class_name: str,
    menu_path: str,
    *,
    asset_root: str,
    char_name: str,
    rig: dict[str, Any],
    slots: list[dict[str, Any]],
    clip_names: list[str] | tuple[str, ...] = (),
    cell_size: int = 256,
    ppu: int = 100,
) -> str:
    """Emit a self-contained #if UNITY_EDITOR C# importer building a Unity hierarchical bone Prefab + .anim clips."""
    cls = safe_cs_identifier(class_name, "ModularRigImporter")
    mpath = str(menu_path or f"Tools/GameAssetStudio/{cls}").replace('"', "'")
    root_esc = str(asset_root).replace('"', "'")
    cname_esc = str(char_name or "ModularHero").replace('"', "'")
    csz = max(64, int(cell_size))
    unit_scale = float(csz) / float(max(1, int(ppu)))

    bones = list(rig.get("bones") or [])
    bones_by_id = {b["id"]: b for b in bones}
    order: list[str] = []
    remaining = [b["id"] for b in bones]
    visited: set[str] = set()
    while remaining:
        nxt = []
        for bid in remaining:
            par = bones_by_id[bid].get("parent")
            if par is None or par in visited:
                order.append(bid)
                visited.add(bid)
            else:
                nxt.append(bid)
        if len(nxt) == len(remaining):
            order.extend(nxt)
            break
        remaining = nxt

    bone_lines: list[str] = []
    bone_paths: dict[str, str] = {}
    for bid in order:
        bdef = bones_by_id[bid]
        par = bdef.get("parent")
        if par and par in bones_by_id:
            dx_u = round((float(bdef["x"]) - float(bones_by_id[par]["x"])) * unit_scale, 4)
            # Unity Y points UP (opposite image top-down Y)
            dy_u = round((float(bones_by_id[par]["y"]) - float(bdef["y"])) * unit_scale, 4)
            bone_paths[bid] = f"{bone_paths[par]}/{bid}"
        else:
            dx_u = round((float(bdef["x"]) - 0.5) * unit_scale, 4)
            dy_u = round((0.90 - float(bdef["y"])) * unit_scale, 4)
            bone_paths[bid] = bid
        par_lit = f'"{par}"' if par else "null"
        bone_lines.append(
            f'        CreateBone(skeletonRoot.transform, bones, "{bid}", {par_lit}, {dx_u}f, {dy_u}f, {int(bdef.get("z", 40))});'
        )

    slot_lines: list[str] = []
    for s in slots:
        sname = str(s.get("slot") or "")
        bid = str(s.get("bone_id") or "")
        eq = str(s.get("equipped") or "none")
        var = next((v for v in (s.get("variants") or []) if v.get("variant_id") == eq), None)
        part_name = f"{eq}.png" if var else ""
        ox_u = round(float((var or {}).get("offset_x", 0.0)) * unit_scale, 4)
        oy_u = round(-float((var or {}).get("offset_y", 0.0)) * unit_scale, 4)
        z_ord = int((bones_by_id.get(bid) or {}).get("z", 40)) + int(s.get("z_bias", 0))
        vis_str = "true" if (s.get("visible", True) and eq != "none" and var) else "false"
        slot_lines.append(
            f'        AttachSlotSprite(bones, "{bid}", "Slot_{sname}", "{sname}", "{part_name}", {ox_u}f, {oy_u}f, {z_ord}, {vis_str});'
        )

    # Emit AnimationClip Transform keyframe builders directly from FK+IK evaluated rig clips
    try:
        from studio_runtime import animation_rig  # noqa: PLC0415
    except ImportError:
        import animation_rig  # type: ignore[no-redef]

    ik_chains = rig.get("ik_chains") if isinstance(rig.get("ik_chains"), dict) else {}
    rig_clips = dict(rig.get("clips") or {})
    clip_blocks: list[str] = []
    ctrl_clip_names: list[str] = []
    for raw_cname, cdata in rig_clips.items():
        kfs = cdata.get("keyframes") or []
        if not kfs:
            continue
        fps = max(4, int(cdata.get("fps") or 12))
        duration = max(0.35, round(max(4, len(kfs) * 2) / float(fps), 3))
        is_loop = "true" if cdata.get("loop", True) else "false"
        cname_safe = re.sub(r"[^A-Za-z0-9_]+", "_", raw_cname)
        ctrl_clip_names.append(cname_safe)

        evaluated_kfs = [
            animation_rig.evaluate_rig_pose(
                rig,
                raw_cname,
                float(k["t"]),
                custom_clip=cdata,
                allow_direction_squash=False,
            )
            for k in kfs
        ]
        animated_set = {bid for k in kfs for bid in (k.get("bones") or {}).keys() if bid in bones_by_id}
        for k in kfs:
            ik_t = k.get("ik_targets")
            if isinstance(ik_t, dict):
                for cname_ik in ik_t:
                    ch = ik_chains.get(cname_ik)
                    if isinstance(ch, dict):
                        for part_k in ("upper", "lower"):
                            b_ik = str(ch.get(part_k) or "")
                            if b_ik in bones_by_id:
                                animated_set.add(b_ik)
        for pose in evaluated_kfs:
            for bid, bp in pose.items():
                if bid not in bones_by_id:
                    continue
                if (
                    abs(float(bp.get("local_angle_deg", 0.0))) > 0.01
                    or abs(float(bp.get("local_dx", 0.0))) > 1e-4
                    or abs(float(bp.get("local_dy", 0.0))) > 1e-4
                    or abs(float(bp.get("sx", 1.0)) - 1.0) > 1e-3
                    or abs(float(bp.get("sy", 1.0)) - 1.0) > 1e-3
                ):
                    animated_set.add(bid)
        animated_bids = sorted(animated_set)

        clip_blocks.append(f'        BuildRigAnimClip(ctrl, animDir, "{cname_safe}", {fps}.0f, {is_loop}, new System.Action<AnimationClip>((clip) => {{')
        for bid in animated_bids:
            bpath = bone_paths.get(bid, bid)
            bdef = bones_by_id[bid]
            par = bdef.get("parent")
            if par and par in bones_by_id:
                base_x = (float(bdef["x"]) - float(bones_by_id[par]["x"])) * unit_scale
                base_y = (float(bones_by_id[par]["y"]) - float(bdef["y"])) * unit_scale
            else:
                base_x = (float(bdef["x"]) - 0.5) * unit_scale
                base_y = (0.90 - float(bdef["y"])) * unit_scale
            px_keys = []
            py_keys = []
            rz_keys = []
            sx_keys = []
            sy_keys = []
            for k, pose in zip(kfs, evaluated_kfs):
                kt = round(float(k["t"]) * duration, 4)
                bt = pose.get(bid, {})
                px = round(base_x + float(bt.get("local_dx", 0.0)) * unit_scale, 4)
                py = round(base_y - float(bt.get("local_dy", 0.0)) * unit_scale, 4)
                rz = round(-float(bt.get("local_angle_deg", 0.0)), 3)
                sx = round(float(bt.get("sx", 1.0)), 4)
                sy = round(float(bt.get("sy", 1.0)), 4)
                px_keys.append(f"new Keyframe({kt}f, {px}f)")
                py_keys.append(f"new Keyframe({kt}f, {py}f)")
                rz_keys.append(f"new Keyframe({kt}f, {rz}f)")
                sx_keys.append(f"new Keyframe({kt}f, {sx}f)")
                sy_keys.append(f"new Keyframe({kt}f, {sy}f)")
            clip_blocks.append(f'            SetTransformCurves(clip, "SkeletonRoot/{bpath}",')
            clip_blocks.append(f'                new AnimationCurve({", ".join(px_keys)}),')
            clip_blocks.append(f'                new AnimationCurve({", ".join(py_keys)}),')
            clip_blocks.append(f'                new AnimationCurve({", ".join(rz_keys)}),')
            clip_blocks.append(f'                new AnimationCurve({", ".join(sx_keys)}),')
            clip_blocks.append(f'                new AnimationCurve({", ".join(sy_keys)}));')
        clip_blocks.append("        }));")

    bones_code = "\n".join(bone_lines)
    slots_code = "\n".join(slot_lines)
    clips_code = "\n".join(clip_blocks)
    baked_list = ", ".join(f'"{str(c).replace(chr(34), "")}"' for c in clip_names[:64])

    return f'''#if UNITY_EDITOR
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

public static class {cls}
{{
    private static readonly string AssetRoot = "{root_esc}";
    private static readonly string[] BakedClipNames = new string[] {{ {baked_list} }};

    [MenuItem("{mpath}")]
    public static void ImportModularRig()
    {{
        if (Directory.Exists(AssetRoot))
        {{
            AssetDatabase.Refresh();
            foreach (string g in AssetDatabase.FindAssets("t:Texture2D", new[] {{ AssetRoot }}))
            {{
                string p = AssetDatabase.GUIDToAssetPath(g);
                AssetDatabase.ImportAsset(p, ImportAssetOptions.ForceUpdate);
            }}
        }}

        string animDir = AssetRoot + "/RigAnimations";
        if (!Directory.Exists(animDir)) Directory.CreateDirectory(animDir);
        string ctrlPath = AssetRoot + "/ModularRigController.controller";
        AnimatorController ctrl = AnimatorController.CreateAnimatorControllerAtPath(ctrlPath);

        GameObject root = new GameObject("{cname_esc}_ModularRig");
        GameObject skeletonRoot = new GameObject("SkeletonRoot");
        skeletonRoot.transform.SetParent(root.transform, false);

        var bones = new Dictionary<string, GameObject>();
{bones_code}
{slots_code}
{clips_code}

        Animator anim = root.AddComponent<Animator>();
        anim.runtimeAnimatorController = ctrl;
        string prefabPath = AssetRoot + "/{cname_esc}_ModularRig.prefab";
        PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
        Object.DestroyImmediate(root);
        AssetDatabase.SaveAssets();
        Debug.Log("Built modular rig Prefab at " + prefabPath + " with " + bones.Count + " bones and " + BakedClipNames.Length + " baked Sprite clips.");
    }}

    private static void CreateBone(Transform skelRoot, Dictionary<string, GameObject> bones, string id, string parentId, float dx, float dy, int zOrder)
    {{
        GameObject go = new GameObject(id);
        Transform par = (parentId != null && bones.ContainsKey(parentId)) ? bones[parentId].transform : skelRoot;
        go.transform.SetParent(par, false);
        go.transform.localPosition = new Vector3(dx, dy, 0.0f);
        bones[id] = go;
    }}

    private static void AttachSlotSprite(Dictionary<string, GameObject> bones, string boneId, string nodeName, string slotName, string fileName, float ox, float oy, int sortingOrder, bool isVisible)
    {{
        if (!bones.ContainsKey(boneId)) return;
        GameObject slotGo = new GameObject(nodeName);
        slotGo.transform.SetParent(bones[boneId].transform, false);
        slotGo.transform.localPosition = new Vector3(ox, oy, 0.0f);
        SpriteRenderer sr = slotGo.AddComponent<SpriteRenderer>();
        sr.sortingOrder = sortingOrder;
        sr.enabled = isVisible;
        if (!string.IsNullOrEmpty(fileName))
        {{
            string spritePath = AssetRoot + "/Parts/" + slotName + "/" + fileName;
            Sprite sp = AssetDatabase.LoadAssetAtPath<Sprite>(spritePath);
            if (sp != null) sr.sprite = sp;
        }}
    }}

    private static void BuildRigAnimClip(AnimatorController ctrl, string animDir, string clipName, float fps, bool isLoop, System.Action<AnimationClip> populate)
    {{
        AnimationClip clip = new AnimationClip {{ name = clipName, frameRate = fps }};
        AnimationClipSettings settings = AnimationUtility.GetAnimationClipSettings(clip);
        settings.loopTime = isLoop;
        AnimationUtility.SetAnimationClipSettings(clip, settings);
        populate(clip);
        string clipPath = animDir + "/" + clipName + ".anim";
        AssetDatabase.CreateAsset(clip, clipPath);
        var state = ctrl.layers[0].stateMachine.AddState(clipName);
        state.motion = clip;
    }}

    private static void SetTransformCurves(AnimationClip clip, string path, AnimationCurve px, AnimationCurve py, AnimationCurve rz, AnimationCurve sx, AnimationCurve sy)
    {{
        clip.SetCurve(path, typeof(Transform), "localPosition.x", px);
        clip.SetCurve(path, typeof(Transform), "localPosition.y", py);
        clip.SetCurve(path, typeof(Transform), "localEulerAngles.z", rz);
        clip.SetCurve(path, typeof(Transform), "localScale.x", sx);
        clip.SetCurve(path, typeof(Transform), "localScale.y", sy);
    }}
}}
#endif
'''


def build_unity_scene_importer_cs(
    class_name: str,
    menu_path: str,
    *,
    asset_root: str,
    scene_slug: str,
    tile_size: int = 64,
    perspective: str = "top_down",
    clip_names: list[str] | tuple[str, ...] = (),
) -> str:
    """Emit a #if UNITY_EDITOR C# importer building a playable Unity Grid + Tilemaps + Collider + Props + Player Prefab."""
    cls = safe_cs_identifier(class_name, "ImportScene")
    mpath = str(menu_path or f"Tools/GameAssetStudio/Scenes/{cls}").replace('"', "'")
    root_esc = str(asset_root).replace('"', "'")
    slug_esc = str(scene_slug or "scene").replace('"', "'")
    ts = max(16, int(tile_size))
    persp_esc = str(perspective or "top_down").replace('"', "'")
    clips_list = ", ".join(f'"{str(c).replace(chr(34), "")}"' for c in clip_names[:128])

    return f'''#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;
using UnityEngine.Tilemaps;

public static class {cls}
{{
    private static readonly string AssetRoot = "{root_esc}";
    private static readonly string[] ClipNames = new string[] {{ {clips_list} }};

    [Serializable] private class PropCfg {{ public string id; public string texture_rel; public float x; public float y; public bool solid; public float scale = 1f; }}
    [Serializable] private class EntityCfg {{ public string id; public string name; public string entity_type; public float x; public float y; public bool solid; public int hp; public string loot; public string trigger_event; }}
    [Serializable] private class ColliderCfg {{ public string id; public string kind; public float x; public float y; public float w; public float h; }}
    [Serializable] private class GridRow {{ public int[] cols; }}
    [Serializable] private class SceneManifestCfg {{
        public string scene_id; public string perspective; public int tile_size;
        public float spawn_x; public float spawn_y; public bool collision_enabled = true;
        public GridRow[] rows; public PropCfg[] props; public EntityCfg[] entities; public ColliderCfg[] collisions;
    }}

    [MenuItem("{mpath}")]
    public static void ImportScene()
    {{
        AssetDatabase.Refresh();
        foreach (string g in AssetDatabase.FindAssets("t:Texture2D", new[] {{ AssetRoot }}))
        {{
            AssetDatabase.ImportAsset(AssetDatabase.GUIDToAssetPath(g), ImportAssetOptions.ForceUpdate);
        }}

        string mfPath = AssetRoot + "/scene_unity_manifest.json";
        SceneManifestCfg cfg = File.Exists(mfPath)
            ? JsonUtility.FromJson<SceneManifestCfg>(File.ReadAllText(mfPath))
            : new SceneManifestCfg {{ tile_size = {ts}, perspective = "{persp_esc}", spawn_x = 3f, spawn_y = 3f }};
        float unitStep = 1.0f;

        GameObject root = new GameObject("{cls}_{slug_esc}");
        GameObject gridGo = new GameObject("Grid", typeof(Grid));
        gridGo.transform.SetParent(root.transform, false);
        Grid grid = gridGo.GetComponent<Grid>();
        grid.cellSize = new Vector3(unitStep, (string.Equals(cfg.perspective, "isometric", StringComparison.OrdinalIgnoreCase)) ? 0.5f : 1.0f, 0f);
        if (string.Equals(cfg.perspective, "isometric", StringComparison.OrdinalIgnoreCase))
            grid.cellLayout = GridLayout.CellLayout.Isometric;

        GameObject groundGo = new GameObject("Ground", typeof(Tilemap), typeof(TilemapRenderer));
        groundGo.transform.SetParent(gridGo.transform, false);
        Tilemap groundMap = groundGo.GetComponent<Tilemap>();
        groundGo.GetComponent<TilemapRenderer>().sortingOrder = 0;

        GameObject colGo = new GameObject("Collision", typeof(Tilemap), typeof(TilemapRenderer), typeof(TilemapCollider2D));
        colGo.transform.SetParent(gridGo.transform, false);
        Tilemap colMap = colGo.GetComponent<Tilemap>();
        colGo.GetComponent<TilemapRenderer>().sortingOrder = 1;
        colGo.GetComponent<TilemapCollider2D>().enabled = cfg.collision_enabled;

        List<Tile> atlasTiles = new List<Tile>();
        UnityEngine.Object[] subs = AssetDatabase.LoadAllAssetsAtPath(AssetRoot + "/Textures/atlas_autotile.png");
        foreach (UnityEngine.Object obj in subs)
        {{
            if (obj is Sprite sp)
            {{
                Tile t = ScriptableObject.CreateInstance<Tile>();
                t.sprite = sp;
                t.color = Color.white;
                atlasTiles.Add(t);
            }}
        }}

        int rh = (cfg.rows != null && cfg.rows.Length > 0) ? cfg.rows.Length : Mathf.Max(1, cfg.grid_height);
        if (cfg.rows != null && atlasTiles.Count > 0)
        {{
            for (int y = 0; y < rh; y++)
            {{
                int[] cols = cfg.rows[y] != null ? cfg.rows[y].cols : null;
                if (cols == null) continue;
                for (int x = 0; x < cols.Length; x++)
                {{
                    int v = cols[x];
                    Vector3Int cellPos = new Vector3Int(x, rh - 1 - y, 0);
                    if (v == 1) groundMap.SetTile(cellPos, atlasTiles[Mathf.Clamp(atlasTiles.Count - 1, 0, atlasTiles.Count - 1)]);
                    else if (v == 2) colMap.SetTile(cellPos, atlasTiles[Mathf.Clamp(atlasTiles.Count - 1, 0, atlasTiles.Count - 1)]);
                }}
            }}
        }}

        GameObject propsRoot = new GameObject("Props");
        propsRoot.transform.SetParent(root.transform, false);
        if (cfg.props != null)
        {{
            foreach (PropCfg p in cfg.props)
            {{
                if (p == null) continue;
                GameObject pgo = new GameObject(string.IsNullOrEmpty(p.id) ? "Prop" : p.id, typeof(SpriteRenderer));
                pgo.transform.SetParent(propsRoot.transform, false);
                pgo.transform.localPosition = new Vector3(p.x, rh - p.y, 0f);
                if (p.scale > 0f) pgo.transform.localScale = new Vector3(p.scale, p.scale, 1f);
                SpriteRenderer sr = pgo.GetComponent<SpriteRenderer>();
                sr.sortingOrder = 5;
                if (!string.IsNullOrEmpty(p.texture_rel))
                {{
                    Sprite sp = AssetDatabase.LoadAssetAtPath<Sprite>(AssetRoot + "/" + p.texture_rel);
                    if (sp != null) sr.sprite = sp;
                }}
                if (p.solid) pgo.AddComponent<BoxCollider2D>();
            }}
        }}

        GameObject entitiesRoot = new GameObject("Entities");
        entitiesRoot.transform.SetParent(root.transform, false);
        if (cfg.entities != null)
        {{
            foreach (EntityCfg ent in cfg.entities)
            {{
                if (ent == null) continue;
                string gname = string.IsNullOrEmpty(ent.name) ? (string.IsNullOrEmpty(ent.id) ? "Entity" : ent.id) : ent.name;
                GameObject ego = new GameObject(gname);
                ego.transform.SetParent(entitiesRoot.transform, false);
                ego.transform.localPosition = new Vector3(ent.x, rh - ent.y, 0f);
                BoxCollider2D bc = ego.AddComponent<BoxCollider2D>();
                bc.isTrigger = !ent.solid;
                string metaDesc = "entity_type=" + (ent.entity_type ?? "prop")
                    + ";hp=" + ent.hp
                    + ";loot=" + (ent.loot ?? "")
                    + ";trigger_event=" + (ent.trigger_event ?? "");
                GameObject metaGo = new GameObject(metaDesc);
                metaGo.transform.SetParent(ego.transform, false);
            }}
        }}

        GameObject colsRoot = new GameObject("PaintedCollisions");
        colsRoot.transform.SetParent(root.transform, false);
        if (cfg.collision_enabled && cfg.collisions != null)
        {{
            foreach (ColliderCfg col in cfg.collisions)
            {{
                if (col == null) continue;
                float cw = Mathf.Max(1f, col.w);
                float ch = Mathf.Max(1f, col.h);
                GameObject cgo = new GameObject(string.IsNullOrEmpty(col.id) ? "Collider" : col.id, typeof(BoxCollider2D));
                cgo.transform.SetParent(colsRoot.transform, false);
                cgo.transform.localPosition = new Vector3(col.x + cw * 0.5f, rh - (col.y + ch * 0.5f), 0f);
                BoxCollider2D cbox = cgo.GetComponent<BoxCollider2D>();
                cbox.size = new Vector2(cw, ch);
                if (string.Equals(col.kind, "hazard", StringComparison.OrdinalIgnoreCase))
                {{
                    cbox.isTrigger = true;
                }}
                else if (string.Equals(col.kind, "platform", StringComparison.OrdinalIgnoreCase))
                {{
                    cbox.usedByEffector = true;
                    cgo.AddComponent<PlatformEffector2D>().useOneWay = true;
                }}
            }}
        }}

        GameObject playerGo = new GameObject("Player", typeof(SpriteRenderer), typeof(Animator), typeof(Rigidbody2D), typeof(BoxCollider2D));
        playerGo.transform.SetParent(root.transform, false);
        playerGo.transform.localPosition = new Vector3(cfg.spawn_x, rh - cfg.spawn_y, 0f);
        playerGo.GetComponent<SpriteRenderer>().sortingOrder = 10;
        Rigidbody2D rb = playerGo.GetComponent<Rigidbody2D>();
        rb.gravityScale = string.Equals(cfg.perspective, "side_scroller", StringComparison.OrdinalIgnoreCase) ? 2.5f : 0f;
        rb.freezeRotation = true;
        if (ClipNames.Length > 0)
        {{
            string ctrlPath = AssetRoot + "/PlayerController.controller";
            AnimatorController ctrl = AnimatorController.CreateAnimatorControllerAtPath(ctrlPath);
            foreach (string cname in ClipNames)
            {{
                AnimationClip ac = AssetDatabase.LoadAssetAtPath<AnimationClip>(AssetRoot + "/Animations/player_" + cname + ".anim");
                if (ac != null)
                {{
                    var st = ctrl.layers[0].stateMachine.AddState(cname);
                    st.motion = ac;
                    if (cname.StartsWith("idle")) ctrl.layers[0].stateMachine.defaultState = st;
                }}
            }}
            playerGo.GetComponent<Animator>().runtimeAnimatorController = ctrl;
        }}

        string prefabPath = AssetRoot + "/{slug_esc}_Scene.prefab";
        PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
        UnityEngine.Object.DestroyImmediate(root);
        AssetDatabase.SaveAssets();
        Debug.Log("[GameAssetStudio] Built playable Unity Scene Prefab: " + prefabPath + " (Props=" + (cfg.props != null ? cfg.props.Length : 0) + ", Clips=" + ClipNames.Length + ")");
    }}
}}
#endif
'''

