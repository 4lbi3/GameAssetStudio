"""Engine exporters for Modular Layered Characters & Reusable Rigs (`godot4` SpriteFrames + Live Layered Rig + `generic` JSON)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any
import zipfile

from PIL import Image

try:
    from studio_runtime import animation_rig, engine_integrations, export_formats, modular_character
except ImportError:
    import animation_rig  # type: ignore[no-redef]
    import engine_integrations  # type: ignore[no-redef]
    import export_formats  # type: ignore[no-redef]
    import modular_character  # type: ignore[no-redef]

SUPPORTED_ENGINES = ("godot4", "unity", "generic")


def _safe_gd_name(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "")).strip("_")
    return s or "node"


def _gd_escape(raw: Any) -> str:
    """Escape a value for embedding inside a Godot double-quoted string literal."""
    return str(raw or "").replace("\\", "\\\\").replace('"', '\\"').replace("\r", " ").replace("\n", " ")


_GODOT_EASE_TRANSITION = {
    "ease_in": "2",
    "ease_out": "0.5",
    "snap": "0.25",
    "smooth": "-2",
    "linear": "1",
}


def _resolve_effective_bone_overrides(
    rig: dict[str, Any],
    char_data: dict[str, Any],
    skinned_mesh: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Combine skinned_mesh.rest_pose_px (normalized) with explicit char_data.bone_overrides."""
    eff: dict[str, list[float]] = {}
    if isinstance(skinned_mesh, dict) and isinstance(skinned_mesh.get("rest_pose_px"), dict):
        mw = float(max(1, int(skinned_mesh.get("width") or 160)))
        mh = float(max(1, int(skinned_mesh.get("height") or 160)))
        for bid, val in skinned_mesh["rest_pose_px"].items():
            bx: float | None = None
            by: float | None = None
            if isinstance(val, dict) and "x" in val and "y" in val:
                bx, by = float(val["x"]) / mw, float(val["y"]) / mh
            elif isinstance(val, (list, tuple)) and len(val) >= 2:
                bx, by = float(val[0]) / mw, float(val[1]) / mh
            if bx is not None and by is not None and math.isfinite(bx) and math.isfinite(by):
                eff[str(bid)] = [max(0.01, min(0.99, bx)), max(0.01, min(0.99, by))]

    raw_ov = char_data.get("bone_overrides")
    if isinstance(raw_ov, dict):
        for bid, val in raw_ov.items():
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                try:
                    ox, oy = float(val[0]), float(val[1])
                    if math.isfinite(ox) and math.isfinite(oy):
                        eff[str(bid)] = [max(0.01, min(0.99, ox)), max(0.01, min(0.99, oy))]
                except (TypeError, ValueError):
                    pass
    return eff


def _build_godot_rig_animation_library_tres(
    rig: dict[str, Any],
    cell_size: int,
    bone_node_paths: dict[str, str],
    *,
    bone_overrides: dict[str, list[float]] | None = None,
    dopesheet_overrides: dict[str, Any] | None = None,
) -> str:
    """Emit a Godot 4 AnimationLibrary `.tres` with FK+IK baked position, rotation & scale tracks and non-linear easing."""
    bones_by_id = {b["id"]: b for b in rig.get("bones", [])}
    ik_chains = rig.get("ik_chains") if isinstance(rig.get("ik_chains"), dict) else {}
    sub_blocks: list[str] = []
    anim_entries: list[str] = []

    def _eff_xy(bid_in: str) -> tuple[float, float]:
        if isinstance(bone_overrides, dict) and bid_in in bone_overrides:
            ov = bone_overrides[bid_in]
            if isinstance(ov, (list, tuple)) and len(ov) >= 2:
                return (float(ov[0]), float(ov[1]))
        bdef_in = bones_by_id[bid_in]
        return (float(bdef_in["x"]), float(bdef_in["y"]))

    all_clips: dict[str, dict[str, Any]] = dict(rig.get("clips") or {})
    for tr_name in ("walk_to_idle", "attack_to_idle", "jump_to_idle"):
        fa, ta = tr_name.split("_to_", 1)
        all_clips[tr_name] = animation_rig.synthesize_transition_clip(rig, fa, ta)

    for raw_name, clip in all_clips.items():
        cname = _safe_gd_name(raw_name)
        kfs = clip.get("keyframes") or []
        if not kfs:
            continue
        fps = max(4, int(clip.get("fps") or 12))
        duration = max(0.35, round(max(4, len(kfs) * 2) / float(fps), 3))
        loop_mode = 1 if clip.get("loop", True) else 0

        times = [round(float(k["t"]) * duration, 4) for k in kfs]
        times_str = ", ".join(str(x) for x in times)
        trans_vals = [_GODOT_EASE_TRANSITION.get(str(k.get("ease") or "smooth"), "-2") for k in kfs]
        trans_str = ", ".join(trans_vals)

        ds_clips = (dopesheet_overrides.get("clips") if isinstance(dopesheet_overrides, dict) else {}) or {}
        ds_clip = ds_clips.get(raw_name) or ds_clips.get(cname) or {}
        ds_kfs = ds_clip.get("keyframes") if isinstance(ds_clip.get("keyframes"), dict) else {}

        evaluated_kfs = []
        for k in kfs:
            ep = animation_rig.evaluate_rig_pose(
                rig,
                raw_name,
                float(k["t"]),
                custom_clip=clip,
                bone_overrides=bone_overrides,
                allow_direction_squash=False,
            )
            if isinstance(dopesheet_overrides, dict):
                modular_character._apply_dopesheet_overrides_to_pose(
                    ep,
                    {"dopesheet_overrides": dopesheet_overrides},
                    raw_name,
                    float(k["t"]),
                    flip_w=False,
                )
            evaluated_kfs.append(ep)

        animated_set = {bid for k in kfs for bid in (k.get("bones") or {}).keys() if bid in bones_by_id}
        animated_set.update(bid for bid in ds_kfs.keys() if bid in bones_by_id)
        if isinstance(dopesheet_overrides, dict):
            for map_k in ("bone_rot", "bone_scale"):
                sub_m = dopesheet_overrides.get(map_k)
                if isinstance(sub_m, dict):
                    animated_set.update(bid for bid in sub_m.keys() if bid in bones_by_id)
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

        track_lines: list[str] = []
        track_idx = 0
        # Emit position, rotation & scale tracks for bones animated in this clip
        animated_bids = sorted(animated_set)
        for bid in animated_bids:
            npath = bone_node_paths.get(bid, bid)
            bdef = bones_by_id[bid]
            par = bdef.get("parent")
            bx_r, by_r = _eff_xy(bid)
            if par and par in bones_by_id:
                px_r, py_r = _eff_xy(par)
                base_x = (bx_r - px_r) * cell_size
                base_y = (by_r - py_r) * cell_size
            else:
                base_x = bx_r * cell_size
                base_y = by_r * cell_size

            pos_vals: list[str] = []
            rot_vals: list[str] = []
            scl_vals: list[str] = []
            for pose in evaluated_kfs:
                bt = pose.get(bid, {})
                px = round(base_x + float(bt.get("local_dx", 0.0)) * cell_size, 3)
                py = round(base_y + float(bt.get("local_dy", 0.0)) * cell_size, 3)
                rad = round(math.radians(float(bt.get("local_angle_deg", 0.0))), 4)
                sx = round(float(bt.get("sx", 1.0)), 4)
                sy = round(float(bt.get("sy", 1.0)), 4)
                pos_vals.append(f"Vector2({px}, {py})")
                rot_vals.append(str(rad))
                scl_vals.append(f"Vector2({sx}, {sy})")

            track_lines.extend([
                f'tracks/{track_idx}/type = "value"',
                f'tracks/{track_idx}/imported = false',
                f'tracks/{track_idx}/enabled = true',
                f'tracks/{track_idx}/path = NodePath("{npath}:position")',
                f'tracks/{track_idx}/interp = 2',
                f'tracks/{track_idx}/loop_wrap = true',
                f'tracks/{track_idx}/keys = {{\n"times": PackedFloat32Array({times_str}),\n"transitions": PackedFloat32Array({trans_str}),\n"update": 0,\n"values": [{", ".join(pos_vals)}]\n}}',
            ])
            track_idx += 1
            track_lines.extend([
                f'tracks/{track_idx}/type = "value"',
                f'tracks/{track_idx}/imported = false',
                f'tracks/{track_idx}/enabled = true',
                f'tracks/{track_idx}/path = NodePath("{npath}:rotation")',
                f'tracks/{track_idx}/interp = 2',
                f'tracks/{track_idx}/loop_wrap = true',
                f'tracks/{track_idx}/keys = {{\n"times": PackedFloat32Array({times_str}),\n"transitions": PackedFloat32Array({trans_str}),\n"update": 0,\n"values": [{", ".join(rot_vals)}]\n}}',
            ])
            track_idx += 1
            track_lines.extend([
                f'tracks/{track_idx}/type = "value"',
                f'tracks/{track_idx}/imported = false',
                f'tracks/{track_idx}/enabled = true',
                f'tracks/{track_idx}/path = NodePath("{npath}:scale")',
                f'tracks/{track_idx}/interp = 2',
                f'tracks/{track_idx}/loop_wrap = true',
                f'tracks/{track_idx}/keys = {{\n"times": PackedFloat32Array({times_str}),\n"transitions": PackedFloat32Array({trans_str}),\n"update": 0,\n"values": [{", ".join(scl_vals)}]\n}}',
            ])
            track_idx += 1

        ds_clips = (dopesheet_overrides.get("clips") if isinstance(dopesheet_overrides, dict) else {}) or {}
        ds_clip = ds_clips.get(raw_name) or ds_clips.get(cname) or {}
        ds_events = ds_clip.get("events") if isinstance(ds_clip.get("events"), dict) else {}
        if ds_events:
            ds_fc = max(2, int(ds_clip.get("frameCount") or 16))
            ev_pairs = sorted(
                (max(0, min(ds_fc - 1, int(k))), str(v).strip())
                for k, v in ds_events.items()
                if str(k).lstrip("-").isdigit() and str(v or "").strip()
            )
            if ev_pairs:
                ev_times = ", ".join(str(round((fi / max(1, ds_fc - 1)) * duration, 4)) for fi, _ in ev_pairs)
                ev_calls = ", ".join(
                    f'{{\n"args": ["{_gd_escape(ev_nm)}"],\n"method": &"_on_dopesheet_event"\n}}'
                    for _, ev_nm in ev_pairs
                )
                track_lines.extend([
                    f'tracks/{track_idx}/type = "method"',
                    f'tracks/{track_idx}/imported = false',
                    f'tracks/{track_idx}/enabled = true',
                    f'tracks/{track_idx}/path = NodePath(".")',
                    f'tracks/{track_idx}/interp = 1',
                    f'tracks/{track_idx}/loop_wrap = true',
                    f'tracks/{track_idx}/keys = {{\n"times": PackedFloat32Array({ev_times}),\n"transitions": PackedFloat32Array({", ".join(["1"] * len(ev_pairs))}),\n"values": [{ev_calls}]\n}}',
                ])
                track_idx += 1

        sub_id = f"Animation_{cname}"
        sub_blocks.extend([
            f'[sub_resource type="Animation" id="{sub_id}"]',
            f'resource_name = "{cname}"',
            f'length = {duration}',
            f'loop_mode = {loop_mode}',
            *track_lines,
            "",
        ])
        anim_entries.append(f'&"{cname}": SubResource("{sub_id}")')

    load_steps = len(anim_entries) + 1
    lines = [
        f'[gd_resource type="AnimationLibrary" load_steps={load_steps} format=3]',
        "",
        *sub_blocks,
        "[resource]",
        f'data = {{\n{", ".join(anim_entries)}\n}}',
        "",
    ]
    return "\n".join(lines)


def _build_godot_live_rig_tscn_and_gd(
    cdir: Path,
    char_data: dict[str, Any],
    rig: dict[str, Any],
    res_root: str,
    part_res_map: dict[tuple[str, str], str],
    *,
    skinned_mesh: dict[str, Any] | None = None,
    skinned_tex_res: str = "",
) -> tuple[str, str, str]:
    """Build Godot 4 Skeleton2D + Bone2D hierarchical rig scene, weighted Polygon2D skin, script, and AnimationLibrary."""
    csz = int(char_data.get("cell_size") or 256)
    bones = list(rig.get("bones") or [])
    bones_by_id = {b["id"]: b for b in bones}
    eff_overrides = _resolve_effective_bone_overrides(rig, char_data, skinned_mesh)

    def _bone_xy(bid_in: str) -> tuple[float, float]:
        if bid_in in eff_overrides:
            return (float(eff_overrides[bid_in][0]), float(eff_overrides[bid_in][1]))
        bdef_in = bones_by_id[bid_in]
        return (float(bdef_in["x"]), float(bdef_in["y"]))

    # Build Bone2D hierarchy inside SkeletonRoot/RigOffset/Skeleton2D (SkeletonRoot flips around x=0)
    bone_rel_from_char: dict[str, str] = {}
    bone_rel_from_skel2d: dict[str, str] = {}
    bone_parent_node_in_tscn: dict[str, str] = {}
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

    for bid in order:
        par = bones_by_id[bid].get("parent")
        safe_b = _safe_gd_name(bid)
        if par is None:
            bone_rel_from_char[bid] = f"SkeletonRoot/RigOffset/Skeleton2D/{safe_b}"
            bone_rel_from_skel2d[bid] = safe_b
            bone_parent_node_in_tscn[bid] = "SkeletonRoot/RigOffset/Skeleton2D"
        else:
            bone_rel_from_char[bid] = f"{bone_rel_from_char[par]}/{safe_b}"
            bone_rel_from_skel2d[bid] = f"{bone_rel_from_skel2d[par]}/{safe_b}"
            bone_parent_node_in_tscn[bid] = bone_rel_from_char[par]

    lib_tres = _build_godot_rig_animation_library_tres(
        rig,
        csz,
        bone_rel_from_char,
        bone_overrides=eff_overrides,
        dopesheet_overrides=char_data.get("dopesheet_overrides") if isinstance(char_data.get("dopesheet_overrides"), dict) else None,
    )

    ext_lines: list[str] = [
        f'[ext_resource type="AnimationLibrary" path="{res_root}/resources/rig_animations.tres" id="1_animlib"]',
        f'[ext_resource type="Script" path="{res_root}/scenes/modular_rig.gd" id="2_rigscript"]',
    ]
    ext_by_part: dict[tuple[str, str], str] = {}
    ext_idx = 3

    skinned_node_lines: list[str] = []
    has_skinned_poly = bool(
        skinned_mesh
        and skinned_mesh.get("vertices")
        and skinned_mesh.get("triangles")
        and skinned_tex_res
    )
    if has_skinned_poly:
        assert skinned_mesh is not None
        eid_skin = f"{ext_idx}_skinned_hero"
        ext_idx += 1
        ext_lines.append(f'[ext_resource type="Texture2D" path="{skinned_tex_res}" id="{eid_skin}"]')

        mw = float(max(1, int(skinned_mesh.get("width") or 160)))
        mh = float(max(1, int(skinned_mesh.get("height") or 160)))
        sx_out = csz / mw
        sy_out = csz / mh
        verts = skinned_mesh["vertices"]
        uvs = skinned_mesh.get("uvs") or []
        tris = skinned_mesh["triangles"]
        sm_bones: list[str] = list(skinned_mesh.get("bone_ids") or [])
        weights = skinned_mesh.get("weights") or []

        poly_coords: list[str] = []
        uv_coords: list[str] = []
        for idx_v, (vx, vy) in enumerate(verts):
            poly_coords.extend([str(round(float(vx) * sx_out, 2)), str(round(float(vy) * sy_out, 2))])
            if idx_v < len(uvs):
                u_v, v_v = uvs[idx_v]
                uv_coords.extend([str(round(float(u_v) * (mw - 1.0), 2)), str(round(float(v_v) * (mh - 1.0), 2))])
            else:
                uv_coords.extend([str(round(float(vx), 2)), str(round(float(vy), 2))])

        tri_entries = [f"PackedInt32Array({int(t[0])}, {int(t[1])}, {int(t[2])})" for t in tris]

        # Build alternating [bone_node_path_from_Skeleton2D, PackedFloat32Array(...)] entries
        n_verts = len(verts)
        weight_mats: list[list[float]] = [[0.0] * n_verts for _ in sm_bones]
        for vi, w_entries in enumerate(weights):
            for b_i, w_val in w_entries:
                bi = int(b_i)
                if 0 <= bi < len(weight_mats):
                    weight_mats[bi][vi] = round(float(w_val), 4)

        bones_gd_items: list[str] = []
        for b_i, sbid in enumerate(sm_bones):
            bpath_s2d = bone_rel_from_skel2d.get(sbid, _safe_gd_name(sbid))
            w_str = ", ".join(str(x) for x in weight_mats[b_i])
            bones_gd_items.append(f'NodePath("{bpath_s2d}"), PackedFloat32Array({w_str})')

        skinned_node_lines.extend([
            '[node name="SkinnedBody" type="Polygon2D" parent="SkeletonRoot/RigOffset"]',
            "z_index = 35",
            f'texture = ExtResource("{eid_skin}")',
            'skeleton = NodePath("../Skeleton2D")',
            f'polygon = PackedVector2Array({", ".join(poly_coords)})',
            f'uv = PackedVector2Array({", ".join(uv_coords)})',
            f'polygons = [{", ".join(tri_entries)}]',
            f'bones = [{", ".join(bones_gd_items)}]',
            "",
        ])

    slot_nodes: list[str] = []
    slot_paths_for_gd: dict[str, str] = {}
    loadout_res_paths: dict[str, dict[str, str]] = {}
    slot_var_by_key = {
        (str(s["slot"]), str(v.get("variant_id") or "")): v
        for s in char_data.get("slots", [])
        for v in s.get("variants", [])
    }

    for lo_name, lo_map in (char_data.get("loadouts") or {}).items():
        loadout_res_paths[lo_name] = {}
        for sname, vid in lo_map.items():
            if (sname, vid) in part_res_map:
                v_meta = slot_var_by_key.get((sname, vid)) or {}
                if has_skinned_poly and str(v_meta.get("source_kind") or "") == "heuristic_split":
                    continue
                loadout_res_paths[lo_name][sname] = part_res_map[(sname, vid)]

    raw_piv_ovr = char_data.get("pivot_overrides") if isinstance(char_data.get("pivot_overrides"), dict) else {}
    raw_tints = char_data.get("slot_tints") if isinstance(char_data.get("slot_tints"), dict) else {}

    def _hex_to_gd_col(hx: Any) -> str | None:
        s_h = str(hx or "").strip().lstrip("#")
        if len(s_h) == 6:
            try:
                r = int(s_h[0:2], 16) / 255.0
                g = int(s_h[2:4], 16) / 255.0
                b = int(s_h[4:6], 16) / 255.0
                return f"Color({r:.3f}, {g:.3f}, {b:.3f}, 1)"
            except ValueError:
                return None
        return None

    slot_tints_gd: dict[str, str] = {}
    for s in char_data.get("slots", []):
        sname = str(s["slot"])
        eq_vid = str(s.get("equipped") or "none")
        bid = str(s.get("bone_id") or order[0])
        parent_path = bone_rel_from_char.get(bid, "SkeletonRoot/RigOffset/Skeleton2D")
        s_node_name = f"Slot_{export_formats.to_pascal_node_name(sname)}"
        slot_paths_for_gd[sname] = f"{parent_path}/{s_node_name}"

        var_obj = next((v for v in s.get("variants", []) if v.get("variant_id") == eq_vid), None)
        pov = raw_piv_ovr.get(sname) if isinstance(raw_piv_ovr.get(sname), dict) else {}
        tex_line = ""
        off_x, off_y = 0.0, 0.0
        spr_off_x, spr_off_y = 0.0, 0.0
        scale_val = 1.0
        if var_obj and (sname, eq_vid) in part_res_map:
            key = (sname, eq_vid)
            if key not in ext_by_part:
                eid = f"{ext_idx}_{_safe_gd_name(sname)}_{_safe_gd_name(eq_vid)}"
                ext_idx += 1
                ext_by_part[key] = eid
                ext_lines.append(f'[ext_resource type="Texture2D" path="{part_res_map[key]}" id="{eid}"]')
            tex_line = f'texture = ExtResource("{ext_by_part[key]}")\n'
            off_x = round(float(pov.get("offset_x", var_obj.get("offset_x", 0.0))) * csz, 2)
            off_y = round(float(pov.get("offset_y", var_obj.get("offset_y", 0.0))) * csz, 2)
            scale_val = float(var_obj.get("scale", 1.0)) * (csz / float(var_obj.get("ref_canvas", 256)))
            part_file = (cdir / str(var_obj.get("file") or "")).resolve()
            if part_file.is_file():
                with Image.open(part_file) as pim:
                    pv_x = float(pov.get("pivot_x", var_obj.get("pivot_x", pim.width * 0.5)))
                    pv_y = float(pov.get("pivot_y", var_obj.get("pivot_y", pim.height * 0.5)))
                    spr_off_x = round(pim.width * 0.5 - pv_x, 2)
                    spr_off_y = round(pim.height * 0.5 - pv_y, 2)

        tint_hx = str(raw_tints.get(sname) or "").strip()
        tint_gd = _hex_to_gd_col(tint_hx)
        if tint_hx.startswith("#") and tint_gd:
            slot_tints_gd[sname] = tint_hx
        mod_line = f"modulate = {tint_gd}\n" if tint_gd else ""

        z_index = int((bones_by_id.get(bid) or {}).get("z", 40)) + int(s.get("z_bias", 0))
        hide_heuristic_under_skin = has_skinned_poly and var_obj and str(var_obj.get("source_kind") or "") == "heuristic_split"
        vis_line = "" if (s.get("visible", True) and not hide_heuristic_under_skin) else "visible = false\n"
        slot_nodes.extend([
            f'[node name="{s_node_name}" type="Sprite2D" parent="{parent_path}"]',
            f"{tex_line}{vis_line}{mod_line}z_index = {z_index}",
            f"position = Vector2({off_x}, {off_y})",
            f"offset = Vector2({spr_off_x}, {spr_off_y})",
            f"scale = Vector2({scale_val:.3f}, {scale_val:.3f})",
            "",
        ])

    bone_nodes: list[str] = []
    for bid in order:
        bdef = bones_by_id[bid]
        par = bdef.get("parent")
        bx, by = _bone_xy(bid)
        if par and par in bones_by_id:
            px_par, py_par = _bone_xy(par)
            rx = round((bx - px_par) * csz, 2)
            ry = round((by - py_par) * csz, 2)
        else:
            rx = round(bx * csz, 2)
            ry = round(by * csz, 2)
        blen = round(float(bdef.get("length", 0.14)) * csz, 2)
        bone_nodes.extend([
            f'[node name="{_safe_gd_name(bid)}" type="Bone2D" parent="{bone_parent_node_in_tscn[bid]}"]',
            f"position = Vector2({rx}, {ry})",
            f"rest = Transform2D(1, 0, 0, 1, {rx}, {ry})",
            f"length = {blen}",
            "bone_angle = 1.5708",
            "auto_calculate_length_and_angle = false",
            "",
        ])

    load_steps = len(ext_lines) + 2
    px_line = "texture_filter = 1\n" if bool(char_data.get("pixel_crisp", False)) else ""
    tscn_txt = "\n".join([
        f'[gd_scene load_steps={load_steps} format=3]',
        "",
        *ext_lines,
        "",
        '[sub_resource type="CircleShape2D" id="CircleShape2D_rig"]',
        "radius = 28.0",
        "",
        '[node name="ModularRigCharacter" type="CharacterBody2D"]',
        f'{px_line}script = ExtResource("2_rigscript")',
        "",
        '[node name="SkeletonRoot" type="Node2D" parent="."]',
        "position = Vector2(0, 0)",
        "",
        '[node name="RigOffset" type="Node2D" parent="SkeletonRoot"]',
        f"position = Vector2({-csz * 0.5:.1f}, {-csz * 0.90:.1f})",
        "",
        '[node name="Skeleton2D" type="Skeleton2D" parent="SkeletonRoot/RigOffset"]',
        "",
        *bone_nodes,
        *skinned_node_lines,
        *slot_nodes,
        '[node name="AnimationPlayer" type="AnimationPlayer" parent="."]',
        'libraries = {\n&"": ExtResource("1_animlib")\n}',
        "",
        '[node name="CollisionShape2D" type="CollisionShape2D" parent="."]',
        "position = Vector2(0, -24)",
        'shape = SubResource("CircleShape2D_rig")',
        "",
    ])

    slot_paths_gd = json.dumps(slot_paths_for_gd, indent=2)
    loadouts_gd = json.dumps(loadout_res_paths, indent=2)
    slot_tints_json = json.dumps(slot_tints_gd, indent=2)
    # Build Z_OVERRIDES keyed by direction mapping slot_name -> z_index
    default_slot_z = {
        str(s["slot"]): int((bones_by_id.get(str(s.get("bone_id") or "")) or {}).get("z", 40)) + int(s.get("z_bias", 0))
        for s in char_data.get("slots", [])
    }
    z_overrides_table: dict[str, dict[str, int]] = {"e": dict(default_slot_z), "w": dict(default_slot_z), "s": dict(default_slot_z)}
    for dir_k, bone_z_map in (rig.get("z_overrides") or {}).items():
        if not isinstance(bone_z_map, dict):
            continue
        dz: dict[str, int] = dict(default_slot_z)
        for s in char_data.get("slots", []):
            sname = str(s["slot"])
            bid = str(s.get("bone_id") or "")
            if bid in bone_z_map:
                dz[sname] = int(bone_z_map[bid]) + int(s.get("z_bias", 0))
        z_overrides_table[str(dir_k)] = dz
    z_ovr_gd = json.dumps(z_overrides_table, indent=2)

    gd_txt = "\n".join([
        "extends CharacterBody2D",
        "",
        "signal dopesheet_event(event_name: String)",
        "",
        '@export var move_speed: float = 280.0',
        f'@export var active_loadout: String = "{char_data.get("active_loadout", "default")}"',
        "@export var current_dir: String = \"e\"",
        "",
        "@onready var skeleton_root: Node2D = $SkeletonRoot",
        "@onready var skeleton_2d: Skeleton2D = $SkeletonRoot/RigOffset/Skeleton2D",
        "@onready var anim_player: AnimationPlayer = $AnimationPlayer",
        "",
        f"const SLOT_NODE_PATHS: Dictionary = {slot_paths_gd}",
        f"const LOADOUT_TEXTURES: Dictionary = {loadouts_gd}",
        f"const SLOT_TINTS: Dictionary = {slot_tints_json}",
        f"const Z_OVERRIDES: Dictionary = {z_ovr_gd}",
        "",
        "var current_action: String = \"idle\"",
        "",
        "func _ready() -> void:",
        "\tapply_loadout(active_loadout)",
        "\tset_direction(current_dir)",
        "\tplay_action(\"idle\", current_dir)",
        "",
        "func set_direction(dir: String) -> void:",
        "\tcurrent_dir = dir",
        "\tif skeleton_root:",
        "\t\tskeleton_root.scale.x = -1.0 if dir in [\"w\", \"nw\", \"sw\"] else 1.0",
        "\tvar zmap: Dictionary = Z_OVERRIDES.get(dir, Z_OVERRIDES.get(\"e\", {}))",
        "\tfor sname in SLOT_NODE_PATHS.keys():",
        "\t\tvar node := get_node_or_null(SLOT_NODE_PATHS[sname]) as Sprite2D",
        "\t\tif node and zmap.has(sname):",
        "\t\t\tnode.z_index = int(zmap[sname])",
        "",
        "func set_equipment_slot(slot_name: String, tex: Texture2D, tint: Color = Color.WHITE) -> void:",
        "\tif not SLOT_NODE_PATHS.has(slot_name):",
        "\t\treturn",
        "\tvar node := get_node_or_null(SLOT_NODE_PATHS[slot_name]) as Sprite2D",
        "\tif node:",
        "\t\tvar eff_tint: Color = Color.html(SLOT_TINTS[slot_name]) if (tint == Color.WHITE and SLOT_TINTS.has(slot_name)) else tint",
        "\t\tnode.texture = tex",
        "\t\tnode.visible = tex != null",
        "\t\tnode.modulate = eff_tint",
        "",
        "func apply_loadout(loadout_name: String) -> void:",
        "\tif not LOADOUT_TEXTURES.has(loadout_name):",
        "\t\treturn",
        "\tactive_loadout = loadout_name",
        "\tvar lo: Dictionary = LOADOUT_TEXTURES[loadout_name]",
        "\tfor sname in SLOT_NODE_PATHS.keys():",
        "\t\tvar res_path: String = str(lo.get(sname, \"\"))",
        "\t\tif res_path.is_empty():",
        "\t\t\tset_equipment_slot(sname, null)",
        "\t\telif ResourceLoader.exists(res_path):",
        "\t\t\tset_equipment_slot(sname, load(res_path) as Texture2D)",
        "",
        "func play_action(act: String, dir: String = \"e\") -> void:",
        "\tcurrent_action = act",
        "\tset_direction(dir)",
        "\tif anim_player and anim_player.has_animation(act):",
        "\t\tif anim_player.current_animation != act or not anim_player.is_playing():",
        "\t\t\tanim_player.play(act)",
        "",
        "func _on_dopesheet_event(event_name: String) -> void:",
        "\tdopesheet_event.emit(event_name)",
        "",
    ])
    return tscn_txt, gd_txt, lib_tres


def export_modular_character_pack(
    mod_root: Path,
    rigs_root: Path,
    packs_root: Path,
    char_id: str,
    *,
    target_engine: str = "godot4",
    godot_res_root: str = "",
    pack_name: str = "",
) -> dict[str, Any]:
    engine = str(target_engine or "godot4").strip().lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported target_engine {engine!r}; supported: {SUPPORTED_ENGINES}")

    char_data = modular_character.get_modular_character(mod_root, char_id)
    if char_data is None:
        raise FileNotFoundError(f"Unknown modular character: {char_id}")
    rig = animation_rig.get_rig(rigs_root, str(char_data["rig_id"]))
    if rig is None:
        raise ValueError(f"Unknown rig: {char_data['rig_id']}")

    cdir = modular_character.safe_mod_char_dir(mod_root, char_id)
    slug = modular_character.sanitize_slug(pack_name or char_id)[:20].strip("_-") or "modchar"
    ts_utc = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    pack_id = f"{ts_utc}_{slug}_{engine}"
    res_root = export_formats.normalize_godot_res_root(godot_res_root, slug) if engine == "godot4" else None

    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = (packs_root / pack_id).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    tex_files: list[str] = []
    aseprite_files: list[str] = []
    clips_for_tres: list[dict[str, Any]] = []
    part_res_map: dict[tuple[str, str], str] = {}

    # 1. Copy separated layered equipment part PNGs
    for s in char_data.get("slots", []):
        sname = str(s["slot"])
        for v in s.get("variants", []):
            rel = str(v.get("file") or "")
            src = (cdir / rel).resolve()
            if not src.is_file():
                continue
            dst_rel = f"textures/parts/{sname}/{src.name}"
            dst = pack_dir / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            tex_files.append(dst_rel)
            if res_root:
                part_res_map[(sname, str(v["variant_id"]))] = f"{res_root}/{dst_rel}"

    # 2. Copy baked spritesheets + Aseprite JSONs
    for clip in char_data.get("clips", []):
        cname = str(clip["clip_name"])
        ssrc = (cdir / str(clip.get("sheet_file") or "")).resolve()
        jsrc = (cdir / str(clip.get("anim_json_file") or "")).resolve()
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

    # 3. Generic rig skeleton descriptor
    skeleton_payload = {
        "schema_version": 1,
        "char_id": char_data["id"],
        "rig": rig,
        "loadouts": char_data.get("loadouts") or {},
        "active_loadout": char_data.get("active_loadout"),
        "dopesheet_overrides": char_data.get("dopesheet_overrides") or {"bone_rot": {}, "bone_scale": {}, "clips": {}},
        "slots": [
            {
                "slot": s["slot"],
                "bone_id": s["bone_id"],
                "z_bias": s.get("z_bias", 0),
                "equipped": s.get("equipped"),
                "variants": [
                    {
                        "variant_id": v["variant_id"],
                        "label": v.get("label"),
                        "texture_file": f"textures/parts/{s['slot']}/{Path(v['file']).name}",
                        "pivot_x": v.get("pivot_x"),
                        "pivot_y": v.get("pivot_y"),
                        "scale": v.get("scale", 1.0),
                    }
                    for v in s.get("variants", [])
                ],
            }
            for s in char_data.get("slots", [])
        ],
    }
    (pack_dir / "rig_skeleton.json").write_text(json.dumps(skeleton_payload, indent=2), encoding="utf-8")

    engine_files: list[str] = ["rig_skeleton.json"]
    clip_names: list[str] = [c["clip_name"] for c in clips_for_tres]

    if engine == "godot4":
        assert res_root is not None
        res_dir = pack_dir / "resources"
        scenes_dir = pack_dir / "scenes"
        res_dir.mkdir(parents=True, exist_ok=True)
        scenes_dir.mkdir(parents=True, exist_ok=True)

        # (A) Baked SpriteFrames + state-machine character controller supporting *_to_idle transitions
        if clips_for_tres:
            tres_txt, clip_names = export_formats.build_godot_combined_spriteframes_tres(clips_for_tres, res_root)
            (res_dir / "character_modular_frames.tres").write_text(tres_txt, encoding="utf-8")
            engine_files.append("resources/character_modular_frames.tres")

            csz = int(char_data.get("cell_size") or 256)
            off = export_formats._resolve_pivot_offset(csz, csz, "bottom-center", pivot_x=0.5, pivot_y=0.90)
            assert off is not None
            default_clip = clip_names[0]
            px_line = "texture_filter = 1\n" if bool(char_data.get("pixel_crisp", False)) else ""

            (scenes_dir / "modular_character.gd").write_text(
                "\n".join([
                    "extends CharacterBody2D",
                    "",
                    f'@export var active_loadout: String = "{char_data.get("active_loadout", "default")}"',
                    "@export var current_dir: String = \"e\"",
                    "",
                    "@onready var sprite: AnimatedSprite2D = $AnimatedSprite2D",
                    "var _pending_transition: String = \"\"",
                    "",
                    "func _ready() -> void:",
                    "\tif sprite:",
                    "\t\tsprite.animation_finished.connect(_on_anim_finished)",
                    "\tplay_state(\"idle\")",
                    "",
                    "func play_state(act: String) -> void:",
                    "\tvar exact: StringName = StringName(\"%s_%s_%s\" % [active_loadout, act, current_dir])",
                    "\tif sprite and sprite.sprite_frames and sprite.sprite_frames.has_animation(exact):",
                    "\t\tsprite.play(exact)",
                    "",
                    "func trigger_action(act: String) -> void:",
                    "\t_pending_transition = \"%s_to_idle\" % act",
                    "\tplay_state(act)",
                    "",
                    "func _on_anim_finished() -> void:",
                    "\tif _pending_transition != \"\":",
                    "\t\tvar tr: String = _pending_transition",
                    "\t\t_pending_transition = \"\"",
                    "\t\tvar tr_name: StringName = StringName(\"%s_%s_%s\" % [active_loadout, tr, current_dir])",
                    "\t\tif sprite and sprite.sprite_frames.has_animation(tr_name):",
                    "\t\t\tsprite.play(tr_name)",
                    "\t\t\treturn",
                    "\tplay_state(\"idle\")",
                    "",
                ]),
                encoding="utf-8",
            )
            engine_files.append("scenes/modular_character.gd")

            (scenes_dir / "modular_character.tscn").write_text(
                f'''[gd_scene load_steps=4 format=3]

[ext_resource type="SpriteFrames" path="{res_root}/resources/character_modular_frames.tres" id="1_frames"]
[ext_resource type="Script" path="{res_root}/scenes/modular_character.gd" id="2_script"]

[sub_resource type="CircleShape2D" id="CircleShape2D_body"]
radius = 28.0

[node name="ModularCharacter" type="CharacterBody2D"]
{px_line}script = ExtResource("2_script")

[node name="AnimatedSprite2D" type="AnimatedSprite2D" parent="."]
sprite_frames = ExtResource("1_frames")
animation = &"{default_clip}"
autoplay = "{default_clip}"
offset = Vector2({off[0]}, {off[1]})

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
position = Vector2(0, -24)
shape = SubResource("CircleShape2D_body")
''',
                encoding="utf-8",
            )
            engine_files.append("scenes/modular_character.tscn")

        # (B) Live Swappable Hierarchical Skeleton2D + Bone2D + Weighted Polygon2D Rig
        skinned_mesh_obj: dict[str, Any] | None = None
        skinned_tex_res = ""
        sm_rel = str(char_data.get("skinned_mesh_file") or "").strip()
        sh_rel = str(char_data.get("skinned_hero_file") or "").strip()
        if sm_rel and sh_rel and (cdir / sm_rel).is_file() and (cdir / sh_rel).is_file():
            skinned_mesh_obj = json.loads((cdir / sm_rel).read_text(encoding="utf-8"))
            sh_dst_rel = "textures/parts/_skinned_hero.png"
            sh_dst = pack_dir / sh_dst_rel
            sh_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cdir / sh_rel, sh_dst)
            if sh_dst_rel not in tex_files:
                tex_files.append(sh_dst_rel)
            skinned_tex_res = f"{res_root}/{sh_dst_rel}"

        tscn_txt, gd_txt, lib_tres = _build_godot_live_rig_tscn_and_gd(
            cdir,
            char_data,
            rig,
            res_root,
            part_res_map,
            skinned_mesh=skinned_mesh_obj,
            skinned_tex_res=skinned_tex_res,
        )
        (res_dir / "rig_animations.tres").write_text(lib_tres, encoding="utf-8")
        (scenes_dir / "modular_rig.gd").write_text(gd_txt, encoding="utf-8")
        (scenes_dir / "modular_rig.tscn").write_text(tscn_txt, encoding="utf-8")
        engine_files.extend(["resources/rig_animations.tres", "scenes/modular_rig.gd", "scenes/modular_rig.tscn"])
    elif engine == "unity":
        u_root = pack_dir / "unity" / "Assets" / "GameAssetStudio" / "ModChars" / slug
        u_tex = u_root / "Textures"
        u_parts = u_root / "Parts"
        u_anim = u_root / "Animations"
        u_ed = pack_dir / "unity" / "Assets" / "Editor"
        u_tex.mkdir(parents=True, exist_ok=True)
        u_parts.mkdir(parents=True, exist_ok=True)
        u_anim.mkdir(parents=True, exist_ok=True)
        u_ed.mkdir(parents=True, exist_ok=True)
        is_px = bool(char_data.get("pixel_crisp", False))
        unity_clips: list[str] = []
        for clip in clips_for_tres:
            cname = str(clip["clip_name"])
            src = pack_dir / str(clip["sheet_rel_path"])
            if not src.is_file():
                continue
            dst = u_tex / src.name
            shutil.copy2(src, dst)
            with Image.open(dst) as cim:
                sw, sh = cim.size
            aj = clip["anim_json"]
            sguid = engine_integrations.deterministic_guid(f"modchar:{char_data['id']}:{cname}")
            meta_txt, fids = engine_integrations.build_unity_sprite_meta(
                sguid, width=sw, height=sh, frames=aj.get("frames") or [], ppu=100,
                pivot_x=0.5, pivot_y=0.90, pixel_crisp=is_px, sprite_prefix=cname,
            )
            (u_tex / f"{src.name}.meta").write_text(meta_txt, encoding="utf-8")
            anim_rel = f"unity/Assets/GameAssetStudio/ModChars/{slug}/Animations/{cname}.anim"
            (pack_dir / anim_rel).write_text(
                engine_integrations.build_unity_anim_yaml(
                    cname, sguid, fids, fps=int(aj.get("fps") or 12), loop=bool(aj.get("loop", True)),
                ),
                encoding="utf-8",
            )
            t_rel = f"unity/Assets/GameAssetStudio/ModChars/{slug}/Textures/{src.name}"
            engine_files.extend([t_rel, f"{t_rel}.meta", anim_rel])
            unity_clips.append(cname)

        # Export separated layered slot Parts/*.png + normalized pivot .png.meta
        pivot_ovr = char_data.get("pivot_overrides") if isinstance(char_data.get("pivot_overrides"), dict) else {}
        for s in char_data.get("slots", []):
            sname = str(s["slot"])
            pov = pivot_ovr.get(sname) if isinstance(pivot_ovr.get(sname), dict) else {}
            for v in s.get("variants", []):
                vrel = str(v.get("file") or "")
                vsrc = (cdir / vrel).resolve()
                if not vsrc.is_file():
                    continue
                pdst_dir = u_parts / sname
                pdst_dir.mkdir(parents=True, exist_ok=True)
                pdst = pdst_dir / vsrc.name
                shutil.copy2(vsrc, pdst)
                with Image.open(pdst) as pim:
                    pw, ph = pim.size
                px_loc = float(pov.get("pivot_x", v.get("pivot_x", pw * 0.5)))
                py_loc = float(pov.get("pivot_y", v.get("pivot_y", ph * 0.5)))
                px_norm = max(0.0, min(1.0, px_loc / max(1.0, float(pw))))
                py_norm = max(0.0, min(1.0, py_loc / max(1.0, float(ph))))
                pguid = engine_integrations.deterministic_guid(f"modpart:{char_data['id']}:{sname}:{v['variant_id']}")
                pmeta_txt, _ = engine_integrations.build_unity_sprite_meta(
                    pguid,
                    width=pw,
                    height=ph,
                    frames=None,
                    ppu=100,
                    pivot_x=px_norm,
                    pivot_y=py_norm,
                    pixel_crisp=is_px,
                    sprite_prefix=str(v["variant_id"]),
                )
                (pdst_dir / f"{vsrc.name}.meta").write_text(pmeta_txt, encoding="utf-8")
                prel = f"unity/Assets/GameAssetStudio/ModChars/{slug}/Parts/{sname}/{vsrc.name}"
                engine_files.extend([prel, f"{prel}.meta"])

        u_skel_rel = f"unity/Assets/GameAssetStudio/ModChars/{slug}/rig_skeleton.json"
        shutil.copy2(pack_dir / "rig_skeleton.json", pack_dir / u_skel_rel)
        pascal = engine_integrations.safe_cs_identifier(f"ImportModChar_{slug}", "ImportModChar")
        cs_rel = "unity/Assets/Editor/ModularRigImporter.cs"
        (pack_dir / cs_rel).write_text(
            engine_integrations.build_unity_modular_rig_importer_cs(
                pascal,
                f"Tools/GameAssetStudio/ModChars/{pascal}",
                asset_root=f"Assets/GameAssetStudio/ModChars/{slug}",
                char_name=str(char_data.get("name") or slug),
                rig=rig,
                slots=list(char_data.get("slots") or []),
                clip_names=unity_clips,
                cell_size=int(char_data.get("cell_size") or 256),
            ),
            encoding="utf-8",
        )
        engine_files.extend([u_skel_rel, cs_rel])

    if engine == "godot4":
        assert res_root is not None
        import_sidecars = export_formats.write_godot_import_sidecars_for_pack(
            pack_dir,
            res_root,
            pixel_crisp=bool(char_data.get("pixel_crisp", False)),
        )
        engine_files.extend(s for s in import_sidecars if s not in engine_files)

    manifest_out = {
        "schema_version": 1,
        "pack_id": pack_id,
        "char_id": char_data["id"],
        "rig_id": char_data["rig_id"],
        "active_loadout": char_data.get("active_loadout"),
        "target_engine": engine,
        "godot_res_root": res_root,
        "clip_names": clip_names,
        "engine_files": engine_files,
        "aseprite_files": aseprite_files,
        "texture_files": tex_files,
    }
    (pack_dir / "modular_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    (pack_dir / "IMPORT_README.md").write_text(
        f"# {char_data['name']} — Modular Rigged Character Pack ({engine})\n\n"
        f"- **Rig ID:** `{char_data['rig_id']}`\n"
        f"- **Active Loadout:** `{char_data.get('active_loadout')}`\n"
        f"- **Live Bone Rig:** `{res_root + '/scenes/modular_rig.tscn' if res_root else 'rig_skeleton.json'}`\n"
        f"- **Separated Parts:** {len(part_res_map) or len(tex_files)} texture files\n",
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
        "char_id": char_data["id"],
        "target_engine": engine,
        "rig_id": char_data["rig_id"],
        "clips_exported": len(clips_for_tres),
        "clip_names": clip_names,
        "pack_dir": f"output/packs/{pack_id}",
        "download_url": f"/api/packs/{pack_id}.zip",
        "godot_res_root": res_root,
        "manifest_path": f"output/packs/{pack_id}/modular_manifest.json",
        "files_count": len(all_files),
        "godot_files": engine_files if engine == "godot4" else [],
        "aseprite_files": aseprite_files,
        "engine_files": engine_files,
    }
