"""Slice 30 regression suite: Geodesic Delaunay Skinned Mesh, 15-Bone IK Rig, Structural QA Gates, Godot 4 Skeleton2D/Polygon2D, Unity Prefab Importer & UI/API."""

from __future__ import annotations

import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import generate_modular_character as gen_mod  # noqa: E402
from studio_runtime import (  # noqa: E402
    animation_rig,
    export_validator,
    modular_character,
    modular_character_exporters,
    skinned_mesh,
)
from studio_ui import server as ui_server  # noqa: E402


def _draw_lantern_hero_sprite(w: int = 160, h: int = 160) -> Image.Image:
    """Draw connected humanoid silhouette (torso, head, two separated legs, raised outstretched arm holding hanging lantern beside front leg with clear vertical air gap)."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Head
    d.ellipse((66, 18, 94, 46), fill=(224, 184, 148, 255))
    # Torso + Pelvis (x=66..94, y=44..96)
    d.rounded_rectangle((66, 44, 94, 96), radius=6, fill=(58, 108, 168, 255))
    # Back leg (x=66..76, y=94..144) & Front leg (x=82..94, y=94..144) separated cleanly
    d.rectangle((66, 94, 76, 144), fill=(72, 62, 54, 255))
    d.rectangle((82, 94, 94, 144), fill=(86, 74, 62, 255))
    # Back arm tucked left (x=54..68, y=48..84)
    d.rectangle((54, 48, 68, 84), fill=(112, 124, 144, 255))
    # Front arm reaching right from shoulder (x=92..126, y=48..62)
    d.rectangle((92, 48, 126, 62), fill=(154, 168, 190, 255))
    # Lantern handle & glowing lantern body hanging down at x=112..130, y=60..118 — separated from front_leg (x=94) by 18 px air gap!
    d.rectangle((117, 60, 123, 84), fill=(92, 72, 52, 255))
    d.rounded_rectangle((110, 82, 130, 118), radius=5, fill=(246, 186, 56, 255))
    return im


def test_geodesic_skinned_mesh_lantern_isolation_and_rasterizer() -> None:
    rig = animation_rig.BUILTIN_RIGS["humanoid_standard"]
    hero = _draw_lantern_hero_sprite(160, 160)
    mesh, canonical = skinned_mesh.build_geodesic_skinned_mesh(
        hero,
        rig,
        grid_step=10,
        boundary_step=8,
        work_size=160,
        already_canonical=True,
    )
    assert len(mesh["vertices"]) > 40
    assert len(mesh["triangles"]) > 40

    # Verify exterior air-gap triangle pruning: no triangle barycenter outside foreground mask
    c_arr = np.asarray(canonical, dtype=np.uint8)
    alpha = c_arr[:, :, 3]
    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    for t0, t1, t2 in mesh["triangles"]:
        bcx = int(round((verts[t0, 0] + verts[t1, 0] + verts[t2, 0]) / 3.0))
        bcy = int(round((verts[t0, 1] + verts[t1, 1] + verts[t2, 1]) / 3.0))
        assert 0 <= bcx < 160 and 0 <= bcy < 160
        # Check in 3x3 dilated region
        assert np.any(alpha[max(0, bcy - 1):min(160, bcy + 2), max(0, bcx - 1):min(160, bcx + 2)] > 16)

    # Check geodesic isolation on hanging lantern vertices (x >= 110, y >= 82):
    # In Euclidean distance, the lantern is only ~18 px from front_leg, vs ~30+ px along arm -> geodesic path via front_arm/weapon_socket must dominate!
    bone_ids = mesh["bone_ids"]
    idx_arm = bone_ids.index("front_arm")
    idx_wpn = bone_ids.index("weapon_socket")
    idx_leg = bone_ids.index("front_leg")
    lantern_verts = [
        i for i, (vx, vy) in enumerate(mesh["vertices"])
        if vx >= 108 and vy >= 80
    ]
    assert lantern_verts, "Expected mesh vertices covering hanging lantern"
    for vi in lantern_verts:
        w_map = {int(bi): float(wv) for bi, wv in mesh["weights"][vi]}
        arm_plus_wpn = w_map.get(idx_arm, 0.0) + w_map.get(idx_wpn, 0.0)
        leg_w = w_map.get(idx_leg, 0.0)
        assert arm_plus_wpn > 0.95, f"Lantern vertex {vi} lost arm/weapon weight: {w_map}"
        assert leg_w < 0.05, f"Lantern vertex {vi} leaked Euclidean weight to leg: {w_map}"

    # Verify rasterizer speed (< 0.5s), zero dark fringe on transparent pixels, and exact rest pose fidelity
    rest_pose = animation_rig.evaluate_rig_pose(rig, "idle", 0.0, direction="e")
    t0 = time.perf_counter()
    rendered_rest = skinned_mesh.rasterize_skinned_mesh(canonical, mesh, rest_pose, out_size=256)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Skinned rasterizer took {elapsed:.3f}s (>0.5s budget)"

    r_arr = np.asarray(rendered_rest, dtype=np.uint8)
    assert r_arr.shape == (256, 256, 4)
    # Zero RGB bleed on fully transparent pixels
    assert not np.any(r_arr[r_arr[:, :, 3] == 0, :3] != 0)

    canon_256 = np.asarray(canonical.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
    inter = np.count_nonzero((r_arr[:, :, 3] > 20) & (canon_256[:, :, 3] > 20))
    union = np.count_nonzero((r_arr[:, :, 3] > 20) | (canon_256[:, :, 3] > 20))
    assert (inter / max(1, union)) >= 0.90

    # Verify attack pose visibly moves lantern/arm without detaching or corrupting alpha
    att_pose = animation_rig.evaluate_rig_pose(rig, "attack", 0.48, direction="e")
    rendered_att = skinned_mesh.rasterize_skinned_mesh(canonical, mesh, att_pose, out_size=256)
    att_arr = np.asarray(rendered_att, dtype=np.uint8)
    assert float(np.abs(att_arr.astype(np.float32) - r_arr.astype(np.float32)).mean()) > 4.0


def test_two_bone_ik_and_humanoid_15bone_floor_clamp() -> None:
    # Exact 3-4-5 right triangle IK reach check
    ang1_deg, local_ang2_deg = animation_rig.solve_two_bone_ik((0.0, 0.0), (0.0, 5.0), 3.0, 4.0, bend_dir=1.0)
    a1 = math.radians(ang1_deg)
    a2 = math.radians(ang1_deg + local_ang2_deg)
    eff_x = 3.0 * (-math.sin(a1)) + 4.0 * (-math.sin(a2))
    eff_y = 3.0 * math.cos(a1) + 4.0 * math.cos(a2)
    assert math.hypot(eff_x - 0.0, eff_y - 5.0) < 1e-2

    rig15 = animation_rig.BUILTIN_RIGS["humanoid_15bone_ik"]
    assert len(rig15["bones"]) == 15
    assert "humanoid_15bone_ik" in {r["id"] for r in animation_rig.list_rigs(Path("/nonexistent"))}

    # Check floor clamp <= 0.90 across full walk cycle + non-trivial knee flexion
    knee_angles: list[float] = []
    for t_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        pose = animation_rig.evaluate_rig_pose(rig15, "walk", t_val, direction="e")
        for leg_bid in ("front_thigh", "front_shin", "back_thigh", "back_shin"):
            assert pose[leg_bid]["world_y"] <= 0.90 + 1e-4
            assert pose[leg_bid]["end_y"] <= 0.90 + 1e-4
        knee_angles.append(abs(float(pose["front_shin"]["local_angle_deg"])))
    assert max(knee_angles) > 5.0, "Expected non-zero knee bend on humanoid_15bone_ik walk cycle"

    # Default humanoid_standard must NOT self-collide weapon backwards through head or squash South direction
    rig11 = animation_rig.BUILTIN_RIGS["humanoid_standard"]
    ant = animation_rig.evaluate_rig_pose(rig11, "attack", 0.24, direction="e")
    assert ant["weapon_socket"]["world_angle_deg"] > -60.0

    pose_s_nosquash = animation_rig.evaluate_rig_pose(rig11, "attack", 0.48, direction="s", allow_direction_squash=False)
    pose_e_nosquash = animation_rig.evaluate_rig_pose(rig11, "attack", 0.48, direction="e", allow_direction_squash=False)
    assert abs(abs(pose_s_nosquash["pelvis"]["dx"]) - abs(pose_e_nosquash["pelvis"]["dx"])) < 1e-4


def test_modular_qa_fails_legacy_guillotine_and_passes_geodesic_mesh(tmp_path: Path) -> None:
    mod_root = tmp_path / "mod"
    rigs_root = tmp_path / "rigs"
    mod_root.mkdir()
    rigs_root.mkdir()

    # 1. Geodesic skinned import of connected character scores >= 90 with zero structural flags
    hero = _draw_lantern_hero_sprite(160, 160)
    geodesic_ch = modular_character.import_sprite_as_heuristic_layers(
        mod_root, rigs_root, char_name="Lantern Paladin", sprite_im=hero, rig_id="humanoid_standard"
    )
    qa_good = geodesic_ch["qa_summary"]
    assert geodesic_ch["deform_mode"] == "geodesic_skinned_mesh"
    assert qa_good["deform_mode"] == "geodesic_skinned_mesh"
    assert qa_good["avg_score"] >= 90, f"Expected high QA score, got {qa_good}"
    assert "exposed_slice_seam" not in qa_good["flags"]
    assert "detached_limb_island" not in qa_good["flags"]
    assert "rest_pose_misalignment" not in qa_good["flags"]

    # 2. Broken legacy guillotine character (strip skinned mesh files + add flat box slice seams + detached island + mixed starter slot)
    broken_dir = modular_character.safe_mod_char_dir(mod_root, geodesic_ch["id"])
    for key in ("skinned_mesh_file", "skinned_hero_file"):
        rel = geodesic_ch.get(key)
        if rel and (broken_dir / rel).is_file():
            (broken_dir / rel).unlink()
    raw = json.loads((broken_dir / "modular_character.json").read_text(encoding="utf-8"))
    raw["skinned_mesh_file"] = None
    raw["skinned_hero_file"] = None
    raw["deform_mode"] = "segmented_fk"

    # Write a flat guillotine-cut torso block hitting all crop edges cleanly (48x48 solid edge)
    guillotine_box = Image.new("RGBA", (48, 48), (110, 140, 200, 255))
    guillotine_box.save(broken_dir / "parts" / "torso" / "heuristic_import.png")

    # Mix one active starter slot onto hero_sprite loadout & push weapon offset to spawn detached island
    raw["loadouts"]["hero_sprite"]["armor"] = "iron_cuirass"
    for s in raw["slots"]:
        if s["slot"] == "armor":
            s["equipped"] = "iron_cuirass"
        if s["slot"] == "front_leg":
            for v in s["variants"]:
                if v["variant_id"] == "heuristic_import":
                    v["offset_x"] = 0.25
                    v["offset_y"] = 0.20
    (broken_dir / "modular_character.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")

    broken_ch = modular_character.render_modular_clips(
        mod_root, rigs_root, geodesic_ch["id"], actions=["idle", "walk"], transitions=[], directions=["e"]
    )
    qa_bad = broken_ch["qa_summary"]
    assert qa_bad["avg_score"] < 65
    assert "exposed_slice_seam" in qa_bad["flags"]
    assert "mixed_placeholder_and_painted_slots" in qa_bad["flags"]
    assert "detached_limb_island" in qa_bad["flags"]


def test_godot4_skeleton2d_polygon2d_scale_easing_and_z_overrides(tmp_path: Path) -> None:
    mod_root = tmp_path / "mod"
    rigs_root = tmp_path / "rigs"
    packs_root = tmp_path / "packs"
    for d in (mod_root, rigs_root, packs_root):
        d.mkdir()

    hero = _draw_lantern_hero_sprite(160, 160)
    ch = modular_character.import_sprite_as_heuristic_layers(
        mod_root, rigs_root, char_name="Godot Skinned Knight", sprite_im=hero, rig_id="humanoid_standard"
    )
    res = modular_character_exporters.export_modular_character_pack(
        mod_root, rigs_root, packs_root, ch["id"], target_engine="godot4", godot_res_root="res://chars/gknight"
    )
    assert res["ok"] is True
    zp = packs_root / f"{res['pack_id']}.zip"
    val = export_validator.validate_export_pack(zp)
    assert val["valid"] is True, val

    with zipfile.ZipFile(zp, "r") as zf:
        tscn_txt = zf.read("scenes/modular_rig.tscn").decode("utf-8")
        gd_txt = zf.read("scenes/modular_rig.gd").decode("utf-8")
        lib_txt = zf.read("resources/rig_animations.tres").decode("utf-8")

    assert '[node name="SkeletonRoot" type="Node2D"' in tscn_txt
    assert '[node name="RigOffset" type="Node2D" parent="SkeletonRoot"]' in tscn_txt
    assert '[node name="Skeleton2D" type="Skeleton2D" parent="SkeletonRoot/RigOffset"]' in tscn_txt
    assert 'type="Bone2D"' in tscn_txt and "rest = Transform2D(" in tscn_txt
    assert '[node name="SkinnedBody" type="Polygon2D" parent="SkeletonRoot/RigOffset"]' in tscn_txt
    assert 'skeleton = NodePath("../Skeleton2D")' in tscn_txt
    assert "bones = [" in tscn_txt

    assert ':scale"' in lib_txt
    assert ("PackedFloat32Array(-2" in lib_txt or "PackedFloat32Array(2, 0.25, 0.5" in lib_txt)

    assert "const Z_OVERRIDES: Dictionary" in gd_txt
    assert "func set_direction(dir: String)" in gd_txt


def test_unity_modular_rig_parts_meta_and_prefab_importer(tmp_path: Path) -> None:
    mod_root = tmp_path / "mod"
    rigs_root = tmp_path / "rigs"
    packs_root = tmp_path / "packs"
    for d in (mod_root, rigs_root, packs_root):
        d.mkdir()

    ch = modular_character.create_modular_character(
        mod_root, rigs_root, name="Unity IK Hero", char_id="unity_ik", rig_id="humanoid_15bone_ik", cell_size=128
    )
    res = modular_character_exporters.export_modular_character_pack(
        mod_root, rigs_root, packs_root, ch["id"], target_engine="unity"
    )
    assert res["ok"] is True
    zp = packs_root / f"{res['pack_id']}.zip"
    val = export_validator.validate_export_pack(zp)
    assert val["valid"] is True, val

    with zipfile.ZipFile(zp, "r") as zf:
        names = zf.namelist()
        part_pngs = [n for n in names if "/Parts/" in n and n.endswith(".png")]
        part_metas = [n for n in names if "/Parts/" in n and n.endswith(".png.meta")]
        assert len(part_pngs) >= 4
        assert len(part_metas) == len(part_pngs)
        sample_meta = zf.read(part_metas[0]).decode("utf-8")
        assert "spritePivot:" in sample_meta

        assert "unity/Assets/Editor/ModularRigImporter.cs" in names
        cs_txt = zf.read("unity/Assets/Editor/ModularRigImporter.cs").decode("utf-8")
        assert "PrefabUtility.SaveAsPrefabAsset" in cs_txt
        assert "AnimationClip" in cs_txt and '"localScale.x"' in cs_txt and '"localEulerAngles.z"' in cs_txt


@pytest.mark.asyncio
async def test_modular_http_overrides_generate_part_and_prompt_builders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify prompt builders & dry-run CLI for generate_modular_character.py
    p_part, n_part = gen_mod.build_modular_part_prompt(
        "weapon", "glowing runic halberd", style_dna="painterly dark fantasy", character_name="Paladin"
    )
    assert "#1B1E24" in p_part and "halberd" in p_part.lower() and "blurry" in n_part
    p_doll, _ = gen_mod.build_modular_paperdoll_prompt("clockwork paladin", rig_id="humanoid_15bone_ik")
    assert "#1B1E24" in p_doll and "neutral" in p_doll.lower()

    dry_mod = tmp_path / "dry_mod"
    dry_rigs = tmp_path / "dry_rigs"
    dry_proj = tmp_path / "dry_proj"
    dry_jobs = tmp_path / "dry_jobs"
    for p in (dry_mod, dry_rigs, dry_proj, dry_jobs):
        p.mkdir()
    dry_sum = tmp_path / "dry_summary.json"
    rc = gen_mod.main([
        "--mode", "paperdoll",
        "--name", "Dry Run Hero",
        "--prompt", "bronze knight",
        "--mod-root", str(dry_mod),
        "--rigs-root", str(dry_rigs),
        "--projects-root", str(dry_proj),
        "--jobs-root", str(dry_jobs),
        "--summary-out", str(dry_sum),
        "--dry-run",
    ])
    assert rc == 0
    dry_data = json.loads(dry_sum.read_text(encoding="utf-8"))
    assert dry_data["dry_run"] is True and dry_data["mode"] == "paperdoll"

    # 2. HTTP Server routes: PATCH boneOverrides/pivotOverrides + POST /generate_part + POST /generate
    jobs_root = tmp_path / "jobs"
    mod_root = tmp_path / "mod_http"
    rigs_root = tmp_path / "rigs_http"
    proj_root = tmp_path / "proj_http"
    packs_root = tmp_path / "packs_http"
    for p in (jobs_root, mod_root, rigs_root, proj_root, packs_root):
        p.mkdir()

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "MODULAR_CHARS_ROOT", mod_root)
    monkeypatch.setattr(ui_server, "ANIMATION_RIGS_ROOT", rigs_root)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", proj_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)

    hero_im = _draw_lantern_hero_sprite(160, 160)
    ch = modular_character.import_sprite_as_heuristic_layers(
        mod_root, rigs_root, char_name="HTTP Rig Hero", sprite_im=hero_im, rig_id="humanoid_standard"
    )
    cid = ch["id"]

    queued: list[dict[str, Any]] = []
    state = ui_server.StudioState()

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        queued.append(kwargs)
        return {"queue_status": "queued", "queue_position": len(queued)}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    async with TestClient(TestServer(app)) as client:
        # PATCH boneOverrides & pivotOverrides -> persists & rebuilds skinned_mesh.json
        r_patch = await client.patch(f"/api/modular_characters/{cid}", json={
            "boneOverrides": {"front_arm": [0.74, 0.36]},
            "pivotOverrides": {"weapon": {"offset_x": 0.04, "offset_y": -0.02}},
        })
        assert r_patch.status == 200
        d_patch = await r_patch.json()
        mc = d_patch["modular_character"]
        assert mc["bone_overrides"]["front_arm"] == [0.74, 0.36]
        assert mc["pivot_overrides"]["weapon"]["offset_x"] == 0.04
        sm = json.loads((mod_root / cid / "skinned_mesh.json").read_text(encoding="utf-8"))
        # Rest pose px X at CANONICAL_WORK_SIZE for front_arm overridden to 0.74
        assert abs(float(sm["rest_pose_px"]["front_arm"]["x"]) - 0.74 * float(sm["width"])) < 2.0

        # POST /api/modular_characters/{id}/generate_part validation + dispatch
        r_bad_slot = await client.post(f"/api/modular_characters/{cid}/generate_part", json={"slot": "wings_invalid", "prompt": "wings"})
        assert r_bad_slot.status == 400
        r_part = await client.post(f"/api/modular_characters/{cid}/generate_part", json={
            "slot": "weapon",
            "prompt": "sunfire greatsword",
            "variantId": "sunfire_sword",
        })
        assert r_part.status == 200
        d_part = await r_part.json()
        assert d_part["slot"] == "weapon" and d_part["variant_id"] == "sunfire_sword"
        assert queued[-1]["kind"] == "modular_character"
        assert "--mode" in queued[-1]["extra_args"] and "part" in queued[-1]["extra_args"]

        # POST /api/modular_characters/generate dispatch
        r_gen = await client.post("/api/modular_characters/generate", json={
            "name": "Clockwork Hero",
            "rigId": "humanoid_15bone_ik",
            "prompt": "brass clockwork paladin",
        })
        assert r_gen.status == 200
        assert queued[-1]["kind"] == "modular_character"
        assert "paperdoll" in queued[-1]["extra_args"] and "humanoid_15bone_ik" in queued[-1]["extra_args"]
