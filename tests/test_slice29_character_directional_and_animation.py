from __future__ import annotations

import json
import sys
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

from scripts import studio as studio_cli
from studio_runtime import (
    asset_qa,
    character_identity,
    directional_character,
    directional_character_exporters,
    export_formats,
    pack_spritesheet,
)
from studio_ui import server as ui_server


def _draw_knight_sprite(
    w: int,
    h: int,
    *,
    body_w: int = 80,
    body_h: int = 160,
    spear_w: int = 0,
    dx_shift: int = 0,
    dy_foot_puddle: bool = False,
) -> Image.Image:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = w // 2 + dx_shift
    y1 = h - 24
    y0 = max(8, y1 - body_h)
    x0 = cx - body_w // 2
    x1 = cx + body_w // 2
    # Emerald armor torso + gold trim + dark ink outline
    d.rectangle([x0, y0 + body_h // 4, x1, y1], fill=(32, 184, 92, 255), outline=(20, 24, 32, 255), width=3)
    d.ellipse([cx - body_w // 3, y0, cx + body_w // 3, y0 + body_h // 3], fill=(228, 184, 48, 255), outline=(20, 24, 32, 255), width=3)
    if spear_w > 0:
        sy = y0 + body_h // 2
        d.rectangle([cx, sy - 4, min(w - 2, cx + spear_w), sy + 4], fill=(210, 215, 224, 255))
    if dy_foot_puddle:
        # Detached dark shadow puddle below ankle height
        d.ellipse([cx - 30, y1 + 4, cx + 30, min(h - 2, y1 + 18)], fill=(12, 14, 18, 240))
    return im


def test_identity_palette_excludes_dark_ink_outlines_and_oklab_clusters(tmp_path: Path) -> None:
    # Build a synthetic hero sprite with ~40% dark #141820 outer ink outlines + 30% emerald + 30% gold
    arr = np.zeros((160, 160, 4), dtype=np.uint8)
    # Thick outer dark ink border (ring of width ~16px -> ~42% of foreground area)
    arr[10:150, 10:150] = [20, 24, 32, 255]
    # Interior top half bright emerald green, bottom half warm gold
    arr[28:80, 28:132] = [30, 190, 95, 255]
    arr[80:132, 28:132] = [230, 185, 45, 255]

    hero_p = tmp_path / "ink_hero.png"
    Image.fromarray(arr, mode="RGBA").save(hero_p)

    sig = character_identity.extract_hero_color_signature(hero_p)
    dom = sig["dominant_rgb"]
    assert len(dom) >= 2
    # Top swatches must capture emerald and gold, NOT near-black [20, 24, 32]
    for sw in dom[:2]:
        assert max(sw) >= 120, f"Near-black ink polluted dominant swatch: {dom}"
    has_emerald = any(g > 150 and r < 80 for r, g, b in dom)
    has_gold = any(r > 180 and g > 140 and b < 90 for r, g, b in dom)
    assert has_emerald and has_gold, f"Expected emerald + gold in dominant_rgb, got {dom}"


def test_identity_crud_asymmetric_detection_and_attack_archetype_prompts(tmp_path: Path) -> None:
    chars_root = tmp_path / "characters"
    chars_root.mkdir(parents=True)
    hero_p = tmp_path / "knight_hero.png"
    _draw_knight_sprite(256, 256, spear_w=70).save(hero_p)

    saved = character_identity.save_character_identity(
        chars_root,
        {
            "characterId": "moss_paladin",
            "displayName": "Moss Paladin",
            "speciesArchetype": "armored knight",
            "anatomyTraits": ["single amber forehead horn", "green mossy cape"],
            "equipment": ["long halberd", "round wooden shield"],
            "colorPalette": ["moss green", "amber horn"],
            "negativeLocks": ["NEVER draw two horns", "NEVER drop halberd"],
        },
        hero_p,
    )
    assert saved["character_id"] == "moss_paladin"
    assert character_identity.detect_asymmetric_equipment(saved) is True
    assert character_identity.detect_asymmetric_equipment({"display_name": "Slime", "equipment": [], "anatomy_traits": ["gelatinous blob"]}) is False

    updated = character_identity.update_character_identity(
        chars_root,
        "moss_paladin",
        {"displayName": "Moss Guardian", "negativeLocks": ["NEVER drop shield"]},
    )
    assert updated["display_name"] == "Moss Guardian"
    assert updated["negative_locks"] == ["NEVER drop shield"]

    prompts, _ = character_identity.build_identity_pose_prompts(updated, ["front", "attack_pose"], attack_archetype="thrust")
    assert "spear/lance/blade forward thrust lunge" in prompts["attack_pose"].lower()

    # Check front bilateral symmetry computation
    sym_p = tmp_path / "sym_front.png"
    _draw_knight_sprite(256, 256, body_w=90, body_h=170, spear_w=0, dx_shift=0).save(sym_p)
    delta = character_identity.compute_pose_change_vs_ref(sym_p, hero_p)
    assert delta["front_bilateral_symmetry"] >= 0.90

    assert character_identity.delete_character_identity(chars_root, "moss_paladin") is True
    with pytest.raises(FileNotFoundError):
        character_identity.load_character_identity(chars_root, "moss_paladin")


def test_quadruped_torso_height_invariant_across_ew_vs_ns() -> None:
    # Tall 120w x 200h South quadruped vs wide 240w x 120h East profile (nose-to-tail + long tusks)
    im_s = Image.new("RGBA", (320, 320), (0, 0, 0, 0))
    ImageDraw.Draw(im_s).rectangle([100, 60, 220, 260], fill=(95, 72, 58, 255))

    im_e = Image.new("RGBA", (320, 320), (0, 0, 0, 0))
    de = ImageDraw.Draw(im_e)
    de.rectangle([40, 100, 280, 220], fill=(95, 72, 58, 255))

    normed, info = directional_character.normalize_direction_set({"s": im_s, "e": im_e}, target_size=256)
    ms = directional_character.measure_core_body_box(normed["s"])
    me = directional_character.measure_core_body_box(normed["e"])
    spread = max(ms["core_h"], me["core_h"]) / float(max(1, min(ms["core_h"], me["core_h"])))
    assert spread <= 1.03, f"Quadruped core height spread drifted: {ms} vs {me} (spread={spread})"
    assert info["foot_y"] == 256 - round(256 * 0.08)


def test_directional_qa_wrap_seam_escalation_and_animation_qa_propagation(tmp_path: Path) -> None:
    kdir = tmp_path / "dir_qa"
    (kdir / "assets" / "directions").mkdir(parents=True)
    (kdir / "assets" / "animations").mkdir(parents=True)

    im_s = _draw_knight_sprite(128, 128, body_w=50, body_h=92)
    im_e = _draw_knight_sprite(128, 128, body_w=46, body_h=68, dx_shift=10)  # shorter + shifted -> 1.35x scale mismatch!
    im_n = _draw_knight_sprite(128, 128, body_w=54, body_h=90, dx_shift=-8)
    im_s.save(kdir / "assets/directions/dir_s.png")
    im_e.save(kdir / "assets/directions/dir_e.png")
    im_n.save(kdir / "assets/directions/dir_n.png")
    # Wrap neighbor w intentionally identical to s -> wrap-around collapse on (w, s)
    im_s.save(kdir / "assets/directions/dir_w.png")

    # Non-procedural sheet where trailing frames reverse earlier frames (fold_recovery defect)
    sheet = Image.new("RGBA", (4 * 128, 2 * 128), (0, 0, 0, 0))
    frames_imgs = [
        _draw_knight_sprite(128, 128, dx_shift=-10 + i * 5)
        for i in range(5)
    ]
    seq = frames_imgs + [frames_imgs[3], frames_imgs[1], frames_imgs[0]]
    anim_frames = []
    for idx, fim in enumerate(seq):
        r, c = divmod(idx, 4)
        sheet.paste(fim, (c * 128, r * 128))
        anim_frames.append({"index": idx, "x": c * 128, "y": r * 128, "w": 128, "h": 128})
    sp = kdir / "assets/animations/attack_s_sheet.png"
    jp = kdir / "assets/animations/attack_s_animation.json"
    sheet.save(sp)
    jp.write_text(json.dumps({"name": "attack_s", "fps": 12, "loop": False, "pingpong": False, "frames": anim_frames}), encoding="utf-8")

    kit = {
        "id": "dir_qa",
        "directions_list": ["s", "e", "n", "w"],
        "cell_size": 128,
        "anim_mode": "gpu_wan",
        "directions": [
            {"direction": "s", "file": "assets/directions/dir_s.png", "source_kind": "hero"},
            {"direction": "e", "file": "assets/directions/dir_e.png", "source_kind": "gpu_edit"},
            {"direction": "n", "file": "assets/directions/dir_n.png", "source_kind": "gpu_edit"},
            {"direction": "w", "file": "assets/directions/dir_w.png", "source_kind": "mirrored_e"},
        ],
        "clips": [
            {
                "clip_name": "attack_s",
                "action": "attack",
                "direction": "s",
                "sheet_file": "assets/animations/attack_s_sheet.png",
                "anim_json_file": "assets/animations/attack_s_animation.json",
                "source_kind": "wan2.2_14b_i2v",
            }
        ],
    }
    res = directional_character.run_directional_character_qa(kdir, kit)
    flags = set(res["qa_summary"]["flags"])
    assert "adjacent_angle_collapse" in flags
    assert "w-s" in res["qa_summary"]["angle_separation"]["collapsed_angle_pairs"]
    assert "direction_scale_mismatch" in flags
    assert "reversed_duplicate_recovery" in flags
    assert res["qa_summary"]["avg_score"] <= 40


def test_unity_directional_export_builds_blendtree_controller(tmp_path: Path) -> None:
    dir_root = tmp_path / "dir_chars"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    packs_root = tmp_path / "packs"
    directional_character.create_directional_kit(
        dir_root,
        jobs_root,
        chars_root,
        name="Unity Knight",
        kit_id="unity_knight",
        direction_mode="4dir",
        actions=["idle", "walk", "attack"],
        cell_size=128,
        generate_gpu=False,
    )
    exp = directional_character_exporters.export_directional_character_pack(
        dir_root, packs_root, "unity_knight", target_engine="unity"
    )
    cs_files = [f for f in exp["engine_files"] if f.endswith(".cs")]
    assert cs_files, "Expected Unity Editor C# importer in engine_files"
    cs_text = (packs_root / exp["pack_id"] / cs_files[0]).read_text(encoding="utf-8")
    assert "AnimatorController.CreateAnimatorControllerAtPath" in cs_text
    assert "BlendTreeType.FreeformDirectional2D" in cs_text
    assert '"MoveX"' in cs_text and '"MoveY"' in cs_text
    assert "PrefabUtility.SaveAsPrefabAsset" in cs_text
    assert "attack_s" in cs_text and "walk_e" in cs_text


def test_pack_animation_canonical_scale_temporal_shadow_strip_cyclic_loop_and_hitstop(tmp_path: Path) -> None:
    idle_dir = tmp_path / "raw_idle"
    atk_dir = tmp_path / "raw_atk"
    out_dir = tmp_path / "out"
    idle_dir.mkdir()
    atk_dir.mkdir()

    # Idle: 80w x 160h torso, no spear
    for i in range(4):
        _draw_knight_sprite(256, 256, body_w=80, body_h=160, spear_w=0, dx_shift=(i % 2) * 2).save(idle_dir / f"f_{i:02d}.png")

    # Attack: Frame 0 matches idle torso (160h), Frame 1-3 extend wide spear + dark floor puddle below feet!
    _draw_knight_sprite(256, 256, body_w=80, body_h=160, spear_w=0).save(atk_dir / "f_00.png")
    _draw_knight_sprite(256, 256, body_w=80, body_h=160, spear_w=115, dy_foot_puddle=True).save(atk_dir / "f_01.png")
    _draw_knight_sprite(256, 256, body_w=80, body_h=160, spear_w=115, dy_foot_puddle=True).save(atk_dir / "f_02.png")
    _draw_knight_sprite(256, 256, body_w=80, body_h=160, spear_w=0).save(atk_dir / "f_03.png")

    meta_idle = pack_spritesheet.pack_animation(
        idle_dir, out_dir, "hero_idle", cell_size=256, cols=4, cutout="none", loop=True, target_frames=4, canonical_scale=True
    )
    meta_atk = pack_spritesheet.pack_animation(
        atk_dir,
        out_dir,
        "hero_attack",
        cell_size=256,
        cols=4,
        cutout="none",
        loop=False,
        target_frames=4,
        canonical_scale=True,
        frame_durations=[0.8, 2.0, 1.5, 1.0],
    )
    assert meta_idle["canonicalScale"] == meta_atk["canonicalScale"]

    with Image.open(out_dir / "hero_idle_sheet.png") as s_i, Image.open(out_dir / "hero_attack_sheet.png") as s_a:
        f0_i = s_i.crop((0, 0, 256, 256))
        f0_a = s_a.crop((0, 0, 256, 256))
        box_i = directional_character.measure_core_body_box(f0_i)
        box_a = directional_character.measure_core_body_box(f0_a)
        assert abs(box_i["core_h"] - box_a["core_h"]) <= 2
        assert abs(box_i["y1"] - box_a["y1"]) <= 1

    # Hitstop durations preserved through Aseprite & Godot SpriteFrames
    ase = export_formats.build_aseprite_json(meta_atk, (1024, 256))
    assert ase["frames"][1]["duration"] > ase["frames"][0]["duration"]
    tres, _ = export_formats.build_godot_spriteframes_tres(meta_atk, "animations/hero_attack_sheet.png", "res://char")
    assert '"duration": 2.00' in tres

    # Temporal dark puddle stripping check
    cleaned = pack_spritesheet._temporal_clean_rgba_frames([
        Image.open(atk_dir / f"f_{i:02d}.png") for i in range(4)
    ])
    c1 = np.asarray(cleaned[1], dtype=np.uint8)
    # Foot baseline in atk_dir f_00 is y1 = 232 -> puddle at y = 238..248 should be stripped!
    assert int(np.sum(c1[238:248, :, 3] > 0)) == 0

    # Cyclic optical-flow/centroid seam closing without exact Frame-0 duplicate
    walk_dir = tmp_path / "raw_walk"
    walk_dir.mkdir()
    for i in range(8):
        _draw_knight_sprite(128, 128, body_w=46, body_h=88, dx_shift=i * 3).save(walk_dir / f"w_{i:02d}.png")
    raw_cells = [Image.open(walk_dir / f"w_{i:02d}.png").convert("RGBA") for i in range(8)]
    closed = pack_spritesheet._close_cyclic_loop_seam(raw_cells, blend_frames=3)
    raw_seam = float(np.abs(np.asarray(raw_cells[-1], np.float32) - np.asarray(raw_cells[0], np.float32)).mean())
    closed_seam = float(np.abs(np.asarray(closed[-1], np.float32) - np.asarray(closed[0], np.float32)).mean())
    assert closed_seam < raw_seam
    assert closed_seam > 1.0  # Smoothly blended, NOT a duplicate copy of Frame 0!


def test_animation_qa_flags_fold_recovery_reversed_frames_and_duplicate_endpoint(tmp_path: Path) -> None:
    # 1. Reversed duplicate recovery (16 frames where 10..15 mirror 8..0)
    sheet = Image.new("RGBA", (4 * 128, 4 * 128), (0, 0, 0, 0))
    fwd = [_draw_knight_sprite(128, 128, body_w=48, body_h=88, dx_shift=-16 + i * 4) for i in range(10)]
    rev = [fwd[8], fwd[7], fwd[5], fwd[4], fwd[2], fwd[0]]
    all_16 = fwd + rev
    frames_meta = []
    for idx, im in enumerate(all_16):
        r, c = divmod(idx, 4)
        sheet.paste(im, (c * 128, r * 128))
        frames_meta.append({"index": idx, "x": c * 128, "y": r * 128, "w": 128, "h": 128})
    sp = tmp_path / "rev_sheet.png"
    sheet.save(sp)

    qa_rev = asset_qa.analyze_animation_qa(sp, {"name": "atk", "fps": 12, "loop": False, "pingpong": False, "cellWidth": 128, "frames": frames_meta})
    assert "reversed_duplicate_recovery" in qa_rev["qa_flags"]
    assert qa_rev["qa_grade"] != "pass"

    # 2. Duplicate loop endpoint on cyclic forward loop (F[-1] == F[0])
    loop_sheet = Image.new("RGBA", (4 * 128, 128), (0, 0, 0, 0))
    loop_seq = [fwd[0], fwd[4], fwd[8], fwd[0]]
    l_meta = []
    for idx, im in enumerate(loop_seq):
        loop_sheet.paste(im, (idx * 128, 0))
        l_meta.append({"index": idx, "x": idx * 128, "y": 0, "w": 128, "h": 128})
    lsp = tmp_path / "dup_loop.png"
    loop_sheet.save(lsp)
    qa_dup = asset_qa.analyze_animation_qa(lsp, {"name": "walk", "fps": 12, "loop": True, "pingpong": False, "cellWidth": 128, "frames": l_meta})
    assert "duplicate_loop_endpoint" in qa_dup["qa_flags"]


def test_wan22_clip_vision_graph_and_chained_flf2v_segments(tmp_path: Path) -> None:
    g = studio_cli.build_wan22_video_prompt(
        "start.png",
        "end.png",
        "melee strike",
        "blur",
        101,
        640,
        640,
        21,
        20,
        3.5,
        8.0,
        True,
        "test",
        clip_vision_name="clip_vision_h.safetensors",
    )
    assert g["39_cv"]["class_type"] == "CLIPVisionLoader"
    assert g["39_cv"]["inputs"]["clip_name"] == "clip_vision_h.safetensors"
    assert g["62_cv"]["class_type"] == "CLIPVisionEncode"
    assert g["68_cv"]["class_type"] == "CLIPVisionEncode"
    assert g["67"]["class_type"] == "WanFirstLastFrameToVideo"
    assert g["67"]["inputs"]["clip_vision_start_image"] == ["62_cv", 0]
    assert g["67"]["inputs"]["clip_vision_end_image"] == ["68_cv", 0]

    # Without clip_vision_name -> untouched legacy graph nodes
    g_plain = studio_cli.build_wan22_video_prompt("start.png", None, "idle", "blur", 1, 512, 512, 17, 4, 1.0, 5.0, False, "plain")
    assert "39_cv" not in g_plain

    segs = studio_cli.build_chained_flf2v_segments({
        "name": "hero_atk",
        "start_path": tmp_path / "idle.png",
        "end_path": tmp_path / "strike.png",
        "frames": 21,
        "seed": 500,
        "prompt": "sword slash",
    })
    assert len(segs) == 2
    assert segs[0]["start_path"] == tmp_path / "idle.png" and segs[0]["end_path"] == tmp_path / "strike.png"
    assert segs[1]["start_path"] == tmp_path / "strike.png" and segs[1]["end_path"] == tmp_path / "idle.png"


@pytest.mark.asyncio
async def test_server_routes_character_crud_dir_reroll_animate_controls_and_unity_pack(
    tmp_path: Path, monkeypatch: Any
) -> None:
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "characters"
    packs_root = tmp_path / "packs"
    dir_root = tmp_path / "dir_chars"
    projects_root = tmp_path / "projects"
    for p in (jobs_root, chars_root, packs_root, dir_root, projects_root):
        p.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", chars_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", dir_root)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", projects_root)

    # Create mock hero sprite + end pose + anim sheet inside jobs_root
    src_job = jobs_root / "20261123_000001_hero"
    src_job.mkdir()
    _draw_knight_sprite(256, 256, spear_w=60).save(src_job / "knight.png")
    _draw_knight_sprite(384, 384, body_w=110, body_h=220, spear_w=60).save(
        src_job / "knight_concept_nvfp4_s101_rgba_384.png"
    )
    _draw_knight_sprite(256, 256, spear_w=100, dx_shift=16).save(src_job / "knight_strike.png")
    anim_sheet = Image.new("RGBA", (2 * 128, 128), (0, 0, 0, 0))
    _draw_knight_sprite(128, 128).save(src_job / "tmp_f0.png")
    with Image.open(src_job / "tmp_f0.png") as f0:
        anim_sheet.paste(f0, (0, 0))
        anim_sheet.paste(f0, (128, 0))
        f0.convert("RGB").save(
            src_job / "knight_idle_preview.gif",
            save_all=True,
            append_images=[f0.convert("RGB")],
            duration=80,
            loop=0,
        )
    (src_job / "tmp_f0.png").unlink()
    anim_sheet.save(src_job / "knight_idle_sheet.png")
    (src_job / "knight_idle_animation.json").write_text(
        json.dumps({"name": "knight_idle", "fps": 12, "loop": True, "cellWidth": 128, "cellHeight": 128, "frames": [
            {"index": 0, "x": 0, "y": 0, "w": 128, "h": 128},
            {"index": 1, "x": 128, "y": 0, "w": 128, "h": 128},
        ]}),
        encoding="utf-8",
    )

    queued_calls: list[dict[str, Any]] = []
    state = ui_server.StudioState()

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        queued_calls.append(kwargs)
        return {"queue_status": "queued", "queue_position": len(queued_calls)}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    async with TestClient(TestServer(app)) as client:
        # 1. Character CRUD + palette/negative_locks
        r_save = await client.post("/api/characters", json={
            "characterId": "test_paladin",
            "displayName": "Test Paladin",
            "heroJobId": "20261123_000001_hero",
            "heroFile": "knight.png",
            "equipment": ["halberd", "shield"],
            "colorPalette": ["emerald", "gold"],
            "negativeLocks": ["NEVER drop halberd"],
        })
        assert r_save.status == 200
        r_put = await client.put("/api/characters/test_paladin", json={
            "displayName": "Updated Paladin",
            "negativeLocks": ["NEVER drop shield"],
        })
        assert r_put.status == 200
        d_put = await r_put.json()
        assert d_put["character"]["display_name"] == "Updated Paladin"
        assert d_put["character"]["negative_locks"] == ["NEVER drop shield"]

        # 2. Single-direction reroll endpoint
        directional_character.create_directional_kit(
            dir_root, jobs_root, chars_root,
            name="HTTP Dir", kit_id="http_dir", direction_mode="4dir", actions=["idle"], generate_gpu=False,
        )
        r_rr = await client.post("/api/directional_characters/http_dir/regenerate_direction", json={"direction": "n"})
        assert r_rr.status == 200
        d_rr = await r_rr.json()
        assert d_rr["direction"] == "n"
        assert "--only-directions" in queued_calls[-1]["extra_args"]

        # 3. Animate endpoint with FPS/Frames/CellSize/High20/Chained FLF2V
        r_anim = await client.post("/api/run/animate", json={
            "sourceJobId": "20261123_000001_hero",
            "sourceFile": "knight.png",
            "endJobId": "20261123_000001_hero",
            "endFile": "knight_strike.png",
            "preset": "attack",
            "fps": 16,
            "targetFrames": 12,
            "cellSize": 128,
            "qualityTier": "high20",
            "loopMode": "chained_oneshot",
        })
        assert r_anim.status == 200
        d_anim = await r_anim.json()
        m_path = jobs_root / d_anim["job_id"] / "manifest.json"
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        assert m_data["animDefaults"]["width"] == 640
        assert m_data["animDefaults"]["steps"] == 20
        assert m_data["animDefaults"]["fps"] == 16
        assert m_data["animations"][0]["chainedFlf2v"] is True
        assert m_data["animations"][0]["returnToStart"] is False
        assert len(m_data["animations"][0]["frameDurations"]) == 12

        # 4. Unity export from /api/export_pack
        r_exp = await client.post("/api/export_pack", json={
            "jobId": "20261123_000001_hero",
            "targetEngine": "unity",
            "includeUnity": True,
            "includeGodot": False,
        })
        assert r_exp.status == 200
        d_exp = await r_exp.json()
        assert len(d_exp["unity_files"]) >= 4
        with zipfile.ZipFile(packs_root / f"{d_exp['pack_id']}.zip", "r") as zf:
            names = zf.namelist()
            assert any(n.endswith(".anim") for n in names)
            assert any(n.endswith(".png.meta") for n in names)
            assert any(n.endswith(".cs") for n in names)

        # 5. Character delete
        r_del = await client.delete("/api/characters/test_paladin")
        assert r_del.status == 200
        r_get = await client.get("/api/characters/test_paladin")
        assert r_get.status == 404
