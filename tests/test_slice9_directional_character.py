"""Unit & integration tests for Slice 9: 2/4/8-Direction Character Turnaround & Animation Studio."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from studio_runtime import (
    directional_character,
    directional_character_exporters,
    projects,
    scene_assembler,
    world_kit,
)


def _draw_asymmetric_marker_strip(cell_size: int = 64, frames: int = 4) -> Image.Image:
    im = Image.new("RGBA", (cell_size * frames, cell_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    for i in range(frames):
        ox = i * cell_size
        # Put unique corner block per frame on the LEFT side of cell: (6, 6 + i*8)
        draw.rectangle([ox + 6, 6 + i * 8, ox + 16, 14 + i * 8], fill=(220, 40 + i * 40, 60, 255))
        draw.ellipse([ox + 22, 18, ox + 42, 48], fill=(80, 140, 90, 255))
    return im


def test_compute_unique_directions_and_mirror_symmetry() -> None:
    to_gen_8, mirror_8 = directional_character.compute_unique_directions(
        directional_character.DIRECTION_SETS["8dir"],
        auto_mirror=True,
        reuse_hero_for_dir=True,
        hero_facing="e",
    )
    assert mirror_8 == {"w": "e", "nw": "ne", "sw": "se"}
    assert "e" not in to_gen_8  # reused hero
    assert set(to_gen_8) == {"s", "se", "ne", "n"}

    to_gen_nomirror, mirror_nomirror = directional_character.compute_unique_directions(
        directional_character.DIRECTION_SETS["8dir"],
        auto_mirror=False,
        reuse_hero_for_dir=True,
        hero_facing="s",
    )
    assert mirror_nomirror == {}
    assert set(to_gen_nomirror) == {"se", "e", "ne", "n", "nw", "w", "sw"}

    to_gen_2, mirror_2 = directional_character.compute_unique_directions(
        directional_character.DIRECTION_SETS["2dir"],
        auto_mirror=True,
        reuse_hero_for_dir=True,
        hero_facing="e",
    )
    assert mirror_2 == {"w": "e"}
    assert to_gen_2 == []


def test_mirror_spritesheet_horizontal_preserves_frame_order() -> None:
    strip = _draw_asymmetric_marker_strip(cell_size=64, frames=4)
    anim_json = {
        "cols": 4,
        "frames": [{"x": i * 64, "y": 0, "w": 64, "h": 64} for i in range(4)],
    }
    flipped = directional_character.mirror_spritesheet_horizontal(strip, anim_json)
    assert flipped.size == strip.size
    for i in range(4):
        ox = i * 64
        r, g, _b, a = flipped.getpixel((ox + 52, 8 + i * 8))
        assert a > 200 and r > 180 and abs(g - (40 + i * 40)) < 10
        assert flipped.getpixel((ox + 10, 8 + i * 8))[3] == 0


def test_create_directional_kit_synthetic_8dir_and_qa(tmp_path: Path) -> None:
    dir_root = tmp_path / "dir_chars"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    kit = directional_character.create_directional_kit(
        dir_root,
        jobs_root,
        chars_root,
        name="Synthetic Knight",
        kit_id="synth_knight",
        description="armored forest knight",
        direction_mode="8dir",
        actions=["idle", "walk", "attack"],
        auto_mirror=True,
        cell_size=128,
        generate_gpu=False,
    )
    assert kit["status"] == "ready"
    assert len(kit["directions"]) == 8
    assert len(kit["clips"]) == 24
    kdir = dir_root / "synth_knight"
    sheet_path = kdir / kit["turnaround_sheet_file"]
    assert sheet_path.is_file()
    with Image.open(sheet_path) as sim:
        assert sim.size == (8 * 128, 128)
    assert kit["qa_summary"]["flagged_count"] == 0
    assert kit["qa_summary"]["avg_score"] >= 90
    mirrored_count = sum(1 for d in kit["directions"] if str(d["source_kind"]).startswith("mirrored_"))
    assert mirrored_count == 3


def test_qa_flags_size_drift_color_drift_and_frozen_clip(tmp_path: Path) -> None:
    dir_root = tmp_path / "dir_chars"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    kit = directional_character.create_directional_kit(
        dir_root,
        jobs_root,
        chars_root,
        name="QA Fault Test",
        kit_id="qa_fault_test",
        direction_mode="4dir",
        actions=["walk"],
        auto_mirror=False,
        cell_size=128,
        generate_gpu=False,
    )
    kdir = dir_root / "qa_fault_test"
    # Break north sprite: make it tiny (scale mismatch) and neon magenta (color drift)
    tiny_magenta = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tiny_magenta)
    draw.rectangle([58, 58, 66, 66], fill=(255, 0, 255, 255))
    tiny_magenta.save(kdir / "assets" / "directions" / "dir_n.png")

    # Break walk_s clip: make all frames pixel-identical using exact anim_json layout (frozen_directional_clip)
    import json
    s_clip = [c for c in kit["clips"] if c["clip_name"] == "walk_s"][0]
    aj = json.loads((kdir / s_clip["anim_json_file"]).read_text(encoding="utf-8"))
    static_cell = Image.open(kdir / "assets" / "directions" / "dir_s.png").convert("RGBA")
    with Image.open(kdir / s_clip["sheet_file"]) as orig_s:
        frozen_sheet = Image.new("RGBA", orig_s.size, (0, 0, 0, 0))
    for fr in aj["frames"]:
        frozen_sheet.paste(static_cell, (int(fr["x"]), int(fr["y"])))
    frozen_sheet.save(kdir / s_clip["sheet_file"])

    updated = directional_character.run_directional_character_qa(kdir, kit)
    flags = updated["qa_summary"]["flags"]
    assert "direction_scale_mismatch" in flags
    assert "direction_color_drift" in flags
    assert "frozen_directional_clip" in flags


def test_directional_exporters_godot4_and_generic(tmp_path: Path) -> None:
    dir_root = tmp_path / "dir_chars"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    packs_root = tmp_path / "packs"
    directional_character.create_directional_kit(
        dir_root,
        jobs_root,
        chars_root,
        name="Export Knight",
        kit_id="export_knight",
        direction_mode="4dir",
        actions=["idle", "walk"],
        cell_size=128,
        generate_gpu=False,
    )
    godot_res = directional_character_exporters.export_directional_character_pack(
        dir_root,
        packs_root,
        "export_knight",
        target_engine="godot4",
        godot_res_root="res://chars/export_knight",
    )
    gdir = packs_root / godot_res["pack_id"]
    assert (gdir / "resources" / "character_directional_frames.tres").is_file()
    assert (gdir / "scenes" / "directional_character.gd").is_file()
    assert (gdir / "scenes" / "directional_character.tscn").is_file()
    tres_txt = (gdir / "resources" / "character_directional_frames.tres").read_text(encoding="utf-8")
    for d in ("s", "e", "n", "w"):
        assert f'"name": &"idle_{d}"' in tres_txt
        assert f'"name": &"walk_{d}"' in tres_txt
    assert (packs_root / f"{godot_res['pack_id']}.zip").is_file()

    gen_res = directional_character_exporters.export_directional_character_pack(
        dir_root,
        packs_root,
        "export_knight",
        target_engine="generic",
    )
    assert gen_res["godot_files"] == []
    assert len(gen_res["aseprite_files"]) == 8


def test_scene_assembler_resolves_directional_kit(tmp_path: Path) -> None:
    world_root = tmp_path / "world"
    vfx_root = tmp_path / "vfx"
    ui_root = tmp_path / "ui"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    dir_root = tmp_path / "dir_chars"
    scenes_root = tmp_path / "scenes"
    packs_root = tmp_path / "packs"

    world_kit.create_world_kit(world_root, name="Ruins", kit_id="ruins", perspective="top_down", generate_gpu=False)
    directional_character.create_directional_kit(
        dir_root,
        jobs_root,
        chars_root,
        name="Scene Hero",
        kit_id="scene_hero_4dir",
        direction_mode="4dir",
        actions=["idle", "walk"],
        cell_size=128,
        generate_gpu=False,
    )
    sc = scene_assembler.create_scene(
        scenes_root,
        world_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        name="Directional Playable Scene",
        scene_id="dir_scene",
        world_kit_id="ruins",
        perspective="top_down",
        player={"directional_kit_id": "scene_hero_4dir"},
        dir_kits_root=dir_root,
    )
    assert sc["player"]["directional_kit_id"] == "scene_hero_4dir"
    assert sc["player"]["direction_mode"] == "4dir"
    assert len(sc["player"]["clips"]) == 8

    exp = scene_assembler.export_scene_pack(
        scenes_root,
        world_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        packs_root,
        "dir_scene",
        target_engine="godot4",
        godot_res_root="res://dir_scene",
        dir_kits_root=dir_root,
    )
    pdir = packs_root / exp["pack_id"]
    pframes = (pdir / "resources" / "player_frames.tres").read_text(encoding="utf-8")
    pctrl = (pdir / "scenes" / "player_controller.gd").read_text(encoding="utf-8")
    assert '"name": &"walk_n"' in pframes
    assert '"name": &"idle_w"' in pframes
    assert "func vec_to_dir" in pctrl


def test_projects_attaches_directional_kits(tmp_path: Path) -> None:
    proj_root = tmp_path / "projects"
    proj = projects.create_project(proj_root, name="Dir Game", project_id="dir_game")
    assert proj["directional_kit_count"] == 0
    updated = projects.attach_directional_kit_to_project(proj_root, "dir_game", "hero_8dir")
    assert updated["directional_kit_count"] == 1
    assert updated["linked_directional_kits"] == ["hero_8dir"]
    again = projects.attach_directional_kit_to_project(proj_root, "dir_game", "hero_8dir")
    assert again["directional_kit_count"] == 1


def test_infer_body_archetype_humanoid_quadruped_flying() -> None:
    assert directional_character.infer_body_archetype(None) == "humanoid"
    assert (
        directional_character.infer_body_archetype(
            {"species_archetype": "bipedal forest knight", "anatomy_traits": ["two armored legs"]}
        )
        == "humanoid"
    )
    assert (
        directional_character.infer_body_archetype(
            {"species_archetype": "quadruped volcanic war-boar", "anatomy_traits": ["four sturdy hooves"]}
        )
        == "quadruped"
    )
    assert (
        directional_character.infer_body_archetype(
            {"species_archetype": "winged arcane storm-owl creature", "anatomy_traits": ["two wide spread wings"]}
        )
        == "flying"
    )


def test_qa_flags_adjacent_angle_collapse_weak_motion_and_baseline_jitter(tmp_path: Path) -> None:
    import json

    dir_root = tmp_path / "dir_chars"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    kit = directional_character.create_directional_kit(
        dir_root,
        jobs_root,
        chars_root,
        name="Angle Motion Audit",
        kit_id="angle_motion_audit",
        direction_mode="4dir",
        actions=["idle", "walk", "jump"],
        auto_mirror=False,
        cell_size=128,
        generate_gpu=False,
    )
    kdir = dir_root / "angle_motion_audit"
    # Mark directions as real GPU outputs so adjacent-angle QA runs
    for d in kit["directions"]:
        d["source_kind"] = "gpu_edit"
    # 1. Collapse E onto S (identical sprite -> IOU=1.0, MAD=0.0 -> adjacent_angle_collapse)
    src_s = kdir / "assets" / "directions" / "dir_s.png"
    (kdir / "assets" / "directions" / "dir_e.png").write_bytes(src_s.read_bytes())

    # 2. Helper to write clip with specific per-frame vertical offsets or 1px subtle shift
    def _rewrite_clip(cname: str, mode: str) -> None:
        rec = [c for c in kit["clips"] if c["clip_name"] == cname][0]
        aj = json.loads((kdir / rec["anim_json_file"]).read_text(encoding="utf-8"))
        base = Image.open(src_s).convert("RGBA")
        # Normalize centered box at (32, 24..96) so vertical shifts stay unclipped
        clean_base = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(clean_base).rectangle([40, 44, 88, 96], fill=(120, 170, 110, 255))
        with Image.open(kdir / rec["sheet_file"]) as orig_s:
            sheet = Image.new("RGBA", orig_s.size, (0, 0, 0, 0))
        for idx, fr in enumerate(aj["frames"]):
            frame_im = clean_base.copy()
            if mode == "subtle":
                # 1-pixel subtle shimmer inside foreground so mean_alpha_delta ~0.5..1.0 but fg_rgb_delta < 8 & sil_change < 0.04
                if idx % 2 == 1:
                    ImageDraw.Draw(frame_im).rectangle([58, 60, 62, 66], fill=(135, 185, 125, 255))
                    ImageDraw.Draw(frame_im).point([(40, 44), (88, 44)], fill=(0, 0, 0, 0))
                    # Toggle a tiny edge strip so mean alpha delta > 0.4 across canvas
                    ImageDraw.Draw(frame_im).line([(40, 44), (40, 75)], fill=(0, 0, 0, 0))
            elif mode == "bounce":
                frame_im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
                dy = -26 if idx % 2 == 1 else 0
                ImageDraw.Draw(frame_im).rectangle([40, 44 + dy, 88, 96 + dy], fill=(120, 170, 110, 255))
            sheet.paste(frame_im, (int(fr["x"]), int(fr["y"])))
        sheet.save(kdir / rec["sheet_file"])

    _rewrite_clip("idle_s", "subtle")
    _rewrite_clip("walk_s", "subtle")
    _rewrite_clip("walk_n", "bounce")
    _rewrite_clip("jump_s", "bounce")

    qa_res = directional_character.run_directional_character_qa(kdir, kit)["qa_summary"]
    assert "adjacent_angle_collapse" in qa_res["flags"]
    assert "s-e" in qa_res["angle_separation"]["collapsed_angle_pairs"]
    assert "weak_action_motion" in qa_res["flags"]
    assert "walk_s" in qa_res["weak_motion_clips"]
    assert "idle_s" not in qa_res["weak_motion_clips"]
    assert "excessive_baseline_jitter" in qa_res["flags"]
    assert "walk_n" in qa_res["baseline_jitter_clips"]
    assert "jump_s" not in qa_res["baseline_jitter_clips"]

    # Switching to flying archetype exempts vertical wing-bob from grounded baseline_jitter flag
    kit["identity"] = {"species_archetype": "winged storm owl", "anatomy_traits": ["two wide spread wings"]}
    qa_flying = directional_character.run_directional_character_qa(kdir, kit)["qa_summary"]
    assert qa_flying["body_archetype"] == "flying"
    assert "excessive_baseline_jitter" not in qa_flying["flags"]
