"""Slice 44B regression suite: Cutout, Resampling, Pose Guide, Animation, VFX, Materials, Rig & Profile hardening."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import sys
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import generate_directional_character, generate_modular_character, studio as studio_cli  # noqa: E402
from studio_runtime import (  # noqa: E402
    ai_inpaint,
    ai_outpaint_upscale,
    animation_rig,
    birefnet_cutout,
    character_identity,
    directional_character,
    material_maps,
    modular_character,
    pack_spritesheet,
    pixel_editor,
    projects,
    skinned_mesh,
    style_guide,
    vfx_kit,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "characters",
        "dir_kits_root": tmp_path / "dir_kits",
        "mod_chars_root": tmp_path / "modular_characters",
        "worlds_root": tmp_path / "worlds",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "vfx_root": tmp_path / "vfx_kits",
        "packs_root": tmp_path / "packs",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def test_birefnet_scale_clamp_and_dark_armor_pocket_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Small 64x140 dagger on 512x512 canvas stays un-stretched (max_upscale=1.0)
    src = tmp_path / "dagger.png"
    dst = tmp_path / "dagger_cut.png"
    bg = (27, 30, 36)
    im = Image.new("RGB", (512, 512), bg)
    ImageDraw.Draw(im).rectangle((224, 186, 287, 325), fill=(195, 205, 225))
    im.save(src)

    alpha_dagger = np.zeros((512, 512), dtype=np.uint8)
    alpha_dagger[186:326, 224:288] = 255
    monkeypatch.setattr(
        birefnet_cutout,
        "predict_alpha_birefnet",
        lambda *a, **kw: Image.fromarray(alpha_dagger, mode="L"),
    )

    birefnet_cutout.export_clean_sprite(
        src_path=src,
        dst_path=dst,
        model_path=tmp_path / "dummy.onnx",
        export_size=512,
        pad_margin=16,
        pixel_art_grid=0,
        session=object(),
        max_upscale=1.0,
    )
    out_arr = np.asarray(Image.open(dst).convert("RGBA"))
    ys, xs = np.where(out_arr[:, :, 3] > 24)
    fg_w = int(xs.max() - xs.min() + 1)
    fg_h = int(ys.max() - ys.min() + 1)
    assert fg_w <= 64 + 14
    assert fg_h <= 140 + 14

    # 2. Dark textured/high-prob armor survives while genuine flat #1B1E24 enclosed pocket is cleared
    armor_rgb = np.full((96, 96, 3), bg, dtype=np.uint8)
    armor_a = np.zeros((96, 96), dtype=np.uint8)
    raw_prob = np.zeros((96, 96), dtype=np.uint8)
    # Left half: textured dark slate armor within tol with high raw_prob=240
    armor_rgb[16:80, 12:46] = (210, 170, 60)
    armor_a[16:80, 12:46] = 255
    raw_prob[16:80, 12:46] = 255
    rng = np.random.default_rng(11)
    armor_patch = rng.integers(22, 39, size=(24, 18, 3), dtype=np.uint8)
    armor_rgb[28:52, 20:38] = armor_patch
    raw_prob[28:52, 20:38] = 240
    # Right half: bright ring enclosing flat matte #1B1E24 hole with uncertain raw_prob=120
    armor_rgb[16:80, 52:88] = (230, 150, 45)
    armor_a[16:80, 52:88] = 255
    raw_prob[16:80, 52:88] = 255
    armor_rgb[32:64, 62:78] = bg
    raw_prob[32:64, 62:78] = 120

    punched = birefnet_cutout.punch_interior_matte_pockets(
        armor_rgb,
        armor_a,
        np.array(bg, dtype=np.float32),
        tol=12.0,
        min_area_frac=0.002,
        raw_prob=raw_prob,
        raw_prob_max=215.0,
    )
    assert int(punched[40, 29]) == 255, "Dark armor interior was wrongly punched!"
    assert int(punched[48, 70]) == 0, "Genuine enclosed matte pocket was not punched!"


def test_pixel_editor_strokes_remap_dither_downsample_and_vfx_repack(tmp_path: Path) -> None:
    # 1. strokes expands Bresenham line segments with 0 gaps
    blank = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    stroked, _ = pixel_editor.apply_pixel_ops_to_image(
        blank,
        {"strokes": [{"points": [[2, 2], [22, 12]], "color": "#FFFFFF", "size": 1}]},
    )
    s_arr = np.asarray(stroked)
    assert int((s_arr[:, :, 3] > 0).sum()) == 21

    # 2. apply_palette_remap swaps two colors atomically without cascading overwrite
    swap_im = Image.new("RGBA", (8, 4), (0, 0, 0, 0))
    sa = np.asarray(swap_im).copy()
    sa[:, :4] = (255, 0, 0, 255)
    sa[:, 4:] = (0, 0, 255, 255)
    swapped = np.asarray(pixel_editor.apply_palette_remap(Image.fromarray(sa, "RGBA"), {"#FF0000": "#0000FF", "#0000FF": "#FF0000"}))
    assert tuple(int(c) for c in swapped[0, 1]) == (0, 0, 255, 255)
    assert tuple(int(c) for c in swapped[0, 6]) == (255, 0, 0, 255)

    # 3. apply_dither_to_palette(strength=0.0) snaps to nearest palette + floyd_steinberg supports oklab
    grad = np.zeros((16, 16, 4), dtype=np.uint8)
    grad[:, :, 0] = np.linspace(10, 240, 16, dtype=np.uint8)[None, :]
    grad[:, :, 3] = 255
    pal = ["#000000", "#FF0000"]
    q0 = np.asarray(pixel_editor.apply_dither_to_palette(Image.fromarray(grad, "RGBA"), pal, mode="bayer_4x4", strength=0.0))
    uniq0 = {tuple(int(v) for v in px) for px in q0.reshape(-1, 4)}
    assert uniq0 <= {(0, 0, 0, 255), (255, 0, 0, 255)}

    q_ok, _ = pixel_editor.apply_pixel_ops_to_image(
        Image.fromarray(grad, "RGBA"),
        {"dither_palette": pal, "dither_mode": "floyd_steinberg", "dither_strength": 0.9, "dither_color_space": "oklab"},
    )
    uniq_ok = {tuple(int(v) for v in px) for px in np.asarray(q_ok).reshape(-1, 4)}
    assert uniq_ok <= {(0, 0, 0, 255), (255, 0, 0, 255)}

    # 4. Non-integer downsample_pixel_art_native avoids black edge fringe
    hi = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(hi).rectangle((20, 20, 79, 79), fill=(0, 240, 255, 255))
    down = np.asarray(pixel_editor.downsample_pixel_art_native(hi, 37, 37, pre_filter="auto"))
    fg = down[:, :, 3] > 0
    assert fg.any()
    assert int(down[fg, 1].min()) >= 220 and int(down[fg, 2].min()) >= 230

    # 5. apply_pixel_edit_to_target preserves compact vfx_kit grid dimensions & cols/rows
    r = _make_roots(tmp_path)
    vk = vfx_kit.create_vfx_kit(
        r["vfx_root"],
        name="Compact Pulse",
        kit_id="compact_pulse",
        effect_type="burst",
        blend_mode="additive",
        generation_mode="fast_kinematics",
        frame_count=6,
        frame_size=64,
        atlas_layout="compact",
        generate_gpu=False,
    )
    assert (vk["cols"], vk["rows"]) == (3, 2)
    pixel_editor.apply_pixel_edit_to_target(
        r,
        {"target_type": "vfx_kit", "source_id": "compact_pulse", "item_id": "sheet"},
        {"ops": {"pixels": [{"x": 1, "y": 1, "color": "#FFFFFF"}]}, "frame_index": 0},
    )
    updated_vk = vfx_kit.get_vfx_kit(r["vfx_root"], "compact_pulse")
    assert (updated_vk["cols"], updated_vk["rows"]) == (3, 2)
    with Image.open(r["vfx_root"] / "compact_pulse" / updated_vk["sheet_file"]) as sh:
        assert sh.size == (192, 128)


def test_inpaint_outpaint_upscale_feathering_and_premultiplied_blending() -> None:
    # 1. build_mask_image uses continuous 0 -> 1 ramp (no 0 -> 0.675 step)
    hard, soft = ai_inpaint.build_mask_image(
        64,
        64,
        mask_strokes=[{"points": [[32, 32]], "radius": 18}],
        feather_px=10,
    )
    assert float(soft[hard == 0].max()) == 0.0
    from scipy import ndimage as _nd  # noqa: PLC0415
    dist = _nd.distance_transform_edt(hard > 0)
    rim_1px = soft[(hard > 0) & (dist <= 1.5)]
    assert rim_1px.size > 0 and float(rim_1px.max()) < 0.35
    assert float(soft[32, 32]) == 1.0

    # 2. composite_inpainted_region blends premultiplied without darkening semi-transparent yellow
    orig = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    edit = Image.new("RGBA", (64, 64), (255, 220, 40, 128))
    comp_im, metrics = ai_inpaint.composite_inpainted_region(orig, edit, hard, soft)
    c_arr = np.asarray(comp_im)
    mid_fg = (hard > 0) & (c_arr[:, :, 3] >= 32)
    assert mid_fg.any()
    assert float(c_arr[mid_fg, 0].min()) >= 245.0
    assert metrics["outside_mask_pixels_changed"] == 0

    # 3. _sharpen_upscaled_alpha defringes #1B1E24 before sharpening; _pad_or_resize_to accepts "esrgan"
    up_arr = np.zeros((32, 32, 4), dtype=np.uint8)
    up_arr[8:24, 8:24] = (240, 200, 40, 255)
    rim_rgb = np.rint(0.5 * np.array([240, 200, 40]) + 0.5 * np.array([27, 30, 36])).astype(np.uint8)
    up_arr[7, 8:24] = (*rim_rgb, 128)
    sharp_out = ai_outpaint_upscale._sharpen_upscaled_alpha(up_arr.copy())
    surv = sharp_out[7, 8:24, 3] > 32
    assert surv.any() and float(sharp_out[7, 8:24, 0][surv].mean()) >= 210.0

    up_esr = ai_inpaint._pad_or_resize_to(
        Image.new("RGBA", (16, 16), (120, 180, 220, 255)),
        (32, 32),
        scale_factor=2,
        mode="esrgan",
        simulate_offline=True,
    )
    assert up_esr.size == (32, 32)


def test_pose_guide_wiring_character_identity_and_rerun_fusions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. _clean_str_list + guard_block free of "tray/prop"
    assert character_identity._clean_str_list("sword, shield; cape\nsword") == ["sword", "shield", "cape"]
    ident = {
        "name": "Paladin",
        "prompt": "knight in steel armor",
        "equipment": ["longsword", "kite shield"],
    }
    prompts, _ = character_identity.build_identity_pose_prompts(ident, ["guard_block"])
    assert "tray/prop" not in prompts["guard_block"].lower()

    # 2. studio._prepare_batch_image_item reads pixelArtGrid & wires poseGuide
    jdir = tmp_path / "job"
    jdir.mkdir()
    ref1 = jdir / "ref1.png"
    pg = jdir / "_pose_guide.png"
    Image.new("RGB", (64, 64), (27, 30, 36)).save(ref1)
    Image.new("RGB", (64, 64), (10, 14, 22)).save(pg)
    _, prep, _ = studio_cli._prepare_batch_image_item(
        {"name": "hero_punch", "out": str(jdir), "prompt": "side kick", "ref1": str(ref1), "poseGuide": str(pg)},
        {"mode": "style", "pixelArtGrid": 64, "exportSize": 256},
        jdir,
        1,
        {},
        "fusions",
    )
    assert prep["pixel_art"] == 64
    assert pg in prep["refs_raw"]
    assert "image2" in prep["full_prompt"] and "stick figure" in prep["negative_prompt"]

    # 3. _normalize_pose_kit_scale matches kick_strike body height to idle_stance
    idle_p = tmp_path / "idle.png"
    kick_p = tmp_path / "kick.png"
    im_idle = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(im_idle).rectangle((98, 40, 158, 236), fill=(180, 140, 90, 255))
    im_idle.save(idle_p)
    im_kick = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    dk = ImageDraw.Draw(im_kick)
    dk.rectangle((70, 130, 110, 236), fill=(180, 140, 90, 255))
    dk.rectangle((110, 150, 220, 168), fill=(180, 140, 90, 255))
    im_kick.save(kick_p)

    studio_cli._normalize_pose_kit_scale(
        {"idle_stance": idle_p, "kick_strike": kick_p},
        ref_path=idle_p,
        export_size=256,
        pad_margin=16,
    )
    b_idle = directional_character.measure_core_body_box(Image.open(idle_p))
    b_kick = directional_character.measure_core_body_box(Image.open(kick_p))
    ratio = max(b_idle["core_h"], b_kick["core_h"]) / float(max(1, min(b_idle["core_h"], b_kick["core_h"])))
    assert ratio <= 1.05

    # 4. server HTTP endpoints: rerun fusions, character_kit scoping, stills width/height/quant, animate anchor/style
    import asyncio  # noqa: PLC0415

    r = _make_roots(tmp_path / "srv")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})

    projects.create_project(
        r["projects_root"],
        name="Style Test",
        project_id="style_t",
        style_guide={"enabled": True, "art_direction": "painterly crisp ink"},
    )
    src_job = r["jobs_root"] / "20261124_pose_kit_src"
    src_job.mkdir(parents=True)
    hero_png = src_job / "hero_s0_rgba_512.png"
    Image.new("RGBA", (64, 64), (200, 90, 60, 255)).save(hero_png)
    (src_job / "manifest.json").write_text(json.dumps({
        "defaults": {"mode": "style", "quant": "nvfp4"},
        "fusions": [{"name": "hero_punch_strike", "out": str(src_job), "seed": 111, "prompt": "punch"}],
    }), encoding="utf-8")

    enqueued: list[dict[str, Any]] = []
    state = ui_server.StudioState()

    async def _fake_enqueue(**kw: Any) -> dict[str, Any]:
        enqueued.append(kw)
        return {"queue_status": "queued", "queue_position": len(enqueued)}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    buf = io.BytesIO()
    Image.new("RGBA", (32, 32), (56, 189, 248, 255)).save(buf, format="PNG")
    pg_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    async def _run_http() -> None:
        app = ui_server.build_app(state)
        async with TestClient(TestServer(app)) as client:
            rr = await client.post("/api/run/rerun", json={
                "sourceJobId": "20261124_pose_kit_src",
                "names": ["hero_punch_strike"],
                "mode": "promote_pbr",
            })
            assert rr.status == 200
            rr_manifest = json.loads(enqueued[-1]["manifest_path"].read_text(encoding="utf-8"))
            assert enqueued[-1]["kind"] == "fusions"
            assert rr_manifest["fusions"][0]["name"] == "hero_punch_strike"

            rk = await client.post("/api/run/character_kit", json={
                "sourceJobId": "20261124_pose_kit_src",
                "sourceFile": hero_png.name,
                "poses": ["front", "back", "punch_strike"],
                "poseGuideB64": pg_b64,
                "poseGuidePrompt": "extended right jab",
            })
            assert rk.status == 200
            km = json.loads(enqueued[-1]["manifest_path"].read_text(encoding="utf-8"))
            assert km["defaults"]["anchor"] == "bottom-center"
            assert km["defaults"]["canonicalPoseScale"] is True
            by_role = {f["poseRole"]: f for f in km["fusions"]}
            assert "poseGuide" not in by_role["front"] and "extended right jab" not in by_role["front"]["prompt"]
            assert "poseGuide" not in by_role["back"] and "extended right jab" not in by_role["back"]["prompt"]
            assert "poseGuide" in by_role["punch_strike"] and "extended right jab" in by_role["punch_strike"]["prompt"]

            rs = await client.post("/api/run/stills", json={
                "profile": "sideview_2d_sprite.json",
                "promptsText": "knight | steel knight",
                "width": 640,
                "height": 896,
                "quant": "q6",
            })
            assert rs.status == 200
            sm = json.loads(enqueued[-1]["manifest_path"].read_text(encoding="utf-8"))
            assert (sm["defaults"]["width"], sm["defaults"]["height"], sm["defaults"]["quant"]) == (640, 896, "q6")

            ra = await client.post("/api/run/animate", json={
                "sourceJobId": "20261124_pose_kit_src",
                "sourceFile": hero_png.name,
                "projectId": "style_t",
                "anchor": "center",
            })
            assert ra.status == 200
            am = json.loads(enqueued[-1]["manifest_path"].read_text(encoding="utf-8"))
            assert am["animDefaults"]["anchor"] == "center"
            assert "painterly" in am["animations"][0]["prompt"].lower()

    asyncio.run(_run_http())


def test_pack_spritesheet_boot_protection_pixel_loop_quadruped_and_directional_stage_b(
    tmp_path: Path,
) -> None:
    # 1. Stepping dark boot connected to leg survives while detached dark puddle is removed
    f0 = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(f0).rectangle((26, 16, 36, 52), fill=(150, 120, 80, 255))
    f1 = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(f1)
    d1.rectangle((26, 16, 36, 48), fill=(150, 120, 80, 255))
    d1.rectangle((37, 26, 43, 49), fill=(150, 120, 80, 255))
    d1.rectangle((37, 50, 44, 57), fill=(20, 20, 24, 255))  # Connected stepping dark boot!
    d1.rectangle((10, 52, 18, 59), fill=(18, 18, 22, 255))  # Disconnected dark floor puddle!
    cleaned = pack_spritesheet._temporal_clean_rgba_frames([f0, f1, f0.copy()])
    c1 = np.asarray(cleaned[1])
    assert int(c1[53, 40, 3]) == 255, "Connected stepping dark boot was amputated!"
    assert int(c1[55, 14, 3]) == 0, "Disconnected dark floor puddle survived!"

    # 2. Pixel-art cyclic loop seam preserves hard binary alpha & exact palette
    cells = []
    for i in range(8):
        c = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        dx = 0 if i < 6 else 4
        ImageDraw.Draw(c).rectangle((16 + dx, 16, 40 + dx, 52), fill=(220, 80, 40, 255))
        cells.append(c)
    px_closed = pack_spritesheet._close_cyclic_loop_seam(cells, blend_frames=2, pixel_art_grid=32)
    last_arr = np.asarray(px_closed[-1])
    assert set(np.unique(last_arr[:, :, 3]).tolist()) <= {0, 255}
    fg = last_arr[:, :, 3] > 0
    assert {tuple(int(v) for v in p) for p in last_arr[fg, :3]} == {(220, 80, 40)}

    # 3. Quadruped paw foot_y preserved below thin columns
    q = Image.new("RGBA", (96, 64), (0, 0, 0, 0))
    dq = ImageDraw.Draw(q)
    dq.rectangle((12, 16, 84, 38), fill=(130, 95, 70, 255))
    dq.rectangle((18, 38, 24, 58), fill=(130, 95, 70, 255))
    dq.rectangle((72, 38, 78, 58), fill=(130, 95, 70, 255))
    _, foot_y, _ = pack_spritesheet._measure_core_body_and_foot(q)
    assert foot_y >= 57

    # 4. Stage B Wan >= 480 & pbr20 settings + OKLab gamut recolor + source_job manifest asymmetric detect
    sc = generate_directional_character._resolve_directional_stage_settings(
        pixel_crisp=True, cell_size=128, tier="pbr20", action="walk"
    )
    assert sc["wan_size"] == 480 and sc["wan_no_lightning"] is True and sc["wan_steps"] == 20

    rec_src = Image.new("RGBA", (16, 16), (255, 60, 40, 255))
    rec_out = directional_character._recolor_sprite_image(rec_src, hue_shift_deg=120.0, saturation_scale=2.5)
    assert rec_out.size == (16, 16) and int(np.asarray(rec_out)[8, 8, 3]) == 255

    src_j = tmp_path / "src_job"
    src_j.mkdir()
    (src_j / "manifest.json").write_text(json.dumps({
        "stills": [{"name": "hero", "prompt": "paladin with greatsword in right hand"}]
    }), encoding="utf-8")
    assert directional_character._detect_kit_asymmetric_equipment(None, description="hero", source_job_dir=src_j) is True


def test_world_vfx_materials_modular_skinned_mesh_and_profiles(tmp_path: Path) -> None:
    # 1. style_guide world_tile respects perspective="side_scroller" without "walls" negative
    p_root = tmp_path / "projects"
    proj = projects.create_project(p_root, name="Side", project_id="side_p", perspective="2d_side", style_guide={"enabled": True, "shading_style": "pixel_clustered"})
    d_tile = style_guide.compile_style_directives(proj, asset_category="world_tile", perspective="side_scroller")
    assert "side-scroller" in d_tile["positive_suffix"].lower()
    assert "walls" not in d_tile["negative_append"].lower()

    # 2. vfx_kit additive dark noise box eliminated & grid dims fixed
    noisy = np.full((64, 64, 3), (14, 14, 14), dtype=np.uint8)
    noisy[24:40, 24:40] = (240, 180, 40)
    ext = np.asarray(vfx_kit.extract_vfx_rgba(Image.fromarray(noisy, "RGB"), blend_mode="additive", target_size=64))
    assert int(ext[0, 0, 3]) == 0 and int(ext[0, 0, :3].max()) == 0
    assert vfx_kit._vfx_grid_dims(12, "strip") == (12, 1)
    assert vfx_kit._vfx_grid_dims(6, "compact") == (3, 2)

    # 3. material_maps: atlas_autotile tile_mode=False, no outer silhouette ink trench, circular stroke on wide sheet
    luma = np.zeros((64, 64), dtype=np.float32)
    fg = np.zeros((64, 64), dtype=bool)
    fg[12:52, 12:52] = True
    luma[12:52, 12:52] = 0.08  # dark outer silhouette edge
    luma[14:50, 14:50] = 0.75  # lighter interior fill
    _, ink_mask = material_maps._inpaint_dark_ink_lines(luma, fg)
    assert not bool(ink_mask[12, 32]), "Outer silhouette edge wrongly detected as interior ink trench!"

    r = _make_roots(tmp_path / "mat")
    wk_dir = r["worlds_root"] / "wk_mat"
    (wk_dir / "assets").mkdir(parents=True)
    sheet_wide = Image.new("RGBA", (512, 128), (120, 140, 160, 255))
    sheet_wide.save(wk_dir / "assets" / "atlas_autotile.png")
    (wk_dir / "world_kit.json").write_text(json.dumps({
        "id": "wk_mat", "name": "Mat", "perspective": "top_down",
        "components": [{"id": "atlas_autotile", "name": "Autotile", "kind": "atlas", "file": "assets/atlas_autotile.png", "width": 512, "height": 128}],
    }), encoding="utf-8")
    gen_mat = material_maps.generate_material_maps(r, {"target_type": "world_component", "source_id": "wk_mat", "item_id": "atlas_autotile"})
    assert gen_mat["qa"]["tile_mode"] is False
    painted = material_maps.apply_material_brush_strokes(
        r,
        {"target_type": "world_component", "source_id": "wk_mat", "item_id": "atlas_autotile"},
        channel="emissive",
        strokes=[{"x": 0.5, "y": 0.5, "radius": 0.25, "hardness": 0.9, "value": 1.0, "color": "#FFFFFF"}],
    )
    em_path = material_maps.resolve_material_file_path(r, {"target_type": "world_component", "source_id": "wk_mat", "item_id": "atlas_autotile"}, "emissive")
    em_arr = np.asarray(Image.open(em_path))
    ys_e, xs_e = np.where(em_arr[:, :, 0] > 100)
    assert abs((xs_e.max() - xs_e.min()) - (ys_e.max() - ys_e.min())) <= 2, f"Oval brush stroke: {xs_e.max()-xs_e.min()} vs {ys_e.max()-ys_e.min()}"

    # 4. skinned_mesh: 0 gap bridges across 4px leg gap, sword doesn't drag front_arm, exclude_bones drops head
    hero = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    dh = ImageDraw.Draw(hero)
    dh.ellipse((66, 18, 94, 46), fill=(220, 180, 140, 255))
    dh.rectangle((66, 44, 94, 96), fill=(70, 110, 170, 255))
    dh.rectangle((66, 94, 77, 144), fill=(60, 50, 45, 255))
    dh.rectangle((82, 94, 94, 144), fill=(70, 60, 55, 255))  # 4px gap x=78..81!
    dh.rectangle((94, 50, 152, 58), fill=(210, 215, 225, 255))  # Outstretched sword!
    rig = animation_rig.BUILTIN_RIGS["humanoid_standard"]
    lm = skinned_mesh.fit_silhouette_landmarks(np.asarray(hero)[:, :, 3], rig)
    assert lm["front_arm"][0] < 0.72, f"Outstretched sword dragged front_arm shoulder to {lm['front_arm']}"

    mesh, canon = skinned_mesh.build_geodesic_skinned_mesh(hero, rig, grid_step=10, boundary_step=6, work_size=160, already_canonical=True)
    pts = np.asarray(mesh["vertices"])
    gap_bridges = sum(
        1 for i0, i1, i2 in mesh["triangles"]
        if 78.0 <= float((pts[i0, 0] + pts[i1, 0] + pts[i2, 0]) / 3.0) <= 81.0
        and float((pts[i0, 1] + pts[i1, 1] + pts[i2, 1]) / 3.0) >= 98.0
    )
    assert gap_bridges == 0, f"Found {gap_bridges} gap-bridging leg triangles!"

    rp = animation_rig.evaluate_rig_pose(rig, "idle", 0.0, direction="e")
    no_head = np.asarray(skinned_mesh.rasterize_skinned_mesh(canon, mesh, rp, out_size=160, exclude_bones={"head"}))
    assert int((no_head[:34, :, 3] > 20).sum()) == 0

    # 5. All profiles valid + standardized matte + sprite assetCategory/anchor + backdrop 1024x576 exportSize=0
    pdir = ROOT / "profiles"
    for pp in sorted(pdir.glob("*.json")):
        pdata = json.loads(pp.read_text(encoding="utf-8"))
        if pp.name == "arcade_stage_backdrop.json":
            assert (pdata["width"], pdata["height"], pdata["exportSize"]) == (1024, 576, 0)
        if str(pdata.get("cutout") or "birefnet").lower() != "none":
            assert pdata.get("assetCategory"), f"{pp.name} missing assetCategory"
            assert pdata.get("anchor"), f"{pp.name} missing anchor"
            sp = str(pdata.get("stylePrefix") or "")
            for bad_hex in ("#181B22", "#1C2026", "#000000"):
                assert bad_hex not in sp, f"{pp.name} still uses non-standard matte {bad_hex}"
