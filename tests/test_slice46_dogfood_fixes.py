"""Slice 46 regression suite: Dogfood fixes for palette budget, auto-reroll pose collapse, moss dithering, and ko_knockdown."""
from __future__ import annotations

import asyncio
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

from scripts import studio as studio_cli  # noqa: E402
from studio_runtime import asset_qa, character_identity, pixel_editor, projects, style_guide  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "jobs",
        "chars_root": tmp_path / "characters",
        "dir_kits_root": tmp_path / "dir_kits",
        "ui_kits_root": tmp_path / "ui_kits",
        "world_kits_root": tmp_path / "world_kits",
        "vfx_kits_root": tmp_path / "vfx_kits",
        "scenes_root": tmp_path / "scenes",
        "modular_chars_root": tmp_path / "modular_chars",
        "ui_layouts_root": tmp_path / "ui_layouts",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def test_character_edit_skips_project_palette_lock_and_world_materials() -> None:
    proj = {
        "id": "slice46_knight_proj",
        "name": "Clockwork Knight",
        "perspective": "2d_side",
        "palette": ["#14161F", "#465064", "#1AE5FF", "#4E6B4A"],
        "style_guide": {
            "enabled": True,
            "art_direction": "16-bit dark slate steel pixel fighter",
            "lighting": "cyan arcade glow",
            "materials": "dark slate gunmetal steel plate armor, weathered mossy stone blocks",
            "proportions": "sturdy heroic fighting stance",
            "line_style": "pixel_outline",
            "shading_style": "pixel_clustered",
            "outline_px": 2,
            "outline_mode": "outer",
            "outline_color": "#14161F",
            "palette_lock_strength": 0.75,
        },
    }

    d_still = style_guide.compile_style_directives(proj, asset_category="still")
    assert d_still["palette_lock_ops"] is not None
    assert d_still["palette_lock_ops"]["strength"] == 0.75
    assert "weathered mossy stone blocks" in d_still["positive_suffix"]

    d_edit = style_guide.compile_style_directives(proj, asset_category="character_edit")
    assert d_edit["palette_lock_ops"] is None
    assert "materials:" not in d_edit["positive_suffix"]
    assert "weathered mossy stone blocks" not in d_edit["positive_suffix"]
    assert d_edit["outline_ops"]["outline_px"] == 2


def test_pixel_fill_interior_holes_and_cutout_outline_stay_within_48_colors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. fill_interior_holes never creates blended intermediate colors
    hole_im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    arr = np.asarray(hole_im, dtype=np.uint8).copy()
    arr[6:26, 6:16] = (42, 48, 61, 255)
    arr[6:26, 16:26] = (26, 229, 255, 255)
    arr[14:17, 14:18] = (0, 0, 0, 0)  # interior enclosed hole bridging two distinct colors
    healed = pixel_editor.fill_interior_holes(Image.fromarray(arr, "RGBA"), max_hole_px=32)
    h_arr = np.asarray(healed, dtype=np.uint8)
    assert (h_arr[14:17, 14:18, 3] == 255).all()
    h_fg = h_arr[:, :, 3] > 20
    h_packed = (h_arr[:, :, 0].astype(np.uint32) << 16) | (h_arr[:, :, 1].astype(np.uint32) << 8) | h_arr[:, :, 2].astype(np.uint32)
    assert int(np.unique(h_packed[h_fg]).size) == 2

    # 2. _run_cutout_entry reserves 1 palette slot for native outline & aligns outline to 128px texel grid
    def _fake_birefnet(
        rp: Path,
        cp: Path,
        es: int,
        pm: int,
        pa: int,
        pc: int,
        **kwargs: Any,
    ) -> Path:
        # Construct 60+ distinct colors on 128x128 sprite, then quantize with pc (expected 47 when outline present)
        raw128 = Image.new("RGBA", (pa, pa), (0, 0, 0, 0))
        pix = raw128.load()
        idx = 0
        for y in range(18, 110):
            for x in range(28, 100):
                r = 35 + ((idx * 17) % 180)
                g = 45 + ((idx * 29) % 180)
                b = 55 + ((idx * 43) % 180)
                pix[x, y] = (r, g, b, 255)
                idx += 1
        _, q_list = pixel_editor.quantize_oklab_kcentroid(raw128, n_colors=pc, alpha_cutoff=128)
        up = q_list[0].resize((es, es), Image.Resampling.NEAREST)
        up.save(cp, "PNG")
        return cp

    monkeypatch.setattr(studio_cli, "run_birefnet_cutout", _fake_birefnet)

    dummy_raw = tmp_path / "raw.png"
    Image.new("RGBA", (512, 512), (27, 30, 36, 255)).save(dummy_raw)
    cut_out = tmp_path / "cut_outline.png"

    studio_cli._run_cutout_entry(
        "birefnet",
        dummy_raw,
        cut_out,
        512,
        16,
        128,
        48,
        "http://127.0.0.1:8188",
        None,
        outline_ops={"outline_px": 2, "outline_mode": "outer", "outline_color": "#14161F"},
        palette_lock_ops={"palette": ["#14161F", "#465064", "#1AE5FF", "#FFB338"], "strength": 0.5, "dither": True},
        anchor="bottom-center",
    )

    pqa = asset_qa.analyze_pixel_art_quality(cut_out, max_palette=48)
    assert pqa["unique_colors"] <= 48
    assert pqa["estimated_pixel_size"] == 4
    assert pqa["mixel_inconsistent"] is False
    assert "pixel_palette_overflow" not in pqa["flags"]


def test_should_accept_fusion_reroll_blocks_pose_collapse() -> None:
    # guard_block collapsed back toward hero idle (IoU 0.58 -> 0.93) even with higher palette sim -> REJECT
    assert (
        studio_cli._should_accept_fusion_reroll(
            role_low="guard_block",
            old_clipped=False,
            old_edges_n=0,
            new_clipped=False,
            new_edges_n=0,
            old_delta={"canvas_mask_iou": 0.58, "canvas_rgb_mad": 46.0},
            new_delta={"canvas_mask_iou": 0.93, "canvas_rgb_mad": 25.0},
            old_pal_sim=0.31,
            new_pal_sim=0.64,
            old_ko_ar=None,
            new_ko_ar=None,
        )
        is False
    )

    # punch_strike IoU regressed into near-duplicate (0.56 -> 0.88) even with slightly higher MAD -> REJECT
    assert (
        studio_cli._should_accept_fusion_reroll(
            role_low="punch_strike",
            old_clipped=False,
            old_edges_n=0,
            new_clipped=False,
            new_edges_n=0,
            old_delta={"canvas_mask_iou": 0.56, "canvas_rgb_mad": 30.0},
            new_delta={"canvas_mask_iou": 0.88, "canvas_rgb_mad": 36.0},
            old_pal_sim=0.55,
            new_pal_sim=0.58,
            old_ko_ar=None,
            new_ko_ar=None,
        )
        is False
    )

    # Genuine KO knockdown recovery (aspect ratio 0.89 -> 1.42, non-duplicate) -> ACCEPT
    assert (
        studio_cli._should_accept_fusion_reroll(
            role_low="ko_knockdown",
            old_clipped=False,
            old_edges_n=0,
            new_clipped=False,
            new_edges_n=0,
            old_delta={"canvas_mask_iou": 0.57, "canvas_rgb_mad": 48.0},
            new_delta={"canvas_mask_iou": 0.44, "canvas_rgb_mad": 54.0},
            old_pal_sim=0.58,
            new_pal_sim=0.61,
            old_ko_ar=0.89,
            new_ko_ar=1.42,
        )
        is True
    )


def test_ko_knockdown_prompt_guide_server_dimensions_and_scale_normalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = {
        "species_archetype": "armored clockwork knight",
        "anatomy_traits": ["upright bipedal armored humanoid knight", "full closed-visor helmet"],
        "equipment": ["cyan gear core", "buckler shield"],
        "color_palette": ["#14161F", "#465064", "#1AE5FF"],
    }
    prompts, _ = character_identity.build_identity_pose_prompts(
        identity,
        ["idle_stance", "ko_knockdown"],
    )
    ko_p = prompts["ko_knockdown"]
    assert "lying flat horizontally" in ko_p
    assert "not standing upright" in ko_p
    assert "zero standing opponent" in ko_p
    assert "no toplessness" in ko_p
    assert "resting beside hands on the ground" in ko_p
    assert "upright bipedal" not in ko_p
    assert "despite stumbling" not in ko_p

    guide_p = character_identity.render_default_pose_guide("ko_knockdown", tmp_path / "pg_ko.png")
    assert guide_p is not None and guide_p.is_file()
    with Image.open(guide_p) as g_im:
        g_arr = np.asarray(g_im.convert("RGB"), dtype=np.uint8)
    # Bright skeleton/silhouette pixels only, wide horizontal ratio and no bottom floor line at y=460
    assert int(g_arr[456:466, :, 1].max()) < 60
    bright = g_arr.max(axis=2) > 80
    ys, xs = np.where(bright)
    gw = int(xs.max() - xs.min() + 1)
    gh = int(ys.max() - ys.min() + 1)
    assert gw / max(1, gh) >= 2.0
    assert ys.min() > 120 and ys.max() < 420

    # Server wires 896x640 + anti-standing negatives for ko_knockdown only
    r = _make_roots(tmp_path / "srv")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})

    projects.create_project(r["projects_root"], name="Slice46", project_id="s46", perspective="2d_side")
    src_job = r["jobs_root"] / "20261125_hero"
    src_job.mkdir(parents=True)
    hero_png = src_job / "hero_pixel128_512.png"
    Image.new("RGBA", (128, 128), (70, 80, 95, 255)).save(hero_png)
    (src_job / "manifest.json").write_text(json.dumps({"defaults": {"quant": "nvfp4"}, "stills": []}), encoding="utf-8")

    enqueued: list[dict[str, Any]] = []
    state = ui_server.StudioState()

    async def _fake_enqueue(**kw: Any) -> dict[str, Any]:
        enqueued.append(kw)
        return {"queue_status": "queued", "queue_position": len(enqueued)}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)

    async def _run() -> None:
        app = ui_server.build_app(state)
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/api/run/character_kit", json={
                "sourceJobId": src_job.name,
                "sourceFile": hero_png.name,
                "projectId": "s46",
                "poses": ["guard_block", "ko_knockdown"],
            })
            assert resp.status == 200
            m_data = json.loads(enqueued[-1]["manifest_path"].read_text(encoding="utf-8"))
            by_role = {f["poseRole"]: f for f in m_data["fusions"]}
            assert "width" not in by_role["guard_block"]
            assert by_role["ko_knockdown"]["width"] == 896
            assert by_role["ko_knockdown"]["height"] == 640
            assert "standing upright" in by_role["ko_knockdown"]["negative"]

    asyncio.run(_run())

    # _normalize_pose_kit_scale keeps horizontal KO sprite proportional instead of stretching vertically
    idle_p = tmp_path / "pose_idle.png"
    ko_p = tmp_path / "pose_ko.png"
    idle_im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    ImageDraw.Draw(idle_im).rectangle((216, 120, 296, 360), fill=(90, 100, 120, 255))  # 80x240 tall
    idle_im.save(idle_p)

    ko_im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    ImageDraw.Draw(ko_im).rectangle((126, 320, 386, 405), fill=(90, 100, 120, 255))  # 260x85 wide
    ko_im.save(ko_p)

    studio_cli._normalize_pose_kit_scale(
        {"idle_stance": idle_p, "ko_knockdown": ko_p},
        ref_path=idle_p,
        export_size=512,
        pad_margin=16,
        anchor="bottom-center",
        pixel_crisp=True,
    )
    with Image.open(ko_p) as ko_after:
        ko_box = ko_after.getchannel("A").getbbox()
        assert ko_box is not None
        ko_after_w = ko_box[2] - ko_box[0]
        ko_after_h = ko_box[3] - ko_box[1]
        assert ko_after_w > ko_after_h
        assert ko_after_h <= 190
