"""Slice 45 regression suite: App-level visual, color, pose & QA consistency hardening."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import asset_qa, character_identity, projects, style_guide  # noqa: E402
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


def test_style_guide_character_edit_suppresses_recolor_directives() -> None:
    proj = {
        "id": "nan_test",
        "name": "Nan Test",
        "perspective": "2d_side",
        "palette": ["#FF6B00", "#8A2BE2", "#D62828"],
        "style_guide": {
            "enabled": True,
            "art_direction": "arcade pixel fighter",
            "lighting": "dramatic neon purple and bright orange rim highlights",
            "materials": "crisp pixel clusters",
            "proportions": "wide grounded fighting stance",
            "line_style": "pixel_outline",
            "shading_style": "pixel_clustered",
            "outline_px": 1,
            "outline_mode": "outer",
            "outline_color": "#12101B",
            "negative_guardrails": "topless, second person",
        },
    }

    d_char = style_guide.compile_style_directives(proj, asset_category="character")
    assert d_char["active"] is True
    assert "lighting: dramatic neon purple" in d_char["positive_suffix"]
    assert "unified color palette emphasizing" in d_char["positive_suffix"]

    d_edit = style_guide.compile_style_directives(proj, asset_category="character_edit")
    assert d_edit["active"] is True
    assert "lighting:" not in d_edit["positive_suffix"]
    assert "unified color palette emphasizing" not in d_edit["positive_suffix"]
    assert "without recoloring" in d_edit["positive_suffix"]
    assert d_edit["outline_ops"]["outline_px"] == 1
    assert "topless, second person" in d_edit["negative_append"]


def test_identity_palette_filtering_hard_prompts_and_auto_pose_guides(tmp_path: Path) -> None:
    hero = tmp_path / "gray_crimson_hero.png"
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rectangle((36, 20, 92, 74), fill=(118, 122, 130, 255))
    draw.rectangle((38, 74, 90, 120), fill=(210, 40, 42, 255))
    im.save(hero)

    filtered = character_identity.filter_palette_against_hero(
        ["#FF6B00", "#D62828", "#1D4ED8"],
        hero,
    )
    assert "#D62828" in filtered
    assert "#FF6B00" not in filtered
    assert "#1D4ED8" not in filtered

    identity = {
        "species_archetype": "arcade boss",
        "anatomy_traits": ["female warrior", "white cap"],
        "equipment": ["steel ladle", "red apron"],
        "color_palette": ["#FF6B00", "#D62828"],
        "negative_locks": ["male face", "beard"],
    }
    prompts, neg = character_identity.build_identity_pose_prompts(
        identity,
        ["hurt_pose", "ko_knockdown", "punch_strike"],
        hero_png_path=hero,
    )
    assert "#FF6B00" not in prompts["punch_strike"]
    assert "#D62828" in prompts["punch_strike"]
    assert "strictly facing right" in prompts["hurt_pose"].lower()
    assert "no raised cheering arms" in prompts["hurt_pose"].lower()
    assert "zero standing opponent" in prompts["ko_knockdown"].lower()
    assert "no toplessness" in prompts["ko_knockdown"].lower()
    assert "two characters" in neg.lower() and "topless" in neg.lower()

    for pose in sorted(character_identity.AUTO_POSE_GUIDE_POSES):
        out = character_identity.render_default_pose_guide(pose, tmp_path / f"pg_{pose}.png")
        assert out is not None and out.is_file()
        with Image.open(out) as pg:
            assert pg.size == (512, 512)
    assert character_identity.render_default_pose_guide("front", tmp_path / "pg_front.png") is None


def test_server_and_mcp_default_pbr20_auto_pose_guides_and_cfg1_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kit_schema = next(t for t in mcp_server.TOOLS if t["name"] == "generate_character_kit")
    assert kit_schema["inputSchema"]["properties"]["tier"]["default"] == "pbr20"

    r = _make_roots(tmp_path / "srv")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", r["chars_root"])
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})

    projects.create_project(
        r["projects_root"],
        name="SF3",
        project_id="sf3",
        palette=["#FF6B00"],
        style_guide={"enabled": True, "art_direction": "CPS-3", "lighting": "bright orange rim", "negative_guardrails": "topless"},
    )
    src_job = r["jobs_root"] / "20261124_hero_src"
    src_job.mkdir(parents=True)
    hero_png = src_job / "hero_s0_rgba_512.png"
    Image.new("RGBA", (96, 96), (90, 95, 102, 255)).save(hero_png)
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
            # 1. Default character_kit uses pbr20, character_edit, autoPoseGuide on fighting poses only
            rk_default = await client.post("/api/run/character_kit", json={
                "sourceJobId": src_job.name,
                "sourceFile": hero_png.name,
                "projectId": "sf3",
                "poses": ["front", "back", "punch_strike", "ko_knockdown", "hurt_pose"],
            })
            assert rk_default.status == 200
            body_def = await rk_default.json()
            assert "warnings" not in body_def
            m_def = json.loads(enqueued[-1]["manifest_path"].read_text(encoding="utf-8"))
            assert m_def["defaults"]["steps"] == 20
            assert m_def["defaults"]["cfg"] == 3.5
            assert m_def["projectStyleGuide"]["asset_category"] == "character_edit"
            assert "lighting:" not in m_def["projectStyleGuide"]["positive_suffix"]
            by_role = {f["poseRole"]: f for f in m_def["fusions"]}
            assert "poseGuide" not in by_role["front"]
            assert "poseGuide" not in by_role["back"]
            for p_role in ("punch_strike", "ko_knockdown", "hurt_pose"):
                assert "poseGuide" in by_role[p_role]
                assert Path(by_role[p_role]["poseGuide"]).is_file()

            # 2. Explicit fast8/lightning4/lightning8 with negatives returns cfg=1.0 warnings
            rk_fast = await client.post("/api/run/character_kit", json={
                "sourceJobId": src_job.name,
                "sourceFile": hero_png.name,
                "projectId": "sf3",
                "poses": ["ko_knockdown"],
                "tier": "fast8",
            })
            assert rk_fast.status == 200
            body_fast = await rk_fast.json()
            assert body_fast.get("warnings")

            rs_light = await client.post("/api/run/stills", json={
                "profile": "sideview_2d_sprite.json",
                "promptsText": "nan_fighter | gray boss",
                "tier": "lightning8",
                "projectId": "sf3",
            })
            assert rs_light.status == 200
            assert (await rs_light.json()).get("warnings")

            ra_light = await client.post("/api/run/animate", json={
                "sourceJobId": src_job.name,
                "sourceFile": hero_png.name,
                "preset": "attack",
                "qualityTier": "lightning4",
                "projectId": "sf3",
            })
            assert ra_light.status == 200
            assert (await ra_light.json()).get("warnings")

    asyncio.run(_run())


def test_studio_near_duplicate_pose_and_asset_qa_hardening(tmp_path: Path) -> None:
    # 1. studio._is_near_duplicate_pose catches frozen recolored combat poses while allowing front/back
    assert studio_cli._is_near_duplicate_pose({"canvas_mask_iou": 0.84, "canvas_rgb_mad": 33.5}, "hurt_pose") is True
    assert studio_cli._is_near_duplicate_pose({"canvas_mask_iou": 0.84, "canvas_rgb_mad": 33.5}, "front") is False
    assert studio_cli._is_near_duplicate_pose({"canvas_mask_iou": 0.84, "canvas_rgb_mad": 40.0}, "dir_n") is False

    # 2. infer_pose_kind shorthand suffixes
    assert asset_qa.infer_pose_kind("sal_mon_ko_flat") == "ko_knockdown"
    assert asset_qa.infer_pose_kind("whit_mon_ko") == "ko_knockdown"

    # 3. Synthetic T-shaped two-fighter KO triggers ko_multi_figure_suspected (while flat KO passes)
    ko_bad = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d_bad = ImageDraw.Draw(ko_bad)
    d_bad.rectangle((20, 175, 236, 236), fill=(180, 60, 70, 255))
    d_bad.rectangle((96, 40, 152, 180), fill=(90, 90, 140, 255))
    qa_bad = asset_qa.analyze_still_qa(ko_bad, pose_kind="ko_knockdown")
    assert "ko_multi_figure_suspected" in qa_bad["qa_flags"]
    assert qa_bad["qa_grade"] != "pass"

    ko_flat = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(ko_flat).rectangle((20, 140, 236, 236), fill=(180, 60, 70, 255))
    qa_flat = asset_qa.analyze_still_qa(ko_flat, pose_kind="ko_knockdown")
    assert "ko_multi_figure_suspected" not in qa_flat["qa_flags"]
    assert qa_flat["qa_grade"] == "pass"

    # 4. Severe color drift + recolored frozen dynamic pose + sibling duplicate collapse in run_job_qa_sync
    job_dir = tmp_path / "job_qa"
    job_dir.mkdir()
    hero_p = tmp_path / "hero_cool.png"
    hero_im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(hero_im).rectangle((38, 18, 90, 120), fill=(60, 80, 110, 255))
    hero_im.save(hero_p)

    # Recolored frozen punch_strike (orange pixels, nearly identical silhouette)
    punch_im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(punch_im).rectangle((38, 18, 90, 118), fill=(250, 120, 20, 255))
    punch_p = job_dir / "boss_punch_strike.png"
    punch_im.save(punch_p)

    # Sibling guard_block & hurt_pose sharing identical silhouette & cool palette
    guard_im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(guard_im).rectangle((24, 34, 84, 122), fill=(62, 82, 112, 255))
    guard_im.save(job_dir / "boss_guard_block.png")
    guard_im.save(job_dir / "boss_hurt_pose.png")

    assets = [
        {"id": "still:boss_punch_strike", "name": "boss_punch_strike", "kind": "still", "status": "ready", "file": "boss_punch_strike.png"},
        {"id": "still:boss_guard_block", "name": "boss_guard_block", "kind": "still", "status": "ready", "file": "boss_guard_block.png"},
        {"id": "still:boss_hurt_pose", "name": "boss_hurt_pose", "kind": "still", "status": "ready", "file": "boss_hurt_pose.png"},
    ]
    rep = asset_qa.run_job_qa_sync(job_dir, assets, ref_hero_path=hero_p, force=True)
    p_qa = rep["assets"]["still:boss_punch_strike"]
    assert "severe_color_drift" in p_qa["qa_flags"]
    assert "insufficient_pose_change" in p_qa["qa_flags"]
    assert p_qa["qa_grade"] == "fail"

    h_qa = rep["assets"]["still:boss_hurt_pose"]
    assert "pose_duplicate_collapse" in h_qa["qa_flags"]
    assert h_qa["qa_metrics"]["duplicate_of"] == "still:boss_guard_block"
    assert h_qa["qa_grade"] != "pass"

    # Idempotent cached rerun must not double-deduct
    rep2 = asset_qa.run_job_qa_sync(job_dir, assets, ref_hero_path=hero_p, force=False)
    assert rep2["assets"]["still:boss_hurt_pose"]["qa_score"] == h_qa["qa_score"]
