#!/usr/bin/env python3
"""Slice 51 regression tests: quadruped character kits, honest identity QA, entity-scoped Style Bible, cutout=none exports, crisp World Kits, and MCP socket stability."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "studio_runtime"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import studio as studio_cli
from studio_mcp import server as mcp_server
from studio_runtime import asset_qa, character_identity, projects, style_guide, world_kit
from studio_ui import server as ui_server


def _solid_creature_sprite(
    path: Path,
    rgb: tuple[int, int, int],
    *,
    size: int = 128,
    accent: tuple[int, int, int] = (255, 190, 40),
    wide: bool = False,
) -> Path:
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    y0, y1 = (size // 2, size - 16) if wide else (size // 4, size - 12)
    x0, x1 = (12, size - 12) if wide else (size // 4, size - size // 4)
    arr[y0:y1, x0:x1, :3] = np.array(rgb, dtype=np.uint8)
    arr[y0:y1, x0:x1, 3] = 255
    arr[y0 + 4 : y0 + 18, x0 + 6 : x0 + 22, :3] = np.array(accent, dtype=np.uint8)
    Image.fromarray(arr, "RGBA").save(path, "PNG")
    return path


def test_quadruped_identity_prompts_exclude_mannequins_clothing_and_weapons() -> None:
    quad_id = {
        "species_archetype": "quadruped volcanic bobcat",
        "anatomy_traits": ["four-legged crimson bobcat", "twin flame-tipped tails", "tufted black ears"],
        "equipment": [],
        "color_palette": ["#C92A2A", "#FF922B", "#1E1E24"],
    }
    assert character_identity.is_non_humanoid_identity(quad_id) is True

    prompts, neg = character_identity.build_identity_pose_prompts(
        quad_id,
        ["front", "back", "attack_pose", "hurt_pose", "ko_knockdown"],
        attack_archetype="slash",
    )
    ko_p = prompts["ko_knockdown"].lower()
    atk_p = prompts["attack_pose"].lower()
    assert "humanoid mannequin" in neg.lower()
    assert "wooden dummy" in neg.lower()
    assert "spear" in neg.lower()
    assert "zero humanoid mannequin" in ko_p
    assert "head to boots" not in ko_p
    assert "toplessness" not in ko_p
    assert "clothing, uniform, apron" not in ko_p
    assert "weapon slash" not in atk_p
    assert "claw-swipe" in atk_p

    # Upright armored humanoid knight remains untouched
    human_id = {
        "species_archetype": "armored clockwork knight",
        "anatomy_traits": ["upright bipedal armored humanoid knight"],
        "equipment": ["cyan gear core", "buckler shield"],
        "color_palette": ["#14161F", "#465064", "#1AE5FF"],
    }
    assert character_identity.is_non_humanoid_identity(human_id) is False
    h_prompts, _ = character_identity.build_identity_pose_prompts(
        human_id,
        ["attack_pose", "ko_knockdown"],
        attack_archetype="slash",
    )
    assert "weapon slash" in h_prompts["attack_pose"].lower()
    assert "head to boots" in h_prompts["ko_knockdown"].lower()


@pytest.mark.asyncio
async def test_character_kit_route_and_studio_skip_mannequin_for_quadrupeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs_root = tmp_path / "studio_jobs"
    chars_root = tmp_path / "characters"
    projs_root = tmp_path / "projects"
    packs_root = tmp_path / "packs"
    for d in (jobs_root, chars_root, projs_root, packs_root):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", chars_root)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", projs_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)

    src_job = jobs_root / "20261125_000001_hero"
    src_job.mkdir(parents=True, exist_ok=True)
    hero_png = _solid_creature_sprite(src_job / "pyrolynx_concept_nvfp4_s1_rgba_128.png", (195, 38, 42))

    character_identity.save_character_identity(
        chars_root,
        {
            "character_id": "pyrolynx",
            "display_name": "Pyrolynx",
            "hero_job_id": src_job.name,
            "hero_file": hero_png.name,
            "species_archetype": "quadruped volcanic bobcat",
            "anatomy_traits": ["four-legged crimson bobcat", "twin flame-tipped tails"],
            "equipment": [],
        },
        hero_png,
    )

    state = ui_server.StudioState()
    state.queue_paused = True
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(
            "/api/run/character_kit",
            json={
                "sourceJobId": src_job.name,
                "sourceFile": hero_png.name,
                "characterId": "pyrolynx",
                "poses": ["attack_pose", "ko_knockdown"],
                "autoPoseGuide": True,
            },
        )
        assert resp.status == 200
        body = await resp.json()

    manifest = json.loads((jobs_root / body["job_id"] / "manifest.json").read_text(encoding="utf-8"))
    for fusion in manifest["fusions"]:
        assert fusion.get("nonHumanoid") is True
        assert "poseGuide" not in fusion

    # Also verify studio.py suppresses an explicit auto-named guide when nonHumanoid=True
    pg = tmp_path / "_pose_guide_ko_knockdown.png"
    Image.new("RGB", (64, 64), (160, 160, 160)).save(pg)
    _, prep, _ = studio_cli._prepare_batch_image_item(
        {
            "name": "pyrolynx_ko_knockdown",
            "out": str(tmp_path),
            "ref1": str(hero_png),
            "poseRole": "ko_knockdown",
            "poseGuide": str(pg),
            "nonHumanoid": True,
            "prompt": "collapsed crimson bobcat creature",
            "mode": "style",
        },
        {},
        tmp_path,
        0,
        {},
        "fusions",
        controlnet_patch=None,
    )
    assert pg not in prep["refs_raw"]


def test_asset_qa_catches_wooden_mannequin_and_aligns_pixel_palette(tmp_path: Path) -> None:
    hero = _solid_creature_sprite(tmp_path / "mosstort_hero.png", (38, 178, 86), accent=(250, 210, 40))
    dummy_ko = _solid_creature_sprite(tmp_path / "mosstort_ko_knockdown.png", (196, 154, 112), accent=(180, 45, 45), wide=True)
    good_ko = _solid_creature_sprite(tmp_path / "mosstort_good_ko_knockdown.png", (42, 174, 88), accent=(248, 206, 42), wide=True)

    drift_bad = asset_qa.analyze_hero_identity_drift(dummy_ko, hero)
    assert drift_bad["mannequin_or_species_drift"] is True

    qa_bad = asset_qa.analyze_still_qa(dummy_ko, ref_png_path=hero, pose_kind="ko_knockdown")
    assert "identity_mannequin_drift" in qa_bad["qa_flags"]
    assert qa_bad["qa_grade"] == "fail"
    assert qa_bad["qa_score"] <= 48

    drift_good = asset_qa.analyze_hero_identity_drift(good_ko, hero)
    assert drift_good["mannequin_or_species_drift"] is False
    qa_good = asset_qa.analyze_still_qa(good_ko, ref_png_path=hero, pose_kind="ko_knockdown")
    assert "identity_mannequin_drift" not in qa_good["qa_flags"]

    # 44-color pixel sprite with pixelArt profile default (pixelColors omitted in manifest -> reads profile 48 or defaults 48)
    px_job = tmp_path / "px_job"
    px_job.mkdir()
    px_img_path = px_job / "kai_concept_nvfp4_s1_pixel64_64.png"
    px_arr = np.zeros((64, 64, 4), dtype=np.uint8)
    for idx in range(40):
        px_arr[8 + idx, 16:48, :3] = np.array([(idx * 5) % 240 + 10, 90, 200 - idx * 3], dtype=np.uint8)
        px_arr[8 + idx, 16:48, 3] = 255
    Image.fromarray(px_arr, "RGBA").save(px_img_path)
    (px_job / "manifest.json").write_text(
        json.dumps({"defaults": {"profile": "arcade_fighter_sprite.json", "pixelArt": 64}}),
        encoding="utf-8",
    )
    report = asset_qa.run_job_qa_sync(
        px_job,
        [{"id": "still:kai", "name": "kai", "kind": "still", "status": "ready", "file": px_img_path.name}],
        force=True,
    )
    assert report["assets"]["still:kai"]["qa_metrics"]["pixel_qa"]["max_palette"] == 48
    assert "pixel_palette_overflow" not in report["assets"]["still:kai"]["qa_flags"]


def test_cutout_none_marks_ready_and_exports_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs_root = tmp_path / "studio_jobs"
    packs_root = tmp_path / "packs"
    jobs_root.mkdir(parents=True)
    packs_root.mkdir(parents=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)

    jdir = jobs_root / "20261125_091218_terratamer_backdrops"
    jdir.mkdir()
    (jdir / "manifest.json").write_text(
        json.dumps({
            "defaults": {
                "profile": "arcade_stage_backdrop.json",
                "assetCategory": "world_backdrop",
                "cutout": "none",
                "pixelArt": 0,
            },
            "stills": [{"name": "title_sanctuary_bg", "seed": 101}],
        }),
        encoding="utf-8",
    )
    raw_bg = jdir / "title_sanctuary_bg_concept_nvfp4_s101.png"
    bg_arr = np.zeros((144, 256, 4), dtype=np.uint8)
    bg_arr[:, :, :3] = np.array([72, 134, 198], dtype=np.uint8)
    bg_arr[:, :, 3] = 255
    Image.fromarray(bg_arr, "RGBA").save(raw_bg)

    scanned = ui_server._scan_job_assets_sync(jdir.name)
    assert len(scanned["assets"]) == 1
    assert scanned["assets"][0]["status"] == "ready"
    assert scanned["assets"][0]["cutout"] == "none"

    qa = asset_qa.run_job_qa_sync(jdir, scanned["assets"], force=True)
    assert "still:title_sanctuary_bg" in qa["assets"]
    assert qa["assets"]["still:title_sanctuary_bg"]["qa_grade"] == "pass"
    assert "edge_clipped" not in qa["assets"]["still:title_sanctuary_bg"]["qa_flags"]

    pack = ui_server._export_pack_sync(jdir.name, None, "tt_backdrops", approved_only=False)
    assert pack["sprites_exported"] == 1


def test_entity_scoped_style_bible_prevents_creature_bleed_onto_humans() -> None:
    proj = {
        "id": "terratamer_rpg",
        "name": "TerraTamer",
        "perspective": "top_down",
        "palette": ["#2B8A3E", "#E8590C", "#1971C2"],
        "style_guide": {
            "enabled": True,
            "art_direction": "16-bit SNES RPG sprite style, creature scales and fur, iconic elemental crests and tails",
            "materials": "vibrant creature scales, glossy chitin, monster fur",
            "proportions": "compact heroic 16-bit monster proportions, spiky beast tails",
            "shading_style": "pixel_clustered",
            "line_style": "pixel_outline",
            "subject_rules": {
                "human": "clean human trainer outfit with ordinary human hair and skin",
                "creature": "bold elemental monster silhouette with distinct species silhouette",
            },
        },
    }

    d_human = style_guide.compile_style_directives(
        proj,
        asset_category="still",
        subject_prompt="teen human monster trainer boy Kai in green field vest",
    )
    assert d_human["subject_scope"] == "human"
    assert "scales" not in d_human["positive_prefix"].lower()
    assert "fur" not in d_human["positive_suffix"].lower()
    assert "tail" not in d_human["positive_suffix"].lower()
    assert "clean human trainer outfit" in d_human["positive_suffix"].lower()
    assert "animal tail" in d_human["negative_append"].lower()

    d_creature = style_guide.compile_style_directives(
        proj,
        asset_category="still",
        subject_prompt="crimson volcanic bobcat creature with twin flame tails",
    )
    assert d_creature["subject_scope"] == "creature"
    assert "creature scales and fur" in d_creature["positive_prefix"].lower()
    assert "bold elemental monster silhouette" in d_creature["positive_suffix"].lower()


def test_world_kit_pixel_tile_clustering_and_meadow_brief() -> None:
    wk = world_kit.suggest_world_kit_from_brief("16-bit sunny emerald meadow monster-taming route")
    assert wk["pixel_crisp"] is True
    assert "meadow" in wk["name"].lower()
    assert "dungeon" not in wk["name"].lower()

    # Noisy 512x512 RGB static must become clean clustered 2x pixel blocks (<= 16 colors) at 64x64
    rng = np.random.default_rng(7)
    noisy = np.zeros((512, 512, 3), dtype=np.uint8)
    noisy[:, :, 0] = rng.integers(30, 95, size=(512, 512), dtype=np.uint8)
    noisy[:, :, 1] = rng.integers(100, 185, size=(512, 512), dtype=np.uint8)
    noisy[:, :, 2] = rng.integers(35, 90, size=(512, 512), dtype=np.uint8)
    tile = world_kit.make_seamless_tile(Image.fromarray(noisy, "RGB"), 64, pixel_crisp=True)
    t_arr = np.asarray(tile.convert("RGBA"), dtype=np.uint8)
    uniq = np.unique(t_arr.reshape(-1, 4), axis=0)
    assert len(uniq) <= 16
    # Verify 2x2 pixel-block alignment from 32x32 grid upscaled nearest to 64x64
    assert np.array_equal(t_arr[0::2, 0::2, :3], t_arr[1::2, 1::2, :3])


def test_mcp_mutating_posts_disable_stale_keepalive_and_never_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_headers: list[dict[str, str]] = []
    reset_calls = {"n": 0}

    class _FakeResp:
        status = 200
        reason = "OK"

        def read(self) -> bytes:
            return b'{"ok": true}'

    class _FakeConn:
        def request(self, method: str, path: str, body=None, headers=None) -> None:
            seen_headers.append({"method": method, **(headers or {})})
            if path == "/api/fail_once":
                raise http.client.RemoteDisconnected("stale")

        def getresponse(self) -> _FakeResp:
            return _FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr(mcp_server, "_get_keepalive_conn", lambda _url: (_FakeConn(), ""))
    orig_reset = mcp_server._reset_keepalive_conn

    def _counted_reset() -> None:
        reset_calls["n"] += 1
        orig_reset()

    monkeypatch.setattr(mcp_server, "_reset_keepalive_conn", _counted_reset)

    assert mcp_server._http_json("/api/state", method="GET") == {"ok": True}
    assert seen_headers[-1]["Connection"] == "keep-alive"

    assert mcp_server._http_json("/api/jobs/j1/review", method="POST", body={"state": "approved"}) == {"ok": True}
    assert seen_headers[-1]["Connection"] == "close"
    assert reset_calls["n"] >= 2

    with pytest.raises(RuntimeError, match="unreachable"):
        mcp_server._http_json("/api/fail_once", method="POST", body={"x": 1})
