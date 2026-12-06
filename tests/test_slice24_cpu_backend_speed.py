"""Regression, bit-exact parity, caching, and speedup tests for Slice 24."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_ROOT = STUDIO_ROOT / "studio_runtime"
for _p in (str(RUNTIME_ROOT), str(STUDIO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ai_inpaint  # noqa: E402
import animation_rig  # noqa: E402
import asset_qa  # noqa: E402
import modular_character  # noqa: E402
import projects  # noqa: E402
import ui_layout_builder  # noqa: E402
import world_kit  # noqa: E402
from scripts import (  # noqa: E402
    generate_asset,
    generate_directional_character,
    generate_ui_kit,
    generate_vfx_kit,
    generate_world_kit,
    studio,
)
from studio_mcp import server as mcp_server  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_modular_character_part_cache_bit_exact_and_avoids_reopen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    part = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(part).ellipse((6, 6, 90, 90), fill=(215, 130, 55, 255), outline=(255, 255, 255, 255), width=2)
    (tmp_path / "parts" / "torso").mkdir(parents=True)
    part_path = tmp_path / "parts" / "torso" / "v1.png"
    part.save(part_path, "PNG")

    rig = animation_rig.BUILTIN_RIGS["humanoid_standard"]
    char_data = {
        "id": "c_mod",
        "rig_id": "humanoid_standard",
        "active_loadout": "default",
        "loadouts": {"default": {"torso": "v1"}},
        "slots": [{
            "slot": "torso",
            "bone_id": "torso",
            "equipped": "v1",
            "z_bias": 0,
            "variants": [{
                "variant_id": "v1",
                "file": "parts/torso/v1.png",
                "bone_id": "torso",
                "pivot_x": 48,
                "pivot_y": 48,
                "ref_canvas": 256,
                "offset_x": 0.02,
                "offset_y": -0.02,
                "scale": 1.25,
            }],
        }],
        "slot_tints": {"torso": "#ffaa44"},
    }

    cache: dict[tuple[str, str, bool], Image.Image] = {}
    open_calls = 0
    orig_open = modular_character.Image.open

    def _counting_open(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return orig_open(*args, **kwargs)

    for crisp in (False, True):
        for direction in ("e", "w"):
            for t in (0.0, 0.25, 0.75):
                cached_im = modular_character.render_modular_frame(
                    tmp_path,
                    char_data,
                    rig,
                    action="attack",
                    t=t,
                    direction=direction,
                    cell_size=256,
                    pixel_crisp=crisp,
                    _part_cache=cache,
                )
                uncached_im = modular_character.render_modular_frame(
                    tmp_path,
                    char_data,
                    rig,
                    action="attack",
                    t=t,
                    direction=direction,
                    cell_size=256,
                    pixel_crisp=crisp,
                    _part_cache=None,
                )
                assert np.array_equal(np.asarray(cached_im), np.asarray(uncached_im))

    # With populated cache across (direction='e'/'w'), subsequent frames perform 0 disk opens
    monkeypatch.setattr(modular_character.Image, "open", _counting_open)
    for t in (0.1, 0.4, 0.8):
        modular_character.render_modular_frame(
            tmp_path,
            char_data,
            rig,
            action="walk",
            t=t,
            direction="e",
            cell_size=256,
            _part_cache=cache,
        )
    assert open_calls == 0


def test_ui_layout_slot_grid_bit_exact_and_font_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = Image.new("RGBA", (48, 48), (40, 80, 120, 255))
    ImageDraw.Draw(src).rectangle((4, 4, 43, 43), outline=(220, 230, 255, 255), width=2)
    kdir = tmp_path / "uk1"
    (kdir / "assets").mkdir(parents=True)
    src.save(kdir / "assets" / "slot.png", "PNG")
    (kdir / "ui_kit.json").write_text(
        json.dumps({
            "id": "uk1",
            "name": "UK1",
            "design_system": {"geometry_style": "smooth"},
            "components": [{"id": "slot_normal", "file": "assets/slot.png", "nine_slice_margins": [8, 8, 8, 8]}],
        }),
        encoding="utf-8",
    )

    layout = {
        "id": "lay1",
        "name": "Inventory",
        "ui_kit_id": "uk1",
        "canvas_width": 640,
        "canvas_height": 360,
        "elements": [{
            "id": "grid1",
            "type": "slot_grid",
            "component_id": "slot_normal",
            "x": 24,
            "y": 32,
            "width": 380,
            "height": 150,
            "cols": 5,
            "rows": 2,
            "gap": 8,
            "opacity": 0.85,
        }],
    }

    nine_slice_calls = 0
    orig_render_ns = ui_layout_builder._render_nine_slice_image

    def _counting_render_ns(*args, **kwargs):
        nonlocal nine_slice_calls
        nine_slice_calls += 1
        return orig_render_ns(*args, **kwargs)

    monkeypatch.setattr(ui_layout_builder, "_render_nine_slice_image", _counting_render_ns)
    fast_im = ui_layout_builder.render_ui_layout_image(layout, ui_kits_root=tmp_path)
    assert nine_slice_calls == 1  # Pre-rendered once for all 10 slots!

    ref_im = Image.new("RGBA", (640, 360), ui_layout_builder._hex_tuple("#0D131D", 255))
    cw = max(12, (380 - 8 * 4) // 5)
    ch = max(12, (150 - 8 * 1) // 2)
    for r in range(2):
        for c in range(5):
            ui_layout_builder._draw_nine_slice(
                ref_im,
                src,
                (24 + c * (cw + 8), 32 + r * (ch + 8), cw, ch),
                [8, 8, 8, 8],
                opacity=0.85,
                pixel_crisp=False,
            )
    assert np.array_equal(np.asarray(fast_im), np.asarray(ref_im))

    ui_layout_builder._load_font_cached.cache_clear()
    _ = ui_layout_builder._load_font(16)
    _ = ui_layout_builder._load_font(16)
    assert ui_layout_builder._load_font_cached.cache_info().hits >= 1


def test_world_kit_autotile_mask_cache_bit_exact_and_readonly() -> None:
    world_kit._autotile_mask_cached.cache_clear()
    world_kit._blob_autotile_mask_cached.cache_clear()

    w1, rim1 = world_kit._autotile_mask(64, 5, pixel_crisp=False, seed=42)
    w2, rim2 = world_kit._autotile_mask(64, 5, pixel_crisp=False, seed=42)
    assert w1 is w2 and rim1 is rim2
    assert not w1.flags.writeable and not rim1.flags.writeable
    assert world_kit._autotile_mask_cached.cache_info().hits >= 1

    bw1, brim1, tc1 = world_kit._blob_autotile_mask(64, 21, pixel_crisp=True, seed=7)
    bw2, brim2, tc2 = world_kit._blob_autotile_mask(64, 21, pixel_crisp=True, seed=7)
    assert bw1 is bw2 and brim1 is brim2 and tc1 is tc2
    assert not bw1.flags.writeable and not brim1.flags.writeable and not tc1.flags.writeable

    prim = Image.new("RGBA", (64, 64), (40, 120, 60, 255))
    sec = Image.new("RGBA", (64, 64), (100, 80, 50, 255))
    a1, _, _ = world_kit.build_autotile_atlas(prim, sec, 64, pixel_crisp=False, seed=42)
    a2, _, _ = world_kit.build_autotile_atlas(prim, sec, 64, pixel_crisp=False, seed=42)
    assert np.array_equal(np.asarray(a1), np.asarray(a2))


def test_asset_qa_incremental_and_ref_feature_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asset_qa._REF_QA_CACHE.clear()
    jdir = tmp_path / "job_qa"
    jdir.mkdir()
    hero_p = jdir / "hero.png"
    s1_p = jdir / "hero_attack_pose.png"
    s2_p = jdir / "hero_hurt_pose.png"

    hero = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(hero).ellipse((24, 24, 104, 104), fill=(215, 90, 40, 255))
    ImageDraw.Draw(hero).rectangle((48, 48, 80, 80), fill=(40, 210, 235, 255))
    hero.save(hero_p, "PNG")
    hero.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(s1_p, "PNG")
    hero.rotate(25).save(s2_p, "PNG")

    sig_calls = 0
    orig_sig = asset_qa.ci.extract_hero_color_signature

    def _counting_sig(p: Path):
        nonlocal sig_calls
        sig_calls += 1
        return orig_sig(p)

    monkeypatch.setattr(asset_qa.ci, "extract_hero_color_signature", _counting_sig)
    q1 = asset_qa.analyze_still_qa(s1_p, ref_png_path=hero_p, pose_kind="attack_pose")
    q2 = asset_qa.analyze_still_qa(s2_p, ref_png_path=hero_p, pose_kind="hurt_pose")
    assert sig_calls == 1
    asset_qa._REF_QA_CACHE.clear()
    q1_uncached = asset_qa.analyze_still_qa(s1_p, ref_png_path=hero_p, pose_kind="attack_pose")
    assert q1 == q1_uncached

    assets = [
        {"id": "still:s1", "name": "hero_attack_pose", "kind": "still", "status": "ready", "file": s1_p.name},
        {"id": "still:s2", "name": "hero_hurt_pose", "kind": "still", "status": "ready", "file": s2_p.name},
    ]
    still_calls = 0
    orig_analyze = asset_qa.analyze_still_qa

    def _counting_analyze(*args, **kwargs):
        nonlocal still_calls
        still_calls += 1
        return orig_analyze(*args, **kwargs)

    monkeypatch.setattr(asset_qa, "analyze_still_qa", _counting_analyze)
    rep1 = asset_qa.run_job_qa_sync(jdir, assets, ref_hero_path=hero_p, force=False)
    assert still_calls == 2
    assert rep1["assets"]["still:s1"]["_size"] == s1_p.stat().st_size

    # Second run without file changes reuses both entries
    still_calls = 0
    asset_qa.run_job_qa_sync(jdir, assets, ref_hero_path=hero_p, force=False)
    assert still_calls == 0

    # Modifying s1_p busts only s1
    ImageDraw.Draw(hero).rectangle((10, 10, 20, 20), fill=(250, 250, 10, 255))
    hero.save(s1_p, "PNG")
    still_calls = 0
    asset_qa.run_job_qa_sync(jdir, assets, ref_hero_path=hero_p, force=False)
    assert still_calls == 1


def test_staged_edit_zero_reencode_bytes_parity(tmp_path: Path) -> None:
    jobs_root = tmp_path / "jobs"
    jdir = jobs_root / "job_inp"
    jdir.mkdir(parents=True)
    img_path = jdir / "hero_concept_nvfp4_s1_rgba_384.png"
    im = Image.new("RGBA", (64, 64), (20, 40, 80, 255))
    ImageDraw.Draw(im).ellipse((12, 12, 52, 52), fill=(230, 160, 50, 255))
    im.save(img_path, "PNG")

    roots = {"jobs_root": jobs_root}
    staged_root = tmp_path / "staged"
    target = {"target_type": "job_still", "source_id": "job_inp", "item_id": "still:hero"}

    staged = ai_inpaint.stage_ai_edit(
        roots,
        staged_root,
        target,
        prompt="glowing visor",
        mask_rects=[{"x": 16, "y": 16, "width": 32, "height": 32}],
        simulate_offline=True,
    )
    edir = staged_root / staged["edit_id"]
    for key, fname in (
        ("before_png_b64", "before.png"),
        ("mask_png_b64", "mask.png"),
        ("after_png_b64", "after.png"),
        ("diff_png_b64", "diff.png"),
    ):
        assert base64.b64decode(staged[key]) == (edir / fname).read_bytes()

    fetched = ai_inpaint.get_staged_edit(staged_root, staged["edit_id"])
    assert fetched is not None
    assert fetched["after_png_b64"] == staged["after_png_b64"]


def test_gpu_mem_fast_path_and_inprocess_kit_batches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vram_total = 16384 * 1024 * 1024
    vram_free = 10000 * 1024 * 1024

    for mod in (studio, generate_asset):
        monkeypatch.setattr(
            mod,
            "http_json",
            lambda url, timeout=2: {"devices": [{"vram_total": vram_total, "vram_free": vram_free}]},
        )
        monkeypatch.setattr(
            mod.subprocess,
            "check_output",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("nvidia-smi should not run when /system_stats works")),
        )
        assert mod.query_gpu_mem_used_mb() == 6384

        # Fallback to nvidia-smi when /system_stats fails
        monkeypatch.setattr(mod, "http_json", lambda url, timeout=2: (_ for _ in ()).throw(RuntimeError("offline")))
        monkeypatch.setattr(mod.subprocess, "check_output", lambda *a, **kw: "4321\n")
        assert mod.query_gpu_mem_used_mb() == 4321

    # Verify kit scripts call studio_cli.main in-process rather than spawning child python studio.py
    called_argvs: list[list[str]] = []

    def _fake_main(argv=None):
        called_argvs.append(list(argv or []))
        return 0

    monkeypatch.setattr(studio, "main", _fake_main)
    for mod in (generate_directional_character, generate_world_kit, generate_ui_kit, generate_vfx_kit):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "subprocess.run" not in src
        mod._run_studio_batch(["manifest.json", "--summary-out", str(tmp_path / "s.json")])
    assert len(called_argvs) == 4
    assert all(argv[0] == "batch" for argv in called_argvs)

    # Non-zero return code raises cleanly
    monkeypatch.setattr(studio, "main", lambda argv=None: 2)
    with pytest.raises(RuntimeError, match="exit code 2"):
        generate_ui_kit._run_studio_batch(["m.json"])


@pytest.mark.asyncio
async def test_server_mtime_caches_and_cache_control_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ui_server._JOB_SCAN_CACHE.clear()
    ui_server._LIST_DIR_CACHE.clear()

    jobs_root = tmp_path / "jobs"
    jdir = jobs_root / "job_cache_test"
    jdir.mkdir(parents=True)
    png_p = jdir / "fox_concept_nvfp4_s1_rgba_384.png"
    Image.new("RGBA", (32, 32), (200, 100, 50, 255)).save(png_p, "PNG")
    (jdir / "manifest.json").write_text('{"stills":[{"name":"fox","prompt":"fox"}]}', encoding="utf-8")

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")

    res1 = ui_server._scan_job_assets_sync("job_cache_test")
    assert res1["assets"][0]["review_state"] == "pending"

    # Mutate returned copy without corrupting cache
    res1["assets"][0]["review_state"] = "corrupted"
    # Second scan hits cache and still sees clean copy
    with patch.object(ui_server, "_load_review_sync", side_effect=AssertionError("Should hit _JOB_SCAN_CACHE")):
        res2 = ui_server._scan_job_assets_sync("job_cache_test")
    assert res2["assets"][0]["review_state"] == "pending"

    # Updating review.json busts cache immediately
    time.sleep(0.01)
    (jdir / "review.json").write_text(
        json.dumps({"updated_at": "2026-11-23T00:00:00Z", "assets": {"still:fox": {"state": "approved", "note": "ok", "updated_by": "user"}}}),
        encoding="utf-8",
    )
    res3 = ui_server._scan_job_assets_sync("job_cache_test")
    assert res3["assets"][0]["review_state"] == "approved"

    # Snapshot _cached_dir_list cache hit & instant bust on project update
    proj_root = tmp_path / "projects"
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", proj_root)
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {"birefnet": False})
    projects.create_project(proj_root, name="Proj One", project_id="p1")

    st = ui_server.StudioState()
    s1 = st.snapshot()
    assert len(s1["projects"]) == 1
    with patch.object(ui_server.projects, "list_projects", side_effect=AssertionError("Should hit snapshot project list cache")):
        s2 = st.snapshot()
    assert len(s2["projects"]) == 1

    projects.update_project(proj_root, "p1", name="Proj Renamed")
    s3 = st.snapshot()
    assert s3["projects"][0]["name"] == "Proj Renamed"

    # Cache-Control headers on versioned vs unversioned static/asset responses
    app = ui_server.build_app(st)
    async with TestClient(TestServer(app)) as client:
        r_ver = await client.get("/static/js/app_core.js?v=slice24")
        assert r_ver.status == 200
        assert "immutable" in (r_ver.headers.get("Cache-Control") or "")

        r_unver = await client.get("/static/js/app_core.js")
        assert r_unver.status == 200
        assert r_unver.headers.get("Cache-Control") == "no-cache"

        r_asset_ver = await client.get(f"/assets/job_cache_test/{png_p.name}?v=123")
        assert r_asset_ver.status == 200
        assert "immutable" in (r_asset_ver.headers.get("Cache-Control") or "")

        r_asset_plain = await client.get(f"/assets/job_cache_test/{png_p.name}")
        assert r_asset_plain.status == 200
        assert r_asset_plain.headers.get("Cache-Control") == "no-cache"


def test_mcp_compact_json_and_optional_b64_strip(monkeypatch: pytest.MonkeyPatch) -> None:
    huge_b64 = "A" * 3000
    monkeypatch.setattr(
        mcp_server,
        "_handle_tool_call",
        lambda name, args: {"ok": True, "lit_preview_b64": huge_b64, "small_tag": "ok"},
    )

    monkeypatch.delenv("MCP_STRIP_B64_TEXT", raising=False)
    resp_default = mcp_server._handle_request({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "preview_material_lighting", "arguments": {}},
    })
    assert resp_default is not None
    txt_default = resp_default["result"]["content"][0]["text"]
    assert "\n" not in txt_default
    assert json.loads(txt_default)["lit_preview_b64"] == huge_b64

    monkeypatch.setenv("MCP_STRIP_B64_TEXT", "1")
    resp_strip = mcp_server._handle_request({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "preview_material_lighting", "arguments": {}},
    })
    assert resp_strip is not None
    txt_strip = resp_strip["result"]["content"][0]["text"]
    parsed_strip = json.loads(txt_strip)
    assert parsed_strip["lit_preview_b64"] == "<omitted_b64 len=3000>"
    assert resp_strip["result"]["structuredContent"]["lit_preview_b64"] == huge_b64


def test_frontend_slice24_polish_and_node_syntax() -> None:
    core_js = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_core.js").read_text(encoding="utf-8")
    studios_js = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_studios.js").read_text(encoding="utf-8")
    wb_js = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_workbench.js").read_text(encoding="utf-8")
    index_html = (STUDIO_ROOT / "studio_ui" / "index.html").read_text(encoding="utf-8")

    assert "_logLines" in core_js and "flushLogsToDom" in core_js
    assert "knownJobs.includes(jid)" in core_js
    assert "flushLogsToDom" in wb_js
    assert "compSel.dataset.kitSig" in studios_js
    assert "Number(sc.tile_grid[r][c]) === nextVal" in studios_js
    assert any(f"?v=slice{n}" in index_html for n in range(24, 99))

    for js_file in ("app_core.js", "app_studios.js", "app_workbench.js"):
        subprocess.run(
            ["node", "--check", str(STUDIO_ROOT / "studio_ui" / "static" / "js" / js_file)],
            check=True,
        )
