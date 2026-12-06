"""Slice 36 tests covering speed optimizations, co-resident BiRefNet, pixel right-sizing, queue coalescing, and character cloning."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import types

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import (  # noqa: E402
    generate_directional_character,
    generate_vfx_kit,
    generate_world_kit,
    studio as studio_cli,
)
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    birefnet_cutout,
    directional_character,
    projects,
    vfx_kit,
    world_kit,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "projects_root": tmp_path / "projects",
        "jobs_root": tmp_path / "studio_jobs",
        "chars_root": tmp_path / "characters",
        "worlds_root": tmp_path / "world_kits",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "vfx_root": tmp_path / "vfx_kits",
        "dir_kits_root": tmp_path / "directional_characters",
        "mod_chars_root": tmp_path / "modular_characters",
        "rigs_root": tmp_path / "animation_rigs",
        "snapshots_root": tmp_path / "snapshots",
        "packs_root": tmp_path / "packs",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def test_birefnet_cuda_limit_dynamic_shape_and_cached_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "BiRefNet.onnx"
    model_path.write_bytes(b"onnx-placeholder")

    # 1. create_session configures 2.5 GiB gpu_mem_limit on CUDAExecutionProvider
    captured_providers: list[Any] = []

    class _FakeOrtSess:
        def __init__(self, _path: str, providers: list[Any]):
            captured_providers.append(providers)
            self._providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_providers(self):
            return self._providers

    monkeypatch.setattr(birefnet_cutout.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(birefnet_cutout.ort, "InferenceSession", _FakeOrtSess)
    birefnet_cutout.create_session(model_path)
    cuda_cfg = next(p[1] for p in captured_providers[0] if isinstance(p, tuple) and p[0] == "CUDAExecutionProvider")
    assert "gpu_mem_limit" not in cuda_cfg
    assert cuda_cfg["arena_extend_strategy"] == "kSameAsRequested"

    # 2. predict_alpha_birefnet snaps static 1024 input shapes and uses 512 on dynamic shapes
    seen_shapes: list[tuple[int, ...]] = []

    class _ShapeSess:
        def __init__(self, shape: list[Any]):
            self._shape = shape

        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def get_inputs(self):
            return [types.SimpleNamespace(name="input", shape=self._shape)]

        def get_outputs(self):
            return [types.SimpleNamespace(name="out")]

        def run(self, _outs, feeds):
            arr = feeds["input"]
            seen_shapes.append(tuple(arr.shape))
            return [np.ones((1, 1, arr.shape[2], arr.shape[3]), dtype=np.float32)]

    im = Image.new("RGB", (64, 64), (100, 120, 140))
    birefnet_cutout.predict_alpha_birefnet(im, model_path=model_path, infer_size=512, session=_ShapeSess([1, 3, 1024, 1024]))
    birefnet_cutout.predict_alpha_birefnet(im, model_path=model_path, infer_size=512, session=_ShapeSess(["b", 3, "h", "w"]))
    assert seen_shapes == [(1, 3, 1024, 1024), (1, 3, 512, 512)]

    # 3. studio.free_comfy_memory defaults force_gc=False; adaptive unload respects co-residency
    sent_payloads: list[dict[str, Any]] = []
    monkeypatch.setattr(studio_cli, "http_json", lambda url, data=None, timeout=10: sent_payloads.append(data) if url.endswith("/free") else {"devices": [{"vram_total": 16 * 1024**3, "vram_free": 10500 * 1024**2}]})
    studio_cli.free_comfy_memory("http://127.0.0.1:8188", unload_models=False)
    assert sent_payloads[-1] == {"unload_models": False, "free_memory": False}
    studio_cli.free_comfy_memory("http://127.0.0.1:8188", unload_models=True, force_gc=True)
    assert sent_payloads[-1] == {"unload_models": True, "free_memory": True}

    monkeypatch.setattr(birefnet_cutout, "_CACHED_SESSIONS", {})
    assert studio_cli._should_unload_for_birefnet("http://127.0.0.1:8188") is False

    monkeypatch.setattr(studio_cli, "http_json", lambda url, data=None, timeout=10: {"devices": [{"vram_total": 16 * 1024**3, "vram_free": 6000 * 1024**2}]})
    assert studio_cli._should_unload_for_birefnet("http://127.0.0.1:8188") is True

    # Cached session reuses ORT instance and release clears it cleanly
    monkeypatch.setattr(studio_cli, "_host_has_onnxruntime", lambda: True)
    monkeypatch.setattr(studio_cli, "_host_birefnet_model", lambda: model_path)
    monkeypatch.setattr(birefnet_cutout, "_CACHED_SESSIONS", {})
    s1 = studio_cli.create_persistent_birefnet_session()
    s2 = studio_cli.create_persistent_birefnet_session()
    assert s1 is s2
    assert studio_cli._should_unload_for_birefnet("http://127.0.0.1:8188") is False
    studio_cli.release_persistent_birefnet_session()
    assert birefnet_cutout._CACHED_SESSIONS == {}


def test_is_near_duplicate_pose_allows_symmetric_back_view() -> None:
    # 180-degree back view shares silhouette overlap with front view but has high RGB difference
    assert studio_cli._is_near_duplicate_pose({"canvas_mask_iou": 0.91, "canvas_rgb_mad": 46.2}, "dir_n") is False
    # Zero-rotation clone has low RGB difference -> flagged for reroll
    assert studio_cli._is_near_duplicate_pose({"canvas_mask_iou": 0.91, "canvas_rgb_mad": 8.4}, "dir_n") is True
    assert studio_cli._is_near_duplicate_pose({"canvas_mask_iou": 0.78, "canvas_rgb_mad": 20.0}, "dir_e") is True
    # Hero / idle poses never flagged as duplicates
    assert studio_cli._is_near_duplicate_pose({"canvas_mask_iou": 0.99, "canvas_rgb_mad": 1.0}, "idle") is False


def test_pack_spritesheet_heals_dark_matte_pixel_holes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studio_runtime import pack_spritesheet

    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir(parents=True)
    model_path = tmp_path / "BiRefNet.onnx"
    model_path.write_bytes(b"onnx-placeholder")

    # Frame with dark #1B1E24 matte background, crisp dark outline, warm front wood, textured dark shadow pocket
    rgb = np.full((128, 128, 3), (27, 30, 36), dtype=np.uint8)
    rgb[20:108, 20:108] = (140, 82, 34)
    rgb[20:108, 20:26] = (18, 16, 27)
    rgb[20:108, 102:108] = (18, 16, 27)
    rgb[20:26, 20:108] = (18, 16, 27)
    rgb[102:108, 20:108] = (18, 16, 27)
    rng = np.random.default_rng(11)
    rgb[34:94, 62:96] = np.clip(np.array([42, 24, 18]) + rng.integers(-10, 14, size=(60, 34, 3)), 10, 72).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(raw_dir / "f_0000.png", "PNG")

    alpha_with_hole = np.zeros((128, 128), dtype=np.uint8)
    alpha_with_hole[20:108, 20:108] = 255
    alpha_with_hole[48:72, 72:90] = 0  # dropped interior shadow region (~5.6% <= 8% max_hole_frac)

    monkeypatch.setattr(pack_spritesheet, "create_session", lambda _p: object())
    monkeypatch.setattr(pack_spritesheet, "predict_alpha_birefnet", lambda _im, model_path=None, session=None: Image.fromarray(alpha_with_hole, "L"))

    pack_spritesheet.pack_animation(
        raw_dir,
        out_dir,
        "shadow_crate",
        cell_size=64,
        target_frames=1,
        cutout="birefnet",
        pixel_art_grid=64,
        pixel_colors=32,
        model_path=model_path,
    )
    with Image.open(out_dir / "shadow_crate_sheet.png") as sh:
        arr = np.asarray(sh.convert("RGBA"), dtype=np.uint8)
    # Interior center and right dark wood must stay opaque, outer corners transparent
    assert int(arr[30, 32, 3]) == 255
    assert int(arr[30, 38, 3]) == 255
    assert int(arr[1, 1, 3]) == 0


def test_pixel_directional_stage_sizing_profiles_and_server_batch_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Directional character Stage A / Stage B resolution & frame budgets
    px_small = generate_directional_character._resolve_directional_stage_settings(
        pixel_crisp=True, cell_size=128, tier="fast8", action="walk"
    )
    assert px_small["stage_a_size"] == 512
    assert px_small["wan_size"] == 480
    assert px_small["wan_frames"] == 13
    assert px_small["wan_shift"] == 3.0
    assert px_small["pixel_art_grid"] == 64

    px_idle_256 = generate_directional_character._resolve_directional_stage_settings(
        pixel_crisp=True, cell_size=256, tier="pbr20", action="idle"
    )
    assert px_idle_256["wan_size"] == 480
    assert px_idle_256["wan_frames"] == 9
    assert px_idle_256["steps"] == 20

    smooth_walk = generate_directional_character._resolve_directional_stage_settings(
        pixel_crisp=False, cell_size=256, tier="fast8", action="walk"
    )
    assert (smooth_walk["stage_a_size"], smooth_walk["wan_size"], smooth_walk["wan_frames"], smooth_walk["pixel_art_grid"]) == (768, 512, 25, 0)

    # 2. Profiles updated & pixel_ortho_prop.json present
    prof_dir = STUDIO_ROOT / "profiles"
    ortho = json.loads((prof_dir / "pixel_ortho_prop.json").read_text(encoding="utf-8"))
    assert (ortho["quant"], ortho["width"], ortho["height"], ortho["pixelArtGrid"], ortho["exportSize"]) == ("nvfp4", 512, 512, 64, 128)
    ui_icon = json.loads((prof_dir / "pixel_ui_icon.json").read_text(encoding="utf-8"))
    assert (ui_icon["width"], ui_icon["height"], ui_icon["pixelArtGrid"]) == (512, 512, 64)
    for leg_name in ("isometric_rpg_sprite.json", "sideview_2d_sprite.json", "topdown_scifi_rts.json", "generic_2d_rpg.json"):
        leg = json.loads((prof_dir / leg_name).read_text(encoding="utf-8"))
        assert leg["quant"] == "nvfp4"
        assert (leg["width"], leg["height"]) == (768, 768)

    # 3. MCP generate_stills includes 'fast'
    st_tool = next(t for t in mcp_server.TOOLS if t["name"] == "generate_stills")
    assert set(st_tool["inputSchema"]["properties"]["tier"]["enum"]) == {"pbr20", "lightning8", "fast"}

    # 4. Server endpoints: string style_guide parsing + default_bs=8 + fast mode inside active Style Bible
    r = _make_roots(tmp_path)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})

    captured_enqueues: list[dict[str, Any]] = []
    state = ui_server.StudioState()

    async def _fake_enqueue(**kw):
        captured_enqueues.append(kw)
        return {"queue_status": "queued", "queue_position": len(captured_enqueues)}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            rp = await client.post("/api/projects", json={
                "name": "ShoppeV2",
                "style_guide": json.dumps({"art_direction": "cozy 16-bit village pixel art", "shading_style": "cel_shaded"}),
            })
            assert rp.status == 200
            pj = await rp.json()
            pid = pj["project"]["id"]
            assert isinstance(pj["project"]["style_guide"], dict)

            rp_bad = await client.post("/api/projects", json={"name": "BadProj", "style_guide": "{broken-json"})
            assert rp_bad.status == 400

            # lightning8 + <=512px profile -> batch_size = 8
            r_l8 = await client.post("/api/run/stills", json={
                "promptsText": "coin: shiny gold coin\ngem: ruby gem",
                "profile": "pixel_ui_icon.json",
                "tier": "lightning8",
            })
            assert r_l8.status == 200
            assert "--batch-size" in captured_enqueues[-1]["extra_args"]
            idx_bs = captured_enqueues[-1]["extra_args"].index("--batch-size")
            assert captured_enqueues[-1]["extra_args"][idx_bs + 1] == "8"

            # fast tier inside project with active style guide (no refs) -> batch_size = 8 & mode='fast'
            r_fast = await client.post("/api/run/stills", json={
                "promptsText": "loaf: warm sourdough loaf",
                "profile": "pixel_ortho_prop.json",
                "tier": "fast",
                "projectId": pid,
            })
            assert r_fast.status == 200
            mdata = json.loads(Path(captured_enqueues[-1]["manifest_path"]).read_text(encoding="utf-8"))
            assert mdata["stills"][0]["mode"] == "fast"
            idx_bs2 = captured_enqueues[-1]["extra_args"].index("--batch-size")
            assert captured_enqueues[-1]["extra_args"][idx_bs2 + 1] == "8"

    asyncio.run(_run_http())


def test_model_affinity_queue_coalescing_and_world_vfx_fixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Queue coalescing groups same model family (FIFO inside family)
    q = [
        {"job_id": "j1", "kind": "stills", "status": "complete"},
        {"job_id": "j2", "kind": "directional_character", "status": "queued"},
        {"job_id": "j3", "kind": "stills", "status": "queued"},
        {"job_id": "j4", "kind": "directional_character", "status": "queued"},
    ]
    assert ui_server._pick_next_queued_item(q, None)["job_id"] == "j2"
    assert ui_server._pick_next_queued_item(q, "qwen_nvfp4")["job_id"] == "j3"
    assert ui_server._pick_next_queued_item(q, "qwen_edit")["job_id"] == "j2"
    assert ui_server._pick_next_queued_item(q, "wan22")["job_id"] == "j2"

    # 2. VFX radial sparkle false positive prevented while 2x2 collage grid still fails QA
    sparkle_frames = []
    for _ in range(4):
        im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.ellipse((98, 98, 158, 158), fill=(255, 220, 90, 255))  # dominant central coin core (~2800 px)
        for sx, sy in ((40, 40), (206, 40), (40, 206), (206, 206), (128, 22), (128, 226)):
            d.ellipse((sx - 10, sy - 10, sx + 10, sy + 10), fill=(255, 240, 140, 255))  # 6 tiny radial stars (~314 px < 2.5%)
        sparkle_frames.append(np.asarray(im, dtype=np.float32))
    assert vfx_kit._detect_vfx_frame_defects(sparkle_frames)["has_collage_grid"] is False

    # Pixel VFX auto routes to fast_kinematics
    r = _make_roots(tmp_path)
    vk_px = vfx_kit.create_vfx_kit(
        r["vfx_root"],
        name="Coin Sparkle",
        kit_id="coin_sparkle",
        pixel_crisp=True,
        generation_mode="auto",
        generate_gpu=True,
    )
    assert vk_px["generation_mode"] == "fast_kinematics"

    vk_gpu = vfx_kit.create_vfx_kit(
        r["vfx_root"],
        name="Explicit Video VFX",
        kit_id="explicit_vid",
        pixel_crisp=True,
        generation_mode="gpu_video",
        generate_gpu=True,
    )
    assert vk_gpu["generation_mode"] == "gpu_video"

    # 3. World Kit --only aliases + wall_elevation horizontal-only wrap & wall negative
    wk = world_kit.create_world_kit(
        r["worlds_root"],
        name="Tavern Interior",
        kit_id="tavern_interior",
        perspective="top_down",
        tile_size=64,
        pixel_crisp=True,
        primary_terrain_prompt="warm polished oak floorboards",
        secondary_terrain_prompt="stone plaster wainscoting interior wall elevation",
        generate_gpu=False,
    )
    aliases = generate_world_kit._expand_world_only_aliases(["grass", "wall_elevation"], wk)
    assert {"tile_primary", "tile_secondary"}.issubset(aliases)
    assert generate_world_kit._is_wall_elevation_prompt("stone plaster wainscoting wall") is True
    assert generate_world_kit._is_wall_elevation_prompt("mossy cobblestone path") is False

    # Verify wall elevation tile only wraps X when wrap_y=False (distinct top trim vs bottom floorboard preserved)
    wall_raw = Image.new("RGBA", (64, 64), (160, 150, 130, 255))
    ImageDraw.Draw(wall_raw).rectangle([0, 0, 63, 10], fill=(80, 45, 25, 255))    # top wooden ceiling beam
    ImageDraw.Draw(wall_raw).rectangle([0, 50, 63, 63], fill=(45, 70, 95, 255))   # bottom dado trim
    wall_seam = world_kit.make_seamless_tile(wall_raw, 64, pixel_crisp=True, wrap_y=False)
    assert wall_seam.getpixel((32, 2))[:3] == (80, 45, 25)
    assert wall_seam.getpixel((32, 60))[:3] == (45, 70, 95)

    # Verify generate_world_kit wires wall_elevation prompt pair & wrap_y=False cleanly
    captured_wrap_calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(generate_world_kit, "WORLDS_ROOT", r["worlds_root"])
    monkeypatch.setattr(generate_world_kit, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(generate_world_kit, "PROJECTS_ROOT", r["projects_root"])
    captured_manifests: list[dict[str, Any]] = []

    def _fake_batch(cli_args: list[str]) -> None:
        mpath = Path(cli_args[0])
        m = json.loads(mpath.read_text(encoding="utf-8"))
        captured_manifests.append(m)
        spath = Path(cli_args[cli_args.index("--summary-out") + 1])
        stills_out = []
        for s in m["stills"]:
            raw_p = Path(s["out"]) / f"{s['name']}_raw.png"
            wall_raw.save(raw_p, "PNG")
            stills_out.append({"name": s["name"], "raw_png": str(raw_p)})
        spath.write_text(json.dumps({"stills": stills_out}), encoding="utf-8")

    orig_seamless = world_kit.make_seamless_tile
    monkeypatch.setattr(generate_world_kit, "_run_studio_batch", _fake_batch)
    monkeypatch.setattr(
        world_kit,
        "make_seamless_tile",
        lambda im, ts, *, pixel_crisp=False, wrap_y=True: (
            captured_wrap_calls.append((str(ts), bool(wrap_y))) or orig_seamless(im, ts, pixel_crisp=pixel_crisp, wrap_y=wrap_y)
        ),
    )
    generate_world_kit.run_generation("tavern_interior", only=["wall_elevation"], tier="pbr20")
    assert captured_wrap_calls == [("64", False)]
    sec_still = captured_manifests[0]["stills"][0]
    assert sec_still["name"] == "tile_secondary"
    assert "wall elevation" in sec_still["prompt"].lower()
    assert "walls" not in sec_still.get("negative", "").lower()


def test_clone_directional_character_end_to_end_http_and_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    src_job = r["jobs_root"] / "j_villager_src"
    src_job.mkdir(parents=True, exist_ok=True)
    # Create a distinctive sprite with dark #101218 outline & vivid blue tunic #2080E8
    hero = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(hero)
    d.rectangle([16, 12, 48, 56], fill=(32, 128, 232, 255), outline=(16, 18, 24, 255), width=2)
    d.rectangle([24, 16, 40, 26], fill=(235, 195, 155, 255))
    hero.save(src_job / "villager_pixel64_64.png", "PNG")

    src_kit = directional_character.create_directional_kit(
        r["dir_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Town Baker",
        kit_id="town_baker",
        source_job_id="j_villager_src",
        source_file="villager_pixel64_64.png",
        direction_mode="4dir",
        actions=["idle", "walk"],
        auto_mirror=True,
        cell_size=64,
        fps=8,
        pixel_crisp=True,
        generate_gpu=False,
    )
    assert src_kit["status"] == "ready"

    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", r["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", r["dir_kits_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: [])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {})

    state = ui_server.StudioState()
    app = ui_server.build_app(state)
    captured_mcp_calls: list[dict[str, Any]] = []

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/api/directional_characters/town_baker/clone", json={
                "name": "Forest Herbalist",
                "kitId": "forest_herbalist",
                "hueShiftDeg": 120.0,
                "saturationScale": 1.05,
                "preserveDarkOutlines": True,
                "outlineLumaMax": 48,
            })
            assert resp.status == 200
            data = await resp.json()
            assert data["ok"] is True
            cloned = data["directional_kit"]
            assert cloned["id"] == "forest_herbalist"
            assert cloned["cloned_from"] == "town_baker"
            assert cloned["status"] == "ready"
            assert len(cloned["directions"]) == 4
            assert len(cloned["clips"]) == 8

            cdir = r["dir_kits_root"] / "forest_herbalist"
            sdir = r["dir_kits_root"] / "town_baker"
            assert (cdir / "assets" / "turnaround_sheet.png").is_file()
            with Image.open(sdir / "assets" / "directions" / "dir_e.png") as sed, Image.open(cdir / "assets" / "directions" / "dir_e.png") as ed:
                src_arr = np.asarray(sed.convert("RGBA"), dtype=np.uint8)
                dst_arr = np.asarray(ed.convert("RGBA"), dtype=np.uint8)
            src_fg = src_arr[:, :, 3] > 0
            luma = 0.299 * src_arr[:, :, 0] + 0.587 * src_arr[:, :, 1] + 0.114 * src_arr[:, :, 2]
            dark_mask = src_fg & (luma <= 48.0)
            fill_mask = src_fg & (luma > 48.0)
            assert dark_mask.any() and fill_mask.any()
            assert np.array_equal(dst_arr[:, :, :3][dark_mask], src_arr[:, :, :3][dark_mask])
            assert float(np.abs(dst_arr[:, :, :3][fill_mask].astype(np.float32) - src_arr[:, :, :3][fill_mask].astype(np.float32)).mean()) > 40.0
            assert (cdir / "assets" / "animations" / "walk_s_sheet.png").is_file()
            assert (cdir / "assets" / "animations" / "walk_s_preview.gif").is_file()

    asyncio.run(_run_http())

    # MCP clone_directional_character tool dispatches cleanly to the clone route
    monkeypatch.setattr(
        mcp_server,
        "_http_json",
        lambda path, method="GET", body=None: captured_mcp_calls.append({"path": path, "method": method, "body": body}) or {"ok": True},
    )
    res = mcp_server._handle_tool_call("clone_directional_character", {
        "source_kit_id": "town_baker",
        "name": "Night Blacksmith",
        "hue_shift_deg": -75.0,
        "color_map": {"#2080E8": "#B91C1C"},
    })
    assert res["ok"] is True
    assert captured_mcp_calls[0]["path"] == "/api/directional_characters/town_baker/clone"
    assert captured_mcp_calls[0]["method"] == "POST"
    assert captured_mcp_calls[0]["body"]["hueShiftDeg"] == -75.0
    assert captured_mcp_calls[0]["body"]["colorMap"] == {"#2080E8": "#B91C1C"}
