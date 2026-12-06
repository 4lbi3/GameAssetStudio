"""Slice 39 tests for import_image_asset, arcade fighter/stage profiles, animate_sprite controls, and fighting poses."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
import sys
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    asset_qa,
    birefnet_cutout,
    character_identity,
    lora_trainer,
    projects,
    refinement,
    style_guide,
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


def _patch_ui_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    roots = _make_roots(tmp_path)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", roots["projects_root"])
    monkeypatch.setattr(ui_server, "JOBS_ROOT", roots["jobs_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", roots["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", roots["chars_root"])
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", roots["worlds_root"])
    monkeypatch.setattr(ui_server, "UI_KITS_ROOT", roots["ui_kits_root"])
    monkeypatch.setattr(ui_server, "UI_LAYOUTS_ROOT", roots["ui_layouts_root"])
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", roots["vfx_root"])
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", roots["dir_kits_root"])
    monkeypatch.setattr(ui_server, "MODULAR_CHARS_ROOT", roots["mod_chars_root"])
    monkeypatch.setattr(ui_server, "MODELS_DIR", tmp_path / "models")
    return roots


def _make_test_png_bytes(width: int = 120, height: int = 80) -> bytes:
    im = Image.new("RGBA", (width, height), (27, 30, 36, 255))
    d = ImageDraw.Draw(im)
    d.rectangle((20, 10, width - 20, height - 10), fill=(210, 60, 55, 255), outline=(18, 16, 27, 255), width=2)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_import_and_auto_filename_regexes_across_runtime() -> None:
    samples = [
        ("iron_monk_import_src_s0_rgba_512", "iron_monk"),
        ("nan_sally_import_src_s0_pixel96_512", "nan_sally"),
        ("jade_striker_punch_strike_style_auto_s9801_rgba_384", "jade_striker_punch_strike"),
    ]
    for stem, expected in samples:
        fname = f"{stem}.png"
        m_cut = refinement.STILL_CUTOUT_RE.match(fname)
        assert m_cut is not None and m_cut.group(1) == expected
        m_sg = style_guide._STILL_CUTOUT_STEM_RE.match(stem)
        assert m_sg is not None and m_sg.group(1) == expected
        assert lora_trainer._clean_subject_hint(stem).startswith(expected.replace("_", " "))

    assert refinement.STILL_RAW_RE.match("iron_monk_import_src_s0.png") is not None
    assert refinement.STILL_RAW_RE.match("hero_style_auto_s9801.png") is not None


def test_import_image_http_crop_pixel_project_and_cutout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots = _patch_ui_roots(monkeypatch, tmp_path)
    projects.create_project(roots["projects_root"], project_id="nanageddon", name="Nanageddon")

    state = ui_server.StudioState()
    app = ui_server.build_app(state)
    b64_img = base64.b64encode(_make_test_png_bytes(100, 80)).decode("ascii")

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            # 1. Normalized cropBox + pixel_art_grid=64 + project linkage (no BiRefNet needed)
            r1 = await client.post(
                "/api/jobs/import_image",
                json={
                    "imageB64": f"data:image/png;base64,{b64_img}",
                    "assetName": "iron_monk_human",
                    "projectId": "nanageddon",
                    "cropBox": [0.1, 0.25, 0.9, 0.75],
                    "pixelArtGrid": 64,
                    "exportSize": 512,
                    "runCutout": False,
                },
            )
            assert r1.status == 200
            d1 = await r1.json()
            assert d1["ok"] is True
            assert d1["project_id"] == "nanageddon"
            assert d1["file"] == "iron_monk_human_import_src_s0_pixel64_512.png"
            assert d1["width"] == 512 and d1["height"] == 512
            job_dir1 = roots["jobs_root"] / d1["job_id"]
            with Image.open(job_dir1 / d1["raw_file"]) as raw_chk:
                assert raw_chk.size == (80, 40)

            r_assets = await client.get(f"/api/job_assets/{d1['job_id']}")
            assert r_assets.status == 200
            ja = await r_assets.json()
            assert len(ja["assets"]) == 1
            assert ja["assets"][0]["name"] == "iron_monk_human"
            assert ja["assets"][0]["file"] == d1["file"]
            assert ja["assets"][0]["status"] == "ready"
            assert "nanageddon" in [p["id"] for p in projects.list_projects(roots["projects_root"])]
            assert d1["job_id"] in projects.get_project(roots["projects_root"], "nanageddon")["linked_jobs"]

            # 2. runCutout=True without ONNX model returns 503 with zero orphan job dir
            before_dirs = {p.name for p in roots["jobs_root"].iterdir()}
            r503 = await client.post(
                "/api/jobs/import_image",
                json={"imageB64": b64_img, "assetName": "missing_onnx", "runCutout": True},
            )
            assert r503.status == 503
            after_dirs = {p.name for p in roots["jobs_root"].iterdir()}
            assert before_dirs == after_dirs

            # 3. runCutout=True with ONNX model present invokes birefnet_cutout.export_clean_sprite
            onnx_path = tmp_path / "models" / "birefnet" / "BiRefNet-general-epoch_244.onnx"
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            onnx_path.write_bytes(b"onnx-stub")

            called: list[tuple[int, int, str]] = []

            def _fake_cutout(
                src_path: Path,
                dst_path: Path,
                model_path: Path,
                export_size: int = 512,
                pad_margin: int = 16,
                pixel_art_grid: int = 0,
                pixel_colors: int = 48,
                session: Any = None,
                anchor: str = "center",
            ) -> dict[str, Any]:
                called.append((export_size, pixel_art_grid, anchor))
                Image.new("RGBA", (export_size, export_size), (200, 40, 40, 255)).save(dst_path, "PNG")
                return {"foreground_pct": 42.5, "clipped_edges": [], "edge_clipped": False}

            monkeypatch.setattr(ui_server.birefnet_cutout, "export_clean_sprite", _fake_cutout)
            r_cut = await client.post(
                "/api/jobs/import_image",
                json={
                    "imageB64": b64_img,
                    "assetName": "nan_sally_monster",
                    "cropBox": [10, 10, 90, 70],
                    "runCutout": True,
                    "pixelArtGrid": 96,
                    "exportSize": 512,
                    "anchor": "bottom-center",
                },
            )
            assert r_cut.status == 200
            dc = await r_cut.json()
            assert dc["file"] == "nan_sally_monster_import_src_s0_pixel96_512.png"
            assert dc["foreground_pct"] == 42.5
            assert called == [(512, 96, "bottom-center")]

            # 4. Bad inputs rejected cleanly with 400
            r_bad = await client.post("/api/jobs/import_image", json={"imageB64": b64_img, "cropBox": [50, 10, 20, 60]})
            assert r_bad.status == 400
            r_empty = await client.post("/api/jobs/import_image", json={"imageB64": ""})
            assert r_empty.status == 400

    asyncio.run(_run_http())


def test_mcp_import_image_asset_reads_local_file_and_validates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photo = tmp_path / "jade_striker_photo.png"
    photo.write_bytes(_make_test_png_bytes(64, 64))
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not an image", encoding="utf-8")

    captured: list[tuple[str, str, dict[str, Any]]] = []

    def _fake_http(path: str, method: str = "GET", body: Any = None) -> Any:
        captured.append((path, method, dict(body or {})))
        return {
            "ok": True,
            "job_id": "20261124_100000_jade_striker",
            "file": "jade_striker_photo_import_src_s0_rgba_512.png",
            "preview_url": "/assets/20261124_100000_jade_striker/jade_striker_photo_import_src_s0_rgba_512.png",
        }

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)

    res = mcp_server._handle_tool_call(
        "import_image_asset",
        {
            "file_path": str(photo),
            "project_id": "nanageddon",
            "run_cutout": True,
            "pixel_art_grid": 96,
            "crop_box": [0.05, 0.05, 0.95, 0.95],
        },
    )
    assert res["ok"] is True
    assert res["local_path"] == "output/studio_jobs/20261124_100000_jade_striker/jade_striker_photo_import_src_s0_rgba_512.png"
    assert captured[0][0] == "/api/jobs/import_image"
    body = captured[0][2]
    assert body["assetName"] == "jade_striker_photo"
    assert body["filename"] == "jade_striker_photo.png"
    assert body["runCutout"] is True
    assert body["pixelArtGrid"] == 96
    assert base64.b64decode(body["imageB64"]) == photo.read_bytes()

    with pytest.raises(ValueError, match="Unsupported image extension"):
        mcp_server._handle_tool_call("import_image_asset", {"file_path": str(bad_ext)})
    with pytest.raises(ValueError, match="does not exist"):
        mcp_server._handle_tool_call("import_image_asset", {"file_path": str(tmp_path / "missing.png")})


def test_arcade_profiles_and_world_backdrop_style_bible_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fighter_prof = json.loads((STUDIO_ROOT / "profiles" / "arcade_fighter_sprite.json").read_text(encoding="utf-8"))
    stage_prof = json.loads((STUDIO_ROOT / "profiles" / "arcade_stage_backdrop.json").read_text(encoding="utf-8"))
    assert fighter_prof["assetCategory"] == "character"
    assert fighter_prof["pixelArtGrid"] == 96
    assert fighter_prof["anchor"] == "bottom-center"
    assert stage_prof["assetCategory"] == "world_backdrop"
    assert stage_prof["width"] == 1024 and stage_prof["height"] == 576
    assert stage_prof["cutout"] == "none"

    roots = _patch_ui_roots(monkeypatch, tmp_path)
    proj = projects.create_project(roots["projects_root"], project_id="nanageddon", name="Nanageddon")
    proj["style_guide"] = {
        "art_direction": "1987 retro arcade fighting game pixel art",
        "shading_style": "cel_shaded",
        "line_style": "pixel_outline",
    }
    projects.update_project(roots["projects_root"], "nanageddon", style_guide=proj["style_guide"])

    state = ui_server.StudioState()
    enqueued: list[Path] = []

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        enqueued.append(kwargs["manifest_path"])
        return {"queue_status": "queued", "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/api/run/stills",
                json={
                    "promptsText": "school_canteen: retro British school canteen kitchen stage",
                    "profile": "arcade_stage_backdrop.json",
                    "projectId": "nanageddon",
                    "tier": "lightning8",
                },
            )
            assert resp.status == 200
            manifest = json.loads(enqueued[0].read_text(encoding="utf-8"))
            prompt = manifest["stills"][0]["prompt"]
            assert "floating cleanly in empty open air" not in prompt
            assert "full-bleed wide 2D stage backdrop" in prompt
            assert manifest["defaults"]["width"] == 1024
            assert manifest["defaults"]["height"] == 576
            assert manifest["defaults"]["cutout"] == "none"

    asyncio.run(_run_http())


def test_animate_sprite_exposes_sampling_pixel_loop_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots = _patch_ui_roots(monkeypatch, tmp_path)
    src_job = roots["jobs_root"] / "20261124_100500_nan"
    src_job.mkdir(parents=True, exist_ok=True)
    src_png = src_job / "nan_human_import_src_s0_rgba_512.png"
    src_png.write_bytes(_make_test_png_bytes(128, 128))
    end_png = src_job / "nan_monster_import_src_s0_rgba_512.png"
    end_png.write_bytes(_make_test_png_bytes(128, 128))

    state = ui_server.StudioState()
    enqueued: list[Path] = []

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        enqueued.append(kwargs["manifest_path"])
        return {"queue_status": "queued", "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    # Check MCP forwards new optional parameters
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(mcp_server, "_http_json", lambda path, method="GET", body=None: captured.append(body) or {"ok": True})
    mcp_server._handle_tool_call(
        "animate_sprite",
        {
            "source_job_id": "20261124_100500_nan",
            "source_file": src_png.name,
            "end_file": end_png.name,
            "preset": "transition_one_way",
            "fps": 10,
            "target_frames": 10,
            "cell_size": 192,
            "pixel_art_grid": 96,
            "pixel_colors": 40,
            "loop_mode": "pingpong",
            "quality_tier": "high20",
        },
    )
    assert captured[0]["fps"] == 10
    assert captured[0]["targetFrames"] == 10
    assert captured[0]["cellSize"] == 192
    assert captured[0]["pixelArtGrid"] == 96
    assert captured[0]["pixelColors"] == 40
    assert captured[0]["loopMode"] == "pingpong"
    assert captured[0]["qualityTier"] == "high20"

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/api/run/animate", json=captured[0])
            assert resp.status == 200
            manifest = json.loads(enqueued[0].read_text(encoding="utf-8"))
            d = manifest["animDefaults"]
            a = manifest["animations"][0]
            assert d["fps"] == 10 and a["fps"] == 10
            assert d["targetFrames"] == 10 and a["targetFrames"] == 10
            assert d["cellSize"] == 192 and a["cellSize"] == 192
            assert d["pixelArt"] == 96 and a["pixelArt"] == 96
            assert d["pixelColors"] == 40 and a["pixelColors"] == 40
            assert d["steps"] == 20 and d["noLightning"] is True
            assert a["animMode"] == "flf2v"

    asyncio.run(_run_http())


def test_fighting_character_kit_poses_auto_nvfp4_and_qa_recognition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_poses = {
        "front",
        "back",
        "attack_pose",
        "hurt_pose",
        "idle_stance",
        "guard_block",
        "punch_strike",
        "kick_strike",
        "special_windup",
        "monster_roar",
        "ko_knockdown",
    }
    assert set(character_identity.CHARACTER_KIT_POSES) == expected_poses
    kit_tool = next(t for t in mcp_server.TOOLS if t["name"] == "generate_character_kit")
    assert set(kit_tool["inputSchema"]["properties"]["poses"]["items"]["enum"]) == expected_poses
    assert kit_tool["inputSchema"]["properties"]["quant"]["default"] == "auto"

    prompts, _ = character_identity.build_identity_pose_prompts(None, sorted(expected_poses))
    assert set(prompts.keys()) == expected_poses
    for pose in expected_poses:
        assert asset_qa.infer_pose_kind(f"iron_monk_{pose}") == pose

    roots = _patch_ui_roots(monkeypatch, tmp_path)
    src_job = roots["jobs_root"] / "20261124_100600_nan"
    src_job.mkdir(parents=True, exist_ok=True)
    src_png = src_job / "iron_monk_import_src_s0_rgba_512.png"
    src_png.write_bytes(_make_test_png_bytes(128, 128))

    # Absent NVFP4 -> quant="auto" falls back to "q4"; present NVFP4 -> resolves to "nvfp4"
    edit_nvfp4 = tmp_path / "models" / "diffusion_models" / "qwen_image_edit_2511_nvfp4.safetensors"
    state = ui_server.StudioState()
    enqueued: list[Path] = []

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        enqueued.append(kwargs["manifest_path"])
        return {"queue_status": "queued", "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            r_q4 = await client.post(
                "/api/run/character_kit",
                json={
                    "sourceJobId": src_job.name,
                    "sourceFile": src_png.name,
                    "poses": ["idle_stance", "guard_block", "punch_strike", "ko_knockdown"],
                    "pixelArtGrid": 96,
                    "exportSize": 512,
                },
            )
            assert r_q4.status == 200
            m1 = json.loads(enqueued[0].read_text(encoding="utf-8"))
            assert m1["defaults"]["quant"] == "q4"
            assert m1["defaults"]["pixelArt"] == 96
            assert m1["defaults"]["pixelArtGrid"] == 96
            assert m1["defaults"]["exportSize"] == 512
            assert len(m1["fusions"]) == 4

            edit_nvfp4.parent.mkdir(parents=True, exist_ok=True)
            edit_nvfp4.write_bytes(b"nvfp4")
            r_nv = await client.post(
                "/api/run/character_kit",
                json={
                    "sourceJobId": src_job.name,
                    "sourceFile": src_png.name,
                    "poses": ["kick_strike", "special_windup", "monster_roar"],
                },
            )
            assert r_nv.status == 200
            m2 = json.loads(enqueued[1].read_text(encoding="utf-8"))
            assert m2["defaults"]["quant"] == "nvfp4"

    asyncio.run(_run_http())
