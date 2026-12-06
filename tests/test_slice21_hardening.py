"""Regression tests for Slice 21 server hardening, VFX ink exclusion, pinned Dockerfile, and docs."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import urllib.error
import urllib.request

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw
import pytest

from studio_mcp import server as mcp_server
from studio_runtime import style_guide
from studio_ui import server as ui_server

STUDIO_ROOT = Path(__file__).resolve().parent.parent
STUDIO_URL = os.environ.get("GAME_ASSET_STUDIO_URL", "http://127.0.0.1:8190").rstrip("/")


def _studio_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{STUDIO_URL}/api/state", timeout=2.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def test_vfx_excludes_dark_ink_linework_while_stills_keep_it() -> None:
    proj = {
        "id": "vfx_ink_test",
        "name": "VFX Ink Test",
        "perspective": "top_down",
        "palette": ["#1B2336", "#2EC4B6"],
        "style_guide": {
            "enabled": True,
            "art_direction": "hand-painted 2D game art",
            "shading_style": "cel_shaded",
            "line_style": "crisp_dark_ink",
        },
    }
    d_still = style_guide.compile_style_directives(proj, asset_category="still")
    d_vfx = style_guide.compile_style_directives(proj, asset_category="vfx")
    assert "crisp dark ink linework" in d_still["positive_suffix"]
    assert "crisp dark ink linework" not in d_vfx["positive_suffix"]


def test_persistent_session_secret_reused_across_loads(tmp_path: Path) -> None:
    sec_file = tmp_path / "jobs" / "_session_secret"
    first = ui_server._load_or_create_session_secret(sec_file)
    second = ui_server._load_or_create_session_secret(sec_file)
    assert len(first) >= 24
    assert first == second
    assert sec_file.read_text(encoding="utf-8").strip() == first


def test_build_app_body_limit_and_reproducible_configs() -> None:
    state = ui_server.StudioState()
    app = ui_server.build_app(state)
    assert app._client_max_size == 32 * 1024 * 1024

    pyproject = (STUDIO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'pythonpath = ["."]' in pyproject
    assert 'asyncio_default_fixture_loop_scope = "function"' in pyproject

    dockerfile = (STUDIO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "cdbb7ff516edcaca402a13e6ce9f28dbed743c0b" in dockerfile
    assert "6ea2651e7df66d7585f6ffee804b20e92fb38b8a" in dockerfile
    assert "onnxruntime-gpu aiohttp" in dockerfile

    mcp_readme = (STUDIO_ROOT / "studio_mcp" / "README.md").read_text(encoding="utf-8")
    tool_names = [t["name"] for t in mcp_server.TOOLS]
    assert len(tool_names) == 126
    missing = [name for name in tool_names if f"`{name}`" not in mcp_readme]
    assert not missing, f"MCP README missing tools: {missing}"


@pytest.mark.asyncio
async def test_origin_csrf_middleware_and_gpu_busy_guard() -> None:
    state = ui_server.StudioState()
    app = ui_server.build_app(state)

    # Create a temporary test job so offline bypass tests exercise real staging paths
    temp_jid = "20990101_000888_slice21_guard_tmp"
    jdir = ui_server.JOBS_ROOT / temp_jid
    jdir.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((6, 6, 26, 26), fill=(46, 196, 182, 255))
    im.save(jdir / "spark_concept_nvfp4_s1_rgba_32.png", "PNG")
    staged_id: str | None = None

    try:
        async with TestClient(TestServer(app)) as client:
            # 1. Cross-origin and cross-site mutating requests are blocked (403)
            r_cross_origin = await client.post(
                "/api/projects",
                json={"name": "Evil"},
                headers={"Origin": "https://evil.example"},
            )
            assert r_cross_origin.status == 403

            r_cross_site = await client.post(
                "/api/projects",
                json={"name": "Evil2"},
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            assert r_cross_site.status == 403

            # Same-origin or headerless CLI/MCP calls proceed past CSRF middleware
            r_bad_empty = await client.post("/api/projects", json={"name": ""})
            assert r_bad_empty.status == 400

            # 2. GPU busy guard blocks interactive GPU workbench previews with 409 during batch jobs
            state.job["running"] = True
            state.job["job_id"] = "batch_busy_test"
            target = {"target_type": "job_still", "source_id": temp_jid, "item_id": "still:spark"}

            for route, payload in (
                ("/api/workbench/inpaint/preview", {"target": target, "prompt": "glow", "maskRects": [{"x": 8, "y": 8, "w": 8, "h": 8}]}),
                ("/api/workbench/outpaint/preview", {"target": target, "expandLeft": 8}),
                ("/api/workbench/upscale/preview", {"target": target, "scaleFactor": 2, "mode": "ai_detail"}),
            ):
                r_busy = await client.post(route, json=payload)
                assert r_busy.status == 409, f"Expected 409 on {route} when GPU busy, got {r_busy.status}"

            # Offline simulation & pure CPU EPX upscale remain available while GPU is busy
            r_epx = await client.post(
                "/api/workbench/upscale/preview",
                json={"target": target, "scaleFactor": 2, "mode": "pixel_epx"},
            )
            assert r_epx.status == 200
            epx_data = await r_epx.json()
            staged_id = epx_data.get("edit_id")
            assert epx_data["width"] == 64 and epx_data["height"] == 64
    finally:
        if staged_id:
            shutil.rmtree(ui_server.STAGED_EDITS_ROOT / staged_id, ignore_errors=True)
        shutil.rmtree(jdir, ignore_errors=True)


@pytest.mark.skipif(not _studio_reachable(), reason=f"Dashboard not reachable at {STUDIO_URL}")
def test_slice21_live_csrf_403_and_persisted_session_secret() -> None:
    secret_path = STUDIO_ROOT / "output" / "studio_jobs" / "_session_secret"
    assert secret_path.is_file()
    assert len(secret_path.read_text(encoding="utf-8").strip()) >= 24

    req = urllib.request.Request(
        f"{STUDIO_URL}/api/cancel",
        data=b"{}",
        headers={
            "Content-Type": "application/json",
            "Origin": "https://evil.example",
        },
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=4)
    assert exc_info.value.code == 403
