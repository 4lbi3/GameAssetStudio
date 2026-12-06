"""Slice 55 regression suite: Pixel-native full-bleed backdrop quantization, SIL OFL
Silkscreen pixel font bundling, anti-waffle tile negatives, and companion 2D art direction
and Godot 4 polish/shaders skills.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import ui_kit_exporters  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_pixelize_full_bleed_image_grid_and_palette(tmp_path: Path) -> None:
    src = tmp_path / "backdrop_raw.png"
    out = tmp_path / "backdrop_px.png"
    # Smooth high-res RGB landscape gradient (thousands of unique colors)
    xs = np.linspace(0, 255, 1024, dtype=np.float32)[None, :]
    ys = np.linspace(0, 255, 576, dtype=np.float32)[:, None]
    r = np.clip((xs * 0.6 + ys * 0.4), 0, 255).astype(np.uint8)
    g = np.clip((ys * 0.8 + xs * 0.1 + 40), 0, 255).astype(np.uint8)
    b = np.clip((255 - xs * 0.5 + ys * 0.1), 0, 255).astype(np.uint8)
    arr = np.dstack([r, g, b])
    Image.fromarray(arr, "RGB").save(src, "PNG")

    info = studio_cli.pixelize_full_bleed_image(src, out, pixel_art_grid=320, pixel_colors=24)
    assert info["grid_w"] == 320 and info["grid_h"] == 180 and info["colors"] == 24
    assert out.is_file()
    with Image.open(out) as im:
        assert im.size == (1024, 576)
        out_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    uniq = np.unique(out_arr.reshape(-1, 3), axis=0)
    assert len(uniq) <= 24


@pytest.mark.asyncio
async def test_generate_stills_pixel_art_grid_override_and_mcp_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir(parents=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")

    state = ui_server.StudioState()
    state.queue_paused = True
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        res = await client.post(
            "/api/run/stills",
            json={
                "promptsText": "meadow_bg: sunlit pixel meadow",
                "profile": "arcade_stage_backdrop.json",
                "pixelArtGrid": 320,
                "pixelColors": 24,
            },
        )
        assert res.status == 200
        jid = (await res.json())["job_id"]
        man = json.loads((jobs_root / jid / "manifest.json").read_text(encoding="utf-8"))
        assert man["defaults"]["pixelArtGrid"] == 320
        assert man["defaults"]["pixelArt"] == 320
        assert man["defaults"]["pixelColors"] == 24

    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    gs_props = tools["generate_stills"]["inputSchema"]["properties"]
    assert gs_props["pixel_art_grid"]["maximum"] == 640

    captured: list[dict] = []
    monkeypatch.setattr(mcp_server, "_http_json", lambda p, method="GET", body=None, timeout=30.0: (captured.append(body or {}), {"ok": True})[1])
    mcp_server._handle_tool_call(
        "generate_stills",
        {
            "prompts": ["bg: pixel meadow"],
            "profile": "arcade_stage_backdrop.json",
            "pixel_art_grid": 480,
            "pixel_colors": 24,
        },
    )
    assert captured[0]["pixelArtGrid"] == 480 and captured[0]["pixelColors"] == 24


def test_pixel_crisp_ui_kit_bundles_silkscreen_and_keeps_dejavu(tmp_path: Path) -> None:
    heading, body, all_fonts = ui_kit_exporters._bundled_font_files_for_kit({"geometry_style": "pixel_crisp"})
    assert heading == "Silkscreen-Bold.ttf"
    assert body == "Silkscreen-Regular.ttf"
    assert "Silkscreen-Regular.ttf" in all_fonts and "Silkscreen-Bold.ttf" in all_fonts
    assert "DejaVuSansMono.ttf" in all_fonts

    # Non-pixel kits keep classic fonts unchanged
    oh, ob, _ = ui_kit_exporters._bundled_font_files_for_kit({"geometry_style": "ornate_bevel"})
    assert (oh, ob) == ("DejaVuSerif-Bold.ttf", "DejaVuSans.ttf")

    ch, cb, copied = ui_kit_exporters._copy_bundled_fonts(tmp_path, {"geometry_style": "pixel_crisp"})
    assert (ch, cb) == ("Silkscreen-Bold.ttf", "Silkscreen-Regular.ttf")
    assert (tmp_path / "fonts" / "Silkscreen-Regular.ttf").is_file()
    assert (tmp_path / "fonts" / "OFL-Silkscreen.txt").is_file()
    assert "fonts/OFL-Silkscreen.txt" in copied


def test_companion_art_and_godot_polish_skills_valid() -> None:
    art_skill = (ROOT / "skills" / "2d-game-art-direction" / "SKILL.md").read_text(encoding="utf-8")
    gd_skill = (ROOT / "skills" / "godot4-2d-polish-and-shaders" / "SKILL.md").read_text(encoding="utf-8")
    gd_ref = (ROOT / "skills" / "godot4-2d-polish-and-shaders" / "references" / "shaders_and_juice.md").read_text(encoding="utf-8")
    studio_skill = (ROOT / "skills" / "game-asset-studio" / "SKILL.md").read_text(encoding="utf-8")

    assert art_skill.startswith("---\nname: 2d-game-art-direction\n")
    assert "Zero \"Mixels\"" in art_skill and "contact shadow" in art_skill.lower()
    assert gd_skill.startswith("---\nname: godot4-2d-polish-and-shaders\n")
    assert "TileMapLayer" in gd_skill and "default_texture_filter = 0" in gd_skill
    assert "shader_type canvas_item;" in gd_ref and "class_name GameFeel" in gd_ref
    assert "2d-game-art-direction" in studio_skill and "godot4-2d-polish-and-shaders" in studio_skill
