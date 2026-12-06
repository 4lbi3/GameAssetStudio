"""Slice 35 regression tests covering Dogfood Round 2 fixes (cutout holes, pixel editor, auto_mirror, refine shorthand, pixel_art_retro)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import generate_directional_character  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    birefnet_cutout,
    directional_character,
    pixel_editor,
    refinement,
    vfx_kit,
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


def test_heal_pixel_art_interior_holes_preserves_dark_shadows_and_true_rings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Raw pixel-art wooden barrel / crate with dark shadowed side on #1B1E24 matte:
    # BiRefNet drops alpha on dark interior wood (varies slightly, non-matte), while outline stays opaque.
    h, w = 128, 128
    rgb = np.full((h, w, 3), (27, 30, 36), dtype=np.uint8)
    alpha_raw = np.zeros((h, w), dtype=np.uint8)
    # Dark outer outline + warm oak left half + textured dark shadow right half
    rgb[20:108, 20:108] = (140, 80, 35)
    rgb[20:108, 20:24] = (18, 16, 27)
    rgb[20:108, 104:108] = (18, 16, 27)
    rgb[20:24, 20:108] = (18, 16, 27)
    rgb[104:108, 20:108] = (18, 16, 27)
    # Textured shadowed right panel (dark varying RGB, NOT uniform #1B1E24 matte)
    rng = np.random.default_rng(7)
    shadow_block = np.clip(
        np.array([38, 22, 18], dtype=np.int32) + rng.integers(-12, 16, size=(76, 36, 3)),
        10,
        75,
    ).astype(np.uint8)
    rgb[26:102, 66:102] = shadow_block
    alpha_raw[20:108, 20:108] = 255
    # Simulate BiRefNet mistakenly punching out a hole inside the dark shadow panel (360 px <= 8% of fg)
    alpha_raw[40:58, 74:90] = 0

    healed = birefnet_cutout.heal_pixel_art_interior_holes(rgb, alpha_raw, np.array([27.0, 30.0, 36.0]))
    assert int(healed[48, 82]) == 255

    # Genuine large uniform #1B1E24 key-bow ring cutout inside an opaque brass key bow MUST remain transparent
    ring_rgb = np.full((128, 128, 3), (27, 30, 36), dtype=np.uint8)
    ring_a = np.zeros((128, 128), dtype=np.uint8)
    ring_rgb[16:112, 16:112] = (210, 150, 45)
    ring_a[16:112, 16:112] = 255
    # Uniform exact matte opening (20x20 = 400 px on ~9200 fg -> >0.8% and flat matte)
    ring_rgb[54:74, 54:74] = (27, 30, 36)
    ring_a[54:74, 54:74] = 0
    ring_healed = birefnet_cutout.heal_pixel_art_interior_holes(ring_rgb, ring_a, np.array([27.0, 30.0, 36.0]))
    assert int(ring_healed[64, 64]) == 0

    # End-to-end export_clean_sprite(pixel_art_grid=64) preserves shadowed wood instead of punching it
    src_p = tmp_path / "crate_raw.png"
    dst_p = tmp_path / "crate_cutout.png"
    Image.fromarray(rgb, "RGB").save(src_p, "PNG")
    monkeypatch.setattr(birefnet_cutout, "create_session", lambda _m: object())
    monkeypatch.setattr(birefnet_cutout, "predict_alpha_birefnet", lambda _im, _m, session=None: Image.fromarray(alpha_raw, "L"))
    birefnet_cutout.export_clean_sprite(src_p, dst_p, tmp_path / "dummy.onnx", export_size=256, pad_margin=8, pixel_art_grid=64, pixel_colors=32)
    with Image.open(dst_p) as out_im:
        out_arr = np.asarray(out_im.convert("RGBA"), dtype=np.uint8)
    # Center of healed shadow region on 256x256 export (x ~ 170, y ~ 128) must be opaque
    assert int(out_arr[128, 170, 3]) == 255


def test_pixel_editor_validation_fill_holes_and_mcp_canvas_file_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    jdir = r["jobs_root"] / "j_pe"
    jdir.mkdir(parents=True, exist_ok=True)
    spr_path = jdir / "barrel_concept_nvfp4_s1_pixel64_64.png"

    # Sprite with a transparent interior hole surrounded by brown wood
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([12, 12, 52, 52], fill=(150, 88, 42, 255))
    d.rectangle([28, 28, 34, 34], fill=(0, 0, 0, 0))
    im.save(spr_path, "PNG")
    target = {"target_type": "job_still", "source_id": "j_pe", "item_id": "barrel"}

    # 1. Invalid base64 raises ValueError (HTTP 400, not 500)
    with pytest.raises(ValueError, match="Invalid base64 PNG"):
        pixel_editor.apply_pixel_edit_to_target(r, target, {"canvas_png_b64": "not-valid-base64!!!"})

    # 2. Unsupported key `image_base64` raises ValueError instead of silent no-op
    with pytest.raises(ValueError, match="Unsupported pixel edit field"):
        pixel_editor.apply_pixel_edit_to_target(r, target, {"image_base64": "AAAA"})

    # 3. Empty no-op commit raises ValueError
    with pytest.raises(ValueError, match="No pixel edits provided"):
        pixel_editor.apply_pixel_edit_to_target(r, target, {})

    # 4. ops.fill_interior_holes heals the interior pocket cleanly
    res = pixel_editor.apply_pixel_edit_to_target(r, target, {"ops": {"fill_interior_holes": True}})
    assert res["applied_pixel_edit"] is True
    with Image.open(spr_path) as repaired:
        rep_arr = np.asarray(repaired.convert("RGBA"), dtype=np.uint8)
    assert int(rep_arr[31, 31, 3]) == 255
    assert int(rep_arr[31, 31, 0]) >= 130

    # 5. Live aiohttp HTTP endpoint returns 400 cleanly (never 500) on malformed base64 & bogus key
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    app = ui_server.build_app(ui_server.StudioState())

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            r_bad_b64 = await client.post("/api/workbench/pixel_edit", json={"target": target, "canvasPngB64": "###broken###"})
            assert r_bad_b64.status == 400
            r_bad_key = await client.post("/api/workbench/pixel_edit", json={"target": target, "image_base64": "AAAA"})
            assert r_bad_key.status == 400

    asyncio.run(_run_http())

    # 6. MCP canvas_file_path reads PNG directly from disk without base64 transcription
    local_png = tmp_path / "direct_paint.png"
    painted = Image.new("RGBA", (64, 64), (220, 40, 60, 255))
    painted.save(local_png, "PNG")
    captured_bodies: list[dict] = []

    def _fake_http(path: str, method: str = "GET", body=None):
        captured_bodies.append({"path": path, "method": method, "body": body})
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)
    mcp_server._handle_tool_call(
        "apply_pixel_art_edit",
        {"target_type": "job_still", "source_id": "j_pe", "item_id": "barrel", "canvas_file_path": str(local_png)},
    )
    assert len(captured_bodies) == 1 and "canvasPngB64" in captured_bodies[0]["body"]
    decoded = pixel_editor._decode_png_b64(captured_bodies[0]["body"]["canvasPngB64"])
    assert tuple(decoded.getpixel((10, 10))) == (220, 40, 60, 255)

    # Non-PNG file rejected cleanly
    bad_file = tmp_path / "not_png.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="valid PNG"):
        mcp_server._handle_tool_call(
            "apply_pixel_art_edit",
            {"target_type": "job_still", "source_id": "j_pe", "item_id": "barrel", "canvas_file_path": str(bad_file)},
        )


def test_auto_mirror_propagation_on_pixel_edit_and_refine(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    src_job = r["jobs_root"] / "j_mirror_src"
    src_job.mkdir(parents=True, exist_ok=True)
    hero = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(hero).rectangle([20, 16, 44, 54], fill=(120, 90, 60, 255))
    hero.save(src_job / "rogue_concept_nvfp4_s1_pixel64_64.png", "PNG")
    kit = directional_character.create_directional_kit(
        r["dir_kits_root"],
        r["jobs_root"],
        r["chars_root"],
        name="Mirror Rogue",
        kit_id="mirror_rogue",
        source_job_id="j_mirror_src",
        source_file="rogue_concept_nvfp4_s1_pixel64_64.png",
        direction_mode="4dir",
        actions=["idle"],
        auto_mirror=True,
        cell_size=64,
        fps=8,
        pixel_crisp=True,
        generate_gpu=False,
    )
    kdir = r["dir_kits_root"] / "mirror_rogue"
    assert kit["auto_mirror"] is True

    # 1. Pixel edit an asymmetrical red pixel cluster on East clip frame 0 -> West clip updates horizontally flipped!
    res_clip = pixel_editor.apply_pixel_edit_to_target(
        r,
        {"target_type": "directional_clip", "source_id": "mirror_rogue", "item_id": "idle_e"},
        {"frame_index": 0, "ops": {"rects": [{"x": 4, "y": 10, "w": 6, "h": 6, "color": "#FF2020"}]}},
    )
    assert "idle_w" in (res_clip.get("auto_mirrored_targets") or [])
    with Image.open(kdir / "assets" / "animations" / "idle_w_sheet.png") as w_sh:
        # x=4..9 on 64px East frame flips horizontally to x=54..59 on West frame 0
        assert tuple(w_sh.convert("RGBA").getpixel((56, 12))) == (255, 32, 32, 255)
        assert tuple(w_sh.convert("RGBA").getpixel((6, 12))) == (0, 0, 0, 0)

    # 2. Pixel edit East direction still -> West direction still & turnaround strip update automatically
    res_dir = pixel_editor.apply_pixel_edit_to_target(
        r,
        {"target_type": "directional_direction", "source_id": "mirror_rogue", "item_id": "e"},
        {"ops": {"rects": [{"x": 5, "y": 20, "w": 4, "h": 4, "color": "#20FF40"}]}},
    )
    assert "w" in (res_dir.get("auto_mirrored_targets") or [])
    with Image.open(kdir / "assets" / "directions" / "dir_w.png") as dir_w:
        assert tuple(dir_w.convert("RGBA").getpixel((57, 22))) == (32, 255, 64, 255)

    # 3. Refinement apply_target on East clip (`drop_frames` + `fps`) propagates frame count & fps to West clip
    ref_clip = refinement.apply_target(
        r,
        {"target_type": "directional_clip", "source_id": "mirror_rogue", "item_id": "idle_e"},
        {"drop_frames": [6, 7], "fps": 10, "loop": False},
    )
    assert "idle_w" in (ref_clip.get("auto_mirrored_targets") or [])
    kit_after = directional_character.get_directional_kit(r["dir_kits_root"], "mirror_rogue")
    assert kit_after is not None
    w_crec = next(c for c in kit_after["clips"] if c["clip_name"] == "idle_w")
    assert w_crec["frame_count"] == 6 and w_crec["fps"] == 10 and w_crec["loop"] is False


def test_refine_asset_top_level_shorthand_and_unknown_op_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _make_roots(tmp_path)
    vfx_kit.create_vfx_kit(
        r["vfx_root"],
        name="Slash Shorthand",
        kit_id="slash_short",
        frame_count=6,
        frame_size=64,
        fps=16,
        loop=False,
        generate_gpu=False,
    )
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", r["vfx_root"])
    app = ui_server.build_app(ui_server.StudioState())

    async def _run_http() -> None:
        async with TestClient(TestServer(app)) as client:
            # Top-level shorthand without nested `ops` works cleanly
            resp_ok = await client.post(
                "/api/workbench/apply",
                json={
                    "target": {"target_type": "vfx_kit", "source_id": "slash_short"},
                    "drop_frames": [4, 5],
                    "fps": 14,
                    "loop": True,
                },
            )
            assert resp_ok.status == 200
            data_ok = await resp_ok.json()
            assert data_ok["frame_count"] == 4 and data_ok["fps"] == 14 and data_ok["loop"] is True

            # Unknown op key fails loudly with HTTP 400 (instead of silent no-op)
            resp_bad = await client.post(
                "/api/workbench/apply",
                json={"target": {"target_type": "vfx_kit", "source_id": "slash_short"}, "bogus_op": 123},
            )
            assert resp_bad.status == 400

    asyncio.run(_run_http())

    # MCP shorthand forwarding puts top-level args into `ops`
    sent: list[dict] = []

    def _fake_http(path: str, method: str = "GET", body=None):
        sent.append({"path": path, "body": body})
        return {"applied": True}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)
    mcp_server._handle_tool_call(
        "refine_asset",
        {"target_type": "vfx_kit", "source_id": "slash_short", "drop_frames": [4, 5], "fps": 12, "alpha_erode": 1},
    )
    assert sent[0]["body"]["ops"] == {"drop_frames": [4, 5], "fps": 12, "alpha_erode": 1}


def test_pixel_art_retro_profile_and_directional_prompt_locks() -> None:
    prof = json.loads((STUDIO_ROOT / "profiles" / "pixel_art_retro.json").read_text(encoding="utf-8"))
    assert prof["quant"] == "nvfp4"
    assert prof["noLightning"] is True
    assert prof["width"] == 768 and prof["height"] == 768
    assert prof["pixelArtGrid"] == 64

    prompts, _ = directional_character.build_directional_turnaround_prompts(None, ["n", "s"])
    assert "NEVER inventing new armor colors" in prompts["n"]
    att_tpl = generate_directional_character._motion_template("humanoid", "attack")
    assert "without morphing weapons" in att_tpl
