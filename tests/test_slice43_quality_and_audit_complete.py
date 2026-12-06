"""Slice 43A & 43B regression tests for quality/QA fixes and Audit 18 + Pixilart UI parity."""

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

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = STUDIO_ROOT / "studio_runtime"
UI_DIR = STUDIO_ROOT / "studio_ui"
CSS_DIR = UI_DIR / "static" / "css"
JS_DIR = UI_DIR / "static" / "js"
PROFILES_DIR = STUDIO_ROOT / "profiles"

for p in (str(STUDIO_ROOT), str(RUNTIME_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from studio_runtime import (  # noqa: E402
    asset_qa,
    birefnet_cutout,
    character_identity,
    pack_spritesheet,
    pixel_editor,
    style_guide,
    ui_kit,
)
from studio_ui import server as ui_server  # noqa: E402


# ---------------------------------------------------------------------------
# Slice 43A: Pixel downsampling, palette lock, matte pockets, QA, style & poses
# ---------------------------------------------------------------------------

def test_downsample_pixel_art_native_preserves_detail_and_alpha() -> None:
    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rectangle((48, 36, 208, 220), fill=(224, 178, 148, 255))
    draw.rectangle((86, 90, 108, 112), fill=(25, 30, 42, 255))
    draw.rectangle((148, 90, 170, 112), fill=(25, 30, 42, 255))
    draw.rectangle((100, 152, 156, 166), fill=(150, 52, 60, 255))

    down = pixel_editor.downsample_pixel_art_native(im, 96, 96, pre_filter="auto")
    assert down.size == (96, 96)
    arr = np.asarray(down)
    left_eye_patch = arr[34:42, 32:41, :3].mean()
    bridge_patch = arr[34:42, 44:52, :3].mean()
    assert bridge_patch - left_eye_patch > 70.0


def test_quantize_oklab_kcentroid_locks_centroids_to_frame0() -> None:
    f0 = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    d0 = ImageDraw.Draw(f0)
    d0.rectangle((2, 2, 21, 21), fill=(210, 60, 40, 255))
    d0.rectangle((8, 8, 15, 15), fill=(40, 140, 220, 255))

    f1 = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(f1)
    d1.rectangle((2, 2, 21, 21), fill=(235, 95, 55, 255))
    d1.rectangle((8, 8, 15, 15), fill=(60, 160, 235, 255))

    palette, q_frames = pixel_editor.quantize_oklab_kcentroid(
        [f0, f1], n_colors=2, lock_to_first_frame=True
    )
    assert len(q_frames) == 2
    assert len(palette) <= 2
    arr1 = np.asarray(q_frames[1])
    fg_rgb = {tuple(map(int, px)) for px in arr1[arr1[:, :, 3] > 24][:, :3]}
    assert len(fg_rgb) <= 2
    assert (210, 60, 40) in fg_rgb or (40, 140, 220) in fg_rgb


def test_pack_animation_punches_interior_matte_pocket_and_locks_palette(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    bg = (27, 30, 36)
    for i in range(4):
        im = Image.new("RGB", (128, 128), bg)
        draw = ImageDraw.Draw(im)
        # Outer orange flame ring enclosing a large interior dark matte pocket
        draw.ellipse((20, 20, 108, 108), fill=(245, 135, 35))
        draw.ellipse((44, 44, 84, 84), fill=bg)
        im.save(frames_dir / f"frame_{i:02d}.png")

    alpha_mask = np.zeros((128, 128), dtype=np.uint8)
    alpha_mask[20:109, 20:109] = 255
    monkeypatch.setattr(
        pack_spritesheet,
        "predict_alpha_birefnet",
        lambda *a, **kw: Image.fromarray(alpha_mask, mode="L"),
    )

    out_dir = tmp_path / "out"
    pack_spritesheet.pack_animation(
        frames_dir=frames_dir,
        out_dir=out_dir,
        name="flame_ring",
        cell_size=64,
        pixel_art_grid=64,
        pixel_colors=8,
        cutout="birefnet",
        session=object(),
        lock_palette_to_frame0=True,
    )
    sheet = Image.open(out_dir / "flame_ring_sheet.png").convert("RGBA")
    first_cell = np.asarray(sheet.crop((0, 0, 64, 64)))
    assert first_cell[32, 32, 3] == 0
    assert first_cell[12, 32, 3] > 200 or first_cell[14, 32, 3] > 200


def test_birefnet_cutout_bottom_center_exempt_and_matte_pocket_punched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "sprite.png"
    dst = tmp_path / "cutout.png"
    bg = (27, 30, 36)
    im = Image.new("RGB", (160, 160), bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle((45, 30, 115, 159), fill=(220, 175, 60))
    draw.ellipse((62, 55, 98, 105), fill=bg)
    im.save(src)

    alpha_im = Image.new("L", (160, 160), 0)
    adraw = ImageDraw.Draw(alpha_im)
    adraw.rectangle((45, 30, 115, 159), fill=255)
    # Uncertain interior matte-pocket confidence (<= 215) rather than 255 solid dark armor
    adraw.ellipse((62, 55, 98, 105), fill=190)
    monkeypatch.setattr(
        birefnet_cutout,
        "predict_alpha_birefnet",
        lambda *a, **kw: alpha_im,
    )

    res = birefnet_cutout.export_clean_sprite(
        src_path=src,
        dst_path=dst,
        model_path=tmp_path / "dummy.onnx",
        export_size=128,
        pad_margin=10,
        pixel_art_grid=64,
        pixel_colors=16,
        session=object(),
        anchor="bottom-center",
    )
    assert "bottom" not in res["clipped_edges"]
    out_arr = np.asarray(Image.open(dst).convert("RGBA"))
    assert out_arr[out_arr.shape[0] // 2, out_arr.shape[1] // 2, 3] == 0


def test_asset_qa_bottom_center_exempt_ko_orientation_and_wan_identity_drift(tmp_path: Path) -> None:
    grounded = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(grounded).rectangle((40, 20, 88, 127), fill=(80, 160, 230, 255))
    qa_bottom = asset_qa.analyze_still_qa(grounded, pose_kind="idle_stance", anchor="bottom-center")
    assert "bottom" not in qa_bottom["qa_metrics"]["clipped_edges"]
    assert "clipped_edge" not in qa_bottom["qa_flags"]

    tall_ko = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(tall_ko).rectangle((50, 12, 78, 118), fill=(210, 80, 65, 255))
    qa_ko_bad = asset_qa.analyze_still_qa(tall_ko, pose_kind="ko_knockdown")
    assert "ko_not_horizontal" in qa_ko_bad["qa_flags"]
    assert qa_ko_bad["qa_grade"] != "pass"

    flat_ko = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(flat_ko).rectangle((10, 82, 118, 114), fill=(210, 80, 65, 255))
    qa_ko_ok = asset_qa.analyze_still_qa(flat_ko, pose_kind="ko_knockdown")
    assert "ko_not_horizontal" not in qa_ko_ok["qa_flags"]

    f0 = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(f0).rectangle((30, 10, 66, 86), fill=(220, 80, 60, 255))
    f1_morph = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(f1_morph).ellipse((8, 60, 88, 88), fill=(40, 210, 190, 255))

    sheet = Image.new("RGBA", (192, 96), (0, 0, 0, 0))
    sheet.paste(f0, (0, 0))
    sheet.paste(f1_morph, (96, 0))
    sheet_path = tmp_path / "drift_sheet.png"
    sheet.save(sheet_path)
    anim_meta = {
        "cell_width": 96,
        "cell_height": 96,
        "columns": 2,
        "frame_count": 2,
        "loop": False,
        "frames": [
            {"index": 0, "x": 0, "y": 0, "w": 96, "h": 96},
            {"index": 1, "x": 96, "y": 0, "w": 96, "h": 96},
        ],
    }

    qa_anim = asset_qa.analyze_animation_qa(sheet_path, anim_meta)
    assert "identity_drift" in qa_anim["qa_flags"]
    assert qa_anim["qa_metrics"]["min_identity_sim"] < 0.52
    assert "mean_identity_sim" in qa_anim["qa_metrics"]


def test_fighting_pose_prompts_unarmed_and_ko_horizontal() -> None:
    by_pose_raw, neg_raw = character_identity.build_identity_pose_prompts(
        identity={
            "name": "Jade Striker",
            "appearance_prompt": "silver-haired retired nurse in navy cardigan",
            "outfit_summary": "navy cardigan and apron",
            "equipment": "rolled umbrella",
        },
        poses=["punch_strike", "kick_strike", "guard_block", "ko_knockdown"],
    )
    neg = neg_raw.lower()
    for term in ("gun", "pistol", "handgun", "rifle", "firearm"):
        assert term in neg
    by_pose = {k: v.lower() for k, v in by_pose_raw.items()}
    assert "unarmed bare fist" in by_pose["punch_strike"]
    assert "gun" not in by_pose["punch_strike"]
    assert "lying flat horizontally" in by_pose["ko_knockdown"]
    assert "not standing upright" in by_pose["ko_knockdown"]


def test_category_aware_style_guide_backdrop_and_ui_presets(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "nanageddon" / "refs"
    proj_dir.mkdir(parents=True)
    ref_file = proj_dir / "char_sheet.png"
    Image.new("RGB", (64, 64), (80, 90, 100)).save(ref_file)

    proj = {
        "id": "nanageddon",
        "name": "Nanageddon",
        "perspective": "2d_side",
        "style_guide": {
            "enabled": True,
            "art_direction": "16-bit SNES arcade brawler sprite art with hero fighter proportions and thick dark pixel outline",
            "proportions": "muscular superhero 1:6 head-to-body ratio",
            "lighting": "dramatic rim light",
            "materials": "fabric",
            "reference_images": ["refs/char_sheet.png"],
        },
    }
    roots = {"projects_root": tmp_path / "projects"}

    backdrop_dir = style_guide.compile_style_directives(
        proj, asset_category="world_backdrop", roots=roots
    )
    assert backdrop_dir["reference_paths"] == []
    assert "fighter proportions" not in backdrop_dir["positive_prefix"].lower()
    assert "proportions:" not in backdrop_dir["positive_suffix"].lower()

    icon_dir = style_guide.compile_style_directives(
        proj, asset_category="ui_icon", roots=roots
    )
    assert "fighter proportions" not in icon_dir["positive_prefix"].lower()
    assert "human hand holding object" in icon_dir["negative_append"].lower()

    stage_prof = json.loads((PROFILES_DIR / "arcade_stage_backdrop.json").read_text(encoding="utf-8"))
    assert "35%" in stage_prof["stylePrefix"].lower()
    assert "lower 35%" in stage_prof["cameraLock"].lower()
    assert "coffee table" in stage_prof["negativePrompt"].lower()

    for pname in ("pixel_ui_icon.json", "custom_ui_icon.json", "dark_fantasy_ui_icon.json", "scifi_ui_icon.json"):
        pdata = json.loads((PROFILES_DIR / pname).read_text(encoding="utf-8"))
        assert pdata.get("assetCategory") == "ui_icon", f"{pname} missing assetCategory=ui_icon"

    presets = ui_kit.list_presets(PROFILES_DIR / "ui_presets")
    preset_ids = {p["id"] for p in presets}
    assert "retro_arcade_neon" in preset_ids
    assert "chunky_16bit_bevel" in preset_ids


@pytest.mark.asyncio
async def test_pose_guide_b64_accepted_by_character_kit_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs_root = tmp_path / "studio_jobs"
    src_job = jobs_root / "20261124_hero"
    src_job.mkdir(parents=True)
    src_img = src_job / "hero_s0_rgba_512.png"
    Image.new("RGBA", (64, 64), (200, 90, 60, 255)).save(src_img)

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", tmp_path / "projects")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", tmp_path / "characters")
    (tmp_path / "projects").mkdir()
    (tmp_path / "characters").mkdir()

    state = ui_server.StudioState()
    enqueued: list[Path] = []

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        enqueued.append(kwargs["manifest_path"])
        return {"queue_status": "queued", "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)

    buf = io.BytesIO()
    Image.new("RGBA", (64, 64), (56, 189, 248, 255)).save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        resp = await client.post("/api/run/character_kit", json={
            "sourceJobId": "20261124_hero",
            "sourceFile": src_img.name,
            "poses": ["punch_strike"],
            "tier": "low",
            "poseGuideB64": b64,
            "poseGuidePrompt": "lead fist extended horizontally toward right edge",
        })
        assert resp.status == 200
        data = await resp.json()
        job_dir = jobs_root / data["job_id"]
        assert (job_dir / "_pose_guide.png").exists()
        manifest = json.loads(enqueued[0].read_text(encoding="utf-8"))
        assert manifest["fusions"][0]["poseGuide"].endswith("_pose_guide.png")
        assert "lead fist extended" in manifest["fusions"][0]["prompt"]


# ---------------------------------------------------------------------------
# Slice 43B: Remaining Audit 18 Polish & Pixilart Canvas Parity
# ---------------------------------------------------------------------------

def test_slice43b_html_css_and_js_controls_present() -> None:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    css = (CSS_DIR / "components.css").read_text(encoding="utf-8")
    core_js = (JS_DIR / "app_core.js").read_text(encoding="utf-8")
    studios_js = (JS_DIR / "app_studios.js").read_text(encoding="utf-8")
    wb_js = (JS_DIR / "app_workbench.js").read_text(encoding="utf-8")
    pro_js = (JS_DIR / "app_pro_editors.js").read_text(encoding="utf-8")

    for asset in (
        "tokens.css?v=",
        "layout.css?v=",
        "components.css?v=",
        "app_core.js?v=",
        "app_studios.js?v=",
        "app_workbench.js?v=",
        "app_canvas_stages.js?v=",
        "app_pro_editors.js?v=",
    ):
        assert asset in html, f"Missing versioned asset query param: {asset}"

    required_ids = (
        "topbarShortcutsBtn",
        "shortcutsModal",
        "kitUseMannequinChk",
        "uikLiveBgCol",
        "uikLiveBorderCol",
        "uikLiveAccentCol",
        "uikShowNineSliceChk",
        "uikLiveResetBtn",
        "uikRestoreVerBtn",
        "dirWasdToggleBtn",
        "dirZoomSel",
        "dirBgSel",
        "wbPxBgColor",
        "wbPxSwapColorBtn",
        "wbPxRightEraseChk",
        "wbPxTileModeChk",
        "wbPxFlipHBtn",
        "wbPxFlipVBtn",
        "wbNewCanvasSizeSel",
        "wbNewBlankBtn",
        "wbSaveNewAssetBtn",
        "wbMaskEraseChk",
        "wbAnimPlayBtn",
        "epAddSwatchColor",
        "epAddSwatchBtn",
        "epShowSysLorasChk",
    )
    for dom_id in required_ids:
        assert f'id="{dom_id}"' in html, f"Missing Slice 43B element id: {dom_id}"

    assert '<textarea class="input" id="epStyleArtDir"' in html
    assert '<textarea class="input" id="epStyleNegatives"' in html
    assert 'data-wbtool="pixel_dither"' in html
    assert 'data-wbtool="pixel_marquee"' in html

    for cls in (".pix-tool-sep", ".uik-live-bar", ".uik-nineslice-on", ".kbd-sheet-grid"):
        assert cls in css

    assert "poseGuideB64" in core_js
    assert "uikRestoreVerBtn" in core_js
    assert "epShowSysLorasChk" in core_js
    assert "dirBgSel" in studios_js and "dirZoomSel" in studios_js
    assert "dirWasdToggleBtn" in pro_js
    assert "shortcutsModal" in pro_js
    assert "wbNewBlankBtn" in wb_js
    assert "wbSaveNewAssetBtn" in wb_js
    assert "wbPxSwapColorBtn" in wb_js
    assert "pixel_dither" in wb_js and "pixel_marquee" in wb_js
    assert "wbAnimPlayBtn" in wb_js
