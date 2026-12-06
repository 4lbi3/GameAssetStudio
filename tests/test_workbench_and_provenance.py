"""Unit, exporter pivot, and live server approval-provenance security tests for Slice 8A."""
from __future__ import annotations

import http.cookiejar
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_runtime import export_formats, refinement, ui_kit, vfx_kit, world_kit  # noqa: E402

STUDIO_URL = os.environ.get("GAME_ASSET_STUDIO_URL", "http://127.0.0.1:8190").rstrip("/")


def _studio_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{STUDIO_URL}/api/queue", timeout=2.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "jobs_root": tmp_path / "jobs",
        "worlds_root": tmp_path / "worlds",
        "vfx_root": tmp_path / "vfx",
        "ui_kits_root": tmp_path / "ui_kits",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def test_refinement_pipeline_alpha_color_pixel_erase_and_center() -> None:
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Faint halo ring (alpha=40) around bright red circle
    d.ellipse((24, 24, 96, 96), fill=(220, 40, 40, 40))
    d.ellipse((32, 32, 88, 88), fill=(220, 40, 40, 255))

    orig_arr = np.asarray(im, dtype=np.uint8)
    orig_fg = int((orig_arr[:, :, 3] > 0).sum())

    # Erode + cutoff strips faint halo ring cleanly
    cleaned = refinement.apply_image_refinements(
        im,
        refinement.normalize_refinement_ops({"alpha_erode_px": 2, "alpha_threshold": 100, "defringe_strength": 0.8}),
    )
    c_arr = np.asarray(cleaned, dtype=np.uint8)
    assert int((c_arr[:, :, 3] > 0).sum()) < orig_fg
    assert not ((c_arr[:, :, 3] > 0) & (c_arr[:, :, 3] < 100)).any()

    # Hue shift (+120 turns red -> green) + pixel snap + palette cap
    recolored = refinement.apply_image_refinements(
        im,
        refinement.normalize_refinement_ops({
            "alpha_threshold": 120,
            "hue_shift": 120.0,
            "pixel_snap_grid": 32,
            "palette_colors": 8,
            "auto_center_trim": True,
            "erase_strokes": [{"x": 0.48, "y": 0.48, "r": 0.08}],
        }),
    )
    r_arr = np.asarray(recolored, dtype=np.uint8)
    # Center erase punched hole
    assert r_arr[64, 64, 3] == 0
    # Hard quantized alpha
    assert set(np.unique(r_arr[:, :, 3])).issubset({0, 255})
    # Hue shifted green > red on remaining opaque ring
    opaque = r_arr[r_arr[:, :, 3] == 255][:, :3]
    assert float(opaque[:, 1].mean()) > float(opaque[:, 0].mean()) + 60.0
    # Palette capped <= 8 distinct colors
    assert len(np.unique(opaque, axis=0)) <= 8


def test_refinement_apply_and_revert_across_all_five_target_types(tmp_path: Path) -> None:
    roots = _make_roots(tmp_path)

    # 1. job_still
    jdir = roots["jobs_root"] / "20990101_000002_wb_job"
    jdir.mkdir(parents=True, exist_ok=True)
    still_p = jdir / "hero_concept_nvfp4_s11_rgba_256.png"
    hero_im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    ImageDraw.Draw(hero_im).ellipse((48, 48, 208, 208), fill=(210, 70, 50, 255))
    hero_im.save(still_p, "PNG")
    orig_bytes = still_p.read_bytes()

    t_still = {"target_type": "job_still", "source_id": jdir.name, "item_id": "still:hero"}
    ap_still = refinement.apply_target(
        roots, t_still, {"hue_shift": 90.0, "pivot_x": 0.25, "pivot_y": 0.85}
    )
    assert ap_still["can_revert"] is True
    assert still_p.read_bytes() != orig_bytes
    assert refinement.get_job_item_pivot(jdir, "still:hero") == (0.25, 0.85)
    rev_still = refinement.revert_target(roots, t_still)
    assert rev_still["can_revert"] is False
    assert still_p.read_bytes() == orig_bytes
    assert refinement.get_job_item_pivot(jdir, "still:hero") == (None, None)

    # 2. job_animation (trim start + drop frame + FPS/loop update + revert)
    sh = Image.new("RGBA", (128 * 4, 128), (0, 0, 0, 0))
    frames_meta = []
    for i in range(4):
        fr = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(fr).ellipse((28, 28, 100, 100), fill=(60 + i * 40, 150, 210, 255))
        sh.paste(fr, (i * 128, 0))
        frames_meta.append({"index": i, "x": i * 128, "y": 0, "w": 128, "h": 128})
    sh.save(jdir / "hero_idle_sheet.png", "PNG")
    Image.new("RGB", (128, 128), (10, 10, 10)).save(jdir / "hero_idle_preview.gif", "GIF")
    (jdir / "hero_idle_animation.json").write_text(
        json.dumps({"name": "hero_idle", "cellWidth": 128, "cellHeight": 128, "fps": 12, "loop": True, "frames": frames_meta}),
        encoding="utf-8",
    )

    t_anim = {"target_type": "job_animation", "source_id": jdir.name, "item_id": "anim:hero_idle"}
    ap_anim = refinement.apply_target(
        roots, t_anim, {"trim_start": 1, "drop_frames": [2], "fps": 18, "loop": False, "pivot_x": 0.4, "pivot_y": 0.9}
    )
    assert ap_anim["frame_count"] == 2 and ap_anim["fps"] == 18 and ap_anim["loop"] is False
    with Image.open(jdir / "hero_idle_sheet.png") as mod_sh:
        assert mod_sh.size == (256, 128)
    rev_anim = refinement.revert_target(roots, t_anim)
    assert rev_anim["frame_count"] == 4 and rev_anim["fps"] == 12 and rev_anim["loop"] is True

    # 3. world_component (editing tile_primary rebuilds atlas_autotile.png + reverts cleanly)
    wk = world_kit.create_world_kit(roots["worlds_root"], name="WB World", kit_id="wb_world", tile_size=64, generate_gpu=False)
    assert wk["id"] == "wb_world"
    atlas_p = roots["worlds_root"] / "wb_world" / "assets" / "tiles" / "atlas_autotile.png"
    atlas_orig = atlas_p.read_bytes()
    t_world = {"target_type": "world_component", "source_id": "wb_world", "item_id": "tile_primary"}
    ap_world = refinement.apply_target(roots, t_world, {"hue_shift": 140.0, "contrast": 1.3})
    assert ap_world["can_revert"] is True
    assert atlas_p.read_bytes() != atlas_orig
    refinement.revert_target(roots, t_world)
    assert atlas_p.read_bytes() == atlas_orig

    # 4. vfx_kit (trim end + drop frame + color shift + revert)
    vk = vfx_kit.create_vfx_kit(roots["vfx_root"], name="WB VFX", kit_id="wb_vfx", frame_count=8, frame_size=128, fps=16, loop=False, generate_gpu=False)
    assert vk["frame_count"] == 8
    t_vfx = {"target_type": "vfx_kit", "source_id": "wb_vfx", "item_id": "wb_vfx"}
    ap_vfx = refinement.apply_target(roots, t_vfx, {"trim_end": 2, "drop_frames": [1], "fps": 24, "loop": True, "hue_shift": -90.0})
    assert ap_vfx["frame_count"] == 5 and ap_vfx["fps"] == 24 and ap_vfx["loop"] is True
    vk_after = vfx_kit.get_vfx_kit(roots["vfx_root"], "wb_vfx")
    assert vk_after is not None and len(vk_after["frame_files"]) == 5
    rev_vfx = refinement.revert_target(roots, t_vfx)
    assert rev_vfx["frame_count"] == 8 and rev_vfx["fps"] == 16 and rev_vfx["loop"] is False

    # 5. ui_component
    uk = ui_kit.create_ui_kit(
        roots["ui_kits_root"],
        presets_dir=STUDIO_ROOT / "profiles" / "ui_presets",
        name="WB UI",
        kit_id="wb_ui",
        generate_icons=False,
    )
    t_ui = {"target_type": "ui_component", "source_id": uk["id"], "item_id": "panel_window"}
    ap_ui = refinement.apply_target(roots, t_ui, {"hue_shift": 60.0, "defringe_strength": 0.5})
    assert ap_ui["can_revert"] is True
    rev_ui = refinement.revert_target(roots, t_ui)
    assert rev_ui["can_revert"] is False


def test_export_formats_custom_pivot_offset() -> None:
    tscn_custom = export_formats.build_godot_still_scene_tscn(
        "lantern", "sprites/lantern.png", "res://assets/wb", 100, width=200, pivot_x=0.25, pivot_y=0.85
    )
    assert "offset = Vector2(50, -35)" in tscn_custom

    tscn_default = export_formats.build_godot_still_scene_tscn(
        "lantern", "sprites/lantern.png", "res://assets/wb", 100
    )
    assert "offset = Vector2(0, -50)" in tscn_default


@pytest.mark.skipif(not _studio_reachable(), reason=f"Dashboard not reachable at {STUDIO_URL}")
def test_server_enforces_human_cookie_provenance_and_blocks_spoofing() -> None:
    # 1. /api/state exposes provenance policy metadata and NEVER leaks session secret
    state_obj = json.loads(urllib.request.urlopen(f"{STUDIO_URL}/api/state", timeout=5).read().decode("utf-8"))
    prov = state_obj.get("approval_provenance") or {}
    assert prov.get("mode") == "server_cookie_enforced"
    assert prov.get("cookie_httponly") is True
    assert prov.get("spoof_protected") is True
    assert "secret" not in json.dumps(prov).lower()

    jid = "20990101_000099_pytest_sec"
    jdir = STUDIO_ROOT / "output" / "studio_jobs" / jid
    jdir.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((24, 24, 104, 104), fill=(90, 200, 160, 255))
    im.save(jdir / "sec_hero_concept_nvfp4_s1_rgba_128.png", "PNG")

    uk = ui_kit.create_ui_kit(
        STUDIO_ROOT / "output" / "ui_kits",
        presets_dir=STUDIO_ROOT / "profiles" / "ui_presets",
        name="Pytest Sec UI",
        kit_id="pytest_sec_ui",
        generate_icons=False,
    )
    wk = world_kit.create_world_kit(STUDIO_ROOT / "output" / "world_kits", name="Pytest Sec World", kit_id="pytest_sec_world", generate_gpu=False)
    vk = vfx_kit.create_vfx_kit(STUDIO_ROOT / "output" / "vfx_kits", name="Pytest Sec VFX", kit_id="pytest_sec_vfx", generate_gpu=False)

    def _raw_post(path: str, payload: dict, *, headers: dict | None = None, opener=None) -> dict:
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(f"{STUDIO_URL}{path}", data=json.dumps(payload).encode("utf-8"), method="POST", headers=hdrs)
        fn = opener.open if opener else urllib.request.urlopen
        with fn(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # 2. Attempt updatedBy="user" spoof WITHOUT cookie across ALL 4 endpoints -> server forces "agent"
        r1 = _raw_post(f"/api/jobs/{jid}/review", {"assetIds": ["still:sec_hero"], "state": "approved", "updatedBy": "user"})
        assert r1["approval_source"] == "agent" and r1["human_session_verified"] is False
        assert r1["assets"][0]["approval_source"] == "agent" and r1["assets"][0]["review_updated_by"] == "agent_unverified"

        r2 = _raw_post(f"/api/ui_kits/{uk['id']}/review", {"componentIds": ["panel_window"], "state": "approved", "updatedBy": "human"})
        assert r2["approval_source"] == "agent" and r2["human_session_verified"] is False
        assert next(c for c in r2["ui_kit"]["components"] if c["id"] == "panel_window")["approval_source"] == "agent"

        r3 = _raw_post(f"/api/world_kits/{wk['id']}/review", {"componentIds": ["tile_primary"], "state": "approved", "updatedBy": "user"})
        assert r3["approval_source"] == "agent"
        assert next(c for c in r3["world_kit"]["components"] if c["id"] == "tile_primary")["approval_source"] == "agent"

        r4 = _raw_post(f"/api/vfx_kits/{vk['id']}/review", {"state": "approved", "updatedBy": "user"})
        assert r4["approval_source"] == "agent" and r4["vfx_kit"]["approval_source"] == "agent"

        # 3. Genuine GET / sets HttpOnly SameSite=Strict cookie; authenticated browser cookie yields "human"
        cj = http.cookiejar.CookieJar()
        human_opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
        with human_opener.open(f"{STUDIO_URL}/", timeout=5) as idx_resp:
            set_cookie_hdr = idx_resp.headers.get("Set-Cookie", "")
            assert "gas_human_session=" in set_cookie_hdr
            assert "HttpOnly" in set_cookie_hdr and "SameSite=Strict" in set_cookie_hdr

        h1 = _raw_post(f"/api/jobs/{jid}/review", {"assetIds": ["still:sec_hero"], "state": "approved"}, opener=human_opener)
        assert h1["approval_source"] == "human" and h1["assets"][0]["review_updated_by"] == "user"

        h2 = _raw_post(f"/api/ui_kits/{uk['id']}/review", {"componentIds": ["panel_window"], "state": "approved"}, opener=human_opener)
        assert h2["approval_source"] == "human"

        h3 = _raw_post(f"/api/world_kits/{wk['id']}/review", {"componentIds": ["tile_primary"], "state": "approved"}, opener=human_opener)
        assert h3["approval_source"] == "human"

        h4 = _raw_post(f"/api/vfx_kits/{vk['id']}/review", {"state": "approved"}, opener=human_opener)
        assert h4["approval_source"] == "human" and h4["vfx_kit"]["review_updated_by"] == "user"

        # 4. X-Studio-Actor: mcp_agent NEVER gets human approval even with valid cookie
        spoof_mcp = _raw_post(
            f"/api/vfx_kits/{vk['id']}/review",
            {"state": "approved", "updatedBy": "user"},
            headers={"X-Studio-Actor": "mcp_agent"},
            opener=human_opener,
        )
        assert spoof_mcp["approval_source"] == "agent"
        assert spoof_mcp["vfx_kit"]["review_updated_by"] == "mcp_agent"
    finally:
        shutil.rmtree(jdir, ignore_errors=True)
        shutil.rmtree(STUDIO_ROOT / "output" / "ui_kits" / uk["id"], ignore_errors=True)
        shutil.rmtree(STUDIO_ROOT / "output" / "world_kits" / wk["id"], ignore_errors=True)
        shutil.rmtree(STUDIO_ROOT / "output" / "vfx_kits" / vk["id"], ignore_errors=True)
