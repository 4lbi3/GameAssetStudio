"""Slice 69 tests: External sprite-sheet ingest, continuity QA, layered review & frame upscale."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import asset_qa, export_formats, sprite_sheet_ingest  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def _isolate_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    jobs_root = tmp_path / "studio_jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "PACKS_ROOT", tmp_path / "packs")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", tmp_path / "projects")
    monkeypatch.setattr(ui_server, "STAGED_EDITS_ROOT", tmp_path / "_staged_edits")
    monkeypatch.setattr(ui_server, "OUTPUT_ROOT", tmp_path)
    return jobs_root


def _make_synthetic_sheet(
    *,
    cols: int = 3,
    rows: int = 2,
    cell_w: int = 128,
    cell_h: int = 128,
    frame_count: int = 6,
    duplicate_last: bool = False,
    sparse_flecks: bool = False,
    with_floor_shadow: bool = False,
) -> Image.Image:
    im = Image.new("RGBA", (cols * cell_w, rows * cell_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    for idx in range(frame_count):
        eff_idx = 0 if (duplicate_last and idx == frame_count - 1) else idx
        r, c = divmod(idx, cols)
        # Deliberately shift horizontal pose slightly so adaptive gutters earn their keep
        shift_x = 10 if (eff_idx % 2 == 1 and c < cols - 1) else 0
        cx = c * cell_w + cell_w // 2 + shift_x
        base_y = r * cell_h + cell_h - 16
        reach = 8 + eff_idx * 6
        # Torso & head
        draw.ellipse((cx - 14, base_y - 68, cx + 14, base_y - 40), fill=(215, 165, 130, 255), outline=(28, 22, 26, 255), width=2)
        draw.rectangle((cx - 16, base_y - 42, cx + 16, base_y - 16), fill=(118, 86, 68, 255), outline=(28, 22, 26, 255), width=2)
        # Two solid feet
        draw.rectangle((cx - 14, base_y - 16, cx - 4, base_y), fill=(72, 52, 42, 255))
        draw.rectangle((cx + 4, base_y - 16, cx + 14, base_y), fill=(72, 52, 42, 255))
        # Animated punch arm / fist extending across poses
        draw.rectangle((cx + 12, base_y - 38, cx + 12 + reach, base_y - 26), fill=(215, 165, 130, 255), outline=(28, 22, 26, 255), width=2)
        if sparse_flecks:
            for k in range(6):
                fx = c * cell_w + 18 + k * 14
                fy = r * cell_h + 24 + (k % 3) * 18
                draw.ellipse((fx, fy, fx + 4, fy + 4), fill=(120, 220, 210, 210))
        if with_floor_shadow:
            draw.ellipse((cx - 24, base_y - 4, cx + 24, base_y + 5), fill=(18, 16, 22, 110))
    return im


def _b64_png(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_slice69_adaptive_slicer_shadow_cleanup_and_sparse_qa(tmp_path: Path) -> None:
    # 1. Adaptive slicing + source_order + strip_floor_shadow
    sheet = _make_synthetic_sheet(with_floor_shadow=True)
    order = [1, 0, 2, 3, 4, 5]
    res = sprite_sheet_ingest.ingest_sprite_sheet_animation(
        tmp_path / "job_sh",
        sheet,
        anim_name="heavy_punch",
        cols=3,
        rows=2,
        frame_count=6,
        cleanup_preset="preserve_authored_alpha",
        strip_floor_shadow=True,
        adaptive_gutters=True,
        source_order=order,
        anchor_mode="rear-foot",
        frame_durations_ticks=[4, 4, 3, 6, 4, 5],
        phases=["Anticipation", "Anticipation", "Active", "Active", "Recovery", "Recovery"],
        loop=False,
        boxes=[{"frame_index": 3, "kind": "hitbox", "x": 0.45, "y": 0.35, "w": 0.35, "h": 0.25, "label": "fist"}],
    )
    assert res["frame_count"] == 6
    assert res["unique_frame_count"] == 6
    assert res["max_boundary_opaque_pixels"] == 0
    assert res["total_ticks"] == 26
    assert res["timeline_seeded"] is True
    aj = json.loads((tmp_path / "job_sh" / "heavy_punch_animation.json").read_text(encoding="utf-8"))
    assert aj["frames"][0]["sourceIndex"] == 1
    assert aj["sourceKind"] == "imported_sheet"

    # Strip_floor_shadow cleared the semi-transparent dark floor ellipse under feet
    import numpy as np

    f0 = Image.open(tmp_path / "job_sh" / "heavy_punch_frames" / "frame_000.png").convert("RGBA")
    f0_arr = np.asarray(f0, dtype=np.uint8)
    solid_ys = np.where(f0_arr[:, :, 3] > 160)[0]
    floor_y = int(solid_ys.max())
    below_feet = f0_arr[max(0, floor_y - 1) :, :, 3]
    assert int(((below_feet > 0) & (below_feet < 150)).sum()) == 0

    # Continuity QA passes cleanly on unique well-sliced non-loop attack
    qa_ok = asset_qa.analyze_animation_qa(tmp_path / "job_sh" / "heavy_punch_sheet.png", aj)
    assert qa_ok["qa_metrics"]["unique_frame_count"] == 6
    assert qa_ok["qa_metrics"]["duplicate_frame_count"] == 0
    assert "duplicate_frames" not in qa_ok["qa_flags"]

    # 2. Duplicate-frame detection & preserve_sparse_alpha mode
    dup_sheet = _make_synthetic_sheet(duplicate_last=True, sparse_flecks=True)
    res_dup = sprite_sheet_ingest.ingest_sprite_sheet_animation(
        tmp_path / "job_dup",
        dup_sheet,
        anim_name="vanish_test",
        cols=3,
        rows=2,
        preserve_sparse_alpha=True,
        loop=False,
    )
    aj_dup = json.loads((tmp_path / "job_dup" / "vanish_test_animation.json").read_text(encoding="utf-8"))
    qa_dup = asset_qa.analyze_animation_qa(tmp_path / "job_dup" / "vanish_test_sheet.png", aj_dup)
    assert "duplicate_frames" in qa_dup["qa_flags"]
    assert qa_dup["qa_metrics"]["duplicate_frame_count"] == 1
    assert "stray_alpha_islands" not in qa_dup["qa_flags"]


@pytest.mark.asyncio
async def test_slice69_http_ingest_export_review_and_upscale(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    jobs_root = _isolate_roots(monkeypatch, tmp_path)
    state = ui_server.StudioState()
    app = ui_server.build_app(state)

    sheet_b64 = _b64_png(_make_synthetic_sheet(cols=4, rows=1, cell_w=96, cell_h=96, frame_count=4))
    summon_b64 = _b64_png(_make_synthetic_sheet(cols=2, rows=1, cell_w=80, cell_h=80, frame_count=2, sparse_flecks=True))

    async with TestClient(TestServer(app)) as client:
        st = await (await client.get("/api/state")).json()
        assert st["server_version"] == "0.69.0"
        assert st["schema_version"] == 69
        for cap in (
            "external_sprite_sheet_ingest",
            "animation_continuity_qa",
            "animation_review_renderer",
            "animation_batch_frame_upscale",
        ):
            assert st["capabilities"][cap] is True

        # 1. Create project & ingest primary sprite sheet via HTTP
        rp = await client.post("/api/projects", json={"name": "Hybrid Fighter Test"})
        assert rp.status == 200
        pid = (await rp.json())["project"]["id"]

        r_imp = await client.post("/api/jobs/import_sprite_sheet", json={
            "imageB64": sheet_b64,
            "animName": "jab",
            "cols": 4,
            "rows": 1,
            "frameCount": 4,
            "projectId": pid,
            "cleanupPreset": "preserve_authored_alpha",
            "anchorMode": "rear-foot",
            "frameDurationsTicks": [3, 4, 3, 4],
            "phases": ["Anticipation", "Active", "Active", "Recovery"],
            "loop": False,
        })
        assert r_imp.status == 200
        d_imp = await r_imp.json()
        jid = d_imp["job_id"]
        assert d_imp["ok"] is True
        assert d_imp["frame_count"] == 4
        assert d_imp["unique_frame_count"] == 4
        assert d_imp["qa"]["qa_metrics"]["unique_frame_count"] == 4

        # Ingest summon layer to test layered review
        r_sum = await client.post("/api/jobs/import_sprite_sheet", json={
            "imageB64": summon_b64,
            "animName": "roach_bite",
            "cols": 2,
            "rows": 1,
            "preserveSparseAlpha": True,
            "projectId": pid,
        })
        assert r_sum.status == 200
        sum_jid = (await r_sum.json())["job_id"]

        # 2. Render layered animation review (contact + 2x face strip + MP4/GIF)
        r_rev = await client.post(f"/api/jobs/{jid}/animation_review", json={
            "animName": "jab",
            "layers": [{"jobId": sum_jid, "animName": "roach_bite", "startTick": 4, "offsetX": 140}],
            "includeFaceStrip": True,
            "includeVideo": True,
            "normalLoops": 1,
            "slowLoops": 1,
            "slowFactor": 4,
            "canvasWidth": 640,
            "canvasHeight": 480,
            "reviewSlug": "jab_layered",
        })
        assert r_rev.status == 200
        d_rev = await r_rev.json()
        assert d_rev["layer_count"] == 2
        assert d_rev["contact_png_b64"]
        assert (jobs_root / jid / d_rev["contact_file"]).is_file()
        assert (jobs_root / jid / d_rev["face_strip_file"]).is_file()
        assert (jobs_root / jid / d_rev["video_file"]).is_file()

        # Verify review assets are served cleanly via /assets/{job_id}/{filename}
        r_vid = await client.get(d_rev["video_url"])
        assert r_vid.status == 200

        # 3. Upscale all frames 2x via crisp_lanczos (offline, zero GPU)
        old_w = d_imp["cell_width"]
        r_up = await client.post(f"/api/jobs/{jid}/upscale_animation_frames", json={
            "animName": "jab",
            "scaleFactor": 2,
            "mode": "crisp_lanczos",
            "sharpen": 0.3,
        })
        assert r_up.status == 200
        d_up = await r_up.json()
        assert d_up["new_cell_size"][0] == old_w * 2
        assert (jobs_root / jid / "_originals" / "job_animation__anim_jab" / "jab_sheet.png").is_file()

        # AI upscale respects GPU busy guard (`409` when busy at waitForGpuS=0, `200` with simulateOffline=True)
        state.job["running"] = True
        state.job["job_id"] = "other_gpu_job"
        r_busy = await client.post(f"/api/jobs/{jid}/upscale_animation_frames", json={
            "animName": "jab",
            "scaleFactor": 2,
            "targetCellSize": 256,
            "mode": "ai_detail",
        })
        assert r_busy.status == 409
        state.job["running"] = False

        # 4. Native export_character_pack compatibility (Godot 4 SpriteFrames + pack ZIP)
        r_exp = await client.post("/api/export_character_pack", json={
            "characterName": "asmondoom_test",
            "sources": [{"jobId": jid, "assetIds": ["anim:jab"]}],
            "approvedOnly": False,
            "trimAtlas": True,
        })
        assert r_exp.status == 200
        d_exp = await r_exp.json()
        assert d_exp["animations_exported"] == 1
        assert "jab" in d_exp["clip_names"]


def test_slice69_mcp_tools_and_skill_parity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    assert {"import_sprite_sheet_animation", "render_animation_review", "upscale_animation_frames"}.issubset(tools)

    img_p = tmp_path / "mini_sheet.png"
    _make_synthetic_sheet(cols=2, rows=1, cell_w=64, cell_h=64, frame_count=2).save(img_p, "PNG")

    captured: list[tuple[str, str, dict | None]] = []

    def _fake_http(path: str, method: str = "GET", body: dict | None = None):
        captured.append((method, path, body))
        if path == "/api/state":
            return {"server_version": "0.69.0", "schema_version": 69, "capabilities": {}, "telemetry": {}, "comfy": {}, "job": {}, "queue": {}}
        if path == "/api/jobs/import_sprite_sheet":
            return {
                "ok": True,
                "job_id": "j_sheet",
                "anim_name": "jab",
                "sheet_file": "jab_sheet.png",
                "frames_dir": "jab_frames",
                "sheet_url": "/assets/j_sheet/jab_sheet.png",
            }
        if path.endswith("/animation_review"):
            return {
                "ok": True,
                "contact_file": "jab_review_contact.png",
                "contact_png_b64": base64.b64encode(b"PNGDATA").decode("ascii"),
                "contact_url": "/assets/j_sheet/jab_review_contact.png",
            }
        if path.endswith("/upscale_animation_frames"):
            return {"ok": True, "sheet_file": "jab_sheet.png", "sheet_url": "/assets/j_sheet/jab_sheet.png"}
        return {"ok": True, "job_id": "j_img", "file": "img.png"}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)

    st = mcp_server._handle_tool_call("get_studio_status", {})
    assert st["mcp_schema_version"] == 69

    r1 = mcp_server._handle_tool_call("import_sprite_sheet_animation", {
        "file_path": str(img_p),
        "anim_name": "jab",
        "cols": 2,
        "rows": 1,
        "cleanup_preset": "preserve_authored_alpha",
        "preserve_sparse_alpha": True,
    })
    assert r1["local_sheet_path"] == "output/studio_jobs/j_sheet/jab_sheet.png"
    assert captured[-1][2]["cleanupPreset"] == "preserve_authored_alpha"
    assert captured[-1][2]["preserveSparseAlpha"] is True

    r2 = mcp_server._handle_tool_call("render_animation_review", {"job_id": "j_sheet", "anim_name": "jab", "include_image": True})
    assert r2["_mcp_image_mime"] == "image/png"
    assert r2["local_contact_path"] == "output/studio_jobs/j_sheet/jab_review_contact.png"

    mcp_server._handle_tool_call("upscale_animation_frames", {"job_id": "j_sheet", "anim_name": "jab", "scale_factor": 2, "wait_for_gpu_s": 45})
    assert captured[-1][2]["waitForGpuS"] == 45.0

    mcp_server._handle_tool_call("import_image_asset", {"file_path": str(img_p), "cleanup_preset": "preserve_authored_alpha", "strip_floor_shadow": True})
    assert captured[-1][2]["cleanupPreset"] == "preserve_authored_alpha"
    assert captured[-1][2]["stripFloorShadow"] is True

    # 3-way SKILL.md + profiles_and_enums.md parity
    repo_skill = STUDIO_ROOT / "skills" / "game-asset-studio" / "SKILL.md"
    txt = repo_skill.read_text(encoding="utf-8")
    assert "External Sprite-Sheet Hybrid Pipeline (Slice 69)" in txt
    assert "import_sprite_sheet_animation" in txt
    assert "face_focus" in txt
    expected_sha = hashlib.sha256(repo_skill.read_bytes()).hexdigest()
    repo_ref = STUDIO_ROOT / "skills" / "game-asset-studio" / "references" / "profiles_and_enums.md"
    expected_ref_sha = hashlib.sha256(repo_ref.read_bytes()).hexdigest()
    if os.environ.get("STUDIO_CHECK_LOCAL_SKILL_MIRRORS") == "1":
        for mirror in (
            Path.home() / ".gemini" / "config" / "skills" / "game-asset-studio" / "SKILL.md",
            Path.home() / ".codex" / "skills" / "game-asset-studio" / "SKILL.md",
        ):
            if mirror.is_file():
                assert hashlib.sha256(mirror.read_bytes()).hexdigest() == expected_sha
        for mirror in (
            Path.home() / ".gemini" / "config" / "skills" / "game-asset-studio" / "references" / "profiles_and_enums.md",
            Path.home() / ".codex" / "skills" / "game-asset-studio" / "references" / "profiles_and_enums.md",
        ):
            if mirror.is_file():
                assert hashlib.sha256(mirror.read_bytes()).hexdigest() == expected_ref_sha


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_leaning_rider_frame(w: int = 256, h: int = 256) -> Image.Image:
    """Create a right-facing forward-leaning rider with a massive left-trailing cape."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Massive trailing cape/mount body on the left: x=24..165, y=80..225
    draw.polygon([(24, 210), (150, 95), (165, 225)], fill=(95, 45, 130, 255))
    # Forward torso leaning right: x=145..205, y=82..170
    draw.rectangle((145, 82, 205, 170), fill=(190, 120, 70, 255))
    # Distinct forward head on the upper-right: x=175..218, y=30..78 (center ~196, 54)
    draw.ellipse((175, 30, 218, 78), fill=(240, 210, 175, 255))
    # Detached floating sparkle/cape bit far upper-left so disconnected component test works
    draw.rectangle((28, 38, 42, 52), fill=(255, 220, 90, 255))
    return img


@pytest.mark.asyncio
async def test_slice69b_multisheet_framepaths_durations_and_face_focus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_roots(monkeypatch, tmp_path)

    # 1. Direct export_formats variable duration checks (Godot SpriteFrames + Aseprite JSON)
    anim_meta = {
        "sourceKind": "imported_sheet",
        "name": "stampede",
        "fps": 12.0,
        "tickRate": 60,
        "loop": False,
        "frames": [
            {"index": 0, "x": 0, "y": 0, "w": 64, "h": 64, "durationTicks": 30, "durationMs": 500},
            {"index": 1, "x": 64, "y": 0, "w": 64, "h": 64, "durationTicks": 18, "durationMs": 300},
            {"index": 2, "x": 128, "y": 0, "w": 64, "h": 64, "durationTicks": 36, "durationMs": 600},
        ],
    }
    tres, clip_name = export_formats.build_godot_spriteframes_tres(anim_meta, "stampede_sheet.png", "res://char")
    assert clip_name == "stampede"
    assert '"name": &"stampede"' in tres
    assert '"loop": false' in tres
    assert '"duration": 6.00,' in tres
    assert '"duration": 3.60,' in tres
    assert '"duration": 7.20,' in tres

    ase = export_formats.build_aseprite_json(anim_meta, (192, 64))
    durations_ms = [int(f["duration"]) for f in ase["frames"]]
    assert durations_ms == [500, 300, 600]

    # 2. Direct face_crop_box leaning/trailing-cape test
    rider_img = _make_leaning_rider_frame()
    arr = np.asarray(rider_img.convert("RGBA"))
    x0_auto, y0_auto, x1_auto, y1_auto = sprite_sheet_ingest._resolve_face_crop_box(
        arr, face_focus="auto", facing="right"
    )
    cx_auto = 0.5 * (x0_auto + x1_auto)
    assert cx_auto > 155, f"expected front-biased crop near head (~196), got [{x0_auto},{x1_auto}]"

    x0_front, y0_front, x1_front, y1_front = sprite_sheet_ingest._resolve_face_crop_box(
        arr, face_focus="front", facing="right"
    )
    assert 0.5 * (x0_front + x1_front) > 165

    x0_norm, y0_norm, x1_norm, y1_norm = sprite_sheet_ingest._resolve_face_crop_box(
        arr, face_focus=[0.75, 0.25, 0.25], facing="right"
    )
    assert abs((0.5 * (x0_norm + x1_norm)) - 192.0) <= 4.0
    assert abs((0.5 * (y0_norm + y1_norm)) - 64.0) <= 4.0

    # 3. Real HTTP multi-sheet + framesB64 ingest, face_focus review, and non-uniform .tres ZIP export
    state = ui_server.StudioState()
    app = ui_server.build_app(state)
    sheet_a = _make_synthetic_sheet(cols=2, rows=1, cell_w=64, cell_h=64, frame_count=2)
    sheet_b = _make_synthetic_sheet(cols=2, rows=1, cell_w=64, cell_h=64, frame_count=2, sparse_flecks=True)

    async with TestClient(TestServer(app)) as client:
        r_multi = await client.post("/api/jobs/import_sprite_sheet", json={
            "animName": "roach_stampede",
            "sheets": [
                {"imageB64": _img_to_b64(sheet_a), "cols": 2, "rows": 1, "frameCount": 2},
                {"imageB64": _img_to_b64(sheet_b), "cols": 2, "rows": 1, "frameCount": 2},
            ],
            "cleanupPreset": "preserve_authored_alpha",
            "frameDurationsTicks": [30, 18, 36, 12],
            "tickRate": 60,
            "fps": 12,
        })
        assert r_multi.status == 200
        d_multi = await r_multi.json()
        assert d_multi["frame_count"] == 4
        jid = d_multi["job_id"]

        r_rev = await client.post(f"/api/jobs/{jid}/animation_review", json={
            "animName": "roach_stampede",
            "includeFaceStrip": True,
            "faceFocus": "front",
            "facing": "right",
            "includeVideo": False,
            "includeImage": True,
        })
        assert r_rev.status == 200
        d_rev = await r_rev.json()
        assert d_rev["ok"] is True
        assert d_rev.get("face_strip_file")
        assert d_rev.get("contact_file")

        r_exp = await client.post("/api/export_character_pack", json={
            "characterName": "roach_test",
            "sources": [{"jobId": jid, "assetIds": ["anim:roach_stampede"]}],
            "approvedOnly": False,
            "trimAtlas": True,
        })
        assert r_exp.status == 200
        zip_files = list((tmp_path / "packs").rglob("*.zip"))
        assert len(zip_files) >= 1
        with zipfile.ZipFile(zip_files[0], "r") as zf:
            tres_names = [n for n in zf.namelist() if n.endswith(".tres")]
            assert len(tres_names) >= 1
            tres_text = zf.read(tres_names[0]).decode("utf-8")
            assert '"name": &"roach_stampede"' in tres_text
            # Verify non-uniform frame durations were baked into Godot SpriteFrames
            assert '"duration": 6.00,' in tres_text
            assert '"duration": 3.60,' in tres_text
            assert '"duration": 7.20,' in tres_text
            assert '"duration": 2.40,' in tres_text

        # Pre-sliced ordered framesB64 ingest
        f0 = _make_leaning_rider_frame(96, 96)
        f1 = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
        ImageDraw.Draw(f1).ellipse((40, 20, 76, 56), fill=(120, 200, 140, 255))
        r_frames = await client.post("/api/jobs/import_sprite_sheet", json={
            "animName": "custom_frames",
            "framesB64": [_img_to_b64(f0), _img_to_b64(f1)],
            "cleanupPreset": "preserve_authored_alpha",
            "frameDurationsTicks": [20, 40],
        })
        assert r_frames.status == 200
        d_frames = await r_frames.json()
        assert d_frames["frame_count"] == 2

    # 4. MCP handler wiring for sheets, frame_paths, and face_focus/facing
    s1_p = tmp_path / "mcp_s1.png"
    s2_p = tmp_path / "mcp_s2.png"
    f1_p = tmp_path / "mcp_f1.png"
    f2_p = tmp_path / "mcp_f2.png"
    sheet_a.save(s1_p, "PNG")
    sheet_b.save(s2_p, "PNG")
    _make_leaning_rider_frame(64, 64).save(f1_p, "PNG")
    _make_leaning_rider_frame(64, 64).save(f2_p, "PNG")

    mcp_calls: list[tuple[str, str, dict | None]] = []

    def _fake_mcp_http(path: str, method: str = "GET", body: dict | None = None):
        mcp_calls.append((method, path, body))
        if path == "/api/jobs/import_sprite_sheet":
            return {
                "ok": True,
                "job_id": "j_multi",
                "anim_name": body.get("animName", "clip") if body else "clip",
                "sheet_file": "clip_sheet.png",
                "frames_dir": "clip_frames",
                "sheet_url": "/assets/j_multi/clip_sheet.png",
            }
        if path.endswith("/animation_review"):
            return {"ok": True, "contact_file": "clip_review_contact.png", "contact_url": "/assets/j_multi/clip_review_contact.png"}
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_mcp_http)

    mcp_server._handle_tool_call("import_sprite_sheet_animation", {
        "anim_name": "multi_clip",
        "sheets": [
            {"file_path": str(s1_p), "cols": 2, "rows": 1, "frame_count": 2},
            {"file_path": str(s2_p), "cols": 2, "rows": 1, "frame_count": 2},
        ],
    })
    assert len(mcp_calls[-1][2]["sheets"]) == 2
    assert "imageB64" in mcp_calls[-1][2]["sheets"][0]

    mcp_server._handle_tool_call("import_sprite_sheet_animation", {
        "anim_name": "frames_clip",
        "frame_paths": [str(f1_p), str(f2_p)],
    })
    assert len(mcp_calls[-1][2]["framesB64"]) == 2

    mcp_server._handle_tool_call("render_animation_review", {
        "job_id": "j_multi",
        "anim_name": "multi_clip",
        "face_focus": "front",
        "facing": "left",
    })
    assert mcp_calls[-1][2]["faceFocus"] == "front"
    assert mcp_calls[-1][2]["facing"] == "left"


def test_slice69b_exact_tick_derived_godot_phase_durations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import re

    _isolate_roots(monkeypatch, tmp_path)

    # Match Roach Stampede phase ticks at 60 Hz:
    # startup: 10 x 3 = 30 ticks (0.500 s), active: 6 x 2 + 2 x 3 = 18 ticks (0.300 s),
    # recovery: 6 x 4 + 4 x 3 = 36 ticks (0.600 s); total = 84 ticks (1.400 s).
    startup_ticks = [3] * 10
    active_ticks = [2] * 6 + [3] * 2
    recovery_ticks = [4] * 6 + [3] * 4
    all_ticks = startup_ticks + active_ticks + recovery_ticks
    stale_ms = {2: 33, 3: 50, 4: 67}
    stale_rel_12 = {2: 0.396, 3: 0.6, 4: 0.804}

    for fps in (12.0, 20.0):
        anim_meta = {
            "sourceKind": "imported_sheet",
            "name": "roach_stampede",
            "fps": fps,
            "tickRate": 60,
            "loop": False,
            "frames": [
                {
                    "index": idx,
                    "x": idx * 64,
                    "y": 0,
                    "w": 64,
                    "h": 64,
                    "durationTicks": tk,
                    "durationMs": stale_ms[tk],
                    "duration": stale_rel_12[tk],
                }
                for idx, tk in enumerate(all_ticks)
            ],
        }
        tres, clip_name = export_formats.build_godot_spriteframes_tres(
            anim_meta, "roach_stampede_sheet.png", "res://char"
        )
        assert clip_name == "roach_stampede"
        parsed_durs = [float(m) for m in re.findall(r'"duration":\s*([0-9]+(?:\.[0-9]+)?),', tres)]
        assert len(parsed_durs) == len(all_ticks)
        secs = [d / fps for d in parsed_durs]
        startup_s = sum(secs[:10])
        active_s = sum(secs[10:18])
        recovery_s = sum(secs[18:28])
        total_s = sum(secs)
        assert abs(startup_s - 0.500) < 1e-5, f"fps={fps}: startup {startup_s}"
        assert abs(active_s - 0.300) < 1e-5, f"fps={fps}: active {active_s}"
        assert abs(recovery_s - 0.600) < 1e-5, f"fps={fps}: recovery {recovery_s}"
        assert abs(total_s - 1.400) < 1e-5, f"fps={fps}: total {total_s}"

    # Verify direct sprite_sheet_ingest saves exact tick-derived relative durations in _animation.json
    sheet = _make_synthetic_sheet(cols=3, rows=1, cell_w=64, cell_h=64, frame_count=3)
    out_job_dir = tmp_path / "studio_jobs" / "job_exact_ticks"
    out_job_dir.mkdir(parents=True, exist_ok=True)
    sprite_sheet_ingest.ingest_sprite_sheet_animation(
        job_dir=out_job_dir,
        raw_image=sheet,
        anim_name="exact_ticks",
        cols=3,
        rows=1,
        frame_count=3,
        cleanup_preset="preserve_authored_alpha",
        fps=12.0,
        tick_rate=60,
        frame_durations_ticks=[3, 2, 4],
    )
    saved_anim = json.loads((out_job_dir / "exact_ticks_animation.json").read_text(encoding="utf-8"))
    saved_rel = [fr["duration"] for fr in saved_anim["frames"]]
    assert saved_rel == [0.6, 0.4, 0.8], f"expected exact [0.6, 0.4, 0.8], got {saved_rel}"
