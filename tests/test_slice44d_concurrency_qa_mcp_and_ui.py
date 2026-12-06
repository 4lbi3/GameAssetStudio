"""Slice 44D tests: concurrency locks, queue/kit reconciliation, snapshots, LoRA, QA, Style Bible, MCP & UI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import threading
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "studio_runtime") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "studio_runtime"))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    asset_qa,
    directional_character,
    lora_trainer,
    project_snapshots,
    projects,
    refinement,
    resource_locks,
    style_guide,
    ui_kit,
    vfx_kit,
    world_kit,
)
from studio_ui import server as ui_server  # noqa: E402

UI_PRESETS_DIR = REPO_ROOT / "profiles" / "ui_presets"


def _make_roots(tmp_path: Path) -> dict[str, Path]:
    roots = {
        "jobs_root": tmp_path / "studio_jobs",
        "packs_root": tmp_path / "packs",
        "chars_root": tmp_path / "characters",
        "dir_kits_root": tmp_path / "directional_characters",
        "rigs_root": tmp_path / "animation_rigs",
        "mod_root": tmp_path / "modular_characters",
        "mod_chars_root": tmp_path / "modular_characters",
        "projects_root": tmp_path / "projects",
        "snapshots_root": tmp_path / "project_snapshots",
        "ui_kits_root": tmp_path / "ui_kits",
        "ui_layouts_root": tmp_path / "ui_layouts",
        "worlds_root": tmp_path / "world_kits",
        "vfx_root": tmp_path / "vfx_kits",
        "scenes_root": tmp_path / "scenes",
        "staged_root": tmp_path / "_staged_edits",
        "lora_datasets_root": tmp_path / "lora_datasets",
        "custom_ui_presets_dir": tmp_path / "ui_presets",
    }
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)
    return roots


def _make_sprite_png(path: Path, size: int = 128, color: tuple[int, int, int, int] = (210, 80, 60, 255)) -> None:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((24, 24, size - 24, size - 16), fill=color)
    d.ellipse((44, 10, size - 44, 52), fill=(80, 170, 230, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")


def test_resource_locks_serialize_concurrent_mutations() -> None:
    shared_path = {"count": 0}

    def _worker() -> None:
        for _ in range(250):
            with resource_locks.resource_lock("shared_counter"):
                cur = shared_path["count"]
                shared_path["count"] = cur + 1

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert shared_path["count"] == 1500


@pytest.mark.asyncio
async def test_queue_reconciliation_cancel_and_startup_orphan_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _make_roots(tmp_path)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", r["jobs_root"])
    monkeypatch.setattr(ui_server, "QUEUE_FILE", r["jobs_root"] / "_queue.json")
    monkeypatch.setattr(ui_server, "UI_KITS_ROOT", r["ui_kits_root"])
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", r["worlds_root"])
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", r["vfx_root"])
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", r["dir_kits_root"])

    # Create queued World Kit and VFX Kit (simulate GPU queued state without ComfyUI running)
    wk = world_kit.create_world_kit(
        r["worlds_root"], name="Queued Ruins", primary_terrain_prompt="stone", secondary_terrain_prompt="moss", generate_gpu=True
    )
    vk = vfx_kit.create_vfx_kit(
        r["vfx_root"], name="Queued Nova", effect_type="burst", generate_gpu=True
    )
    assert wk["status"] == "queued" and vk["status"] == "queued"

    # Orphan VFX kit with no queue entry must reconcile to interrupted on startup scan
    changed = ui_server._reconcile_orphan_kits_sync([
        {"job_id": "job_wk_q", "kind": "world_kit", "status": "queued", "extra_args": [wk["id"]]},
    ])
    assert "vfx_kit" in changed
    vk_after = vfx_kit.get_vfx_kit(r["vfx_root"], vk["id"])
    assert vk_after is not None and vk_after["status"] == "interrupted"
    wk_still = world_kit.get_world_kit(r["worlds_root"], wk["id"])
    assert wk_still is not None and wk_still["status"] == "queued"

    # Test DELETE /api/queue/{job_id} and POST /api/cancel {"cancelAll": True} reconcile queued kits
    dk_hero = r["jobs_root"] / "job_dk_src" / "hero_fast_nvfp4_s1_rgba_512.png"
    _make_sprite_png(dk_hero)
    uk = ui_kit.create_ui_kit(
        r["ui_kits_root"],
        presets_dir=UI_PRESETS_DIR,
        name="Queued HUD",
        description="clean dark hud",
        surface_texture_prompt="brushed dark iron texture",
        generate_icons=True,
    )
    assert uk["status"] == "queued"

    st = ui_server.StudioState()
    st.queue_paused = True
    st.queue_items = [
        {
            "job_id": "job_wk_q",
            "kind": "world_kit",
            "items_total": 1,
            "manifest_path": str(r["jobs_root"] / "job_wk_q" / "manifest.json"),
            "summary_path": str(r["jobs_root"] / "job_wk_q" / "summary.json"),
            "extra_args": [wk["id"]],
            "status": "queued",
            "created_at": 100.0,
        },
        {
            "job_id": "job_uk_q",
            "kind": "ui_kit",
            "items_total": 1,
            "manifest_path": str(r["jobs_root"] / "job_uk_q" / "manifest.json"),
            "summary_path": str(r["jobs_root"] / "job_uk_q" / "summary.json"),
            "extra_args": [uk["id"]],
            "status": "queued",
            "created_at": 101.0,
        },
    ]
    app = ui_server.build_app(st)
    async with TestClient(TestServer(app)) as cli:
        # Delete queued world kit job -> world kit transitions queued -> cancelled
        r_del = await cli.delete("/api/queue/job_wk_q")
        assert r_del.status == 200
        wk_done = world_kit.get_world_kit(r["worlds_root"], wk["id"])
        assert wk_done is not None and wk_done["status"] == "cancelled"
        assert all(c["status"] != "queued" for c in wk_done["components"])

        # Cancel all -> queued UI kit transitions queued -> cancelled
        r_can = await cli.post("/api/cancel", json={"cancelAll": True})
        assert r_can.status == 200
        uk_done = ui_kit.get_ui_kit(r["ui_kits_root"], uk["id"])
        assert uk_done is not None and uk_done["status"] == "cancelled"
        assert all(c["status"] != "queued" for c in uk_done["components"])

        # GPU busy guard rejects workbench GPU preview with HTTP 409 while job is running
        st.job["running"] = True
        st.job["job_id"] = "busy_job_44d"
        r_busy = await cli.post(
            "/api/workbench/inpaint/preview",
            json={
                "target": {"target_type": "job_still", "source_id": "job_dk_src", "item_id": "still:hero"},
                "prompt": "test",
                "simulateOffline": False,
            },
        )
        assert r_busy.status == 409
        st.job["running"] = False


def test_snapshot_preserves_originals_and_lora_flux_1_dev(tmp_path: Path) -> None:
    r = _make_roots(tmp_path)
    proj = projects.create_project(r["projects_root"], name="Snapshot Flux Project")
    jdir = r["jobs_root"] / "job_snap_44d"
    img_p = jdir / "paladin_fast_nvfp4_s1_rgba_512.png"
    _make_sprite_png(img_p, color=(190, 50, 50, 255))
    orig_bytes = img_p.read_bytes()
    projects.attach_job_to_project(r["projects_root"], proj["id"], "job_snap_44d")

    target = {"target_type": "job_still", "source_id": "job_snap_44d", "item_id": "still:paladin"}
    ref = refinement.apply_target(r, target, {"brightness": 1.4})
    assert ref["can_revert"] is True

    # Approve still so LoRA dataset picks it up
    (jdir / "review.json").write_text(
        json.dumps({"assets": {"still:paladin": {"state": "approved", "updated_by": "user"}}}),
        encoding="utf-8",
    )

    # Snapshot with include_assets=True must include _originals!
    snap = project_snapshots.create_project_snapshot(
        r, r["snapshots_root"], proj["id"], label="With Backups", include_assets=True
    )
    snap_id = snap["snapshot"]["snapshot_id"]
    snap_zip = r["snapshots_root"] / proj["id"] / snap_id / "backup.zip"
    with zipfile.ZipFile(snap_zip, "r") as zf:
        assert any("_originals/" in n for n in zf.namelist())

    # Wipe job directory completely, restore snapshot -> revert still recovers exact original bytes!
    import shutil
    shutil.rmtree(jdir)
    assert not img_p.exists()
    project_snapshots.restore_project_snapshot(r, r["snapshots_root"], proj["id"], snap_id)
    insp = refinement.inspect_target(r, target)
    assert insp["can_revert"] is True
    rev = refinement.revert_target(r, target)
    assert rev["reverted"] is True and img_p.read_bytes() == orig_bytes

    # LoRA dataset with flux_1_dev must emit arch: flux (not arch: sdxl)
    proj_fresh = projects.get_project(r["projects_root"], proj["id"])
    assert proj_fresh is not None
    lora_res = lora_trainer.prepare_project_lora_dataset(
        proj_fresh,
        r,
        r["lora_datasets_root"],
        trigger_token="sr44d_style",
        include_unapproved=True,
        base_model="flux_1_dev",
    )
    yaml_txt = (Path(lora_res["dataset_dir"]) / "train_config_aitoolkit.yaml").read_text(encoding="utf-8")
    assert "arch: flux\n" in yaml_txt and "arch: sdxl" not in yaml_txt


def test_job_qa_pixel_art_vlm_grade_and_style_bible_lora_per_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _make_roots(tmp_path)
    jdir = r["jobs_root"] / "job_qa_px"
    jdir.mkdir(parents=True)
    _make_sprite_png(jdir / "slime_pixel32_fast_nvfp4_s1_rgba_128.png", size=128)
    (jdir / "manifest.json").write_text(
        json.dumps({"defaults": {"pixelArtGrid": 32, "pixelColors": 24, "anchor": "bottom-center"}, "stills": []}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        asset_qa,
        "run_vlm_semantic_qa",
        lambda *_args, **_kwargs: {
            "available": True,
            "single_isolated_subject": False,
            "valid_anatomy": False,
            "matches_perspective": False,
            "zero_background_frame": True,
            "zero_collage_grid": True,
        },
    )
    qa_out = asset_qa.run_job_qa_sync(
        jdir,
        [{"id": "still:slime", "name": "slime", "kind": "still", "status": "ready", "file": "slime_pixel32_fast_nvfp4_s1_rgba_128.png"}],
        force=True,
        enable_vlm=True,
    )
    entry = qa_out["assets"]["still:slime"]
    assert entry["qa_metrics"]["pixel_qa"] is not None
    assert entry["qa_score"] < 55
    assert entry["qa_grade"] == "fail" and entry["technical_grade"] == "fail"
    assert "vlm_valid_anatomy" in entry["qa_flags"]

    # style_lora alias normalization
    norm = style_guide.normalize_style_guide({"style_lora": "hero_ink_v2.safetensors", "style_lora_strength": 0.88})
    assert norm["lora_name"] == "hero_ink_v2.safetensors" and norm["lora_strength"] == 0.88

    # Per-component review_state in analyze_project_consistency
    proj = projects.create_project(r["projects_root"], name="Consistency Test")
    wk = world_kit.create_world_kit(
        r["worlds_root"], name="Mix World", primary_terrain_prompt="stone", secondary_terrain_prompt="grass", generate_gpu=False
    )
    world_kit.update_world_kit_review(r["worlds_root"], wk["id"], component_ids=["tile_primary"], state="approved")
    world_kit.update_world_kit_review(r["worlds_root"], wk["id"], component_ids=["tile_secondary"], state="rejected")
    projects.attach_world_kit_to_project(r["projects_root"], proj["id"], wk["id"])
    proj = projects.get_project(r["projects_root"], proj["id"])

    cons_app = style_guide.analyze_project_consistency(proj, r, approved_only=True)
    app_ids = [a["asset_id"] for a in cons_app["assets"]]
    assert f"world:{wk['id']}:tile_primary" in app_ids
    assert f"world:{wk['id']}:tile_secondary" not in app_ids


def test_mcp_schema_and_dispatch_parity_slice44d(monkeypatch: pytest.MonkeyPatch) -> None:
    tools_by_name = {t["name"]: t["inputSchema"]["properties"] for t in mcp_server.TOOLS}
    assert {"target_engine", "include_unity"}.issubset(tools_by_name["export_pack"].keys())
    assert {"target_engine", "include_unity"}.issubset(tools_by_name["export_character_pack"].keys())
    assert "enable_vlm" in tools_by_name["run_asset_qa"]
    assert "canonical_scale" in tools_by_name["animate_sprite"]
    assert "feather_px" in tools_by_name["ai_outpaint_preview"]
    for k in ("outline_mode", "auto_center_trim", "pad_margin", "black_point", "white_point", "erase_strokes", "pixel_art_grid"):
        assert k in tools_by_name["refine_asset"]

    calls: list[tuple[str, str, dict | None]] = []

    def _fake_http(path: str, method: str = "GET", body: dict | None = None, **_kw):
        calls.append((method, path, body))
        return {"ok": True, "qa_summary": {}, "qa_assets": {}, "download_url": "/api/packs/x.zip"}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)

    mcp_server._handle_tool_call("export_pack", {"job_id": "j1", "target_engine": "unity"})
    assert calls[-1][1] == "/api/export_pack"
    assert calls[-1][2]["targetEngine"] == "unity" and calls[-1][2]["includeUnity"] is True and calls[-1][2]["includeGodot"] is False

    mcp_server._handle_tool_call("export_character_pack", {"character_name": "Hero", "sources": [{"job_id": "j1"}], "target_engine": "unity", "include_unity": True})
    assert calls[-1][1] == "/api/export_character_pack"
    assert calls[-1][2]["targetEngine"] == "unity" and calls[-1][2]["includeUnity"] is True

    mcp_server._handle_tool_call("run_asset_qa", {"job_id": "j1", "force": True, "enable_vlm": True})
    assert calls[-1][1] == "/api/jobs/j1/qa?force=1&enable_vlm=1"

    mcp_server._handle_tool_call("animate_sprite", {"source_job_id": "j1", "source_file": "a.png", "canonical_scale": True})
    assert calls[-1][1] == "/api/run/animate" and calls[-1][2]["canonicalScale"] is True

    mcp_server._handle_tool_call("ai_outpaint_preview", {"target_type": "job_still", "source_id": "j1", "item_id": "still:a", "feather_px": 10})
    assert calls[-1][1] == "/api/workbench/outpaint/preview" and calls[-1][2]["featherPx"] == 10


def test_frontend_slice44d_ui_css_js_contracts() -> None:
    tokens = (REPO_ROOT / "studio_ui" / "static" / "css" / "tokens.css").read_text(encoding="utf-8")
    layout = (REPO_ROOT / "studio_ui" / "static" / "css" / "layout.css").read_text(encoding="utf-8")
    comps = (REPO_ROOT / "studio_ui" / "static" / "css" / "components.css").read_text(encoding="utf-8")
    html = (REPO_ROOT / "studio_ui" / "index.html").read_text(encoding="utf-8")
    core_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_core.js").read_text(encoding="utf-8")
    wb_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_workbench.js").read_text(encoding="utf-8")
    st_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_studios.js").read_text(encoding="utf-8")
    pro_js = (REPO_ROOT / "studio_ui" / "static" / "js" / "app_pro_editors.js").read_text(encoding="utf-8")

    assert "overflow-x: clip;" in tokens and "overflow-x: clip;" in layout
    assert ".topbar {" in layout and "flex-wrap: wrap;" in layout.split(".topbar {")[1].split("}")[0]
    assert ".mod-slot-row" in comps and ".mod-slot-top" in comps and ":focus-visible" in comps
    assert "flex-shrink: 0" in comps.split(".mod-slot-row")[1].split("}")[0]
    assert 'min-width:0' in html.split('id="modAiPromptInput"')[1].split(">")[0]
    assert "No linked jobs in project" in core_js and "p.filename || p.name" in core_js and "p.size_kb" in core_js
    assert "_kitNormalizedReview" in wb_js and "_collectUnifiedKits({ ignoreFilter: true })" in wb_js and ".hub-cat-grid .cat-card.active" in wb_js
    assert 'class="mod-slot-row"' in st_js and 'vc.classList.add("rail-collapsed")' in st_js
    assert 'list.querySelector(".cmdk-item.active")?.scrollIntoView' in pro_js and "state.modularCharacters" in pro_js
