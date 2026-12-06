"""Live MCP stdio + HTTP API integration & negative-case tests (zero GPU required)."""
from __future__ import annotations

import asyncio
import http.cookiejar
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.request
import zipfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
JOBS_ROOT = STUDIO_ROOT / "output" / "studio_jobs"
PACKS_ROOT = STUDIO_ROOT / "output" / "packs"
CHARACTERS_ROOT = STUDIO_ROOT / "output" / "characters"
PROJECTS_ROOT = STUDIO_ROOT / "output" / "projects"
UI_KITS_ROOT = STUDIO_ROOT / "output" / "ui_kits"
WORLD_KITS_ROOT = STUDIO_ROOT / "output" / "world_kits"
VFX_KITS_ROOT = STUDIO_ROOT / "output" / "vfx_kits"
SCENES_ROOT = STUDIO_ROOT / "output" / "scenes"
STUDIO_URL = os.environ.get("GAME_ASSET_STUDIO_URL", "http://127.0.0.1:8190").rstrip("/")
MCP_SCRIPT = STUDIO_ROOT / "studio_mcp" / "server.py"

EXPECTED_TOOLS = {
    "get_studio_status",
    "list_profiles",
    "get_profile",
    "save_profile",
    "generate_stills",
    "import_image_asset",
    "list_jobs",
    "get_job_status",
    "wait_for_job",
    "get_job_contact_sheet",
    "set_review_status",
    "reroll_or_promote",
    "animate_sprite",
    "batch_animate_sprites",
    "export_pack",
    "generate_character_kit",
    "run_asset_qa",
    "save_character_identity",
    "list_character_identities",
    "get_character_identity",
    "recommend_asset_review",
    "export_character_pack",
    "manage_queue",
    "create_project",
    "list_projects",
    "get_project",
    "update_project",
    "link_job_to_project",
    "list_project_assets",
    "generate_ui_kit",
    "list_ui_kits",
    "get_ui_kit",
    "revise_ui_kit",
    "review_ui_kit_component",
    "export_ui_kit",
    "save_ui_preset",
    "delete_ui_preset",
    "suggest_ui_style",
    "suggest_world_kit",
    "generate_world_kit",
    "list_world_kits",
    "get_world_kit",
    "reroll_world_component",
    "review_world_kit",
    "export_world_kit",
    "suggest_vfx_kit",
    "generate_vfx_kit",
    "batch_generate_vfx_kits",
    "list_vfx_kits",
    "get_vfx_kit",
    "review_vfx_kit",
    "export_vfx_kit",
    "inspect_asset_workbench",
    "refine_asset",
    "revert_asset_refinement",
    "ai_inpaint_preview",
    "apply_ai_inpaint",
    "discard_ai_inpaint",
    "list_asset_versions",
    "undo_asset_edit",
    "redo_asset_edit",
    "restore_asset_version",
    "get_project_style_guide",
    "update_project_style_guide",
    "upload_project_style_reference",
    "pin_project_style_reference",
    "run_project_consistency_qa",
    "list_available_loras",
    "export_project_lora_dataset",
    "list_scenes",
    "create_scene",
    "get_scene",
    "export_scene_pack",
    "generate_directional_character",
    "batch_directional_characters",
    "list_directional_characters",
    "get_directional_character",
    "regenerate_direction",
    "review_directional_character",
    "export_directional_character",
    "clone_directional_character",
    "list_animation_rigs",
    "create_modular_character",
    "equip_modular_character",
    "render_modular_character_animations",
    "export_modular_character",
    "extract_asset_palette",
    "apply_pixel_art_edit",
    "ai_outpaint_preview",
    "ai_upscale_preview",
    "list_upscale_capabilities",
    "list_ui_layouts",
    "create_ui_layout",
    "get_ui_layout",
    "update_ui_layout",
    "delete_ui_layout",
    "export_ui_layout",
    "generate_material_maps",
    "get_material_maps",
    "preview_material_lighting",
    "export_material_bundle",
    "create_project_snapshot",
    "list_project_snapshots",
    "restore_project_snapshot",
    "delete_project_snapshot",
    "validate_export_pack",
    "run_deep_asset_qa",
    "generate_sfx",
    "batch_generate_sfx",
    "list_audio_kits",
    "get_audio_kit",
    "review_audio_kit",
    "export_audio_pack",
    "save_voice_identity",
    "lock_voice_anchor",
    "list_voice_identities",
    "generate_voice_line",
    "batch_generate_dialogue",
    "generate_music_track",
    "get_animation_timeline",
    "set_animation_timeline",
    "export_animation_timeline_pack",
    "update_scene",
    "import_sprite_sheet_animation",
    "render_animation_review",
    "upscale_animation_frames",
}


def _open_human_session() -> urllib.request.OpenerDirector:
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    with opener.open(f"{STUDIO_URL}/", timeout=5) as resp:
        assert resp.status == 200
    return opener


def _studio_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{STUDIO_URL}/api/queue", timeout=2.5) as resp:
            return resp.status == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _studio_reachable(),
    reason=f"GameAssetStudio dashboard not reachable at {STUDIO_URL}",
)


async def _run_with_mcp(coro_fn):
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SCRIPT)],
        env={**os.environ, "GAME_ASSET_STUDIO_URL": STUDIO_URL},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await coro_fn(session)


async def _call_tool(session: ClientSession, name: str, args: dict | None = None) -> tuple[bool, dict]:
    res = await session.call_tool(name, args or {})
    txt = "".join(c.text for c in res.content if getattr(c, "type", None) == "text")
    data = json.loads(txt) if txt.strip() else {}
    return bool(res.isError), data


def _create_synthetic_job(job_id: str) -> Path:
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Clean hero still (alpha=255 centered circle, orange)
    hero_path = job_dir / "test_hero_concept_nvfp4_s101_rgba_384.png"
    im1 = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    ImageDraw.Draw(im1).ellipse((76, 76, 308, 308), fill=(215, 95, 45, 255))
    im1.save(hero_path, "PNG")

    # Second still (to be rejected and filtered out on approved_only export)
    alt_path = job_dir / "test_reject_concept_nvfp4_s202_rgba_384.png"
    im2 = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    ImageDraw.Draw(im2).rectangle((80, 80, 304, 304), fill=(70, 140, 220, 255))
    im2.save(alt_path, "PNG")

    # Clean 4-frame animation sheet + preview gif + _animation.json
    cw, ch, cols = 256, 256, 4
    sheet = Image.new("RGBA", (cw * cols, ch), (0, 0, 0, 0))
    frames_meta = []
    gif_frames = []
    for i in range(4):
        fr = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        d = ImageDraw.Draw(fr)
        d.ellipse((68, 60, 188, 220), fill=(190, 80, 40, 255))
        # Multi-channel symmetric pulse wave [100, 190, 240, 190] so frame delta >= 2.0 and pingpong seam matches
        levels = (100, 190, 240, 190)
        glow = levels[i]
        d.ellipse((92, 96, 164, 176), fill=(glow, glow, 50, 255))
        sheet.paste(fr, (i * cw, 0))
        frames_meta.append({"index": i, "x": i * cw, "y": 0, "w": cw, "h": ch})
        gif_frames.append(fr.convert("RGB"))

    sheet.save(job_dir / "test_hero_idle_sheet.png", "PNG")
    gif_frames[0].save(
        job_dir / "test_hero_idle_preview.gif",
        save_all=True,
        append_images=gif_frames[1:],
        duration=85,
        loop=0,
    )
    anim_json = {
        "formatVersion": 1,
        "name": "test_hero_idle",
        "spriteSheet": "test_hero_idle_sheet.png",
        "cellWidth": cw,
        "cellHeight": ch,
        "columns": 4,
        "rows": 1,
        "frameCount": 4,
        "fps": 12,
        "loop": True,
        "pingpong": True,
        "anchor": "bottom-center",
        "frames": frames_meta,
    }
    (job_dir / "test_hero_idle_animation.json").write_text(json.dumps(anim_json, indent=2), encoding="utf-8")
    (job_dir / "manifest.json").write_text(
        json.dumps(
            {
                "defaults": {"profile": "hd2d_monster_sprite.json", "noLightning": True},
                "stills": [
                    {"name": "test_hero", "seed": 101, "prompt": "orange test creature"},
                    {"name": "test_reject", "seed": 202, "prompt": "blue test creature"},
                ],
                "animations": [{"name": "test_hero_idle", "seed": 303, "animMode": "i2v"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (job_dir / "batch_summary.json").write_text(
        json.dumps(
            {
                "stills_count": 2,
                "fusions_count": 0,
                "anims_count": 1,
                "wall_total_s": 0.1,
                "reroll_count": 0,
                "stills": [
                    {"name": "test_hero", "seed": 101, "quant": "nvfp4", "foreground_pct": 28.0, "clipped_edges": [], "edge_clipped": False},
                    {"name": "test_reject", "seed": 202, "quant": "nvfp4", "foreground_pct": 34.0, "clipped_edges": [], "edge_clipped": False},
                ],
                "animations": [
                    {"name": "test_hero_idle", "seed": 303, "anim_mode": "i2v"},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return job_dir


def test_mcp_tool_registry_and_metadata_tools() -> None:
    async def scenario(session: ClientSession):
        listed = await session.list_tools()
        names = {t.name for t in listed.tools}
        assert names == EXPECTED_TOOLS

        err, st = await _call_tool(session, "get_studio_status")
        assert not err and st["profiles_count"] >= 6

        err, profs = await _call_tool(session, "list_profiles")
        assert not err and any(p["file"] == "hd2d_monster_sprite.json" for p in profs["profiles"])

        err, prof = await _call_tool(session, "get_profile", {"filename": "hd2d_monster_sprite.json"})
        assert not err and prof["file"] == "hd2d_monster_sprite.json"

        err, jobs = await _call_tool(session, "list_jobs", {"limit": 5})
        assert not err and "jobs" in jobs

    asyncio.run(_run_with_mcp(scenario))


def test_mcp_qa_review_and_approved_only_export_roundtrip() -> None:
    fixture_id = "20990101_000001_pytest_qual_fixture"
    fixture_dir = _create_synthetic_job(fixture_id)
    created_pack_dir: Path | None = None
    created_pack_zip: Path | None = None

    async def scenario(session: ClientSession):
        nonlocal created_pack_dir, created_pack_zip

        # 1. Attempting approved_only export before approving anything must error cleanly
        err_empty, _ = await _call_tool(session, "export_pack", {"job_id": fixture_id, "approved_only": True})
        assert err_empty

        # 2. Deterministic QA via MCP
        err_qa, qa_res = await _call_tool(session, "run_asset_qa", {"job_id": fixture_id, "force": True})
        assert not err_qa
        assert qa_res["qa_summary"]["total_checked"] == 3
        assert qa_res["qa_assets"]["still:test_hero"]["qa_grade"] == "pass"
        assert qa_res["qa_assets"]["anim:test_hero_idle"]["qa_grade"] == "pass"
        assert (fixture_dir / "qa_report.json").is_file()

        # 3. Review workflow: approve 1 still + 1 anim, reject the other still
        err_rv1, rv1 = await _call_tool(
            session,
            "set_review_status",
            {"job_id": fixture_id, "asset_ids": ["still:test_hero", "anim:test_hero_idle"], "state": "approved", "note": "QA verified"},
        )
        assert not err_rv1 and rv1["review_counts"]["approved"] == 2

        err_rv2, rv2 = await _call_tool(
            session,
            "set_review_status",
            {"job_id": fixture_id, "asset_ids": ["still:test_reject"], "state": "rejected", "note": "Hold out"},
        )
        assert not err_rv2
        assert rv2["review_counts"] == {"approved": 2, "rejected": 1, "pending": 0}

        # 4. get_job_status reflects review counts
        err_gs, gs = await _call_tool(session, "get_job_status", {"job_id": fixture_id})
        assert not err_gs and gs["job_details"]["review_counts"] == {"approved": 2, "rejected": 1, "pending": 0}

        # 5. export_pack approved_only includes only approved still + animation + Godot 4 + Aseprite
        err_exp, exp = await _call_tool(
            session,
            "export_pack",
            {
                "job_id": fixture_id,
                "approved_only": True,
                "pack_name": "pytest_qual_pack",
                "include_godot": True,
                "include_aseprite": True,
                "godot_res_root": "res://assets/pytest_qual",
            },
        )
        assert not err_exp, exp
        pack_id = exp["pack_id"]
        created_pack_dir = PACKS_ROOT / pack_id
        created_pack_zip = PACKS_ROOT / f"{pack_id}.zip"
        assert created_pack_zip.is_file()
        assert exp["sprites_exported"] == 1
        assert exp["animations_exported"] == 1

        with zipfile.ZipFile(created_pack_zip, "r") as zf:
            names = set(zf.namelist())
        assert "sprites/test_hero.png" in names
        assert "sprites/test_reject.png" not in names
        assert "animations/test_hero_idle_sheet.png" in names
        assert "animations/test_hero_idle_aseprite.json" in names
        assert "godot/animations/test_hero_idle_frames.tres" in names
        assert "godot/scenes/test_hero_idle.tscn" in names
        assert "godot/scenes/test_hero.tscn" in names
        assert "godot/README_GODOT.md" in names

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(fixture_dir, ignore_errors=True)
        if created_pack_dir and created_pack_dir.exists():
            shutil.rmtree(created_pack_dir, ignore_errors=True)
        if created_pack_zip and created_pack_zip.exists():
            created_pack_zip.unlink(missing_ok=True)


def test_mcp_negative_inputs_and_queue_pause_remove_cancel() -> None:
    created_dummy_dirs: list[Path] = []

    async def scenario(session: ClientSession):
        # Negative validation checks
        cases = [
            ("get_profile", {"filename": "../escape.json"}),
            ("get_profile", {"filename": "does_not_exist_xyz.json"}),
            ("run_asset_qa", {"job_id": "nonexistent_job_xyz"}),
            ("generate_stills", {"prompts": "   "}),
            ("generate_stills", {"prompts": "\n".join(f"m_{i}: test creature {i}" for i in range(25))}),
            ("animate_sprite", {"source_job_id": "nonexistent_job_xyz", "source_file": "missing.png"}),
            ("generate_character_kit", {"source_job_id": "nonexistent_job_xyz", "source_file": "missing.png"}),
            ("set_review_status", {"job_id": "nonexistent_job_xyz", "asset_ids": ["still:x"], "state": "approved"}),
        ]
        for tool_name, tool_args in cases:
            is_err, payload = await _call_tool(session, tool_name, tool_args)
            assert is_err, f"Expected error for {tool_name}({tool_args}), got {payload}"
            assert "HTTP 500" not in str(payload.get("error", "")), f"Unexpected 500 for {tool_name}: {payload}"

        # Pause queue, enqueue 2 dummy 1-item jobs without running GPU, remove one, cancel other, resume
        err_p, qp = await _call_tool(session, "manage_queue", {"action": "pause"})
        assert not err_p and qp["paused"] is True

        try:
            e1, r1 = await _call_tool(session, "generate_stills", {"prompts": "dummy_a: test creature a", "job_name": "pytest_q_a"})
            e2, r2 = await _call_tool(session, "generate_stills", {"prompts": "dummy_b: test creature b", "job_name": "pytest_q_b"})
            assert not e1 and not e2
            j1, j2 = r1["job_id"], r2["job_id"]
            created_dummy_dirs.extend([JOBS_ROOT / j1, JOBS_ROOT / j2])

            err_s, qs = await _call_tool(session, "manage_queue", {"action": "status"})
            assert not err_s and qs["queued_count"] >= 2

            err_rm, qrm = await _call_tool(session, "manage_queue", {"action": "remove_queued", "job_id": j1})
            assert not err_rm and qrm["removed"] == j1

            err_c, qc = await _call_tool(session, "manage_queue", {"action": "cancel_active", "cancel_all": True})
            assert not err_c
            item_j2 = next((it for it in qc["queue"]["items"] if it["job_id"] == j2), None)
            assert item_j2 is not None and item_j2["status"] == "cancelled"
        finally:
            await _call_tool(session, "manage_queue", {"action": "resume"})

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        for d in created_dummy_dirs:
            shutil.rmtree(d, ignore_errors=True)


def test_http_malformed_json_returns_400_not_500() -> None:
    cases = (
        ("POST", "/api/run/stills"),
        ("POST", "/api/run/animate"),
        ("POST", "/api/run/rerun"),
        ("POST", "/api/run/character_kit"),
        ("POST", "/api/export_pack"),
        ("POST", "/api/export_character_pack"),
        ("POST", "/api/characters"),
        ("POST", "/api/profiles"),
        ("POST", "/api/projects"),
        ("PATCH", "/api/projects/nonexistent_proj_xyz"),
        ("POST", "/api/projects/nonexistent_proj_xyz/jobs"),
        ("POST", "/api/projects/nonexistent_proj_xyz/references"),
        ("POST", "/api/ui_kits/presets"),
        ("POST", "/api/ui_kits/suggest_style"),
        ("POST", "/api/ui_kits/generate"),
        ("POST", "/api/ui_kits/nonexistent_kit_xyz/revise"),
        ("POST", "/api/ui_kits/nonexistent_kit_xyz/review"),
        ("POST", "/api/ui_kits/nonexistent_kit_xyz/recommend"),
        ("POST", "/api/ui_kits/nonexistent_kit_xyz/export"),
        ("POST", "/api/jobs/nonexistent_job_xyz/review"),
        ("POST", "/api/jobs/nonexistent_job_xyz/recommend"),
    )
    for method, endpoint in cases:
        for payload in (b"{not-valid-json", b"[]"):
            req = urllib.request.Request(
                f"{STUDIO_URL}{endpoint}",
                data=payload,
                method=method,
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 400, f"Expected HTTP 400 on {method} {endpoint} ({payload!r}), got {exc_info.value.code}"


def test_mcp_identity_recommendation_and_combined_character_pack() -> None:
    jid_a = "20990101_000010_pytest_char_a"
    jid_b = "20990101_000011_pytest_char_b"
    dir_a = _create_synthetic_job(jid_a)
    dir_b = _create_synthetic_job(jid_b)
    # Rename second animation in dir_b to test_hero_attack so combined SpriteFrames has both idle and attack
    shutil.move(str(dir_b / "test_hero_idle_sheet.png"), str(dir_b / "test_hero_attack_sheet.png"))
    shutil.move(str(dir_b / "test_hero_idle_preview.gif"), str(dir_b / "test_hero_attack_preview.gif"))
    aj_b = json.loads((dir_b / "test_hero_idle_animation.json").read_text(encoding="utf-8"))
    aj_b["name"] = "test_hero_attack"
    aj_b["spriteSheet"] = "test_hero_attack_sheet.png"
    aj_b["loop"] = False
    (dir_b / "test_hero_idle_animation.json").unlink()
    (dir_b / "test_hero_attack_animation.json").write_text(json.dumps(aj_b, indent=2), encoding="utf-8")

    char_id = "pytest_char_unit"
    created_pack_dir: Path | None = None
    created_pack_zip: Path | None = None

    async def scenario(session: ClientSession):
        nonlocal created_pack_dir, created_pack_zip

        # 1. Save, list, get character identity via MCP
        e_save, saved = await _call_tool(
            session,
            "save_character_identity",
            {
                "character_id": char_id,
                "display_name": "Pytest Knight",
                "hero_job_id": jid_a,
                "hero_file": "test_hero_concept_nvfp4_s101_rgba_384.png",
                "species_archetype": "bipedal knight",
                "anatomy_traits": ["single horn"],
                "equipment": ["amber spear", "bark shield"],
            },
        )
        assert not e_save and saved["character"]["character_id"] == char_id

        e_list, clist = await _call_tool(session, "list_character_identities")
        assert not e_list and any(c["character_id"] == char_id for c in clist["characters"])

        e_get, cget = await _call_tool(session, "get_character_identity", {"character_id": char_id})
        assert not e_get and cget["character"]["equipment"] == ["amber spear", "bark shield"]

        # 2. Agent recommendation MUST NOT overwrite human review_state
        e_rec, rres = await _call_tool(
            session,
            "recommend_asset_review",
            {"job_id": jid_a, "asset_ids": ["still:test_hero"], "state": "approve", "note": "QA looks solid"},
        )
        assert not e_rec
        a_hero = next(a for a in rres["assets"] if a["id"] == "still:test_hero")
        assert a_hero["review_state"] == "pending"
        assert a_hero["agent_recommendation"]["state"] == "approve"

        # Verify approved_only export rejects before human actually approves
        e_block, _ = await _call_tool(
            session,
            "export_character_pack",
            {
                "character_name": char_id,
                "character_id": char_id,
                "sources": [{"job_id": jid_a}],
                "approved_only": True,
            },
        )
        assert e_block

        # 3. Human approves still + idle in job A, and attack in job B; keeps test_reject pending
        e_h1, hr1 = await _call_tool(
            session,
            "set_review_status",
            {"job_id": jid_a, "asset_ids": ["still:test_hero", "anim:test_hero_idle"], "state": "approved"},
        )
        assert not e_h1
        a_hero_post = next(a for a in hr1["assets"] if a["id"] == "still:test_hero")
        assert a_hero_post["review_state"] == "approved"
        assert a_hero_post["agent_recommendation"]["state"] == "approve"

        e_h2, _ = await _call_tool(
            session,
            "set_review_status",
            {"job_id": jid_b, "asset_ids": ["anim:test_hero_attack"], "state": "approved"},
        )
        assert not e_h2

        # 4. Combined multi-job export produces ONE SpriteFrames .tres with both idle & attack
        e_exp, exp = await _call_tool(
            session,
            "export_character_pack",
            {
                "character_name": char_id,
                "character_id": char_id,
                "sources": [{"job_id": jid_a}, {"job_id": jid_b}],
                "approved_only": True,
                "include_godot": True,
                "include_aseprite": True,
                "godot_res_root": "res://assets/pytest_char_pack",
            },
        )
        assert not e_exp, exp
        created_pack_dir = PACKS_ROOT / exp["pack_id"]
        created_pack_zip = PACKS_ROOT / f"{exp['pack_id']}.zip"
        assert created_pack_zip.is_file()
        assert exp["sprites_exported"] == 1
        assert exp["animations_exported"] == 2
        assert set(exp["clip_names"]) == {"idle", "attack"}

        with zipfile.ZipFile(created_pack_zip, "r") as zf:
            names = set(zf.namelist())
            tres_text = zf.read(exp["combined_spriteframes"]).decode("utf-8")
        assert "character_identity.json" in names
        assert "sprites/test_hero.png" in names
        assert "sprites/test_reject.png" not in names
        assert '"name": &"idle",' in tres_text
        assert '"name": &"attack",' in tres_text

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(dir_a, ignore_errors=True)
        shutil.rmtree(dir_b, ignore_errors=True)
        shutil.rmtree(CHARACTERS_ROOT / char_id, ignore_errors=True)
        if created_pack_dir and created_pack_dir.exists():
            shutil.rmtree(created_pack_dir, ignore_errors=True)
        if created_pack_zip and created_pack_zip.exists():
            created_pack_zip.unlink(missing_ok=True)


def test_mcp_and_api_project_workspaces_lifecycle() -> None:
    jid = "20990101_000020_pytest_proj_assets"
    jdir = _create_synthetic_job(jid)
    pid = "pytest_ws_rpg"
    cid = "pytest_ws_char"
    queued_jid: str | None = None

    async def scenario(session: ClientSession):
        nonlocal queued_jid

        e_c, c_res = await _call_tool(
            session,
            "create_project",
            {
                "name": "Pytest Workspace RPG",
                "project_id": pid,
                "description": "Integration test project",
                "default_profile": "hd2d_monster_sprite.json",
                "target_engine": "godot4",
                "perspective": "2d_side",
                "default_resolution": 384,
                "palette": ["#2E4057", "#E07A5F"],
                "tags": ["rpg", "pytest"],
            },
        )
        assert not e_c and c_res["project"]["id"] == pid

        e_l, l_res = await _call_tool(session, "list_projects")
        assert not e_l and any(p["id"] == pid for p in l_res["projects"])

        e_u, u_res = await _call_tool(
            session,
            "update_project",
            {"project_id": pid, "target_engine": "unity", "default_resolution": 512},
        )
        assert not e_u and u_res["project"]["target_engine"] == "unity"
        assert u_res["project"]["default_resolution"] == 512

        # Attach & detach & re-attach job
        e_att, att = await _call_tool(session, "link_job_to_project", {"project_id": pid, "job_id": jid, "action": "attach"})
        assert not e_att and jid in att["project"]["linked_jobs"]

        # Review 1 asset via MCP (approval_source -> agent) and 1 via HTTP updatedBy="user" (approval_source -> human)
        e_mcp_rev, _ = await _call_tool(
            session,
            "set_review_status",
            {"job_id": jid, "asset_ids": ["still:test_hero"], "state": "approved"},
        )
        assert not e_mcp_rev

        req_h = urllib.request.Request(
            f"{STUDIO_URL}/api/jobs/{jid}/review",
            data=json.dumps({"assetIds": ["anim:test_hero_idle"], "state": "approved", "updatedBy": "user"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with _open_human_session().open(req_h, timeout=5) as resp:
            assert resp.status == 200

        # save_character_identity with project_id links character
        e_char, _ = await _call_tool(
            session,
            "save_character_identity",
            {
                "character_id": cid,
                "hero_job_id": jid,
                "hero_file": "test_hero_concept_nvfp4_s101_rgba_384.png",
                "project_id": pid,
            },
        )
        assert not e_char

        # Unknown project_id must fail fast without queueing
        e_bad_proj, _ = await _call_tool(
            session,
            "generate_stills",
            {"prompts": "x: test creature", "project_id": "missing_proj_xyz"},
        )
        assert e_bad_proj

        # Pause queue, enqueue 1 job with project_id -> verify auto-linked -> remove cleanly
        await _call_tool(session, "manage_queue", {"action": "pause"})
        try:
            e_gs, gs = await _call_tool(
                session,
                "generate_stills",
                {"prompts": "ws_probe: test creature", "job_name": "pytest_ws_probe", "project_id": pid},
            )
            assert not e_gs and gs["project_id"] == pid
            queued_jid = gs["job_id"]

            e_get, get_res = await _call_tool(session, "get_project", {"project_id": pid})
            assert not e_get
            assert queued_jid in get_res["project"]["linked_jobs"]
            assert cid in get_res["project"]["linked_characters"]

            await _call_tool(session, "manage_queue", {"action": "remove_queued", "job_id": queued_jid})
            await _call_tool(session, "link_job_to_project", {"project_id": pid, "job_id": queued_jid, "action": "detach"})
        finally:
            await _call_tool(session, "manage_queue", {"action": "resume"})

        # Check list_project_assets filters & approval_source provenance
        e_pa, pa = await _call_tool(session, "list_project_assets", {"project_id": pid, "review_state": "approved"})
        assert not e_pa and pa["filtered_count"] == 2
        by_id = {a["id"]: a for a in pa["assets"]}
        assert by_id["still:test_hero"]["approval_source"] == "agent"
        assert by_id["anim:test_hero_idle"]["approval_source"] == "human"

        e_ps, ps = await _call_tool(session, "list_project_assets", {"project_id": pid, "search": "test_reject"})
        assert not e_ps and len(ps["assets"]) == 1 and ps["assets"][0]["id"] == "still:test_reject"

        # Add & remove project reference via HTTP API
        req_ref = urllib.request.Request(
            f"{STUDIO_URL}/api/projects/{pid}/references",
            data=json.dumps({"jobId": jid, "filename": "test_hero_concept_nvfp4_s101_rgba_384.png", "label": "Hero"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_ref, timeout=5) as resp:
            ref_data = json.loads(resp.read().decode("utf-8"))
            assert len(ref_data["project"]["references"]) == 1

        # Delete project preserves job directory on disk
        req_del = urllib.request.Request(f"{STUDIO_URL}/api/projects/{pid}", method="DELETE")
        with urllib.request.urlopen(req_del, timeout=5) as resp:
            assert resp.status == 200
        assert (jdir / "test_hero_concept_nvfp4_s101_rgba_384.png").is_file()

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(jdir, ignore_errors=True)
        shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
        shutil.rmtree(CHARACTERS_ROOT / cid, ignore_errors=True)
        if queued_jid:
            shutil.rmtree(JOBS_ROOT / queued_jid, ignore_errors=True)


def test_mcp_and_api_ui_kit_lifecycle() -> None:
    pid_df = "pytest_uikit_proj_df"
    pid_sf = "pytest_uikit_proj_sf"
    kid_df = "pytest_uikit_df"
    kid_sf = "pytest_uikit_sf"
    kid_px = "pytest_uikit_px"
    kid_cu = "pytest_uikit_custom"
    custom_preset_id = "pytest_custom_bakery"
    created_packs: list[Path] = []

    async def scenario(session: ClientSession):
        # Create two isolated projects
        await _call_tool(session, "create_project", {"name": "Pytest Fantasy", "project_id": pid_df, "target_engine": "godot4"})
        await _call_tool(session, "create_project", {"name": "Pytest SciFi", "project_id": pid_sf, "target_engine": "generic"})

        # Unknown preset rejected cleanly; retro_pixel is now active (`pixel_crisp`)
        err_bad, _ = await _call_tool(
            session,
            "generate_ui_kit",
            {"name": "Bad Preset Test", "preset": "nonexistent_preset_xyz", "generate_icons": False},
        )
        assert err_bad

        epx, rpx = await _call_tool(
            session,
            "generate_ui_kit",
            {"name": "Pytest Retro Pixel", "preset": "retro_pixel", "kit_id": kid_px, "generate_icons": False},
        )
        assert not epx and rpx["ui_kit"]["design_system"]["geometry_style"] == "pixel_crisp"

        # Open-ended workflow: suggest_ui_style -> save_ui_preset -> reuse custom preset -> delete_ui_preset
        esug, sug = await _call_tool(
            session,
            "suggest_ui_style",
            {"brief": "cozy woodland bakery HUD with oak wood", "layout": "hud"},
        )
        assert not esug and sug["suggestion"]["geometry_style"] == "soft_rounded"
        assert sug["suggestion"]["default_layout"] == "hud"

        esav, sav = await _call_tool(
            session,
            "save_ui_preset",
            {
                "name": "Pytest Bakery Custom",
                "preset_id": custom_preset_id,
                "default_layout": "hud",
                "surface_texture_prompt": sug["suggestion"]["surface_texture_prompt"],
                "design_system": sug["suggestion"]["design_system"],
                "ui_copy": sug["suggestion"]["ui_copy"],
                "icons": [],
            },
        )
        assert not esav and sav["preset"]["id"] == custom_preset_id and sav["preset"]["is_custom"] is True

        # Generate 0-icon custom kit directly from saved custom preset with zero GPU
        ecu, rcu = await _call_tool(
            session,
            "generate_ui_kit",
            {"name": "Pytest Zero Icon Custom", "preset": custom_preset_id, "kit_id": kid_cu, "icons": [], "generate_icons": False},
        )
        assert not ecu and rcu["ui_kit"]["default_layout"] == "hud" and len(rcu["ui_kit"]["components"]) == 21

        edel, _ = await _call_tool(session, "delete_ui_preset", {"preset_id": custom_preset_id})
        assert not edel

        # Generate both starter presets cleanly with zero GPU (generate_icons=False)
        e1, r1 = await _call_tool(
            session,
            "generate_ui_kit",
            {"name": "Pytest Dark Fantasy Kit", "preset": "dark_fantasy", "kit_id": kid_df, "project_id": pid_df, "generate_icons": False},
        )
        assert not e1 and r1["ui_kit"]["id"] == kid_df
        assert r1["ui_kit"]["design_system"]["geometry_style"] == "ornate_bevel"

        e2, r2 = await _call_tool(
            session,
            "generate_ui_kit",
            {"name": "Pytest Sci-Fi Kit", "preset": "scifi_strategy", "kit_id": kid_sf, "project_id": pid_sf, "generate_icons": False},
        )
        assert not e2 and r2["ui_kit"]["id"] == kid_sf
        assert r2["ui_kit"]["design_system"]["geometry_style"] == "tactical_chamfer"

        # List & get
        el, lres = await _call_tool(session, "list_ui_kits", {"project_id": pid_df})
        assert not el and len(lres["ui_kits"]) == 1 and lres["ui_kits"][0]["id"] == kid_df
        assert any(p["id"] == "scifi_strategy" and p["available"] for p in lres["presets"])
        assert any(p["id"] == "retro_pixel" and p["available"] for p in lres["presets"])

        eg, gres = await _call_tool(session, "get_ui_kit", {"kit_id": kid_sf})
        assert not eg and len(gres["ui_kit"]["components"]) == 27

        # Agent recommendation never overwrites human review_state
        er_rec, rec_out = await _call_tool(
            session,
            "review_ui_kit_component",
            {"kit_id": kid_df, "component_ids": ["panel_window", "icon_sword"], "mode": "recommend", "state": "approve", "note": "Crisp borders"},
        )
        assert not er_rec
        pw = next(c for c in rec_out["ui_kit"]["components"] if c["id"] == "panel_window")
        assert pw["review_state"] == "pending"
        assert pw["agent_recommendation"]["state"] == "approve"

        # Revise palette & targeted icon creates v1 snapshot and updates project design system
        erev, rev_out = await _call_tool(
            session,
            "revise_ui_kit",
            {
                "kit_id": kid_df,
                "design_system": {"palette": {"accent_gold": "#D4AF37"}},
                "component_ids": ["icon_sword"],
                "prompt_overrides": {"icon_sword": "golden sunblade"},
                "reason": "Pytest revision",
            },
        )
        assert not erev and rev_out["ui_kit"]["current_version"] == 2
        assert len(rev_out["ui_kit"]["versions"]) == 1

        # Explicit human approval via HTTP vs MCP agent approval via MCP review mode
        all_df_ids = [c["id"] for c in rev_out["ui_kit"]["components"]]
        req_h = urllib.request.Request(
            f"{STUDIO_URL}/api/ui_kits/{kid_df}/review",
            data=json.dumps({"componentIds": all_df_ids, "state": "approved", "updatedBy": "user"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with _open_human_session().open(req_h, timeout=5) as resp:
            h_res = json.loads(resp.read().decode("utf-8"))
            assert h_res["ui_kit"]["review_counts"]["approved"] == 33

        e_ag, ag_res = await _call_tool(
            session,
            "review_ui_kit_component",
            {"kit_id": kid_sf, "component_ids": ["panel_window"], "mode": "review", "state": "approved"},
        )
        assert not e_ag
        sf_pw = next(c for c in ag_res["ui_kit"]["components"] if c["id"] == "panel_window")
        assert sf_pw["approval_source"] == "agent"

        # Export Godot 4 (approved_only=True, verifying multi-layout screen_scenes) and Generic
        e_exp1, exp1 = await _call_tool(
            session,
            "export_ui_kit",
            {"kit_id": kid_df, "target_engine": "godot4", "approved_only": True, "godot_res_root": "res://ui/pytest_df"},
        )
        assert not e_exp1 and exp1["components_exported"] == 21 and exp1["icons_exported"] == 12
        assert "hud" in (exp1.get("screen_scenes") or {}) and "dialogue" in (exp1.get("screen_scenes") or {})
        created_packs.extend([PACKS_ROOT / exp1["pack_id"], PACKS_ROOT / f"{exp1['pack_id']}.zip"])

        e_exp2, exp2 = await _call_tool(
            session,
            "export_ui_kit",
            {"kit_id": kid_sf, "target_engine": "generic", "approved_only": False},
        )
        assert not e_exp2 and exp2["target_engine"] == "generic" and not exp2["godot_files"]
        created_packs.extend([PACKS_ROOT / exp2["pack_id"], PACKS_ROOT / f"{exp2['pack_id']}.zip"])

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(PROJECTS_ROOT / pid_df, ignore_errors=True)
        shutil.rmtree(PROJECTS_ROOT / pid_sf, ignore_errors=True)
        shutil.rmtree(UI_KITS_ROOT / kid_df, ignore_errors=True)
        shutil.rmtree(UI_KITS_ROOT / kid_sf, ignore_errors=True)
        shutil.rmtree(UI_KITS_ROOT / kid_px, ignore_errors=True)
        shutil.rmtree(UI_KITS_ROOT / kid_cu, ignore_errors=True)
        (STUDIO_ROOT / "output" / "ui_presets" / f"{custom_preset_id}.json").unlink(missing_ok=True)
        for p in created_packs:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file():
                p.unlink(missing_ok=True)


def test_mcp_world_kit_and_vfx_end_to_end_lifecycle() -> None:
    pid = "pytest_slice7_proj"
    wk_id = "pytest_world_kit"
    vfx_id = "pytest_vfx_kit"
    created_packs: list[Path] = []

    async def scenario(session: ClientSession):
        # 1. Malformed JSON checks return HTTP 400 (never 500)
        for endpoint in (
            "/api/world_kits/suggest",
            "/api/world_kits/generate",
            "/api/vfx_kits/suggest",
            "/api/vfx_kits/generate",
        ):
            bad_req = urllib.request.Request(
                f"{STUDIO_URL}{endpoint}",
                data=b"{bad json",
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(bad_req, timeout=5)
            assert exc_info.value.code == 400

        ep, _ = await _call_tool(session, "create_project", {"name": "Pytest Slice 7 Proj", "project_id": pid})
        assert not ep

        # 2. World Kit MCP flow
        es_w, sw = await _call_tool(session, "suggest_world_kit", {"brief": "cyberpunk rooftop neon rain tiles"})
        assert not es_w and "primary_terrain_prompt" in sw["suggestion"]

        eg_w, gw = await _call_tool(
            session,
            "generate_world_kit",
            {
                "name": "Pytest World",
                "kit_id": wk_id,
                "project_id": pid,
                "perspective": "top_down",
                "tile_size": 64,
                "pixel_crisp": True,
                "props": [{"id": "prop_crate", "name": "Test Crate", "shape": "crate", "prompt": "steel crate"}],
                "generate_gpu": False,
            },
        )
        assert not eg_w and gw["world_kit"]["id"] == wk_id
        assert gw["world_kit"]["qa_summary"]["max_seam_delta"] < 14.0

        el_w, lw = await _call_tool(session, "list_world_kits", {"project_id": pid})
        assert not el_w and any(k["id"] == wk_id for k in lw["world_kits"])

        eget_w, get_w = await _call_tool(session, "get_world_kit", {"kit_id": wk_id})
        assert not eget_w and len(get_w["world_kit"]["components"]) == 6

        all_comp_ids = [c["id"] for c in get_w["world_kit"]["components"]]
        e_rec_w, rec_w = await _call_tool(
            session,
            "review_world_kit",
            {"kit_id": wk_id, "component_ids": all_comp_ids, "mode": "recommend", "state": "approve", "note": "Clean seams"},
        )
        assert not e_rec_w and rec_w["world_kit"]["review_counts"]["pending"] == len(all_comp_ids)

        req_wh = urllib.request.Request(
            f"{STUDIO_URL}/api/world_kits/{wk_id}/review",
            data=json.dumps({"componentIds": all_comp_ids, "state": "approved", "updatedBy": "user"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with _open_human_session().open(req_wh, timeout=5) as resp:
            wh_res = json.loads(resp.read().decode("utf-8"))
            assert wh_res["world_kit"]["review_counts"]["approved"] == len(all_comp_ids)

        eexp_wg, exp_wg = await _call_tool(
            session,
            "export_world_kit",
            {"kit_id": wk_id, "target_engine": "godot4", "approved_only": True, "godot_res_root": "res://world/pytest"},
        )
        assert not eexp_wg and "tileset/world_tileset.tres" in exp_wg["godot_files"]
        created_packs.extend([PACKS_ROOT / exp_wg["pack_id"], PACKS_ROOT / f"{exp_wg['pack_id']}.zip"])

        eexp_wn, exp_wn = await _call_tool(
            session,
            "export_world_kit",
            {"kit_id": wk_id, "target_engine": "generic", "approved_only": False},
        )
        assert not eexp_wn and not exp_wn["godot_files"]
        created_packs.extend([PACKS_ROOT / exp_wn["pack_id"], PACKS_ROOT / f"{exp_wn['pack_id']}.zip"])

        # 3. VFX Kit MCP flow
        es_v, sv = await _call_tool(session, "suggest_vfx_kit", {"brief": "emerald arcane magic aura loop"})
        assert not es_v and sv["suggestion"]["effect_type"] == "aura_loop"

        eg_v, gv = await _call_tool(
            session,
            "generate_vfx_kit",
            {
                "name": "Pytest Aura VFX",
                "kit_id": vfx_id,
                "project_id": pid,
                "effect_type": "aura_loop",
                "blend_mode": "additive",
                "frame_count": 8,
                "frame_size": 128,
                "fps": 12,
                "loop": True,
                "generate_gpu": False,
            },
        )
        assert not eg_v and gv["vfx_kit"]["id"] == vfx_id
        assert gv["vfx_kit"]["qa_summary"]["flags"] == []

        el_v, lv = await _call_tool(session, "list_vfx_kits", {"project_id": pid})
        assert not el_v and any(k["id"] == vfx_id for k in lv["vfx_kits"])

        eget_v, get_v = await _call_tool(session, "get_vfx_kit", {"kit_id": vfx_id})
        assert not eget_v and len(get_v["vfx_kit"]["frame_files"]) == 8

        e_rec_v, rec_v = await _call_tool(
            session,
            "review_vfx_kit",
            {"kit_id": vfx_id, "mode": "recommend", "state": "approve", "note": "Clean loop"},
        )
        assert not e_rec_v and rec_v["vfx_kit"]["review_state"] == "pending"

        req_vh = urllib.request.Request(
            f"{STUDIO_URL}/api/vfx_kits/{vfx_id}/review",
            data=json.dumps({"state": "approved", "updatedBy": "user"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with _open_human_session().open(req_vh, timeout=5) as resp:
            vh_res = json.loads(resp.read().decode("utf-8"))
            assert vh_res["vfx_kit"]["review_state"] == "approved"

        eexp_vg, exp_vg = await _call_tool(
            session,
            "export_vfx_kit",
            {"kit_id": vfx_id, "target_engine": "godot4", "approved_only": True, "godot_res_root": "res://vfx/pytest"},
        )
        assert not eexp_vg and "resources/vfx_frames.tres" in exp_vg["godot_files"]
        created_packs.extend([PACKS_ROOT / exp_vg["pack_id"], PACKS_ROOT / f"{exp_vg['pack_id']}.zip"])

        eexp_vn, exp_vn = await _call_tool(
            session,
            "export_vfx_kit",
            {"kit_id": vfx_id, "target_engine": "generic", "approved_only": False},
        )
        assert not eexp_vn and not exp_vn["godot_files"]
        created_packs.extend([PACKS_ROOT / exp_vn["pack_id"], PACKS_ROOT / f"{exp_vn['pack_id']}.zip"])

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
        shutil.rmtree(WORLD_KITS_ROOT / wk_id, ignore_errors=True)
        shutil.rmtree(VFX_KITS_ROOT / vfx_id, ignore_errors=True)
        for p in created_packs:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file():
                p.unlink(missing_ok=True)


def test_mcp_workbench_refinement_and_bad_json_400() -> None:
    wk_id = "pytest_wb_world"

    async def scenario(session: ClientSession):
        for ep in ("/api/workbench/preview", "/api/workbench/apply", "/api/workbench/revert"):
            bad = urllib.request.Request(f"{STUDIO_URL}{ep}", data=b"{bad json", method="POST", headers={"Content-Type": "application/json"})
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(bad, timeout=5)
            assert exc.value.code == 400

        ew, _ = await _call_tool(
            session,
            "generate_world_kit",
            {"name": "Pytest WB World", "kit_id": wk_id, "props": [{"id": "prop_crate", "name": "Crate", "shape": "crate"}], "generate_gpu": False},
        )
        assert not ew

        target = {"target_type": "world_component", "source_id": wk_id, "item_id": "prop_crate"}
        e_in1, in1 = await _call_tool(session, "inspect_asset_workbench", target)
        assert not e_in1 and in1["can_revert"] is False and in1["width"] == 256

        e_ref, ref = await _call_tool(
            session,
            "refine_asset",
            {**target, "ops": {"hue_shift": 65.0, "alpha_erode_px": 1, "pivot_x": 0.35, "pivot_y": 0.9}},
        )
        assert not e_ref and ref["applied"] is True and ref["can_revert"] is True
        assert ref["pivot_x"] == 0.35 and ref["pivot_y"] == 0.9

        e_rev, rev = await _call_tool(session, "revert_asset_refinement", target)
        assert not e_rev and rev["reverted"] is True and rev["can_revert"] is False

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(WORLD_KITS_ROOT / wk_id, ignore_errors=True)


def test_mcp_and_api_scene_assembler_lifecycle() -> None:
    pid = "pytest_scene_proj"
    wk_id = "pytest_scene_world"
    vfx_id = "pytest_scene_vfx"
    scene_id = "pytest_scene_demo"
    created_packs: list[Path] = []

    async def scenario(session: ClientSession):
        ep, _ = await _call_tool(session, "create_project", {"name": "Pytest Scene Proj", "project_id": pid})
        assert not ep
        ew, gw = await _call_tool(
            session,
            "generate_world_kit",
            {
                "name": "Pytest Side World",
                "kit_id": wk_id,
                "project_id": pid,
                "perspective": "side_scroller",
                "collision_enabled": True,
                "generate_gpu": False,
            },
        )
        assert not ew and gw["world_kit"]["collision_enabled"] is True

        ev, gv = await _call_tool(
            session,
            "generate_vfx_kit",
            {
                "name": "Pytest VFX",
                "kit_id": vfx_id,
                "project_id": pid,
                "generation_mode": "fast_kinematics",
                "generate_gpu": False,
            },
        )
        assert not ev and gv["vfx_kit"]["generation_mode"] == "fast_kinematics"

        es, cs = await _call_tool(
            session,
            "create_scene",
            {
                "name": "Pytest Playable Demo",
                "scene_id": scene_id,
                "project_id": pid,
                "world_kit_id": wk_id,
                "vfx_bindings": {"action": vfx_id},
            },
        )
        assert not es and cs["scene"]["id"] == scene_id
        assert cs["scene"]["perspective"] == "side_scroller"

        els, ls = await _call_tool(session, "list_scenes", {"project_id": pid})
        assert not els and any(s["id"] == scene_id for s in ls["scenes"])

        egs, gs = await _call_tool(session, "get_scene", {"scene_id": scene_id})
        assert not egs and gs["scene"]["vfx_bindings"]["action"] == vfx_id

        # Bad JSON 400 guard on /api/scenes
        bad = urllib.request.Request(f"{STUDIO_URL}/api/scenes", data=b"{bad", method="POST", headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad, timeout=5)
        assert exc.value.code == 400

        eexp, exp = await _call_tool(
            session,
            "export_scene_pack",
            {"scene_id": scene_id, "target_engine": "godot4", "godot_res_root": "res://scenes/pytest"},
        )
        assert not eexp and "scenes/playable_scene.tscn" in exp["godot_files"]
        created_packs.extend([PACKS_ROOT / exp["pack_id"], PACKS_ROOT / f"{exp['pack_id']}.zip"])

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(SCENES_ROOT / scene_id, ignore_errors=True)
        shutil.rmtree(WORLD_KITS_ROOT / wk_id, ignore_errors=True)
        shutil.rmtree(VFX_KITS_ROOT / vfx_id, ignore_errors=True)
        shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
        for p in created_packs:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file():
                p.unlink(missing_ok=True)


def test_mcp_and_api_directional_character_end_to_end_lifecycle() -> None:
    DIR_KITS_ROOT = STUDIO_ROOT / "output" / "directional_characters"
    SCENES_ROOT = STUDIO_ROOT / "output" / "scenes"
    WORLD_KITS_ROOT = STUDIO_ROOT / "output" / "world_kits"
    PROJECTS_ROOT = STUDIO_ROOT / "output" / "projects"
    PACKS_ROOT = STUDIO_ROOT / "output" / "packs"
    pid = "pytest_dir_proj"
    kid = "pytest_dir_ranger"
    wk_id = "pytest_dir_world"
    scene_id = "pytest_dir_scene"
    shutil.rmtree(DIR_KITS_ROOT / kid, ignore_errors=True)
    shutil.rmtree(SCENES_ROOT / scene_id, ignore_errors=True)
    shutil.rmtree(WORLD_KITS_ROOT / wk_id, ignore_errors=True)
    shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
    created_packs: list[Path] = []

    async def scenario(session: ClientSession) -> None:
        err, pr_res = await _call_tool(
            session, "create_project", {"name": "Pytest Directional Proj", "project_id": pid}
        )
        assert not err and pr_res["project"]["id"] == pid

        gerr, gen_res = await _call_tool(
            session,
            "generate_directional_character",
            {
                "name": "Pytest Ranger 8-Dir",
                "kit_id": kid,
                "project_id": pid,
                "direction_mode": "8dir",
                "actions": ["idle", "walk"],
                "auto_mirror": True,
                "anim_mode": "fast_procedural",
                "generate_gpu": False,
            },
        )
        assert not gerr, f"generate_directional_character failed: {gen_res}"
        dkit = gen_res["directional_kit"]
        assert dkit["id"] == kid
        assert dkit["status"] == "ready"
        assert len(dkit["directions"]) == 8
        assert len(dkit["clips"]) == 16
        assert dkit["qa_summary"]["flagged_count"] == 0

        lerr, lst = await _call_tool(session, "list_directional_characters", {"project_id": pid})
        assert not lerr and any(x["id"] == kid for x in lst["directional_kits"])

        get_err, got = await _call_tool(session, "get_directional_character", {"kit_id": kid})
        assert not get_err and got["directional_kit"]["id"] == kid
        mirrored_w = [d for d in got["directional_kit"]["directions"] if d["direction"] == "w"][0]
        assert mirrored_w["source_kind"] == "mirrored_e"

        _, proj_chk = await _call_tool(session, "get_project", {"project_id": pid})
        assert proj_chk["project"]["directional_kit_count"] == 1
        assert kid in proj_chk["project"]["linked_directional_kits"]

        rerr, rec_res = await _call_tool(
            session,
            "review_directional_character",
            {"kit_id": kid, "state": "approve", "note": "Looks balanced", "mode": "recommend"},
        )
        assert not rerr
        assert rec_res["directional_kit"]["agent_recommendation"]["state"] == "approve"
        assert rec_res["directional_kit"]["review_state"] == "pending"

        blocked, exp_block = await _call_tool(
            session,
            "export_directional_character",
            {"kit_id": kid, "target_engine": "godot4", "approved_only": True},
        )
        assert blocked and "human-approved" in exp_block.get("error", "").lower()

        spoof_req = urllib.request.Request(
            f"{STUDIO_URL}/api/directional_characters/{kid}/review",
            data=json.dumps({"state": "approved", "updatedBy": "user"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "X-Studio-Actor": "mcp_agent"},
        )
        with urllib.request.urlopen(spoof_req, timeout=5) as resp:
            spoof_data = json.loads(resp.read().decode("utf-8"))
        assert spoof_data["approval_source"] == "agent"
        assert spoof_data["human_session_verified"] is False
        assert spoof_data["directional_kit"]["review_updated_by"] != "user"

        opener = _open_human_session()
        human_req = urllib.request.Request(
            f"{STUDIO_URL}/api/directional_characters/{kid}/review",
            data=json.dumps({"state": "approved", "note": "Human approved"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with opener.open(human_req, timeout=5) as resp:
            h_data = json.loads(resp.read().decode("utf-8"))
        assert h_data["approval_source"] == "human"
        assert h_data["human_session_verified"] is True
        assert h_data["directional_kit"]["review_state"] == "approved"
        assert h_data["directional_kit"]["review_updated_by"] == "user"

        eerr, exp_res = await _call_tool(
            session,
            "export_directional_character",
            {"kit_id": kid, "target_engine": "godot4", "approved_only": True, "godot_res_root": "res://chars/pytest"},
        )
        assert not eerr
        assert "resources/character_directional_frames.tres" in exp_res["godot_files"]
        assert "scenes/directional_character.gd" in exp_res["godot_files"]
        assert "scenes/directional_character.tscn" in exp_res["godot_files"]
        created_packs.extend([PACKS_ROOT / exp_res["pack_id"], PACKS_ROOT / f"{exp_res['pack_id']}.zip"])

        wk_err, wk_res = await _call_tool(
            session,
            "generate_world_kit",
            {"name": "Pytest Dir World", "kit_id": wk_id, "perspective": "top_down", "generate_gpu": False},
        )
        assert not wk_err and wk_res["world_kit"]["status"] == "ready"

        sc_err, sc_res = await _call_tool(
            session,
            "create_scene",
            {
                "name": "Pytest 8-Dir Demo Scene",
                "scene_id": scene_id,
                "project_id": pid,
                "world_kit_id": wk_id,
                "perspective": "top_down",
                "player": {"directional_kit_id": kid},
            },
        )
        assert not sc_err
        assert sc_res["scene"]["player"]["directional_kit_id"] == kid
        assert sc_res["scene"]["player"]["direction_mode"] == "8dir"

        sc_eerr, sc_exp = await _call_tool(
            session,
            "export_scene_pack",
            {"scene_id": scene_id, "target_engine": "godot4", "godot_res_root": "res://scenes/pytest_dir"},
        )
        assert not sc_eerr
        created_packs.extend([PACKS_ROOT / sc_exp["pack_id"], PACKS_ROOT / f"{sc_exp['pack_id']}.zip"])
        pframes = (PACKS_ROOT / sc_exp["pack_id"] / "resources" / "player_frames.tres").read_text(encoding="utf-8")
        pctrl = (PACKS_ROOT / sc_exp["pack_id"] / "scenes" / "player_controller.gd").read_text(encoding="utf-8")
        assert '"name": &"walk_nw"' in pframes
        assert '"name": &"idle_s"' in pframes
        assert '"8dir"' in pctrl

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(SCENES_ROOT / scene_id, ignore_errors=True)
        shutil.rmtree(WORLD_KITS_ROOT / wk_id, ignore_errors=True)
        shutil.rmtree(DIR_KITS_ROOT / kid, ignore_errors=True)
        shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
        for p in created_packs:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file():
                p.unlink(missing_ok=True)


def test_mcp_ai_inpaint_preview_apply_discard_and_outline_lifecycle() -> None:
    DIR_KITS_ROOT = STUDIO_ROOT / "output" / "directional_characters"
    PROJECTS_ROOT = STUDIO_ROOT / "output" / "projects"
    pid = "pytest_slice10_proj"
    kid = "pytest_slice10_knight"
    shutil.rmtree(DIR_KITS_ROOT / kid, ignore_errors=True)
    shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)

    async def scenario(session: ClientSession) -> None:
        err, pr_res = await _call_tool(
            session, "create_project", {"name": "Pytest Slice 10 Proj", "project_id": pid}
        )
        assert not err and pr_res["project"]["id"] == pid

        gerr, gen_res = await _call_tool(
            session,
            "generate_directional_character",
            {
                "name": "Pytest Slice 10 Knight",
                "kit_id": kid,
                "project_id": pid,
                "direction_mode": "4dir",
                "actions": ["idle", "walk"],
                "auto_mirror": False,
                "anim_mode": "fast_procedural",
                "generate_gpu": False,
            },
        )
        assert not gerr and gen_res["directional_kit"]["status"] == "ready"

        # 1) Inspect directional_direction target in Workbench
        ierr, insp = await _call_tool(
            session,
            "inspect_asset_workbench",
            {"target_type": "directional_direction", "source_id": kid, "item_id": "e"},
        )
        assert not ierr and insp["source_id"] == kid

        dir_e_path = DIR_KITS_ROOT / kid / "assets" / "directions" / "dir_e.png"
        orig_bytes = dir_e_path.read_bytes()

        # 2) Stage offline preview -> discard -> confirm pixels unchanged
        perr1, prev1 = await _call_tool(
            session,
            "ai_inpaint_preview",
            {
                "target_type": "directional_direction",
                "source_id": kid,
                "item_id": "e",
                "prompt": "frost crystal shield",
                "mask_rects": [{"x": 80, "y": 80, "w": 64, "h": 64}],
                "simulate_offline": True,
            },
        )
        assert not perr1
        assert prev1["preservation_metrics"]["outside_mask_pixels_changed"] == 0

        derr, disc = await _call_tool(
            session, "discard_ai_inpaint", {"edit_id": prev1["edit_id"]}
        )
        assert not derr and disc["discarded"] is True
        assert dir_e_path.read_bytes() == orig_bytes

        # 3) Stage offline preview on frame_index=2 of directional_clip -> apply -> verify apply + revert
        cerr, clip_prev = await _call_tool(
            session,
            "ai_inpaint_preview",
            {
                "target_type": "directional_clip",
                "source_id": kid,
                "item_id": "walk_e",
                "prompt": "erase stray orb on frame 2",
                "mask_rects": [{"x": 60, "y": 40, "w": 48, "h": 48}],
                "frame_index": 2,
                "simulate_offline": True,
            },
        )
        assert not cerr
        assert clip_prev["frame_index"] == 2
        assert clip_prev["preservation_metrics"]["outside_mask_pixels_changed"] == 0

        aerr, app_res = await _call_tool(
            session, "apply_ai_inpaint", {"edit_id": clip_prev["edit_id"]}
        )
        assert not aerr and app_res["applied_inpaint"] is True

        # 4) Apply outline refinement and revert on directional_direction
        rerr, ref_res = await _call_tool(
            session,
            "refine_asset",
            {
                "target_type": "directional_direction",
                "source_id": kid,
                "item_id": "e",
                "ops": {"outline_px": 2, "outline_mode": "outer", "outline_color": "#141820"},
            },
        )
        assert not rerr and ref_res["applied"] is True and ref_res["saved_ops"]["outline_px"] == 2
        assert dir_e_path.read_bytes() != orig_bytes

        reverr, rev_res = await _call_tool(
            session,
            "revert_asset_refinement",
            {"target_type": "directional_direction", "source_id": kid, "item_id": "e"},
        )
        assert not reverr and rev_res["reverted"] is True
        assert dir_e_path.read_bytes() == orig_bytes

        reverr2, rev_res2 = await _call_tool(
            session,
            "revert_asset_refinement",
            {"target_type": "directional_clip", "source_id": kid, "item_id": "walk_e"},
        )
        assert not reverr2 and rev_res2["reverted"] is True

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(DIR_KITS_ROOT / kid, ignore_errors=True)
        shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)


def test_mcp_ai_inpaint_resets_approval_and_rejects_stale_preview_409() -> None:
    DIR_KITS_ROOT = STUDIO_ROOT / "output" / "directional_characters"
    PROJECTS_ROOT = STUDIO_ROOT / "output" / "projects"
    PACKS_ROOT = STUDIO_ROOT / "output" / "packs"
    pid = "pytest_s10_guard_proj"
    kid = "pytest_s10_guard_knight"
    shutil.rmtree(DIR_KITS_ROOT / kid, ignore_errors=True)
    shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
    created_packs: list[Path] = []

    async def scenario(session: ClientSession) -> None:
        err, _ = await _call_tool(session, "create_project", {"name": "Pytest S10 Guard Proj", "project_id": pid})
        assert not err

        gerr, gen_res = await _call_tool(
            session,
            "generate_directional_character",
            {
                "name": "Pytest S10 Guard Knight",
                "kit_id": kid,
                "project_id": pid,
                "direction_mode": "4dir",
                "actions": ["idle"],
                "auto_mirror": False,
                "anim_mode": "fast_procedural",
                "generate_gpu": False,
            },
        )
        assert not gerr and gen_res["directional_kit"]["status"] == "ready"

        opener = _open_human_session()
        approve_req = urllib.request.Request(
            f"{STUDIO_URL}/api/directional_characters/{kid}/review",
            data=json.dumps({"state": "approved", "note": "Initial human approval"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with opener.open(approve_req, timeout=5) as resp:
            h_data = json.loads(resp.read().decode("utf-8"))
        assert h_data["directional_kit"]["review_state"] == "approved"

        # Export succeeds while approved
        exp_err1, exp1 = await _call_tool(
            session,
            "export_directional_character",
            {"kit_id": kid, "target_engine": "godot4", "approved_only": True},
        )
        assert not exp_err1
        created_packs.extend([PACKS_ROOT / exp1["pack_id"], PACKS_ROOT / f"{exp1['pack_id']}.zip"])

        # Stage two concurrent previews from the same initial state
        p_err_a, prev_a = await _call_tool(
            session,
            "ai_inpaint_preview",
            {
                "target_type": "directional_direction",
                "source_id": kid,
                "item_id": "e",
                "prompt": "clean chest emblem",
                "mask_rects": [{"x": 70, "y": 70, "w": 48, "h": 48}],
                "simulate_offline": True,
            },
        )
        p_err_b, prev_b = await _call_tool(
            session,
            "ai_inpaint_preview",
            {
                "target_type": "directional_direction",
                "source_id": kid,
                "item_id": "e",
                "prompt": "crystal shoulder guard",
                "mask_rects": [{"x": 80, "y": 80, "w": 48, "h": 48}],
                "simulate_offline": True,
            },
        )
        assert not p_err_a and not p_err_b

        # Apply prev_a -> approval must reset to pending & approved_only export must now be blocked
        a_err, app_a = await _call_tool(session, "apply_ai_inpaint", {"edit_id": prev_a["edit_id"]})
        assert not a_err and app_a["approval_reset"] is True and app_a["review_state"] == "pending"

        g_err, kit_now = await _call_tool(session, "get_directional_character", {"kit_id": kid})
        assert not g_err and kit_now["directional_kit"]["review_state"] == "pending"

        blk_err, blk_res = await _call_tool(
            session,
            "export_directional_character",
            {"kit_id": kid, "target_engine": "godot4", "approved_only": True},
        )
        assert blk_err and "human-approved" in blk_res.get("error", "").lower()

        dir_e_path = DIR_KITS_ROOT / kid / "assets" / "directions" / "dir_e.png"
        bytes_after_a = dir_e_path.read_bytes()

        # Stale prev_b must fail via HTTP with 409 Conflict AND via MCP with error mentioning stale
        stale_req = urllib.request.Request(
            f"{STUDIO_URL}/api/workbench/inpaint/apply",
            data=json.dumps({"editId": prev_b["edit_id"]}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(stale_req, timeout=5)
        assert exc_info.value.code == 409
        assert dir_e_path.read_bytes() == bytes_after_a

        m_stale_err, m_stale_res = await _call_tool(session, "apply_ai_inpaint", {"edit_id": prev_b["edit_id"]})
        assert m_stale_err and "stale" in m_stale_res.get("error", "").lower()
        assert dir_e_path.read_bytes() == bytes_after_a

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(DIR_KITS_ROOT / kid, ignore_errors=True)
        shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
        for p in created_packs:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file():
                p.unlink(missing_ok=True)


def test_mcp_and_api_project_style_guide_and_consistency_lifecycle() -> None:
    import base64
    import io

    WORLD_KITS_ROOT = STUDIO_ROOT / "output" / "world_kits"
    UI_KITS_ROOT = STUDIO_ROOT / "output" / "ui_kits"
    VFX_KITS_ROOT = STUDIO_ROOT / "output" / "vfx_kits"
    PROJECTS_ROOT = STUDIO_ROOT / "output" / "projects"

    pid = "pytest_s11_style_proj"
    wk_id = "pytest_s11_world"
    uk_id = "pytest_s11_ui"
    vk_id = "pytest_s11_vfx"
    for p in (WORLD_KITS_ROOT / wk_id, UI_KITS_ROOT / uk_id, VFX_KITS_ROOT / vk_id, PROJECTS_ROOT / pid):
        shutil.rmtree(p, ignore_errors=True)

    im = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((16, 16, 80, 80), fill=(232, 106, 51, 255))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    ref_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    async def scenario(session: ClientSession) -> None:
        c_err, c_res = await _call_tool(
            session,
            "create_project",
            {
                "name": "Pytest S11 Coastal Style",
                "project_id": pid,
                "perspective": "top_down",
                "palette": ["#1A2233", "#E86A33", "#F4C95D", "#3FA7D6", "#F7EFE2"],
                "style_guide": {
                    "art_direction": "sunlit cel-shaded coastal 2D game art",
                    "shading_style": "cel_shaded",
                    "line_style": "crisp_dark_ink",
                    "outline_px": 2,
                    "outline_mode": "outer",
                    "outline_color": "#1A2233",
                },
            },
        )
        assert not c_err and c_res["project"]["style_guide"]["outline_px"] == 2

        u_err, u_res = await _call_tool(
            session,
            "update_project_style_guide",
            {
                "project_id": pid,
                "style_guide": {
                    "art_direction": "sunlit cel-shaded coastal 2D game art",
                    "lighting": "warm top-left key sunlight",
                    "shading_style": "cel_shaded",
                    "line_style": "crisp_dark_ink",
                    "outline_px": 2,
                    "outline_mode": "outer",
                    "outline_color": "#1A2233",
                    "use_style_references": True,
                },
            },
        )
        assert not u_err and u_res["style_guide"]["lighting"] == "warm top-left key sunlight"

        up_err, up_res = await _call_tool(
            session,
            "upload_project_style_reference",
            {
                "project_id": pid,
                "png_b64": ref_b64,
                "filename": "coastal_anchor.png",
                "label": "Coastal Anchor",
                "role": "character",
            },
        )
        assert not up_err and len(up_res["project"]["references"]) == 1

        g_err, g_res = await _call_tool(
            session, "get_project_style_guide", {"project_id": pid, "category": "still"}
        )
        assert not g_err and g_res["directives"]["active"] is True
        assert len(g_res["directives"]["reference_paths"]) == 1

        # Generate offline kits linked to project and verify automatic palette/perspective inheritance
        wk_err, wk_res = await _call_tool(
            session,
            "generate_world_kit",
            {"name": "Pytest S11 World", "kit_id": wk_id, "project_id": pid, "generate_gpu": False},
        )
        assert not wk_err and wk_res["world_kit"]["perspective"] == "top_down"

        uk_err, uk_res = await _call_tool(
            session,
            "generate_ui_kit",
            {"name": "Pytest S11 UI", "kit_id": uk_id, "preset": "custom", "project_id": pid, "generate_icons": False},
        )
        assert not uk_err and uk_res["ui_kit"]["design_system"]["palette"]["panel_bg_deep"] == "#1A2233"

        vk_err, vk_res = await _call_tool(
            session,
            "generate_vfx_kit",
            {"name": "Pytest S11 VFX", "kit_id": vk_id, "project_id": pid, "generate_gpu": False},
        )
        assert not vk_err
        assert vk_res["vfx_kit"]["primary_color"] in {"#E86A33", "#F4C95D", "#3FA7D6"}

        qa_err, qa_res = await _call_tool(session, "run_project_consistency_qa", {"project_id": pid})
        assert not qa_err and qa_res["ok"] is True and qa_res["asset_count"] >= 3

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        for p in (WORLD_KITS_ROOT / wk_id, UI_KITS_ROOT / uk_id, VFX_KITS_ROOT / vk_id, PROJECTS_ROOT / pid):
            shutil.rmtree(p, ignore_errors=True)


def test_mcp_and_api_version_history_and_lora_lifecycle() -> None:
    jid = "20990101_000097_pytest_s10b_11b"
    pid = "pytest_s10b_11b_proj"
    jdir = JOBS_ROOT / jid
    jdir.mkdir(parents=True, exist_ok=True)
    still_p = jdir / "orb_concept_nvfp4_s1_rgba_128.png"
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((24, 24, 104, 104), fill=(220, 90, 60, 255))
    im.save(still_p, "PNG")
    orig_bytes = still_p.read_bytes()

    async def scenario(session: ClientSession) -> None:
        target = {"target_type": "job_still", "source_id": jid, "item_id": "still:orb"}

        # 1. Refine twice via MCP -> list versions -> undo -> redo -> restore v000_original
        r1_err, r1_res = await _call_tool(session, "refine_asset", {**target, "ops": {"hue_shift": 60.0}})
        assert not r1_err and r1_res["total_versions"] == 2 and r1_res["can_undo"] is True

        r2_err, r2_res = await _call_tool(session, "refine_asset", {**target, "ops": {"outline_px": 2, "outline_color": "#112233"}})
        assert not r2_err and r2_res["total_versions"] == 3 and r2_res["current_version_id"].startswith("v002_")

        h_err, h_res = await _call_tool(session, "list_asset_versions", target)
        assert not h_err and len(h_res["versions"]) == 3

        u_err, u_res = await _call_tool(session, "undo_asset_edit", target)
        assert not u_err and u_res["undone"] is True and u_res["current_version_id"].startswith("v001_")
        assert u_res["can_redo"] is True

        rd_err, rd_res = await _call_tool(session, "redo_asset_edit", target)
        assert not rd_err and rd_res["redone"] is True and rd_res["current_version_id"].startswith("v002_")

        rv_err, rv_res = await _call_tool(
            session, "restore_asset_version", {**target, "version_id": "v000_original"}
        )
        assert not rv_err and rv_res["restored"] is True and still_p.read_bytes() == orig_bytes

        # 2. LoRA capability listing & project dataset export + HTTP ZIP download
        l_err, l_res = await _call_tool(session, "list_available_loras", {})
        assert not l_err and l_res["ok"] is True and isinstance(l_res["available_loras"], list)

        c_err, _ = await _call_tool(
            session,
            "create_project",
            {
                "name": "Pytest S11B LoRA Proj",
                "project_id": pid,
                "palette": ["#1A2233", "#E86A33", "#3FA7D6"],
                "style_guide": {"art_direction": "clean vector cel sprites", "palette_lock_strength": 0.4},
            },
        )
        assert not c_err
        lk_err, _ = await _call_tool(session, "link_job_to_project", {"project_id": pid, "job_id": jid})
        assert not lk_err

        ex_err, ex_res = await _call_tool(
            session,
            "export_project_lora_dataset",
            {"project_id": pid, "trigger_token": "testorb", "resolution": 512, "include_unapproved": True},
        )
        assert not ex_err and ex_res["ok"] is True and ex_res["sample_count"] == 1
        dl_url = f"{STUDIO_URL}{ex_res['download_url']}"
        with urllib.request.urlopen(dl_url, timeout=5) as resp:
            assert resp.status == 200
            zip_bytes = resp.read()
        assert len(zip_bytes) > 100 and zip_bytes[:2] == b"PK"

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(jdir, ignore_errors=True)
        shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
        shutil.rmtree(STUDIO_ROOT / "output" / "lora_datasets" / pid, ignore_errors=True)


def test_mcp_and_api_slice12_and_13_lifecycle() -> None:
    jid = "20990101_000098_pytest_s12_13"
    mod_id = "pytest_s12_mod_knight"
    jdir = JOBS_ROOT / jid
    jdir.mkdir(parents=True, exist_ok=True)
    still_p = jdir / "blade_concept_nvfp4_s1_rgba_64.png"
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((16, 16, 48, 48), fill=(80, 160, 220, 255))
    im.save(still_p, "PNG")
    orig_bytes = still_p.read_bytes()

    async def scenario(session: ClientSession) -> None:
        # 1. Slice 12: list rigs -> create modular char -> equip loadout -> render -> export Godot 4 rig
        rigs_err, rigs_res = await _call_tool(session, "list_animation_rigs", {})
        assert not rigs_err and rigs_res["ok"] is True and any(r["id"] == "humanoid_standard" for r in rigs_res["rigs"])

        mc_err, mc_res = await _call_tool(
            session,
            "create_modular_character",
            {"name": "Pytest Mod Knight", "char_id": mod_id, "rig_id": "humanoid_standard", "cell_size": 128},
        )
        assert not mc_err and mc_res["ok"] is True
        qa_mc = mc_res["modular_character"]["qa_summary"]
        assert qa_mc["uses_placeholder_geometry"] is True
        assert "placeholder_starter_geometry" in qa_mc["flags"]
        assert qa_mc["avg_score"] <= 65

        eq_err, eq_res = await _call_tool(session, "equip_modular_character", {"char_id": mod_id, "loadout": "mage"})
        assert not eq_err and eq_res["modular_character"]["active_loadout"] == "mage"

        rn_err, rn_res = await _call_tool(
            session,
            "render_modular_character_animations",
            {"char_id": mod_id, "actions": ["idle", "attack"], "transitions": ["attack_to_idle"], "directions": ["e"]},
        )
        assert not rn_err and len(rn_res["modular_character"]["clips"]) == 3

        ex_err, ex_res = await _call_tool(
            session, "export_modular_character", {"char_id": mod_id, "target_engine": "godot4"}
        )
        assert not ex_err and ex_res["ok"] is True and "scenes/modular_rig.tscn" in ex_res["godot_files"]

        # 2. Slice 13: upscale caps -> palette extract -> pixel edit -> outpaint preview -> apply -> undo back to 64x64
        caps_err, caps_res = await _call_tool(session, "list_upscale_capabilities", {})
        assert not caps_err and caps_res["ok"] is True and "ai_detail" in caps_res["modes"]

        target = {"target_type": "job_still", "source_id": jid, "item_id": "still:blade"}
        pal_err, pal_res = await _call_tool(session, "extract_asset_palette", target)
        assert not pal_err and pal_res["ok"] is True and len(pal_res["palette"]["colors"]) >= 1

        px_err, px_res = await _call_tool(
            session,
            "apply_pixel_art_edit",
            {**target, "ops": {"symmetry_x": True, "pixels": [{"x": 4, "y": 4, "color": "#F4C95D"}]}},
        )
        assert not px_err and px_res["applied_pixel_edit"] is True and px_res["can_undo"] is True

        op_err, op_res = await _call_tool(
            session,
            "ai_outpaint_preview",
            {**target, "expand_left": 16, "expand_right": 16, "simulate_offline": True},
        )
        assert not op_err and (op_res["width"], op_res["height"]) == (96, 64)
        assert op_res["preservation_metrics"]["inner_pixels_changed"] == 0

        ap_err, ap_res = await _call_tool(session, "apply_ai_inpaint", {"edit_id": op_res["edit_id"]})
        assert not ap_err and (ap_res["width"], ap_res["height"]) == (96, 64)

        up_err, up_res = await _call_tool(
            session,
            "ai_upscale_preview",
            {**target, "scale_factor": 2, "mode": "pixel_epx", "simulate_offline": True},
        )
        assert not up_err and (up_res["width"], up_res["height"]) == (192, 128)

        # Undo outpaint back to pixel edit, then back to original 64x64 bytes!
        await _call_tool(session, "undo_asset_edit", target)
        un2_err, un2_res = await _call_tool(session, "undo_asset_edit", target)
        assert not un2_err and (un2_res["width"], un2_res["height"]) == (64, 64)
        assert still_p.read_bytes() == orig_bytes

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(jdir, ignore_errors=True)
        shutil.rmtree(STUDIO_ROOT / "output" / "modular_characters" / mod_id, ignore_errors=True)
        for pk in PACKS_ROOT.glob(f"*{mod_id}*"):
            if pk.is_dir():
                shutil.rmtree(pk, ignore_errors=True)
            else:
                pk.unlink(missing_ok=True)


def test_mcp_and_api_slice14_and_15_lifecycle() -> None:
    jid = "20990101_000099_pytest_s14_15"
    lid = "pytest_s14_hud_layout"
    jdir = JOBS_ROOT / jid
    jdir.mkdir(parents=True, exist_ok=True)
    still_p = jdir / "ember_gem_concept_nvfp4_s1_rgba_64.png"
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.ellipse((12, 12, 52, 52), fill=(70, 120, 195, 255))
    draw.ellipse((24, 24, 40, 40), fill=(255, 220, 80, 255))
    im.save(still_p, "PNG")
    orig_bytes = still_p.read_bytes()

    async def scenario(session: ClientSession) -> None:
        # 1. Slice 14: create -> list -> get -> update -> preview PNG -> export unity/godot4 -> delete
        c_err, c_res = await _call_tool(
            session,
            "create_ui_layout",
            {"name": "Pytest S14 HUD", "layout_id": lid, "template": "hud", "canvas_width": 1280, "canvas_height": 720},
        )
        assert not c_err and c_res["ok"] is True
        assert c_res["ui_layout"]["qa"]["score"] == 100

        l_err, l_res = await _call_tool(session, "list_ui_layouts", {})
        assert not l_err and any(l["id"] == lid for l in l_res["ui_layouts"])

        g_err, g_res = await _call_tool(session, "get_ui_layout", {"layout_id": lid})
        assert not g_err and g_res["ui_layout"]["id"] == lid

        with urllib.request.urlopen(f"{STUDIO_URL}/api/ui_layouts/{lid}/preview.png?w=800&h=600&grid=1&anchors=1", timeout=5) as pr:
            assert pr.status == 200
            png_hdr = pr.read(8)
        assert png_hdr.startswith(b"\x89PNG\r\n\x1a\n")

        ex_err, ex_res = await _call_tool(session, "export_ui_layout", {"layout_id": lid, "target_engine": "unity"})
        assert not ex_err and ex_res["ok"] is True and any(f.endswith(".cs") for f in ex_res["engine_files"])

        d_err, d_res = await _call_tool(session, "delete_ui_layout", {"layout_id": lid})
        assert not d_err and d_res["deleted"] == lid

        # 2. Slice 15: generate maps -> get maps -> file endpoint -> preview_light -> export godot4 -> source untouched
        target = {"target_type": "job_still", "source_id": jid, "item_id": "still:ember_gem"}
        m_err, m_res = await _call_tool(session, "generate_material_maps", target)
        assert not m_err and m_res["ok"] is True and m_res["qa"]["normal_unit_error_max"] < 0.03
        assert still_p.read_bytes() == orig_bytes

        gm_err, gm_res = await _call_tool(session, "get_material_maps", target)
        assert not gm_err and gm_res["exists"] is True and gm_res["stale"] is False

        pl_err, pl_res = await _call_tool(
            session, "preview_material_lighting", {**target, "lights": [{"x": 0.2, "y": 0.2, "z": 0.3, "color": "#FFD494", "intensity": 2.2}]}
        )
        assert not pl_err and len(pl_res["lit_preview_b64"]) > 100

        me_err, me_res = await _call_tool(session, "export_material_bundle", {**target, "target_engine": "godot4"})
        assert not me_err and me_res["ok"] is True and any(f.endswith("_canvas_texture.tres") for f in me_res["engine_files"])

        # Bad JSON returns HTTP 400 (never 500) on Slice 14 & 15 routes
        for ep in ("/api/ui_layouts", "/api/workbench/materials/generate"):
            req = urllib.request.Request(
                f"{STUDIO_URL}{ep}",
                data=b"{bad-json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 400

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(jdir, ignore_errors=True)
        shutil.rmtree(STUDIO_ROOT / "output" / "ui_layouts" / lid, ignore_errors=True)
        for pk in list(PACKS_ROOT.glob(f"*{lid}*")) + list(PACKS_ROOT.glob(f"*{jid}*")) + list(PACKS_ROOT.glob("*ember_gem*")):
            if pk.is_dir():
                shutil.rmtree(pk, ignore_errors=True)
            else:
                pk.unlink(missing_ok=True)


def test_mcp_and_api_slice16_and_17_lifecycle() -> None:
    pid = "pytest_s16_17_proj"
    wk_id = "pytest_s16_world"
    jid = "20990101_000106_pytest_s16_17"
    jdir = JOBS_ROOT / jid
    jdir.mkdir(parents=True, exist_ok=True)
    still_p = jdir / "knight_rim_concept_nvfp4_s1_rgba_128.png"
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.ellipse((24, 24, 104, 104), fill=(220, 230, 240, 255), outline=(255, 200, 70, 255), width=4)
    im.save(still_p, "PNG")

    async def scenario(session: ClientSession) -> None:
        # 1. Create Project + World Kit (procedural, no GPU)
        p_err, p_res = await _call_tool(
            session,
            "create_project",
            {"name": "Pytest S16/17 Game", "project_id": pid, "target_engine": "unity", "palette": ["#1E293B", "#E6B84D"]},
        )
        assert not p_err and p_res["project"]["id"] == pid

        w_err, w_res = await _call_tool(
            session,
            "generate_world_kit",
            {"name": "Pytest S16 World", "kit_id": wk_id, "project_id": pid, "tile_size": 64, "generate_gpu": False},
        )
        assert not w_err and w_res["world_kit"]["id"] == wk_id

        # 2. Slice 16: Export World Kit to Unity, LDtk, and Tiled + Slice 17 automated export validation
        for eng, ext_chk in (("unity", ".png.meta"), ("ldtk", ".ldtk"), ("tiled", ".tmx")):
            ex_err, ex_res = await _call_tool(
                session,
                "export_world_kit",
                {"kit_id": wk_id, "target_engine": eng, "approved_only": False},
            )
            assert not ex_err and ex_res["ok"] is True
            assert any(f.endswith(ext_chk) for f in ex_res["engine_files"])

            v_err, v_res = await _call_tool(session, "validate_export_pack", {"pack_id": ex_res["pack_id"]})
            assert not v_err and v_res["valid"] is True, f"Validation failed for {eng}: {v_res}"
            assert eng in v_res["detected_engines"]

        # 3. Slice 17: Deep QA 64x64 terrain contrast + collage detection via MCP
        qa_err, qa_res = await _call_tool(
            session,
            "run_deep_asset_qa",
            {
                "target_type": "job_still",
                "source_id": jid,
                "item_id": "still:knight_rim",
                "terrain_colors": ["#2E4A2A", "#263E22"],
            },
        )
        assert not qa_err and qa_res["ok"] is True
        assert qa_res["gameplay_scale_64px"]["readable"] is True
        assert qa_res["collage_check"]["is_collage"] is False

        # 4. Slice 17: Project Snapshot create -> list -> mutate -> restore -> delete
        s_err, s_res = await _call_tool(
            session, "create_project_snapshot", {"project_id": pid, "label": "Pytest Baseline"}
        )
        assert not s_err and s_res["ok"] is True
        sid = s_res["snapshot"]["snapshot_id"]

        ls_err, ls_res = await _call_tool(session, "list_project_snapshots", {"project_id": pid})
        assert not ls_err and any(s["snapshot_id"] == sid for s in ls_res["snapshots"])

        await _call_tool(session, "update_project", {"project_id": pid, "notes": "Temporarily altered"})
        r_err, r_res = await _call_tool(
            session,
            "restore_project_snapshot",
            {"project_id": pid, "snapshot_id": sid, "create_pre_restore_backup": True},
        )
        assert not r_err and r_res["ok"] is True and r_res["verified_checksums"] >= 2
        assert r_res["pre_restore_snapshot_id"] is not None

        pre_sid = r_res["pre_restore_snapshot_id"]
        d1_err, _ = await _call_tool(session, "delete_project_snapshot", {"project_id": pid, "snapshot_id": sid})
        d2_err, _ = await _call_tool(session, "delete_project_snapshot", {"project_id": pid, "snapshot_id": pre_sid})
        assert not d1_err and not d2_err

        # Bad JSON on /api/packs/validate returns HTTP 400
        req = urllib.request.Request(
            f"{STUDIO_URL}/api/packs/validate",
            data=b"{bad",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 400

    try:
        asyncio.run(_run_with_mcp(scenario))
    finally:
        shutil.rmtree(jdir, ignore_errors=True)
        shutil.rmtree(PROJECTS_ROOT / pid, ignore_errors=True)
        shutil.rmtree(WORLD_KITS_ROOT / wk_id, ignore_errors=True)
        shutil.rmtree(STUDIO_ROOT / "output" / "project_snapshots" / pid, ignore_errors=True)
        for pk in list(PACKS_ROOT.glob(f"*{wk_id}*")):
            if pk.is_dir():
                shutil.rmtree(pk, ignore_errors=True)
            else:
                pk.unlink(missing_ok=True)







