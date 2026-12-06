"""Slice 64-65 tests: 3-way Skill parity, Audio GPU verifier CLI, Unified Animation Timeline, Scene BGM & Collisions, and Godot 4 Export."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import generate_audio_kit, verify_audio_gpu_engines  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    animation_timeline,
    audio_kit,
    refinement,
    scene_assembler,
    world_kit,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_dummy_job_anim(jobs_root: Path, job_id: str = "job_anim65", name: str = "slash", frames_n: int = 4) -> None:
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    cw, ch = 64, 64
    frames = []
    for i in range(frames_n):
        fr = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        d = ImageDraw.Draw(fr)
        d.rectangle((12 + i * 2, 16, 44 + i * 2, 52), fill=(210, 120 + i * 20, 70, 255))
        frames.append(fr)
    sheet, gif_frames, cols, rows, fmeta = refinement._pack_sheet_and_gif(frames, fps=10, loop=True)
    sheet_path = jdir / f"{name}_sheet.png"
    sheet.save(sheet_path, "PNG")
    gif_frames[0].save(jdir / f"{name}_preview.gif", save_all=True, append_images=gif_frames[1:], duration=100, loop=0)
    refinement._build_frames_board(frames).save(jdir / f"{name}_frames_board.png", "PNG")
    anim_meta = {
        "formatVersion": 1,
        "name": name,
        "spriteSheet": sheet_path.name,
        "cellWidth": cw,
        "cellHeight": ch,
        "columns": cols,
        "rows": rows,
        "frameCount": frames_n,
        "fps": 10,
        "loop": True,
        "frames": fmeta,
    }
    (jdir / f"{name}_animation.json").write_text(json.dumps(anim_meta), encoding="utf-8")
    (jdir / "manifest.json").write_text(json.dumps({"jobId": job_id}), encoding="utf-8")


def test_slice64_skills_sync_and_gpu_verifier(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    repo_skill = STUDIO_ROOT / "skills" / "game-asset-studio" / "SKILL.md"
    assert repo_skill.is_file()
    text = repo_skill.read_text(encoding="utf-8")
    for token in (
        "tangoflux",
        "qwen3_tts_voicedesign",
        "ace_step_1_5",
        "get_animation_timeline",
        "set_animation_timeline",
        "export_animation_timeline_pack",
    ):
        assert token in text

    repo_sha = hashlib.sha256(repo_skill.read_bytes()).hexdigest()
    if os.environ.get("STUDIO_CHECK_LOCAL_SKILL_MIRRORS") == "1":
        for mirror in (
            Path.home() / ".gemini" / "config" / "skills" / "game-asset-studio" / "SKILL.md",
            Path.home() / ".codex" / "skills" / "game-asset-studio" / "SKILL.md",
        ):
            if mirror.is_file():
                assert hashlib.sha256(mirror.read_bytes()).hexdigest() == repo_sha

    def _fake_req(url: str, payload: dict | None = None, timeout_s: float = 240.0) -> dict:
        del payload, timeout_s
        if url.endswith("/status"):
            return {
                "cuda_available": True,
                "loaded_model": None,
                "engines": {
                    eng: {"installed": True, "license_tier": "apache_2_0"}
                    for eng in verify_audio_gpu_engines.DEFAULT_ENGINES
                },
            }
        return {"job": {"running": False}}

    monkeypatch.setattr(verify_audio_gpu_engines, "_req_json", _fake_req)
    assert verify_audio_gpu_engines.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    for eng in verify_audio_gpu_engines.DEFAULT_ENGINES:
        assert eng in out

    def _busy_req(url: str, payload: dict | None = None, timeout_s: float = 240.0) -> dict:
        del payload, timeout_s
        if url.endswith("/api/job_state"):
            return {"job": {"running": True}}
        return {"engines": {}}

    monkeypatch.setattr(verify_audio_gpu_engines, "_req_json", _busy_req)
    assert verify_audio_gpu_engines.main([]) == 2


def test_animation_timeline_crud_confinement_and_godot_export(tmp_path: Path) -> None:
    jobs_root = tmp_path / "jobs"
    audio_root = tmp_path / "audio_kits"
    packs_root = tmp_path / "packs"
    vfx_root = tmp_path / "vfx_kits"
    dir_root = tmp_path / "dir_kits"
    chars_root = tmp_path / "characters"
    for d in (jobs_root, audio_root, packs_root, vfx_root, dir_root, chars_root):
        d.mkdir(parents=True, exist_ok=True)

    _make_dummy_job_anim(jobs_root, "job_anim65", "slash", frames_n=4)
    kit = audio_kit.create_audio_kit(
        audio_root,
        name="Slash SFX",
        prompt="crisp sword slash impact",
        category="sfx",
        engine="procedural_synth",
        variants=1,
    )
    done_kit = generate_audio_kit.run_audio_kit_generation(audio_root, kit["id"], offline=True)
    take_id = done_kit["takes"][0]["take_id"]

    roots = {
        "jobs_root": jobs_root,
        "vfx_root": vfx_root,
        "dir_kits_root": dir_root,
        "characters_root": chars_root,
    }
    target = {"target_type": "job_animation", "source_id": "job_anim65", "item_id": "slash"}

    with pytest.raises(ValueError):
        animation_timeline.get_timeline(roots, {"target_type": "invalid", "source_id": "job_anim65", "item_id": "slash"})
    with pytest.raises(ValueError):
        animation_timeline.resolve_timeline_path(roots, {"target_type": "job_animation", "source_id": "../escape", "item_id": "slash"})

    default_tl = animation_timeline.get_timeline(roots, target)
    assert default_tl["fps"] == 10.0
    assert default_tl["loop"] is True
    assert default_tl["audio_cues"] == []
    assert default_tl["boxes"] == []

    saved = animation_timeline.save_timeline(
        roots,
        target,
        {
            "fps": 14,
            "loop": False,
            "frame_durations": {"1": 1.75},
            "audio_cues": [
                {
                    "frame_index": 1,
                    "audio_kit_id": kit["id"],
                    "take_id": take_id,
                    "volume_db": -2.5,
                    "pitch_min": 0.9,
                    "pitch_max": 1.1,
                }
            ],
            "boxes": [
                {"frame_index": 1, "kind": "hitbox", "x": 0.35, "y": 0.25, "w": 0.4, "h": 0.3},
                {"frame_index": 1, "kind": "hurtbox", "x": 0.2, "y": 0.15, "w": 0.3, "h": 0.6},
            ],
        },
    )
    assert saved["fps"] == 14.0
    assert saved["loop"] is False
    assert saved["frame_durations"] == {"1": 1.75}
    assert len(saved["audio_cues"]) == 1
    assert len(saved["boxes"]) == 2

    reloaded = animation_timeline.get_timeline(roots, target)
    assert reloaded["audio_cues"][0]["audio_kit_id"] == kit["id"]
    assert reloaded["boxes"][0]["kind"] == "hitbox"

    exp = animation_timeline.export_godot4_timeline_pack(
        roots,
        target,
        audio_root,
        packs_root,
        pack_name="slash_sync",
        godot_res_root="res://game/slash",
    )
    assert exp["cues_count"] == 1
    assert exp["boxes_count"] == 2
    assert "scripts/animation_audio_sync.gd" in exp["engine_files"]

    pack_dir = packs_root / exp["pack_id"]
    events_doc = json.loads((pack_dir / "animation_events.json").read_text(encoding="utf-8"))
    assert events_doc["audio_cues"][0]["godot_res_path"].startswith("res://game/slash/audio/")
    assert (pack_dir / "scripts" / "animation_audio_sync.gd").is_file()
    assert any(p.suffix == ".import" for p in (pack_dir / "audio").iterdir())

    zip_path = packs_root / f"{exp['pack_id']}.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "animation_events.json" in names
        assert "scripts/animation_audio_sync.gd" in names
        assert "GODOT_TIMELINE_README.md" in names


def test_scene_audio_bgm_collisions_and_legacy_hydration(tmp_path: Path) -> None:
    worlds_root = tmp_path / "worlds"
    scenes_root = tmp_path / "scenes"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "characters"
    vfx_root = tmp_path / "vfx_kits"
    ui_root = tmp_path / "ui_kits"
    audio_root = tmp_path / "audio_kits"
    packs_root = tmp_path / "packs"
    for d in (worlds_root, scenes_root, jobs_root, chars_root, vfx_root, ui_root, audio_root, packs_root):
        d.mkdir(parents=True, exist_ok=True)

    wk = world_kit.create_world_kit(
        worlds_root,
        name="Dojo Courtyard",
        kit_id="dojo_courtyard",
        perspective="side_scroller",
        generate_gpu=False,
    )
    bgm = audio_kit.create_audio_kit(
        audio_root,
        name="Dojo Stage Theme",
        prompt="energetic fighting stage rock loop",
        category="music",
        engine="procedural_music",
        bpm=132,
        duration_s=4.0,
        loop=True,
        variants=1,
    )
    done_bgm = generate_audio_kit.run_audio_kit_generation(audio_root, bgm["id"], offline=True)
    take_id = done_bgm["takes"][0]["take_id"]

    sc = scene_assembler.create_scene(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        name="Dojo Arena",
        world_kit_id=wk["id"],
        audio={"bgm_kit_id": bgm["id"], "bgm_take_id": take_id, "bgm_volume_db": -3.5},
        collisions=[{"id": "floor", "kind": "solid", "x": 0, "y": 10, "w": 12, "h": 2}],
    )
    assert sc["audio"]["bgm_kit_id"] == bgm["id"]
    assert sc["audio"]["bgm_volume_db"] == -3.5
    assert len(sc["collisions"]) == 1
    assert sc["collisions"][0]["id"] == "floor"
    assert sc["collisions"][0]["kind"] == "solid"

    updated = scene_assembler.update_scene(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        sc["id"],
        {"collisions": [{"id": "plat_mid", "kind": "platform", "x": 3, "y": 5, "w": 4, "h": 1}]},
    )
    assert updated["collisions"][0]["kind"] == "platform"
    assert updated["audio"]["bgm_kit_id"] == bgm["id"]

    exp = scene_assembler.export_scene_pack(
        scenes_root,
        worlds_root,
        vfx_root,
        ui_root,
        jobs_root,
        chars_root,
        packs_root,
        sc["id"],
        target_engine="godot4",
        audio_kits_root=audio_root,
    )
    assert any(f.startswith("audio/") and f.endswith(".import") for f in exp["engine_files"])
    pack_dir = packs_root / exp["pack_id"]
    assert (pack_dir / "audio").is_dir()

    # Legacy scene JSON without "audio" or "collisions" must still hydrate cleanly
    sfile = scenes_root / sc["id"] / "scene.json"
    raw = json.loads(sfile.read_text(encoding="utf-8"))
    raw.pop("audio", None)
    raw.pop("collisions", None)
    sfile.write_text(json.dumps(raw), encoding="utf-8")
    legacy = scene_assembler.get_scene(scenes_root, sc["id"])
    assert legacy is not None
    assert legacy["audio"] == {}
    assert legacy["collisions"] == []


@pytest.mark.asyncio
async def test_ui_server_timeline_routes_and_mcp_schema_v65(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = tmp_path / "jobs"
    audio_root = tmp_path / "audio_kits"
    voices_root = tmp_path / "voice_identities"
    packs_root = tmp_path / "packs"
    vfx_root = tmp_path / "vfx_kits"
    dir_root = tmp_path / "dir_kits"
    chars_root = tmp_path / "characters"
    scenes_root = tmp_path / "scenes"
    worlds_root = tmp_path / "worlds"
    for d in (jobs_root, audio_root, voices_root, packs_root, vfx_root, dir_root, chars_root, scenes_root, worlds_root):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", audio_root)
    monkeypatch.setattr(ui_server, "VOICE_IDENTITIES_ROOT", voices_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", vfx_root)
    monkeypatch.setattr(ui_server, "DIRECTIONAL_KITS_ROOT", dir_root)
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", chars_root)
    monkeypatch.setattr(ui_server, "SCENES_ROOT", scenes_root)
    monkeypatch.setattr(ui_server, "WORLD_KITS_ROOT", worlds_root)

    _make_dummy_job_anim(jobs_root, "job_anim_ui", "kick", frames_n=4)
    kit = audio_kit.create_audio_kit(
        audio_root,
        name="Kick Impact",
        prompt="heavy martial arts kick punch",
        category="sfx",
        engine="procedural_synth",
        variants=1,
    )
    done_kit = generate_audio_kit.run_audio_kit_generation(audio_root, kit["id"], offline=True)
    take_id = done_kit["takes"][0]["take_id"]

    state = ui_server.StudioState()
    ui_app = ui_server.build_app(state)
    target = {"target_type": "job_animation", "source_id": "job_anim_ui", "item_id": "kick"}

    async with TestClient(TestServer(ui_app)) as client:
        st = await (await client.get("/api/state")).json()
        assert st["server_version"] == "0.69.0"
        assert st["schema_version"] == 69
        assert st["capabilities"]["animation_timeline"] is True
        assert st["capabilities"]["scene_audio_and_collisions"] is True

        r_get = await client.get("/api/timeline", params=target)
        assert r_get.status == 200
        assert (await r_get.json())["timeline"]["fps"] == 10.0

        r_post = await client.post(
            "/api/timeline",
            json={
                "target": target,
                "fps": 12,
                "frame_durations": {"2": 1.5},
                "audio_cues": [{"frame_index": 2, "audio_kit_id": kit["id"], "take_id": take_id}],
                "boxes": [{"frame_index": 2, "kind": "hitbox", "x": 0.4, "y": 0.3, "w": 0.35, "h": 0.3}],
            },
        )
        assert r_post.status == 200
        d_post = await r_post.json()
        assert len(d_post["timeline"]["audio_cues"]) == 1
        assert len(d_post["timeline"]["boxes"]) == 1

        r_exp = await client.post("/api/timeline/export", json={"target": target, "packName": "kick_sync"})
        assert r_exp.status == 200
        d_exp = await r_exp.json()
        assert d_exp["ok"] is True
        assert d_exp["cues_count"] == 1
        assert d_exp["boxes_count"] == 1

    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    for name in ("get_animation_timeline", "set_animation_timeline", "export_animation_timeline_pack"):
        assert name in tools
    create_props = tools["create_scene"]["inputSchema"]["properties"]
    assert "audio" in create_props
    assert "collisions" in create_props
