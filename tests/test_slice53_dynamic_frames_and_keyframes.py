"""Slice 53 suite: Dynamic 4-48f animation budgets, move-aware defaults,
multi-keyframe FLF2V chaining, adaptive sprite-sheet cols, MCP schemas, and skill guide.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import pack_spritesheet  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_wan_raw_frame_scaling_and_cols() -> None:
    targets = [4, 6, 8, 10, 12, 16, 18, 20, 24, 30, 32, 40, 48]
    for is_ph in (True, False):
        for is_flf in (False, True):
            for tf in targets:
                raw = ui_server._wan_raw_frames_for_target(tf, is_pixel_high=is_ph, is_flf=is_flf)
                assert (raw - 1) % 4 == 0, f"Invalid 4k+1 raw={raw} for tf={tf}"
                assert 13 <= raw <= 49

    # Preserve Slice 50 pixel_high exact counts + scale cleanly beyond 18f
    assert ui_server._wan_raw_frames_for_target(8, is_pixel_high=True) == 17
    assert ui_server._wan_raw_frames_for_target(12, is_pixel_high=True) == 21
    assert ui_server._wan_raw_frames_for_target(24, is_pixel_high=True) == 25
    assert ui_server._wan_raw_frames_for_target(32, is_pixel_high=True) == 33
    assert ui_server._wan_raw_frames_for_target(48, is_pixel_high=True) == 49
    assert ui_server._wan_raw_frames_for_target(16, is_pixel_high=False) == 25
    assert ui_server._wan_raw_frames_for_target(32, is_pixel_high=False) == 33
    assert ui_server._wan_raw_frames_for_target(48, is_pixel_high=False) == 49

    assert ui_server._sheet_cols_for_target_frames(8) == 4
    assert ui_server._sheet_cols_for_target_frames(16) == 4
    assert ui_server._sheet_cols_for_target_frames(20) == 6
    assert ui_server._sheet_cols_for_target_frames(36) == 6
    assert ui_server._sheet_cols_for_target_frames(40) == 8
    assert ui_server._sheet_cols_for_target_frames(48) == 8


@pytest.mark.asyncio
async def test_animate_endpoints_move_defaults_4_48_and_keyframes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = tmp_path / "jobs"
    vfx_root = tmp_path / "vfx_kits"
    proj_root = tmp_path / "projects"
    chars_root = tmp_path / "characters"
    for d in (jobs_root, vfx_root, proj_root, chars_root):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "VFX_KITS_ROOT", vfx_root)
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", proj_root)
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", chars_root)

    src_job = "20261125_010000_fighter_stills"
    src_dir = jobs_root / src_job
    src_dir.mkdir(parents=True)
    pose_files = [
        "fighter_idle.png",
        "fighter_windup.png",
        "fighter_hit1.png",
        "fighter_hit2.png",
        "fighter_finish.png",
        "fighter_k5.png",
        "fighter_k6.png",
        "fighter_k7.png",
    ]
    for idx, fn in enumerate(pose_files):
        Image.new("RGBA", (64, 64), (40 + idx * 20, 90, 180, 255)).save(src_dir / fn, "PNG")

    state = ui_server.StudioState()
    state.queue_paused = True
    app = ui_server.build_app(state)

    async with TestClient(TestServer(app)) as client:
        # 1. Move-aware defaults when targetFrames omitted
        expected_defaults = {
            "hurt": 6,
            "idle": 8,
            "walk_cycle": 10,
            "attack": 12,
            "death": 14,
            "walk_around": 16,
        }
        for preset, exp_tf in expected_defaults.items():
            res = await client.post(
                "/api/run/animate",
                json={"sourceJobId": src_job, "sourceFile": "fighter_idle.png", "preset": preset},
            )
            assert res.status == 200
            dj = await res.json()
            man = json.loads((jobs_root / dj["job_id"] / "manifest.json").read_text(encoding="utf-8"))
            assert man["animations"][0]["targetFrames"] == exp_tf
            assert man["animations"][0]["cols"] == 4

        # 2. Explicit 32f & 48f clamp + dynamic raw frames + adaptive cols
        for tf_req, exp_cols, exp_raw in ((32, 6, 33), (48, 8, 49), (99, 8, 49)):
            res = await client.post(
                "/api/run/animate",
                json={
                    "sourceJobId": src_job,
                    "sourceFile": "fighter_idle.png",
                    "preset": "attack",
                    "qualityTier": "pixel_high",
                    "targetFrames": tf_req,
                },
            )
            assert res.status == 200
            dj = await res.json()
            man = json.loads((jobs_root / dj["job_id"] / "manifest.json").read_text(encoding="utf-8"))
            anim = man["animations"][0]
            assert anim["targetFrames"] == min(48, tf_req)
            assert anim["cols"] == exp_cols
            assert anim["frames"] == exp_raw

        # 3. Multi-keyframe FLF2V attack (returns to start) vs transition_one_way (holds at end)
        r_combo = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_job,
                "sourceFile": "fighter_idle.png",
                "preset": "attack",
                "qualityTier": "pixel_high",
                "targetFrames": 36,
                "fps": 18,
                "keyframes": [
                    {"file": "fighter_windup.png", "prompt": "explosive coil anticipation"},
                    {"file": "fighter_hit1.png", "prompt": "fast rising uppercut slash"},
                    {"file": "fighter_finish.png", "prompt": "final downward slam shockwave"},
                ],
            },
        )
        assert r_combo.status == 200
        d_combo = await r_combo.json()
        m_combo = json.loads((jobs_root / d_combo["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        a_combo = m_combo["animations"][0]
        assert a_combo["chainedFlf2v"] is True
        assert a_combo["chainReturnToStart"] is True
        assert len(a_combo["keyframeChain"]) == 3
        assert (a_combo["segmentFrames"] - 1) % 4 == 0 and a_combo["segmentFrames"] <= 33
        assert a_combo["cols"] == 6

        r_oneway = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_job,
                "sourceFile": "fighter_idle.png",
                "preset": "transition_one_way",
                "keyframes": [
                    {"file": "fighter_windup.png"},
                    {"file": "fighter_finish.png"},
                ],
            },
        )
        assert r_oneway.status == 200
        d_ow = await r_oneway.json()
        m_ow = json.loads((jobs_root / d_ow["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert m_ow["animations"][0]["chainedFlf2v"] is True
        assert m_ow["animations"][0]["chainReturnToStart"] is False

        # 4. Keyframe validation rejects >6 keyframes, missing files, and traversal
        r_too_many = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_job,
                "sourceFile": "fighter_idle.png",
                "keyframes": [{"file": fn} for fn in pose_files[1:8]],
            },
        )
        assert r_too_many.status == 400

        r_missing = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_job,
                "sourceFile": "fighter_idle.png",
                "keyframes": [{"file": "does_not_exist.png"}],
            },
        )
        assert r_missing.status == 400

        r_trav = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_job,
                "sourceFile": "fighter_idle.png",
                "keyframes": [{"file": "../escape.png"}],
            },
        )
        assert r_trav.status in (400, 403)

        # 5. Heterogeneous batch with per-item targetFrames, fps, and multi-keyframe super
        r_batch = await client.post(
            "/api/run/animate/batch",
            json={
                "jobName": "sf3_moveset",
                "qualityTier": "pixel_high",
                "items": [
                    {"sourceJobId": src_job, "sourceFile": "fighter_idle.png", "preset": "idle", "targetFrames": 8, "fps": 10},
                    {
                        "sourceJobId": src_job,
                        "sourceFile": "fighter_idle.png",
                        "preset": "attack",
                        "targetFrames": 32,
                        "fps": 18,
                        "keyframes": [
                            {"file": "fighter_windup.png"},
                            {"file": "fighter_hit1.png"},
                            {"file": "fighter_hit2.png"},
                        ],
                    },
                ],
            },
        )
        assert r_batch.status == 200
        d_b = await r_batch.json()
        m_b = json.loads((jobs_root / d_b["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        a0, a1 = m_b["animations"]
        assert a0["targetFrames"] == 8 and a0["fps"] == 10 and a0["cols"] == 4
        assert a1["targetFrames"] == 32 and a1["fps"] == 18 and a1["cols"] == 6 and a1["chainedFlf2v"] is True


def test_build_chained_flf2v_segments_multi_keyframe_and_pack(tmp_path: Path) -> None:
    p_start = tmp_path / "k0.png"
    p_k1 = tmp_path / "k1.png"
    p_k2 = tmp_path / "k2.png"
    p_k3 = tmp_path / "k3.png"
    for idx, p in enumerate((p_start, p_k1, p_k2, p_k3)):
        Image.new("RGBA", (32, 32), (20 + idx * 50, 120, 200, 255)).save(p, "PNG")

    # Legacy 2-keyframe path unchanged
    segs_legacy = studio_cli.build_chained_flf2v_segments({
        "name": "slash",
        "prompt": "knight swing",
        "start_path": p_start,
        "end_path": p_k1,
        "frames": 25,
        "seed": 100,
    })
    assert len(segs_legacy) == 2
    assert segs_legacy[0]["phase"] == "strike" and segs_legacy[1]["phase"] == "recover"

    # 3-keyframe one-way chain -> 3 segments (k0->k1, k1->k2, k2->k3)
    segs_ow = studio_cli.build_chained_flf2v_segments({
        "name": "ko_fall",
        "prompt": "fighter collapses",
        "start_path": p_start,
        "end_path": p_k3,
        "keyframe_chain": [
            {"path": p_k1, "prompt": "staggers back"},
            {"path": p_k2, "prompt": "drops to knees"},
            {"path": p_k3, "prompt": "flat on mat"},
        ],
        "chain_return_to_start": False,
        "segment_frames": 17,
        "seed": 500,
    })
    assert len(segs_ow) == 3
    assert [(s["start_path"], s["end_path"]) for s in segs_ow] == [(p_start, p_k1), (p_k1, p_k2), (p_k2, p_k3)]
    assert all(s["frames"] == 17 for s in segs_ow)
    assert len({s["seed"] for s in segs_ow}) == 3
    assert "staggers back" in segs_ow[0]["prompt"] and "flat on mat" in segs_ow[2]["prompt"]

    # 3-keyframe combo with return -> 4 segments (k0->k1->k2->k3->k0)
    segs_ret = studio_cli.build_chained_flf2v_segments({
        "name": "super_combo",
        "prompt": "fighter combo",
        "start_path": p_start,
        "end_path": p_k3,
        "keyframe_chain": [
            {"path": p_k1, "prompt": "jab"},
            {"path": p_k2, "prompt": "cross"},
            {"path": p_k3, "prompt": "uppercut"},
        ],
        "chain_return_to_start": True,
        "frames": 48,
        "seed": 700,
    })
    assert len(segs_ret) == 4
    assert segs_ret[-1]["end_path"] == p_start
    assert all((s["frames"] - 1) % 4 == 0 and 9 <= s["frames"] <= 33 for s in segs_ret)

    # pack_animation supports 32 frames at cols=6 cleanly
    frames_dir = tmp_path / "raw_36"
    frames_dir.mkdir()
    for i in range(36):
        im = Image.new("RGB", (64, 64), (10 + i * 5, 160, 210))
        im.save(frames_dir / f"f_{i:04d}.png", "PNG")
    out_dir = tmp_path / "packed"
    info = pack_spritesheet.pack_animation(
        frames_dir,
        out_dir,
        "super_combo",
        cell_size=64,
        cols=6,
        fps=18,
        loop=False,
        pingpong=False,
        target_frames=32,
        cutout="none",
    )
    assert info["frameCount"] == 32
    assert len(info["frames"]) == 32
    assert info["columns"] == 6 and info["rows"] == 6
    with Image.open(out_dir / "super_combo_sheet.png") as sh:
        assert sh.size == (6 * 64, 6 * 64)
    meta = json.loads((out_dir / "super_combo_animation.json").read_text(encoding="utf-8"))
    assert meta["frameCount"] == 32 and meta["fps"] == 18


def test_mcp_schema_dispatch_and_skill_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126

    anim_props = tools["animate_sprite"]["inputSchema"]["properties"]
    assert anim_props["target_frames"]["minimum"] == 4
    assert anim_props["target_frames"]["maximum"] == 48
    assert "keyframes" in anim_props and anim_props["keyframes"]["maxItems"] == 6
    assert "return_to_start" in anim_props

    batch_props = tools["batch_animate_sprites"]["inputSchema"]["properties"]
    assert batch_props["target_frames"]["maximum"] == 48
    item_props = batch_props["items"]["items"]["properties"]
    for req_k in ("target_frames", "fps", "loop_mode", "keyframes", "return_to_start"):
        assert req_k in item_props

    captured: list[tuple[str, str, dict | None]] = []

    def _fake_http(path: str, method: str = "GET", body: dict | None = None, timeout: float = 30.0):
        captured.append((method, path, body))
        return {"ok": True, "job_id": "20261125_stub"}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)
    mcp_server._handle_tool_call(
        "animate_sprite",
        {
            "source_job_id": "j_src",
            "source_file": "idle.png",
            "preset": "attack",
            "target_frames": 36,
            "fps": 18,
            "keyframes": [
                {"file": "k1.png", "prompt": "dash"},
                {"job_id": "j_other", "file": "k2.png"},
            ],
            "return_to_start": True,
        },
    )
    assert captured[0][1] == "/api/run/animate"
    p_single = captured[0][2]
    assert p_single is not None
    assert p_single["targetFrames"] == 36 and p_single["returnToStart"] is True
    assert p_single["keyframes"] == [
        {"jobId": "j_src", "file": "k1.png", "prompt": "dash"},
        {"jobId": "j_other", "file": "k2.png"},
    ]

    mcp_server._handle_tool_call(
        "batch_animate_sprites",
        {
            "items": [
                {
                    "source_job_id": "j_src",
                    "source_file": "idle.png",
                    "preset": "attack",
                    "target_frames": 44,
                    "fps": 20,
                    "loop_mode": "auto",
                    "keyframes": [{"file": "k1.png"}, {"file": "k2.png"}],
                    "return_to_start": False,
                }
            ]
        },
    )
    p_batch = captured[1][2]
    assert p_batch is not None
    it0 = p_batch["items"][0]
    assert it0["targetFrames"] == 44 and it0["fps"] == 20 and it0["returnToStart"] is False
    assert len(it0["keyframes"]) == 2

    skill_txt = (ROOT / "skills" / "game-asset-studio" / "SKILL.md").read_text(encoding="utf-8")
    ref_txt = (ROOT / "skills" / "game-asset-studio" / "references" / "profiles_and_enums.md").read_text(encoding="utf-8")
    assert "4..48" in skill_txt and "keyframes" in skill_txt and "SF3" in skill_txt
    assert "4..48" in ref_txt and "keyframes" in ref_txt and "return_to_start" in ref_txt
