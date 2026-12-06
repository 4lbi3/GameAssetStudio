"""Slice 54 regression suite: Coalesced Wan/VFX batch crash fix, queue worker exception
resilience, cancel_active on stuck jobs, world_prop style-ref isolation, Style Bible limits,
ko_knockdown stance cleanup, directional opposite-facing QA, and wait_for_job timeout default.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any
import uuid

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import directional_character, projects, style_guide  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


@pytest.mark.asyncio
async def test_coalesced_anim_execution_resilience_and_stuck_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ui_server.uuid is uuid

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

    src_job = "20261125_020000_src"
    (jobs_root / src_job).mkdir(parents=True)
    Image.new("RGBA", (64, 64), (200, 80, 40, 255)).save(jobs_root / src_job / "hero.png", "PNG")

    state = ui_server.StudioState()
    state.queue_paused = True
    app = ui_server.build_app(state)

    # 1. Mock worker execution: write merged batch summary so two queued animations coalesce and complete
    exec_calls: list[tuple[str, list[str]]] = []

    async def _fake_warm(self_state: ui_server.StudioState, job_id: str, batch_args: list[str], *, keep_running: bool = False) -> bool:
        exec_calls.append((job_id, list(batch_args)))
        manifest_p = Path(batch_args[0])
        summary_p = Path(batch_args[batch_args.index("--summary-out") + 1])
        mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
        summary_p.parent.mkdir(parents=True, exist_ok=True)
        summary_p.write_text(
            json.dumps({
                "wall_total_s": 2.5,
                "anims_count": len(mdata.get("animations") or []),
                "animations": [
                    {"name": a["name"], "status": "ok", "gen_s": 1.0, "pack_s": 0.2, "total_s": 1.2}
                    for a in (mdata.get("animations") or [])
                ],
            }),
            encoding="utf-8",
        )
        self_state.job["exit_code"] = 0
        self_state.job["error"] = None
        if not keep_running:
            self_state.job["running"] = False
        return True

    monkeypatch.setattr(ui_server.StudioState, "_run_via_warm_worker", _fake_warm)

    async with TestClient(TestServer(app)) as client:
        r1 = await client.post("/api/run/animate", json={"sourceJobId": src_job, "sourceFile": "hero.png", "preset": "idle", "jobName": "mob_a"})
        r2 = await client.post("/api/run/animate", json={"sourceJobId": src_job, "sourceFile": "hero.png", "preset": "attack", "jobName": "mob_b"})
        assert r1.status == 200 and r2.status == 200
        j1 = (await r1.json())["job_id"]
        j2 = (await r2.json())["job_id"]

        state.queue_paused = False
        state.queue_event.set()
        worker_task = asyncio.create_task(state.queue_worker_loop())
        try:
            for _ in range(80):
                st_by_id = {it["job_id"]: it["status"] for it in state.queue_items}
                if st_by_id.get(j1) == "complete" and st_by_id.get(j2) == "complete" and not state.job["running"]:
                    break
                await asyncio.sleep(0.05)
            st_by_id = {it["job_id"]: it["status"] for it in state.queue_items}
            assert st_by_id[j1] == "complete" and st_by_id[j2] == "complete"
            assert state.job["running"] is False
            assert len(exec_calls) == 1  # Coalesced into 1 combined batch without NameError!

            # 2. If an unexpected exception occurs during a job, worker survives and runs the next queued job
            raise_first = {"flag": True}

            async def _flaky_warm(self_state: ui_server.StudioState, job_id: str, batch_args: list[str], *, keep_running: bool = False) -> bool:
                if raise_first["flag"]:
                    raise_first["flag"] = False
                    raise RuntimeError("simulated worker boom")
                self_state.job["exit_code"] = 0
                self_state.job["error"] = None
                if not keep_running:
                    self_state.job["running"] = False
                return True

            monkeypatch.setattr(ui_server.StudioState, "_run_via_warm_worker", _flaky_warm)
            r_fail = await client.post("/api/run/animate", json={"sourceJobId": src_job, "sourceFile": "hero.png", "preset": "idle", "jobName": "boom_job"})
            assert r_fail.status == 200
            j_fail = (await r_fail.json())["job_id"]
            for _ in range(80):
                st_by_id = {it["job_id"]: it["status"] for it in state.queue_items}
                if st_by_id.get(j_fail) == "failed" and not state.job["running"]:
                    break
                await asyncio.sleep(0.05)

            r_ok = await client.post("/api/run/animate", json={"sourceJobId": src_job, "sourceFile": "hero.png", "preset": "hurt", "jobName": "ok_job"})
            assert r_ok.status == 200
            j_ok = (await r_ok.json())["job_id"]
            for _ in range(80):
                st_by_id = {it["job_id"]: it["status"] for it in state.queue_items}
                if st_by_id.get(j_ok) == "complete" and not state.job["running"]:
                    break
                await asyncio.sleep(0.05)
            assert not worker_task.done()
            st_by_id = {it["job_id"]: it["status"] for it in state.queue_items}
            assert st_by_id[j_fail] == "failed"
            assert st_by_id[j_ok] == "complete"
            assert state.job["running"] is False
        finally:
            worker_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await worker_task

        # 3. cancel_active clears a stuck non-process running job cleanly
        state.queue_items.append({
            "job_id": "20261125_stuck_test",
            "kind": "animations",
            "items_total": 4,
            "manifest_path": str(jobs_root / "m.json"),
            "summary_path": str(jobs_root / "s.json"),
            "extra_args": [],
            "status": "running",
            "created_at": 1.0,
            "started_at": 1.0,
            "ended_at": None,
            "exit_code": None,
            "error": None,
        })
        state.active_proc = None
        state.job["running"] = True
        state.job["job_id"] = "20261125_stuck_test"

        rc = await client.post("/api/cancel", json={"cancelAll": True})
        assert rc.status == 200
        assert state.job["running"] is False
        stuck_item = next(it for it in state.queue_items if it["job_id"] == "20261125_stuck_test")
        assert stuck_item["status"] == "cancelled"


@pytest.mark.asyncio
async def test_world_prop_ref_isolation_guardrail_limit_and_ko_stance_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = tmp_path / "jobs"
    proj_root = tmp_path / "projects"
    chars_root = tmp_path / "characters"
    worlds_root = tmp_path / "worlds"
    for d in (jobs_root, proj_root, chars_root, worlds_root):
        d.mkdir(parents=True, exist_ok=True)

    # 1. negative_guardrails accepts 520 chars (up to 600); subject_rules accepts up to 320
    long_neg = ("indoor furniture, blurry, extra limbs, " * 14).strip()[:520]
    norm = style_guide.normalize_style_guide({
        "negative_guardrails": long_neg,
        "subject_rules": {"creature": "quadruped monster, standing on four paws, vibrant elemental markings"},
    })
    assert len(norm["negative_guardrails"]) == len(long_neg)
    assert style_guide.strip_standing_stance_clauses(norm["subject_rules"]["creature"]) == "quadruped monster, vibrant elemental markings"

    # 2. Pinned creature/hero ref does NOT leak into world_prop unless role is environment
    hero_job = "20261125_030000_voltcrest"
    (jobs_root / hero_job).mkdir()
    hero_png = jobs_root / hero_job / "voltcrest_hero.png"
    env_png = jobs_root / hero_job / "meadow_tree_ref.png"
    Image.new("RGBA", (64, 64), (40, 120, 230, 255)).save(hero_png, "PNG")
    Image.new("RGBA", (64, 64), (50, 160, 60, 255)).save(env_png, "PNG")

    roots = {
        "projects_root": proj_root,
        "jobs_root": jobs_root,
        "chars_root": chars_root,
        "worlds_root": worlds_root,
    }
    proj = projects.create_project(
        proj_root,
        name="Isolation Test",
        project_id="iso_proj",
        perspective="top_down",
        style_guide={
            "art_direction": "16-bit pixel RPG art",
            "shading_style": "pixel_clustered",
            "line_style": "pixel_outline",
            "outline_px": 1,
            "subject_rules": {"creature": "four-legged beast, standing on four paws, dynamic silhouette"},
        },
        references=[
            {"id": "ref_hero", "role": "style", "job_id": hero_job, "filename": "voltcrest_hero.png"},
            {"id": "ref_char", "role": "character", "job_id": hero_job, "filename": "voltcrest_hero.png"},
        ],
    )
    d_still = style_guide.compile_style_directives(proj, asset_category="still", roots=roots, subject_type="creature")
    d_prop_no_env = style_guide.compile_style_directives(proj, asset_category="world_prop", roots=roots)
    assert len(d_still["reference_paths"]) == 1
    assert d_prop_no_env["reference_paths"] == []

    proj["references"].append({"id": "ref_env", "role": "environment", "job_id": hero_job, "filename": "meadow_tree_ref.png"})
    d_prop_env = style_guide.compile_style_directives(proj, asset_category="world_prop", roots=roots)
    assert [Path(p).name for p in d_prop_env["reference_paths"]] == ["meadow_tree_ref.png"]

    # 3. /api/run/character_kit strips "standing on four paws" from ko_knockdown while preserving attack_pose
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", proj_root)
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", chars_root)

    state = ui_server.StudioState()
    state.queue_paused = True
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        res = await client.post(
            "/api/run/character_kit",
            json={
                "sourceJobId": hero_job,
                "sourceFile": "voltcrest_hero.png",
                "projectId": "iso_proj",
                "subjectType": "creature",
                "poses": ["attack_pose", "ko_knockdown"],
                "autoPoseGuide": False,
            },
        )
        assert res.status == 200
        dj = await res.json()
        man = json.loads((jobs_root / dj["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        by_role = {f["poseRole"]: f["prompt"] for f in man["fusions"]}
        assert "standing on four paws" in by_role["attack_pose"].lower()
        assert "standing on four paws" not in by_role["ko_knockdown"].lower()


def _draw_asymmetric_fighter(
    path: Path,
    *,
    facing: str = "e",
    face_front: bool = True,
    pose_shift: int = 0,
) -> None:
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if facing in ("e", "w"):
        # Distinct asymmetric side profile so e vs w flip has high MAD vs unflipped
        body_x0 = 48 + pose_shift if facing == "e" else 34 - pose_shift
        d.rectangle((body_x0, 44, body_x0 + 44, 110), fill=(50, 120, 75, 255))
        head_x = (60, 102) if facing == "e" else (26, 68)
        d.ellipse((head_x[0], 14, head_x[1], 50), fill=(210, 165, 130, 255))
        # Large protruding visor/cap brim + weapon clearly on facing side
        if facing == "e":
            d.polygon([(92, 24), (124, 34), (92, 42)], fill=(235, 70, 50, 255))
            d.rectangle((90, 56, 122, 74), fill=(220, 200, 70, 255))
        else:
            d.polygon([(36, 24), (4, 34), (36, 42)], fill=(235, 70, 50, 255))
            d.rectangle((6, 56, 38, 74), fill=(220, 200, 70, 255))
    elif face_front:
        # Wide South front stance with bright peach face & eyes in top band
        d.rectangle((38, 46, 90, 114), fill=(50, 125, 80, 255))
        d.ellipse((42, 12, 86, 50), fill=(235, 190, 155, 255))
        d.rectangle((50, 24, 58, 32), fill=(20, 25, 35, 255))
        d.rectangle((70, 24, 78, 32), fill=(20, 25, 35, 255))
        d.rectangle((24, 52, 38, 92), fill=(195, 130, 65, 255))
    else:
        # Distinct North back-view: darker hair cap + brown backpack across back, zero face pixels
        d.rectangle((40, 44, 88, 110), fill=(35, 70, 48, 255))
        d.ellipse((44, 14, 84, 48), fill=(42, 32, 28, 255))
        d.rectangle((44, 48, 84, 88), fill=(135, 82, 42, 255))
    im.save(path, "PNG")


def test_directional_qa_catches_same_facing_ew_and_ns_face_collapse(tmp_path: Path) -> None:
    def _run_case(case_dir: Path, *, ew_same: bool = False, ns_same: bool = False) -> dict[str, Any]:
        case_dir.mkdir(parents=True, exist_ok=True)
        files = {
            "s": case_dir / "s.png",
            "w": case_dir / "w.png",
            "n": case_dir / "n.png",
            "e": case_dir / "e.png",
        }
        _draw_asymmetric_fighter(files["s"], facing="s", face_front=True)
        _draw_asymmetric_fighter(files["w"], facing="w")
        _draw_asymmetric_fighter(files["n"], facing="s" if ns_same else "n", face_front=ns_same)
        _draw_asymmetric_fighter(files["e"], facing="w" if ew_same else "e")
        kit = {
            "id": case_dir.name,
            "name": case_dir.name,
            "direction_mode": "4dir",
            "directions_list": ["s", "w", "n", "e"],
            "cell_size": 128,
            "identity": {"species_archetype": "human ranger"},
            "directions": [
                {"direction": d, "file": f"{d}.png", "source_kind": "ai_generated"}
                for d in ("s", "w", "n", "e")
            ],
            "clips": [],
        }
        return directional_character.run_directional_character_qa(case_dir, kit)["qa_summary"]

    qa_clean = _run_case(tmp_path / "clean_4dir")
    assert "same_facing_e_w" not in qa_clean["flags"]
    assert "north_south_face_collapse" not in qa_clean["flags"]
    assert qa_clean["avg_score"] >= 90

    qa_ew = _run_case(tmp_path / "broken_ew", ew_same=True)
    assert "same_facing_e_w" in qa_ew["flags"]
    assert qa_ew["avg_score"] <= 80

    qa_ns = _run_case(tmp_path / "broken_ns", ns_same=True)
    assert "north_south_face_collapse" in qa_ns["flags"]
    assert qa_ns["avg_score"] <= 80


def test_wait_for_job_default_timeout_and_skill_parity() -> None:
    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    assert tools["wait_for_job"]["inputSchema"]["properties"]["timeout_s"]["default"] == 120

    skill_txt = (ROOT / "skills" / "game-asset-studio" / "SKILL.md").read_text(encoding="utf-8")
    ref_txt = (ROOT / "skills" / "game-asset-studio" / "references" / "profiles_and_enums.md").read_text(encoding="utf-8")
    assert "timeout_s=120" in skill_txt
    assert "same_facing_e_w" in skill_txt
    assert "timeout_s=120" in ref_txt
    assert "up to `600` chars" in ref_txt
