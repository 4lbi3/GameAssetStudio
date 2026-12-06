"""Slice 59 suite: atomic coalesced completion, committed wait_for_job, worn_costume, and grounded pose isolation."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import character_identity, style_guide  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_wait_for_job_missing_queue_requires_committed_artifacts(monkeypatch: pytest.MonkeyPatch) -> None:
    def _mock_factory(assets: list[dict[str, Any]], summary: dict[str, Any] | None):
        def _fake_http(path: str, method: str = "GET", body: Any = None) -> Any:
            if path.startswith("/api/job_state"):
                return {
                    "job": {"running": False, "job_id": None, "stage": "idle"},
                    "queue": {"paused": False, "items": []},
                    "queried_item": None,
                }
            if path.startswith("/api/job_assets/"):
                return {"assets": assets, "summary": summary, "review_counts": {}, "log_tail": []}
            raise AssertionError(f"Unexpected path: {path}")

        return _fake_http

    # Existing raw/pending image without committed batch_summary.json -> incomplete!
    monkeypatch.setattr(
        mcp_server,
        "_http_json",
        _mock_factory(
            assets=[{"id": "still:pose", "file": "pose.png", "status": "ready"}],
            summary=None,
        ),
    )
    res_no_sum = mcp_server._handle_tool_call("wait_for_job", {"job_id": "missing_q_job", "timeout_s": 5})
    assert res_no_sum["ok"] is False
    assert res_no_sum["completed"] is False
    assert res_no_sum["status"] == "incomplete"

    # Existing summary + still-pending asset -> incomplete!
    monkeypatch.setattr(
        mcp_server,
        "_http_json",
        _mock_factory(
            assets=[{"id": "still:pose", "file": "pose.png", "status": "pending"}],
            summary={"stills": [{"name": "pose"}]},
        ),
    )
    res_pending = mcp_server._handle_tool_call("wait_for_job", {"job_id": "missing_q_job", "timeout_s": 5})
    assert res_pending["ok"] is False
    assert res_pending["completed"] is False
    assert res_pending["status"] == "incomplete"

    # Non-empty summary AND all assets ready -> complete!
    monkeypatch.setattr(
        mcp_server,
        "_http_json",
        _mock_factory(
            assets=[{"id": "still:pose", "file": "pose.png", "status": "ready"}],
            summary={"stills": [{"name": "pose"}]},
        ),
    )
    res_ready = mcp_server._handle_tool_call("wait_for_job", {"job_id": "missing_q_job", "timeout_s": 5})
    assert res_ready["ok"] is True
    assert res_ready["completed"] is True
    assert res_ready["status"] == "complete"


@pytest.mark.asyncio
async def test_coalesced_anim_commits_summary_and_qa_before_marking_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir(parents=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")

    items: list[dict[str, Any]] = []
    for idx in (1, 2):
        jid = f"20261126_09000{idx}_anim_{idx}"
        jdir = jobs_root / jid
        jdir.mkdir(parents=True)
        mpath = jdir / "manifest.json"
        spath = jdir / "batch_summary.json"
        mpath.write_text(
            json.dumps({"animDefaults": {}, "animations": [{"name": f"hero_move_{idx}"}]}),
            encoding="utf-8",
        )
        items.append({
            "job_id": jid,
            "project_id": "proj_anim_coalesce",
            "kind": "animations",
            "items_total": 1,
            "manifest_path": str(mpath),
            "summary_path": str(spath),
            "extra_args": ["--two-phase-wan", "--no-async-cutout"],
            "status": "queued",
            "created_at": float(idx),
            "started_at": None,
            "ended_at": None,
            "exit_code": None,
            "error": None,
        })

    state = ui_server.StudioState()
    state.queue_items = items
    state.queue_paused = False
    state.queue_event.set()

    qa_called_for: list[str] = []
    observed_when_complete_saved: list[tuple[str, bool, bool]] = []

    async def _fake_warm(self, jid: str, batch_args: list[str], *, keep_running: bool = False) -> bool:
        sum_idx = batch_args.index("--summary-out") + 1
        sum_out = Path(batch_args[sum_idx])
        sum_out.write_text(
            json.dumps({
                "animations": [
                    {"name": "hero_move_1", "status": "ready"},
                    {"name": "hero_move_2", "status": "ready"},
                ]
            }),
            encoding="utf-8",
        )
        self.job["exit_code"] = 0
        self.job["stage"] = "complete"
        self.job["error"] = None
        state.queue_paused = True  # Stop loop after processing first coalesced batch
        return True

    async def _spy_save(self) -> None:
        for it in self.queue_items:
            if it.get("status") == "complete":
                jid = str(it["job_id"])
                observed_when_complete_saved.append(
                    (jid, Path(it["summary_path"]).is_file(), jid in qa_called_for)
                )

    monkeypatch.setattr(ui_server.StudioState, "_run_via_warm_worker", _fake_warm)
    monkeypatch.setattr(ui_server.StudioState, "_save_queue_state_async", _spy_save)
    monkeypatch.setattr(
        ui_server.asset_qa,
        "run_job_qa_sync",
        lambda jdir, assets, ref_hero_path=None, force=False: qa_called_for.append(Path(jdir).name) or {},
    )

    task = asyncio.create_task(state.queue_worker_loop())
    await asyncio.sleep(0.25)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(observed_when_complete_saved) >= 2
    for jid, has_summary, qa_ran in observed_when_complete_saved:
        assert has_summary is True, f"{jid} marked complete before batch_summary.json written"
        assert qa_ran is True, f"{jid} marked complete before QA finished"


def test_prop_head_nouns_stay_held_and_worn_costume_supported(tmp_path: Path) -> None:
    hero = tmp_path / "sally.png"
    Image.new("RGBA", (32, 32), (220, 60, 140, 255)).save(hero, "PNG")

    rec = character_identity.save_character_identity(
        tmp_path,
        {
            "character_id": "nan_sally",
            "display_name": "Nan Sally",
            "equipment": ["wooden coat hanger", "clothing rack", "pink handbag"],
            "worn_costume": ["pink charity apron", "black t-shirt"],
            "anatomy_traits": ["cheerful glasses-wearing woman"],
        },
        hero,
    )
    assert rec["worn_costume"] == ["pink charity apron", "black t-shirt"]

    prompts, _neg = character_identity.build_identity_pose_prompts(rec, ["punch_strike"])
    punch = prompts["punch_strike"].lower()
    assert "actively wielding and keeping wooden coat hanger and clothing rack and pink handbag clearly visible in the hands" in punch
    assert "wearing pink charity apron and black t-shirt cleanly intact" in punch

    pos_suf, _neg_suf = character_identity.build_identity_anim_prompt_suffix(rec)
    assert "always keep wooden coat hanger, clothing rack in hand" in pos_suf.lower()
    assert "keep wearing pink charity apron, black t-shirt intact" in pos_suf.lower()

    # Fallback heuristic still keeps standalone garment in worn without breaking prop head nouns
    held_only, worn_only = character_identity._partition_equipment_items(["wooden coat hanger", "red apron"])
    assert held_only == ["wooden coat hanger"]
    assert worn_only == ["red apron"]

    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    assert "worn_costume" in tools["save_character_identity"]["inputSchema"]["properties"]


def test_grounded_human_poses_omit_floating_object_directive() -> None:
    proj = {
        "id": "sf4_proj",
        "name": "SF4 Test",
        "perspective": "2d_side",
        "style_guide": {
            "enabled": True,
            "art_direction": "Street Fighter IV painted ink fighter",
            "line_style": "crisp_dark_ink",
            "shading_style": "painted",
            "subject_rules": {"human": "expressive sumi-e ink shading"},
        },
    }
    d_crouch = style_guide.compile_style_directives(
        proj,
        asset_category="still",
        subject_type="human",
        subject_prompt="crouching fighter low guard with feet planted firmly on floor",
    )
    sfx_crouch = d_crouch["positive_suffix"].lower()
    assert "floating cleanly in empty open air" not in sfx_crouch
    assert "single isolated character" in sfx_crouch

    d_prop = style_guide.compile_style_directives(
        proj,
        asset_category="world_prop",
        subject_prompt="heavy stainless serving pot",
    )
    assert "floating cleanly in empty open air" in d_prop["positive_suffix"].lower()


@pytest.mark.asyncio
async def test_coalesced_anim_fails_when_qa_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir(parents=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")

    items: list[dict[str, Any]] = []
    for idx in (1, 2):
        jid = f"20261126_09100{idx}_qa_fail_{idx}"
        jdir = jobs_root / jid
        jdir.mkdir(parents=True)
        mpath = jdir / "manifest.json"
        spath = jdir / "batch_summary.json"
        mpath.write_text(
            json.dumps({"animDefaults": {}, "animations": [{"name": f"hero_qa_{idx}"}]}),
            encoding="utf-8",
        )
        items.append({
            "job_id": jid,
            "project_id": "proj_anim_coalesce",
            "kind": "animations",
            "items_total": 1,
            "manifest_path": str(mpath),
            "summary_path": str(spath),
            "extra_args": ["--two-phase-wan", "--no-async-cutout"],
            "status": "queued",
            "created_at": float(idx),
            "started_at": None,
            "ended_at": None,
            "exit_code": None,
            "error": None,
        })

    state = ui_server.StudioState()
    state.queue_items = items
    state.queue_paused = False
    state.queue_event.set()

    async def _fake_warm(self, jid: str, batch_args: list[str], *, keep_running: bool = False) -> bool:
        sum_out = Path(batch_args[batch_args.index("--summary-out") + 1])
        sum_out.write_text(
            json.dumps({
                "animations": [
                    {"name": "hero_qa_1", "status": "ready"},
                    {"name": "hero_qa_2", "status": "ready"},
                ]
            }),
            encoding="utf-8",
        )
        self.job["exit_code"] = 0
        self.job["stage"] = "complete"
        self.job["error"] = None
        state.queue_paused = True
        return True

    def _qa_raises(jdir, assets, ref_hero_path=None, force=False):
        if Path(jdir).name.endswith("_2"):
            raise RuntimeError("QA exploded")
        return {}

    monkeypatch.setattr(ui_server.StudioState, "_run_via_warm_worker", _fake_warm)
    monkeypatch.setattr(ui_server.asset_qa, "run_job_qa_sync", _qa_raises)

    task = asyncio.create_task(state.queue_worker_loop())
    await asyncio.sleep(0.25)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert items[0]["status"] == "complete"
    assert Path(items[0]["summary_path"]).is_file()
    assert items[1]["status"] == "failed"
    assert "Post-generation QA failed" in str(items[1]["error"])
    assert not Path(items[1]["summary_path"]).exists()


@pytest.mark.asyncio
async def test_coalesced_anim_fails_when_expected_clip_missing_from_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir(parents=True)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")

    items: list[dict[str, Any]] = []
    for idx in (1, 2):
        jid = f"20261126_09200{idx}_miss_{idx}"
        jdir = jobs_root / jid
        jdir.mkdir(parents=True)
        mpath = jdir / "manifest.json"
        spath = jdir / "batch_summary.json"
        mpath.write_text(
            json.dumps({"animDefaults": {}, "animations": [{"name": f"hero_miss_{idx}"}]}),
            encoding="utf-8",
        )
        items.append({
            "job_id": jid,
            "project_id": "proj_anim_coalesce",
            "kind": "animations",
            "items_total": 1,
            "manifest_path": str(mpath),
            "summary_path": str(spath),
            "extra_args": ["--two-phase-wan", "--no-async-cutout"],
            "status": "queued",
            "created_at": float(idx),
            "started_at": None,
            "ended_at": None,
            "exit_code": None,
            "error": None,
        })

    state = ui_server.StudioState()
    state.queue_items = items
    state.queue_paused = False
    state.queue_event.set()

    async def _fake_warm(self, jid: str, batch_args: list[str], *, keep_running: bool = False) -> bool:
        sum_out = Path(batch_args[batch_args.index("--summary-out") + 1])
        # Only hero_miss_1 produced; hero_miss_2 omitted
        sum_out.write_text(
            json.dumps({"animations": [{"name": "hero_miss_1", "status": "ready"}]}),
            encoding="utf-8",
        )
        self.job["exit_code"] = 0
        self.job["stage"] = "complete"
        self.job["error"] = None
        state.queue_paused = True
        return True

    monkeypatch.setattr(ui_server.StudioState, "_run_via_warm_worker", _fake_warm)
    monkeypatch.setattr(ui_server.asset_qa, "run_job_qa_sync", lambda jdir, assets, ref_hero_path=None, force=False: {})

    task = asyncio.create_task(state.queue_worker_loop())
    await asyncio.sleep(0.25)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert items[0]["status"] == "complete"
    assert Path(items[0]["summary_path"]).is_file()
    assert items[1]["status"] == "failed"
    assert "Missing expected animation clip" in str(items[1]["error"])
    assert not Path(items[1]["summary_path"]).exists()
