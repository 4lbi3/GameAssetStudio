"""Slice 66 tests: Custom COCO-18 Interactive Pose-to-Generation/Animation, Scene Visual Collisions & Playtest Physics."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import audio_kit, pose_control, scene_assembler, world_kit  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def _make_dummy_still(jobs_root: Path, job_id: str = "job_hero66", filename: str = "hero_rgba_00001.png") -> None:
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((96, 48, 160, 224), fill=(90, 140, 220, 255))
    im.save(jdir / filename, "PNG")
    (jdir / "manifest.json").write_text(json.dumps({"jobId": job_id}), encoding="utf-8")


def test_pose_control_custom_joints_and_sequence(tmp_path: Path) -> None:
    # 1. Normalized [0..1] 13-joint UI format with pelvis -> derives l_hip / r_hip and scales to 512
    ui_joints = {
        "head": [0.52, 0.16],
        "neck": [0.51, 0.27],
        "pelvis": [0.48, 0.54],
        "l_shoulder": [0.40, 0.30],
        "l_elbow": [0.30, 0.36],
        "l_hand": [0.22, 0.28],
        "r_shoulder": [0.60, 0.28],
        "r_elbow": [0.74, 0.22],
        "r_hand": [0.85, 0.08],
        "l_knee": [0.40, 0.72],
        "l_foot": [0.35, 0.90],
        "r_knee": [0.62, 0.70],
        "r_foot": [0.68, 0.90],
    }
    norm = pose_control.normalize_custom_pose_joints(ui_joints)
    assert set(norm) == {
        "head", "neck", "r_sh", "r_el", "r_wr", "l_sh", "l_el", "l_wr",
        "r_hip", "r_kn", "r_an", "l_hip", "l_kn", "l_an",
    }
    assert norm["r_wr"][0] == pytest.approx(0.85 * 512.0, abs=0.5)
    assert norm["r_wr"][1] == pytest.approx(0.08 * 512.0, abs=0.5)
    assert norm["l_hip"][0] < norm["r_hip"][0]

    # 2. Clamping extreme coordinates in 512 space
    clamped = pose_control.normalize_custom_pose_joints({"head": [-100.0, 900.0], "r_wr": [420.0, 120.0]})
    assert clamped["head"] == (8.0, 504.0)
    assert clamped["r_wr"] == (420.0, 120.0)

    # 3. Single custom keyframe interpolates idle -> custom -> idle in both OpenPose & depth
    seq_open = pose_control.render_custom_pose_sequence(
        [ui_joints],
        tmp_path / "openpose_single",
        frame_count=9,
        width=256,
        height=256,
        facing="e",
        style="openpose",
    )
    assert len(seq_open) == 9
    assert all(p.is_file() for p in seq_open)
    with Image.open(seq_open[0]) as im0:
        assert im0.size == (256, 256)

    # 4. Multi-keyframe via render_action_pose_sequence delegation + mirroring + depth
    seq_depth = pose_control.render_action_pose_sequence(
        "custom_uppercut",
        tmp_path / "depth_multi",
        frame_count=7,
        width=256,
        height=256,
        facing="w",
        style="depth",
        custom_pose_keyframes=[
            {"t": 0.0, "joints": ui_joints},
            {"t": 1.0, "joints": {"r_wr": [0.90, 0.15]}},
        ],
    )
    assert len(seq_depth) == 7
    assert all(p.is_file() for p in seq_depth)


@pytest.mark.asyncio
async def test_ui_server_custom_pose_endpoints_and_scene_collisions(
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
    ui_root = tmp_path / "ui_kits"
    for d in (jobs_root, audio_root, voices_root, packs_root, vfx_root, dir_root, chars_root, scenes_root, worlds_root, ui_root):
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

    _make_dummy_still(jobs_root, "job_hero66", "hero_rgba_00001.png")
    wk = world_kit.create_world_kit(worlds_root, name="Arena", kit_id="arena66", perspective="side_scroller", generate_gpu=False)
    sc = scene_assembler.create_scene(
        scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root,
        name="Collider Arena", world_kit_id=wk["id"],
    )

    state = ui_server.StudioState()
    async def _fake_enqueue(**kwargs):
        return {"queued": True, "job_id": kwargs.get("job_id"), "position": 1}
    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)

    ui_app = ui_server.build_app(state)
    joints = {"head": [0.5, 0.16], "r_hand": [0.85, 0.12], "r_shoulder": [0.58, 0.28], "pelvis": [0.48, 0.54]}

    async with TestClient(TestServer(ui_app)) as client:
        st = await (await client.get("/api/state")).json()
        assert st["server_version"] == "0.69.0"
        assert st["schema_version"] == 69
        assert st["capabilities"]["custom_pose_skeleton"] is True
        assert st["capabilities"]["scene_collision_painter"] is True

        # 1. /api/pose/render_preview
        r_prev = await client.post("/api/pose/render_preview", json={"joints": joints, "style": "openpose", "width": 128, "height": 128})
        assert r_prev.status == 200
        d_prev = await r_prev.json()
        assert d_prev["ok"] is True
        assert len(d_prev["png_b64"]) > 100
        assert "r_wr" in d_prev["joints_512"]

        # 2. /api/run/character_kit with poseJoints
        r_kit = await client.post(
            "/api/run/character_kit",
            json={
                "sourceJobId": "job_hero66",
                "sourceFile": "hero_rgba_00001.png",
                "poses": ["attack_pose"],
                "poseJoints": joints,
                "tier": "fast8",
            },
        )
        assert r_kit.status == 200
        kit_jid = (await r_kit.json())["job_id"]
        kit_dir = jobs_root / kit_jid
        assert (kit_dir / "custom_pose_joints.json").is_file()
        assert (kit_dir / "_custom_pose_guide.png").is_file()
        kit_man = json.loads((kit_dir / "manifest.json").read_text(encoding="utf-8"))
        assert kit_man["fusions"][0]["customPoseJoints"]["r_hand"] == [0.85, 0.12]
        assert kit_man["fusions"][0]["poseGuide"].endswith("_custom_pose_guide.png")

        # 3. /api/run/animate with customPoseJoints
        r_anim = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": "job_hero66",
                "sourceFile": "hero_rgba_00001.png",
                "preset": "attack",
                "customPoseJoints": joints,
            },
        )
        assert r_anim.status == 200
        anim_jid = (await r_anim.json())["job_id"]
        anim_dir = jobs_root / anim_jid
        assert (anim_dir / "custom_pose_keyframes.json").is_file()
        anim_man = json.loads((anim_dir / "manifest.json").read_text(encoding="utf-8"))
        assert len(anim_man["animations"][0]["customPoseKeyframes"]) == 1

        # 4. PATCH /api/scenes/{id} with painted collisions
        r_sc = await client.patch(
            f"/api/scenes/{sc['id']}",
            json={
                "collisions": [
                    {"id": "plat_1", "kind": "platform", "x": 2, "y": 5, "w": 4, "h": 1},
                    {"id": "spikes", "kind": "hazard", "x": 6, "y": 7, "w": 2, "h": 1},
                ],
                "audio": {"bgm_kit_id": "boss_bgm", "bgm_volume_db": -2.5},
            },
        )
        assert r_sc.status == 200
        d_sc = (await r_sc.json())["scene"]
        assert len(d_sc["collisions"]) == 2
        assert d_sc["collisions"][0]["kind"] == "platform"
        assert d_sc["audio"]["bgm_kit_id"] == "boss_bgm"


def test_mcp_schema_v66_and_skill_parity() -> None:
    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    assert "pose_joints" in tools["generate_character_kit"]["inputSchema"]["properties"]
    anim_props = tools["animate_sprite"]["inputSchema"]["properties"]
    assert "custom_pose_joints" in anim_props
    assert "custom_pose_keyframes" in anim_props

    repo_skill = STUDIO_ROOT / "skills" / "game-asset-studio" / "SKILL.md"
    txt = repo_skill.read_text(encoding="utf-8")
    assert "custom_pose_skeleton" in txt
    assert "scene_collision_painter" in txt
    repo_sha = hashlib.sha256(repo_skill.read_bytes()).hexdigest()
    if os.environ.get("STUDIO_CHECK_LOCAL_SKILL_MIRRORS") == "1":
        for mirror in (
            Path.home() / ".gemini" / "config" / "skills" / "game-asset-studio" / "SKILL.md",
            Path.home() / ".codex" / "skills" / "game-asset-studio" / "SKILL.md",
        ):
            if mirror.is_file():
                assert hashlib.sha256(mirror.read_bytes()).hexdigest() == repo_sha
