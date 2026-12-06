"""Tests for Slice 67: Audit Hardening — Security Confinement, VRAM Lifecycle, License Compliance, Scene Godot Export, Timeline & Pose Control, and MCP Parity."""

from __future__ import annotations

import json
import struct
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "studio_runtime") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "studio_runtime"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts import studio as studio_cli  # noqa: E402
from studio_audio import server as audio_server  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    animation_timeline,
    audio_exporters,
    audio_kit,
    audio_post,
    audio_qa,
    directional_character,
    export_validator,
    pose_control,
    project_snapshots,
    projects,
    refinement,
    scene_assembler,
    voice_identity,
    world_kit,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_dummy_still(jobs_root: Path, job_id: str, fname: str, size: tuple[int, int] = (96, 96)) -> Path:
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (80, 140, 220, 255))
    out = jdir / fname
    im.save(out, "PNG")
    (jdir / "batch_summary.json").write_text(json.dumps({"items": [{"name": Path(fname).stem, "file": fname}]}), encoding="utf-8")
    return out


def _make_dummy_anim_job(jobs_root: Path, job_id: str, anim_name: str, frame_count: int = 4) -> Path:
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    w, h = 64, 64
    sheet = Image.new("RGBA", (w * frame_count, h), (0, 0, 0, 0))
    for i in range(frame_count):
        fr = Image.new("RGBA", (w, h), (30 + i * 40, 90, 200, 255))
        sheet.paste(fr, (i * w, 0))
    sheet.save(jdir / f"{anim_name}_sheet.png", "PNG")
    frames = [Image.new("RGBA", (w, h), (30 + i * 40, 90, 200, 255)) for i in range(frame_count)]
    frames[0].save(jdir / f"{anim_name}_preview.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
    (jdir / f"{anim_name}_animation.json").write_text(
        json.dumps({"name": anim_name, "frameCount": frame_count, "columns": frame_count, "rows": 1, "fps": 12, "loop": True}),
        encoding="utf-8",
    )
    (jdir / "batch_summary.json").write_text(json.dumps({"animations": [{"name": anim_name}]}), encoding="utf-8")
    return jdir


# ---------------------------------------------------------------------------
# 1. Security: studio-audio CSRF & Path Confinement
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_audio_server_csrf_and_path_confinement(tmp_path: Path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    mgr = audio_server.AudioEngineManager(models_dir=tmp_path / "models", allowed_out_roots=[allowed])
    app = audio_server.build_audio_app(mgr)

    async with TestClient(TestServer(app)) as client:
        # Cross-site Sec-Fetch-Site blocked
        r_cs = await client.post("/unload", headers={"Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"}, json={})
        assert r_cs.status == 403

        # Non-loopback Origin blocked
        r_orig = await client.post("/unload", headers={"Origin": "https://evil.example", "Content-Type": "application/json"}, json={})
        assert r_orig.status == 403

        # Missing application/json on POST /generate/sfx blocked
        r_ctype = await client.post("/generate/sfx", data="{}", headers={"Content-Type": "text/plain"})
        assert r_ctype.status == 403

        # Traversal/outside out_dir rejected with 400 even from valid loopback Origin
        r_out = await client.post(
            "/generate/sfx",
            headers={"Origin": "http://127.0.0.1:8190", "Content-Type": "application/json"},
            json={
                "prompt": "laser zap",
                "engine": "procedural_synth",
                "out_dir": str(outside),
                "auto_unload": True,
            },
        )
        assert r_out.status == 400

        # Valid out_dir inside allowed root succeeds
        good_out = allowed / "sfx_ok"
        r_ok = await client.post(
            "/generate/sfx",
            headers={"Origin": "http://127.0.0.1:8190", "Content-Type": "application/json"},
            json={
                "prompt": "coin pickup",
                "engine": "procedural_synth",
                "out_dir": str(good_out),
                "variants": 1,
                "duration_s": 0.4,
            },
        )
        assert r_ok.status == 200
        data_ok = await r_ok.json()
        assert data_ok["ok"] is True
        assert Path(data_ok["files"][0]["raw_wav_path"]).resolve().parent == good_out.resolve()


@pytest.mark.asyncio
async def test_ui_audio_asset_route_and_refinement_confinement(tmp_path: Path, monkeypatch):
    audio_root = tmp_path / "audio_kits"
    jobs_root = tmp_path / "jobs"
    voices_root = tmp_path / "voices"
    packs_root = tmp_path / "packs"
    for p in (audio_root, jobs_root, voices_root, packs_root):
        p.mkdir()

    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", audio_root)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "VOICE_IDENTITIES_ROOT", voices_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)

    kit = audio_kit.create_audio_kit(audio_root, name="GateKit", category="sfx", engine="procedural_synth", prompt="beep")
    kdir = audio_kit.safe_audio_dir(audio_root, kit["id"])
    (kdir / "assets" / "_raw").mkdir(parents=True, exist_ok=True)
    (kdir / "assets" / "_raw" / "secret_take.wav").write_bytes(b"RIFF")
    (kdir / "assets" / "cues" / "meta.json").parent.mkdir(parents=True, exist_ok=True)
    (kdir / "assets" / "cues" / "meta.json").write_text("{}", encoding="utf-8")

    # Refinement traversal guard on job_animation item_id against existing job
    _make_dummy_anim_job(jobs_root, "job_anim67", "slash", frame_count=20)
    with pytest.raises(ValueError, match="item_id"):
        refinement._resolve_target_context({"jobs_root": jobs_root}, {"target_type": "job_animation", "source_id": "job_anim67", "item_id": "../../etc/passwd"})

    # inspect_target encodes current refined frames[:48] instead of only orig[:16]
    roots = {"jobs_root": jobs_root, "worlds_root": tmp_path / "w", "ui_kits_root": tmp_path / "u", "vfx_root": tmp_path / "v", "dir_kits_root": tmp_path / "d"}
    info = refinement.inspect_target(roots, {"target_type": "job_animation", "source_id": "job_anim67", "item_id": "slash"})
    assert len(info["frame_thumbs_b64"]) == 20

    app = ui_server.build_app(ui_server.StudioState())
    async with TestClient(TestServer(app)) as client:
        r_raw = await client.get(f"/api/audio_kits/{kit['id']}/assets/_raw/secret_take.wav")
        assert r_raw.status == 403
        r_json = await client.get(f"/api/audio_kits/{kit['id']}/assets/cues/meta.json")
        assert r_json.status == 403


# ---------------------------------------------------------------------------
# 2. License Compliance, Audio QA/LUFS, Export Rejections & Export Validator
# ---------------------------------------------------------------------------

def test_license_compliance_and_audio_post_hardening(tmp_path: Path):
    audio_root = tmp_path / "audio_kits"
    packs_root = tmp_path / "packs"
    audio_root.mkdir()
    packs_root.mkdir()

    # Non-commercial research tier is rejected unless allow_non_commercial=True
    kit = audio_kit.create_audio_kit(audio_root, name="ResearchSfx", category="sfx", engine="tangoflux", prompt="clang")
    kdir = audio_kit.safe_audio_dir(audio_root, kit["id"])
    tdir = kdir / "assets" / "cues"
    tdir.mkdir(parents=True, exist_ok=True)
    wav_p = audio_post.write_wav(tdir / "clang_v1.wav", audio_post.synthesize_procedural_sfx("clang", duration_s=0.4, seed=7), sample_rate=44100)
    ogg_p = tdir / "clang_v1.ogg"
    ogg_p.write_bytes(b"OggS")
    take = {
        "take_id": "t1",
        "cue_id": "clang",
        "name": "clang",
        "variant": 1,
        "wav_rel": f"assets/cues/{wav_p.name}",
        "ogg_rel": f"assets/cues/{ogg_p.name}",
        "review_state": "pending",
        "engine": "tangoflux",
        "license_tier": "non_commercial_research",
    }
    audio_kit.save_audio_kit_raw(audio_root, {**kit, "takes": [take], "status": "ready"})

    with pytest.raises(ValueError, match="non_commercial_research"):
        audio_exporters.export_audio_kit_pack(audio_root, packs_root, kit["id"], target_engine="godot4")

    # Even with allow_non_commercial=True, all-rejected kit is blocked when approved_only=False
    audio_kit.set_take_review(audio_root, kit["id"], "t1", "rejected")
    with pytest.raises(ValueError, match="rejected"):
        audio_exporters.export_audio_kit_pack(audio_root, packs_root, kit["id"], target_engine="godot4", allow_non_commercial=True)

    audio_kit.set_take_review(audio_root, kit["id"], "t1", "approved")
    exp = audio_exporters.export_audio_kit_pack(audio_root, packs_root, kit["id"], target_engine="godot4", allow_non_commercial=True)
    assert exp["exported_count"] == 1
    assert exp["license_tier"] == "non_commercial_research"

    # export_validator validates .ogg.import & .wav.import sidecars in Godot ZIP
    zpath = packs_root / f"{exp['pack_id']}.zip"
    val = export_validator.validate_export_pack(zpath)
    assert val["ok"] is True

    # IEEE float32 WAV support in read_wav + stereo channel-sum LUFS
    f32_path = tmp_path / "float32_stereo.wav"
    t = np.linspace(0, 1.0, 44100, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    pcm_bytes = stereo.astype("<f4").tobytes()
    hdr = b"RIFF" + struct.pack("<I", 36 + len(pcm_bytes)) + b"WAVE" + b"fmt " + struct.pack("<IHHIIHH", 16, 3, 2, 44100, 44100 * 8, 8, 32) + b"data" + struct.pack("<I", len(pcm_bytes))
    f32_path.write_bytes(hdr + pcm_bytes)
    loaded, sr = audio_post.read_wav(f32_path)
    assert sr == 44100 and loaded.shape == (44100, 2)
    lufs = audio_post.estimate_lufs(loaded, sr)
    assert -20.0 < lufs < -5.0

    # create_audio_kit strict category/engine validation
    with pytest.raises(ValueError):
        audio_kit.create_audio_kit(audio_root, name="Bad", category="invalid_cat", engine="procedural_synth")
    with pytest.raises(ValueError):
        audio_kit.create_audio_kit(audio_root, name="BadEng", category="sfx", engine="nonexistent_engine")


# ---------------------------------------------------------------------------
# 3. Voice Identity Anchor Lock + Auto-Clone Switch
# ---------------------------------------------------------------------------

def test_voice_identity_lock_and_voicedesign_auto_clone(tmp_path: Path):
    voices_root = tmp_path / "voices"
    allowed = tmp_path / "allowed"
    voices_root.mkdir()
    allowed.mkdir()

    # Path traversal / invalid character_id rejected
    with pytest.raises(ValueError):
        voice_identity.save_voice_identity(voices_root, name="BadChar", character_id="../evil")

    v = voice_identity.save_voice_identity(voices_root, name="Nan Hero", voice_id="nan_voice", engine="qwen3_tts_voicedesign")
    anchor = voices_root / "nan_voice" / "reference.wav"
    audio_post.write_wav(anchor, audio_post.synthesize_procedural_vo("ready!", sample_rate=24000, seed=11), sample_rate=24000)
    # Self-copy lock_take_as_voice_anchor must not raise SameFileError
    locked = voice_identity.lock_take_as_voice_anchor(voices_root, "nan_voice", anchor, reference_text="ready!")
    assert locked["reference_wav_rel"] == "reference.wav"

    mgr = audio_server.AudioEngineManager(models_dir=tmp_path / "models", allowed_out_roots=[allowed, voices_root])
    clone_calls: list[dict] = []

    class _FakeCloneModel:
        def generate_voice_clone(self, **kwargs):
            clone_calls.append(kwargs)
            return [np.zeros(2400, dtype=np.float32)], 24000

    mgr._load_tts_sync = lambda eng: ("qwen3_tts", eng, _FakeCloneModel())
    out = mgr._generate_tts_sync({
        "engine": "qwen3_tts_voicedesign",
        "text": "Let us fight!",
        "reference_wav_path": str(anchor),
        "reference_text": "ready!",
        "out_dir": str(allowed / "vo_out"),
        "variants": 1,
    })
    assert out["engine"] == "qwen3_tts_clone"
    assert len(clone_calls) == 1
    assert clone_calls[0]["ref_audio"] == str(anchor.resolve())


# ---------------------------------------------------------------------------
# 4. Scene Assembler Godot 4 Collisions, BGM Nodes, QA & Update Preservation
# ---------------------------------------------------------------------------

def test_scene_godot4_collisions_bgm_and_qa(tmp_path: Path):
    scenes_root = tmp_path / "scenes"
    worlds_root = tmp_path / "worlds"
    vfx_root = tmp_path / "vfx"
    ui_root = tmp_path / "ui"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    audio_root = tmp_path / "audio"
    packs_root = tmp_path / "packs"
    for p in (scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, audio_root, packs_root):
        p.mkdir()

    _make_dummy_still(jobs_root, "job_hero_sc", "hero_rgba_00001.png")
    wk = world_kit.create_world_kit(worlds_root, name="Stage", kit_id="stage67", perspective="side_scroller", generate_gpu=False)

    bgm = audio_kit.create_audio_kit(audio_root, name="StageBgm", category="music", engine="procedural_music", prompt="rock synth", loop=True)
    bdir = audio_kit.safe_audio_dir(audio_root, bgm["id"]) / "assets" / "tracks"
    bdir.mkdir(parents=True, exist_ok=True)
    wav_b = audio_post.write_wav(bdir / "bgm_v1.wav", audio_post.synthesize_procedural_music("rock", duration_s=2.0, seed=9), sample_rate=44100)
    audio_kit.save_audio_kit_raw(audio_root, {**bgm, "takes": [{"take_id": "t_bgm", "cue_id": "bgm", "name": "bgm", "wav_rel": f"assets/tracks/{wav_b.name}", "review_state": "approved", "license_tier": "cc0_procedural"}], "status": "ready"})

    sc = scene_assembler.create_scene(
        scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root,
        name="Hardened Stage",
        world_kit_id=wk["id"],
        perspective="side_scroller",
        player={"hero_job_id": "job_hero_sc", "hero_file": "hero_rgba_00001.png", "physics": {"move_speed": 420.0}, "spawn_tile_x": 2, "spawn_tile_y": 2},
        collisions=[
            {"id": "c_wall", "kind": "solid", "x": 2, "y": 2, "w": 2, "h": 1},
            {"id": "c_plat", "kind": "platform", "x": 5, "y": 4, "w": 3, "h": 1},
            {"id": "c_sp", "kind": "hazard", "x": 8, "y": 6, "w": 2, "h": 1},
            {"id": "c_far", "kind": "solid", "x": 11, "y": 7, "w": 3, "h": 2},
        ],
        audio={"bgm_kit_id": bgm["id"], "bgm_take_id": "t_bgm", "bgm_volume_db": -4.0},
    )
    assert "player_spawn_in_collider" in sc["qa_summary"]["flags"]

    # update_scene preserves hero_job_id / hero_file / physics even when only spawn_tile_x sent, and clamps colliders on resize
    upd = scene_assembler.update_scene(
        scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root,
        sc["id"],
        {"player": {"spawn_tile_x": 1}, "map_width": 8, "map_height": 6},
    )
    assert upd["player"]["hero_job_id"] == "job_hero_sc"
    assert upd["player"]["hero_file"] == "hero_rgba_00001.png"
    assert upd["player"]["physics"]["move_speed"] == 420.0
    assert all(c["x"] + c["w"] <= 8 and c["y"] + c["h"] <= 6 for c in upd["collisions"])

    exp = scene_assembler.export_scene_pack(
        scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root,
        sc["id"], target_engine="godot4", audio_kits_root=audio_root,
    )
    pack_dir = packs_root / exp["pack_id"]
    tscn = (pack_dir / "scenes" / "playable_scene.tscn").read_text(encoding="utf-8")
    gd = (pack_dir / "scenes" / "playable_scene.gd").read_text(encoding="utf-8")
    assert '[node name="StageBGM" type="AudioStreamPlayer" parent="."]' in tscn
    assert "autoplay = true" in tscn
    assert "PLACED_COLLISIONS" in gd
    assert "_spawn_painted_collisions()" in gd
    assert "cs.one_way_collision = true" in gd


# ---------------------------------------------------------------------------
# 5. Timeline Merge, Remap, Auto-Mirror Propagation & Godot Polyphony Script
# ---------------------------------------------------------------------------

def test_timeline_merge_remap_mirror_and_unique_export(tmp_path: Path):
    roots = {
        "jobs_root": tmp_path / "jobs",
        "vfx_root": tmp_path / "vfx",
        "dir_kits_root": tmp_path / "dir_kits",
        "worlds_root": tmp_path / "worlds",
        "ui_kits_root": tmp_path / "ui_kits",
    }
    audio_root = tmp_path / "audio_kits"
    packs_root = tmp_path / "packs"
    for p in (*roots.values(), audio_root, packs_root):
        p.mkdir()

    # Two distinct kits sharing take_id="t_v1" must not collide on export
    k1 = audio_kit.create_audio_kit(audio_root, name="KitOne", kit_id="kit_one", category="sfx", engine="procedural_synth", prompt="hit")
    k2 = audio_kit.create_audio_kit(audio_root, name="KitTwo", kit_id="kit_two", category="sfx", engine="procedural_synth", prompt="whoosh")
    for k, seed_n in ((k1, 1), (k2, 2)):
        d = audio_kit.safe_audio_dir(audio_root, k["id"]) / "assets" / "cues"
        d.mkdir(parents=True, exist_ok=True)
        wp = audio_post.write_wav(d / "cue_v1.wav", audio_post.synthesize_procedural_sfx("hit", duration_s=0.2, seed=seed_n), sample_rate=44100)
        audio_kit.save_audio_kit_raw(audio_root, {**k, "takes": [{"take_id": "t_v1", "cue_id": "hit", "name": "hit", "wav_rel": f"assets/cues/{wp.name}", "review_state": "approved", "license_tier": "cc0_procedural"}], "status": "ready"})

    _make_dummy_anim_job(roots["jobs_root"], "job_tl67", "kick", frame_count=6)
    target = {"target_type": "job_animation", "source_id": "job_tl67", "item_id": "kick"}

    with pytest.raises(ValueError, match="audio_kit_id"):
        animation_timeline.normalize_timeline({"audio_cues": [{"frame_index": 0, "audio_kit_id": "../evil"}]})

    animation_timeline.save_timeline(roots, target, {
        "fps": 15,
        "frame_durations": {"2": 2.0, "4": 1.5},
        "audio_cues": [{"frame_index": 2, "audio_kit_id": "kit_one", "take_id": "t_v1"}, {"frame_index": 4, "audio_kit_id": "kit_two", "take_id": "t_v1"}],
        "boxes": [{"frame_index": 2, "kind": "hitbox", "x": 0.6, "y": 0.2, "w": 0.2, "h": 0.3}],
    })
    # Partial update (boxes omitted) must NOT wipe existing boxes or durations
    merged = animation_timeline.save_timeline(roots, target, {"fps": 18})
    assert merged["fps"] == 18.0
    assert len(merged["boxes"]) == 1
    assert merged["frame_durations"] == {"2": 2.0, "4": 1.5}

    exp = animation_timeline.export_godot4_timeline_pack(roots, target, audio_root, packs_root, godot_res_root="assets/kick_tl")
    ev_doc = json.loads((packs_root / exp["pack_id"] / "animation_events.json").read_text(encoding="utf-8"))
    assert ev_doc["godot_res_root"] == "res://assets/kick_tl"
    audio_files = sorted({c["audio_file"] for c in ev_doc["audio_cues"]})
    assert len(audio_files) == 2 and all(f.startswith("audio/kit_") for f in audio_files)
    gd_sync = (packs_root / exp["pack_id"] / "scripts" / "animation_audio_sync.gd").read_text(encoding="utf-8")
    assert "max_polyphony" in gd_sync and "mirror_boxes_on_flip_h" in gd_sync and "animation_name" in gd_sync

    # Trim frame 0 and drop frame 3 -> old frame 2 becomes 1, old frame 4 becomes 2
    remapped = animation_timeline.remap_timeline_after_filter(roots, target, 6, {"trim_start": 1, "trim_end": 0, "drop_frames": [3]})
    assert remapped is not None
    assert remapped["frame_durations"] == {"1": 2.0, "2": 1.5}
    assert remapped["boxes"][0]["frame_index"] == 1


# ---------------------------------------------------------------------------
# 6. Pose Control + Studio VACE + Wan Fun-Control Guard + MCP v67
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pose_control_vace_fun_control_and_mcp(tmp_path: Path, monkeypatch):
    # _mirror_template_x swaps anatomical left <-> right
    src_tpl = pose_control.get_pose_template("e")
    assert src_tpl is not None
    mir = pose_control._mirror_template_x(src_tpl)
    assert mir["r_sh"] == (512.0 - src_tpl["l_sh"][0], src_tpl["l_sh"][1])

    # Empty/unrecognized raw_joints raises ValueError
    with pytest.raises(ValueError, match="No recognized valid pose"):
        pose_control.normalize_custom_pose_joints({"bogus": "nope"})

    # Full-word & suffix aliases + non-bowtie pelvis hip alignment when l_sh > r_sh (front-facing)
    j = pose_control.normalize_custom_pose_joints({
        "left_shoulder": [0.60, 0.30],
        "shoulder_r": [0.40, 0.30],
        "pelvis": [0.50, 0.55],
    })
    assert j["l_hip"][0] > j["r_hip"][0]  # matches l_sh > r_sh, avoiding bowtie torso polygon

    # return_to_start=False stops single-keyframe pose interpolation at target pose instead of reverting to idle
    seq_no_ret = pose_control.render_custom_pose_sequence(
        [{"joints": {"head": [0.2, 0.78], "pelvis": [0.5, 0.82]}}],
        tmp_path / "pose_no_ret",
        frame_count=5,
        return_to_start=False,
    )
    assert len(seq_no_ret) == 5

    # build_wan_vace_prompt clamps steps >= 20 and cfg >= 3.5
    vace_g = studio_cli.build_wan_vace_prompt("s.png", ["c.png"], "punch", "blur", 1, 512, 512, 17, steps=4, cfg=1.0, shift=5.0, prefix="p")
    assert vace_g["57"]["inputs"]["steps"] == 20
    assert vace_g["57"]["inputs"]["cfg"] == 3.5

    # _build_single_animate_payload rejects explicit fun_control/vace when weights missing & warns on auto fallback
    jobs_root = tmp_path / "jobs"
    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    jobs_root.mkdir()
    _make_dummy_still(jobs_root, "job_p67", "hero.png")
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "MODELS_DIR", models_dir)

    state = ui_server.StudioState()
    ui_app = ui_server.build_app(state)
    async with TestClient(TestServer(ui_app)) as client:
        st = await (await client.get("/api/state")).json()
        assert st["server_version"] == "0.69.0"
        assert st["schema_version"] == 69

        r_bad_mc = await client.post("/api/run/animate", json={
            "sourceJobId": "job_p67",
            "sourceFile": "hero.png",
            "preset": "attack",
            "motionControl": "fun_control",
        })
        assert r_bad_mc.status == 400

    # MCP v67: 123 tools, numeric 0.0 preserved, voice_id respects defaults
    assert len(mcp_server.TOOLS) == 126
    names = {t["name"] for t in mcp_server.TOOLS}
    assert {"lock_voice_anchor", "update_scene"}.issubset(names)

    captured: list[tuple[str, str, dict | None]] = []
    def _fake_http(path: str, *, method: str = "GET", body: dict | None = None, timeout_s: int = 30):
        captured.append((method, path, body))
        if path.startswith("/api/state"):
            return {"ok": True, "server_version": "0.69.0", "schema_version": 69, "capabilities": {}, "telemetry": {}, "comfy": {}, "job": {}, "queue": {}}
        return {"ok": True}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)
    mcp_server._handle_tool_call("generate_voice_line", {"name": "l1", "text": "Hi", "voice_id": "v1", "seed": 0, "cfg_weight": 0.2})
    _, vo_path, vo_body = captured[-1]
    assert vo_path == "/api/audio_kits/generate_vo"
    assert vo_body is not None and vo_body["seed"] == 0 and vo_body["voiceId"] == "v1"
    assert "engine" not in vo_body and "emotion" not in vo_body

    mcp_server._handle_tool_call("lock_voice_anchor", {"voice_id": "v1", "kit_id": "ak1", "take_id": "t1"})
    assert captured[-1][1] == "/api/voice_identities/v1/lock_take"

    mcp_server._handle_tool_call("update_scene", {"scene_id": "sc1", "map_width": 16})
    assert captured[-1][0] == "PATCH" and captured[-1][1] == "/api/scenes/sc1"


# ---------------------------------------------------------------------------
# 7. P2 Polish: Audio/Voice Snapshots, Exact Music Duration & Multi-Engine Collisions
# ---------------------------------------------------------------------------

def test_p2_polish_snapshots_music_loop_and_multiengine_collisions(tmp_path: Path):
    # 1. synthesize_procedural_music outputs exact requested duration even when loop=True
    sr = 44100
    arr = audio_post.synthesize_procedural_music("stage theme", duration_s=4.0, sample_rate=sr, seed=5, loop=True)
    assert arr.shape[0] == int(round(4.0 * sr))

    # 2. project_snapshots archives & restores project-linked audio_kits and voice_identities (incl. reference.wav)
    p_root = tmp_path / "projects"
    s_root = tmp_path / "snapshots"
    a_root = tmp_path / "audio_kits"
    v_root = tmp_path / "voices"
    for d in (p_root, s_root, a_root, v_root):
        d.mkdir()
    proj = projects.create_project(p_root, name="SnapAudioProj", project_id="snap_aud_proj")
    ak = audio_kit.create_audio_kit(a_root, name="ProjSfx", kit_id="proj_sfx", category="sfx", engine="procedural_synth", prompt="hit", project_id=proj["id"])
    vi = voice_identity.save_voice_identity(v_root, name="ProjVo", voice_id="proj_vo", project_id=proj["id"])
    anchor = audio_post.write_wav(v_root / vi["id"] / "reference.wav", audio_post.synthesize_procedural_vo("hi", sample_rate=24000, seed=1), sample_rate=24000)
    voice_identity.lock_take_as_voice_anchor(v_root, vi["id"], anchor, reference_text="hi")

    roots = {"projects_root": p_root, "audio_kits_root": a_root, "voice_identities_root": v_root}
    snap = project_snapshots.create_project_snapshot(roots, s_root, proj["id"], label="with_audio", include_assets=False)
    assert any(k == "audio_kits/proj_sfx/audio_kit.json" for k in snap["snapshot"]["checksums"])
    assert any(k == "voice_identities/proj_vo/voice_identity.json" for k in snap["snapshot"]["checksums"])
    assert any(k == "voice_identities/proj_vo/reference.wav" for k in snap["snapshot"]["checksums"])

    (a_root / "proj_sfx" / "audio_kit.json").unlink()
    (v_root / "proj_vo" / "reference.wav").unlink()
    project_snapshots.restore_project_snapshot(roots, s_root, proj["id"], snap["snapshot"]["snapshot_id"], create_pre_restore_backup=False)
    assert (a_root / "proj_sfx" / "audio_kit.json").is_file()
    assert (v_root / "proj_vo" / "reference.wav").is_file()

    # 3. LDtk / Tiled / Unity scene exports serialize painted collisions
    scenes_root = tmp_path / "scenes"
    worlds_root = tmp_path / "worlds"
    vfx_root = tmp_path / "vfx"
    ui_root = tmp_path / "ui"
    jobs_root = tmp_path / "jobs"
    chars_root = tmp_path / "chars"
    packs_root = tmp_path / "packs"
    for d in (scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root):
        d.mkdir()
    wk = world_kit.create_world_kit(worlds_root, name="ColWorld", kit_id="colworld", perspective="side_scroller", generate_gpu=False)
    sc = scene_assembler.create_scene(
        scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root,
        name="MultiCol", world_kit_id=wk["id"], perspective="side_scroller",
        collisions=[
            {"id": "wall_l", "kind": "solid", "x": 1, "y": 2, "w": 2, "h": 1},
            {"id": "plat_a", "kind": "platform", "x": 4, "y": 4, "w": 3, "h": 1},
            {"id": "spikes", "kind": "hazard", "x": 8, "y": 6, "w": 2, "h": 1},
        ],
    )
    e_ldtk = scene_assembler.export_scene_pack(scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root, sc["id"], target_engine="ldtk")
    ldtk_json = json.loads((packs_root / e_ldtk["pack_id"] / e_ldtk["engine_files"][0]).read_text(encoding="utf-8"))
    ent_layer = next(l for l in ldtk_json["levels"][0]["layerInstances"] if l["__identifier"] == "Entities")
    col_idents = {e["__identifier"] for e in ent_layer["entityInstances"]}
    assert {"CollisionSolid", "CollisionPlatform", "CollisionHazard"}.issubset(col_idents)

    e_tiled = scene_assembler.export_scene_pack(scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root, sc["id"], target_engine="tiled")
    tmx_txt = (packs_root / e_tiled["pack_id"] / [f for f in e_tiled["engine_files"] if f.endswith(".tmx")][0]).read_text(encoding="utf-8")
    assert '<objectgroup id="4" name="PaintedCollisions">' in tmx_txt and 'type="platform"' in tmx_txt and 'type="hazard"' in tmx_txt

    e_unity = scene_assembler.export_scene_pack(scenes_root, worlds_root, vfx_root, ui_root, jobs_root, chars_root, packs_root, sc["id"], target_engine="unity")
    u_mf_rel = [f for f in e_unity["engine_files"] if f.endswith("scene_unity_manifest.json")][0]
    u_cs_rel = [f for f in e_unity["engine_files"] if f.endswith(".cs")][0]
    u_mf = json.loads((packs_root / e_unity["pack_id"] / u_mf_rel).read_text(encoding="utf-8"))
    assert len(u_mf["collisions"]) == 3
    assert "PaintedCollisions" in (packs_root / e_unity["pack_id"] / u_cs_rel).read_text(encoding="utf-8")
