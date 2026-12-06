"""Slice 62-63 tests: Emotional TTS, Persistent Voice Identities, and ACE-Step 1.5 Looping BGM."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import download_audio_models, generate_audio_kit  # noqa: E402
from studio_audio import server as audio_server  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import audio_exporters, audio_kit, audio_post, audio_qa, voice_identity  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_voice_identity_crud_anchor_lock_and_vo_qa(tmp_path: Path) -> None:
    voices_root = tmp_path / "voice_identities"
    kits_root = tmp_path / "audio_kits"

    v = voice_identity.save_voice_identity(
        voices_root,
        name="Sally Brawler",
        engine="qwen3_tts_voicedesign",
        voice_description="Confident husky street fighter woman in her late 20s",
        default_emotion="excited",
        default_exaggeration=0.75,
        default_dsp_preset="arcade_announcer",
    )
    assert v["license_tier"] == "apache_2_0"
    assert v["id"] == "sally_brawler"
    assert len(voice_identity.list_voice_identities(voices_root)) == 1

    # Mocked GPU handshake for TTS: /free -> /generate/tts -> /unload
    calls: list[tuple[str, dict]] = []

    def _fake_tts_http(url: str, payload: dict, timeout_s: float) -> dict:
        del timeout_s
        calls.append((url, payload))
        if url.endswith("/generate/tts"):
            out_dir = Path(payload["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            files = []
            for idx in range(int(payload.get("variants") or 1)):
                arr = audio_post.synthesize_procedural_vo(
                    payload["text"],
                    emotion=payload.get("emotion", "neutral"),
                    sample_rate=24000,
                    seed=77 + idx,
                )
                rp = audio_post.write_wav(out_dir / f"vo_v{idx + 1}.wav", arr, 24000)
                files.append({"variant": idx + 1, "seed": 77 + idx, "raw_wav_path": str(rp), "duration_s": round(arr.shape[0] / 24000.0, 3)})
            return {"ok": True, "engine": "qwen3_tts_voicedesign", "files": files}
        return {"ok": True}

    vo_kit = audio_kit.create_audio_kit(
        kits_root,
        name="Sally Taunt",
        prompt="Is that really your best punch? [laugh]",
        category="vo",
        engine="qwen3_tts_voicedesign",
        variants=2,
        voice_id=v["id"],
        voice_description=v["voice_description"],
        emotion="excited",
        exaggeration=0.8,
        dsp_preset="none",
    )
    done_vo = generate_audio_kit.run_audio_kit_generation(
        kits_root,
        vo_kit["id"],
        voice_identities_root=voices_root,
        audio_url="http://studio-audio:8192",
        comfy_url="http://comfyui:8188",
        offline=False,
        http_post_fn=_fake_tts_http,
    )
    assert [u for u, _ in calls] == [
        "http://comfyui:8188/free",
        "http://studio-audio:8192/generate/tts",
        "http://studio-audio:8192/unload",
    ]
    assert done_vo["status"] == "ready"
    assert len(done_vo["takes"]) == 2
    for take in done_vo["takes"]:
        assert take["qa"]["ok"] is True
        assert abs(take["lufs_est"] - (-16.0)) <= 4.5
        assert take["peak_dbtp"] <= -0.92
        assert take["voice_id"] == v["id"]

    # Lock approved take as persistent voice reference.wav anchor
    first_take_wav = kits_root / vo_kit["id"] / done_vo["takes"][0]["wav_rel"]
    locked = voice_identity.lock_take_as_voice_anchor(
        voices_root,
        v["id"],
        first_take_wav,
        reference_text="Is that really your best punch?",
    )
    assert locked["reference_wav_rel"] == "reference.wav"
    assert (voices_root / v["id"] / "reference.wav").is_file()


def test_looping_music_handshake_qa_and_godot4_loop_import(tmp_path: Path) -> None:
    kits_root = tmp_path / "audio_kits"
    packs_root = tmp_path / "packs"
    calls: list[str] = []

    def _fake_music_http(url: str, payload: dict, timeout_s: float) -> dict:
        del timeout_s
        calls.append(url)
        if url.endswith("/generate/music"):
            out_dir = Path(payload["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            arr = audio_post.synthesize_procedural_music(
                payload["prompt"],
                bpm=int(payload.get("bpm") or 132),
                musical_key=str(payload.get("musical_key") or "D minor"),
                duration_s=float(payload.get("duration_s") or 6.0),
                sample_rate=44100,
                seed=99,
                loop=bool(payload.get("loop", True)),
            )
            rp = audio_post.write_wav(out_dir / "bgm_v1.wav", arr, 44100)
            return {
                "ok": True,
                "engine": "ace_step_1_5",
                "files": [{"variant": 1, "seed": 99, "raw_wav_path": str(rp), "duration_s": 6.0}],
            }
        return {"ok": True}

    bgm_kit = audio_kit.create_audio_kit(
        kits_root,
        name="Neon Dojo Stage Loop",
        prompt="90s fighting game synth rock arena theme",
        category="music",
        engine="ace_step_1_5",
        bpm=132,
        musical_key="D minor",
        duration_s=6.0,
        variants=1,
        loop=True,
        loop_crossfade_s=0.6,
        instrumental=True,
    )
    assert bgm_kit["license_tier"] == "mit"

    done_bgm = generate_audio_kit.run_audio_kit_generation(
        kits_root,
        bgm_kit["id"],
        audio_url="http://studio-audio:8192",
        comfy_url="http://comfyui:8188",
        offline=False,
        http_post_fn=_fake_music_http,
    )
    assert calls == [
        "http://comfyui:8188/free",
        "http://studio-audio:8192/generate/music",
        "http://studio-audio:8192/unload",
    ]
    assert done_bgm["status"] == "ready"
    take = done_bgm["takes"][0]
    assert take["qa"]["ok"] is True
    assert take["qa"]["checks"]["loop_seamless"] is True
    assert take["qa"]["metrics"]["loop_seam_delta"] <= 0.025
    assert abs(take["lufs_est"] - (-14.0)) <= 4.5

    exp = audio_exporters.export_audio_kit_pack(
        kits_root,
        packs_root,
        bgm_kit["id"],
        target_engine="godot4",
        include_wav=True,
        include_ogg=True,
    )
    pack_dir = packs_root / exp["pack_id"]
    manifest = json.loads((pack_dir / "audio_manifest.json").read_text(encoding="utf-8"))
    cue = manifest["cues"][0]
    assert cue["loop"] is True
    wav_imp_txt = (pack_dir / (cue["filename_wav"] + ".import")).read_text(encoding="utf-8")
    assert "edit/loop_mode=2" in wav_imp_txt
    if cue.get("filename_ogg"):
        ogg_imp_txt = (pack_dir / (cue["filename_ogg"] + ".import")).read_text(encoding="utf-8")
        assert "loop=true" in ogg_imp_txt


@pytest.mark.asyncio
async def test_audio_server_and_ui_routes_vo_and_music(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = audio_server.AudioEngineManager(models_dir=tmp_path / "models_audio")
    audio_app = audio_server.build_audio_app(mgr)
    async with TestClient(TestServer(audio_app)) as aclient:
        rs = await aclient.get("/status")
        assert rs.status == 200
        ds = await rs.json()
        for eng in ("qwen3_tts_voicedesign", "chatterbox_turbo", "procedural_vo", "ace_step_1_5", "procedural_music"):
            assert eng in ds["engines"]

        rt = await aclient.post("/generate/tts", json={
            "text": "Watch out below! [gasp]",
            "engine": "procedural_vo",
            "emotion": "excited",
            "variants": 2,
            "out_dir": str(tmp_path / "raw_vo"),
            "base_name": "bark",
        })
        assert rt.status == 200
        dt = await rt.json()
        assert len(dt["files"]) == 2
        assert Path(dt["files"][0]["raw_wav_path"]).is_file()

        rm = await aclient.post("/generate/music", json={
            "prompt": "chiptune dungeon exploration",
            "engine": "procedural_music",
            "bpm": 116,
            "musical_key": "A minor",
            "duration_s": 4.0,
            "loop": True,
            "variants": 1,
            "out_dir": str(tmp_path / "raw_bgm"),
            "base_name": "dungeon",
        })
        assert rm.status == 200
        dm = await rm.json()
        assert len(dm["files"]) == 1
        assert Path(dm["files"][0]["raw_wav_path"]).is_file()

    audio_root = tmp_path / "audio_kits"
    voices_root = tmp_path / "voice_identities"
    packs_root = tmp_path / "packs"
    jobs_root = tmp_path / "studio_jobs"
    for d in (audio_root, voices_root, packs_root, jobs_root):
        d.mkdir(parents=True)
    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", audio_root)
    monkeypatch.setattr(ui_server, "VOICE_IDENTITIES_ROOT", voices_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")

    state = ui_server.StudioState()
    ui_app = ui_server.build_app(state)
    async with TestClient(TestServer(ui_app)) as uclient:
        r_st = await uclient.get("/api/state")
        d_st = await r_st.json()
        assert d_st["server_version"] == "0.69.0"
        assert d_st["schema_version"] == 69
        assert d_st["capabilities"]["voice_identities"] is True
        assert "ace_step_1_5" in d_st["capabilities"]["audio_music_engines"]

        # Create Voice Identity
        rv = await uclient.post("/api/voice_identities", json={
            "name": "Warden Stone",
            "engine": "procedural_vo",
            "voiceDescription": "deep stoic armored guardian",
            "defaultEmotion": "heroic",
        })
        assert rv.status == 200
        vid = (await rv.json())["voice_identity"]["id"]

        # Queue Batch Dialogue + run offline worker + Lock Voice Anchor
        r_vo = await uclient.post("/api/audio_kits/generate_vo", json={
            "name": "Warden Battle Script",
            "voiceId": vid,
            "engine": "procedural_vo",
            "variants": 1,
            "generateGpu": False,
            "lines": [
                {"name": "intro", "text": "None shall pass these gates.", "emotion": "heroic"},
                {"name": "hit", "text": "Argh! [gasp] Not bad!", "emotion": "hurt"},
            ],
        })
        assert r_vo.status == 200
        vo_kid = (await r_vo.json())["audio_kit"]["id"]
        done_vo = generate_audio_kit.run_audio_kit_generation(
            audio_root, vo_kid, voice_identities_root=voices_root, offline=True
        )
        assert len(done_vo["takes"]) == 2

        r_lock = await uclient.post(f"/api/voice_identities/{vid}/lock_take", json={
            "kitId": vo_kid,
            "takeId": done_vo["takes"][0]["take_id"],
        })
        assert r_lock.status == 200
        assert (await r_lock.json())["voice_identity"]["reference_wav_rel"] == "reference.wav"

        # Queue Music track + run offline worker
        r_mus = await uclient.post("/api/audio_kits/generate_music", json={
            "name": "Lobby Synth",
            "prompt": "chill futuristic arcade lobby synthwave",
            "engine": "procedural_music",
            "bpm": 108,
            "musicalKey": "F minor",
            "durationS": 4.0,
            "loop": True,
            "variants": 1,
            "generateGpu": False,
        })
        assert r_mus.status == 200
        mus_kid = (await r_mus.json())["audio_kit"]["id"]
        done_mus = generate_audio_kit.run_audio_kit_generation(audio_root, mus_kid, offline=True)
        assert done_mus["takes"][0]["qa"]["checks"]["loop_seamless"] is True


def test_mcp_slice62_63_tools_and_downloader() -> None:
    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 126
    for expected in (
        "save_voice_identity",
        "list_voice_identities",
        "generate_voice_line",
        "batch_generate_dialogue",
        "generate_music_track",
    ):
        assert expected in tools
    assert download_audio_models.main(["--target", "all", "--dry-run"]) == 0
