from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from scripts.generate_audio_kit import run_audio_kit_generation
from studio_audio import ace_lite, qwen_lite, server
from studio_runtime import audio_exporters, audio_kit, audio_post, voice_identity


def test_lite_snapshot_rejects_modified_and_unexpected_files(tmp_path, monkeypatch):
    contents = b"reviewed config"
    digest = hashlib.sha256(contents).hexdigest()
    bundle = replace(qwen_lite.SNAPSHOT, files={"config.json": (len(contents), digest)})
    path = tmp_path / "config.json"
    path.write_bytes(contents)
    bundle.verify(tmp_path)

    path.write_bytes(b"corruptd config")
    with pytest.raises(FileNotFoundError, match="SHA-256"):
        bundle.verify(tmp_path)

    path.write_bytes(contents)
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="unexpected files"):
        bundle.verify(tmp_path)


def test_lite_receipt_marks_verified_files_installed(tmp_path, monkeypatch):
    contents = b"reviewed config"
    bundle = replace(qwen_lite.SNAPSHOT, files={"config.json": (len(contents), hashlib.sha256(contents).hexdigest())})
    monkeypatch.setattr(qwen_lite, "SNAPSHOT", bundle)
    snapshot = tmp_path / qwen_lite.SUBDIR
    snapshot.mkdir(parents=True)
    path = snapshot / "config.json"
    path.write_bytes(contents)
    assert not bundle.installed(snapshot)
    assert qwen_lite.main(["--models-dir", str(tmp_path)]) == 0
    assert bundle.installed(snapshot)
    path.write_bytes(b"corrupt")
    assert not bundle.installed(snapshot)


def test_qwen_lite_voice_identity_keeps_presets_without_cloning(tmp_path):
    wav = tmp_path / "sample.wav"
    data = audio_post.synthesize_procedural_vo("Hello", sample_rate=24000)
    audio_post.write_wav(wav, data, sample_rate=24000)
    voices = tmp_path / "voices"
    voice_identity.save_voice_identity(
        voices, name="NPC", engine="qwen3_tts_clone", reference_wav_path=wav, reference_text="Hello",
    )
    lite = voice_identity.save_voice_identity(
        voices, name="NPC", engine="qwen3_tts_lite", speaker_preset="Ryan", language="Italian",
        voice_description="deep", default_emotion="angry", default_delivery_style="speaks fast",
    )
    assert lite["speaker_preset"] == "Ryan"
    assert lite["language"] == "Italian"
    assert lite["model"]["revision"] == "85e237c12c027371202489a0ec509ded67b5e4b5"
    assert lite["reference_wav_rel"] == lite["reference_text"] == lite["voice_description"] == ""
    assert lite["default_emotion"] == "neutral"
    with pytest.raises(ValueError, match="preset speakers"):
        voice_identity.lock_take_as_voice_anchor(voices, lite["id"], wav)
    with pytest.raises(ValueError, match="preset speakers"):
        voice_identity.save_voice_identity(
            voices, name="NPC", engine="qwen3_tts_lite", reference_wav_path=wav,
        )


@pytest.mark.asyncio
async def test_laptop_audio_advertises_lite_and_rejects_upstream(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_GPU_PROFILE", "laptop-6gb")
    monkeypatch.setattr(server, "_torch_cuda_stats", lambda: {})
    manager = server.AudioEngineManager(tmp_path / "models", (tmp_path,))
    async with TestClient(TestServer(server.build_audio_app(manager))) as client:
        status = await (await client.get("/status")).json()
        assert set(status["engines"]) == {
            "procedural_synth", "procedural_vo", "procedural_music", "qwen3_tts_lite", "ace_step_lite"
        }
        lite = status["engines"]["qwen3_tts_lite"]
        assert lite["installed"] is False
        assert lite["device"] == "cpu"
        assert lite["revision"] == "85e237c12c027371202489a0ec509ded67b5e4b5"

        blocked = await client.post("/generate/music", json={"engine": "ace_step_1_5", "prompt": "Calm piano"})
        assert blocked.status == 400
        default = await client.post("/generate/tts", json={"text": "Hello", "out_dir": str(tmp_path / "raw")})
        assert (await default.json())["engine"] == "procedural_vo"
        missing = await client.post("/generate/tts", json={
            "engine": "qwen3_tts_lite", "text": "Hello", "out_dir": str(tmp_path / "raw")
        })
        assert missing.status == 412
        assert "snapshot" in await missing.text()

        candidate = status["engines"]["ace_step_lite"]
        assert candidate["installed"] is False
        assert candidate["device"] == "cpu"
        missing_music = await client.post("/generate/music", json={
            "engine": "ace_step_lite", "prompt": "Calm piano", "out_dir": str(tmp_path / "raw")
        })
        assert missing_music.status == 412
        assert "snapshot" in await missing_music.text()


def test_audio_kit_routes_lite_to_cpu_service_without_evicting_comfy(tmp_path):
    kit = audio_kit.create_audio_kit(
        tmp_path,
        name="Dialogue",
        prompt="NPC",
        category="vo",
        engine="qwen3_tts_lite",
        cues=[{"cue_id": "welcome", "text": "Welcome, traveler!", "speaker_preset": "Ryan"}],
        variants=1,
        generate_gpu=False,
    )
    urls = []

    def http_post(url, payload, _timeout_s):
        urls.append(url)
        if url.endswith("/generate/tts"):
            assert payload["engine"] == "qwen3_tts_lite"
            assert payload["speaker_preset"] == "Ryan"
            assert payload["allow_procedural_fallback"] is False
            data = audio_post.synthesize_procedural_vo("Welcome", sample_rate=24000)
            raw = audio_post.write_wav(Path(payload["out_dir"]) / "sample.wav", data, sample_rate=24000)
            return {
                "engine": "qwen3_tts_lite", "files": [{"raw_wav_path": str(raw)}], "device": "cpu",
                "repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                "revision": "85e237c12c027371202489a0ec509ded67b5e4b5",
            }
        return {"ok": True}

    done = run_audio_kit_generation(tmp_path, kit["id"], http_post_fn=http_post)
    assert done["status"] == "ready"
    assert done["takes"][0]["engine"] == "qwen3_tts_lite"
    assert done["takes"][0]["license_tier"] == "apache_2_0"
    assert [url.rsplit("8192", 1)[-1] for url in urls] == ["/generate/tts", "/unload"]


def test_ace_lite_worker_preserves_model_provenance_in_export(tmp_path):
    kits = tmp_path / "kits"
    packs = tmp_path / "packs"
    kit = audio_kit.create_audio_kit(
        kits, name="Short loop", prompt="Calm piano", category="music", engine="ace_step_lite",
        variants=1, duration_s=2, generate_gpu=False,
    )
    expected_model = {**ace_lite.PROVENANCE, "runtime_sha256": "a" * 64}
    urls = []

    def http_post(url, payload, _timeout_s):
        urls.append(url)
        if not url.endswith("/generate/music"):
            return {"ok": True}
        assert payload["engine"] == "ace_step_lite"
        assert payload["allow_procedural_fallback"] is False
        data = audio_post.synthesize_procedural_music("Calm piano", duration_s=2, sample_rate=48000)
        raw = audio_post.write_wav(Path(payload["out_dir"]) / "sample.wav", data, sample_rate=48000)
        return {"engine": "ace_step_lite", "files": [{"raw_wav_path": str(raw)}], **expected_model}

    done = run_audio_kit_generation(kits, kit["id"], http_post_fn=http_post)
    assert done["takes"][0]["model"] == expected_model
    assert done["takes"][0]["license_tier"] == "mit"
    assert [url.rsplit("8192", 1)[-1] for url in urls] == ["/generate/music", "/unload"]
    export = audio_exporters.export_audio_kit_pack(kits, packs, kit["id"], include_ogg=False)
    manifest = json.loads((packs / export["pack_id"] / "audio_manifest.json").read_text(encoding="utf-8"))
    assert manifest["cues"][0]["model"] == expected_model
