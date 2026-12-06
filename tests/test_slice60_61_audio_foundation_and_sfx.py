"""Slice 60-61 tests: self-contained Audio Foundation (DSP, QA, Godot 4 Exporter, Audio Server) & SFX Studio."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import download_audio_models, generate_audio_kit  # noqa: E402
from studio_audio import server as audio_server  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import audio_exporters, audio_kit, audio_post, audio_qa  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_audio_post_trim_lufs_limiter_loop_and_presets(tmp_path: Path) -> None:
    sr = 44100
    # 120ms dead silence followed by loud (+6 dB overdriven) impact burst
    silence = np.zeros((int(sr * 0.12), 2), dtype=np.float32)
    t = np.arange(int(sr * 0.6), dtype=np.float32) / float(sr)
    tone = (np.sin(2.0 * math.pi * 220.0 * t) * 1.8 * np.exp(-t * 5.0))[:, None]
    tone_stereo = np.repeat(tone, 2, axis=1)
    combined = np.vstack([silence, tone_stereo])

    raw_wav = audio_post.write_wav(tmp_path / "raw.wav", combined, sample_rate=sr)
    out_wav = tmp_path / "master.wav"
    res = audio_post.postprocess_audio_file(
        raw_wav,
        out_wav,
        category="sfx",
        dsp_preset="heavy_sub_punch",
        loop=False,
        export_ogg=True,
    )
    assert out_wav.is_file()
    assert res["trimmed_start_ms"] >= 100.0
    assert res["peak_dbtp"] <= -0.92
    assert abs(res["lufs_est"] - (-12.0)) <= 4.5

    qa = audio_qa.analyze_audio_file(out_wav, category="sfx", loop=False)
    assert qa["ok"] is True
    assert qa["score"] >= 80
    assert qa["checks"]["non_silent"] is True
    assert qa["checks"]["no_clipping"] is True
    assert qa["checks"]["snappy_onset"] is True
    assert qa["metrics"]["leading_silence_ms"] <= 15.0

    # All DSP presets run without NaN/Inf
    sample_arr = audio_post.synthesize_procedural_sfx("steel sword slash", duration_s=0.6, sample_rate=sr, seed=7)
    for preset in audio_post.DSP_PRESETS:
        proc = audio_post.apply_dsp_preset(sample_arr, sr, preset=preset)
        assert np.all(np.isfinite(proc))
        assert proc.shape[1] == 2

    # Seamless loop crossfade check
    ambient_t = np.arange(int(sr * 2.0), dtype=np.float32) / float(sr)
    drone = np.column_stack([
        0.5 * np.sin(2.0 * math.pi * 110.0 * ambient_t) + 0.2 * np.cos(2.0 * math.pi * 165.0 * ambient_t),
        0.5 * np.sin(2.0 * math.pi * 110.0 * ambient_t + 0.4),
    ]).astype(np.float32)
    raw_loop = audio_post.write_wav(tmp_path / "raw_loop.wav", drone, sample_rate=sr)
    out_loop = tmp_path / "loop.wav"
    audio_post.postprocess_audio_file(
        raw_loop,
        out_loop,
        category="ambient",
        loop=True,
        loop_crossfade_s=0.35,
        export_ogg=False,
    )
    loop_qa = audio_qa.analyze_audio_file(out_loop, category="ambient", loop=True)
    assert loop_qa["checks"]["loop_seamless"] is True
    assert loop_qa["metrics"]["loop_seam_delta"] <= 0.025


def test_audio_qa_catches_silence_clipping_and_delayed_onset(tmp_path: Path) -> None:
    sr = 44100
    # 1. Silence
    sil_wav = audio_post.write_wav(tmp_path / "silent.wav", np.zeros((sr // 2, 2), dtype=np.float32), sr)
    qa_sil = audio_qa.analyze_audio_file(sil_wav, category="sfx")
    assert qa_sil["ok"] is False
    assert qa_sil["checks"]["non_silent"] is False

    # 2. Clipped full-scale square wave
    clipped = np.ones((sr // 2, 2), dtype=np.float32)
    clip_wav = audio_post.write_wav(tmp_path / "clipped.wav", clipped, sr)
    qa_clip = audio_qa.analyze_audio_file(clip_wav, category="sfx")
    assert qa_clip["ok"] is False
    assert qa_clip["checks"]["no_clipping"] is False

    # 3. 100ms dead air before onset
    delayed = np.vstack([
        np.zeros((int(sr * 0.1), 2), dtype=np.float32),
        audio_post.synthesize_procedural_sfx("laser blast", duration_s=0.4, sample_rate=sr, seed=11),
    ])
    del_wav = audio_post.write_wav(tmp_path / "delayed.wav", delayed, sr)
    qa_del = audio_qa.analyze_audio_file(del_wav, category="sfx")
    assert qa_del["ok"] is False
    assert qa_del["checks"]["snappy_onset"] is False


def test_audio_kit_crud_mutual_exclusion_handshake_and_godot4_export(tmp_path: Path) -> None:
    kits_root = tmp_path / "audio_kits"
    packs_root = tmp_path / "packs"

    kit = audio_kit.create_audio_kit(
        kits_root,
        name="Dragon Sword SFX",
        prompt="heavy dragon steel slash impact",
        engine="stable_audio_open_small",
        duration_s=0.8,
        variants=2,
        dsp_preset="heavy_sub_punch",
        seed=501,
    )
    assert kit["license_tier"] == "commercial_indie"
    assert kit["status"] == "queued"

    # Mocked HTTP handshake verifies ComfyUI /free -> audio /generate/sfx -> audio /unload order
    calls: list[tuple[str, dict]] = []

    def _fake_http(url: str, payload: dict, timeout_s: float) -> dict:
        del timeout_s
        calls.append((url, payload))
        if url.endswith("/generate/sfx"):
            out_dir = Path(payload["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            files = []
            for idx in range(int(payload.get("variants") or 1)):
                arr = audio_post.synthesize_procedural_sfx(payload["prompt"], duration_s=0.6, sample_rate=44100, seed=90 + idx)
                rp = audio_post.write_wav(out_dir / f"mock_v{idx + 1}.wav", arr, 44100)
                files.append({"variant": idx + 1, "seed": 90 + idx, "raw_wav_path": str(rp), "duration_s": 0.6})
            return {"ok": True, "engine": "stable_audio_open_small", "files": files}
        return {"ok": True}

    done = generate_audio_kit.run_audio_kit_generation(
        kits_root,
        kit["id"],
        audio_url="http://studio-audio:8192",
        comfy_url="http://comfyui:8188",
        offline=False,
        http_post_fn=_fake_http,
    )
    assert [u for u, _ in calls] == [
        "http://comfyui:8188/free",
        "http://studio-audio:8192/generate/sfx",
        "http://studio-audio:8192/unload",
    ]
    assert calls[0][1] == {"unload_models": True, "free_memory": True}
    assert done["status"] == "ready"
    assert done["license_tier"] == "commercial_indie"
    assert len(done["takes"]) == 2
    assert all(t["qa"]["ok"] for t in done["takes"])

    # Verify /unload still runs even if /generate/sfx fails
    fail_calls: list[str] = []
    kit2 = audio_kit.create_audio_kit(
        kits_root,
        name="Failing TangoFlux",
        prompt="monster roar",
        engine="tangoflux",
        variants=1,
    )
    assert kit2["license_tier"] == "non_commercial_research"

    def _failing_http(url: str, payload: dict, timeout_s: float) -> dict:
        del payload, timeout_s
        fail_calls.append(url)
        if url.endswith("/generate/sfx"):
            raise RuntimeError("weights missing")
        return {"ok": True}

    with pytest.raises(RuntimeError, match="weights missing"):
        generate_audio_kit.run_audio_kit_generation(
            kits_root,
            kit2["id"],
            audio_url="http://studio-audio:8192",
            comfy_url="http://comfyui:8188",
            offline=False,
            allow_procedural_fallback=False,
            http_post_fn=_failing_http,
        )
    assert fail_calls == [
        "http://comfyui:8188/free",
        "http://studio-audio:8192/generate/sfx",
        "http://studio-audio:8192/unload",
    ]
    assert audio_kit.get_audio_kit(kits_root, kit2["id"])["status"] == "failed"

    # Review 1 take + Godot 4 export (approved_only=True)
    approved_tid = done["takes"][0]["take_id"]
    rev = audio_kit.set_take_review(kits_root, kit["id"], approved_tid, "approved", note="crisp metallic transient")
    assert rev["review_summary"]["approved"] == 1

    exp = audio_exporters.export_audio_kit_pack(
        kits_root,
        packs_root,
        kit["id"],
        target_engine="godot4",
        approved_only=True,
        include_wav=True,
        include_ogg=True,
    )
    assert exp["ok"] is True
    assert exp["exported_count"] == 1
    assert exp["license_tier"] == "commercial_indie"
    pack_dir = packs_root / exp["pack_id"]
    manifest = json.loads((pack_dir / "audio_manifest.json").read_text(encoding="utf-8"))
    assert manifest["license_tier"] == "commercial_indie"
    assert len(manifest["cues"]) == 1
    wav_imp = pack_dir / (manifest["cues"][0]["filename_wav"] + ".import")
    assert wav_imp.is_file()
    assert "edit/loop_mode=0" in wav_imp.read_text(encoding="utf-8")
    zip_p = packs_root / f"{exp['pack_id']}.zip"
    assert zip_p.is_file()
    with zipfile.ZipFile(zip_p, "r") as zf:
        assert "audio_manifest.json" in zf.namelist()


@pytest.mark.asyncio
async def test_audio_service_and_studio_ui_http_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Internal studio-audio app (procedural engine + /status + /unload)
    mgr = audio_server.AudioEngineManager(models_dir=tmp_path / "models_audio")
    audio_app = audio_server.build_audio_app(mgr)
    async with TestClient(TestServer(audio_app)) as aclient:
        rh = await aclient.get("/health")
        assert rh.status == 200
        rs = await aclient.get("/status")
        assert rs.status == 200
        ds = await rs.json()
        assert "stable_audio_open_small" in ds["engines"]
        assert ds["engines"]["stable_audio_open_small"]["license_tier"] == "commercial_indie"
        assert ds["engines"]["tangoflux"]["license_tier"] == "non_commercial_research"

        rg = await aclient.post("/generate/sfx", json={
            "prompt": "arcade coin pickup chime",
            "engine": "procedural_synth",
            "duration_s": 0.5,
            "variants": 2,
            "out_dir": str(tmp_path / "raw_sfx"),
            "base_name": "coin",
        })
        assert rg.status == 200
        dg = await rg.json()
        assert dg["ok"] is True
        assert len(dg["files"]) == 2
        assert Path(dg["files"][0]["raw_wav_path"]).is_file()

        ru = await aclient.post("/unload")
        assert ru.status == 200
        assert (await ru.json())["ok"] is True

    # 2. studio-ui Audio Lab routes + capabilities + path-traversal protection
    audio_root = tmp_path / "audio_kits"
    packs_root = tmp_path / "packs"
    jobs_root = tmp_path / "studio_jobs"
    audio_root.mkdir(parents=True)
    packs_root.mkdir(parents=True)
    jobs_root.mkdir(parents=True)
    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", audio_root)
    monkeypatch.setattr(ui_server, "PACKS_ROOT", packs_root)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    assert ".ogg" in ui_server.ALLOWED_SYNC_FILE_EXTS
    assert ".wav" in ui_server.ALLOWED_SYNC_FILE_EXTS

    state = ui_server.StudioState()
    ui_app = ui_server.build_app(state)
    async with TestClient(TestServer(ui_app)) as uclient:
        r_state = await uclient.get("/api/state")
        assert r_state.status == 200
        d_state = await r_state.json()
        assert d_state["server_version"] == "0.69.0"
        assert d_state["schema_version"] == 69
        assert d_state["capabilities"]["audio_studio"] is True

        r_as = await uclient.get("/api/audio/status")
        assert r_as.status == 200
        assert "engines" in (await r_as.json())

        r_gen = await uclient.post("/api/audio_kits/generate_sfx", json={
            "name": "UI Confirm Chime",
            "prompt": "clean crystal bell confirmation chime",
            "engine": "procedural_synth",
            "durationS": 0.6,
            "variants": 2,
            "generateGpu": False,
        })
        assert r_gen.status == 200
        d_gen = await r_gen.json()
        kid = d_gen["audio_kit"]["id"]

        # Run offline worker directly to populate takes & test asset serving + export routes
        generate_audio_kit.run_audio_kit_generation(audio_root, kid, offline=True)

        r_get = await uclient.get(f"/api/audio_kits/{kid}")
        assert r_get.status == 200
        d_get = await r_get.json()
        wav_rel = d_get["audio_kit"]["takes"][0]["wav_rel"]
        take_id = d_get["audio_kit"]["takes"][0]["take_id"]

        r_asset = await uclient.get(f"/api/audio_kits/{kid}/assets/{wav_rel}")
        assert r_asset.status == 200
        r_trav = await uclient.get(f"/api/audio_kits/{kid}/assets/..%2F..%2Fsecret.txt")
        assert r_trav.status in (400, 403, 404)

        r_rev = await uclient.post(f"/api/audio_kits/{kid}/review", json={"takeId": take_id, "reviewState": "approved"})
        assert r_rev.status == 200
        assert (await r_rev.json())["audio_kit"]["review_summary"]["approved"] == 1

        r_exp = await uclient.post(f"/api/audio_kits/{kid}/export", json={"targetEngine": "godot4", "approvedOnly": True})
        assert r_exp.status == 200
        assert (await r_exp.json())["exported_count"] == 1


def test_mcp_audio_tools_and_model_downloader_dry_run() -> None:
    names = {t["name"] for t in mcp_server.TOOLS}
    assert len(mcp_server.TOOLS) == 126
    for expected in (
        "generate_sfx",
        "batch_generate_sfx",
        "list_audio_kits",
        "get_audio_kit",
        "review_audio_kit",
        "export_audio_pack",
    ):
        assert expected in names

    assert download_audio_models.main(["--target", "all", "--dry-run"]) == 0
