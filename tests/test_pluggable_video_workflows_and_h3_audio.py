"""End-to-End Suite for Pluggable ComfyUI Video Workflows, MiniMax H3 + Synced Stereo Audio & Godot 4 Timeline Export."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
from typing import Any
import urllib.parse
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_runtime import (  # noqa: E402
    animation_timeline,
    audio_kit,
    audio_post,
    video_workflow_adapters,
)
from studio_ui import server as ui_server  # noqa: E402


def _make_sprite_rgba(w: int = 128, h: int = 128, shift_x: int = 0, color: tuple[int, int, int] = (75, 165, 240)) -> Image.Image:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    x0 = max(8, w // 4 + shift_x)
    x1 = min(w - 8, (3 * w) // 4 + shift_x)
    dr.ellipse([x0, h // 5, x1, (4 * h) // 5], fill=(*color, 255), outline=(20, 24, 32, 255), width=3)
    return im


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_stereo_impact_wav_bytes(*, sr: int = 44100, lead_silence_s: float = 0.25, burst_s: float = 0.45) -> bytes:
    """Create stereo WAV with intentional 250ms quiet wind-up before impact so we can prove phase sync is preserved."""
    n_lead = int(round(sr * lead_silence_s))
    n_burst = int(round(sr * burst_s))
    t = np.linspace(0.0, burst_s, n_burst, endpoint=False, dtype=np.float32)
    env = np.exp(-5.0 * t).astype(np.float32)
    left = 0.72 * np.sin(2.0 * np.pi * 220.0 * t) * env
    right = 0.68 * np.sin(2.0 * np.pi * 330.0 * t) * env
    arr = np.zeros((n_lead + n_burst, 2), dtype=np.float32)
    arr[n_lead:, 0] = left
    arr[n_lead:, 1] = right
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "impact.wav"
        audio_post.write_wav(p, arr, sample_rate=sr)
        return p.read_bytes()


def _encode_sprite_mp4_bytes(frame_count: int = 39, w: int = 128, h: int = 128) -> bytes:
    import cv2  # noqa: PLC0415
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        vp = Path(td) / "vhs_out.mp4"
        writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
        assert writer.isOpened()
        try:
            for idx in range(frame_count):
                bg = np.full((h, w, 3), (27, 30, 36), dtype=np.uint8)
                spr = _make_sprite_rgba(
                    w,
                    h,
                    shift_x=int(round(np.sin(idx * 0.25) * 14)),
                    color=(230, 80, 200) if idx == frame_count - 1 else (80, 180, 240),
                )
                stage = Image.fromarray(bg, "RGB").convert("RGBA")
                stage.alpha_composite(spr)
                rgb = np.asarray(stage.convert("RGB"), dtype=np.uint8)
                writer.write(rgb[:, :, ::-1])
        finally:
            writer.release()
        return vp.read_bytes()


def test_minimax_h3_frame_snapping_object_info_probe_and_fl2va_audio_graph(tmp_path: Path) -> None:
    # 1. MiniMax H3 17k + 5 temporal grid snapping
    assert video_workflow_adapters.snap_minimax_h3_frames(39) == 39
    assert video_workflow_adapters.snap_minimax_h3_frames(124) == 124
    snapped_default = video_workflow_adapters.snap_minimax_h3_frames(25, target_frames=16, fps=12.0)
    assert (snapped_default - 5) % 17 == 0 and snapped_default == 39

    # 2. Live /object_info capability probe for MiniMax H3 + Audio VAE + GGUF fallback
    fake_object_info = {
        "UNETLoader": {
            "input": {"required": {"unet_name": [["minimax_h3_fl2va_pruned_int8_convrot.safetensors"]]}}
        },
        "UnetLoaderGGUF": {
            "input": {"required": {"unet_name": [["minimax_h3_fl2va_q4_k_m.gguf"]]}}
        },
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"]],
                    "type": [["stable_diffusion", "wan", "minimax"]],
                }
            }
        },
        "VAELoader": {
            "input": {
                "required": {
                    "vae_name": [[
                        "minimax_h3_video_vae_fp16.safetensors",
                        "minimax_h3_audio_vae_fp32.safetensors",
                    ]]
                }
            }
        },
        "MiniMaxH3FirstLastFrameToVideo": {"input": {"required": {}}},
        "MiniMaxH3SigmaShift": {"input": {"required": {}}},
        "VAEDecodeAudio": {"input": {"required": {}}},
        "SaveAudio": {"input": {"required": {}}},
    }
    caps = video_workflow_adapters.probe_comfy_video_capabilities(object_info_override=fake_object_info)
    assert caps["minimax_h3_ready"] is True
    assert caps["minimax_h3_audio_ready"] is True
    assert caps["wan2_2_ready"] is False  # Zero Wan 2.2 weights required!

    graph, meta = video_workflow_adapters.build_pluggable_video_prompt(
        "h3",  # friendly alias -> minimax_h3
        base_url="http://127.0.0.1:59999",
        start_uploaded="hero_start.png",
        end_uploaded="hero_strike.png",
        prompt_text="heavy greatsword cleave with metallic ring",
        negative_text="blurry, extra limbs",
        seed=1337,
        width=512,
        height=512,
        frames=25,
        target_frames=16,
        fps=12.0,
        steps=6,
        cfg=1.0,
        output_prefix="hero_h3_test",
        sync_audio=True,
        output_root=tmp_path,
        object_info_override=fake_object_info,
    )
    assert meta["backend"] == "minimax_h3"
    assert meta["audio_wired"] is True
    assert meta["length"] == 39
    assert graph["2"]["inputs"]["type"] == "minimax"
    assert graph["7"]["class_type"] == "MiniMaxH3FirstLastFrameToVideo"
    assert graph["7"]["inputs"]["first_frame"] == ["4", 0]
    assert graph["7"]["inputs"]["last_frame"] == ["6", 0]
    assert graph["8"]["class_type"] == "MiniMaxH3SigmaShift"
    assert graph["13"]["class_type"] == "VAEDecodeAudio"
    assert graph["14"]["class_type"] == "SaveAudio"

    # GGUF model override switches loader to UnetLoaderGGUF automatically
    gguf_graph, _ = video_workflow_adapters.build_minimax_h3_workflow(
        "hero_start.png",
        None,
        "idle",
        "",
        42,
        512,
        512,
        22,
        6,
        1.0,
        "gguf_test",
        capabilities=caps,
        model_overrides={"unet_name": "minimax_h3_fl2va_q4_k_m.gguf"},
        output_root=tmp_path,
    )
    assert gguf_graph["1"]["class_type"] == "UnetLoaderGGUF"

    # Clear actionable error if ComfyUI is reachable without MiniMax H3 weights/nodes
    with pytest.raises(RuntimeError, match="MiniMax H3 selected"):
        video_workflow_adapters.build_pluggable_video_prompt(
            "minimax_h3",
            base_url="http://127.0.0.1:59999",
            start_uploaded="a.png",
            end_uploaded=None,
            prompt_text="walk",
            negative_text="",
            seed=1,
            width=512,
            height=512,
            frames=22,
            target_frames=8,
            fps=12.0,
            steps=6,
            cfg=1.0,
            output_prefix="err_test",
            output_root=tmp_path,
            object_info_override={"UNETLoader": {"input": {"required": {"unet_name": [["qwen_image.safetensors"]]}}}},
        )


def test_custom_workflow_zero_edit_smart_binding_and_token_injection() -> None:
    # Deliberately put NEGATIVE prompt at lower node ID ("10") and POSITIVE prompt at higher node ID ("20")
    # with NO titles and NO {{TOKENS}} — `_trace_conditioning_roles` must trace KSampler links accurately!
    unmodified_export_api_json = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "any_local_video.safetensors"}},
        "5": {"class_type": "LoadImage", "inputs": {"image": "old_placeholder.png"}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"text": "old negative", "clip": ["1", 1]}},
        "20": {"class_type": "CLIPTextEncode", "inputs": {"text": "old positive", "clip": ["1", 1]}},
        "25": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": 768, "height": 768, "length": 49, "batch_size": 1}},
        "30": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 1,
                "steps": 10,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["20", 0],
                "negative": ["10", 0],
                "latent_image": ["25", 0],
            },
        },
        "40": {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["1", 2]}},
        "50": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["40", 0],
                "audio": ["1", 0],
                "filename_prefix": "old_prefix",
                "format": "video/h264-mp4",
                "save_output": False,
            },
        },
    }

    bound, rep = video_workflow_adapters.bind_custom_comfy_workflow(
        unmodified_export_api_json,
        start_uploaded="uploaded_knight.png",
        end_uploaded=None,
        prompt_text="knight shield bash",
        negative_text="flicker, camera pan",
        seed=8888,
        width=512,
        height=512,
        frames=33,
        steps=16,
        cfg=3.5,
        output_prefix="bash_out",
    )
    assert rep["prompt_node"] == "20"
    assert rep["negative_node"] == "10"
    assert rep["outputs_synced_audio"] is True
    assert bound["5"]["inputs"]["image"] == "uploaded_knight.png"
    assert bound["20"]["inputs"]["text"] == "knight shield bash"
    assert bound["10"]["inputs"]["text"] == "flicker, camera pan"
    assert bound["30"]["inputs"]["seed"] == 8888
    assert bound["30"]["inputs"]["steps"] == 16
    assert bound["30"]["inputs"]["cfg"] == 3.5
    assert bound["25"]["inputs"]["width"] == 512
    assert bound["25"]["inputs"]["length"] == 33
    assert bound["50"]["inputs"]["filename_prefix"] == "bash_out"
    assert bound["50"]["inputs"]["save_output"] is True

    # Bundled MiniMax H3 template uses explicit {{TOKENS}} — verify numeric types are preserved
    bundled_h3 = video_workflow_adapters.load_custom_workflow_doc("minimax_h3_fl2va_audio")
    b_graph, b_rep = video_workflow_adapters.bind_custom_comfy_workflow(
        bundled_h3["prompt"],
        start_uploaded="s.png",
        end_uploaded="e.png",
        prompt_text="leap slam",
        negative_text="blur",
        seed=909,
        width=512,
        height=512,
        frames=39,
        steps=6,
        cfg=1.0,
        output_prefix="h3_tpl",
    )
    assert isinstance(b_graph["9"]["inputs"]["seed"], int) and b_graph["9"]["inputs"]["seed"] == 909
    assert isinstance(b_graph["7"]["inputs"]["length"], int) and b_graph["7"]["inputs"]["length"] == 39
    assert b_graph["4"]["inputs"]["image"] == "s.png"
    assert b_graph["6"]["inputs"]["image"] == "e.png"
    assert "SEED" in b_rep["used_tokens"]

    # UI-canvas format JSON (`nodes` + `links`) must be rejected with clear Export (API) guidance
    with pytest.raises(ValueError, match="Export \\(API\\)"):
        video_workflow_adapters.validate_comfy_api_graph({"nodes": [{"id": 1}], "links": []})

    for bad_id in ("../escape", "sub/dir", "..", ""):
        with pytest.raises(ValueError, match="Invalid video workflow ID"):
            video_workflow_adapters.validate_workflow_id(bad_id)


def test_end_to_end_minimax_h3_and_custom_vhs_batch_with_synced_timeline_and_godot4_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path / "output"
    jobs_root = out_root / "jobs"
    job_id = "20261206_190000_knight_h3"
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)

    start_path = job_dir / "knight_idle_start.png"
    end_path = job_dir / "knight_strike_end.png"
    _make_sprite_rgba(128, 128, shift_x=-8).save(start_path, "PNG")
    _make_sprite_rgba(128, 128, shift_x=12, color=(235, 110, 70)).save(end_path, "PNG")

    # Prepare synthetic ComfyUI media payloads:
    # - 12 PNG frames + stereo WAV with 250ms leading wind-up for MiniMax H3
    # - 39-frame MP4 clip for custom VHS_VideoCombine workflow
    h3_frame_bytes = [
        _png_bytes(
            Image.alpha_composite(
                Image.new("RGBA", (128, 128), (27, 30, 36, 255)),
                _make_sprite_rgba(128, 128, shift_x=int((i - 6) * 2)),
            ).convert("RGB")
        )
        for i in range(12)
    ]
    h3_wav_bytes = _make_stereo_impact_wav_bytes(sr=44100, lead_silence_s=0.25, burst_s=0.45)
    vhs_mp4_bytes = _encode_sprite_mp4_bytes(frame_count=39, w=128, h=128)

    submitted_prompts: list[dict[str, Any]] = []
    history_store: dict[str, dict[str, Any]] = {}
    upload_counter = 0

    mock_object_info = {
        "UNETLoader": {"input": {"required": {"unet_name": [["minimax_h3_fl2va_pruned_int8_convrot.safetensors"]]}}},
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"]],
                    "type": [["minimax"]],
                }
            }
        },
        "VAELoader": {
            "input": {
                "required": {
                    "vae_name": [[
                        "minimax_h3_video_vae_fp16.safetensors",
                        "minimax_h3_audio_vae_fp32.safetensors",
                    ]]
                }
            }
        },
        "MiniMaxH3FirstLastFrameToVideo": {"input": {"required": {}}},
        "MiniMaxH3SigmaShift": {"input": {"required": {}}},
        "VAEDecodeAudio": {"input": {"required": {}}},
        "SaveAudio": {"input": {"required": {}}},
    }

    def _mock_http_json(url: str, data: dict | None = None, timeout: int = 120) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(url)
        if parsed.path in ("/system_stats", "/queue"):
            return {"system": {"os": "linux"}, "devices": [{"vram_free": 14 * 1024 * 1024 * 1024}]}
        if parsed.path == "/free":
            return {"ok": True}
        if parsed.path == "/object_info":
            return mock_object_info
        if parsed.path.startswith("/object_info/"):
            cls_name = parsed.path.split("/object_info/", 1)[1]
            return {cls_name: mock_object_info[cls_name]} if cls_name in mock_object_info else {}
        if parsed.path == "/prompt" and data is not None:
            prompt_graph = data["prompt"]
            submitted_prompts.append(prompt_graph)
            pid = f"pid_{len(submitted_prompts)}"
            is_vhs = any(n.get("class_type") == "VHS_VideoCombine" for n in prompt_graph.values())
            if is_vhs:
                history_store[pid] = {
                    "outputs": {
                        "8": {"gifs": [{"filename": "vhs_clip.mp4", "subfolder": "", "type": "output"}]}
                    }
                }
            else:
                history_store[pid] = {
                    "outputs": {
                        "11": {
                            "images": [
                                {"filename": f"h3_frame_{i:02d}.png", "subfolder": "", "type": "output"}
                                for i in range(len(h3_frame_bytes))
                            ]
                        },
                        "14": {
                            "audio": [{"filename": "h3_synced.wav", "subfolder": "", "type": "output"}]
                        },
                    }
                }
            return {"prompt_id": pid}
        if parsed.path.startswith("/history/"):
            pid = parsed.path.split("/history/", 1)[1]
            return {pid: history_store[pid]} if pid in history_store else {}
        return {}

    def _mock_upload_image(base_url: str, image_path: Path, upload_name: str) -> str:
        nonlocal upload_counter
        assert image_path.is_file()
        upload_counter += 1
        return f"uploaded_{upload_counter}.png"

    def _mock_view_bytes(base_url: str, item_info: dict[str, Any]) -> bytes:
        fn = str(item_info["filename"])
        if fn.startswith("h3_frame_"):
            idx = int(fn.split("_")[-1].split(".")[0])
            return h3_frame_bytes[idx]
        if fn == "h3_synced.wav":
            return h3_wav_bytes
        if fn == "vhs_clip.mp4":
            return vhs_mp4_bytes
        raise FileNotFoundError(fn)

    monkeypatch.setattr(studio_cli, "http_json", _mock_http_json)
    monkeypatch.setattr(studio_cli, "upload_image", _mock_upload_image)
    monkeypatch.setattr(video_workflow_adapters, "_http_get_json", lambda url, timeout=6.0: _mock_http_json(url))
    monkeypatch.setattr(video_workflow_adapters, "_comfy_view_bytes", _mock_view_bytes)
    comfy_url = "http://127.0.0.1:59988"

    if True:
        vhs_tpl = video_workflow_adapters.load_custom_workflow_doc("custom_vhs_i2v_template")["prompt"]
        manifest_path = job_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps({
                "projectId": "proj_h3_demo",
                "animDefaults": {
                    "out": str(job_dir),
                    "width": 384,
                    "height": 384,
                    "cellSize": 128,
                    "cols": 4,
                    "targetFrames": 8,
                    "fps": 12,
                    "cutout": "flood",
                    "bgHex": "#1B1E24",
                },
                "animations": [
                    {
                        "name": "knight_slash",
                        "start": str(start_path),
                        "end": str(end_path),
                        "prompt": "heavy sword slash with clang",
                        "videoBackend": "minimax_h3",
                        "syncAudio": True,
                    },
                    {
                        "name": "knight_dash",
                        "start": str(start_path),
                        "prompt": "quick forward dash",
                        "videoBackend": "custom_workflow",
                        "customWorkflow": vhs_tpl,
                    },
                ],
            }),
            encoding="utf-8",
        )

        rc = studio_cli.main([
            "batch",
            str(manifest_path),
            "--url", comfy_url,
            "--no-async-cutout",
        ])
        assert rc == 0
        assert len(submitted_prompts) == 2

        # 1. Verify MiniMax H3 animation + synced audio + timeline + approved Audio Kit
        assert (job_dir / "knight_slash_sheet.png").is_file()
        synced_wav = job_dir / "knight_slash_synced_audio.wav"
        assert synced_wav.is_file()
        wav_arr, wav_sr = audio_post.read_wav(synced_wav)
        assert wav_sr == 44100 and wav_arr.shape[1] == 2
        # Leading 250ms quiet wind-up MUST be preserved so sword impact stays synced to strike frame!
        first_200ms_peak = float(np.max(np.abs(wav_arr[: int(0.20 * wav_sr)])))
        burst_window_peak = float(np.max(np.abs(wav_arr[int(0.24 * wav_sr) : int(0.45 * wav_sr)])))
        assert first_200ms_peak < 1e-4
        assert burst_window_peak > 0.35

        anim_doc = json.loads((job_dir / "knight_slash_animation.json").read_text(encoding="utf-8"))
        assert anim_doc["syncedAudio"] == "knight_slash_synced_audio.wav"
        kit_id = anim_doc["syncedAudioKitId"]
        kit_obj = audio_kit.get_audio_kit(out_root / "audio_kits", kit_id)
        assert kit_obj is not None and kit_obj["status"] == "completed"
        assert kit_obj["project_id"] == "proj_h3_demo"

        tl_doc = json.loads((job_dir / "knight_slash_timeline.json").read_text(encoding="utf-8"))
        assert len(tl_doc["audio_cues"]) == 1
        cue0 = tl_doc["audio_cues"][0]
        assert cue0["frame_index"] == 0
        assert cue0["audio_kit_id"] == kit_id
        assert cue0["pitch_min"] == 1.0 and cue0["pitch_max"] == 1.0

        # 2. Verify Godot 4 timeline pack export bundles the synced MiniMax H3 stereo WAV + .import + GDScript!
        roots = {
            "jobs_root": jobs_root,
            "vfx_root": out_root / "vfx_kits",
            "dir_kits_root": out_root / "directional_characters",
            "audio_kits_root": out_root / "audio_kits",
        }
        gd_pack = animation_timeline.export_godot4_timeline_pack(
            roots,
            {"target_type": "job_animation", "source_id": job_id, "item_id": "knight_slash"},
            out_root / "audio_kits",
            out_root / "packs",
            godot_res_root="res://characters/knight",
        )
        assert gd_pack["ok"] is True
        assert gd_pack["cues_count"] == 1
        zip_p = out_root / "packs" / f"{gd_pack['pack_id']}.zip"
        assert zip_p.is_file()
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = set(zf.namelist())
            assert "animation_events.json" in names
            assert "scripts/animation_audio_sync.gd" in names
            assert any(n.startswith("audio/") and (n.endswith(".wav") or n.endswith(".ogg")) for n in names)
            assert any(n.startswith("audio/") and n.endswith(".import") for n in names)
            events_exported = json.loads(zf.read("animation_events.json").decode("utf-8"))
            assert events_exported["audio_cues"][0]["godot_res_path"].startswith("res://characters/knight/audio/")

        # 3. Verify custom VHS_VideoCombine MP4 workflow decoded all 39 frames cleanly & packed sheet
        assert (job_dir / "knight_dash_sheet.png").is_file()
        dash_meta = json.loads((job_dir / "knight_dash_anim_meta.json").read_text(encoding="utf-8"))
        assert dash_meta["video_backend"] == "custom_workflow"
        assert dash_meta["frames_generated"] == 39


@pytest.mark.asyncio
async def test_http_video_workflows_api_wav_streaming_and_mcp_126_tool_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path / "output"
    jobs_root = out_root / "jobs"
    job_id = "20261206_191500_http_test"
    jdir = jobs_root / job_id
    jdir.mkdir(parents=True)

    # Create a tiny valid animation + synced audio WAV inside jdir to test asset scanning + HTTP streaming
    _make_sprite_rgba(64, 64).save(jdir / "slash_sheet.png", "PNG")
    _make_sprite_rgba(64, 64).save(jdir / "slash_preview.gif", "GIF")
    _make_sprite_rgba(64, 64).save(jdir / "slash_frames_board.png", "PNG")
    (jdir / "slash_synced_audio.wav").write_bytes(_make_stereo_impact_wav_bytes(lead_silence_s=0.05, burst_s=0.15))
    (jdir / "slash_animation.json").write_text(
        json.dumps({"frameCount": 8, "columns": 4, "rows": 2, "fps": 12, "syncedAudio": "slash_synced_audio.wav", "syncedAudioKitId": "kit_demo"}),
        encoding="utf-8",
    )
    (jdir / "slash_anim_meta.json").write_text(
        json.dumps({"video_backend": "minimax_h3", "gen_s": 4.2, "pack_s": 0.4, "total_s": 4.6, "seed": 77}),
        encoding="utf-8",
    )

    monkeypatch.setattr(ui_server, "OUTPUT_ROOT", out_root)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", out_root / "audio_kits")

    app = ui_server.build_app(ui_server.StudioState())
    async with TestClient(TestServer(app)) as client:
        # Fetch CSRF session cookie via GET /
        r_index = await client.get("/")
        assert r_index.status == 200

        # 1. List built-in backends + bundled workflows
        r_list = await client.get("/api/video_workflows?probe=0")
        assert r_list.status == 200
        l_json = await r_list.json()
        backends = [b["backend"] for b in l_json["backends"]]
        assert backends == ["wan2.2", "minimax_h3", "ltx_video", "custom_workflow"]
        tpl_ids = {t["id"] for t in l_json["custom_workflows"]}
        assert "minimax_h3_fl2va_audio" in tpl_ids
        assert "custom_vhs_i2v_template" in tpl_ids

        # 2. Reject UI-canvas workflow upload with 400
        r_bad = await client.post(
            "/api/video_workflows",
            json={"id": "bad_ui_wf", "workflow": {"nodes": [{"id": 1}], "links": []}},
        )
        assert r_bad.status == 400

        # 3. Save, inspect, and delete a custom API workflow
        tpl_doc = video_workflow_adapters.load_custom_workflow_doc("custom_vhs_i2v_template")["prompt"]
        r_save = await client.post(
            "/api/video_workflows",
            json={"id": "my_ssd_h3_wf", "name": "My SSD H3 Workflow", "workflow": tpl_doc},
        )
        assert r_save.status == 200
        saved_wf = (await r_save.json())["workflow"]
        assert saved_wf["id"] == "my_ssd_h3_wf"
        assert saved_wf["binding_report"]["node_count"] == 8

        r_get = await client.get("/api/video_workflows/my_ssd_h3_wf")
        assert r_get.status == 200

        r_del = await client.delete("/api/video_workflows/my_ssd_h3_wf")
        assert r_del.status == 200

        # 4. Job asset scanner surfaces synced_audio_url + video_backend & streams WAV bytes cleanly
        r_assets = await client.get(f"/api/job_assets/{job_id}")
        assert r_assets.status == 200
        assets = (await r_assets.json())["assets"]
        anim_asset = next(a for a in assets if a["kind"] == "animation")
        assert anim_asset["video_backend"] == "minimax_h3"
        assert anim_asset["synced_audio_kit_id"] == "kit_demo"
        assert anim_asset["synced_audio_url"].startswith(f"/assets/{job_id}/slash_synced_audio.wav")

        r_wav = await client.get(anim_asset["synced_audio_url"])
        assert r_wav.status == 200
        wav_raw = await r_wav.read()
        assert wav_raw[:4] == b"RIFF"

    # 5. MCP 126-tool contract & new properties intact
    assert len(mcp_server.TOOLS) == 126
    anim_tool = next(t for t in mcp_server.TOOLS if t["name"] == "animate_sprite")
    props = anim_tool["inputSchema"]["properties"]
    assert props["video_backend"]["enum"] == ["wan2.2", "minimax_h3", "ltx_video", "custom_workflow"]
    assert "custom_workflow" in props
    assert "sync_audio" in props


@pytest.mark.asyncio
async def test_api_run_animate_manifest_and_standalone_cli_animate_h3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path / "output"
    jobs_root = out_root / "jobs"
    src_jid = "20261206_192000_hero_still"
    src_dir = jobs_root / src_jid
    src_dir.mkdir(parents=True)
    src_png = src_dir / "hero_concept_q4_s1_rgba_256.png"
    _make_sprite_rgba(128, 128).save(src_png, "PNG")

    monkeypatch.setattr(ui_server, "OUTPUT_ROOT", out_root)
    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "AUDIO_KITS_ROOT", out_root / "audio_kits")
    monkeypatch.setattr(ui_server, "PROJECTS_ROOT", out_root / "projects")
    monkeypatch.setattr(ui_server, "CHARACTERS_ROOT", out_root / "characters")

    state = ui_server.StudioState()

    async def _fake_enqueue(**kwargs: Any) -> dict[str, Any]:
        return {"queued": True, "queue_position": 1}

    monkeypatch.setattr(state, "enqueue_batch_job", _fake_enqueue)
    app = ui_server.build_app(state)
    async with TestClient(TestServer(app)) as client:
        await client.get("/")
        r_anim = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_jid,
                "sourceFile": src_png.name,
                "preset": "attack",
                "videoBackend": "minimax_h3",
                "syncAudio": True,
                "targetFrames": 12,
                "fps": 12,
            },
        )
        assert r_anim.status == 200
        res_anim = await r_anim.json()
        # No Wan lightning4 warning emitted when videoBackend is minimax_h3!
        assert "warnings" not in res_anim
        gen_manifest = json.loads((jobs_root / res_anim["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert gen_manifest["animDefaults"]["videoBackend"] == "minimax_h3"
        assert gen_manifest["animDefaults"]["syncAudio"] is True
        assert gen_manifest["animations"][0]["videoBackend"] == "minimax_h3"

        # Invalid custom_workflow without template/JSON returns 400 cleanly
        r_missing_wf = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_jid,
                "sourceFile": src_png.name,
                "videoBackend": "custom_workflow",
            },
        )
        assert r_missing_wf.status == 400

