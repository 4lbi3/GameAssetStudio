"""Slice 50 regression suite: Selective SageAttention 2.x, Wan 2.2 NVFP4, pixel_high tier,
quadruped Fun-Control guard, queue coalescing & batch animate/VFX endpoints, TorchCompileModel on Wan,
async_cutout overlap, and persistent warm worker protocol.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import types
from types import SimpleNamespace
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import studio as studio_cli  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def test_sage_attention2_node_detection_and_selective_wan_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stub_fp = types.ModuleType("folder_paths")
    stub_fp.get_output_directory = lambda: str(tmp_path)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", stub_fp)
    node_file = ROOT / "custom_nodes" / "studio_batch_nodes" / "__init__.py"
    spec = importlib.util.spec_from_file_location("studio_batch_nodes_s50_test", node_file)
    assert spec and spec.loader
    batch_nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch_nodes)

    # 1. Version < 2.0 (sageattention 1.0.6) is explicitly rejected to avoid Qwen/bf16 NaNs
    fake_v1 = SimpleNamespace(__version__="1.0.6", sageattn=lambda *a, **kw: None)
    monkeypatch.setattr(batch_nodes.importlib, "import_module", lambda name: fake_v1)
    fn_v1, msg_v1 = batch_nodes._detect_sageattn2_callable("auto")
    assert fn_v1 is None and "rejected" in msg_v1

    # 2. Missing package falls back cleanly to SDPA without raising
    def _missing(name: str):
        raise ImportError("no sageattention")

    monkeypatch.setattr(batch_nodes.importlib, "import_module", _missing)
    fn_miss, _ = batch_nodes._detect_sageattn2_callable("auto")
    assert fn_miss is None

    # 3. SageAttention 2.2 patches cloned ComfyUI model and routes CUDA HND/NHD attention safely
    calls: list[dict[str, Any]] = []

    def _fake_sage2(q, k, v, *, tensor_layout="HND", is_causal=False):
        calls.append({"shape": tuple(q.shape), "layout": tensor_layout, "causal": is_causal})
        return q * 2.0

    fake_v2 = SimpleNamespace(
        __version__="2.2.0",
        sageattn=_fake_sage2,
        sageattn_qk_int8_pv_fp16_cuda=_fake_sage2,
    )
    monkeypatch.setattr(batch_nodes.importlib, "import_module", lambda name: fake_v2)
    fn_v2, msg_v2 = batch_nodes._detect_sageattn2_callable("auto")
    assert fn_v2 is _fake_sage2 and "2.2.0" in msg_v2

    class _DummyModel:
        def __init__(self) -> None:
            self.model_options: dict[str, Any] = {}

        def clone(self):
            dup = _DummyModel()
            dup.model_options = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.model_options.items()}
            return dup

    m0 = _DummyModel()
    node = batch_nodes.StudioPatchSageAttention()
    (patched,) = node.patch(m0, enabled=True, backend="auto")
    assert patched is not m0
    override = patched.model_options["transformer_options"]["optimized_attention_override"]
    assert callable(override)
    # CPU tensor gracefully falls back to original_func without raising
    q_cpu = torch.ones((1, 4, 16, 64), dtype=torch.bfloat16)
    fallback_out = override(lambda *a, **kw: "sdpa_fallback", q_cpu, q_cpu, q_cpu, 4, skip_reshape=True)
    assert fallback_out == "sdpa_fallback"

    # Disabled / sdpa leaves original model untouched
    (unpatched,) = node.patch(m0, enabled=False, backend="auto")
    assert unpatched is m0
    (sdpa_only,) = node.patch(m0, enabled=True, backend="sdpa")
    assert sdpa_only is m0

    # 4. Selective graph wiring: Wan 2.2 gets StudioPatchSageAttention & TorchCompileModel when enabled,
    #    while Qwen-Image NEVER gets StudioPatchSageAttention.
    g_hi = studio_cli.build_wan22_phase_high_prompt(
        "s.png", None, "knight", "blur", 1, 512, 512, 21, 16, 3.5, 8.0, True, "hi",
        compile_backend="inductor", sage_attention="auto",
    )
    assert g_hi["54_sage"]["class_type"] == "StudioPatchSageAttention"
    assert g_hi["54_compile"]["class_type"] == "TorchCompileModel"
    assert g_hi["54_compile"]["inputs"]["backend"] == "inductor"
    assert g_hi["57"]["inputs"]["model"] == ["54_compile", 0]

    g_lo = studio_cli.build_wan22_phase_low_prompt(
        "s.png", None, "knight", "blur", "lat.latent", 512, 512, 21, 16, 3.5, 8.0, True, "lo",
        sage_attention="cuda_fp16",
    )
    assert g_lo["55_sage"]["class_type"] == "StudioPatchSageAttention"
    assert g_lo["55_sage"]["inputs"]["backend"] == "cuda_fp16"

    g_fun = studio_cli.build_wan22_fun_control_prompt(
        "hero.png", ["p0.png"], "knight", "blur", 1, 512, 512, 17, 16, 3.5, 8.0, True, "fun",
        sage_attention="auto",
    )
    assert g_fun["54_sage"]["class_type"] == "StudioPatchSageAttention"
    assert g_fun["55_sage"]["class_type"] == "StudioPatchSageAttention"

    g_qwen = studio_cli.build_concept_prompt("knight", "blur", 1, 20, 768, 768, "k")
    g_edit = studio_cli.build_edit_2511_prompt(["h.png"], "knight", "blur", 1, "nvfp4", 20, False, 768, 768, "k_e")
    assert all(n.get("class_type") != "StudioPatchSageAttention" for n in g_qwen.values())
    assert all(n.get("class_type") != "StudioPatchSageAttention" for n in g_edit.values())


def test_wan_nvfp4_resolution_and_download_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio_cli, "gpu_supports_nvfp4", lambda: True)
    diff_dir = tmp_path / "diffusion_models"
    diff_dir.mkdir(parents=True)

    # Fallback to FP8 when NVFP4 files are missing
    hi, lo, q = studio_cli.resolve_wan_unet_files("auto", models_dir=diff_dir)
    assert q == "fp8"
    assert hi == studio_cli.WAN_HIGH_FP8_FILE and lo == studio_cli.WAN_LOW_FP8_FILE

    # Partial NVFP4 (high only, missing low) still falls back safely to FP8
    (diff_dir / "wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors").write_bytes(b"h")
    hi2, lo2, q2 = studio_cli.resolve_wan_unet_files("auto", models_dir=diff_dir)
    assert q2 == "fp8"

    # Both NVFP4 halves present -> auto resolves NVFP4 mixed weights
    (diff_dir / "wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors").write_bytes(b"l")
    hi3, lo3, q3 = studio_cli.resolve_wan_unet_files("auto", models_dir=diff_dir)
    assert q3 == "nvfp4"
    assert hi3 == "wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors"
    assert lo3 == "wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors"

    # Explicit quant="fp8" overrides NVFP4 availability
    hi4, lo4, q4 = studio_cli.resolve_wan_unet_files("fp8", models_dir=diff_dir)
    assert q4 == "fp8" and hi4 == studio_cli.WAN_HIGH_FP8_FILE

    # download_models.ps1 exposes verified anim_nvfp4 group & URLs
    dl_ps1 = (ROOT / "scripts" / "download_models.ps1").read_text(encoding="utf-8")
    assert "anim_nvfp4" in dl_ps1
    assert "GitMylo/Wan_2.2_nvfp4/resolve/main/wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors" in dl_ps1
    assert "GitMylo/Wan_2.2_nvfp4/resolve/main/wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors" in dl_ps1
    assert "10535921496" in dl_ps1

    # Dockerfile uses SageAttention 2.x multi-arch (RTX 30/40/50) block and omits sageattention==1.0.6
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "sageattention==1.0.6" not in df
    assert 'SAGEATTN_CUDA_ARCH="8.6;8.9;12.0"' in df
    assert 'TORCH_CUDA_ARCH_LIST="${SAGEATTN_CUDA_ARCH}"' in df
    assert "SAGEATTN_REF=v2.2.0" in df
    assert "--use-sage-attention" not in df.splitlines()[-1]


def test_quadruped_motion_control_guard() -> None:
    # Non-humanoid quadruped prompts trigger the guard cleanly
    assert studio_cli._is_non_humanoid_creature("fierce crimson volcanic bobcat monster lunging right") is True
    assert studio_cli._is_non_humanoid_creature("ancient mossy tortoise snapping forward") is True
    assert studio_cli._is_non_humanoid_creature("pixel warrior lunging forward", negative="humanoid, wings") is True

    # Standard bipedal hero knight does NOT trigger quadruped guard
    assert studio_cli._is_non_humanoid_creature("clockwork knight armored warrior slashing sword right") is False


@pytest.mark.asyncio
async def test_pixel_high_tier_batch_endpoints_and_coalescing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs_root = tmp_path / "studio_jobs"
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

    src_job = "20261125_000001_hero_stills"
    src_dir = jobs_root / src_job
    src_dir.mkdir(parents=True)
    src_file = "pyrolynx_concept_nvfp4_s1_pixel96_512.png"
    Image.new("RGBA", (64, 64), (200, 70, 30, 255)).save(src_dir / src_file, "PNG")

    state = ui_server.StudioState()
    state.queue_paused = True  # Keep items in queued state for coalescing & manifest inspection
    app = ui_server.build_app(state)

    async with TestClient(TestServer(app)) as client:
        # 1. pixel_high produces 512x512, 16 steps, cfg=3.5, noLightning=True, 21 frames, zero lightning warning
        r1 = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_job,
                "sourceFile": src_file,
                "preset": "attack",
                "qualityTier": "pixel_high",
                "targetFrames": 12,
                "wanQuant": "nvfp4",
                "compileBackend": "inductor",
            },
        )
        assert r1.status == 200
        d1 = await r1.json()
        assert "warnings" not in d1
        m1 = json.loads((jobs_root / d1["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert m1["animDefaults"]["width"] == 512
        assert m1["animDefaults"]["steps"] == 16
        assert m1["animDefaults"]["cfg"] == 3.5
        assert m1["animDefaults"]["noLightning"] is True
        assert m1["animDefaults"]["wanQuant"] == "nvfp4"
        assert m1["animDefaults"]["compileBackend"] == "inductor"
        assert m1["animations"][0]["frames"] == 21

        # 2. Second single animate job (idle, targetFrames=8 -> 17 frames on pixel_high) coalesces automatically with #1
        r2 = await client.post(
            "/api/run/animate",
            json={
                "sourceJobId": src_job,
                "sourceFile": src_file,
                "preset": "idle",
                "qualityTier": "pixel_high",
                "targetFrames": 8,
            },
        )
        assert r2.status == 200
        d2 = await r2.json()
        m2 = json.loads((jobs_root / d2["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert m2["animations"][0]["frames"] == 17

        coalesced_anims = ui_server._collect_coalescable_anim_batch(state.queue_items, state.queue_items[0])
        assert len(coalesced_anims) == 2

        # 3. batch_animate endpoint creates one combined manifest with all items
        r_ab = await client.post(
            "/api/run/animate/batch",
            json={
                "jobName": "starter_trio",
                "qualityTier": "pixel_high",
                "pixelArtGrid": 96,
                "items": [
                    {"sourceJobId": src_job, "sourceFile": src_file, "preset": "idle", "jobName": "pyro_a"},
                    {"sourceJobId": src_job, "sourceFile": src_file, "preset": "attack", "jobName": "pyro_b"},
                ],
            },
        )
        assert r_ab.status == 200
        dab = await r_ab.json()
        assert dab["items"] == 2
        mab = json.loads((jobs_root / dab["job_id"] / "manifest.json").read_text(encoding="utf-8"))
        assert len(mab["animations"]) == 2
        assert mab["animations"][0]["name"] == "pyro_a_idle"
        assert mab["animations"][1]["name"] == "pyro_b_attack"

        # 4. Individual VFX kit jobs within the same project coalesce cleanly, and /api/vfx_kits/generate_batch builds one combined batch spec
        ui_server.projects.create_project(proj_root, project_id="proj_vfx", name="VFX Project")
        rv1 = await client.post("/api/vfx_kits/generate", json={"name": "Ember Slash", "effectType": "slash", "pixelCrisp": True, "projectId": "proj_vfx"})
        rv2 = await client.post("/api/vfx_kits/generate", json={"name": "Storm Burst", "effectType": "burst", "pixelCrisp": True, "projectId": "proj_vfx"})
        assert rv1.status == 200 and rv2.status == 200
        vfx_q = [it for it in state.queue_items if it["kind"] == "vfx_kit"]
        coalesced_vfx = ui_server._collect_coalescable_vfx_batch(state.queue_items, vfx_q[0])
        assert len(coalesced_vfx) == 2

        rvb = await client.post(
            "/api/vfx_kits/generate_batch",
            json={
                "tier": "pbr20",
                "kits": [
                    {"name": "Batch Spark A", "effectType": "burst", "pixelCrisp": True},
                    {"name": "Batch Spark B", "effectType": "slash", "pixelCrisp": True},
                ],
            },
        )
        assert rvb.status == 200
        dvb = await rvb.json()
        assert dvb["items"] == 2 and len(dvb["vfx_kits"]) == 2


def test_mcp_batch_tool_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, str, dict | None]] = []

    def _fake_http(path: str, method: str = "GET", body: dict | None = None, timeout: float = 30.0):
        captured.append((method, path, body))
        return {"ok": True, "job_id": "20261125_batch_stub"}

    monkeypatch.setattr(mcp_server, "_http_json", _fake_http)

    res_anim = mcp_server._handle_tool_call(
        "batch_animate_sprites",
        {
            "items": [{"source_job_id": "j1", "source_file": "a.png", "preset": "attack"}],
            "quality_tier": "pixel_high",
            "wan_quant": "nvfp4",
            "compile_backend": "cudagraphs",
        },
    )
    assert res_anim["ok"] is True
    assert captured[-1][0] == "POST" and captured[-1][1] == "/api/run/animate/batch"
    assert captured[-1][2]["qualityTier"] == "pixel_high"
    assert captured[-1][2]["wanQuant"] == "nvfp4"
    assert captured[-1][2]["compileBackend"] == "cudagraphs"

    res_vfx = mcp_server._handle_tool_call(
        "batch_generate_vfx_kits",
        {
            "kits": [{"name": "Spark A", "effect_type": "burst", "pixel_crisp": True}],
            "tier": "pbr20",
        },
    )
    assert res_vfx["ok"] is True
    assert captured[-1][0] == "POST" and captured[-1][1] == "/api/vfx_kits/generate_batch"
    assert captured[-1][2]["kits"][0]["pixelCrisp"] is True


def test_async_cutout_runs_background_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_src = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), (40, 120, 210)).save(raw_src, "PNG")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    cut_threads: list[int] = []
    main_tid = threading.get_ident()

    monkeypatch.setattr(studio_cli, "release_persistent_birefnet_session", lambda: None)
    monkeypatch.setattr(studio_cli, "_discover_qwen_controlnet_patch", lambda _u: None)
    monkeypatch.setattr(studio_cli, "query_gpu_mem_used_mb", lambda: 1000)

    def _fake_http(url: str, data=None, timeout: int = 30):
        return {"prompt_id": f"pid_{time.monotonic_ns()}"}

    def _fake_wait(url: str, pid: str, timeout_s: int = 900):
        return {"outputs": {"9": {"images": [{"filename": "img.png", "subfolder": "", "type": "output"}]}}}

    def _fake_download(url: str, finfo: dict, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (40, 120, 210)).save(dst, "PNG")

    def _fake_cutout(cutout, rp, cp, *args, **kwargs):
        cut_threads.append(threading.get_ident())
        Image.new("RGBA", (64, 64), (40, 120, 210, 255)).save(cp, "PNG")
        return {"foreground_pct": 42.0, "clipped_edges": [], "edge_clipped": False}

    monkeypatch.setattr(studio_cli, "http_json", _fake_http)
    monkeypatch.setattr(studio_cli, "wait_for_prompt", _fake_wait)
    monkeypatch.setattr(studio_cli, "download_output_image", _fake_download)
    monkeypatch.setattr(studio_cli, "_run_cutout_entry", _fake_cutout)

    prof = tmp_path / "prof.json"
    prof.write_text(json.dumps({"quant": "nvfp4", "steps": 8, "cfg": 1.0, "width": 512, "height": 512, "cutout": "black"}), encoding="utf-8")
    items = [
        {"name": "item_1", "prompt": "gem", "out": str(out_dir), "seed": 1, "profile": str(prof), "cutout": "black"},
        {"name": "item_2", "prompt": "orb", "out": str(out_dir), "seed": 2, "profile": str(prof), "cutout": "black"},
    ]
    res = studio_cli._batch_run_image_group(
        "stills", items, {"profile": str(prof), "cutout": "black"}, tmp_path, "http://127.0.0.1:8188",
        skip_existing=False, async_cutout=True, profile_cache={}, two_phase_cond=False,
    )
    assert len(res["items"]) == 2
    assert len(cut_threads) == 2
    assert all(tid != main_tid for tid in cut_threads), "Expected async_cutout=True to run cutouts on background worker thread"
    assert all(it.get("foreground_pct") == 42.0 for it in res["items"])

    # Also exercise BiRefNet persistent session creation + cleanup (guards against async_sess_holder IndexError)
    fake_model = tmp_path / "biref.onnx"
    fake_model.write_bytes(b"fake")
    monkeypatch.setattr(studio_cli, "_host_has_onnxruntime", lambda: True)
    monkeypatch.setattr(studio_cli, "_host_birefnet_model", lambda: fake_model)
    monkeypatch.setattr(studio_cli, "_should_unload_for_birefnet", lambda _u: False)
    monkeypatch.setattr(studio_cli, "create_persistent_birefnet_session", lambda: object())
    monkeypatch.setattr(studio_cli, "_session_provider_name", lambda _s: "CPUExecutionProvider")
    prof_biref = tmp_path / "prof_biref.json"
    prof_biref.write_text(json.dumps({"quant": "nvfp4", "steps": 8, "cfg": 1.0, "width": 512, "height": 512, "cutout": "birefnet"}), encoding="utf-8")
    biref_items = [
        {"name": "bitem_1", "prompt": "gem", "out": str(out_dir), "seed": 11, "profile": str(prof_biref), "cutout": "birefnet"},
        {"name": "bitem_2", "prompt": "orb", "out": str(out_dir), "seed": 12, "profile": str(prof_biref), "cutout": "birefnet"},
    ]
    res_biref = studio_cli._batch_run_image_group(
        "stills", biref_items, {"profile": str(prof_biref), "cutout": "birefnet"}, tmp_path, "http://127.0.0.1:8188",
        skip_existing=False, async_cutout=True, profile_cache={}, two_phase_cond=False,
    )
    assert len(res_biref["items"]) == 2
    assert res_biref["provider"] == "CPUExecutionProvider"


def test_warm_worker_ndjson_protocol() -> None:
    worker_py = ROOT / "scripts" / "studio_worker.py"
    proc = subprocess.Popen(
        [sys.executable, "-u", str(worker_py)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(ROOT),
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        ready = json.loads(proc.stdout.readline())
        assert ready["event"] == "ready" and isinstance(ready["pid"], int)

        proc.stdin.write('{"cmd":"ping"}\n')
        proc.stdin.flush()
        pong = json.loads(proc.stdout.readline())
        assert pong["event"] == "pong"

        # Missing manifest returns clean non-zero exit event while keeping worker alive
        proc.stdin.write('{"cmd":"run_batch","job_id":"test_j1","args":["/nonexistent/manifest.json"]}\n')
        proc.stdin.flush()
        done_msg = None
        for _ in range(25):
            ev = json.loads(proc.stdout.readline())
            if ev.get("event") == "done":
                done_msg = ev
                break
        assert done_msg is not None and done_msg["job_id"] == "test_j1" and done_msg["exit_code"] != 0

        proc.stdin.write('{"cmd":"shutdown"}\n')
        proc.stdin.flush()
        bye = json.loads(proc.stdout.readline())
        assert bye["event"] == "bye"
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
