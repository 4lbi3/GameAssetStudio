"""Regression & unit tests for Slice 22 lossless speed optimizations."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import types
import urllib.error

from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_ROOT = STUDIO_ROOT / "studio_runtime"
for _p in (str(RUNTIME_ROOT), str(STUDIO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import birefnet_cutout  # noqa: E402
import pack_spritesheet  # noqa: E402
from scripts import studio  # noqa: E402


def _make_sample_png(path: Path, color: tuple[int, int, int, int] = (220, 140, 40, 255), size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (27, 30, 36, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([size[0] // 4, size[1] // 4, (3 * size[0]) // 4, (3 * size[1]) // 4], fill=color)
    im.save(path, "PNG")


def test_birefnet_create_session_uses_heuristic_cuda_and_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "BiRefNet.onnx"
    model_path.write_bytes(b"onnx-placeholder")

    calls: list[list] = []

    class _FakeSess:
        def __init__(self, providers: list) -> None:
            self._providers = [p[0] if isinstance(p, tuple) else p for p in providers]

        def get_providers(self) -> list[str]:
            return self._providers

    def _fake_session_ok(path_str: str, *, providers: list):
        assert path_str == str(model_path)
        calls.append(providers)
        return _FakeSess(providers)

    real_ort_file = getattr(birefnet_cutout.ort, "__file__", str(tmp_path / "ort.py"))
    fake_ort = types.SimpleNamespace(
        __file__=real_ort_file,
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=_fake_session_ok,
    )
    monkeypatch.setattr(birefnet_cutout, "ort", fake_ort)

    sess = birefnet_cutout.create_session(model_path)
    assert sess.get_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert len(calls) == 1
    first_provider = calls[0][0]
    assert isinstance(first_provider, tuple)
    assert first_provider[0] == "CUDAExecutionProvider"
    assert first_provider[1]["cudnn_conv_algo_search"] == "HEURISTIC"
    assert first_provider[1]["do_copy_in_default_stream"] is True
    assert first_provider[1]["arena_extend_strategy"] == "kSameAsRequested"

    # Verify clean fallback to CPU if CUDA session initialization raises
    fallback_calls: list[list] = []

    def _fake_session_fail_cuda(path_str: str, *, providers: list):
        fallback_calls.append(providers)
        if any((p[0] if isinstance(p, tuple) else p) == "CUDAExecutionProvider" for p in providers):
            raise RuntimeError("CUDA init failed in test")
        return _FakeSess(providers)

    fake_ort_fallback = types.SimpleNamespace(
        __file__=real_ort_file,
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=_fake_session_fail_cuda,
    )
    monkeypatch.setattr(birefnet_cutout, "ort", fake_ort_fallback)

    sess2 = birefnet_cutout.create_session(model_path)
    assert sess2.get_providers() == ["CPUExecutionProvider"]
    assert len(fallback_calls) == 2


def test_build_edit_2511_two_phase_graphs_split_vl_and_unet() -> None:
    encode_graph = studio.build_encode_edit_2511_prompt(
        ["hero.png", "style_board.png"],
        "crisp desert paladin, south facing",
        "_cond_cache/tok/e_0001.pt",
        clip_device="cpu",
    )
    encode_classes = {node["class_type"] for node in encode_graph.values()}
    assert {
        "CLIPLoader",
        "VAELoader",
        "LoadImage",
        "FluxKontextImageScale",
        "TextEncodeQwenImageEditPlus",
        "FluxKontextMultiReferenceLatentMethod",
        "StudioSaveConditioning",
    }.issubset(encode_classes)
    assert "UnetLoaderGGUF" not in encode_classes
    assert "KSampler" not in encode_classes
    assert encode_graph["2"]["inputs"]["device"] == "cpu"
    assert encode_graph["34"]["inputs"]["rel_path"] == "_cond_cache/tok/e_0001.pt"

    sample_graph = studio.build_edit_2511_from_cond_prompt(
        "_cond_cache/tok/e_0001.pt",
        "_cond_cache/tok/e_0002.pt",
        ["hero.png"],
        seed=12345,
        quant="q4",
        steps=8,
        lock_layout=False,
        width=512,
        height=512,
        prefix="dir_s_style_q4",
    )
    sample_classes = {node["class_type"] for node in sample_graph.values()}
    assert {
        "UnetLoaderGGUF",
        "VAELoader",
        "StudioLoadConditioningBatch",
        "EmptySD3LatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    }.issubset(sample_classes)
    assert "CLIPLoader" not in sample_classes
    assert "TextEncodeQwenImageEditPlus" not in sample_classes
    assert sample_graph["32"]["inputs"]["rel_paths"] == "_cond_cache/tok/e_0001.pt"
    assert sample_graph["33"]["inputs"]["rel_paths"] == "_cond_cache/tok/e_0002.pt"

    variant_graph = studio.build_edit_2511_from_cond_prompt(
        "_cond_cache/tok/e_0001.pt",
        "_cond_cache/tok/e_0002.pt",
        ["hero.png"],
        seed=99,
        quant="q4",
        steps=8,
        lock_layout=True,
        width=512,
        height=512,
        prefix="variant_q4",
    )
    variant_classes = {node["class_type"] for node in variant_graph.values()}
    assert {"LoadImage", "FluxKontextImageScale", "VAEEncode"}.issubset(variant_classes)
    assert "EmptySD3LatentImage" not in variant_classes


def test_download_output_image_local_copy_traversal_and_http_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio, "STUDIO_ROOT", tmp_path)
    out_root = tmp_path / "output"
    sub_dir = out_root / "sub"
    src_png = sub_dir / "sprite.png"
    _make_sample_png(src_png)

    secret_png = tmp_path / "input" / "secret.png"
    _make_sample_png(secret_png, color=(10, 200, 200, 255))

    http_requests: list[str] = []

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def read(self) -> bytes:
            return self._data

    def _fake_urlopen(url: str, timeout: int = 120):
        http_requests.append(url)
        return _FakeResp(b"HTTP-FALLBACK-BYTES")

    monkeypatch.setattr(studio.urllib.request, "urlopen", _fake_urlopen)

    # Case 1: output file copies directly from local disk without hitting HTTP
    dest_local = tmp_path / "dest" / "copied.png"
    studio.download_output_image(
        "http://127.0.0.1:8188",
        {"type": "output", "subfolder": "sub", "filename": "sprite.png"},
        dest_local,
    )
    assert dest_local.read_bytes() == src_png.read_bytes()
    assert http_requests == []

    # Case 2: path traversal attempt refuses local shortcut and hits HTTP fallback safely
    dest_traversal = tmp_path / "dest" / "traversal.png"
    studio.download_output_image(
        "http://127.0.0.1:8188",
        {"type": "output", "subfolder": "../input", "filename": "secret.png"},
        dest_traversal,
    )
    assert dest_traversal.read_bytes() == b"HTTP-FALLBACK-BYTES"
    assert len(http_requests) == 1

    # Case 3: non-output type ("temp") falls back cleanly to HTTP /view
    dest_temp = tmp_path / "dest" / "temp.png"
    studio.download_output_image(
        "http://127.0.0.1:8188",
        {"type": "temp", "subfolder": "sub", "filename": "sprite.png"},
        dest_temp,
    )
    assert dest_temp.read_bytes() == b"HTTP-FALLBACK-BYTES"
    assert len(http_requests) == 2


def test_pack_animation_parallel_outputs_complete(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    packed_dir = tmp_path / "packed"
    colors = [(220, 80, 40, 255), (240, 120, 50, 255), (200, 160, 60, 255), (220, 100, 70, 255)]
    for idx, col in enumerate(colors):
        _make_sample_png(raw_dir / f"f_{idx:04d}.png", color=col, size=(64, 64))

    meta = pack_spritesheet.pack_animation(
        raw_dir,
        packed_dir,
        "walk_e",
        cell_size=64,
        cols=2,
        fps=8,
        loop=False,
        cutout="black_flood",
        target_frames=4,
        trim_static=False,
    )
    sheet_path = packed_dir / "walk_e_sheet.png"
    gif_path = packed_dir / "walk_e_preview.gif"
    board_path = packed_dir / "walk_e_frames_board.png"
    json_path = packed_dir / "walk_e_animation.json"
    for artifact in (sheet_path, gif_path, board_path, json_path):
        assert artifact.is_file() and artifact.stat().st_size > 0
    assert len(meta["frames"]) == 4
    with Image.open(sheet_path) as im_sheet:
        assert im_sheet.size == (128, 128)
    with Image.open(gif_path) as im_gif:
        assert getattr(im_gif, "n_frames", 1) == 4


def test_batch_run_image_group_two_phase_edit_and_birefnet_unload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio, "STUDIO_ROOT", tmp_path)
    out_dir = tmp_path / "jobs" / "turnaround"
    ref_hero = tmp_path / "hero.png"
    _make_sample_png(ref_hero)

    events: list[tuple[str, object]] = []
    prompt_seq = 0

    def _fake_upload(base_url: str, refs_raw: list[Path], max_side: int) -> list[str]:
        events.append(("upload_refs", len(refs_raw)))
        return [f"uploaded_{r.name}" for r in refs_raw]

    def _fake_http_json(url: str, data: dict | None = None, timeout: int = 30) -> dict:
        nonlocal prompt_seq
        assert data is not None and "prompt" in data
        graph = data["prompt"]
        classes = {n["class_type"] for n in graph.values()}
        prompt_seq += 1
        pid = f"pid_{prompt_seq}"
        if "StudioSaveConditioning" in classes:
            for node in graph.values():
                if node["class_type"] == "StudioSaveConditioning":
                    rel_path = node["inputs"]["rel_path"]
                    pt_file = tmp_path / "output" / rel_path
                    pt_file.parent.mkdir(parents=True, exist_ok=True)
                    pt_file.write_bytes(b"pt")
                    events.append(("submit_encode_edit", rel_path, sorted(classes)))
        elif "StudioLoadConditioningBatch" in classes:
            assert "CLIPLoader" not in classes
            events.append(("submit_sample_edit", graph["42"]["inputs"]["filename_prefix"], sorted(classes)))
        else:
            events.append(("submit_other", sorted(classes)))
        return {"prompt_id": pid}

    def _fake_wait(base_url: str, pid: str, timeout_s: int = 900) -> dict:
        return {"outputs": {"42": {"images": [{"type": "output", "subfolder": "", "filename": f"{pid}.png"}]}}}

    def _fake_download(base_url: str, finfo: dict, dest_path: Path) -> None:
        _make_sample_png(dest_path)

    def _fake_free(base_url: str, unload_models: bool = False) -> None:
        events.append(("free", bool(unload_models)))

    def _fake_biref_sess():
        events.append(("create_birefnet", None))
        return types.SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"])

    def _fake_run_cutout(raw_path, cutout_path, export_size, pad_margin, pixel_art, pixel_colors, base_url=None, session=None, meta_out=None):
        _make_sample_png(cutout_path, size=(export_size, export_size))
        if meta_out is not None:
            meta_out.update({"foreground_pct": 25.0, "clipped_edges": [], "edge_clipped": False})

    monkeypatch.setattr(studio, "_upload_refs_for_item", _fake_upload)
    monkeypatch.setattr(studio, "http_json", _fake_http_json)
    monkeypatch.setattr(studio, "wait_for_prompt", _fake_wait)
    monkeypatch.setattr(studio, "download_output_image", _fake_download)
    monkeypatch.setattr(studio, "free_comfy_memory", _fake_free)
    monkeypatch.setattr(studio, "create_persistent_birefnet_session", _fake_biref_sess)
    monkeypatch.setattr(studio, "run_birefnet_cutout", _fake_run_cutout)
    monkeypatch.setattr(studio, "query_gpu_mem_used_mb", lambda: 8192)
    monkeypatch.setattr(studio, "_compute_style_clone_metrics", lambda *a, **kw: {"mask_iou": 0.1, "union_rgb_sim": 0.2, "cloned": False})

    items = [
        {
            "name": "dir_s",
            "mode": "style",
            "quant": "q4",
            "steps": 8,
            "seed": 101,
            "prompt": "south facing view",
            "negative": "shared negative",
            "ref1": str(ref_hero),
            "out": str(out_dir),
            "cutout": "birefnet",
        },
        {
            "name": "dir_n",
            "mode": "style",
            "quant": "q4",
            "steps": 8,
            "seed": 102,
            "prompt": "north facing view",
            "negative": "shared negative",
            "ref1": str(ref_hero),
            "out": str(out_dir),
            "cutout": "birefnet",
        },
    ]

    summary = studio._batch_run_image_group(
        "turnaround",
        items,
        {"width": 512, "height": 512, "exportSize": 384},
        tmp_path,
        "http://127.0.0.1:8188",
        skip_existing=False,
        async_cutout=False,
        profile_cache={},
        two_phase_cond=True,
        batch_size=2,
        auto_reroll=1,
        can_batch_cond=True,
    )
    assert len(summary["items"]) == 2
    encode_events = [e for e in events if e[0] == "submit_encode_edit"]
    sample_events = [e for e in events if e[0] == "submit_sample_edit"]
    # Shared negative prompt + 2 unique positive prompts = 3 Phase A encodes (not 4)
    assert len(encode_events) == 3
    assert len(sample_events) == 2

    kinds = [e[:2] if e[0] == "free" else (e[0],) for e in events]
    first_sample_idx = kinds.index(("submit_sample_edit",))
    last_encode_idx = len(kinds) - 1 - kinds[::-1].index(("submit_encode_edit",))
    biref_idx = kinds.index(("create_birefnet",))
    assert ("free", True) in kinds[last_encode_idx:first_sample_idx]
    assert ("free", True) in kinds[first_sample_idx:biref_idx]


def test_batch_run_animations_unloads_between_wan_phases_and_before_birefnet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio, "STUDIO_ROOT", tmp_path)
    out_dir = tmp_path / "anims"
    start_png = tmp_path / "hero_e.png"
    _make_sample_png(start_png)
    biref_model = tmp_path / "models" / "birefnet" / "BiRefNet-general-epoch_244.onnx"
    biref_model.parent.mkdir(parents=True, exist_ok=True)
    biref_model.write_bytes(b"onnx")

    events: list[tuple[str, object]] = []
    prompt_seq = 0

    def _fake_http_json(url: str, data: dict | None = None, timeout: int = 30) -> dict:
        nonlocal prompt_seq
        prompt_seq += 1
        graph = data["prompt"]
        classes = {n["class_type"] for n in graph.values()}
        pid = f"wan_{prompt_seq}"
        if "SaveLatent" in classes:
            for node in graph.values():
                if node["class_type"] == "StudioSaveConditioning":
                    rel_path = node["inputs"]["rel_path"]
                    pt_file = tmp_path / "output" / rel_path
                    pt_file.parent.mkdir(parents=True, exist_ok=True)
                    pt_file.write_bytes(b"wan_vid_pt")
            prefix = next(n["inputs"]["filename_prefix"] for n in graph.values() if n["class_type"] == "SaveLatent")
            lat_file = tmp_path / "output" / f"{prefix}_00001_.latent"
            lat_file.parent.mkdir(parents=True, exist_ok=True)
            lat_file.write_bytes(b"latent")
            events.append(("wan_high", pid, prefix))
        elif "StudioSaveConditioning" in classes:
            for node in graph.values():
                if node["class_type"] == "StudioSaveConditioning":
                    rel_path = node["inputs"]["rel_path"]
                    pt_file = tmp_path / "output" / rel_path
                    pt_file.parent.mkdir(parents=True, exist_ok=True)
                    pt_file.write_bytes(b"wan_pt")
                    events.append(("wan_encode", rel_path))
        else:
            events.append(("wan_low", pid))
        return {"prompt_id": pid}

    def _fake_wait(base_url: str, pid: str, timeout_s: int = 1800) -> dict:
        for ev in events:
            if ev[0] == "wan_high" and ev[1] == pid:
                prefix = str(ev[2])
                p = Path(prefix)
                return {"outputs": {"110": {"latents": [{"subfolder": p.parent.as_posix(), "filename": f"{p.name}_00001_.latent"}]}}}
        return {"outputs": {"60": {"images": [{"type": "output", "subfolder": "", "filename": f"{pid}_f0.png"}]}}}

    fake_ps = types.SimpleNamespace(
        pack_animation=lambda raw_dir, packed_dir, name, **kw: (
            (packed_dir / f"{name}_sheet.png").write_bytes(b"png"),
            (packed_dir / f"{name}_preview.gif").write_bytes(b"gif"),
            (packed_dir / f"{name}_frames_board.png").write_bytes(b"board"),
            (packed_dir / f"{name}_animation.json").write_text("{}", encoding="utf-8"),
            {"frames": 8, "returnToStart": True},
        )[-1]
    )

    monkeypatch.setattr(studio, "_host_birefnet_model", lambda: biref_model)
    monkeypatch.setattr(studio, "_host_has_onnxruntime", lambda: True)
    monkeypatch.setattr(studio, "_load_runtime_modules", lambda: (birefnet_cutout, fake_ps))
    monkeypatch.setattr(studio, "upload_image", lambda base_url, p, name: name)
    monkeypatch.setattr(studio, "http_json", _fake_http_json)
    monkeypatch.setattr(studio, "wait_for_prompt", _fake_wait)
    monkeypatch.setattr(studio, "download_output_image", lambda base_url, finfo, dst: _make_sample_png(dst))
    monkeypatch.setattr(studio, "free_comfy_memory", lambda base_url, unload_models=False: events.append(("free", bool(unload_models))))
    monkeypatch.setattr(studio, "create_persistent_birefnet_session", lambda: events.append(("create_birefnet", None)) or types.SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"]))
    monkeypatch.setattr(studio, "query_gpu_mem_used_mb", lambda: 10240)

    items = [
        {"name": "idle_e", "start": str(start_png), "out": str(out_dir), "prompt": "idle breathing", "negative": "shared neg", "cutout": "birefnet"},
        {"name": "walk_e", "start": str(start_png), "out": str(out_dir), "prompt": "walking cycle", "negative": "shared neg", "cutout": "birefnet"},
    ]
    summary = studio._batch_run_animations(
        items,
        {"width": 256, "height": 256, "frames": 17, "steps": 6, "cellSize": 256},
        tmp_path,
        "http://127.0.0.1:8188",
        skip_existing=False,
        two_phase_wan=True,
        two_phase_cond=True,
        can_batch_cond=True,
    )
    assert len(summary["items"]) == 2
    kinds = [e[:2] if e[0] == "free" else (e[0],) for e in events]
    last_enc = len(kinds) - 1 - kinds[::-1].index(("wan_encode",))
    first_hi = kinds.index(("wan_high",))
    last_hi = len(kinds) - 1 - kinds[::-1].index(("wan_high",))
    first_lo = kinds.index(("wan_low",))
    last_lo = len(kinds) - 1 - kinds[::-1].index(("wan_low",))
    biref_idx = kinds.index(("create_birefnet",))

    # Unload VL/UMT5 before WanHigh, unload WanHigh before WanLow, unload WanLow before CUDA BiRefNet
    assert ("free", True) in kinds[last_enc:first_hi]
    assert ("free", True) in kinds[last_hi:first_lo]
    assert ("free", True) in kinds[last_lo:biref_idx]


def test_batch_run_image_group_concept_items_still_sample_phase_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio, "STUDIO_ROOT", tmp_path)
    out_dir = tmp_path / "jobs" / "mixed"
    ref_hero = tmp_path / "hero.png"
    _make_sample_png(ref_hero)

    for sub in ("pure_concept", "mixed"):
        concept_samples: list[str] = []
        edit_samples: list[str] = []
        prompt_seq = 0

        def _fake_http_json(url: str, data: dict | None = None, timeout: int = 30) -> dict:
            nonlocal prompt_seq
            prompt_seq += 1
            graph = data["prompt"]
            classes = {n["class_type"] for n in graph.values()}
            pid = f"p_{prompt_seq}"
            if "StudioSaveConditioning" in classes:
                for node in graph.values():
                    if node["class_type"] == "StudioSaveConditioning":
                        rel_path = node["inputs"]["rel_path"]
                        pt_file = tmp_path / "output" / rel_path
                        pt_file.parent.mkdir(parents=True, exist_ok=True)
                        pt_file.write_bytes(b"pt")
            elif "StudioLoadConditioningBatch" in classes:
                assert "CLIPLoader" not in classes
                if "UnetLoaderGGUF" in classes:
                    edit_samples.append(pid)
                else:
                    concept_samples.append(pid)
            return {"prompt_id": pid}

        monkeypatch.setattr(studio, "_upload_refs_for_item", lambda b, refs, m: [f"up_{r.name}" for r in refs])
        monkeypatch.setattr(studio, "http_json", _fake_http_json)
        monkeypatch.setattr(studio, "wait_for_prompt", lambda b, pid, timeout_s=900: {"outputs": {"42": {"images": [{"type": "output", "subfolder": "", "filename": f"{pid}.png"}]}}})
        monkeypatch.setattr(studio, "download_output_image", lambda b, f, dst: _make_sample_png(dst))
        monkeypatch.setattr(studio, "free_comfy_memory", lambda b, unload_models=False: None)
        monkeypatch.setattr(studio, "create_persistent_birefnet_session", lambda: types.SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"]))
        monkeypatch.setattr(studio, "run_birefnet_cutout", lambda rp, cp, es, pm, pa, pc, base_url=None, session=None, meta_out=None: (_make_sample_png(cp, size=(es, es)), meta_out.update({"foreground_pct": 25.0, "clipped_edges": [], "edge_clipped": False})))
        monkeypatch.setattr(studio, "query_gpu_mem_used_mb", lambda: 8192)
        monkeypatch.setattr(studio, "_compute_style_clone_metrics", lambda *a, **kw: {"mask_iou": 0.1, "union_rgb_sim": 0.2, "cloned": False})

        items = [
            {"name": "hero", "mode": "concept", "quant": "nvfp4", "steps": 8, "seed": 11, "prompt": "desert alchemist", "negative": "blurry", "out": str(out_dir / sub), "cutout": "birefnet"},
        ]
        if sub == "mixed":
            items.append(
                {"name": "dir_s", "mode": "style", "quant": "q4", "steps": 8, "seed": 12, "prompt": "south view", "negative": "blurry", "ref1": str(ref_hero), "out": str(out_dir / sub), "cutout": "birefnet"}
            )

        summary = studio._batch_run_image_group(
            "stills", items, {"width": 512, "height": 512, "exportSize": 384}, tmp_path, "http://127.0.0.1:8188",
            skip_existing=False, async_cutout=False, profile_cache={}, two_phase_cond=True, batch_size=2, auto_reroll=0, can_batch_cond=True,
        )
        assert len(summary["items"]) == len(items)
        assert len(concept_samples) == 1
        assert len(edit_samples) == (1 if sub == "mixed" else 0)
        for rec in summary["items"]:
            assert rec["gen_s"] >= 0.0
            assert Path(rec["raw_png"]).is_file()
            assert Path(rec["cutout_png"]).is_file()


def test_batch_run_image_group_fusions_phase_d2_rerolls_edit_items_from_cached_cond(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio, "STUDIO_ROOT", tmp_path)
    out_dir = tmp_path / "jobs" / "fusions"
    ref_hero = tmp_path / "hero.png"
    _make_sample_png(ref_hero)

    events: list[tuple[str, object]] = []
    reroll_graphs: list[dict] = []
    prompt_seq = 0

    def _fake_http_json(url: str, data: dict | None = None, timeout: int = 30) -> dict:
        nonlocal prompt_seq
        prompt_seq += 1
        graph = data["prompt"]
        classes = {n["class_type"] for n in graph.values()}
        pid = f"fus_{prompt_seq}"
        if "StudioSaveConditioning" in classes:
            for node in graph.values():
                if node["class_type"] == "StudioSaveConditioning":
                    rel_path = node["inputs"]["rel_path"]
                    pt_file = tmp_path / "output" / rel_path
                    pt_file.parent.mkdir(parents=True, exist_ok=True)
                    pt_file.write_bytes(b"pt")
                    events.append(("encode", rel_path))
        elif "StudioLoadConditioningBatch" in classes:
            prefix = graph["42"]["inputs"]["filename_prefix"]
            events.append(("sample_cached", prefix))
            if "_reroll" in prefix:
                reroll_graphs.append(graph)
        else:
            events.append(("sample_direct", sorted(classes)))
        return {"prompt_id": pid}

    cutout_calls = 0

    def _fake_cutout(raw_path, cutout_path, export_size, pad_margin, pixel_art, pixel_colors, base_url=None, session=None, meta_out=None):
        nonlocal cutout_calls
        cutout_calls += 1
        _make_sample_png(cutout_path, size=(export_size, export_size))
        if cutout_calls == 1:
            meta_out.update({"foreground_pct": 25.0, "clipped_edges": ["bottom"], "edge_clipped": True})
        else:
            meta_out.update({"foreground_pct": 25.0, "clipped_edges": [], "edge_clipped": False})

    monkeypatch.setattr(studio, "_upload_refs_for_item", lambda b, refs, m: [f"up_{r.name}" for r in refs])
    monkeypatch.setattr(studio, "http_json", _fake_http_json)
    monkeypatch.setattr(studio, "wait_for_prompt", lambda b, pid, timeout_s=900: {"outputs": {"42": {"images": [{"type": "output", "subfolder": "", "filename": f"{pid}.png"}]}}})
    monkeypatch.setattr(studio, "download_output_image", lambda b, f, dst: _make_sample_png(dst))
    monkeypatch.setattr(studio, "free_comfy_memory", lambda b, unload_models=False: events.append(("free", bool(unload_models))))
    monkeypatch.setattr(studio, "create_persistent_birefnet_session", lambda: events.append(("create_birefnet", None)) or types.SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"]))
    monkeypatch.setattr(studio, "run_birefnet_cutout", _fake_cutout)
    monkeypatch.setattr(studio, "query_gpu_mem_used_mb", lambda: 8192)
    monkeypatch.setattr(studio, "_compute_style_clone_metrics", lambda *a, **kw: {"mask_iou": 0.1, "union_rgb_sim": 0.2, "cloned": False})

    items = [
        {
            "name": "attack_pose",
            "mode": "style",
            "quant": "q4",
            "steps": 8,
            "seed": 500,
            "prompt": "swinging staff attack pose",
            "negative": "blurry",
            "ref1": str(ref_hero),
            "heroRef": str(ref_hero),
            "poseRole": "attack_pose",
            "out": str(out_dir),
            "cutout": "birefnet",
        }
    ]
    summary = studio._batch_run_image_group(
        "fusions", items, {"width": 512, "height": 512, "exportSize": 384}, tmp_path, "http://127.0.0.1:8188",
        skip_existing=False, async_cutout=False, profile_cache={}, two_phase_cond=True, batch_size=2, auto_reroll=1, can_batch_cond=True,
    )
    assert len(reroll_graphs) == 1
    reroll_classes = {n["class_type"] for n in reroll_graphs[0].values()}
    assert "StudioLoadConditioningBatch" in reroll_classes
    assert "CLIPLoader" not in reroll_classes
    assert "TextEncodeQwenImageEditPlus" not in reroll_classes
    assert summary["reroll_count"] == 1
    assert summary["items"][0]["rerolled"] is True

    # Phase D2 must unload UNet (unload_models=True) before creating the second BiRefNet session
    kinds = [e[:2] if e[0] == "free" else (e[0],) for e in events]
    biref_indices = [idx for idx, k in enumerate(kinds) if k == ("create_birefnet",)]
    assert len(biref_indices) == 2
    assert ("free", True) in kinds[biref_indices[0]:biref_indices[1]]


def test_birefnet_predict_alpha_caches_cpu_fallback_session_across_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    model_path = tmp_path / "BiRefNet.onnx"
    model_path.write_bytes(b"onnx-placeholder")
    monkeypatch.setattr(birefnet_cutout, "_CPU_FALLBACK_SESSIONS", {})

    cpu_inits: list[list[str]] = []
    cpu_runs = 0

    class _FailingCudaSess:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return [types.SimpleNamespace(name="input_image")]

        def get_outputs(self):
            return [types.SimpleNamespace(name="output_image")]

        def run(self, outputs, feed):
            raise RuntimeError("Simulated CUDA execution failure")

    class _CachedCpuSess:
        def run(self, outputs, feed):
            nonlocal cpu_runs
            cpu_runs += 1
            return [np.ones((1, 1, 16, 16), dtype=np.float32)]

    def _fake_ort_init(path_str: str, *, providers: list[str]):
        cpu_inits.append(list(providers))
        return _CachedCpuSess()

    fake_ort = types.SimpleNamespace(
        __file__=getattr(birefnet_cutout.ort, "__file__", str(tmp_path / "ort.py")),
        get_available_providers=lambda: ["CPUExecutionProvider"],
        InferenceSession=_fake_ort_init,
    )
    monkeypatch.setattr(birefnet_cutout, "ort", fake_ort)

    img = Image.new("RGBA", (32, 32), (200, 120, 40, 255))
    cuda_sess = _FailingCudaSess()
    for _ in range(3):
        alpha = birefnet_cutout.predict_alpha_birefnet(img, model_path=model_path, infer_size=16, session=cuda_sess)
        assert alpha.size == (32, 32)

    assert len(cpu_inits) == 1
    assert cpu_inits[0] == ["CPUExecutionProvider"]
    assert cpu_runs == 3
