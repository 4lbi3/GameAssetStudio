"""Regression, parity, and speedup tests for Slice 23 lossless runtime & GPU optimizations."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import types
import urllib.request
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_ROOT = STUDIO_ROOT / "studio_runtime"
for _p in (str(RUNTIME_ROOT), str(STUDIO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ai_inpaint  # noqa: E402
import ai_outpaint_upscale  # noqa: E402
import birefnet_cutout  # noqa: E402
import export_formats  # noqa: E402
import material_maps  # noqa: E402
import pack_spritesheet  # noqa: E402
import pixel_editor  # noqa: E402
import refinement  # noqa: E402
import style_guide  # noqa: E402
from scripts import studio  # noqa: E402
from studio_mcp import server as mcp_server  # noqa: E402
from studio_ui import server as ui_server  # noqa: E402


def _make_sample_png(path: Path, color: tuple[int, int, int, int] = (215, 140, 45, 255), size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (27, 30, 36, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([size[0] // 4, size[1] // 4, (3 * size[0]) // 4, (3 * size[1]) // 4], fill=color)
    im.save(path, "PNG", compress_level=1)


def test_wait_for_prompt_uses_adaptive_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    polls = 0
    clock = [100.0]

    def _fake_monotonic() -> float:
        return clock[0]

    def _fake_sleep(sec: float) -> None:
        sleeps.append(round(sec, 3))
        clock[0] += sec

    def _fake_http(url: str, data=None, timeout: int = 15):
        nonlocal polls
        polls += 1
        if polls < 3:
            return {}
        return {"pid_1": {"status": {"status_str": "success"}, "outputs": {"9": {"images": []}}}}

    # First return non-empty output on poll 3 so wait_for_prompt returns cleanly
    def _fake_http_done(url: str, data=None, timeout: int = 15):
        nonlocal polls
        polls += 1
        if polls < 3:
            return {}
        return {"pid_1": {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "ok.png"}]}}}}

    monkeypatch.setattr(studio.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(studio.time, "sleep", _fake_sleep)
    monkeypatch.setattr(studio, "http_json", _fake_http_done)

    entry = studio.wait_for_prompt("http://127.0.0.1:8188", "pid_1", timeout_s=30)
    assert "outputs" in entry
    assert sleeps == [0.08, 0.08]


def test_combined_phase_a_encode_prompts_and_edit_prompts_deduplicate_loaders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio, "STUDIO_ROOT", tmp_path)
    submitted: list[dict] = []

    def _fake_http(url: str, data: dict | None = None, timeout: int = 30):
        graph = data["prompt"]
        submitted.append(graph)
        for node in graph.values():
            if node["class_type"] == "StudioSaveConditioning":
                pt = tmp_path / "output" / node["inputs"]["rel_path"]
                pt.parent.mkdir(parents=True, exist_ok=True)
                pt.write_bytes(b"cond")
        return {"prompt_id": f"p_{len(submitted)}"}

    monkeypatch.setattr(studio, "http_json", _fake_http)
    monkeypatch.setattr(studio, "wait_for_prompt", lambda b, pid, timeout_s=600: {"outputs": {}})

    # 4 unique strings on "default" -> 1 ComfyUI prompt with 1 CLIPLoader + 4 StudioSaveConditioning
    reqs = [("default", "p1"), ("default", "p2"), ("default", "p1"), ("default", "neg1"), ("default", "neg2")]
    mapping, _ = studio._pre_encode_unique_prompts(
        "http://127.0.0.1:8188", "umt5.safetensors", "wan", reqs, "_cond_cache/c1", "w",
    )
    assert len(submitted) == 1
    assert len(mapping) == 4
    types_0 = [n["class_type"] for n in submitted[0].values()]
    assert types_0.count("CLIPLoader") == 1
    assert types_0.count("StudioSaveConditioning") == 4

    # Edit Phase A: 3 unique strings sharing ref_hero.png -> 1 prompt, 1 LoadImage, 1 FluxKontextImageScale
    submitted.clear()
    edit_reqs = [
        ("default", ("ref_hero.png",), "south"),
        ("default", ("ref_hero.png",), "north"),
        ("default", ("ref_hero.png",), "shared_neg"),
        ("default", ("ref_hero.png",), "shared_neg"),
    ]
    emap, _ = studio._pre_encode_unique_edit_prompts(
        "http://127.0.0.1:8188", edit_reqs, "_cond_cache/c2", "e",
    )
    assert len(submitted) == 1
    assert len(emap) == 3
    etypes = [n["class_type"] for n in submitted[0].values()]
    assert etypes.count("CLIPLoader") == 1
    assert etypes.count("VAELoader") == 1
    assert etypes.count("LoadImage") == 1
    assert etypes.count("FluxKontextImageScale") == 1
    assert etypes.count("TextEncodeQwenImageEditPlus") == 3
    assert etypes.count("StudioSaveConditioning") == 3


def test_single_clip_two_phase_wan_and_phase_low_skips_double_vae(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(studio, "STUDIO_ROOT", tmp_path)

    g_hi = studio.build_wan22_phase_high_prompt(
        "start.png", "start.png", "walk cycle", "blurry", 42, 384, 384, 17, 6, 1.0, 5.0, False,
        "lat_pref", pos_cond_path="p.pt", neg_cond_path="n.pt",
        save_pos_cond_rel="_cond/vp.pt", save_neg_cond_rel="_cond/vn.pt",
    )
    hi_saves = [n for n in g_hi.values() if n["class_type"] == "StudioSaveConditioning"]
    assert len(hi_saves) == 2

    g_lo = studio.build_wan22_phase_low_prompt(
        "start.png", "start.png", "walk cycle", "blurry", "lat_in.latent", 384, 384, 17, 6, 1.0, 5.0, False,
        "out_pref", precomputed_pos_rel="_cond/vp.pt", precomputed_neg_rel="_cond/vn.pt",
    )
    lo_types = {n["class_type"] for n in g_lo.values()}
    assert "StudioLoadConditioningBatch" in lo_types
    assert "LoadLatent" in lo_types
    assert "LoadImage" not in lo_types
    assert "WanImageToVideo" not in lo_types
    assert "WanFirstLastFrameToVideo" not in lo_types
    assert "CLIPLoader" not in lo_types

    # Single-clip _batch_run_animations (len(jobs) == 1) with two_phase_wan=True runs two-phase cleanly + deduplicates uploads
    out_dir = tmp_path / "anims"
    start_png = tmp_path / "hero.png"
    _make_sample_png(start_png)
    upload_calls: list[str] = []
    submitted: list[dict] = []

    def _fake_upload(base_url: str, p: Path, name: str) -> str:
        upload_calls.append(name)
        return name

    def _fake_http(url: str, data: dict | None = None, timeout: int = 30):
        graph = data["prompt"]
        submitted.append(graph)
        classes = {n["class_type"] for n in graph.values()}
        for node in graph.values():
            if node["class_type"] == "StudioSaveConditioning":
                pt = tmp_path / "output" / node["inputs"]["rel_path"]
                pt.parent.mkdir(parents=True, exist_ok=True)
                pt.write_bytes(b"pt")
        if "SaveLatent" in classes:
            pref = next(n["inputs"]["filename_prefix"] for n in graph.values() if n["class_type"] == "SaveLatent")
            lf = tmp_path / "output" / f"{pref}_00001_.latent"
            lf.parent.mkdir(parents=True, exist_ok=True)
            lf.write_bytes(b"latent")
        return {"prompt_id": f"w_{len(submitted)}"}

    def _fake_wait(base_url: str, pid: str, timeout_s: int = 1800):
        idx = int(pid.split("_")[1]) - 1
        graph = submitted[idx]
        if any(n["class_type"] == "SaveLatent" for n in graph.values()):
            pref = next(n["inputs"]["filename_prefix"] for n in graph.values() if n["class_type"] == "SaveLatent")
            p = Path(pref)
            return {"outputs": {"110": {"latents": [{"subfolder": p.parent.as_posix(), "filename": f"{p.name}_00001_.latent"}]}}}
        return {"outputs": {"9": {"images": [{"type": "output", "subfolder": "", "filename": "f0.png"}]}}}

    fake_ps = types.SimpleNamespace(
        pack_animation=lambda raw_dir, packed_dir, name, **kw: (
            (packed_dir / f"{name}_sheet.png").write_bytes(b"png"),
            (packed_dir / f"{name}_preview.gif").write_bytes(b"gif"),
            (packed_dir / f"{name}_frames_board.png").write_bytes(b"board"),
            (packed_dir / f"{name}_animation.json").write_text("{}", encoding="utf-8"),
            {"frames": 8, "returnToStart": False},
        )[-1]
    )

    biref_model = tmp_path / "models" / "birefnet" / "BiRefNet-general-epoch_244.onnx"
    biref_model.parent.mkdir(parents=True, exist_ok=True)
    biref_model.write_bytes(b"onnx")

    monkeypatch.setattr(studio, "_host_birefnet_model", lambda: biref_model)
    monkeypatch.setattr(studio, "_host_has_onnxruntime", lambda: True)
    monkeypatch.setattr(studio, "_load_runtime_modules", lambda: (birefnet_cutout, fake_ps))
    monkeypatch.setattr(studio, "upload_image", _fake_upload)
    monkeypatch.setattr(studio, "http_json", _fake_http)
    monkeypatch.setattr(studio, "wait_for_prompt", _fake_wait)
    monkeypatch.setattr(studio, "download_output_image", lambda b, f, dst: _make_sample_png(dst))
    monkeypatch.setattr(studio, "free_comfy_memory", lambda b, unload_models=False: None)
    monkeypatch.setattr(studio, "create_persistent_birefnet_session", lambda: types.SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"]))
    monkeypatch.setattr(studio, "query_gpu_mem_used_mb", lambda: 10240)

    items = [{"name": "walk_s", "start": str(start_png), "end": str(start_png), "out": str(out_dir), "prompt": "walk loop", "cutout": "birefnet"}]
    summary = studio._batch_run_animations(
        items, {"width": 256, "height": 256, "frames": 17, "steps": 6, "cellSize": 256}, tmp_path,
        "http://127.0.0.1:8188", skip_existing=False, two_phase_wan=True, two_phase_cond=True, can_batch_cond=True,
    )
    assert summary["items"][0]["two_phase"] is True
    # start == end -> uploaded ONCE instead of twice
    assert len(upload_calls) == 1
    # Last submitted graph is WanLow without WanFirstLastFrameToVideo or LoadImage
    lo_classes = {n["class_type"] for n in submitted[-1].values()}
    assert "LoadLatent" in lo_classes
    assert "WanFirstLastFrameToVideo" not in lo_classes


def test_birefnet_cached_session_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(birefnet_cutout, "_CACHED_SESSIONS", {})

    small_model = tmp_path / "tiny.onnx"
    small_model.write_bytes(b"tiny")

    created: list[object] = []

    def _fake_create(path: Path = small_model):
        obj = types.SimpleNamespace(id=len(created) + 1)
        created.append(obj)
        return obj

    monkeypatch.setattr(birefnet_cutout, "create_session", _fake_create)
    s1 = birefnet_cutout.get_cached_session(small_model)
    s2 = birefnet_cutout.get_cached_session(small_model)
    s3 = birefnet_cutout.get_cached_session(small_model)
    assert s1 is s2 is s3
    assert len(created) == 1

    birefnet_cutout.release_cached_session()
    s4 = birefnet_cutout.get_cached_session(small_model)
    assert s4 is not s1
    assert len(created) == 2


def test_ai_inpaint_and_upscale_two_phase_sha256_cache_and_local_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_inpaint, "STUDIO_ROOT", tmp_path)
    out_root = tmp_path / "output"
    local_img = out_root / "sub" / "inp.png"
    _make_sample_png(local_img, color=(90, 210, 240, 255), size=(64, 64))

    g_enc = ai_inpaint.build_qwen_inpaint_encode_graph("m.png", "pos", "neg", "p.pt", "n.pt")
    assert "UnetLoaderGGUF" not in {n["class_type"] for n in g_enc.values()}
    assert {n["class_type"] for n in g_enc.values()}.issuperset({"CLIPLoader", "StudioSaveConditioning"})

    g_inp = ai_inpaint.build_qwen_inpaint_from_cond_graph("m.png", "msk.png", "p.pt", "n.pt", tier="pbr20")
    inp_classes = {n["class_type"] for n in g_inp.values()}
    assert "CLIPLoader" not in inp_classes
    assert "EasyCache" not in inp_classes
    assert "StudioLoadConditioningBatch" in inp_classes

    g_up = ai_outpaint_upscale.build_qwen_upscale_from_cond_graph("m.png", "p.pt", "n.pt", tier="pbr20")
    up_classes = {n["class_type"] for n in g_up.values()}
    assert "CLIPLoader" not in up_classes
    assert "EasyCache" not in up_classes
    assert "StudioLoadConditioningBatch" in up_classes

    # _wait_comfy_image reads local output without HTTP /view
    monkeypatch.setattr(ai_inpaint, "_http_json", lambda u, data=None, timeout=15: {"pid_loc": {"status": {"status_str": "success"}, "outputs": {"50": {"images": [{"type": "output", "subfolder": "sub", "filename": "inp.png"}]}}}})
    monkeypatch.setattr(ai_inpaint.urllib.request, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("HTTP /view should not be called")))
    got_im = ai_inpaint._wait_comfy_image("http://127.0.0.1:8188", "pid_loc")
    assert got_im.size == (64, 64)

    # Repeated run_qwen_masked_inpaint with identical prompt+matte hits SHA-256 cache (only 1 Phase A encode)
    encode_submits = 0
    sample_submits = 0
    released = 0
    seq = 0

    def _fake_http(url: str, data: dict | None = None, timeout: int = 30):
        nonlocal encode_submits, sample_submits, seq
        if "/object_info/StudioSaveConditioning" in url:
            return {"StudioSaveConditioning": {}}
        if "/object_info/StudioLoadConditioningBatch" in url:
            return {"StudioLoadConditioningBatch": {}}
        if "/free" in url:
            return {}
        if "/history/" in url:
            pid = url.rsplit("/", 1)[-1]
            return {pid: {"status": {"status_str": "success"}, "outputs": {"50": {"images": [{"type": "output", "subfolder": "sub", "filename": "inp.png"}]}}}}
        if data and "prompt" in data:
            seq += 1
            graph = data["prompt"]
            classes = {n["class_type"] for n in graph.values()}
            if "StudioSaveConditioning" in classes:
                encode_submits += 1
                for node in graph.values():
                    if node["class_type"] == "StudioSaveConditioning":
                        pt = out_root / node["inputs"]["rel_path"]
                        pt.parent.mkdir(parents=True, exist_ok=True)
                        pt.write_bytes(b"pt")
            else:
                sample_submits += 1
            return {"prompt_id": f"inp_{seq}"}
        return {}

    monkeypatch.setattr(ai_inpaint, "_http_json", _fake_http)
    monkeypatch.setattr(ai_inpaint, "_upload_png_bytes", lambda b, raw, name: name)
    monkeypatch.setattr(ai_inpaint, "_release_cached_birefnet", lambda: globals().__setitem__("_unused_rel", 1) or None)
    monkeypatch.setattr(ai_inpaint, "MODELS_DIR", tmp_path / "no_models")

    orig = Image.new("RGBA", (64, 64), (200, 120, 40, 255))
    hard = np.zeros((64, 64), dtype=np.uint8)
    hard[16:48, 16:48] = 255
    soft = (hard > 0).astype(np.float32)

    ai_inpaint.run_qwen_masked_inpaint(orig, hard, soft, prompt="blue glowing crystals", seed=1, comfy_url="http://127.0.0.1:8188")
    ai_inpaint.run_qwen_masked_inpaint(orig, hard, soft, prompt="blue glowing crystals", seed=2, comfy_url="http://127.0.0.1:8188")
    assert encode_submits == 1
    assert sample_submits == 2


def _ref_dfs_flood_fill(arr: np.ndarray, sx: int, sy: int, rgba: tuple[int, int, int, int], tol: int, sym_x: bool, sym_y: bool) -> np.ndarray:
    out = arr.copy()
    h, w = out.shape[:2]
    fill_px = np.array(rgba, dtype=np.uint8)
    for seed_x, seed_y in pixel_editor._sym_coords(sx, sy, w, h, sym_x, sym_y):
        target = out[seed_y, seed_x].astype(np.int16)
        if np.array_equal(out[seed_y, seed_x], fill_px):
            continue
        visited = np.zeros((h, w), dtype=bool)
        stack = [(seed_x, seed_y)]
        while stack:
            px, py = stack.pop()
            if px < 0 or px >= w or py < 0 or py >= h or visited[py, px]:
                continue
            cur = out[py, px].astype(np.int16)
            if int(np.abs(cur - target).max()) > tol:
                continue
            visited[py, px] = True
            out[py, px] = fill_px
            stack.extend([(px + 1, py), (px - 1, py), (px, py + 1), (px, py - 1)])
    return out


def _ref_numpy_floyd_steinberg(im: Image.Image, pal_hex: list[str], strength: float = 0.8) -> np.ndarray:
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    pal_rgb = np.array([pixel_editor.parse_color(h)[:3] for h in pal_hex], dtype=np.float32)
    h, w = arr.shape[:2]
    fg = arr[:, :, 3] > 0
    orig_rgb = arr[:, :, :3].astype(np.float32)
    buf = orig_rgb.copy()
    out_rgb = orig_rgb.copy()
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    for y in range(h):
        for x in range(w):
            if not fg[y, x]:
                continue
            old_px = np.clip(buf[y, x], 0.0, 255.0)
            idx = int(np.argmin(((pal_rgb - old_px[None, :]) ** 2 * weights[None, :]).sum(axis=1)))
            new_px = pal_rgb[idx]
            out_rgb[y, x] = new_px
            err = (old_px - new_px) * (0.85 * strength)
            if x + 1 < w and fg[y, x + 1]:
                buf[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < h:
                if x - 1 >= 0 and fg[y + 1, x - 1]:
                    buf[y + 1, x - 1] += err * (3.0 / 16.0)
                if fg[y + 1, x]:
                    buf[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < w and fg[y + 1, x + 1]:
                    buf[y + 1, x + 1] += err * (1.0 / 16.0)
    final_rgb = out_rgb
    arr[fg, :3] = np.clip(np.round(final_rgb[fg]), 0, 255).astype(np.uint8)
    return arr


def test_pixel_editor_bit_exact_flood_fill_chunked_nearest_and_floyd_steinberg() -> None:
    rng = np.random.default_rng(2026)
    base = np.zeros((48, 48, 4), dtype=np.uint8)
    base[4:44, 4:44] = (120, 90, 60, 255)
    base[12:36, 12:36] = (128, 95, 64, 255)
    base[20:28, 20:28] = (20, 200, 180, 255)

    for tol, sx_flag, sy_flag in ((0, False, False), (12, True, False), (12, True, True)):
        expected = _ref_dfs_flood_fill(base, 14, 14, (240, 180, 30, 255), tol, sx_flag, sy_flag)
        actual = pixel_editor.flood_fill_rgba(base.copy(), 14, 14, (240, 180, 30, 255), tolerance=tol, symmetry_x=sx_flag, symmetry_y=sy_flag)
        assert np.array_equal(actual, expected)

    # Floyd-Steinberg bit-exact parity against original NumPy reference
    sprite_arr = np.zeros((40, 40, 4), dtype=np.uint8)
    sprite_arr[6:34, 6:34, :3] = rng.integers(30, 230, size=(28, 28, 3), dtype=np.uint8)
    sprite_arr[6:34, 6:34, 3] = 255
    sprite_im = Image.fromarray(sprite_arr, "RGBA")
    pal = ["#1b1e24", "#d99438", "#3fd4cc", "#f6e7c1", "#6d4528"]
    ref_fs = _ref_numpy_floyd_steinberg(sprite_im, pal, strength=0.8)
    fast_fs = np.asarray(pixel_editor.apply_dither_to_palette(sprite_im, pal, mode="floyd_steinberg", strength=0.8), dtype=np.uint8)
    assert np.array_equal(fast_fs, ref_fs)

    # Chunked > 65536 rows in _nearest_palette_rgb and style_guide.apply_palette_lock
    pix = rng.integers(0, 256, size=(70000, 3)).astype(np.float32)
    pal_rgb = np.array([[20, 20, 20], [220, 180, 60], [50, 210, 200]], dtype=np.float32)
    idx = pixel_editor._nearest_palette_rgb(pix, pal_rgb)
    assert idx.shape == (70000,)
    big_im = Image.fromarray(np.full((300, 240, 4), (210, 175, 62, 255), dtype=np.uint8), "RGBA")
    locked = style_guide.apply_palette_lock(big_im, ["#141414", "#dcb43c", "#32d2c8"], strength=1.0, dither=False)
    assert locked.size == (240, 300)


def test_refinement_erase_strokes_minfilter_and_material_maps_single_edt_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    arr = np.full((96, 128, 4), (220, 160, 70, 255), dtype=np.uint8)
    strokes = [{"x": 0.25, "y": 0.5, "r": 0.14}, {"x": 0.72, "y": 0.35, "r": 0.08}]
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    min_dim = float(min(w, h))

    for hard in (False, True):
        ref_alpha = arr[:, :, 3].astype(np.float32)
        for st in strokes:
            cx, cy, rad = st["x"] * (w - 1), st["y"] * (h - 1), max(1.0, st["r"] * min_dim)
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            if hard:
                ref_alpha = np.where(dist <= rad, 0.0, ref_alpha)
            else:
                fade = np.clip((dist - rad * 0.78) / max(1.0, rad * 0.22), 0.0, 1.0)
                ref_alpha = ref_alpha * np.where(dist <= rad, fade, 1.0)
        ref_out = arr.copy()
        ref_out[:, :, 3] = np.clip(ref_alpha, 0, 255).astype(np.uint8)
        got = refinement._apply_erase_strokes(arr.copy(), strokes, hard_edge=hard)
        assert np.array_equal(got, ref_out)

    # Single MinFilter(2k+1) bit-exact parity vs k x MinFilter(3)
    rng = np.random.default_rng(7)
    alpha_mask = Image.fromarray(rng.integers(0, 256, size=(64, 64), dtype=np.uint8), "L")
    for k in (1, 2, 3):
        rep = alpha_mask.copy()
        for _ in range(k):
            rep = rep.filter(ImageFilter.MinFilter(3))
        single = alpha_mask.filter(ImageFilter.MinFilter(2 * k + 1))
        assert np.array_equal(np.asarray(single), np.asarray(rep))

    # material_maps reuses filled_luma instead of calling EDT twice on ~fg_mask
    edt_calls = 0
    orig_edt = material_maps.ndimage.distance_transform_edt

    def _counting_edt(*args, **kwargs):
        nonlocal edt_calls
        edt_calls += 1
        return orig_edt(*args, **kwargs)

    monkeypatch.setattr(material_maps.ndimage, "distance_transform_edt", _counting_edt)
    spr = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(spr).rectangle([12, 12, 52, 52], fill=(220, 160, 80, 255))
    maps, qa = material_maps.compute_material_maps(spr, params={"tile_mode": False, "detail_scale": 1.0})
    assert edt_calls == 2  # once for fg_mask dome, once for ~fg_mask filled_luma (not 3!)
    assert set(maps.keys()) == {"normal", "height", "emissive", "roughness"}
    assert qa["width"] == 64


def test_zip_compression_stores_media_and_deflates_metadata(tmp_path: Path) -> None:
    assert export_formats.zip_compression_for("sprites/hero.png") == zipfile.ZIP_STORED
    assert export_formats.zip_compression_for("anims/walk.gif") == zipfile.ZIP_STORED
    assert export_formats.zip_compression_for("manifest.json") == zipfile.ZIP_DEFLATED
    assert export_formats.zip_compression_for("scene.tscn") == zipfile.ZIP_DEFLATED

    pack_dir = tmp_path / "pack"
    (pack_dir / "sprites").mkdir(parents=True)
    _make_sample_png(pack_dir / "sprites" / "hero.png")
    (pack_dir / "pack.json").write_text('{"ok": true}', encoding="utf-8")
    zp = tmp_path / "out.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pack_dir.rglob("*")):
            if p.is_file():
                arc = p.relative_to(pack_dir).as_posix()
                zf.write(p, arc, compress_type=export_formats.zip_compression_for(arc))

    with zipfile.ZipFile(zp, "r") as zf:
        infos = {i.filename: i.compress_type for i in zf.infolist()}
        assert infos["sprites/hero.png"] == zipfile.ZIP_STORED
        assert infos["pack.json"] == zipfile.ZIP_DEFLATED


@pytest.mark.asyncio
async def test_server_list_jobs_slice_first_job_state_profiles_preview_and_mcp_keepalive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) _list_jobs_sync slices top 40 before parsing batch_summary.json
    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir()
    for i in range(45):
        jd = jobs_root / f"job_{i:02d}"
        jd.mkdir()
        (jd / "batch_summary.json").write_text('{"stills_count": 1}', encoding="utf-8")
        # Give higher index newer mtime
        mtime = 1_700_000_000 + i * 10
        import os
        os.utime(jd, (mtime, mtime))

    # Corrupt summary in oldest 5 jobs -> proves oldest 5 summaries are never parsed!
    for i in range(5):
        (jobs_root / f"job_{i:02d}" / "batch_summary.json").write_text("{corrupt", encoding="utf-8")

    monkeypatch.setattr(ui_server, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(ui_server, "QUEUE_FILE", jobs_root / "_queue.json")
    listed = ui_server._list_jobs_sync()
    assert len(listed) == 40
    assert listed[0]["job_id"] == "job_44"
    assert listed[-1]["job_id"] == "job_05"

    # 2) Live test server: /api/job_state, /api/profiles, cached preview.png & traversal 400
    layouts_root = tmp_path / "ui_layouts"
    lid = "hud_test"
    _make_sample_png(layouts_root / lid / "preview.png", size=(32, 32))
    monkeypatch.setattr(ui_server, "UI_LAYOUTS_ROOT", layouts_root)
    monkeypatch.setattr(ui_server, "_check_birefnet_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(ui_server, "_check_models_status", lambda: {"birefnet": False})
    monkeypatch.setattr(ui_server.ui_layout_builder, "render_ui_layout_preview", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should serve cached preview.png on default query")))

    st = ui_server.StudioState()
    app = ui_server.build_app(st)
    async with TestClient(TestServer(app)) as client:
        r_js = await client.get("/api/job_state")
        assert r_js.status == 200
        d_js = await r_js.json()
        assert "job" in d_js and "queue" in d_js

        r_pr = await client.get("/api/profiles")
        assert r_pr.status == 200
        d_pr = await r_pr.json()
        assert isinstance(d_pr["profiles"], list)

        r_pv = await client.get(f"/api/ui_layouts/{lid}/preview.png")
        assert r_pv.status == 200
        assert (await r_pv.read()) == (layouts_root / lid / "preview.png").read_bytes()

        r_bad = await client.get("/api/ui_layouts/bad..id/preview.png")
        assert r_bad.status == 400

    # 3) mcp _http_json reuses persistent HTTPConnection across requests
    mcp_server._reset_keepalive_conn()
    conns_created: list[object] = []

    class _FakeResp:
        status = 200
        reason = "OK"

        def read(self) -> bytes:
            return b'{"ok": true}'

    class _FakeHTTPConn:
        def __init__(self, host, port, timeout=30) -> None:
            conns_created.append(self)

        def request(self, method, path, body=None, headers=None) -> None:
            return None

        def getresponse(self):
            return _FakeResp()

        def close(self) -> None:
            return None

    monkeypatch.setattr(mcp_server.http.client, "HTTPConnection", _FakeHTTPConn)
    assert mcp_server._http_json("/api/job_state") == {"ok": True}
    assert mcp_server._http_json("/api/profiles") == {"ok": True}
    assert len(conns_created) == 1
    mcp_server._reset_keepalive_conn()


def test_frontend_js_raf_canvas_and_debounce_guards() -> None:
    wb_js = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_workbench.js").read_text(encoding="utf-8")
    core_js = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_core.js").read_text(encoding="utf-8")
    studios_js = (STUDIO_ROOT / "studio_ui" / "static" / "js" / "app_studios.js").read_text(encoding="utf-8")

    assert "state.wbMat.offCanvas" in wb_js
    assert "startWbOrbitLoop" in wb_js
    assert "lightRafPending" in wb_js

    assert "_searchDebounceTimer" in core_js
    assert "_scheduleLibraryRefresh" in core_js
    assert "Promise.all([renderCharactersDropdowns(), refreshActiveAssets()])" in core_js

    assert "if (!isVfxView || !state.vfxPlaying || document.hidden)" in studios_js
    assert "if (!activeOpen || !state.dirPlaying || document.hidden)" in studios_js
    assert "state._uilDragRaf" in studios_js
