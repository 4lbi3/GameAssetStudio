import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from studio_runtime import laptop_models
from studio_ui import laptop_library, server
from studio_ui.model_library import CatalogError


def metadata():
    return {"id": "unsloth/Qwen3-4B-GGUF", "sha": "a" * 40, "gated": False,
            "cardData": {"license": "apache-2.0", "base_model": "Qwen/Qwen3-4B"}, "siblings": [
                {"rfilename": laptop_models.QWEN, "size": 4,
                 "lfs": {"size": 4, "sha256": hashlib.sha256(b"test").hexdigest()}}]}


def test_workbench_selects_only_the_laptop_upscaler(tmp_path, monkeypatch):
    from studio_runtime.ai_outpaint_upscale import inspect_upscale_capabilities
    monkeypatch.setenv("STUDIO_GPU_PROFILE", "laptop-6gb")
    selected = tmp_path / laptop_models.FILES["realesr_anime"]["rel_dest"]
    selected.parent.mkdir()
    (selected.parent / "another-upscaler.pth").touch()
    assert not inspect_upscale_capabilities(tmp_path)["esrgan_ready"]
    selected.touch()
    assert inspect_upscale_capabilities(tmp_path)["esrgan_models"] == [selected.name]


@pytest.mark.parametrize(("profile", "managed", "loader"), [
    ("laptop-6gb", "1", "StudioLaptopUpscaleModelLoader"),
    ("laptop-6gb", "0", "UpscaleModelLoader"),
    ("upstream", "1", "UpscaleModelLoader"),
])
def test_workbench_uses_full_weight_loading_only_for_managed_laptop(profile, managed, loader, monkeypatch):
    from studio_runtime.ai_outpaint_upscale import build_esrgan_upscale_graph

    monkeypatch.setenv("STUDIO_GPU_PROFILE", profile)
    monkeypatch.setenv("STUDIO_MANAGED_COMFY", managed)
    model_name = Path(laptop_models.FILES["realesr_anime"]["rel_dest"]).name
    graph = build_esrgan_upscale_graph("input.png", model_name)

    assert graph["1"] == {"class_type": loader, "inputs": {"model_name": model_name}}
    assert graph["3"] == {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["1", 0], "image": ["2", 0]}}


@pytest.mark.parametrize("change", ["license", "publisher", "digest", "filename", "revision", "duplicate", "gated", "parent"])
def test_hub_download_requires_reviewed_identity(change):
    spec = laptop_models.FILES["qwen3_4b_q4"]
    info = metadata()
    good = laptop_library.reviewed_file(spec, info)
    assert "/resolve/" + info["sha"] + "/" in good["url"]
    if change == "license":
        info["cardData"]["license"] = "other"
    elif change == "parent":
        info["cardData"]["base_model"] = "unreviewed/model"
    elif change == "publisher":
        info["id"] = "another/repack"
    elif change == "digest":
        del info["siblings"][0]["lfs"]["sha256"]
    elif change == "filename":
        info["siblings"][0]["rfilename"] = "Qwen3-4B-Q8_0.gguf"
    elif change == "revision":
        info["sha"] = "main"
    elif change == "duplicate":
        info["siblings"] *= 2
    else:
        info["gated"] = "manual"
    with pytest.raises(CatalogError):
        laptop_library.reviewed_file(spec, info)


@pytest.mark.asyncio
async def test_hub_install_checks_notices_and_pins_the_download(tmp_path):
    key = "qwen3_4b_q4"
    lib = laptop_library.LaptopLibrary(tmp_path, tmp_path / "audio")
    info = metadata()
    notice = b"Non-commercial use only."
    info["siblings"].append({"rfilename": "LICENSE", "size": len(notice)})
    requested = []
    prefix = f"/{info['id']}/resolve/{info['sha']}/"

    async def remote(request):
        requested.append(request.path)
        if request.path == "/api/models/" + info["id"]:
            return web.json_response(info)
        if request.path == prefix + "LICENSE":
            return web.Response(body=notice)
        if request.path == prefix + laptop_models.QWEN:
            return web.Response(body=b"test")
        raise web.HTTPNotFound()

    app = web.Application()
    app.router.add_get("/{path:.*}", remote)
    async with TestClient(TestServer(app)) as client:
        def publisher_request(url, **kwargs):
            target = urlsplit(url)
            assert target.netloc == "huggingface.co"
            return client.get(target.path + ("?" + target.query if target.query else ""), **kwargs)

        session = SimpleNamespace(get=publisher_request)
        with pytest.raises(CatalogError, match="legal text"):
            await lib.transfer_model(key, session, {"bytes": 0})
        assert requested == ["/api/models/" + info["id"], prefix + "LICENSE"]
        assert lib.state(key) == {}
        info["siblings"].pop()
        await lib.transfer_model(key, session, {"bytes": 0})
        assert requested[-1] == prefix + laptop_models.QWEN
    reopened = laptop_library.LaptopLibrary(tmp_path, tmp_path / "audio")
    row = next(item for item in reopened.inventory() if item["id"] == key)
    assert (row["status"], row["game_asset_use"], row["expected"]) == ("available", "compatible", 4)
    assert row["source"].endswith(info["sha"])


@pytest.mark.asyncio
async def test_corrupt_weights_do_not_become_available(tmp_path, monkeypatch):
    payload = b"bad!"
    async def remote(_request):
        return web.Response(body=payload)
    app = web.Application()
    app.router.add_get("/model", remote)
    async with TestServer(app) as source:
        spec = dict(laptop_models.FILES["realesr_anime"], expected_bytes=4, url=str(source.make_url("/model")),
                    sha256=hashlib.sha256(b"test").hexdigest())
        monkeypatch.setitem(laptop_library.FILES, "realesr_anime", spec)
        lib = laptop_library.LaptopLibrary(tmp_path, tmp_path / "audio")
        def status():
            return next(m["status"] for m in lib.inventory() if m["id"] == "realesr_anime")
        async def install():
            lib.start("realesr_anime")
            await lib.tasks["realesr_anime"]
        assert status() == "missing"
        await install()
        assert status() == "missing"
        assert "SHA-256" in lib.jobs["realesr_anime"]["error"]
        payload = b"test"
        await install()
        assert status() == "available"
        dest = tmp_path / spec["rel_dest"]
        dest.write_bytes(b"oops")
        assert status() == "unverified"
        await install()
        assert status() == "available" and dest.read_bytes() == payload


@pytest.mark.asyncio
async def test_laptop_http_catalog_and_legacy_download_gate(monkeypatch, tmp_path):
    monkeypatch.setenv("STUDIO_GPU_PROFILE", "laptop-6gb")
    monkeypatch.setattr(server, "MODELS_DIR", tmp_path)
    app = server.build_app(server.StudioState())
    app.on_startup.clear()
    async with TestClient(TestServer(app)) as client:
        await client.get("/models")
        rows = (await (await client.get("/api/model-library")).json())["models"]
        assert {m["id"] for m in rows} == set(laptop_models.FILES)
        assert all(m["source"] and m["terms"] for m in rows)
        assert next(m for m in rows if m["id"] == "klein_fp8")["game_asset_use"] == "unreviewed"
        for key in ["tangoflux", "wan_hi_nvfp4", "concept_q4"]:
            assert (await client.post(f"/api/model-library/{key}/download", json={})).status == 404
    assert laptop_models.klein_loaders()["2"]["class_type"] == "CLIPLoaderGGUF"
    assert laptop_models.klein_loaders()["3"]["inputs"]["vae_name"] == "taef2"


@pytest.mark.asyncio
async def test_managed_stage_releases_on_success_and_failure():
    path = Path(__file__).resolve().parents[1] / "custom_nodes/studio_batch_nodes/laptop_memory.py"
    spec = importlib.util.spec_from_file_location("laptop_memory", path)
    memory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(memory)
    calls = []
    async def stage(server, prompt, caches, node, *args):
        calls.append(node)
        if node == "error":
            raise RuntimeError("stage failed")
        return "success", None, None
    execution = SimpleNamespace(execute=stage, ExecutionResult=SimpleNamespace(FAILURE="failure"))
    device = SimpleNamespace(type="cuda")
    mgr = SimpleNamespace(current_loaded_models=[], get_torch_device=lambda: device, unload_all_models=lambda: calls.append("offload"),
                          soft_empty_cache=lambda force: calls.append("empty"))
    cuda = SimpleNamespace(synchronize=lambda _: None, mem_get_info=lambda _: (6 * memory.GIB, 6 * memory.GIB),
                           memory_reserved=lambda _: 0, reset_peak_memory_stats=lambda _: None,
                           max_memory_reserved=lambda _: 4 * memory.GIB,
                           set_per_process_memory_fraction=lambda f, _: calls.append(f))
    report = memory.install(execution, mgr, SimpleNamespace(cuda=cuda))
    prompt = SimpleNamespace(get_node=lambda node: {"class_type": node}, get_real_node_id=lambda node: node)
    assert await execution.execute(None, prompt, None, "sample", None, None, "job") == ("success", None, None)
    with pytest.raises(RuntimeError):
        await execution.execute(None, prompt, None, "error", None, None, "job")
    assert calls == [5/6, "sample", "offload", "empty", "error", "offload", "empty"]
    assert report("job")["allocator_budget_bytes"] == 5 * memory.GIB
    assert [r["type"] for r in report("job")["stages"]] == ["sample", "error"]
    mgr.current_loaded_models.append(SimpleNamespace(device=device, model_loaded_memory=lambda: 64))
    result, details, _ = await execution.execute(None, prompt, None, "sample", None, None, "second")
    assert result == "failure" and "64 managed weight bytes" in details["exception_message"]
    assert report("second")["stages"][0]["managed_gpu_weights_after_bytes"] == 64
