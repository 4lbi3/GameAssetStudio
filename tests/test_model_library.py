import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from studio_audio.server import _dir_has_weights
from studio_ui import model_library, server


@pytest.mark.asyncio
async def test_ui_download_is_explicit_resumable_and_reports_progress(tmp_path, monkeypatch):
    payload = b"sprite-model"
    requests = []
    release = asyncio.Event()
    entered = asyncio.Event()

    async def serve_weight(req):
        requests.append(req.headers.get("Range"))
        response = web.StreamResponse(status=206, headers={"Content-Range": "bytes 2-11/12"})
        await response.prepare(req)
        await response.write(payload[2:6])
        entered.set()
        await release.wait()
        await response.write(payload[6:])
        return response

    source = web.Application()
    source.router.add_get("/weight", serve_weight)
    async with TestServer(source) as remote:
        item = dict(model_library.DOWNLOADS[0], url=str(remote.make_url("/weight")), expected_bytes=len(payload))
        monkeypatch.setattr(model_library, "DOWNLOADS", [item])
        monkeypatch.setattr(server, "MODELS_DIR", tmp_path)
        dest = tmp_path / item["rel_dest"]
        dest.parent.mkdir()
        dest.with_name(dest.name + ".studio-part").write_bytes(payload[:2])
        # Routes can be exercised independently of queue and GPU polling.
        app = server.build_app(server.StudioState())
        app.on_startup.clear()
        async with TestClient(TestServer(app)) as client:
            async def inventory():
                return await (await client.get("/api/model-library")).json()

            endpoint = f"/api/model-library/{item['id']}/download"
            assert (await client.post(endpoint, json={})).status == 403
            assert (await client.get("/models")).status == 200
            assert (await inventory())["models"][0]["status"] == "partial"
            assert not requests
            assert (await client.post(endpoint, json={})).status == 202
            try:
                await asyncio.wait_for(entered.wait(), 4)
                for _ in range(50):
                    job = (await inventory())["jobs"][item["id"]]
                    if job["bytes"] == 6:
                        break
                    await asyncio.sleep(.02)
                assert job == {"phase": "downloading", "bytes": 6, "total": len(payload)}
                assert not dest.exists()
                assert (await client.post(endpoint, json={})).status == 202
                assert (await client.get("/")).status == 200
            finally:
                release.set()
            for _ in range(100):
                data = await inventory()
                if data["models"][0]["status"] == "available":
                    break
                await asyncio.sleep(.01)
            assert data["models"][0]["status"] == "available"
            assert requests == ["bytes=2-"]
            assert dest.read_bytes() == payload
            assert model_library.ModelLibrary(tmp_path, tmp_path / "audio").inventory()[0]["status"] == "available"


@pytest.mark.asyncio
async def test_wrong_size_stays_unavailable_and_can_retry(tmp_path):
    payload = [b"too short", b"full model"]
    async def serve_weight(_request):
        return web.Response(body=payload.pop(0))
    source = web.Application()
    source.router.add_get("/weight", serve_weight)
    async with TestServer(source) as remote:
        lib = model_library.ModelLibrary(tmp_path, tmp_path / "audio")
        lib.visual = {"concept_q4": dict(model_library.DOWNLOADS[0], expected_bytes=10, url=str(remote.make_url("/weight")))}
        lib.start("concept_q4")
        await lib.tasks["concept_q4"]
        assert lib.jobs["concept_q4"]["phase"] == "error"
        assert lib.inventory()[0]["status"] == "partial"
        lib.start("concept_q4")
        await lib.tasks["concept_q4"]
        assert lib.jobs["concept_q4"]["phase"] == "complete"
        assert lib.inventory()[0]["status"] == "available"


@pytest.mark.asyncio
async def test_audio_snapshot_requires_all_files_and_survives_restart(tmp_path, monkeypatch):
    lib = model_library.ModelLibrary(tmp_path, tmp_path / "audio")
    key = "tangoflux"
    info = {"sha": "a" * 40, "siblings": [{"rfilename": "config.json", "size": 2},
                                          {"rfilename": "engine/w.bin", "size": 3}]}
    root = lib.audio_dir / model_library.MODEL_SPECS[key]["subdir"]
    requests = []

    async def metadata(request):
        requests.append(request.path_qs)
        return web.json_response(info)

    async def file(request):
        name = request.match_info["name"]
        assert request.match_info["revision"] == info["sha"]
        assert not _dir_has_weights(root)
        requests.append(name)
        return web.Response(body=b"{}" if name == "config.json" else b"bin")

    source = web.Application()
    source.router.add_get("/api/models/test/snapshot", metadata)
    source.router.add_get("/test/snapshot/resolve/{revision}/{name:.+}", file)
    async with TestServer(source) as remote:
        monkeypatch.setitem(model_library.MODEL_SPECS[key], "repo_id", "test/snapshot")
        original_session = lib.session

        def local_session():
            session = original_session()
            get = session.get

            def local_get(url, **kwargs):
                path = url.removeprefix("https://huggingface.co")
                return get(str(remote.make_url(path)), **kwargs)

            monkeypatch.setattr(session, "get", local_get)
            return session

        monkeypatch.setattr(lib, "session", local_session)
        async with lib.session() as session:
            await lib.fetch_manifest(key, session)
        assert requests == ["/api/models/test/snapshot?blobs=true"]
        assert not root.exists()
        lib.start(key)
        await lib.tasks[key]
    assert requests[1:] == ["config.json", "engine/w.bin"]
    assert lib.jobs[key]["phase"] == "complete"
    restored = model_library.ModelLibrary(tmp_path, lib.audio_dir)
    def row():
        return next(r for r in restored.inventory() if r["id"] == key)
    assert row()["status"] == "available"
    assert row()["local"] == row()["expected"] == 5
    (root / "engine/w.bin").unlink()
    assert row()["status"] == "partial"


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/outside", "weights\\elsewhere"])
def test_snapshot_paths_stay_inside_model_directory(name):
    with pytest.raises(ValueError):
        model_library.snapshot_files({"sha": "b" * 40, "siblings": [{"rfilename": name, "size": 8}]})


def test_commercial_asset_review_is_component_specific(tmp_path):
    library = model_library.ModelLibrary(tmp_path, tmp_path / "audio")
    rows = {row["id"]: row for row in library.inventory()}
    assert rows["flux_klein"]["game_asset_use"] == "compatible"
    assert rows["flux_tiny_decoder"]["game_asset_use"] == "compatible"
    assert rows["flux_vae"]["game_asset_use"] == "unreviewed"
    assert rows["stable_audio_open_small"]["game_asset_use"] == "conditional"
    assert rows["tangoflux"]["game_asset_use"] == "restricted"
    # A permissive upstream family label alone does not clear a converted file.
    assert "Apache 2.0" in rows["concept_q4"]["name"]
    assert rows["concept_q4"]["game_asset_use"] == "unreviewed"
