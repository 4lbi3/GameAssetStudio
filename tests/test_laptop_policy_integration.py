"""Exercise the normal laptop generation, Workbench and rejection paths without a GPU."""

from io import BytesIO
import json
from pathlib import Path
from urllib import request

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image, ImageDraw
import pytest

from scripts import generate_directional_character, generate_modular_character, generate_world_kit, studio
from studio_runtime import ai_inpaint, directional_character, laptop_models, world_kit
from studio_ui import server


COMFY_ENDPOINT = "http://127.0.0.1:8188"
REMOTE_ENDPOINT = "http://remote-comfy.test:8188"
WORKBENCH_TARGET = {"target_type": "job_still", "source_id": "source", "item_id": "hero"}


@pytest.fixture(autouse=True)
def laptop_profile(monkeypatch):
    monkeypatch.setenv("STUDIO_GPU_PROFILE", "laptop-6gb")
    monkeypatch.setenv("STUDIO_KLEIN_VARIANT", "fp8")
    monkeypatch.setenv("STUDIO_KLEIN_CODEC", "tiny")
    monkeypatch.setenv("STUDIO_MANAGED_COMFY", "0")


@pytest.fixture
def comfy_prompts(monkeypatch):
    prompts = []

    def fake_open(req, data=None, timeout=None):
        if isinstance(req, str):
            assert req == f"{COMFY_ENDPOINT}/studio/laptop-policy"
            policy = {"profile": laptop_models.PROFILE, "version": laptop_models.POLICY_VERSION}
            return BytesIO(json.dumps(policy).encode("utf-8"))
        assert req.full_url == f"{COMFY_ENDPOINT}/prompt"
        prompts.append(json.loads(req.data if data is None else data)["prompt"])
        return BytesIO(b'{"prompt_id": "fixture-prompt"}')

    monkeypatch.setattr(request, "urlopen", fake_open)
    monkeypatch.setattr(laptop_models, "urlopen", fake_open)
    return prompts


def assert_klein_prompt(graph, *, width=512, height=512):
    assert laptop_models.validate_prompt(graph) == {
        "klein_fp8", "qwen3_4b_q4", "flux_tiny_encoder", "flux_tiny_decoder",
    }
    scheduler = next(node["inputs"] for node in graph.values() if node["class_type"] == "Flux2Scheduler")
    assert scheduler == {"steps": 4, "width": width, "height": height}
    guider = next(node["inputs"] for node in graph.values() if node["class_type"] == "CFGGuider")
    assert guider["cfg"] == 1.0


def write_fixture_sprite(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    sprite = Image.new("RGBA", (96, 96), (0, 0, 0, 255))
    draw = ImageDraw.Draw(sprite)
    draw.ellipse((35, 10, 58, 34), fill=(200, 125, 61, 255))
    draw.polygon([(34, 33), (59, 33), (67, 63), (60, 85), (51, 85), (47, 66),
                  (42, 85), (32, 85), (28, 63)], fill=(110, 150, 203, 255))
    sprite.save(destination)


def generate_directional(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    characters = tmp_path / "characters"
    kits = tmp_path / "directions"
    for key, root in (("JOBS_ROOT", jobs), ("DIR_ROOT", kits), ("CHARS_ROOT", characters)):
        monkeypatch.setattr(generate_directional_character, key, root)
    write_fixture_sprite(jobs / "source" / "hero.png")
    directional_character.create_directional_kit(
        kits, jobs, characters, name="Directional fixture", kit_id="turnaround",
        source_job_id="source", source_file="hero.png", direction_mode="2dir",
        actions=["idle"], auto_mirror=False, generate_gpu=True,
    )
    result = generate_directional_character.run_generation(
        "turnaround", stage_only="a", tier="pbr20", job_id="generation",
    )
    assert result["status"] == "stage_a_ready"
    return jobs / "generation" / "manifest.json"


def generate_world(tmp_path, monkeypatch):
    worlds = tmp_path / "worlds"
    jobs = tmp_path / "jobs"
    monkeypatch.setattr(generate_world_kit, "WORLDS_ROOT", worlds)
    monkeypatch.setattr(generate_world_kit, "JOBS_ROOT", jobs)
    world_kit.create_world_kit(worlds, name="Fixture world", kit_id="world", generate_gpu=False)
    generate_world_kit.run_generation("world", only=["tile_primary"], tier="pbr20", job_id="generation")
    return jobs / "generation" / "manifest.json"


def generate_modular(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"

    def consume_generated_sprite(*_args, source_sprite_path, **_kwargs):
        assert Path(source_sprite_path).is_file()
        return {"id": "modular-fixture"}

    monkeypatch.setattr(generate_modular_character.modular_character, "create_modular_character", consume_generated_sprite)
    assert generate_modular_character.main([
        "--mode", "paperdoll", "--name", "Modular fixture", "--prompt", "A blue paperdoll",
        "--tier", "pbr20", "--job-id", "generation", "--jobs-root", str(jobs),
        "--mod-root", str(tmp_path / "modular"), "--rigs-root", str(tmp_path / "rigs"),
        "--projects-root", str(tmp_path / "projects"),
    ]) == 0
    return jobs / "generation" / "manifest.json"


@pytest.mark.parametrize("generate", [generate_directional, generate_world, generate_modular])
def test_generated_asset_manifests_submit_the_common_klein_graph(tmp_path, monkeypatch, comfy_prompts, generate):
    monkeypatch.setattr(studio, "DEFAULT_URL", COMFY_ENDPOINT)
    monkeypatch.setattr(studio, "_wait_for_comfy_ready", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(studio, "_has_studio_batch_nodes", lambda _url: True)
    monkeypatch.setattr(studio, "query_gpu_mem_used_mb", lambda: None)
    monkeypatch.setattr(studio, "resolve_edit_quant_default", lambda: "q4")
    monkeypatch.setattr(studio, "_host_birefnet_model", lambda: tmp_path / "models" / "missing.onnx")
    monkeypatch.setattr(studio, "free_comfy_memory", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(studio, "upload_image", lambda _url, _path, name: name)
    monkeypatch.setattr(studio, "wait_for_prompt", lambda *_args, **_kwargs: {"outputs": {"1": {"images": [{}]}}})
    monkeypatch.setattr(studio, "download_output_image", lambda _url, _file, path: write_fixture_sprite(path))

    manifest_path = generate(tmp_path, monkeypatch)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert comfy_prompts
    for graph in comfy_prompts:
        assert_klein_prompt(graph)
        if manifest.get("fusions"):
            assert any(n["class_type"] == "ReferenceLatent" for n in graph.values())


@pytest.fixture
def studio_app(tmp_path, monkeypatch):
    for name in ("OUTPUT_ROOT", "JOBS_ROOT", "MODELS_DIR", "STAGED_EDITS_ROOT", "AUDIO_KITS_ROOT"):
        root = tmp_path / name.lower()
        root.mkdir()
        monkeypatch.setattr(server, name, root)
    monkeypatch.setattr(server, "COMFYUI_URL", COMFY_ENDPOINT)
    monkeypatch.setattr(server, "QUEUE_FILE", tmp_path / "queue.json")

    async def no_external_audio(_state):
        pass

    monkeypatch.setattr(server, "_unload_audio_service_best_effort", no_external_audio)
    state = server.StudioState()
    app = server.build_app(state)
    app.on_startup.clear()
    return app


@pytest.fixture
def workbench_source(studio_app):
    source = server.JOBS_ROOT / "source" / "hero_concept_q4_s42_rgba_96.png"
    write_fixture_sprite(source)
    with Image.open(source) as source_image:
        colored_alpha = source_image.convert("RGBA")
    colored_alpha.putpixel((0, 0), (12, 34, 56, 0))
    colored_alpha.putpixel((1, 0), (34, 56, 78, 127))
    colored_alpha.save(source)
    return source


@pytest.mark.asyncio
async def test_workbench_inpaint_submits_klein_and_preserves_every_pixel_outside_mask(
    studio_app, workbench_source, monkeypatch, comfy_prompts,
):
    uploads = {}

    def upload_reference(_url, data, filename):
        with Image.open(BytesIO(data)) as ref:
            assert ref.size == (512, 512)
        uploads[filename] = data
        return filename

    monkeypatch.setattr(ai_inpaint, "_upload_png_bytes", upload_reference)
    monkeypatch.setattr(ai_inpaint, "_wait_comfy_image",
                        lambda *_args, **_kwargs: Image.new("RGB", (512, 512), (40, 190, 28)))
    async with TestClient(TestServer(studio_app)) as client:
        response = await client.post("/api/workbench/inpaint/preview", json={
            "target": WORKBENCH_TARGET,
            "prompt": "Recolor the small patch green", "maskRects": [{"x": 44, "y": 45, "w": 10, "h": 9}],
            "expandPx": 0, "featherPx": 0,
        })
        assert response.status == 200, await response.text()
        staged = await response.json()

    graph, = comfy_prompts
    assert_klein_prompt(graph)
    references = {node["inputs"]["image"] for node in graph.values() if node["class_type"] == "LoadImage"}
    assert len(uploads) == 2
    assert references == set(uploads)
    directory = server.STAGED_EDITS_ROOT / staged["edit_id"]
    with Image.open(workbench_source) as source_image, Image.open(directory / "after.png") as edited:
        original = np.array(source_image.convert("RGBA"))
        result = np.array(edited.convert("RGBA"))
    with Image.open(directory / "mask.png") as mask:
        inside = np.array(mask) > 0
    assert inside.any() and (~inside).any()
    np.testing.assert_array_equal(result[~inside], original[~inside])
    assert np.any(result[inside] != original[inside])
    assert staged["preservation_metrics"]["outside_mask_pixels_changed"] == 0


@pytest.mark.asyncio
async def test_workbench_outpaint_preserves_every_pixel_inside_original_canvas(
    studio_app, workbench_source, monkeypatch, comfy_prompts,
):
    monkeypatch.setattr(ai_inpaint, "_upload_png_bytes", lambda _url, _data, name: name)
    monkeypatch.setattr(ai_inpaint, "_wait_comfy_image",
                        lambda *_args, **_kwargs: Image.new("RGB", (128, 112), (40, 190, 28)))
    async with TestClient(TestServer(studio_app)) as client:
        response = await client.post("/api/workbench/outpaint/preview", json={
            "target": WORKBENCH_TARGET, "expandLeft": 32, "expandTop": 16, "featherPx": 4,
            "prompt": "Extend the green background", "preserveAlphaCutout": False,
        })
        assert response.status == 200, await response.text()
        staged = await response.json()

    graph, = comfy_prompts
    assert_klein_prompt(graph, width=128, height=112)
    directory = server.STAGED_EDITS_ROOT / staged["edit_id"]
    with Image.open(workbench_source) as source_image, Image.open(directory / "after.png") as edited:
        assert edited.size == (128, 112)
        np.testing.assert_array_equal(np.array(edited)[16:, 32:], np.array(source_image))
    metrics = staged["preservation_metrics"]
    assert metrics["inner_pixels_changed"] == 0
    assert metrics["outer_pixels_changed"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("endpoint", "payload", "error"), [
    ("/api/run/stills", {"promptsText": "A blue potion", "tier": "pbr20"}, "Klein 4 fast tier"),
    ("/api/audio_kits/generate_sfx", {"name": "Sound", "prompt": "soft chime", "engine": "stable_audio_open_small"},
     "Audio engine stable_audio_open_small is unavailable"),
    ("/api/run/animate", {"sourceJobId": "source", "sourceFile": "hero.png", "videoBackend": "minimax_h3"},
     "Video backend 'minimax_h3' is unavailable"),
    ("/api/run/animate", {"sourceJobId": "source", "sourceFile": "hero.png", "endFile": "hero.png"},
     "accepts a single start image"),
    ("/api/run/animate", {"sourceJobId": "source", "sourceFile": "hero.png",
                          "customPoseKeyframes": [{"t": 0.5, "joints": {"pelvis": [0.5, 0.5]}}]},
     "no custom model or pose controls"),
])
async def test_http_boundaries_reject_upstream_requests_before_queueing(studio_app, monkeypatch, endpoint, payload, error):
    write_fixture_sprite(server.JOBS_ROOT / "source" / "hero.png")

    async def unexpected_enqueue(*_args, **_kwargs):
        pytest.fail("An unavailable request reached the job queue")

    monkeypatch.setattr(server.StudioState, "enqueue_batch_job", unexpected_enqueue)
    async with TestClient(TestServer(studio_app)) as client:
        response = await client.post(endpoint, json=payload)
        message = await response.text()
    assert response.status == 400, message
    assert error in message
    assert not list(server.JOBS_ROOT.glob("*/manifest.json"))


@pytest.mark.asyncio
async def test_managed_still_preflight_reports_missing_reviewed_weights(studio_app, monkeypatch):
    monkeypatch.setenv("STUDIO_MANAGED_COMFY", "1")

    async def unexpected_enqueue(*_args, **_kwargs):
        pytest.fail("Generation was queued before its required weights were verified")

    monkeypatch.setattr(server.StudioState, "enqueue_batch_job", unexpected_enqueue)
    async with TestClient(TestServer(studio_app)) as client:
        response = await client.post("/api/run/stills", json={"promptsText": "A blue potion"})
        message = await response.text()
    assert response.status == 412, message
    assert "Install or verify these files in Model library" in message
    assert not list(server.JOBS_ROOT.glob("*/manifest.json"))


def test_unapproved_remote_model_is_rejected_before_outbound_prompt(comfy_prompts):
    graph = studio.build_flux2_fast_prompt([], "A little blue potion", 42, 4, 512, 512, "test")
    graph["1"]["inputs"]["unet_name"] = "untested-model.safetensors"

    with pytest.raises(ValueError, match="untested-model.safetensors.*unavailable"):
        studio.http_json(f"{REMOTE_ENDPOINT}/prompt", data={"prompt": graph})

    assert comfy_prompts == []


def test_approved_model_names_do_not_replace_the_remote_backend_policy(comfy_prompts):
    graph = studio.build_flux2_fast_prompt([], "A little blue potion", 42, 4, 512, 512, "test")
    assert_klein_prompt(graph)

    with pytest.raises(ValueError, match="requires a local managed ComfyUI backend"):
        studio.http_json(f"{REMOTE_ENDPOINT}/prompt", data={"prompt": graph})

    assert comfy_prompts == []
