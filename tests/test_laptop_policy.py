import hashlib
import os

import pytest

from scripts import studio
from studio_mcp import server as mcp
from studio_runtime import laptop_models, video_workflow_adapters
from studio_ui.laptop_library import LaptopLibrary


def test_mcp_still_defaults_belong_to_http_backend(monkeypatch):
    monkeypatch.setattr(mcp, "_http_json", lambda path, **request: request["body"])
    result = mcp._handle_tool_call("generate_stills", {"prompts": ["A potion"]})
    assert "profile" not in result and "tier" not in result
    result = mcp._handle_tool_call("generate_stills", {"prompts": "A potion", "profile": "pixel.json", "tier": "fast"})
    assert result["profile"] == "pixel.json" and result["tier"] == "fast"


def test_laptop_fusion_uses_klein_and_keeps_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_GPU_PROFILE", "laptop-6gb")
    monkeypatch.setattr(studio, "_host_birefnet_model", lambda: tmp_path / "missing.onnx")
    _, item, _ = studio._prepare_batch_image_item(
        {"name": "south", "mode": "style", "ref1": "hero.png", "prompt": "Face south", "out": "renders"},
        {"cutout": "birefnet", "steps": 20, "cfg": 3.5, "width": 1024, "height": 1024}, tmp_path, 1, {}, "fusions",
    )
    assert (item["mode"], item["steps"], item["cfg"], item["width"], item["height"]) == ("fast", 4, 1.0, 512, 512)
    assert item["cutout"] == "black_flood"
    assert item["refs_raw"] == [tmp_path / "hero.png"]


def test_laptop_graph_policy_accepts_klein_and_rejects_upstream(monkeypatch):
    monkeypatch.setenv("STUDIO_GPU_PROFILE", "laptop-6gb")
    graph = studio.build_flux2_fast_prompt(["hero.png"], "Face south", 42, 4, 512, 512, "south")
    laptop_models.validate_prompt(graph)
    graph["1"]["inputs"]["unet_name"] = "qwen-image-2512.safetensors"
    with pytest.raises(ValueError, match="qwen-image-2512"):
        laptop_models.validate_prompt(graph)
    graph["1"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {}}
    with pytest.raises(ValueError, match="MiniMaxH3ImageToVideo"):
        laptop_models.validate_prompt(graph)


def test_inference_rehashes_same_size_weight_with_preserved_mtime(tmp_path, monkeypatch):
    model = tmp_path / "approved.pth"
    model.write_bytes(b"valid")
    digest = hashlib.sha256(b"valid").hexdigest()
    monkeypatch.setitem(laptop_models.FILES, "approved", {
        "rel_dest": model.name, "name": "Approved model", "expected_bytes": 5, "sha256": digest,
    })
    library = LaptopLibrary(tmp_path, tmp_path / "audio")
    stat = model.stat()
    library.record("approved", {"verified": [digest, stat.st_mtime_ns]})
    assert library.unverified_for_inference({"approved"}) == []

    model.write_bytes(b"other")
    os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert library.unverified_for_inference({"approved"}) == ["Approved model"]


@pytest.mark.parametrize("decode_device", ["cuda", "cpu"])
def test_lite_wan_adapter_only_requests_catalog_weights_and_outputs_sprite_frames(monkeypatch, decode_device):
    monkeypatch.setenv("STUDIO_GPU_PROFILE", "laptop-6gb")
    monkeypatch.setenv("STUDIO_WAN_VAE", decode_device)
    graph, metadata = video_workflow_adapters.build_pluggable_video_prompt(
        laptop_models.WAN_BACKEND, base_url="http://127.0.0.1:8188", start_uploaded="hero.png",
        end_uploaded=None, prompt_text="Walk", negative_text="Motion blur", seed=42, width=512, height=512,
        frames=25, target_frames=8, fps=8, steps=4, cfg=1, output_prefix="walk",
    )

    assert laptop_models.validate_prompt(graph) == set(laptop_models.WAN_FILES)
    assert graph["10"]["class_type"] == "SaveImage"
    assert graph["6"]["inputs"]["length"] == 17
    assert metadata["source_fps"] == 24
    assert graph["6"]["inputs"]["vae"] == ["3", 0]
    assert graph["9"]["inputs"]["vae"] == (["13", 0] if decode_device == "cuda" else ["3", 0])


def test_native_lite_animation_defaults_to_template_size_and_supported_cutout(tmp_path, monkeypatch):
    from argparse import Namespace
    from scripts import studio

    monkeypatch.setenv("STUDIO_GPU_PROFILE", "laptop-6gb")
    monkeypatch.setattr(studio, "_host_birefnet_model", lambda: tmp_path / "missing.onnx")

    def offline(*args, **kwargs):
        raise ConnectionError("test endpoint")

    monkeypatch.setattr(studio, "http_json", offline)
    source = tmp_path / "start.png"
    source.touch()
    args = Namespace(frames=5, width=None, height=None, start=source, end=None, anim_mode="auto",
                     cutout="birefnet", loop=None, pingpong=None, no_lightning=False, steps=None,
                     cfg=None, shift=None, clip_device=None, bg_hex="#000000", out=tmp_path,
                     url="http://127.0.0.1:8188")

    assert studio.cmd_animate(args) == 1
    assert (args.width, args.height, args.cutout) == (1280, 704, "black")
