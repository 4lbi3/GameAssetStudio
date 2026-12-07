"""CPU-only checks of the Wan 2.2 5B ComfyUI prompt contract."""

import pytest


def test_t2v_uses_5b_weights_and_the_official_sampler():
    from studio_runtime.lite_wan import build_lite_wan_prompt

    graph = build_lite_wan_prompt("A small flame flickers", 123, negative="camera shake")
    assert graph["1"] == {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-TI2V-5B-Q4_K_M.gguf"}}
    assert graph["2"] == {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "umt5-xxl-encoder-Q4_K_M.gguf", "type": "wan"}}
    assert graph["3"] == {"class_type": "VAELoader", "inputs": {"vae_name": "Wan2.2_VAE.safetensors"}}
    assert graph["4"]["inputs"] == {"clip": ["2", 0], "text": "A small flame flickers"}
    assert graph["5"]["inputs"] == {"clip": ["2", 0], "text": "camera shake"}
    assert graph["6"] == {
        "class_type": "Wan22ImageToVideoLatent",
        "inputs": {"vae": ["3", 0], "width": 1280, "height": 704, "length": 17, "batch_size": 1},
    }
    assert graph["7"] == {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}}
    assert graph["8"] == {
        "class_type": "KSampler",
        "inputs": {
            "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            "seed": 123, "steps": 20, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0,
        },
    }
    assert graph["9"]["class_type"] == "VAEDecodeTiled"
    assert graph["9"]["inputs"]["samples"] == ["8", 0]
    assert graph["9"]["inputs"]["vae"] == ["3", 0]
    assert graph["10"]["class_type"] == "SaveVideo"
    video_node, output = graph["10"]["inputs"]["video"]
    assert output == 0
    assert graph[video_node] == {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 8}}
    assert not any(node["class_type"] == "LoadImage" for node in graph.values())


def test_i2v_uses_a_single_uploaded_start_image_and_can_export_frames():
    from studio_runtime.lite_wan import build_lite_wan_prompt

    graph = build_lite_wan_prompt("Animate the idle pose", 7, start_image="sprites/idle.png", width=320,
                                  height=256, frames=9, steps=4, filename_prefix="scratch/idle", save_frames=True)
    image_node, output = graph["6"]["inputs"]["start_image"]
    assert output == 0
    assert graph[image_node] == {"class_type": "LoadImage", "inputs": {"image": "sprites/idle.png"}}
    assert graph["6"]["inputs"]["length"] == 9
    assert graph["8"]["inputs"]["steps"] == 4
    assert graph["10"] == {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "scratch/idle"}}
    assert not any(node["class_type"] in {"CreateVideo", "SaveVideo"} for node in graph.values())


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"width": 255}, "width"),
    ({"height": 0}, "height"),
    ({"frames": 8}, "4n + 1"),
    ({"steps": 0}, "steps"),
    ({"fps": 0}, "fps"),
])
def test_rejects_invalid_wan_dimensions_and_timing(kwargs, error):
    from studio_runtime.lite_wan import build_lite_wan_prompt

    with pytest.raises(ValueError) as rejected:
        build_lite_wan_prompt("Animate the idle pose", 7, **kwargs)
    assert error in str(rejected.value)
